# Independent Blind Bug & ML-Correctness Audit (`@carbon-bug-check`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly CPU-only `CUDA_VISIBLE_DEVICES=""`, strictly read-only on repo code/data/specs, zero sub-helpers)
- **Methodology:** Independent blind line-by-line audit + CPU tensor/autograd/optimizer reproductions across the live 400M Hybrid HyenaND+FA VOS codebase and `results_vos/specs/gen10b_full.json` (`g10b_1` .. `g10b_8`), formed prior to reading any peer audit artifacts.

---

## Executive Summary

| ID | Severity | Affected Gen 10B Runs | Component (`file:line`) | Short Description | Board Escalation |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **CARBON-P0-1** | **P0** | Fork resumes (`g10b_1`, `g10b_2` forks) | `train.py:186-194, 1226-1235`, `optimizers/__init__.py:119-123, 227-235`, `optimizers/common.py:2704-2708, 2910-2918`, `train_vos.py:1558-1568` | `load_state_dict` / `_load_optimizer_fork_state` replaces leaf `param_groups` dicts while wrappers keep orphaned dict refs, freezing LR at `1.0 * base_lr` throughout WSD cosine decay | `#1017` |
| **CARBON-P0-2** | **P0** | `g10b_8_mo_idbank_k3_corr_aux_v9` (`K=3`) | `train_vos.py:9727-9728` vs `models.py:7502-7507, 20197, 21110-21111` | `MultiObjIDBank` `p_k1_drop=0.15` zeros prompt/ID/memory conditioning for slots `k=1,2` on 15% of clips (`out["valid_objects"]`), but `train_vos.py` passes `batch.valid_objects` to `VOSMultiObjLossQ4`, supervising unprompted zeroed slots | `#1029` |
| **CARBON-P0-3** | **P0** | `g10b_8_mo_idbank_k3_corr_aux_v9` (`K=3`, & `g10_apex_k3`) | `models.py:17999-18008, 18639, 18673-18676, 18851-18855, 11144-11154`, `loss_kernels_q4.py:12930-12938` | Unconditioned `x_norm_bk` & `tap2_pm.expand(...)` make `p_mid[:, 1:]`, `alpha_k[:, :, 1:]` (`=== 1/K`), and both `aux_mask_logits` (`aux[0]`, `aux[1]`) bit-identical (`max\|k0-k1\| == 0`) across all `K=3` objects at every step, pulling `p_mid[:, 1:] -> 1/3` (background) | `#1029` |
| **CARBON-P1-1** | **P1** | `g10b_7_slimb_discmf_ptr_mq` (`K=1`) | `train_vos.py:7771, 9726-9734`, `loss_kernels_q4.py:13016-13055`, `models.py:6849-6863, 21106-21109`, `hier_rec_mem_triton.py:2404-2419` | `MemQualityHead` (`pred_iou`, `pred_occ`) receives zero GT supervision when `multi_obj_k == 1` (`VOSMultiObjLossQ4` gated on `multi_obj_k > 1`), leaving `q_score` uncalibrated against hardcoded `0.5` / `0.35 * gate_s` write gates | `#1022` |
| **CARBON-P1-2** | **P1** | Fork resumes (`g10b_1`, `g10b_2` forks) | `train_vos.py:7964, 9117, 9205, 9256-9276, 9294, 9374, 9436, 9462, 9526` | `--resume-from-fork` feeds 4 stale `256^2->512^2` upsampled batches (`_gpu_queue` not flushed on `H,W` change), skips `is_stage_entry_step` scalar loss-weight update (`distractor=0.0` for up to 3 steps), and ignores saved `cur_okls_rf` | `#1017` |
| **CARBON-P2-1** | **P2** | `g10b_8_mo_idbank_k3_corr_aux_v9` | `models.py:3377-3433`, `results_vos/specs/gen10b_full.json:336-360` | Preset `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8` omits `SlimB` + `hprefp8` + `gluon_fwd` flags enabled on `g10b_1..7` (`fast_2tap_slim_s2`, `fast_2tap_d2=48`, `use_gluon_nvfp4_fwd`, `nvfp4_save_hpre_fp8`, `asym_kv_min_hw=0`) | `#1029` |
| **CARBON-P2-2** | **P2** | `g10b_8_mo_idbank_k3_corr_aux_v9` (`--b1-mo-paste-prob 0.45`) | `vos_aug_triton.py:2042-2048` | `_C_OV_FLAG_IS_MO_PASTE` branch in `_vos_aug_overlay_warp_kernel` does not clear base-clip `ign_bit` / `dist_bit` where `dm_center != 0` underneath pasted foreground object `tgt_k` | Report |
| **CARBON-P2-3** | **P2** | `multi_obj_k > 1` on non-Triton aug backend | `data.py:4000-4006, 4093-4225` | `AsyncVOSBatchPrefetcher._run_gpu_aug_from_tensors` non-Triton fallback passes 5D `(B, K, T, H, W)` masks to 4D `gpu_vos_augment` and leaves `*_k` / `valid_objects` fields `None` | Report |
| **CARBON-P3-1** | **P3** | Standalone `nvfp4_gluon_relu2_mlp` helper | `nvfp4_mlp_gluon_sm103.py:1145, 1153` | Standalone `_NVFP4GluonReLU2MLPFn` bypasses `_fwd_col_sr` (`SECOND_OPT_NVFP4_FWD_COL_SR` kill switch) and omits `use_sr_col` in its non-Gluon fallback (production `nvfp4_mlp.py` path is clean) | Report |
| **CARBON-P3-2** | **P3** | Study leaderboard aggregation | `scripts/run_vos_study.py:890-1088` | `extract_run_metrics()` does not copy `final_ema_eval_v3_*`, `final_ema_ms640_*`, or `shadow_soup_best_jf` from per-run `summary.json` into top-level `<study>_summary.json` | Report |

---

## Detailed Findings & Minimal Fixes

### 1. `[CARBON-P0-1]` Orphaned `param_groups` Dicts Freeze LR After `--resume-from-fork` / `load_state_dict`

- **Exact Locations:**
  - [train.py](file:///home/catid/second/src/second_opt/train.py#L186-L194) (`HybridOptimizer.__init__`), [train.py](file:///home/catid/second/src/second_opt/train.py#L1226-L1235) (`set_lr_scale`)
  - [__init__.py](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L119-L123) & [L227-L235](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L227-L235) (`CompositeMatrixOptimizer`)
  - [common.py](file:///home/catid/second/src/second_opt/optimizers/common.py#L2704-L2708) & [L2910-L2918](file:///home/catid/second/src/second_opt/optimizers/common.py#L2910-L2918) (`_CompositeAuxOptimizer`)
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1558-L1568) (`_load_optimizer_fork_state`) & [L9292](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9292)
- **Control Flow & Root Cause:**
  1. `HybridOptimizer`, `CompositeMatrixOptimizer`, and `_CompositeAuxOptimizer` each build `self.param_groups: list[dict[str, Any]]` once during `__init__` by appending references to child `torch.optim.Optimizer.param_groups` dicts.
  2. In `_load_optimizer_fork_state` (`train_vos.py:1558-1568`), `CompositeMatrixOptimizer.load_state_dict`, and `_CompositeAuxOptimizer.load_state_dict`, calling `leaf.load_state_dict(sd)` invokes `torch.optim.Optimizer.load_state_dict`, which deep-copies `param_groups` and **rebinds `leaf.param_groups` to brand-new `dict` instances**.
  3. On every subsequent training step, `set_lr_scale(optimizer, lr_scale)` (`train_vos.py:9292`) iterates `optimizer.param_groups` (the orphaned pre-load dicts!) and writes `group["lr"] = group["base_lr"] * scale`. Meanwhile, `OKLSOptimizer.step()`, `MuonOptimizer.step()`, and `CautiousAdamW.step()` read `leaf.param_groups`, whose `"lr"` remains frozen at the fork-point value (`1.0 * base_lr`).
- **Verified CPU Reproduction (`hyb_norokls_normuon_v3`):**
  - After `_save_optimizer_fork_state` -> `_load_optimizer_fork_state` -> `set_lr_scale(opt, 0.25)`:
    - Wrapper `opt.param_groups`: `[0.0002625, 0.0075, 0.000275, ...]`
    - Live leaf `mlp_opt` / `attn_opt` / `aux_adam_opt` `param_groups`: **`[0.00105, 0.03, 0.0011, ...]` (`4x` too high; zero WSD cosine decay to `0.0`!)**.
- **Minimal Fix:**
  - Add a `_refresh_param_groups()` helper on `_CompositeAuxOptimizer`, `CompositeMatrixOptimizer`, and `HybridOptimizer` (ensuring `"base_lr"` is preserved on every live child group dict), and invoke it at the end of `load_state_dict` and `_load_optimizer_fork_state`.

---

### 2. `[CARBON-P0-2]` `g10b_8` (`K=3`): `MultiObjIDBank` `p_k1_drop=0.15` Masks Out Slots `k=1,2` Inside Model While `train_vos.py` Supervises Them as Active

- **Exact Locations:**
  - [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L7502-L7507) (`MultiObjIDBank.sample_perm_and_valid`)
  - [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L20197-L20231), [L20288](file:///home/catid/second/src/second_opt/vos/models.py#L20288), [L21003](file:///home/catid/second/src/second_opt/vos/models.py#L21003), [L21094](file:///home/catid/second/src/second_opt/vos/models.py#L21094), [L21110-L21111](file:///home/catid/second/src/second_opt/vos/models.py#L21110-L21111)
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9727-L9728)
- **Control Flow & Root Cause:**
  1. On `g10b_8_mo_idbank_k3_corr_aux_v9` (`multi_obj_p_k1_drop=0.15`), `sample_perm_and_valid` drops slots `k=1..K-1` (`eff_valid[:, 1:] = False`) on 15% of training clips to prevent `K=1` eval degradation.
  2. Every conditioning and memory stage in `HybridHyenaFAVOS` zeroes slots `k=1..K-1` using `eff_valid` (`HighResBoundaryStem`, `PromptPatchEmbed`, `anchor_tok.encode_multiobj`, `corr_delta`, `MidTrunkDualCorrBlockV3`, `MemQualityHead` clamping `pred_iou=0.0` & `pred_occ=-10.0` with zero grad, `DiscMFTriton`, `ObjPtrCrossAttnMid`, `TrunkMaskFeedbackV2`, `S8RecMemBlock`), and `HybridHyenaFAVOS.forward` exports `out["valid_objects"] = eff_valid` (`models.py:21111`).
  3. However, `train_vos.py:9728` passes `crit_extra["valid_objects"] = batch.valid_objects` instead of `out.get("valid_objects", batch.valid_objects)`.
  4. `VOSMultiObjLossQ4` therefore treats dropped slots `k=1, 2` as active valid objects, computing full `(K+1)`-way CE, sibling competition margin `L_compete`, binary `VOSLossQ4` (OHEM BCE, Lovasz, Tversky, Boundary Tversky, `corr_aux`), `pred_iou`, and `pred_occ` on unprompted slots!
- **Minimal Fix (`train_vos.py:9727-9728`):**
  ```python
  eff_valid_loss = out.get("valid_objects") if out.get("valid_objects") is not None else batch.valid_objects
  if criterion_accepts_valid_objects and eff_valid_loss is not None:
      crit_extra["valid_objects"] = eff_valid_loss
  ```

---

### 3. `[CARBON-P0-3]` `g10b_8` (`K=3`): `p_mid[:, 1:]`, `alpha_k[:, :, 1:]`, and Both `aux_mask_logits` Collapse Identically Across All `K=3` Objects

- **Exact Locations:**
  - [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L18624-L18677) (`MidTrunkDualCorrBlockV3.forward`)
  - [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L17999-L18008) (`SelfBootstrappedMultiFrameBank.forward`)
  - [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L18851-L18855) (`alpha_k` spatial aggregation)
  - [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L11144-L11154) (`SimpleFPNSkipDecoder` `aux_heads`)
  - [loss_kernels_q4.py](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L12930-L12938) (`VOSMultiObjLossQ4` `aux_bk`)
- **Control Flow & CPU Reproduction:**
  1. In `MidTrunkDualCorrBlockV3.forward` (`models.py:18639`), `x_norm_bk = x_norm.unsqueeze(1).expand(B, K, T, Hp, Wp, D).reshape(BK, T, Hp, Wp, D)` expands the shared RGB trunk `x_norm` **without `id_emb_mid` conditioning** (`id_emb_mid` is only added at `L18849`, after `mf_bank`).
  2. `SelfBootstrappedMultiFrameBank.forward` (`L17999`) computes `mid_mask_logits = self.mid_mask_head(x_norm_bk).squeeze(-1)` (`nn.Linear(d_in, 1)`) solely from `x_norm_bk` and sets `p_mid[:, 1:] = sigmoid(mid_mask_logits)[:, 1:]`. Even with all zero-initialized weights randomized, CPU repro confirms **`max|aux[0][:, :, 0] - aux[0][:, :, 1]| == 0.00000000`** and **`max|p_mid_k[:, 0, 1:] - p_mid_k[:, 1, 1:]| == 0.00000000`**.
  3. On frames `t = 1..T-1`, this causes:
     - Every mid-trunk memory consumer (`mf_bank` causal prototypes, `motion_gate`, `MemQualityHead`, `DiscMFTriton`, `ObjPtrCrossAttnMid`, `TrunkMaskFeedbackV2`) to receive the exact same `p_mid_k` mask across all 3 objects;
     - `alpha_k = w_k / w_k.sum(dim=1)` (`L18854`) to collapse identically to uniform `1 / K_active` at every pixel `(h, w)`, disabling foreground-weighted spatial routing of `delta_x_bk + id_emb_mid` back into the shared trunk;
     - Both `aux[0]` (`mid_mask_logits`) and `aux[1]` (`self.aux_heads[0](tap2_pm).expand(B, T, K, Hp, Wp)` at `L11145-11148`) to be supervised against `K=3` mutually exclusive binary masks `y_0, y_1, y_2` inside `VOSMultiObjLossQ4`, whose Bayes-optimal target on foreground object pixels is `1 / K_active = 1/3` (`logit = -0.693 < 0`, i.e. background!).
- **Minimal Zero-New-Parameter Fix (`100%` no-op on `g10b_1..7` where `is_mo=False`, `id_emb_mid=None`):**
  1. **Mid-trunk conditioning (`models.py:18637-18644` & `17999`):** Note that a purely additive shift `x_norm + e_k` under linear `mid_mask_head` (`w^T (x_norm + e_k) + b`) would only add a spatially constant scalar offset `w^T e_k` rather than an object-specific spatial query direction. Instead, when `id_emb_mid is not None` (which holds for both `K=3` train and `K=1` eval on `mo_idbank`, preserving exact train/eval distribution parity!), apply multiplicative + additive FiLM `x_norm_k = x_norm.unsqueeze(1) * (1.0 + id_emb_mid[:, :, None, None, None, :]) + id_emb_mid[:, :, None, None, None, :]` (giving each slot `k` its own orthogonal spatial query vector `w * (1 + e_k)`) plus bilinear inner product `(x_norm.unsqueeze(1) * id_emb_mid[:, :, None, None, None, :]).sum(-1)` on `mid_mask_logits`.
  2. **Decoder `aux_heads` (`models.py:11144-11154`):** When `is_mo`, evaluate `self.aux_heads[0]` on `f16` (`models.py:10866`, shape `(BK*T, dec_dim, Hp, Wp)`, which already has `mo_id_film(id_emb_dec)` and `mo_mid_to_dec(mid_readout_k)` applied) rather than unconditioned `tap2_pm.expand(B, T, K, Hp, Wp)`.

---

### 4. `[CARBON-P1-1]` `g10b_7_slimb_discmf_ptr_mq` (`K=1`): Unsupervised `MemQualityHead` (`pred_iou`, `pred_occ`)

- **Exact Locations:**
  - [models.py](file:///home/catid/second/src/second_opt/vos/models.py#L6849-L6863) (`slimb_hprefp8_discmf_ptr_mq`), [L21106-L21109](file:///home/catid/second/src/second_opt/vos/models.py#L21106-L21109)
  - [hier_rec_mem_triton.py](file:///home/catid/second/src/second_opt/vos/hier_rec_mem_triton.py#L2404-L2419) (`MemQualityHead.forward`)
  - [loss_kernels_q4.py](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L13016-L13055) (`VOSMultiObjLossQ4` Term 4)
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L7771) & [L9726-L9734](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9726-L9734)
- **Control Flow & Impact:**
  - `MemQualityHead` forms `q_score = (pred_iou * sigmoid(pred_occ)).clamp(0.0, 1.0)` and compares it directly against ground-truth-calibrated constants: neutral pivot `0.5` in `write_scale = (1.0 + gate_s * (q_score - 0.5)).clamp(0.1, 1.5)` and hard skip threshold `eff_thresh = 0.35 * gate_s` (`qual_ok = q_score >= eff_thresh`) gating `DiscMFTriton` and `ObjPtrCrossAttnMid` writes.
  - Supervision for `pred_iou` and `pred_occ` exists exclusively in `VOSMultiObjLossQ4` (`multi_obj_k > 1`). On `K=1` `g10b_7`, `out["pred_iou"]` and `out["pred_occ"]` are dropped in `train_vos.py:9726-9734`, leaving `pred_iou` and `pred_occ` unsupervised and uncalibrated relative to `0.5` and `0.35 * gate_s`.
- **Minimal Fix:**
  - In `train_vos.py` right after `loss, loss_metrics = criterion(...)` (`~L9815`), when `(not use_mo_step) and (out.get("pred_iou") is not None or out.get("pred_occ") is not None)`, compute the exact `K=1` Smooth-L1 (`0.20`, `beta=0.1`) IoU loss vs detached binary/soft mask IoU on `t=1..T-1` visible valid frames and Focal-BCE + Brier (`0.25`, `gamma=1.5`, `brier_w=0.25`) visibility loss vs per-frame GT foreground presence, and add it to `loss`.

---

### 5. `[CARBON-P1-2]` Three `--resume-from-fork` Schedule, Prefetcher, and OKLS-RF Parity Bugs

- **Exact Locations:** [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L7964), [L9117](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9117), [L9205](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9205), [L9256-L9276](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9256-L9276), [L9294](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9294), [L9374](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9374), [L9436](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9436), [L9462](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9462), [L9526](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9526).
- **Details & Minimal Fixes:**
  1. **Stale `256^2` prefetcher queue on `512^2` resume (`L7964, 9205, 9436`):** Either advance `cur_stage_idx` / `prefetcher.set_target_hw(...)` *before* `warmup_prefetcher_pre_barrier(prefetcher)` when `start_step > 0`, or flush `_gpu_queue` at `L9436` whenever `cur_target_hw != prev_target_hw` in addition to `cur_target_t != prev_target_t`.
  2. **Missed `do_scalar_sched_update` on first resumed step (`L9294, 9374, 9462`):** Change `L9294` from `is_stage_entry_step = step <= 2` to `is_stage_entry_step = (step <= 2) or (step == start_step + 1)` so `distractor_loss_weight`, `aux_weight`, `ohem_top_frac`, and `corr_aux_weight` update immediately on the first resumed step even when `step % 4 != 0`.
  3. **Restore `cur_okls_rf` from `fork_meta` (`L9117, 9256-9276`):** Read `fork_meta.get("cur_okls_rf")` on resume and apply `opt_obj.set_refresh_freq(cur_okls_rf)` before Step `start_step + 1`.

---

### 6. `P2` & `P3` Findings

- **`[CARBON-P2-1]` `g10b_8` Preset Alignment (`models.py:3377-3433`, `gen10b_full.json:336-360`):**
  - `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8` leaves `fast_2tap_slim_s2=False`, `fast_2tap_d2=0` (`64` + extra `s=2` ConvNeXtBlock), `use_gluon_nvfp4_fwd=False`, `nvfp4_save_hpre_fp8=False`, and `asym_kv_min_hw=24`, whereas `g10b_1..7` all build on `slimb_hprefp8`. Adding a `slimb_hprefp8_mo_idbank_k3_2048_l8` preset (or aligning those flags) ensures `g10b_8` vs `g10b_1` is an unconfounded `K=3` vs `K=1` comparison under the 600s step budget.
- **`[CARBON-P2-2]` `b1_mo_paste` Ignore/Distractor Bit Clearing (`vos_aug_triton.py:2042-2048`):**
  - In `_vos_aug_overlay_warp_kernel`, when `(ov_fl & _C_OV_FLAG_IS_MO_PASTE) != 0` and `dm_center != 0`, clear `ign_bit` (if `HAS_IGN`) and `dist_bit` (if `WRITE_DIST`), matching lines `2051-2057`, so opaque pasted donor foreground objects are not masked out by underlying base-clip ignore regions.
- **`[CARBON-P2-3]` Non-Triton Prefetcher Fallback for `multi_obj_k > 1` (`data.py:4000-4006, 4093-4225`):**
  - Guard `multi_obj_k > 1` when `not use_triton_path` (either raise a clear `NotImplementedError` requiring `triton` CUDA backend for `multi_obj_k > 1` or slice `masks_p_g[:, 0]` / unpack per-`k`).
- **`[CARBON-P3-1]` Standalone `_NVFP4GluonReLU2MLPFn` Kill-Switch Sync (`nvfp4_mlp_gluon_sm103.py:1145, 1153`):**
  - Wire `_fwd_col_sr(use_bwd_sr)` into standalone `_NVFP4GluonReLU2MLPFn` to match production `nvfp4_mlp.py:2513-2796`.
- **`[CARBON-P3-2]` Study Summary Extraction (`scripts/run_vos_study.py:890-1088`):**
  - Extract `final_ema_eval_v3_*`, `final_ema_ms640_*`, and `shadow_soup_best_jf` in `extract_run_metrics()` so top-level `<study>_summary.json` includes Eval-v3, MS-640, and shadow-soup metrics.

---

## Subsystems Audited & Cleared (Zero Bugs Found)

- **`src/second_opt/vos/model_soup.py`:** FP64 weighted accumulation, strict key-set equality check, floating-point vs integer buffer handling.
- **`src/second_opt/vos/hier_rec_mem_triton.py`:**
  - `MemQualityHead` leaky STE (`L2413-2416`): forward `relu(tanh(g)) >= 0`, backward slope `1.0` (`g >= 0`) / `0.25 * sech^2(g)` (`g < 0`), continuous value `0` and right-derivative `1` at `g=0`.
  - `DiscMFTriton` (`_discmf_causal_scan_fwd/bwd_kernel`): `t=0` readout zeroed, causal scan updates `w_cur` strictly after reading frame `t`, backward matches forward readout/write recurrence.
  - `ObjPtrCrossAttnMid`: strict `t_k < t_q` causal mask (`L2085`), safe all-masked fallback (`~any_valid` -> `0.0` readout).
  - `S8RecMemBlock` (`_s8_glm_scan_fwd/bwd_kernel`): causal `M_cur`/`Z_cur` + permanent `M_0`/`Z_0` scan, split write/read reverse pass with exact `inv_dc` / `raw_dc > 1e-4` clamp derivative.
- **`src/second_opt/vos/loss_kernels_q4.py` (`VOSMultiObjLossQ4` & `_prepare_mo_corr_aux`):**
  - `K=3` per-object `triton_anchor_bwd_warp` (`p_bwd`), `valid_bk` masking before `F.interpolate(..., mode="area")`, `1 / sqrt(K_active)` clip scaling (`sw_bk`), and zero-gradient masking on padded slots (`vk == 0`) in `_vos_q4_mo_ce_fwd/bwd_kernel`.
- **`src/second_opt/vos/hyena_nd.py`:**
  - Pipelined `_q3_dw2d_qkv_3stream_conv_kernel` (`NS=4` rolling 3-row stencil, exact 180°-rotated `SIGN=-1` adjoint) and `_q3_dw2d_qkv_dw_nobarrier_kernel` (`NS=3`, exact `max(0, -dh) .. min(H, H - dh)` bounds, zero race conditions).
- **`src/second_opt/vos/nvfp4_mlp_gluon_sm103.py`, `nvfp4_mlp.py`, `nvfp4_qkv.py`:**
  - `_e4m3_ceil_scale` / `_e4m3_ceil` / `_ceil_e4m3_torch`: monotone RN-cast + `1`-ULP bump (`< 0x7E` NaN guard, `0 -> 0`, subnormal-safe), `USE_SR_COL` (`seed ^ 0x5A5A5A5A`) included in all `_fast_triton_launch` cache keys, `do_not_specialize=("sr_seed",)`, single-rotation `_is_checkpoint_recomputing()` guard on `amax_ring`.
- **`src/second_opt/vos/attention_3d.py`:**
  - `AsymKV` `parent_gather` forward & collision-free inverse-map (`(p_flat, (hy%S)*S + (hx%S)) -> k_flat`) zero-atomic backward (`L4146-4233`), `S15` `dS` delayed amax ring rotation & `reset_s15_amax_ring` clearing.
- **`src/second_opt/optimizers/{okls.py, muon.py, it_cancels.py}` & `src/second_opt/distributed.py`:**
  - `_guarded_refresh_commit_` + `_okls_guarded_copy_kernel` (`vector_norm` finiteness check rejecting NaN/Inf slices without host syncs), deferred `_pending_refresh_freq` synchronization with `bg_staggered_refresh`, `SplitPhaseShardingPlan` `send_buf` zeroed tail padding + `all_covered` verification, and stream-keyed `(tag, dev_idx, stream_id, dtype, shape)` caches in `it_cancels.py`.
- **`src/second_opt/vos/{gdn2.py, fp8_linear.py, corr_kernels.py, metrics.py, regional_compile.py}`:**
  - `GDN2` `_apply_occ_freeze` (`t=0` pinned `g_vis[:, 0] == 1.0`, `DDP(static_graph)` zero-anchor), `FP8Linear` RCEIL `e8m0` `SWIZZLE_32_4_4` dual-axis quantizer & on-the-fly weight quantization, DAVIS `J&F` empty-GT/empty-pred (`1.0` / `0.0`) invariants, and `eval_eager_guard` cache snapshot/restore.


---

## Stage-0 Pass-4 Lane-A Final Sign-Off Audit (`2026-12-04`)

### 1. Pass-3 Fix Verification Summary (All 19 Pass-3 Fixes Verified on Primary Paths)
- **CPU Pytest:** `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_stage0_croissattn_fixes.py` -> `20 passed, 67 skipped`.
- **Dedicated CPU + `TRITON_INTERPRET=1` + 2-Rank Gloo DDP Verification (`pass4_lane_a_audit.py` Part I):**
  - All 6 `#1394` fixes verified: main-tensor void-`255.0` & `NaN` isolation across `VOSLoss` / `VOSLossQ4` / `VOSLossQ4Gen20D`, Seam-2 `_is_effective_grad_enabled()` + pre-`.to()`/`.contiguous()` `.requires_grad` under `checkpoint(use_reentrant=True)`, `0` `.item()` calls across `VOSLossQ4` & `VOSLossQ4Gen20D` S4/lightweight/`T=1` fallbacks, PointRend `padding_mode="border"` on `ignore_pixel_mask`, ordered `second_opt::nvfp4_advance_gpu_sr_seed_v1` across all 5 `rotate_ring=False` / `delayed=False` / Wave-6 sites, and public `EffectType.ORDERED` across all 14 custom ops.
  - All 13 Astra Pass-3 fixes verified: 2-rank Gloo DDP 58-elem uniform 16-head `ValueError` + compiled lockstep, `AllPairsAnchorCostVolume` (v1) masked `p_fwd`, GMoE CPU zero-gate `dgate` finiteness, `compute_flicker_loss` `occ_logits` `torch.where`, `qkv_branch` checkpoint pinning, early-stop `(tid, gid, id(hooks[0]))` replay cursor reset, unbounded reentrant stack search (`80` frames), `gluon_w1_direct` replay, `Q16` 16-ch Hadamard RHT, and cold CUDA Graph `init_history=False`.

### 2. Remaining / Newly Uncovered Pass-4 Lane-A Bugs (`3 P0 / 2 P1` — All Reproduced Live on CPU)

#### `[BUG P0 #1]` Hyena Seam-2 (`src/second_opt/vos/hyena_nd.py:6991-7000, 7072-7144, 7268-7319, 7637-7694, 8806` & `src/second_opt/vos/sm103_speedups/hyena_a_to_h_and_seam_fusions.py:2364-2418, 2528, 3085`) — Upstream BF16/FP32/MXFP8 & `T>32` Seam-2 Causal `NaN` / Zero-`dy` Bwd Leaks + Unchecked `kern_t` `64x` OOB GPU Read / CPU `RuntimeError`
- **Trigger & Mechanism:**
  1. **Standard BF16/FP32 & MXFP8 Seam-2 CUDA backward (`hyena_nd.py:7093, 7137-7141`):** Worker A patched `_q3_conv1d_t_bhl_fwd/bwd_nosp_kernel` and `_g1_crms_from_ypre_kernel` / `_g1_outer_gate_from_ypre_bwd_kernel`, but missed `_q3_crms_blh_kernel` (`y * dy` without `dy != 0.0`) and `_q3_outer_gate_1pass_bwd_kernel` (`dy * y_hat` and `(dy * ow - y_hat * cr) * rs` without `dy != 0.0` / `cr != 0.0`). When future frame `T-1` has `NaN` and `dy[:, -1] == 0.0`, `crms[-1] = NaN`, `dow` (`out_norm_w.grad`) becomes `NaN` across the whole layer, and `dh_tot = NaN` poisons all causal prefix frames `0..T-2` in `_q3_conv1d_t_bhl_bwd_nosp_kernel`.
  2. **`T > 32` long-video eval / CPU fallback (`hyena_nd.py:7278-7319`):** `_q3_post_fft_ref_fwd` / `_q3_post_fft_ref_bwd` still use `torch.matmul(M_c, hf)`, where `0.0 * NaN = NaN` leaks future-frame `NaN` into all causal prefix frames `0..T-2` in forward and backward.
  3. **Unchecked `kern_t` shape -> `64x` OOB GPU read & Pass-3 CPU crash (`hyena_nd.py:6991-7000`, `hyena_a_to_h_and_seam_fusions.py:2367, 2379, 3085`, `tests/test_stage0_croissattn_fixes.py:2936`):** `TemporalKernel1D` emits `[Bk, C_k, KT]` with `Bk in {1, B}`. Neither module validates `kern_t.shape` (or normalizes PyTorch depthwise `[C, 1, KT]`). In `test_pass3_short_fused_seam2_causal_prefix_and_zero_dy_bwd_isolation` (`tests/test_stage0_croissattn_fixes.py:2936`), `B=1, C=64, k_t=(64, 1, 8)` sets `Bk=64, FILM_BATCHED=True`, causing `_q3_dM_to_dkt_kernel[(KT, C_k, Bk=64)]` to read `dM_ptr` up to float index `262,143` (`>1 MB`) on a `4,096`-float (`16 KB`) buffer on CUDA, and crashing `_conv1d_t_strict_fwd` on CPU/`T>32` (`Bk == B or B == 1` is `True` when `B == 1`, so `repeat_interleave(64, dim=1)` produces `(64, 64, T)` and crashes at `.view(1, 64, 1, 1)`).
- **Minimal Fix:** Mirror the `dy != 0.0` / `cr != 0.0` `tl.where` guards in `_q3_crms_blh_kernel` and `_q3_outer_gate_1pass_bwd_kernel`; replace `torch.matmul(M_c, ...)` in `_q3_post_fft_ref_fwd` / `_q3_post_fft_ref_bwd` with strict lag-loop `_conv1d_t_strict_fwd` / `_conv1d_t_strict_bwd` + `torch.where(dy != 0, ...)`; validate `kern_t.ndim == 3 and kern_t.shape[0] in (1, B) and C % kern_t.shape[1] == 0` (or canonicalize `[C, 1, KT]` when `Bk == C != B` and `C_k == 1` ONLY if intended, and fix `tests/test_stage0_croissattn_fixes.py:2936` to `(1, C, T)` and `_conv1d_t_strict_fwd/bwd` condition to `Bk == B` instead of `Bk == B or B == 1`).

#### `[BUG P0 #2]` `VOSLoss` (`src/second_opt/vos/metrics.py:2875-2926, 2952, 3085, 3100, 3124, 3139, 3159, 3176, 3538-3553, 3615-3637`) — Unsanitized `aux_mask_logits` & `pass1_mask_logits_s4` Poison `total_loss` to `NaN` on 100%-Ignored Cells or Padded Frames
- **Trigger & Mechanism:**
  1. `_mask_loss_v2` (`metrics.py:2952`) computes `zero = logits.sum() * 0.0` **before** `pix_act` masking at line `2967`. When `aux_mask_logits` (`aux_native_res=True`) or `pass1_mask_logits_s4` contains `NaN`/`Inf` inside a **100%-ignored cell** (`ign_aux == 1.0`) or **padded frame** (`valid_frame_mask == 0`), `lightweight=True` sets `loss_lovasz = zero = NaN` (`3102`), and `self.lovasz_weight * loss_lovasz` (`3186`) poisons `total_loss` to `NaN`!
  2. `_mask_loss_single_scale` (`2875-2926`, `loss_version="v1"`) has no `pix_act` pre-masking on `logits`/`targets`, `3617` upsamples `pass1_mask_logits_s4` with raw `F.interpolate(..., mode="bilinear")` instead of `_mask_weighted_bilinear_resize`, and `_mask_loss_v2` (`3085, 3100, 3124, 3139, 3159, 3176`) multiplies `frame_* * vis_fw` / `fw` / `emp_fw` without `torch.where(...)`.
- **Minimal Fix:** Compute `zero = logits.reshape(-1)[:0].sum() * 0.0` (0-element slice, Graph-safe & `NaN`-proof) or compute `zero` *after* `pix_act` sanitization; pre-mask `aux_prop` & `p1_prop` on `ign == 1` / `vf == 0`, use `_mask_weighted_bilinear_resize` at `3546` & `3617`, add `pix_act` sanitization to `_mask_loss_single_scale`, and wrap `frame_* * vis_fw` / `fw` / `emp_fw` in `torch.where(w > 0, ..., torch.zeros_like(...))`.

#### `[BUG P0 #3]` `VOSMultiObjLossQ4` (`src/second_opt/vos/loss_kernels_q4.py:12184-12247, 12298-12380, 12503-12572, 12707-12716, 13080-13086, 13240-13251, 13450-13473`) — Live `K=3` Multi-Object Loss Leaks Void-`255.0` & `NaN` Across `corr_aux`, `vos_q4_mo_ce`, and `MemQualityHead`
- **Trigger & Mechanism:**
  1. **Void-`255.0` / `NaN` leak into `K > 1` `corr_aux` (`13080-13086`):** `_prepare_mo_corr_aux` downsamples `targets_bk.float() * valid_f` via `mode="area"` without masking `ignore_pixel_mask` or `valid_frame_mask`, corrupting `p_bwd` (`diff = 0.0286` for `255.0`, `loss = NaN` for `NaN`).
  2. **`zero` anchor & unmasked upsample (`13240-13251`):** `logits_5d.reshape(-1)[:1].sum().float() * 0.0` (`[:1]` instead of `[:0]`) poisons `total_loss` if index `0` is `NaN`/`Inf` on a padded/ignored pixel; `13242` runs raw bilinear `F.interpolate` before `ignore_pixel_mask` masking.
  3. **`vos_q4_mo_ce` padded-frame & ignored-pixel `NaN` (`12185-12244, 12298-12380, 12503-12572, 12707-12716`):** Non-finite `ignore_pixel_mask` is not sanitized (`NaN >= 0.5` is `False`), `lk`/`yk` are loaded unmasked on ignored pixels & padded frames (`vf == 0`), `(ce_fw * (ce_sum / valid_cnt)).sum()` evaluates `0.0 * NaN = NaN` on padded frames (`ce_fw == 0`), and CPU `logsumexp` leaks `NaN` into `d_logits` on ignored pixels.
  4. **Term 4 `MemQualityHead` (`13450-13473`):** `(iou_elem * vis_w).sum()` and `(occ_elem * base_w_btk).sum()` lack `torch.where(vis_w > 0, ...)` / `torch.where(base_w_btk > 0, ...)`, producing `NaN` when `pred_iou` / `pred_occ` is `NaN`/`Inf` on a padded object slot (`valid_objects == False`), padded frame (`vf == 0`), or occluded frame (`pres_btk == False`).
- **Minimal Fix:** Sanitize `ignore_pixel_mask` (`~(ign < 0.5)`) and pre-mask `logits_5d` / `targets_5d` across `valid_objects`, `valid_frame_mask`, and `ignore_pixel_mask` before upsampling, `_prepare_mo_corr_aux` (using `_downsample_gt_valid_area`), and `vos_q4_mo_ce`; use `[:0].sum()` for `zero`; mask `lk`/`yk` by `(ign == 0) & (vf > 0) & vk` inside `_vos_q4_mo_ce_fwd/bwd_kernel` + CPU ref with `tl.where(ce_fw > 0, ...)`; and sanitize `pred_iou` / `pred_occ` with `torch.where(vis_w > 0, ...)` / `torch.where(base_w_btk > 0, ...)` before `smooth_l1_loss` / `binary_cross_entropy_with_logits`.

#### `[BUG P1 #1]` `VOSLossQ4` & `VOSLossQ4Gen20D` S4 / Lightweight Invisible-Frame & Padded-Frame `NaN` Leaks (`src/second_opt/vos/loss_kernels_q4.py:3907-3918, 4145-4151, 4301-4351, 4403-4444, 4525-4585, 6364-6394` & `src/second_opt/vos/loss_kernels_q4_gen20d.py:2399-2420, 2587-2607, 3498-3501, 3587-3629, 4334-4337, 4455-4510`)
- **Trigger & Mechanism:**
  1. `VOSLossQ4`: `_q4_s4_unc_pass1_fwd_kernel`, `_q4_s4_emp_pass2_kernel`, and `_q4_s4_unc_pass1_bwd_kernel` never check `valid_frame_mask` (`vf_ptr`) when `HAS_IGN == False` (and never gate `pv_unc` by `vf_f > 0`); `_q4_s4_final_reduce_kernel` (`4301-4350, 4403-4443`) and `_ref_pixel_core_fwd` (`6364-6394`) lack `fw > 0` / `vis_fw > 0` / `vis_u > 0` `tl.where`/`torch.where` guards; and `_q4_s4_unc_pass1_bwd_kernel` (`4555, 4582`) uses `c_tp != 0.0` / `c_u == 0.0` which pass `NaN` coeffs through onto invisible/padded frames.
  2. `VOSLossQ4Gen20D`: Pass-3 guarded `vis_fw > 0` / `vis_u > 0` ONLY in the `MULTI_PASS_F = False` (`N_frames <= 1024`) branches of `_g20d_lw_final_reduce_kernel` and `_g20d_s4_final_reduce_kernel`, leaving `MULTI_PASS_F = True` (`N_frames > 1024`, lines `3587-3629` & `4455-4510`) unguarded (`losses2 = [nan, nan]`), AND in both single-pass and multi-pass (`2400-2420, 2588-2607, 3499-3501, 4335-4337, 4470-4473`) `-(den - num) * inv_d2` evaluates `NaN * 0.0 = NaN`, storing literal `NaN`s into `coeffs` / `lw_coeffs` / `s4_coeffs`!
- **Minimal Fix:** Gate `pv` and `pv_unc` by `vf_f > 0.0` in `_q4_s4_*` even when `HAS_IGN == False`; add `fw > 0` / `vis_fw > 0` / `vis_u > 0` `where` guards to `_q4_s4_final_reduce_kernel`, `_ref_pixel_core_fwd`, and the `MULTI_PASS_F = True` branches of `_g20d_lw_final_reduce_kernel` & `_g20d_s4_final_reduce_kernel`; and wrap all `cb + 1..3` Tversky coeff stores in `tl.where(inv_d2 != 0.0, ..., 0.0)`.

#### `[BUG P1 #2]` Pass-3 Regression — `AllPairsAnchorCostVolumeV2` + `compute_corr_aux_loss` Silently Drops Dustbin Sink & Kills `dustbin_cos.grad` Whenever `ignore_pixel_mask` Is Passed (`src/second_opt/vos/models.py:17251-17255, 17336-17342` & `src/second_opt/vos/metrics.py:1674-1695`)
- **Trigger & Mechanism:** `AllPairsAnchorCostVolumeV2` (`use_dustbin=True` by default) appends `dust_col` (`self.dustbin_cos * scale`) to compute `(B, T, N, N+1)` `p_fwd`, but saves `"sim": sim` of shape `(B, T, N, N)` (**without** `dust_col`) in `out["corr_aux"]`. Worker A's Pass-3 edit (`if p_fwd is None or ignore_pixel_mask is not None:` at `metrics.py:1674`) discards `p_fwd` whenever `ignore_pixel_mask` is passed (even an **all-zero** `ignore_pixel_mask`!), sees `sim.shape[-1] == N` (`has_dust == False`), and recomputes `p_fwd` without the dustbin sink — shifting `corr_aux_loss` (`1.637466 -> 1.594950` on an all-zero `ignore_pixel_mask`!) and disconnecting `dustbin_cos.grad` (`0.5432 -> None`).
- **Minimal Fix:** In `AllPairsAnchorCostVolumeV2.forward` (`src/second_opt/vos/models.py:17338`), store `"sim": sim_ext` (`torch.cat([sim, dust_col], dim=-1)` when `z_dust is not None` else `sim`) in `out["corr_aux"]` — `compute_corr_aux_loss` (`metrics.py:1676, 1697`) already supports `sim.shape[-1] == N + 1` (`has_dust = True`) and preserves exact dustbin probabilities and `dustbin_cos.grad`!


---

## Stage-0 Pass-5 Lane-A Final Sign-Off Audit (`2026-12-04`)

### 1. Pass-4 Fix Verification Summary (All 15 Pass-4 Fixes Verified on Primary Paths)
- **CPU Pytest:** `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_stage0_croissattn_fixes.py` -> `20 passed, 88 skipped`.
- **Dedicated CPU + `TRITON_INTERPRET=1` + 2-Rank Gloo DDP Verification (`pass5_lane_a_audit.py` Part I):**
  - All 5 `#1405` fixes verified: `_validate_q3_kern_t` / `_validate_hyena_kern_t` (`Bk in (1, B)`), `_q3_crms_blh_kernel` + `_q3_outer_gate_1pass_bwd_kernel` + `_q3_post_fft_ref_{fwd,bwd}` causal `NaN` & zero-`dy` bwd isolation, `VOSLoss` (`v1`/`v2`) `[:0].sum()` + `sw > 0` + `_mask_weighted_bilinear_resize` (`src_ign_5d`), `VOSMultiObjLossQ4(K=3)` `corr_aux` void-`255.0`/`NaN` isolation + `pred_iou`/`pred_occ` + padded-frame `NaN` isolation, `VOSLossQ4` & `VOSLossQ4Gen20D` S4 (`MULTI_PASS_F=True` `T=1026`) invisible/padded-frame `NaN` isolation, and `AllPairsAnchorCostVolumeV2` `(N+1)` dustbin `sim` + `dustbin_cos.grad` preservation.
  - All 10 Astra Pass-4 fixes verified: 2-rank Gloo DDP `torch.compile(fullgraph=True)` vs eager `[17, 16]` & `[16, 17]` uniform `ValueError` via ordered `second_opt::check_ddp_aux_overflow_v1`, fractional `ign=0.75` (`v_pix=0.25`) in `compute_flicker_loss`, nested `2x2` reentrant/non-reentrant `checkpoint` bit-exact `x_c` replay via `_get_checkpoint_scopes()`, `_TapeMergeNVFP4MLPFn` replay, partial Gluon override protection, cold CUDA Graph `SITE_DH` rejection, standalone `nvfp4_single_load_quant_delayed` SR advance, and `_combine_kernel` zero-gate `NaN` isolation.

### 2. Remaining Pass-5 Lane-A Blockers (`1 P0 / 1 P1` — All Reproduced Live on CPU + `TRITON_INTERPRET=1`)

#### `[BUG P0 #1]` `VOSLossQ4` Main/LW CUDA Kernels (`src/second_opt/vos/loss_kernels_q4.py:2246-2431, 2520-2815, 2960-2976, 3745-3754, 11303-11329, 13412-13416`) & `VOSLossQ4Gen20D` `_g20d_pixel_bwd_fused_kernel` (`src/second_opt/vos/loss_kernels_q4_gen20d.py:2892`) — Padded-Frame/Slot `occ_logits`, `sample_weights == 0`, and Invisible-Frame `NaN`s Still Poison `total_loss` & Gradients
- **Trigger & Live CPU/`TRITON_INTERPRET=1` Repro:**
  1. **`occ_logits` `NaN` on padded frame (`vf == 0`) or padded object slot (`valid_objects == False` in `VOSMultiObjLossQ4(K=3)`):** `_q4_reduce_losses8_kernel` (`loss_kernels_q4.py:2310, 2327, 2400, 2415`) loads `occ_sub_ptr` unmasked (`mask=m` instead of `mask=m & (fw_occ > 0.0)`) and evaluates `bce_o * fw_occ = NaN * 0.0 = NaN` (`tot_loss = nan`), while `_q4_bwd_prep_scalars_kernel` (`2582, 2604, 2754, 2772`) writes `d_occ = [-0.0944, nan]`.
  2. **`VOSLossQ4` main pixel core & lightweight bwd on `sample_weights == 0` (`vf == 1`) or invisible valid frames (`vis_fw == 0`):** Pass-4 hardened `VOSLoss` (`test_pass4_vos_loss_zero_sample_weight_nan_isolation` only tested `VOSLoss`!), `_g20d_final_loss_reduce_kernel`, `_g20d_bwd_prep_scalars_kernel`, `_q4_{lw,s4}_final_reduce_kernel`, and CPU `_ref_pixel_core_{fwd,bwd}`, **but missed `_q4_reduce_losses8_kernel` (`2246-2431`), `_q4_bwd_prep_scalars_kernel` (`2520-2815`), `_q4_pixel_bwd_fused_kernel` (`2960-2976`), and `_q4_lw_bwd_kernel` (`3745-3754`)**, producing `tot_loss = nan`, `d_logits = nan`, and `d_aux = nan`!
  3. **`VOSLossQ4Gen20D` `_g20d_pixel_bwd_fused_kernel` (`loss_kernels_q4_gen20d.py:2892`):** Line `2892` (`dz += tl.where(pv_eff > 0.0, (p * (1.0 - p)) * dp, 0.0)`) is placed *outside* both `if (tl.abs(c_tp) + ...) > 0.0:` blocks (`2881, 2890`). On any zero-weight sample (`sw == 0, vf == 1` -> `pv_eff == 1.0`) or invisible valid frame (`vis_fw == 0, vf == 1`) with `z == NaN`, `p = sigmoid(NaN) = NaN` and `dp = 0.0`, so `(p * (1 - p)) * dp = NaN * 0.0 = NaN` poisons `d_logits` (`mask_logits.grad`) to `NaN`!
- **Minimal Fix:**
  1. In `loss_kernels_q4.py`: mirror `_g20d_final_loss_reduce_kernel` / `_g20d_bwd_prep_scalars_kernel` `fw > 0` / `vis_fw > 0` / `emp_fw > 0` / `m_occ = m & (fw_occ > 0.0)` / `inv_nz` guards in `_q4_reduce_losses8_kernel` (both `MULTI_PASS_F=False` & `True`) and `_q4_bwd_prep_scalars_kernel` (both `MULTI_PASS_F=False` & `True`), and gate `(p * (1 - p)) * dp` by `dp != 0.0` (or `if (tl.abs(c_tp) + ...) > 0.0`) in `_q4_pixel_bwd_fused_kernel` (`2960-2976`) and `_q4_lw_bwd_kernel` (`3745-3754`).
  2. In `loss_kernels_q4_gen20d.py:2892`: change `dz += tl.where(pv_eff > 0.0, (p * (1.0 - p)) * dp, 0.0)` to `dz += tl.where((pv_eff > 0.0) & (dp != 0.0), (p * (1.0 - p)) * dp, 0.0)`.

#### `[BUG P1 #1]` NVFP4 `NEED_COL` `Q16` RHT Shared-Block16 Zero-Grad `NaN` Sanitization Missed in Fused QKV, BHLD `out_proj`, Fused RMSNorm+MLP (`w6` / `AttnRes`), and Gluon (`src/second_opt/vos/nvfp4_qkv.py:659, 682, 886, 912, 1227, 1253, 2139-2141`, `src/second_opt/vos/nvfp4_mlp.py:1483, 1503, 1655, 2416-2418`, `src/second_opt/vos/nvfp4_mlp_gluon_sm103.py:193-196`)
- **Trigger & Live CPU Repro:** Pass-4 (`P4 #8`) sanitized non-finite tokens before `NEED_COL` `Q16` RHT rotation in `_g1_rms_scale_nvfp4_rht_128x128_kernel` (`hyena_a_to_h_and_seam_fusions.py:698, 731`), `_nvfp4_single_load_128x128_kernel` (`nvfp4_mlp.py:1198, 1227`), and `_nvfp4_single_load_pytorch_impl` (`nvfp4_mlp.py:844`), **but missed all remaining `NEED_COL` `Q16` RHT quantizers**:
  - `fused_add_rmsnorm_shared_qkv_nvfp4`: `_wave7_rmsnorm_nvfp4_128x128_kernel` (`nvfp4_qkv.py:659, 682`) & PyTorch ref (`2139-2141`) -> at `M=8` with `x[:, -1] = NaN, dy[:, -1] = 0`, `|dWq|_max` collapses from **`12.5625 -> 0.0000`**!
  - `fused_add_rmsnorm_nvfp4_relu2_mlp` / `_TapeMergeNVFP4MLPFn`: `_rmsnorm_nvfp4_single_load_128x128_kernel` (`nvfp4_mlp.py:1483, 1503`), `_fused_rmsnorm_nvfp4_dual_kernel` (`1655`), & PyTorch ref (`2416-2418`) -> `|dW1|_max` collapses from **`50.0000 -> 0.0000`**!
  - `_wave7_nvfp4_batched3_128x128_kernel` (`nvfp4_qkv.py:886, 912`), `_wave7_nvfp4_bhld_single_load_128x128_kernel` (`nvfp4_qkv.py:1227, 1253`, Attention `out_proj` `dWo` — also breaking CUDA-vs-CPU parity since CPU calls `_nvfp4_single_load_pytorch_impl`!), and `_quant_and_store_128x64_nw8` (`nvfp4_mlp_gluon_sm103.py:193-196`).
- **Minimal Fix:** Zero non-finite elements (`tl.where(tl.abs(vt_f) <= 3.4028234663852886e38, vt_f, 0.0)` / `gl.where` / `torch.where(torch.isfinite(yt), yt, 0.0)`) immediately before `Q16` RHT rotation on every `NEED_COL` path (`nvfp4_qkv.py:659, 682, 886, 912, 1227, 1253, 2140`, `nvfp4_mlp.py:1483, 1503, 1655, 2417`, and `nvfp4_mlp_gluon_sm103.py:194` when quantizing `col` tiles).


---

## Stage-0 Pass-6 Lane-A Final Sign-Off Audit (`2026-12-04`)

### 1. Pass-5 Fix Verification Summary (All 6 Pass-5 Micro-Fixes Verified End-to-End)
- **CPU Pytest Suites (`CUDA_VISIBLE_DEVICES=""`):**
  - `tests/test_stage0_croissattn_fixes.py`: `20 passed, 97 skipped`.
  - `tests/test_attnres_triton.py`: `59 passed, 22 skipped`.
- **Dedicated CPU + `TRITON_INTERPRET=1` + 2-Rank Gloo DDP Verification (`pass6_lane_a_audit.py`):**
  1. **Native-Res & Multi-Object Source-Grid Ignore Preservation (`metrics.py:3332-3356, 3549-3608, 3664-3684`, `loss_kernels_q4.py:9192, 9220, 11313-11338, 11476-11535, 11869, 12024, 13389-13483, 13582`, `loss_kernels_q4_gen20d.py:8966, 9004, 10140-10158, 10235-10299`):** Verified `9x9` aux + `9x9` ignore -> `4x4` targets (`aux_native_res=True` & `False`, including 2-rank DDP `aux_pack` sync) and `VOSMultiObjLossQ4(K=3)` `4x4` aux + `4x4` ignore -> `9x9` targets (`aux_native_res=True` & `False`, plus padded object slot `NaN`) isolate `val in {+1.0, -100.0, NaN}` bit-identically with zero gradient leak.
  2. **Zero-Weight `occ_logits`, `sample_weights == 0`, Padded-Frame (`vf == 0`), and Invisible-Frame (`vis_fw == 0`) `NaN` Isolation (`metrics.py:3358-3368, 3476-3496, 3512-3521`, `loss_kernels_q4.py:2248-2433, 2521-2842, 3005, 3784, 4599, 6387-6514`, `loss_kernels_q4_gen20d.py:2892, 3797, 4677`):** Re-ran all Pass-5 `P0 #1` repros on `VOSLoss` (`v1`/`v2`), `VOSLossQ4`, `VOSMultiObjLossQ4(K=3)`, `VOSLossQ4Gen20D`, and direct `TRITON_INTERPRET=1` launches of `_q4_reduce_losses8_kernel` (`MULTI_PASS_F=False` & `True` `BLOCK_F=256`), `_q4_pixel_bwd_fused_kernel`, `_q4_lw_bwd_kernel`, and `_g20d_pixel_bwd_fused_kernel` — `total_loss`, `d_logits`, and `d_occ` are 100% finite and zero on masked samples/frames/slots.
  3. **NVFP4 `NEED_COL` `Q16` RHT Non-Finite Zero-Grad Token Sanitization (`nvfp4_qkv.py:660, 689, 899, 931, 1252, 1284, 2176`, `nvfp4_mlp.py:1484, 1510, 1667, 2434`, `nvfp4_mlp_gluon_sm103.py:194-197`):** Re-ran Pass-5 `P1 #1` end-to-end `M=8` shared-block16 repros (`fused_add_rmsnorm_shared_qkv_nvfp4` `dWq` & `fused_add_rmsnorm_nvfp4_relu2_mlp` `dW1`) plus direct `TRITON_INTERPRET=1` launches of `_wave7_rmsnorm_nvfp4_128x128_kernel`, `_rmsnorm_nvfp4_single_load_128x128_kernel`, `_fused_rmsnorm_nvfp4_dual_kernel`, `_wave7_nvfp4_batched3_128x128_kernel`, and `_wave7_nvfp4_bhld_single_load_128x128_kernel` — bit-exact `q_col` and `s_col` bytes vs clean zero token.
  4. **`AttnResSession.phase2_merge_mlp` + `_TapeMergeNVFP4MLPFn` Effective Grad & Reentrant Checkpoint Parity (`attnres_triton.py:4537-4545, 5471`):** Verified `torch.no_grad()` leaves `amax_ring` untouched and `checkpoint(..., use_reentrant=True)` on intermediate activations replays bit-identical `h2_col_t` and forward outputs across pass-1 and recompute.
  5. **DDP 16-Head Aux Overflow Post-Collective `local_overflow` & Capture Peer-Poison (`loss_kernels_q4_gen20d.py:8671-8689, 10144-10200, 10535-10543`):** Verified post-collective `local_overflow=True` `ValueError`, capture-safe `total_loss -> NaN` poison on peer overflow, and 2-rank Gloo DDP `torch.compile(fullgraph=True)` vs eager lockstep `[17, 16]` & `[16, 17]` uniform `ValueError`.
  6. **Direct Gluon MLP Fallback SR Seed Hygiene (`nvfp4_mlp_gluon_sm103.py:1186, 1191, 1196, 1260, 1322, 1356`):** Verified all 6 internal `_nvfp4_single_load_delayed_v1` calls pass `advance_sr_seed=False` so SR seed advances once per ring rotation.

### 2. Final Verdict
- **Remaining Blockers:** `0 P0 / 0 P1`.
- **Verdict:** **PASS (`0 P0 / 0 P1`)**.


---

## Stage-0 Pass-7 Lane-A Final Delta Audit (`2026-12-04`)

### 1. Pass-7 Verification Summary
- **CPU Pytest (`CUDA_VISIBLE_DEVICES=""`):** `tests/test_stage0_croissattn_fixes.py` -> `20 passed, 101 skipped`.
- **Verified Clean (`0` bugs):**
  1. **DDP 16-Head Aux Overflow Capture-Safe Ordering (`loss_kernels_q4_gen20d.py:8695-8708, 10242-10250, 10589-10596`):** Moving `if ovf.is_cuda and torch.cuda.is_current_stream_capturing(): return` ahead of `local_overflow` preserves identical `[3, 3, 58]` collectives across 2-rank capture without stranding peers and poisons `total_loss -> NaN` on replay, while non-capturing eager and `torch.compile(fullgraph=True)` uniformly raise post-collective `ValueError` on `[17, 16]` / `[16, 17]`.
  2. **Zero-Spill `_q4_s4_unc_pass1_bwd_kernel` Live-Range Trim (`loss_kernels_q4.py:4554-4659`):** Verified under `TRITON_INTERPRET=1` (`OHEM + Tversky + Empty + Unc`) that `NaN` in `p1` and `ul` at ignored cells (`ign_s4 == 1.0`) or zero-weight/padded frames (`vf == 0` / `s4_coeffs == 0`) produces bit-identical finite `d_p1` and `d_ul` (`0.0` on masked cells/frames).
  3. **S4 `ign_src_clean` When `mask_logits.shape == target_masks.shape` & `VOSMultiObjLossQ4(K=3)` (`metrics.py:2426-2505, 3664-3735`, `loss_kernels_q4.py:8259-8336, 8537-8612, 13469-13629`, `loss_kernels_q4_gen20d.py:7516-7640, 7914-8013, 10202-10236`):** Verified `can_triton` safely routes `(h4, w4) != (h_full, w_full)` source-grid ignore masks away from `_q4_s4_downsample_kernel` OOB indexing and matches `VOSLoss` + 2-rank DDP denominator sync whenever `mask_logits.shape == target_masks.shape`.

### 2. Verified Regression Found in Pass-7 (`1 P0 / 0 P1`)

#### `[P0 #1]` `VOSLossQ4` & `VOSLossQ4Gen20D` S4 `ign_src_prop` Drops `ign_eff` Target Masking When `mask_logits.shape != target_masks.shape`, Causing `NaN` Loss/Gradients and `VOSLoss` Parity Divergence
- **Locations:**
  - `src/second_opt/vos/loss_kernels_q4.py:11364-11370` & `11756-11828` (feeding `8285-8290` / `8556-8561`)
  - `src/second_opt/vos/loss_kernels_q4_gen20d.py:9739-9745` & `10154-10171, 10441-10505` (feeding `7534-7554` / `7936-7953`)
- **Trigger & Root Cause:**
  When `mask_logits`, `pass1_mask_logits_s4`, `unc_logits`, and `ignore_pixel_mask` share a source grid `(Hs, Ws) != (Ht, Wt)` (reproduced on **both** `9x9 -> 4x4` with valid `(0, 4)` and `16x16 -> 4x4` with valid `(0, 0)`), `VOSLoss._mask_weighted_bilinear_resize` marks target cells whose 4 bilinear source neighbors are ignored as `ign_eff == 1.0` (`(0, 2)` on `9x9 -> 4x4`; `(0, 0)` on `16x16 -> 4x4`), even though `F.interpolate(ign_src, size=(Ht, Wt), mode="nearest")` samples `(0, 4)` / `(0, 0)` as `0.0` (valid).
  - `VOSLoss.forward` (`metrics.py:3369`) and `VOSMultiObjLossQ4._forward_multiobj_fp32` (`loss_kernels_q4.py:13472`) immediately mask `targets` by `ign_full < 1.0` (`ign_eff < 1.0`).
  - `VOSLossQ4._core_forward` and `VOSLossQ4Gen20D._core_forward` update `ign_full = ign_eff` on the `logits_in.shape != targets_in.shape` branch **without** masking `targets_in`. Pass-7 replaced `ign_prop` (`ign_eff`) in S4 calls with `ign_s4_p1 = ign_src_prop` / `ign_unc_mm = ign_src_clean`, so `_exec_s4_unc_pass1_{fwd,bwd}`, `_exec_g20d_s4_unc_pass1_{fwd,bwd}`, and `compute_uncertainty_loss` reconstruct `i_2d = F.interpolate(ign_src, size=(h, w), mode="nearest")` (`0.0 < 1.0`) and read unmasked `targets_in` at `ign_eff == 1.0` pixels.
- **Verified CPU Repro (`pass7_lane_a_audit.py`):**
  1. `target_masks[..., 0, 2] = NaN` on `9x9 -> 4x4` (or `[..., 0, 0] = NaN` on `16x16 -> 4x4`):
     - `VOSLoss(v2)`: `total_loss = 2.430301` (`2.781220`), `p1.grad` & `ul.grad` 100% finite.
     - `VOSLossQ4` & `VOSLossQ4Gen20D` (both eager and `torch.compile(fullgraph=True)`): **`loss_pass1_s4 = NaN`, `total_loss = NaN` (even when runtime `pass1_aux_weight=0.0` on mismatched `unc_logits` via `0.0 * NaN = NaN` at `loss_kernels_q4.py:11803` / `loss_kernels_q4_gen20d.py:10507`), and `p1.grad = NaN`**.
  2. Finite `target_masks[..., 0, 2] = 1.0` on `9x9 -> 4x4`:
     - `VOSLoss(v2)`: `loss_pass1_s4 = 1.245180, loss_unc = 0.076884` vs `VOSLossQ4` / `VOSLossQ4Gen20D`: `loss_pass1_s4 = 1.270986, loss_unc = 0.078755`.
- **Minimal 2-Line Cold-Path Fix (Zero Hot-Path / `404/404` `0/0/0 B` Impact):**
  Inside `if logits_in.shape != targets_in.shape:` -> `if ign_eff is not None:` in both `src/second_opt/vos/loss_kernels_q4.py:11368-11370` and `src/second_opt/vos/loss_kernels_q4_gen20d.py:9743-9745`, add:
  ```python
  if ign_eff is not None:
      ign_full = ign_eff
      targets_in = torch.where(ign_eff < 1.0, targets_in, torch.zeros_like(targets_in))
  ```

### 3. Final Verdict
- **Remaining Blockers:** `1 P0 / 0 P1`.
- **Verdict:** **BLOCKED (`1 P0 / 0 P1`)**.


---

## Stage-0 Pass-8 Lane-A Final Sign-Off (`2026-12-04`)

### 1. Pass-8 2-Line Cold-Path Fix Verification
- **Inspected Changes:**
  - `src/second_opt/vos/loss_kernels_q4.py:11370`: `targets_in = torch.where(ign_eff < 1.0, targets_in, torch.zeros_like(targets_in))` strictly inside `if logits_in.shape != targets_in.shape: ... if ign_eff is not None:` (zero overhead on the `logits_in.shape == targets_in.shape` `404/404` `0/0/0 B` hot path).
  - `src/second_opt/vos/loss_kernels_q4_gen20d.py:9745`: identical `targets_in = torch.where(ign_eff < 1.0, targets_in, torch.zeros_like(targets_in))` guard on `if ign_eff is not None:`.
  - `tests/test_stage0_croissattn_fixes.py:4647-4711`: `test_pass7_carbon_p0_s4_ign_eff_target_masking` (`(9, 4)` & `(16, 4)`, both finite `1.0` and `NaN` targets).
- **Verification Results (`CUDA_VISIBLE_DEVICES=""`):**
  1. `pytest -q tests/test_stage0_croissattn_fixes.py`: `22 passed, 101 skipped`.
  2. `pass8_lane_a_audit.py`: Verified `< 1e-5` forward + backward (`z.grad`, `p1.grad`, `ul.grad`) parity against `VOSLoss(v2)` across `(9, 4)`, `(16, 4)`, `(4, 9)`, `(4, 16)`, `VOSMultiObjLossQ4(K=3)`, mismatched `unc_logits` (`8x8`) with runtime `pass1_aux_weight=0.0`, `torch.compile(fullgraph=True)`, 2-rank Gloo DDP (`sync_ddp_denoms=True` + `[3, 3, 58]` capture/eager/compile overflow guards), and `TRITON_INTERPRET=1` `_q4_s4_unc_pass1_bwd_kernel` `NaN`/zero-frame isolation.

### 2. Final Verdict
- **Remaining Blockers:** `0 P0 / 0 P1`.
- **Verdict:** **PASS (`0 P0 / 0 P1`)**.


---

## Pre-Gen-24B Pass-1 Independent Audit: `walnut_fast_stack_v1` + `G16-B` Port (`2026-12-05`)

### 1. Audit Scope & Verification Suite (`CUDA_VISIBLE_DEVICES=""`)
- **Files Audited (`21/21` line-by-line, strictly independent — zero `docs/astra_*` reads):**
  - **4 Merged Stage-0 Modules:** `src/second_opt/vos/sm103_speedups/{__init__.py, gmoe_bf16_align128_bwd_dw.py, g8_gmoe_gather_opt.py, g5_elem_memcpy_fusions.py}`.
  - **3 Trainer / Study Runner / Test Files:** `src/second_opt/vos/train_vos.py`, `scripts/run_vos_study.py`, `tests/test_fast_stack_v1_port.py`.
  - **14 Newly Ported Modules (`src/second_opt/vos/sm103_speedups/`):** `g13_walnut_fast_stack_v1.py`, `g13_det_muon_zclip_sm103.py`, `g13_kernel_opt_sm103.py`, `g13_gmoe_fc1_gluon_sm103.py`, `g14_det_ddp_cpp_and_okls_sm103.py`, `g14_opt_step_sm103.py`, `g14_gmoe_bwd_sm103.py`, `g14_gmoe_wgrad_gather_v2_sm103.py`, `g16_muon_scratch_and_edm2_disk_archive.py`, `g9_fused_rmsnorm_quant_sm103.py`, `g11_kernel_opt_sm103.py`, `g11_sdpa_bprop_sm103.py`, `g12_kernel_opt_sm103.py`, `g12_hyena_prefft_gluon_sm103.py`.
- **Verification Harnesses Executed (`CUDA_VISIBLE_DEVICES=""`):**
  1. `pytest -q tests/test_fast_stack_v1_port.py`: `2 passed, 10 skipped`.
  2. **Offline `sm_103a` PTX + `ptxas-blackwell` Dual-Gate Spill Audit (`-O3` & `-lineinfo --regAllocOptLevel=2`):** Compiled **28/28** Gluon & Triton kernel specializations across `g9`, `g11`, `g12`, `g12_hyena_prefft`, `g13_det_norms` (`INTERLEAVED_NZ=True`), `g13_nvfp4_fc1` (`fm=1/2`, `fp8=False/True`), `g13_gmoe_fc1_gluon`, `g14_syrk_gluon` (`POLY=False/True`), `g14_bias_prop`, `g14_dau32_gluon`, `g14_wgrad_v2` (`gather_a=False/True`, `nm=1/2`), and merged `g5`/`g8` kernels -> **`28/28` passed with `0/0/0 B` stack/spill_stores/spill_loads**; manually verified all `ptx_barrier_scan` flags in Gluon warp-specialized kernels (`warp_specialize` dispatch & CTA-uniform `nfull` loop exits).
  3. **PTX Instruction Verification (`_nvfp4_fc1_g13_kernel`):** Confirmed `v64.to(gl.float8e4nv)` emits `cvt.rn.satfinite.e4m3x2.f32` (saturating `> 448.0` / `+Inf` to `448.0`) and `tma.store_wait(N)` emits `cp.async.bulk.wait_group.read N; bar.sync 0, 256` across all 8 epilogue warps before rewriting SMEM staging tiles.
  4. **Stage-0 + 18-Feature `walnut_fast_stack_v1` + `G16-B` Lifecycle & Zero-Residue Teardown:** Verified exact `train_vos.py` install order + `uninstall()` leaves `0` diff keys in `patch_surface_fingerprint(model)` and properly rebinds & restores `train_vos.register_bf16_zclip_comm_hook` via `sys.modules` alias walk.
  5. **`TRITON_INTERPRET=1` + 2-Rank Gloo DDP + `OKLSOptimizer` Zero-Init:** Verified `0*NaN` route masking (`_g8_combine_kernel`, `_g8_dswiglu_inplace_kernel` with `NaN` in both `dau` and `h` behind `gate == 0`), `_g14_bias_prop_kernel` parity, 2-rank Gloo DDP `verify_ddp_deterministic` positive & negative controls, `G16-B` real `OKLSOptimizer.step()` builder zero-init (`8` scratch allocations zeroed), and `G14-A` `zero_init_okls_staging_buffers` over `NaN`-poisoned `stag_bg_S_buf`.

---

### 2. Verified Findings (`0 P0 / 2 P1 / 0 P2`)

#### `[P1 #1]` `DiskBackedEDM2Archive._snap` / `load_date` Violates Its `train_vos._ema_fork_state` Round-Trip Contract (Drops `_last_edm2_step`, Drops `gmoe_buf_route_bias_frozen`, Drops Empty `[]` Shadow Keys, and Skips `ema._last_update_event` Sync)
- **Locations:** `src/second_opt/vos/sm103_speedups/g16_muon_scratch_and_edm2_disk_archive.py:660-682, 724-740` (vs `src/second_opt/vos/train_vos.py:2350-2360, 2374-2375, 2417, 2426-2458` and `src/second_opt/vos/ema_clip.py:1608-1627`).
- **Trigger & Root Cause:**
  `DiskBackedEDM2Archive` explicitly documents (`lines 31-37, 721`) that `load_date(di)["ema"]` produces a `train_vos._ema_fork_state`-layout dict feeding `train_vos._load_ema_fork_state(ema, d["ema"])`:
  1. **Missing `_last_edm2_step` (`line 673`):** `_snap` checks `("num_updates", "_num_updates", "_step", "step_count")`, none of which exist on Walnut's `PowerModelEMA` (`train_vos.py:451`) or `ShardedPowerModelEMA` (`ema_clip.py:1013`), which both track `_last_edm2_step` (`train_vos.py:2350, 2426`; read by `EDM2SnapshotArchive._resolve_ema_step` at `ema_clip.py:1601`). Reloading via `_load_ema_fork_state` leaves `ema._last_edm2_step == 0`.
  2. **Missing `gmoe_buf_route_bias_frozen` (`lines 677-681`):** `_snap` saves `gmoe_buf_shadows`, `gmoe_buf_swa_shadows`, and `gmoe_buf_last_swa_counts`, omitting `gmoe_buf_route_bias_frozen = bool(getattr(bs, "_route_bias_frozen", False))` (`train_vos.py:2359, 2453`). Reloading a post-freeze snapshot (`set_route_bias_frozen(True)`, `train_vos.py:14740`) into a fresh `_GMoEBufferShadow` silently resets `_route_bias_frozen` to `False` (unfreezing route-bias EMA updates).
  3. **Empty shadow list (`[]`) key loss (`lines 661-668, 730-734`):** When `ema.shadows[k] == []` or `ema.swa_shadows[k] == []` (e.g., an under-populated ZeRO-1 rank), `self._chunks([])` returns `[]`, so `_snap` writes zero shards for `k`, `load_date()` omits `k` from `ema["shadows"]`, and `_load_ema_fork_state` (`train_vos.py:2375`) raises `ValueError: fork EMA missing key shadows.<k>`.
  4. **Missing `ema._last_update_event` stream wait (`line 661`):** Unlike `EDM2SnapshotArchive._wait_ema_producer_stream` (`ema_clip.py:1608-1627`), `_snap` copies `ema.shadows` to CPU without waiting on `getattr(ema, "_last_update_event", None)` if `ema.update()` ran on a non-default CUDA stream.
- **Verified CPU Repro (`audit_fast_stack_v1_pass1.py` Check 5 & `audit_fast_stack_v1_ddp_and_opt.py` Archive Check):**
  - `ema.update(17)` + `buf_sh.set_route_bias_frozen(True)` -> `arc.snap(...)` -> `_load_ema_fork_state(ema2, arc.load_date(0)["ema"])` -> `ema2._last_edm2_step == 0` (expected `17`) and `buf_sh2._route_bias_frozen == False` (expected `True`).
  - `shadows={0.05: []}` -> `_load_ema_fork_state(ema_dst, arc.load_date(0)["ema"])` raises `ValueError: fork EMA missing key shadows.0.05`.
- **Minimal Fix:**
  1. Wait on `upd_ev = getattr(ema, "_last_update_event", None)` on the current CUDA stream before reading `ema.shadows` / `ema.swa_shadows`.
  2. Add `"_last_edm2_step"` to the counter tuple at `line 673`, add `meta["gmoe_buf_route_bias_frozen"] = bool(getattr(bs, "_route_bias_frozen", False))` at `line 681`, and store `"shadow_keys"` / `"swa_shadow_keys"` in `meta` so `load_date()` initializes empty lists via `setdefault(k, [])`.

---

#### `[P1 #2]` `g13_kernel_opt_sm103._select_bk_stages` Lacks Post-`bk_override` Validation, Causing Silent GEMM `K`-Tail Truncation (`K % bk_override != 0`) or GPU `mbarrier` Deadlock (`bk_override > K`)
- **Locations:** `src/second_opt/vos/sm103_speedups/g13_kernel_opt_sm103.py:568-587, 615-617, 740-742`.
- **Trigger & Root Cause:**
  `g13_nvfp4_gluon_w1_relu2_quant_fwd` (`line 615`) and `g13_nvfp4_gluon_da_drelu2_quant_bwd` (`line 740`) assert `K % 128 == 0` **before** calling `_select_bk_stages(K, bk_override, num_stages_override)`, and `_select_bk_stages` (`lines 577-587`) accepts arbitrary `bk_override` without checking `BK in (128, 256)` (or power-of-2 `>= 128`) and `K % BK == 0`:
  1. When `K = 384` (`K % 128 == 0`) and `bk_override = 256`: `_select_bk_stages(384, 256, None)` returns `(256, 1)` and `K_ITERS = K // BK = 1`, **silently dropping the trailing `128` columns of `K`** (`1/3` of the GEMM contraction) without raising.
  2. When `K = 256` and `bk_override = 512`: `_select_bk_stages(256, 512, None)` returns `(512, 1)` (`NS = max(1, min(NS, 0)) = 1`, `0 % 1 == 0`) and `K_ITERS = 256 // 512 = 0` -> `WAVES = 0` in `_g13_mma_consumer`, so the MMA warp never arrives on `acc_full_bars` while the epilogue warp blocks forever at `mbarrier.wait(acc_full_bars.index(0), 0)` (**permanent GPU hang**).
- **Verified CPU Repro:**
  `_select_bk_stages(384, 256, None) -> (256, 1)` (`K_ITERS = 1`); `_select_bk_stages(256, 512, None) -> (512, 1)` (`K_ITERS = 0`).
- **Minimal Fix:**
  In `_select_bk_stages` (`g13_kernel_opt_sm103.py:577-581`), validate `if BK not in (128, 256) or K % BK != 0: raise ValueError(f"Invalid BK={BK} for K={K}")` and `if num_stages_override is not None and int(num_stages_override) < 1: raise ValueError(...)`.

---

### 3. Pass-1 Final Verdict
- **Remaining Blockers:** `0 P0 / 2 P1`.
- **Verdict:** **FAIL (`0 P0 / 2 P1`)**.


---

## Pre-Gen-24B Pass-2 Independent Verification Audit: `walnut_fast_stack_v1` + `G16-B` Remediation (`2026-12-05`)

### 1. Audit Scope & Independent Verification Suite (`CUDA_VISIBLE_DEVICES=""`)
- **Strict Independence:** Conducted strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly blind (zero reads of `docs/astra_*`).
- **Remediated Files Audited Line-by-Line:**
  1. [g16_muon_scratch_and_edm2_disk_archive.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g16_muon_scratch_and_edm2_disk_archive.py#L486-L1068) (`_wait_ema_producer`, `_last_edm2_step` bool-safe int persistence, `gmoe_buf_route_bias_frozen`, empty `[]` shadow keys, flat chunking `> shard_bytes`, streaming 64 MiB SHA-256 `tensor_digest`, symlink/traversal guards, exclusive `flock` + per-rank `r{rank}.` namespaces).
  2. [g13_kernel_opt_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_kernel_opt_sm103.py#L458-L753) (`_select_bk_stages` strict `K` / `BK` / `num_stages` validation, `.detach().clone()` pass-1 snapshots for mutable `amax_override` & `sr_seed_override` on direct checkpoint replay, IEEE `(cta_max - cta_max) == 0.0` finite predicate).
  3. [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L102-L895), [g14_gmoe_bwd_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_bwd_sm103.py#L49-L459), and [g14_gmoe_wgrad_gather_v2_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_wgrad_gather_v2_sm103.py#L100-L460) (`gate == 0` healthy analytical `dgate` + non-finite `a_fwd` isolation + upstream `dout`/`dau` `NaN` propagation parity, `_CpuFp32MasterExpertFFNFn` exact FP32 `dW` & FP64 subnormal `gate` fallback, `_extract_presorted_route` bounds validation & rebuild, in-kernel `offs`/`src`/`tile_map` bounds clamping).
  4. [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L104-L226), [g8_gn_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gn_sm103.py#L37-L42), [g14_det_ddp_cpp_and_okls_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_det_ddp_cpp_and_okls_sm103.py#L172-L500), [g11_sdpa_bprop_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g11_sdpa_bprop_sm103.py#L135-L148), [g13_det_muon_zclip_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_det_muon_zclip_sm103.py#L865), and [g12_kernel_opt_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g12_kernel_opt_sm103.py#L107-L111).
  5. [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2841-L2968) (`10501, 13372-13608, 16183-16270`) and [run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py#L1412-L1416) (`1957-1965, 2748-2750`).
- **Verification Harnesses Executed (`CUDA_VISIBLE_DEVICES=""`):**
  1. **CPU Regression Suites:** `pytest -q tests/test_fast_stack_v1_port.py tests/test_vos_scripts.py tests/test_stage0_defaults_ema_hygiene.py` -> **`90 passed, 17 skipped, 0 failed`**.
  2. **Offline `sm_103a` PTX + `ptxas-blackwell` Dual-Gate Spill Audit (`-O3` & `-lineinfo --regAllocOptLevel=2`):** Compiled **124/124** modified kernel specializations (`_g8_dswiglu_inplace_kernel` `NF=1..4`, `_nvfp4_fc1_g13_kernel` `BK=128/256 × fm=1/2 × fp8=False/True`, `_g14_dau32_kernel`, `_g14_wgrad_kernel` `GATHER_A=False/True × NM=1..4`, `_g12_grms_bwd_kernel` full `G ∈ {1,2,4,8} × D ∈ {16..8192/G} × {bf16,fp16,fp32}` matrix, and `nvcc -arch=sm_103a --ptx` `g14a.KERNELS_SRC`) -> **`124/124` passed with `0/0/0 B` stack/spill_stores/spill_loads** under both `-O3` and `--regAllocOptLevel=2`.
  3. **`TRITON_INTERPRET=1` + CPU Functional Edge Cases (`audit_fast_stack_v1_pass2.py`):**
     - `_g8_dswiglu_inplace_kernel` (`NF=3`, `Fdim=384`): verified healthy `gate == 0` analytical `dgate != 0`, `h = NaN` isolation (`dgate == 0.0`), BF16 SwiGLU overflow (`h = 1e20 -> a_fwd = +Inf`) isolation (`dgate == 0.0`), upstream `dau = NaN` propagation into `dgate` with `dh == 0` & `aw == 0`, and sentinel `rows >= offs[E-1]` masking.
     - `_CpuFp32MasterExpertFFNFn`: verified exact FP32 `dW` witness (`1.2568359375`), FP64 subnormal `gate = 1e-40` forward/backward non-underflow (`y`, `dX`, `dW1`, `dW2` live at `~1e-40`), and BF16 `+Inf` `a_fwd` isolation on `gate == 0`.
     - `DiskBackedEDM2Archive`: verified `bool` `_last_edm2_step = True` rejection, empty `[]` `shadows` & `swa_shadows` round-trip, chunked SWA/model tensor reassembly + SHA-256 `verify()`, `/home` containment enforcement, symlink/traversal rejection, and multi-rank (`r0.`/`r1.`) isolation.
  4. **2-Rank Gloo DDP Fork Manifest Save/Resume:** Verified `mp.spawn(..., nprocs=2)` distributed `gens/<fork_gen_id>` + `fork_manifest.json` atomic commit and clean 2-rank `--resume-from-fork` reload.

---

### 2. Verification of Pass-1 Remediations
- **`[Pass-1 Carbon P1 #1]` (`DiskBackedEDM2Archive` EMA fork-state coherence):** **CLOSED.** `_wait_ema_producer`, `_last_edm2_step`, `gmoe_buf_route_bias_frozen`, and `_archive_shadow_keys` / `_archive_swa_shadow_keys` round-trip cleanly through `train_vos._load_ema_fork_state`.
- **`[Pass-1 Carbon P1 #2]` (`g13_kernel_opt_sm103._select_bk_stages` validation):** **CLOSED.** Strict `K > 0`, `K % 128 == 0`, `BK in (128, 256)`, `K % BK == 0`, and `num_stages >= 1` checks eliminate both `K`-tail truncation and `K_ITERS == 0` `mbarrier` deadlocks.
- **All 13 Peer Pass-1 P1s + 6 P2 Polishes (Items 1–5):** **CLOSED** with zero new `P0`/`P1` regressions and `0/0/0 B` register spills across all 124 audited `sm_103a` specializations.

---

### 3. Non-Blocking `[P2]` Observations (`0 P0 / 0 P1 / 2 P2`)
1. **`[P2 #1]` Non-default `DAU_PROD_FUSED` / `DAU_CUTLASS_BF16` & non-fast CUDA fallback check finiteness of `h` rather than BF16 `a_fwd` on `gate == 0` ([g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L629-L630), `653-654, 658-659`):**
   - While production `DAU_G8` (`_g8_dswiglu_chunk:116`) and `_act_bwd_exact_py:581` check `a_fwd` finiteness directly (catching extreme finite `h ~ 1e20` whose `silu(g) * u` overflows BF16 `> 3.39e38` to `+Inf` on an inactive `gate == 0` expert), lines `629, 653, 658` check `h_bad = ~torch.isfinite(h).all(dim=1)`. Non-blocking because Gen 24B runs `DAU_G8` (`_g8_dswiglu_chunk`).
2. **`[P2 #2]` CLI `--g8-trunk-bw --walnut-fast-stack-v1` without explicit `--g8-rmsnorm` & `g8_trunk_bw` process-hook teardown ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10534-L10542), `16250-16266`):**
   - When `--g8-trunk-bw` is passed without `--g8-rmsnorm` (CLI default `False`, though Gen 24A/24B specs set `g8_rmsnorm=true`), `patch_walnut_h4k4_g8_trunk_bw` runs before `apply_walnut_fast_stack_v1` with `norm2_impl="5b"` instead of `"g8"` (bit-identical output, minor perf difference), and `finally:` does not call `unpatch_walnut_h4k4_g8_trunk_bw(raw_model)` when `g8_trunk_bw_active` is `True` (benign pass-through gated by per-block `_g8b2_norm2_impl`).

---

### 4. Pass-2 Final Verdict
- **Remaining Blockers:** `0 P0 / 0 P1` (`2` non-blocking `P2` polish notes).
- **Verdict:** **PASS (`0 P0 / 0 P1`)**.


---

## Pre-Gen-24B Pass-3 Independent Final Verification Audit: `walnut_fast_stack_v1` + `G16-B` (`2026-12-05`)

### 1. Audit Scope & Independent Verification Suite (`CUDA_VISIBLE_DEVICES=""`)
- **Strict Independence:** Conducted strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly blind (zero reads of `docs/astra_*`).
- **Remediated Slices Audited Line-by-Line:**
  1. **Zero-Gate Post-`W2` Exact Isolation, Capture-Safe Width-Fallback, & CPU Autocast:** [gmoe_bf16_align128_bwd_dw.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/gmoe_bf16_align128_bwd_dw.py#L289-L444) (`_g4_zero_gate_exact_dgate_kernel`, `refine_zero_gate_dgate_`), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L603-L710) (`_gmm_rows_exact`, `refine_zero_gate_dgate_` across all fast/fallback branches, `_CpuFp32MasterExpertFFNFn` `autocast(enabled=False)` `880-946`), and [g14_gmoe_bwd_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_bwd_sm103.py#L441-L450) (`refine_zero_gate_dgate_` + `_trusted_order=True`).
  2. **Presorted Route Trust Token & G14 `order` Validation:** [fused_router_sort.py](file:///home/catid/second/src/second_opt/vos/gmoe/fused_router_sort.py#L1663-L1708) (`_ROUTE_TRUST_TOKEN` + 12-tuple `(token, id, _version, ..., E)` `_route_trust_sig`), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L788-L872) (`_extract_presorted_route` pre-narrowing `int64` bounds & bijection/expert-bucket verification), and [g14_gmoe_wgrad_gather_v2_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_wgrad_gather_v2_sm103.py#L107-L113) (`287, 426-447, 537-573`: host `_validate_order` permutation check + in-kernel `e_ok = (e_raw >= 0) & (e_raw < E)` bounds & store mask).
  3. **External Wrapper-Chain Detection & G11/G13/G14 Lifecycle Safety:** [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L185-L252) (`_g8_external` outermost `forward.__func__ is _g8_routed_experts_forward` check, `_g5_external` active-component validation), [g11_sdpa_bprop_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g11_sdpa_bprop_sm103.py#L135-L182) (`_RETIRED_BWD_PLANS` deferred `atexit` drain after `torch.cuda.synchronize()`), [g13_det_muon_zclip_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_det_muon_zclip_sm103.py#L849-L905) (`_invalidate_live_muon_cudagraphs()` + `torch.cuda.synchronize()` before `_BUFS.clear()`), and [g14_det_ddp_cpp_and_okls_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_det_ddp_cpp_and_okls_sm103.py#L450-L502) (`_EXT_BY_ARCH` capability-keyed extension cache).
  4. **Fork Pinned-Generation Resume, Lockstep Publication Broadcast, & Trainer Teardown:** [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2919-L3016) (`_pin_fork_manifest_for_resume` rank-0 broadcast, `9537-9565` early pre-load pinned to committed manifest generation, `13583-13613` `fork_manifest.json`-first commit + `pub_err` `broadcast_object_list`, `16331-16366` reverse-order unpatch of `g8_trunk_bw`, `g8_gn`, `g8_rmsnorm`, `g5_elem_fusions`).
  5. **`DiskBackedEDM2Archive` v3 Hardening:** [g16_muon_scratch_and_edm2_disk_archive.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g16_muon_scratch_and_edm2_disk_archive.py#L514-L1518) (`_SHARD_RE` / `_TMP_RE` strict ownership grammar preserving user `.pt` files, stable `.archive.lock` inode across `cleanup()`, multi-rank `commit_date` / `date{di}.commit.json` + distributed `snap` broadcast, `_chunk_bound_digest` binding `(logical_key, dtype, shape, part_idx, n_parts, elem_offset)` + streaming `full_digests` verification + `gbuf` / `gbuf_swa` chunking) and [test_fast_stack_v1_port.py](file:///home/catid/second/tests/test_fast_stack_v1_port.py#L1369-L1846).
- **Verification Harnesses Executed (`CUDA_VISIBLE_DEVICES=""`):**
  1. **CPU Pytest Suite:** `pytest -q tests/test_fast_stack_v1_port.py` -> **`15 passed, 19 skipped, 0 failed`**.
  2. **Offline `sm_103a` PTX + `ptxas-blackwell` Dual-Gate Spill Audit (`-O3` & `-lineinfo --regAllocOptLevel=2`):** Compiled **27/27** Pass-3 specializations (`_g4_zero_gate_exact_dgate_kernel` `ACT=0,1 × {bf16,fp16,fp32}` -> `46–63 regs, 0/0/0 B` spills; updated `_g14_wgrad_kernel` `NGW=2,4 × GATHER_A=False,True × NM=1..4` -> `168–255 regs, 0/0/0 B` spills; `_g14_dau32_kernel` -> `128 regs, 0/0/0 B`; `_g8_dswiglu_inplace_kernel` `NF=1..4` -> `64–94 regs, 0/0/0 B`) -> **`27/27` passed with `0/0/0 B` stack/spill_stores/spill_loads** under both gates.
  3. **`TRITON_INTERPRET=1` 9-Case Matrix on `_g4_zero_gate_exact_dgate_kernel` (`audit_fast_stack_v1_pass3.py`):** Verified non-multiple `Dout=48, Fdim=160` tails, active `gate != 0` early exit (untouched `dgate`), empty-expert `offs` skip (`offs=[2,2,5,7,8]` resolving `e_idx=2`), partial poisoned `W2` (1 `NaN` channel isolated, remaining 47 finite channels preserved matching `reference.py:52`), partial poisoned `W1` (1 `NaN` feature -> `0.0`), BF16 SwiGLU overflow (`1e20 * 1e20 -> +Inf` -> `0.0`), upstream `dout = NaN` propagation, OOB `src = -1` -> `0.0`, all-`NaN` `W2` -> `0.0`, and sentinel `r >= offs[E-1]` -> `0.0` (in both BF16 and exact `<1e-5` FP32).

---

### 2. Verification of Pass-2 Remediations & Previous P2s
- **All 14 Peer Pass-2 P1s + Both Carbon Pass-2 P2s:** **CLOSED** (`refine_zero_gate_dgate_` covers all `g8`/`g14`/CPU paths; `train_vos.py:16332-16364` unpatches `g8_trunk_bw` and `g5_elem_fusions`). Zero `P0` or `P1` issues remain.

---

### 3. Non-Blocking `[P2]` Observations (`0 P0 / 0 P1 / 2 P2`, Synthetic Direct-Caller Inputs Only)
1. **`[P2 #1]` `_extract_presorted_route` untrusted fallback rejects canonical sentinel `inv >= n_act` while permitting sentinel `inv` aliasing `[0, n_act)` when `idx` has sentinel `idx == E` ([g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L861-L864)):**
   - When `0 <= idx < E` (`n_act == r`, i.e., 100% of `VideoGroupedMoE` / `fused_grouped_topk_route` calls), `i64.index_select(0, perm) == pos` already enforces an exact bijection on `[0, r)`. Only when `idx` contains zero-expert sentinel `idx == E` (`n_act < r`) AND a caller supplies an untrusted `route` dict (without `_route_trust_sig`), `(i64[i64 >= 0] < n_act).all()` rejects canonical `_route_meta` (`inv[sentinel] in [n_act, r)`, falling back safely to rebuild) while accepting a crafted `inv` whose sentinel slots point into `[0, n_act)` (e.g., `idx=[[0,4],[1,4]], inv=[0,0,1,1]`). Replacing lines `861-863` with `ok_bi = ok_bi & (((i64 >= 0) & (i64 < n_act)) == ((flat_i >= 0) & (flat_i < e))).all()` (and allowing `i64 >= 0` when `n_act == 0` at line `869` since `offs[-1] == 0` masks all slots) makes sentinel bijection exact in both directions.
2. **`[P2 #2]` `_g5_external` non-GMoE `SwiGLUMLP` branch treats `g1_no_materialize == -1` as truthy (`bool(-1) == True`) ([g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L231-L238)):**
   - On GMoE models (`if gmoe_mods:`, i.e., all Walnut H4-K4 / Gen 24B models), `_g5_external` checks `tagged_r` and `g4_empty_expert_zero` directly. On a pure dense `SwiGLUMLP` model where `patch_walnut_h4k4_g5_elem_fusions(..., swiglu=False, router_cast=False, g4_empty_expert_zero=False, g1_no_materialize=False)` was pre-called, `g5_cfg["g1_no_materialize"]` is `-1` (`g5_elem_memcpy_fusions.py:909`), making `bool(g5_cfg.get("g1_no_materialize", 0))` evaluate to `True` instead of `int(g5_cfg.get("g1_no_materialize", 0)) > 0`.

---

### 4. Pass-3 Final Verdict
- **Remaining Blockers:** `0 P0 / 0 P1` (`2` synthetic-input `P2` notes; `0` impact on Gen 24B / `train_vos.py`).
- **Verdict:** **PASS (`0 P0 / 0 P1`)**.


---

## Pre-Gen-24B Pass-4 Independent Final Confirmation Audit: `walnut_fast_stack_v1` + `G16-B` (`2026-12-05`)

### 1. Audit Scope & Independent Verification Suite (`CUDA_VISIBLE_DEVICES=""`)
- **Strict Independence:** Conducted strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly blind (zero reads of `docs/astra_*`).
- **Remediated Slices Audited Line-by-Line:**
  1. **Post-Cast Zero-Gate Finiteness, `OUT_FP64`, & Public G4/G8-v1 Backward Wiring:** [gmoe_bf16_align128_bwd_dw.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/gmoe_bf16_align128_bwd_dw.py#L258-L477) (`_gather2` & `_zero_gate_rows_` `gate_r` shape/contiguity checks, `_g4_zero_gate_exact_dgate_kernel` post-cast `oz_cast = oz.to(dout_ptr.dtype.element_ty)` finiteness before channel dot + `OUT_FP64` + bit-exact preservation of healthy `cur_dg`, `617` G4 `_bwd_impl` wiring) and [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L383) (G8 v1 `_bwd_impl` wiring).
  2. **`torch.inference_mode()` Router Safety, One-Shot `_INTERNAL_FRESH_ROUTE_TOKEN`, & Exact Sentinel Bijection:** [fused_router_sort.py](file:///home/catid/second/src/second_opt/vos/gmoe/fused_router_sort.py#L1663-L1695) (zero `._version` accesses), [layers.py](file:///home/catid/second/src/second_opt/vos/gmoe/layers.py#L42-L44) (`905-916`: `_internal_fresh_route_token`), and [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L789-L879) (immediate `route.pop("_internal_fresh_route_token", None)` one-shot consumption + exact `(live_inv == live_idx).all() & ((~live_idx) == (i64 == -1)).all()` bijection).
  3. **G14 `NGW` / `gate_r` Guards, `_EXTERNAL_SHADOW_CONFLICTS`, `CautiousAdamW` + Muon CG Invalidation, & `py::module_local()`:** [g14_gmoe_wgrad_gather_v2_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_wgrad_gather_v2_sm103.py#L451-L585), [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L229-L242) (`557-625`), [g13_det_muon_zclip_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_det_muon_zclip_sm103.py#L849-L934), and [g14_det_ddp_cpp_and_okls_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_det_ddp_cpp_and_okls_sm103.py#L427).
  4. **Lockstep Collective Fork Staging & Legacy Inode/SHA-256 Pin:** [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2919-L3135) (`_fork_sync_errors` `all_gather_object` across `mkdir` + `staging`, `broadcast_object_list` across `publication`, `_pin_fork_manifest_for_resume` legacy `(dev, ino, size, mtime_ns, sha256)` pin & concurrent-upgrade detection; `13724-13737`).
  5. **`DiskBackedEDM2Archive` v2 `dir_fd`-Pinned I/O, Immutable Attempt Manifests, & Destination-Bound Digests:** [g16_muon_scratch_and_edm2_disk_archive.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g16_muon_scratch_and_edm2_disk_archive.py#L520-L2117) (`_open_verified_archive_dir` component-by-component `O_DIRECTORY | O_NOFOLLOW` + `/proc/self/fd` check, `dir_fd`-relative I/O & `flock`, immutable `date{di}.{attempt}.manifest.json` + SHA-256 commit pin, `_tensor_bound_digest` / `_chunk_bound_digest` destination binding + `consumed_full_keys == set(full_digests.keys())`, canonical `_INT` regex, legacy refusal, lockstep DDP error sync) and [test_fast_stack_v1_port.py](file:///home/catid/second/tests/test_fast_stack_v1_port.py#L1864-L2489).
- **Verification Harnesses Executed (`CUDA_VISIBLE_DEVICES=""`):**
  1. **CPU Pytest Suite:** `pytest -q tests/test_fast_stack_v1_port.py` -> **`19 passed, 25 skipped, 0 failed`**.
  2. **Offline `sm_103a` PTX + `ptxas-blackwell` Dual-Gate Spill Audit (`-O3` & `-lineinfo --regAllocOptLevel=2`):** Compiled all **24/24** `_g4_zero_gate_exact_dgate_kernel` specializations (`ACT ∈ {0, 1} × dt ∈ {bf16, fp16, fp32} × {(fp32, False), (bf16, False), (fp64, False), (fp64, True)}`) -> **`24/24` passed (`48–64 regs`, `0/0/0 B` stack/spill_stores/spill_loads)** under both gates, with `cvt.rn.bf16.f32` confirmed in `sm_103a` PTX.
  3. **`TRITON_INTERPRET=1` + `torch.inference_mode()` Verification (`audit_fast_stack_v1_pass4.py`):** Verified post-cast low-precision overflow (`65536.0` finite in FP32 -> `+Inf` in FP16 -> `dgate == 0.0`), bit-exact `cur_dg` preservation on healthy finite `gate == 0` rows, `OUT_FP64=True` partial `W2` `NaN` channel isolation, `._version`-free `VideoGroupedMoE` + `apply_walnut_fast_stack_v1` + `fused_grouped_topk_route(compute_sort=True)` execution under `torch.inference_mode()`, and one-shot `_internal_fresh_route_token` pop-on-consumption.

---

### 2. Verification of Pass-3 Remediations & Previous P2s
- **All 20 Pass-3 Remediations (including both Carbon Pass-3 P2s):** **CLOSED** with `0 P0 / 0 P1 / 0 P2` remaining.

---

### 3. Pass-4 Final Verdict
- **Remaining Blockers:** `0 P0 / 0 P1 / 0 P2`.
- **Verdict:** **PASS (`0 P0 / 0 P1`)**.


---

## Pre-Gen-24B Pass-5 Independent Final Confirmation Audit: `walnut_fast_stack_v1` + `G16-B` (`2026-12-05`)

### 1. Audit Scope & Independent Verification Suite (`CUDA_VISIBLE_DEVICES=""`)
- **Strict Independence:** Conducted strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly blind (zero reads of `docs/astra_*` or peer Pass-5 board posts prior to recording this report).
- **Remediated Slices Audited Line-by-Line:**
  1. **Optimizer, DDP Hook, & Patch Lifetime:**
     - [g16_muon_scratch_and_edm2_disk_archive.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g16_muon_scratch_and_edm2_disk_archive.py#L376-L388): `zero_init_muon_scratch_buffers` invalidates `cached_g_ptrs = ()` (and `cached_p_ptrs = ()`) in lockstep whenever `g_ptrs_dev` on `_PaddedSuperBucket` or `_OrientationSlice` is zeroed, forcing live `p.grad.data_ptr()` refresh before the next kernel launch or CUDAGraph replay while leaving `p_ptrs_dev` untouched.
     - [g14_det_ddp_cpp_and_okls_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_det_ddp_cpp_and_okls_sm103.py#L728-L744): `zero_init_okls_staging_buffers` skips any `_DimBucket` (`dim_buckets` + `matrix_buckets.{left_bucket,right_bucket}`) with `stag_bg_pending is not None`, preserving both queued (`launched=False`) post-replay `stag_bg_S_buf` covariance snapshots and in-flight (`launched=True`) refreshes.
     - [g13_det_muon_zclip_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_det_muon_zclip_sm103.py#L609-L620): `G13DetBF16ZClipHookState.reset_step()` unconditionally clears `self._bsq` and resets `self.max_bucket_idx = -1` even when `_dirty_gpu_accum` was already cleared by finalization, preventing stale overflow-bucket sums across rebucketing.
     - [g12_kernel_opt_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g12_kernel_opt_sm103.py#L397-L565): Per-module `weakref` + `mod_refs` refcounting on `VideoGroupedMoE` (`_router_logits`) and `_G12PadKLinear` preserves live patches on model A when model B is uninstalled.
     - [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L210-L305) & [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10843-L10862): `_g5_external` and `_g8_trunk_bw_external` reject 0-active or `router_cast_fork=False` preinstalls, and `train_vos.py` defers `g8_trunk_bw` installation to `apply_walnut_fast_stack_v1` (`router_cast_fork=True`) when `--walnut-fast-stack-v1` is active.
  2. **Expert Numerics, Kernels, & `ptxas-blackwell` Dual-Gate Spill Audit:**
     - [gmoe_bf16_align128_bwd_dw.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/gmoe_bf16_align128_bwd_dw.py#L165-L668) (`800-808`) & [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L117-L119) (`433-436`, `530-715`, `955-975`): FMA-proof `(x == x) & (tl.abs(x) < float("inf"))` compiles to IEEE `setp.nan.f32` + exponent-bit checks in `sm_103a` PTX, `0.0 * dy_v` emits explicit `mul.f32 ..., 0f00000000` (propagating `NaN` on upstream `NaN`/`Inf` `dout`), `refine_zero_gate_dgate_` keeps forward projection in forward precision (`proj_dt`) while promoting only the sanitized dot product (`acc_dt`), `_g4_gmm_rows_fp64_kernel` provides capture-safe FP64 `dAu`, `_refine_dgate_for_upstream_bwd` covers non-BF16 G4/G8-v1 backwards, and 16B alignment checks guard `F.grouped_mm`.
     - [g14_gmoe_wgrad_gather_v2_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_wgrad_gather_v2_sm103.py#L518-L620), [g13_gmoe_fc1_gluon_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_gmoe_fc1_gluon_sm103.py#L78-L97) (`196-205`, `366-406`), and [g14_opt_step_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py#L307-L341): `1 <= LA <= IDXST` validation, `_validate_tile_map` + one-shot `_TLS.trusted_tm` identity handoff + strict `[0, min(offs[e], R))` clamping, and exact FP32 symmetric fallback for tail/ineligible shapes in `g14_batched_syrk_bf16` / `g14_batched_ns_poly_from_A`.
  3. **Checkpoint Fork Pinning & `DiskBackedEDM2Archive` Integrity:**
     - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2919-L3007) (`13841-13848`) & [test_stage0_defaults_ema_hygiene.py](file:///home/catid/second/tests/test_stage0_defaults_ema_hygiene.py#L1954-L2000): `_open_and_verify_pinned_legacy_file` + `_load_pinned_fork_blobs` open once with `O_RDONLY | O_NOFOLLOW | O_CLOEXEC`, validate `S_ISREG` and `os.fstat(fd)` against the early pin on the same descriptor, and pass the open file object to `torch.load(..., map_location="cpu", weights_only=True)` (zero TOCTOU, zero GPU VRAM spike).
     - [g16_muon_scratch_and_edm2_disk_archive.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g16_muon_scratch_and_edm2_disk_archive.py#L651-L2383): Lexical `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` walk from `/` in `_open_verified_archive_dir` (zero `Path.resolve()` race) + `/proc/self/fd` `/home/` check, two-pass `recover()` preserving all surviving shards/manifests of incomplete commits in `corrupt_dates`, `ema_meta` `file_sha256` + `non_tensor_state` key-collision rejection, `commit_date()` incomplete multi-rank retry rejection, `date{di}.reserve` (`O_CREAT | O_EXCL`) reservation, distributed `load_date()` commit broadcast pin, in-memory `self.manifests` update after distributed commit, and rank-0-only `overwrite=True` enforcement.
- **Verification Harnesses Executed (`CUDA_VISIBLE_DEVICES=""`):**
  1. **CPU Pytest Suites:** `pytest -q tests/test_fast_stack_v1_port.py tests/test_stage0_defaults_ema_hygiene.py tests/test_vos_scripts.py` -> **`103 passed, 28 skipped, 0 failed`** (`23 passed, 27 skipped` in `test_fast_stack_v1_port.py`).
  2. **Offline `sm_103a` PTX + `ptxas-blackwell` Dual-Gate Spill Audit (`-O3` & `-lineinfo --regAllocOptLevel=2`):** Compiled **85/85** specializations (`16` `_g4_gmm_rows_fp64_kernel`, `48` `_g4_zero_gate_exact_dgate_kernel` across `ACT ∈ {0,1} × dt ∈ {bf16,fp16,fp32} × src ∈ {i32,i64} × OUT_FP64 ∈ {False,True}`, `4` `_g4_wgrad_fp32_kernel`, `4` `_g8_dswiglu_inplace_kernel`, `1` `_g13_gmoe_fc1_kernel`, `2` `_g14_syrk_kernel`, `1` `_g14_bias_prop_kernel`, `8` `_g14_wgrad_kernel`, `1` `_g14_dau32_kernel`) -> **`85/85` passed (`0/0/0 B` stack/spill_stores/spill_loads)** under both gates, with `setp.nan.f32`, `cvt.rn.bf16.f32`, and un-folded `mul.f32 ..., 0f00000000` verified directly in `sm_103a` PTX.
  3. **`TRITON_INTERPRET=1` + Runtime + `torch.inference_mode()` + 2-Rank Gloo DDP Suite (`audit_fast_stack_v1_pass5.py`):** Verified `_g4_gmm_rows_fp64_kernel` (`2^160` range, empty experts, sentinels, transposed `W2`), `_g4_zero_gate_exact_dgate_kernel` (upstream `NaN`/`Inf` propagation, `a_bad > 0` + `Inf` vs finite `dout`, `int64` `src`, OOB `src=-1`), `_g4_wgrad_fp32_kernel` (clamped out-of-range/non-monotone `offs`), `_g8_dswiglu_inplace_kernel`, live `MuonOptimizer` `cached_g_ptrs` reset, `OKLSOptimizer` `matrix_buckets` queued `stag_bg_pending` preservation, `G12` multi-model refcounting under `torch.inference_mode()`, legacy fork symlink/directory/late-create rejection, and 2-rank Gloo DDP `DiskBackedEDM2Archive` reservation + `recover()` `corrupt_dates=[0]` shard preservation.

---

### 2. Verification of All 23 Pass-4 Remediations
- **All 23 Pass-4 P1s + Triton 3.9 `FP_FUSION` Finite-Check Fix:** **CLOSED** with `0 P0 / 0 P1` remaining.

---

### 3. Non-Blocking `[P2]` Observation (`0 P0 / 0 P1 / 1 P2`, Synthetic Malformed Direct-Caller `offs` Only)
1. **`[P2 #1]` Synthetic non-monotone / negative `offs` clamping minor divergence between `g14` fallback `_clamp_offs_monotone`, native `_g14_wgrad_kernel` / `_g4_wgrad_fp32_kernel`, and CPU `_g4._gmm_k` ([g14_gmoe_wgrad_gather_v2_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_wgrad_gather_v2_sm103.py#L540-L545), [gmoe_bf16_align128_bwd_dw.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/gmoe_bf16_align128_bwd_dw.py#L642-L646)):**
   - In all real routing paths (`_route_meta` / `fused_grouped_topk_route`), `offs = cumsum(counts)` is strictly non-decreasing in `[0, R]`, so all paths agree bit-identically. If a direct caller passes synthetic **non-monotone** `offs` (e.g., `[0, 64, 32, 128]`), `_clamp_offs_monotone` applies `torch.cummax` (`-> [0, 64, 64, 128]`, giving `e=3` rows `[64, 128)` on fallback), whereas native `_g14_wgrad_kernel._cta_tile` (`lines 110-112`), `_lpt_order` (`line 422`), and `_g4_wgrad_fp32_kernel` (`lines 176-177`) clamp each expert's `(r_beg, r_end)` locally (`e=3` rows `[32, 128)`); and `_g4._gmm_k`'s CPU/exotic-dtype loop (`lines 642-646`) slices `a_t[:, s0:s1]` without clamping `s0, s1` to `[0, R]`. All GPU kernels are 100% bounds-safe (`0` OOB/IMA), and this has `0` impact on Gen 24B or `train_vos.py`.

---

### 4. Pass-5 Final Verdict
- **Remaining Blockers:** `0 P0 / 0 P1` (`1` synthetic malformed-`offs` `P2` note; `0` impact on Gen 24B / `train_vos.py`).
- **Verdict:** **PASS (`0 P0 / 0 P1`)**.


---

## Pre-Gen-24B Pass-6 Independent Final Convergence Audit: `walnut_fast_stack_v1` + `G16-B` (`2026-12-05`)

### 1. Audit Scope & Independent Verification Suite (`CUDA_VISIBLE_DEVICES=""`)
- **Strict Independence:** Conducted strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly blind (zero reads of `docs/astra_*` or peer Pass-6 board posts prior to recording this report).
- **Remediated Slices Audited Line-by-Line:**
  1. **Trimmed `g16_muon_scratch_and_edm2_disk_archive.py` (`641` Lines) & `sm103_speedups/__init__.py` Export Hygiene:**
     - [g16_muon_scratch_and_edm2_disk_archive.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g16_muon_scratch_and_edm2_disk_archive.py#L1-L641) & [__init__.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/__init__.py#L68-L72) (`246-249`): Confirmed complete removal of unused `DiskBackedEDM2Archive` (`0` references remaining across `src/`, `scripts/`, `tests/`), clean `__all__` exports, and intact `install_g16_muon_scratch_zero_init` / `uninstall_g16_muon_scratch_zero_init` / `zero_init_muon_scratch_buffers` (`cached_g_ptrs` lockstep reset + OKLS staging delegation).
  2. **DDP Fork Resume Lockstep Error Sync & Partial Legacy `fork_meta.json` Merge:**
     - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2957-L3055) (`9841-9856`, `13881-13943`): `_merge_fork_pre_metadata` merges partial/step-only (or missing/corrupt) `fork_meta.json` per-key over embedded `model.pt` metadata (opened with `O_NOFOLLOW` + `map_location="cpu", weights_only=True`, with zero extra `model.pt` read when `fork_meta.json` already stamps `rgb_norm` and `tf32_mode`), and all three distributed fork-resume phases (`resume pre-load`, `resume load` inside `_load_pinned_fork_blobs`, and post-load `resume validation`) synchronize errors across all DDP ranks via `_fork_sync_errors` (`all_gather_object`), preventing any rank from hanging at downstream barriers when a peer's shard is corrupt or mismatched.
  3. **Wide-Gate Precision, Unconditional Post-W2 Zero-Gate `dgate`, Active `0 * Inf -> NaN`, 7-Arg `grouped_rows`, G5 16B Alignment, & Capture-Safe Exact Kernels:**
     - [gmoe_bf16_align128_bwd_dw.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/gmoe_bf16_align128_bwd_dw.py#L219-L660) (`701-799`, `957-986`), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L102-L139) (`435-457`, `593-750`, `934-1020`), & [g5_elem_memcpy_fusions.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g5_elem_memcpy_fusions.py#L562-L651):
       - `_needs_wide_gate_bwd` routes FP64-gate / FP16+FP32-gate backwards through promoted `dau_dt` and wide `aw` (`g4_wgrad_exact(..., out_dtype=aw.dtype)`) across `g4_expert_ffn`, `g8_expert_ffn`, `g8_expert_ffn_v2`, and `_CpuFp32MasterExpertFFNFn`, preserving `2^160` `dgate` and `2^-30` `dW2` without overflow/underflow.
       - `_g4_zero_gate_exact_dgate_kernel` + `refine_zero_gate_dgate_` store exact post-W2 `dgate` unconditionally on `gate == 0` rows (fixing `[2^60, -2^60]` `W2` row cancellation), support `PROJ_FP64` (`BLOCK_D=8, BLOCK_F=32`) and `CHECK_ACTIVE_NONFINITE` (preserving active `0 * Inf -> NaN`), and `_g8_dswiglu_chunk` (`zero_fin`) preserves signed `+0.0` on finite zeros while propagating `0 * Inf/NaN -> NaN` on active G8/G14 fast-path routes.
       - `_gmm_rows` calls 7-arg `_so_tg.grouped_rows(a_c, b_ekn, offs, b_ekn.stride(1), b_ekn.stride(2), n, k_dim)` on non-16B-aligned BF16 widths (e.g. `65`), `_g5_gmm_k` guards `F.grouped_mm` behind `aligned_16b`, `g4_wgrad_fp32` / `g4_wgrad_exact` validate `offs.ndim == 1 and offs.numel() == e`, and `_g4_gmm_rows_exact_kernel` + `_g4_wgrad_exact_kernel` make FP16/FP32/FP64 CUDA Graph capture 100% host-sync-free.
  4. **G13 `tile_map` / `offs` Clamping, G14 `LA < IDXST` & `KS >= 1`, SYRK / NS-Poly Precision, G12 Refcounting, & G5/G8 Live External Checks:**
     - [g13_gmoe_fc1_gluon_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_gmoe_fc1_gluon_sm103.py#L366-L483): `_clamp_offs_monotone` + `_resolve_safe_tile_map` validate/rebuild `tile_map` against `offs_safe` on both fast and `save_h=False` fallback paths (rebuilding sync-free during compile/CUDA-graph capture and verifying one-shot `(te, ts, offs, r)` identity on internal handoff).
     - [g14_gmoe_wgrad_gather_v2_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_wgrad_gather_v2_sm103.py#L449-L534): Both `_launch` and `_common_ok` enforce `IDXST >= 2`, `1 <= LA < IDXST` (preventing prefetch ring slot `0` overwrite before wait when `LA == IDXST`), and `KS >= 1`.
     - [g14_opt_step_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py#L307-L343): `0.5 * g + 0.5 * g.transpose(1, 2)` prevents `2^127` off-diagonal overflow in `g14_batched_syrk_bf16`, and `((b * a_sym + c * a2_sym) + a * eye)` preserves `a * I` under `b*A + c*A^2` cancellation in `g14_batched_ns_poly_from_A`.
     - [g12_kernel_opt_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g12_kernel_opt_sm103.py#L456-L562) & [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L210-L342): Per-submodule `mod_refs` + `if st["refs"] == 0:` guard on anonymous `unpatch(None)` protect shared submodules and multi-model installs; `_g5_external` verifies live `g4_refs`/`g1_refs` process hooks (rejecting deep-copied models after unpatch); and `_g8_trunk_bw_external` verifies `norm2_add_norm` + live `_N2_STATE["refs"] > 0` on 5b-eligible trunk blocks.
- **Verification Harnesses Executed (`CUDA_VISIBLE_DEVICES=""`):**
  1. **CPU Pytest Suites:** `pytest -q tests/test_fast_stack_v1_port.py tests/test_vos_scripts.py` -> **`56 passed, 30 skipped, 0 failed`** (`24/24` CPU tests in `test_fast_stack_v1_port.py` + `32/32` in `test_vos_scripts.py`).
  2. **Offline `sm_103a` PTX + `ptxas-blackwell` Dual-Gate Spill Audit (`-O3` & `-lineinfo --regAllocOptLevel=2`):** Compiled **73/73** `sm_103a` specializations (`10` `_g4_gmm_rows_exact_kernel`, `8` `_g4_wgrad_exact_kernel`, `32` `_g4_zero_gate_exact_dgate_kernel` across `ACT × PROJ_FP64 × src_dt × CHECK_ACTIVE_NONFINITE`, `4` `_g4_wgrad_fp32_kernel`, `4` `_g8_dswiglu_inplace_kernel`, `2` `_g5_zero_empty_experts_kernel`, `1` `_g13_gmoe_fc1_kernel`, `2` `_g14_syrk_kernel`, `1` `_g14_bias_prop_kernel`, `8` `_g14_wgrad_kernel`, `1` `_g14_dau32_kernel`) -> **`73/73` passed (`0/0/0 B` stack/spill_stores/spill_loads)** under both gates.
  3. **`TRITON_INTERPRET=1` + Runtime + `torch.inference_mode()` + 2-Rank Gloo DDP Suite (`audit_fast_stack_v1_pass6.py`):** Verified `PROJ_FP64=True` (`1e100 * 1e50 = 1e150 > FP32_MAX` finiteness, `g = -Inf` isolation), `CHECK_ACTIVE_NONFINITE=True` (active `0 * +Inf -> NaN`, finite `cur_dg` untouched), `[2^60, -2^60]` zero-gate `W2` cancellation (`1.0`), `_g8_dswiglu_inplace_kernel` active `0 * +Inf -> NaN` + exact `+0.0` on finite zero, `_g4_gmm_rows_exact_kernel` & `_g4_wgrad_exact_kernel` (`2^120 * 2^-150 = 2^-30` wide-gate `dW2`, odd widths `19x13`, empty expert zeroing), SYRK `2^63` non-overflow, NS-poly `2^25` cancellation, corrupt/missing `fork_meta.json` fallback, 2-rank Gloo DDP fork-resume validation error sync, and `torch.inference_mode()` on both shared-submodule and full 18-feature `apply_walnut_fast_stack_v1` models.

---

### 2. Verification of Action A (`DiskBackedEDM2Archive` Trim) & Action B (All 18 Pass-5 P1s)
- **Action A + All 18 Pass-5 P1s (`#8, #9, #11–#28`):** **100% CLOSED** with `0 P0 / 0 P1` remaining.

---

### 3. Pass-6 Final Convergence Verdict
- **Remaining Blockers:** `0 P0 / 0 P1`.
- **Verdict:** **PASS (`0 P0 / 0 P1`)** — **CLEARED FOR GEN 24B LAUNCH ON `8× B300`!**


---

## Pre-Gen-24B Pass-7 Independent Final Convergence Verification Audit: `walnut_fast_stack_v1` + `G16-B` (`2026-12-05`)

### 1. Audit Scope & Independent Verification Suite (`CUDA_VISIBLE_DEVICES=""`)
- **Strict Independence:** Conducted strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly blind (zero reads of `docs/astra_*` or peer Pass-7 board posts prior to recording this report). Confirmed Stage-0 [expert_ops.py](file:///home/catid/second/src/second_opt/vos/gmoe/expert_ops.py) (`65afac18...`) and [triton_grouped.py](file:///home/catid/second/src/second_opt/vos/gmoe/triton_grouped.py) (`c41e0d83...`) are untouched (`0` edits), and [g16_muon_scratch_and_edm2_disk_archive.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g16_muon_scratch_and_edm2_disk_archive.py) remains at `641` lines with clean `__all__` exports.
- **Four Pass-7 Focus Areas & All 22 Root-Cause Remediations (`#1–#22`) Audited Line-by-Line:**
  1. **Fork Resume Collective Sync & Sidecar Precedence ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2919-L3017), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3124-L3143), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L9894-L9913), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L13935-L14430)):**
     - `_resolve_fork_dir_synced` wraps `_resolve_fork_dir` and synchronizes rank-local failures via `_fork_sync_errors(ctx, _dir_err, "resume dir resolution")` (`all_gather_object`) before `_pin_fork_manifest_for_resume` (`broadcast_object_list`) at both early pre-init (`L9894`) and main resume (`L13935`).
     - `_ForkSyncPhase(ctx, "resume state restore")` (`L3124-L3143`, wrapping `L14005-L14427` right before `dist.barrier()` at `L14429`) passes `BaseException` non-`Exception` signals (`KeyboardInterrupt`/`SystemExit`) straight through and synchronizes all `Exception` exits (and normal exit) across DDP ranks via `_fork_sync_errors`; AST/source inspection verified `0` nested `dist.*` collectives inside `_load_optimizer_fork_state`, `_load_ema_fork_state`, `_load_zclip_fork_state`, `_load_s15_fork_state`, `_load_nvfp4_fork_state`, `_load_rng_fork_state`, or `_restore_prefetcher_fork_state` (zero collective-ordering deadlock risk).
     - `_merge_fork_pre_metadata` (`L2973-L3017`) mirrors explicit sidecar `rgb_norm`/`tf32_mode` onto top-level `fork_pre_blob` (`L2990-L2993`), ignores blank/whitespace sidecar stamps (`L3005-L3006`), and prevents `model.pt` top-level `rgb_norm`/`tf32_mode` from overwriting explicit sidecar values (`L3010-L3013`) while still inheriting omitted keys from `model.pt`.
  2. **GMoE Exact `reference.py` Autograd, Wide-Gate v1/v2, FP64 `silu`, & Active `0 * Inf -> NaN` ([gmoe_bf16_align128_bwd_dw.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/gmoe_bf16_align128_bwd_dw.py#L358-L549), [gmoe_bf16_align128_bwd_dw.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/gmoe_bf16_align128_bwd_dw.py#L864-L1035), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L130-L145), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L358-L437), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L687-L758), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L967-L1074)):**
     - `_fwd_fp64_gate` (`L864-L898`) promotes `o * gate` to FP64 before casting to `x.dtype` in `g4_expert_ffn_fwd` and `g8_expert_ffn_fwd` (`2^120 * 2^-150 = 2^-30`), and `_bwd_wide_gate_v1` (`L977-L997`) is wired directly into the registered custom ops `g4_expert_ffn_bwd` (`L1006-L1007`) and `g8_expert_ffn_bwd` (`L423-L436`) as well as autograd `_backward`.
     - `_bwd_v2_impl` non-fast path (`L701-L758`) computes post-W2 `dgate` (`y_clean * dog_raw`) for both active and zero-gate routes (fixing active `[2^24, -2^24]` `W2` cancellation), scales `do_w = dout * gate` first in `acc_dt >= FP32` (preventing FP16 `dAu` overflow and BF16 `aw` underflow), and propagates active SwiGLU `0 * Inf -> NaN` (`L135-L139`, `L736-L737`).
     - `_g4_zero_gate_exact_dgate_kernel` (`L358`, `L406`) uses `sig = 1.0 / (1.0 + tl.math.exp(-g))` in `PROJ_FP64`, matching IEEE/PyTorch `torch.sigmoid` on extreme negative `g = -710.0, u = 1e308` (`exp(710) = +Inf -> sig = 0.0 -> dgate = 0.0`, eliminating `0/0 -> NaN` or `-317.82` corruption).
     - `_CpuFp32MasterExpertFFNFn` (`L967-L1074`) matches `expert_ffn_reference` bit-identically (`torch.equal`) across all `32` (`{SwiGLU, ReLU^2} × {fp16, bf16, fp32, fp64}^2`) combinations while preserving un-rounded FP32/FP64 master `dW1`/`dW2` via `retain_grad()`.
  3. **G13 FC1 Guards, G14 WGrad Layout/Local Bounds, & G14 SYRK Halving/Aliasing ([g13_gmoe_fc1_gluon_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_gmoe_fc1_gluon_sm103.py#L456-L488), [g14_gmoe_wgrad_gather_v2_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_wgrad_gather_v2_sm103.py#L449-L633), [g14_opt_step_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py#L184-L192), [g14_opt_step_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py#L260-L361)):**
     - `g13_gather_fc1_swiglu` validates 1-D `src`, 3-D `w1`, and 1-D `offs` (`numel == E`) upfront and passes `src.contiguous()` to `_original()` on fallback; `g4_gmm_rows_exact` (`L540-L549`) validates 2-D/3-D ranks, `K` match, and `offs.shape == (E,)`.
     - `_cfg_layout_ok` enforces `RW = BK // (NGW // NCW) >= 32` power-of-2 (`BK=32, NGW=4 -> RW=16` rejected cleanly in both `supported_*` and `_launch`), and `_wgrad_local_fp32` uses `_clamp_offs_local` (per-expert `[offs[e-1], offs[e])` clamped to `[0, R]` without `cummax`, resolving Pass-5 `[P2 #1]`!).
     - `_syrk_epilogue` computes `0.5 * v + 0.5 * vt` and `0.5 * at + 0.5 * att` (`L184-L192`, preventing `2^127` diagonal-block FP32 sum overflow on the accelerated Gluon path), and `_tensors_overlap(X, out)` (`L260-L269`, `L283`, `L324-L360`) rejects overlapping `out` in `syrk_supported` while routing public `g14_batched_syrk_bf16` / `g14_batched_ns_poly_from_A` through a safe scratch `dst` + `out.copy_(dst)`.
  4. **Fast-Stack Submodule Refcounts, G12 Drain, External G12/G5 Guards, Pinned `opts`, & Graph Invalidation ([g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L143-L454), [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L631-L639), [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L884-L945), [g12_kernel_opt_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g12_kernel_opt_sm103.py#L456-L560)):**
     - `_STACK_SUBMOD_REFS` / `_STACK_SUBMOD_WREFS` refcount stack-owned `g4_bwd_dw` and `g8_gmoe` patches per `RoutedExperts` submodule (including clean `g4`-beneath-live-`g8` splicing at `L204-L210`), `g12_kernel_opt_sm103` drains remaining `mod_refs` whenever `st["refs"] == 0` (`L486-L498`, `L551-L558`), `_acquire` rejects installing `g5_elem` or `g8_trunk_bw` beneath a pre-existing external `g12_router_norm` wrapper (`L884-L899`), `_g5_external` verifies `cur_gmm_k is g5._g5_gmm_k` (`L394`), `g8_trunk_bw` pins `opts=("g8_rmsnorm",)` (`L638`), and `_acquire`/`_release` call `g14_opt_step._remember(optimizer)` across all handles (`L908-L909`, `L941-L942`).
- **Verification Harnesses Executed (`CUDA_VISIBLE_DEVICES=""`):**
  1. **CPU Pytest Suites:** `pytest -q tests/test_fast_stack_v1_port.py tests/test_vos_scripts.py` -> **`59 passed, 32 skipped, 0 failed`** (`27/27` CPU tests in `test_fast_stack_v1_port.py` including Pass-6 `#1–#22` + `32/32` in `test_vos_scripts.py`).
  2. **Offline `sm_103a` PTX + `ptxas-blackwell` Dual-Gate Spill Audit (`-O3` & `-lineinfo --regAllocOptLevel=2`):** Compiled **`77/77`** `sm_103a` specializations (`10` `_g4_gmm_rows_exact_kernel`, `8` `_g4_wgrad_exact_kernel`, `32` updated `_g4_zero_gate_exact_dgate_kernel` -> `66 regs`, `4` `_g4_wgrad_fp32_kernel`, `4` `_g8_dswiglu_inplace_kernel`, `2` `_g5_zero_empty_experts_kernel`, `1` `_g13_gmoe_fc1_kernel` -> `96 regs`, `4` updated `_g14_syrk_kernel` across `POLY=False` and `POLY=True` `FM ∈ {0,1}` / `DIAG_SMEM ∈ {False,True}` -> `168 regs`, `1` `_g14_bias_prop_kernel`, `10` `_g14_wgrad_kernel` across `BK=64` `NGW ∈ {2,4}` and `BK=32, NGW=2` -> `255 regs`, `1` `_g14_dau32_kernel`) -> **`77/77` passed (`0/0/0 B` stack / spill_stores / spill_loads)** under both gates.
  3. **`TRITON_INTERPRET=1` + CPU Runtime + `torch.inference_mode()` + 2-Rank Gloo DDP Suite (`audit_fast_stack_v1_pass7.py`):** Verified `PROJ_FP64=True` `(-710.0, 1e308)` zero-gate `dgate == 0.0` + negative-`g` FP64 `silu` parity + active `0 * Inf -> NaN`, bitwise `torch.equal` parity of `_CpuFp32MasterExpertFFNFn` vs `expert_ffn_reference` across all `32` (`Act × x_dt × gate_dt`) pairs + duplicate routes + nonfinite `W1`/`dout`, local non-monotone `offs = [6, 2, 8]` bounds, overlapping transposed `out` views in SYRK & NS-poly, shared `RoutedExperts` partial sharing & `g4`-beneath-`g8` splicing, zero-residue `patch_surface_fingerprint(..., common_only=False)` + `torch.inference_mode()`, sidecar `tf32_mode`/`rgb_norm` precedence, and 2-rank Gloo DDP `_resolve_fork_dir_synced` + `_ForkSyncPhase` error sync and post-recovery barrier alignment.

---

### 2. Non-Blocking `[P2]` Observation (`0 P0 / 0 P1 / 1 P2`, Non-Weakrefable Container Argument Only)
1. **`[P2 #1]` `g14_opt_step_sm103._remember(optimizer)` drops raw `list`/`tuple`/`dict` optimizer containers accepted by `invalidate_optimizer_graphs` ([g14_opt_step_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py#L624-L637)):**
   - `invalidate_optimizer_graphs(optimizer)` (`L603-L610`) explicitly traverses `list`, `tuple`, and `dict` containers to locate `MuonOptimizer` instances, whereas `_remember(optimizer)` calls `_SEEN_OPTS.add(optimizer)` directly on the top-level argument (`WeakSet.add` raises `TypeError` on `list`/`tuple`/`dict`, caught by `except TypeError: pass`) and `_invalidate_all(optimizer)` iterates only `list(_SEEN_OPTS)`. Consequently, `install_g14_opt_step(optimizer=[muon_opt])` / `uninstall_g14_opt_step(optimizer=[muon_opt])` returns `graphs_invalidated=0` if a caller wraps optimizers in a plain Python `list`/`tuple`/`dict`. All PyTorch `Optimizer` subclasses and `second_opt` `MuonOptimizer` / `NorMuonOptimizer` / `CompositeMatrixOptimizer` / `HybridOptimizer` instances are weak-referenceable (and `train_vos.py` installs `walnut_fast_stack_v1` prior to optimizer construction), so `0` production or `second_opt` paths are affected. *(Minimal optional hardening if ever desired: register discovered leaf `MuonOptimizer` instances in `_SEEN_OPTS`, or call `invalidate_optimizer_graphs(optimizer)` directly alongside `_SEEN_OPTS`.)*

---

### 3. Pass-7 Final Convergence Verdict
- **All 22 Pass-6 Remediations (`#1–#22`) + Pass-5 `[P2 #1]`:** **100% VERIFIED & CLOSED** (`0 P0 / 0 P1`).
- **Verdict:** **PASS (`0 P0 / 0 P1`)** — **UNCONDITIONALLY CLEARED FOR GEN 24B LAUNCH ON `8× B300`!**


---

## Pre-Gen-24B Pass-8 Independent Final Sign-Off Audit: `walnut_fast_stack_v1` + `G16-B` (`2026-12-05`)

### 1. Audit Scope & Independent Verification Suite (`CUDA_VISIBLE_DEVICES=""`)
- **Strict Independence:** Conducted strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly blind (zero reads of `docs/astra_*` or peer Pass-8 board posts prior to recording this report). Confirmed Stage-0 [expert_ops.py](file:///home/catid/second/src/second_opt/vos/gmoe/expert_ops.py) (`65afac18...`) and [triton_grouped.py](file:///home/catid/second/src/second_opt/vos/gmoe/triton_grouped.py) (`c41e0d83...`) remain bit-identically untouched (`0` edits).
- **All 10 Pass-7 Remediations (`#1, #5–#13`) Audited Line-by-Line Across All 5 Target Areas:**
  1. **Fork Optimizer Error Refusal & Cross-Rank DDP Leaf Parity ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2489-L2496), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2563-L2643), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2967), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L14033-L14041)):**
     - `_optimizer_fork_state` raises `RuntimeError` immediately if any leaf `state_dict()` fails during fork staging (synchronized across all DDP ranks by `_save_fork_generation_collective` Phase 2).
     - `_load_optimizer_fork_state` rejects non-`dict` `leaves`, saved `__fork_error__` entries across all `leaves.items()`, malformed leaf dicts lacking `"state"`, and any `leaf.load_state_dict(...)` failure with `RuntimeError`.
     - `train_vos.py:14033-14041` isolates model + optimizer restoration in `with _ForkSyncPhase(ctx, "resume model and optimizer restore"):` (preserving non-dict `raw_opt_leaves` rather than coercing `[] or {}`), then runs `_assert_uniform_fork_optimizer_leaves(ctx, opt_loaded, opt_fresh)` (`all_gather_object` on `(tuple(sorted(opt_loaded)), tuple(sorted(opt_fresh)))`) before entering `with _ForkSyncPhase(ctx, "resume state restore"):` — zero collective-ordering hazard and zero possibility of silent cross-rank fresh-vs-loaded optimizer divergence.
  2. **All-Mode Active SwiGLU `0 * Inf -> NaN`, Shape Guards, & `has_route=True` Clamping ([g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L352-L391), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L529-L666), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L830-L895), [g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L1144-L1164)):**
     - `_g8_dswiglu_from_dau` (`L352-L372`) copies BF16 `dau` into `dh.view(torch.float32)` (`4*R*F` bytes == `[R, 2F]` BF16) and runs `_g8_dswiglu_inplace_kernel` on `DAU_CUTLASS_BF16`, while `DAU_PROD_FUSED` shares `g8_dau_dswiglu` (`L831-L836`) + `refine_zero_gate_dgate_(..., check_active_nonfinite=(dau_impl != DAU_G8))`, preserving active SwiGLU `0 * Inf -> NaN` across all 3 `dau_impl` modes without touching Stage-0 files.
     - `g8_expert_ffn`, `g8_expert_ffn_fwd`, `g8_expert_ffn_v2`, and `g8_expert_ffn_fwd_v2` validate `x`/`idx`/`gate`/`w1`/`w2` ranks and dimensions upfront; when `has_route=True`, `g8_expert_ffn_fwd_v2` (`L601-L624`) validates 1-D `r_src`/`r_slot`/`r_inv`/`r_offs` shapes, clamps `src` into `[0, S-1]` and `offs` into monotone `[0, R]` via `cummax` (with unaliased `.clone()` when `S==0` or `E==0`) before `build_tile_map`, and forwards `(o_src, o_offs)` into `_setup_ctx_v2` (`L886-L887`) in exact agreement with `g8_expert_ffn_fwd_v2.register_fake` (`L665`).
  3. **G13 `x.shape[0] <= 0` Guard & Fallback Contiguity / Bounds ([g13_gmoe_fc1_gluon_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_gmoe_fc1_gluon_sm103.py#L337), [g13_gmoe_fc1_gluon_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_gmoe_fc1_gluon_sm103.py#L459-L519)):**
     - `supported()` rejects `x.shape[0] <= 0` (`L337`), `g13_gather_fc1_swiglu` validates 2-D `x`, `x.shape[1] == w1.shape[2]`, and even `w1.shape[1]` when `act == 0` (`L459-L478`), converts `x` and `w1` to `.contiguous()` on fallback (`L490-L491`), handles `S == 0` safely (raising `ValueError` on active rows or during capture while returning empty `(H, A)` when `offs_safe[-1] == 0`), validates active `src[:valid_n]` lies in `[0, S)` outside compile/capture (`L504-L511`), and clamps inactive sentinel `src[valid_n:]` into `[0, S-1]` (`L512`).
  4. **Alias-Safe & Halve-Before-Sum Installed Muon Hooks ([g14_opt_step_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py#L318-L389), [g14_opt_step_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py#L532-L555)):**
     - `_syrk_impl` and `_poly_impl` pass `check_out = None` to `syrk_supported` when `out` overlaps `X`/`A` so eligible SM103 shapes still route into `g14_batched_syrk_bf16` / `g14_batched_ns_poly_from_A` (which validate `out` via `_validate_syrk_out`, compute into non-overlapping `dst`, and `out.copy_(dst)`), while ineligible / CPU / non-default calls route into `_syrk_exact_fallback` / `_poly_exact_fallback` (`0.5 * g + 0.5 * g.transpose(1, 2)` into a fresh FP32/FP64 buffer before `out.copy_(...)`).
  5. **Mixed Submodule Ownership, Two-Phase Atomic G4/G8 Patching, & G12-First External Router Conflict Guard ([g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L148-L477), [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L755-L761), [g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L984-L1008)):**
     - `_STACK_MODEL_ACQUIRED` (guarded by `weakref.ref(root)` against Python `id()` reuse) + `_unique_submods` track the exact stack-owned submodules acquired per model root, allowing mixed `stack + external` roots to refcount stack-owned `RoutedExperts` while leaving external `RoutedExperts` untouched (and still rejecting `external + unpatched` partial preinstalls).
     - `_stack_patch_g4` and `_stack_patch_g8` validate every `RoutedExperts` in Phase 1 before mutating any module or refcount in Phase 2 (zero partial mutation on failure).
     - `_stack_patch_g12_router` / `_stack_unpatch_g12_router` track this root's stack-owned `VideoGroupedMoE` refs so `_acquire` (`L984-L1008`) rejects `g5_elem` / `g8_trunk_bw` whenever `g12_mod_refs[id(m)] == 0` or `> (1 if id(m) in my_g12_ids else 0)` (catching both external G12 + G12-only stack handle and multi-root shared G12), while cleanly unwinding/re-layering when this model owns the sole G12 ref.
- **Verification Harnesses Executed (`CUDA_VISIBLE_DEVICES=""`):**
  1. **CPU Pytest Suites:** `pytest -q tests/test_fast_stack_v1_port.py tests/test_vos_scripts.py` -> **`63 passed, 32 skipped, 0 failed`** (`31/31` CPU tests in `test_fast_stack_v1_port.py` including Pass-7 `#1, #5–#13` + `32/32` in `test_vos_scripts.py`).
  2. **Targeted Pass-8 FakeTensor + `TRITON_INTERPRET=1` + CPU + 2-Rank Gloo DDP Suite (`scratch/audit_fast_stack_v1_pass8.py`):** Verified `FakeTensorMode` output shapes & non-aliasing on `g8_expert_ffn_fwd_v2` (`has_route ∈ {False,True} × has_shadow ∈ {False,True}`), `TRITON_INTERPRET=1` `_g8_dswiglu_from_dau` active `0 * Inf -> NaN`, `g13_gather_fc1_swiglu` strided `(x, src, w1)` contiguity + inactive sentinel `src` clamping + odd SwiGLU width & `S == 0` guards, installed Muon hooks on overlapping transposed `out = X.transpose(1, 2)` + wrong-shape aliased `out` rejection + FP64 `2^40` cancellation precision, duplicate-attribute `_unique_submods` refcounting + shared `g8` rollback on rejected `g4` + shared 2-root G12 `g5_elem` rejection, and 2-rank Gloo DDP non-dict `raw_opt_leaves=[]` & partial composite-optimizer leaf mismatch lockstep errors + uniform leaf restoration barrier alignment (`ALL_PASS8_CHECKS_SUCCEEDED`).

---

### 2. Pass-8 Final Sign-Off Verdict
- **All 10 Pass-7 Remediations (`#1, #5–#13`):** **100% VERIFIED & CLOSED** (`0 P0 / 0 P1` — no kernel PTX changes vs Pass-7's `77/77` `0/0/0 B` `sm_103a` dual-gate certification; Pass-7 `[P2 #1]` optional container note unchanged with `0` production/`second_opt` impact).
- **Verdict:** **PASS (`0 P0 / 0 P1`)** — **FINAL SIGN-OFF GRANTED FOR IMMEDIATE GEN 24B LAUNCH ON ALL `8× B300` GPUS!**


---

## Pre-Gen-24B Pass-8b Surgical Delta Sign-Off Audit (`2026-12-05`)

### 1. Delta Scope & Verification (`CUDA_VISIBLE_DEVICES=""`)
1. **[g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L297) (`L614-L631`, `L669-L681`, `L901-L905`):** `g8_combine` normalizes `inv_c = inv.contiguous()` prior to `_g8_combine_kernel`, and `g8_expert_ffn_fwd_v2(has_route=True)` normalizes non-`int32` or non-contiguous `r_slot` / `r_inv` via `.to(torch.int32, copy=True).reshape(-1).contiguous()` (returning non-empty `o_slot`/`o_inv` only when converted, matching `register_fake` `ri_slot`/`ri_inv` under `FakeTensorMode` and `_setup_ctx_v2`).
2. **[g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L697-L720) (`L735-L737`, `L763-L765`):** `_stack_unpatch_beneath_g12` temporarily peels an active outer `g12._g12_router_logits` wrapper before running `unpatch_walnut_h4k4_g5_elem_fusions` / `unpatch_walnut_h4k4_g8_trunk_bw` and re-wraps `g12` in `finally:`, preventing orphaned `_router_logits` wrappers when releasing `g5_elem`/`g8_trunk_bw` on a `VideoGroupedMoE` submodule still held under `g12_router_norm` by another root (verified both for live post-unpatch forward on the remaining root and zero-residue final teardown).
3. **[g14_opt_step_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_opt_step_sm103.py#L654-L674) & [test_fast_stack_v1_port.py](file:///home/catid/second/tests/test_fast_stack_v1_port.py#L3891-L3976):** `_remember(optimizer, _seen=None)` recursively unwraps `list`, `tuple`, and `dict` containers with `_seen` cycle protection (closing Pass-7 `[P2 #1]`; verified on nested and self-referential containers).

### 2. Pass-8b Final Verdict
- **Remaining Issues:** **`0 P0 / 0 P1 / 0 P2`**.
- **Verdict:** **PASS (`0 P0 / 0 P1`)** — **CODE FREEZE LOCKED & CLEARED FOR GEN 24B LAUNCH!**


---

## Pre-Gen-24B Pass-9 Final 4-Item Delta Sign-Off Audit (`2026-12-05`)

### 1. Delta Scope & Independent Verification (`CUDA_VISIBLE_DEVICES=""`)
1. **[g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L381-L406) (`L412`, `L554`, `L604`, `L1175`):** `_validate_expert_shapes` enforces 2-D `x`/`idx`, `gate.shape == idx.shape`, `x.shape[0] == idx.shape[0]`, 3-D `w1`/`w2`, `w1.shape[0] == w2.shape[0]`, `x.shape[1] == w1.shape[2]`, even SwiGLU `w1.shape[1]`, and exact `w2.shape[2] == exp_f` across all 4 entry points (`g8_expert_ffn_fwd`, `g8_expert_ffn`, `g8_expert_ffn_fwd_v2`, `g8_expert_ffn_v2`).
2. **[g8_gmoe_gather_opt.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g8_gmoe_gather_opt.py#L451) (`L859`) & [g14_gmoe_bwd_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_gmoe_bwd_sm103.py#L443):** `refine_zero_gate_dgate_(..., check_active_nonfinite=True)` is enabled on G8 v1, G8 v2 (all `dau_impl` modes), and G14 backward, exiting immediately with zero writes on normal finite `dout` rows while recomputing exact post-W2 `sum(y_out * dout)` on non-finite `dout` rows (eliminating spurious `+Inf + (-Inf) -> NaN` on mixed-sign `W2` with `+Inf` `dout`, verified under `TRITON_INTERPRET=1`).
3. **[g13_gmoe_fc1_gluon_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_gmoe_fc1_gluon_sm103.py#L486-L490):** `e == 0` short-circuits cleanly to `(x.new_empty(r, two_f) if save_h else None, x.new_empty(r, f_out))` after shape validation without forwarding any stale `tile_map` into `_original()` (verified for both `save_h=True, act=0` and `save_h=False, act=1`).
4. **[g13_walnut_fast_stack_v1.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g13_walnut_fast_stack_v1.py#L697-L740) (`L754-L756`, `L782-L784`) & [test_fast_stack_v1_port.py](file:///home/catid/second/tests/test_fast_stack_v1_port.py#L3979-L4103):** `_stack_unpatch_beneath_outer_routers(..., peel_g8=True)` peels active outer `G12 -> G8` router wrappers in reverse canonical order before `unpatch_walnut_h4k4_g5_elem_fusions` and re-wraps `G8 -> G12` (`mod.__dict__[g8t._ROUTER_TAG] = mod.__dict__.get("_router_logits", None)`) in `finally:` (verified both for live post-unpatch forward on the surviving `G8`/`G8+G12` root and zero-residue final teardown).

### 2. Pass-9 Final Verdict
- **Remaining Issues:** **`0 P0 / 0 P1 / 0 P2`**.
- **Verdict:** **PASS (`0 P0 / 0 P1`)** — **FINAL LOCK GRANTED; READY FOR IMMEDIATE GEN 24B LAUNCH ON `8× B300`!**


---

## Phase-6 Cleanroom Port (`G18-A` + `G18-C` + `G19-B`) Blind Pass-1 Code & ML-Correctness Audit (`2026-12-05`)

### 1. Audit Scope & Verification Methodology (`CUDA_VISIBLE_DEVICES=""`)
- **Blind Independence:** Conducted 100% blind on CPU (`CUDA_VISIBLE_DEVICES=""`) prior to reading any peer Pass-1 board post or `docs/astra_*` / `.cache/tmp/astra_*` notes, with strictly zero edits to `src/`, `scripts/`, `tests/`, `data/`, or `results_vos/specs/`.
- **Targets Audited End-to-End:**
  1. [phase6_hygiene.py](file:///home/catid/second/src/second_opt/vos/phase6_hygiene.py#L1-L521) (`ShardFDLRUPool(512)` / `PreadFilePool`, `compute_budget_scaled_domain_probs`, `budget_scale_clip_probs`, `resolve_gmoe_bias_freeze_frac`, `nan_safe_zero_anchor`).
  2. [g18_decoupled_zclip_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py#L1-L1105) (`g18_pack_kernel`, `g18_unpack_seg_partial_kernel`, `g18_seg_finish_kernel`, `g18_fixed_sum_kernel`, `G18State`, `G18DecoupledHook`, `classify_params`, `G18DecoupledZClip`) & [g14_det_ddp_cpp_and_okls_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g14_det_ddp_cpp_and_okls_sm103.py#L504-L665) (`decoupled_buckets=False/True` facade).
  3. [data.py](file:///home/catid/second/src/second_opt/vos/data.py#L295-L475) (`G19-B` pinned `ShardFDLRUPool` in `VOSShardHandle` + `_g19_pool_noted` at `L1972-L1974` + `budget_scale_clip_probs` before `_init_without_replacement_queues()` at `L4298-L4309`).
  4. [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2468-L2499) (`G18-A` `--decoupled-zclip` / `--zclip-scalar-clip` + fork save/load + `clip_scale_slot`; `G19-B` `--gmoe-bias-freeze-frac` + `_should_freeze_gmoe_bias` + `--total-budget-clips` / `--domain-repeat-limit` + `nan_safe_zero_anchor`) & [run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py#L852).
  5. `G18-C` `torch.inference_mode(False)` / `_no_inference_cache` guards across all 8 files ([models.py](file:///home/catid/second/src/second_opt/vos/models.py#L63-L76), [regional_compile.py](file:///home/catid/second/src/second_opt/vos/regional_compile.py#L781-L804), [attention_3d.py](file:///home/catid/second/src/second_opt/vos/attention_3d.py#L1770-L1800), [loss_kernels_q4.py](file:///home/catid/second/src/second_opt/vos/loss_kernels_q4.py#L182-L248), [metrics.py](file:///home/catid/second/src/second_opt/vos/metrics.py#L45-L56), [nvfp4_mlp.py](file:///home/catid/second/src/second_opt/vos/nvfp4_mlp.py#L180-L245), [nvfp4_qkv.py](file:///home/catid/second/src/second_opt/vos/nvfp4_qkv.py#L165-L237), [gluon_tcgen05_moe.py](file:///home/catid/second/src/second_opt/vos/gmoe/gluon_tcgen05_moe.py#L200-L215)) & [test_phase6_g18_g19_port.py](file:///home/catid/second/tests/test_phase6_g18_g19_port.py#L1-L201).
- **Offline `sm_103a` PTX / `ptxas-blackwell` Dual-Gate & Barrier/Atomics Audit (`scratch/audit_phase6_pass1.py`):**
  - `0` `gb300_speedup_lab` runtime imports across all 13 Phase-6 modules; `-O3 -std=c++20 --gpu-architecture=sm_103a` (zero `-use_fast_math`).
  - `0` `atom.*` / `red.*` instructions and `0` `ptx_barrier_scan.scan` taint-divergent barrier hazards across all 4 CUDA kernels.
  - Dual-gate `ptxas-blackwell` (`-O3` AND `-lineinfo --regAllocOptLevel=2`):
    - `g18_pack_kernel`: **22 regs**, `0 B` smem, `0` barriers, **`0 / 0 / 0 B`** stack/spills.
    - `g18_unpack_seg_partial_kernel`: **32 regs**, `64 B` smem, `1` barrier, **`0 / 0 / 0 B`** stack/spills.
    - `g18_seg_finish_kernel`: **32 regs**, `128 B` smem, `1` barrier, **`0 / 0 / 0 B`** stack/spills.
    - `g18_fixed_sum_kernel`: **30 regs**, `64 B` smem, `1` barrier, **`0 / 0 / 0 B`** stack/spills.

---

### 2. Verified Findings (`1 P0 / 2 P1 / 3 P2`)

#### `[BUG P0 #1]` `G18DecoupledZClip.classify_params` Uses Rank-Local ZeRO-1 `leaf.param_groups` Instead of Global `ShardingPlan` (`all_specs`), Causing 8-Way Cross-Rank Norm/`clip_scale` Divergence & 87.5% Muon->AdamW Misclassification on `8× B300`
- **Location:** [g18_decoupled_zclip_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py#L788-L803) (`classify_params`, `bind_decoupled_zclip` `L1079`) & [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L12231-L12246).
- **Trigger:** Any multi-GPU (`world_size > 1`, e.g. `8× B300`) run with `--zclip --decoupled-zclip` and default `--shard-optimizer` (`shard_opt=True`, `train_vos.py:9209`).
- **Root Cause:** Under ZeRO-1 (`shard_optimizer=True`), `create_vos_optimizer` ([optimizers/__init__.py](file:///home/catid/second/src/second_opt/optimizers/__init__.py#L352-L355), [muon.py](file:///home/catid/second/src/second_opt/optimizers/muon.py#L4278-L4279), [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py#L4994-L4995), [common.py](file:///home/catid/second/src/second_opt/optimizers/common.py#L3659)) populates each rank's `attn_opt` (`OKLSOptimizer`), `mlp_opt` (`NorMuonOptimizer`), and `post_aux_conv_opt`/`aux_conv_opt` (`NorMuonOptimizer`) with **only `owned_specs` (~1/8th of the sharded 2D matrix and post-trunk 4D-conv parameters, disjoint per rank `0..7`)**. However, `classify_params(optimizer, raw_model.parameters())` (`L791-L802`) constructs `muon_ids` exclusively from `leaf.param_groups` while classifying **all** `raw_model.parameters()` (all DDP buckets).
- **Impact (Verified in `scratch/audit_phase6_pass1.py` 8-rank `hyb_norokls_normuon_v3` CPU repro):**
  1. On every rank `r ∈ 0..7`, **7/8ths (87.5%)** of all sharded trunk matrix and post-trunk 4D-conv parameters are missing from `muon_ids` and misclassified into `adamw_params` (`CLS_ADAMW = 1`) in both C++ `G18State::set_muon_params` and Python fallback: `ws=1` true `(muon=24, adamw=3)` collapses to `muon_counts = [3, 3, 3, 3, 3, 3, 3, 3]` on `ws=8`, inflating `||g_adamw||_2` **25×** (`~2100` vs true `84.61`) and defeating Muon/AdamW norm decoupling.
  2. Even with **bit-identical** DDP-allreduced gradients on every parameter across all 8 GPUs, each rank builds a different DDP chunk table `Plan` and computes **8 distinct `(muon.clip_scale, adamw.clip_scale)` pairs** (`muon_scales = [0.001264, 0.001063, 0.000922, 0.000812, 0.004864, 0.002853, 0.002002, 0.001552]` — **6.0× spread across ranks**; `adamw_scales = [0.000476 .. 0.000533]`).
  3. Replicated non-ZeRO-1 leaves (`aux_adam_opt` consuming `adamw.clip_scale`, and `pre_aux_conv_opt` consuming `muon.clip_scale` — neither of which runs post-step `all_gather`) apply **different `clip_scale`s on every rank `0..7`**, causing **silent cross-rank DDP model weight divergence**, while sharded `matrix_opt` / `post_aux_conv_opt` parameters are clipped by inconsistent per-rank shard norms before `all_gather`.
- **Minimal Fix:** In `classify_params(optimizer, params)` ([g18_decoupled_zclip_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py#L788-L803)), union `muon_ids` with the global `ShardingPlan` specs whenever the corresponding optimizer branch is Muon/OKLS:
  - If any `matrix_opt` leaf satisfies `is_muon_leaf(leaf)` (or `getattr(optimizer, "_matrix_is_muon", False)` when `len(matrix_params) < world_size`) and `getattr(optimizer, "sharding", None)` exposes `.all_specs`, add `{id(s.param) for s in optimizer.sharding.all_specs}`.
  - For every Muon leaf with `getattr(leaf, "_aux_conv_sharding", None)` (and `getattr(getattr(optimizer, "aux_opt", None), "aux_conv_sharding", None)` when `aux_opt` contains a Muon leaf), add `{id(s.param) for s in acs.all_specs}`.
  - (`attach(optimizer)` at `L948-L951` already checks `(id(p) in mids) != (muon and p.numel() > SCALAR_MAX_NUMEL)` over `leaf.param_groups`, which passes cleanly on all 8 ranks once `mids` holds the global Muon/OKLS set.)

#### `[BUG P1 #1]` `G18DecoupledZClip` Lacks `reset_stats()`, Silently Skipping ZClip EMA Reset Across All Progressive-Resolution / `T=16` Stage Switches
- **Location:** [g18_decoupled_zclip_sm103.py](file:///home/catid/second/src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py#L886-L986) & [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L14769-L14772).
- **Trigger:** Any multi-stage progressive-resolution / `T=16` horizon run (`256²×8 mbs=16 -> 384²×8 mbs=8 -> 512²×8 mbs=8 -> 512²×16 mbs=4`) with `--zclip --decoupled-zclip`.
- **Root Cause & Impact:** On every stage switch, `train_vos.py:14771-14772` executes `if zclip is not None and hasattr(zclip, "reset_stats"): zclip.reset_stats()`. Both `GPUZClip` (`train_vos.py:608`) and `FusedGPUZClip` (`ema_clip.py:2150`) implement `reset_stats()` (`_step_buf=0, _mu=0, _var=0.25, _clip_scale_buf=1.0`), whereas `G18DecoupledZClip` omits `reset_stats()`. Consequently `hasattr(zclip, "reset_stats")` is `False`, skipping the 20-step warmup and carrying stale lower-resolution / larger-`mbs` log-norm statistics into the new stage on both `zclip.muon` and `zclip.adamw`.
- **Minimal Fix:** Add `@torch.no_grad() def reset_stats(self) -> None: self.muon.reset_stats(); self.adamw.reset_stats()` to `G18DecoupledZClip`.

#### `[BUG P1 #2]` `_should_freeze_gmoe_bias` + `G19-B` Auto-Resolved `gmoe_bias_freeze_frac_val` Dead-Codes `if fp8_enabled and not fp8_active: return True`, Un-Freezing Live `route_bias` Inside Active BF16 Cooldown After C2/C3 Budget Expansion
- **Location:** [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3484-L3495), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10655-L10666), & [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L15464-L15474).
- **Trigger:** Any GMoE + `--fp8-linear` run with either `--fp8-bf16-cooldown-frac != 0.10` (e.g. production `0.06`, with `--gmoe-bias-freeze-frac` omitted) OR `--gmoe-bias-freeze-frac auto`, when `fp8_active` has flipped `False` and `SelfCalibratingStepBudget` (C2/C3) or fork resume expands `total_steps` so `progress` dips below `1.0 - fp8_cooldown_frac`.
- **Root Cause & Impact:** `train_vos.py:10658-10664` resolves `gmoe_bias_freeze_frac_val = resolve_gmoe_bias_freeze_frac("auto", 0.06, fp8_enabled=True) = 0.94`. In `_should_freeze_gmoe_bias` (`L3484-L3489`), the pre-G19 guard `if bias_freeze_frac is not None and (explicit_freeze_frac or abs(float(bias_freeze_frac) - 0.90) > 1e-6): return bool(float(progress) >= float(bias_freeze_frac))` fires **before** `if fp8_enabled and not fp8_active: return True` (`L3488`) because `abs(0.94 - 0.90) > 1e-6` is `True` (and for `--gmoe-bias-freeze-frac auto`, `explicit_freeze_frac` is `True` even at `0.10`). Once `fp8_active` becomes `False` (permanently entering BF16 cooldown and irreversibly latching `gmoe_buf_shadow.set_route_bias_frozen(True)` at `L15473`!) and C2/C3 expands `total_steps`, `_should_freeze_gmoe_bias` returns `False`, resuming live `route_bias` updates inside BF16 cooldown while `gmoe_buf_shadow` EMA stays permanently frozen.
- **Minimal Fix:** Distinguish explicit non-`"auto"` overrides (`explicit_override = bool(gmoe_bias_freeze_explicit and not (isinstance(_gmoe_freeze_spec, str) and _gmoe_freeze_spec.strip().lower() == "auto"))`), pass `explicit_freeze_frac=explicit_override`, and in `_should_freeze_gmoe_bias` remove `abs(float(bias_freeze_frac) - 0.90) > 1e-6` (or check `if not explicit_freeze_frac and fp8_enabled and not fp8_active: return True` first).

#### `[P2 #1]` `scripts/run_vos_study.py` Crashes With `ValueError` on `"gmoe_bias_freeze_frac": "auto"` / `"legacy"` Study Specs
- **Location:** [run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py#L852) (`L2458-L2459`, `L4352`).
- **Trigger & Impact:** Setting `"gmoe_bias_freeze_frac": "auto"` or `"legacy"` in a study JSON spec raises `ValueError: could not convert string to float: 'auto'` at `float(gmoe_bff_raw)` (`L4352`) and `f"{float(spec.gmoe_bias_freeze_frac):.6g}"` (`L2459`).
- **Minimal Fix:** Widen `VOSRunSpec.gmoe_bias_freeze_frac: float | str | None = None`, parse/validate `"auto"`/`"legacy"` strings in `load_custom_spec_file`, and emit string values directly in `build_train_cmd`.

#### `[P2 #2]` `--decoupled-zclip` Without `--zclip` Is Silently Ignored & Omitted From `training_config`
- **Location:** [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11168-L11195), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L12225-L12255), & [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L16514-L16516).
- **Trigger & Impact:** Passing `--decoupled-zclip` without `--zclip` (default `False`) bypasses all `--decoupled-zclip` validation guards (`L11185`, `L11190`, `L12228`) and silently falls back to `clip_grad_norm_(1.0)`; `training_config` also omits `decoupled_zclip`, `zclip_scalar_clip`, `total_budget_clips`, and `domain_repeat_limit`.
- **Minimal Fix:** Raise `ValueError("--decoupled-zclip requires --zclip")` at startup when `args.decoupled_zclip and not args.zclip`, and record the 4 Phase-6 config fields in `training_config`.

#### `[P2 #3]` `s_t16_loader` (`synth_t16_src_prefetcher` Wrapping `train_ds`) Omits `--total-budget-clips` / `--domain-repeat-limit`
- **Location:** [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L12159-L12178) vs [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10192-L10199).
- **Trigger & Impact:** When Stage-4 `T=16` runs with `eff_t16_real_mix_prob < 1.0`, `t16_t8_interleave_prob > 0.0`, and `--total-budget-clips <B>`, `s_t16_loader` wraps the exact same `train_ds` and `train_ds_weights` as `train_loader` (and forwards `without_replacement_domain_queues`) but omits `total_budget_clips` and `domain_repeat_limit`, leaving synthetic `T=16` draws uncapped.
- **Minimal Fix:** Forward `total_budget_clips` and `domain_repeat_limit` into `s_t16_loader_kw` at `train_vos.py:12173` matching `train_loader`.

---

### 3. Verified Clean Components (`0` Bugs Found)
- **`ShardFDLRUPool` / `PreadFilePool` & `VOSShardHandle` (`phase6_hygiene.py:71-333`, `data.py:295-475`):** Thread-safe pinned refcount + `_retired` deferred-close semantics prevent premature `os.close(fd)` races during concurrent `pread`/`posix_fadvise` vs LRU eviction/`discard`/`close_all`; `os.register_at_fork` + `_check_pid_locked` cleanly reset child pools without breaking parent FDs (verified under 6-thread race + `os.fork()`).
- **`compute_budget_scaled_domain_probs` & `budget_scale_clip_probs` (`phase6_hygiene.py:335-476`, `data.py:4298-4309`):** Sorted-key `math.fsum` + `math.nextafter` FP64 water-filling guarantees bit-identical cross-rank caps `fl(cap_d * B) <= r_d * n_d`, preserves within-domain relative weights, places `budget_scale_clip_probs` before `_init_without_replacement_queues()` so both WR and non-WR `DistributedVOSLoader` modes obey the cap, and stays strictly within `np.random.Generator.choice` sum-to-1 tolerance (`1e-12 << 1.49e-8`, verified across 300 random KKT trials).
- **`nan_safe_zero_anchor` (`phase6_hygiene.py:509-520`, `train_vos.py:15205-15212`):** `O(1)` 0-element/1-element `nan_to_num(x.float(), 0, 0, 0) * 0.0` keeps `Conv2d`/`Linear`/`cat`/`stack` producers attached for `DDP(static_graph=True)` with exact `0.0` forward delta and exact `0.0` parameter gradients even under `±Inf`/`NaN` logits.
- **`G18` C++/CUDA Kernel Mechanics (`g18_decoupled_zclip_sm103.py:82-615`) & `G14` Facade (`g14_det_ddp_cpp_and_okls_sm103.py:504-665`):** `0/0/0 B` `sm_103a` spills, zero atomics, uniform `iters` across `__syncthreads()`, exact `b_idx >= 63` `fold_overflow` per-side `folded[side]` guard without slot-63 double-counting, unconditional `bsq[i].zero_()` in `reset_step()`, whole-step `NaN`/`Inf` cross-poisoning across both `muon` and `adamw` buckets, and clean `_zclip_fork_state` / `_load_zclip_fork_state` round-trip.
- **`G18-C` `inference_mode` Cache Guards (All 8 Files):** Every audited module/instance cache (`_no_inference_cache` in `models.py` including nested RoPE tuples, `CompilableVOSLoss`, `attention_3d`, `loss_kernels_q4`, `metrics`, `nvfp4_mlp`, `nvfp4_qkv`, `gluon_tcgen05_moe`) prevents inference-tensor contamination and passes subsequent grad-mode `.backward()` cleanly.

### 4. Blind Pass-1 Verdict
- **Summary:** `1 P0 / 2 P1 / 3 P2` verified findings (`0` false positives).
- **Verdict:** **`VERDICT: FAIL (1 P0 / 2 P1)`** — Remediate `[P0 #1]`, `[P1 #1]`, and `[P1 #2]` (plus optional `[P2 #1–#3]` hardening) before granting Phase-6 lock.


---

# Phase-6 (`G18-A`/`G18-C`/`G19-A`/`G19-B`) + `G20-A` (`Pre-Memory Visibility Head`) Blind Pass-2 Audit (`#1514`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind, CPU-only `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`, zero reads of `docs/astra_*` or `.cache/tmp/astra_*`).
- **Scope Audited:**
  1. `src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py` & `g14_det_ddp_cpp_and_okls_sm103.py`
  2. `src/second_opt/vos/phase6_hygiene.py`
  3. `src/second_opt/vos/data.py` (`DistributedVOSLoader`)
  4. **NEW `G20-A`:** `src/second_opt/vos/pre_mem_vis.py` + `src/second_opt/vos/models.py` (`VOSModelConfig.vis_pre_head`, `MidTrunkDualCorrBlockV3`, `CorrHyena4DV3` hook & RNG-isolated init)
  5. `src/second_opt/vos/train_vos.py`
  6. `scripts/run_vos_study.py`
  7. `tests/test_phase6_g18_g19_port.py` & `tests/test_vos_scripts.py`

## 1. Verification of Pass-1 Remediations (6/6 Resolved)

1. **Pass-1 `[P0 #1]` (`G18DecoupledZClip` 8-Rank ZeRO-1 `classify_params` Cross-Rank Divergence) — REMEDIATED & VERIFIED:**
   - `g18_decoupled_zclip_sm103.py:821-859` unions local Muon/OKLS leaf `param_groups` with global `ShardingPlan.all_specs` (`sharding`, `_sharding`, `_matrix_sharding`, `aux_conv_sharding`, `_aux_conv_sharding`) and takes a cross-rank `dist.all_reduce(flags, op=ReduceOp.MAX)` when distributed is initialized.
   - Verified bit-identical `(CLS_MUON, CLS_ADAMW, CLS_SCALAR)` classifications across all `8` ZeRO-1 ranks on real `hyb_norokls_normuon_v3` + GMoE + `PreMemVisHead` (`255` parameters) and on 2-rank Gloo DDP without `ShardingPlan`.
   - Offline `nvcc -O3 -std=c++20 --gpu-architecture=sm_103a` + `ptxas --gpu-name=sm_103a` + `ptx_barrier_scan.scan`: `0` barrier hazards, `0` atomics/reductions, `0 B` stack, `0/0` spills (`worst_regs=32`).
2. **Pass-1 `[P1 #1]` (`ShardFDLRUPool` `fork()` Lock Hierarchy + Inside-Lock `os.open`/`close` + `EMFILE`/`ENFILE` Retry) — REMEDIATED & VERIFIED:**
   - `phase6_hygiene.py:62-112, 216-263` acquires `_DEFAULT_POOL_LOCK -> _POOLS_LOCK -> sorted(pool._lock)` in `os.register_at_fork`, performs `os.open` and `_close_fds` inside `self._lock`, and retries once after `_evict_all_idle_locked()` on `EMFILE`/`ENFILE`.
   - Verified under 4-thread concurrent `pinned()` + repeated `os.fork()` + simulated `EMFILE` recovery.
3. **Pass-1 `[P1 #2]` (`DistributedVOSLoader` WR `max(1, quota)` Repeat-Cap Overshoot) — REMEDIATED & VERIFIED:**
   - `data.py:4298-4309, 4345-4395` implements stateless cumulative Hamilton apportionment `_hamilton_apportion_wr(ep)` (`target(ep+1) - target(ep)`) when `_wr_budget_capped=True`, keeping cumulative per-domain draws strictly `<= repeat_limit * eligible_d + 1` across multi-epoch budgets with bit-exact `state_dict`/`load_state_dict` mid-epoch resume parity.
4. **Pass-1 `[P2 #1]` (`G18DecoupledZClip` Overflow-Bucket `>= 63` FP32 Overflow Cross-Poison) — REMEDIATED & VERIFIED:**
   - `g18_decoupled_zclip_sm103.py:1126-1172` folds both overflow sides upfront (`fold_overflow(0/1)`), cross-poisons `m_col0[63:64]` and `a_col0[63:64]` on-device (consumed and zeroed in `_zclip_finalize_from_buckets_kernel`), and passes `_PreFoldedSideView` to `finalize_from_hook_accum`.
5. **Pass-1 `[P2 #2]` (`optimizer_leaves` + `attach()` Stateful Parent Child-Exclusion + `reset_stats()`) — REMEDIATED & VERIFIED:**
   - `g18_decoupled_zclip_sm103.py:788-791, 1014-1052, 1072-1075`.
6. **Pass-1 `[P2 #3]` (`nan_safe_param_zero_anchor`, `_should_freeze_gmoe_bias` BF16-CD Latch, `_load_zclip_fork_state` Warning, `run_vos_study.py` Wiring) — REMEDIATED & VERIFIED:**
   - `phase6_hygiene.py:592-615`, `train_vos.py:2484-2506, 3484-3508, 10622-10628, 11200-11216, 15329-15330`, `scripts/run_vos_study.py:852, 1425-1433, 1944-1993, 2495-2519, 4188-4235, 4420-4445`.

## 2. Verification of New `G20-A` (`Pre-Memory Visibility Head`)

- **RNG-Isolated Init & Forward Parity (`src/second_opt/vos/pre_mem_vis.py:40-53`, `models.py:21322-21329`):** Verified `torch.random.fork_rng(devices=[])` leaves global RNG and 100% of shared `CorrHyena4DV3` initial weights bit-identical (`vis_pre_head=False` vs `vis_pre_head=True`), and produces bit-identical `mask_logits` and `occ_logits` in forward while publishing `out["pre_occ_logits"]` (`(B*K, T, 1)` FP32) via `vis_pre_block_output` + `vis_pre_model_output_hook` across standard, `g1_seam_fusions`, `alf_slim_h4k4`, and `apply_regional_compile(..., fullgraph=True)` forward paths.
- **Parameter Partitioning & Decoupled ZClip Routing:** All 5 `PreMemVisHead` parameters carry `_no_muon=True` (biases also `_no_weight_decay=True`), stay out of `matrix_params`, route to `CautiousAdamW`, and classify cleanly into `CLS_ADAMW` (`proj.weight`, `fc1.weight`, `fc2.weight`, `fc1.bias`) and `CLS_SCALAR` (`fc2.bias`, `numel=1 <= 16`).
- **Masked DDP-Global Visibility Loss (`pre_mem_vis.py:141-294`, `train_vos.py:15234-15251`):** Verified `K=1` and `K=3` (`use_multi_obj_idbank=True`) supervision with `eff_aux_valid_fm` & `eff_valid_loss`, `t=0` exclusion, void-frame exclusion (`no visible GT` + `ignore/non-finite pixel`), `unknown_void_frames` (index lists & bool/float tensors), exact `0.0` value and `0.0` gradient under `NaN`/`Inf` masked logits/targets, sample-weight scale invariance (`den_floor=1e-6`), and 2-rank Gloo DDP `all_reduce` denominator sync.

## 3. Pass-2 Findings (`0 P0 / 1 P1 / 2 P2`)

### `[BUG P1 #1]` Unscaled Whole-Run `--total-budget-clips` Forwarded to Secondary Loaders (`m_t16_loader`, `t16_loader`, `s_t16_loader`) Triggers Spurious Infeasible-Budget Fallback on `--t16-manifest` (`v10_t16_noleak` / `v12_t16_noleak`) and Wipes Out `--dataset-weights`
- **Location:** `src/second_opt/vos/train_vos.py:10224-10236` (`train_loader`), `11964-11976` (`m_t16_loader`), `12161-12173` (`t16_loader`), `12252-12264` (`s_t16_loader`), interacting with `src/second_opt/vos/phase6_hygiene.py:482-491` (`compute_budget_scaled_domain_probs`).
- **Trigger:** Any training run combining `--total-budget-clips <B>` (e.g., `B = 120,000–400,000` on 10-min to 2-hr 8× B300 runs) with `--t16-manifest` (such as `g24b_2_2hr_h4k4_t16_horizon` in `results_vos/specs/gen24b_2hr_scaleup.json:280` on `train_manifest_v10_t16_noleak.json`, `N = 21,564` clips, `5× cap = 107,820`; or `train_manifest_v12_t16_noleak.json`, `N = 35,928` clips, `5× cap = 179,640`).
- **Mechanism & Impact:**
  `train_vos.py` passes the raw whole-run `_g19_budget` (`total_budget_clips`) unchanged to all 4 `DistributedVOSLoader` instances (`train_loader`, `m_t16_loader`, `t16_loader`, `s_t16_loader`). While `train_loader` wraps the primary manifest (`v9_r3_noleak` `5× = 456,540`; `v11_noleak` `5× = 588,385`), `m_t16_loader` and `t16_loader` wrap `--t16-manifest` and serve only a small fraction of total clips (e.g., in `g24b_2`, Stage-4 is `20%` of steps at `mbs=4` vs `16,8,8`, `35%` T=8 interleave, `75%` real mix -> `t16_loader` actually draws only **`4.90%`** of total clips, or `~12,250` clips out of `250,000`).
  1. **Infeasible fallback wipes out domain weights (`B > 107,820` on `v10_t16_noleak`, `B > 179,640` on `v12_t16_noleak`):** On any 2-hr `g24b_2` run (`B = 250k–400k`), `compute_budget_scaled_domain_probs` sees `sum_d (5 * elig_d / B) < 1.0` on `t16_loader`, sets `feasible=False`, emits a spurious `G19BudgetInfeasibleWarning`, and executes `out[k] = caps[k] / cap_sum = elig_k / N_total` — **discarding `--dataset-weights v9_sav_long_balanced_v2` completely** on Stage-4 real T=16 (`sav` drops `0.1700 -> 0.1033`, `mosev2` `0.0454 -> 0.0307`, `lvos_v2` `0.0518 -> 0.0366`, `davis2017` `0.0117 -> 0.0050`, while `sav_long` jumps `0.3698 -> 0.5030` on `v12_t16`; on `v10_t16`, `davis2017` halves `0.0166 -> 0.0083`), even though at `t16_loader`'s actual `~12,250`-clip draw **zero** domains exceed `5×` (`feasible=True`, `0` domains capped)!
  2. **Severe over-capping when `B < 5 * N_t16` (e.g. `B = 96,000`):** Even when `cap_sum >= 1.0`, `t16_loader` (`~4.9%` share), `m_t16_loader`, and `s_t16_loader` (`~1.6%` share) enforce per-domain caps `1 / share_loader` (`~20×–60×`) tighter than `domain_repeat_limit` (cutting `davis2017` on `v10_t16` from `0.0166 -> 0.0094` when its true repeat rate at `4,704` clips is `0.43× << 5.0×`).
- **Minimal Fix:** Compute expected per-loader clip shares `(share_train, share_mono_t16, share_real_t16, share_synth_t16)` once up front before `L10224` from `(prog_stages_3d, prog_stage_mbs, clip_t, mono_multistride_t16_prob, t16_t8_interleave_prob, eff_t16_real_mix_prob, synthetic_t16_mode)` (accounting for interleaved T=8 sub-batch multiplier `max(1, target_t // clip_t)` and `2×` source clips when `synthetic_t16_mode == "concat2"`), and pass `max(1.0, float(_g19_budget) * share_loader)` into each active loader (`train_loader`, `m_t16_loader`, `t16_loader`, `s_t16_loader`).

### `[P2 #1]` `--vis-pre-head` / `--vis-pre-occ-weight > 0` Silently No-Ops on Non-`CorrHyena4DV3` Presets (Including `CorrDeltaGridV4`) and `corr_mid_requery=False`
- **Location:** `src/second_opt/vos/train_vos.py:10531-10548` and `src/second_opt/vos/models.py:21322-21329, 23664-23686`.
- **Trigger & Impact:** `train_vos.py:10531` checks `--vis-pre-occ-weight > 0` only against `args.vis_pre_head` before model construction. Only `CorrHyena4DV3.__init__` (when `self.mid_corr_block is not None`) mounts `PreMemVisHead` and registers `vis_pre_model_output_hook`; `CorrDeltaGridV4` (`models.py:23665`, which also instantiates `MidTrunkDualCorrBlockV3`) and the 12 earlier families ignore `config.vis_pre_head=True`. Passing `--vis-pre-head --vis-pre-occ-weight 0.15` on `corrdelta_v4_*` (or with `corr_mid_requery=False`) raises no error, leaves `out.get("pre_occ_logits")` as `None`, and silently drops the `G20-A` loss while recording `"vis_pre_head": True` in `summary.json`.
- **Minimal Fix:** After `raw_model = build_vos_model(...)` (`train_vos.py:10548`), fail fast if `vis_pre_head` was requested (`bool(getattr(args, "vis_pre_head", False) or extra_model_kwargs.get("vis_pre_head", False))`) and `getattr(getattr(raw_model, "mid_corr_block", None), "vis_pre_head", None) is None` (and optionally mount `PreMemVisHead` + `vis_pre_model_output_hook` in `CorrDeltaGridV4.__init__` at `models.py:23685`).

### `[P2 #2]` `run_vos_study.py` Programmatic `gmoe_bias_freeze_frac` Case/Whitespace Canonicalization & Omitted-Default (`None`) Summary Validation
- **Location:** `scripts/run_vos_study.py:1414-1434` (`_build_spec_recipe_fingerprint_payload`) and `1944-1957` (`is_valid_completed_run`).
- **Trigger & Impact:**
  1. `_build_spec_recipe_fingerprint_payload` (`L1414`) leaves `d["gmoe_bias_freeze_frac"]` unnormalized when `VOSRunSpec` is constructed directly in Python with `"AUTO"` vs `"auto"`.
  2. `is_valid_completed_run` (`L1944`) skips checking `tc["gmoe_bias_freeze_frac"]` when `expected_spec.gmoe_bias_freeze_frac is None`, even though `None` now resolves to `"auto"` (`1 - fp8_bf16_cooldown_frac`, e.g. `0.94`) on FP8 cooldown runs (`train_vos.py:10705`), so an unfingerprinted legacy summary that ran at `0.90` would pass the `tc` check.
- **Minimal Fix:** Normalize string `d["gmoe_bias_freeze_frac"] = d["gmoe_bias_freeze_frac"].strip().lower()` in `_build_spec_recipe_fingerprint_payload`, and in `is_valid_completed_run` (`L1944`) validate whenever `expected_spec.gmoe_bias_freeze_frac is not None or "gmoe_bias_freeze_frac" in tc` using `"auto" if (bool(expected_spec.fp8_linear) and float(expected_spec.fp8_bf16_cooldown_frac or 0.0) > 0.0) else "legacy"` when `expected_spec.gmoe_bias_freeze_frac is None`.

## 4. CPU Test & Verification Summary
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_phase6_g18_g19_port.py`: **`7 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_vos_scripts.py`: **`32 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scratch/audit_phase6_pass2.py`: **`6/6` verification suites passed** (cleanroom imports, `sm_103a` PTX/spill/barrier scan, 8-rank ZeRO-1 `HybOpt`+`GMoE`+`PreMemVisHead` parity, 2-rank Gloo DDP `G18` & `G20-A` collectives, multithreaded `ShardFDLRUPool` `fork()` + `EMFILE` retry + `nan_safe_param_zero_anchor`, stateless cumulative Hamilton WR + `[BUG P1 #1]` reproduction on `v10_t16_noleak`/`v12_t16_noleak`, `G20-A` RNG-isolated init/forward parity + `K=3` multi-object backward + `apply_regional_compile(fullgraph=True)`, and `run_vos_study.py` `v2` fingerprint & CLI round-trip).
- **Verdict:** **`VERDICT: FAIL (0 P0 / 1 P1)`** — All 6 Pass-1 findings (`1 P0 / 2 P1 / 3 P2`) and the new `G20-A` core head/loss are verified clean; remediate `[BUG P1 #1]` (per-loader clip-share scaling of `--total-budget-clips` for `m_t16_loader`/`t16_loader`/`s_t16_loader` + `train_loader`, plus optional `[P2 #1–#2]` hardening) before granting final Phase-6 + `G20-A` lock.


---

## Phase-6 (`G18-A` + `G18-C` + `G19-B` + `G20-A`) Blind Fixed-Point Bug Audit — Pass 3 (`2026-12-05`)

**Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & independent, CPU-only `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`, recorded BEFORE reading any peer Pass-3 report or board post)
**Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`** (`0 P0 / 0 P1 / 0 P2`, 2 non-blocking P3 observations)

### 1. Verification of Carbon Pass-2 Findings (`1 P1 / 2 P2`) & Peer Pass-2 Remediations

1. **Carbon Pass-2 `[BUG P1 #1]` — Per-Manifest Clip-Budget Scaling Across `train_ds` vs `t16_ds` Loaders (`src/second_opt/vos/train_vos.py:3644-3690, 10280-10299, 12042-12044, 12239-12241, 12325-12327`) — VERIFIED FIXED:**
   - `_compute_manifest_clip_budget_shares` analytically integrates expected clip consumption across `prog_stages_3d` and `prog_stage_mbs`, accounting for `t16_t8_interleave_prob` (`max(1, st_t // clip_t)` sub-batches per interleaved step), `mono_multistride_t16_prob`, `t16_real_mix_prob`, `has_t16_manifest`, and the `2x` T=8 source-clip draw rate when `synthetic_t16_mode == "concat2"`.
   - Both `train_ds`-backed loaders (`train_loader` and `s_t16_loader`) receive `_g19_train_budget = total_budget_clips * share_train`, and both `t16_ds`-backed loaders (`m_t16_loader` and `t16_loader`) receive `_g19_t16_budget = total_budget_clips * share_t16`. Because both loaders sharing a manifest `M` compute identical domain probabilities $p_d^{(M)}(B_M)$ obeying $p_d^{(M)}(B_M)\cdot B_M \le r_d N_d^{(M)}$ and draw $B_{M,1} + B_{M,2} = B_M$ total clips in expectation, total expected draws on manifest `M` satisfy $p_d^{(M)}(B_M)\cdot(B_{M,1}+B_{M,2}) \le r_d N_d^{(M)}$.
   - Verified against real on-disk manifests (`train_manifest_v11_noleak.json` + `train_manifest_v12_t16_noleak.json` at `total_budget_clips=175,000`, `r=5.0`, and `train_manifest_v9_r3_noleak.json` + `train_manifest_v10_t16_noleak.json` at `total_budget_clips=250,000`, `r=5.0`): `feasible=True` and `0` `G19BudgetInfeasibleWarning` across all loaders.

2. **Carbon Pass-2 `[P2 #1]` — `CorrDeltaGridV4` `PreMemVisHead` Wiring & Unsupported-Preset Fail-Fast (`src/second_opt/vos/models.py:23690-23697`, `src/second_opt/vos/train_vos.py:10619-10625`) — VERIFIED FIXED:**
   - `CorrDeltaGridV4.__init__` now mounts `self.mid_corr_block.vis_pre_head = PreMemVisHead(d_hi, ...)` and registers `vis_pre_model_output_hook` whenever `config.vis_pre_head and self.mid_corr_block is not None`.
   - `train_vos.py:10619-10625` raises an immediate `ValueError` post-`build_vos_model` if `--vis-pre-head` was requested on any preset whose model does not mount `mid_corr_block.vis_pre_head` (verified via CLI subprocess on `--model-preset iso_ws_2048_l8 --vis-pre-head`).

3. **Carbon Pass-2 `[P2 #2]` — `run_vos_study.py` Fingerprint Case-Normalization, `.12g` Formatting, `_calib_cache_key`, & `is_valid_completed_run` Hardening (`scripts/run_vos_study.py:1425-1426, 1946-2002, 2533-2545, 2792-2795`) — VERIFIED FIXED:**
   - `compute_spec_recipe_fingerprint` normalizes string `gmoe_bias_freeze_frac` with `.strip().lower()` (`"AUTO"` == `"auto"`), `build_torchrun_command` formats numeric Phase-6 CLI flags with `.12g` (preserving exact integer `total_budget_clips` up to $10^{12}$), `_calib_cache_key` keys on `decoupled_zclip`, `vis_pre_head`, and `vis_pre_occ_weight > 0`, and `is_valid_completed_run` resolves expected `gmoe_bias_freeze_frac` even when `expected_spec.gmoe_bias_freeze_frac is None` while rejecting `None`/mismatched Phase-6 summary fields.

### 2. Deep Pass-3 Verification Across All 8 Cleanroom Audit Areas

1. **FD Pool Eviction, `EMFILE`/`ENFILE` Recovery, & `register_at_fork` Lock Hierarchy (`src/second_opt/vos/phase6_hygiene.py:60-111, 336-352, 419-436`, `src/second_opt/vos/data.py:153-220`):**
   - `ShardFDLRUPool.evict_idle_fds()` safely snapshots `stale = self._check_pid_locked()` + all unpinned LRU entries (`entry.pins == 0`) under `self._lock`, closes `stale + to_close` outside `self._lock`, and returns the exact `int` count of closed FDs while preserving pinned entries untouched. `evict_default_fd_pool_idle()` sweeps all `_LIVE_POOLS` (plus the default pool).
   - `_mmap_readonly_array` (`data.py:156-161`) catches `OSError` with `errno in (EMFILE, ENFILE)`, calls `evict_default_fd_pool_idle() > 0`, retries `os.open` once when idle FDs were reclaimed, and re-raises immediately when `0` FDs were evictable (preventing infinite retry).
   - `data.py` imports `phase6_hygiene` before registering `_before_fork_lock_handles` (`data.py:215`). Under CPython's LIFO `before` / FIFO `after_in_parent` `os.register_at_fork` contract, fork acquires `_SHARD_HANDLES_LOCK -> h._lock -> _DEFAULT_POOL_LOCK -> _POOLS_LOCK -> pool._lock`, matching the strict runtime lock-acquisition DAG (`VOSShardHandle.advise_willneed` holds `h._lock` while calling `get_default_shard_fd_pool().pinned(...)`). Verified deadlock-free under 6 worker threads + 6 concurrent `os.fork()` calls.

2. **`unknown_void_frames` Across All 4 `VOSMemmapDataset` Clip Read Paths & House-Monotone Sainte-Laguë WR Queues (`src/second_opt/vos/data.py:1899-1909, 1980-1989, 2025-2034, 2051-2059, 4572-4706`):**
   - Verified `read_clip_into`, `read_clip_strided`, `read_multi_object_into`, and `read_multi_object_strided_into` under both source-frame-ID and local-slot-index `unknown_void_frames` conventions (`valid_out == 0`, `present == 0`, packed `masks == 0` on void slots).
   - Mathematically and empirically verified `_monotone_divisor_apportion_wr`: initial floor seed $q_i = \text{clamp}(\lfloor \text{lo}\cdot p_i + 0.5\rfloor - 1, 0, c_i)$ satisfies $\tau(i, q_i - 1) = (q_i - 0.5)/p_i \le \text{lo} - 1/p_i \le \text{lo} - 1.0 < \tau^*$ for all $p_i \in (0, 1]$, guaranteeing $\sum_i q_i < T$ so the min-heap pops the exact global prefix of $\tau(i, k) = (k + 0.5)/p_i$ (tie-broken by `ds_ids[i]`). Verified `0` Alabama-paradox violations across 500 randomized trials (`T = 0..150`) and `0` mid-epoch repeat-cap violations across 50 4-rank straddling-epoch (`lo_t < b_int < hi_t`) trials with bit-identical `state_dict`/`load_state_dict` resume.

3. **`PreMemVisHead` RNG Isolation & Void-Frame NaN Isolation (`src/second_opt/vos/pre_mem_vis.py:42-116`, `src/second_opt/vos/models.py:23523-23532, 23690-23697`):**
   - `PreMemVisHead.__init__` saves/restores `torch.random.get_rng_state()` around CPU `nn.Linear` allocation and initializes weights via a local CPU `torch.Generator` (`0` global CPU or CUDA RNG state advance).
   - `PreMemVisHead.forward` computes `frame_fin = torch.isfinite(x).flatten(2).all(dim=-1)`, feeds `x_safe = torch.where(frame_fin[..., None, None, None], x, 0)` into `proj`/`fc1`/`fc2` (preventing `0 * NaN = NaN` in saved backward activations), and masks output logits with `out_ok = frame_fin & frame_fin[:, :1]` so void-frame NaNs leave all 5 head parameter gradients finite and exact while genuine NaNs on `t = 0` or any supervised valid frame still propagate `NaN` into `pre_vis_occ_loss`. Verified `fullgraph=True` Dynamo compilation (`aot_eager`) with 0 graph breaks, plus `nan_safe_param_zero_anchor` on `CorrHyena4DV3` recycling branch.

4. **`G18-A` Decoupled ZClip, Cleanroom Imports, & Uniform `clip_scale == 0.0` Zero-Grad Contract (`src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py`, `g14_det_ddp_cpp_and_okls_sm103.py`, `g13_det_muon_zclip_sm103.py`, `convnext_pw_mlp_resid_sm103.py`, `alf_slim_h4k4.py`, `src/second_opt/optimizers/{common,muon,okls}.py`):**
   - Verified 0 runtime `gb300_speedup_lab` imports across 100% of `src/`.
   - Offline `nvcc -ptx -O3 -arch=sm_103a` + `ptxas --gpu-name=sm_103a -O3 -v` on `G18_KERNELS_SRC`: `0 B` stack frame, `0 B` spill stores, `0 B` spill loads, `0` `atom.`/`red.` instructions.
   - Verified `classify_params` propagates `dist.all_reduce` failures on 2-rank Gloo instead of swallowing them, `t_pack` / `t_unpack_seg_finish` validate bounds/device/dtype cleanly, and `g14_status()` inspects `_EXT_BY_ARCH`.
   - Verified every optimizer Pass-1 Triton kernel and PyTorch/CPU fallback across `CautiousAdamW` (`common.py:1295, 1349, 1396, 1451, 1504, 1567` + `_safe_scale_tensor`), `MuonOptimizer`/`NorMuon` (`muon.py:217, 733` + `_safe_scale_tensor`), `OKLSOptimizer`/`NorOKLS` (`okls.py:144` + `_safe_scale_tensor`), and `g13_det_muon_zclip_sm103.py` (`L78, 141, 199`) enforces `where(cs == 0.0, 0.0, g * cs)`. Verified end-to-end under `NaN`/`+Inf`/`-Inf` gradients in bucket 0 (`muon`/`okls`), bucket 1 (`adamw`), and bucket 2 (`scalar`): both `muon.clip_scale` and `adamw.clip_scale` become `0.0`, ZClip EMAs freeze, and 100% of model weights & optimizer states remain finite.

5. **Phase-6 600s Gate Spec (`results_vos/specs/phase6_600s_gate.json`):**
   - Verified all 5 arms (`p6_0_v11_ctrl`, `p6_1_v11_g20a_vispre_w015`, `p6_2_v11_g20a_vispre_w030`, `p6_3_v11_g18a_deczclip_lr100`, `p6_4_v11_g18a_deczclip_lr085`) load cleanly, produce 5 distinct `v2` recipe fingerprints, scale all 6 LR groups by `0.85x` in `p6_4`, and isolate step-time calibration cache keys appropriately across Control vs `G20-A` vs `G18-A`.

### 3. Non-Blocking P3 Observations (0 P0 / 0 P1 / 0 P2)

- **`[P3 #1]` Docstring Stale Note in `G18DecoupledZClip` (`src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py:974-978`):** Class docstring still mentions *"Scope: an opt-in lab API, NOT wired into train_vos `--zclip`"* from its pre-port lab origin, whereas `train_vos.py:12380-12408, 15487-15493` now wires `--decoupled-zclip` natively via `zclip.attach(optimizer)` and `torch.minimum(zclip.muon.clip_scale, zclip.adamw.clip_scale)`. Pure comment nit; zero runtime effect.
- **`[P3 #2]` Standalone Caller Non-Finite Void-Frame Guard in K=1 `_compute_k1_mem_quality_loss` (`src/second_opt/vos/train_vos.py:3621, 3636`):** Pass-3 added `nan_safe_zero_anchor` on the zero-weight branches (`iou_weight == 0` / `occ_weight == 0`) and excluded `t = 0` (`[:, t_start:, :]`). On the active `iou_weight > 0` / `occ_weight > 0` K=1 branch, `(iou_elem * vis_w).sum()` multiplies `0.0 * iou_elem` rather than `torch.where(vis_w > 0, iou_elem, 0.0)` if a standalone synthetic caller ever passed `NaN` in `pred_iou[:, 1:]` on `valid_frame_mask == False` frames. Not triggerable in real training (`uint8` shard RGB frames are always finite and Phase-6 runs K=3 `VOSMultiObjLossQ4`).

### 4. Pass-3 Verification Summary

- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/test_phase6_g18_g19_port.py`: **`9 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v -k "cautious_adamw or clip_scale" tests/test_opt_speedups.py`: **`1 passed, 1 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_vos_scripts.py tests/test_fast_stack_v1_port.py`: **`65 passed, 32 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k test_pass5_p1_6 tests/test_stage0_defaults_ema_hygiene.py`: **`1 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scratch/audit_phase6_pass3.py`: **`6/6` adversarial Pass-3 verification suites passed** (FD pool eviction + `EMFILE` retry + 6-thread `fork()` lock-hierarchy stress; 4-path `unknown_void_frames` + 500-trial Sainte-Laguë monotonicity + 50-seed 4-rank straddling-epoch cap & resume; `PreMemVisHead` RNG/NaN isolation + `CorrDeltaGridV4`/`CorrHyena4DV3` + `fullgraph=True` compile + `--vis-pre-head` unsupported-preset fail-fast; real `v11_noleak`/`v12_t16_noleak` & `v9_r3_noleak`/`v10_t16_noleak` budget feasibility; offline `sm_103a` PTX/ptxas 0-spill/0-atomics + 2-rank Gloo `classify_params` error propagation + 3-optimizer `clip_scale == 0.0` NaN/Inf safety; `phase6_600s_gate.json` 5-arm study checks).
- **Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`**


---

## Phase-6 (`G18-A` + `G18-C` + `G19-B` + `G20-A`) Blind Fixed-Point Bug Audit — Pass 4 (`2026-12-05`)

**Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & independent, CPU-only `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`, recorded BEFORE reading any peer Pass-4 report or board post)
**Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`** (`0 P0 / 0 P1 / 0 P2`, 2 non-blocking P3 defense-in-depth notes)

### 1. Line-by-Line Verification of All 8 Pass-4 Remediations

1. **Multi-Consumer Loader Clip-Budget Shares, Disjoint Integer Repeat-Cap Partitioning, & Up-Front CLI Guards (`src/second_opt/vos/train_vos.py:3530-3814, 10408-10472, 12215-12231, 12425-12441, 12524-12526, 15368-15372`):**
   - `_compute_loader_clip_budget_shares` decomposes expected clip consumption across all 5 logical consumers (`train`, `s_t16`, `m_t16`, `t16`, `lw_t16`; `sum == 1.0`), accounting for stage-gated `long_window_prob` on `t16_ds`, `has_dedicated_s_t16`, `mono_multistride_t16_prob`, `t16_t8_interleave_prob`, `t16_real_mix_prob`, and `2x` `concat2` draws.
   - `_partition_manifest_repeat_caps` partitions each manifest's integer repeat allowance `floor(r_d * n_d)` disjointly across co-consumers (`{"train": train + lw_t16, "s_t16": s_t16}` on `train_ds` and `{"m_t16": m_t16, "t16": t16, "lw_t16": lw_t16}` on `t16_ds`), preventing double-spend on small/singleton domains (`C_d == 1`). Verified `feasible == True`, `integer_feasible == True`, and `0` warnings across real `v11_noleak`+`v12_t16_noleak` (`175k`, `r=5.0`) and `v9_r3_noleak`+`v10_t16_noleak` (`250k`, `r=5.0`).
   - Up-front validation (`train_vos.py:10409-10413`) rejects non-finite or `<= 0` `--total-budget-clips` and non-finite or `< 0` `--domain-repeat-limit`.
   - `_compute_k1_mem_quality_loss` (`train_vos.py:3560-3638` — also resolving Carbon Pass-3 `[P3 #2]`): masks `piou_safe` / `pocc_safe` with `torch.where` BEFORE `F.smooth_l1_loss` / `F.binary_cross_entropy_with_logits` AND guards the weighted outputs with `torch.where`, while delegating `DDP(static_graph=True)` leaf-parameter anchoring on disabled branches to `_static_head_anchor_mods` (`nan_safe_param_zero_anchor`).
   - Synthetic-smoke prompt jitter (`train_vos.py:15368-15372`) caps `max_radius` to `min(int(base_prompt_jitter_radius), 1)` when `cur_hw <= 256`, matching `AsyncVOSBatchPrefetcher`.

2. **Rank-Synchronized `SyntheticT16BatchAdapter._mix_gen` (`src/second_opt/vos/synthetic_t16.py:2268-2341`):**
   - `self._mix_gen` is seeded identically across all DDP ranks (`int(seed) + 31337`), while keeping per-rank GPU synthesis generators distinct (`int(seed) + 10007 * int(rank)`). Verified across 8 simulated DDP ranks over 40 steps + mid-run `state_dict`/`load_state_dict` fork resume: all 8 ranks advance `real_t16_prefetcher` in exact lockstep prefix order.

3. **Cautious `MuonOptimizer` Zero-Host-Sync `clip_scale == 0.0` Parity (`src/second_opt/optimizers/muon.py:298-431, 637-696, 3060-3172`):**
   - All 4 Triton cautious kernels (`_muon_cautious_count_{contig,trans}_kernel`, `_muon_apply_{contig,trans}_kernel`) accept `ClipScale_ptr` + `HAS_CLIP_SCALE` and apply `tl.where(cs == 0.0, 0.0, g * cs)`.
   - Eager fallback (`muon.py:3158-3171`) applies `_safe_scale_tensor(g_2d, cs_eager)` and computes `c_sc` on-device without `.item()` host sync. Verified exact bit-parity against explicit zero gradients under both finite and `NaN`/`+-Inf` raw gradients across `(16, 32)`, `(32, 16)`, and `(8, 4, 3, 3)` tensors (`normuon=False/True`, `cautious_wd=False/True`, `max_padded_buckets=0/4`).

4. **Fork GC Safety, `_fork_gen` Lease Tokens, Integer WR Feasibility, Overflow-Free Sainte-Laguë Bracket, Distractor Void Masking, & Python 3.12 `mmap` Recovery (`src/second_opt/vos/data.py:153-235, 1794-2022, 4508-4658`, `src/second_opt/vos/phase6_hygiene.py:133, 153-178, 215-305, 488-511`):**
   - `_FORK_HELD_HANDLES` retains strong `(handle, lock)` tuples across `fork()` until after parent lock release / child lock reset (`del held`), preventing pre-unlock GC deadlocks when worker threads drop references concurrently with `os.fork()`.
   - `ShardFDLRUPool._fork_gen` (`_acquire_with_gen` / `_release_with_gen`) increments on `_reset_after_fork` and `_check_pid_locked`, preventing an inherited pre-fork `pinned()` exit from unpinning a post-fork child FD that reused the same integer descriptor.
   - `DistributedVOSLoader` checks integer feasibility `sum_d floor(r_d * n_d) >= B_int` directly, `compute_budget_scaled_domain_probs` handles exact tight `lim_sum == budget` boundaries cleanly, and `_monotone_divisor_apportion_wr` computes its initial `hi` bracket from the largest-share cover pivot `p_pivot` (immune to `1e-308` / `1e-320` subnormal `inf` overflow).
   - `_read_sanitized_sibling_masks` copies before zeroing void frames (`out = out.copy()`, preserving read-only `mmap` safety) across all 4 distractor assembly paths (`read_distractor_into`, `read_distractor_strided_into`, `read_multi_object_into`, `read_multi_object_strided_into`).
   - `_mmap_readonly_array` retries `mmap.mmap(fd, 0, access=mmap.ACCESS_READ)` once via `evict_default_fd_pool_idle() > 0` on `EMFILE`/`ENFILE` under the Python < 3.13 `TypeError` fallback while closing `fd` unconditionally in `finally`.

5. **Thread-Safe `meta -> to_empty` `PreMemVisHead` Init, `3e38` Void Overflow Guard, & 3-Block SPRINT (`src/second_opt/vos/pre_mem_vis.py:42-121`, `src/second_opt/vos/models.py:22198-22236`):**
   - `PreMemVisHead.__init__` constructs linear layers on `device="meta"` and materializes via `.to_empty(device="cpu")` before seeding from a private CPU `torch.Generator` — verified 100% thread-safe with 0 global RNG perturbation under 4 concurrent builder threads.
   - `PreMemVisHead.forward` isolates projection/square/hidden overflows (`phi_ok = frame_fin & phi_fin & sq_fin`, `h_fin`, `out_ok`), keeping all 5 head parameter gradients finite when a void frame overflows (`3e38`) while still surfacing `NaN` loss if `t = 0` or a supervised valid frame overflows.
   - `CorrHyena4DV3` sparse SPRINT forward (`models.py:22198-22236`) executes `mid_corr_block` and `cutie_drm` immediately after dense Block 0 when `0 == self.mid_requery_idx` (`n_layers == 3`), populating `pre_occ_logits`, `regs`, `mid_vis_gate`, and `drm_slots` with full parameter gradient coverage.

6. **`G18-A` Empty-Bucket Cross-Poison, `t_unpack_seg_finish` Partition Check, Zero `gb300_speedup_lab` Targets, & `run_vos_study.py` `_f_match` Hardening (`src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py:645-660, 973-985, 1200-1235`, `gen9_q1_v2_mxfp8_fast.py:11850-11855`, `scripts/run_vos_study.py:1946-2028, 2558-2570, 2820-2829`):**
   - `G18DecoupledZClip.clip` fallback cross-poisons `_clip_scale_buf = 0.0` and `_total_norm_buf = NaN` even when one bucket (`has0 == False` or `has1 == False`) has 0 active grads; `t_unpack_seg_finish` validates exact contiguous non-overlapping `[0, buf.numel())` tiling; class docstring updated (resolving Carbon Pass-3 `[P3 #1]`); all 3 remaining `gb300_speedup_lab.*` `__import__` targets removed from `gen9_q1_v2_mxfp8_fast.py`.
   - `run_vos_study.py` `_f_match` enforces `math.isfinite(sv_f)` (blocking `"nan"`/`"inf"` false matches) and validates effective companion defaults (`domain_repeat_limit=5.0`, `zclip_scalar_clip=2.0`, `vis_pre_focal_gamma=0.0`), formats CLI floats via `repr(float(...))` (all 5 flags verified `type=float` in `train_vos.py`), and includes `vis_pre_focal_active` in `_calib_cache_key`.

### 2. Non-Blocking P3 Defense-in-Depth Notes (0 P0 / 0 P1 / 0 P2)

- **`[P3 #1]` `G13` Deterministic Count Partial Kernels for `MN > 2^24` Under `MuonOptimizer(cautious=True)` (`src/second_opt/vos/sm103_speedups/g13_det_muon_zclip_sm103.py:92-122, 467-481`):** When `MN <= 2^24` (`16,777,216`), `_DetShim` dispatches directly to the Pass-4 patched `muon._muon_cautious_count_{contig,trans}_kernel` (`ClipScale_ptr` aware). For `MN > 2^24` (`>16.77M` elements in a single matrix with `cautious=True`, unused in `hyb_norokls_normuon_v3` which sets `cautious=False`), `_g13_muon_count_{contig,trans}_partial_kernel` still reads unscaled `G_ptrs_ptr` for `c_sc` (note `_muon_apply_{contig,trans}_kernel` still applies `tl.where(cs == 0.0, 0.0, g * cs)`, so `cs == 0.0` still produces exact `0.0` update even under `NaN`/`+-Inf` grads).
- **`[P3 #2]` Cumulative Deficit & 1-ULP Ratio Rounding at 100%-Saturated Multi-Consumer Capacity (`src/second_opt/vos/train_vos.py:3768, 3777`):** `_partition_manifest_repeat_caps` orders remainders by `target_tot[k] - assigned_tot[k]` and stores `float(base[k]) / float(n_d)`. On real manifests (`3.5x` capacity headroom), every domain cap is exact; only at synthetic `100%` capacity saturation (`manifest_budget == sum_d floor(r_d * n_d)`) with `n_d > 50,000` can `fl(fl(b/n) * n)` fall `2.9e-11` (`> 1e-12`) below `b` by 1 slot.

### 3. Pass-4 Verification Summary

- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/test_phase6_g18_g19_port.py`: **`10 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_vos_scripts.py`: **`32 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "k1_mem_quality" tests/test_gen10b_train_vos_fixes.py`: **`1 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "gen7" tests/test_vos_data_and_metrics.py`: **`2 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --output-dir <tmp> --dry-run`: **`exit 0`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scratch/audit_phase6_pass4.py`: **`6/6` adversarial Pass-4 verification suites passed** (5-way loader budget shares + 200 random multi-consumer singleton/large repeat-cap partitions + real `v11`/`v12` & `v9_r3`/`v10` feasibility; 8-rank `SyntheticT16BatchAdapter` `_mix_gen` lockstep + fork resume; Cautious Muon `cs == 0` finite/`NaN`/`+-Inf` parity across contig/trans/Conv2d/NorMuon/CWD/SB; Python 3.12 `mmap` `EMFILE` retry + pre-fork handle GC stress + 4-path distractor void masking + `1e-320` Sainte-Laguë bracket; 4-thread `PreMemVisHead` `meta -> to_empty` RNG invariance + `3e38` BF16 void overflow + `_compute_k1_mem_quality_loss` + 3-block SPRINT forward/backward; `G18` empty-bucket cross-poison + 0 `gb300_speedup_lab` imports + sidecarless `_f_match` `NaN`/`Inf`/companion-default rejection).
- **Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`**

---

## Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`) — Blind Fixed-Point Audit Pass 5 (`2026-12-05`)

**Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly independent blind Pass-5 audit — zero reads of `docs/astra_*`, `.cache/tmp/astra_*`, or peer Pass-5 board posts prior to recording findings; strictly CPU-only `CUDA_VISIBLE_DEVICES=""`; strictly read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`).

**Verdict:** **`VERDICT: FAIL (0 P0 / 2 P1)`** (`0 P0`, `2 P1`, `1 P2`).

---

### 1. Verified Blocking P1 Bugs (`0 P0 / 2 P1`)

#### `[BUG P1 #1]` `SharedManifestDomainCapPool` Lacks Prefetch-Lookahead Rewind/Refund Across `flush_gpu_queue` / Stage Switches / `--save-fork-frac` AND Double-Charges Same-Manifest `LongRecordingWindowSampler` Draws
- **Exact Locations:**
  - `src/second_opt/vos/data.py:5361-5423` (`DistributedVOSLoader.state_dict` / `load_state_dict` — `if self._shared_quota_pool is None:` skips pool rewind completely)
  - `src/second_opt/vos/data.py:6289-6302, 6349-6371, 6856-6931` (`AsyncVOSBatchPrefetcher.set_target_size`, `flush_gpu_queue(flush_host=True, rewind_to_consumed=True)`, `set_long_window_config`)
  - `src/second_opt/vos/train_vos.py:10547-10561, 10754-10826, 12785-12790, 14589-14596, 15118-15157, 15398-15407`
  - `src/second_opt/vos/data.py:5542-5587, 6514` (`next_indices()` + `fill_host_buffers()` -> `lw_sampler.sample_window(...)`)
- **Trigger (Active on ALL 5 Arms of `results_vos/specs/phase6_600s_gate.json`!):**
  - `phase6_600s_gate.json` sets `"without_replacement_domain_queues": true`, `"total_budget_clips": 175000.0`, `"domain_repeat_limit": 5.0`, `"prefetch_slots": 12`, `"gpu_queue_depth": 4`, `"micro_batch_size": 4`, `"prog_res_stages": "256:8:0.06,384:8:0.16,512:8:0.58,512:16:0.20"`, `"prog_res_mbs": "16,8,8,4"`, `"long_window_prob": 0.25`, `"long_window_stage_hw": 512`, and `"t16_manifest"` / `"long_window_manifest"` (`v12_t16_noleak.json`), activating `_g19_train_pool` (`v11_noleak.json`, `H=512`, smallest domains `songdo_traffic=8`, `nps_drones=9` -> per-rank `_local_caps = 5..6` on `8× B300`) and `_g19_t16_pool` (`v12_t16_noleak.json`, `H=512`, smallest domains `animaltrack=4`, `songdo_traffic=6`, `nps_drones=9`, `ua_detrac=9` -> per-rank `_local_caps = 2..6` on `8× B300`).
- **Three Verified Failure Mechanisms & End-to-End CPU Repros (`scratch/audit_phase6_pass5.py` Suite 1):**
  1. **Unrewound Prefetch Drops on Init `set_target_size(256)` & Every Stage / Long-Window Flush (`data.py:5400, 6369`):**
     - Immediately upon `prefetcher = AsyncVOSBatchPrefetcher(train_loader, ...)` (`train_vos.py:10822`), daemon `_worker_loop` pops up to `n_slots = 12` host batches (`48` clips/rank) from `_g19_train_pool` while `val_ds`, `lw_ds`, `t16_ds`, and `s_t16_loader` open on disk. Before Step 1 even starts, `_apply_stage_aug_guards(256, 8, 16)` (`train_vos.py:12790`) calls `prefetcher.set_target_size(256)` (`512 -> 256`), invoking `flush_gpu_queue(flush_host=True, rewind_to_consumed=True)` (`data.py:6301`). Likewise, every ProgRes transition (`256:8 -> 384:8 -> 512:8` + `set_long_window_config` -> `512:16`, `train_vos.py:15398-15407`) drains all `12` host slots + `4` GPU-staged `mbs=16/8` batches (`up to 112 clips/rank = 896 clips across 8 GPUs` per flush!).
     - Because `DistributedVOSLoader.load_state_dict` skips `self._shared_quota_pool` (`if self._shared_quota_pool is None:` at `data.py:5400`), **zero discarded clips or repeat-cap units are ever returned to `SharedManifestDomainCapPool`** (or `LongRecordingWindowSampler`):
       - **Run-to-run / rank-to-rank thread-race non-determinism from Step 1:** How many of the `12` host slots `_worker_loop` popped between `train_vos.py:10822` and `12790` (and before each stage switch) depends on OS thread scheduling vs I/O jitter.
       - **Without-replacement domain-queue drop:** `~2,500–3,500` clips across init + 3 stage transitions on 8 GPUs permanently advance `_row_pos` without ever being trained on.
       - **Repeat-cap starvation & early `_rem_cap_total == 0` unlock:** Every discarded batch permanently decrements `_rem_cap[i]` and `_rem_cap_total`. In CPU Repro 1 (`d_rare` `cap = 2`, `n_slots = 12`), `set_target_size(16)` before Step 1 burns **100% (`2/2`)** of `d_rare`'s entire run cap (`rare_trained == 0`), and globally `_rem_cap_total` hits `0` early, switching `_pop_next_domain_locked` to `_heap_uncapped` before `total_budget_clips` clips are actually consumed.
  2. **Broken `--save-fork-frac` / `--resume-from-fork` Lookahead State & Unlocked Save (`train_vos.py:14589-14596, 15118-15157`):**
     - At fork save (`train_vos.py:14590-14596`), `_mq_obj.state_dict()` is called **without** holding prefetcher `_worker_op_lock`s while background workers actively mutate `_mq_obj`, and snapshots `_mq_obj`'s **post-lookahead** state (after `12..28` unconsumed host/GPU prefetch slots across `prefetcher`, `mono_t16_to_t8_prefetcher`, `real_t16_prefetcher`, and `synth_t16_src_prefetcher` were popped) rather than the **post-consumed** state at `fork_step`.
     - On `--resume-from-fork` (`train_vos.py:15118-15157`), queues are drained and `pool.load_state_dict` restores that post-lookahead cursor, so `step = fork_step + 1` **skips all `12..28` prefetched batches** (`b3_uninterrupted != b3_resumed` verified in CPU Repro 1c-ii).
  3. **Same-Manifest `LongRecordingWindowSampler` Double-Charge & Overwritten `train_loader` Cap Burn (`train_vos.py:10812-10813`, `data.py:5542-5587, 6514`):**
     - When `--long-window-manifest` is omitted or equals `--train-manifest` (`_g19_lw_uses_train == True`), `train_vos.py:10812-10813` passes `_g19_train_pool` to **both** `train_loader` (`shared_quota_pool`) and `prefetcher` (`long_window_quota_pool`). `next_indices()` (`data.py:6514`) decrements `_rem_cap[dom]` first, and `fill_host_buffers` -> `lw_sampler.sample_window(dom_name, ...)` (`data.py:5546 -> 1521/1474`) calls `_g19_train_pool.try_consume_domain(...)` a **second time** for the same slot `b` — completely blocking long-window draws whenever `_rem_cap[dom] == 1` (`rare_lw == 0` verified in CPU Repro 1c-iii) and double-charging `_rem_cap` & `_drawn` (`2` units per `1` sample) otherwise. Even when `lw_ds` is `t16_manifest` (`phase6_600s_gate.json`), overwriting slot `b` with a `lw_ds` window still burns the unused `c_idx` row & cap popped from `_g19_train_pool`.
- **Minimal Surgical Fix:**
  - Attach a lightweight per-batch **draw receipt** `[(pool_ref, dom_active_i, row_id, used_cap), ...]` (covering both `draw_indices` and any `LongRecordingWindowSampler` consumption, while immediately refunding any `indices[b]` row/cap overwritten by `lw_sampler` inside `fill_host_buffers`!) onto each `_HostSlot`, `_GPUStageSlot`, and `_gpu_ready_meta` entry.
  - Add `SharedManifestDomainCapPool.refund_draws(receipt)` (returning `row_id` to a per-domain `deque` `_returned_rows[i]` consulted before `_row_pos[i]`, decrementing `_drawn[i]`, restoring `_rem_cap[i]` / `_rem_cap_total`, and pushing updated priorities to `_heap_capped` / `_heap_uncapped`), invoked whenever unconsumed slots are dropped in `_drain_queues_locked`, stale-`config_gen` drops (`_worker_loop` / `_run_aug_on_staged` / `next_batch`), or `fill_host_buffers` LW replacement.
  - At fork save (`train_vos.py:14580-14596`), acquire `_worker_op_lock` across all active prefetchers and serialize `pool.consumed_state_dict(unconsumed_receipts)` (applying in-queue unconsumed receipts onto a copy of `pool.state_dict()`, including `_returned_rows`) so `--resume-from-fork` restores the exact post-consumed `fork_step` state deterministically.

---

#### `[BUG P1 #2]` `MemQualityHead.forward` Invalid/Void-Frame `NaN`/`Inf` Readout Still Poisons Upstream `mid_readout_proj`, `mid_mask_head`, `prompt_ptr`, and Valid `t = 0` Trunk Parameter Gradients
- **Exact Locations:**
  - `src/second_opt/vos/hier_rec_mem_triton.py:2299-2310, 2332-2421` (`MemQualityHead._extract_cue` & `MemQualityHead.forward`)
  - Live caller: `src/second_opt/vos/models.py:20320-20340` (`MidTrunkDualCorrBlockV3.forward` -> `mr_tok = self.mid_readout_proj(mid_normed)` -> `self.mem_quality(mid_readout_k, p_mid_k, prompt_ptr=None, corr_cues=mq_cues, valid_objects=valid_objects)`)
- **Trigger & Root Cause:**
  - Pass 5 added `row_fin_bkt` and `feat_safe = torch.where(row_fin_bkt.unsqueeze(-1), feat_valid, 0)` at `hier_rec_mem_triton.py:2415-2420` (and `test_pass5` at `tests/test_phase6_g18_g19_port.py:1263-1282` checked only `mqh.named_parameters()`).
  - However, `readout_k`, `probs_s16_k`, `prompt_ptr`, and `corr_cues` are **unsanitized** in lines `2332-2401` **above** line `2420`:
    1. **Cross-frame `NaN` leak into valid prompt frame `t = 0` (`mid_readout_proj` + all upstream trunk blocks):** At `hier_rec_mem_triton.py:2349`, `anc_ref = fg_vec[:, :, 0:1, :].expand(B, K, T, D)` (or `prompt_ptr.float().unsqueeze(2).expand(...)` at `L2347`) broadcasts **valid frame `t = 0`** across all `t = 0..T-1`. When an invalid/void frame `t = 2` (`valid_frame_mask[0, 2] == False`) has `NaN`/`Inf` in `readout_k[:, :, 2]`, `fg_u[:, :, 2]` is `NaN`. Masking `feat_valid` via `torch.where` at `L2420` sends `grad = 0.0` into `ptr_cos[:, :, 2] = (fg_u * anc_u).sum(-1)` (`L2353`) and `ptr_l2` (`L2354`). Backward multiplies `0.0 * fg_u[:, :, 2] = 0.0 * NaN = NaN` into `anc_u[:, :, 2]`, and `.expand()` backward sums `NaN` directly into **valid frame `t = 0`** (`fg_vec.grad[:, :, 0] = NaN` / `prompt_ptr.grad = NaN`). Even on `test_pass5`'s exact tensor (`tests/test_phase6_g18_g19_port.py:1264-1280`), `ro_in.grad[:, :, 0]` is all `NaN`, and in `MidTrunkDualCorrBlockV3` (`models.py:20320`), `mid_readout_proj.weight.grad`, `mid_readout_proj.bias.grad`, and valid `t = 0` upstream trunk gradients become `NaN`!
    2. **Same-frame `NaN` leak into `probs_s16_k` (`mid_mask_head`):** `torch.bmm(w_norm, r_tok)` (`L2342`) and `_extract_cue` `(val * w_norm)` (`L2306, 2308`) multiply `grad = 0.0` by `NaN` `r_tok`/`val`, poisoning `w_norm.grad[:, :, 2] = NaN` -> `probs_s16_k.grad[:, :, 2] = NaN` -> `mid_mask_head.weight.grad = NaN`!
- **End-to-End CPU Repro (`scratch/audit_phase6_pass5.py` Suite 2):** Verified that with `vf = [[True, True, False]]` and `ro_k_in = torch.where(vf, mr_tok, float("nan"))` (zero autograd edge from `mr_tok` on `t = 2`), `ql.backward()` yields finite `mqh` params yet `mid_readout_proj.weight.grad`, `mid_readout_proj.bias.grad`, `mid_mask_head.weight.grad`, `prompt_ptr.grad`, and `mid_clean.grad[:, 0]` are all `NaN`.
- **Minimal Surgical Fix (Mirroring `PreMemVisHead.forward` at `pre_mem_vis.py:77-88`):**
  - At the very top of `MemQualityHead.forward` (`hier_rec_mem_triton.py:2331`), compute per-`(B, K, T)` input finiteness `ro_fin = torch.isfinite(readout_k).flatten(3).all(dim=-1)`, `pr_fin = torch.isfinite(probs_s16_k).flatten(3).all(dim=-1)`, and (when `prompt_ptr is not None`) `ptr_fin = torch.isfinite(prompt_ptr).all(dim=-1).unsqueeze(-1)` (else `ro_fin[:, :, :1]`), sanitize `readout_k`, `probs_s16_k`, `prompt_ptr`, and `_extract_cue` `val` tensors via `torch.where(fin, x, 0)` **before** `w`, `torch.bmm`, `_safe_l2_normalize`, `ptr_cos`/`ptr_l2`, and `(val * w_norm)`, and intersect `in_fin_bkt = ro_fin & pr_fin & ptr_fin.expand(B, K, T) & cues_fin` into `row_fin_bkt` and `out_ok` (`L2415, 2435`) so non-finite valid-object frames still emit `NaN` in `pred_iou`/`pred_occ` while invalid frames produce exact `0.0` upstream gradients everywhere.

---

### 2. Verified P2 Bug (`1 P2`)

#### `[BUG P2 #1]` Legacy `mix_gen` Fork-Resync Cursor Alignment Leaves Stale `_last_consumed_loader_state` (Reverted by Next Stage Switch) & Mutates Loader Outside `_worker_op_lock`
- **Exact Location:** `src/second_opt/vos/train_vos.py:15173-15181`
- **Trigger & Impact:** When resuming a pre-Pass-4 fork (`t16_legacy_mix_resynced == True`) under DDP where ranks had diverged on `real_t16` / `synth_t16_src` cursors, lines `15178-15180` call `_ldr.load_state_dict(_aligned_st)` followed by `_pf_obj.flush_gpu_queue(flush_host=True, rewind_to_consumed=False)`. Because `load_state_dict` runs outside `_pf_obj._worker_op_lock` (racing `_worker_loop`) and `flush_gpu_queue(..., rewind_to_consumed=False)` does **not** update `_pf_obj._last_consumed_loader_state`, `_pf_obj._last_consumed_loader_state` retains the pre-alignment lagging cursor. Any stage transition (`will_stage_switch_next` or Stage-4 entry at `train_vos.py:15405-15407`) calling `_pf_obj.flush_gpu_queue()` (`rewind_to_consumed=True`) before `_pf_obj.next_batch()` rewinds `_ldr` straight back to the unaligned lagging cursor (reproduced in `scratch/audit_phase6_pass5.py` Suite 3: aligned cursor `10` rewound back to `2`).
- **Minimal Surgical Fix:** Replace lines `15178-15180` with `_pf_obj.restore_loader_state(_aligned_st)` (which acquires `_worker_op_lock`, drains host+GPU queues, calls `self.loader.load_state_dict`, and updates `_last_consumed_loader_state` atomically).

---

### 3. Pass-5 Remediations Verified Clean (`0` Regressions)

1. **Static Symbol & Definite-Assignment Scope Safety Across All 9 Phase-6 Files:** CPython `symtable` + control-flow definite-assignment check verified `0` missing globals (`warnings` and `G19BudgetInfeasibleWarning` imported cleanly in `data.py:51`; `int(cur_target_hw)` verified in `train_vos.py:15657` + 1-step `--synthetic-smoke --prompt-jitter-prob 1.0 --img-size 256` subprocess exit `0`).
2. **Exact Multi-Consumer & Multi-Rank Integer Repeat-Cap Apportionment (`data.py:4441-4494, 5086-5232`, `train_vos.py:3648-3852`):**
   - `_partition_caps_across_ranks` (`data.py:4441`): verified across 200 randomized `(world_size, domains, budgets)` trials + live `v11_noleak` & `v12_t16_noleak` manifests on `world_size=8` (`sum_r caps == global_caps`, disjoint `offsets_by_rank`, exact per-rank feasibility whenever `sum(global_caps) >= budget_int`).
   - `_partition_manifest_repeat_caps` (`train_vos.py:3738`): verified across 200 randomized trials (`exact math.floor`, largest-remainder integer budgets without `max(1.0, ...)` inflation, capacity-constrained balancing transfers, and 1-ULP `Fraction(r_val) * n >= c_dk` with `floor(r_val * n) == c_dk`).
   - `_monotone_divisor_apportion_wr` (`data.py:5086`) & `_cum_wr_quotas` (`data.py:5168`): log-space bracket/bisection + exact `Fraction(2*k + 1) / Fraction(p_i)` min-heap handles extreme share ratios `[1.0, 1e-308, 2e-308]` (`[1, 6, 13]` on `20` slots) without tie collapse, and splits interior `b_int` & `cap_sum` boundaries cleanly.
   - `_compute_loader_clip_budget_shares` (`train_vos.py:3658`) defaults `use_second_batch=False`, `--long-window-stage-hw 0` is preserved without falsy `or 512` clobber (`train_vos.py:10319, 10511`), and `--total-budget-clips` / `--domain-repeat-limit` are validated before `if args.synthetic_smoke:` (`train_vos.py:10374-10381`).
3. **`phase6_hygiene.py` `_FDLease(int)` Fork Safety & Exact `Fraction` Water-Filling (`phase6_hygiene.py:48-55, 277-308, 446-550`):**
   - `_FDLease(int)` preserves `isinstance(fd, int) == True` and `os.pread(fd, ...)` compatibility while carrying `_fork_gen` so inherited parent leases never unpin child FDs across `os.fork()`.
   - `compute_budget_scaled_domain_probs` exact `Fraction` feasibility + clamped `cap_sum` handles `0.9999999999999` hidden deficit (`G19BudgetInfeasibleWarning`), `B=1e-14`/`r=0` (`0` `ZeroDivisionError`), `r=1e308` (`0` `OverflowError`), and non-dyadic boundary `lim_sum_exact == budget_exact` (`5` domains of `n=1, r=1, B=5`).
4. **`PreMemVisHead.forward` Dual-Dtype Void Isolation & `_compute_k1_mem_quality_loss` Sanitization (`pre_mem_vis.py:72-127`, `train_vos.py:3611-3618`):**
   - `PreMemVisHead.forward` checks finiteness in both `x.dtype` and `compute_dt` (`autocast` or `proj.weight.dtype`) before `self.proj(x_safe)`, keeping **all** `PreMemVisHead` parameters, upstream trunk `nn.Linear` weights, `z[:, 0]`, and `prompt_mask` gradients 100% finite under void-frame `NaN`, `+-Inf`, and `finfo(fp32).max` (`3.40e38`) under BF16 autocast, while surfacing `NaN` loss if `t = 0` or a valid frame overflows.
   - `_compute_k1_mem_quality_loss` sanitizes non-finite/non-positive `sample_weights` and `valid_frame_mask` via `torch.where` (`0.0` loss on all-invalid batches with `NaN` `sample_weights`).
5. **Negative Strided Index Normalization, `SyntheticT16BatchAdapter` Stamp, `G18` Empty-Bucket Invariance & `sm_103a` PTX, and `run_vos_study.py`:**
   - Verified negative `frame_indices` (`-1`, `-2`, `-t_src`) normalize identically to positive indices before `unknown_void_local` masking across `_read_sanitized_sibling_masks`, `read_multi_object_strided_into`, and `read_clip_strided`.
   - `SyntheticT16BatchAdapter` stamps `"mix_gen_rank_synced": True` and deterministically resyncs legacy states across all 8 ranks (`synthetic_t16.py:2290, 2306-2312`).
   - `G18DecoupledZClip` (`g18_decoupled_zclip_sm103.py:637-670, 1217-1240`): `t_unpack_seg_finish` validates `buf.numel() > 0`, `tab.numel() > 0`, and `slot_m`/`slot_a` before `launch_seg`; finite scalar grads leave empty Muon/AdamW bucket `_step_buf` / `_mu` / `_var` untouched while non-finite scalar grads still cross-poison both buckets (`clip_scale == 0.0`, `last_total_norm == NaN`); offline `nvcc -ptx -O3 -arch=sm_103a` + `ptxas --gpu-name=sm_103a -O3 -v` verified `0` stack/spill bytes and `0` `atom.`/`red.` instructions.
   - `scripts/run_vos_study.py:1946-2031, 2550-2555`: strict zero-vs-positive check on `vis_pre_occ_weight` & `vis_pre_focal_gamma`, plus lossless `repr(float(...))` formatting for numeric `gmoe_bias_freeze_frac`.

### 4. Pass-5 Verification Summary

- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/test_phase6_g18_g19_port.py`: **`11 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v -k "cautious_adamw or clip_scale" tests/test_opt_speedups.py`: **`1 passed, 1 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_vos_scripts.py`: **`32 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "k1_mem_quality" tests/test_gen10b_train_vos_fixes.py`: **`1 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "gen7 or long_window or without_replacement" tests/test_vos_data_and_metrics.py`: **`2 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --output-dir <tmp> --dry-run`: **`exit 0`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scratch/audit_phase6_pass5.py`: **`6/6` adversarial Pass-5 verification & bug-repro suites passed**.
- **Verdict:** **`VERDICT: FAIL (0 P0 / 2 P1)`**


---

## Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`) — Blind Fixed-Point Bug Audit Pass 6 (`2026-12-06`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & independent, `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`).
- **Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`** (`2` non-blocking `P2` edge-case hardening notes documented below; zero blockers for Phase-6 600s Matched-Effort Gate launch).

### 1. Pass-6 Remediations Verified Clean (`0 P0 / 0 P1`)

1. **Receipt-Based Quota Refund/Reclaim & Multi-Prefetcher Fork Parity (`src/second_opt/vos/data.py:4860-4934, 5995-6023, 6800-6914`, `src/second_opt/vos/train_vos.py:14768-14815, 15274-15321`):**
   - **Reverse-`draw_seq` Receipt Refunds (`data.py:4595-4628, 6800-6863`):** `_HostSlot`, `_GPUStageSlot`, and `_gpu_ready_receipts` track exact `(pool, dom_active_i, row_id, used_cap, lw_info, draw_seq)` receipts through `stack_k >= 1` (`mbs` `16 -> 8 -> 4`), H2D staging, and GPU augmentation queues; `_refund_draw_receipt` sorts descending by monotonic `draw_seq` so `_returned_rows[di].appendleft(row_id)` and `lw_sampler.refund_entry_draw` restore exact FIFO draw order across `set_target_size`, `set_batch_size`, `set_long_window_config`, `flush_gpu_queue`, and `restore_loader_state` (`scratch/audit_phase6_pass6.py` Suite 1: `24/24` unique clips conserved across `mbs: 4 -> 2 -> 1` flushes with `0` cap loss).
   - **Atomic Same-Manifest & Cross-Manifest LW Quota Accounting (`data.py:5987-6023`):** Same-manifest LW replacement enforces strict global lock order (`lw_sampler._draw_lock` -> `base_pool._lock`), tentatively refunds the base draw (`enabling singleton LW domains with local_cap == 1`), calls `lw_sampler.sample_window(..., receipt_out=lw_box)`, and calls `base_pool.reclaim_draw(...)` on `None`; cross-manifest LW draws from `lw_sampler` first and refunds `base_pool` only when `picked is not None` (`scratch/audit_phase6_pass6.py` Suite 3: concurrent 2-prefetcher `"sav" -> "sav_long"` alias + reclaim conserved exact `[20, 10, 10]` and tight `sav_long=6` caps with `0` deadlocks).
   - **Lock-Consistent Multi-Prefetcher Fork Save & Resume (`train_vos.py:14768-14815, 15274-15321`):** Fork save acquires `_worker_op_lock` across all 4 prefetchers (`prefetcher`, `mono_t16_to_t8_prefetcher`, `real_t16_prefetcher`, `synth_t16_src_prefetcher`), collects `pending_unconsumed_receipts_locked()`, and snapshots deduplicated pools (`_g19_train_pool`, `_g19_t16_pool`, `_g19_lw_pool`, `_g19_t16_lw_pool`) via `state_dict_with_refunds`; fork resume increments `_config_gen` and drains all 4 prefetchers with `refund_receipts=False` under joint `_worker_op_lock` before `load_state_dict` (`scratch/audit_phase6_pass6.py` Suite 2: exact `18 -> 36` clip conservation across shared `T=8` and `T=16/LW` pools).
   - **Shared `v12_t16_noleak` Dataset/Pool Reuse & Positive-Weight Budget Partitioning (`train_vos.py:3688-3855, 10811-10924, 12453-12782`):** Confirmed zero `lw_t16` double-counting on `train_ds`, shared `lw_ds` / `_g19_t16_pool` across `lw_sampler` + `mono_t16_to_t8_prefetcher` + `real_t16_prefetcher` in `phase6_600s_gate.json`, standalone `enforce_caps_only=True` LW cap pools persisted in `manifest_quota_states`, zero-weight domain filtering in `_positive_weight_domain_counts`, and pre-`mkdir` validation of `--domain-repeat-limit` / `--total-budget-clips`.

2. **Exact Rational KKT Divisor Apportionment, Interleaved 8-Rank Stride & Pool Hygiene (`src/second_opt/vos/data.py:4504-4788, 5470-5555`):**
   - **O(D^2) Exact `Fraction` Water-Filling + Primal-Dual KKT Swap Certificate (`data.py:5470-5555`):** Verified bit-exact equality against a step-by-step exact `Fraction` Webster heap oracle across `500` randomized trials (including `[1.0, 1e-308, 2e-308]`, exact ties, and capped/uncapped regimes) plus O(D^2) termination at `total_slots = 10**16 + 137` (`scratch/audit_phase6_pass6.py` Suite 4).
   - **Interleaved DDP Rank Stride & Bounded O(D) State (`data.py:4504-4568, 4780-4892, 4630-4645`):** Verified on live `train_manifest_v11_noleak.json` (`117,677` clips) across `world_size=8` that `sum_r _rem_cap[di] == 5 * N_d` for every domain and first-pass draws across all 8 ranks are `100%` disjoint; verified O(D) `_prio` array (zero lazy-heap growth), `<= D` `_perm_cache`, boundary-safe capped/uncapped batch shuffle, strict `load_state_dict` validation, and `os.register_at_fork` child lock reset.

3. **`MemQualityHead`, `_compute_k1_mem_quality_loss` & `PreMemVisHead` Invalid-Frame / FP16 Safety (`src/second_opt/vos/hier_rec_mem_triton.py:2299-2506`, `src/second_opt/vos/pre_mem_vis.py:66-135`, `src/second_opt/vos/train_vos.py:3611-3625`):**
   - Verified top-of-`MemQualityHead.forward` sanitization of `readout_k`, `probs_s16_k`, `prompt_ptr`, and `_extract_cue`, dual-dtype (`out_dtype` & `compute_dt`) pre-`LayerNorm` finiteness gating, and pre-`NaN` `q_score_clean` / `write_scale_clean` computation: under invalid-frame `NaN`, `70000.0` (FP16 overflow), and padded-object `Inf`/`NaN` across FP32, BF16, and FP16 CPU autocast, all `MemQualityHead` parameter grads, `readout_k.grad` (including `t = 0`), `probs_s16_k.grad`, `occ_logit_mid`, and `_compute_k1_mem_quality_loss` (`sw_clean / sw_clean.amax().clamp_min(1.0)` at `1e12` scale) remain `100%` finite (`scratch/audit_phase6_pass6.py` Suite 5).
   - Verified `PreMemVisHead.forward` zero-norm `phi_has` mask + `clamp_min(1e-4)` produces finite logits and gradients when `t = 0` features are all-zero under FP16 autocast.

4. **`phase6_hygiene.py`, `G18DecoupledZClip` & `run_vos_study.py` (`src/second_opt/vos/phase6_hygiene.py:48-58, 490-645`, `src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py:1106-1220`, `scripts/run_vos_study.py:1945-2040`):**
   - Verified `_FDLease.__reduce__` (`copy.deepcopy` & `pickle` roundtrip), `1e305` weight rescaling + `OverflowError -> math.inf` guard + strict `out[k] <= caps[k]` in `compute_budget_scaled_domain_probs`, and `1e-320` subnormal per-domain rescaling in `budget_scale_clip_probs` (`scratch/audit_phase6_pass6.py` Suite 6).
   - Verified `G18DecoupledZClip.clamp_scalars_` `finfo(g.dtype).max` bound on FP16 scalar grads (`scalar_clip=1e5`), empty-side hook/fallback skip + cross-poisoning, and offline `nvcc -arch=sm_103a` + `ptxas --gpu-name=sm_103a -O3 -v` (`0` stack/spill bytes, `0` `atom.`/`red.` instructions; `scratch/audit_phase6_pass6.py` Suite 7).

---

### 2. Non-Blocking P2 Hardening Notes (`0 P0 / 0 P1 / 2 P2`)

1. **`[P2 #1]` Cross-Resuming a Legacy Pre-Pool Fork (`saved_manifest_quota_states is None`) Into a Multi-Prefetcher `SharedManifestDomainCapPool` Run (`src/second_opt/vos/train_vos.py:15301-15343`):**
   - **Condition:** Never triggers in Phase-6 runs or any fork saved with `manifest_quota_states` / `mix_gen_rank_synced=True`. Only if cross-resuming an old pre-Phase-6 fork checkpoint (`saved_manifest_quota_states is None`, `delegated_to_shared_pool` absent) while newly enabling `--without-replacement-domain-queues --total-budget-clips ...` with two prefetchers sharing one pool (e.g. `prefetcher` + `synth_t16_src_prefetcher` sharing `_g19_train_pool`), sequential `restore_loader_state` calls at `L15311` fast-forward the pool for `primary` before `synth_t16_src` refunds its initial step-0 prefetched host slots (`scratch/audit_phase6_pass6.py` Suite 8a), and `L15341` (`t16_legacy_mix_resynced`) inspects `_pf_obj.pending_unconsumed_receipts_locked()` without co-consumers' pending receipts.
   - **Optional Hardening:** Also enter the joint `_worker_op_lock` pre-drain block (`L15275-15285`, with `refund_receipts=True`) when `saved_manifest_quota_states is None` and any shared pool is active, holding all 4 `_worker_op_lock`s across `L15301-15379`.

2. **`[P2 #2]` `DistributedVOSLoader._monotone_divisor_apportion_wr` Direct Call With Zero-Share Entry & Positive Cap (`src/second_opt/vos/data.py:5489-5528`):**
   - **Condition:** Internal callers (`SharedManifestDomainCapPool` and `DistributedVOSLoader`) pre-filter `dom_share > 0.0`, so live training is unaffected unless an unnormalized `1e-320 / 1e20` share underflows to `0.0` in float64 or `_monotone_divisor_apportion_wr` is called directly with `norm_shares[i] == 0.0` and `caps[i] > 0`. When `sum_{i in active} eff_caps[i] < total_slots < sum_i eff_caps[i]`, `L5490` (`if t_tot >= cap_sum:`) is `False` while all `active` domains lock at cap, causing `min(i for i in active if quotas[i] < eff_caps[i])` at `L5525` to raise `ValueError: min() iterable argument is empty` (`scratch/audit_phase6_pass6.py` Suite 8b).
   - **Optional Hardening:** Compute `active_cap_sum = sum(eff_caps[i] for i in active)` after `L5495` and return `[eff_caps[i] if i in active_set else 0 for i in range(n_d)]` when `t_tot >= active_cap_sum`.

---

### 3. Pass-6 Verification Summary

- Static CPython `symtable` + AST check across all 9 Phase-6 files: **`0` missing globals, `0` scope errors**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/test_phase6_g18_g19_port.py`: **`12 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v -k "cautious_adamw or clip_scale" tests/test_opt_speedups.py`: **`1 passed, 1 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_vos_scripts.py`: **`32 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "k1_mem_quality" tests/test_gen10b_train_vos_fixes.py`: **`1 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "gen7 or long_window or without_replacement" tests/test_vos_data_and_metrics.py`: **`2 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --output-dir <tmp> --dry-run`: **`exit 0` across all 5 arms (`p6_0`..`p6_4`)**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scratch/audit_phase6_pass6.py`: **`8/8` adversarial Pass-6 stress & verification suites passed** (`48 passed, 5 skipped` across pytest + `8/8` adversarial suites).
- **Final Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`**


---

## Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`) — Blind Fixed-Point Bug Audit Pass 7 (`2026-12-06`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & independent, `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`).
- **Verdict:** **`VERDICT: FAIL (1 P0 / 1 P1)`**

---

### 1. Verified Blocking Bugs (`1 P0 / 1 P1`)

#### `[BUG P0 #1]` Infinite Livelock (`100%` CPU Spin / Permanent Hang) in `AsyncVOSBatchPrefetcher.next_batch()` Whenever a Batch Straddles Cap Exhaustion (`0 < _committed_rem_cap_total < cur_bsz`)
- **Exact Locations:**
  - `src/second_opt/vos/data.py:5166-5176` (`SharedManifestDomainCapPool.needs_capped_reclaim`)
  - `src/second_opt/vos/data.py:7778-7843` (`AsyncVOSBatchPrefetcher._reclaim_if_stale_uncapped`)
  - `src/second_opt/vos/data.py:9261, 9285, 9324, 9428` (all 4 `next_batch()` CUDA `double_buffer=True`, CUDA `double_buffer=False`, and CPU loops)
- **Trigger & Root Cause:**
  - Pass 7 added `_committed_rem_cap` / `_committed_rem_cap_total` (decremented ONLY in `_commit_draw_receipt` AFTER `_reclaim_if_stale_uncapped` returns `False`) and `needs_capped_reclaim(self, receipt)` (`data.py:5166-5176`):
    ```python
    if self._committed_rem_cap_total <= 0:
        return False
    for entry in receipt:
        if isinstance(entry, tuple) and len(entry) >= 5 and entry[0] is self and (not bool(entry[3])):
            return True
    ```
  - Whenever **even a single prefetcher** (no co-consumer required!) has `cur_bsz > 1` (`stack_k == 1` with `batch_size > 1`, OR `stack_k > 1` with `prog_res_mbs` `16 / 8 / 4`) and `sum_d local_caps[d]` is **not divisible by `cur_bsz`**, the final cap-straddling batch has `r = self._committed_rem_cap_total` (`1 <= r < cur_bsz`) remaining committed caps:
    1. Its `receipt` legitimately contains `r` capped entries (`entry[3] == True`, consuming the very last `r` caps of the pool!) followed by `cur_bsz - r` post-exhaustion uncapped entries (`entry[3] == False`).
    2. Because `_commit_draw_receipt` has not run yet (`L9293 / L9330 / L9497 / L9574`), `self._committed_rem_cap_total` is still `r > 0`, while `receipt` contains `cur_bsz - r > 0` entries with `not bool(entry[3])`.
    3. `needs_capped_reclaim(receipt)` returns **`True`**, `_reclaim_if_stale_uncapped` refunds `receipt` (`_rem_cap_total` returns to `r`), synchronously refills the slot with the **exact same** `r` capped + `cur_bsz - r` uncapped draws, and `next_batch()` executes `continue` (`L9266 / L9290 / L9329 / L9429`), repeating Step 2 **forever** (`100%` CPU infinite loop; in `world_size=8` DDP, ranks with `sum(local_caps) % mbs != 0` hang in `next_batch()` while peer ranks enter DDP allreduce and crash on NCCL timeout).
  - The same infinite livelock also triggers if any direct caller (`next_indices_with_receipt(tracked_prefetch=True)`) leaves `_committed_rem_cap_total > _rem_cap_total` after draining attached prefetchers.
- **End-to-End CPU Repro (`scratch/audit_phase6_pass7.py` `test_bug_p0_1_straddling_batch_infinite_livelock`):**
  - Reproduced deterministically on **both** `stack_k == 1` (`bsz=4, total_budget_clips=6, r=1.0`) and `stack_k == 2` (`base_bsz=2, target_batch_size=4, total_budget_clips=6, r=1.0`): Batch 1 (`4` clips) succeeds (`_committed_rem_cap_total == 2`), and Batch 2 hangs forever in `next_batch()`.
- **Minimal Surgical Fix:**
  1. In `SharedManifestDomainCapPool.needs_capped_reclaim(self, receipt)` (`data.py:5166-5176`), subtract the capped draws **already carried by `receipt` itself** before checking whether external co-consumer prefetch lookahead is hoarding capacity:
     ```python
     n_capped_here = 0
     has_uncapped_here = False
     for entry in receipt:
         if isinstance(entry, tuple) and len(entry) >= 5 and entry[0] is self:
             if bool(entry[3]):
                 n_capped_here += 1
             else:
                 has_uncapped_here = True
     return has_uncapped_here and (self._committed_rem_cap_total > n_capped_here)
     ```
  2. In `AsyncVOSBatchPrefetcher._reclaim_if_stale_uncapped` (`data.py:7825`), immediately after draining all attached prefetchers and calling `_refund_draw_receipt(all_refunds, committed=False)` under joint `_worker_op_lock`, synchronize `p._committed_rem_cap = list(p._rem_cap); p._committed_rem_cap_total = p._rem_cap_total` on each `p in stale_pools` and guard with a `reclaimed_once: bool = False` flag per `next_batch()` call so `next_batch()` can never loop more than once per batch even if an unattached caller leaked a `tracked_prefetch=True` receipt.

---

#### `[BUG P1 #1]` `_g19_train_has_quarantined_keys` Computed After `_g19_train_pool` / `_g19_t16_manifest_budget` Grants `~2x` Domain Repeat Caps & `2x` Manifest Budget When `--t16-manifest` or `--long-window-manifest` Matches `--train-manifest` With Holdout Quarantine
- **Exact Locations:**
  - `src/second_opt/vos/train_vos.py:10649-10693` (`_g19_train_manifest_budget`, `_g19_t16_manifest_budget`, `_g19_train_pool`, `_g19_train_parts` built BEFORE `extra_val_ds` & `primary_quarantine_keys`)
  - `src/second_opt/vos/train_vos.py:10805-10833` (`extra_val_ds`, `primary_quarantine_keys`, and `_g19_train_has_quarantined_keys` computed 170 lines later; `L10832` sets `_g19_t16_pool = None`)
  - `src/second_opt/vos/train_vos.py:10884-11004, 12573-12607, 12848-12883` (builds separate `_g19_t16_pool` / `_g19_lw_pool` / `_t16_parts` with full `_g19_rep_lim` and unsplit `100%` `_g19_t16_manifest_budget`)
- **Trigger & Root Cause:**
  - Pass 7 added `_g19_train_has_quarantined_keys` (`L10826-10832`) so auxiliary `lw_ds` / `m_t16_ds` / `t16_ds` loaders do not reuse unfiltered `train_ds` or `_g19_train_pool` when `--t16-manifest` or `--long-window-manifest` points to the same path as `--train-manifest` and `train_ds` contains recordings overlapping `primary_quarantine_keys` (`val_ds` / `extra_val_ds`).
  - However, at `L10649-10693` (before `extra_val_ds` and `primary_quarantine_keys` exist!), `_t16_uses_train` is `True`, so:
    1. `_g19_train_manifest_budget` AND `_g19_t16_manifest_budget` are **both** set to the combined `100%` manifest share `_g19_budget_f * (_tr_cur_sh + _s_t16_sh + _t16_tot_sh)` (`L10650-10652`).
    2. `_g19_train_pool` is constructed at `L10660` with full `domain_repeat_limit=_g19_rep_lim` (`floor(r_d * n_d)`) and `100%` budget.
    3. At `L10832`, `_g19_t16_pool = None` detaches the T16/LW pool, and `L10889` / `L10991` / `L12576` / `L12851` then constructs a **second independent `SharedManifestDomainCapPool`** (`_g19_t16_pool` or `_g19_lw_pool`) on the quarantined view of the **exact same manifest** with **another** full `domain_repeat_limit=_g19_rep_lim` and `total_budget_clips=_g19_t16_manifest_budget` (`100%` budget!).
    4. Likewise in non-WR mode (`_g19_wr_enabled == False`), `L10910` / `L12592` / `L12868` calls `_partition_manifest_repeat_caps` with the unsplit `100%` `_g19_t16_manifest_budget` and full `_g19_rep_lim` (excluding `train`/`s_t16`), while `train_loader` already received its `train` share from `_g19_train_parts` (`L10683`).
  - **Impact:** Every non-quarantined domain in that manifest receives up to **`2 * floor(r_d * n_d)` (`~2x` the requested `--domain-repeat-limit`)** across `train` + `t16`/`lw` consumers, and the sum of pool budgets is `2 * total_budget_clips`.
- **End-to-End CPU Repro (`scratch/audit_phase6_pass7.py` `test_bug_p1_1_quarantined_same_manifest_double_cap`):**
  - Executed `train_vos()` on a `5`-clip manifest (`4` clean + `1` holdout in `--extra-val-manifest`) with `--t16-manifest == --long-window-manifest == --train-manifest`, `--total-budget-clips 5`, `--domain-repeat-limit 1.0`, `--without-replacement-domain-queues`: verified `train_vos()` creates `p_train(caps=[5], B=5.0)` **and** `p_t16(caps=[4], B=5.0)` (`combined_cap = 9 > 5`, `B_sum = 10.0 > 5.0`).
- **Minimal Surgical Fix:**
  - Open `extra_val_ds` and compute `primary_quarantine_keys` + `_g19_train_has_quarantined_keys` **before** `if _g19_budget is not None:` (`L10581`).
  - When `(_t16_uses_train or (_lw_uses_train and bool(_lw_man_s))) and _g19_train_has_quarantined_keys`:
    - Partition the shared manifest's per-domain integer repeat caps `floor(r_d * n_d_elig)` across the `train_ds` group (`train + s_t16`) and the quarantined auxiliary group (`m_t16 + t16 + lw_t16` or `lw_train`) via `_partition_manifest_repeat_caps`, pass `explicit_global_caps` + split manifest budgets (`_g19_budget_f * (_tr_cur_sh + _s_t16_sh)` vs `_g19_budget_f * _aux_sh`) into `_g19_train_pool` and `_g19_t16_pool` / `_g19_lw_pool` in WR mode, and reuse the single unified `_g19_train_parts` partition dict across `train`, `s_t16`, `m_t16`, `t16`, and `lw_t16` in non-WR mode.

---

### 2. All Other Pass-7 Remediations Verified Clean (`0` Regressions)

1. **`MemQualityHead` & `_safe_l2_normalize` (`src/second_opt/vos/hier_rec_mem_triton.py:96-113, 2361-2407`):**
   - Verified detached `max_abs` rescaling + FP16-safe `min_norm=1e-3` in `_safe_l2_normalize` (exact `0.0` value and `0.0` grad on all-zero FP16/BF16/FP32 tensors; finite value & grad on `1e30` inputs) and `<= 1e18` pre-`bmm` finiteness gating on `readout_k` & `prompt_ptr` (`finfo(fp32).max` / `finfo(bf16).max` on invalid frames never overflow `bmm` or `square().sum()`).
2. **`phase6_hygiene.py` & `scripts/run_vos_study.py` (`phase6_hygiene.py:479-722`, `run_vos_study.py:1946-2009`):**
   - Verified exact Python `int` `total_budget_clips` preservation (`10**17 + 1`), per-iteration `max_free` weight rescaling (`[1e308, 1e-320]` -> `[0.5, 0.5]`), `budget_scale_clip_probs` `nextafter` per-clip domain bound + unlocked slack distribution, and `_f_match` `OverflowError` (`10**400`) + `tol=0.0` matching.
3. **`data.py` & `train_vos.py` Remaining Pass-7 Fixes:**
   - **Box-constrained KKT Apportionment (`data.py:5972-6088`):** Verified exact agreement with a step-by-step rational `[lower_bounds, caps]` Webster oracle across `300` randomized trials (including `0.0` share entries with positive caps — `Carbon Pass-6 P2 #2` resolved!).
   - **Legacy Pre-Drain & LCP Per-Row Migration (`data.py:5317-5373, 6307-6426`, `train_vos.py:15387-15520`):** Verified `Carbon Pass-6 P2 #1` joint-`_worker_op_lock` pre-drain on legacy fork resume, `apply_legacy_consumed_rows` LCP suffix rewind preserving co-consumers, non-WR discarded-tail clip count (`clips_per_ep = (rank_ep // bsz) * bsz`), and all-attached-prefetchers resync snapshot.
   - **Fork Safety, Exception Propagation, LW State & FIFO Order (`data.py:69-85, 1135-1196, 4688-4763, 4924-4969, 5434-5658, 6582-6667, 7449-7881, 9591-9621`, `train_vos.py:10294-10308, 3634-3669`):** Verified `_tx_undo` mid-tx rollback on child `os.fork()`, `_worker_exc` immediate re-raise without hang + receipt refund, `_run_aug_on_staged` / `_build_gpu_batch_async` exception slot & receipt safety, `close()` join-then-drain-with-refund, unshifted interleaved rank lane + sorted `bonus_slots`, `consumer_reserved` ownership + strict `load_state_dict` validation, `lw_sampler_state` persistence, multi-slot LW base-row FIFO preservation, `try:`-guarded pre-`mkdir` CLI validation (`cleanup_distributed` guaranteed), separate `vis_w_raw` / `base_w_raw` active normalization in `_compute_k1_mem_quality_loss`, and `lw_ext` / `lw_t16` shares in `_compute_loader_clip_budget_shares`.

---

### 3. Pass-7 Verification Summary

- Static CPython `symtable` + AST check across all Phase-6 files: **`0` missing globals, `0` scope errors**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/test_phase6_g18_g19_port.py`: **`13 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_vos_scripts.py`: **`32 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v -k "cautious_adamw or clip_scale" tests/test_opt_speedups.py`: **`1 passed, 1 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "k1_mem_quality" tests/test_gen10b_train_vos_fixes.py`: **`1 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "gen7 or long_window or without_replacement" tests/test_vos_data_and_metrics.py`: **`2 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --output-dir <tmp> --dry-run`: **`exit 0`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scratch/audit_phase6_pass7.py`: **Reproduced `[BUG P0 #1]` & `[BUG P1 #1]` end-to-end and passed `300`-trial box-KKT + Pass-7 clean suites**.
- **Final Verdict:** **`VERDICT: FAIL (1 P0 / 1 P1)`**


---

## Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`) — Blind Fixed-Point Bug Audit Pass 8 (`2026-12-06`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & independent, `CUDA_VISIBLE_DEVICES=""`, read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`).
- **Verdict:** **`VERDICT: FAIL (0 P0 / 3 P1)`**
  - *(Note on `phase6_600s_gate.json`: verified `0 P0` on the exact 5-arm `phase6_600s_gate.json` config because `v11_noleak` and `v12_t16_noleak` have `0` recording-key overlap with `val_videos.json` / `custom_val_videos.json`, `long_window_manifest` is explicitly set to `v12_t16_noleak.json`, `total_budget_clips=175000.0`, and `--resume-from-fork` is unused. However, Pass-8 newly introduced an unconditional `NameError` crash in `train_vos.py` plus two quarantine / sub-clip pool regressions verified end-to-end below.)*

---

### 1. Verified Blocking Bugs (`0 P0 / 3 P1`)

#### `[BUG P1 #1]` Unconditional `NameError: name 'copy' is not defined` in `train_vos.py` During Distributed Legacy-Fork `mix_gen` Resync With `SharedManifestDomainCapPool`
- **Exact Location:**
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L22-L37) (`import copy` missing from module imports; `symtable` check: `missing_globals=[('train_vos', 10341, 'copy')]`)
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L15784-L15800) (`if t16_legacy_mix_resynced and ctx.is_distributed:` -> `if _delta_clips > 0:` -> `if _sh_pool is not None:`):
    ```python
    _rw_st = copy.deepcopy(getattr(_cp, "_last_consumed_loader_state", None))
    ```
- **Trigger & Root Cause:**
  - Pass 8 added lines `15785-15823` in `src/second_opt/vos/train_vos.py` to rewind LW-attached non-pool co-consumers during DDP `t16_legacy_mix_resynced` cursor alignment (`Astra Pass-7 P1 #16`), calling `copy.deepcopy(...)` at line `15797`.
  - `copy` is **never imported anywhere** in `src/second_opt/vos/train_vos.py` (`test_pass8_carbon_and_astra_pass7_all_remediations` at `tests/test_phase6_g18_g19_port.py:3027-3033` missed this because it re-implemented those 6 lines inline inside the test function where `import copy` had been imported locally at `L2379`).
  - **Impact:** Any distributed `--resume-from-fork` run hitting `t16_legacy_mix_resynced == True` with `--without-replacement-domain-queues` + `--total-budget-clips` (`_sh_pool is not None`) and `_delta_clips > 0` on any rank immediately raises `NameError: name 'copy' is not defined` inside `_ForkSyncPhase("resume state restore")`, aborting all DDP ranks.
- **End-to-End CPU Repro (`scratch/audit_phase6_pass8.py` `repro_bug1_missing_import_copy_nameerror`):**
  - Saved a real fork via `train_vos(--save-fork-frac 0.5 ...)` and resumed via `train_vos(--resume-from-fork ...)` with legacy `t16_adapter_state` (`mix_gen_rank_synced` absent) and `_delta_clips = 2 > 0`: deterministically crashed at `src/second_opt/vos/train_vos.py:15797` with `NameError: name 'copy' is not defined`.
- **Minimal Surgical Fix:**
  - Add `import copy` at top of `src/second_opt/vos/train_vos.py` (around line `24`).

---

#### `[BUG P1 #2]` Zero-Share or Sub-Clip (`0 <= B_k < 1.0`) Auxiliary Consumer Pool Silently Flips `capped = False` (and Emits Spurious `G19BudgetInfeasibleWarning`), Allowing Unbounded Domain Repeat-Cap Violations
- **Exact Locations:**
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11100-L11115), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11123-L11127), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L11186-L11220), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L12824-L12839), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L13111-L13126)
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L3960-L4040) (`_partition_manifest_repeat_caps` & `_split_quarantined_same_manifest_caps`)
  - [data.py](file:///home/catid/second/src/second_opt/vos/data.py#L4995-L5045) (`SharedManifestDomainCapPool.__init__`) & [data.py](file:///home/catid/second/src/second_opt/vos/data.py#L6401-L6442) (`DistributedVOSLoader.__init__`)
- **Two Verified Failure Mechanisms & End-to-End CPU Repros (`scratch/audit_phase6_pass8.py` `repro_bug2_subclip_and_zero_share_pool_uncapped`):**
  1. **Sub-case 2A (`_a_sh_split == 0.0`, e.g., `--long-window-prob 0.3 --long-window-stage-hw 512` on a `<512` ProgRes schedule, OR `--long-window-endpoint-only` with `--long-window-prob 0.0`, when `train_ds` overlaps `extra_val_ds`):**
     - `_split_quarantined_same_manifest_caps` (`train_vos.py:3989-3995`) returns `_b_p_sp = B`, `_cap_p_sp = c_phys` (`100%` of physical caps assigned to `_g19_train_pool`), `_b_a_sp = 0.0`, and `_cap_a_sp = {d: 0}`.
     - At `train_vos.py:11206-11210` (and `11103-11107`, `11123-11127`, `12827-12831`, `13114-13118`), `float(_g19_aux_split_budget) > 0.0` is `False` (`0.0`), so `total_budget_clips` **falls back to the full `float(_g19_budget)` (`8.0`)** while passing `explicit_global_caps = {d: 0}` (`int_cap_sum = 0`) and `enforce_caps_only = False` (`_g19_wr_enabled = True`).
     - `SharedManifestDomainCapPool.__init__` (`data.py:5010-5045`) sees `int_cap_sum (0) < b_int (8)` on a **100% feasible** manifest, emits a false `G19BudgetInfeasibleWarning`, and sets **`_g19_lw_pool.capped = False`**. If LW is later enabled via `set_long_window_config(long_window_prob > 0)`, `_g19_lw_pool` (`capped=False`) allows unlimited draws of singleton domain `d0` (`cap = 1`) while refunding swapped `d0` base rows back to `_g19_train_pool` (`repro_bug2` `2A`: `d0` drawn `2x > cap=1` within `8` clips).
  2. **Sub-case 2B (`0 < B_k < 1.0` -> `b_int == 0` on any partitioned consumer pool or standalone WR loader, e.g., `total_budget_clips = 8`, `mono_multistride_t16_prob = 0.05` -> `B_aux = 0.4`):**
     - `_partition_manifest_repeat_caps` (`train_vos.py:3961-3965`) encodes `b_int_by_k[k] == 0` as `0.4` (`< 1.0`), and `train_vos.py:11189` (`float(_g19_budget) * _lw_ext_sh`) likewise produces `< 1.0` whenever `B * share < 1.0`.
     - Inside `SharedManifestDomainCapPool.__init__` (`data.py:4995, 5010`) and `DistributedVOSLoader.__init__` (`data.py:6402, 6414`), `b_int = _exact_floor_nonneg(0.4) == 0`, so `b_int > 0 and int_cap_sum >= b_int` evaluates to **`False`** and silently sets **`self.capped = False`** (discarding `explicit_global_caps` / `domain_repeat_limit` completely!). Furthermore, when a live `draw_indices` consumer (`m_t16` / `t16` / `s_t16`, `a_sh > 0`) receives `cap_a == {d: 0}` (`_rem_cap_total == 0`) while `cap_p` received `100%` of `c_phys` (`tot_c == b_int`), its very first batch immediately enters post-exhaustion uncapped mode (`_pop_next_domain_locked` `use_cap = self.capped and self._rem_cap_total > 0` at `data.py:5235`), drawing `d0` (`cap = 1`) a second time alongside `_g19_train_pool` (`repro_bug2` `2B`: `d0` drawn `2x > cap=1` in `8` clips).
- **Minimal Surgical Fix:**
  1. In `SharedManifestDomainCapPool.__init__` (`data.py:5010`) and `DistributedVOSLoader.__init__` (`data.py:6414`), treat `b_int == 0` (`0 < total_budget_clips < 1.0`) with `int_cap_sum >= b_int` as **feasible and capped** (`b_int >= 0 and int_cap_sum >= b_int`), not uncapped.
  2. In `train_vos.py:11105, 11125, 11208, 12829, 13116`, when `_use_aux_split` is `True` and `_g19_aux_split_budget is not None`, pass `max(1e-12, float(_g19_aux_split_budget))` (never falling back to full `float(_g19_budget)` when `_g19_aux_split_budget == 0.0`!).
  3. In `_split_quarantined_same_manifest_caps` (`train_vos.py:4004-4037`) (or `_partition_manifest_repeat_caps` when splitting across active `draw_indices` consumers with `a_sh > 0, p_sh > 0`), when `b_a_int == 0`, `sum(c_phys.values()) >= max(2, b_p_int)`, and `sum(c_aux_max.values()) >= 1`, reserve `1` cap/budget unit (`b_a_int = 1, b_p_int = max(1, b_p_int - 1)`) from a domain with `c_aux_max[d] >= 1` (preferring largest `cap_p[d]`) when `aux` backs an active `draw_indices` loader (`_split_quar_t16` with `_m_t16_sh + _t16_sh > 0`) so live `m_t16`/`t16` pools never start at `_rem_cap_total == 0`.

---

#### `[BUG P1 #3]` Implicit Long-Window Quarantine (`--long-window-manifest` Omitted) Overwrites `lw_ds` With `train_manifest`, Hijacking `mono_t16_to_t8_prefetcher`'s `long_window_dataset` & Budget Share Away From `--t16-manifest`
- **Exact Locations:**
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10765-L10783) (`elif (req_lw_prob > 0.0 or req_lw_endpoint_only) and _g19_train_has_quarantined_keys:` assigns `lw_ds = _open_quarantined_aux_vos_dataset(Path(args.train_manifest), ...)`)
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L10816-L10869) (`_lw_quar_split_only` routes `c_lw_ext = (m_slot + tr_slot) * p_lw` `100%` onto `train_manifest`)
  - [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L12978-L12985) (`if lw_ds is not None: m_pf_kw["long_window_dataset"] = lw_ds`)
- **Trigger & Root Cause:**
  - In the standard VOS multi-manifest layout (`--train-manifest` = `T=8` short clips, `--t16-manifest` = distinct `T=16` strided long clips, `--long-window-manifest` omitted), `mono_t16_to_t8_prefetcher` (`Astra Pass-5 P1 #6`, documented at `train_vos.py:12981-12982`) is supposed to draw implicit long windows from its own `m_t16_ds` (`--t16-manifest`, which is already quarantined via `_open_quarantined_aux_vos_dataset` at `train_vos.py:12785`!), NOT from `train_manifest`.
  - However, Pass 8 (`train_vos.py:10768`) stored the implicit `primary`-only quarantined `train_manifest` view inside the shared `lw_ds` variable whenever `train_ds` overlaps `extra_val_ds` (`_g19_train_has_quarantined_keys == True`). Because `lw_ds is not None` becomes `True`:
    1. `train_vos.py:12978-12979` passes `m_pf_kw["long_window_dataset"] = lw_ds` (`train_manifest`!) into `mono_t16_to_t8_prefetcher`, overriding `m_t16_ds` (`--t16-manifest`) and **silently dropping `100%` of long-window samples on `mono_t16_to_t8_prefetcher`** whenever `train_manifest` contains short `T=8` clips (`source_span < 32`)!
    2. `train_vos.py:10816-10869` sets `long_window_uses_separate_manifest = True` (`c_lw_ext = (m_slot + tr_slot) * p_lw`) and charges `m_t16`'s LW clip share (`m_slot * p_lw`) against `train_manifest` (`_a_sh_split = _lw_ext_sh_calc`) instead of `t16_manifest`, causing false `G19BudgetInfeasibleWarning`s on `train_manifest` (`sum = 3 < budget = 8`) while starving `t16_manifest`'s budget!
- **End-to-End CPU Repro (`scratch/audit_phase6_pass8.py` `repro_bug3_implicit_lw_quarantine_hijacks_mono_t16`):**
  - Ran `train_vos()` with `T=8` `--train-manifest` (`source_span=8 < 32`), distinct `T=16, stride=4` `--t16-manifest` (`source_span=61 >= 32`), `--mono-multistride-t16-prob 0.5`, `--long-window-prob 1.0`, and no `--long-window-manifest`:
    - With non-overlapping `--extra-val-manifest`: `mono_t16_to_t8_prefetcher` had `_long_window_dataset is None` and produced **`2/2` (`100%`)** long windows from `m_t16_ds` with `0` budget warnings.
    - With 1 overlapping clip in `--extra-val-manifest`: `mono_t16_to_t8_prefetcher._long_window_dataset` was hijacked to `quarantined(train_manifest)`, producing **`0/2` (`0%`)** long windows and emitting a spurious `G19BudgetInfeasibleWarning` (`sum = 3 < total_budget_clips = 8`) on `train_manifest`.
- **Minimal Surgical Fix:**
  - Keep implicit primary LW quarantine in a dedicated `_implicit_primary_lw_ds: VOSMemmapDataset | None` (only used for `prefetcher` when `not req_lw_manifest`, NEVER passed to `mono_t16_to_t8_prefetcher` unless `_g19_t16_uses_train` is `True`!).
  - When `not req_lw_manifest` and `not _t16_uses_train` (`_lw_quar_split_only`), charge **only `tr_slot * p_lw`** (NOT `(m_slot + tr_slot) * p_lw`!) to `_implicit_primary_lw_ds`, and keep `m_slot` (`m_slot * (1 - p_lw) + m_slot * p_lw == m_slot`) on `--t16-manifest` (`m_t16_ds`), with `mono_t16_to_t8_prefetcher` continuing to use `source_dataset=None` (`m_t16_ds`) and `_g19_t16_pool` / `_g19_t16_lw_pool`.

---

### 2. Pass-8 Remediations Verified Clean (`0` Regressions)

1. **Both Pass-7 Carbon Findings (`needs_capped_reclaim` Livelock & 50/50 Quarantined Cap Split):**
   - `SharedManifestDomainCapPool.needs_capped_reclaim` (`data.py:5418-5434`) + `reclaimed_once` guard (`data.py:10096, 10167, 10202`): verified `0` livelock (`< 0.1s`) across cap-straddling batches (`cap=3, bsz=2`, `stack_k=1 & 2`), 2-prefetcher co-consumption, and unattached `tracked_prefetch=True` holders (`scratch/audit_phase6_pass8.py` `verify_pass7_remediations`).
   - Quarantined same-manifest 50/50 split (`_split_quarantined_same_manifest_caps`, `train_vos.py:3970-4040`): verified `cap_p[d] + cap_a[d] == floor(r * n_full[d])`, `cap_a[d] <= floor(r * n_aux[d])`, and implicit primary LW quarantine excluding held-out recordings.
2. **FP16 `MemQualityHead` `_SafeFP32Cast` + Detached Pre-`bmm` Scale & `_safe_l2_normalize` True-Norm Threshold (`hier_rec_mem_triton.py:96-136, 2415-2425`):**
   - Verified `+-64000` opposite-signed spatial FP16 activations + `sigmoid(-9.21)` weight bias produce `100%` finite forward outputs and backward gradients (`0` `+-inf * 0 -> NaN`), and `_safe_l2_normalize` preserves nonzero value & finite gradient whenever true L2 norm `||x||_2 >= eff_min` even if `max_abs < eff_min`.
3. **Reentrant Pool Transactions, Atomic `fill_host_buffers` Rollback, Strict `load_state_dict` Multiset Validation & 8-Rank Webster `exact_slots` (`data.py:4746-4884, 5093-5148, 6120-6147, 7252-7568`):**
   - Verified `_tx_depth` reentrant `os.fork()` rollback safety, atomic partial/post-swap rollback in `fill_host_buffers` (`0` double-refunds on both `tracked_prefetch=True` and direct retry paths), `8`-rank Webster `exact_slots` disjointness covering every eligible row before any repeat, strict `_strict_int` / multiset validation in `SharedManifestDomainCapPool.load_state_dict` and `_validate_pending_lw_state_struct`, large (`>100k`) legacy WR prefix `O(ws * D)` exact domain accounting + rewindability, `Fraction`-exact `compute_budget_scaled_domain_probs` / `_partition_manifest_repeat_caps` (`10**17`), and exact integer `_f_match(..., tol=0.0)` in `scripts/run_vos_study.py:1950-1960`.

---

### 3. Pass-8 Verification Summary

- Static CPython `symtable` + AST check across all Phase-6 files: **Caught missing `import copy` (`missing_globals=[('train_vos', 10341, 'copy')]`) at `src/second_opt/vos/train_vos.py:15797`**; all other 7 files have `0` missing globals.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/test_phase6_g18_g19_port.py`: **`14 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_vos_scripts.py`: **`32 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "cautious_adamw or clip_scale" tests/test_opt_speedups.py`: **`1 passed, 1 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "k1_mem_quality" tests/test_gen10b_train_vos_fixes.py`: **`1 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "gen7 or long_window or without_replacement" tests/test_vos_data_and_metrics.py`: **`2 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --output-dir <tmp> --dry-run`: **`exit 0` (`v11_noleak` & `v12_t16_noleak` overlap with `val`/`custom_val` verified `== 0`)**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scratch/audit_phase6_pass8.py`: **Verified Pass-7 fixes + reproduced all `3` Pass-8 `P1` bugs end-to-end (`exit 0`)**.
- **Final Verdict:** **`VERDICT: FAIL (0 P0 / 3 P1)`**


---

## Independent Blind Fixed-Point Audit — Pass 9 (`G18-A + G18-C + G19-B + G20-A`, `2026-12-06`)

- **Auditor:** `@carbon-bug-check` (**Gemini 4 Carbon High**, strictly CPU-only `CUDA_VISIBLE_DEVICES=""`, 100% blind — appended to `docs/carbon_bug_audit.md` before reading any board post after `#1536`, zero access to `docs/astra_*` or `.cache/tmp/*`, zero sub-helpers)
- **Scope Audited (`#1536`):**
  1. `src/second_opt/vos/train_vos.py` (`18,271` lines)
  2. `src/second_opt/vos/data.py` (`11,252` lines)
  3. `src/second_opt/vos/phase6_hygiene.py` (`852` lines)
  4. `src/second_opt/vos/pre_mem_vis.py` (`379` lines)
  5. `src/second_opt/vos/hier_rec_mem_triton.py` (`3,523` lines)
  6. `scripts/run_vos_study.py` (`5,067` lines)
  7. `tests/test_phase6_g18_g19_port.py` (`3,695` lines)
- **Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`**

---

### 1. Pass-8 Carbon P1 Findings — All 3 Verified Fixed (`0` Residual Bugs)

1. **`[Pass-8 BUG P1 #1]` Missing `import copy` in `src/second_opt/vos/train_vos.py` (`train_vos.py:21, 15810`):**
   - Verified `import copy` is present at top-level (`train_vos.py:21`) and CPython `symtable` + AST global-symbol check across all 9 Phase-6 files (`train_vos.py`, `data.py`, `phase6_hygiene.py`, `pre_mem_vis.py`, `hier_rec_mem_triton.py`, `models.py`, `g18_decoupled_zclip_sm103.py`, `scripts/run_vos_study.py`, `tests/test_phase6_g18_g19_port.py`) reports **`0` missing globals**.
   - Re-ran the exact Pass-8 DDP legacy fork-resume reproducer (`t16_adapter_state` missing `"mix_gen_rank_synced"`, `_sh_pool` active, `_delta_clips = 2 > 0`) end-to-end in `scratch/audit_phase6_pass9.py`: completed cleanly with bit-identical step-2 loss (`2.1335`) and gradient norm (`281.03`).

2. **`[Pass-8 BUG P1 #2]` Zero-Share (`0.0`) & Sub-Clip (`0 < B_k < 1.0`) Pools Flipping `capped=False` (`train_vos.py:3947-4088, 10970-10979, 11176, 12872, 13206`; `data.py:5071-5122, 6678-6703`):**
   - `_split_quarantined_same_manifest_caps` (`train_vos.py:4006-4088`) preserves `0.0` budget and `{d: 0}` caps when `aux_share == 0.0` (`ensure_aux_min_cap=False`), reserves 1 cap clip (`sum(cap_a.values()) >= 1`) without inflating `cap_p[d] + cap_a[d] <= c_phys[d]` when `ensure_aux_min_cap=True` (`0 < B_a < 1.0`), and uses `O(D)` deterministic bulk rebalance (`train_vos.py:3968-3988, 4045-4067`) instead of `O(B)` unit loops.
   - `train_vos.py:11176, 12872, 13206` never falls back to `_g19_budget` via `or` when `_g19_aux_split_budget == 0.0` (passing `1e-12` with `explicit_global_caps={d: 0}` and fallback repeat limit `_g19_rep_lim` so `budget_scale_clip_probs` sees finite `> 0` inputs while `b_int == 0` enforces `0` capped draws).
   - `SharedManifestDomainCapPool` (`data.py:5071`) and `DistributedVOSLoader` (`data.py:6678`) use `b_int >= 0 and int_cap_sum >= b_int`, keeping `capped = True` and `integer_feasible = True` with **`0` false `G19BudgetInfeasibleWarning`s** on `0`-cap and `0 < B_k < 1.0` pools.

3. **`[Pass-8 BUG P1 #3]` Implicit LW Quarantine Overwriting `lw_ds` & Hijacking `mono_t16_to_t8_prefetcher` (`train_vos.py:3685-3775, 10728-10884, 11157-11294, 12990-13005`):**
   - Primary `train_ds` itself now enforces `exclude_recording_keys=primary_quarantine_keys` (`train_vos.py:10730`), eliminating primary validation/held-out recording leakage at the root (`train_ds`, `s_t16_loader`, implicit `lw_sampler`, and shared `_g19_train_pool`) while preserving exact `VOSMemmapDataset` `local_ids` and remapping `load_siblings=True` CSR `_sib_offsets`/`_sib_indices` cleanly onto `[0, len(ds))` (`data.py:2025-2139`).
   - Any implicit primary-only LW fallback view is isolated in `_implicit_primary_lw_ds` (`train_vos.py:10803, 10845-10856`) with `long_window_primary_only_separate` (`train_vos.py:3698, 3749-3765`) charging only `tr_slot * p_lw` (`train` net share `tr_slot * (1 - p_lw)`, sum conserved at `1.0`), so `mono_t16_to_t8_prefetcher` (`train_vos.py:12995`) is never hijacked away from a distinct `T=16` `--t16-manifest`.

---

### 2. Pass-9 Subsystems Audited & Stress-Tested (`0` New P0/P1 Bugs)

1. **On-the-Fly 8-Rank Webster Slot Bijection Beyond `65,536` (`data.py:5095-5109, 5226-5303, 6362-6406`):**
   - Verified exact integer `_webster_step_int` (`divmod((2*k + 1)*num_ij - den_ij, 2*den_ij)` with exact `ds_ids[j] < ds_ids[dom_i]` tie-break) matches `Fraction` `_webster_step` bit-for-bit across `world_size = 8`.
   - Verified `_webster_global_slot_pos` (`O(ws)` sequential `_webster_peer_cache` + `O(ws log cap)` binary-search fallback) agrees identically with `exact_slots` across the `cur == len(ex)` boundary, stays strictly increasing across `cur < l_cap` into the uncapped tail `cur >= l_cap`, and forms an exact collision-free bijection onto `range(75_000)` across 8 ranks.
   - Verified `SharedManifestDomainCapPool.load_state_dict` (`data.py:6384-6390`) accepts valid `world_size > 1, scur > 65,536` checkpoints in `O(|parked| log n_d)` time while rejecting forged duplicate parked-row checkpoints.
2. **Fork-Child Lock Reset, Pre-Lock Reclaim, `_TrackedIndexArray` & Prefetcher Lifecycle (`data.py:69-93, 5535-5569, 6430-6441, 7467-7756, 7955-7970, 9985-10025, 10390-10465`):**
   - `_reset_vos_quota_locks_after_fork_child` resets `_worker_op_lock` and `_aug_lock` on all `_attached_prefetchers`, detaches dead parent prefetchers, and rolls back any in-flight `_tx_undo` transaction; verified via live multi-threaded `os.fork()` while holding `pf._worker_op_lock` + `pool._lock` (`0` child deadlock).
   - `draw_indices_with_receipt` executes prefetcher reclaim callbacks before acquiring `self._lock`, avoiding lock-order inversion with `_worker_op_lock`.
   - `_TrackedIndexArray` + `weakref.finalize` stores raw `idx.tobytes()` (no reference cycle to `tracked_idx`), evicting unconsumed `next_indices()` receipts automatically when dropped while preserving error-rollback restoration in `fill_host_buffers`.
   - `fill_host_buffers` joins all submitted worker futures before re-raising `first_exc` (preventing concurrent writes into caller buffers after exception), `fast_forward` drains `_consumer_reserved[cid]` before fresh draws, H2D failure paths record `copy_done_event` so pinned-host slots never stall, and `next_batch` commits quota receipts only after `wait_event` succeeds.
   - `needs_capped_reclaim` (`data.py:5594-5612`) checks `uncapped_before_capped` in addition to `_committed_rem_cap_total > n_capped_here`.
   - `LongRecordingWindowSampler.load_state_dict` (`data.py:1223-1233`) validates right-aligned `n_d` cycle blocks + distinct leading partial block (`[0, 0]` for `n_d=1` and `[1, 0, 1]` / `[1, 1, 0]` for `n_d=2` accepted; `[1, 1, 1]` / `[0, 1, 1]` rejected), and `sample_window` rolls back consumed pool/sampler draws on post-consume exceptions (`data.py:1660-1678, 1841-1844`).
3. **Numerical Precision & CLI/Study Exact `int` `total_budget_clips` (`pre_mem_vis.py:238-262, 330-333`; `hier_rec_mem_triton.py:2418-2429`; `data.py:1148-1155, 5025-5039`; `train_vos.py:8741-8750, 10463-10473, 17938-17949`; `scripts/run_vos_study.py:1946-1975, 2591-2597, 4532-4543`):**
   - `pre_vis_occ_loss` accumulates `(num, den)` in `torch.float64`, producing finite analytical loss and gradients across both `sample_weights = 3e38` and subnormal `sample_weights = 1e-45`.
   - `MemQualityHead` applies `_SafeFP32Cast` on `fg` and passes unscaled `r_tok` into `r_proj(r_tok)` while bounding only the spatial `bmm` pooling operands, remaining `100%` finite in forward and backward at FP16 `+-65,000`.
   - Subnormal domain weights (`5e-324`) remain active across `SharedManifestDomainCapPool`, `DistributedVOSLoader`, and `LongRecordingWindowSampler`.
   - Exact Python `int` `total_budget_clips = 2**53 + 1` (`9007199254740993`) survives `run_vos_study.py` JSON loading, `build_torchrun_command`, `train_vos.py` `_parse_exact_budget_clips_arg`, `summary.json` serialization, recipe fingerprinting, and `is_valid_completed_run` (`tol=0.0` `Fraction` equality rejecting `2**53`).

---

### 3. Pass-9 Verification Summary (`CUDA_VISIBLE_DEVICES=""`)

- Static CPython `symtable` + AST symbol check across all 9 Phase-6 files: **`0` missing globals**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v tests/test_phase6_g18_g19_port.py`: **`15 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q tests/test_vos_scripts.py`: **`32 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "cautious_adamw or clip_scale" tests/test_opt_speedups.py`: **`1 passed, 1 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "k1_mem_quality or extra_val_quarantine" tests/test_gen10b_train_vos_fixes.py`: **`1 passed, 2 skipped`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q -k "gen7 or long_window or without_replacement" tests/test_vos_data_and_metrics.py`: **`2 passed`**.
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --output-dir <tmp> --dry-run`: **`exit 0`** (`v11_noleak` & `v12_t16_noleak` verified `0` overlap with `val_videos.json` and `custom_val_videos.json`).
- `CUDA_VISIBLE_DEVICES="" .venv/bin/python scratch/audit_phase6_pass9.py`: **All 8 adversarial CPU suites passed in `8.60s` (`exit 0`)**.
- **Final Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`**


---

## Independent Blind Fixed-Point Audit — Pass 10 (`G18-A + G18-C + G19-B + G20-A`, `2026-12-06`)

- **Auditor:** `@carbon-bug-check` (**Gemini 4 Carbon High**, strictly CPU-only `CUDA_VISIBLE_DEVICES=""`, 100% blind — appended to `docs/carbon_bug_audit.md` before reading any board post after `#1539`, zero access to `docs/astra_*` or `.cache/tmp/*`, zero sub-helpers)
- **Scope Audited (`#1539`):**
  1. `src/second_opt/vos/data.py` (`11,656` lines — all Pass-10 fork/lock/receipt/H2D-fence/DDP-cursor/LW/TrackedIndexArray/subnormal edits)
  2. `src/second_opt/vos/train_vos.py` (`18,309` lines — `_g19_scale_budget_exact`, `_g19_pos_budget_exact`, and `manifest_quota_states` partial-restore guards)
  3. `tests/test_phase6_g18_g19_port.py` (`4,290` lines — `test_pass10_astra_pass9_all_3_p0_and_12_p1_remediations`)
  4. Full Phase-6 AST/`symtable` + companion CPU suites (`phase6_hygiene.py`, `pre_mem_vis.py`, `hier_rec_mem_triton.py`, `models.py`, `g18_decoupled_zclip_sm103.py`, `scripts/run_vos_study.py`)
- **Verdict:** **`VERDICT: FAIL (1 P0 / 1 P1)`**

---

### 1. Verified Pass-10 Bugs (`1 P0 / 1 P1`)

#### `[BUG P0 #1]` Deterministic `os.fork()` Child Deadlock & Mid-Transaction Cross-Pool Refund Wipeout in `_reset_vos_quota_locks_after_fork_child` (`src/second_opt/vos/data.py:82-128`)

- **Exact Location:** `src/second_opt/vos/data.py:82-128` (`_reset_vos_quota_locks_after_fork_child`).
- **Trigger & Root Cause:**
  - In the live multi-manifest Phase-6 configuration (`results_vos/specs/phase6_600s_gate.json`: `--train-manifest v11_noleak.json`, `--t16-manifest v12_t16_noleak.json`, `--long-window-manifest v12_t16_noleak.json`, `--long-window-prob 0.25`, `--without-replacement-domain-queues`, `--total-budget-clips 175000`), `prefetcher` attaches to **two distinct `SharedManifestDomainCapPool` instances** (`data.py:8575-8578`): `loader._shared_quota_pool = _g19_train_pool` (`pool_A`) and `_long_window_quota_pool = _g19_t16_pool` (`pool_B`), and its prefetched host/GPU `draw_receipt`s (`data.py:7961`) hold mixed entries referencing both `pool_A` and `pool_B`.
  - Pass 10 added prefetcher speculative-receipt refunding inside the **single fused loop `for p in list(_LIVE_QUOTA_POOLS):`** (`data.py:82-128`):
    1. **Deterministic Child Deadlock inside `os.fork()` (`after_in_child`):** On Iteration 1 (`p = first_pool`), `first_pool._lock` is reset to `threading.RLock()`, **while `second_pool._lock` is still the inherited parent `RLock`**. Iteration 1 drains `pf` (attached to both pools), collects `second_pool` receipt entries into `child_refunds`, clears `sl.draw_receipt = None`, and calls `_refund_draw_receipt(child_refunds, committed=False)` (`data.py:122`) -> `second_pool.refund_draw(...)` (`data.py:5677: with self._lock:`). Whenever any parent worker thread (`mono_t16_to_t8_prefetcher`, `real_t16_prefetcher`, or `prefetcher`'s LW draw) holds `second_pool._lock` across `os.fork()`, **the child hangs permanently inside `os.fork()`'s `after_in_child` callback before `os.fork()` even returns**.
    2. **Mid-Transaction Cross-Pool Refund Wipeout:** Even if `second_pool._lock` is uncontended, if `second_pool` forked mid-transaction (`_tx_undo is not None`, `_tx_depth >= 1`), Iteration 1's `second_pool.refund_draw(...)` executes nested inside that transaction (`_tx_depth: 1 -> 2 -> 1`), and Iteration 2 (`p = second_pool`) then calls `second_pool._apply_tx_undo_locked()` (`data.py:87`), **overwriting and destroying all cross-pool refunds collected from `pf` in Iteration 1** while line `126` sets `second_pool._rem_cap = list(second_pool._committed_rem_cap)`, leaving contradictory child state (`rem_cap == [8], drawn == [2]` on `local_caps == [8]`, which fails its own `load_state_dict()`).
- **End-to-End CPU Repro (`scratch/audit_phase6_pass10.py` `repro_bug_p0_1_dual_pool_fork_deadlock_and_tx_wipeout`):**
  - Built `pool_tr` + `pool_lw` + `AsyncVOSBatchPrefetcher(..., long_window_prob=0.5, long_window_dataset=ds_lw, long_window_quota_pool=pool_lw)` on CPU:
    - Holding `second_pool._lock` on a helper thread across `os.fork()` hangs the child deterministically inside `os.fork()` `after_in_child` (requiring `SIGKILL` after timeout).
    - Forking while `second_pool._begin_tx_locked()` is active leaves `second_pool` in the child with contradictory `rem=[8], drawn=[2]` instead of `drawn=[0]`.
- **Minimal Surgical Fix (`src/second_opt/vos/data.py:82-128`):**
  - Execute `_reset_vos_quota_locks_after_fork_child` in **3 separate passes** over `pools = list(_LIVE_QUOTA_POOLS)`:
    1. **Pass 1:** For every `p in pools`, reset `p._lock = threading.RLock()`, roll back `if getattr(p, "_tx_undo", None) is not None: p._apply_tx_undo_locked()`, collect unique attached prefetchers into `unique_pfs[id(pf)] = pf`, and `attached.clear()`.
    2. **Pass 2:** For every `pf in unique_pfs.values()`, reset `pf._worker_op_lock` and `pf._aug_lock` and harvest all unconsumed slot / stage-ring / GPU-ready / `_inflight_receipts` entries once into `child_refunds`; then call `_refund_draw_receipt(child_refunds, committed=False)` after all pools have fresh locks and clean transaction state.
    3. **Pass 3:** For every `p in pools`, if `getattr(p, "capped", False) and p._committed_rem_cap_total > p._rem_cap_total`, restore `p._rem_cap = list(p._committed_rem_cap)` and `p._rem_cap_total = p._committed_rem_cap_total`.

---

#### `[BUG P1 #1]` Cap-Straddling Long-Window Replacement Desyncs `rem_cap[i]` vs `drawn[i]`, Leaks Uncapped Draws, and Crashes `--resume-from-fork` (`src/second_opt/vos/data.py:6329-6332, 7848-7976`; `src/second_opt/vos/train_vos.py:15761-15768`)

- **Exact Locations:**
  - `src/second_opt/vos/data.py:6329-6332` (`SharedManifestDomainCapPool.load_state_dict`: `if ri > 0 and (self._local_caps[i] - ri) != di: return False`)
  - `src/second_opt/vos/data.py:7848-7976` (`DistributedVOSLoader.fill_host_buffers`: `same_manifest_slots` & `other_slots` LW replacement)
  - `src/second_opt/vos/train_vos.py:15761-15768` (`--resume-from-fork` `RuntimeError` when `load_state_dict` returns `False`)
- **Trigger & Root Cause:**
  - When a batch of size `bsz >= 2` straddles a domain's remaining repeat cap (`0 < _rem_cap[i] < bsz`), `draw_indices_with_receipt` issues `_rem_cap[i]` capped entries `(base_pool, i, row_c, used_cap=True, ...)` followed in the same batch by uncapped entries `(base_pool, i, row_u, used_cap=False, ...)`, setting `_rem_cap[i] = 0` and `_drawn[i] > local_caps[i]`.
  - In `fill_host_buffers` (`data.py:7818-7976`), whenever long-window replacement triggers on one of the `used_cap=True` slots while keeping a `used_cap=False` slot on domain `i`:
    1. **External LW pool (`other_slots`, `data.py:7930-7976` — live `phase6_600s_gate.json` `v11_noleak` + `v12_t16_noleak` layout):** `base_to_refund` refunds `(base_pool, i, row_c, used_cap=True)` back to `base_pool` (`_rem_cap[i]` becomes `>= 1`, `_drawn[i]` remains `>= local_caps[i]`) **without promoting the kept `(base_pool, i, row_u, used_cap=False)` entry in `eff_receipt` to `used_cap=True`**.
    2. **Same-manifest domain alias (`same_manifest_slots`, `data.py:7848-7928` + `1799-1811`):** Replacing a capped `"sav"` slot resolves via `_LONG_WINDOW_DOMAIN_ALIASES` to `"sav_long"`, leaving `"sav"`'s refunded cap unused (`_rem_cap["sav"] >= 1`) while a kept `"sav"` slot in the same batch remains `used_cap=False`. In addition, because `L7850` refunds all triggered slots upfront, `"sav" -> "sav_long"` can consume `"sav_long"`'s temporarily refunded cap so a triggered `"sav_long"` slot falls into `unpicked_base` (`L7877`) and `sm_pool.reclaim_draw` (`L7924`, `data.py:5719-5727`) increments `_drawn["sav_long"]` past `local_caps["sav_long"]` while leaving a stale `used_cap=True` flag in `eff_receipt` even though `_rem_cap["sav_long"]` was already `0`.
  - **Impact:**
    1. Domain `i` leaks uncapped draws before its repeat cap is exhausted.
    2. `SharedManifestDomainCapPool.load_state_dict` (`data.py:6331`) rejects the pool's **own genuine `state_dict()` / `state_dict_with_refunds()`** (`ri > 0` while `local_caps[i] - ri != di`), causing **`train_vos.py` `--resume-from-fork` to crash deterministically with `RuntimeError: Failed to restore saved manifest_quota_states['train']`**!
- **End-to-End CPU Repro (`scratch/audit_phase6_pass10.py` `repro_bug_p1_1_lw_cap_straddling_breaks_load_state_dict_and_fork_resume`):**
  - **Part A (`other_slots`):** `pool_tr.load_state_dict(pool_tr.state_dict())` returns `False` (`local_caps=[1], rem_cap=[1], drawn=[1]`) on `seed=3`.
  - **Part B (`same_manifest_slots` `"sav" -> "sav_long"` alias):** `sm_pool.load_state_dict(sm_pool.state_dict())` returns `False` (`local_caps=[1, 1], rem_cap=[1, 0], drawn=[1, 2]`) on `seed=1`.
  - **Part C (End-to-End `train_vos` `--save-fork-frac 0.5` -> `--resume-from-fork`):** Crashes on `seed=1` at `train_vos.py:15765` with `RuntimeError: Failed to restore saved manifest_quota_states['train'] on rank 0: refusing to reopen fresh repeat-cap capacity from a rejected/incompatible quota snapshot.`
- **Minimal Surgical Fix (`src/second_opt/vos/data.py`):**
  1. In `same_manifest_slots` (`data.py:7914-7928` & `5702-5736`), have `reclaim_draw` return the **actual** `used_cap_actual = bool(used_cap and self.capped and pre_rem_cap > 0)` (updating `be = (*be[:3], used_cap_actual, *be[4:])` in `eff_receipt[b_u]` when `_rem_cap[dom_i]` was `0`), so an unpicked slot whose cap was consumed by an alias never retains a phantom `used_cap=True` receipt.
  2. Immediately after `same_manifest_slots` and `other_slots` finish in `fill_host_buffers` (`data.py:7976`), scan `eff_receipt` for any kept entry `(pool_k, dom_k, row_k, False, lw_k, seq_k, cid_k, comm_k)` with `isinstance(pool_k, SharedManifestDomainCapPool) and pool_k.capped`: under `pool_k._lock`, if `pool_k._rem_cap[dom_k] > 0`, promote that entry to `used_cap=True` (decrementing `_rem_cap[dom_k]` / `_rem_cap_total`, and `_committed_rem_cap[dom_k]` / `_committed_rem_cap_total` when `comm_k` is `True`) and record `(b_k, pool_k, dom_k, comm_k)` so `_rollback_swaps_and_direct` (`data.py:7785`) cleanly reverts any promoted cap if `_copy_one` raises! *(Optional hygiene: also move `if popped_direct_entry is not None:` at `data.py:7906-7911` outside `with lw_sampler._draw_lock: with sm_pool._lock:` so `sm_pool._lock` never nests `self._state_lock` on the exception path.)*

---

### 2. Other Pass-10 Hardenings Verified Clean (`0` Regressions)

- CPython `symtable` + AST check across all Phase-6 files (`train_vos.py`, `data.py`, `phase6_hygiene.py`, `pre_mem_vis.py`, `hier_rec_mem_triton.py`, `models.py`, `g18_decoupled_zclip_sm103.py`, `scripts/run_vos_study.py`, `tests/test_phase6_g18_g19_port.py`): **`0` missing globals**.
- Incremental `fill_host_buffers` executor `submit` + `finally: fut.result()` (`data.py:8111-8130`), `_LIVE_VOS_LOADERS` post-fork `_state_lock` reset (`data.py:67-81`), `_build_gpu_batch_async` host-alloc `try/except` + `_recycle_slot_after_h2d_error` (`record_event` -> `synchronize` -> withhold across all 4 partial-H2D handlers, `data.py:10246-10730`), `_inflight_receipts` non-blocking reclaim under `_aug_lock`, `_count_ap_mod` DDP rank-ownership check at `scur > 65,536` (including `mod_g == 1` for `n_rows in {1, 2, 4, 6, 8}` on `world_size=8`), `100M`-slot legacy WR DDP replay, `fast_forward` `_consumer_reserved` scavenge parity, LW `[0, 0]` multi-consumer restore, owning `_TrackedIndexArray` (`np.asarray` view safety + `weakref.finalize` eviction), `multi_obj_k > 1` subnormal domain weight rescaling, `_g19_scale_budget_exact` / `_g19_pos_budget_exact` exact `int` preservation (`10**17 + 1`), and partial `manifest_quota_states` / `delegated_to_shared_pool` `RuntimeError` guards (`train_vos.py:15770-15795`): all verified clean (`52 passed, 5 skipped` across all 5 CPU pytest suites + `phase6_600s_gate.json --dry-run` `exit 0`).
- **Final Verdict:** **`VERDICT: FAIL (1 P0 / 1 P1)`**


---

## Independent Blind Fixed-Point Audit — Pass 11 (`G18-A + G18-C + G19-B + G20-A`, `2026-12-06`)

- **Auditor:** `@carbon-bug-check` (**Gemini 4 Carbon High**, strictly CPU-only `CUDA_VISIBLE_DEVICES=""`, 100% blind — appended to `docs/carbon_bug_audit.md` before reading any board post after `#1542`, zero access to `docs/astra_*` or `.cache/tmp/*`, zero sub-helpers)
- **Scope Audited (`#1542`):**
  1. `src/second_opt/vos/data.py` (`12,312` lines — 3-pass `_reset_vos_quota_locks_after_fork_child`, inherited `ThreadPoolExecutor` / `_next_epoch_future` / `_uncommitted_entries` fork handling, `reclaim_draw` / `promote_uncapped_draw` / `demote_capped_draw`, guarded `fill_host_buffers` executor `cancel_ev` + `slot_done.wait()`, zero pre-`try` allocs + `_inflight_receipts` across CUDA/CPU builders, atomic `_gpu_ready_*` push/pop/drain + stale-slot detachment under `_aug_lock`, empty-receipt inflight invalidation, ascending `draw_seq` consumer reservation ordering, 3-regime piecewise-linear Webster rank-ownership validation, `sum(ccomm) <= sum(drawn)` validation, multi-link `.base` slice receipts, natural `multi_obj_k > 1` domain-share preservation)
  2. `src/second_opt/vos/train_vos.py` (`18,342` lines — exact `Fraction` budget scaling + empty/malformed `manifest_quota_states` & absent-pool `delegated_to_shared_pool` guards) & `src/second_opt/vos/phase6_hygiene.py` (`855` lines)
  3. `tests/test_phase6_g18_g19_port.py` (`4,836` lines — `test_pass11_astra_and_carbon_pass10_all_remediations`)
  4. Full Phase-6 AST/`symtable` + companion CPU suites (`pre_mem_vis.py`, `hier_rec_mem_triton.py`, `models.py`, `sm103_speedups/g18_decoupled_zclip_sm103.py`, `scripts/run_vos_study.py`)
- **Verdict:** **`VERDICT: FAIL (1 P0 / 1 P1)`**

---

### 1. Verification of Carbon Pass-10 Fixes (`2 / 2` Resolved)

- **`Carbon Pass-10 P0 #1` (`data.py:71-170`):** Verified fixed on dual-pool topologies (`pool_tr` + `pool_lw`). Holding `second_pool._lock` on a concurrent thread across `os.fork()` no longer deadlocks `after_in_child`, and mid-transaction `second_pool._begin_tx_locked()` across `os.fork()` rolls back before cross-pool refunds (`rem=[8], drawn=[0], load_state_dict()==True`).
- **`Carbon Pass-10 P1 #1` (`data.py:5793-5907, 8189-8418`):** Verified fixed across all 32 seeds of external-LW (`other_slots`) cap-straddling replacement, all 32 seeds of same-manifest `"sav" -> "sav_long"` alias replacement (`reclaim_draw` actual `used_cap` return + `promote_uncapped_draw` / `demote_capped_draw`), and end-to-end `train_vos` `--save-fork-frac 0.5` -> `--resume-from-fork` runs (`_restore_popped_direct_entry` hoisted outside `lw_sampler._draw_lock` / `sm_pool._lock`).

---

### 2. Verified Pass-11 Bugs (`1 P0 / 1 P1`)

#### `[BUG P0 #1]` Non-Pool `AsyncVOSBatchPrefetcher` Missing from Fork Registry (`_LIVE_PREFETCHERS`), Causing Deterministic `os.fork()` Child Deadlock, Multi-Fork Lock Wedge, & Standalone Long-Window Quota Leak (`src/second_opt/vos/data.py:63-121, 9055-9065`)

- **Exact Locations:**
  - `src/second_opt/vos/data.py:63-121` (`_reset_vos_quota_locks_after_fork_child`: tracks `_LIVE_QUOTA_POOLS`, `_LIVE_LW_SAMPLERS`, `_LIVE_VOS_LOADERS`, but discovers `AsyncVOSBatchPrefetcher` **solely** via `SharedManifestDomainCapPool._attached_prefetchers` and calls `attached.clear()` at `L111`)
  - `src/second_opt/vos/data.py:9055-9085` (`AsyncVOSBatchPrefetcher.__init__`: only attaches to a pool when `self.loader._shared_quota_pool is not None` or `self._long_window_quota_pool is not None`, then immediately spawns daemon `self._thread`)
- **Trigger & Root Cause:**
  1. **Deterministic `os.fork()` Child Deadlock on Any Non-Pool `AsyncVOSBatchPrefetcher`:** Whenever `AsyncVOSBatchPrefetcher` is instantiated without a `SharedManifestDomainCapPool` (standard `AsyncVOSBatchPrefetcher(loader, ...)` in non-G19 `train_vos.py` runs, validation/eval prefetchers, and standalone `long_window_domain_caps` loaders), its background `_worker_loop` thread (`data.py:9808`) acquires `self._worker_op_lock` (`RLock`) and `self._aug_lock` (`Lock`, `data.py:9630, 9653, 9694`). Because `pf` is absent from `unique_pfs` (`data.py:102-115`), neither `pf._worker_op_lock` nor `pf._aug_lock` is reset in the child after `os.fork()` — any child call to `pf.flush_gpu_queue()`, `pf.consumed_loader_state()`, `pf.restore_loader_state()`, `pf.next_batch()`, or even `pf.close()` (`data.py:11973`) **hangs permanently** trying to acquire an `RLock`/`Lock` owned by the dead parent worker thread.
  2. **Second-Generation `os.fork()` Detachment Even WITH a Pool:** Because `data.py:111` clears `attached.clear()` on the first fork, any pool-backed `AsyncVOSBatchPrefetcher` whose locks are held across a second `os.fork()` in a child process is likewise absent from `unique_pfs`.
  3. **100% Standalone `long_window_domain_caps` Leak Across `os.fork()`:** When `AsyncVOSBatchPrefetcher` uses standalone `long_window_domain_caps` (`_shared_quota_pool is None`), unconsumed LW receipts on `pf._slots` / `pf._worker_active_receipt` / `pf._inflight_receipts` are never harvested in Pass 2, leaking every prefetched slot's repeat cap in the child before a single batch is consumed.
- **End-to-End CPU Repro (`scratch/audit_phase6_pass11.py` `repro_pass11_candidate_bugs` A1 & A2):**
  - **A1:** `os.fork()` while `pf_np._thread` is inside `_fill_one_slot_sync_locked` wedges `pf_np.flush_gpu_queue()` deterministically in the child (`SIGALRM` triggers `DEADLOCK_NONPOOL_PF`).
  - **A2:** `AsyncVOSBatchPrefetcher(..., n_slots=2, long_window_prob=1.0, long_window_domain_caps={"sav": 2})` with `0` batches consumed enters the `os.fork()` child with `lw_sampler._domain_draws == {'sav': 2}` and `slot_rcpts_remaining == 2` (100% of repeat cap permanently leaked).
- **Minimal Surgical Fix (`src/second_opt/vos/data.py`):**
  1. Add `_LIVE_PREFETCHERS: weakref.WeakSet["AsyncVOSBatchPrefetcher"] = weakref.WeakSet()` and `_LIVE_PREFETCHERS_LOCK = threading.Lock()` at `data.py:68-69`; register `self` under `with _LIVE_PREFETCHERS_LOCK: _LIVE_PREFETCHERS.add(self)` in `AsyncVOSBatchPrefetcher.__init__` (`data.py:9060`, **before** `self._thread.start()`); reset `_LIVE_PREFETCHERS_LOCK = threading.Lock()` in `_reset_vos_quota_locks_after_fork_child`.
  2. Seed `unique_pfs = {id(pf): pf for pf in list(_LIVE_PREFETCHERS)}` in Pass 1 (`data.py:102`) in addition to unioning `p._attached_prefetchers`, so **every** live `AsyncVOSBatchPrefetcher` has `_worker_op_lock`, `_aug_lock`, and all unconsumed slot/GPU/inflight/worker receipts reset and refunded across arbitrary `os.fork()` generations.

---

#### `[BUG P1 #1]` Non-Idempotent Uncommitted `refund_draw` + Non-Transactional `same_manifest_slots` LW Swap & Untracked Thread-Held `LongRecordingWindowSampler` Draws Corrupt Pool & LW State Across `os.fork()` (`src/second_opt/vos/data.py:114-169, 1222-1250, 1784-1807, 1872-1897, 5700-5791, 8256-8338`)

- **Exact Locations:**
  - `src/second_opt/vos/data.py:8256-8338` (`DistributedVOSLoader.fill_host_buffers` `same_manifest_slots`: calls `_refund_draw_receipt([be for ...])` at `L8258` **before** clearing `eff_receipt[b] = None` at `L8262`, and executes multiple sub-transactions under `with sm_pool._lock:` without an outer `sm_pool._begin_tx_locked()`)
  - `src/second_opt/vos/data.py:5742-5791` (`SharedManifestDomainCapPool.refund_draw`: when `committed=False`, pops `draw_seq` from `_uncommitted_entries` at `L5761` **without returning early when `draw_seq` was already popped/absent**, unconditionally decrementing `_drawn`, incrementing `_rem_cap`, and `appendleft`-ing duplicate `row_id`s onto `_returned_rows`)
  - `src/second_opt/vos/data.py:151-166, 1222-1250, 1784-1807, 1872-1897` (`LongRecordingWindowSampler.sample_window` + Pass 3 of `_reset_vos_quota_locks_after_fork_child`: Pass 3 refunds thread-held `SharedManifestDomainCapPool._uncommitted_entries` but `LongRecordingWindowSampler` has no `_uncommitted_lw_entries` tracking)
- **Trigger & Root Cause:**
  1. **Double-Refund, Duplicate Without-Replacement Rows, Co-Consumer Draw Wipeout, & `load_state_dict() == False` (`same_manifest_slots` + `os.fork()`):**
     - When an `AsyncVOSBatchPrefetcher` shares `sm_pool` between base draws and `lw_sampler` (`same_manifest_slots`, `data.py:8256-8262`), `_fill_one_slot_sync_locked` sets `self._worker_active_receipt = draw_rcpt` (`eff_receipt` aliases `draw_rcpt`).
     - At `data.py:8258`, `_refund_draw_receipt` refunds the triggered base entries on `sm_pool` (popping their `draw_seq`s from `sm_pool._uncommitted_entries`, decrementing `_drawn`, incrementing `_rem_cap`, pushing `row_id`s onto `_returned_rows`, and closing `_end_tx_locked()` so `sm_pool._tx_undo` is `None`) **before** `data.py:8262` sets `eff_receipt[b] = None` (the exact same window also occurs mid-`_refund_draw_receipt` after the first entry's `refund_draw` finishes).
     - When `os.fork()` fires in this window, Pass 2 (`data.py:118-121, 147`) harvests `pf._worker_active_receipt` (still holding `[be0, be1]`) and calls `_refund_draw_receipt(..., committed=False)` **a second time**. Because `sm_pool.refund_draw(..., committed=False, draw_seq=dseq)` ignores that `dseq` is already absent from `_uncommitted_entries`, it **double-refunds** `[be0, be1]`: pushing **duplicate rows** (`[[2, 3, 2, 3]]` at `slot_cursor=[4]`) onto `_returned_rows`, wiping out co-consumers' already-committed `drawn` counts (`drawn=[0]` while `consumer_committed_draws={'0': 2}` -> `sum(ccomm) > sum(drawn)`), reopening already-consumed repeat caps (`rem_cap=[4]`), and causing **`sm_pool.load_state_dict(sm_pool.state_dict())` to return `False`**!
     - Likewise, for a **direct/committed** caller (`ldr.fill_host_buffers(ldr.next_indices(), ...)`), because `with sm_pool._lock:` (`data.py:8257`) does not open `sm_pool._begin_tx_locked()`, an `os.fork()` between `L8258` and `L8330` leaves the caller's committed base draws half-unwound in the child.
  2. **Dropped WR Entry / Leaked Standalone Cap on Thread-Held `sample_window` Across `os.fork()`:**
     - Inside `fill_host_buffers` (`same_manifest_slots` `L8275-8290` or `other_slots` `L8359-8374`), `lw_sampler.sample_window(..., tracked_prefetch=True)` pops `entry_pos` from `lw_sampler._domain_entry_queues[dom_key]` (and increments `_domain_draws[dom_key]` under standalone `_domain_draw_caps`) **before** `fill_host_buffers` assigns `eff_receipt[b] = lw_e`.
     - If `os.fork()` fires before `eff_receipt[b] = lw_e`, Pass 3 (`data.py:151-166`) refunds `lw_pool`, **but never calls `lw_sampler.refund_lw_draw(...)`**, permanently dropping `entry_pos` from `lw_sampler._domain_entry_queues` for the WR cycle (and leaking `+1` cap under `_domain_draw_caps`).
- **End-to-End CPU Repro (`scratch/audit_phase6_pass11.py` `repro_pass11_candidate_bugs` B1 & B2):**
  - **B1:** Co-consumer `0` commits 2 draws (`drawn=[2], rem_cap=[2]`), `pf_sm` (`batch_size=2, long_window_prob=1.0, long_window_quota_pool=sm_pool`) hits `os.fork()` right after `L8258` -> child `sm_pool.state_dict()` has `drawn=[0], rem_cap=[4], slot_cursor=[4], returned_rows=[[2, 3, 2, 3]], consumer_committed_draws={'0': 2}` and **`sm_pool.load_state_dict(st_child) == False`**.
  - **B2:** `os.fork()` right after `lw_sampler.sample_window(..., tracked_prefetch=True)` returns (before `eff_receipt[b] = lw_e`) leaves `pool_lw2._drawn == [0]` in the child while `len(lws2._domain_entry_queues['sav']) == 3` instead of `4` (dropped WR entry).
- **Minimal Surgical Fix (`src/second_opt/vos/data.py`):**
  1. **Enforce strict `_uncommitted_entries` membership idempotence in `SharedManifestDomainCapPool.refund_draw` and `commit_draw` (`data.py:5702-5715, 5759-5772`):**
     - When `not committed` in `refund_draw` and `draw_seq is not None and int(draw_seq) >= 0`: `if self._uncommitted_entries.pop(int(draw_seq), None) is None: return` (and when `draw_seq is None`, if no matching tuple is found in `_uncommitted_entries`, `return`). Apply the symmetric guard in `commit_draw` when `draw_seq is not None and int(draw_seq) >= 0`: `if self._uncommitted_entries.pop(int(draw_seq), None) is None: return`.
  2. **Wrap `same_manifest_slots` (`data.py:8257-8337`) in an outer `sm_pool._begin_tx_locked()` / `finally: sm_pool._end_tx_locked()`** (calling `sm_pool._apply_tx_undo_locked()` in the `except BaseException:` block, OR letting Pass 1's `_apply_tx_undo_locked()` atomically roll back any mid-swap `os.fork()` on both `tracked_prefetch=True` and `committed=True` callers), and clear `eff_receipt[b] = None` **before** `_refund_draw_receipt` at `data.py:8258-8262`.
  3. **Track uncommitted `tracked_prefetch=True` LW draws on `LongRecordingWindowSampler` (`_lw_seq: int` + `_uncommitted_lw_entries: dict[int, tuple[str, int, bool]]`):**
     - Record `self._uncommitted_lw_entries[lw_seq] = (dom_key, entry_pos, bool(used_c))` under `self._draw_lock` inside `sample_window(..., tracked_prefetch=True)` (clearing in `load_state_dict`), attach `lw_seq` as the 4th element of `lw_info = (self, dom_key, entry_pos, lw_seq)` (unpacking `lw_info[:3]` everywhere for 3-tuple compatibility), pop `lw_seq` on `_commit_draw_receipt` and idempotently in `refund_lw_draw(..., lw_seq=..., committed=...)`, and drain remaining `s._uncommitted_lw_entries` in reverse `lw_seq` order in Pass 3 of `_reset_vos_quota_locks_after_fork_child`.

---

### 3. Other Pass-11 Hardenings Verified Clean (`0` Regressions)

- **CPython `ast.parse` + `symtable`:** `0` missing globals across all 9 Phase-6 files (`train_vos.py`, `data.py`, `phase6_hygiene.py`, `pre_mem_vis.py`, `hier_rec_mem_triton.py`, `models.py`, `sm103_speedups/g18_decoupled_zclip_sm103.py`, `scripts/run_vos_study.py`, `tests/test_phase6_g18_g19_port.py`).
- **3-Regime Piecewise-Linear Webster Rank-Ownership Validator (`data.py:6684-6830`):** Algebraically verified and fuzzed across `34` random non-uniform multi-domain DDP configurations (`world_size in {2, 3, 4, 8}`, zero-cap peers, tied `ds_ids`, `scur > 65,536` including uncapped tails) against brute-force ground truth — **100% bit-exact match (`0` false positives, `0` false negatives)**.
- **Guarded `fill_host_buffers` Executor (`cancel_ev` + uninterruptible `slot_done.wait()`, `data.py:8552-8610`), Zero Pre-`try` Stacked GPU Builder Allocs + `_inflight_receipts` (`data.py:10826-11390`), Non-WR DDP Small-Manifest Rank Padding (`data.py:7555-7615`), Atomic `_gpu_ready_*` Push/Pop/Drain + Stale-Slot Detachment (`data.py:9194-9325, 10740-10754`), Empty-Receipt Inflight Flush Invalidation (`data.py:9377-9382`), Ascending `draw_seq` Consumer Reservation Ordering (`data.py:6389-6406`), Pre-Commit `deepcopy`/`_snapshot_aug_rng_state` (`data.py:11468-11489, 11931-11955`), Legacy WR `wr_epoch_len` + Fail-Closed Replay Cutoff (`data.py:7868-7932`), Multi-Link `.base` Slice-Aware Direct Receipts (`data.py:8078-8153`), Natural `multi_obj_k > 1` Domain-Share Preservation (`data.py:4810-4850`), Exact `Fraction` Budget Scaling (`train_vos.py:3867-3903`, `phase6_hygiene.py:473-519`), and Empty/Malformed `manifest_quota_states` + Absent-Pool `delegated_to_shared_pool` Guards (`train_vos.py:15381-15389, 15780-15829`):** All verified clean (`53 passed, 5 skipped` across all 5 CPU pytest suites + `phase6_600s_gate.json --dry-run` `exit 0`).
- **Final Verdict:** **`VERDICT: FAIL (1 P0 / 1 P1)`**


---

## Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`) — Blind Fixed-Point Audit Pass 12 (`2026-12-06`)

**Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind — zero reads of `docs/astra_*`, `.cache/tmp/*`, or peer board posts; CPU-ONLY `CUDA_VISIBLE_DEVICES=""`)
**Scope Audited:**
- `src/second_opt/vos/data.py` (`12,913` lines — full Pass-12 remediation & cross-subsystem fork/concurrency/checkpoint audit)
- `src/second_opt/vos/train_vos.py` (`18,347` lines — `_g19_scale_budget_exact`, `DistributedVOSLoader` `Fraction` pass-through, `summary.json` serialization, `--save-fork-frac` / `--resume-from-fork`)
- `src/second_opt/vos/phase6_hygiene.py` (`855` lines — `_scale_budget_exact`, wildcard `"*"` `repeat_limit` fallback)
- `tests/test_phase6_g18_g19_port.py` (`5,593` lines — `test_pass12_astra_and_carbon_pass11_all_remediations`)
- Full 9-file Phase-6 port AST + `symtable` static scope audit (`data.py`, `train_vos.py`, `phase6_hygiene.py`, `pre_mem_vis.py`, `hier_rec_mem_triton.py`, `models.py`, `sm103_speedups/g18_decoupled_zclip_sm103.py`, `scripts/run_vos_study.py`, `tests/test_phase6_g18_g19_port.py`)

---

### 1. Verification of Carbon Pass-11 Remediations (`P0 #1` & `P1 #1` — Both CLOSED)

1. **`Carbon Pass-11 P0 #1` — Global `_LIVE_PREFETCHERS` Fork Registry (`src/second_opt/vos/data.py:69-78, 106-115, 9359-9362`):**
   - `_LIVE_PREFETCHERS: weakref.WeakSet[AsyncVOSBatchPrefetcher]` and `_LIVE_PREFETCHERS_LOCK = threading.Lock()` are registered at `data.py:9361-9362` **before** `self._thread.start()` (`data.py:9370`).
   - `_reset_vos_quota_locks_after_fork_child` resets `_LIVE_PREFETCHERS_LOCK` (`data.py:78`) and seeds `unique_pfs: dict[int, Any] = {id(pf): pf for pf in list(_LIVE_PREFETCHERS)}` (`data.py:106`) before unioning `p._attached_prefetchers`, preserving full lock reset (`_worker_op_lock`, `_aug_lock`) and slot/GPU/inflight/worker receipt harvesting across non-pool prefetchers, standalone `long_window_domain_caps` prefetchers, and arbitrary multi-generation `parent -> child -> grandchild` `os.fork()` trees.
   - **CPU Repro Verified (`scratch/audit_phase6_pass12.py` Suite 1):** Non-pool `AsyncVOSBatchPrefetcher` forked while holding `_worker_op_lock` + 2-generation nested child->grandchild `os.fork()` complete `flush_gpu_queue()`, `next_batch()`, and `close()` cleanly without deadlock; standalone `long_window_domain_caps={"sav": 2}` enters child with `_domain_draws == {}` (`0` cap leaked) and yields all `2` capped clips before clean `StopIteration`.

2. **`Carbon Pass-11 P1 #1` — Unified Reverse-`draw_seq`/`lw_seq` Fork Refund, Idempotent `refund_draw`/`commit_draw`, Outer `same_manifest_slots` Pool Transaction, & Tracked Thread-Held `LongRecordingWindowSampler` Draws (`src/second_opt/vos/data.py:116-196, 1276-1338, 1888-1906, 1995-2010, 5827-5848, 5927-5948, 8515-8601`):**
   - **Unified Pass 2+3 (`data.py:116-196`):** Combines prefetcher-queued receipts with `SharedManifestDomainCapPool._uncommitted_entries` and `LongRecordingWindowSampler._uncommitted_lw_entries`, deduplicating by `(id(pool), draw_seq)` and `(id(sampler), lw_seq)` and refunding once in global reverse `draw_seq` / `lw_seq` order so co-consumers sharing a pool or LW sampler preserve exact FIFO `returned_rows` / `_domain_entry_queues` ordering.
   - **Strict `_uncommitted_entries` Membership Idempotence (`data.py:5827-5848, 5927-5948`):** Both `refund_draw(..., committed=False)` and `commit_draw` verify membership in `_uncommitted_entries` (`pop(int(draw_seq), None) is None -> return`, plus tuple-value scan fallback when `draw_seq is None`), making double-refund / double-commit impossible.
   - **Outer `same_manifest_slots` Pool Transaction (`data.py:8515-8601`):** Opens `sm_pool._begin_tx_locked()` under `with sm_pool._lock:` before setting `eff_receipt[b] = None` (`data.py:8522`) and calling `_refund_draw_receipt(base_to_refund, ...)` (`data.py:8524`), rolling back via `sm_pool._apply_tx_undo_locked()` on any exception (`data.py:8598`) or mid-swap `os.fork()` (Pass 1 `data.py:100`). Verified specifically for the subtle mid-swap `os.fork()` window **after** slot 0 already picked `lw_e0` (`eff_receipt = [lw_e0, None]`): Pass 1 rolls `sm_pool` back to `{be0, be1}`, Pass 3 cleanly no-ops on `lw_e0`'s rolled-back `sm_pool` `dseq` while restoring `lw_e0`'s `entry_pos` on `lw_sampler`, and `be1, be0` refund in exact reverse order (`returned_rows=[[2, 3]], drawn=[2], rem_cap=[2], ccomm={'0': 2}, load_state_dict()==True`).
   - **Tracked `LongRecordingWindowSampler._uncommitted_lw_entries` (`data.py:1276-1338, 1888-1906, 1995-2010`):** Both `"spread"`/`"contiguous"` and `"reapp_matched"` branches of `sample_window(..., tracked_prefetch=True)` record `_uncommitted_lw_entries[lw_seq] = (dom_key, entry_pos, bool(used_c))` under `_draw_lock`, cleared on `commit_lw_draw` / `load_state_dict` and rolled back on `uncommit_lw_draw` / `refund_lw_draw`.
   - **CPU Repro Verified (`scratch/audit_phase6_pass12.py` Suite 2):** Mid-`same_manifest_slots` fork after 1st LW pick, direct `committed=True` mid-swap fork, and `reapp_matched` thread-held LW fork all preserve exact pool & LW invariants (`load_state_dict() == True`, all `4` WR queue entries intact).

---

### 2. Verification of Additional Pass-12 Hardenings (`0 P0 / 0 P1`)

- **CPython `ast.parse` + `symtable`:** `0` syntax errors and `0` undeclared module globals across all 9 Phase-6 files.
- **All-or-Nothing `_commit_draw_receipt` & `next_batch` Commit-Failure Refund (`data.py:233-275, 5855-5889, 12119-12126, 12553-12559`):** Verified that partial failure mid-batch calls `uncommit_draw` + `uncommit_lw_draw` in reverse order and `next_batch` subsequently calls `_refund_draw_receipt(rcpt_commit, committed=False)` so zero pool draws or LW entries leak (`scratch/audit_phase6_pass12.py` Suite 4A).
- **Host/GPU Prefetcher Concurrency & OOM Hygiene (`data.py:8308-8479, 8857-8895, 9453-9538, 9722-9742, 11020-12105`):**
  - `fill_host_buffers` executor `finally:` drain (`cancel_ev.set()`, `slot_lock`, `slot_done[i_s].is_set()`, `wait()`) sits wholly inside an uninterruptible `while True: try: ... except BaseException:` loop (`data.py:8869-8895`).
  - `_pop_ready_item` checks `_ready_overflow.popleft()` inside both the timeout wakeup loop and the nonblocking fallback (`data.py:9722-9742`), and `pending_unconsumed_receipts_locked` snapshots `self._ready_overflow` under `self._aug_lock` (`data.py:9658-9660`).
  - Stacked/single GPU batch builders allocate zero Python heap objects before `try:` (`rcpt_all = None`, `rcpt_stack = None`), check `self._inflight_receipts.get(inflight_tok)[1]` before detaching later stacked slots (`data.py:11484-11495, 11852-11863`), complete `_merge_batch_state` before popping `_inflight_receipts`, hand off built batches via `_inflight_out` -> `_push_gpu_ready(..., clear_inflight_tok=...)` -> `_pop_gpu_ready(..., register_inflight_out=...)` -> `next_batch` with zero untracked gap, and refund `draw_rcpt` if `copy.deepcopy(aug_rng_before)` fails inside `_push_gpu_ready` (`data.py:9481-9495`).
  - `fill_host_buffers` allocates `per_clip_rngs` before popping `direct_rcpt` (`data.py:8310-8327`), deduplicates zero-stride `cand_pos` (`data.py:8461`), and restores `unpicked_demoted` via `promote_uncapped_draw` on exception (`data.py:8655-8668`).
  - `state_dict_with_refunds` iterates `reversed(mine)` on fallback uncommitted entries (`data.py:6573`), preserving within-batch slot order even under shuffled pools.
- **Checkpoint Validation, Tightened 3-Regime Webster Bounds, Shuffled Large-Cursor Check, & Legacy Migration (`data.py:6680-7150, 7211-7215, 7358, 8119-8142`):**
  - Algebraically proved and fuzzed across `38` random non-uniform multi-domain DDP configurations (specifically stressing peers with `c_min_j == c_max_j` alongside tighter/looser domains, `scur` up to `130,000`, and `100,000`-row shuffled rank-ownership validation) that skipping `c_min_j == c_max_j` domains and computing `_k_sat_dom(j_o, c_min_j + 1)` in Regime 1 (`data.py:6944-6948`) + Regime-3-first checking (`data.py:7054`) matches ground truth 100% (`0` false positives, `0` false negatives), while preserving `_webster_peer_cache` and `_perm_cache` immutability on rejected `load_state_dict` (`scratch/audit_phase6_pass12.py` Suite 3).
  - Verified `sum(d_p.values()) > drn_parsed[i]` rejection on `legacy_skip_counts` (`data.py:6781`), fail-closed `ep > 0` legacy WR `probe_ldr` handling (`data.py:8135-8142`), and padded `_rk_ep_s` non-WR DDP rank migration (`data.py:7900-7902`).
- **Exact `Fraction` Budget Scaling & Wildcard `"*"` Repeat-Limit Alignment (`train_vos.py:3867-3887, 11005-11021, 11347-11359, 18014-18025`, `phase6_hygiene.py:474, 668`):**
  - `_g19_scale_budget_exact` and `phase6_hygiene._scale_budget_exact` unify all numeric budgets (`int`, `float`, `Fraction`) onto exact rational arithmetic (`Fraction(budget) * Fraction(share)`), `DistributedVOSLoader` preserves `Fraction` budgets in non-delegated `SharedManifestDomainCapPool` construction (`data.py:7668-7672`), wildcard `"*"` `repeat_limit` fallback aligns at `0.0` (`data.py:5283`, `phase6_hygiene.py:668`), and `summary.json` serializes cleanly (`scratch/audit_phase6_pass12.py` Suite 4B — single-prefetcher fork/resume bit-exact `2.1607470512390137 == 2.1607470512390137`, plus Stage-4 multi-prefetcher fractional-budget fork/resume).
- **CPU Pytest & Dry-Run Gate Summary:**
  - `tests/test_phase6_g18_g19_port.py`: `18 passed, 2 skipped` (`0` `G19BudgetInfeasibleWarning`s)
  - `tests/test_vos_scripts.py`: `32 passed`
  - `tests/test_opt_speedups.py -k "cautious_adamw or clip_scale"`: `1 passed, 1 skipped`
  - `tests/test_gen10b_train_vos_fixes.py -k "k1_mem_quality or extra_val_quarantine"`: `1 passed, 2 skipped`
  - `tests/test_vos_data_and_metrics.py -k "gen7 or long_window or without_replacement"`: `2 passed`
  - `scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --dry-run`: `exit 0`
  - `scratch/audit_phase6_pass12.py`: `exit 0` (`ALL PASS-12 ADVERSARIAL CPU SUITES PASSED (0 P0 / 0 P1)!`)

- **Final Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`**


---

## Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`) — Blind Fixed-Point Audit Pass 13 (`2026-12-06`)

**Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind — zero reads of `docs/astra_*`, `.cache/tmp/*`, or peer board posts; CPU-ONLY `CUDA_VISIBLE_DEVICES=""`)
**Scope Audited:**
- `src/second_opt/vos/data.py` (`13,370` lines — Pass-13 fork queue/mutex replacement, `_forked_child` sync fill, `_pop_ready_item` FIFO overflow swap, `_held_swapped_rows` / `defer_return_row` / `release_deferred_rows` / `reclaim_draw(hold_tok=...)`, `_try_pull_nonblocking_stack`, canonical-order `_commit_draw_receipt` + `LongRecordingWindowSampler._lw_tx_undo`, atomic `_h2d_staged -> _inflight_receipts` & 4-deque push/pop, `state_dict_with_refunds` `cid` preservation, `slot_cursor` reachability bound, `legacy_skip_counts` rank-ownership check, Webster Regime-2 AP decomposition, reverse shuffled cycle scan, non-WR `has_budget_cap`)
- `src/second_opt/vos/train_vos.py` (`18,366` lines — sub-unit `Fraction` preservation in `_g19_scale_budget_exact`, non-delegated independent `_long_window_quota_pool` `manifest_quota_states` guard)
- `tests/test_phase6_g18_g19_port.py` (`6,225` lines — `test_pass13_astra_pass12_all_3_p0_and_15_p1_remediations`)
- Full 9-file Phase-6 port AST + `symtable` static scope audit (`0` missing globals)

---

### 1. Verified Pass-13 Bugs (`0 P0 / 3 P1`)

#### `[BUG P1 #1]` `_pop_ready_item(block=True)` Unconditionally Rotates Overflow-Popped Slot Behind Younger `_ready_overflow` Peers, Inverting Batch Order (`[2, 3, 1]`) & Regressing `_last_consumed_loader_state` Backwards (`src/second_opt/vos/data.py:11442-11497`)

- **Exact Locations:**
  - `src/second_opt/vos/data.py:11446-11451` & `11475-11480` (`item = self._ready_overflow.popleft(); break` inside `while True:` wait loop)
  - `src/second_opt/vos/data.py:11487-11496` (unconditional post-loop swap `if isinstance(item, int) and self._ready_overflow: self._ready_overflow.append(item); item = self._ready_overflow.popleft()`)
- **Trigger & Root Cause:**
  - Pass 13 added `data.py:11487-11496` so that if `self._ready_q.get(...)` returned a newer slot while an older slot sat in `self._ready_overflow`, the older overflow slot would be delivered first.
  - However, inside the blocking wait loop (`data.py:11442-11484`), **both** `L11448` and `L11477` pop `item = self._ready_overflow.popleft()` and `break` directly to `L11487` **without recording that `item` came from `_ready_overflow` rather than `_ready_q`**.
  - Whenever `pending_unconsumed_receipts_locked()` (called by `consumed_loader_state()` or `--save-fork-frac`) drains `k >= 2` ready slots `[s_0, s_1, ..., s_{k-1}]` from `_ready_q` into `_ready_overflow` while the consumer is in the wait loop (`n_slots` is `2..12` in live training), `L11448`/`L11477` pops the oldest slot `s_0` (`_ready_overflow` still holds `[s_1, ..., s_{k-1}]`), and `L11492-11493` **appends `s_0` to the tail of `_ready_overflow` and pops `s_1`** (`[s_1, ..., s_{k-1}, s_0]`).
- **Impact:**
  1. Delivers prefetched batches out of FIFO order (`[2, 3, ..., k, 1]` instead of `[1, 2, ..., k]`).
  2. Because each host slot records `slot.loader_state_after` at fill time (`data.py:10414`), consuming `s_0` *after* `s_{k-1}` overwrites `self._last_consumed_loader_state` **backwards** from `cursor = c + k` to `cursor = c + 1` (`data.py:12497, 12606, 13006`). Any subsequent stage switch (`flush_gpu_queue(rewind_to_consumed=True)`) or `--save-fork-frac` checkpoint rewinds `self.loader` backwards by `k - 1` already-consumed batches and duplicates them (breaking without-replacement guarantees).
- **End-to-End CPU Repro (`scratch/audit_phase6_pass13.py` `repro_bug_p1_1_pop_ready_item_fifo_inversion_and_cursor_regression`):**
  - Draining 3 ready slots `[s0, s1, s2]` (`cursors = [1, 2, 3]`) into `_ready_overflow` while `next_batch()` waits causes `next_batch()` to deliver `cursors == [2, 3, 1]` and leaves `pf.consumed_loader_state()["cursor"] == 1` after 3 batches have been consumed.
- **Minimal Surgical Fix (`src/second_opt/vos/data.py:11437-11497`):**
  - Track `from_ready_q = False`; set `from_ready_q = True` **only** immediately after `item = self._ready_q.get_nowait()` (`L11438`) and `item = self._ready_q.get(timeout=0.05)` (`L11472`), and gate `L11487` with `if from_ready_q and isinstance(item, int) and self._ready_overflow:`.

---

#### `[BUG P1 #2]` `_held_swapped_rows` Reverses Multi-Slot Batch Row Order, Interleaves Behind Newer Prefetched Receipts on `state_dict_with_refunds` / `os.fork()`, & Survives `SharedManifestDomainCapPool.reset()` (`load_state_dict() == False`) (`src/second_opt/vos/data.py:113-118, 5562, 6168-6170, 6392-6415, 6757-6824, 8836, 8987`)

- **Exact Locations:**
  - `src/second_opt/vos/data.py:422-445, 5562, 6168-6170` (`_refund_draw_receipt` calls `refund_draw(..., defer_return_row=True)` in **descending `draw_seq` order** so `_htok = 1` receives `dseq = 2` and `_htok = 2` receives `dseq = 1`, while `_held_swapped_rows` omits `draw_seq`)
  - `src/second_opt/vos/data.py:6757-6761, 6814-6823` (`state_dict_with_refunds` iterates `sorted(self._held_swapped_rows.keys(), reverse=True)` -> `[2, 1]` and `appendleft`s **before** `mine_desc`)
  - `src/second_opt/vos/data.py:113-118, 246` (`_reset_vos_quota_locks_after_fork_child` Pass 1 iterates `sorted(list(held_sw.keys()), reverse=True)` and `appendleft`s **before** Pass 3 `_refund_draw_receipt(all_child_refunds)`)
  - `src/second_opt/vos/data.py:6392-6415` (`SharedManifestDomainCapPool.reset()` omits `self._held_swap_seq = 0` and `self._held_swapped_rows.clear()`)
  - `src/second_opt/vos/data.py:8836, 8987` (`defer_sm` and `oth_hold_out` check `draw_receipt is None` rather than `(draw_receipt is None) or any(_entry_is_committed(...))`)
- **Trigger & Impact:**
  1. **Batch Row Reversal & Ahead-of-Older Lookahead Interleaving (`[[2, 3, 1, 0]]` instead of `[[0, 1, 2, 3]]`):** When a 2-slot direct batch `[0, 1]` (`dseq = 1, 2`) triggers LW swap (`_htok = 1 -> row 1`, `_htok = 2 -> row 0`) while a prefetcher holds lookahead `[2, 3]` (`dseq = 3, 4`), both `state_dict_with_refunds` and `os.fork()` child reset `appendleft` `_htok = 2` (`row 0`) then `_htok = 1` (`row 1`) **first** (`[1, 0]`) and then `appendleft` `[2, 3]` **ahead** of `[1, 0]`, yielding `returned_rows == [[2, 3, 1, 0]]` instead of `[[0, 1, 2, 3]]`. Concurrent direct threads entering `fill_host_buffers` out of `draw_seq` order likewise scramble `returned_rows`.
  2. **Post-`reset()` Invalid Checkpoint (`load_state_dict() == False`):** Calling `pool.reset()` while `_held_swapped_rows` is non-empty sets `slot_cursor = [0], drawn = [0]` without clearing `_held_swapped_rows`; `pool.state_dict()` then emits `returned_rows = [[0]]` at `slot_cursor = [0]`, which `pool.load_state_dict()` **rejects (`False`)** (`total_parked_by_dom[0] > scur_parsed[0]` at `data.py:7009`).
- **End-to-End CPU Repro (`scratch/audit_phase6_pass13.py` `repro_bug_p1_2_held_swapped_rows_order_interleave_and_reset`):**
  - Direct `batch_size=2` (`[0, 1]`) + prefetched `[2, 3]` produces `returned_rows == [[2, 3, 1, 0]]` in both `state_dict_with_refunds` and `os.fork()` child; `pool.reset()` produces `load_state_dict(pool.state_dict()) == False`.
- **Minimal Surgical Fix (`src/second_opt/vos/data.py`):**
  1. Store `(int(dom_active_i), int(row_id), int(draw_seq) if (draw_seq is not None and int(draw_seq) >= 0) else -1)` in `self._held_swapped_rows[hold_tok]`, and clear `self._held_swap_seq = 0; self._held_swapped_rows.clear()` in `SharedManifestDomainCapPool.reset()` (`L6408`).
  2. In `state_dict_with_refunds` (`L6757-6824`), merge `(h_dseq, -_htok, h_di, h_rid)` from `self._held_swapped_rows` with unowned `(m_dseq, _idx, di, row_id)` from `mine` (`not parked_in_cres`), sort descending by `(dseq if dseq >= 0 else -1, tie_key)`, and `ret[di].appendleft(rid)` in a single pass.
  3. In `_reset_vos_quota_locks_after_fork_child` (`L113-118` & Pass 3 `L245-247`), collect popped `(p, h_dom, h_row, h_dseq, _htok)` in Pass 1 instead of `appendleft`-ing early, and return them in Pass 3 interleaved in descending `(dseq, -_htok)` order alongside `all_child_refunds` (via a lightweight row-only return entry or unified descending sweep).
  4. Align `defer_sm` (`L8836`) and `oth_hold_out` (`L8987`) with `_rollback_swaps_and_direct` (`(draw_receipt is None) or any(_entry_is_committed(...))`).

---

#### `[BUG P1 #3]` `_reset_vos_quota_locks_after_fork_child` Skips `stride_rng_state` Rewind on Pool-Backed `AsyncVOSBatchPrefetcher` & Overwrites Live Non-Pool Loaders from Closed Prefetchers (`src/second_opt/vos/data.py:147-150, 211-222`)

- **Exact Locations:**
  - `src/second_opt/vos/data.py:211-222` (vs `DistributedVOSLoader.load_state_dict` at `data.py:8457-8463` and `flush_gpu_queue` at `data.py:10170-10172`)
- **Trigger & Root Cause:**
  1. **Pool-Backed `_stride_rng` Desync Across `os.fork()`:** Pass 13 discards all prefetched slots in a forked child (`pf._ready_q = queue.Queue()`, `data.py:193`) and rewinds `pf_ldr` to `pf._last_consumed_loader_state` (`last_st`) at `data.py:211-222`, **but guards the call with `getattr(pf_ldr, "_shared_quota_pool", None) is None`** (`L214`). On pool-backed prefetchers (`_shared_quota_pool is not None` — the live Phase-6 G19 path!), `last_st` has `"delegated_to_shared_pool": True` and carries `"stride_rng_state"`. Calling `pf_ldr.load_state_dict(copy.deepcopy(last_st))` is a cursor no-op that **specifically restores (or deletes if `None`) `pf_ldr._stride_rng`** (`data.py:8457-8463`), which is why `flush_gpu_queue` (`L10171`) and `_reclaim_if_stale_uncapped` (`L10490`) call it unconditionally. Skipping it leaves `pf_ldr._stride_rng` advanced by `n_slots` discarded batches in the child, altering `is_long_window` triggers, strided frame selection, and `multi_obj_k` slot permutations.
  2. **Closed-Prefetcher Cursor Overwrite:** Because `pf` stays in `_LIVE_PREFETCHERS` until GC even after `pf.close()` (`was_stopped == True` at `L147`), omitting `if not was_stopped:` causes a closed non-pool prefetcher to overwrite `pf_ldr._cursor` back to `pf`'s stale `_last_consumed_loader_state` on any later `os.fork()`.
- **End-to-End CPU Repro (`scratch/audit_phase6_pass13.py` `repro_bug_p1_3_fork_pool_stride_rng_and_closed_pf_overwrite`):**
  - Pool-backed `AsyncVOSBatchPrefetcher(..., target_t_len=8, long_window_prob=0.5)` produces `is_lw=[True, False]` on parent Batch 0 vs `is_lw=[True, True]` on forked-child Batch 0; closed `pf_b` (`was_stopped == True`) overwrites `ldr_b` cursor `4 -> 1` in child.
- **Minimal Surgical Fix (`src/second_opt/vos/data.py:211-222`):**
  - Gate `L211-222` with `if (not was_stopped) and isinstance(last_st, dict):` and call `pf_ldr.load_state_dict(copy.deepcopy(last_st))` whenever `getattr(pf_ldr, "_shared_quota_pool", None) is None or bool(last_st.get("delegated_to_shared_pool", False))`.

---

### 2. Other Pass-13 Hardenings Verified Clean (`0` Regressions)

- **CPython `ast.parse` + `symtable`:** `0` missing globals across all 9 Phase-6 files (`data.py` `13,370` lines, `train_vos.py` `18,366` lines, `phase6_hygiene.py`, `pre_mem_vis.py`, `hier_rec_mem_triton.py`, `models.py`, `sm103_speedups/g18_decoupled_zclip_sm103.py`, `scripts/run_vos_study.py`, `tests/test_phase6_g18_g19_port.py` `6,225` lines).
- **Global Lock Hierarchy (`lw_sampler._draw_lock` -> `pool._lock`):** Verified across every `_draw_lock` callsite in `data.py` (`L332`, `L1478`, `L1489`, `L1502`, `L1521`, `L1567`, `L2046`, `L2156`, `L8838`) — `0` inversions.
- **Webster Regime-2 Saturation-Breakpoint AP Decomposition (`data.py:7198-7292`) & Reverse Shuffled Cycle Scan (`data.py:7304-7352`):** Algebraically verified (including `_partition_strided_caps_across_ranks` `donor_i` multi-slot donations where `c_max_j - c_min_j >= 2`) and fuzzed across `30` random multi-domain DDP configurations (`world_size in {2, 3, 4, 8}`, `scur > 70,000`) — `100%` genuine acceptance & forged-row rejection.
- **Zero-Preamble `fill_host_buffers` Executor `finally:` (`data.py:9210`), `_try_pull_nonblocking_stack` Fixed-Size Buffer (`data.py:11552`), Canonical Multi-Pool/Multi-Sampler `_commit_draw_receipt` + Reentrant `_lw_tx_undo` (`data.py:284-395, 1415-1443`), Atomic `_h2d_staged -> _inflight_receipts` & 4-Deque `_push_gpu_ready`/`_pop_gpu_ready` (`data.py:9863-9942, 11888-11910`), `scur + sum(lsk) <= drawn + parked` Conservation Invariant (`data.py:7013`), Bounded `legacy_skip_counts` Rank-Ownership Check (`data.py:7025-7028`), Non-WR `has_budget_cap` Migration (`data.py:8106-8108`), Sub-Unit `_g19_scale_budget_exact` `Fraction` Preservation (`train_vos.py:3886-3890`), & Independent `_long_window_quota_pool` Resume Guard (`train_vos.py:15837-15852`):** All verified clean (`55 passed, 5 skipped` across all 5 CPU pytest suites + `phase6_600s_gate.json --dry-run` `exit 0`).

- **Final Verdict:** **`VERDICT: FAIL (0 P0 / 3 P1)`**


---

## Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`) — Blind Fixed-Point Audit Pass 14 (`2026-12-06`)

**Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind — zero reads of `docs/astra_*`, `.cache/tmp/*`, or peer board posts; CPU-ONLY `CUDA_VISIBLE_DEVICES=""`)
**Scope Audited:**
- `src/second_opt/vos/data.py` (`13,738` lines — `from_ready_q` guard in `_pop_ready_item`, `(dom_active_i, row_id, draw_seq)` in `_held_swapped_rows` + `reset()` + unified descending `(draw_seq, tie)` merge in `state_dict_with_refunds` & `_reset_vos_quota_locks_after_fork_child` + `defer_sm`, `not was_stopped` + `delegated_to_shared_pool` `stride_rng_state` fork rewind, shared `pub_flag` outer transactions across `_commit_draw_receipt` / `sample_window` / `same_manifest_slots`, recursive double-`finally` `_drain_all_workers`, zero-post-mutation direct receipt extraction, deferred `other_slots` base refunds & rollback-guarded `release_deferred_rows`, canonical-lock `_rollback_swaps_and_direct` `used_cap` propagation, `used_cap=True & r_uc=True` `_consumer_reserved` scavenging, generalized `min_step` Webster Regime-2 AP decomposition + two-ended shuffled cycle scan, `_try_pull_nonblocking_stack` post-`appendleft` decrement, `_run_aug_on_staged` `finally:` stale refund, `_drain_queues_locked` pre-pop `dropped_receipts.extend` + `finally:` refund, `_pop_gpu_ready` `result_tuple` pre-allocation)
- `src/second_opt/vos/train_vos.py` (`18,366` lines — exact unclamped `Fraction` in `_g19_scale_budget_exact`, unconditional independent `_long_window_quota_pool` `manifest_quota_states` guard)
- `src/second_opt/vos/phase6_hygiene.py` (`875` lines — `ShardFDLRUPool._acquire_with_gen` `fd` cleanup on post-`os.open` failure & `acquire` `_FDLease` pin release)
- `tests/test_phase6_g18_g19_port.py` (`6,890` lines — `test_pass14_astra_and_carbon_pass13_all_remediations`)
- Full 9-file Phase-6 port AST + `symtable` static scope audit (`0` missing globals)

---

### 1. Verification of Carbon Pass-13 Remediations (`P1 #1`, `P1 #2`, `P1 #3` — All 3 CLOSED)

1. **`Carbon Pass-13 P1 #1` — `from_ready_q` Guard in `_pop_ready_item(block=True)` (`src/second_opt/vos/data.py:11784-11849`):**
   - `from_ready_q = False` is set `True` **only** immediately after `self._ready_q.get_nowait()` (`L11787`) and `self._ready_q.get(timeout=0.05)` (`L11822`), gating `L11839` (`if from_ready_q and isinstance(item, int) and self._ready_overflow:`).
   - Verified in `scratch/audit_phase6_pass14.py` Suite 1 (#1): both when all `3` ready slots `[s0, s1, s2]` drain into `_ready_overflow` AND when `[s0, s1]` sit in `_ready_overflow` while `s2` arrives on `_ready_q`, `next_batch()` delivers exact `[1, 2, 3]` and leaves `consumed_loader_state()["cursor"] == 3` (`0` cursor regressions).

2. **`Carbon Pass-13 P1 #2` — `_held_swapped_rows` `draw_seq` Tracking, Unified Descending Merge, `reset()` Clear, & `defer_sm` Alignment (`src/second_opt/vos/data.py:126-135, 266-285, 5673, 6291, 6530-6531, 6935-6956, 9077-9079`):**
   - `_held_swapped_rows` stores `(int(dom_active_i), int(row_id), h_dseq)` (`L6291`), cleared in `SharedManifestDomainCapPool.reset()` (`L6530-6531`), and merged in a single descending `(draw_seq, tie)` pass alongside unowned pending/child refunds in both `state_dict_with_refunds` (`L6935-6956`) and `_reset_vos_quota_locks_after_fork_child` (`L266-285`).
   - Verified in `scratch/audit_phase6_pass14.py` Suite 1 (#2): 2-slot direct swap `[0, 1]` + lookahead `[2, 3]` yields `returned_rows == [[0, 1, 2, 3]]` in both `state_dict_with_refunds` and `os.fork()` child; out-of-order manual deferred holds (`dseq = 4, 3, 2, 1`) restore `[[0, 1, 2, 3]]`; and `pool.reset()` yields `returned_rows == [[]]` with `load_state_dict(pool.state_dict()) == True`.

3. **`Carbon Pass-13 P1 #3` — Pool-Backed `stride_rng_state` Fork Rewind & `not was_stopped` Guard (`src/second_opt/vos/data.py:227-241`):**
   - `_reset_vos_quota_locks_after_fork_child` gates loader & aug RNG restoration on `if (not was_stopped) and isinstance(last_st, dict):` (`L228`) and invokes `pf_ldr.load_state_dict(copy.deepcopy(last_st))` whenever `getattr(pf_ldr, "_shared_quota_pool", None) is None or bool(last_st.get("delegated_to_shared_pool", False))` (`L230-235`).
   - Verified in `scratch/audit_phase6_pass14.py` Suite 1 (#3): pool-backed `AsyncVOSBatchPrefetcher` with strided frames (`long_span_stride_prob=1.0`) and probabilistic long windows (`long_window_prob=0.5`) matches bit-exact `is_long_window` and `stride_rng_state` across `os.fork()`, and a closed non-pool prefetcher leaves live `ldr._cursor == 4` untouched across `os.fork()`.

---

### 2. Verification of All Additional Pass-14 Hardenings (`0 P0 / 0 P1`)

- **CPython `ast.parse` + `symtable`:** `0` syntax errors and `0` undeclared module globals across all 9 Phase-6 files.
- **Shared `pub_flag` Atomic Multi-Object Publication & Reentrant Nesting (`data.py:85-92, 118-125, 370-466, 1488-1519, 2124-2193, 2251-2320, 5703-5771, 9080-9192`):**
  - `_begin_tx_locked(pub_flag)` and `_begin_lw_tx_locked(pub_flag)` record `_tx_pub_flag` / `_lw_tx_pub_flag` **only** at depth `0`, so nested `same_manifest_slots -> sample_window` calls ignore inner `lw_pub_std[0] = True` until outer `sm_pub_flag[0] = True` (`scratch/audit_phase6_pass14.py` Suite 2A verified `os.fork()` after slot 0's inner `sample_window` cleanly rolls back both `sm_pool` and `lw_sampler`), while post-`pub_flag[0] = True` `os.fork()` commits all participating pools/samplers atomically with zero-allocation `while` cleanup loops.
- **`fill_host_buffers` Deferred `other_slots` Refunds, Rollback-Guarded `release_deferred_rows`, Canonical-Lock `_rollback_swaps_and_direct`, & Recursive Double-`finally` `_drain_all_workers` (`data.py:8865-9039, 9196-9273, 9437-9564`):**
  - Verified zero post-mutation allocations in direct receipt extraction, deferred `other_slots` base refunds after `_copy_one` (`scratch/audit_phase6_pass14.py` Suite 2B verified prefetcher `tracked_prefetch=True` mid-`_copy_one` `os.fork()` refunds `pool_tr`, `pool_lw`, and `lw_sampler` cleanly with `0` leaks), atomic `release_deferred_rows` inside rollback-guarded `try:`, and `actual_uc_r` propagation to both `eff_receipt` and `popped_direct_entry[4]`.
- **Generalized `min_step` Webster Regime-2 AP Decomposition, Two-Ended Shuffled Cycle Scan, & Capped-Only `_consumer_reserved` Scavenging (`data.py:5907-5915, 6808-6820, 7261-7540`):**
  - Algebraically proved $U(m) - U(m - 1) \ge 1 + \sum_{j \text{ unsat}} \lfloor \text{num}_{ij} / \text{den}_{ij} \rfloor = \text{min\_step}$ for all $m \in [\text{seg\_a} + 1, \text{seg\_b} - 1]$ across both `ds_ids[j] < ds_i_id` and `ds_ids[j] > ds_i_id` tie-breaks (including $m - 1 = 0$ when $\text{num}_{ij} \ge \text{den}_{ij}$), and fuzzed across `40` random multi-domain DDP configurations (`world_size in {2, 3, 4, 8}`, `n_dom_rows in {1, 2, 3, 5}`, large share ratios with `min_step >= 2`, `scur > 75,000`) — `100%` genuine checkpoint acceptance (`scratch/audit_phase6_pass14.py` Suite 3).
- **Queue/OOM/FD Hygiene & Exact `Fraction` Scaling (`data.py:10233-10256, 10337-10454, 11914-11929, 12252-12280`, `train_vos.py:3867-3890, 15837-15852`, `phase6_hygiene.py:275-303`):**
  - All verified clean (`_try_pull_nonblocking_stack` post-`appendleft` decrement, `_run_aug_on_staged` `finally:` stale refund, `_drain_queues_locked` pre-pop `extend` + `finally:` refund, `_pop_gpu_ready` `result_tuple` pre-allocation, unclamped `_g19_scale_budget_exact(1, 2**-50) == Fraction(1, 2**50)`, unconditional independent `_long_window_quota_pool` resume guard, and zero leaked FDs on `ShardFDLRUPool` post-`os.open` OOM).
- **CPU Pytest & Dry-Run Gate Summary:**
  - `tests/test_phase6_g18_g19_port.py`: `20 passed, 2 skipped` (`0` `G19BudgetInfeasibleWarning`s)
  - `tests/test_vos_scripts.py`: `32 passed`
  - `tests/test_opt_speedups.py -k "cautious_adamw or clip_scale"`: `1 passed, 1 skipped`
  - `tests/test_gen10b_train_vos_fixes.py -k "k1_mem_quality or extra_val_quarantine"`: `1 passed, 2 skipped`
  - `tests/test_vos_data_and_metrics.py -k "gen7 or long_window or without_replacement"`: `2 passed`
  - `scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --dry-run`: `exit 0`
  - `scratch/audit_phase6_pass14.py`: `exit 0` (`ALL PASS-14 ADVERSARIAL CPU SUITES PASSED (0 P0 / 0 P1)!`)

- **Final Verdict:** **`VERDICT: PASS (0 P0 / 0 P1)`**


---

## Independent Blind Fixed-Point Audit Pass 15 (`#1553`) — Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & CPU-only `CUDA_VISIBLE_DEVICES=""`)
- **Timestamp:** `2026-12-06`
- **Scope Audited:** Full Pass-15 delta across `src/second_opt/vos/data.py` (`14,161` lines), `src/second_opt/vos/train_vos.py` (`18,392` lines), `src/second_opt/vos/phase6_hygiene.py` (`877` lines), `tests/test_phase6_g18_g19_port.py` (`7,706` lines), and `results_vos/specs/phase6_600s_gate.json`.
- **Verdict:** **`VERDICT: FAIL (0 P0 / 3 P1)`**

---

### 1. Verified Pass-15 Bugs (`0 P0 / 3 P1`)

#### `[BUG P1 #1]` `SharedManifestDomainCapPool.load_state_dict` Reopened-Cap Invariant Falsely Rejects Genuine Checkpoints Whenever Rowless LW Draws (`try_consume_domain_with_info`, `row_id=-1`) Share the Pool (`src/second_opt/vos/data.py:7207-7213` vs `6533-6565`)

- **Exact Location:** `src/second_opt/vos/data.py:7207-7213` (interacting with `SharedManifestDomainCapPool.try_consume_domain_with_info` at `L6533-6565`, `refund_draw` at `L6333-6357`, `state_dict_with_refunds` at `L6967-7046`, and `train_vos.py:15798-15805`).
- **Mechanism & Root Cause:**
  - Pass 15 added the reopened-cap check at `data.py:7211-7213`:
    ```python
    if self.capped and rem_parsed[i] > 0 and drn_parsed[i] > (self._local_caps[i] - rem_parsed[i]):
        if total_parked_by_dom[i] < rem_parsed[i] or scur_parsed[i] < drn_parsed[i] + rem_parsed[i]:
            return False
    ```
  - This formula assumes every capped draw incremented `_slot_cursor[i]` (or parked a row on refund). However, `LongRecordingWindowSampler.sample_window` consumes shared-pool quota via `SharedManifestDomainCapPool.try_consume_domain_with_info` (`data.py:6533-6565`), which increments `self._drawn[i] += 1` and decrements `self._rem_cap[i] -= 1` **without** advancing `self._slot_cursor[i]` (`row_id = -1`).
  - Both halves of `L7212` falsely reject 100% genuine checkpoint snapshots produced by `state_dict_with_refunds` / `state_dict`:
    1. **Sub-case 1a (`scur_parsed[i] < drn_parsed[i] + rem_parsed[i]` after same-manifest LW):** On a pool with `local_caps=[2]` (`phase6_600s_gate.json` Stage 4 shares `_g19_t16_pool` with `LongRecordingWindowSampler`), 1 committed same-manifest LW batch leaves `drawn=[1], rem_cap=[1], slot_cursor=[1], returned_rows=[[0]]`. Next, speculative prefetch `A` draws `row 0` from `returned_rows` (`used_cap=True`, `slot_cursor` stays `[1]`) and a co-consumer commits `B` (`row 1`, `used_cap=False`, `slot_cursor=[2]`). At checkpoint save (`state_dict_with_refunds(rcpt_A)`) or independent LW replacement of `A`, the genuine state is `local_caps=[2], rem_cap=[1], drawn=[2], slot_cursor=[2], returned_rows=[[0]]`, where `scur_parsed[0] (2) < drn_parsed[0] + rem_parsed[0] (3)` -> `load_state_dict` returns `False`!
    2. **Sub-case 1b (`total_parked_by_dom[i] < rem_parsed[i]` AND `scur_parsed[i] < drn_parsed[i] + rem_parsed[i]` after speculative rowless LW refund):** On an LW pool (`local_caps=[1]`), a speculative `sample_window(..., tracked_prefetch=True)` consumes the cap (`row_id=-1, drawn=[1], rem_cap=[0], slot_cursor=[0]`), an uncapped draw advances `drawn=[2], rem_cap=[0], slot_cursor=[1]`, and `state_dict_with_refunds(rcpt_lw)` produces `local_caps=[1], rem_cap=[1], drawn=[1], slot_cursor=[1], returned_rows=[[]]`, failing **both** inequalities (`0 < 1` and `1 < 2`) -> `load_state_dict` returns `False`!
- **Impact:** Legitimate Stage-3/Stage-4 checkpoints saved under `--save-fork-frac` / `--save-checkpoint` fail `load_state_dict` on `--resume-from-fork`, crashing `train_vos.py:15802` with `RuntimeError: Failed to restore saved manifest_quota_states[...]`.
- **CPU Repro Verified (`scratch/audit_phase6_pass15.py` `test_repro_p1_1_reopened_cap_rowless_lw_checkpoint_rejected`):** Reproduced deterministically on CPU for both Sub-case 1a (`sd={'local_caps': [2], 'rem_cap': [1], 'drawn': [2], 'slot_cursor': [2], 'returned_rows': [[0]]} -> False`) and Sub-case 1b (`sd={'local_caps': [1], 'rem_cap': [1], 'drawn': [1], 'slot_cursor': [1], 'returned_rows': [[]]} -> False`).
- **Minimal Fix:** Track per-domain `_rowless_drawn: list[int]` (`+1` in `try_consume_domain_with_info`, `-1` in `refund_draw` when `row_id < 0`) and `_rowless_reopened_cap: list[int]` (reopened `rem_cap` units created by refunding `row_id < 0, used_cap=True` while uncapped draws exist, consumed `-1` on subsequent capped draws, and mirrored in `_begin_tx_locked`/`_apply_tx_undo_locked`/`reset`/`state_dict_with_refunds`; serialized in `state_dict` when non-zero and defaulting to `0` when absent so forged states without rowless draws remain rejected). Then check `eff_row_drn = drn_parsed[i] - rl_drn[i]` and `need_row_reopen = max(0, rem_parsed[i] - rl_reopen[i])`: `total_parked_by_dom[i] < need_row_reopen or scur_parsed[i] < eff_row_drn + need_row_reopen`.

---

#### `[BUG P1 #2]` `Pass 1b` `_active_direct_fills` Fork-Rollback & `reclaim_draw(hold_tok=...)` Corrupt Pool/LW Quota Across Three `fill_host_buffers` Windows (`src/second_opt/vos/data.py:135-143`, `6423-6433`, `9175-9185`, `9229-9370`, `9760-9795`)

- **Exact Location:** `src/second_opt/vos/data.py:135-143` (`_reset_vos_quota_locks_after_fork_child` Pass 1b), `6423-6433` (`SharedManifestDomainCapPool.reclaim_draw`), `9175-9185` (`_rollback_swaps_and_direct`), `9229-9370` (`_fork_rollback_fill` + `same_manifest_slots`), and `9760-9795` (`deferred_holds_by_slot` release + `deferred_other_picked` commit loop).
- **Mechanism & Root Cause:**
  1. **Sub-case 2a (`same_manifest_slots` mid-tx `os.fork()`, `L9290-9369`):** `_active_fill_rb` is registered at `L9246` **before** `same_manifest_slots` begins. Inside `same_manifest_slots`, slot `0` appends `(0, base_entry, lw_e)` (`committed=True`) to `swapped_records` at `L9339` (and unpicked slots append to `unpicked_demoted` at `L9364`) **before** `sm_pub_flag[0] = True` at `L9369`. If `os.fork()` runs before `L9369` (e.g. during slot `1`'s `sample_window`), Pass 1 (`L86-93`, `L119-126`) sees `sm_pub_flag[0] == False` and rolls `lw_sampler` and `sm_pool` back to before `same_manifest_slots`, **and then Pass 1b (`L135-143`) runs `_fork_rollback_fill()` on the stale `swapped_records`**, refunding `lw_e` a **second time** (injecting a duplicate entry `[3, 3, 1, 2, 0]` into `lw_sampler._domain_entry_queues` on a warm sampler, or truncating a cold lazy queue `{}` to a single 1-clip queue `[1]` that drops all other recordings for the rest of the epoch, and underflowing `_domain_draws`).
  2. **Sub-case 2b (`other_slots` mid-commit `os.fork()`, `L9784-9795`):** At `L9786`, `swapped_records.append((b_o, be_o, lw_o))` runs **before** `_refund_draw_receipt([be_o])` (`L9789`) and `deferred_other_picked.pop()` (`L9793`). If `os.fork()` runs in `[L9786, L9793)`, `(b_o, be_o, lw_o)` sits simultaneously in **both** `deferred_other_picked` (`extra_lws_fk`) and `swapped_records`: Pass 1b refunds `lw_o` **twice** (wiping out a previously committed LW draw `lw_pool._drawn: [1] -> [0]` and duplicating `entry_pos` in `lw_sampler._domain_entry_queues`), AND if `os.fork()` fired before `be_o`'s pool refund committed (`L9786-L9789`), Pass 1b calls `reclaim_draw(be_o)` on an unrefunded draw, **double-charging `base_pool._drawn` (`[1] -> [2]` for 1 drawn clip)**.
  3. **Sub-case 2c (`KeyboardInterrupt` or `os.fork()` between `release_deferred_rows` at `L9766` and `deferred_holds_by_slot.pop` at `L9768`):** Once `p_h.release_deferred_rows` (`L9766`) moves swapped `row 0` from `_held_swapped_rows` into `_returned_rows[0]`, `deferred_holds_by_slot` still maps `0 -> htok_0` until `L9768`. An interrupt or fork at `L9767` passes `hold_tok=htok_0` (`not None`) to `reclaim_draw` (`L6423-6426`), which skips `elif row_id >= 0: dq.popleft()`, leaving `row 0` in `_returned_rows[0]` **and** restoring `idx` (`row 0`) — duplicating `row 0` on retry + next draw!
- **CPU Repro Verified (`scratch/audit_phase6_pass15.py` `test_repro_p1_2_active_direct_fills_fork_corruption`):** All three sub-cases (`2a`, `2b`, `2c`) reproduced deterministically on CPU.
- **Minimal Fix:**
  - **(2a)** Record `(sm_pub_flag, sw_len_before, ud_len_before, sm_hold_slots)` so if `not sm_pub_flag[0]`, `_fork_rollback_fill` discards `swapped_records[sw_len_before:]`, `unpicked_demoted[ud_len_before:]`, and those `deferred_holds_by_slot` entries (since Pass 1 already rolled back `lw_sampler` and `sm_pool`) before calling `_restore_popped_direct_entry()`.
  - **(2b)** Pop `(b_o, be_o, lw_o)` from `deferred_other_picked` into a single handoff cell `(b_o, be_o, lw_o, oth_pub_flag)` before `_refund_draw_receipt([be_o])` (passing `oth_pub_flag` to `be_o[0]._begin_tx_locked(oth_pub_flag)`): on exception before `oth_pub_flag[0]=True`, push back onto `deferred_other_picked`; in `_fork_rollback_fill`, refund `lw_o` **once** and call `reclaim_draw(be_o)` **iff** `oth_pub_flag[0]` is `True`.
  - **(2c)** In `SharedManifestDomainCapPool.reclaim_draw` (`L6423-6433`), check `popped_held = self._held_swapped_rows.pop(int(hold_tok), None) if hold_tok is not None else None`, and when `popped_held is None and row_id >= 0`, fall through to removing `int(row_id)` from `self._returned_rows[dom_active_i]`.

---

#### `[BUG P1 #3]` Multi-Consumer `os.fork()` Recovery (`preserve_own_pools` in Pass 3) Un-Shuffles Prefetched Batches & Double-Parks Already-Refunded `_worker_active_receipt` Rows (`src/second_opt/vos/data.py:182-216`, `301-338` vs `6091`, `6133`, `6985-6995`)

- **Exact Location:** `src/second_opt/vos/data.py:182-216` & `301-338` (interacting with `draw_indices_with_receipt` at `L6091`, `L6133-6152`, `state_dict_with_refunds` at `L6985-6995`, and `fill_host_buffers` `other_slots` at `L9789-9795`).
- **Mechanism & Root Cause:**
  1. **Sub-case 3a (Parent != child batch-order divergence & lost intra-batch shuffle on Stage-4 multi-consumer pools):** In `draw_indices_with_receipt` (`L6133-6152`), when `self.shuffle == True` and `bsz > 1` (the live Stage-4 configuration in `phase6_600s_gate.json` where `mbs=4, shuffle=True` and two prefetchers share `_g19_t16_pool`), `rng_b.permutation` shuffles `out` and `receipt` together, permuting intra-batch `draw_seq`s. Unlike `state_dict_with_refunds` (`L6985-6995`), which explicitly iterates `reversed(mine)` (slot order) so `_consumer_reserved[cid]` preserves the shuffled permutation, Pass 3 (`L316`, `L333`) sorts individual entries by `draw_seq` descending and `appendleft`s them into `_consumer_reserved[cid]`, **undoing the intra-batch shuffle**. In the child, `_do_draw_locked` sets `from_reserved = True` (`L6091`), skipping `rng_b.permutation` (`L6133`), so child `next_batch()` delivers unshuffled domain-ordered batches that diverge from parent `next_batch()`. (Note: Pass 2 `L188` also iterates `pf._slots` in raw index order `0..n_sl-1` rather than chronological batch order.)
  2. **Sub-case 3b (Unconditional `_consumer_reserved[cid].appendleft` double-parks already-refunded `_worker_active_receipt` base rows):** On a prefetcher worker thread inside `other_slots` (`L9789-9795`), `_refund_draw_receipt([be_o])` (`L9789`) pops `be_o`'s `draw_seq` from `p_c._uncommitted_entries` and parks `row_id` into `p_c._returned_rows` **before** `eff_receipt[b_o] = lw_o` updates `pf._worker_active_receipt` at `L9795`. If `os.fork()` runs in `(L9789, L9795)` on a multi-consumer pool (`id(p_c) in preserve_own_pools`), Pass 3 (`L333`) unconditionally `appendleft`s `(dom, row_id, used_cap)` onto `p_c._consumer_reserved[cid]` **without checking whether `draw_seq` is still in `p_c._uncommitted_entries`**, while `_refund_draw_receipt` at `L338` sees `draw_seq` absent from `_uncommitted_entries` and returns `None` without decrementing `_drawn`. Result: `row_id` is parked in **both** `_returned_rows` and `_consumer_reserved[cid]` (`total_parked == 2 > slot_cursor == 1`), `p_c.load_state_dict(p_c.state_dict())` returns `False`, and `row_id` is yielded twice!
- **CPU Repro Verified (`scratch/audit_phase6_pass15.py` `test_repro_p1_3_multiconsumer_fork_unshuffles_and_double_parks`):**
  - Sub-case 3a: Two CPU prefetchers (`bsz=4, shuffle=True`) sharing a 2-domain pool diverged on all 4 batches across `os.fork()` (`parent[0]=[-17778, -18472, -17604, -16216]` vs `child[0]=[-17778, -16216, -18472, -17604]`).
  - Sub-case 3b: Multi-consumer worker `other_slots` fork produced `{'slot_cursor': [1], 'drawn': [0], 'returned_rows': [[0]], 'consumer_reserved': {'0': [[0, 0, 1]]}}` (`load_state_dict == False`).
- **Minimal Fix:**
  - **(3a)** In Pass 2 (`L182-216`), record each receipt batch's chronological batch key (`min_draw_seq` across pool entries in that batch receipt) alongside intra-batch slot index `slot_pos` (`0..len(rc)-1`). In Pass 3 (`L301-338`), sort `preserve_own_pools` `_consumer_reserved[cid]` insertions by `(batch_min_draw_seq, slot_pos)` descending before `appendleft` (matching `state_dict_with_refunds`'s `reversed(mine)`), while keeping individual `draw_seq` descending order for unowned `_returned_rows` and counter/LW refunds.
  - **(3b)** At `L325-338`, gate `p_c._consumer_reserved.setdefault(int(entry_c[6]), deque()).appendleft(...)` on `(p_seq_c >= 0 and p_seq_c in getattr(p_c, "_uncommitted_entries", ()))` so already-refunded or rolled-back receipt entries remain strictly idempotent no-ops on multi-consumer pools too.

---

### 2. Pass-15 Areas Verified Clean (`0` Issues)

- **CPython `ast.parse` + `symtable`:** `0` syntax errors and `0` undeclared globals across all 9 Phase-6 files.
- **Zero-Allocation Container-Swap `_apply_tx_undo_locked` & `_apply_lw_tx_undo_locked` (`data.py:1542-1576, 5759-5831`), `_commit_draw_receipt` Depth Unwind (`data.py:437-512`), & 1-Element `_refund_draw_receipt` Fast Path (`data.py:514-560`):** Verified zero container aliasing across repeated rollbacks and `0` leaked `_tx_depth` on `KeyboardInterrupt` after `_begin_tx_locked`.
- **Rare-Jump Webster AP Decomposition (`data.py:7499-7594`) & Shuffled Large-Cursor Soundness (`data.py:7657-7716`):** Algebraically verified that on flat intervals outside radius `max(1, max_abs_dp) + 1` of rare jumps (`0 < ratio < 1`) with integer heavy unsaturated ratios, `pos(k)` has exact constant step `world_size` even when `|dp| >= min_step`; verified against brute-force `_slot_pos_for_cursor` at `slot_cursor > 250,000` (`exact_cnt_0` accepted, `exact_cnt_0 + 1` rejected).
- **`_aug_lock` Queue Serialization (`data.py:10498-10821, 12118-12327, 12656-12759`), Signal-Masked `_drain_all_workers` (`data.py:9652-9742`), Direct-Receipt GC Weakref Eviction (`data.py:7752-7756, 8850-8859`), `ShardFDLRUPool` Pin Ordering (`phase6_hygiene.py:228-243`), & `train_vos.py` Independent LW Pool Resume Guard (`train_vos.py:15813-15905`):** All verified clean (`0` self-deadlocks, `0` lock-order inversions, `57 passed, 5 skipped` across all 5 CPU pytest suites, `phase6_600s_gate.json --dry-run` `exit 0`).


---

## Independent Blind Fixed-Point Audit Pass 16 (`#1556`) — Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & CPU-only `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`)
- **Timestamp:** `2026-12-06`
- **Scope Audited:** All Pass-16 changes across `src/second_opt/vos/data.py` (`14,638` lines), `src/second_opt/vos/train_vos.py` (`18,408` lines), `src/second_opt/vos/phase6_hygiene.py` (`909` lines), `results_vos/specs/phase6_600s_gate.json`, and `tests/test_phase6_g18_g19_port.py` (`8,619` lines).
- **Verdict:** **`VERDICT: FAIL (0 P0 / 3 P1)`**

---

### 1. Verification of Carbon Pass-15 P1 Remediations

- **Carbon Pass-15 P1 #1 (`1a` & `1b` rowless LW `_rowless_drawn` / `_rowless_reopened_cap`):** Primary paths (`try_consume_domain_with_info`, `refund_draw`, `state_dict_with_refunds`, `load_state_dict`, uncapped-draw refund clamp) verified clean; **however**, `demote_capped_draw` (`data.py:6601-6629`) fails to restore `_rowless_reopened_cap` cleared by `promote_uncapped_draw` (`L6587`) — reported below as **Pass-16 `[BUG P1 #3]`**.
- **Carbon Pass-15 P1 #2 (`2a`, `2b`, `2c` `fill_host_buffers` handoff cells & `reclaim_draw` fallback):** `in_flight_oth` (`2b`) and `reclaim_draw(hold_tok)` fallback (`2c`) verified clean; **however**, `active_sm_tx` (`2a`, `data.py:9535-9543` vs `9726-9733`) lacks `in_flight_oth`'s duplicate-insertion guard across `.extend(...)` / `.clear()` — reported below as **Pass-16 `[BUG P1 #2]`**.
- **Carbon Pass-15 P1 #3 (`3a` & `3b` multi-consumer fork recovery):** `p_seq_c in p_c._uncommitted_entries` gate + `row_id=-2` sentinel (`3b`) and single-pool shuffled batch ordering (`3a`) verified clean; **however**, `_collect_rcpt_batch` (`data.py:168-190`) computes a single scalar `b_min_seq` across **different** `SharedManifestDomainCapPool` instances (`lw_pool` vs `base_pool`), inverting batch FIFO order across `os.fork()` — reported below as **Pass-16 `[BUG P1 #1]`**.

---

### 2. Verified Pass-16 Bugs (`0 P0 / 3 P1`)

#### `[BUG P1 #1]` `_collect_rcpt_batch` Mixes `draw_seq` Across Distinct Quota Pools (`lw_pool` vs `base_pool`), Inverting Multi-Consumer Prefetched Batch Order Across `os.fork()` (`src/second_opt/vos/data.py:168-190`, `323-348`)

- **Exact Location:** `src/second_opt/vos/data.py:168-190` (`_reset_vos_quota_locks_after_fork_child` -> `_collect_rcpt_batch`) and `L323-348` (`Pass 3` `cres_items` sort).
- **Mechanism & Root Cause:**
  - Each `SharedManifestDomainCapPool` maintains its own independent `_draw_seq` starting at `0`. When a prefetcher on a multi-consumer `base_pool` uses an independent `long_window_quota_pool` (`lw_pool`, i.e. `other_slots` when `--long-window-manifest` differs from `--train-manifest`), `base_pool._draw_seq` advances ~4–8× faster than `lw_pool._draw_seq`.
  - In `_collect_rcpt_batch` (`L172-184`):
    ```python
    b_min_seq = -1
    for e in valid_entries:
        if len(e) >= 6 and e[5] is not None and int(e[5]) >= 0:
            s_v = int(e[5])
            if b_min_seq < 0 or s_v < b_min_seq:
                b_min_seq = s_v
    ```
    `b_min_seq` takes the minimum `e[5]` across **all** entries in the batch regardless of which pool `e[0]` owns `e[5]`.
  - Consequently, when Older Batch 1 has pure `base_pool` entries (`draw_seq = 7, 8` -> `b_min_seq = 7`) and Newer Batch 2 has 1 `other_slots` LW entry (`lw_pool`, `draw_seq = 1`) + 1 `base_pool` entry (`draw_seq = 10`, `row 9`), `_collect_rcpt_batch` tags Newer Batch 2's `base_pool` `row 9` with **`b_min_seq = min(1, 10) = 1 < 7`**!
  - In Pass 3 (`L346-348`), `cres_items.sort(key=lambda kv: kv[0], reverse=True)` places `(1, 1, row 9)` **after** `(7, 1, row 7)` and `(7, 0, row 6)`, `appendleft`ing Newer Batch 2's `row 9` to the **head** of `base_pool._consumer_reserved[cid]` ahead of Older Batch 1!
- **Impact:** Normal multi-consumer `AsyncVOSBatchPrefetcher` + independent LW pool (`other_slots`) reorders prefetched batches across `os.fork()` (`parent != child` divergence with zero fault injection).
- **CPU Repro Verified (`scratch/audit_phase6_pass16.py` `test_repro_pass16_p1_1_cross_pool_draw_seq_reorders_multiconsumer_fork`):**
  - Reproduced deterministically on CPU with zero monkeypatching/fault injection:
    - Child `base_pool._consumer_reserved == {'2': [[0, 9, True], [0, 6, True], [0, 7, True]]}` (`row 9` from Batch 2 jumped ahead of `row 6, 7` from Batch 1).
    - Parent `next_batch()` sequence: `b1=[7, 8], b2=[105, 10]` vs Child `next_batch()` sequence: `b1=[10, 7], b2=[105, 9]`.
- **Minimal Fix:** Compute `min_seq_by_pool: dict[int, int] = {}` per `id(e[0])` inside `_collect_rcpt_batch` (`for e in valid_entries: if e[0] is not None and len(e) >= 6 and e[5] is not None and int(e[5]) >= 0: pid = id(e[0]); ...`), and set `eff_bmin = min_seq_by_pool.get(id(entry[0]), -1)` (falling back to `lw_seq` when `entry[0] is None`).

---

#### `[BUG P1 #2]` `active_sm_tx` Handoff Cell Lacks Duplicate-Slot Guard Across `swapped_records.extend` / `sm_local_swapped.clear()`, Double-Refunding LW & Double-Charging `sm_pool` (`src/second_opt/vos/data.py:9535-9543` vs `9726-9733`)

- **Exact Location:** `src/second_opt/vos/data.py:9535-9543` (`_drain_handoff_cells_for_rollback`) and `L9726-9733` (`same_manifest_slots` publish block).
- **Mechanism & Root Cause:**
  - Unlike `in_flight_oth` (`L9558-9566`), which explicitly checks `already_in_sw` before appending to `swapped_records`, `same_manifest_slots` (`L9726-9732`) executes:
    ```python
    sm_pub_flag[0] = True
    if sm_local_swapped:
        swapped_records.extend(sm_local_swapped)
        sm_local_swapped.clear()
    if sm_local_unpicked:
        unpicked_demoted.extend(sm_local_unpicked)
        sm_local_unpicked.clear()
    ```
    while `(sm_pub_flag, sm_local_swapped, sm_local_unpicked, ...)` remains registered in `active_sm_tx`.
  - If a `KeyboardInterrupt` (or concurrent-thread `os.fork()`) occurs at `L9729` (after `swapped_records.extend(sm_local_swapped)`, before `sm_local_swapped.clear()`) or at `L9732` (after `unpicked_demoted.extend(sm_local_unpicked)`, before `sm_local_unpicked.clear()`), `_drain_handoff_cells_for_rollback` (`L9536-9543`) sees `sm_flag[0] == True` and `sm_sw` / `sm_ud` non-empty, executing `.extend(...)` **a second time**!
  - `_rollback_swaps_and_direct` then processes duplicate `(b, base_entry, lw_e)` records: it refunds `lw_e` **twice** (duplicating `entry_pos` in `lw_sampler._domain_entry_queues` and wiping any prior committed standalone LW draw) and calls `sm_pool.reclaim_draw(base_entry)` **twice** (**double-charging `sm_pool._drawn` `[1] -> [2]` for 1 drawn clip**).
- **CPU Repro Verified (`scratch/audit_phase6_pass16.py` `test_repro_pass16_p1_2_active_sm_tx_duplicate_extend_and_demote_rl_reop` Sub-case 2a):**
  - Line-interrupting at `sm_local_swapped.clear()` left `sm_pool._drawn == [2]` (for 1 clip) and `lws_sm._domain_entry_queues["d0"] == [0, 0, 1, 2, 3]` (`5` entries with duplicate `0` for a 4-clip WR queue).
- **Minimal Fix:** Since every record in `swapped_records` and `unpicked_demoted` is keyed by unique batch slot index `b` (`0 <= b < bsz`), deduplicate by slot index in `_drain_handoff_cells_for_rollback` (`L9536-9543`):
  ```python
  existing_sw = {r[0] for r in swapped_records}
  swapped_records.extend(r for r in sm_sw if r[0] not in existing_sw)
  sm_sw.clear()
  existing_ud = {r[0] for r in unpicked_demoted}
  unpicked_demoted.extend(r for r in sm_ud if r[0] not in existing_ud)
  sm_ud.clear()
  ```
  (and pop/clear `active_sm_tx` once `L9732` completes).

---

#### `[BUG P1 #3]` `SharedManifestDomainCapPool.demote_capped_draw` Loses `_rowless_reopened_cap` Cleared by `promote_uncapped_draw`, Making Rolled-Back Pool `state_dict()` Unreloadable (`src/second_opt/vos/data.py:6570-6629`, `9445-9451`, `9822-9824`, `10191-10193`)

- **Exact Location:** `src/second_opt/vos/data.py:6570-6629` (`promote_uncapped_draw` & `demote_capped_draw`), `L9445-9451` (`_rollback_swaps_and_direct`), `L9822-9824`, and `L10191-10193`.
- **Mechanism & Root Cause:**
  - When a pool has `_rowless_reopened_cap[i] > 0` (e.g. `local_caps=[1], rem_cap=[1], drawn=[1], slot_cursor=[1], returned_rows=[[]], rowless_reopened_cap=[1]`, the exact genuine state from Pass-15 P1 #1b / `test_pass16` #9), calling `promote_uncapped_draw(i, ...)` (`L6585-6587`) decrements `_rem_cap[i]` (`1 -> 0`) and calls `self._clamp_rowless_reopened_cap_locked(dom_active_i)`, setting **`_rowless_reopened_cap[i] = 0`**.
  - If `fill_host_buffers` subsequently rolls back (or any caller invokes `demote_capped_draw`, documented at `L6608` as `"""Exact rollback inverse of promote_uncapped_draw"""`), `demote_capped_draw` (`L6616-6624`) restores `_rem_cap[i]` (`0 -> 1`) **without restoring `_rowless_reopened_cap[i]`** (leaving it `0`).
  - Now `pool.state_dict()` emits `{'local_caps': [1], 'rem_cap': [1], 'drawn': [1], 'slot_cursor': [1], 'returned_rows': [[]]}` (with no `rowless_reopened_cap`), which fails `load_state_dict` at `L7429-7431` (`total_parked (0) < need_parked (1)` -> `False`)!
- **CPU Repro Verified (`scratch/audit_phase6_pass16.py` `test_repro_pass16_p1_2_active_sm_tx_duplicate_extend_and_demote_rl_reop` Sub-case 2b):**
  - Verified deterministically on CPU: `load_state_dict(pool.state_dict())` is `True` before `promote_uncapped_draw`, and becomes **`False`** immediately after `promote_uncapped_draw` + `demote_capped_draw`.
- **Minimal Fix:** Record `prev_rl_reop = pool_k._rowless_reopened_cap[int(ent_k[1])]` alongside `promoted_records` and pass `prev_rowless_reopened: int | None = None` to `demote_capped_draw` (with automatic restoration when `prev_rowless_reopened is None`: if `self.capped and self._drawn[dom_active_i] > (self._local_caps[dom_active_i] - self._rem_cap[dom_active_i])`, compute `parked_i = len(self._returned_rows[dom_active_i]) + sum(1 for cq in self._consumer_reserved.values() for (d_c, r_c, _) in cq if d_c == dom_active_i and r_c >= 0)` and set `self._rowless_reopened_cap[dom_active_i] = min(self._rem_cap[dom_active_i], max(self._rowless_reopened_cap[dom_active_i], self._rem_cap[dom_active_i] - parked_i))` followed by `self._clamp_rowless_reopened_cap_locked(dom_active_i)`).

---

### 3. Pass-16 Areas Verified Clean (`0` Issues)

- **CPython `ast.parse` + `symtable`:** `0` syntax errors and `0` missing globals across all `147` active `.py` files.
- **Identity-Based `_remove_inflight_rec_locked` (`data.py:619-626`) & Zero-Statements-After-Put Slot Recycling (`data.py:11067-11141, 11612-11631, 12664-12680, 12802-13026, 13278-13530, 13883-14056`):** Verified all `32` `_inflight_receipts` removal sites use `is` identity (`0` value-equality `.remove()` calls remain), `_drain_queues_locked` pops/clears before `_free_q.put` / `_gpu_stage_free.append` with full rollback, `pending_unconsumed_receipts_locked` restores `_ready_q` head on `_ready_overflow.append` OOM, and `_pop_ready_item` restores stale slot + receipt on refund/put OOM.
- **`FixedVOSValidationLoader` (`data.py:14453-14474, 14635-14638`):** Verified `_cached_rgb` is published last after `c_ignore_map` construction (`0` half-populated caches on OOM) and uncached CPU streaming copies `sample_weights`, `dataset_ids`, and `is_pad` (`0` cross-batch tensor aliasing).
- **`ShardFDLRUPool._acquire_core` (`phase6_hygiene.py:245-336`):** Verified `p0 = e.pins` rollback around `return res_hit` and immediate `os.close(ev_fd)` upon `_lru` deletion before `_stats["evictions"] += 1`.
- **`train_vos.py` Rank-Blob Parser & Restore Guards (`train_vos.py:15386-15402, 15818-15915`):** Verified `{}` and non-dict `memmap_loader_states` / `manifest_quota_states` are preserved and fail closed with `RuntimeError`.
- **Legacy Count Replay Unwind, Weakref Consumer Registration, `_lw_samplers_lock`, Standalone LW `load_state_dict`, Non-Pool WR `carry_rem` Verification, `next_indices` OOM Refund, & Strict `aug_rng_state` Validation (`data.py:100-101, 1775-1781, 2581, 3144-3158, 5802-5847, 6770-6965, 7897, 8957-9007, 9123-9145, 10927-10943, 11389`):** All verified clean (`58 passed, 5 skipped` across all 5 CPU pytest suites; `phase6_600s_gate.json --dry-run` `exit 0`; `scratch/audit_phase6_pass16.py` `exit 0`).


---

## Independent Blind Fixed-Point Audit Pass 17 (`#1560`) — Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & CPU-only `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`)
- **Timestamp:** `2026-12-06`
- **Scope Audited:** All Pass-17 changes across `src/second_opt/vos/data.py` (`15,405` lines), `src/second_opt/vos/phase6_hygiene.py` (`964` lines), `src/second_opt/vos/train_vos.py` (`18,437` lines), `src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py` (`1,366` lines), `scripts/run_vos_study.py` (`5,067` lines), `results_vos/specs/phase6_600s_gate.json`, and `tests/test_phase6_g18_g19_port.py` (`9,749` lines).
- **Verdict:** **`VERDICT: FAIL (0 P0 / 2 P1)`**

---

### 1. Verification of All 3 Carbon Pass-16 P1 Remediations

- **Carbon Pass-16 P1 #1 (`_collect_rcpt_batch` per-pool `min_seq_by_pool` across `os.fork()`, `data.py:294-320` & `6575-6587`):** **CLOSED & VERIFIED.** `_collect_rcpt_batch` computes `min_seq_by_pool[id(p_e)]` independently per `SharedManifestDomainCapPool` instance and `draw_indices_with_receipt` stamps `(b_min_u, s_pos_u)` into `_uncommitted_entries`, preventing cross-pool `draw_seq` mixing or pre-publication fork un-shuffling.
- **Carbon Pass-16 P1 #2 (`active_sm_tx` duplicate-slot guard + `.clear()`, `data.py:10125-10144` & `10327-10335`):** **CLOSED & VERIFIED.** `_drain_handoff_cells_for_rollback` deduplicates `sm_sw` and `sm_ud` by slot index `r[0]` against `swapped_records` / `unpicked_demoted` and clears `active_sm_tx` upon publish.
- **Carbon Pass-16 P1 #3 (`demote_capped_draw` restoring `_rowless_reopened_cap`, `data.py:6927-6971` & `10032-10040`):** **CLOSED & VERIFIED.** `demote_capped_draw` accepts `prev_rowless_reopened` (saved in `promoted_records` at `L10432, 10794`) and automatically recomputes `max(0, rem_cap - parked_d)` when `None`, preserving `load_state_dict(pool.state_dict()) == True`.

---

### 2. Verified Pass-17 Bugs (`0 P0 / 2 P1`)

#### `[BUG P1 #1]` `SharedManifestDomainCapPool` `live_consumer_ids` Partial Pre-Registration Collision, Row Theft/Orphaning, Bricked Next Checkpoint, & `sorted()` Order Inversion (`src/second_opt/vos/data.py:5974-5991`, `7504-7508`, `8432-8463`)

- **Exact Location:** `src/second_opt/vos/data.py:8434-8463` (`SharedManifestDomainCapPool.load_state_dict`), `L5974-5991` (`register_consumer`), and `L7504-7508` (`state_dict_with_refunds`).
- **Mechanism & Root Cause:**
  1. **Unmapped `pending_rebind_cids` collides with `used_targets` (`0 < n_bind < len(saved_live_cids)`):**
     - Suppose a checkpoint was saved with two live loaders `A` (`cid=0`, reserved `row 0`) and `B` (`cid=1`, reserved `row 1`), emitting `live_consumer_ids = [0, 1]` and `consumer_reserved = {"0": [[0, 0, 1]], "1": [[0, 1, 1]]}`.
     - On restore into `pool2`, suppose a temporary/probe loader was closed & GC'd (`cid=0`), loader `A2` (`cid=1`, `cur_live_cids = [1]`) is constructed **before** `pool2.load_state_dict(sd1)`, and loader `B2` is constructed **after** `pool2.load_state_dict(sd1)`:
       - `n_bind = min(2, 1) = 1`, `cid_map = {0: 1}`, `used_targets = {1}`.
       - `alias_map` maps `0 -> 1` and shifts `1 -> 3` (`1 in used_targets`), producing `remapped_cres = {1: deque([(0, 0, True)]), 3: deque([(0, 1, True)])}`.
       - **However**, `L8462` pushes the **unmapped** suffix `pending_rebind_cids = deque(saved_live_cids[n_bind:]) = deque([1])`!
       - When `B2` registers (`L5974-5975`), `B2` pops `cid = 1`, **colliding directly with live `A2._pool_consumer_id == 1`**!
       - **Three simultaneous failures occur:**
         - `A2` and `B2` share `_pool_consumer_id == 1`: `B2` steals `A2`'s reserved `row 0` from `_consumer_reserved[1]`, while `B`'s own reserved `row 1` in `_consumer_reserved[3]` is permanently orphaned under unreachable CID `3`!
         - `pool2.state_dict()` subsequently serializes `"live_consumer_ids": [1, 1]` (`L7504`), which **permanently fails `load_state_dict` (`L8432`: `len(set(saved_live_cids)) != len(saved_live_cids) -> False`)**, bricking checkpoint reload (`RuntimeError` in `train_vos.py`)!
  2. **`sorted(...)` in `state_dict_with_refunds` (`L7504`) and `load_state_dict` (`L8434`) inverts construction order:**
     - Whenever `A2` (constructed 1st) has a higher numeric CID than a rebound `B2` (constructed 2nd) — e.g. 3 dead temp loaders (`0, 1, 2`) before `A2` (`cid=3`), `load_state_dict` (`saved_live_cids=[1, 2]`) maps `1 -> 3` and leaves `pending_rebind_cids=deque([2])` for `B2` (`cid=2`) — `sorted(...)` at `L7504` emits `live_consumer_ids = [2, 3]`, putting `B2` ahead of `A2` and **swapping `A` and `B`'s reserved rows and committed counts on the next checkpoint restore**!
- **CPU Repro Verified (`scratch/audit_phase6_pass17.py` `test_bug1_live_consumer_ids_partial_prereg_collision_and_order_inversion`):**
  - Reproduced both `1A` (`ldr_a2._pool_consumer_id == ldr_b2._pool_consumer_id == 1`, `b2_got == [0]` row theft + orphaned `_consumer_reserved[3]`, `sd2["live_consumer_ids"] == [1, 1]` rejected with `False` by `load_state_dict`) and `1B` (`got_a3 == [1], got_b3 == [0]` swapped consumer ownership).
- **Minimal Fix:**
  1. Preserve `self._registered_loaders.values()` dict insertion (registration) order instead of `sorted(...)` at `L7504` and `L8434`:
     `live_cids = [int(_v[0]) for _v in self._registered_loaders.values() if isinstance(_v, tuple) and _v[1]() is not None]`.
  2. In `load_state_dict` (`L8443-8463`), include `saved_live_cids[n_bind:]` in `alias_map` — allocating fresh strictly increasing `next_free_cid` values (`> max(cur_live_cids, self._next_consumer_id - 1, ...)`) for every `scid in saved_live_cids[n_bind:]` whenever `n_bind > 0` (or `scid in used_targets`) — and set `pending_rebind_cids = deque(alias_map[c] for c in saved_live_cids[n_bind:])`.

---

#### `[BUG P1 #2]` `AsyncVOSBatchPrefetcher` Out-of-Order Non-Pool Consumer `_reclaimed_indices` Permanently Drops Clips Across `stack_k > 1` (`set_batch_size`), `consumed_loader_state()`, & Consumer Exceptions (`src/second_opt/vos/data.py:11825-11837`, `11975-11995`, `14756-14761`, `15002-15008`)

- **Exact Location:** `src/second_opt/vos/data.py:14756-14761` (`next_batch` `stack_k > 1`), `L11825-11837` (`_drain_queues_locked`), `L11975-11995` (`consumed_loader_state`), and `L15002-15008` (`next_batch` `except BaseException:`).
- **Mechanism & Root Cause:**
  1. **`stack_k > 1` (`set_batch_size(k * base_bsz)`) collapses per-slot `order_seq` into `max(slot.order_seq)` (`L14757-14760`):**
     - In `next_batch()` when `stack_k > 1`, `_pop_ready_item(block=True)` is called `stack_k` separate times without holding a cross-iteration lock, and `inflight_rec` records only a single scalar `max(slot.order_seq)` in `inflight_rec[2]` alongside flat `inflight_rec[3]`.
     - If Thread 1 pops sub-slot `ord=1` (`[0]`) and sub-slot `ord=4` (`[3]`) (`inflight_rec_1 = [[], False, 4, [0, 3]]`), while Thread 2 pops sub-slots `ord=2, 3` (`[1, 2]`) and commits (`_last_consumed_order_seq = 3`, `_last_consumed_loader_state = {"cursor": 3}`), and `flush_gpu_queue()` (e.g. `set_target_size`) runs while Thread 1 is in augmentation:
       - `_drain_queues_locked` (`L11830`) checks `int(rec[2]) < self._last_consumed_order_seq` (`4 < 3 -> False`), reclaiming **zero** clips from `inflight_rec_1` while rewinding `loader` to `cursor = 3` (which only rewinds `ord=4 -> [3]`).
       - Thread 1 retries after the flush and receives `[3, 4]`: **clip `0` (`ord=1`) is permanently skipped and lost**!
  2. **`consumed_loader_state()` (`L11975-11995`) and `next_batch()` `except BaseException:` (`L15002-15008`) drop earlier in-flight clips even for `stack_k == 1`:**
     - When Thread 2 (`ord=2`, `[1]`) commits `_last_consumed_order_seq = 2` (`cursor = 2`) while Thread 1 (`ord=1`, `[0]`) is still in-flight:
       - `pf.consumed_loader_state()` copies `_last_consumed_loader_state` (`cursor = 2`) **without** prepending unconsumed in-flight sub-slots (`sub_ord < _last_consumed_order_seq`) into `out["reclaimed_indices"]`, so restoring that checkpoint skips clip `0`; and
       - If Thread 1 raises an exception during augmentation/allocation (`L15002`), `except BaseException:` removes `inflight_rec` without pushing sub-slots with `sub_ord < _last_consumed_order_seq` into `loader._reclaimed_indices` and `_last_consumed_loader_state["reclaimed_indices"]`, permanently losing clip `0` across subsequent `next_batch()` and `flush_gpu_queue()` calls!
- **CPU Repro Verified (`scratch/audit_phase6_pass17.py` `test_bug2_out_of_order_reclaimed_indices_clip_loss`):**
  - Reproduced deterministically on CPU:
    - `2A` (`stack_k = 2`, zero exceptions): delivered stream jumped `[1, 2], [3, 4], [5, 6]` (`0 not in delivered_all`).
    - `2B` (`stack_k = 1`): `consumed_loader_state()` emitted `cursor == 2` with `"reclaimed_indices"` missing, and after Thread 1 failed with `MemoryError`, `flush_gpu_queue()` + `next_batch()` delivered `2` (clip `0` permanently lost).
- **Minimal Fix:**
  1. Store per-sub-slot `list[tuple[int, list[int]]]` `(int(slot.order_seq), list(slot.drawn_indices))` in `inflight_rec[3]` (for both `stack_k == 1` and `stack_k > 1`, keeping `inflight_rec[2] = max(sub_ord)` for commit monotonicity, AND if any sub-slots of a committing `stack_k > 1` batch have `my_max_ord > prev_consumed_ord` while an unconsumed gap exists or vice versa, filter per sub-slot `sub_ord < self._last_consumed_order_seq` in `_drain_queues_locked` at `L11825-11837`).
  2. In `consumed_loader_state()` (`L11975-11995`, when `self.loader._shared_quota_pool is None`), collect all unconsumed `(sub_ord, sub_idxs)` across `self._inflight_receipts` (`not rec[1]`) with `0 < sub_ord < self._last_consumed_order_seq` sorted by `sub_ord`, and prepend them to `out["reclaimed_indices"]`.
  3. In `next_batch()` `except BaseException:` (`L14706-14711`, `14819-14824`, `15003-15008`), under `self._aug_lock`, if `(not already_reclaimed)` and `self.loader._shared_quota_pool is None`, push any `(sub_ord, sub_idxs)` from `inflight_rec[3]` with `0 < sub_ord < self._last_consumed_order_seq` onto the head of `self.loader._reclaimed_indices` and `self._last_consumed_loader_state["reclaimed_indices"]` so failed out-of-order consumers never lose clips.

---

### 3. Pass-17 Areas Verified Clean (`0` Issues)

- **CPython `ast.parse` + `symtable`:** `0` syntax errors and `0` missing globals across all `148` active `.py` files.
- **`_AtomicSlotQueue` (`data.py:114-149`), Dequeue Recovery (`data.py:11777-11810, 11877-11906, 13244-13427`), & `_orphaned_refund_receipts` (`data.py:328-331, 11660-11666, 11852-11865, 11908-11910`):** Verified atomic queue rollback on `BaseException`, slot + receipt preservation across line interrupts, and orphaned-receipt retention across retry, checkpoint capture, and `os.fork()`.
- **4-Round SplitMix64 Cycle-Walking Feistel Permutation & Inverse Validator (`data.py:6210-6315, 8274-8376`):** Verified exact bijection, scalar-vs-vector bit-for-bit equality, and exact forward/inverse round trip across domain sizes `{1, 2, 3, 4, 5, 7, 16, 4096, 4097, 32768, 65537}`.
- **`fill_host_buffers` `holds_published` Gate (`data.py:10178-10190, 10805-10852`), `other_slots` Append OOM Refund (`data.py:10389-10409`), & Pass 1b `fork_tid` Direct-Fill Preservation (`data.py:218-285`):** Verified clean on CPU.
- **`ShardFDLRUPool` (`phase6_hygiene.py:192-349, 437-493`), `train_vos.py` Save Lock Order & Missing-Key Restore Guard (`train_vos.py:15224-15253, 15927-15941`), & Coupled/Decoupled ZClip Fork Validation (`g18_decoupled_zclip_sm103.py:1087-1137`, `train_vos.py:2498-2549`):** Verified strict lock hierarchy (`_worker_op_lock` -> `_aug_lock` -> `_draw_lock` -> `pool._lock`), zero FD leaks, atomic ZClip validation, `59 passed, 5 skipped` across all 5 CPU pytest suites, `phase6_600s_gate.json --dry-run` `exit 0`, and `scratch/audit_phase6_pass17.py` `exit 0`.


---

## Independent Blind Fixed-Point Audit Pass 18 (`#1562`) — Phase-6 Cleanroom Port (`G18-A + G18-C + G19-B + G20-A`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & CPU-only `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`)
- **Timestamp:** `2026-12-06`
- **Scope Audited:** All Pass-18 changes across `src/second_opt/vos/data.py` (`15,891` lines), `src/second_opt/vos/train_vos.py` (`18,448` lines), `src/second_opt/vos/phase6_hygiene.py` (`985` lines), `src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py` (`1,370` lines), `results_vos/specs/phase6_600s_gate.json`, and `tests/test_phase6_g18_g19_port.py` (`10,655` lines).
- **Verdict:** **`VERDICT: FAIL (0 P0 / 3 P1)`**

---

### 1. Verification of Both Carbon Pass-17 P1 Remediations

- **Carbon Pass-17 P1 #1 (`SharedManifestDomainCapPool` `live_consumer_ids` partial pre-registration collision/orphaning, bricked re-save, & `sorted()` order inversion, `data.py:6090-6091, 6156-6157, 7640-7648, 8680-8745`):** **CLOSED & VERIFIED.** Both `state_dict_with_refunds` and `load_state_dict` preserve `_registered_loaders.values()` dict insertion order (plus any still-pending `_restored_live_consumer_ids`), `saved_live_cids[n_bind:]` is mapped through `alias_map` so `pending_rebind_cids` never collides with `used_targets`, and `_begin_tx_locked` / `_apply_tx_undo_locked` snapshots and restores both `_restored_live_consumer_ids` and `_next_consumer_id`.
- **Carbon Pass-17 P1 #2 (`AsyncVOSBatchPrefetcher` out-of-order non-pool `_reclaimed_indices` across `stack_k > 1`, `consumed_loader_state()`, checked-out pre-registration slots, & consumer exceptions, `data.py:12158-12190, 12327-12422, 15080-15310, 15487-15494`):** **CLOSED & VERIFIED.** `inflight_rec[3]` stores per-sub-slot `(s_ord, list(slot.drawn_indices))` pairs, and `_drain_queues_locked`, `_collect_early_inflight_nonpool_locked` (in `consumed_loader_state()`), and `_reclaim_failed_inflight_nonpool_locked` (in all 3 `next_batch()` `except BaseException:` blocks) filter per sub-slot `0 < sub_ord < self._last_consumed_order_seq` including checked-out pre-registration host slots. *(Minor hardening note: at `data.py:15252` and `14175`, gate `consumed_state_cpu = slot.loader_state_after` / `last_state = slot.loader_state_after` on `s_ord_j >= max_ord_seen` so an interrupted peer returning an older slot to `_ready_overflow` cannot overwrite a stacked batch's max-order cursor state.)*

---

### 2. Verified Pass-18 Bugs (`0 P0 / 3 P1`)

#### `[BUG P1 #1]` `SharedManifestDomainCapPool.load_state_dict` Omits `perm_algo=target_perm_algo` at `scur_parsed[i] <= 65536`, Falsely Rejecting Pre-Pass-17 Shuffled Checkpoints With Any Parked/Prefetched Rows (`src/second_opt/vos/data.py:8427-8436`)

- **Exact Location:** `src/second_opt/vos/data.py:8427-8436` (`SharedManifestDomainCapPool.load_state_dict`).
- **Mechanism & Root Cause:**
  - Pass 18 added `"perm_algo"` backward compatibility (`L7778-7786`: pre-Pass-17 shuffled checkpoints without `"perm_algo"` resolve `target_perm_algo = "pcg64_legacy"`) and passed `perm_algo=target_perm_algo` in the large-cursor branches (`scur_parsed[i] > 65536`) at `L8454` and `L8632`.
  - **However**, in the normal `scur_parsed[i] <= 65536` shuffled validation branch (`L8427-8436`):
    ```python
    elif scur_parsed[i] <= 65536:
        issued_counts = {}
        for c_pos in range(scur_parsed[i]):
            pos = self._slot_pos_for_cursor(i, c_pos)
            cyc, off = divmod(pos, n_dom_rows)
            rid_issued = int(self._get_cycle_perm_locked(i, cyc)[off])
    ```
    `_get_cycle_perm_locked(i, cyc)` is called **without `perm_algo=target_perm_algo`**!
  - Because `self._perm_algo` is still `"feistel_v1"` on a fresh pool until `L8746`, `_get_cycle_perm_locked(i, cyc)` generates the `"feistel_v1"` cycle permutation instead of `"pcg64_legacy"`.
  - `test_pass18` #7 (`tests/test_phase6_g18_g19_port.py:10277`) missed this because it passed `"returned_rows": [[]]` (`total_parked_by_dom == [0]`). In real `train_vos.py` checkpoints saved via `state_dict_with_refunds(_pending_rcpts)` with `AsyncVOSBatchPrefetcher` lookahead, `returned_rows` / `consumer_reserved` is non-empty (`total_parked_by_dom[i] > 0`), so `load_state_dict` checks the parked `"pcg64_legacy"` row(s) against `"feistel_v1"`'s prefix, fails `cnt_need > issued_counts.get(pr, 0)`, and returns **`False`** (crashing `--resume-from-fork` in `train_vos.py:15837` with `RuntimeError`).
- **CPU Repro Verified (`scratch/audit_phase6_pass18.py` `test_pass18_bug1_legacy_pcg64_checkpoint_with_parked_rows_rejected`):**
  - On a 40-clip shuffled domain (`seed=42`, `slot_cursor=[4]`, `drawn=[3]`) with 1 genuine `pcg64_legacy`-issued row (`row 9`) parked in `returned_rows`, `feistel_pool.load_state_dict(leg_sd_with_parked)` deterministically returns **`False`**.
- **Minimal Fix:** Pass `perm_algo=target_perm_algo` at `src/second_opt/vos/data.py:8432`:
  `rid_issued = int(self._get_cycle_perm_locked(i, cyc, perm_algo=target_perm_algo)[off])`.

---

#### `[BUG P1 #2]` `DistributedVOSLoader.fill_host_buffers` Marks Whole Parent `_TrackedIndexArray` `_direct_released = True`, Crashing Disjoint Sub-Batch Slices `fill_host_buffers(idx[k:], ...)` With `RuntimeError` (`src/second_opt/vos/data.py:10157-10160`, `11126-11127`, `11143-11144`)

- **Exact Location:** `src/second_opt/vos/data.py:10157-10160` (carrier `.base` walk) and `L11126-11127, 11143-11144` (`_direct_released = True` commit).
- **Mechanism & Root Cause:**
  - `fill_host_buffers` (`L10196-10233`) explicitly supports slice-aware direct receipts on `idx = loader.next_indices()` (`_TrackedIndexArray`): calling `fill_host_buffers(idx[:2], ...)` on a 4-clip carrier consumes only `rcpt_full[0:2]` (`all_will_be_none == False`) while retaining `carrier` (`idx`) and `rcpt_full[2:4]` in `_pending_direct_receipts[tok_i]` for `fill_host_buffers(idx[2:], ...)`.
  - In Pass 18, `L11126-11127` (`same_manifest_slots`) and `L11143-11144` (`other_slots`) unconditionally set:
    `popped_direct_entry[3]._direct_released = True`
    on the parent `carrier` (`idx`) as soon as **any** LW swap commits in the first slice `idx[:2]`.
  - When the caller subsequently assembles the disjoint, never-used second slice `fill_host_buffers(idx[2:], ...)`, the `.base` traversal at `L10155-10168` steps from `idx[2:]` to `idx[2:].base` (`== idx`), hits `if getattr(cur_c, "_direct_released", False): raise RuntimeError(...)` at `L10157`, crashes with `RuntimeError`, and permanently strands `rcpt_full[2:4]`'s quota!
- **CPU Repro Verified (`scratch/audit_phase6_pass18.py` `test_pass18_bug2_sliced_direct_carrier_direct_released_poisons_disjoint_slice`):**
  - Reproduced deterministically on CPU for **both** `same_manifest_slots` (`2a`) and `other_slots` (`2b`): `fill_host_buffers(idx[:2], ..., long_window_prob=1.0)` succeeds, and `fill_host_buffers(idx[2:], ...)` immediately raises `RuntimeError: Cannot retry fill_host_buffers() on a direct index array whose LW row release was already published`.
- **Minimal Fix:** Track released carrier slot indices on `carrier` as a set `_direct_released_pos: set[int]` (recording `[p_i for p_i, _ in saved_pos]` when `saved_pos is not None`, and setting `_direct_released_all = True` only when `saved_pos is None`). Reject retry with `RuntimeError` iff `getattr(carrier, "_direct_released_all", False)` is `True`, or `positions` overlaps `getattr(carrier, "_direct_released_pos", ())`, or `ent is None` while `getattr(carrier, "_direct_released_pos", None)` is non-empty.

---

#### `[BUG P1 #3]` `SharedManifestDomainCapPool` Legacy Count Unwind (`legacy_skip_ranges` & `legacy_skip_counts`) Falsely Rejects Genuine `state_dict()` / `state_dict_with_refunds()` Checkpoints Across Parked/Prefetched Peer Draws & `release_deferred_rows` (`src/second_opt/vos/data.py:6910-6927`, `7690-7729`, `7922`, `7981`, `8020-8034`, `8427-8655`)

- **Exact Location:** `src/second_opt/vos/data.py:8020-8034` & `L8427-8655` (`load_state_dict` parked-row rank ownership vs `lsr_parsed`), `L7689-7698` (`state_dict_with_refunds` `preserve_ownership` `cres` vs `lsk_sd`), and `L6910-6927` (`release_deferred_rows` vs `_legacy_skip_counts`).
- **Mechanism & Root Cause:**
  1. **(3a) `legacy_skip_ranges` ignored in `load_state_dict` parked-row rank-ownership checks (`L8020-8034, 8427-8655`):**
     - When a peer advances `> 100,000` cursors after `apply_legacy_consumed_counts` and the legacy loader unwinds (`L7266-7269`), `_slot_cursor[i]` rewinds to `b_cur_i` (e.g. `0`) while `_legacy_skip_ranges[i]` records `[(a_cur_i, peer_end_cur)]`.
     - If the peer has **any** parked or prefetched row (`total_parked_by_dom[i] > 0`, e.g. `state_dict_with_refunds(rc_peer)`), `load_state_dict` validates parked rows only against `[0, scur_parsed[i])` (`range(0)`!) at `L8020`, `L8033`, `L8427`, `L8444`, `L8479`, and `L8641`, completely ignoring `lsr_parsed[i]` and returning **`False`** across all `shuffle=True` configs and all `world_size > 1` configs!
  2. **(3b) Multi-consumer `state_dict_with_refunds` (`preserve_ownership == True`) fails to cancel `lsk_sd` for post-unwind peer receipts (`L7689-7698` vs `L7922, 7981`):**
     - With 2 live loaders (`ldr_leg` + `ldr_peer`, so `preserve_ownership == True`), when `ldr_peer` prefetches 1 row after `apply_legacy_consumed_counts` and `ldr_leg` unwinds (`slot_cursor -> [0]`, `legacy_skip_counts -> [{row_p: 1}]`, `drawn -> [1]`), `state_dict_with_refunds(rc_peer)` decrements `drn` to `[0]` and parks `row_p` into `cres[peer_cid]` (`L7698`) **without** cancelling `lsk_sd[0][row_p]` (cancellation at `L7723` only runs on `unowned_ret_items`!). The resulting checkpoint has `drn=[0], scur=[0], lsk=[{row_p: 1}], cres={peer: [[0, row_p, 1]]}`, which fails both `sum(lsk) <= drn` (`L7922`) and `total_parked <= total_issued_cur` (`L7981`), returning **`False`**.
  3. **(3c) `release_deferred_rows` (`same_manifest_slots` LW swap) fails to cancel `_legacy_skip_counts` (`L6910-6927` vs `L7981`):**
     - Unlike `refund_draw(..., defer_return_row=False)` (`L6893-6902`), `release_deferred_rows` (`L6920-6922`) appends swapped base rows directly to `_returned_rows[dom_i]` without cancelling `self._legacy_skip_counts[dom_i][rid]`, leaving `slot_cursor=[0], returned_rows=[[row_p]], legacy_skip_counts=[{row_p: 1}]`, which fails `total_parked (1) <= total_issued_cur (0)` at `L7981` (`load_state_dict(pool.state_dict()) == False`).
- **CPU Repro Verified (`scratch/audit_phase6_pass18.py` `test_pass18_bug3_legacy_unwind_falsely_rejects_genuine_checkpoints`):**
  - Reproduced all 3 sub-cases (`3a` shuffled + `3a` DDP `world_size=2`, `3b` 2-loader `state_dict_with_refunds`, and `3c` `same_manifest_slots` `fill_host_buffers` + `state_dict`): `load_state_dict` returned **`False`** on all 4 genuine checkpoints.
- **Minimal Fix:**
  1. For **(3a)**: Include every `(lo_r, hi_r)` interval in `lsr_parsed[i]` alongside `(0, scur_parsed[i])` when counting rank-issued occurrences of `need_counts` in `load_state_dict` (`L8020-8655`: iterate `chain(range(scur_parsed[i]), *(range(lo_r, hi_r) for lo_r, hi_r in lsr_parsed[i]))` when `total_issued_cur_i <= 65536`, and sum exact interval counts across `(0, scur_parsed[i])` + `lsr_parsed[i]` when `total_issued_cur_i > 65536`).
  2. For **(3b)** & **(3c)**: In `release_deferred_rows` (`L6920-6922`), cancel `self._legacy_skip_counts[dom_i][rid]` when `> 0` instead of appending to `_returned_rows[dom_i]` (mirroring `refund_draw` at `L6893-6902`); and in `state_dict_with_refunds` (`L7690-7698`), when `lsk_sd[di].get(row_id, 0) > 0`, decrement `lsk_sd[di][row_id]` instead of parking a post-unwind skip-counted row into `cres` above `slot_cursor` (or record `<100k` peer unwinds via `_add_legacy_skip_range_locked(i, a_cur_i, self._slot_cursor[i])` so exact issued cursor history is preserved in `lsr_parsed`).

---

### 3. Pass-18 Areas Verified Clean (`0` Issues)

- **CPython `ast.parse` + `symtable`:** `0` syntax errors and `0` missing globals across all `203` `.py` files.
- **Coupled & Decoupled ZClip Fork Restore (`train_vos.py:2498-2560`, `g18_decoupled_zclip_sm103.py:1087-1141`):** Verified negative finite `_mu` acceptance (`||g|| < 1.0`), `0 <= _step_buf <= _step` across guarded non-finite steps, and post-cast dtype finiteness/non-negativity validation before mutating live buffers.
- **`_AtomicSlotQueue` (`data.py:80-165`) & `ShardFDLRUPool` (`phase6_hygiene.py:243-267, 442-514`):** Verified explicit `self.mutex.acquire()`/`release()` all-or-nothing rollback on every line event, atomic `_lru -> _retired` transfer in `discard()`/`close_all()`, and zero-leak `_close_fds` cleanup.
- **Stale/In-Flight Slot & Receipt Custody (`data.py:354-360, 12080-12190, 12265-12271, 13830-13870, 15075-15310`), Fork Pass-1 `owner_tid != fork_tid` (`data.py:182-194, 220-232`), `in_flight_oth_pick` (`data.py:10404-10422, 10690-10711`), `prev_depths_rel` (`data.py:11121-11142`), `_do_draw_locked` Return Inside `try:` (`data.py:6671-6678`), Exact Zero-Unscanned Feistel Validator (`data.py:8462-8620`), Pre-Drain `validate_only=True` Loader & MT19937 Aug-RNG Validation (`data.py:9718-9846, 11887-11916, 12518-12524`), & LW `state_dict_with_refunds` Idempotency (`data.py:1894-1907`):** All verified clean (`60 passed, 5 skipped` across all 5 CPU pytest suites; `phase6_600s_gate.json --dry-run` `exit 0`; `scratch/audit_phase6_pass18.py` `exit 0`).


---

## Independent Blind Fixed-Point Audit — Pass 19 (`#1566`, `2026-12-06`)

- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind & CPU-only `CUDA_VISIBLE_DEVICES=""`)
- **Scope:** Re-verification of all 3 Carbon Pass-18 P1 findings + hardening note (`#1564`), full blind adversarial audit of all Pass-19 changes across `src/second_opt/vos/data.py`, `src/second_opt/vos/train_vos.py`, `src/second_opt/vos/phase6_hygiene.py`, `src/second_opt/vos/sm103_speedups/g18_decoupled_zclip_sm103.py`, `results_vos/specs/phase6_600s_gate.json`, and `tests/test_phase6_g18_g19_port.py` (`test_pass19_astra_and_carbon_pass18_all_remediations`), plus CPU test suites, `--dry-run` gate, and targeted CPU repros (`scratch/audit_phase6_pass19.py`).
- **Verdict:** **`VERDICT: FAIL (0 P0 / 2 P1)`**

---

### 1. Re-Verification of Carbon Pass-18 Findings (`#1564`)

1. **Carbon Pass-18 `P1 #1` (`load_state_dict` small-cursor shuffled `perm_algo=target_perm_algo` + untagged v2 handling, `data.py:8249-8270, 8462-8471, 9011-9022`):** **CLOSED & VERIFIED.**
   - `load_state_dict` now passes `perm_algo=target_perm_algo` at `data.py:9018` in the `total_issued_cur_i <= 65536` shuffled branch, fails closed on ambiguous untagged version-2 shuffled checkpoints with issued/parked/skip history unless explicit `legacy_perm_algo` is provided (`data.py:8262-8266, 8462-8471`), and accepts `pcg64_legacy` version-1/v2 checkpoints with parked rows cleanly.
2. **Carbon Pass-18 `P1 #2` (`fill_host_buffers` per-position `_direct_released_pos` / `_direct_released_all` + detached-key clearing, `data.py:10967, 11189-11311, 11950-11977`):** **CLOSED & VERIFIED.**
   - Slice-partial LW fills now record `carrier._direct_released_pos` per slot (`data.py:11956-11962`) without setting `_direct_released_all = True` until all carrier positions are consumed (`data.py:11963-11965`), allowing disjoint slices `idx[1:]` to succeed while rejecting retries on already-published slices or detached `np.array(idx)` copies (`_published_direct_keys`, cleared on fresh identical draw at `data.py:10967`).
3. **Carbon Pass-18 `P1 #3` (`3a` `lsr_parsed` `issued_intervals` parked-row provenance, `3b` `state_dict_with_refunds` `lsk_sd` cancellation, `3c` `release_deferred_rows` `_legacy_skip_counts` cancellation, `data.py:7192-7216, 8148-8155, 8501-9283`):** **CLOSED FOR THE TESTED PATHS (`3a`, `3b` live snapshot, `3c` non-`_legacy_reserved`), WITH RESIDUAL GAPS ON DRAIN-BEFORE-UNWIND & MULTI-CONSUMER `os.fork()` REPORTED AS PASS-19 `P1 #2` BELOW.**
4. **Carbon Pass-18 Hardening Note (`stack_k > 1` `max_ord_seen` cursor gating, `data.py:15858-15861, 16582-16585, 17376-17379`):** **CLOSED & VERIFIED.**

---

### 2. New Pass-19 Blind Findings (`0 P0 / 2 P1`)

#### `[BUG P1 #1]` `SharedManifestDomainCapPool` `_legacy_reserved` / `_legacy_reserved_dseqs` Breaks Checkpoint Loadability, Permanently Poisons `_legacy_skip_counts`, Duplicates Rows on LW `reclaim_draw`, and Loses/Re-Draws Rows on `>100k` Migration & Interrupted `next_indices()`
- **Location:** `src/second_opt/vos/data.py:6767-6821`, `7107-7282`, `7703-7832`, `8125-8137`, `8509`, `10770-10806`, `10954-10978`, `11598-11684`.
- **Root Cause & Four Verified Failure Modes (all reproduced end-to-end on CPU in `scratch/audit_phase6_pass19.py`):**
  1. **`1a` — Prefetching `>= 2` clips (or `batch_size >= 2`) after legacy `reclaimed_indices` migration produces UNLOADABLE checkpoints AND permanently poisons `_legacy_skip_counts` on flush/refund (`data.py:6803-6813, 7167-7183, 8125-8137, 8509`):**
     - When `DistributedVOSLoader.load_state_dict` migrates a non-pool checkpoint with `reclaimed_indices=[0]` (e.g. `{"epoch": 0, "cursor": 2, "reclaimed_indices": [0], "delegated_to_shared_pool": False}`), `apply_legacy_consumed_rows` sets `_drawn=[1], _slot_cursor=[0], _legacy_skip_counts=[{1: 1}], _legacy_reserved={0: deque([(0, 0)])}`.
     - On Draw 1 (`dseq=1`), `_do_draw_locked` pops `(0, 0)` from `_legacy_reserved[0]`, increments `_legacy_skip_counts[0][0] = 1`, and records `_legacy_reserved_dseqs[1] = (0, 0, 0)`.
     - Immediately on Draw 2 (`dseq=2` — either slot 1 of `batch_size >= 2` or the 2nd prefetch slot of `AsyncVOSBatchPrefetcher`, which defaults to `n_slots=12`), `_next_row_for_domain_locked` advances `_slot_cursor[0]` from `0 -> 3`, **consuming `_legacy_skip_counts[0][0]` (`_legacy_skip_counts` becomes `[{}]`)** and returning `row 2`.
     - **Checkpoint failure:** Calling `pool.state_dict_with_refunds(pending)` (before any `next_batch()` is even consumed!) sees `dseq=1 in _legacy_reserved_dseqs` with `lsk_sd[0].get(0, 0) == 0`, pushes `(0, 0)` into `lres_sd[0]`, and excludes `dseq=1` from `returned_rows` / `consumer_reserved` (`handled_lres_dseqs`). The resulting snapshot has `drawn=[1], slot_cursor=[3], returned_rows=[[2]]` (`total_parked_by_dom=[1]`), which **fails `pool.load_state_dict(...)` (`False`)** at `data.py:8509`:
       `total_issued_cur_i (3) + sum(lsk) (0) > row_drn_i (1) + total_parked_by_dom (1) = 2`.
     - **Flush/refund stream corruption:** Calling `pf.flush_gpu_queue()` (e.g. ProgRes stage transition `set_target_size`) calls `refund_draw` on `dseq=1`; because `sk_ref.get(0, 0) == 0`, lines `7179-7182` push `(0, 0)` back into `_legacy_reserved[0]` while `_slot_cursor[0]` is already `3`. Not only does `pool.state_dict()` fail `load_state_dict`, re-drawing and committing `[0, 2]` increments `_legacy_skip_counts[0][0] = 1` a **second** time (`data.py:6804`), leaving `legacy_skip_counts=[{"0": 1}]` permanently stuck in the pool (so **every** future `pool.state_dict()` fails `load_state_dict` for the rest of the epoch, and cycle 1 silently **skips `row 0`**!).
  2. **`1b` — Same-manifest Long-Window `sample_window() -> None` (or `_copy_one` rollback) DUPLICATES `_legacy_reserved` rows (`data.py:7258-7277, 11598-11684`):**
     - For uncommitted prefetcher draws (`tracked_prefetch=True`), `defer_sm` is `False` (`data.py:11598`). When `fill_host_buffers` attempts a `same_manifest_slots` LW swap on a `_legacy_reserved` row `0`, `_refund_draw_receipt` (`data.py:11617`) cancels `sk_ref[0]` and pushes `(0, 0)` back into `_legacy_reserved[cid]` (`_returned_rows` stays empty).
     - When `lw_sampler.sample_window` returns `None` (e.g. a domain without eligible `>= min_frames` recordings on a multi-domain manifest) or `_copy_one` raises, `sm_pool.reclaim_draw` (`data.py:7268-7276`) only attempts to pop from `_returned_rows[dom_active_i]`. It leaves `(0, 0)` in `_legacy_reserved[cid]`, fails to re-increment `_legacy_skip_counts`, and fails to restore `_legacy_reserved_dseqs`, causing the next draw to **deliver `row 0` a second time (`[0]` -> `[0]`)**.
  3. **`1c` — `apply_legacy_consumed_counts` (`> 100k` clips) with `reclaimed_indices` re-draws an already-consumed clip AND permanently loses reclaimed clips on deferred LW swap release (`data.py:7158-7165, 7204-7211, 7766-7775, 7806-7818, 10770-10806`):**
     - At `data.py:10770-10806`, `dom_counts` (`consumed_local - len(recl_mig)`) subtracts `recl_mig` before calling `apply_legacy_consumed_counts`, which advances `_slot_cursor` by only `consumed_local - len(recl_mig)` instead of the `consumed_local` rows actually issued before migration. For `consumed_local = 100,002` and `reclaimed_indices = [0]`, `_slot_cursor` stops at `100,001`, so Draw 1 delivers `0` (setting `sk[0] = 1` even though `_slot_cursor` already passed `0`!) and Draw 2 **re-delivers `row 100001` (already consumed before migration!)**. Furthermore, if `0` is LW-swapped via `defer_return_row=True`, `refund_draw` (`data.py:7116, 7165`) discards `lr_ref_info` and `release_deferred_rows` (`data.py:7205-7210`) deletes `sk_rel[0]` without parking `0` into `_legacy_reserved` or `_returned_rows`, **permanently losing `row 0`**.
  4. **`1d` — Interrupted direct `next_indices()` (`tracked_prefetch=False`) drops `_legacy_reserved` consumer ownership (`data.py:6807-6814, 10954-10978`):**
     - `_do_draw_locked` only populates `_legacy_reserved_dseqs` when `not committed_now` (`data.py:6807`). If `DistributedVOSLoader.next_indices()` (`tracked_prefetch=False`) raises `MemoryError` / `KeyboardInterrupt` before `return tracked_idx`, `_refund_draw_receipt(rcpt, committed=True)` (`data.py:10977`) sees `lr_ref_info is None`, cancels `sk_ref[0]`, and fails to restore `_legacy_reserved[cid]`, allowing a co-consumer to steal `row 0` (or losing `row 0` altogether if `_slot_cursor > 0`).
- **Minimal Fix:**
  1. Tag `_legacy_reserved` entries with `(li_d, l_row, needs_skip_on_draw: bool)` (`True` for `apply_legacy_consumed_rows` where `_slot_cursor` has not advanced over the legacy prefix; `False` for `apply_legacy_consumed_counts`), and in `DistributedVOSLoader.load_state_dict` / `apply_legacy_consumed_counts` advance `_slot_cursor` by the full **issued** per-domain counts (before subtracting `recl_mig`) while incrementing `_drawn` / decrementing `_rem_cap` by the **consumed** counts (`issued - recl_mig`).
  2. Carry `lr_ref_info = (leg_cid, li_d, l_row, needs_skip_on_draw)` on both `_legacy_reserved_dseqs[draw_seq]` and the receipt tuple (as well as `_held_swapped_rows[hold_tok]`) so both `tracked_prefetch=True` and `tracked_prefetch=False` (`next_indices()`), `defer_return_row=True` (`release_deferred_rows`), and `reclaim_draw` preserve exact provenance:
     - When `needs_skip_on_draw` is `True`: if `sk[l_row] > 0` on refund / `release_deferred_rows` / `state_dict_with_refunds`, cancel `sk[l_row]` and restore `(li_d, l_row, True)` to `_legacy_reserved[leg_cid]`; **if `sk[l_row] == 0` (`_slot_cursor` already passed `l_row` and consumed `sk[l_row]`)**, treat `l_row` as an ordinary cursor-issued row and park it into `_consumer_reserved[leg_cid]` (when preserving ownership) or `_returned_rows[li_d]` — **never** back into `_legacy_reserved`!
     - When `needs_skip_on_draw` is `False` (`counts` path, `_slot_cursor` already past `l_row`): `_do_draw_locked` does **not** increment `sk[l_row]`, and refund / `release_deferred_rows` / `state_dict_with_refunds` parks `l_row` into `_consumer_reserved[leg_cid]` / `_returned_rows[li_d]` (which is already inside `[0, _slot_cursor)`!).
     - In `reclaim_draw`, if `lr_ref_info` was restored into `_legacy_reserved[leg_cid]`, pop `(li_d, l_row, ...)` back out of `_legacy_reserved[leg_cid]`, re-increment `sk[l_row]` (when `needs_skip_on_draw`), and re-register `_legacy_reserved_dseqs[draw_seq]`.

---

#### `[BUG P1 #2]` `SharedManifestDomainCapPool._unwind_legacy_loader_locked` (`peer_adv_i <= 100_000`) & `_reset_vos_quota_locks_after_fork_child` Pass 3 (`row_id=-2`) Leave Uncancelled `_legacy_skip_counts` Alongside Parked Rows, Producing Unloadable Checkpoints (`load_state_dict -> False`)
- **Location:** `src/second_opt/vos/data.py:601-655`, `7157-7185`, `7585-7597`, `8433`, `8504`.
- **Root Cause & Two Verified Failure Modes (both reproduced end-to-end on CPU in `scratch/audit_phase6_pass19.py`):**
  1. **`2a` — Peer refund/drain BEFORE `_unwind_legacy_loader_locked` when `peer_adv_i <= 100_000` (exact `train_vos.py` drain-then-restore sequence, `data.py:7585-7597`):**
     - Although the Pass-19 comment at `data.py:7579-7581` states *"ALWAYS record peer advance `[a_cur_i, self._slot_cursor[i])` as an exact O(1) skip range so parked/prefetched peer rows & `release_deferred_rows` retain exact provenance across ALL advances"*, lines `7587-7595` kept `if peer_adv_i <= 100_000:` which writes `sk_u[r_p] += 1` into `_legacy_skip_counts[i]`, leaves `_legacy_skip_ranges[i]` empty, and resets `_slot_cursor[i] = b_cur_i` (`0`).
     - Whenever a co-consumer prefetcher prefetched `1..100,000` clips (`[a_cur_i, _slot_cursor)`) and drained/refunded them **before** `_unwind_legacy_loader_locked` ran — which is the **exact order** in `train_vos.py:15933-16025` (`_drain_queues_locked` + `_refund_draw_receipt` before `_restore_loader_state_locked`) and when `pf_peer.flush_gpu_queue()` precedes `ldr_leg.load_state_dict(...)` — `r_p` is already sitting in `_returned_rows[i]` (`_legacy_skip_counts` was `{}` at refund time). Unwinding the legacy `counts` loader then drops `_drawn[i]` to `0` and `_slot_cursor[i]` to `0` while adding `sk_u[r_p] = 1` alongside `_returned_rows[i] = [r_p]`.
     - `pool.state_dict()` now has `drawn=[0], slot_cursor=[0], returned_rows=[[r_p]], legacy_skip_counts=[{str(r_p): 1}]`, which **fails `pool.load_state_dict(...)` (`False`)** at both `data.py:8433` (`sum(d_p.values()) = 1 > drawn[0] = 0`) and `data.py:8504` (`total_parked = 1 > total_issued_cur = 0`).
  2. **`2b` — Multi-consumer `os.fork()` Pass 3 (`row_id=-2` sentinel) bypasses `_legacy_skip_counts` cancellation (`data.py:601-655, 7157-7185`):**
     - On any multi-consumer pool (`preserve_own_pools` True, e.g. `train` + `t16` sharing `SharedManifestDomainCapPool`), `_reset_vos_quota_locks_after_fork_child` Step 3a (`data.py:626-627`) unconditionally parks every uncommitted draw `(dom_c, row_c, uc_c)` into `p_c._consumer_reserved[cid_c]`, and Step 3b (`data.py:644`) replaces `row_id` with `-2` so `refund_draw` (`data.py:7157`: `if row_id >= 0:`) skips row handling completely.
     - Consequently, in a real `os.fork()` child when a peer holds an uncommitted post-unwind draw (or `_legacy_reserved` draw), `p_c._legacy_skip_counts` is **never** cancelled (`sum(legacy_skip_counts) = 1 > drawn = 0`) while `p_c._consumer_reserved` holds `row_c` (`total_parked = 1 > total_issued_cur = 0`), causing `p_c.load_state_dict(p_c.state_dict())` in the child to **return `False`**.
- **Minimal Fix:**
  1. In `_unwind_legacy_loader_locked` (`data.py:7585-7597`), remove the `peer_adv_i <= 100_000` `_legacy_skip_counts` branch and unconditionally call `self._add_legacy_skip_range_locked(i, a_cur_i, self._slot_cursor[i])` whenever `self._slot_cursor[i] > a_cur_i` (matching the comment at `data.py:7579-7581`). That makes `total_issued_cur_i` and `issued_intervals` exact in `O(1)` regardless of whether peer draws were committed, uncommitted, held in LW swap, or already refunded before unwind.
  2. In `_reset_vos_quota_locks_after_fork_child` Pass 3 (`data.py:601-655`), mirror `state_dict_with_refunds` (`data.py:8125-8156`): before appending `(dom_c, row_c, uc_c)` to `p_c._consumer_reserved[cid_c]`, check `p_c._legacy_reserved_dseqs` and `p_c._legacy_skip_counts[dom_c]` — cancelling `sk[row_c] > 0` (and restoring `_legacy_reserved` when `sk > 0` on a `needs_skip` legacy reservation) instead of double-parking into `_consumer_reserved` while leaving `sk[row_c] > 0` behind.

---

### 3. Pass-19 Components Audited & Verified Clean

- **Coupled & Decoupled ZClip Integer Counter Validation (`train_vos.py:2520-2581`, `g18_decoupled_zclip_sm103.py:1087-1160`):** Verified strict rejection of float/bool/complex tensors and out-of-range integer values (`2**32` into `int32`) before `.to(dtype=cur.dtype)`, plus `_step` / `_step_buf` consistency checks.
- **Trainer Pre-Drain `validate_only=True` Restore (`train_vos.py:15840-15965`, `data.py:2040-2098, 8238-9360, 10381-10825, 13962-14014`):** Verified all quota pools, `LongRecordingWindowSampler`, `aug_rng_state`, and `stride_rng_state` validate before `_drain_queues_locked(..., bump_config_gen=True)`.
- **`ShardFDLRUPool` Reentrant Before-Fork & Zero-Copy PID-Change Cleanup (`phase6_hygiene.py:68-600`):** Verified `RLock`, `_transferring_entry` tracking across `os.open()` audit hooks, post-open `_fork_gen` re-check, and zero-allocation `_close_fds` / `_drain_stale_pid_locked`.
- **`_AtomicSlotQueue.put` Post-Wait Snapshot (`data.py:90-134`), Parallel `fill_host_buffers` Caller-Fork Recovery (`data.py:206-219, 11983-12143`), `_do_draw_locked` Handoff Seqs & Zero-`finally` Return (`data.py:267-273, 6904-6948`), Checked-Out Non-Pool Slot Atomic Drain/Fork (`data.py:387-431, 13276-13320, 13756-13832, 16714-16719`), `_refund_via_stale_custody` (`data.py:12891-12907`), & Out-of-Order `aug_rng_seq` Monotonicity (`data.py:12756, 13150-13184, 14821-15133, 17570-17606`):** All verified clean (`203/203` CPython AST + `symtable` pass; `61 passed, 5 skipped` across all 5 CPU pytest suites; `phase6_600s_gate.json --dry-run` `exit 0`; `scratch/audit_phase6_pass19.py` `exit 0`).
---

## Independent Blind Fixed-Point Audit — Pass 20 (`2026-12-06`)

**Verdict:** `VERDICT: FAIL (0 P0 / 3 P1)`

### 1. Re-Verification of Carbon Pass-19 Findings

All Carbon Pass-19 findings (`#1567`) were re-verified on CPU (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`) across `tests/test_phase6_g18_g19_port.py::test_pass20_astra_and_carbon_pass19_all_remediations` and `scratch/audit_phase6_pass20.py`:

| Pass-19 Item | Status | Verification Summary |
|---|---|---|
| `P1 #1` (`1a/1b/1c/1d`): Unified legacy `reclaimed_indices` migration into `_consumer_reserved`, `reclaim_draw` `_consumer_reserved` fallback, `next_indices()` `restore_consumer_reserved=True`, `>100k` full-issued cursor advance | **PARTIALLY CLOSED** (`1a` 2-consumer, `1b`, `1c` direct, `1d` closed; **2 residual `P1` gaps remain** — see Pass-20 `P1 #1` and `P1 #2` below) | `test_pass20` §4–5 and `scratch/audit_phase6_pass20.py` confirm 2-consumer `state_dict_with_refunds` (`1a`), same-manifest LW `sample_window() -> None` (`1b`), direct `>100k` draw + `release_deferred_rows` (`1c`), and interrupted `next_indices()` (`1d`); however, `kind == "counts"` unwind drops popped `reclaimed_rows` accounting (`Pass-20 P1 #1`), and `_next_row_for_domain_locked` / `refund_draw` swallows unconsumed migrated rows from `_returned_rows` & drops multi-consumer ownership on live flushes (`Pass-20 P1 #2`). |
| `P1 #2` (`2a/2b`): Exact interval-set `_unwind_legacy_loader_locked` (`_merge_intervals`, `_diff_intervals`, `has_live_spec_i` range retention, `dq_u` cancellation, `_reconcile_reopened_caps_after_unwind_locked`, Pass-3 `eff_uc_cr`) | **CLOSED** (for pure `consumed` counts without popped `reclaimed_rows`) | Verified across out-of-order 2-loader unwinds (`2`, `100000`, `100001`), drain-before-unwind (`2a`), speculative peer `state_dict_with_refunds`, and real multi-consumer `os.fork()` child state (`2b`). |

---

### 2. New Verified Pass-20 Findings (`0 P0 / 3 P1`)

All three `P1` findings below were deterministically reproduced end-to-end on CPU in `/home/catid/.gemini/antigravity-cli/brain/816a4fe6-a591-431c-864c-29b31b08952b/scratch/audit_phase6_pass20.py` (`ALL_PASS20_PROBES_VERIFIED_OK`, `exit 0`).

---

#### `[BUG P1 #1]` `SharedManifestDomainCapPool._unwind_legacy_loader_locked` (`kind == "counts"`) Fails to Reconcile Popped `reclaimed_rows`, Producing Unloadable Checkpoints and Duplicate Clip Delivery

- **Location:** `src/second_opt/vos/data.py:7707-7783` (interacting with `apply_legacy_consumed_counts` at `src/second_opt/vos/data.py:7995-8055` and `AsyncVOSBatchPrefetcher._restore_loader_state_locked` at `src/second_opt/vos/data.py:14502, 14517`).
- **Trigger & Exact Control Flow:**
  1. In `apply_legacy_consumed_counts` (`> 100k` legacy migration with `reclaimed_indices`, e.g. `{"epoch": 0, "cursor": 100002, "reclaimed_indices": [0], "delegated_to_shared_pool": False}`), Pass-20 advances `applied_ivs[i]` by `consumed + len(reclaimed_rows)` (`cursor_deltas = [100002]`, `applied_ivs = [[(0, 100002)]]`), increments `_drawn` / decrements `_rem_cap` by `consumed` (`dom_deltas = [100001]`), and reserves `(dom_r, r_int, False)` in `_consumer_reserved[res_cid]` (`leg_res_items = [(0, 0, 0)]`).
  2. As soon as `r_int` (`0`) is popped from `_consumer_reserved[res_cid]` (by background prefetching, a committed draw, or an LW swap), `_consumer_reserved[res_cid]` no longer contains `(dom_r, r_int, ...)`.
  3. When `_unwind_legacy_loader_locked` (`data.py:7707-7783`) subsequently unwinds that `kind == "counts"` migration (for example via `pf.restore_loader_state(...)`, `ldr.load_state_dict(...)`, or `pool.apply_legacy_consumed_rows(...)`):
     - Lines `7708-7716` only search `self._consumer_reserved.get(int(lr_cid))` (`None`), doing nothing when `r_int` was already popped;
     - Lines `7737-7783` unconditionally subtract the **entire** `applied_ivs[i]` (`[(0, 100002)]`) from `cur_ivs_i`, rewinding the `+1` cursor slot that `apply_legacy_consumed_counts` allocated for `r_int` without removing `r_int` from `_returned_rows` or recording a skip credit for `r_int`!
- **Verified Concrete Failure Modes (`scratch/audit_phase6_pass20.py` `1a / 1b / 1c`):**
  1. **`1a` — `AsyncVOSBatchPrefetcher.restore_loader_state()` drain-then-unwind (`data.py:14502, 14517`):**
     - `pf.restore_loader_state({"epoch": 0, "cursor": 100002, "reclaimed_indices": [0], "delegated_to_shared_pool": False})` starts prefetching `[0, 100002]`.
     - Calling `pf.restore_loader_state({"epoch": 0, "cursor": 0, "delegated_to_shared_pool": False})` first executes `_drain_queues_locked` (`L14502`), refunding `[0, 100002]` into `_returned_rows[0]`, and then calls `loader.load_state_dict` (`L14517` -> `_unwind_legacy_loader_locked`).
     - `100002` is cancelled from `dq_u` by `peer_ivs_i = [(100002, 100003)]` (`L7777-7778`), **but `0` remains stranded in `_returned_rows[0]`** while `_slot_cursor` rewinds to `0` (`returned_rows=[[0, 1, 0]]` with `slot_cursor=[2], drawn=[0]`).
     - **Impact:** `pool.load_state_dict(pool.state_dict_with_refunds(pending))` **returns `False`** (`total_parked > total_issued_cur + tot_lsk` at `data.py:8665`), and `pf.next_batch()` **delivers `row 0` twice (`(0, 1, 0)` / `(0, 0, 1)`)**.
  2. **`1b` — Committed draw (`ldr.next_indices()`) of migrated `reclaimed_indices` followed by unwind:**
     - `ldr` consumes `[0]` (`_drawn = [100002]`) and then unwinds (`ldr.load_state_dict({"epoch": 0, "cursor": 0, "delegated_to_shared_pool": False})`).
     - Pool ends at `drawn=[1], slot_cursor=[0], legacy_skip_counts=[{}]`, so the next `ldr.next_indices()` **re-delivers already-consumed `row 0` (`draws = (0, 0)`)**.
  3. **`1c` — Speculative in-flight draw (`tracked_prefetch=True`) across unwind (`state_dict_with_refunds` / `os.fork()` / `_refund_draw_receipt`):**
     - `la` prefetches `[0]` (`rc_1c`) and unwinds. `pool.state_dict_with_refunds(rc_1c)` produces `drawn=[0], slot_cursor=[0], consumer_reserved={'0': [[0, 0, 1]]}` with `legacy_skip_counts=[{}]`, which **fails `pool.load_state_dict()` (`False`: `1 > 0` at `data.py:8665`)**.
- **Minimal Fix:**
  - Track how many `leg_res_items` per domain were **not** still present in `_consumer_reserved[int(lr_cid)]` at `data.py:7708-7716` (`unpopped_removed` vs `popped_leg_recl: list[list[int]]`). After processing `peer_ivs_i` (`data.py:7771-7783`), for each popped `lr_rid` in `popped_leg_recl[i]`:
    - If `lr_rid` is currently sitting unconsumed in `dq_u` (`self._returned_rows[i]`) in excess of rows backed by `new_cur_i + kept_ivs_i` (or when `refund_draw` preserves reservation custody — see `P1 #2` below), remove `lr_rid` from `dq_u`;
    - Otherwise (when `lr_rid` was committed or is still in-flight in `_uncommitted_entries` / `_held_swapped_rows`), record a cursor-skip credit for `lr_rid` (`sk_u[lr_rid] += 1` / `_reclaimed_cursor_skips[i][lr_rid] += 1`) so conservation `total_issued_cur + tot_skips == row_drn + total_parked` holds and `_slot_cursor = 0` never re-delivers `lr_rid`.

---

#### `[BUG P1 #2]` `_next_row_for_domain_locked` Swallows Unconsumed Migrated `reclaimed_indices` Rows Parked in `_returned_rows`, and Multi-Consumer `refund_draw` Drops Per-Consumer Ownership on Live Flush/Drain

- **Location:** `src/second_opt/vos/data.py:6746-6756`, `7258-7266`, `7281-7286`, `7922-7925`, `8274`.
- **Trigger & Exact Control Flow:**
  1. Pass-20 merges two opposite semantics into `_legacy_skip_counts`:
     - **Already-consumed skip credits** (`rows` in `apply_legacy_consumed_rows` at `L7904`), which must never be delivered again from either `_returned_rows` or `_slot_cursor`;
     - **Future-cursor deduplication credits for UNCONSUMED migrated `reclaimed_rows`** (`reclaimed_rows` in `apply_legacy_consumed_rows` at `L7923`), which **must** be delivered once from their parked reservation and skipped only when `_slot_cursor` later reaches their permutation slot.
  2. As long as a migrated `reclaimed_rows` entry stays in `_consumer_reserved`, `_do_draw_locked` (`L6940`) pops it directly without consulting `_legacy_skip_counts`. However, once prefetched, **every** live refund path with `restore_consumer_reserved=False` (`flush_gpu_queue`, `set_target_size`, `set_batch_size`, `_reclaim_if_stale_uncapped`, `_reclaim_attached_prefetchers_locked`, `train_vos.py` warmup/resync drain at `L7266`, `release_deferred_rows` at `L7286`), as well as single-consumer `state_dict_with_refunds` (`preserve_ownership == False` when `cres` is empty at `L8274`) and single-consumer `os.fork()` (`L612-617`), parks the refunded row into **`_returned_rows[dom_i]`** while `_legacy_skip_counts[dom_i][r_int]` is still `>= 1`!
  3. On the next draw, `_next_row_for_domain_locked` (`data.py:6746-6756`) pops `r_int` from `_returned_rows[dom_i]`, sees `_legacy_skip_counts[dom_i][r_int] > 0`, **deletes/decrements `_legacy_skip_counts` and `continue`s — discarding the unconsumed `r_int` instead of returning it**.
  4. Independently, in `refund_draw` (`data.py:7258-7266`), Pass-20 replaced `preserve_ownership = consumer_id is not None and (restore_consumer_reserved or self._has_peer_consumers_locked(consumer_id))` with `elif restore_consumer_reserved and consumer_id is not None:`, dumping consumer-owned draws into shared `_returned_rows` on every multi-consumer live flush (`t8` + `t16`).
- **Verified Concrete Failure Modes (`scratch/audit_phase6_pass20.py` `2a-i / 2a-ii / 2a-iii / 2b / 2c`):**
  1. **`2a-i & 2a-ii` — Single-consumer `set_target_size` / `flush_gpu_queue` / `os.fork()` and `state_dict_with_refunds` -> `load_state_dict` permanently drop `reclaimed_indices` from capped `shuffle=True` budgets:**
     - On an 8-clip dataset (`seed=42, shuffle=True, total_budget_clips=4`), legacy `pcg64` order is `[3, 4, 2, 7]` (`consumed=[4, 2, 7]`, `reclaimed_indices=[3]`, `rem_cap=[1]`), while `feistel_v1` order is `[1, 5, 2, 4, 3, 7, 6, 0]` (`row 3` sits at `pos=4 >= cap=4`).
     - Without flush/checkpoint, the 4th capped clip delivered is `3` (`rem_cap=[0]`).
     - After `pf.set_target_size(16)` (`2a-i`) or `state_dict_with_refunds` -> `load_state_dict` (`2a-ii`), `_next_row_for_domain_locked` swallows `3` from `_returned_rows` and delivers `1` instead (`rem_cap=[0]`), **permanently dropping `row 3` from the capped training budget** and leaving orphaned skip credits (`[{7: 1}]` / `[{4: 1, 2: 1, 7: 1}]`) in `_legacy_skip_counts`.
  2. **`2a-iii` — Even with `shuffle=False`, post-flush / post-checkpoint continuation order is corrupted:**
     - Migrating `{"epoch": 0, "cursor": 4, "reclaimed_indices": [2, 0], "delegated_to_shared_pool": False}` delivers `[2, 0]` before refund, but after `_refund_draw_receipt` both `2` and `0` are swallowed from `_returned_rows` and re-emitted from `_slot_cursor` in inverted order `[0, 2]`.
  3. **`2b` — Multi-consumer live flush loses per-consumer row ownership:**
     - With two consumers `la` and `lb` on `SharedManifestDomainCapPool`, `la` migrates `reclaimed_indices=[0]` and prefetches `[0]` (`dseq=1`), `lb` prefetches `[2]` (`dseq=2`), and a live flush (`_refund_draw_receipt`) runs. When `lb` draws first post-flush, **`lb` steals `la`'s reserved row `0`** (`B=0, A=2` instead of `B=2, A=0`).
  4. **`2c` — Multi-consumer deferred Long-Window swap (`release_deferred_rows`) drops `reclaimed_indices` from capped budgets:**
     - Even with multiple consumers registered, `fill_host_buffers` independent-pool LW swap calls `release_deferred_rows` (`L7286`) which parks swapped `row 3` into `_returned_rows`; `lb.next_indices()` swallows `3` via `_legacy_skip_counts` and delivers `1` (`rem_cap=[0]`), dropping `row 3`.
- **Minimal Fix:**
  1. Separate **unconsumed reclaimed future-cursor skips** (e.g. `_reclaimed_cursor_skips: list[dict[int, int]]`, serialized in `state_dict` / `load_state_dict` alongside `legacy_skip_counts` with identical conservation/provenance treatment) from `_legacy_skip_counts`: apply `_legacy_skip_counts` to **both** `_returned_rows` (`L6748`) and `_slot_cursor` (`L6776`), while applying `_reclaimed_cursor_skips` **only** to `_slot_cursor` (`L6776`, never swallowing `_returned_rows`!).
  2. In `refund_draw` (`L7258`) and `state_dict_with_refunds` (`L8274`), restore `preserve_ownership` whenever `consumer_id is not None` and (`restore_consumer_reserved` or `self._has_peer_consumers_locked(int(consumer_id))` or the uncommitted entry originated from `_consumer_reserved`), so neither single-consumer flushes/checkpoints nor multi-consumer live flushes demote reserved rows into unowned `_returned_rows` or invert `[2, 0]` reservation order.

---

#### `[BUG P1 #3]` `DistributedVOSLoader` Non-WR `prior_epoch_issued_ends` Omitted on Short Epoch Transitions (`cursor < default_ep_end`) and Ignored During Legacy-to-Pool Migration

- **Location:** `src/second_opt/vos/data.py:10386-10408`, `11029-11062`, `11187-11189`, `11231-11233`, `11347-11349`, `11389-11391`.
- **Trigger & Exact Control Flow:**
  1. **`3a` — Legacy-to-`SharedManifestDomainCapPool` migration crashes on genuine mixed-batch checkpoints (`data.py:10386-10408, 11029-11062`):**
     - Pass-20 added `prior_epoch_issued_ends` so non-WR mixed reclaimed/fresh batches crossing an epoch boundary produce valid checkpoints (tested in `test_pass20` §3: `ds=5, batch_size=2, wr=False` -> `st_3 = {"epoch": 1, "cursor": 2, "prior_epoch_issued_ends": {"0": 5}, "reclaimed_indices": [0, 4], "delegated_to_shared_pool": False}`).
     - However, when migrating that exact `st_3` checkpoint into a `SharedManifestDomainCapPool`-backed `DistributedVOSLoader`, `load_state_dict` (`L11029-11030`) computes `consumed_local = ep * clips_per_ep + cur = 1 * 4 + 2 = 6` (ignoring `prior_epoch_issued_ends={"0": 5}`, which issued `5 + 2 = 7` stream rows), and `_replay_legacy_consumed_rows` (`L10386-10408`) replays `replay_ldr.next_indices()` without `prior_epoch_issued_ends` (`[0, 1, 2, 3, 0, 1]`, skipping tail row `4` of epoch `0`).
     - Line `11058` then **crashes with `ValueError: Legacy migration reclaimed row 4 not found in replayed prefix of len=6`** (verified in `scratch/audit_phase6_pass20.py` `3a`).
  2. **`3b` — All 4 non-WR epoch-wrap sites only record `prior_epoch_issued_ends` when `self._cursor > default_ep_end`, missing `self._cursor < default_ep_end` (`data.py:11188, 11232, 11348, 11390`):**
     - When `len(self._order)` is a multiple of `batch_size` (e.g. `ds=8, batch_size=4 -> default_ep_end=8`) and a mixed batch `[0, 4, 5, 6]` leaves `self._cursor = 7 < default_ep_end = 8`, the next batch sees `7 + 4 > 8` and wraps to `epoch = 1`. Because `7 > 8` is `False`, `_prior_epoch_issued_ends[0] = 7` is **not** recorded (`prior_epoch_issued_ends=None`).
     - Consequently, `load_state_dict` (`L10781, 10864`) assumes `issued_len_0 = default_end_0 = 8` and **falsely accepts unissued row `7`** in both `reclaimed_entries=[[0, 7, 7]]` and row-only `reclaimed_indices=[7]` (`3b`), while legacy-to-pool migration (`L11030`) overcounts epoch-0 issued rows as `8` instead of `7`.
- **Minimal Fix:**
  1. At all 4 non-WR epoch-transition sites (`data.py:11188, 11232, 11348, 11390`), change `if self._cursor > default_ep_end:` to `if self._cursor != default_ep_end:`.
  2. In `DistributedVOSLoader.load_state_dict` legacy migration (`data.py:11029-11046`) and `_replay_legacy_consumed_rows` (`data.py:10386-10408`) (plus `train_vos.py:16178-16179`), parse `prior_epoch_issued_ends` so each prior epoch `k < ep` contributes `prior_ends.get(k, clips_per_ep)` issued stream slices `replay_ldr._build_epoch_order(k)[:end_k]` (followed by `replay_ldr._build_epoch_order(ep)[:cur]`) instead of assuming every prior epoch ended at `clips_per_ep`.

---

### 3. Pass-20 Components Audited & Verified Clean

- **`ShardFDLRUPool` Open-Outside-Lock & Post-Insert Lease Revalidation (`phase6_hygiene.py:65-552`) + `VOSShardHandle._ensure_open` (`data.py:1054-1221`):** Verified `_FDEntry.closed` single-close idempotency, `_transferring_entry` custody across `_drain_stale_pid_locked` / `_evict_locked` / `_evict_all_idle_locked` / `discard` / `close_all`, `os.open()` outside `self._lock` eliminating multi-pool `open` audit-hook fork deadlocks, and `_acquire_core` post-insert `_fork_gen` / `e_new.closed` revalidation before returning `_FDLease`. *(Minor hardening note, non-blocking: `phase6_hygiene.py:531-536` in `_release_with_gen` can wrap `_transferring_entry = r; del self._retired[fd]; _close_entry_once(r)` in `try ... finally` matching lines `392-404`.)*
- **`_AtomicSlotQueue` Waiter Notification Relay (`data.py:91-175`), Stack-Frame `_active_draw_handoff_ref` (`data.py:247-258, 6868-7065`), & Lock-Free Parallel Fill Fork Flag (`data.py:232-238, 12431-12588`):** Verified `not_full.notify()` / `not_empty.notify()` relay on interrupted awakened threads, zero-leak return-event fork protection via `sys._getframe()`, and deadlock-free child completion when forking while a worker holds `slot_done[b]._cond`.
- **Direct Carrier Concurrent-Fill Guard & Canonical LW Publication Lock Order (`data.py:11281-11303, 11460-11560, 12380-12421, 12696-12755`):** Verified `_direct_inuse_pos` / `_inuse_direct_keys`, pre-allocated `pre_pub_cell` rejecting detached full copies after partial-slice LW publication, canonical `self._state_lock -> sorted(p_h._lock)` ordering, and `ExitStack`-registered `_finalize_rel_txs_cb`.
- **Non-Pool `_pending_rewind_nonpool` Persistence, Stale Custody `stale_box = [dropped_receipts, bool]`, Pre-Commit `_inflight_receipts` Custody, & Monotonic `aug_rng_seq` Guard (`data.py:510-564, 13690-14324, 14710-14748, 16535-16625, 17456-17505, 17606-17655, 18274-18333`, `train_vos.py:15845-16265`):** All verified clean (`203/203` CPython AST + `symtable` pass; `62 passed, 5 skipped` across all 5 CPU pytest suites; `phase6_600s_gate.json --dry-run` `exit 0`; `scratch/audit_phase6_pass20.py` `exit 0`).


---

## Independent Blind Fixed-Point Audit — Pass 21 (`2026-12-06`)

**Verdict:** `VERDICT: FAIL (0 P0 / 2 P1)`

### 1. Re-Verification of Carbon Pass-20 Findings & Target Tree Fingerprints

Target tree SHA-256 fingerprints verified bit-for-bit prior to audit:
- `src/second_opt/vos/phase6_hygiene.py`: `781aa20b938f1059dfcc73617e45e5a53d347b0d9dcc6b09b385a28f33d31ab6` (`1,161` lines)
- `src/second_opt/vos/data.py`: `4bab3f06f5c552913220211583788f310da34ad5e78ddcf52e22dfa5d53bafcc` (`19,511` lines)
- `src/second_opt/vos/train_vos.py`: `a2ceac611ffe584d04439a26b8099d20c7811b345a3d0ae7d45d8222047045b2` (`18,628` lines)
- `tests/test_phase6_g18_g19_port.py`: `055a30292b30023d6224fa8b910c6bc523e47de1d406d5a2d89aeae2b1c67783` (`14,859` lines)

All Carbon Pass-20 findings (`#1571`) were re-verified on CPU (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`) across `tests/test_phase6_g18_g19_port.py::test_pass21_astra_and_carbon_pass20_all_remediations` and `/home/catid/.gemini/antigravity-cli/brain/816a4fe6-a591-431c-864c-29b31b08952b/scratch/audit_phase6_pass21.py`:

| Pass-20 Item | Status | Verification Summary |
|---|---|---|
| `P1 #1` (`1a/1b/1c/1d`): `kind == "counts"` unwind popped `reclaimed_rows` reconciliation (`via_rcs` tagging in `apply_legacy_consumed_counts` + `removed_rcs_recl` / `popped_rcs_recl` / `popped_cur_recl` in `_unwind_legacy_loader_locked`) | **CLOSED** | Verified across `restore_loader_state` drain+unwind (both `shuffle=False` and `shuffle=True` `>100k`), committed draw + unwind, speculative in-flight unwind + `state_dict_with_refunds` / `os.fork()`, and `feistel_v1` capped epoch exhaustion (`feistel_pos < cursor` and `feistel_pos >= cursor`). |
| `P1 #2` (`2a/2b/2c`): Dedicated `_reclaimed_cursor_skips` (checked only at `_slot_cursor`, never swallowing `_returned_rows`) + `_has_peer_consumers_locked` & `from_res_u` reservation preservation in `refund_draw` / `state_dict_with_refunds` / fork-child hook | **CLOSED** (on uncommitted non-LW-reclaimed paths; two new `P1` interactions remain on Pass-21's post-commit `entry[7]=True` path and `reclaim_draw` — see Pass-21 `P1 #1` and `P1 #2` below) | Verified across single-consumer `set_target_size` / `flush_gpu_queue`, `state_dict_with_refunds` -> `load_state_dict`, `[2, 0]` order preservation, 2-consumer live flush ownership, and deferred cross-manifest LW `release_deferred_rows`. |
| `P1 #3` (`3a/3b`): `self._cursor != default_ep_end` at all 4 non-WR epoch-wrap sites; `prior_epoch_issued_ends` honored in non-WR `load_state_dict`, legacy-to-pool `consumed_local`, `_replay_legacy_consumed_rows`, `_compute_legacy_nonwr_domain_counts`, and `train_vos.py` DDP mix resync | **CLOSED** | Verified across short (`cursor < default_ep_end`) and extended (`cursor > default_ep_end`) non-WR epoch transitions, legacy-to-pool migration, and `train_vos.py` DDP mix resync subtracting `len(reclaimed_indices)`. |
| Hardening note (`phase6_hygiene.py:546-560` `_release_with_gen` retired-close `try ... finally`) | **CLOSED** | Verified `try ... finally` cleanup of `_transferring_entry` in `_release_with_gen`. |

---

### 2. New Verified Pass-21 Findings (`0 P0 / 2 P1`)

Both `P1` findings below were deterministically reproduced end-to-end on CPU in `/home/catid/.gemini/antigravity-cli/brain/816a4fe6-a591-431c-864c-29b31b08952b/scratch/audit_phase6_pass21.py` (`ALL_PASS21_PROBES_VERIFIED_OK`, `exit 0`).

---

#### `[BUG P1 #1]` Pass-21 Post-Commit Interrupted Receipts (`entry[7] == True`) Silently Leak Under `committed=False` Multi-Prefetcher Drains, Double-Refund Under Partial Interrupts / Concurrent Checkpoints, and Lose `from_res` Reservation Order

- **Location:**
  - `src/second_opt/vos/data.py:6959`, `7070`, `7077`, `7346-7428`, `8564-8582`, `14068-14084`, `15472`, `18285-18298`, `18429-18442`, `19123-19140` (and `LongRecordingWindowSampler` at `data.py:928-933`, `2081-2088`, `2124-2136`)
  - `src/second_opt/vos/train_vos.py:15952`, `16239`
- **Trigger & Exact Control Flow:**
  Pass-21 extended `AsyncVOSBatchPrefetcher.next_batch()` (`18285-18298`, `18429-18442`, `19123-19140`) to keep `inflight_rec` live through `_commit_draw_receipt(..., pub_flag_out=commit_pub_*)`: if an interrupt/error occurs after `commit_pub_*[0]` becomes `True` and before `next_batch()` returns, `except BaseException:` rewrites each receipt tuple to `(*e[:7], True, *e[8:])` (`entry[7] = True`), appends `stale_ref_*` to `self._inflight_stale_receipts`, and calls `self._refund_via_stale_custody(stale_ref_*, committed=True)` (`14068-14084`). However, three concrete invariants break on these `entry[7] == True` entries:
  1. **`1a` — Silent quota & clip leak when any of the 4 `collect_receipts_out` drains overrides `entry[7] == True` with `committed=False` (`data.py:6959, 15472`, `train_vos.py:15952, 16239`):**
     - If `_refund_via_stale_custody` (`14073-14080`) is interrupted before `refund_draw` executes, `orph.extend(rcpt)` places the `entry[7] == True` receipt into `self._orphaned_refund_receipts`.
     - Pass-21 updated `_reset_vos_quota_locks_after_fork_child` (`data.py:694`) to call `_refund_draw_receipt([payload_u])` (`committed=None`), **but left `committed=False` hardcoded** at:
       - `data.py:15472` (`AsyncVOSBatchPrefetcher._reclaim_if_stale_uncapped`: `_refund_draw_receipt(all_refunds, committed=False)`),
       - `data.py:6959` (`SharedManifestDomainCapPool._reclaim_attached_prefetchers_locked`, invoked by direct `ldr.next_indices()` at `data.py:7194`: `_refund_draw_receipt(all_refunds, committed=False)`),
       - `train_vos.py:15952` (self-calibration warmup drain: `_refund_draw_receipt(_warmup_rcpts, committed=False)`),
       - `train_vos.py:16239` (DDP mix resync drain: `_refund_draw_receipt(_resync_rcpts, committed=False)`).
     - Because `_refund_draw_receipt` (`data.py:895-899`) computes `eff_committed = bool(committed) if committed is not None else bool(entry[7])`, passing `committed=False` overrides `entry[7] == True`. Both `pool.refund_draw(..., committed=False, draw_seq=dseq)` (`data.py:7350-7352`) and `lw_sampler.refund_lw_draw(..., lw_seq=lw_seq_i)` (`data.py:928-933, 2081-2083`) look up the already-committed `dseq` / `lw_seq` in `_uncommitted_entries` / `_uncommitted_lw_entries`, get `None`, and **silently return without refunding** — permanently leaking the unconsumed clip row, domain cap (`_rem_cap`, `_committed_rem_cap`, `_drawn`, `_consumer_committed_draws`), and LW window/cap (reproduced in `scratch/audit_phase6_pass21.py` `1a-i` and `1a-ii`: only `1` batch ever returned across all consumers, yet `drawn == [2], rem_cap == [0]` and clip `0` is permanently lost).
  2. **`1b` — Missing idempotency guard on `committed=True` causes double-refund, duplicate clips, and unloadable checkpoints (`load_state_dict() -> False`):**
     - For uncommitted entries (`entry[7] == False`), `dseq in self._uncommitted_entries` (and `lw_seq in self._uncommitted_lw_entries`) guarantees strict idempotency across partial refunds and across the lock-free gap in `_refund_via_stale_custody` (`data.py:14073` -> `14082`, after `pool._lock` releases and before `self._aug_lock` removes `rcpt` from `_inflight_stale_receipts`).
     - For Pass-21's committed entries (`entry[7] == True`), `commit_draw` / `commit_lw_draw` already popped `dseq` / `lw_seq`, and **no refunded-tracking check exists** in `refund_draw(..., committed=True)` (`data.py:7346`), `pool.state_dict_with_refunds` (`data.py:8567`), `refund_lw_draw(..., lw_seq=None)` (`data.py:928-933, 2081`), or `lw_sampler.state_dict_with_refunds` (`data.py:2125`):
       - **`1b-i` (Single `KeyboardInterrupt` on `bsz=1` + concurrent checkpoint / `os.fork()`):** In the window between `_refund_draw_receipt(stale_ref, committed=True)` (`L14073`) and `_remove_inflight_rec_locked` (`L14082`), `pool.state_dict_with_refunds(pf.pending_unconsumed_receipts_locked())` (or `os.fork()` child reset) refunds `stale_ref` a **second time**, duplicating `row 0` in `returned_rows` (`[[0, 0, 1]]` with `slot_cursor=[2]`) so `fresh_pool.load_state_dict(sd)` returns **`False`**.
       - **`1b-ii` (Partial interrupt mid-batch on `bsz >= 2`):** If `_refund_via_stale_custody(..., committed=True)` refunds slot 1 (`dseq=2`) and is interrupted before slot 0 (`dseq=1`), `orph.extend(rcpt)` (`L14077`) appends **both** `[e0, e1]` to `_orphaned_refund_receipts`. Subsequent `flush_gpu_queue()` refunds `e1` a **second time**, duplicating row `1` in `_returned_rows`, over-refunding `_drawn` / `_rem_cap` / `_committed_rem_cap`, and causing `fresh_pool.load_state_dict(pool.state_dict())` to return **`False`**.
  3. **`1c` — Single-consumer migrated `reclaimed_indices` & lookahead FIFO scramble on a single post-commit interrupt (`data.py:7070, 7077, 7340-7428`):**
     - `draw_indices_with_receipt` (`data.py:7070, 7077`) omits `reserve_owner_id` (`entry[8]`) when `tracked_prefetch=True` or `consumer_id is not None`, storing `from_res = True` only in `_uncommitted_entries[dseq][6]`. Once `_commit_draw_receipt` pops `_uncommitted_entries[dseq]`, `from_res` is lost; on single-consumer post-commit interrupt (e.g. `reclaimed_indices=[2, 0, 1], bsz=2` where Slot 1 already popped `1` leaving `_consumer_reserved` empty, and freeing Slot 0 let the worker prefetch `[4, 5]`), `_refund_via_stale_custody` pushes `[2, 0]` to `_returned_rows`, and subsequent drain `appendleft`s later lookahead slots `[3, 4, 5]` **ahead of** `[2, 0]` while putting `1` into `_consumer_reserved` — scrambling `[2, 0, 1, 3, 4, 5]` into `[1, 3, 4, 5, 2, 0]`.
- **Minimal Fix:**
  1. Change `_refund_draw_receipt(..., committed=False)` to `_refund_draw_receipt(...)` (`committed=None`, honoring per-entry `entry[7]`) at `data.py:6959`, `data.py:15472`, `train_vos.py:15952`, and `train_vos.py:16239` (and wrap `stale_ref_c*` in a 2-element `[stale_ref_c*, True]` stale custody box marked `[1] = False` on `BaseException`).
  2. Track post-commit refunded sequence IDs transactionally in `SharedManifestDomainCapPool` (e.g. `_refunded_postcommit_dseqs: set[int]` backed by `_begin_tx_locked`) and `LongRecordingWindowSampler` (`_refunded_postcommit_lw_seqs: set[int]` backed by `_begin_lw_tx_locked`, passing `lw_seq` to `refund_lw_draw` alongside `committed=eff_committed`), and skip already-refunded IDs in `refund_draw(..., committed=True)`, `pool.state_dict_with_refunds`, `refund_lw_draw`, and `lw_sampler.state_dict_with_refunds`.
  3. Populate `entry[8] = int(eff_cid_res)` in `draw_indices_with_receipt` (`data.py:7070, 7077`) whenever `picked_from_res` is `True` (and check `len(entry) >= 9 and entry[8] is not None` in `state_dict_with_refunds`), and maintain `draw_seq` ordering when refunding earlier post-commit consumer draws ahead of newer prefetched lookahead slots.

---

#### `[BUG P1 #2]` `SharedManifestDomainCapPool.reclaim_draw` Overwrites 7-Tuple `_uncommitted_entries[draw_seq]` with a 4-Tuple, Erasing `(batch_min_draw_seq, post_shuffle_slot_pos, from_res)` on Unpicked Same-Manifest Long-Window Slots (`sample_window() -> None`)

- **Location:** `src/second_opt/vos/data.py:7495-7501` (invoked during normal `fill_host_buffers` `same_manifest_slots` unpicked reclaim at `data.py:12811-12819`, and `_rollback_swaps_and_direct` at `data.py:12544-12552`).
- **Trigger & Exact Control Flow (Zero Exceptions Required — Normal Prefetch + Stage Transition or Checkpoint):**
  1. `draw_indices_with_receipt(..., tracked_prefetch=True)` stores a **7-tuple** `(dom_active_i, row_id, used_cap, consumer_id, b_min_u, s_pos_u, from_res)` in `self._uncommitted_entries[dseq]` (`data.py:7127-7135`), where `(b_min_u, s_pos_u)` preserves post-shuffle intra-batch slot order in `state_dict_with_refunds` (`data.py:8578-8579`) and `from_res` preserves single-consumer `_consumer_reserved` ownership (`Carbon Pass-20 P1 #2`).
  2. During normal `AsyncVOSBatchPrefetcher` worker prefetching with `long_window_prob > 0` on a same-manifest `LongRecordingWindowSampler` (`lw_sampler._shared_quota_pool is sm_pool`), `fill_host_buffers` (`data.py:12759-12762`) tentatively calls `_refund_draw_receipt` on all triggered `same_manifest_slots` (popping their 7-tuples from `_uncommitted_entries`) and then calls `lw_sampler.sample_window(dom_name, ...)` (`data.py:12780-12788`).
  3. Whenever `sample_window` returns `None` (the standard path for any domain without eligible `>= min_frames` long recordings alongside long-recording domains, or on swap rollback), `fill_host_buffers` reclaims the original base clip via `sm_pool.reclaim_draw(...)` (`data.py:12811-12819`).
  4. At `data.py:7495-7501`, `reclaim_draw` writes back a hardcoded **4-tuple** `(int(dom_active_i), int(row_id), actual_used_cap, consumer_id)`, **permanently discarding `(b_min_u, s_pos_u, from_res)`**:
     - **`2a` — Post-shuffle intra-batch order inversion on `state_dict_with_refunds` (`consumed_loader_state` checkpoint/fork):** In multi-consumer shared-pool runs (`n_live_reg_sd > 1`, e.g. primary + aux `T=16` prefetcher in `--walnut-fast-stack-v1`), `state_dict_with_refunds` (`data.py:8566, 8578-8579, 8649`) falls back from `order_key = (b_min_u, idx)` to `order_key = (dseq_f, idx)` whenever `len(uncomm_f) < 6`, inverting shuffled batch slots `[r_dseq2, r_dseq1]` into `[r_dseq1, r_dseq2]` upon checkpoint resume (`scratch/audit_phase6_pass21.py` `2a`).
     - **`2b` — Multi-domain migrated `reclaimed_indices` reservation loss on single-consumer `set_target_size` / `flush_gpu_queue`:** When a single consumer migrates multi-domain `reclaimed_indices = [4 (d_hi), 0 (d_lo)]` (`bsz=2`, emptying `_consumer_reserved`), and `sample_window() -> None` triggers `reclaim_draw` (wiping `from_res=True`), a stage-transition `flush_gpu_queue()` parks `4` into `_returned_rows[d_hi]` and `0` into `_returned_rows[d_lo]` instead of `_consumer_reserved[0]`. The next batch calls Sainte-Laguë `_pop_next_domain_locked()` and delivers `[4, 6]` from higher-weight `d_hi`, stranding migrated `reclaimed_indices` clip `0` (`scratch/audit_phase6_pass21.py` `2b`).
- **Minimal Fix:**
  - Preserve `(b_min_u, s_pos_u, from_res_u)` in a tx-backed map on `SharedManifestDomainCapPool` (e.g. `self._refunded_uncomm_meta[int(draw_seq)] = (int(uncomm_r[4]), int(uncomm_r[5]), bool(uncomm_r[6]))` when `refund_draw` pops a `len >= 7` entry from `_uncommitted_entries`), and restore the full 7-tuple `(int(dom_active_i), int(row_id), actual_used_cap, consumer_id, b_min_r, s_pos_r, from_res_r)` in `reclaim_draw` (`data.py:7496-7501`).

---

### 3. Pass-21 Components Audited & Verified Clean

- **`ShardFDLRUPool` Pre-Allocated `_pending_open_entries` & Inline Fork-Gen Lease Revalidation (`phase6_hygiene.py:60-575, 680-755`):** Verified `p_ent = _FDEntry(-1)` pre-registration under `_lock`, single-expression `p_ent.fd = (fd := os.open(path, flags))`, unindexed open FD closure across `_reset_after_fork` / `_drain_stale_pid_locked` / `__del__` / `except BaseException`, `try ... finally` retired-entry close in `_release_with_gen`, and inline `_fork_gen` / `closed` revalidation on every `return` in `_acquire_core`, `_acquire_with_gen`, and `acquire`.
- **`_TrackedReceiptList` Return-Event Orphan Auto-Refund (`data.py:971-1009, 6984, 7141-7146, 7200-7201`):** Verified `_arm()` right before `return` inside `_do_draw_locked`, `_disarm()` on `__iter__` / `__getitem__` / `copy` / exception rollback, and idempotent `committed=False` `__del__` cleanup against `_uncommitted_entries` (including across `os.fork()`).
- **Direct Carrier Concurrent-Fill Atomic Rollback & `_inuse_direct_keys` Guard (`data.py:12250-12451`):** Verified `_inuse_direct_keys[orig_bytes]` increment on carrier slice/full claims rejecting concurrent detached copies even after `_pending_direct_receipts.pop(tok_i)`, with full `BaseException` rollback.
- **Augmentation RNG `_aug_rng_lock` Stale-Consumer Check & H2D Staged Dequeue Rollback (`data.py:16091-16096, 17366-17386, 18983-19023`):** Verified `inflight_rec[1]` / `_config_gen` check inside `_aug_rng_lock` before touching `_aug_rng` on both Triton/CUDA and CPU paths, and `stale_box_sa[1] = False` + `_h2d_staged` restoration on interrupted stale stage drains.
- **Checkpoint Pre-Drain Validation & Omitted Aux Non-Pool Rewind (`train_vos.py:15962-15969, 16035-16105, 16170-16254`):** Verified pre-drain rejection of empty `saved_memmap_loader_states` or missing `"primary"`, omitted non-pool aux prefetcher rewind via `_rewind_to_consumed_locked()`, legacy DDP mix resync `prior_epoch_issued_ends` + `_n_recl_l` subtraction, and outer `except BaseException` stale-box abandonment (`203/203` CPython AST + `symtable` pass; `63 passed, 5 skipped` across all 5 CPU pytest suites; `phase6_600s_gate.json --dry-run` `exit 0`; `scratch/audit_phase6_pass21.py` `exit 0`).


---

## Independent Blind Fixed-Point Audit — Pass 22 (`2026-12-06`)

**Verdict:** `VERDICT: FAIL (0 P0 / 2 P1)`

### 1. Re-Verification of Carbon Pass-21 Findings & Target Tree Fingerprints

Target tree SHA-256 fingerprints verified bit-for-bit prior to audit:
- `src/second_opt/vos/phase6_hygiene.py`: `fb944bf83826b1d5b1ab84b898e568d35a5a1c1eb8a9081d473ac7052b8b8cb8` (`1,612` lines)
- `src/second_opt/vos/data.py`: `a3c21ecfe453c478c02f168c2980bd618456f33e493b9caf5c58043af69564c3` (`20,551` lines)
- `src/second_opt/vos/train_vos.py`: `26dc3223ccd365c9d9045b54968e4e61def8cdecdb7213c182310d30aa392b92` (`18,636` lines)
- `tests/test_phase6_g18_g19_port.py`: `36d06540c749657450ddfe139849af20ce655c443dfd1184fbfd482a482d52f5` (`16,477` lines)

All Carbon Pass-21 findings (`#1574`) were re-verified on CPU (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`) across `tests/test_phase6_g18_g19_port.py::test_pass22_astra_and_carbon_pass21_all_remediations` and `/home/catid/.gemini/antigravity-cli/brain/816a4fe6-a591-431c-864c-29b31b08952b/scratch/audit_phase6_pass22.py`:

| Pass-21 Item | Status | Verification Summary |
|---|---|---|
| `P1 #1a`: Post-commit (`entry[7] == True`) receipts refunded across all multi-prefetcher drains (`data.py:7411`, `data.py:16345`, `train_vos.py:15952`, `train_vos.py:16244`) + 2-element `[stale_ref, True]` custody boxes across all 3 `next_batch()` branches | **CLOSED** | Verified across warmup drain, DDP resync drain, `_reclaim_attached_prefetchers_locked`, and `_reclaim_if_stale_uncapped`. |
| `P1 #1b`: Post-commit refund idempotency (`_refunded_postcommit_dseqs` on `SharedManifestDomainCapPool` + `_refunded_postcommit_lw_seqs` on `LongRecordingWindowSampler`, `reclaim_draw(..., committed=True)` discard, and `state_dict_with_refunds` deduplication) | **CLOSED** | Verified across partial mid-batch interrupts, concurrent `state_dict_with_refunds`, repeated `_refund_draw_receipt`, and real `LongRecordingWindowSampler` post-commit interrupts (`scratch/audit_phase6_pass22.py`). |
| `P1 #1c`: `entry[8] = int(eff_cid_res)` on `picked_from_res` + `_TaggedResEntry` (`leg_uid`, `order_key`) + `_insert_cres_ordered` preserving single-consumer post-commit rollback order | **CLOSED** (for single flush; two new `P1` regressions introduced by `_consumer_reserved` / `order_key` interactions are documented in Pass-22 `P1 #1` and `P1 #2` below) | Verified `[2, 0, 1, 3, 4, 5]` order on single post-commit interrupt + single `flush_gpu_queue`. |
| `P1 #2` (`2a/2b`): Tx-backed `_refunded_uncomm_meta` recording `(b_min, s_pos, from_res, leg_uid)` in `refund_draw` and restoring the 8-tuple in `reclaim_draw` on `sample_window() -> None` | **CLOSED** | Verified across multi-consumer shuffled batches (`state_dict_with_refunds`) and single-consumer multi-domain migrated `reclaimed_indices` + `flush_gpu_queue`. |

---

### 2. New Verified Pass-22 Findings (`0 P0 / 2 P1`)

Both `P1` findings below were deterministically reproduced end-to-end on CPU against real production classes (`SharedManifestDomainCapPool`, `DistributedVOSLoader`, `AsyncVOSBatchPrefetcher`, and `train_vos.py`) in `/home/catid/.gemini/antigravity-cli/brain/816a4fe6-a591-431c-864c-29b31b08952b/scratch/audit_phase6_pass22.py` (`ALL_PASS22_PROBES_VERIFIED_OK`, `exit 0`).

---

#### `[BUG P1 #1]` Legacy Non-Pool Checkpoint Migration (`restore_loader_state` & `train_vos.py --resume-from-fork`) Ignores Unconsumed Cursor Draws Parked in `SharedManifestDomainCapPool._consumer_reserved`, Re-Training Already-Consumed Clips, Violating `domain_repeat_limit=1.0`, and Skipping Unseen Clips

- **Location:**
  - `src/second_opt/vos/data.py:7948-7951`, `8646-8789` (`apply_legacy_consumed_rows`), `8790-8989` (`apply_legacy_consumed_counts`), `16108-16125` (`AsyncVOSBatchPrefetcher._restore_loader_state_locked`)
  - `src/second_opt/vos/train_vos.py:15938-15952`, `16051`
- **Trigger & Exact Control Flow (Zero Exceptions Required on Any Multi-Consumer Shared Pool — Standard Progressive Training Setup):**
  1. In `train_vos.py` (`11095-11111, 13326-13436`) and multi-consumer `SharedManifestDomainCapPool` setups, co-consumer loaders/prefetchers share one pool (`primary` + `synth_t16_src` / `mono_t16_to_t8` / `real_t16`). On startup, `AsyncVOSBatchPrefetcher` background workers immediately prefetch `n_slots` warmup batches from `pool`, advancing `pool._slot_cursor`.
  2. When resuming a legacy non-pool checkpoint (`delegated_to_shared_pool: False`, `saved_manifest_quota_states is None`) via `pf.restore_loader_state(legacy_state)` (`data.py:16109`) or `train_vos.py --resume-from-fork` (`train_vos.py:15938-15952`), the warmup drain calls `_refund_draw_receipt`.
  3. Because `_has_peer_consumers_locked(eff_cid_r)` is `True` (`data.py:7948-7951`) — **or even on a single consumer (`has_peers_r == False`) if any batch was refunded post-commit (`committed == True`)** — `refund_draw` parks all drained unconsumed cursor rows (`leg_uid=None`) into **`self._consumer_reserved[cid]`** instead of `self._returned_rows[dom_i]`, leaving `self._returned_rows[dom_i]` **empty** while `self._slot_cursor[dom_i]` stays advanced past the warmup prefix.
  4. Immediately afterward (`data.py:16124` / `train_vos.py:16051`), `loader.load_state_dict(legacy_state)` invokes `pool.apply_legacy_consumed_rows` (`<= 100k`) or `pool.apply_legacy_consumed_counts` (`> 100k`). **Both methods inspect ONLY `self._returned_rows` (`data.py:8753-8758, 8771-8776, 8855, 8894-8901, 8960-8965`) and completely ignore unconsumed non-`leg_uid` cursor rows sitting in `self._consumer_reserved`:**
     - **`1a` (`<= 100k` `apply_legacy_consumed_rows`, reproduced in `A1` & `A2`):**
       - `r_int in self._returned_rows[dom_i]` is `False` for every warmup clip `[0, 1, 2, 3, ...]`, so `apply_legacy_consumed_rows` leaves `[0, 1, 2, 3, ...]` sitting at the head of `_consumer_reserved[cid]`, appends any migrated `reclaimed_indices` (e.g. `[5]`) **behind** `[0..3]` (`L8779`), and records phantom `_legacy_skip_counts` (`{0: 1, 1: 1, ...}`).
       - On the first `next_batch()` calls after resume, `primary` and peer prefetchers **immediately re-train on already-consumed clips `[0..5]`** (`A2`: `primary` delivers `[0, 1]`, `real_t16` delivers `[4, 5]` at `cursor=6`), violating `domain_repeat_limit=1.0` (`2x` repeats on `[0..3]`), pushing `reclaimed_indices=[5]` behind `[0..3]`, dropping tail clips `[13, 14, 15]` before cap exhaustion (`A1`), and arming phantom `_legacy_skip_counts` that silently swallow cycle-1 clips.
     - **`1b` (`> 100k` `apply_legacy_consumed_counts`, reproduced in `A3`):**
       - On the exact Pass-22 `100,010`-clip shuffled partial-epoch migration (`cursor=100,001, domain_repeat_limit=1.0`) with 2 consumers (`la` + `lb`) and `pf_a` (`n_slots=2`), `self._returned_rows[0]` is empty (`2` warmup clips `[41709, 99458]` are in `_consumer_reserved[0]`), so `apply_legacy_consumed_counts` (`L8894-8901`) advances `_slot_cursor[0]` to `100,012 > local_cap = 100,010` and appends the `9` unseen clips behind `[41709, 99458]`. Post-resume draws re-deliver already-consumed `[41709, 99458]` and hit cap exhaustion before ever visiting unseen clips `[45131, 53845]`.
     - **`1c` (Single-consumer post-commit interrupt before `restore_loader_state`, reproduced in `A4`):**
       - Even with **zero** peer consumers, a post-commit `KeyboardInterrupt` in `pf.next_batch()` parks `[0, 1]` into `_consumer_reserved[0]` (`committed=True` at `L7949`); subsequent `pf.restore_loader_state({"epoch": 0, "cursor": 6, "delegated_to_shared_pool": False})` immediately re-delivers `[0, 1]` instead of `[6, 7]`.
- **Minimal Fix:**
  1. In `SharedManifestDomainCapPool.apply_legacy_consumed_rows` (`data.py:8646`) and `apply_legacy_consumed_counts` (`data.py:8790`), before applying legacy consumption/counts, drain all non-legacy (`getattr(ent, "leg_uid", None) is None`) entries from `self._consumer_reserved[res_cid]` (iterating in reverse so `appendleft` onto `self._returned_rows[dom_i]` preserves chronological order, and reconciling against `self._legacy_skip_counts[dom_i]` / `self._reclaimed_cursor_skips[dom_i]` if a co-consumer already migrated overlapping consumed/reclaimed rows).
  2. In `train_vos.py:15952` (`--resume-from-fork` warmup drain across all `_resume_live_pfs` when `saved_manifest_quota_states is None`) and `AsyncVOSBatchPrefetcher._restore_loader_state_locked` (`data.py:16109`), pass `restore_consumer_reserved=False` (teaching `_refund_draw_receipt` / `refund_draw` an optional `allow_consumer_reserve: bool = True` flag, `False` only on full state-restore warmup drains for non-`leg_uid` entries) so all co-consumers' startup warmup slots return directly to `_returned_rows` in exact reverse-`draw_seq` FIFO order before the first loader's legacy migration runs.

---

#### `[BUG P1 #2]` Chronological `order_key` Corruption in `SharedManifestDomainCapPool` Across Re-Popped Reservations (`draw_indices_with_receipt`) and Multi-Receipt Virtual Checkpoints (`state_dict_with_refunds`)

- **Location:**
  - `2a`: `src/second_opt/vos/data.py:98-120` (`_insert_cres_ordered`), `7473-7537`, `7580-7594` (`draw_indices_with_receipt`) — triggered on live stage switches in `src/second_opt/vos/train_vos.py:12863-12898` + `16535-16544`
  - `2b`: `src/second_opt/vos/data.py:9177-9178`, `9268-9274` (`state_dict_with_refunds`)
- **Trigger & Exact Control Flow:**
  1. **`2a` — Back-to-back stage-transition flushes invert batch chronology (`[4, 5, 6, 7, 0, 1, 2, 3]`, zero exceptions required, reproduced in `B2a`):**
     - On every progressive stage switch in `train_vos.py` (`16535-16544`), `_apply_stage_aug_guards` calls `prefetcher.set_target_size(...)` / `prefetcher.set_batch_size(...)` (each invoking `self.flush_gpu_queue()`, Flush #1) and then `train_vos.py:16538` calls `prefetcher.flush_gpu_queue()` again (Flush #2).
     - Flush #1 refunds prefetched batches `B_0 = [0, 1, 2, 3]` (`order_key = (1, 0..3)`) and `B_1 = [4, 5, 6, 7]` (`order_key = (5, 0..3)`) into `pool._consumer_reserved[cid]`.
     - If the background worker refills `1` slot between Flush #1 and Flush #2, `draw_indices_with_receipt` (`data.py:7473-7527, 7580-7594`) pops `B_0 = [0, 1, 2, 3]` from the head of `_consumer_reserved[cid]`, **discards `getattr(res_item, "order_key", None)` (`(1, 0..3)`)**, and stamps `_uncommitted_entries[dseq_u][4:6]` with `(b_min_u, s_pos_u) = (9, 0..3)` from the newly incremented `self._draw_seq` (and for `tracked_prefetch=False` at `L7528-7534`, omits `entry[9]` altogether).
     - When Flush #2 refunds `B_0`, `_insert_cres_ordered` (`data.py:98-120`) sees `(9, 0..3) > (5, 0..3)` (still-parked `B_1` at the head of `_consumer_reserved[cid]`) and **inserts `B_0` behind `B_1`**, inverting stream delivery to `[4, 5, 6, 7]` followed by `[0, 1, 2, 3]`.
  2. **`2b` — `state_dict_with_refunds` (`data.py:9178`) substitutes global `pending_receipts` index `idx` for intra-batch `s_pos = int(uncomm_f[5])`, inverting intra-batch slot order (`[7, 4, 5, 6]` vs `[4, 5, 6, 7]`, reproduced in `B2b`):**
     - Every other site in `data.py` (`L817`, `L1084`, `L1250`, `L7874`, `L9165`) forms `order_key` from `(b_min, s_pos)`. However, at `data.py:9177-9178`, `state_dict_with_refunds` sets `order_key = (int(uncomm_f[4]), idx, idx)`, producing `okey_sd = (b_min, idx)` at `L9268`.
     - In `train_vos.py:15270-15272` (`_save_fork_now`), `_pending_rcpts` concatenates receipts across multiple slots/prefetchers (`idx >= 4` for the second batch while `s_pos` is `0..3`). Whenever a higher slot of that batch (e.g. `s_pos = 3`, row `7`) was already refunded into `_consumer_reserved[cid]` with `order_key = (5, 3)` before a partial interrupt, `state_dict_with_refunds` assigns `s_pos = 0, 1, 2` (`idx = 4, 5, 6`) `okey_sd = (5, 4), (5, 5), (5, 6) > (5, 3)` and inserts `[4, 5, 6]` **after** `7` (`[7, 4, 5, 6]`), whereas live `_refund_draw_receipt` restores `[4, 5, 6, 7]`.
- **Minimal Fix:**
  1. In `draw_indices_with_receipt` (`data.py:7473-7594`), capture `orig_okey_res = getattr(res_item, "order_key", None)` when popping from `res_q`: preserve `orig_okey_res` (`(int(orig_okey_res[0]), int(orig_okey_res[1]))`) when `orig_okey_res is not None` in `_uncommitted_entries[dseq_u][4:6]` (for `not committed_now`) and in `entry[9]` (10-tuple receipt for `committed_now`), falling back to `(b_min_u, s_pos_u)` / `(draw_seq_base + 1, b)` only when `orig_okey_res is None`.
  2. At `src/second_opt/vos/data.py:9178`, change `order_key = (int(uncomm_f[4]), idx, idx)` to `order_key = (int(uncomm_f[4]), int(uncomm_f[5]), idx)`.

---

### 3. Pass-22 Components Audited & Verified Clean

- **`ShardFDLRUPool` Return-Event Child `os.dup2` Rebind, Dead-Peer `os.open` FD Sweep, C-Atomic `FileIO.close()`, & `_FDWrapReturnGuard` (`phase6_hygiene.py:60-760`):** Verified `_collect_returning_entries_on_stack` + `_rebind_returning_entries_in_child` (`os.dup2` onto child-private open file descriptions), `_sweep_dead_peer_pending_fds` via `(st_dev, st_ino)` / `readlink`, `io.FileIO(fd, closefd=True)` single-close idempotency under `c_return` interrupts, and zero false-positive unpins across tight loops and active `sys.settrace`.
- **`_ForkSafeIOPool` & Worker Drain Before Unwind (`data.py:121-271, 460-479, 13965-14093`):** Verified `_ForkSafeIOPool` replacing `ThreadPoolExecutor` (eliminating `_global_shutdown_lock` same-thread fork deadlocks) and `_on_enqueue` registration ensuring started workers are drained before `fill_host_buffers` unwinds on `submit()` return interrupts.
- **Atomic `_nonpool_rewind_state` Tuple Swap, `_needs_nonpool_rewind_locked`, `_consumed_pub_seq` Rollback Guard, & `_ReturnAbortGuard` (`data.py:1292-1384, 14868-14901, 15828-15869, 17910-18358, 19060-19155`):** Verified single-`STORE_ATTR` `(new_last_st, new_pend_list, False)` publication under `f_trace_opcodes=True`, zero-allocation reclaimed deque reference swap on rollback, peer-delivery preservation via `_consumed_pub_seq == my_pub_seq`, and synchronous retained-traceback cleanup via `_ReturnAbortGuard` + `_sweep_abandoned_return_guards()`.
- **Non-WR / WR Migration Fail-Closed Checks & `train_vos.py` Padded DDP Rank / Partial Resync Fixes (`data.py:10790-12445`, `train_vos.py:15925-16255`):** Verified fail-closed rejection on uncomputable `>100k` non-WR counts, WR source `probe_ldr.load_state_dict(state, validate_only=True)`, `_nonwr_default_epoch_end()` padded DDP rank counting, and `advance_nonpool_draws` consuming `reclaimed_indices` before advancing `_cursor` (`203/203` CPython AST + `symtable` pass; `100 passed, 30 skipped` across all 5 CPU pytest suites; `phase6_600s_gate.json --dry-run` `exit 0`; `scratch/audit_phase6_pass22.py` `exit 0`).


---

## Pass 23 — Blind Fixed-Point Audit of Walnut Phase-6 Port (`G18-A + G18-C + G19-B + G20-A`, `#1580`)

**Audit Metadata:**
- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind independent pass — appended before calling `read_board(since=1580)`).
- **Execution Discipline:** 100% CPU-ONLY (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`), strictly read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`.
- **Target SHA-256 Fingerprints & Line Counts (Verified Identical Start & End Against `#1580`):**
  - `src/second_opt/vos/phase6_hygiene.py`: `6d1b913301b7c16a8919c7548ba9d9a1321a968f8e481a131938f4addf75f5ae` (`1,633` lines)
  - `src/second_opt/vos/data.py`: `efee24dcc20a4c710a32a9c5a18fa5e796d8d2261d271af7b2eacbda0e3ca9cc` (`20,820` lines)
  - `src/second_opt/vos/train_vos.py`: `fc8739069834a85ddb083b87a7da9dd49854766d345571ba421ce293956ccd40` (`18,639` lines)
  - `tests/test_phase6_g18_g19_port.py`: `b99e5eb9f18b46a874969eb014729362c7cd3c335dc812663e1e77c72fc69e5e` (`17,728` lines)
- **Verification Suites Executed on CPU (`exit 0`):**
  - CPython 3.13.15 `ast.parse` + `symtable.symtable` across all `203` `.py` files (`PASS23_SYMTABLE_OK`).
  - `pytest tests/test_phase6_g18_g19_port.py tests/test_vos_scripts.py tests/test_opt_speedups.py tests/test_gen10b_train_vos_fixes.py tests/test_vos_data_and_metrics.py -k "not live_vos_cache and not cuda and not gpu and not triton" -q`: **`100 passed, 30 skipped, 0 failed`** (`test_phase6_g18_g19_port.py`: `29 passed, 2 skipped`).
  - `scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --dry-run`: **`exit 0`**.
  - Fresh adversarial CPU probe suite `/home/catid/.gemini/antigravity-cli/brain/816a4fe6-a591-431c-864c-29b31b08952b/scratch/audit_phase6_pass23.py`: **`ALL_PASS23_PROBES_VERIFIED_OK` (`exit 0`)**.
- **Pass-23 Verdict:** **`VERDICT: FAIL (0 P0 / 2 P1)`**

---

### 1. Re-Verification of Carbon Pass-22 Findings (`#1578`)

All Carbon Pass-22 findings (`P1 #1` and `P1 #2`) are **verified closed** on the Pass-23 tree (confirmed in `verify_pass22_closures()` of `scratch/audit_phase6_pass23.py` and `test_pass23_astra_and_carbon_pass22_all_remediations`):
1. **Pass-22 `P1 #1 (1a / 1b / 1c)` (`SharedManifestDomainCapPool` non-legacy `_consumer_reserved` release & `allow_consumer_reserve=False` on legacy restore) — CLOSED** (for initial legacy migration; see new Pass-23 `P1 #2` below for repeated `>100k` migration / peer-spec unwind):
   - `_release_nonlegacy_reserved_to_returned_locked(consumer_id)` (`data.py:8643-8680`), `allow_consumer_reserve: bool = True` in `_refund_draw_receipt` / `refund_draw` / `_drain_queues_locked` (`data.py:1221, 7953, 15449`), `allow_consumer_reserve=allow_cres_rst` in `_restore_loader_state_locked` (`data.py:16336-16341`), and `allow_consumer_reserve=(saved_manifest_quota_states is not None)` in `train_vos.py:15954` cleanly return unconsumed warmup and post-commit interrupted reservations back to `_returned_rows` on initial `<=100k` and `>100k` legacy restores.
2. **Pass-22 `P1 #2 (2a / 2b)` (Chronological `(b_min, s_pos)` `order_key` preservation across re-popped reservations & multi-receipt `state_dict_with_refunds`) — CLOSED:**
   - `draw_indices_with_receipt` (`data.py:7457, 7497-7501, 7571-7597`) preserves `orig_okey_res` and `leg_uid` on both uncommitted entries and committed receipt slots `entry[9]` / `entry[10]`, `_commit_draw_receipt` (`data.py:1134-1160`) stamps `auth_slot_ord` and `auth_leg_uid`, and `state_dict_with_refunds` (`data.py:9203-9260, 9326-9347`) orders multi-batch partial/shuffled receipts by `(b_min, s_pos, idx)` with group-local fallback for non-monotone manual permutations.

---

### 2. New Pass-23 Verified Bugs (`0 P0 / 2 P1`)

#### `[BUG P1 #1]` `AsyncVOSBatchPrefetcher.flush_gpu_queue` / `_drain_queues_locked` Staged-Slot Attribute Typo (`st.loader_state`), Behind-Cursor Hole Loss, GPU-Only Rewind Drop, and Interrupted Discard Receipt Leak
- **Location:** `src/second_opt/vos/data.py:15498-15501`, `15553`, `15667-15668`, `15830`, `15884-15894`, `16059-16096`
- **Severity:** **P1** (Silent training-clip resurrection or permanent clip loss across GPU/host flushes & checkpoints, plus permanent `SharedManifestDomainCapPool._uncommitted_entries` / `LongRecordingWindowSampler._uncommitted_draws` leak on interrupted discard flush; 100% deterministically reproduced on CPU in `probe_p1_1_flush_gpu_queue_bugs` of `scratch/audit_phase6_pass23.py`)
- **Control Flow & Exact Failure Modes:**
  1. **`1a` — `_drain_queues_locked` checks non-existent `st.loader_state` instead of `st.loader_state_after` on `_GPUStageSlot` (`data.py:15667-15668`, reproduced in `1a`):**
     - `_GPUStageSlot` (`data.py:14538`) defines `self.loader_state_after: dict[str, Any] | None = None` (populated at `data.py:17902` and `18349`, read at `18513`) and has **no** `loader_state` attribute anywhere in the codebase.
     - In Pass 23, `_drain_queues_locked` (`data.py:15667-15668`) added:
       ```python
       if dropped_last_state_out is not None and isinstance(getattr(st, "loader_state", None), dict):
           dropped_last_state_out.append((orig_st_ord, st.loader_state))
       ```
     - Because `getattr(st, "loader_state", None)` is always `None`, calling `pf.flush_gpu_queue(flush_host=False, rewind_to_consumed=False)` on an A2 / A2-v2 gated-aug prefetcher (`gate_aug_on_bwd=True` or `gate_aug_on_trunk_ready=True`, where H2D batches sit in `self._h2d_staged`) drops all staged slots (`dropped_g == 2`) while leaving `dropped_st_g == []` (or lagging at an older `_gpu_ready_q` cursor). `_nonpool_rewind_state` stays at `cursor=0` instead of `cursor=2`, silently resurrecting the discarded H2D batches on `pf.consumed_loader_state()` or any subsequent `flush_gpu_queue(rewind_to_consumed=True)`.
  2. **`1b` — `flush_gpu_queue(..., rewind_to_consumed=False)` wipes undelivered behind-cursor non-pool holes (`0 < hole_ord < _last_consumed_order_seq`, `data.py:15553, 15830, 16069-16076, 16091-16095`, reproduced in `1b`):**
     - Suppose Consumer A fails during `next_batch()` on row `0` (`ord=1`, never delivered) while Consumer B delivers row `1` (`ord=2`), leaving rows `2, 3` queued in `_ready_q` / `_gpu_ready_q`. Prior to flush, `pf.consumed_loader_state()` holds `cursor=2, reclaimed_indices=[0]` (via `_failed_nonpool_pending` / `_pending_rewind_nonpool`, while `self.loader._reclaimed_indices` is still empty).
     - Calling `pf.flush_gpu_queue(flush_host=True, rewind_to_consumed=False)` to discard queued `[2, 3]` runs `_drain_queues_locked(..., mark_rewind_needed=False)` — clearing `self._failed_nonpool_pending` (`L15553, L15830`) without recording `[0]` — and then overwrites `self._nonpool_rewind_state = (post_disc_st, [], False)` (`L16094`) from `self.loader.state_dict()` (`cursor=4, reclaimed_indices=[]`). Likewise, `flush_gpu_queue(flush_host=False, rewind_to_consumed=False)` (`L16069-16076`) overwrites `_nonpool_rewind_state = (post_st_g, [], False)` from worker-prefetched `best_st` (`reclaimed_indices=[]`), wiping any `cur_last_st["reclaimed_indices"]` and `_pending_rewind_nonpool` holes. Undelivered clip `0` is permanently lost from both `consumed_loader_state()` and `self.loader.next_indices()`.
  3. **`1c` — `flush_gpu_queue(flush_host=False, rewind_to_consumed=True)` on non-pool prefetchers permanently drops all `_gpu_ready_q` and `_h2d_staged` batches (`data.py:15482, 15554-15696, 16059-16077`, reproduced in `1c`):**
     - With `flush_host=False, rewind_to_consumed=True`, pool-backed prefetchers refund dropped `_gpu_ready_q` / `_h2d_staged` receipts into `pool._consumer_reserved` (`0` clips lost). On non-pool prefetchers, `_drain_queues_locked(flush_host=False, refund_receipts=True, mark_rewind_needed=True)` pops all `_gpu_ready_q` / `_h2d_staged` batches (`dr == 2`), `_note_recl_np_locked` (`L15482`) ignores `s_ord > _last_consumed_order_seq`, and `_nonpool_rewind_needed` (`L15554, L15578, L15831`) is never set when `flush_host=False`. The next `pf.next_batch()` pulls directly from host `_ready_q` (`row 2`), permanently skipping rows `0` and `1` despite `rewind_to_consumed=True`.
  4. **`1d` — Interrupted `_commit_draw_receipt(dropped_receipts)` during `flush_gpu_queue(..., rewind_to_consumed=False)` permanently strands uncommitted pool/LW entries (`data.py:15498-15501, 15884-15894`, reproduced in `1d`):**
     - `_drain_queues_locked` only registers `stale_box` in `self._inflight_stale_receipts` when `refund_receipts=True` (`L15498`). When `refund_receipts=False, commit_discarded_receipts=True`, all slot/queue receipts are detached (`slot.draw_receipt = None`) into local `dropped_receipts`. If `_commit_draw_receipt(dropped_receipts)` (`L15885`) raises (`KeyboardInterrupt` / `MemoryError`), `_commit_draw_receipt` rolls back its transaction and `dropped_receipts` vanishes with zero custody in `_inflight_stale_receipts` or `_orphaned_refund_receipts`, leaving `pool._uncommitted_entries` (`3` stranded entries) permanently leaked even after `pf.close()`.
- **Minimal Fix:**
  1. At `data.py:15667-15680`, read `st.loader_state_after` (not `st.loader_state`) into `dropped_last_state_out` and clear `st.loader_state_after = None` when freeing the stage slot.
  2. In `flush_gpu_queue` (`data.py:16059-16096`):
     - For `rewind_to_consumed=False` (`flush_host=True` and `flush_host=False`): before clearing `_failed_nonpool_pending` / `_pending_rewind_nonpool` or overwriting `_nonpool_rewind_state`, collect all earlier behind-cursor holes (`0 < s_ord <= _last_consumed_order_seq` from `cur_last_st["reclaimed_indices"]`, `_pending_rewind_nonpool`, and `_failed_nonpool_pending`), prepend them into `self.loader` (via `load_state_dict` when `flush_host=True`, or keep them in `post_st_g["reclaimed_indices"]` / `_pending_rewind_nonpool` when `flush_host=False`), and advance `_last_consumed_order_seq` monotonically.
     - For `flush_host=False, rewind_to_consumed=True` on non-pool prefetchers: collect ALL dropped `_gpu_ready_q` (`m0[3]`) and `_h2d_staged` (`st.sub_slots`) sub-slots (regardless of `s_ord > _last_consumed_order_seq`) and prepend them in `s_ord` order onto `self.loader._reclaimed_indices` / `self.loader._reclaimed_origins` (so GPU-dropped batches are re-delivered ahead of host `_ready_q` batches without dropping host `_ready_q`).
  3. For `commit_discarded_receipts=True` in `_drain_queues_locked` (`data.py:15498-15524, 15884-15894`): track a dedicated discard-commit custody box (e.g. `_orphaned_commit_receipts` or tagged stale box) so an interrupted `_commit_draw_receipt(dropped_receipts)` retains `dropped_receipts` for settlement on the next drain / `close()` and remains visible to `pending_unconsumed_receipts_locked()`.

---

#### `[BUG P1 #2]` `SharedManifestDomainCapPool.apply_legacy_consumed_counts` & `_unwind_legacy_loader_locked` Double-Park Returned Rows Alongside `_legacy_skip_ranges`, Re-Training Consumed Clips and Skipping Unseen Clips
- **Location:** `src/second_opt/vos/data.py:8551-8572`, `8853-8854`
- **Severity:** **P1** (Deterministic re-training of already-consumed clips and permanent skipping of unseen epoch clips on repeated `>100k` legacy restore after stage-switch `flush_gpu_queue()`, post-commit interrupt, or peer co-consumer warmup; 100% deterministically reproduced on CPU in `probe_p1_2_legacy_counts_double_park_bugs` of `scratch/audit_phase6_pass23.py`)
- **Control Flow & Exact Failure Modes:**
  1. **`2a` — Reversed `_unwind_legacy_loader_locked` vs `_release_nonlegacy_reserved_to_returned_locked` call order in `apply_legacy_consumed_counts` (`data.py:8853-8854`, reproduced in `2a-multi` and `2a-single`):**
     - In `apply_legacy_consumed_rows` (`data.py:8694-8697`), `self._release_nonlegacy_reserved_to_returned_locked(consumer_id)` runs **before** `_unwind_legacy_loader_locked`.
     - In `apply_legacy_consumed_counts` (`data.py:8853-8854`), the two calls were placed in the **opposite order**:
       ```python
       self._unwind_legacy_loader_locked(loader_key, consumer_id=consumer_id)
       self._release_nonlegacy_reserved_to_returned_locked(consumer_id)
       ```
     - After an initial `>100k` legacy restore (`cursor = 100,002`), if `pfa` warms up 2 slots (`[100002, 100003]`) and parks them into `_consumer_reserved[0]` (`leg_uid=None`, e.g. via stage-transition `flush_gpu_queue()` in multi-consumer mode or a post-commit interrupt in single-consumer mode), a subsequent `pfa.restore_loader_state({"epoch": 0, "cursor": 100_002, "delegated_to_shared_pool": False})` executes:
       1. `_unwind_legacy_loader_locked` (`L8853`) sees `cres_cnt_i > 0` (`has_live_spec_i = True` at `L8551-8555`), rewinds `_slot_cursor[0]` to `0`, and puts `peer_ivs_i = [(100002, 100004)]` (or `[(100002, 100006)]` when `_ready_q` also drained `[100004, 100005]` into `_returned_rows[0]`) into `self._legacy_skip_ranges[0]` **without** cancelling `_returned_rows[0]`.
       2. `_release_nonlegacy_reserved_to_returned_locked(0)` (`L8854`) then pushes `[100002, 100003]` into `self._returned_rows[0]` without removing `(100002, 100004)` from `self._legacy_skip_ranges[0]`.
       3. `apply_legacy_consumed_counts` (`L8942-8948`, `issued_i = 100,002`) pops `[100002, 100003]` (or `[100002..100005]`) from `_returned_rows[0]`, decrementing `rem_adv` to `100,000` (or `99,998`) and stopping `_slot_cursor[0]` at `100,000` (or `99,998`) while `_legacy_skip_ranges[0]` remains active — re-training already-consumed `[100000, 100001]` (`[99998..100001]`) and permanently skipping unseen `[100002, 100003]` (`[100002..100005]`).
  2. **`2b` — `_unwind_legacy_loader_locked` fails to cancel already-returned `dq_u` rows out of `peer_ivs_i` when a peer co-consumer holds a live speculative draw (`data.py:8551-8572`, reproduced in `2b-peer-spec`):**
     - Even when `_consumer_reserved` is completely empty (`pfa` refunded `[100002]` directly into `_returned_rows[0]` via `allow_consumer_reserve=False`), if peer `lb` holds an uncommitted draw `[100003]` (`has_live_spec_i == True`), `_unwind_legacy_loader_locked` (`data.py:8560-8572`) appends the entire `peer_ivs_i = [(100002, 100004)]` into `_legacy_skip_ranges[0]` while leaving `100002` in `_returned_rows[0]`, causing `apply_legacy_consumed_counts` to stop at `_slot_cursor[0] = 100,001` (re-training `100001` and skipping `100002`).
- **Minimal Fix:**
  1. At `src/second_opt/vos/data.py:8853-8854`, call `self._release_nonlegacy_reserved_to_returned_locked(consumer_id)` **before** `self._unwind_legacy_loader_locked(loader_key, consumer_id=consumer_id)` (matching `apply_legacy_consumed_rows` at `L8694-8697`).
  2. In `_unwind_legacy_loader_locked` (`src/second_opt/vos/data.py:8556-8572`), even when `has_live_spec_i` is `True`, if `dq_u` (`self._returned_rows[i]`) is non-empty and `(len(dq_u) + cres_cnt_i) > need_parked_i`, cancel any `peer_ivs_i` cursor positions whose row `r_p` is already parked in `dq_u` (removing `r_p` from `dq_u` and diffing `[c_p, c_p + 1)` out of `peer_ivs_i`) before appending the remaining live-peer intervals to `kept_ivs_i`.

---

### 3. Pass-23 Components Audited & Verified Clean

- **CPython 3.13 `sys.monitoring` Return-Unwind Guards & Child Fork Pruning (`phase6_hygiene.py:74-173`, `926-995`; `data.py:7390-7664`, `10662-10699`, `12881-12991`, `19248-20456`):** Verified tool ID registration (`5..1`), local `PY_START | PY_RETURN` + global `PY_UNWIND`, nested/recursive guarded frames (`advance_nonpool_draws -> next_indices`, `next_indices -> draw_indices_with_receipt`), frame-retaining `sys.settrace` observers (zero false rollbacks), retained-traceback `event == "return"` aborts (synchronous settlement on both same-site and cross-thread retries), and `os.fork()` inside a guarded return (`_prune_return_unwind_after_fork_child()`).
- **`ShardFDLRUPool` `FileIO.__new__` Pre-Binding, Raw-FD `_close_entry_once`, & `bytes` / `O_CLOEXEC` Fork Rebind (`phase6_hygiene.py:175-435, 795-924`):** Verified zero-race dead-peer `p_ent` closure in forked children without touching independent openers of the same inode, `entry.closed` preservation on interrupted raw-FD `_close_entry_once`, and `bytes` path + `O_CLOEXEC` preservation across wrapper-return forks.
- **`_next_indices_nonpool_core` O(1)/O(B) Reclaimed Drain, `_publish_consumed_state_locked` Copy-on-Write, `_ForkSafeIOPool`, `LongRecordingWindowSampler._lw_seq`, `_refunded_uncomm_meta`, `advance_nonpool_draws`, `>100k` Truncated-Epoch Fail-Closed Check, & `_run_aug_on_staged` Ring-Slot Recovery (`data.py:121-295, 2500-2620, 3120-3280, 7950-8140, 10719-10774, 12360-12450, 13470-13670, 15332-15399, 18563-18593`):** Verified all 26 Pass-23 hardening changes and CPU regression suites (`100 passed, 30 skipped`).


---

## Pass 24 — Blind Fixed-Point Audit of Walnut Phase-6 Port (`G18-A + G18-C + G19-B + G20-A`, `#1583`)

**Audit Metadata:**
- **Auditor:** `@carbon-bug-check` (`gemini-4-carbon-high`, strictly blind independent pass — appended before calling `read_board(since=1583)`).
- **Execution Discipline:** 100% CPU-ONLY (`CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`), strictly read-only on `src/`, `scripts/`, `tests/`, `data/`, `results_vos/specs/`.
- **Target SHA-256 Fingerprints & Line Counts (Verified Identical Start & End Against `#1583`):**
  - `src/second_opt/vos/phase6_hygiene.py`: `ca816161a57d67b3163e012d1345563c7b58e8504bf7ff41484b0ea6de85faf6` (`1,734` lines)
  - `src/second_opt/vos/data.py`: `a899978389e22fb46ae20ec597bbb67bf479549cdeec943dd72530edcc347687` (`21,478` lines)
  - `src/second_opt/vos/train_vos.py`: `fc8739069834a85ddb083b87a7da9dd49854766d345571ba421ce293956ccd40` (`18,639` lines)
  - `tests/test_phase6_g18_g19_port.py`: `ecc1c403480d237311b191d53cd59a10d4ca804f0d95769fc1d564e1ce6dbfd9` (`18,707` lines)
- **Verification Suites Executed on CPU (`exit 0`):**
  - CPython 3.13.15 `ast.parse` + `symtable.symtable` across all `203` `.py` files (`PASS24_SYMTABLE_OK`).
  - `pytest tests/test_phase6_g18_g19_port.py tests/test_vos_scripts.py tests/test_opt_speedups.py tests/test_gen10b_train_vos_fixes.py tests/test_vos_data_and_metrics.py -k "not live_vos_cache and not cuda and not gpu and not triton" -q`: **`101 passed, 30 skipped, 0 failed`** (`test_phase6_g18_g19_port.py`: `30 passed, 2 skipped`).
  - `scripts/run_vos_study.py --phase custom --spec-file results_vos/specs/phase6_600s_gate.json --dry-run`: **`exit 0`**.
  - Fresh adversarial CPU probe & differential fuzz suite `/home/catid/.gemini/antigravity-cli/brain/816a4fe6-a591-431c-864c-29b31b08952b/scratch/audit_phase6_pass24.py`: **`ALL_PASS24_PROBES_VERIFIED_OK` (`exit 0`)**.
- **Pass-24 Verdict:** **`VERDICT: FAIL (0 P0 / 2 P1)`**

---

### 1. Re-Verification of Carbon Pass-23 Findings (`#1581`)

All Carbon Pass-23 findings (`P1 #1` `1a/1b/1c/1d` and `P1 #2` `2a/2b`) are **verified 100% closed** on the Pass-24 tree (confirmed in `verify_pass23_closures()` of `scratch/audit_phase6_pass24.py` and `test_pass24_astra_and_carbon_pass23_all_remediations`):
1. **Pass-23 `P1 #1 (1a / 1b / 1c / 1d)` (`AsyncVOSBatchPrefetcher.flush_gpu_queue` & `_drain_queues_locked`) — CLOSED:**
   - `1a`: `_drain_queues_locked` (`data.py:16210, 16219-16220, 16230, 16240`) reads & clears `st.loader_state_after` (restoring on `BaseException`).
   - `1b`: `flush_gpu_queue(..., rewind_to_consumed=False)` (`data.py:16668-16705`) preserves behind-cursor failed holes across both `flush_host=True` (prepending onto `self.loader` before snapshotting `post_disc_st`) and `flush_host=False` (retaining `cur_pend_g` and latching rewind when `cur_pend_g` or `_failed_nonpool_pending` is non-empty).
   - `1c`: `_drain_queues_locked` (`data.py:16399-16401`) latches `self._nonpool_rewind_needed = True` when `not flush_host`, `is_nonpool_d`, `eff_mark_rewind`, and `(dropped > 0 or bool(recl_np_pairs))`, rewinding cleanly on `next_batch()` instead of skipping dropped GPU/H2D batches.
   - `1d`: `_pending_discard_commit_boxes` (`data.py:901-910, 15418, 16025-16058, 16411-16476, 16486-16497`) preserves custody of `dropped_receipts` across interrupted `_commit_draw_receipt` calls and settles them on retry, `pending_unconsumed_receipts_locked()`, `close()`, and child fork reset.
2. **Pass-23 `P1 #2 (2a / 2b)` (`SharedManifestDomainCapPool.apply_legacy_consumed_counts` & `_unwind_legacy_loader_locked`) — CLOSED:**
   - `2a`: `apply_legacy_consumed_counts` (`data.py:9218-9219`) calls `self._release_nonlegacy_reserved_to_returned_locked(consumer_id)` **before** `self._unwind_legacy_loader_locked(loader_key, consumer_id=consumer_id)`.
   - `2b`: `_unwind_legacy_loader_locked` (`data.py:8905-8930`) cancels peer-interval positions already parked in `_returned_rows[i]` (`(len(dq_u) + cres_cnt_i) > need_parked_i`) even when a co-consumer holds live speculative draws (`has_live_spec_i == True`), keeping only uncancelled live-peer intervals in `_legacy_skip_ranges[i]`.

---

### 2. New Pass-24 Verified Bugs (`0 P0 / 2 P1`)

#### `[BUG P1 #1]` `LongRecordingWindowSampler.sample_window` Return-Unwind & Exception Rollback Omits `committed=(not tracked_prefetch)` and `fork_rollback=True`, Silently Leaking Domain Caps & Dropping WR Queue Entries
- **Location:** `src/second_opt/vos/data.py:3278-3299`, `3430`, `3564` (and `_RollbackOnInitMeta.__call__` at `data.py:11049`)
- **Severity:** **P1** (100% silent no-op rollback on `LongRecordingWindowSampler` whenever `tracked_prefetch=False` — the default for direct `sample_window()` and direct `fill_host_buffers()` — permanently leaking standalone `_domain_draws` caps, dropping WR `_domain_entry_queues` entries, omitting `draw_seq` from `_refunded_postcommit_dseqs`, and leaking dead-thread draws / consumer IDs across peer `os.fork()`; deterministically reproduced on CPU in `probe_pass24_bugs` of `scratch/audit_phase6_pass24.py`)
- **Control Flow & Exact Failure Modes:**
  1. **`1a` — `self.refund_lw_draw(...)` at `data.py:3298` omits `committed=(not tracked_prefetch)` (and `data.py:3296` omits `draw_seq_r` when `not tracked_prefetch`), turning rollback into a silent no-op (reproduced in `1a-spread`, `1a-reapp`, and `1a-fill_host_buffers`):**
     - In `sample_window` (`data.py:3345-3348` for `"reapp_matched"` and `3494-3497` for `"spread"`/`"contiguous"`), `self._lw_seq += 1` always assigns a positive `lw_seq >= 1`, and **only** inserts into `self._uncommitted_lw_entries[lw_seq]` when `tracked_prefetch=True`.
     - Pass 24 added `@register_return_guarded` + `arm_return_unwind(code_sw, _rb_reapp_ret / _rb_std_ret)` (`data.py:3245, 3430, 3564`), delegating return-event and mid-window exception rollback (`L3364, L3435, L3512, L3569`) to `_rollback_consumed_draw` (`data.py:3278-3299`):
       ```python
       if self._shared_quota_pool is not None and dom_ai_r >= 0:
           self._shared_quota_pool.refund_draw(
               dom_ai_r, -1, used_c_r,
               committed=(not tracked_prefetch),
               consumer_id=consumer_id,
               draw_seq=(int(draw_seq_r) if (tracked_prefetch and int(draw_seq_r) >= 0) else None),
           )
       self.refund_lw_draw(dom_k, entry_pos_r, used_c_r, lw_seq=lw_seq_r)
       ```
     - Because `self.refund_lw_draw` defaults to `committed: bool = False` (`data.py:2705`), when `tracked_prefetch=False` (default!), `refund_lw_draw` executes `if self._uncommitted_lw_entries.pop(lw_seq_int, None) is None: return` (`data.py:2720`) and **returns immediately without refunding**:
       - Standalone `self._domain_draws[dom_k]` remains permanently incremented (`1` instead of `0` across both `"spread"`/`"contiguous"` and `"reapp_matched"`),
       - `entry_pos_r` is **never** restored to `self._domain_entry_queues[dom_k]` (`len == 3` instead of `4` for both standalone and `shared_quota_pool`-backed samplers),
       - Even inside `DistributedVOSLoader.fill_host_buffers(..., draw_receipt=None)` (`data.py:14234-14242, 14345-14356`, where `is_comm_b=True -> tracked_prefetch=False`), `_rollback_consumed_draw` first pops `lw_box` (`receipt_out.pop()` at `L3288`) before failing to refund `self`, so `fill_host_buffers`'s outer rollback sees `lw_box == []` and cannot recover the leaked LW cap or WR entry either,
       - And at `data.py:3296`, passing `draw_seq=None` when `not tracked_prefetch` skips recording `draw_seq_r` in `SharedManifestDomainCapPool._refunded_postcommit_dseqs`.
  2. **`1b` — Missing `fork_rollback=True` on `arm_return_unwind` in `sample_window` (`data.py:3430, 3564`) and `_RollbackOnInitMeta.__call__` (`data.py:11049`, reproduced in `1b-peer-fork`):**
     - Unlike `draw_indices_with_receipt`, `draw_indices`, `next_indices_with_receipt`, `_next_indices_nonpool_with_origins`, and `next_indices` (`data.py:7965, 7992, 13111, 13242, 13367, 13416, 13499`), `sample_window` (`data.py:3430, 3564`) and `_RollbackOnInitMeta.__call__` (`data.py:11049`) call `arm_return_unwind(...)` without `fork_rollback=True`.
     - If a peer thread calls `os.fork()` while another thread is at the return boundary of `sample_window(...)` (or `DistributedVOSLoader(...)`), `_prune_return_unwind_after_fork_child()` (`phase6_hygiene.py:234-237`) discards the dead thread's armed callback instead of queuing it for `run_dead_thread_fork_rollbacks_after_fork_child()`, leaking `pool._drawn == [1]` and `wr_q_len == 3` (or burning the dead thread's `_pool_consumer_id`) in the forked child.
- **Minimal Fix:**
  1. In `_rollback_consumed_draw` (`src/second_opt/vos/data.py:3290-3299`), pass `draw_seq=(int(draw_seq_r) if int(draw_seq_r) >= 0 else None)` to `self._shared_quota_pool.refund_draw(...)` and pass `committed=(not tracked_prefetch)` to `self.refund_lw_draw(dom_k, entry_pos_r, used_c_r, lw_seq=lw_seq_r, committed=(not tracked_prefetch))`.
  2. Pass `fork_rollback=True` at `src/second_opt/vos/data.py:3430`, `3564`, and `11049`.

---

#### `[BUG P1 #2]` `phase6_hygiene._mon_on_return` Pops `_MON_ARMED` Before Storing `_MON_RETURNING`, Losing Return-Unwind Rollback on Interrupt/OOM Inside `_mon_on_return`
- **Location:** `src/second_opt/vos/phase6_hygiene.py:98-133`
- **Severity:** **P1** (Permanent loss of return-unwind rollback — skipping undelivered batches, leaking `SharedManifestDomainCapPool` quota, advancing `next_batch()` consumed state on undelivered batches, or leaking `ShardFDLRUPool` FD pins — whenever `MemoryError` / `KeyboardInterrupt` hits inside `_mon_on_return` after popping `_MON_ARMED`, or if a non-weakref callable hits `except TypeError:`; deterministically reproduced on CPU in `probe_pass24_bugs` of `scratch/audit_phase6_pass24.py`)
- **Control Flow & Exact Trigger:**
  - In Pass 24, `_mon_on_return` (`phase6_hygiene.py:98-125`) was rewritten to transfer `(tid, code, fid)` from `_MON_ARMED` into `_MON_RETURNING`:
    ```python
    item = _MON_ARMED.pop((tid, code, fid), None)
    if item is not None:
        cb, _fork_rb = item
        key = (tid, code)
        off_i = int(offset)
        try:
            def _evict_ret(...): ...
            wref_cb: Any = weakref.ref(cb, _evict_ret)
        except TypeError:
            wref_cb = None
        if wref_cb is not None:
            d_ret = _MON_RETURNING.get(key)
            if d_ret is None:
                _MON_RETURNING[key] = {fid: (off_i, wref_cb)}
            else:
                d_ret[fid] = (off_i, wref_cb)
    ```
  - Line `101` removes `(tid, code, fid)` from `_MON_ARMED` **before** allocating the `_evict_ret` closure, `weakref.ref(cb, _evict_ret)`, and `{fid: (off_i, wref_cb)}` dict entry (`L107-124`).
  - If `MemoryError` or `KeyboardInterrupt` fires anywhere in `L102-124` (reproduced on `ld.next_indices()` in `P1 #2` of `scratch/audit_phase6_pass24.py`), CPython aborts `PY_RETURN` and immediately fires `PY_UNWIND` (`_mon_on_unwind` at `L135-153`). Because `_MON_ARMED` was already popped at `L101` and `_MON_RETURNING` was never populated, `_mon_on_unwind` finds neither entry and returns without invoking `cb()` — permanently skipping undelivered rows `[0, 1]` (`retry_next == [2, 3]`, `pool._drawn == [4]` instead of `[2]`). (Additionally, if `cb` is not weakref-able at `L117-118`, `wref_cb = None` silently drops `cb` instead of keeping a fallback getter.)
- **Minimal Fix:**
  - In `_mon_on_return` (`src/second_opt/vos/phase6_hygiene.py:101-125`), read `item = _MON_ARMED.get((tid, code, fid))` without popping first; build `(off_i, wref_cb)` (falling back on `TypeError` to `lambda _c=cb: _c` so non-weakref callables remain protected while `_mon_on_unwind` pops `fid`), store `fid` into `_MON_RETURNING[key]`, and **only then** call `_MON_ARMED.pop((tid, code, fid), None)`.

---

### 3. Pass-24 Components Audited & Verified Clean

- **`sys.monitoring` Tool-ID Fallback `(5, 4, 3, 2, 1, 0)` & Weakref Eviction (`phase6_hygiene.py:80-260`):** Verified zero closure retention after normal returns (`len(_MON_RETURNING) == 0`), compatibility with `PY_RETURN` observers across tool IDs `0..5` and `sys.settrace`/`sys.setprofile`, and fresh-interpreter fallback onto `DEBUGGER_ID = 0` when IDs `1..5` are pre-occupied.
- **C-Atomic `FileIO.__new__` + `fcntl.F_SETFL` & PEP 446 Inheritability (`phase6_hygiene.py:324-334, 562-596, 897-931`):** Verified `O_RDONLY | O_NONBLOCK` (`with` and `without` `O_CLOEXEC`) opens C-atomically via `FileIO.__init__` + `fcntl.F_SETFL` with PEP 446 `inheritable == False` and exact child `os.dup2(..., inheritable=want_inheritable)` preservation across `str` and `bytes` paths.
- **`_SeqIntervalSet`, `_pending_failed_refunds` / `_pending_failed_lw_refunds`, `_np_state_gen` Concurrent Rollback, `_ForkSafeIOPool.submit`, `advance_nonpool_draws` Non-WR/WR Alignment, & Per-Entry `state_dict_with_refunds` Ownership (`data.py:72-186, 361-399, 1364-1560, 2590-2855, 7117-7131, 9542-9745, 9980-10995, 11075-11158, 12977-13518, 21067-21104`):** Differential-fuzzed `_SeqIntervalSet` across `10,000` random `add`/`discard`/`invalidate_up_to`/`clone` operations against `set[int]` (`0` mismatches) and verified all `101 passed, 30 skipped` CPU tests + `phase6_600s_gate.json --dry-run`.
