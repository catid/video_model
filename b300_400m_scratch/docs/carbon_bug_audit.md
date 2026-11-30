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
