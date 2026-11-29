# Gen 7 Implementation Blueprint — 400M From-Scratch sVOS Campaign (`8× NVIDIA B300`)

**Author:** `arch-critic` (`#552`)  
**Status:** Builder-ready specification (CPU-verified against live `src/` & `scripts/` post-`#551`)  
**Compliance:** 100% from-scratch ([AGENTS.md](file:///home/catid/second/external/autolabel_video/AGENTS.md)) — strictly zero SAM 2.1 weights/teachers, zero DINOv3, zero Ego4D/EPIC-KITCHENS/AVA/HACS.  
**Inputs Synthesized:** [gen7_frontier_video_archs.md](file:///home/catid/second/docs/gen7_frontier_video_archs.md) (`#524`), [gen7_recipe_spec.md](file:///home/catid/second/docs/gen7_recipe_spec.md) (`#527`), [gen7_optimizer_spec.md](file:///home/catid/second/docs/gen7_optimizer_spec.md) (`#528`), Gen 6B `120 s` forensics (`#533`, `#537`), and Gen 6C Pre-Flight landings (`#538–#551`).

---

## 1. Executive Summary: Live Foundation vs Net-New Gen 7 Deltas

### 1.1 Already Landed in `#538–#551` (Do NOT Rebuild!)
| Component | Live File(s) | Verified Status |
|---|---|---|
| Fused Triton `MFBank` + `DRM` + `AnchorCV2` + `Local4D` + `Sobel` + `ConvexUp2x` + BF16 autocast & `channels_last` `dw` stride fix | [corr_kernels.py](file:///home/catid/second/src/second_opt/vos/corr_kernels.py) | Landed (`#549–#551`): `corrgdn2_v3` `228.1 ms, 54.3 GB`; `corr4d_v3 (no-PR)` `220.8 ms, 54.7 GB` |
| `FrameChunkGatedDeltaNet2` (`GDN2`, `5.22 ms @ 512²`) + lean `corrgdn2_v2_2048_l8` (`203.0 ms @ 512²`) | [gdn2.py](file:///home/catid/second/src/second_opt/vos/gdn2.py), [models.py](file:///home/catid/second/src/second_opt/vos/models.py) | Landed (`#546`) |
| `FP8Config.min_in_features` (`--fp8-min-features 1024`) | [fp8_linear.py](file:///home/catid/second/src/second_opt/vos/fp8_linear.py), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2318-L2362) | Landed (`#538`, `#551`): `corrdelta_v4` `-22 ms` -> `206.6 ms, 42.5 GB` (`48` FP8 / `32` BF16) |
| Fixed boundary-band `PointRendHead` + `gt_vis==1` FocalBCE+SoftDice loss | [models.py](file:///home/catid/second/src/second_opt/vos/models.py), [metrics.py](file:///home/catid/second/src/second_opt/vos/metrics.py) | Landed (`#538`, `#548`), currently gated in `gen6c_tune` (`t6c_8`) |
| Exact log-space Forward-Backward `HMM-Bayes` (`--eval-hmm-bayes`) | [metrics.py](file:///home/catid/second/src/second_opt/vos/metrics.py), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L973-L1003) | Landed (`#538`), currently gated in `gen6c_tune` |
| `MARS-α` (`nesterov_alpha`), `scale_mode="mup_okls_anchored"`, `AOL+PE-6` (`ns_precond="aol"`), partial Gen 7 exclude/LR-scale tokens | [common.py](file:///home/catid/second/src/second_opt/optimizers/common.py), [muon.py](file:///home/catid/second/src/second_opt/optimizers/muon.py), [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py) | Landed (`#539`), gated in `gen6c_tune` |

### 1.2 Highest Bang-for-Buck Gen 7 Rollout Priority (Build Order)
1. **Priority 1 — `GDN2-M3` (Mamba-3 Trapezoidal + Complex RoPE-trick + MIMO-2 in [gdn2.py](file:///home/catid/second/src/second_opt/vos/gdn2.py)):** ~60 LOC, `+0.2 ms`, `+0.36M` aux. Immediately upgrades the lean `corrgdn2_m3_v2_2048_l8` fast flagship (`~203 ms @ 512²`) AND serves as the recurrent engine for `Gen7-A`, `Gen7-C`, and `Gen7-D`. Highest ROI per engineering hour.
2. **Priority 2 — `Gen7-B CorrYaad-ETTT-2048` (MIRAS-Yaad Dual-Bank Huber Fast-Weight MLP + `ETTT` Fisher-Anchored `NS_3`):** Pure BF16 GEMMs (`W_RAM ‖ W_DRM`, `4` heads × `d_h=256`, zero custom CUDA required for v1, `+16 ms` vs `v2_nos8`), replaces separate `MFBank`+`Cutie-DRM` with test-time-trained persistent target/distractor memory. Highest ceiling on `SA-V`, `LVOS`, and `reapJ`.
3. **Priority 3 — `Gen7-C DeltaTok-v5-Active` (`16×16` + `12.5%` Sparse Active `32×32` Tokens + `L_sal` + `--fp8-min-features 1024` + `mup_okls_anchored`):** Fixes `CorrDelta`'s `-3.6 SA-V / -12.8 aot` small-object blur while preserving `~44 GiB` (`T=8`) / `~74 GiB` (`T=16 mbs=4`) and **`4,050+` steps / `600 s`**.
4. **Priority 4 — `DeVOS` 4-pt Deformable Skip (`+0.80M, +2.2 ms`) + `Gen7-A IterCorr-2Pass` (`+1.15M, +20 ms`, weight-tied `blocks[6..7]` + `L_unc`):** Gate `DeVOS` standalone BEFORE stacking `IterCorr-2Pass` so we know exact iso-time ROI (`+2.2 ms` vs `+22 ms`).
5. **Priority 5 — `R7-1` `Synthetic-T16` 3-Stage Curriculum + `Gen7-D CorrNSA-T16-1792` (`1792×12`, zero dense FA) + `SAM2Long-v2`:** Unlocked in Gen 7B Wave 2 once `T=8` winners are proven. Zero shard rebuild (`T=16` stitched on-GPU from `2× T=8` shards, `mbs=4` fits natively in `74–92 GiB` on `268.6 GiB` B300!).

> **Permanent Gen 5B/6B Locks:** (a) **NEVER** enable `FlowGuidedS8AnchorCorr` (`use_s8_anchor_corr=False` locked permanently: `-1.79 pp / +8.4 ms` regression); (b) keep `use_pointrend: bool` cleanly toggleable across all Gen 7 presets and default its value to the `gen6c_tune` (`t6c_8`) gate winner.

---

## 2. Disjoint File Ownership & Public Interface Contracts (4 Builders in Parallel)

All 4 builders edit **strictly disjoint files** with zero merge conflicts. Shared cross-file contracts are locked below.

| Builder | Hardware | Owned Files (Exclusive Write Ownership) | Must NOT Edit |
|---|---|---|---|
| **`mixer-researcher`** | GPU 0 | [gdn2.py](file:///home/catid/second/src/second_opt/vos/gdn2.py), NEW `src/second_opt/vos/vos_nsa.py`, [fp8_linear.py](file:///home/catid/second/src/second_opt/vos/fp8_linear.py), [test_vos_kernels.py](file:///home/catid/second/tests/test_vos_kernels.py) | `models.py`, `optimizers/*`, `data.py`, `metrics.py`, `train_vos.py`, `scripts/*` |
| **`vos-arch-researcher`** | GPU 1 | [models.py](file:///home/catid/second/src/second_opt/vos/models.py), [test_vos_models.py](file:///home/catid/second/tests/test_vos_models.py) | `gdn2.py`, `vos_nsa.py`, `fp8_linear.py`, `optimizers/*`, `data.py`, `metrics.py`, `train_vos.py`, `scripts/*` |
| **`opt-explore`** | GPU 2 | [common.py](file:///home/catid/second/src/second_opt/optimizers/common.py), [muon.py](file:///home/catid/second/src/second_opt/optimizers/muon.py), [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py), [__init__.py](file:///home/catid/second/src/second_opt/optimizers/__init__.py), NEW `tests/test_gen7_optimizers.py` | `src/second_opt/vos/*`, `scripts/*` |
| **`vos-scout`** | CPU-only | [data.py](file:///home/catid/second/src/second_opt/vos/data.py), [metrics.py](file:///home/catid/second/src/second_opt/vos/metrics.py), [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py), [run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py), [plot_vos_results.py](file:///home/catid/second/scripts/plot_vos_results.py), [test_vos_data_and_metrics.py](file:///home/catid/second/tests/test_vos_data_and_metrics.py), [test_vos_scripts.py](file:///home/catid/second/tests/test_vos_scripts.py) | `models.py`, `gdn2.py`, `vos_nsa.py`, `fp8_linear.py`, `optimizers/*` |

---

### 2.1 `mixer-researcher` Contract (GPU 0)

1. **`src/second_opt/vos/gdn2.py` — `GDN2-M3` Upgrade (`FrameChunkGatedDeltaNet2`)**
   - Backward-compatible kwargs added to `FrameChunkGatedDeltaNet2.__init__`:
     ```python
     class FrameChunkGatedDeltaNet2(nn.Module):
         def __init__(
             self,
             d_model: int,
             *,
             ...,  # keep ALL existing kwargs/defaults unchanged!
             m3_trapezoidal: bool = False,    # learnable tau_proj -> lambda_t in [0.1, 0.9]
             m3_complex_rope: bool = False,   # low-rank theta_proj (r=8) -> data-dep RoPE phase rotation on Q/K
             m3_mimo_rank: int = 1,           # 1 = standard GDN2; 2 = rank-2 MIMO state update (mimo_proj)
         ) -> None: ...
     ```
   - **Exact parameter naming & tagging inside `gdn2_param_group_tags(prefix)`:**
     - `wq, wk, wv, wo` -> `"matrix_params"` (Tier-1 OKLS + `MXFP8`).
     - `tau_proj.weight/bias`, `theta_proj.{0,1}.weight` (zero-init final projection so M3 starts identically to Gen 6 `GDN2`!), `mimo_proj.weight` -> `"aux_no_wd"` with `p._no_weight_decay = True` (and `p._lr_scale = 0.5` on `theta_proj` / `tau_proj`).
   - **Autocast BF16 safety:** Inside `triton_gdn2_state_scan` and `FrameChunkGatedDeltaNet2.forward`, explicitly promote inputs to `torch.get_autocast_dtype("cuda")` when `torch.is_autocast_enabled("cuda")` while keeping the state recurrence accumulator `S` in `FP32`.

2. **NEW `src/second_opt/vos/vos_nsa.py` — `VOSNativeSparseAttention3D`**
   - Exact constructor & forward contract (matches `FlashAttention3D` call convention in `VOSHybridBlock`):
     ```python
     class VOSNativeSparseAttention3D(nn.Module):
         def __init__(
             self,
             d_model: int,
             *,
             head_dim: int = 128,
             qk_norm: bool = True,
             rope_mode: str = "2d_spatial",
             fov_norm_rope: bool = True,
             rope_ref_hw: tuple[int, int] | None = (32, 32),
             n_prefix: int = 8,
             cmp_block_hw: int = 4,       # 4x4 spatial coarse block compression (phi_cmp)
             sel_topk_blocks: int = 16,   # top-K fine blocks per query (exact gather SDPA)
             win_t_radius: int = 1,       # sliding local window: frames [t-1, t, t+1]
             win_hw_radius: int = 4,      # 9x9 spatial neighborhood per frame in window
             rms_norm_eps: float = 1e-6,
         ) -> None: ...

         def forward(
             self,
             x: torch.Tensor,             # [B, N, D] where N = n_prefix + T*H*W
             *,
             grid_thw: tuple[int, int, int],
             v0: torch.Tensor | None = None,  # ResFormer v0_resid compatibility!
             return_v: bool = False,
         ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...

         def nsa_param_group_tags(self, prefix: str = "") -> dict[str, list]: ...
     ```
   - **3-Branch Output Fusion:** `O = g_cmp * O_cmp + g_sel * O_sel + g_win * O_win`, where `g = sigmoid(nsa_gate(x))` (`3` per-head scalar gates, bias-init `[0.0, 0.0, +0.5]`), with `n_prefix=8` anchor/register tokens **always attended densely** in all 3 branches.
   - **`nsa_param_group_tags`:** `wq, wk, wv, wo` -> `"matrix_params"` (Tier-1 OKLS + `MXFP8`); `nsa_gate.*`, `phi_cmp.*`, QK-norms, `v0_alpha` -> `"aux_no_wd"` with `p._no_weight_decay = True`.

3. **`src/second_opt/vos/fp8_linear.py` — Register Gen 7 Mixers**
   - In `convert_vos_trunk_to_fp8()` ([fp8_linear.py](file:///home/catid/second/src/second_opt/vos/fp8_linear.py)):
     - Support duck-typed `_fp8_linear_attrs: tuple[str, ...]` (or explicitly import/check `VOSNativeSparseAttention3D` and `YaadETTTMemoryBlock`) so `wq, wk, wv, wo` convert to `FP8Linear` while `W_RAM/W_DRM` fast weights, `eta_proj`, `delta_huber`, `lambda_el`, `dam_gate`, `tau_proj`, `theta_proj`, `mimo_proj`, `nsa_gate`, `phi_cmp` stay strictly in BF16/FP32!
     - Keep `min_in_features` enforcement unchanged so `DeltaTok-v5-Active` (`--fp8-min-features 1024`) converts **48/48** `dim=2048` linears to `MXFP8` and keeps all `dim=512` (`hi_blocks` + bridges + `act_proj`/`scatter_proj`) in fast BF16 cuBLAS.

---

### 2.2 `vos-arch-researcher` Contract (GPU 1)

All changes strictly in [models.py](file:///home/catid/second/src/second_opt/vos/models.py) + [test_vos_models.py](file:///home/catid/second/tests/test_vos_models.py):

1. **New `VOSModelConfig` Fields (all default `False` / `0` so Gen 1–6 presets are 100% unchanged!):**
   - `gdn2_m3_trapezoidal: bool = False`, `gdn2_m3_complex_rope: bool = False`, `gdn2_m3_mimo_rank: int = 1`
   - `use_devos_skip: bool = False`, `devos_points: int = 4`
   - `use_iter_corr_2pass: bool = False`, `iter_corr_feedback_dim: int = 64`
   - `use_yaad_ettt: bool = False`, `yaad_heads: int = 4`, `yaad_head_dim: int = 256`, `yaad_ns_steps: int = 3`, `yaad_huber_init: float = 1.0`, `yaad_fisher_lambda: float = 0.05`
   - `delta_v5_active_ratio: float = 0.0` (`0.125` => `K_act = (H//16 * W//16) // 8` -> `72` at `384²`, `128` at `512²`!), `delta_v5_hard_bg_k: int = 32`, `delta_v5_saliency_hidden: int = 128`
   - `nsa_cmp_block_hw: int = 4`, `nsa_sel_topk: int = 16`, `nsa_win_t_radius: int = 1`, `nsa_win_hw_radius: int = 4`

2. **4 Clean Modular Building Blocks in `models.py`:**
   - **`DeVOSDeformableSkip(c_dec, c_s4, n_points=4)`:** Predicts `4` normalized `(dx, dy)` offsets + softmax weights from `[F_dec, s4_proj, coarse_prob, grad_mag]` via `offset_conv` (**zero-initialized** weight & bias so step 0 equals exact bilinear skip!) and samples `s4` via `F.grid_sample(..., align_corners=False, padding_mode="border")` in FP32 coords (cast back to `_autocast_compute_dtype`). Tag `offset_conv.*` with `_lr_scale = 0.2`, `_no_weight_decay = True`, `_cautious = False`.
   - **`IterCorr2PassFeedback(d_model, dec_dim, fb_dim=64)`:** Given Pass-1 `mask_logits_1` (`[B, T, 1, H, W]`), `occ_logits_1` (`[B, T]`), and `dec_feat_1` (`[B, T, C_dec, H/4, W/4]`), predicts learned pixel error map `unc_logits` (`[B, T, 1, H/4, W/4]`), builds confidence-gated 5-ch feedback `[p_1, p_1*(1-p_1), sigmoid(unc), occ_p, |∇p_1|]` (with `t=0` pinned to clean `prompt_mask`!), embeds via `feedback_proj` (zero-init output), adds into `x_mid` before re-running **weight-tied `blocks[6..7]` + shared decoder** (gated by `run_pass2: bool` forward arg for R7-2 warmup!).
   - **`YaadETTTMemoryBlock(d_model, yaad_heads=4, yaad_head_dim=256, ns_steps=3, ...)`:** Drop-in `'Y'` mixer in `VOSHybridBlock` (`H-Y-A-A × 2`). Standard `wq, wk, wv, wo` (`2048×2048`, Tier-1 + `MXFP8`) + dual fast-weight SwiGLU banks `fast_w_ram_init` & `fast_w_drm_init` (`4` heads × `[W_up, W_gate, W_down]` at `d_h=256`, `0.786M` each, `1.57M`/layer, pure BF16 batched `torch.bmm`). Per-frame sequential scan `t = 0..T-1`: (a) retrieve `y_ram = f_RAM(q_t)`, `y_drm = f_DRM(q_t)`, fuse via `dam_gate` (`sigmoid` biased to `+1.0` on RAM, `-1.0` on DRM); (b) Huber-clipped (`delta_huber`) surprise gradient wrt `W_RAM` (weighted by `vis_w_t` — `t=0` pinned to `1.0`; `t>=1` uses `yaad_vis_override` when passed for R7-3A teacher forcing, else detached predicted `occ_prob * mask_area_gate`) and `W_DRM` (weighted by `(1 - mask_prob) * hard_neg_sim`); (c) `3`-step Newton-Schulz (`NS_3`, `a=3.4445, b=-4.7750, c=2.0315` in BF16) + Fisher-anchored elastic retention `-lambda_el * (W_t - W_0)` (`ETTT`). Exposes `yaad_param_group_tags(prefix)`: `wq,wk,wv,wo` -> `"matrix_params"`; `fast_w_*`, `eta_proj`, `delta_huber`, `lambda_el`, `dam_gate`, `gamma_0` -> `"aux_no_wd"` with `_no_weight_decay=True`, `_lr_scale=0.5` on `fast_w_*` & `_lr_scale=2.0` on `eta_proj`/`dam_gate`.
   - **`DeltaTokV5Active` (extends `CorrDeltaGridV4`):** Adds `saliency_head` on `s16` (`[B, T, 1, H/16, W/16]`), computes `K_act = (H//16 * W//16) // 8` (`72` at `384²`, `128` at `512²`), selects top-`(K_act - K_bg)` salient + top-`K_bg` (`min(32, K_act//4)`) hard-background distractors (with `t=0` guaranteed to include `prompt_mask` tokens!), projects via `act_proj` (`512 -> 2048`), concatenates `[n_prefix=8, s32 (H/32*W/32), active (K_act)]` per frame (`384` tok/fr at `512²`, `216` tok/fr at `384²`) into `H-G3-A-A × 2` (`d_lo=2048, d_ff=7040`), and scatters refined active tokens back into `s16` via `scatter_proj` (`2048 -> 512`, residual gate zero-init). Route `act_proj` & `scatter_proj` to `aux_decay` (which `opt-explore` routes to `aux_conv` NorMuon via `mup_okls_anchored`) so Tier-1 stays **exact `80` mats, `1.0000×` 8-GPU sharding**!

3. **Standardized Forward Return Dict Contract (Zero Key Breakage for `train_vos.py`):**
   Every Gen 7 model returns the existing `dict[str, torch.Tensor]` keys (`mask_logits`, `occ_logits`, `corr_aux`, `s8_aux_logits`, `pointrend_out`) PLUS optional Gen 7 keys **only when active**:
   - `"pass1_out"`: `dict` (`mask_logits`, `occ_logits`) when `use_iter_corr_2pass=True` and `run_pass2=True` (for `R7-2` `0.35 * L_pass1 + 1.0 * L_pass2`).
   - `"unc_logits"`: `Tensor [B, T, 1, H/4, W/4]` when `use_iter_corr_2pass=True` (for `R7-2` `L_unc`, target = detached `|(sigmoid(pass1_logits) > 0.5) ^ gt_mask|`).
   - `"sal_logits"`: `Tensor [B, T, 1, H/16, W/16]` when `delta_v5_active_ratio > 0` (for `R7-3B` `L_sal`).
   - Optional forward kwargs accepted cleanly (ignored when unused via `**kwargs` on `BaseVOSModel.forward`): `run_pass2: bool = True`, `yaad_vis_override: torch.Tensor | None = None` (`[B, T]`).

4. **Update `partition_vos_model` & Register 5 Official Presets (+ 5 `_debug` Presets):**
   - Add `elif hasattr(mod, "yaad_param_group_tags"):` and `elif hasattr(mod, "nsa_param_group_tags"):` branches inside `partition_vos_model` ([models.py](file:///home/catid/second/src/second_opt/vos/models.py)).
   - Official `VOS_PRESETS`: `corrgdn2_m3_v2_2048_l8`, `corrgdn2_m3_iter2_2048_l8`, `corryaad_ettt_2048_l8`, `deltatok_v5_active_2048_l8`, `corrnsa_t16_1792_l12` (see exact dims in §3).

---

### 2.3 `opt-explore` Contract (GPU 2)

Because `#539` ALREADY landed `MARS-α`, `mup_okls_anchored`, `AOL+PE-6`, and half of `#528 §5`, `opt-explore`'s Gen 7 delta is razor-small (~40 LOC + unit tests):

1. **[common.py](file:///home/catid/second/src/second_opt/optimizers/common.py) — Complete Gen 7 Routing & Protection Lists:**
   - Add missing tokens to `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS`:
     `{"theta_proj", "tau_proj", "mimo_proj", "dam_gate", "gamma_0", "phi_cmp"}` (so GDN2-M3/Yaad/NSA scalar gates & low-rank phase maps NEVER get orthogonalized!).
   - Add missing tokens to `_DEFAULT_NO_WD_SEGMENTS` (defense-in-depth alongside `p._no_weight_decay = True`):
     `{"theta_proj", "tau_proj", "dam_gate", "gamma_0", "fast_w", "eta_proj", "delta_huber", "lambda_el", "nsa_gate"}`.
   - Ensure `build_aux_param_groups()` honors `getattr(p, "_cautious", None)` (disabling cautious masking on `fast_w*_init` and `offset_conv` when `p._cautious is False` even if global `--cautious-wd` is on).
2. **[muon.py](file:///home/catid/second/src/second_opt/optimizers/muon.py) & [okls.py](file:///home/catid/second/src/second_opt/optimizers/okls.py) — Gen 7 Verification:**
   - Verify `max_padded_buckets=4` on `DeltaTok-v5-Active` (`80` T1 mats across `8` shapes -> `4` super-buckets) keeps `opt_ms <= 7.0 ms`.
   - Verify `on_precision_switch()` cleanly resets/re-warms stale sketch/EMA statistics both on `MXFP8 -> BF16` tail AND on `T=8 -> T=16` Stage-3 switch (no NaN/spike on step `s3_start + 1`).
   - Add `tests/test_gen7_optimizers.py` verifying zero routing leaks on all 5 Gen 7 presets (`meta` / `_debug` models), exact `mup_okls_anchored` scaling across `d=512 / 1792 / 2048`, and `on_precision_switch()` finiteness.

---

### 2.4 `vos-scout` Contract (CPU-Only)

All recipe, metric, curriculum, and orchestration upgrades from [gen7_recipe_spec.md](file:///home/catid/second/docs/gen7_recipe_spec.md) (`#527`):

1. **[data.py](file:///home/catid/second/src/second_opt/vos/data.py) — `R7-1` Zero-Rebuild `Synthetic-T16` GPU Stitcher:**
   ```python
   def synthesize_long_horizon_clip_gpu(
       batch_a: VOSBatch,
       batch_b: VOSBatch,
       *,
       p_self_pingpong: float = 0.50,   # A[0..7] + flip(A[0..7]) with smooth affine + occlusion
       p_occ_reappear: float = 0.30,    # A[0..3] + 4 distractor/blank frames from B + A[4..7]
       p_cut_reentry: float = 0.20,     # A[0..7] + hard scene-cut from B[0..3] + A[4..7]
   ) -> VOSBatch:  # returns T=16 VOSBatch with exact gt_masks, gt_vis, prompt_mask=A[:,0]
   ```
   - Strictly `100%` on-GPU (`< 0.3 ms/batch`), zero disk I/O, zero shard rebuild, preserves `prompt_mask` at `t=0` and exact `gt_vis` (`0` during injected distractor/cut frames, `1` on reappearance frames!).
2. **[metrics.py](file:///home/catid/second/src/second_opt/vos/metrics.py) — `R7-2` & `R7-3B` Losses (`gt_vis==1` Safe!):**
   - `compute_uncertainty_loss(unc_logits, pass1_logits, gt_masks, gt_vis) -> Tensor`: FocalBCE (`alpha=0.25, gamma=2.0`) predicting detached `err_target = ((pass1_logits.detach() > 0) != (gt_masks > 0.5)).float()` at `H/4×W/4`, **strictly masked by `gt_vis > 0.5`** (excluding `t=0` and absent frames!).
   - `compute_saliency_loss(sal_logits, gt_masks, gt_vis) -> Tensor`: `0.5 * FocalBCE + 0.5 * SoftDice` against `F.max_pool2d(gt_masks, 16)` (max-pool preserves `1px` tiny targets at `s16`!), masked to `t >= 1` (`gt_vis == 1` gets foreground + boundary dilation; `gt_vis == 0` gets `0.25×` negative-only loss so absent frames don't erase tiny objects!).
3. **[train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py) — Gen 7 Training & Eval Flags:**
   - **3-Stage `R7-1` Curriculum:** `--stage3-t-len 16 --stage3-frac 0.15 --stage3-mbs 4` (`35% T=8@384² / 50% T=8@512² / 15% T=16@512²`; default `--stage3-frac 0.0` keeps 2-stage Gen 6 identical!). Calls `optimizer.on_precision_switch()` at the `T=8 -> T=16` transition (reusing hook at [train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L2995-L2996)).
   - **`R7-2` `IterCorr-2Pass` Schedule:** `--iter-pass2-warmup-frac 0.15 --iter-pass1-weight 0.35 --unc-loss-weight 0.15` (runs `run_pass2=False` during first 15% steps to save ~18 ms/step while Pass 1 stabilizes, then enables Pass 2!).
   - **`R7-3A` `Yaad-ETTT` Teacher Forcing:** `--yaad-vis-tf-frac 0.25` (passes `yaad_vis_override=batch.gt_vis` for first 25% steps, linear-annealed probabilistic mix `25% -> 40%`, pure self-predicted thereafter).
   - **`R7-3B` `DeltaTok-v5` Saliency:** `--sal-loss-weight 0.08`.
   - **`R7-4` `SAM2Long-v2` Eval Fix:** Upgrade `_eval_sam2long_batch` ([train_vos.py](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1184-L1269)) with `--eval-sam2long-v2`: gate `t_mid` keyframes by `hmm_p >= 0.65`, replace raw log-odds add with confidence-weighted blend `alpha = 0.25 * (p_hmm_mid * (1 - H_mid))`, zero-regression on `DAVIS`/`SA-V`.
4. **[run_vos_study.py](file:///home/catid/second/scripts/run_vos_study.py) — 3-Stage Calibrator & Gen 7 Studies:**
   - Extend cached step calibration to `s1 / s2 / s3` (`T=8@384²`, `T=8@512²`, `T=16@512²`) with `compute_calibrated_steps_3stage()` so `120 s` and `600 s` wall-clock budgets stay within `±1.5 s`.
   - Add `gen7a_mech` (`120 s`), `gen7b_arch` (`120 s`), and `gen7c_full` (`600 s`) study tables.

---

## 3. CPU-Verified Master Preset Table (`~400M`, `ReLU²`, `8× B300`)

All numbers below were **verified live on CPU** (`meta` device + live `second_opt.distributed.build_sharding_plan(world_size=8)` + live `okls._compute_block_split(dim, 2048)` + live `MXFP8` `M % 32 == 0` alignment checks).

> **Two Critical CPU Audit Corrections Applied vs `#524`:**
> 1. **`Gen7-D` (`corrnsa_t16_1792_l12`):** Live VOS trunks use `mlp_type="relu2"` (`6` T1 mats/layer, NOT `7`). Setting `d_ff=5376` (`3 × 1792`, vs `#524`'s `5120`) lifts params from `386.94M` to **`397.95M` (`96.83%` T1)** AND makes `OKLS(2048)` split `5376 -> (3, 1792)` = **one single canonical `1792×1792` block size across all 72 matrices!**
> 2. **`Gen7-C` (`deltatok_v5_active_2048_l8`):** Setting `K_act = (H//16 * W//16) // 8` (`72` at `384²`, `128` at `512²`) guarantees `MXFP8 M % 32 == 0` across **both `384²` and `512²`** and **both `T=8` and `T=16`**, and routing `act_proj`/`scatter_proj` into `aux_conv` NorMuon keeps **exact `1.0000× / 1.0000×` 8-GPU sharding** (`80` T1 mats, `[10]*8`).

| # | Preset Name | Family / Pattern (`L`, `d`, `d_ff`) | Total Params | Tier-1 Mats (`%`, `n`, `shapes`) | 8-GPU ZeRO-1 (`c_imb / n_imb`) | `OKLS(2048)` Splits | `MXFP8` (`min_feat`) | Est. `512²` Latency & VRAM (`T=8 / T=16 mbs=4`) |
|---|---|---|---|---|---|---|---|---|
| **0** | **`corrgdn2_m3_v2_2048_l8`** *(Fast M3 Control)* | `CorrHyena4DV2` + `GDN2-M3` (`8L, 2048, 7680`, `H-G3-A-A × 2`, `nos8`) | **396.96M** | **385.88M** (`97.21%`, `48`, `3`) | **`1.0000× / 1.0000×`** (`[6]*8`) | `2048→(1,2048)` `7680→(4,1920)` | `48 / 48` (`0`) | **`~203 ms, 47G`** / `~425 ms, 92G` |
| **1** | **`corrgdn2_m3_iter2_2048_l8`** *(`Gen7-A`)* | `CorrHyena4DV3` + `GDN2-M3` + `DeVOS` + `IterCorr-2Pass` (`8L, 2048, 7552`, `H-G3-A-A × 2`) | **398.25M** *(398.07M no-PR)* | **381.68M** (`95.84%`, `48`, `3`) | **`1.0000× / 1.0000×`** (`[6]*8`) | `2048→(1,2048)` `7552→(4,1888)` | `48 / 48` (`0`) | `~242 ms, 58G` / `~505 ms, 112G` |
| **2** | **`corryaad_ettt_2048_l8`** *(`Gen7-B`)* | `CorrHyena4DV2` + `Yaad-ETTT` (`W_RAM ‖ W_DRM`) + `DeVOS` (`8L, 2048, 7552`, `H-Y-A-A × 2`) | **396.54M** | **381.68M** (`96.25%`, `48`, `3`) | **`1.0000× / 1.0000×`** (`[6]*8`) | `2048→(1,2048)` `7552→(4,1888)` | `48 / 48` (`0`) | **`~220 ms, 52G`** / `~455 ms, 100G` |
| **3** | **`deltatok_v5_active_2048_l8`** *(`Gen7-C`)* | `DeltaTokV5Active` (`8L lo 2048/7040 H-G3-A-A×2` + `4L hi 512/1024` + `12.5%` Active + `DeVOS`) | **398.31M** | **381.68M** (`95.82%`, `80`, `8`) | **`1.0000× / 1.0000×`** (`[10]*8`) | `512→(1,512)` `1024→(1,1024)` `2048→(1,2048)` `7040→(4,1760)` | **`48 FP8 / 32 BF16`** (`1024`) | **`~208 ms, 44G`** / **`~370 ms, 74G`** |
| **4** | **`corrnsa_t16_1792_l12`** *(`Gen7-D`)* | `CorrHyena4DV2` + `GDN2-M3` + `VOS-NSA` + `DeVOS` (`12L, 1792, 5376`, `H-G3-NSA × 4`, **0 dense FA**) | **397.95M** | **385.35M** (`96.83%`, `72`, `3`) | **`1.0000× / 1.0000×`** (`[9]*8`) | `1792→(1,1792)` `5376→(3,1792)` | `72 / 72` (`0`) | `~215 ms, 48G` / **`~395 ms, 88G`** |

**Verified `MXFP8` `M % 32 == 0` Alignment Table (`n_prefix = 8`):**
- Dense `32×32` presets (`#0, #1, #2, #4`): `T=8@384² mbs=8 -> 36,928` (`%32=0`), `T=8@512² mbs=4 -> 32,800` (`%32=0`), `T=16@384² mbs=4 -> 36,896` (`%32=0`), `T=16@512² mbs=4 -> 65,568` (`%32=0`).
- `DeltaTok-v5-Active` (`#3`, `lo` trunk): `T=8@384² mbs=8 (K_act=72) -> 13,888` (`%32=0`), `T=16@384² mbs=4 (K_act=72) -> 13,856` (`%32=0`), `T=8@512² mbs=4 (K_act=128) -> 12,320` (`%32=0`), `T=16@512² mbs=4 (K_act=128) -> 24,608` (`%32=0`).
- **Trap Warning (`mbs=2`):** At `mbs=2` with `n_prefix=8`, `M = 2*(16*1024+8) = 32,784` (`%32 = 16 != 0`)! Keep `mbs=4` for ALL `T=16` runs (easily fits `< 115 GiB` on `268.6 GiB` B300).

---

## 4. Prioritized Gen 7 Experiment Matrix (`Gen 7A -> 7B -> 7C`)

Baseline recipe locked to **Gen 6C winner** (R6* + `gen6c_tune` winning optimizer/eval flags: `HMM-Bayes`, `AOL+PE-6` / `MARS-α` / `mup_okls_anchored` / fixed `PointRend` only if `t6c_8` passed!).

### 4.1 Gen 7A — Core Mechanism & Fast-ROI `120 s` Screen (`6 runs`, ~16 min)
Isolates each Gen 7 mechanism cleanly against the Gen 6C champion BEFORE combining:

| Run | Preset | Net Delta vs Gen 6C Champion | Hypothesis / Scientific Question |
|---|---|---|---|
| `g7a_0` | `corrgdn2_v2_2048_l8` | Gen 6C champion control | Exact iso-codebase `120 s` anchor (`~43.8–44.5%` BestOcc) |
| `g7a_1` | **`corrgdn2_m3_v2_2048_l8`** | `+GDN2-M3` (Trapezoidal + Complex RoPE + MIMO-2) | Does `GDN2-M3` beat `GDN2` at identical `~203 ms` latency? |
| `g7a_2` | `corrgdn2_m3_v2_2048_l8` + `DeVOS` | `+DeVOS` 4-pt deformable skip (`+2.2 ms`) | Exact standalone ROI of `DeVOS` on `F` boundary & `DAVIS`/`Cust`? |
| `g7a_3` | **`corryaad_ettt_2048_l8`** | `Gen7-B`: `H-Y-A-A × 2` (`W_RAM ‖ W_DRM` + `ETTT` + `DeVOS`, `tf=0.25`) | Does MIRAS-Yaad TTT beat `GDN2-M3` on `SA-V`, `LVOS`, `reapJ`? |
| `g7a_4` | **`deltatok_v5_active_2048_l8`** | `Gen7-C`: `12.5%` Active `32×32` + `L_sal=0.08` + `fp8_min=1024` + `mup_okls_anchored` | Does sparse active tokens close `CorrDelta`'s `-3.6 SA-V / -12.8 aot` gap while keeping `44G` & high steps? |
| `g7a_5` | **`corrgdn2_m3_iter2_2048_l8`** | `Gen7-A`: `+MFBank + Cutie-DRM + DeVOS + IterCorr-2Pass` (`w_p1=0.35, w_unc=0.15, warm=0.15`) | Does explicit Pass-2 uncertainty refinement beat `g7a_2` iso-time? |

### 4.2 Gen 7B — Native `T=16` Curriculum + `VOS-NSA` + Chimera `120 s` Screen (`6 runs`, ~16 min)
Runs immediately after Gen 7A forensics select the top 2–3 `T=8` mechanisms:

| Run | Preset | Net Delta | Hypothesis / Scientific Question |
|---|---|---|---|
| `g7b_0` | Top Gen 7A winner (at `T=8`) | `T=8` 2-stage control | Iso-preset baseline for `Synthetic-T16` |
| `g7b_1` | Top Gen 7A winner + **`R7-1` `Synthetic-T16`** (`35/50/15`, `mbs=4`) | `+15% T=16@512²` Stage 3 + `on_precision_switch()` | Does `Synthetic-T16` slash `drift` (`-6.3 -> < -3.5`) & boost `LVOS`/`reapJ`? |
| `g7b_2` | **`corrnsa_t16_1792_l12`** (`T=8`) | `Gen7-D`: `12L H-G3-NSA × 4`, zero dense FA | Does `VOS-NSA` match dense FA at `T=8`? |
| `g7b_3` | **`corrnsa_t16_1792_l12`** + **`R7-1` `Synthetic-T16`** (`35/45/20`, `mbs=4`) | `Gen7-D` native `T=16` (`20%` Stage 3) | Does `VOS-NSA`'s `2×` `T=16` throughput win the `T=16` wall-clock race? |
| `g7b_4` | `deltatok_v5_active_2048_l8` + **`R7-1` `Synthetic-T16`** (`35/45/20`, `mbs=4`) | `Gen7-C` native `T=16` (`74G`, `~370 ms`) | Highest step count under `T=16` curriculum! |
| `g7b_5` | **Gen 7 Chimera** (e.g., `H-G3-Y-A × 2` or `Yaad-ETTT + IterCorr-2Pass` + `R7-1`) | Combines top 2 orthogonal Gen 7A winners | Best-of-both-worlds candidate for `600 s` |

### 4.3 Gen 7C — Flagship `600 s` Showdown (`4 runs`, ~45 min)
Top `3` distinct Gen 7 finalists + Gen 6C `600 s` champion anchor, evaluated with Raw + Power-EMA + `HMM-Bayes` + `SAM2Long-v2` across `DAVIS17`, `SA-V`, `LVOS_v2`, and all `26` custom domains (`>= 57%` BestOcc target, `SA-V >= 48%`, `LVOS >= 52%`, `drift > -4.0`).

---

## 5. Zero-Regression Guardrails & Pre-Gen-7 8-GPU Gate Checklist

Every bug caught in Gen 5B–6C Pre-Flight (`#448`, `#533`, `#537`, `#546–#551`) is converted into a hard code invariant below:

| # | Failure Mode Prevented | Mandatory Code Guardrail | Owner(s) |
|---|---|---|---|
| **G1** | **Silent FP32 `PREC="ieee"` `+280 ms` slowdown** (`#546–#549`) | Every custom op / Triton kernel (`gdn2.py` M3, `vos_nsa.py`, `YaadETTTMemoryBlock` `NS_3` / `bmm`, `DeVOSDeformableSkip`) MUST check `torch.is_autocast_enabled("cuda")` and cast matmul inputs to `torch.get_autocast_dtype("cuda")` (via `_autocast_compute_dtype`), keeping only recurrence accumulators & grid coords in `FP32`. | `mixer-researcher`, `vos-arch-researcher` |
| **G2** | **`DDP reducer.cpp:337` stride mismatch** (`#549`) | Any custom backward receiving `channels_last` `[C_out, C_in, 1, 1]` Conv2d weights MUST flatten via `permute(0, 2, 3, 1).view(-1, C_in)` so `dw.stride() == weight.stride()` bit-for-bit. | `mixer-researcher`, `vos-arch-researcher` |
| **G3** | **Tiny-object erasure on absent frames** (`PointRend` bug `#533/#537`) | `compute_uncertainty_loss` (`L_unc`) strictly masks by `gt_vis > 0.5` & `t >= 1`; `compute_saliency_loss` (`L_sal`) uses `max_pool2d(16)` target + `0.25×` negative-only absent weight; `Yaad-ETTT` pins `vis_w[:, 0] = 1.0` and gates `t >= 1` writes by predicted `occ_prob` (or `yaad_vis_override`). | `vos-scout`, `vos-arch-researcher` |
| **G4** | **Corrupting gates / offsets / fast weights via NorMuon or WD** (`#528`) | `theta_proj`, `tau_proj`, `mimo_proj`, `dam_gate`, `gamma_0`, `phi_cmp`, `offset_conv`, `deform_offset`, `fast_w*`, `eta_proj`, `delta_huber`, `lambda_el`, `saliency*`, `nsa_gate*` MUST be in `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` AND `_DEFAULT_NO_WD_SEGMENTS` (plus `p._no_weight_decay = True`, `p._cautious = False` on `fast_w*`/`offset_conv`). | `opt-explore`, `mixer-researcher`, `vos-arch-researcher` |
| **G5** | **`dim=512` `MXFP8` `+22 ms` slowdown & width mismatch** (`#533/#538`) | `deltatok_v5_active_2048_l8` MUST run with `--fp8-min-features 1024` (`48` FP8 / `32` BF16) + `scale_mode="mup_okls_anchored"` (`mup_d_ref=2048`) + `K_act = (H//16 * W//16) // 8` (`M % 32 == 0` at `384²` and `512²`). | `vos-arch-researcher`, `vos-scout` |
| **G6** | **Optimizer step spike at `T=8 -> T=16` / `MXFP8 -> BF16`** (`#528`) | Call `optimizer.on_precision_switch()` at BOTH Stage-2->Stage-3 (`T=8 -> T=16`) and BF16-tail switches; keep `mbs=4` for `T=16` so `M % 32 == 0`. | `vos-scout`, `opt-explore` |
| **G7** | **Step-0 identity disruption & NaN on edge prompts** | Zero-init `DeVOS.offset_conv`, `IterCorr.feedback_proj` final proj, `GDN2-M3.theta_proj` final proj, and `DeltaTokV5Active.scatter_proj` residual gate. Assert zero NaN/Inf on `1px` prompt, empty (`all-0`) prompt, and full (`all-1`) prompt! | `vos-arch-researcher`, `mixer-researcher` |

### Pre-Gen-7 8-GPU Verification Gate (Mandatory Before Launching Gen 7A)
Before starting `gen7a_mech`, pass ALL 6 checks across all **5 Gen 7 presets** (`corrgdn2_m3_v2_2048_l8`, `corrgdn2_m3_iter2_2048_l8`, `corryaad_ettt_2048_l8`, `deltatok_v5_active_2048_l8`, `corrnsa_t16_1792_l12`):
1. **CPU Meta-Device Audit:** `390M <= total <= 405M`, Tier-1 `>= 95.5%`, `build_sharding_plan(world_size=8)` `compute_imbalance == 1.0000×` & `numel_imbalance == 1.0000×`, `partition_vos_model` 100% parameter coverage (zero missing/duplicate, zero routing leaks into NorMuon/WD).
2. **Unit Tests (`pytest`):** `test_vos_kernels.py`, `test_vos_models.py`, `test_gen7_optimizers.py`, `test_vos_data_and_metrics.py`, `test_vos_scripts.py` all green (including `1px / empty / full` prompt finiteness & `DeVOS` / `GDN2-M3` / `Yaad-ETTT` / `VOS-NSA` grad-check).
3. **FP8 Conversion Audit:** `convert_vos_trunk_to_fp8` hits exact expected counts (`48/48` on `#0/#1/#2`, `48/80` with `--fp8-min-features 1024` on `#3`, `72/72` on `#4`).
4. **8-GPU `torchrun` Smoke + `channels_last` DDP Gate (`20` steps @ `512² T=8 mbs=4` + `10` steps @ `512² T=16 mbs=4`):** Zero `reducer.cpp` stride errors, zero NaN/Inf, loss monotonically decreasing, `Synthetic-T16` stage switch + `on_precision_switch()` clean.
5. **Latency & VRAM Gate:** Confirm zero silent FP32 fallback (`#0 <= 212 ms`, `#1 <= 255 ms`, `#2 <= 232 ms`, `#3 <= 218 ms / <= 48 GiB`, `#4 <= 228 ms` at `512² T=8`, and `T=16 mbs=4` `<= 125 GiB` VRAM across all 5).
6. **Zero-Regression Anchor:** `corr4d_v2_2048_l8_1to3` and `corrgdn2_v2_2048_l8` produce identical param counts, identical `512²` step latency (`±1%`), and pass existing tests untouched.
