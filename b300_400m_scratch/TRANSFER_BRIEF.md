# Transfer Brief for Parallel Blackwell VOS Swarms (`b300_400m_scratch`)

This brief distills the highest-ROI, **100% from-scratch** breakthroughs validated across **170+ controlled 8× NVIDIA B300 (`sm_103`, `268.6 GiB` HBM3e)** runs (`40.06% → 52.46%` Primary EMA / `53.03%` `Occ@0.50` / `54.06%` `HMM-Bayes` / `75.5%` Macro & `78.4%` Micro Custom Dual-Val under strict `<= 600.0 s` active training time). Every item below maps directly to tested code inside this folder.

---

## 1. Architecture & Correspondence Breakthroughs

- **`CorrGDN2-v2` (`corrgdn2_v2_2048_l8`, `396.59M`, `H-G-A-A × 2` on lean `nos8`):**
  - Replaces 2 quadratic 3D FlashAttention layers with linear-time **`FrameChunkGatedDeltaNet2`** (`src/second_opt/vos/gdn2.py`), cutting `512²` step time by **`-10 ms/st` (`210 vs 220 ms`)** while beating `CorrHyena-4D v2` by **`+0.96 pp` Pri EMA / `+1.46 pp` `HMM-Bayes` / `+2.8` DAVIS / `+1.8` LVOS** at iso-optimizer (`gen6c_tune`), and immediately setting a new all-time `600 s` record on Wave 1 (`52.46%` EMA / `53.03%` `Occ@0.50` / `54.06%` `HMM-Bayes` / `65.31%` DAVIS / `44.60%` SA-V / `47.48%` LVOS).
  - At `T=16`, our 2D-retiled `GDN2` kernel runs **`3.26×` faster than `FA3D`** (`9.35 ms/layer` MXFP8).
  - Exact `48` trunk matrices (`d=2048, d_ff=7680` `ReLU²`, `n_prefix=8`), **`1.0000×`** 8-GPU ZeRO-1 sharding balance.
- **Dense Correlation Without `s8` Bloat (`nos8`):**
  - Keeping `s16` global all-pairs anchor correlation (`AllPairsAnchorCostVolumeV2`) + mid-trunk `s16` re-query + `Local4DCorr` (`r=3`) while **dropping `s8` anchor correlation & `s8` aux** (`use_s8_anchor_corr=False, use_s8_aux=False`) reclaimed `~20 ms/st` and won `600 s` cleanly.
- **Lesson Learned on `PointRendHead` (Boundary-Band + `gt_vis==1` Mandatory):**
  - Unweighted BCE across absent frames + unconditional top-`2048` eval scatter silently erased tiny `50–400 px` objects (`fred`/`aot` `75% → 0%`).
  - Fixing **both** loss (`metrics.py:compute_pointrend_loss`: strict `gt_vis==1`, `0.5 * Focal-BCE(pos_w capped [1,4]) + 0.5 * Point-Soft-Dice`, `point_valid` band mask) **and** eval (`models.py:PointRendHead`: strict `|coarse| < 2.0` boundary band + adaptive `K`) 100% cured tiny-object erasure (`fred 65.8%`, `mose 40.3%`), though `5× grid_sample` backward still costs `+17 ms @ 512²` (keep disabled for `600 s` iso-time unless fused).

---

## 2. Drop-In Blackwell (`sm_103`) Triton & MXFP8 Kernels

All kernels are `torch.library.custom_op` + `register_fake` wrapped (`torch.compile`-safe) with FP32/BF16 parity & gradcheck tests in `tests/test_corr_kernels.py`, `tests/test_gdn2.py`, `tests/test_fp8_linear.py`:

| Kernel | File | Measured B300 Speedup / VRAM Win | Drop-In Notes |
|---|---|---|---|
| **`triton_mf_bank_flash_v1`** | `vos/corr_kernels.py` | **`5.59×`** (`4.69 → 0.84 ms` @ `512²`), **`-1.01 GB`** | Flash online-softmax `[t_prev, t_best]` + dustbin + exact `mid_occ_head` grads; zero `cos_sim` materialization |
| **`triton_drm_s4_competition_v1`** | `vos/corr_kernels.py` | **`4.70×`** (`4.67 → 1.00 ms` @ `512²`), **`-1.61 GB`** | Fused `1×1` proj + L2-norm + `s4` slot competition on `channels_last` NHWC; **always honor `torch.is_autocast_enabled()` inside custom ops!** (`122×` faster than accidental FP32!) |
| **`triton_anchor_cost_volume_v2`** & **`triton_local_4d_corr`** | `vos/corr_kernels.py` | Zero-copy `s16` global + `7×7` 4D cost volume | Dual-softmax + learnable dustbin + cycle-consistency + free-transpose backward warp (`corr_aux`) |
| **`triton_sobel_edges_s2`** | `vos/corr_kernels.py` | **`6.6×`** (`-5 ms/st` live @ `512²`) | Native BF16 Sobel magnitude reusing decoder buffers |
| **`FrameChunkGatedDeltaNet2`** (`v2/v3` retiled) | `vos/gdn2.py` | `3.8×` faster `qkv_prep`, **`3.26×` vs `FA3D` @ `T=16`** | 2D retiling `(BLOCK_N_TOK=16, BLOCK_H=2)` eliminates 16-head L2 scatter thrash |
| **`FP8Linear` (`MXFP8` `SWIZZLE_32_4_4`)** | `vos/fp8_linear.py` | Zero-copy `pad32` + **`min_in_features=1024`** | Skips small `dim=512` matrices (`-22 ms` on `CorrDeltaV4`!) while running `dim=2048` 100% MXFP8; zero weight caching (safe for in-place Muon/EMA) |

**Critical Blackwell Custom-Op Guardrails Discovered Live:**
1. `@torch.library.custom_op` is **not** autocast-registered by PyTorch — explicitly cast inputs to `torch.get_autocast_dtype("cuda")` when `torch.is_autocast_enabled()`, or kernels silently drop to `122×`-slower IEEE FP32!
2. Preserve `channels_last` weight gradient strides for `1×1` conv weights wrapped by Triton backward to avoid DDP `reducer.cpp` stride mismatch warnings.
3. Always run with `NCCL_NVLS_ENABLE=0` on 8× B300.

---

## 3. Spectral & Second-Order Optimizers (`src/second_opt/optimizers/`)

- **`hyb_norokls_normuon_v2` / `v3`:** Routes mixer `QKV+O` (`2048×2048`) to **NorOKLS** (`q=4`, block-`2048`, BF16-refresh) and MLP (`2048×7680` `ReLU²`) + `aux_conv` heads to **NorMuon (`Polar Express` + `SuperBkt+CG`)** + `Cautious-AdamW` for 1D/embeddings. Beats `AdamW` by `+4–6 pp` and beats standalone `NorMuon` by `+0.6–1.0 pp` on `600 s` VOS at `~6–7 ms/st` total `opt_ms`.
- **`Turbo-AOL + PE-6` (`ns_precond="aol"`, `normuon_v3` & `hyb_norokls_normuon_v3`):** Reuses Step-0 Gram $A_0 = X_0 X_0^\top$ to diagonally precondition `d_model` residual-stream outliers at `0` extra GEMMs — cuts rectangular MLP BF16 `orth_err` **`9.7–10.8×` vs PE-5 (`6.4–7.9×` vs SpecNorm)** and cured `NorMuon`'s `2048²` spectral-rank deficit (`+0.92 pp` Pri live). *Tip:* Because `AOL` lifts `||U||_F/√r` from `0.74 → 0.993`, re-center `lr` downward by `~15–20%` (`normuon_v3: 1.45e-3 → 1.20e-3`, `hyb_v3 mlp_lr: 1.35e-3 → 1.05e-3`).
- **Zero-Buffer `MARS-α` (`nesterov_alpha=0.50`):** Proved algebraically (`< 1e-6`) that unclipped 2-buffer `MARS-M` telescopes to `u = nesterov_alpha * g + beta * m_new` (`0 MB` VRAM, `0.00 ms` overhead, `-10%` variance under heavy `R6*` occlusion augs).
- **Dual-Width Spectral-μP (`scale_mode="mup_okls_anchored", mup_d_ref=2048`):** Fixes `2.0×` under-stepping on `dim=512` sub-blocks in multi-width networks (`CorrDeltaGridV4` / `DeltaTok-v5`) while remaining bit-exact at `d=2048`.

---

## 4. Training Recipe (`R6*`) & Zero-Train-Cost `HMM-Bayes` Inference

- **Locked `R6*` Stack (`+0.96 pp` Pri EMA, `+1.21 pp` `Occ@0.50`, `4.4×` `SA-V` absent recall `6.7% → 29.7%`, `0.00` Custom loss, `0.0 ms` step cost):**
  1. **`R6-1 + R6-4` Occlusion Calibration (`metrics.py`):** `occ_focal_gamma=1.5`, `occ_pos_weight=0.50`, differentiable top-1024 `joint_empty_weight=0.15` (`z_joint = logit(p_occ * p_mask)`), `empty_max_logit_weight=0.30` (cooldown floor `0.30`).
  2. **`R6-2` Monotonic Anchor Swap & Stride v2 (`data.py`):** Fixed `anchor_swap` zig-zag bug (`[anc..T-1, anc-1..0]` restores `87.8%` `|Δt|=1` coherence, slashing `gc%` by `-38%`) + `temporal_stride_v2=True` + tiny-guarded `prompt_part_drop_prob=0.10`.
  3. **`R6-3` Tiny-Target Zoom-In + Mild AR Jitter (`data.py`):** Fused into existing `F.affine_grid`: `tiny_zoom_in_prob=0.20` (`1.35–1.80×` centered on small targets `area ∈ [2e-4, 2.5e-2]`) + `aniso_ar_prob=0.15` (dialed from `0.35` to protect rigid drone geometry).
  4. **Schedule & EMA:** `wsd sqrt(0.22, min=0.02)` (reverted `Linear-D2Z` which lost `-0.79 pp`), `ProgRes 384²@0.40 → 512²` (avoid `320²` radix-5 FFT slowdown), `MXFP8` with `10%` BF16 cooldown, EDM2 Power-EMA `σ = 0.025, 0.060, 0.105`.
- **Exact Forward-Backward `HMM-Bayes` (`metrics.py:hmm_bayesian_occ_gating`, `0.00 ms` train):**
  - Replaces brittle hard `Viterbi (stay=0.92)` with overflow-proof log-space Baum-Welch marginal posteriors (`stay=0.80`) plugged into Bayesian probability-product gating `p_hmm^γ · p_mask >= 0.50`.
  - Beat hard Viterbi **`9/9`** on `gen6c_tune` (`+0.91 pp` on `corrgdn2_v2`) and lifted `gen6c_1` (`600 s`) from **`52.46% → 54.06%`** (`+1.60 pp` Primary) for only **`-0.24 pp` Custom tax** (`75.22% → 74.98%`)!

---

## 5. Next-Frontier Gen 7 Blueprints (Included in `docs/`)

- `docs/gen7_implementation_blueprint.md`: Complete builder-ready specs for **`GDN2-M3`** (Mamba-3 trapezoidal + complex RoPE + MIMO-2), **`CorrYaad-ETTT`** (Huber-Muon test-time fast-weight memory), **`IterCorr-2Pass` + `L_unc` + `DeVOS`**, **`DeltaTok-v5-Active`**, and **`CorrNSA-T16` + `Synthetic-T16`** (`396.5–398.3M`, `1.0000×` 8-GPU sharding).
- `docs/gen6c_v3_speedup_spec.md` & `docs/speedup_*.md`: B300 `sm_103` speedup roadmaps (an update commit will follow once our in-flight 7-agent B300 speedup blueprints & Gen 6C Wave 1/2 complete).
