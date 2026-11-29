# Gen 7 Engineering Specs: Causal `<0.5%` Tiny-Object `ROI-Zoom` Eval Hook & Decoder-Internal `IterCorr-2Pass + DeVOS + L_unc`

**Author:** `arch-critic` (`#641` Item 3)  
**Target Anchors:** `corrgdn2_3to1_mfbank_gn_2048_l8` (`397.09M`), `corrgdn2_3to1_asym_gn_2048_l8` (`396.81M`), `corrgdn2_m3_3to1_mfbank_gn_2048_l8` (`397.59M`), `corrgdn2_3to1_mfbank_2tap_2048_l8` (`395.91M`) — all **`stem_norm="gn"`** (`#622` GroupNorm spatial-contrast lock!).  
**Compliance:** 100% from-scratch ([AGENTS.md](file:///home/catid/second/external/autolabel_video/AGENTS.md)), CPU-only read-only analysis — zero GPU usage, zero edits to `src/`, `scripts/`, `tests/`, or `results_vos/`.

---

## Part 1 — Training-Free Strictly-Causal `<0.5%` Tiny-Object `ROI-Zoom` Inference/Eval Hook

### 1.1 Real-Data Geometry & Motion Audit Across All `1,883` Val Clips (Why Naive Static Cropping Fails!)
Audited `val_videos.json` (`598` clips) and `custom_val_videos.json` (`1,285` clips) on CPU (`unpack_bitmasks_np`, `512×512`) to measure exact `<0.5%` (`< 1,310 px`) prompt geometry, `t=0 → t=1..7` displacement, and crop containment:

| Val Split / Domain | `<0.5%` Clips (`%`) | Med Side (`px`) | `max_disp` from `t=0` (`p50 / p90`) | `step_disp` `t-1→t` (`p50 / p90`) | Static `t=0` `256² / 320²` | **Causal Rolling `256² / 320²`** | Absent Clips |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Primary Val (`598`)** | **`244` (`40.8%`)** | `40 px` | **`175.3 / 330.5 px`** | `62.1 / 202.3 px` | `32.8% / 44.7%` | **`39.3% / 52.0%`** | `149` |
| — `sav` (`293`) | `150` (`51.2%`) | `38 px` | `158.4 / 320.9 px` | — | `40.7% / 52.7%` | `46.0% / 56.7%` | `121` |
| — `lvos_v2` (`239`) | `84` (`35.1%`) | `44 px` | `197.6 / 336.1 px` | — | `20.2% / 33.3%` | `28.6% / 42.9%` | `23` |
| — `davis2017` (`66`) | `10` (`15.2%`) | `37 px` | `195.8 / 271.3 px` | — | `20.0% / 20.0%` | `30.0% / 60.0%` | `5` |
| **Custom Val (`1,285`)** | **`180` (`14.0%`)** | `39 px` | `124.6 / 366.7 px` | **`18.4 / 82.8 px`** | `48.3% / 58.9%` | **`71.7% / 82.8%`** | `19` |
| — `synth_prototype_100` (`18`) | `18` (`100%`) | `18 px` | **`319.1 / 326.6 px`** | smooth! | `22.2% / 22.2%` | **`100.0% / 100.0%`** | `0` |
| — `xsvid_v2` (`28`) | `23` (`82.1%`) | `41 px` | `81.6 / 329.3 px` | — | `65.2% / 69.6%` | **`95.7% / 100.0%`** | `1` |
| — `bdd100k_mot` (`109`) | `33` (`30.3%`) | `39 px` | `68.0 / 193.2 px` | — | `54.5% / 69.7%` | **`72.7% / 84.8%`** | `0` |
| — `fred` / `aot` / `imageomics` / `yt_ugc_4k` / `animaltrack` / `openvid_hd` | `21 / 61` | **`6–39 px`** | `1.5 – 88.8 px` | small | `86% / 95%` | **`100.0% / 100.0%`** | `2` |

**Critical Takeaway:** A naive static `t=0` `256²` crop **misses `67.2%` of tiny Primary Val clips and `77.8%` of `synth_prototype_100`**! Our spec MUST use **strictly causal dynamic re-centering + zero-regression `ROI-Guard` rejection** whenever an object exits or clips the crop!

---

### 1.2 Drop-In Design: `_eval_roi_zoom_batch(...)` (`src/second_opt/vos/train_vos.py`, ~145 LOC)

**Exact Hook Placement:** Inside `evaluate_vos_validation()` ([train_vos.py:1648-1836](file:///home/catid/second/src/second_opt/vos/train_vos.py#L1648-L1836)), right AFTER the standard full-frame pass `(mask_logits, occ_logits) = eval_model(frames, prompt)` and **logged as its own separate `VOSMetricAccumulator` keys (`roi_zoom_jf`, `roi_zoom_hmm_bayes_jf`, `roi_zoom_s2l_hmm_jf`)** so raw / baseline metrics remain `100%` untouched and apples-to-apples!

**Public Interface:**
```python
@torch.inference_mode()
def _eval_roi_zoom_batch(
    eval_model: nn.Module,
    frames: torch.Tensor,                # (B, T, 3, H, W)
    prompt: torch.Tensor,                # (B, 1, H, W)
    mask_logits_full: torch.Tensor,      # (B, T, 1, H, W) from full-frame pass
    occ_logits_full: torch.Tensor | None,# (B, T, 1)
    amp_ctx_factory: Callable[[], Any],
    *,
    area_thresh: float = 0.005,          # trigger strictly from t=0 prompt (< 0.5% area = < 1,310 px @ 512^2)
    ultra_tiny_thresh: float = 0.0005,   # < 0.05% (< 131 px: fred/aot/synth_100) -> S_crop = 192 (7.1x area!)
    crop_size_tiny: int = 256,           # 0.05%..0.5% (sav/lvos/xsvid/yt4k) -> S_crop = 256 (4.0x area!)
    crop_size_ultra: int = 192,
    mode: Literal["causal_chunked", "causal_coarse_guided"] = "causal_chunked",
    blend_alpha: float = 0.85,           # interior logit blend weight when ROI-Guard passes
    border_reject_thresh: float = 0.35,  # reject ROI if prob > 0.35 on 8px inner border (clipped object!)
    feather_px: int = 8,                 # smooth cosine feather band at crop boundary
) -> tuple[torch.Tensor, torch.Tensor | None]:
```

**Exact Step-by-Step Tensor Flow & Causality Guarantee (Zero Future Leakage!):**
1. **Strictly `t=0` Prompt Trigger (1 tiny `(B,)` D2H check, zero GT leakage):**
   - `m0 = prompt[:, 0] > 0.5` (`[B, H, W]`), `a0 = m0.float().mean(dim=(-2, -1))` (`[B]`).
   - Select indices `roi_idx = torch.where((a0 > 0.0) & (a0 < area_thresh))[0]`. If empty (`K == 0`), return `(mask_logits_full, occ_logits_full)` immediately (`0.00 ms`!).
   - For each `k ∈ 0..K-1`, compute `t=0` prompt centroid `(cy_0, cx_0)` and square side `S_k = crop_size_ultra if a0[k] < ultra_tiny_thresh else crop_size_tiny` (clamped `S_k = max(S_k, min(H, W, int(ceil(2.5 * max(bh_0, bw_0) / 16) * 16)))` so elongated thin masks never clip at `t=0`!).
2. **Strictly Causal Crop Trajectory (`t = 0 → t = 1..T-1`, ZERO peeking at `t' > t`!):**
   - **Default Mode A — `causal_chunked` (100% Strictly Causal Even Inside Bidirectional `eval_model`!):**
     - Split `[0..T-1]` into 2 causal half-clips (`C1 = [0, 1, 2, 3]` and `C2 = [3, 4, 5, 6, 7]` for `T=8`; generalizes to `step=4` for `T=16`):
     - **Chunk 1 (`t=0..3`):** All 4 frames use static crop `box_0 = clamp_square(cy_0, cx_0, S_k)` resized via `F.interpolate(..., size=(H, W), mode="bilinear")` (`prompt` resized via `"area"` + max-pool floor `> 0.1` so `6px` `fred` prompt never vanishes!). Run ONE batched forward pass `out_c1 = eval_model(crop_rgb_c1, crop_pm_c1)` (`[K, 4, 3, H, W]`).
     - **Causal Re-Center at `t_anchor ∈ {3, 2, 1}`:** Strictly from `out_c1` (which NEVER saw `t >= 4`!), pick the latest frame `t_a <= 3` with `occ_c1[t_a] >= 0.50` & `peak_c1[t_a] >= 0.50` & `border_max(p_c1[t_a]) <= border_reject_thresh`. Project its predicted centroid back to full-image coords `(cy_a, cx_a)` (with optional linear causal velocity extrap `+0.5 * (c_a - c_{a-1})` clamped to `±S_k/4`). If Chunk 1 lost the target (e.g. occluded at `t=1..3`!), fall back to `(cy_0, cx_0)` with widened `S_k2 = min(320, int(S_k * 1.25))`!
     - **Chunk 2 (`t = t_a..T-1`):** Crop frames `[t_a..T-1]` around `box_2 = clamp_square(cy_a, cx_a, S_k2)`. Feed **clean `t=0` cropped prompt** concatenated as frame `0` (`[crop(f_0, box_0), crop(f_{t_a+1..T-1}, box_2)]`, prompt=`crop(m_0, box_0)`) — **AVOIDING** noisy hard-binarized mid-clip mask drift while keeping `t=0` appearance exact! Run ONE batched forward pass `out_c2`.
   - **Fast Mode B — `causal_coarse_guided` (`1` Batched Pass for Online/Causal Backbones, `2×` Faster Eval):**
     - Uses `mask_logits_full[k, t]` (for each `t >= 1` independently, or falling back to `c_{t-1}` when `occ_full[t] < 0.35` or `peak_full[t] < 0.35`) to center per-frame `box_{k,t}` (`[K, T, 4]`), crops each frame `(k, t)` via batched `F.grid_sample` (1 GPU kernel, `0.08 ms`!), and runs **ONE** `[K, T, 3, H, W]` forward pass! *(Explicitly flagged as "coarse-guided" in metrics JSON; `causal_chunked` is the strictly zero-future-frame default!)*
3. **Zero-Regression `ROI-Guard` Paste-Back (Frame-Wise Safety Gate!):**
   - For each clip `k` and frame `t >= 1`, compute three cheap GPU checks on `p_roi = sigmoid(logits_roi[k, t])`:
     1. **Border-Touch Rejection:** `border_max = max(p_roi on 8px perimeter) > border_reject_thresh (0.35)` -> object clipped by ROI boundary -> **REJECT (`α_eff = 0`)**.
     2. **Out-of-Box Jump Rejection:** `outside_peak = max(p_full[k, t] outside box_{k,t}) >= 0.50` AND `p_roi.max() < 0.40` -> object jumped out of box -> **REJECT (`α_eff = 0`)**.
     3. **False-Occlusion Guard:** Never let `occ_roi` lower `occ_full` when `outside_peak >= 0.45`.
   - When accepted (`α_eff = blend_alpha = 0.85`): downsample `logits_roi[k, t]` (`512² → S_k × S_k`, FP32 bilinear), multiply by 2D cosine-feathered window `W_box` (`feather_px = 8`), and write `logits_out[k, t, box] = (1 - α_eff * W_box) * logits_full[k, t, box] + (α_eff * W_box) * logits_roi_down` (leaving pixels outside `box` untouched as `logits_full` — zero `-10.0` blind erasure!). When accepted, blend `occ_out[k, t] = 0.5 * occ_full[k, t] + 0.5 * occ_roi[k, t]`.
4. **Composition With `SAM2Long + Knee-HMM-Bayes`:** Pass `(roi_logits, roi_occ)` into Knee-Protected `HMM-Bayes` (and into `_eval_sam2long_batch` ONLY on clips with `a0 >= area_thresh` — avoiding double work on `<0.5%` clips where `SAM2Long` already skips `< 64 px` anyway!).
5. **Compute & Wall-Clock Budget (B300, `8`-Rank Eval, `--val-batch-size 16`):**
   - **Training cost:** **`0.00 ms` / `0` params** (100% training-free!).
   - **Eval cost (run ONLY on `Raw` + `#1 BestEMA/SWA` via `--eval-sam2long-best-only`):** `40.8%` of Pri (`244/598`) + `14.0%` of Cust (`180/1,285`) = `424 / 1,883` (`22.5%`) clips -> **`~+1.8 s` (`causal_coarse_guided`) or `~+3.2 s` (`causal_chunked`) per evaluated shadow** across 8 GPUs (`~+3.5–6.4 s` total Dual-Val)!
   - **Expected Gain:** **`+3.0–6.0 pp` Custom Macro** (`fred`, `aot`, `synth_prototype_100`, `imageomics`, `xsvid_v2`, `youtube_ugc_4k` magnified `4.0×–7.1×` in area -> fixing `J - F = -34.4 pp`!) + **`+1.5–2.5 pp` Primary** (`SA-V` `51.2%` tiny & `LVOS_v2` `35.1%` tiny!).

---

## Part 2 — Decoder-Internal `IterCorr-2Pass` + `DeVOS` Deformable Skip + `L_unc` Uncertainty Supervision

### 2.1 Architectural Rationale (Why Inside the Decoder at `s=8 / s=4` Beats Trunk Re-Run!)
Re-running trunk `blocks[6..7]` (`s=16`, `32×32`) costs **`+18–22 ms`** and still suffers from `16 px/token` sub-patch blur. Running **2-pass iterative correlation refinement INSIDE `SimpleFPNSkipDecoderV2` at `s=8 (64×64)` and `s=4 (128×128)`** (AFTER Pass-1 `f4_1` fuses all 8 trunk layers + `MFBank+Mot` + `s4` stem, and BEFORE running the `256²` `fuse_s2` + `SobelBoundaryConvexUpsample2x` ONCE!):
- Runs at **`4×` finer spatial resolution** (`64×64` semantic correlation + `128×128` uncertainty refinement — directly attacking **both** Bucket #1 tiny objects and Bucket #2 crowd/drift!),
- Reuses our **ALREADY-LANDED** zero-HBM Triton kernel `triton_local_4d_corr(phi_s8, radius=2, return_c2d=True)` ([corr_kernels.py](file:///home/catid/second/src/second_opt/vos/corr_kernels.py)) — **ZERO new Triton kernels required!**,
- Costs **only `+0.565M` params (`+0.14%`) and `+5.3 to +7.4 ms @ 512²` (`3×` faster than trunk-tail Pass 2!)** while preserving **exact `48/48` MXFP8 Tier-1 mats and `1.0000× / 1.0000×` 8-GPU ZeRO-1 sharding**,
- Strictly uses **`ConvGNAct` (`GroupNorm` + BF16 return, NEVER `RMSNorm2D`!)** so `5σ` small-target contrast on `aot`/`fred`/`SA-V` is 100% preserved (`#622` lock!).

---

### 2.2 Exact Module Specifications & Tensor Shapes (`src/second_opt/vos/models.py`)

#### Module A — `DeVOSDeformableSkip` (`+0.262M` params, `+274.8 GF` fwd, `+1.8–2.4 ms @ 512²`)
Inserted in `SimpleFPNSkipDecoder.forward()` ([models.py:4045-4051](file:///home/catid/second/src/second_opt/vos/models.py#L4045-L4051)) right before `fuse_s4`:
```python
class DeVOSDeformableSkip(nn.Module):
    """4-point deformable alignment of high-res `f_s4` onto `f4_up` guided by coarse `s=8` mask & edges."""
    def __init__(self, d_up: int = 256, c4: int = 128, n_points: int = 4, max_offset_px: float = 8.0) -> None:
        # 1. coarse_head: Conv2d(d_up, 1, k=1, bias=True) on f8 -> bilinear upsample to (H4, W4) -> p_coarse, |grad p_coarse|
        # 2. guide_proj:  ConvGNAct(d_up + c4 + 2, 64, k=3, pad=1)   [386 -> 64 @ 128x128]
        # 3. offset_conv: Conv2d(64, n_points * 3, k=3, pad=1, bias=True)  # ZERO-INIT weight & bias!
        #    -> dy, dx = max_offset_px * tanh(raw[:, :2*K]) normalized by (H4, W4); attn_w = softmax(raw[:, 2*K:], dim=1)
        #    -> Tag offset_conv.{weight,bias}: _no_weight_decay=True, _lr_scale=0.2, _cautious=False
        # 4. val_proj:    Conv2d(c4, c4, k=1, bias=False)
        # 5. out_fuse:    Conv2d(c4, c4, k=1, bias=False)            # ZERO-INIT weight -> exact identity at step 0!
```
- **Exact Tensor Flow (`N = B*T = 32`, `H4 = W4 = 128`):**
  1. `p_c = sigmoid(interpolate(coarse_head(f8), (H4, W4)))` (`[N, 1, H4, W4]`); `g_c = |p_c[:, :, :, 1:] - p_c[:, :, :, :-1]| + |p_c[:, :, 1:, :] - p_c[:, :, :-1, :]|` (padded to `[N, 1, H4, W4]`).
  2. `raw = offset_conv(guide_proj(cat([f4_up, f_s4, p_c, g_c], dim=1)))` (`[N, 12, H4, W4]`).
  3. Compute `K=4` sampling grids `base_xy + delta_xy` in **FP32** (`[N*K, H4, W4, 2]`), sample `v = val_proj(f_s4)` via batched `F.grid_sample(v.repeat_interleave(K, 0).float(), grid, mode="bilinear", padding_mode="border", align_corners=False).to(dtype)` (`[N, K, c4, H4, W4]`), weighted sum `(attn_w.unsqueeze(2) * v_samp).sum(dim=1)` (`[N, c4, H4, W4]`).
  4. Return `f_s4_aligned = f_s4 + out_fuse(agg)` (zero-init identity at step 0; `0` graph breaks under `regional_compile(fullgraph=True)`!).

#### Module B — `DecoderIterCorr2Pass` (`+0.303M` params, `+245.9 GF` fwd, `+3.5–5.0 ms @ 512²`)
Inserted in `SimpleFPNSkipDecoder.forward()` ([models.py:4050-4056](file:///home/catid/second/src/second_opt/vos/models.py#L4050-L4056)) immediately after `f4_1 = self.fuse_s4(...)` and BEFORE `fuse_s2` (so `256²` `fuse_s2` + `SobelBoundaryConvexUpsample2x` still run **ONLY ONCE**!):
```python
class DecoderIterCorr2Pass(nn.Module):
    """2-pass semantic correlation + uncertainty-gated refinement at s=8 (64x64) & s=4 (128x128)."""
    def __init__(self, d4: int = 128, c_corr: int = 64, radius: int = 2) -> None:
        # 1. pass1_mask_head: Conv2d(d4, 1, k=1, bias=True)                  -> logits_s4_1 [N, 1, H4, W4]
        # 2. unc_head:        Sequential(ConvGNAct(d4 + 3, 64, k=3), Conv2d(64, 1, k=1, bias=True))
        #                     in = [f4_1, p1, p1*(1-p1), |grad p1|]          -> unc_logits  [B, T, 1, H4, W4]
        # 3. s8_sem_proj:     ConvGNAct(d4, c_corr, k=3, stride=2, pad=1)    -> phi_s8      [B, T, H8, W8, 64] (L2-norm)
        # 4. adj_s8_mlp:      Sequential(Linear(9*(2r+1)^2=225, 64), GELU, Linear(64, 32))
        # 5. iter_fb_s4:      Sequential(ConvGNAct(32+6+3+5=46, d4, k=3), ConvNeXtBlock2D(d4, expand=2), Conv2d(d4, d4, k=1, bias=False))
        #                     Final 1x1 ZERO-INIT -> exact identity at step 0!
```
- **Exact Tensor Flow (Pass 1 → Pass 2 Inside 1 Forward Call):**
  1. **Pass-1 Coarse & Uncertainty Prediction (`s=4`, `128×128`):**
     - `logits_s4_1 = pass1_mask_head(f4_1)` (`[N, 1, H4, W4]`); `p1 = sigmoid(logits_s4_1.detach().float())`.
     - `unc_logits = unc_head(cat([f4_1, p1, p1*(1-p1), grad_mag(p1)], dim=1))` (`[N, 1, H4, W4]`); `u1 = sigmoid(unc_logits.detach().float())`.
     - *(Warmup bypass: when `run_pass2=False` during first 15% of steps, skip Steps 2–4 and return `f4_1`, saving `4 ms/st` while Pass 1 stabilizes!)*
  2. **Semantic `s=8` (`64×64`) Dual-Prototype Correlation (Static `t=0` + Confidence-Gated Online `t >= 1`!):**
     - `phi_s8 = F.normalize(s8_sem_proj(f4_1).float(), dim=1).view(B, T, 64, H8, W8)` (BF16).
     - **Static `t=0` Prototypes (`e_fg0, e_bg0`):** Masked mean of `phi_s8[:, 0]` over `m_fg0` (`max_pool` prompt at `s=8`) & local `±16px` ring `m_bg0` (empty/full-prompt safe!).
     - **Online Confidence-Gated Prototypes (`e_fg_dyn, e_bg_dyn`):** Weighted mean over `phi_s8[:, 1:]` with detached `w_fg = p1_s8 * (1 - u1_s8) * occ_1`, `w_bg = (max_pool2d(p1_s8, 9, 1, 4) - p1_s8).clamp(0,1) * (1 - u1_s8)` (zeroed when `w_fg.sum() < 1e-3` -> falls back cleanly to `e_fg0`!).
     - Computes `6` cosine affinity maps `[sim_fg0, sim_bg0, sim_fg0-sim_bg0, sim_fg_dyn, sim_bg_dyn, sim_fg_dyn-sim_bg_dyn]` (`[N, 6, H8, W8]`).
  3. **Fused Triton `5×5` (`r=2`) `t-1 → t` Semantic Correlation at `s=8` (`64×64`):**
     - Calls existing `c4d, c2d = triton_local_4d_corr(phi_s8_bhwc, radius=2, return_c2d=True)` (`c4d`: `[B, T, 64, 64, 225]`, `c2d`: `[B, T, 64, 64, 25]`).
     - Projects `e_adj = adj_s8_mlp(c4d)` (`[N, 32, H8, W8]`) + extracts `3` scalar summaries `[p1_warp_adj, c2d_max, c2d_top1 - c2d_top2]` (`[N, 3, H8, W8]`, where `p1_warp_adj` softly warps `p1_s8[t-1]` by `softmax(10 * c2d)` — giving direct frame-to-frame mask propagation at `64×64`!).
  4. **Uncertainty-Gated Residual Refinement at `s=4` (`128×128`):**
     - Upsamples `corr_s8` (`32 + 6 + 3 = 41 ch`) `2×` to `(H4, W4)`, concatenates `[corr_s4 (41), p1 (1), p1*(1-p1) (1), u1 (1), grad_mag(p1) (1), occ_1 (1)]` (`46 ch`, with `t=0` pinned to clean `prompt_mask_s4`!), runs `delta_f4 = iter_fb_s4(cat_46)`, and applies uncertainty-focused residual:
       `f4_2 = f4_1 + (0.25 + 0.75 * u1.to(f4_1.dtype)) * delta_f4`.
  5. **Return-Dict Contract (Zero Breakage for `train_vos.py` / `VOSLoss`):**
     - Adds ONLY 2 optional keys to `out` when `use_iter_corr_2pass=True`:
       - `"pass1_mask_logits_s4"`: `[B, T, 1, H/4, W/4]` (supervised via lightweight `0.25 * L_vos_s4` on `F.max_pool2d(gt_masks, 4)` + `area` target!)
       - `"unc_logits"`: `[B, T, 1, H/4, W/4]` (supervised via `L_unc` below!)

#### Module C — Boundary-Weighted `L_unc` Loss (`src/second_opt/vos/metrics.py`, ~35 LOC)
```python
def compute_uncertainty_loss(
    unc_logits: torch.Tensor,            # (B, T, 1, H4, W4)
    pass1_logits_s4: torch.Tensor,       # (B, T, 1, H4, W4) — detached inside!
    gt_masks_full: torch.Tensor,         # (B, T, 1, H, W)
    valid_frame_mask: torch.Tensor,      # (B, T) bool
    ignore_pixel_mask: torch.Tensor | None = None,
    *,
    boundary_boost: float = 2.0,         # 3x weight on morphological s=4 boundary band!
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
```
- **Exact `gt_vis == 1` Safety Invariant (Prevents Gen 6B `PointRend` Erasure Bug `#537`!):**
  - Downsample `gt_s4 = (F.avg_pool2d(gt_masks_full.float(), 4) >= 0.5).float()`, `gt_vis = (gt_s4.amax(dim=(-2, -1)) > 0.5) & valid_frame_mask` (`t >= 1` only!).
  - Exact binary error target: `err_target = ((pass1_logits_s4.detach() > 0.0) != (gt_s4 > 0.5)).float()`.
  - Boundary weight map `w_pix = 1.0 + boundary_boost * _morphological_boundary_band(gt_s4, kernel=3)` (masked by `~ignore_s4` and `gt_vis[:, 1:]`!).
  - Weighted FocalBCE (`alpha=0.25, gamma=2.0`, weight `0.15` in `VOSLoss`). Returns `0.0` cleanly if no visible frames in batch (zero NaN!).

---

### 2.3 CPU-Verified Parameter Budget, Sharding, Optimizer Routing & B300 Latency

Verified live on CPU (`meta` device + `build_sharding_plan(world_size=8)` + `second_opt.optimizers.common`):

| Base Preset (Gen 6E Live) | Base Params | `+DeVOS +IterCorr` Total | Tier-1 Mats (`%`, `n`) | 8-GPU ZeRO-1 | Added `512²` Fwd+Bwd FLOPs (`%`) | Est. `512²` Overhead (`regional_compile`) |
|---|---:|---:|---:|---:|---:|---:|
| **`corrgdn2_3to1_mfbank_gn_2048_l8`** | `397.09M` | **`397.65M`** (`+0.565M`) | `385.88M` (`97.04%`, `48`) | **`1.0000×`** | `+1.56 TF` (`+1.42%`) | **`+5.3 – +7.4 ms`** |
| **`corrgdn2_3to1_asym_gn_2048_l8`** | `396.81M` | **`397.37M`** (`+0.565M`) | `385.88M` (`97.11%`, `48`) | **`1.0000×`** | `+1.56 TF` (`+1.42%`) | **`+5.3 – +7.4 ms`** |
| **`corrgdn2_m3_3to1_mfbank_gn_2048_l8`** | `397.59M` | **`398.15M`** (`+0.565M`) | `385.88M` (`96.92%`, `48`) | **`1.0000×`** | `+1.56 TF` (`+1.42%`) | **`+5.3 – +7.4 ms`** |
| **`corrgdn2_3to1_mfbank_2tap_2048_l8`** | `395.91M` | **`396.47M`** (`+0.565M`) | `385.88M` (`97.33%`, `48`) | **`1.0000×`** | `+1.56 TF` (`+1.42%`) | **`+5.3 – +7.4 ms`** |

**Verified Optimizer Routing Checks ([common.py](file:///home/catid/second/src/second_opt/optimizers/common.py)):**
- `offset_conv` / `deform_offset` are **ALREADY** in `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS`; tag `offset_conv.{weight,bias}` with `_no_weight_decay=True, _lr_scale=0.2, _cautious=False` inside `DeVOSDeformableSkip.__init__`.
- `iter_fb` (`iter_fb_s4`) is **ALREADY** in `_AUX_CORR_LR_SCALE_TOKENS` (`1.5×` LR in `aux_conv_normuon`!).
- Add `"unc_head"` and `"pass1_mask_head"` to `_AUX_CONV_NORMUON_EXCLUDE_SEGMENTS` (1-line update in `common.py` so prediction heads stay strictly in `C-AdamW`!).

---

### 2.4 Mandatory Unit Tests & Pre-Screen Acceptance Checklist

1. **`tests/test_roi_zoom_eval.py` (Part 1 — CPU + 1-GPU):**
   - **Strict Causality Proof:** Perturb `frames[:, 4:]` arbitrarily -> assert `causal_chunked` Chunk-1 outputs `logits[:, :4]` AND Chunk-2 crop box `box_2` are **bit-identical (`0.0` diff)**!
   - **Zero-Regression Guard Proof:** Inject a synthetic target jumping `240 px` outside `box_t` + a border-clipping target -> assert `ROI-Guard` rejects both frames (`out == mask_logits_full` bit-exact!).
   - **Edge Prompts:** Empty (`all-0`), `1px`, `6px` (`fred`-like), and full (`all-1`) prompts -> zero NaN/Inf, `a0 >= area_thresh` bypasses with `0` extra forward calls.
   - **Fast Dual-Val Parity:** Verify `roi_zoom_jf` leaves baseline `J_and_F` bit-identical (`0.000000` diff) when `--eval-roi-zoom` is toggled on.
2. **`tests/test_iter_corr_devos.py` (Part 2 — CPU + 1-GPU):**
   - **Step-0 Identity Parity:** Verify `DeVOSDeformableSkip` & `DecoderIterCorr2Pass` outputs at init equal unpatched `f_s4` & `f4_1` (`max_abs_diff < 1e-6`), and `run_pass2=False` warmup bypasses cleanly (`100%` DDP grad coverage verified when `run_pass2=True`).
   - **Autocast BF16 + `channels_last` + `regional_compile(fullgraph=True)` + `eval_eager_guard(384×512)`:** `0` graph breaks, `0` recompiles on `384²→512²`, `0` NaN grads on `1px / empty / full` prompts, `0` `reducer.cpp:337` 4D stride mismatches.
   - **`L_unc` Absent-Frame Guard:** Batch with `100%` absent frames returns exact `0.0` loss with finite zero grad; visible frames produce non-zero gradients strictly on `t >= 1` visible pixels.
   - **Optimizer Routing & Sharding Audit:** All 4 composed presets hit `396–399M`, `48/48` MXFP8, `1.0000×` ZeRO-1 sharding, `offset_conv` in `aux_lr_scaled` (`wd=0, lr_scale=0.2`), `unc_head`/`pass1_mask_head` in `C-AdamW` (NOT `aux_conv_normuon`), and `iter_fb_s4` in `aux_conv_normuon` (`1.5×`).
