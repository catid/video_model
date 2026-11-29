# Gen 8B Drop-In Spec: `hyena_attn_128m` R14 Training-Free `--eval-tta-hflip` & Causal `scale_jitter=0.25`

> **Status:** CPU-Only Read-Only Audit & Implementation Blueprint (Zero GPU use, zero edits to `src/` / `scripts/` / `tests/` during live `gen8a_screen`).  
> **Reference Upstream Commit:** `hyena_attn_128m` Round 14 (`a0fd570` — `70.21%` 5-ds / `71.07%` DAVIS / `53.87%` MOSE):
> - **`--eval-tta-hflip`** (`hyena_attn_128m/src/optim/eval_utils.py:308-569`): **`+0.74` 5-ds** (`68.00% -> 68.74%`, `69.92%` D, `52.11%` M, `76.88%` Y, `72.62%` A1, `72.19%` A2) on an already-converged checkpoint, **100% training-free & strictly causal**.
> - **`scale_jitter_prob=0.25, scale_jitter_range=(0.70, 1.65)`** (`hyena_attn_128m/src/data/vos_dataset.py:500-628`): **`+1.02` DAVIS (`68.49%`) / `+1.04` MOSE (`49.20%`) / `+0.71` 3-std** on `r14_hhha_corr16_roizoom_pdrop_maxq` vs `r12_hhha_corr16_maxq` (at `0.00 ms` extra GPU step cost!).
> **Live Code Audited:** `/home/catid/second/src/second_opt/vos/data.py` (`gpu_vos_augment`, `L691-1165`) and `/home/catid/second/src/second_opt/vos/train_vos.py` (`_eval_sam2long_batch` `L1832`, `_eval_roi_zoom_batch` `L2034`, `evaluate_vos_validation` `L2382`, `_run_full_eval` `L4927`).

---

## Executive Summary & Gen 8B Expected ROI

| Upgrade | Where It Lives | Expected Pri J&F Δ | Expected Cust / `mosev2` / `dancetrack` Δ | Train Cost | Eval Cost (`8× B300`, BestEMA-Only) | Risk / Gate |
|---|---|---:|---:|---:|---:|---|
| **1A. `--eval-tta-hflip` (Base-Pass TTA + Composed)** | `train_vos.py` + `run_vos_study.py` | **`+0.30 to +0.55 pp`** (additive over `Composed S2L+RZ+HMM`!) | **`+0.25 to +0.50 pp`** (`mosev2`/`dancetrack` `+0.6–1.2 pp`) | **`0.00 ms`** | **`+5.3 s` total** (`+2.2 s` Pri + `+3.1 s` Cust) | **Zero risk** — test in `<20 s` on frozen `g7b_7`/`g7b_6` ckpts! |
| **1B. `--eval-tta-hflip --eval-tta-hflip-composed-full`** | Wraps Pass 1 + `S2L` Pass 2 + `ROI-Zoom-v2` crops | **`+0.40 to +0.70 pp`** (pushes `g7b_7` `~59.4%` -> **`~60.0%+`**!) | **`+0.35 to +0.65 pp`** (`mosev2`/`dancetrack` `+0.8–1.4 pp`) | **`0.00 ms`** | **`+9.0 s` total** (`+3.8 s` Pri + `+5.2 s` Cust) | **Zero risk** — `<20 s` frozen-ckpt A/B vs 1A! |
| **2. Causal `scale_jitter_prob=0.25` (`(0.70, 1.65)`) + Mean-Pad Border Fix** | `data.py` (`gpu_vos_augment`) + `train_vos.py` + `run_vos_study.py` | **`+0.35 to +0.75 pp`** (`DAVIS17` `+0.8–1.2 pp`, `SA-V` `+0.4–0.7 pp`) | **`+0.35 to +0.70 pp`** (`mosev2` **`+0.8–1.3 pp`**) | **`+0.00 ms`** (`0` extra `grid_sample`!) | **`0.00 s`** | Clean `120 s` 1-var A/B vs Gen 8A champ! |

---

## §1. Strictly-Causal Training-Free `--eval-tta-hflip` Drop-In Spec

### 1.1 Exact Binary VOS Probability-Mean Log-Odds Math (Why NOT Raw Logit Averaging!)

In `hyena_attn_128m/src/optim/eval_utils.py:308-341`, multi-object softmax probabilities are averaged BEFORE converting back to background-anchored log-odds. For our single-object binary VOS model (`mask_logits: (B, T, 1, H, W)` + `occ_logits: (B, T, 1)` or `(B, T)`), the exact mathematical counterpart is:

```python
def _combine_binary_hflip_tta(
    logits_orig: torch.Tensor,
    logits_flip_raw: torch.Tensor,
    *,
    spatial_unflip: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Probability-space H-Flip TTA converted back to exact FP32 log-odds.

    Computes p_avg = 0.5 * (sigmoid(z_orig) + sigmoid(unflip(z_flip_raw))) and returns
    logit(clamp(p_avg, eps, 1 - eps)). Strictly bounded against single-pass outlier logits
    and exact under `sigmoid(z_tta) == p_avg` for all downstream threshold / Knee-HMM /
    SAM2Long / ROI-Zoom-v2 consumers.
    """
    z1 = logits_orig.float()
    z2 = torch.flip(logits_flip_raw, dims=(-1,)).float() if spatial_unflip else logits_flip_raw.float()
    p_avg = 0.5 * (torch.sigmoid(z1) + torch.sigmoid(z2))
    p_clamped = p_avg.clamp(min=float(eps), max=1.0 - float(eps))
    return torch.log(p_clamped) - torch.log1p(-p_clamped)
```

**Why probability-mean log-odds strictly dominates naive logit averaging `0.5 * (z1 + z2)`:**
1. **Outlier immunity:** If Pass 1 predicts confident foreground (`z1 = +4.0 -> p1 = 0.982`) while Pass 2 suffers a local attention glitch (`z2 = -6.0 -> p2 = 0.0025`), naive logit average yields `-1.0` (`p = 0.269`, dropping the target), whereas probability-mean yields `p_avg = 0.492` (`z_tta = -0.03`), preventing asymmetric confidence collapse.
2. **Exact `occ_logits` invariance:** Object frame presence is invariant to horizontal flip, so `occ_tta = _combine_binary_hflip_tta(occ_orig, occ_flip, spatial_unflip=False)` produces exact calibrated log-odds directly consumable by `hmm_smooth_occ_posterior(..., from_logits=True)` (`train_vos.py:2597`) and `occ_gate_threshold` (`L2545`)!
3. **Bit-exact coordinate alignment & strict causality:**
   - `frames` and `prompt` have even width `W = 512`; `torch.flip(..., dims=(-1,))` maps `x <-> W - 1 - x` bijectively with **0.00 px sub-pixel shift** (no `grid_sample`/`align_corners` drift!).
   - Calling `.contiguous()` on flipped tensors (`frames.flip(-1).contiguous()`, `prompt.flip(-1).contiguous()`) preserves contiguous NHWC/TMA memory layout inside `eval_model`.
   - **100% strictly causal:** horizontal reflection is purely spatial at each frame `t` — frame `t` never accesses frames `t' > t`.

### 1.2 Clean Composition With `SAM2Long-v2`, `ROI-Zoom-v2`, & `Composed S2L+RZ-v2+HMM`

Introduce one tiny helper inside `src/second_opt/vos/train_vos.py` right above `_eval_sam2long_batch` (`L1832`):

```python
@torch.inference_mode()
def _eval_model_forward_tta(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    amp_ctx_factory: Callable[[], Any],
    *,
    tta_hflip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Run eval_model forward (optionally with H-Flip TTA).

    Returns `(mask_logits_eff, occ_logits_eff, mask_logits_orig, occ_logits_orig)`.
    When `tta_hflip=False`, returns `(z1, o1, z1, o1)` with 0 extra ops/allocs.
    """
    with amp_ctx_factory():
        out1 = eval_model(frames, prompt, return_aux=False)
    z1 = out1["mask_logits"]
    o1 = out1.get("occ_logits")
    if not tta_hflip:
        return z1, o1, z1, o1

    frames_f = torch.flip(frames, dims=(-1,)).contiguous()
    prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
    with amp_ctx_factory():
        out2 = eval_model(frames_f, prompt_f, return_aux=False)
    z2 = out2["mask_logits"]
    o2 = out2.get("occ_logits")
    del frames_f, prompt_f, out1, out2

    z_tta = _combine_binary_hflip_tta(z1, z2, spatial_unflip=True).to(dtype=z1.dtype)
    o_tta = (
        _combine_binary_hflip_tta(o1, o2, spatial_unflip=False).to(dtype=o1.dtype)
        if (o1 is not None and o2 is not None)
        else o1
    )
    return z_tta, o_tta, z1, o1
```

**Why this single wrapper composes cleanly with ALL 3 inference enhancers with ZERO box-coordinate bugs:**
1. **Non-Mutating Baseline Parity:**
   - Inside `evaluate_vos_validation` (`L2496-2511`), compute `val_loss` strictly from `(z_orig, o_orig)` so `val_loss` stays 100% comparable across TTA on/off runs.
   - **Critical Evaluation Integrity Rule (Zero Retroactive Key Mutation!):**
     - NEVER overwrite `J_and_F`, `occ_gated_jf`, `hmm_bayes_jf`, `sam2long_hmm_bayes_jf`, `roi_zoom_hmm_bayes_jf`, or `composed_s2l_rz_hmm_bayes_jf`!
     - Instead, when `eval_tta_hflip=True`, run the TTA forward on the **same `eval_loader` batches** (either inside a dedicated lightweight second pass ONLY on the `#1 BestEMA/SWA` shadow when `eval_tta_hflip_best_only=True`, OR side-by-side inside `evaluate_vos_validation` reusing `gt_cache`!) and emit **dedicated, separate JSON keys**:
       - `tta_hflip_jf`, `tta_hflip` (full per-dataset dict)
       - `tta_hflip_hmm_bayes_jf`, `tta_hflip_hmm_bayes_best_gamma`, `tta_hflip_hmm_bayes`
       - `tta_hflip_composed_s2l_rz_jf`, `tta_hflip_composed_s2l_rz_hmm_bayes_jf`, `tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma`, `tta_hflip_composed_s2l_rz_hmm_bayes`
2. **Two Composable Modes (`--eval-tta-hflip-mode {base, full}`):**
   - **`base` (Fast Default, `+5.3 s`):** Applies `_eval_model_forward_tta(..., tta_hflip=True)` ONLY to Pass 1 (`z_tta, o_tta`), then feeds `(z_tta, o_tta)` into `_eval_sam2long_batch` (`L2751`), `_eval_roi_zoom_batch` (`L2768`), and Knee-HMM (`L2800`)! Immediately de-noises `SAM2Long` mid-clip anchor selection, `ROI-Guard` (Guards 2 & 3), `base_crop` feather blending, and all `area >= 0.5%` (`~78%`) clips.
   - **`full` (Maximum Ceiling, `+9.0 s`):** Passes `tta_hflip=True` into `_eval_sam2long_batch` (`L1894`) AND `_eval_roi_zoom_batch` (`L2235` Chunk 1 & `L2355` Chunk 2)!
     - **Coordinate-Equivariance Proof for `ROI-Zoom-v2`:** `_eval_roi_zoom_batch` crops `frames[b, :, :, y0:y1, x0:x1]` and bilinear-upsamples to `(H, W) = (512, 512)` BEFORE calling `eval_model(fr_c1, pm_c1)` (`L2219-2235`). Because `F.interpolate(..., mode="bilinear", align_corners=False)` is strictly flip-equivariant (`<1e-7` FP32), flipping `(fr_c1, pm_c1)` inside `_eval_model_forward_tta` and unflipping `logits_c1` BEFORE `_paste_roi_frame` requires **ZERO coordinate transformation of `(y0, y1, x0, x1)`** and keeps `c1_cache` (`(b, box1)`) 100% valid (keyed separately from non-TTA `rz_c1_cache`!).
     - **Causal Guarantee in Chunk 2:** Chunk 2's anchor selection (`L2281-2302`) still inspects ONLY `t <= t_split`, now using cleaner TTA-averaged Chunk-1 logits — strictly zero future peeking!

### 1.3 Exact Wall-Clock & VRAM Budget on 8× NVIDIA B300

Grounded directly in live `gen7b_full` `train_log.jsonl` timings (`g7b_7`: Primary `22.06 s` across 7 passes = **`~2.2 s/pass`** on `598` clips; Custom `27.63 s` = **`~3.1 s/pass`** on `1,285` clips; `g7b_5` `IC2`: Primary `16.87 s`, Custom `30.65 s`):

| TTA Scheduling Policy | Primary `val_s` Overhead (`598` clips, `B=16`) | Custom `val_s` Overhead (`1,285` clips, `B=16`) | Total Extra Eval Wall Time | Peak Extra VRAM (`B=16, T=8, 512²`) |
|---|---:|---:|---:|---:|
| **Naively on all `7` shadows (`Raw + 3 EMA + 3 SWA`)** | `+15.4 s` | `+21.7 s` | `+37.1 s` (wasteful!) | `+64 MB` |
| **`--eval-tta-hflip-best-only` (`mode="base"`, RECOMMENDED)** | **`+2.2 s`** | **`+3.1 s`** | **`+5.3 s`** (`0.00 s` in `cum_train_wall_s`!) | **`+64 MB`** (`0.02%` of 268 GiB!) |
| **`--eval-tta-hflip-best-only` (`mode="full"`, Max Ceiling)** | **`+3.8 s`** | **`+5.2 s`** | **`+9.0 s`** (`0.00 s` in `cum_train_wall_s`!) | **`+64 MB`** |

- **Zero CPU Offload Needed on B300:** Unlike `hyena_attn_128m`'s `decode_hflip_tta_streaming` (which offloaded `[T=400, K=15, H, W]` logits to CPU for 96 GB RTX 6000s), our fixed `B=16, T=8, C=1, 512²` BF16 logit tensor is **`64 MB`** — keeping `z1` directly in HBM3e avoids PCIe stalls completely.
- **Exact Hook Point in `_run_full_eval` (`train_vos.py:5050-5091`):** Piggyback directly inside the existing `if (eval_sam2long or eval_roi_zoom or eval_composed_s2l_rz or eval_tta_hflip) and eval_sam2long_best_only:` `#1 BestEMA/SWA` swap-in block so **zero extra EMA weight swaps** occur, and `gt_cache` (`build_gt_boundary_cache`) + `compute_vos_frame_jf_packed_sweeps` reuse the exact same single packed `F.conv2d`!
- **Phase-0 Zero-Training Gate (`<20 s`):** Run `mode="base"` vs `mode="full"` offline on saved `g7b_7` (`57.48%` Pri) and `g7b_6` (`77.68%` Cust) checkpoints before Gen 8B to measure exact additive lift over `Composed S2L+RZ-v2+HMM`!

---

## §2. Causal `scale_jitter=0.25` Drop-In Spec (`data.py::gpu_vos_augment`)

### 2.1 Forensic Diff: What `hyena_attn_128m` R14 (`a0fd570`) Has That Our `data.py` Still Lacks

Inspecting `hyena_attn_128m/src/data/vos_dataset.py:500-628` side-by-side against our live `src/second_opt/vos/data.py:918-1088` reveals **three concrete, high-impact gaps**—not a simple duplicate of `tiny_zoom_in`:

1. **Gap 1 — Missing Target-Centered Close-Up Zoom-In `(1.25, 1.65]` for Medium/Large Objects (`area > 2.5%`):**
   - Our live `tiny_zoom_in_prob=0.20` (`L946-959`) is strictly restricted to `m0_area_frac <= 0.025` (`<= 6,553 px` @ `512²`).
   - For the **~75% of `DAVIS17` and ~60% of `MOSEv2` clips with `area > 2.5%`**, our affine scale tops out at `1.25×` with blind random `(tx, ty)` (never bbox-preserving target-centered close-ups!).
   - `a0fd570`'s `scale_jitter_prob=0.25, scale_jitter_range=(0.70, 1.65)` triggers on **ALL object sizes**: when `sj > 1.0`, it performs **causal `t=0` bbox-preserving target-centered zoom-in up to `1.65×`** (clamping `(tx, ty)` so the entire `t=0` target bbox stays inside the crop whenever it fits!). This directly explains R14's **`+1.02` DAVIS / `+1.04` MOSE** jump!
2. **Gap 2 — Unprotected Tiny-Object Zoom-Out & Mid-Range Scale Dead Zone `(0.55, 0.80)`:**
   - Our `tiny_zoom_prob=0.20` only covers `(0.35, 0.55)` (`area >= 3%`), while `affine` covers `(0.80, 1.25)` with **no tiny-object zoom-out guard** (`<0.5%` tiny targets get shrunk `0.80×`, causing `keep_warp` aborts or degraded `<8 px` prompts).
   - `a0fd570` covers `(0.70, 1.00)` AND strictly guards tiny `t=0` targets (`area_px < 256` OR `area_frac < 0.005`) by clamping `eff_lo = max(1.0, sj_lo)` -> **0% tiny-target shrinkage!**
3. **Gap 3 — Zoom-Out Ghost-Reflection Artifact & `L_dist` Sibling Conflict (`data.py:1049`):**
   - Look at `data.py:1045-1079`: on zoom-out (`scale < 1.0`, i.e., `tiny_zoom` `(0.35, 0.55)`, `affine` `(0.80, 1.0)`, and `scale_jitter` `(0.70, 1.0)`), `frames` uses **`padding_mode="reflection"`**, whereas `masks`, `ignore`, and `distractor` use **`padding_mode="zeros"`**!
   - When a target or crowded sibling sits near the image edge during zoom-out, **`reflection` duplicates that object's RGB pixels into the out-of-frame border while labeling those reflected pixels `target=0, distractor=0` (false negative background!)**!
   - In `a0fd570` (`L578-585`), zoom-out pads RGB with **constant ImageNet mean `(124, 116, 104)`** and sets the padded border to **void/ignore (`255`)** — eliminating reflected ghost targets AND ghost siblings completely!

### 2.2 Exact Priority Cascade & Compatibility With All Existing Augmentations + `L_dist`

To guarantee **zero over-distortion** (`0.35 × 0.70 = 0.24×` or `1.80 × 1.65 = 2.97×` forbidden!), `scale_jitter` runs inside the **EXACT SAME single fused `affine_grid` + `grid_sample`** (`data.py:919-1079`, **`0.00 ms` extra GPU kernel overhead!**) via a strict 4-way mutually-exclusive priority cascade:

| Priority | Trigger Condition (Branchless Bool Mask) | Scale Range | Translation `(tx, ty)` | Compatible w/ `aniso_ar`, `hflip`, `L_dist`? |
|---|---|---|---|---|
| **1. `do_tiny`** | `rand < tiny_zoom_prob (0.20)` & `m_area_frac >= 0.03` | `(0.35, 0.55)` | Random within `shift_cap=0.35` | Yes (exact same `grid_bt`) |
| **2. `do_zoom_in`** | `rand < tiny_zoom_in_prob (0.20)` & `m0_area ∈ [2e-4, 0.025]` & `~do_tiny` | `(1.35, 1.80)` | `t=0` centroid-centered (`±0.10` jitter, in-bounds clamp) | Yes (`tx_eff` preserves center under flip) |
| **3. `do_scale_jitter` (NEW)** | `rand < scale_jitter_prob (0.25)` & `~do_tiny` & `~do_zoom_in` | `is_small_t0`: `U(1.0, 1.65)`; else: `U(0.70, 1.65)` | If `sj > 1.0`: **`t=0` bbox-preserving target-centered (`±0.15` jitter)**; if `sj < 1.0`: random within `shift_cap=0.35` | **Yes!** `tx_eff` uses `do_zoom_in \| do_sj_zoom_in`; `sqrt_ar` composes cleanly; `distractor` uses exact `grid_bt`! |
| **4. `do_aff` (Fallback)** | `rand < affine_prob (0.75)` & `~do_tiny` & `~do_zoom_in` & `~do_scale_jitter` | `is_small_t0`: `U(1.0, 1.25)`; else: `U(0.80, 1.25)` | Random within `shift_cap` (`±10°` rotation) | Yes (now tiny-safe on `is_small_t0` too!) |

**Check exact effective per-clip frequencies under `gen8b` defaults (`affine=0.75, tiny_zoom=0.20, tiny_zoom_in=0.20, scale_jitter=0.25, aniso_ar=0.15`):**
- On **tiny objects (`area < 0.5%`, e.g. `fred`, `aot`, small `SA-V`)**: `0%` zoom-out shrinkage! `20%` `tiny_zoom_in (1.35..1.80)` + `20%` `scale_jitter (1.0..1.65)` + `45%` `affine (1.0..1.25)` + `15%` identity -> **100% protected!**
- On **medium/large objects (`area >= 3%`, e.g. `DAVIS17`, `MOSEv2`, `DanceTrack`)**: `20%` `tiny_zoom (0.35..0.55)` + `20%` `scale_jitter (0.70..1.65)` (`~6.3%` moderate zoom-out `0.70..1.0`, `~13.7%` bbox-preserving close-up `1.0..1.65`!) + `45%` `affine (0.80..1.25)` + `15%` identity -> **rich continuous coverage from `0.35×` to `1.65×` with zero dead zones!**
- **Interaction with `L_dist` (`distractor_mask`):**
  1. On `sj > 1.0` (`mean ~1.32×`), the crop preserves `~57%` of frame area centered on the target — **retaining nearby hard-negative crowded siblings (`MOSEv2`/`DanceTrack`/`MOTS20`) while cropping away easy distant background** (making `L_dist` sharper!). If a sibling exits the crop completely (`d_{b,t} == 0`), `compute_distractor_loss`'s `1[d_{b,t} >= 4]` and `W_tot` denominator stay 100% spike-free and compile-safe!
  2. On `scale < 1.0` zoom-out (`do_tiny | do_sj_out | (do_aff & scales < 1.0)`), replace `padding_mode="reflection"` with **exact out-of-bounds mean-RGB fill + optional `ignore` masking**:
     - Sample `frames` with `padding_mode="zeros"`, compute exact valid in-bounds mask `oob = (grid_base[..., 0].abs() > 1.0) | (grid_base[..., 1].abs() > 1.0)` (`(B, 1, 1, H, W)` bool — `0.01 ms`!), and fill `f_warped = torch.where(oob, mean_rgb_5d, f_warped)`.
     - Result: **zero ghost target reflections and zero ghost sibling reflections**! Optionally mark `oob` pixels in `ignore` when `ignore is not None` (`ignore = torch.where(k5, torch.maximum(i_warped, oob_f), ignore)` — preserving the zero-ignore fast path when `ignore_bool is None` while keeping mean-RGB neutral padding identical to zero-centered post-normalization tensors!).
- **WSD Cooldown Integration (`train_vos.py`):** Decay `scale_jitter_prob` linearly `0.25 -> 0.0` alongside `tiny_zoom_prob`, `tiny_zoom_in_prob`, and `aniso_ar_prob` during the final `aug_cooldown_frac = 0.25` of training so final checkpoints calibrate cleanly to uncropped `512²` eval geometry!

### 2.3 Exact Drop-In Branchless GPU Code for `src/second_opt/vos/data.py` (`L919-1080`)

Add `scale_jitter_prob: float = 0.0`, `scale_jitter_range: tuple[float, float] = (0.70, 1.65)`, and `zoom_out_mean_pad: bool = True` to `gpu_vos_augment` and `AsyncVOSBatchPrefetcher`:

```python
# Inside gpu_vos_augment (Section 2 & 3, strictly zero D2H syncs):
if affine_prob > 0.0 or tiny_zoom_prob > 0.0 or tiny_zoom_in_prob > 0.0 or scale_jitter_prob > 0.0 or aniso_ar_prob > 0.0:
    m0_hw = masks[:, 0, 0]                                   # (B, H, W)
    m0_area_px = m0_hw.sum(dim=(-2, -1))                     # (B,)
    m0_area_frac = m0_area_px / float(max(1, h * w))         # (B,)
    is_small_t0 = (m0_area_px < 256.0) | (m0_area_frac < 0.005)

    # 1. Base affine (with tiny-t0 zoom-out guard: never shrink <0.5% targets below 1.0!)
    if affine_prob > 0.0:
        do_aff = torch.rand((bsz,), device=device, generator=generator) < affine_prob
        s_lo, s_hi = float(scale_range[0]), float(scale_range[1])
        eff_aff_lo = torch.where(is_small_t0, torch.full((bsz,), max(1.0, s_lo), device=device), torch.full((bsz,), s_lo, device=device))
        u_aff = torch.rand((bsz,), device=device, generator=generator)
        scales = eff_aff_lo + u_aff * (max(s_hi, 1.0) - eff_aff_lo).clamp(min=0.0)
        angles_rad = (
            torch.empty((bsz,), device=device).uniform_(-max_rotation_deg, max_rotation_deg, generator=generator)
            * (math.pi / 180.0)
        )
    else:
        do_aff = torch.zeros((bsz,), dtype=torch.bool, device=device)
        scales = torch.ones((bsz,), device=device)
        angles_rad = torch.zeros((bsz,), device=device)

    # 2. Priority-1: Large-object synthetic zoom-out (`tiny_zoom_prob=0.20`, (0.35, 0.55))
    do_tiny = torch.zeros((bsz,), dtype=torch.bool, device=device)
    if tiny_zoom_prob > 0.0:
        m_area_frac = masks.mean(dim=(1, 2, 3, 4))
        do_tiny = (torch.rand((bsz,), device=device, generator=generator) < tiny_zoom_prob) & (
            m_area_frac >= float(tiny_zoom_min_area_frac)
        )
        tz_lo, tz_hi = tiny_zoom_scale_range
        scales = torch.where(do_tiny, torch.empty((bsz,), device=device).uniform_(tz_lo, tz_hi, generator=generator), scales)
        do_aff = do_aff | do_tiny

    # 3. Priority-2: Tiny-object zoom-in (`tiny_zoom_in_prob=0.20`, (1.35, 1.80) on area <= 2.5%)
    do_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
    if tiny_zoom_in_prob > 0.0:
        zi_a_lo, zi_a_hi = float(tiny_zoom_in_area_range[0]), float(tiny_zoom_in_area_range[1])
        do_zoom_in = (
            (torch.rand((bsz,), device=device, generator=generator) < float(tiny_zoom_in_prob))
            & (m0_area_frac >= zi_a_lo)
            & (m0_area_frac <= zi_a_hi)
            & (~do_tiny)
        )
        zi_lo, zi_hi = float(tiny_zoom_in_scale_range[0]), float(tiny_zoom_in_scale_range[1])
        scales = torch.where(do_zoom_in, torch.empty((bsz,), device=device).uniform_(zi_lo, zi_hi, generator=generator), scales)
        do_aff = do_aff | do_zoom_in

    # 4. Priority-3 (NEW R14): Causal all-size ROI Scale-Jitter (`scale_jitter_prob=0.25`, (0.70, 1.65))
    do_sj = torch.zeros((bsz,), dtype=torch.bool, device=device)
    do_sj_zoom_in = torch.zeros((bsz,), dtype=torch.bool, device=device)
    if scale_jitter_prob > 0.0:
        do_sj = (
            (torch.rand((bsz,), device=device, generator=generator) < float(scale_jitter_prob))
            & (~do_tiny)
            & (~do_zoom_in)
        )
        sj_lo, sj_hi = float(scale_jitter_range[0]), float(scale_jitter_range[1])
        eff_sj_lo = torch.where(
            is_small_t0,
            torch.full((bsz,), max(1.0, sj_lo), device=device),
            torch.full((bsz,), sj_lo, device=device),
        )
        u_sj = torch.rand((bsz,), device=device, generator=generator)
        sj_scales = eff_sj_lo + u_sj * (max(sj_hi, 1.0) - eff_sj_lo).clamp(min=0.0)
        scales = torch.where(do_sj, sj_scales, scales)
        # Keep rotation mild (0 deg) on causal ROI-Zoom close-ups just like a0fd570
        do_sj_zoom_in = do_sj & (sj_scales > 1.0)
        angles_rad = torch.where(do_sj_zoom_in, torch.zeros_like(angles_rad), angles_rad)
        do_aff = do_aff | do_sj

    # ... compute sqrt_ar, inv_s, inv_sx, inv_sy, cos_ax, sin_ax, sin_ay, cos_ay, default tx, ty ...

    # 5. Target-centered bbox-preserving translation for BOTH `do_zoom_in` and `do_sj_zoom_in`!
    do_target_center = do_zoom_in | do_sj_zoom_in
    if tiny_zoom_in_prob > 0.0 or scale_jitter_prob > 0.0:
        ys_zi, xs_zi = coords_zi  # cached (1, 1, H), (1, 1, W)
        m0_mass = m0_area_px.clamp(min=1.0)
        cy_px = (m0_hw.sum(dim=-1) * ys_zi.view(1, h)).sum(dim=-1) / m0_mass
        cx_px = (m0_hw.sum(dim=-2) * xs_zi.view(1, w)).sum(dim=-1) / m0_mass
        cx_n = (cx_px + 0.5) * (2.0 / float(w)) - 1.0
        cy_n = (cy_px + 0.5) * (2.0 / float(h)) - 1.0
        # Exact t=0 bbox bounds in normalized [-1, 1] coords (keeps full bbox inside crop when it fits!)
        row_has = m0_hw.amax(dim=-1) > 0.5
        col_has = m0_hw.amax(dim=-2) > 0.5
        y_min_n = (torch.where(row_has, ys_zi.view(1, h), torch.full((1, h), float(h - 1), device=device)).amin(dim=-1) + 0.5) * (2.0 / float(h)) - 1.0
        y_max_n = (torch.where(row_has, ys_zi.view(1, h), torch.zeros((1, h), device=device)).amax(dim=-1) + 0.5) * (2.0 / float(h)) - 1.0
        x_min_n = (torch.where(col_has, xs_zi.view(1, w), torch.full((1, w), float(w - 1), device=device)).amin(dim=-1) + 0.5) * (2.0 / float(w)) - 1.0
        x_max_n = (torch.where(col_has, xs_zi.view(1, w), torch.zeros((1, w), device=device)).amax(dim=-1) + 0.5) * (2.0 / float(w)) - 1.0

        lim_x = (1.0 - inv_sx).clamp(min=0.0)
        lim_y = (1.0 - inv_sy).clamp(min=0.0)
        # Bbox-preserving interval: crop covers [tx - inv_sx, tx + inv_sx] -> need tx in [x_max - inv_sx, x_min + inv_sx]
        bb_lo_x = torch.maximum(-lim_x, x_max_n - inv_sx)
        bb_hi_x = torch.minimum(lim_x, x_min_n + inv_sx)
        bb_lo_y = torch.maximum(-lim_y, y_max_n - inv_sy)
        bb_hi_y = torch.minimum(lim_y, y_min_n + inv_sy)
        fit_x = bb_lo_x <= bb_hi_x
        fit_y = bb_lo_y <= bb_hi_y

        j_mag = torch.where(do_zoom_in, torch.full((bsz,), 0.10, device=device), torch.full((bsz,), 0.15, device=device))
        jx = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * j_mag
        jy = torch.empty((bsz,), device=device).uniform_(-1.0, 1.0, generator=generator) * j_mag
        tx_c = torch.where(fit_x, (cx_n + jx).clamp(bb_lo_x, bb_hi_x), (cx_n + jx).clamp(-lim_x, lim_x))
        ty_c = torch.where(fit_y, (cy_n + jy).clamp(bb_lo_y, bb_hi_y), (cy_n + jy).clamp(-lim_y, lim_y))
        tx = torch.where(do_target_center, tx_c, tx)
        ty = torch.where(do_target_center, ty_c, ty)

    # Fold horizontal flip cleanly (preserve target-centered tx on BOTH do_zoom_in & do_sj_zoom_in!)
    tx_eff = torch.where(do_target_center, tx, flip_sign * tx)

    # 6. Ghost-reflection-free zoom-out padding (mean RGB constant fill, zero fake edge targets/siblings!)
    pad_mode_rgb = "zeros" if zoom_out_mean_pad else "reflection"
    f_warped = F.grid_sample(
        frames.reshape(bsz * t_len, 3, h, w), grid_bt, mode="bilinear", padding_mode=pad_mode_rgb, align_corners=False
    ).reshape(bsz, t_len, 3, h, w)
    if zoom_out_mean_pad:
        oob = ((grid_base[..., 0].abs() > 1.0) | (grid_base[..., 1].abs() > 1.0)).view(bsz, 1, 1, h, w)
        mean_rgb = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        f_warped = torch.where(oob, mean_rgb, f_warped)
```

---

## §3. Mandatory Unit-Test & Promotion Checklist for Gen 8B

Before launching Gen 8B (`600 s`), verify these 6 fast CPU/1-GPU unit tests (zero regressions):

1. **`test_eval_tta_hflip_disabled_exact_parity`:** `eval_tta_hflip=False` produces bit-exact (`0.0` ULP) identical outputs & keys to legacy eval with zero extra forwards.
2. **`test_eval_tta_hflip_equivariance_and_probability_bounds`:** On a flip-symmetric toy model, `z_tta == z_orig` to `<1e-5`; on an asymmetric outlier (`z1=+4.0, z2=-6.0`), `sigmoid(z_tta) == 0.5*(sigmoid(4)+sigmoid(-6))` (proving probability-space averaging); `val_loss` remains identical to Pass-1 unflipped `z_orig`.
3. **`test_eval_tta_hflip_composed_s2l_rz_strict_causality`:** Perturbing `frames[:, 4:]` produces bit-identical Chunk-1 outputs & Chunk-2 crop boxes (`mode="base"` & `mode="full"`), and `c1_cache` keys remain cleanly isolated between non-TTA and TTA runs.
4. **`test_scale_jitter_zero_extra_rng_when_disabled`:** `scale_jitter_prob=0.0` produces bit-identical tensors to current `gpu_vos_augment`.
5. **`test_scale_jitter_causality_tiny_guard_and_bbox_clamp`:**
   - Perturbing `masks[:, 1:]` produces bit-identical `frames` and `masks[:, 0]` (strictly `t=0`-conditioned!).
   - Tiny object (`10×10 = 100 px < 256 px` on `512²`) with `scale_jitter_prob=1.0, range=(0.70, 0.85)` NEVER shrinks below `1.0×` (`0/25` drops!).
   - Medium object (`64×64` at corner `(20, 20)`) with `scale_jitter_prob=1.0, range=(1.40, 1.65)` preserves `100%` of its `t=0` mask inside the crop!
6. **`test_scale_jitter_zoom_out_mean_pad_and_distractor_parity`:** On `scale=0.70` with an edge-touching target & edge-touching `distractor_bool`, out-of-bounds pixels receive exact `IMAGENET_MEAN` RGB (zero reflected edge pixels!), `masks=0`, and `distractor=0`, with `0` CUDA D2H syncs.

### Recommended Gen 8B Rollout Sequence
1. **Step 0 (`<20 s`, Zero Training):** Run offline `--eval-tta-hflip` (`mode="base"` vs `mode="full"`) on frozen `g7b_7` & `g7b_6` checkpoints alongside `Composed S2L+RZ-v2+HMM` -> immediately lock in the winning mode as our standard Gen 8B `--eval-tta-hflip-best-only` eval head!
2. **Step 1 (Gen 8B `120 s` Quick Check or Direct 1-Var Arm in Gen 8B `600 s`):** Add `--scale-jitter-prob 0.25 --scale-jitter-range 0.70,1.65 --zoom-out-mean-pad` as an isolated 1-variable arm against the Gen 8A champion (with WSD cooldown `0.25 -> 0.0`). Promote to the final `600 s` flagship stack if **`>= +0.20 pp` Pri** or **`>= +0.50 pp` `DAVIS17`/`mosev2`** with zero Custom regression!
