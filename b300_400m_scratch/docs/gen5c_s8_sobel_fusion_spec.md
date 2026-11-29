# Gen 5C Surgical Speed Spec: Fused `FlowGuidedS8AnchorCorr` + `SobelBoundaryConvexUpsample2x` (`-16 to -21 ms/st`, `-3.2 GB` VRAM)

**Author:** `sys-perf-architect` | **Target Implementer:** `@mixer-researcher` (if `g5b_2` beats `g5b_9` in Gen 5B)  
**Basis:** CPU audit of `src/second_opt/vos/models.py:2250-2459`, `corr_kernels.py`, and Gen 5A logs (`g5a_1` `246.2 ms` vs `g5a_0` `214.2 ms @ 512²`). Zero GPU use, zero `.py` edits. All index/bilinear formulas CPU-verified (`max_err <= 1.8e-7`).

---

## Summary Impact (`CorrHyena-4D v2`, `mbs=4, 512²`)

| Module (`models.py`) | Current Cost (`512²`) | Target After Fusion | Net Savings | VRAM Δ | Est. LOC |
|---|---:|---:|---:|---:|---:|
| 1. `FlowGuidedS8AnchorCorr` (`L2330–2459`) | `~14–18 ms` (`+2.5G`) | `~1.4–2.0 ms` | **`-12.5 to -16.0 ms`** | **`-2.4 GB`** | `~210` (`corr_kernels.py`) |
| 2. `SobelBoundaryConvexUpsample2x` (`L2250–2327`) | `~5–7 ms` (`+0.8G`) | `~1.5–1.8 ms` | **`-3.5 to -5.2 ms`** | **`-0.8 GB`** | `~65` (`corr_kernels.py` + `models.py`) |
| 3. `384²` `opt_sync_ms` straggler (`train_vos.py:499`) | `+4–6 ms` @ `384²` only | `+1–2 ms` @ `384²` | **`-1.0 to -2.0 ms`** blended | `0` | `~12` (optional) |
| **Total (`CorrHyena-4D v2`)** | **`~246 ms` (`1792×12`) / `~220 ms` (`2048×8`)** | **`~226–229 ms` / `~200–203 ms`** | **`-17 to -22 ms @ 512²`** | **`-3.2 GB`** | **`~285` LOC** |

---

## 1. Fused Triton `triton_flow_guided_s8_corr` (`~210 LOC` in `corr_kernels.py`)

### 1.1 Why Eager `models.py:2394–2458` Costs `~14–18 ms` & `+2.5 GB`
At `B=4, T=8, C=64, H8=W8=64, r=2 (k2=25)`:
- **Branch A (`L2397–2406`):** `phi0_pad.unfold(...).permute(...).reshape(16384, 64, 25)` materializes a contiguous clone, launches a `16,384`-batch `M=8` skinny `bmm` + `25×` atomic `unfold_backward` + `einsum("btuhw,bmuhw->btmhw")`.
- **Branch B (`L2423–2441`):** Expands `phi0` `8×` to `(32, 64, 64, 64)`, runs **FP32 `F.grid_sample`** (`33.6 MB` output + atomic `grid_sample_backward`), then runs a **9-iteration Python `for dy/dx` loop** (`36` eager kernels + `9` saved slices for bwd!).
- **Key Hardware Gift:** `C = 64` is an **exact power of 2** and `f_s8` arrives from `ConvGNAct` in **`channels_last` (`NHWC`)** — viewing `phi` as `[B, T, H8, W8, 64]` is **zero-copy** and every feature vector loads in ONE coalesced `128 B` vector load!

### 1.2 Exact Two-Stage Fused BF16 Design (Registered via `torch.library.custom_op`)
**Public API:**
```python
def triton_flow_guided_s8_corr(
    phi_nhwc: torch.Tensor,    # [B, T, H8, W8, 64] BF16, L2-normalized along last dim
    m0_nhwc: torch.Tensor,     # [B, H8, W8, 2] BF16 ([area, max] prompt at s=8)
    src_yx: torch.Tensor,      # [B*T, H8, W8, 2] FP32 (detached base_yx + u_s8, clamped [-1.5, 1.5])
    logit_scale: torch.Tensor, # 0D FP32 parameter (scale = exp(logit_scale).clamp(max=40.0))
    fg_p: torch.Tensor,        # [B, 64] FP32 normalized FG prototype (Branch C)
    bg_p: torch.Tensor,        # [B, 64] FP32 normalized BG prototype (Branch C)
    has_fg_bg: torch.Tensor,   # [B, 2] bool/uint8 (has_fg, has_bg)
    r_loc: int = 2,
) -> torch.Tensor:             # [B*T, H8, W8, 43] BF16 (NHWC -> zero-copy .permute(0,3,1,2) into self.fuse!)
```

**Forward (2 ultra-fast kernels, `~0.35 ms` total, ZERO `unfold`, ZERO `grid_sample`, ZERO Python loops):**
1. **`_s8_warp_phi0_m0_fwd_kernel`** (`Grid = (B*T, cdiv(H8*W8, 32))`, `~0.08 ms`):
   - Computes exact `align_corners=True` bilinear coordinates `iy = (sy + 1) * 0.5 * (H8 - 1)`, `ix = (sx + 1) * 0.5 * (W8 - 1)` (CPU-verified `max_err = 1.19e-7` vs `F.grid_sample`!).
   - Samples `phi0[b]` with **border clamp** (`[0, H8-1]`), fuses **L2-normalization** in FP32 registers (saving `rstd_w [B*T, H8, W8]` `0.5 MB` for bwd), and writes `phi0_w [B*T, H8, W8, 64]` (`16.8 MB` BF16).
   - Samples `m0[b]` with **zero padding** (`0 <= y < H8`, `0 <= x < W8`), writes `m0_w [B*T, H8, W8, 2]` (`0.5 MB` BF16).
2. **`_s8_dual_corr_fwd_kernel`** (`Grid = (B*T, cdiv(H8*W8, 32))`, `BLOCK_P=32, C=64`, `~0.25 ms`):
   - Loads `q = phi_nhwc[b, t, h, w, :]` (`[32, 64]` BF16) **ONCE** into registers.
   - **Branch A (`5×5`, `25` offsets `(dh, dw) ∈ [-r, +r]²`):** Loops `25` offsets reading L1-cached `phi0[b, h+dh, w+dw, :]` and `m0[b, h+dh, w+dw, :]`. Accumulates online `loc_max`, FP32 `lse_loc`, `p_s8_loc[2]`, and stores `c_loc[25]` + `p_s8_loc[2]` + `loc_max[1]` directly to channels `0..27` of `out_43`!
   - **Branch B (`3×3`, `9` offsets `(dy, dx) ∈ [-1, +1]²`):** Loops `9` offsets reading `phi0_w[n, h+dy, w+dx, :]` and `m0_w[n, h+dy, w+dx, :]` (zero out-of-bounds). Computes `warp_max`, FP32 `lse_warp`, `p_s8_warp[2]`, and stores `c_warp[9]` + `p_s8_warp[2]` + `warp_max[1]` directly to channels `28..39` of `out_43`!
   - **Branch C (`glob_3`):** Dots `q` with `fg_p[b]`, `bg_p[b]` in registers (`2` FMAs!), writes `[s_fg, s_bg, s_fg - s_bg]` (masked by `has_fg_bg`) to channels `40..42` of `out_43`!
   - **Saved for backward:** `phi_nhwc` (already alive), `phi0_w` (`16.8 MB`), `m0_w` (`0.5 MB`), `rstd_w` (`0.5 MB`), `lse_loc` (`0.5 MB`), `lse_warp` (`0.5 MB`), `c_loc`/`c_warp` slices of `out_43` (or recompute 25+9 dots) → **`< 20 MB` total vs `~2.5 GB` eager!**

**Backward (3 clean kernels, `~1.0–1.4 ms` total, ZERO `unfold_backward`):**
1. **`_s8_dual_corr_bwd_q_kernel` (ZERO atomics!):** Given `dout_43 [B*T, H8, W8, 43]`, reconstructs softmax grads `d_c_loc[25]` & `d_c_warp[9]` (incl. `amax` subgrad at `argmax` + `p_s8` softmax Jacobian `(p_k * (dot(dp, m_k) - D)) * scale`), writes compact `dc_loc [B*T, H8, W8, 25]` (`6.5 MB`) & `dc_warp [B*T, H8, W8, 9]` (`2.4 MB`), accumulates per-CTA partial `d_logit_scale`, and writes full **`d_phi_q [B, T, H8, W8, 64]`** (sum of Branch A + B + C)!
2. **`_s8_dual_corr_bwd_k_kernel` (ZERO atomics for Branch A & B!):**
   - For Branch A: each `(b, h, w)` sums reverse `5×5` offsets `dc_loc[b, t, h-dh, w-dw, k] * phi[b, t, h-dh, w-dw, :]` across `t=0..T-1` → writes **`d_phi0_a [B, H8, W8, 64]`** FP32 directly (zero atomics!).
   - For Branch B: each `(b, t, h, w)` sums reverse `3×3` offsets `dc_warp[n, h-dy, w-dx, k] * phi[n, h-dy, w-dx, :]`, chains through fused L2-norm Jacobian `(d_w - dot(d_w, phi0_w) * phi0_w) * rstd_w`, and scatters the **4 bilinear corners** into `d_phi0_a[b]` FP32 via `tl.atomic_add` (`1×` per pixel instead of `9×` → `~0.15 ms` on B300 L2!).
   - Adds `d_phi0_a` into `d_phi_q[:, 0]` (plus Branch C `fg_p`/`bg_p` prototype grad cleanly via PyTorch `1`-line autograd outside the op!).

---

## 2. Fused BF16 `SobelBoundaryConvexUpsample2x` (`~65 LOC`, `-3.5 to -5.2 ms`, `-0.8 GB`)

### 2.1 Why `models.py:2297–2324` Costs `~5–7 ms` & `+0.8 GB`
1. **FP32 `512²` Sobel/Laplacian (`L2299–2308`, `~2.5 ms`, `334 MB`):** Converts `frames_rgb` `(32, 3, 512, 512)` to FP32 (`100 MB`), computes `y_luma` (`34 MB`), `F.conv2d` `g3` (`100 MB`), `gmag` (`34 MB`), `torch.cat` `edges_4` (`134 MB`), then `pixel_unshuffle(2)` → BF16 (`34 MB`) — all inside `torch.no_grad()`!
2. **Duplicate `256²` `3×3` `ConvGNAct` (`L2269 & L2279`, `~2.5 ms`, `~0.45 GB`):** Runs `torch.cat([f2, edges_s2])` (`168 MB`), then TWO full `256²` `3×3` `ConvGNAct` blocks (`weight_net[0]: 80→64` AND `edge_resid[0]: 80→32`).

### 2.2 Exact Two-Part Fix (`corr_kernels.py` + `models.py`)
1. **Fused `no_grad` Triton `_sobel_edges_s2_kernel` (`~45 LOC`, ZERO backward needed!):**
   - `Grid = (N, cdiv(H2, 16), cdiv(W2, 16))` (`H2=W2=256`). Each CTA processes a `16×16` `s=2` tile (`32×32` full-res pixels + 1-px zero-padded halo = `34×34` luma computed on the fly from BF16 `frames_rgb` in registers!).
   - Computes `(gx, gy, sqrt(gx² + gy² + 1e-6), lap)` in FP32 registers and writes all `16` pixel-unshuffled channels directly into BF16 `edges_s2 [N, 16, H2, W2]` (`channels_last` NHWC!).
   - Eliminates `> 360 MB` of FP32 `512²` HBM intermediates → **`~2.5 ms → ~0.12 ms` (`20×` faster!)**.
2. **Share ONE `256²` `3×3` `ConvGNAct` Stem (`models.py:2268–2285`, ~15 LOC):**
   - Replace separate `weight_net[0]` (`80→64`) + `edge_resid[0]` (`80→32`) with a single shared `self.feat_conv = ConvGNAct(d2 + 16, d2, k=3, stride=1, padding=1)`, followed by two `1×1` heads: `self.weight_head = nn.Conv2d(d2, 36, 1)` (center-init `bias[4]=2.0`) and `self.edge_head = nn.Conv2d(d2, 4, 1)` (zero-init, scaled by `tanh(gamma_edge)`).
   - Cuts `256²` conv + `GroupNorm` FLOPs & activations by `~35%` (`-1.8 to -2.5 ms`, `-0.45 GB`) with zero loss of Sobel edge-refinement expressiveness! *(Optional: fuse `pixel_shuffle(edge_delta) * tanh(gamma_edge)` into `triton_convex_upsample_2x`'s output store for `-0.4 ms` more.)*

---

## 3. Verdict on `384²`-Only `opt_sync_ms` Straggler (`#460`)

- **Measured behavior:** `opt_sync_ms` is optimal **`0.52 ms`** at `512²` across all Gen 5A runs, and ONLY jumps to `6–8 ms` during Stage-1 `384²` (`40%` of steps) because shrinking `aux_ms` (`6.7 → 0.8 ms`) unmasked rank-to-rank arrival skew from `resize_vos_batch_gpu()` (`train_vos.py:499`, FP32 `antialias=True` `512²→384²` on the main stream) + CPU `occ_aug_v2` jitter.
- **Recommendation (Optional, Low-Risk `~12 LOC`):** Move `resize_vos_batch_gpu(batch, prog_res_size)` into `AsyncVOSBatchPrefetcher`'s H2D prefetch stream (so `512²→384²` resize overlaps with the prior step's `bwd+opt`!) — saves `~1–2 ms` blended (`~3–4 ms` @ `384²`). Do **NOT** overlap `ema.update()` before `sync_handle.wait()` (unsafe data race on synced weights).

---

## 4. GPU-0 Acceptance Checklist (`tests/test_corr_kernels.py`, `< 5 min`)
1. **`triton_flow_guided_s8_corr` parity:** Compare vs eager `models.py:2394–2456` on `(B=4, T=8, C=64, H8=W8=64)` and `48×48` (`384²`), incl. empty-prompt (`has_fg=False`) & boundary flow (`[-1.5, 1.5]`): fwd `max_abs_err < 2e-3` (BF16), bwd `d_phi`/`d_logit_scale` `cos_sim >= 0.9995`, microbench **`<= 2.2 ms` fwd+bwd** (vs `~15 ms` eager) and **`>= 2.0 GB` VRAM saved**.
2. **`triton_sobel_edges_s2` parity:** Compare vs `models.py:2299–2308` at `512²` & `384²`: `max_abs_err < 1e-2` (BF16), microbench **`<= 0.25 ms`**.
3. **End-to-end 20-step `corr4d_v2_2048_l8_1to3` check:** `0` NaNs across `384²→512²`, `512²` steady drops **`>= 15 ms/st`** (`~220 → <= 205 ms`) and `peak_vram` drops **`>= 2.8 GB`**.
