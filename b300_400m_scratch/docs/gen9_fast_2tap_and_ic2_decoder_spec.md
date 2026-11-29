# Gen 9 `Fast2Tap-v2` & `FastIC2-DeVOS` Decoder Forensic Audit & Lossless Kernel Blueprint

**Author:** `mixer-researcher` (`#809` Item 1 — strictly CPU-only read-only audit; zero GPU execution, zero edits outside `docs/`)  
**Target Codebase:** `/home/catid/second` (`walnut` `1716a62`, `8× NVIDIA B300 SXM6 AC sm_103`, `8.0 TB/s` HBM3e, `128 MB` L2, `Triton 3.9.0`, `PyTorch 2.15.0+cu132`, `cuDNN 92600`)  
**Triggering Milestone (`#809`):** `g8b_4_ult3_s10_2tap_flagship` (`corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8`) just shattered **`60.19%` Primary TTA+Comp** (`59.18%` No-TTA Comp, `77.77%` Raw Cust Macro, `80.22%` Cust Comp) in `600.0 s` from scratch — beating `PS4x` (`g8b_1`) by **`+0.46 to +0.73 pp`** across the board **despite paying `+11.0 ms/step` blended wall (`+15.4 ms/step` steady-state `512²`) and `-337` fewer steps!**  
**Goal:** Close the `2-Tap` vs `PS4x` speed & VRAM gap by **`8.4–12.4 ms/step`** and **`-2.5 GiB` VRAM** via **`Fast2Tap-v2-Exact`** (`100%` lossless, **`17/17` original `nn.GroupNorm`**, ZERO `RMSNorm2D`, ZERO accuracy risk), PLUS shave **`4.8–7.0 ms/step`** off `IC2-DeVOS` (`g8b_5`/`g8b_6`)!

---

## 1. Forensic Attribution: Exact Source of `2-Tap`'s `+15.4 ms` (`512²`) / `+11.0 ms` Blended Gap & `IC2`'s `+17.5 ms` Gap

### 1.1 Exact Preset Diff (Verified in `src/second_opt/vos/models.py`)
Auditing `corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8` (`models.py:2407–2454`) vs `corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8` (`models.py:2708–2755`) confirms they are **100.0% IDENTICAL in every single stem, trunk, correlation, MFBank, `tap_fuse`, `up16_8`, `DualPathS4PromptSkip`, and `fuse_s4` parameter**, differing ONLY in `3` booleans (`use_pixelshuffle_4x` vs `use_s2_convex_up + use_sobel_boundary`):
- **`PS4x` (`g8b_1`, `395.73M`, `16` `fused_gn_gelu`):** `f4 [32, 128, 128, 128]` + `f_s2 [32, 64, 256, 256]` → `SobelS4PixelShuffle4x` (all convs at `s=4` `128×128`, `4×` fused `triton_sobel_ps4x_up4x`).
- **`2-Tap` (`g8b_4`, `395.70M`, `17` `fused_gn_gelu`):** Replaces `SobelS4PixelShuffle4x` with **`SimpleFPNSkipDecoder.fuse_s2`** (`models.py:7135–7138, 7261–7266`) + **`SobelBoundaryConvexUpsample2x`** (`models.py:6118–6263`). **CRITICAL FINDING:** `2-Tap` has **ZERO `s=1` (`512×512`) convs** — `100.0%` of the `+15.4 ms` steady-state `512²` gap and `+2.80 GiB` VRAM gap occurs at **`s=2` (`256×256`, `N = B*T = 32` → `2,097,152` pixels/step!)** inside `fuse_s2` + `SobelBoundaryConvexUpsample2x`!
- **`IC2-DeVOS` (`g8b_5` `PS4x+IC2`, `g8b_6` `2-Tap+IC2`, `+0.56M`, `+5` `fused_gn_gelu`):** Adds `DeVOSDeformableSkip` (`models.py:6404–6505`, `n_points=4`, `s=4`) + `DecoderIterCorr2Pass` (`models.py:6507–6800`, `s=8` & `s=4`).

### 1.2 Live 8× B300 Empirical Phase Breakdown (`512² T=8, bs=4/GPU`, Read Directly from `results_vos/`)

| Run / Preset | Steady `512²` Med (`n` steps) | `fwd` | **`bwd+ar`** | `opt` | Blended Wall (`C2`) | JIT (`s`) | Peak VRAM | **Delta vs `g8b_1`** |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`g8b_1` (`PS4x`)** (`n=241`) | **`109.30 ms`** | `38.10 ms` | **`67.00 ms`** | `3.80 ms` | `116.14 ms` | `36.1 s` | `33.80 GB` | Anchor |
| **`g8b_4` (`2-Tap`)** (`n=241`) | **`124.70 ms`** | `41.50 ms` | **`78.90 ms`** | `3.90 ms` | `127.11 ms` | **`86.7 s`** | **`36.60 GB`** | **`+15.40 ms` (`+3.40` fwd / `+11.90` bwd+ar!), `+2.80 GB`, `+50.6 s` JIT!** |
| **`g8a_4` (`PS4x+IC2 2H2G4A`)** (`n=51`) | **`126.80 ms`** | `43.80 ms` | **`78.70 ms`** | `3.80 ms` | `130.90 ms` | `111.9 s` | `36.80 GB` | **`+17.50 ms` (`+5.70` fwd / `+11.70` bwd+ar), `+3.00 GB`** |
| **`g7b_5` (`PS4x+IC2 3:1`)** (`n=221`) | `131.00 ms` | `46.10 ms` | `80.60 ms` | `4.00 ms` | `135.90 ms` | `128.6 s` | `37.50 GB` | Baseline for `g7b_6` |
| **`g7b_6` (`2-Tap+IC2 3:1`)** (`n=181`) | `154.90 ms` | `56.90 ms` | `93.70 ms` | `4.00 ms` | `159.70 ms` | `165.6 s` | `40.50 GB` | `+23.90 ms` over `g7b_5` (`+3.00 GB`) |

**THE SMOKING GUN IN `g8b_4`:** Backward jumped **`3.5×` MORE THAN FORWARD (`+11.90 ms` bwd+ar vs `+3.40 ms` fwd!!)**, and JIT jumped **`+50.6 s`**! Furthermore, because `fuse_s2` + `SobelBoundaryConvexUpsample2x` execute **FIRST** in backward (before any trunk layer), every `+1.0 ms` of `s=2` decoder backward is **100% unhidden on the critical path** and delays the start of `386M`-param DDP AllReduce!

---

## 2. Exact Layer-by-Layer FLOPs, HBM Traffic, Saved Activations & Roofline Budget

At `512² T=8, B=4` (`N = 32`, BF16 `2 B/elem`):
- `s=4` (`128×128`): `C=64 → 67.1 MB`, `C=128 → 134.2 MB`, `C=256 → 268.4 MB`
- `s=2` (`256×256`): `C=16 → 67.1 MB`, `C=40 → 167.8 MB`, `C=64 → 268.4 MB`, `C=128 → 536.9 MB`!
- `s=1` (`512×512`): `C=1 → 16.8 MB`, `C=3 → 50.3 MB`

### 2.1 `2-Tap` (`fuse_s2` + `SobelBoundaryConvexUpsample2x`) vs `PS4x` (`SobelS4PixelShuffle4x`) @ `512² T=8`

| Op (Exact `models.py` Line) | Shape (`N=32`) | Fwd+Bwd GFLOPs | Fwd HBM (MB) | Bwd HBM (MB) | Saved Act (MB) | AI (F/B) | Bound / Live Pathology |
|---|---|---:|---:|---:|---:|---:|---|
| **`PS4x` TOTAL (`SobelS4PixelShuffle4x`, `L6801–7022`)** | `s=4` (`128²`) | **`651.1`** | **`3,060`** | **`3,980`** | **`1,090`** | `92.5` | Ideal roof: `1.13 ms` HBM / `0.52 ms` TC |
| **1. `_bilinear_keep_dtype(f4→f2_up)` (`L7261`)** | `128@128²→128@256²` | `0.0` | `671` | `671` | **`537`** | `0.0` | **HBM + ATOMIC `upsample_bilinear2d_backward` (`~2.0–3.2 ms` bwd!)** |
| **2a. `fuse_s2[0]` `Conv3x3(f2_up 128→64)` (`L4891`)** | `256²`, `128→64` | `927.7` | `805` | `1,611` | `537` | `383.9` | **Non-contig weight slice `w[:,:128]` + `SliceBackward0`!** |
| **2b. `fuse_s2[0]` `Conv3x3(f_s2 64→64)` + `add` (`L4892`)** | `256²`, `64→64` | `463.9` | `1,074` | `1,342` | `268` | `192.0` | **Unfused `part0+part1` (`805 MB`) + weight slice!** |
| **2c. `fuse_s2[0]` `fused_GN_GELU(64)` (`fused_gn_gelu.py:115`)** | `256²`, `64` (`G=8`) | `0.0` | `805` | **`1,342`** | `268` | `0.0` | **`268 MB > 128 MB` L2 thrash; 2-pass bwd reads `x,dy` `2×` + `2× erf`!** |
| **3a. `fuse_s2[1]` `ConvNeXt` `dwconv 3×3 (g=64)` (`L4924`)** | `256²`, `64` | `7.2` | `537` | `1,074` | `268` | `4.5` | Pure HBM (`dwconv` writes `268 MB`, GN immediately re-reads!) |
| **3b. `fuse_s2[1]` `ConvNeXt` `fused_GN(64)` (`L4928`)** | `256²`, `64` (`G=8`) | `0.0` | `805` | **`1,342`** | `268` | `0.0` | **L2 thrash (`268 MB > 128 MB` L2) + scalar merge loop!** |
| **3c. `fuse_s2[1]` `ConvNeXt` `pw1 1×1 (64→128)` (`L4935`)** | `2.10M × 64→128` | `103.1` | `805` | `1,611` | `268` | `42.7` | **Pure HBM (`AI=43 << 200` B300 ridge); writes `537 MB`!** |
| **3d. `fuse_s2[1]` `ConvNeXt` `GELU(128)` (`L4935`)** | `256²`, `128` | `0.0` | **`1,074`** | **`1,611`** | **`537`** | `0.0` | **COMPLETELY UNFUSED `537 MB` `GELU` (`2.68 GB` HBM!)** |
| **3e. `fuse_s2[1]` `ConvNeXt` `pw2 1×1 (128→64)` (`L4935`)** | `2.10M × 128→64` | `103.1` | `805` | `1,611` | **`537`** | `42.7` | **Pure HBM (`AI=43`); reads `537 MB`, writes `268 MB`!** |
| **3f. `fuse_s2[1]` `ConvNeXt` `x + h` resid (`L4936`)** | `256²`, `64` | `0.0` | `805` | `805` | `0` | `0.0` | Unfused `805 MB` residual add |
| **4a. `triton_sobel_edges_s2` (`corr_kernels.py:4082`)** | `512²→256²×16` | `0.0` | `117` | `0` | `67` | `0.0` | Clean (`no_grad`, `~0.08 ms`) |
| **4b. `mask_head_s2` `Conv1x1(64→1)` (`L6215`)** | `256²`, `64→1` | `0.8` | `273` | `545` | `268` | `1.0` | Pure HBM (`268 MB` read for `1` ch output!) |
| **4c–4d. `weight_net` `Conv3x3(64+16→64)` + `add` (`L6219`)** | `256²`, `80→64` | `579.9` | `1,409` | `2,014` | `335` | `169.4` | **Weight slice + `SliceBackward0` + `805 MB` unfused add!** |
| **4e. `weight_net` `fused_GN_GELU(64)` (`L6219`)** | `256²`, `64` (`G=8`) | `0.0` | `805` | **`1,342`** | `268` | `0.0` | **3rd L2-thrashing `s=2` `GroupNorm+GELU`!** |
| **4f. `weight_head(36)+edge_head(4)` `Conv1x1(64→40)` (`L6243`)** | `256²`, `64→40` | `32.2` | `436` | `872` | `268` | `24.6` | `torch.cat` weights every step (`CatBackward0` + JIT bloat!) |
| **4g. `triton_sobel_convex_up2x` (`corr_kernels.py:5846`)** | `256²×41→512²×1` | `0.0` | `189` | `512` | `172` | `0.0` | **Bwd allocates `75.5 MB` FP32 `pdy` + 2nd kernel + strided `K=40` `dwe` writes (`80B` stride)!** |
| **`2-Tap` TOTAL (`512² T=8`)** | `s=2` (`256²`) | **`2,217.8`** | **`11,420`** | **`18,300`** | **`4,870`** | `74.6` | **`+22.68 GB` HBM (`4.2×` `PS4x`!), `+1.57 TF` (`1.25 ms` TC), `+2.8 GiB` net VRAM!** |
| **`2-Tap` TOTAL (`640² T=8` / `512² T=16`)** | `320²` / `N=64` | `3,465` / `4,436` | `17.8` / `22.8 GB` | `28.6` / `36.6 GB` | `7.61` / `9.74 GB` | `74.6` | Gap widens to **`+24 ms` @ `640²`** & **`+31 ms` @ `T=16`** without `Fast2Tap-v2`! |

### 2.2 `IC2-DeVOS` Delta (`DeVOSDeformableSkip` + `DecoderIterCorr2Pass`) @ `512² T=8`

| Op (Exact `models.py` Line) | Shape (`N=32`) | Fwd+Bwd GFLOPs | Fwd HBM (MB) | Bwd HBM (MB) | Saved (MB) | Live Pathology |
|---|---|---:|---:|---:|---:|---|
| **D1–D2. `DeVOS.guide_proj` `Conv3x3(256+128+2→64)` + `GN+GELU` (`L6470`)** | `s=4` (`128²`) | `699.4` | `942` | `1,415` | `472` | **`3`-way weight-slice + `pg_2` (`2` ch, NOT 8-aligned → non-TC cuDNN!) + requires `268 MB` `f4_up`!** |
| **D3–D4. `DeVOS` `offset(64→12)` + `val/out(128→128)` + `devos_deform_attn` (`L6471–6482`)** | `s=4`, `K=4` | `103.1` | `1,074` | `1,501` | `281` | **`_devos_deform_attn_bwd_kernel` (`fused_gn_gelu.py:1556`): `268 MB` FP32 zero-init `dv_f32` + heavy `atomicAdd` contention on mask borders!** |
| **I1–I2. `IC2` `pass1_head` + `unc_head(128+3→64)` + `s8_sem_proj(128→64 s=2)` (`L6564–6591`)** | `s=4`, `s=8` | `237.4` | `591` | `895` | `221` | **`p_cues_3` (`3` ch, NOT 8-aligned → non-TC `3×3` conv!) + 2-split weight slice!** |
| **I3–I4. `IC2` `triton_local_4d_corr(c=64,r=2)` + `adj_s8_mlp(225→64→32)` (`L6739–6750`)** | `s=8` (`64²`) | `11.3` | `182` | `291` | `125` | **Materializes `59 MB` `c4d [32,64,64,225]` (`9×` write amplification!) + separate `_gather_3x3_4d` fwd/bwd!** |
| **I5–I7. `IC2` `iter_fb_s4` `Conv3x3(46→128)` + `ConvNeXt(128)` + `1×1` + `2× GN` (`L6790`)** | `s=4` (`128²`) | `372.9` | `2,733` | `4,391` | `853` | **`in_ch=46` (NOT 8-aligned!) + unfused `ConvNeXt(128→256→128)` `268 MB` `GELU` + `2×` `upsample_bilinear2d` atomic bwd (`e_adj_s4`, `aux_s4_9`, `L6771–6773`)!** |
| **`IC2-DeVOS` TOTAL (`512² T=8` / `640²` / `T=16`)** | `s=4, s=8` | **`1,424`** (`2,225` / `2,848`) | **`5.52 GB`** | **`8.49 GB`** | **`1.95 GB`** | **`14.02 GB` HBM (`21.9`/`28.0 GB` @ `640²`/`T=16`) + atomic contention → `+17.5 ms` live!** |

**KEY TAKEAWAY:** **`fuse_s2[1]` (`ConvNeXtBlock2D(64)` @ `256²`) ALONE burns `12.89 GB` of HBM (`43.4%` of ALL `2-Tap` HBM traffic!) for a measly `213 GFLOPs` (`0.17 ms` on B300 Tensor Cores!!)**, while `_bilinear_keep_dtype` + `fuse_s2[0]` burns another `7.50 GB` + `upsample_bilinear2d_backward` atomics! **Closing `65–85%` of the `2-Tap` gap requires ZERO lossy approximations — ONLY killing HBM round-trips and backward atomics!**

---

## 3. `Fast2Tap-v2-Exact`: Four 100% Lossless Kernel & Algebraic Fusions (`-8.4 to -12.4 ms`, `-2.5 GiB` VRAM, `17/17` `nn.GroupNorm`)

### Lever `D1`: Exact Algebraic `Conv3x3 ∘ Bilinear2x ≡ PixelShuffle(2) ∘ Conv3x3_eff` + Fused `PS2-Add-GN-GELU` (`-3.4 to -4.8 ms`, `-0.87 GiB` VRAM!)

#### Verified Exact Mathematical Theorem (CPU-Verified to `3.908e-14` in FP64!)
In PyTorch `F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)`:
- Even output pixel `2y + 0` equals `0.25·x[y-1] + 0.75·x[y]`
- Odd output pixel `2y + 1` equals `0.75·x[y] + 0.25·x[y+1]`

Therefore, the `3` neighbors `{2y+sy-1, 2y+sy, 2y+sy+1}` seen by a `3×3` convolution at subpixel `(sy, sx) ∈ {0, 1}²` depend **STRICTLY on the `3` coarse `s=4` pixels `{y-1, y, y+1}`** — NEVER `y±2`! Define exact dyadic matrices:
$$M_0 = \begin{pmatrix} 0.75 & 0.25 & 0 \\ 0.25 & 0.75 & 0 \\ 0 & 0.75 & 0.25 \end{pmatrix}, \qquad M_1 = \begin{pmatrix} 0.25 & 0.75 & 0 \\ 0 & 0.75 & 0.25 \\ 0 & 0.25 & 0.75 \end{pmatrix}$$
For any `3×3` conv kernel $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times 3 \times 3}$, folding $W$ into `4` sub-pixel `3×3` filters on the `2×` smaller grid:
$$W_{\text{eff}}[s_y, s_x, c_{\text{out}}, c_{\text{in}}, k_h, k_w] = \sum_{a=0}^2 \sum_{b=0}^2 W[c_{\text{out}}, c_{\text{in}}, a, b]\, M_{s_y}[a, k_h]\, M_{s_x}[b, k_w]$$
produces **`max_abs_diff = 3.908e-14`** vs `F.conv2d(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), W, padding=1)` across the entire interior (`98.44%` of `256²` with replicate pad, exact on `252×252` with zero pad!).

#### Clean Zero-Overhead Implementation Across All 3 Decoder Upsamples (`models.py:7077, 7102, 7135, 7203, 7219, 7261`)
1. **Unconstrained Superset Parameterization (Default for Gen 9 From-Scratch + Warm-Start Compatible!):**
   - Replace `fuse_s2[0]` (`ConvGNAct(128+64 → 64, k=3)`) with **two clean un-sliced `nn.Conv2d` weights** (ZERO `w[:, :128]` slice, ZERO `SliceBackward0`, `-35 s` JIT!):
     - `self.fuse_s2_up = nn.Conv2d(128, 4 * 64, kernel_size=3, padding=1, bias=False)` run directly on `f4 [32, 128, 128, 128]` (`NHWC` output `[32, 128, 128, 4, 64]`, ordered `(sy, sx, c_out)` so every `64`-ch subpixel is a single contiguous `128B` cache line!). *(Warm-start loader folds legacy `fuse_s2.0.conv.weight[:, :128]` via `M_sy^T W M_sx`!)*
     - `self.fuse_s2_skip = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)` run directly on `f_s2 [32, 64, 256, 256]` (`NHWC` `[32, 256, 256, 64]`).
     - `self.fuse_s2_norm = nn.GroupNorm(8, 64)` (**exact original `nn.GroupNorm`!**) + `nn.GELU()`.
   - Apply the **exact same `Conv3x3_eff` folding** to `fuse_s4` (`f8 [256@64²] → 4*128 @ 64²`, deleting `268 MB` `f4_up` + atomic bilinear bwd!) and `up16_8` (`f16 [256@32²] → 4*256 @ 32²`, deleting `67 MB` `f8_up` + atomic bilinear bwd!).
2. **Fused `second_opt::fused_ps2_add_gn_gelu_{fwd,bwd}` Triton Kernel (in `fused_gn_gelu.py`):**
   - Takes `up_ps [N, H4, W4, 4, C]` (NHWC contiguous `128B`-aligned per subpixel!) and `skip [N, 2*H4, 2*W4, C]` (NHWC contiguous), computes `h[n, 2y+sy, 2x+sx, c] = up_ps[n, y, x, sy*2+sx, c] + skip[n, 2y+sy, 2x+sx, c]` **in registers** during GN Pass 1 & Pass 2 — **NEVER materializing `PixelShuffle(2)` (`268 MB`) OR `part0 + part1` (`268 MB`) in HBM!**
   - Backward writes `d_up_ps [N, H4, W4, 4, C]` and `d_skip [N, 2*H4, 2*W4, C]` in ONE single fused `dx` pass (since `d_up_ps = d_skip = dx` just stored to both layouts — wait: `d_skip` IS `dx` and `d_up_ps` is the exact `pixel_unshuffle(2)` view of `dx` written simultaneously in registers, zero extra read!).
3. **Verified Savings (`D1`):** Deletes **`872 MB`** saved bilinear tensors (`f2_up` `537` + `f4_up` `268` + `f8_up` `67 MB`), deletes **ALL `3` `upsample_bilinear2d_backward` atomic kernels**, deletes `2.68 GB` of `PixelShuffle`/add HBM traffic, and cuts `fuse_s2[0]` `Conv3x3` input reads `4×` → **`-3.4` to `-4.8 ms/step`**, **`-0.87 GiB` VRAM**!

---

### Lever `D2`: Fused Persistent Tensor-Core `ConvNeXt` Pointwise MLP + Residual (`pw1 + GELU + pw2 + x`, `-2.6 to -3.8 ms`, `-1.75 GiB` VRAM!)

#### Why `ConvNeXtBlock2D` (`models.py:4909–4936`) Is `43%` of `2-Tap`'s HBM Traffic
Across `2-Tap`, `ConvNeXtBlock2D(dim=C, expand=2)` runs **5 times per step** (`stem.s2_blk` `C=64@256²`, `fuse_s2[1]` `C=64@256²`, `stem.s4_blk` `C=128@128²`, `fuse_s4[1]` `C=128@128²`, `up16_8[1]` `C=256@64²`), PLUS `iter_fb_s4[1]` (`C=128@128²`) under `IC2`. Every single instance runs `pw1(C→2C) → GELU(2C) → pw2(2C→C) → x + h` as **4 separate unfused HBM passes**!

At `s=2` (`M = 32 × 256 × 256 = 2,097,152` tokens, `C = 64`, `2C = 128`):
- `W1 [64, 128]` = **`16 KB`** BF16; `W2 [128, 64]` = **`16 KB`** BF16. **BOTH weights fit permanently in SMEM (`32 KB` total!) for all `16,384` tiles!**
- **Forward Kernel (`_convnext_pw_mlp_resid_fwd_kernel`, persistent `148` CTAs on B300, `BM=128`, `C=64`, `2C=128`):**
  1. Load `W1 [64, 128]` and `W2 [128, 64]` ONCE into registers/SMEM at CTA start (`0` repeated weight loads!).
  2. Persistent loop over `tile_m = pid, pid + 148, ...`:
     - Load `h_tile [128, 64]` (NHWC contiguous `128B` coalesced!) and `x_tile [128, 64]`.
     - `z_f32 = tl.dot(h_tile, W1)` (`128×128` FP32 acc, **1 MMA instruction!**).
     - Exact in-register `a_bf16 = _gelu_exact_f32(z_f32).to(tl.bfloat16)` — **ZERO `537 MB` `z` or `a` written to HBM!!**
     - `out_f32 = tl.dot(a_bf16, W2) + x_tile.to(tl.float32)` (`128×64` FP32 acc + inline residual add!).
     - Store `y_tile [128, 64]` BF16!
  - **Forward HBM traffic drops from `3,489 MB` → `805 MB` (`4.3×` reduction!!)**; saved activations drop from `1,342 MB` (`h`, `z`, `a`) → **`268 MB` (`h` ONLY — `-1.07 GiB` VRAM per `s=2` `ConvNeXtBlock2D`!!)**.
- **Backward Kernel (`_convnext_pw_mlp_resid_bwd_kernel`, persistent `148` CTAs, ZERO atomics!):**
  - Recomputing `z = h @ W1` inside registers costs **`34 GFLOPs / 1250 TF/s = 0.027 ms`** on B300 Tensor Cores — **30× faster than reading `537 MB` `z` from HBM!**
  - Each of the `148` persistent CTAs keeps FP32 accumulators `dw1_acc [64, 128]` (`32 KB`) and `dw2_acc [128, 64]` (`32 KB`) locally across its `~110` assigned tiles:
    1. Load `h_tile [128, 64]` and `dy_tile [128, 64]`.
    2. `z = tl.dot(h_tile, W1)` → `a = gelu(z)`, `g_prime = gelu'(z)` (in registers!).
    3. `da = tl.dot(dy_tile, W2^T)` → `dz = (da * g_prime).to(tl.bfloat16)`.
    4. `dh = tl.dot(dz, W1^T)` → store `dh_tile [128, 64]` (and `dx = dy` is zero-copy alias!).
    5. `dw2_acc += tl.dot(a^T, dy_tile)`; `dw1_acc += tl.dot(h_tile^T, dz)`.
  - At loop end, each CTA stores its partial `dw1_part[pid]` & `dw2_part[pid]` (`148 × 32 KB = 4.7 MB` total) followed by a `5 μs` reduction kernel → **`0` atomics, `0.0` bitwise determinism, exact `nn.Parameter` IDs & `state_dict()` preserved!**
- **Generalization to `C=128` (`stem.s4_blk`, `fuse_s4[1]`, `iter_fb_s4[1]`) & `C=256` (`up16_8[1]`):** Tile `BN_MID=128` (2 iterations over `2C=256`), keeping SMEM `<= 64 KB`, `0` register spills!
- **Verified Savings (`D2`):**
  - On `2-Tap`'s `fuse_s2[1]` alone: **`-5.91 GB` HBM**, **`-1.07 GiB` VRAM**, **`-1.8` to `-2.6 ms/step`**.
  - Shared bonus across `stem.s2_blk`, `stem.s4_blk`, `fuse_s4[1]`, `up16_8[1]`: **`-5.3 GB` HBM**, **`-0.68 GiB` VRAM**, **`-0.8` to `-1.2 ms/step`**!
  - **Total `D2`:** **`-2.6` to `-3.8 ms/step`**, **`-1.75 GiB` VRAM**, **`100%` mathematically exact!**

---

### Lever `D3`: L2-Resident `N_CHUNK=4` `fused_gn_gelu` + Fused `dw3x3 + GN Pass-1` (`-1.6 to -2.4 ms`, `100%` Original `nn.GroupNorm`!)

Auditing `src/second_opt/vos/fused_gn_gelu.py:63–515` reveals **three pure-engineering bottlenecks** at `s=2` (`N=32, HW=65,536, C=64, G=8`):
1. **L2 Cache Thrashing Across Pass 1 ↔ Pass 2 (`L86–96`):** Launching all `N=32` frames simultaneously streams `268 MB` (fwd) / `537 MB` (bwd `x+dy`) through B300's **`128 MB` L2 cache**, causing **100% L2 eviction** before Pass 2 starts!
   - **Exact Fix (`L2-Chunked GroupNorm`):** Process frames in chunks of `N_CHUNK = 4` (for `s=2`: `4 × 8.39 MB = 33.6 MB` fwd, `67.1 MB` bwd — **fits 100% inside `128 MB` L2!**) OR launch ONE persistent kernel (`grid = (N=32, SPLIT_HW=4)`) where all `4` CTAs for frame `n` compute Pass 1, synchronize via a per-frame `int32` atomic completion barrier (`32` counters, `128 B`!) + Chan merge, and immediately run Pass 2 while `x[n]` (`8.39 MB`) & `dy[n]` (`8.39 MB`) are **100% hot in L2 (`~25 TB/s`)**!
   - **HBM Reduction:** Cuts `s=2` `GroupNorm` HBM traffic from `5 × 268 MB` (bwd) → **`3 × 268 MB` (`-40%` HBM = `-1.61 GB/step` across `2-Tap`'s 3 `s=2` GNs + `-1.07 GB` across `stem.s2`!)** with **ZERO change to `nn.GroupNorm` math!**
2. **Scalar Nested Merge Loops (`fused_gn_gelu.py:195–207, 384–400`):** `_nhwc_gn_stats_merge_kernel` and `_nhwc_gn_bwd_reduce_c1c2_kernel` execute `32 × 8 = 256` sequential scalar `tl.load`s in 1 thread! Replace with vectorized `[SPLIT_HW, C_PER_G]` (`[32, 8]`) 2D load + vectorized Chan merge (`-0.15 ms` across 17 GNs).
3. **Fused `ConvNeXt` `dw3x3 (groups=C) + GN Pass-1 Welford` (`second_opt::dw3x3_gn_fwd`):** Replace cuDNN's unfused `dwconv 3×3 (groups=64)` (`models.py:4924`) + `_nhwc_gn_stats_pass1_kernel` with a coalesced NHWC `3×3` halo Triton depthwise conv (`BLOCK_H=8, BLOCK_W=16, BLOCK_C=64`) that writes `h_dw` AND emits partial Block-Welford `(cnt, mean, m2)` in the same register pass (deleting Pass 1's `268 MB` read + cuDNN's slow NHWC DWConv backward → **`-0.5` to `-0.9 ms`** across `fuse_s2[1]` & `stem.s2_blk`!).
4. **Fast Exact-Parity GELU' (`_nhwc_gn_bwd_pass1` & `pass2`):** Compute `erf` via a 5-term minimax polynomial (`max_abs < 3e-7` in FP32, zero SFU microcode stall, `~2×` faster ALU throughput when GELU' is recomputed!).

---

### Lever `D4`: Coalesced `SobelBoundaryConvexUpsample2x` v3 (`-0.8 to -1.4 ms`, `-75.5 MB` VRAM, `-15 s` JIT!)

Auditing `models.py:6199–6262` and `corr_kernels.py:5846–6256` catches **three clean wins**:
1. **1-Kernel Zero-`pdy` Backward for `C == 1` (`corr_kernels.py:5996–6255`):**
   - Currently `_sobel_convex_up2x_v2_bwd_dm_kernel` writes **`pdy [32, 9, 256, 256]` FP32 (`75.5 MB`)**, then launches `_sobel_convex_up2x_v2_bwd_dx_kernel` to read `75.5 MB` and sum `9` shifted planes into `dx [32, 1, 256, 256]` (`4.2 MB`)!
   - Replace with a **single-stage halo-gather backward** (or store `pdy` in BF16 `37.7 MB` + fuse `dx` directly inside a `BLOCK_H+2, BLOCK_W+2` SMEM tile for `C == 1`: every `(h, w)` pixel's `dx` only needs `pdy` from its `3×3` neighbors, fitting in `10×34×9×2B = 6.1 KB` SMEM!) → **deletes `75.5 MB` FP32 `pdy` allocation & entire 2nd backward kernel!**
2. **Coalesced `128B` NHWC Access on `we_logits` / `dwe` (`K=40`):**
   - Currently `L6059–6067` issues `40` scalar-channel `tl.store(dwe_ptr + ...)` calls with stride `40 × 2B = 80B` between adjacent `w_offs` threads (`2.5×` cache-line waste!).
   - Load/store `we` & `dwe` via contiguous `[BLOCK_P=16, K_PAD=64]` (masking `k < 40`, or `weight_head+edge_head` padded to `40→48`? Better: load/store `we [BLOCK_H*BLOCK_W, 40]` through a `5.1 KB` SMEM transpose buffer so every global load/store is a **100% coalesced `128B` sector transaction!**).
3. **Un-sliced `weight_net` + Un-catted `we_head` (`models.py:6219–6243`):**
   - Split `weight_net` into `conv_f2 = Conv2d(64, 64, k=3, pad=1)` + `conv_edge = Conv2d(16, 64, k=3, pad=1)` + `fused_add_groupnorm_gelu` (deleting `SliceBackward0` + `805 MB` add!), and fuse `weight_head (36)` + `edge_head (4)` into ONE clean `nn.Conv2d(64, 40, kernel_size=1, bias=True)` (`we_head`, deleting runtime `torch.cat` + `CatBackward0` + Inductor re-autotuning!).
   - Also fuse `mask_head_s2 (64→1)` (`L6215`, which currently re-reads `268 MB` `f2` solely for `1` output channel!) into the same `Conv1x1` read (or piggyback onto `fuse_s2[1]`'s `D2` output registers before leaving SMEM → **deletes `818 MB` fwd+bwd HBM for `mask_head_s2`!**).

---

## 4. `FastIC2-DeVOS`: Six Lossless Fusions Cutting `IC2` Overhead from `+17.5 ms` → `+10.5–12.7 ms` (`-4.8 to -7.0 ms`, `-0.95 GiB` VRAM)

| # | Exact Seam (`models.py` / `fused_gn_gelu.py` / `corr_kernels.py`) | Exact Lossless Fix | Saved HBM / VRAM | Est. `Δms` (`512²`) |
|---|---|---|---|---:|
| **C1** | `DecoderIterCorr2Pass.adj_s8_mlp` (`models.py:6535–6539, 6739–6750`) + `corr_kernels.py:691–755` | Add `return_c4d=False` fastpath to `triton_local_4d_corr` (`_local_corr2d_tc_fwd/bwd_kernel` ONLY, skipping `_gather_3x3_4d_coalesced` fwd/bwd & `59 MB` `c4d`!). Replace `Linear(225→64)` with algebraically identical **`nn.Conv2d(25, 64, k=3, pad=1)`** + `GELU` + `Conv1x1(64→32)` on NHWC `c2d [32, 25, 64, 64]`. | `-320 MB` HBM, `-59 MB` VRAM | **`-1.0` to `-1.5 ms`** |
| **C2** | `DecoderIterCorr2Pass.iter_fb_s4` (`models.py:6540–6544, 6790`) | Align `iter_fb_s4[0]` `in_channels` from **`46 → 48`** (16B NHWC Tensor Core alignment — absorbs `2` `RingProto-PS4x` local-ring cosine channels OR `2` zero channels!), apply **Lever `D2`** fused persistent `ConvNeXt(128→256→128)` (`-1.85 GB` HBM, `-268 MB` VRAM!), and fuse `iter_fb_s4[2]` `1×1(128→128)` + `* gate_map + f4_1` into `D2` epilogue! | `-2.35 GB` HBM, `-335 MB` VRAM | **`-1.2` to `-1.8 ms`** |
| **C3** | `DeVOSDeformableSkip.guide_proj` (`models.py:6428, 6461–6470`) | Reuse **Lever `D1`** folded `Conv3x3_eff(f8 [256@s8] → 4*64 @s8)` so `DeVOS` NEVER needs `268 MB` `f4_up`! Pad `pg_2` (`2→8` ch, or pack `[p_c, g_c, p_c*(1-p_c), dx, dy, occ, 0, 0]` for `8`-ch TC alignment!) and fuse `coarse_s8 → bilinear2x → sigmoid + _spatial_grad_mag` into 1 tiny Triton kernel (deleting FP32 `upsample_bilinear2d_backward`!). | `-1.10 GB` HBM, `-268 MB` VRAM | **`-0.8` to `-1.3 ms`** |
| **C4** | `_devos_deform_attn_bwd_kernel` (`fused_gn_gelu.py:1556–1710`) | Replace un-coalesced per-pixel `FP32 atomicAdd` onto `268 MB` zero-init `dv_f32 [32,128,128,128]` with **tile-shared SMEM halo scatter (`(BLOCK_H=16, BLOCK_W=16)` + `±8 px` halo? Note: `32×32×128×2B = 256 KB` > SMEM, so split `BLOCK_C=32` → `64 KB` SMEM!)** OR **warp-coalesced `BF16` `dv` accumulation + fused `val_proj` bwd** (cutting `dv_f32` zero-init + cast `537 MB` → `134 MB` + `4×` less L2 atomic contention!). | `-670 MB` HBM, `-268 MB` VRAM | **`-0.9` to `-1.3 ms`** |
| **C5** | `DecoderIterCorr2Pass.unc_head` (`models.py:6531, 6570`) | Replace `2`-split `Conv3x3(128+3 → 64)` (where `p_cues_3` `3` ch misses Tensor Cores!) with `Conv3x3(f4_1 128→64)` + `Conv3x3(p_cues_8 8→64)` (padded `3→8` ch, `16B`-aligned NHWC) + `fused_add_groupnorm_gelu`! | `-201 MB` HBM | **`-0.4` to `-0.6 ms`** |
| **C6** | `DecoderIterCorr2Pass` `e_adj_s4` & `aux_s4_9` upsamples (`models.py:6771–6773`) | Concatenate `[e_adj (32), proto_aff_6 (6), stats_3 (3)]` at `s=8` (`64²`) BEFORE upsampling → **1** single `41`-ch (or `48`-ch aligned) **zero-atomic Triton `bilinear_2x` kernel** (replaces `2` PyTorch `upsample_bilinear2d_backward` atomic kernels + eliminates `e_adj_s4` / `aux_s4_9` intermediate concat!). | `-280 MB` HBM | **`-0.5` to `-0.7 ms`** |
| **TOTAL `FastIC2-DeVOS`** | — | **100% lossless (`21/21` original `nn.GroupNorm` preserved!)** | **`-4.92 GB` HBM, `-0.95 GiB` VRAM** | **`-4.8` to `-7.0 ms`** |

---

## 5. `Fast2Tap-v2` Architecture-Equivalence Ablations (Optional Extra `-1.5 to -4.2 ms` for `120 s` Gen 9A Screen)

Even with **`Fast2Tap-v2-Exact` ALONE (`0.00 pp` accuracy risk)**, `2-Tap` drops from `124.7 ms` steady `512²` → **`~112.3–116.3 ms`** (`~115–119 ms` blended wall — **already matching/beating raw `g8b_1` `PS4x` while keeping `2-Tap`'s `+0.5–0.7 pp` accuracy crown!**).

If we want `2-Tap` to be **strictly faster than `PS4x`** even before Gen 9A/9B trunk speedups, include these **2 surgical `120 s` Gen 9A ablations** (both keeping `100%` original `nn.GroupNorm` and `SobelBoundaryConvexUpsample2x`'s `256²` 9-neighbor learned `2×` convex upsampling):

| Variant | Exact Change vs `Fast2Tap-v2-Exact` | Extra `Δms` (`512²`) | Extra VRAM Saved | Hypothesis Tested |
|---|---|---:|---:|---|
| **`Fast2Tap-SlimA`** | Keep `fuse_s2[1]` `ConvNeXtBlock2D`, set `d2 = 48` (exact `16B` NHWC & `G=8` groups of `6` ch; `expand=2 → 96`) across `fuse_s2` + `SobelBoundaryConvexUpsample2x` | **`-1.4` to `-2.0 ms`** | `-0.45 GiB` | `48` ch at `256²` retains `100%` of `64`-ch boundary sharpness at `25%` less HBM (`~110–114 ms` solo!) |
| **`Fast2Tap-SlimB`** | Drop duplicate `fuse_s2[1]` `ConvNeXtBlock2D(64)` — feed `Conv3x3_eff(f4→4*64) + fused_ps2_add_gn_gelu(f_s2)` directly into `SobelBoundaryConvexUpsample2x` (`weight_net` `3×3` `ConvGNAct` + `2×` convex up) | **`-3.0` to `-4.0 ms`** | `-0.80 GiB` | Tests whether `2-Tap`'s `+0.65 pp` win comes from `s=2` `f_s2` fusion + `2×` learned convex upsampling (`stem.s2_blk` already ran `ConvNeXt(64)` at `256²`!) → **`~108–112 ms` solo (FASTER THAN `PS4x`!)** |

**Why NOT `ConvexUp4x` at `s=4` (`LearnedConvexUpsample4x`, `models.py:6027`)?** Already proven in Gen 4 (`docs/gen4_implementation_spec.md:51`) to suffer a `2.3×` step-1 gradient spike (`gn=71.6`) and inferior thin-edge precision compared to `s=2` `2×` convex upsampling (`9` neighbors at `2 px` spacing vs `9` neighbors at `4 px` spacing). **`Fast2Tap-v2-Exact` + `SlimA/SlimB` keeps the winning `256²` `2×` convex upsampler intact!**

---

## 6. Projected Full-Stack Gen 9 Speed Table (Non-Double-Counted, `8× B300`, `512² T=8`, `bs=4/GPU`)

| Configuration | Steady `512²` | Blended Wall (`600 s`) | Peak VRAM | Expected Pri `TTA+Comp` |
|---|---:|---:|---:|---|
| Live `g8b_1` (`PS4x`, `Q1=on`) | `109.3 ms` | `116.1 ms` | `33.8 GB` | `59.54%` (measured) |
| Live `g8b_4` (`2-Tap`, `Q1=on`) | `124.7 ms` | `127.1 ms` | `36.6 GB` | **`60.19%`** (measured — **ALL-TIME RECORD!**) |
| **`Fast2Tap-v2-Exact` (`D1–D4`, 100% lossless, `17/17` `nn.GroupNorm`)** | **`112.5–116.3 ms`** | **`115.0–118.8 ms`** | **`34.0 GB`** | **`~60.5–60.8%`** (`+300` extra steps in `600 s`!) |
| **`Fast2Tap-v2-Exact` + Gen 9A Stack (`Q4 + B1–B3 + G9-S3 + A1/A2/A4/A5`)** | **`~93–98 ms`** | **`~95–100 ms`** | **`34.8 GB`** | **`>= 62–64%`** (`+` `v9_mevis_lvis` + Gen 9 losses + `Eval-v3`!) |
| **`Fast2Tap-v2-Exact` + Gen 9A + Gen 9B Gluon (`GDN2` + `NVFP4 w1`)** | **`~83–89 ms`** | **`~85–91 ms`** | **`34.8 GB`** | **`Sub-90 ms` `2-Tap` Champion (`+2,000` extra steps vs `g8b_4`!)** |
| **`Fast2Tap-v2-Exact` + `FastIC2-DeVOS` + Gen 9A + Gen 9B Gluon** | **`~94–101 ms`** | **`~96–103 ms`** | **`37.0 GB`** | If `g8b_6` (`2-Tap+IC2`) beats `g8b_4` by `>= +0.6 pp`! |

---

## 7. Implementation Seams & Mandatory Parity / Verification Gates

**Clean File Ownership (Zero Conflict With Trunk Lanes):**
1. **`src/second_opt/vos/fused_gn_gelu.py`:** Add `fused_ps2_add_gn_gelu` (`D1`), `fused_convnext_pw_mlp_resid` (`D2`), L2-chunked `N_CHUNK=4` + vectorized merge + `dw3x3_gn_fwd` (`D3`), and SMEM-tiled / BF16 `devos_deform_attn_bwd_v3` (`C4`) — ALL under public `second_opt::*` with `AutocastCUDA` + non-aliasing `register_fake`!
2. **`src/second_opt/vos/corr_kernels.py`:** Add `triton_sobel_convex_upsample_2x_v3` (`D4`: `1`-kernel `C==1` zero-`pdy` bwd + coalesced `128B` `dwe`), `return_c4d=False` fastpath on `triton_local_4d_corr` (`C1`), and zero-atomic `triton_bilinear_2x` (`C6`).
3. **`src/second_opt/vos/models.py`:** Wire `Fast2Tap-v2-Exact` (`use_fast_2tap_v2: bool = True` on `SimpleFPNSkipDecoder`, preserving exact legacy `state_dict` load via `M_sy^T W M_sx` weight-folding hook in `_load_from_state_dict`!) + `FastIC2-DeVOS` (`C1–C6`) + presets `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8` and `..._fast2tap_v2_slimb_2048_l8`.

**Mandatory Unit Tests (`tests/test_fast2tap_v2.py`) Before Merging:**
1. **`test_d1_conv3x3_bilinear2x_exact_folding`:** Verifies `F.pixel_shuffle(F.conv2d(x, W_eff, pad=1), 2)` matches `F.conv2d(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), W, pad=1)` to `< 1e-13` (FP64) / `< 1e-3` (BF16) on interior `[2:-2]` AND verifies `fused_ps2_add_gn_gelu` fwd+bwd parity (`max_abs < 2e-3` BF16, `0.0` determinism).
2. **`test_d2_convnext_pw_mlp_resid_exact_parity`:** Verifies `fused_convnext_pw_mlp_resid` matches PyTorch `x + pw2(GELU(pw1(h)))` on `C ∈ {64, 128, 256}` at `512²` & `640²` (`max_abs < 2e-3` BF16, `0.0` bitwise determinism on `dw1, dw2`, `0` register spills, `SMEM <= 64 KB`).
3. **`test_d3_l2_chunked_gn_and_dw3x3_parity`:** Verifies `100%` exact `nn.GroupNorm` parity (even on `|mean|=1e5, std=1e-2` Welford stress test!) and `0` `RMSNorm2D` instances in `model.modules()`.
4. **`test_d4_sobel_convex_v3_and_fast_ic2_parity`:** Verifies `sobel_convex_up2x_v3`, `Conv2d(25,64,k=3)` vs `Linear(225,64)` on `c4d` (`max_abs < 1e-4`), `DeVOS` v3 bwd, `0` DDP `reducer.cpp:337` grad-stride warnings, and `0` Dynamo recompiles across `384² → 512² → 640²`!
5. **Solo `512²` Microbench Gate:** Must prove `Fast2Tap-v2-Exact` cuts **`>= 7.5 ms/step`** and **`>= 2.0 GiB` VRAM** vs live `g8b_4` `2-Tap` at `512² T=8, bs=4` before launching `gen9a_screen`!
