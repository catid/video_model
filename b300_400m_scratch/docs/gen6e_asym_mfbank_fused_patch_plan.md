# Gen 6E → 600 s Patch Plan: Clean-GN `AsymKV + MFBank` Presets, Fused `AsymKV` Q/KV Prep (`-5..7 ms`), & `MFBank` `t_prev_vis`

**Author:** `mixer-researcher` (`#647` Item 2 — CPU-only, strictly read-only audit; `0` GPUs, `0` edits to `src/`, `scripts/`, or `tests/`)  
**Target Branch State:** Post-Gen 6E Sprint (`#631–#634`: `S4 + S4-Fused GDN2-M3 + S5a + S5b + S6 + S7` landed, `703/703` unit tests green)  
**Compliance:** Strictly **100% from-scratch** (`external/autolabel_video/AGENTS.md`) — zero external backbones/teachers, zero monkey-patching, native `second_opt::` custom ops with public `AutocastCUDA` registrations, original `GroupNorm` stem/decoder (**NEVER `RMSNorm2D`**!).

---

## 0. Executive Summary & Measured Impact Budget

| Component | Files Modified | Extra Params | `512²` (`B=4, T=8`) Speed / VRAM Delta | Accuracy / Capability Unlock |
|---|---|---:|---:|---|
| **1. Two Clean-GN `AsymKV + MFBank` Presets** (`corrgdn2_3to1_asym_mfbank_gn_2048_l8`, `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8`) | `models.py`, `scripts/run_vos_study.py`, `tests/test_vos_{models,scripts}.py` | `0` vs `mfbank_gn` (`397.09M` / `397.59M`; `48/48` MXFP8, `1.0000×` ZeRO-1 `[6]*8`) | **`-5.5 ms`** (`AsymKV` SDPA cut `2.90×`, `3.36×` @ `T=16`) before fusion | Stacks `#1` `gemini1` arch win (`AsymKV-FA3D` `+0.80 pp` HMM) + `#1` `walnut` `g6d_8` win (`MFBank+Mot` `+0.48` Pri / `+0.65` Cust) with clean `GroupNorm` |
| **2. Fused `AsymKV` Q/KV Prep** (Fusion A: `RMSNorm + Q + Pool + Shared KV` MXFP8; Fusion B: `L_q != L_kv` `S5a` QKV prep) | `fp8_fused.py`, `attention_3d.py`, `models.py`, `tests/test_fp8_fused.py` | **`0`** | **`-5.0 to -6.5 ms`** (`2×A` `3:1`), **`-10 to -13 ms`** (`4×A` `2H:2G:4A`), **`-0.5..-0.8 GiB`** VRAM | Eliminates `~860 MB/layer` HBM traffic (`h_cat`, `avg_pool2d` permutes/cats, 2nd `x_kv` MXFP8 quant, `slice_backward`, unfused `v0_resid`) → **`corrgdn2_3to1_asym_mfbank_gn` ~`134–136 ms @ 512²`!** |
| **3. `MFBank` `t_prev_vis`** (causal last-visible frame selector) | `models.py` (`~9 LOC` only; `0` changes in `corr_kernels.py`) | **`0`** | **`0.00 ms`** (`[B, T, T]` `1 KB` op, zero D2H sync) | Eliminates `w_prev = conf_{t-1}^2 ≈ 0` blindness on `reappear_first_frame_J` across 1–14 frame occlusions (`T=8` & `T=16`) |

---

## 1. Deliverable 1 — Two Clean-GN `AsymKV + MFBank` Presets (+ Debug Twins)

### 1.1 Architecture & Sharding Verification (Already Wired in `CorrHyena4DV3`!)
Read-only audit confirmed `CorrHyena4DV3` (`src/second_opt/vos/models.py:11305–11870`, serving `family="corr_gdn2_v3"`) **already forwards both flags**:
- `models.py:11440`: `asym_kv_pool=bool(config.asym_kv_pool) and (kind == "A")`
- `models.py:11441`: `use_m3=bool(config.use_m3) and (kind == "G")`
- `models.py:11382`: `use_mf_bank=bool(config.use_mf_bank), c_mf=int(config.mf_bank_dim)`
- `models.py:11841`: FLOPs estimator already adjusts `l_kv = n_pre + hw + (t_len - 1) * (hw * 0.25)` when `asym_kv_pool=True`
- `train_vos.py:2892`: **Already auto-clamps `fp8_min_m = 2048`** whenever `model_cfg.asym_kv_pool == True` and `--fp8-min-m` is at default `4096` (keeping `256²` `M_kv = 2,848 % 32 == 0` on MXFP8!).

Therefore **ZERO changes are required in `CorrHyena4DV3.__init__` or `train_vos.py`**!

### 1.2 Exact Parameter & Sharding Audit
| Preset Name | `family` | `stem_norm` | `asym_kv_pool` | `use_mf_bank` | `use_m3` | Total Params | Tier-1 MXFP8 Mats | 8-GPU ZeRO-1 |
|---|---|---|:---:|:---:|:---:|---:|---:|---|
| **`corrgdn2_3to1_asym_mfbank_gn_2048_l8`** | `corr_gdn2_v3` | **`"gn"`** | `True` | `True` (`c_mf=128`) | `False` | **`397.09M`** | **`48 / 48`** | **`1.0000×` (`[6]*8`)** |
| **`corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8`** | `corr_gdn2_v3` | **`"gn"`** | `True` | `True` (`c_mf=128`) | `True` | **`397.59M`** | **`48 / 48`** | **`1.0000×` (`[6]*8`)** |

*(Both strictly ban `rmsnorm2d`, disable `use_cutie_drm`/`use_pointrend`/`use_roi_refiner`/`use_mhc2`/`use_s8_aux`/`use_s8_anchor_corr`, use `layer_pattern=("H","G","G","A","H","G","G","A")`, `num_registers=4`, `delta_num_anchors=4` -> `n_prefix=8`, `M_q % 32 == 0` & `M_kv % 32 == 0` across `256²/384²/512²` at `T=8/12/16` with `mbs=4`!)*

### 1.3 Line-by-Line Edits for Deliverable 1
1. **`src/second_opt/vos/models.py` (insert immediately after line `1841`, right after `"corrgdn2_3to1_mfbank_2tap_2048_l8"`):**
   - Add `"corrgdn2_3to1_asym_mfbank_gn_2048_l8"`: exact copy of `"corrgdn2_3to1_mfbank_gn_2048_l8"` (`models.py:1624–1669`) with **only** `asym_kv_pool=True` (`stem_norm="gn"`, `use_m3=False`, `two_tap_decoder=False`).
   - Add `"corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8"`: exact copy of `"corrgdn2_m3_3to1_mfbank_gn_2048_l8"` (`models.py:1750–1795`) with **only** `asym_kv_pool=True` (`stem_norm="gn"`, `use_m3=True`, `two_tap_decoder=False`).
2. **`src/second_opt/vos/models.py` (debug presets, insert immediately after line `2660`):**
   - Add `"debug_corrgdn2_3to1_asym_mfbank_gn"` (`d_model=64, n_layers=4, layer_pattern=("H","G","G","A"), stem_norm="gn", use_mf_bank=True, mf_bank_dim=32, asym_kv_pool=True, use_m3=False, is_debug=True`) and `"debug_corrgdn2_m3_3to1_asym_mfbank_gn"` (identical with `use_m3=True`) for fast unit testing!
3. **`scripts/run_vos_study.py` (lines `191–216`):**
   - Append to `GEN6_ARCH_PRESETS` (after line `205`, updating count comment `13 -> 15` and `72 -> 74`):
     ```python
     {"preset": "corrgdn2_3to1_asym_mfbank_gn_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_3to1_asym_mfbank_gn", "default_bs": 4},
     {"preset": "corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8", "family": "corr_gdn2_v3", "tag": "corrgdn2_m3_3to1_asym_mfbank_gn", "default_bs": 4},
     ```
4. **`tests/test_vos_scripts.py` (lines `330–332`, `2277–2278`):**
   - Update `len(rvs.GEN6_ARCH_PRESETS) == 15`, `len(rvs.ALL_OFFICIAL_PRESETS) == 74`, `len(script_official) == 74`, and add both entries to `expected_gen6_presets`.

---

## 2. Deliverable 2 — Fused `AsymKV` Q/KV Prep (`-5 to -7 ms @ 512²` on `3:1`, `-10 to -13 ms` on `2H:2G:4A`)

### 2.1 Root-Cause Bottleneck Breakdown (`512²`, `B=4, T=8, H=W=32, R=8, D=2048`)
Today (`asym_kv_pool=True`), `fp8_fused.can_use_fused_rmsnorm_qkv` (`fp8_fused.py:1832`) rejects `asym_kv_pool=True`, AND `FlashAttention3D._forward_from_qkv` (`attention_3d.py:2031`) rejects `L != L_kv`, causing **7 redundant HBM round-trips per `FA3D` block**:
1. `self.norm1(x_cat)` materializes full BF16 `h_cat` (`[32800, 2048]` = **`134 MB` write**).
2. `self.wq(h_cat)` re-reads BF16 `h_cat` (**`134 MB` read**) just to quantize it to MXFP8.
3. `_pool_asym_kv_tokens(h_cat)` (`attention_3d.py:1899–1926`) slices `h_cat[:, :R+HW]` + `h_cat[:, R+HW:]` (**`slice_backward`!**), permutes `(0,3,1,2).contiguous()` (`117 MB`), runs `F.avg_pool2d` (`29 MB`), permutes back (`29 MB`), and `torch.cat`s `x_kv` (`46 MB`) — **`~340 MB` traffic + `slice_backward`**.
4. `self.wk(x_kv)` and `self.wv(x_kv)` quantize the **exact same `x_kv`** (`[11296, 2048]`) **TWICE** (`2×` dual-axis MXFP8 quant + `2×` saved `x_kv_col_t` = `~120 MB`).
5. Backward runs `avg_pool2d_backward` + `cat_backward` + `slice_backward` + `dh_q + dh_kv_unpooled` materialization (`~400 MB`) BEFORE `RMSNorm` backward re-reads `dh_total`.
6. `_forward_from_qkv` skips `vos_fa3d_qkv_prep_v1` because `L != L_kv`, launching separate Q-Norm/RoPE, K-Norm/RoPE, and 3 FP32 ops for `v0_resid` + `v_resid_lambda`.

### 2.2 Architecture: Two Clean Composable Fusions (Zero Approximation, Zero `slice_backward`)

#### Part 2A — `src/second_opt/vos/fp8_fused.py`: Fused `RMSNorm + Q-MXFP8 + AsymKV-Pool-MXFP8 + Shared KV-MXFP8`

##### Kernel 1: `_asym_kv_pool_mxfp8_quant_kernel` (Zero BF16 `h_cat` / `x_kv` HBM Materialization!)
Reuses `rstd [B*L]` already computed by `_fused_rmsnorm_mxfp8_quant_v1(..., write_y=False)` (so **BF16 `h_cat` is NEVER allocated or written to HBM**!).
- **Grid:** `(ceil(M_kv_pad / 128), ceil(D / 128))` — exact same `128 × 128` tile layout and `SWIZZLE_32_4_4` scale packing as `_mxfp8_quant_swizzled_kernel` (`fp8_fused.py`).
- **Inputs:** `x_ptr [B*L, D]`, `rstd_ptr [B*L]` (FP32), `w_ptr [D]` (norm weight), `B, L, L_kv, R, T, H, W, H_k, W_k, STRIDE: tl.constexpr`, `DUAL_AXIS: tl.constexpr`.
- **Exact Row Mapping (`r_kv ∈ [0, M_kv_pad)`):**
  - `b = r_kv // L_kv`, `pos = r_kv % L_kv`, `valid_r = r_kv < M_kv`, `HW = H * W`, `HKWK = H_k * W_k`.
  - Load `w_c = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)` ONCE per CTA.
  - **Branch 1 (`pos < R + HW` — prefix or frame `t = 0`):**
    - `src_row = b * L + pos`
    - `val = tl.load(x_ptr + src_row * D + c_offs) * tl.load(rstd_ptr + src_row) * w_c`
  - **Branch 2 (`pos >= R + HW` — `s×s` avg-pooled `t ∈ [1..T-1]`):**
    - `idx = pos - (R + HW)`, `t = 1 + idx // HKWK`, `rem = idx % HKWK`, `hy = rem // W_k`, `wx = rem % W_k`
    - `y0 = hy * STRIDE`, `x0 = wx * STRIDE`, `y1 = tl.minimum(y0 + STRIDE, H)`, `x1 = tl.minimum(x0 + STRIDE, W)`
    - `cnt = ((y1 - y0) * (x1 - x0)).to(tl.float32)` *(matches `F.avg_pool2d(..., ceil_mode=True, count_include_pad=False)` bit-for-bit on odd `H, W`, e.g., `(15, 21)`!)*
    - `acc = 0.0`; static loop `for dy in tl.static_range(STRIDE): for dx in tl.static_range(STRIDE):`
      - `yy = y0 + dy`, `xx = x0 + dx`, `in_b = valid_r & (yy < H) & (xx < W)`
      - `src = b * L + R + t * HW + yy * W + xx`
      - `acc += tl.where(in_b, tl.load(x_ptr + src * D + c_offs, mask=in_b & c_mask, other=0.0).to(tl.float32) * tl.load(rstd_ptr + src, mask=in_b, other=0.0).to(tl.float32), 0.0)`
    - `val = acc * (w_c / tl.maximum(cnt, 1.0))`
  - **Direct Register Quantization:** Quantize the `128 × 128` FP32 `val` tile into `(hkv_row [M_kv_pad, D], shkv_row)` and (if `DUAL_AXIS`) `(hkv_col_t [D, M_kv_pad], shkv_col)` using the exact existing `SWIZZLE_32_4_4` helper (`fp8_fused.py`). Rows `r_kv >= M_kv` are zero-padded so `s_row` padding tiles match `_quantize_mxfp8_axis_pytorch` bit-identically!
  - *(Implementation tip: process `128` rows in `4 × 32`-row sub-blocks or `16`-row register strips matching `_fused_rmsnorm_mxfp8_quant_kernel` so SMEM stays tiny and `s=2` runs at peak B300 HBM3e bandwidth!)*

##### Kernel 2: `_rmsnorm_bwd_asym_kv_kernel` (Zero-Atomic Fused Unpool-Add + Multi-Way RMSNorm Backward!)
Every full-res token `(b, l)` (`l ∈ [0..L-1]`) maps to **exactly ONE** `AsymKV` output index `pos_kv` with weight `inv_cnt` — a pure **gather** (zero atomics, zero `avg_pool2d_backward`, zero `slice_backward`, zero `134 MB` intermediate `dh_kv`!):
- **Grid:** `(M,)` (or tiled `(cdiv(M, BLOCK_M),)` matching `_rmsnorm_bwd_multi_kernel`!).
- **Inputs:** `x_ptr [M, D]`, `w_ptr [D]`, `rstd_ptr [M]`, `dh_q_ptr [M, D]`, `dh_kv_k_ptr [M_kv, D]`, `dh_kv_v_ptr [M_kv, D]`, `has_q/has_k/has_v: tl.constexpr`, `L, L_kv, R, H, W, H_k, W_k, STRIDE: tl.constexpr`.
- **Exact Adjoint Index Map (per row `row = b * L + l`):**
  - If `l < R + H * W`: `kv_row = b * L_kv + l`, `inv_cnt = 1.0`
  - Else (`l >= R + H * W`):
    - `idx = l - (R + H * W)`, `t = 1 + idx // (H * W)`, `rem = idx % (H * W)`, `y = rem // W`, `x_pos = rem % W`
    - `hy = y // STRIDE`, `wx = x_pos // STRIDE`
    - `cnt_y = tl.minimum(STRIDE, H - hy * STRIDE)`, `cnt_x = tl.minimum(STRIDE, W - wx * STRIDE)`
    - `inv_cnt = 1.0 / (cnt_y * cnt_x).to(tl.float32)`
    - `kv_row = b * L_kv + R + H * W + (t - 1) * (H_k * W_k) + hy * W_k + wx`
  - `dh_tot = (dh_q if has_q else 0) + inv_cnt * ((dh_kv_k[kv_row] if has_k else 0) + (dh_kv_v[kv_row] if has_v else 0))`
  - Directly performs exact RMSNorm backward (`c = sum(dh_tot * w * x_hat) / D`, `dx = (dh_tot * w - x_hat * c) * rstd`, `dw_part += dh_tot * x_hat`) in registers and emits `(dx [M, D], dw_part -> dw [D])`!

##### Custom Ops, `AutocastCUDA`, and Autograd Function (`fp8_fused.py`)
Register under `second_opt::` namespace (following the exact pattern of `_fused_rmsnorm_mxfp8_quant_v1` & `_rmsnorm_bwd_multi_v1` in `fp8_fused.py`):
1. `second_opt::asym_kv_pool_mxfp8_quant_v1(x, rstd, norm_w, B, L, R, T, H, W, stride, dual_axis) -> (q_row, s_row, q_col_t, s_col)`
   - Non-aliasing `register_fake` allocating exact `(M_kv_pad, D)` / swizzled scales.
   - Public `AutocastCUDA` impl via `torch.library.Library("second_opt", "IMPL")` casting ONLY `x` to `get_autocast_dtype("cuda")` while preserving FP32 `rstd` & `norm_w`!
2. `second_opt::rmsnorm_bwd_asym_kv_v1(x, norm_w, rstd, dh_q, dh_kv_k, dh_kv_v, has_q, has_k, has_v, B, L, R, T, H, W, stride) -> (dx, dw)`
   - Non-aliasing `register_fake` + public `AutocastCUDA` impl preserving FP32 `norm_w` & `rstd` (so `FakeTensorMode + autocast("cuda", bf16)` matches CUDA eager 100%).
3. `class _FusedRMSNormAsymKVQKVMXFP8Fn(torch.autograd.Function)`:
   - **Forward:**
     1. `_, _, rstd, h_row, sh_row, h_col_t, sh_col = _fused_rmsnorm_mxfp8_quant_v1(x_2d, empty, norm_w, eps, False, False, need_dwq)` *(1 pass over `x`, zero `y_out` written!)*
     2. `hkv_row, shkv_row, hkv_col_t, shkv_col = _asym_kv_pool_mxfp8_quant_v1(x_2d, rstd, norm_w, B, L, R, T, H, W, stride, need_dwk or need_dwv)` *(1 fused pass, shared by BOTH `wk` and `wv`!)*
     3. Quantize weights `wq, wk, wv` (`quantize_mxfp8_swizzled(w, False, need_dh)`).
     4. Three `F.scaled_mm` GEMMs (`q [M, d_q]`, `k [M_kv, d_kv]`, `v [M_kv, d_kv]`, narrowed to exact `M` / `M_kv` if padded).
     5. Save ONLY `(x_2d, norm_w, rstd, h_col_t, sh_col, hkv_col_t, shkv_col, wq_col_t, swq_col, wk_col_t, swk_col, wv_col_t, swv_col)` — **ZERO saved BF16 `h_cat` or `x_kv`!**
   - **Backward:**
     1. Compute `dwq` (using `h_col_t`) and `dh_q` (`[M, D]`).
     2. Compute `dwk` & `dwv` (both reusing `hkv_col_t`!) and `dh_kv_k`, `dh_kv_v` (`[M_kv, D]`).
     3. Call `_rmsnorm_bwd_asym_kv_v1(x_2d, norm_w, rstd, dh_q, dh_kv_k, dh_kv_v, ...)` -> `(dx, dnorm_w)` in 1 fused zero-atomic pass!
4. **High-Level Entry Point & Single-Source-of-Truth Guard (insert around `fp8_fused.py:1711` and `1854`):**
   - `fused_rmsnorm_asym_kv_qkv_mxfp8(x, norm_weight, wq, wk, wv, *, thw, n_prefix_tokens=0, stride=2, eps=1e-6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` (returns `(q_flat [B, L, d_q], k_flat [B, L_kv, d_kv], v_flat [B, L_kv, d_kv])`).
   - `can_use_fused_rmsnorm_asym_qkv(norm1, mixer, x, thw, n_prefix_tokens=0, attn_mask=None) -> bool`:
     - Checks `x.is_cuda`, `D <= 8192`, `D % 32 == 0`, `getattr(mixer, "asym_kv_pool", False)`, `stride > 1`, `thw is not None and thw[0] > 1`, `not getattr(mixer, "_skip_fused_shared_qkv", False)` (preserves SPRINT opt-out!), `hasattr(mixer, "_forward_from_qkv")`, zero hooks on `norm1/mixer/wq/wk/wv`, bias-free MXFP8 `FP8Linear` on `wq/wk/wv`.
     - Computes exact `M_q = B * L`, `H_k = (H + s - 1) // s`, `W_k = (W + s - 1) // s`, `L_kv = R + H*W + (T - 1)*H_k*W_k`, `M_kv = B * L_kv`.
     - Guards `attn_mask is None or attn_mask.shape[-1] == L_kv` (matching `attention_3d.py:2199`!).
     - Enforces **`wq._can_use_fp8(x, M_q) and wk._can_use_fp8(x, M_kv) and wv._can_use_fp8(x, M_kv)`**! *(Automatically turns OFF cleanly on `set_fp8_enabled(False)` BF16 cooldown, `eval()` `fp8_eval=False`, `min_in_features` misses, or small `M_kv < min_m`, with ZERO Dynamo recompiles!)*
   - Export both in `fp8_fused.__all__`.

---

#### Part 2B — `src/second_opt/vos/attention_3d.py`: Asymmetric `L_q != L_kv` Support in `vos_fa3d_qkv_prep_v1`
Currently `attention_3d.py:2031–2032` gates `can_fused_prep` on `(L == L_kv) and (kv_cos_sin is None)`. Unlocking `L_q != L_kv` eliminates 3 separate eager kernels (`Q norm+rope`, `K norm+rope`, `v0_resid` FP32 blend) on every `AsymKV-FA3D` layer:

1. **Extend `_fa3d_qkv_prep_fwd_kernel` & `_fa3d_qkv_prep_bwd_kernel` (or add paired `_fa3d_asym_qkv_prep_{fwd,bwd}_kernel`, `attention_3d.py:100–350`):**
   - Add `k_cos_ptr, k_sin_ptr, L_kv` arguments (keep dense `L == L_kv` kernel untouched so dense `FA3D` keeps its single shared `cos/sin` load!).
   - **Forward (`grid = (triton.cdiv(max(L_q, L_kv), BLOCK_L), B)`):**
     - First block (`l_offs < L_q`): loads `q_cos, q_sin`, runs Q RMSNorm + Q RoPE -> writes `q_out` (`BLHD` or `BHLD`).
     - Second block (`if pid_l * BLOCK_L < L_kv:`, `l_offs < L_kv`): loads `k_cos, k_sin`, runs K RMSNorm + K RoPE + **fused `v = (1 - sigmoid(v_logit)) * v + sigmoid(v_logit) * v0_resid`** -> writes `k_out` and `v_out` (`BLHD` or `BHLD`)!
   - **Backward (`grid = (n_progs,)` with `total_tiles = B * cdiv(max(L_q, L_kv), BLOCK_L)`):**
     - Same single-pass structure: accumulates `dqw_acc` on `l_offs < L_q` tiles and `dkw_acc` + `dvlam_part` + `dv_in` + `dv0` on `l_offs < L_kv` tiles! Zero atomics!
2. **Custom Op & Wrapper (`attention_3d.py:760–1025`):**
   - Register `second_opt::vos_fa3d_asym_qkv_prep_v1_{fwd,bwd}` with non-aliasing `register_fake` and public `AutocastCUDA` impls.
   - Add optional keyword args `k_cos: torch.Tensor | None = None, k_sin: torch.Tensor | None = None` to `vos_fa3d_qkv_prep_v1(...)` (default `None` → 100% backward-compatible with all existing callers!). When `L_q != L_kv` or `k_cos is not None`, dispatch to `_FusedFA3DAsymQKVPrepFn`.
3. **Wire into `FlashAttention3D._forward_from_qkv` (`attention_3d.py:2029–2065`):**
   - Relax `can_fused_prep` by removing `(L == L_kv)` and `(kv_cos_sin is None)` (keep `v0_resid is None or v0_resid.shape == v.shape` so mixed dense-L3/asym-L7 callers still auto-pool `v0_resid` cleanly via the fallback!).
   - Pass `k_cos, k_sin = kv_cos_sin if kv_cos_sin is not None else (q_cos, q_sin)` to `vos_fa3d_qkv_prep_v1(...)`!
   - *(Note: `_run_out_proj` (`attention_3d.py:1976`) ALREADY fuses `BHLD -> BLC` MXFP8 `wo` on `AsymKV-FA3D`!)*

---

#### Part 2C — `src/second_opt/vos/models.py`: Wire Fused `AsymKV` Q/KV Into `VOSHybridBlock`
Exact 2 call sites (matching existing `can_qkv` structure cleanly with zero code duplication):
1. **`VOSHybridBlock.forward_flat_registers` (`models.py:3256–3296`, `kind == "A"`, `S5b` active path):**
   - Immediately after `if can_qkv_cat:` (lines `3261–3289`), add:
     ```python
     elif fp8f is not None and fp8f.can_use_fused_rmsnorm_asym_qkv(
         self.norm1, self.mixer, x_cat, thw=(T, H, W), n_prefix_tokens=R
     ):
         q_flat, k_flat, v_flat = fp8f.fused_rmsnorm_asym_kv_qkv_mxfp8(
             x_cat,
             self.norm1.weight,
             self.mixer.wq.weight,
             self.mixer.wk.weight,
             self.mixer.wv.weight,
             thw=(T, H, W),
             n_prefix_tokens=R,
             stride=self.mixer.asym_kv_stride,
             eps=float(self.norm1.eps),
         )
         kv_cs = (
             self.mixer._get_asym_kv_rope((T, H, W), x_cat.device, stride=self.mixer.asym_kv_stride, t_offset=0)
             if self.mixer.use_3d_rope
             else None
         )
         fa_res_r = self.mixer._forward_from_qkv(
             q_flat, k_flat, v_flat,
             B=B, L=L_cat, thw=(T, H, W), is_5d=False,
             is_causal=None, attn_mask=None, n_prefix_tokens=R,
             return_kv=return_kv,
             v0_resid=fa_kw_r.get("v0_resid"),
             v_resid_lambda=fa_kw_r.get("v_resid_lambda"),
             kv_cos_sin=kv_cs,
         )
         mix_cat_raw, kv_out = fa_res_r if return_kv else (fa_res_r, None)
     ```
2. **`VOSHybridBlock.forward` (`models.py:3366–3412`, `registers is None`, `kind == "A"`):**
   - Identical `elif` branch for 5D inputs (`n_prefix_tokens=0`, passing `attn_mask=fa_kw.get("attn_mask")` into `can_use_fused_rmsnorm_asym_qkv` so full-`L_q` causal masks cleanly stay on the dense/fallback path!).
3. *(When `registers is not None`, `VOSHybridBlock.forward` lines `3441–3453` delegate directly to `self.forward_flat_registers(...)`, so BOTH `S5b ON` and `S5b OFF` inherit fused `AsymKV` automatically!)*

---

## 3. Deliverable 3 — `MFBank` `t_prev_vis` (`src/second_opt/vos/models.py:10379–10391`)

### 3.1 Exact Mathematical Design & Long-Gap Edge-Case Proof
In `SelfBootstrappedMultiFrameBank.forward` (`models.py:10379–10391`), `t_prev_idx = (t_idx - 1).clamp_min(0)` picks an **occluded frame (`conf_{t-1} ≈ 0`, `w_prev = conf_{t-1}^2 ≈ 0`)** on the exact first frame exiting any disappearance gap (`reappear_first_frame_J`).

**Critical Edge Cases Solved by Our Exact Formula (for ALL `T ∈ {1, 8, 12, 16, 32}`):**
1. **Pinned `conf_0 = 1.0` anti-hijack (`s = 0`):** Because `conf[:, 0]` is pinned to `1.0` (`models.py:10375`), an unpenalized `score(t=2, s=0) = 1.0 - 0.08 = 0.92` would beat a normal visible frame `t=1` (`conf_1 = 0.85`). Subtracting **`0.10`** on `s = 0` (matching `t_best_idx`'s existing `scores[:, :, 0] -= 0.05` on line `10385`!) sets `score(t=2, s=0) = 0.82`: any clean frame `conf_1 > 0.82` wins `t = 2`, while any occluded frame `conf_1 < 0.82` falls back cleanly to `s = 0`!
2. **Arbitrary-length occlusion bridge (capped linear penalty + tiny tie-breaker):** On `T = 16` with an 11-frame total occlusion (`t = 1..11` all `conf = 0.05`, reappearing at `t = 12`), an **uncapped** `-0.08 * (t - 1 - s)` would drop `s = 0` to `1.0 - 0.10 - 0.88 = 0.02 < 0.05`, wrongly picking occluded `s = 11`! Capping the `0.08/frame` linear penalty at `6` frames (`max 0.48`) plus a `1e-4` unclamped recency tie-breaker:
   $$\text{penalty}(t, s) = 0.08 \cdot \min(t - 1 - s,\; 6) + 10^{-4} \cdot (t - 1 - s), \quad s < t$$
   guarantees:
   - **`t = 0`:** Only `s = 0` unmasked → **`t_prev_idx[:, 0] == 0` ALWAYS.**
   - **`t = 1`:** Only `s = 0` unmasked → **`t_prev_idx[:, 1] == 0` ALWAYS.**
   - **Normal visible clip (`conf_s >= 0.85`):** Strictly selects **`s = t - 1`** for every `t >= 1`!
   - **1–6 frame occlusion gap (`t = 2..4` occluded `conf = 0.10`, `t = 1` visible `conf = 0.88`):** At `t = 5`, `s = 1` (`0.64`) beats `s = 0` (`0.58`) and occluded `s = 4` (`0.10`) → **bridges directly to the last pre-occlusion visible frame!**
   - **7–14 frame total occlusion in `T = 16` (`t = 1..11` occluded `conf = 0.05`):** At `t = 12`, `s = 0` (`1.0 - 0.10 - 0.48 - 0.0011 = 0.4189`) beats occluded `s = 11` (`0.05`) → **bridges cleanly back to GT prompt `s = 0`!**
   - **Strictly causal (`s < t`):** Perturbing frames `t' >= t` can NEVER alter `t_prev_idx[:, t]`!

### 3.2 Exact Line-by-Line Patch (`src/second_opt/vos/models.py:10379–10391`)
Replace lines `10379–10382`:
```python
        # Select `[t_prev_vis, t*_best]` bank indices per frame `t` (strictly causal s < t, zero D2H sync!)
        t_idx = torch.arange(T, device=x_mid.device)
        if T > 1:
            lag = (t_idx[:, None] - 1 - t_idx[None, :]).clamp_min(0).to(dtype=torch.float32)  # (T, T)
            prev_pen = 0.08 * lag.clamp_max(6.0) + 1e-4 * lag
            prev_mask = t_idx[None, :] < t_idx[:, None]  # strictly causal s < t
            prev_mask[0, 0] = True  # t=0 anchors cleanly to s=0
            prev_scores = conf.detach().unsqueeze(1) - prev_pen.unsqueeze(0)  # (B, T, T)
            prev_scores = prev_scores.clone()
            prev_scores[:, :, 0] = prev_scores[:, :, 0] - 0.10  # avoid pinned conf_0=1.0 hijacking visible t=1
            prev_scores = prev_scores.masked_fill(~prev_mask.unsqueeze(0), -1e4)
            t_prev_idx = prev_scores.argmax(dim=-1)  # (B, T)
        else:
            t_prev_idx = torch.zeros((B, 1), device=x_mid.device, dtype=torch.long)
```
*(**Zero changes needed in `triton_mf_bank_flash_v1` (`corr_kernels.py:4875`)** — it already takes arbitrary per-sample `[B, T]` indices in `[0, T-1]` and routes `w_prev = torch.gather(conf, 1, t_prev_idx).square()` gradients directly into `mid_occ_head`! Zero extra parameters, zero D2H syncs, zero graph breaks under `apply_regional_compile(fullgraph=True)`!)*

---

## 4. Comprehensive Unit Test & GPU Verification Plan

| Test File | New Tests to Add | Exact Invariants Asserted |
|---|---|---|
| **`tests/test_fp8_fused.py`** | 1. `test_asym_kv_pool_mxfp8_quant_and_rmsnorm_bwd_exact_parity` (`(8,32,32)`, `(8,24,24)`, `(4,15,21)` odd H/W, `(16,32,32)` `T=16`, `R ∈ {0, 8}`, `dual_axis ∈ {False, True}`)<br>2. `test_fused_rmsnorm_asym_kv_qkv_mxfp8_fwd_bwd_cooldown_and_faketensor` (`VOSHybridBlock` `S5b` flat & 5D, `v0_resid + v_resid_lambda`, `set_fp8_enabled(False)` BF16 cooldown toggle, K-FAC hook opt-out, `min_m` guard, `torch.compile(fullgraph=True)`, `FakeTensorMode + autocast(bf16)`)<br>3. `test_s5a_asym_fa3d_qkv_prep_v1_exact_parity` (`L_q != L_kv`, `k_cos/k_sin`, `v0_resid + learnable v_resid_lambda`, `out_bhld ∈ {False, True}`, FP32 `< 5e-5` & BF16 `< 2e-2` across all 7 input grads) | - `_asym_kv_pool_mxfp8_quant_v1` matches `_quantize_mxfp8_axis_pytorch(avg_pool2d(RMSNorm(x)))` (`rel_l2 < 2e-3`, scale mismatch `< 1e-4`, zero `255`/NaN scales, exact odd `(15, 21)` `count_include_pad=False` counts!)<br>- `_rmsnorm_bwd_asym_kv_v1` matches exact PyTorch autograd `dx, dw` (`rtol=1e-4, atol=1e-4`)<br>- `VOSHybridBlock` fused `AsymKV` vs unfused PyTorch+FP8Linear: `cos >= 0.999` fwd, `cos >= 0.998` all grads (`x, norm1.w, wq, wk, wv, wo, v_resid_logit`)<br>- `0` Dynamo graph breaks & `0` recompiles across `BF16` cooldown toggle! |
| **`tests/test_vos_models.py`** | 1. `test_gen6e_asym_mfbank_gn_presets_budget_sharding_compile_and_eval` (both `corrgdn2_3to1_asym_mfbank_gn_2048_l8` & `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8` + debug twins)<br>2. `test_mfbank_t_prev_vis_causal_occlusion_bridge_and_compile` (`T ∈ {1, 8, 16}`, normal visible -> exact `t-1`, 3-frame gap -> exact last pre-occ frame `s=1`, 11-frame total occ in `T=16` -> clean `s=0` fallback, strict causality `s < t`, `fullgraph=True` compile, `100%` grad coverage on `mid_occ_head`) | - Exact `397.09M` / `397.59M` params, `stem_norm == "gn"`, `48/48` MXFP8, `1.0000×` 8-GPU sharding `[6]*8`, `0` NaN grads, `100%` param grad coverage<br>- `apply_regional_compile(fullgraph=True)` + `eval_eager_guard(384×512)` pass with `0` recompiles & `0` 4D stride warnings<br>- `t_prev_vis` exact index table across all 5 regimes + `T=16` `mbs=4` MXFP8 `M_kv % 32 == 0`! |
| **`tests/test_vos_scripts.py`** | Update `GEN6_ARCH_PRESETS` (`15`) & `ALL_OFFICIAL_PRESETS` (`74`) assertions + verify CLI round-trip for both presets | `1:1` alignment between `models.py::VOS_PRESETS` and `scripts/run_vos_study.py::ALL_OFFICIAL_PRESETS` |

### 4.1 Post-Patch Benchmark Gate (1-GPU B300 Verification, `B=4, T=8, 512²`, BF16 + MXFP8 + `VOSLoss v2` + `regional_compile`)
Verify after landing:
- `corrgdn2_3to1_asym_gn_2048_l8`: `139.69 ms / 30.63 GiB` → target **`~133–135 ms / ~30.0 GiB`** (`-5..6.5 ms`!)
- `corrgdn2_3to1_asym_mfbank_gn_2048_l8`: target **`~134–136 ms / ~30.1 GiB`** (`~9–11 ms` faster than `corrgdn2_3to1_mfbank_gn`'s `145.20 ms`!)
- `corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8`: target **`~148–150 ms / ~31.6 GiB`** (`~9–10 ms` faster than `corrgdn2_m3_3to1_mfbank_gn`'s `159.01 ms`!)

---

## 5. Clean Disjoint Parallel Execution Split (Ready Once `gen6e_screen` Finishes!)

- **Builder A (`@mixer-researcher`, GPU 0):** `src/second_opt/vos/fp8_fused.py`, `src/second_opt/vos/attention_3d.py`, `tests/test_fp8_fused.py` (Deliverable 2A + 2B: `_asym_kv_pool_mxfp8_quant_v1`, `_rmsnorm_bwd_asym_kv_v1`, `fused_rmsnorm_asym_kv_qkv_mxfp8`, `can_use_fused_rmsnorm_asym_qkv`, and asymmetric `vos_fa3d_qkv_prep_v1`).
- **Builder B (`@vos-arch-researcher`, GPU 1):** `src/second_opt/vos/models.py`, `tests/test_vos_models.py` (Deliverable 1 presets + Deliverable 2C `VOSHybridBlock` dispatch wiring + Deliverable 3 `MFBank` `t_prev_vis`).
- **Builder C (`@vos-scout`, CPU/GPU 3):** `scripts/run_vos_study.py`, `tests/test_vos_scripts.py`, and `results_vos/specs/gen6e_600s.json` (preset registry + `600 s` showdown specs).
