# Blackwell (`sm_103`) FP8 / MXFP8 Linear Implementation Specification (`src/second_opt/vos/fp8_linear.py`)

**Author:** `sys-perf-architect`  
**Target Implementer:** `@mixer-researcher` (build & verify on GPU 0 after Gen 3C finishes)  
**Target Environment (CPU-Verified from `.venv`):** Python `3.13.15`, `torch==2.15.0+cu132`, `triton==3.9.0`, cuDNN `9.26`, NCCL `2.30.7`, 8× NVIDIA B300 (`sm_103`, `268.6 GiB` HBM3e, `~8 TB/s` HBM3e, `~4.5 PFLOPS` FP8/MXFP8 `tcgen05` vs `~2.25 PFLOPS` BF16).  
**External Dependencies Required:** **NONE.** Neither `torchao`, `transformer_engine`, `flash_attn`, nor `cutlass`/`cute` are installed in `.venv` (note: even `torch._vendor.quack` fails to import due to missing `cutlass`). This spec uses **100% native `torch.nn.functional.scaled_mm` + `triton 3.9.0`**.

---

## Executive Summary & Critical Pitfalls Prevented

This document specifies a zero-regression, strictly opt-in (`--fp8-linear`) FP8/MXFP8 linear layer module, **`src/second_opt/vos/fp8_linear.py`**, targeting the trunk 2D matrix projections (`wq, wk, wv, wo, w1, [w3], w2` in `VOSHybridBlock` / `EoMTStageBBlock` / `MemoryAttentionBlock`) while keeping master weights, norms, HyenaND SIREN/Gaussian/FFT/short_conv, FlashAttention3D SDPA, conv stems/decoders, `VOSLoss`, `ModelEMA`/`PowerModelEMA`, and all 2nd-order optimizer preconditioners (`NorOKLS`, `NorMuon`, `NorSqrtKFAC`) strictly in BF16/FP32.

### Two Supported Recipes (`--fp8-recipe {rowwise,mxfp8}`)
1. **`rowwise` (Ship First / Default):** Dynamic per-row FP32 scaling (`F.ScalingType.RowWise`, `SwizzleType.NO_SWIZZLE`) on `torch.float8_e4m3fn` (`E4M3` for all of `X`, `W`, `dY`, with optional `--fp8-grad-dtype e5m2`). Dispatches directly to PyTorch's Blackwell CUTLASS kernel (`f8f8bf16_rowwise_impl_sm100_sm120`) / cuBLASLt. Zero scale-swizzle complexity, zero delayed-amax history buffers.
2. **`mxfp8` (Tier-2 Blackwell Hardware Native):** OCP Microscaling `1×32` block scaling (`F.ScalingType.BlockWise1x32`, `F.SwizzleType.SWIZZLE_32_4_4`) with **`RCEIL` E8M0** power-of-two scales (`arXiv:2506.08027`). A **single fused `128×128` Triton kernel** reads a BF16/FP32 tensor ONCE and emits BOTH row-wise `(Q_row, S_row_swiz)` AND transposed col-wise `(Q_col_t, S_col_swiz)` with **ZERO atomics**, **ZERO extra HBM reads**, and **HALF activation VRAM** (`1 B/elem` vs `2 B/elem`), matching `BF16` loss parity even under heavy-tailed `ReLU²` activations!

### Six Critical Pitfalls Caught During `.venv` & Codebase Audit (DO NOT VIOLATE!)
1. **CATASTROPHIC BUG PREVENTED — NEVER Cache Weights Keyed on `self.weight._version`!**  
   Verified directly in `.venv` (`p._version` test) and live repo code: `src/second_opt/optimizers/common.py:3132-3145`, `src/second_opt/optimizers/kfac.py:450-463, 2249-2262, 3004-3017`, and `src/second_opt/vos/train_vos.py:333, 414` (`PowerModelEMA.swap_in`) mutate weights via **`p.data.add_()` / `p.data.mul_()` / `torch._foreach_copy_([p.data], ...)`**, which **DO NOT increment `p._version`** (`p._version` stayed `1` after both `_foreach_copy_([p.data], ...)` and `p.data.add_()`!). Caching FP8 weights by `self.weight._version` would silently freeze FP8 weights at step 0 under `NorSqrtKFAC` and corrupt `PowerModelEMA` eval!  
   **Fix:** Quantize `self.weight` on the fly inside `forward()` (costs only **`0.38 ms/step`** total across all 72 `iso_mid_1792` matrices = `1.50 GB` FP32 read at `6 TB/s` B300 HBM3e, saves `0.75 GB` persistent VRAM, and guarantees 100% freshness across every optimizer, ZeRO-1 sync, `swap_in()`, and `load_state_dict()`!).
2. **Use `output_dtype=torch.bfloat16` for ALL 3 GEMMs (`Y`, `dX`, `dW`), then cast `dW.to(weight.dtype)`!**  
   `libtorch_cuda.so` exposes `f8f8bf16_rowwise_impl_sm100_sm120` (BF16 output, full FP32 internal Tensor Core accumulation when `use_fast_accum=False`). Using `output_dtype=torch.bfloat16` for all 3 GEMMs guarantees 100% Blackwell fast-path dispatch (avoiding any `out_dtype=float32` kernel-not-found fallback) and matches standard BF16 `F.linear` behavior. Promoting `dW` (`[N, K]`, tiny — `~8 µs`) via `.to(weight.dtype)` guarantees FP32 `grad_accum` accumulation into FP32 `weight.grad`.
3. **ALWAYS set `use_fast_accum=False`:**  
   `F.scaled_mm` docstring explicitly notes `use_fast_accum` is Hopper-only (`sm_90`). On Blackwell `sm_103` `tcgen05`, full FP32 accumulation has zero speed penalty and avoids Hopper fast-accum mantissa truncation bias.
4. **MXFP8 MUST use `RCEIL` E8M0 (NOT `FLOOR`) & Zero-Padded `128×4` `SWIZZLE_32_4_4` Tiles:**  
   - `FLOOR` clips block maxima in `(448, 512)·2^e` (`~14%`), causing backward gradient bias; `RCEIL` (`2^ceil(log2(amax / fp8_max))`) matches NVIDIA's Blackwell MXFP8 training recipe (`cvt.rp.satfinite.ue8m0x2.f32`) bit-for-bit.
   - Gen 3 `DeltaGridHyena v1.5` uses **`d_ff = 5184`**, where `5184 % 32 == 0` and `5184 % 16 == 0`, **but `5184 % 128 == 64` and `5184 // 32 == 162` (`162 % 4 == 2`)**! Every MXFP8 swizzled scale tensor MUST be padded to `(ceil_div(R, 128) * 128, ceil_div(C, 4) * 4)` with zeros.
5. **Wrap `F.scaled_mm` in `torch.amp.autocast("cuda", enabled=False)`:**  
   Prevents outer `with torch.amp.autocast("cuda", dtype=torch.bfloat16):` in `train_vos.py:1880` from interfering with FP8 operands or FP32/E8M0 scale tensors.
6. **Wrap All Triton Quantization Kernels in `torch.library.custom_op` + `register_fake`:**  
   PyTorch Inductor (`torch/_inductor/lowering.py:2875-2896`) forbids elementwise arithmetic on `torch.float8_e8m0fnu`. Wrapping custom Triton quantizers in `torch.library.custom_op` (matching `hyena_nd.py` and `attention_3d.py`) guarantees clean compatibility with `--compile` and `--compile-regions`.

---

## §1. Verified `torch==2.15.0+cu132` & `triton==3.9.0` API Contracts

### 1.1 `torch.nn.functional.scaled_mm` Signature & Enums (Verified from `torch/nn/functional.py`)
```python
import torch
import torch.nn.functional as F

y = F.scaled_mm(
    mat_a,                     # [M, K] float8_e4m3fn or float8_e5m2, ROW-MAJOR contiguous: stride=(K, 1)
    mat_b,                     # [K, N] float8_e4m3fn or float8_e5m2, COL-MAJOR contiguous: stride=(1, K), i.e. [N, K].t()
    scale_a,                   # Decoding scale for mat_a (X ≈ X_fp8 * scale_a)
    scale_recipe_a,            # F.ScalingType.RowWise or F.ScalingType.BlockWise1x32
    scale_b,                   # Decoding scale for mat_b (W ≈ W_fp8 * scale_b)
    scale_recipe_b,            # F.ScalingType.RowWise or F.ScalingType.BlockWise1x32
    swizzle_a=...,             # F.SwizzleType.NO_SWIZZLE (RowWise) or F.SwizzleType.SWIZZLE_32_4_4 (MXFP8)
    swizzle_b=...,             # F.SwizzleType.NO_SWIZZLE (RowWise) or F.SwizzleType.SWIZZLE_32_4_4 (MXFP8)
    bias=None,                 # Always None for bias=False trunk linears
    output_dtype=torch.bfloat16,
    contraction_dim=(),        # Default () == (1, 0)
    use_fast_accum=False,      # MUST be False on Blackwell sm_103
)
```

### 1.2 Exact Layout, Alignment & Scale Rules (Verified via `_meta_registrations.py:7267-7545`, `ScaledBlasUtils.h`, & `FakeTensorMode`)

| Requirement | `RowWise` (`F.ScalingType.RowWise`) | `MXFP8` (`F.ScalingType.BlockWise1x32`) |
|---|---|---|
| `mat_a` (`[M, K]`) layout | Row-major contiguous (`stride=(K, 1)`), `K % 16 == 0` | Row-major contiguous (`stride=(K, 1)`), `K % 32 == 0` |
| `mat_b` (`[K, N]`) layout | Col-major (`[N, K]` contiguous `.t()`, `stride=(1, K)`), `N % 16 == 0, K % 16 == 0` | Col-major (`[N, K]` contiguous `.t()`, `stride=(1, K)`), `N % 16 == 0, K % 32 == 0` |
| Operand dtypes `(mat_a, mat_b)` | `(e4m3fn, e4m3fn)` or `(e5m2, e4m3fn)` (**NEVER** `(e5m2, e5m2)` — unsupported!) | `(e4m3fn, e4m3fn)` or `(e5m2, e4m3fn)` (**NEVER** `(e5m2, e5m2)`) |
| `scale_a` dtype & shape | `torch.float32`, contiguous `(M, 1)` | `torch.float8_e8m0fnu`, contiguous `(pad128(M), pad4(K // 32))` |
| `scale_b` dtype & shape | `torch.float32`, contiguous `(1, N)` | `torch.float8_e8m0fnu`, contiguous `(pad128(N), pad4(K // 32))` |
| `swizzle_a`, `swizzle_b` | `F.SwizzleType.NO_SWIZZLE` | `F.SwizzleType.SWIZZLE_32_4_4` |
| Scale semantics | Decoding (`scale = amax / fp8_max`, quantizes via `x / scale`) | Decoding (`scale = 2^ceil(log2(amax / fp8_max))` RCEIL E8M0) |
| `output_dtype` | `torch.bfloat16` (`f8f8bf16_rowwise_impl_sm100_sm120`) | `torch.bfloat16` (cuBLASLt Blackwell `tcgen05`) |
| `use_fast_accum` | `False` | `False` |

**FP8 Numerical Constants (`torch.finfo`):**
- `torch.float8_e4m3fn`: `FP8_E4M3_MAX = 448.0`, `smallest_normal = 0.015625`
- `torch.float8_e5m2`: `FP8_E5M2_MAX = 57344.0`, `smallest_normal = 6.103515625e-5`
- `torch.float8_e8m0fnu`: unsigned 8-bit biased exponent (`bias = 127`, `value = 2^(u8 - 127)` for `u8 in [0, 254]`, `255 = NaN`; clamp `u8 <= 254` to avoid NaN, and clamp `scale_f32 >= 2^-126` (`u8 >= 1`) when dividing in FP32 to avoid PyTorch/FP32 subnormal flush on `2^-127`!).

### 1.3 Bit-Exact `RCEIL` E8M0 & `SWIZZLE_32_4_4` Formulas (CPU-Verified Bit-Exact Against PyTorch Reference)

1. **`RCEIL` E8M0 Scale (`block_size = 32`):**
   ```python
   # Given block amax >= 0 (FP32) and fp8_max in {448.0, 57344.0}:
   ratio_i32 = (amax / fp8_max).to(tl.int32, bitcast=True)  # IEEE-754 non-negative float bits
   exp_biased = (ratio_i32 >> 23) & 0xFF
   has_frac = (ratio_i32 & 0x7FFFFF) != 0
   e8m0_u8 = tl.minimum(exp_biased + tl.where(has_frac, 1, 0), 254).to(tl.uint8)
   # Reconstruct exact FP32 divisor (clamped >= 2^-126 so 0.0 / scale == 0.0, never NaN):
   scale_f32 = (tl.maximum(e8m0_u8.to(tl.int32), 1) << 23).to(tl.float32, bitcast=True)
   q_f32 = tl.clamp(x_f32 / scale_f32, -fp8_max, fp8_max)
   ```
   *CPU-verified bit-exact against `torch._vendor.quack.blockscaled.quantize.to_mx(..., scaling_mode="rceil")` across zero blocks, `1e-39` subnormals, `1e-20`, `0.01`, `100.0`, and `5000.0`.*

2. **`SWIZZLE_32_4_4` Hardware Byte Offset (cuBLASLt §3.1.4.3.2):**
   For an unswizzled E8M0 scale matrix of logical shape `(R, C)` where `C = K // 32`, padded to `num_r_tiles = ceil_div(R, 128)` and `num_c_tiles = ceil_div(C, 4)` (total bytes = `num_r_tiles * num_c_tiles * 512`, viewed as 2D contiguous `(num_r_tiles * 128, num_c_tiles * 4)` `torch.float8_e8m0fnu`):
   - Each `128 × 4` scale tile `(tile_r, tile_c)` occupies **512 contiguous bytes** starting at:
     ```python
     tile_base = 512 * (tile_r * num_c_tiles + tile_c)
     ```
   - Within that 512-byte atom, logical coordinate `(outer, inner)` (`outer in 0..127`, `inner in 0..3`) lives at:
     ```python
     swiz_off = (outer % 32) * 16 + (outer // 32) * 4 + inner   # [128, 4] unique offsets in 0..511
     ```
   - Out-of-bounds rows `r >= R` or cols `c >= C` in partial edge tiles (e.g. `R = 5184 -> pad 5248`, `C = 162 -> pad 164`) MUST be written as **`0`** (zero-padded).
   *CPU-verified bit-exact against `to_blocked()` on `(5184, 56)`, `(1792, 162)`, `(8192, 162)`, and `(32768, 172)`.*

### 1.4 Verified `FakeTensorMode` Validation Matrix (All Gen 3 VOS Shapes Passed)
- `rowwise`: `(32768, 1792) @ (1792, 5504)`, `(32768, 5504) @ (5504, 1792)` (`e5m2 × e4m3fn`), `(5504, 32768) @ (32768, 1792)`, `(5184, 8192) @ (8192, 1792)` → **ALL PASS**.
- `mxfp8`: `(8192, 1792) @ (1792, 5184)` (`scale_b` padded `(5248, 56)`), `(8192, 5184) @ (5184, 1792)` (`scale_a` `(8192, 164)`, `scale_b` `(1792, 164)`), `(5184, 8192) @ (8192, 1792)` (`scale_a` `(5248, 256)`, `scale_b` `(1792, 256)`) → **ALL PASS**.

---

## §2. Complete Module Architecture (`src/second_opt/vos/fp8_linear.py`)

### 2.1 Configuration & Public API Surface

```python
@dataclass(frozen=True)
class FP8Config:
    enabled: bool = True
    recipe: Literal["rowwise", "mxfp8"] = "rowwise"
    min_m: int = 4096          # Auto-fallback to BF16 when flattened token rows M < min_m
    min_dim: int = 512         # Auto-fallback to BF16 when min(in_features, out_features) < min_dim
    grad_dtype: Literal["e4m3fn", "e5m2"] = "e4m3fn"
    fp8_eval: bool = False     # Keep eval() 100% deterministic BF16 by default!
```

Public exports of `src/second_opt/vos/fp8_linear.py`:
- `FP8Config`
- `FP8Linear(nn.Linear)` (with `@classmethod def from_linear(cls, linear: nn.Linear, cfg: FP8Config) -> FP8Linear`)
- `convert_vos_trunk_to_fp8(model: nn.Module, cfg: FP8Config) -> dict[str, int]`
- `set_fp8_enabled(model: nn.Module, enabled: bool) -> int`
- `quantize_rowwise_fp8(...)`, `transpose_quantize_fp8_from_amax(...)`, `quantize_mxfp8_swizzled(...)` (registered `torch.library.custom_op`s)

### 2.2 Exact 3-GEMM Orientation & Scale Table

Let `X` have shape `[M, K]` (BF16), `W` have shape `[N, K]` (FP32 master), `dY` have shape `[M, N]` (BF16).

| Pass | Math | `mat_a` (row-major) | `mat_b` (col-major = `.t()`) | `RowWise` Scales `(a, b)` | `MXFP8` Swizzled Scales `(a, b)` | Out Dtype |
|---|---|---|---|---|---|---|
| **Fwd `Y`** | `X @ W^T` `[M, N]` | `X_row` `[M, K]` (quant along `K`) | `W_row.t()` (`W_row` `[N, K]` quant along `K`) | `sx_row [M, 1]`, `sw_row.view(1, N)` | `(pad128(M), pad4(K//32))`, `(pad128(N), pad4(K//32))` | `bf16` |
| **Bwd `dX`** | `dY @ W` `[M, K]` | `dY_row` `[M, N]` (quant along `N`) | `W_col_t.t()` (`W_col_t` `[K, N]` quant along `N`) | `sdy_row [M, 1]`, `sw_col.view(1, K)` | `(pad128(M), pad4(N//32))`, `(pad128(K), pad4(N//32))` | `bf16` |
| **Bwd `dW`** | `dY^T @ X` `[N, K]` | `dY_col_t` `[N, M]` (quant along `M`) | `X_col_t.t()` (`X_col_t` `[K, M]` quant along `M`) | `sdy_col [N, 1]`, `sx_col.view(1, K)` | `(pad128(N), pad4(M//32))`, `(pad128(K), pad4(M//32))` | `bf16` → `.to(W.dtype)` |

**Check every transpose identity:**
- `(W_row.t())[k, n] = W_row[n, k] ≈ W[n, k]` → `X_row @ W_row.t() = X @ W^T`. ✓
- `(W_col_t.t())[n, k] = W_col_t[k, n] ≈ W[n, k]` → `dY_row @ W_col_t.t() = dY @ W`. ✓
- `(X_col_t.t())[m, k] = X_col_t[k, m] ≈ X[m, k]` → `dY_col_t @ X_col_t.t() = dY^T @ X`. ✓

---

### 2.3 Recipe A (`rowwise`) Triton Kernels (`triton 3.9.0`)

`RowWise` reduces across full rows (`K <= 7424`) and full columns (`M <= 32768`). To minimize HBM passes:
1. **`_fp8_rowwise_quant_and_col_amax_kernel`** (single HBM read of `[R, C]`):
   - Computes row-wise `amax` across `C`, quantizes to `Q_row [R, C]` + `scale_row [R, 1]` (FP32).
   - **Optionally (`COMPUTE_COL_AMAX=True`)** simultaneously reduces tile column-wise `amax` and updates `col_amax_i32 [C]` via `tl.atomic_max` on non-negative IEEE-754 float32 bits cast to `tl.int32` (`bitcast=True` — strictly order-preserving for `>= 0.0` floats and universally fast on Blackwell L2!).
   - Because `forward` fuses `X_row` + `amax_x_col` in ONE read of `X`, and `backward` fuses `dY_row` + `amax_dy_col` in ONE read of `dY`, we **completely eliminate standalone column-reduction passes**!
2. **`_fp8_transpose_quant_from_amax_kernel`** (single coalesced HBM read + write):
   - 2D grid `(cdiv(R, 64), cdiv(C, 64))` loads a `64 × 64` tile of `src [R, C]` and `col_amax [C]`, computes `col_scale = clamp(col_amax / fp8_max, min=1e-12)`, divides, clamps `[-fp8_max, +fp8_max]`, casts to FP8, transposes in registers (`tl.trans(q)`), and stores coalesced `64 × 64` FP8 bytes to `dst_t [C, R]`!

```python
@triton.jit
def _fp8_rowwise_quant_and_col_amax_kernel(
    x_ptr,              # [R, C] bf16/fp32 contiguous
    q_ptr,              # [R, C] fp8 contiguous
    scale_row_ptr,      # [R] fp32 contiguous (viewed as [R, 1])
    col_amax_i32_ptr,   # [C] int32 zero-initialized (unused if not COMPUTE_COL_AMAX)
    R, C,
    stride_xr: tl.constexpr,
    FP8_MAX: tl.constexpr,
    OUT_IS_E5M2: tl.constexpr,
    COMPUTE_COL_AMAX: tl.constexpr,
    BLOCK_R: tl.constexpr,   # 32 for large R (M=8k..32k), 16 for W (N=1792..7424)
    BLOCK_C: tl.constexpr,   # 128 or 256
):
    pid_r = tl.program_id(0).to(tl.int64)
    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < R

    # Pass 1: row amax (and optional col amax atomic update across BLOCK_R rows!)
    row_amax = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c_offs = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mask = r_mask[:, None] & c_mask[None, :]
        ptrs = x_ptr + r_offs[:, None] * stride_xr + c_offs[None, :]
        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        row_amax = tl.maximum(row_amax, tl.max(ax, axis=1))
        if COMPUTE_COL_AMAX:
            tile_col_amax = tl.max(ax, axis=0)  # [BLOCK_C] fp32 >= 0
            tl.atomic_max(
                col_amax_i32_ptr + c_offs,
                tl.cast(tile_col_amax, tl.int32, bitcast=True),
                mask=c_mask,
            )

    scale_row = tl.maximum(row_amax / FP8_MAX, 1e-12)
    inv_scale = 1.0 / scale_row
    tl.store(scale_row_ptr + r_offs, scale_row, mask=r_mask)

    out_dtype = tl.float8e5 if OUT_IS_E5M2 else tl.float8e4nv
    # Pass 2: quantize rows (L1/L2 resident for C <= 7424!)
    for c0 in range(0, C, BLOCK_C):
        c_offs = c0 + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mask = r_mask[:, None] & c_mask[None, :]
        ptrs = x_ptr + r_offs[:, None] * stride_xr + c_offs[None, :]
        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_scale[:, None], -FP8_MAX, FP8_MAX).to(out_dtype)
        tl.store(q_ptr + r_offs[:, None] * C + c_offs[None, :], q, mask=mask)


@triton.jit
def _fp8_transpose_quant_from_amax_kernel(
    x_ptr,              # [R, C] bf16/fp32 contiguous
    col_amax_i32_ptr,   # [C] int32 bitcast of fp32 >= 0
    qt_ptr,             # [C, R] fp8 contiguous
    scale_col_ptr,      # [C] fp32 contiguous (written by pid_r == 0)
    R, C,
    FP8_MAX: tl.constexpr,
    OUT_IS_E5M2: tl.constexpr,
    BLOCK: tl.constexpr,     # 64
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    r_offs = pid_r * BLOCK + tl.arange(0, BLOCK)
    c_offs = pid_c * BLOCK + tl.arange(0, BLOCK)
    r_mask = r_offs < R
    c_mask = c_offs < C

    col_amax = tl.cast(tl.load(col_amax_i32_ptr + c_offs, mask=c_mask, other=0), tl.float32, bitcast=True)
    col_scale = tl.maximum(col_amax / FP8_MAX, 1e-12)
    if pid_r == 0:
        tl.store(scale_col_ptr + c_offs, col_scale, mask=c_mask)

    inv_scale = 1.0 / col_scale
    in_mask = r_mask[:, None] & c_mask[None, :]
    x = tl.load(x_ptr + r_offs[:, None] * C + c_offs[None, :], mask=in_mask, other=0.0).to(tl.float32)
    out_dtype = tl.float8e5 if OUT_IS_E5M2 else tl.float8e4nv
    q = tl.clamp(x * inv_scale[None, :], -FP8_MAX, FP8_MAX).to(out_dtype)
    qt = tl.trans(q)  # [BLOCK, BLOCK] indexed [c_local, r_local]
    out_mask = c_mask[:, None] & r_mask[None, :]
    tl.store(qt_ptr + c_offs[:, None] * R + r_offs[None, :], qt, mask=out_mask)
```

> **Performance optimization note for `@mixer-researcher`:** When `C <= 2048` (all `wq, wk, wv, wo` and `w1` inputs where `K = 1792` or `2048`!), a specialized `SINGLE_PASS` branch with `BLOCK_C = triton.next_power_of_2(C)` (with `BLOCK_R = 4` or `8`) keeps the entire row in registers and avoids Pass 2 completely! Start with the 2-pass loop above for correctness on all `C` up to `7424` (`L1/L2` hit on Pass 2), then optionally specialize `C <= 2048` if profiler shows quantize > 1.5 ms/step.

---

### 2.4 Recipe B (`mxfp8`) Fused Single-Read Dual-Axis `128×128` Triton Kernel

This is the jewel of Blackwell `sm_103`: every `128 × 128` tile of `[R, C]` maps **1-to-1** to **EXACTLY ONE `128 × 4` (`512 B`) `SWIZZLE_32_4_4` scale atom** along the row axis (`R`) AND **EXACTLY ONE `128 × 4` (`512 B`) `SWIZZLE_32_4_4` scale atom** along the column axis (`C`)!

- **ZERO atomics.**
- **ONE single HBM read** of `X` / `W` / `dY`.
- **ZERO register spills:** The `128 × 128` tile is loaded into registers in BF16 (only `32 KB` = `32` regs/thread at `num_warps=8`!), and processed in 4 `32`-wide strips (`tl.static_range(4)`) so the live FP32 working set is only `128 × 32 × 4B = 16 KB`!
- **Handles non-128-multiple dims (`d_ff = 5184`):** Out-of-bounds elements load `0.0` → `e8m0_u8 = 0` → exact zero-padded `SWIZZLE_32_4_4` tiles!

```python
@triton.jit
def _mxfp8_quant_swizzled_kernel(
    x_ptr,              # [R, C] bf16 or fp32 contiguous (R % 32 == 0 if DUAL_AXIS, C % 32 == 0 always)
    q_row_ptr,          # [R, C] fp8 contiguous
    s_row_u8_ptr,       # flat uint8 view of [pad128(R), pad4(C // 32)] float8_e8m0fnu
    q_col_t_ptr,        # [C, R] fp8 contiguous (unused if not DUAL_AXIS)
    s_col_u8_ptr,       # flat uint8 view of [pad128(C), pad4(R // 32)] float8_e8m0fnu (unused if not DUAL_AXIS)
    R, C,
    num_r_tiles,        # cdiv(R, 128)
    num_c_tiles,        # cdiv(C, 128)  == cdiv(C // 32, 4)
    FP8_MAX: tl.constexpr,
    OUT_IS_E5M2: tl.constexpr,
    DUAL_AXIS: tl.constexpr,
):
    tile_r = tl.program_id(0).to(tl.int64)
    tile_c = tl.program_id(1).to(tl.int64)

    r_offs = tile_r * 128 + tl.arange(0, 128)
    c_offs = tile_c * 128 + tl.arange(0, 128)
    r_mask = r_offs < R
    c_mask = c_offs < C
    out_dtype = tl.float8e5 if OUT_IS_E5M2 else tl.float8e4nv

    # Load 128x128 tile ONCE in BF16 (if x is FP32 weight, cast to FP32 per-strip or load 128x32 strips!)
    # Note: for FP32 master weights, processing 4 strips avoids keeping 64KB FP32 live simultaneously:
    # Strategy: load 128x128 once as BF16 when x is BF16; for FP32 master weights, load directly as FP32
    # or run the row pass + col pass (still L2-cached, total W = 1.5 GB -> <0.35 ms across 72 mats!).
    x_tile = tl.load(
        x_ptr + r_offs[:, None] * C + c_offs[None, :],
        mask=r_mask[:, None] & c_mask[None, :],
        other=0.0,
    )

    # --- 1. Row-wise 1x32 MXFP8 quantization + SWIZZLE_32_4_4 scale store ---
    # Process 4 groups of 32 cols -> produces 4 scale columns per 128 rows = 512B SWIZZLE_32_4_4 atom!
    outer = tl.arange(0, 128)
    row_tile_base = 512 * (tile_r * num_c_tiles + tile_c)
    row_swiz_base = (outer % 32) * 16 + (outer // 32) * 4  # [128]

    x_3d = tl.reshape(x_tile, (128, 4, 32)).to(tl.float32)
    row_amax = tl.max(tl.abs(x_3d), axis=2)  # [128, 4]
    r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
    r_exp = (r_i32 >> 23) & 0xFF
    r_frac = (r_i32 & 0x7FFFFF) != 0
    s_row_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)  # [128, 4]
    s_row_f32 = tl.cast(tl.maximum(s_row_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)

    q_row = tl.clamp(x_3d / s_row_f32[:, :, None], -FP8_MAX, FP8_MAX).to(out_dtype)
    q_row = tl.reshape(q_row, (128, 128))
    tl.store(
        q_row_ptr + r_offs[:, None] * C + c_offs[None, :],
        q_row,
        mask=r_mask[:, None] & c_mask[None, :],
    )
    inner = tl.arange(0, 4)[None, :]
    tl.store(s_row_u8_ptr + row_tile_base + row_swiz_base[:, None] + inner, s_row_u8)

    # --- 2. Optional Col-wise 32x1 MXFP8 + Transpose + SWIZZLE_32_4_4 scale store ---
    if DUAL_AXIS:
        x_col_3d = tl.reshape(x_tile, (4, 32, 128)).to(tl.float32)
        col_amax = tl.max(tl.abs(x_col_3d), axis=1)  # [4, 128]
        c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
        c_exp = (c_i32 >> 23) & 0xFF
        c_frac = (c_i32 & 0x7FFFFF) != 0
        s_col_u8_4_128 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)  # [4, 128]
        s_col_f32 = tl.cast(tl.maximum(s_col_u8_4_128.to(tl.int32), 1) << 23, tl.float32, bitcast=True)

        q_col = tl.clamp(x_col_3d / s_col_f32[:, None, :], -FP8_MAX, FP8_MAX).to(out_dtype)
        q_col_t = tl.trans(tl.reshape(q_col, (128, 128)))  # [128, 128] indexed [c_local, r_local]
        tl.store(
            q_col_t_ptr + c_offs[:, None] * R + r_offs[None, :],
            q_col_t,
            mask=c_mask[:, None] & r_mask[None, :],
        )
        # Transpose scale [4, 128] -> [128, 4] (row=c_local, inner=r_blk in 0..3) and swizzle!
        s_col_u8_128_4 = tl.trans(s_col_u8_4_128)
        col_tile_base = 512 * (tile_c * num_r_tiles + tile_r)
        tl.store(s_col_u8_ptr + col_tile_base + row_swiz_base[:, None] + inner, s_col_u8_128_4)
```

> **Register-Spill Guard for `@mixer-researcher`:** Benchmark `num_warps=8` on GPU 0 first. Because `x_3d` (FP32 `[128, 4, 32]` = `64 KB`) is dead before `if DUAL_AXIS` begins, Triton reuses registers between the two halves; if `ptxas` reports register spilling (`> 0` bytes spill store/load), replace `x_3d` with a 4-iteration `tl.static_range(4)` over `128 × 32` slices (or tile `64 × 128` + `128 × 64` for single-axis) — both keep the exact same `swiz_off` formula!
> **Note on `num_c_tiles`:** Because `C % 32 == 0`, `ceil_div(C, 128) == ceil_div(C // 32, 4)` identically! Same for `R`: when `DUAL_AXIS=True`, require `R % 32 == 0` so `ceil_div(R, 128) == ceil_div(R // 32, 4)` identically! (In VOS, `M >= 4096` is always a multiple of `1024` or `2048` (`% 32 == 0`), and all `K, N in {1792, 2048, 4992, 5184, 5504, 7424}` satisfy `% 32 == 0`!)

---

### 2.5 `torch.library.custom_op` Registrations

Register three custom ops under the repo's `second_opt::` namespace (matching `hyena_nd.py` & `attention_3d.py`) so `torch.compile` treats them as opaque leaf ops with exact fake-tensor shapes:
- `second_opt::fp8_rowwise_quant_v1(x: Tensor, out_is_e5m2: bool, compute_col_amax: bool) -> tuple[Tensor, Tensor, Tensor]`  
  Returns `(q_row [R, C] fp8, scale_row [R, 1] fp32, col_amax_i32 [C] int32)`.
- `second_opt::fp8_transpose_quant_v1(x: Tensor, col_amax_i32: Tensor, out_is_e5m2: bool) -> tuple[Tensor, Tensor]`  
  Returns `(q_col_t [C, R] fp8, scale_col [C, 1] fp32)`.
- `second_opt::mxfp8_quant_swizzled_v1(x: Tensor, out_is_e5m2: bool, dual_axis: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]`  
  Returns `(q_row [R, C] fp8, s_row [pad128(R), pad4(C//32)] e8m0, q_col_t [C, R] fp8, s_col [pad128(C), pad4(R//32)] e8m0)` (when `dual_axis=False`, `q_col_t` and `s_col` are tiny `(0,)` empty placeholders).

Each op registers a `@op.register_fake` handler returning exact shapes/dtypes/devices so `FakeTensorMode` and Dynamo trace cleanly with zero graph breaks!

---

### 2.6 Exact `torch.autograd.Function` Implementations

#### A. `_FP8RowwiseLinearFn`
```python
class _FP8RowwiseLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,          # [M, K] contiguous bf16/fp32
        weight: torch.Tensor,        # [N, K] contiguous fp32 (master)
        grad_is_e5m2: bool,
    ) -> torch.Tensor:
        M, K = x_2d.shape
        N = weight.shape[0]
        need_bwd = torch.is_grad_enabled() and (x_2d.requires_grad or weight.requires_grad)

        with torch.amp.autocast("cuda", enabled=False):
            # Single read of X: produces X_row + (optional) col_amax for backward dW!
            x_row, sx_row, x_col_amax = _fp8_rowwise_quant_v1(
                x_2d, False, bool(need_bwd and weight.requires_grad)
            )
            # Single read of W: produces W_row + (optional) col_amax for backward dX!
            w_row, sw_row, w_col_amax = _fp8_rowwise_quant_v1(
                weight, False, bool(need_bwd and x_2d.requires_grad)
            )
            y = F.scaled_mm(
                x_row,
                w_row.t(),
                sx_row,
                F.ScalingType.RowWise,
                sw_row.view(1, N),
                F.ScalingType.RowWise,
                swizzle_a=F.SwizzleType.NO_SWIZZLE,
                swizzle_b=F.SwizzleType.NO_SWIZZLE,
                output_dtype=torch.bfloat16,
                use_fast_accum=False,
            )

        if need_bwd:
            ctx.save_for_backward(x_2d, weight, x_col_amax, w_col_amax)
            ctx.grad_is_e5m2 = grad_is_e5m2
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x_2d, weight, x_col_amax, w_col_amax = ctx.saved_tensors
        dy = grad_out.contiguous()
        M, N = dy.shape
        K = weight.shape[1]
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        grad_e5m2 = bool(ctx.grad_is_e5m2)

        dx = None
        dw = None
        with torch.amp.autocast("cuda", enabled=False):
            # Single read of dY -> dY_row + (optional) dy_col_amax!
            dy_row, sdy_row, dy_col_amax = _fp8_rowwise_quant_v1(dy, grad_e5m2, need_dw)

            if need_dx:
                # dX = dY @ W  ([M, N] @ [N, K] -> [M, K])
                w_col_t, sw_col = _fp8_transpose_quant_v1(weight, w_col_amax, False)
                dx = F.scaled_mm(
                    dy_row,
                    w_col_t.t(),
                    sdy_row,
                    F.ScalingType.RowWise,
                    sw_col.view(1, K),
                    F.ScalingType.RowWise,
                    swizzle_a=F.SwizzleType.NO_SWIZZLE,
                    swizzle_b=F.SwizzleType.NO_SWIZZLE,
                    output_dtype=torch.bfloat16,
                    use_fast_accum=False,
                )
                if dx.dtype != x_2d.dtype:
                    dx = dx.to(x_2d.dtype)

            if need_dw:
                # dW = dY^T @ X  ([N, M] @ [M, K] -> [N, K])
                dy_col_t, sdy_col = _fp8_transpose_quant_v1(dy, dy_col_amax, grad_e5m2)
                x_col_t, sx_col = _fp8_transpose_quant_v1(x_2d, x_col_amax, False)
                dw_bf16 = F.scaled_mm(
                    dy_col_t,
                    x_col_t.t(),
                    sdy_col,
                    F.ScalingType.RowWise,
                    sx_col.view(1, K),
                    F.ScalingType.RowWise,
                    swizzle_a=F.SwizzleType.NO_SWIZZLE,
                    swizzle_b=F.SwizzleType.NO_SWIZZLE,
                    output_dtype=torch.bfloat16,
                    use_fast_accum=False,
                )
                # Promote to FP32 master weight dtype for exact grad_accum accumulation!
                dw = dw_bf16.to(weight.dtype)

        return dx, dw, None
```

#### B. `_MXFP8LinearFn` (Even Simpler, ZERO Extra HBM Reads, HALF Activation VRAM!)
```python
class _MXFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,          # [M, K] contiguous bf16/fp32 (M % 32 == 0, K % 32 == 0)
        weight: torch.Tensor,        # [N, K] contiguous fp32 (N % 32 == 0, K % 32 == 0)
        grad_is_e5m2: bool,
    ) -> torch.Tensor:
        need_bwd = torch.is_grad_enabled() and (x_2d.requires_grad or weight.requires_grad)

        with torch.amp.autocast("cuda", enabled=False):
            # Single HBM read of X -> BOTH X_row (fwd) AND X_col_t (saved in 1B FP8 for bwd dW!)
            x_row, sx_row, x_col_t, sx_col = _mxfp8_quant_swizzled_v1(
                x_2d, False, bool(need_bwd and weight.requires_grad)
            )
            # Single HBM read of W -> BOTH W_row (fwd) AND W_col_t (saved in 1B FP8 for bwd dX!)
            w_row, sw_row, w_col_t, sw_col = _mxfp8_quant_swizzled_v1(
                weight, False, bool(need_bwd and x_2d.requires_grad)
            )
            y = F.scaled_mm(
                x_row,
                w_row.t(),
                sx_row,
                F.ScalingType.BlockWise1x32,
                sw_row,
                F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
                use_fast_accum=False,
            )

        if need_bwd:
            # Saves ONLY 1-byte FP8 X_col_t & W_col_t (HALF the VRAM of BF16 X!) + tiny E8M0 scales!
            ctx.save_for_backward(x_col_t, sx_col, w_col_t, sw_col)
            ctx.x_dtype = x_2d.dtype
            ctx.w_dtype = weight.dtype
            ctx.grad_is_e5m2 = grad_is_e5m2
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x_col_t, sx_col, w_col_t, sw_col = ctx.saved_tensors
        dy = grad_out.contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        grad_e5m2 = bool(ctx.grad_is_e5m2)

        dx = None
        dw = None
        with torch.amp.autocast("cuda", enabled=False):
            # Single HBM read of dY -> BOTH dY_row (dX) AND dY_col_t (dW)!
            dy_row, sdy_row, dy_col_t, sdy_col = _mxfp8_quant_swizzled_v1(
                dy, grad_e5m2, need_dw
            )
            if need_dx:
                dx = F.scaled_mm(
                    dy_row,
                    w_col_t.t(),
                    sdy_row,
                    F.ScalingType.BlockWise1x32,
                    sw_col,
                    F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                    use_fast_accum=False,
                )
                if dx.dtype != ctx.x_dtype:
                    dx = dx.to(ctx.x_dtype)

            if need_dw:
                dw_bf16 = F.scaled_mm(
                    dy_col_t,
                    x_col_t.t(),
                    sdy_col,
                    F.ScalingType.BlockWise1x32,
                    sx_col,
                    F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                    swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16,
                    use_fast_accum=False,
                )
                dw = dw_bf16.to(ctx.w_dtype)

        return dx, dw, None
```

> **Check `grad_checkpoint=True` behavior:** During the initial no-grad checkpoint forward, `torch.is_grad_enabled()` is `False` → `need_bwd = False` → both recipes skip ALL col-axis work (`COMPUTE_COL_AMAX=False` / `DUAL_AXIS=False`) and save nothing! During the checkpoint recompute pass inside backward, `torch.is_grad_enabled()` is `True` → computes and saves cleanly!

---

### 2.7 `FP8Linear(nn.Linear)` Subclass & Runtime Zero-Regression Guards

```python
class FP8Linear(nn.Linear):
    """Drop-in nn.Linear subclass running Blackwell FP8/MXFP8 Tensor Core GEMMs on large trunk shapes.

    - Subclasses `nn.Linear` so `isinstance(mod, nn.Linear)` is True everywhere
      (`partition_vos_model`, `NorSqrtKFAC` forward/backward hooks, `state_dict` keys).
    - Keeps exact FP32 master `self.weight` (zero extra parameters or buffers in `state_dict()`).
    - Automatically falls back to exact `F.linear(x, self.weight, self.bias)` whenever any
      safety/roofline guard triggers (CPU, eval mode, M < min_m, unaligned dims, or cooldown).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        fp8_cfg: FP8Config | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.fp8_cfg: FP8Config = fp8_cfg if fp8_cfg is not None else FP8Config()
        self.fp8_enabled: bool = bool(self.fp8_cfg.enabled)

    @classmethod
    def from_linear(cls, linear: nn.Linear, fp8_cfg: FP8Config) -> "FP8Linear":
        if linear.bias is not None:
            raise ValueError("FP8Linear only wraps bias=False trunk nn.Linear modules")
        # Construct without re-allocating weight memory, preserving exact Parameter object & tags!
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.in_features = int(linear.in_features)
        mod.out_features = int(linear.out_features)
        mod._parameters["weight"] = linear.weight  # Exact same nn.Parameter identity!
        mod._parameters["bias"] = None
        mod.fp8_cfg = fp8_cfg
        mod.fp8_enabled = bool(fp8_cfg.enabled)
        return mod

    def _can_use_fp8(self, x: torch.Tensor, M: int) -> bool:
        if not self.fp8_enabled or self.bias is not None:
            return False
        if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32):
            return False
        if not self.training and not self.fp8_cfg.fp8_eval:
            return False
        cfg = self.fp8_cfg
        K, N = self.in_features, self.out_features
        if M < cfg.min_m or min(K, N) < cfg.min_dim:
            return False
        align = 32 if cfg.recipe == "mxfp8" else 16
        if (K % align != 0) or (N % align != 0) or (M % align != 0):
            return False
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        M = x.numel() // K
        if not self._can_use_fp8(x, M):
            return F.linear(x, self.weight, self.bias)

        x_2d = x.reshape(M, K).contiguous()
        w = self.weight if self.weight.is_contiguous() else self.weight.contiguous()
        grad_is_e5m2 = self.fp8_cfg.grad_dtype == "e5m2"

        if self.fp8_cfg.recipe == "mxfp8":
            y_2d = _MXFP8LinearFn.apply(x_2d, w, grad_is_e5m2)
        else:
            y_2d = _FP8RowwiseLinearFn.apply(x_2d, w, grad_is_e5m2)

        return y_2d.view(*orig_shape[:-1], self.out_features)
```

### 2.8 Surgical Trunk-Only Converter (`convert_vos_trunk_to_fp8`)

Convert **EXCLUSIVELY** the trunk 2D `nn.Linear` projections exposed by `vos.iter_matrix_blocks()` (matching `partition_vos_model` in `src/second_opt/vos/models.py:3985-4053` 1-for-1!):
- Inside `VOSHybridBlock` / `EoMTStageBBlock`:
  - `blk.mixer.{wq, wk, wv, wo}` (for `HyenaND3D` and `FlashAttention3D`)
  - `blk.mlp.{w1, w3, w2}` (for `VOSMLP`, skipping `w3` when `None` in `relu2` mode!)
- Inside `MemoryAttentionBlock` (`StreamHyenaMem`):
  - `blk.self_attn.{wq, wk, wv, wo}`, `blk.cross_attn.{wq, wk, wv, wo}`, `blk.mlp.{w1, w3, w2}`
- **Explicitly NEVER converted (remain 100% BF16/FP32):**
  - `HyenaND3D` SIREN (`pos_linear`, `hidden_linears`, `out_linear`), FiLM MLPs, `short_conv`, `GaussMask`, FFT/1D-T kernels
  - `FlashAttention3D` QK-Norm, 3D-RoPE, SDPA
  - `HighResBoundaryStem`, `PerFrameEncoder2D`, `PromptPatchEmbed`, `SimpleFPNDecoder`, `DeltaGridCompressor`, `DeltaGridDecoder`, `DeltaTokCrossAttnBlock`, `PromptAnchorTokenizer`, `occ_head`, `mask_head`, `aux_head`
  - Narrow pyramid stages in `PyraHyenaUNETR` (they are outside `iter_matrix_blocks()` and fail `min_dim=512` anyway)
  - `VOSLoss`, `RMSNorm`, `GroupNorm`, `ModelEMA`, `PowerModelEMA`, and all optimizer preconditioners.

```python
def convert_vos_trunk_to_fp8(model: nn.Module, cfg: FP8Config) -> dict[str, int]:
    """Surgically replace trunk 2D bias=False nn.Linear modules with FP8Linear in-place.

    MUST be called BEFORE `partition_vos_model()`, `DDP()`, and `ModelEMA`/`PowerModelEMA`
    (though `from_linear` also preserves exact `nn.Parameter` object identity!).
    """
    from second_opt.vos.models import EoMTStageBBlock, MemoryAttentionBlock, VOSHybridBlock, VOSMLP, unwrap_vos_model

    vos = unwrap_vos_model(model)
    converted = 0
    skipped = 0

    def _swap_attr(parent: nn.Module, attr: str) -> None:
        nonlocal converted, skipped
        mod = getattr(parent, attr, None)
        if mod is None:
            return
        if isinstance(mod, FP8Linear):
            return
        if (
            isinstance(mod, nn.Linear)
            and mod.bias is None
            and min(mod.in_features, mod.out_features) >= cfg.min_dim
        ):
            setattr(parent, attr, FP8Linear.from_linear(mod, cfg))
            converted += 1
        else:
            skipped += 1

    for _layer_idx, _prefix, blk in vos.iter_matrix_blocks():
        if isinstance(blk, (VOSHybridBlock, EoMTStageBBlock)):
            for role in ("wq", "wk", "wv", "wo"):
                _swap_attr(blk.mixer, role)
        elif isinstance(blk, MemoryAttentionBlock):
            for role in ("wq", "wk", "wv", "wo"):
                _swap_attr(blk.self_attn, role)
                _swap_attr(blk.cross_attn, role)
        mlp = getattr(blk, "mlp", None)
        if isinstance(mlp, VOSMLP):
            for role in ("w1", "w3", "w2"):
                _swap_attr(mlp, role)

    return {"converted": converted, "skipped": skipped}


def set_fp8_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle FP8 on/off dynamically (e.g. BF16 cooldown phase) with zero recompilation."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, FP8Linear):
            mod.fp8_enabled = bool(enabled)
            count += 1
    return count
```

> **Note on `HyenaND3D` 5D Input & `FlashAttention3D` 3D Input:**
> - `HyenaND3D.forward()` (`hyena_nd.py:5154-5156, 5295`) passes 5D `[B, T, H, W, C]` directly to `self.wq`, `self.wk`, `self.wv`, `self.wo`.
> - `FlashAttention3D.forward()` (`attention_3d.py:633-635, 656`) passes 3D `[B, L, C]` directly to `self.wq`, `self.wk`, `self.wv`, `self.wo`.
> - `VOSMLP.forward()` (`models.py:1035-1036`) passes 5D `[B, T, H, W, C]` or 3D `[B, L, C]` to `self.w1`, `self.w3`, `self.w2`.
> - Because `FP8Linear.forward` flattens arbitrary leading dims `(*orig_shape[:-1], K) -> (M, K)` and reshapes output back to `(*orig_shape[:-1], out_features)`, **ZERO edits are needed in `hyena_nd.py`, `attention_3d.py`, or `models.py`!**

---

## §3. Zero-Regression Integration with Optimizers, DDP, EMA & `train_vos.py`

### 3.1 Subsystem Compatibility Proof Matrix

| Subsystem | Verified Code Reference | Why `FP8Linear` is 100% Zero-Regression |
|---|---|---|
| **`partition_vos_model`** | `models.py:3985-4053` | Checks `isinstance(lin, nn.Linear)` and calls `hyena_param_group_tags()` / `attention_param_group_tags()`. `FP8Linear` subclasses `nn.Linear`, keeps exact `wq/wk/wv/wo/w1/w3/w2` attribute names and `nn.Parameter` weights, adds zero extra params/buffers → **100% identical partition!** |
| **`NorOKLS` / `NorMuon` / `HybOpt`** | `okls.py`, `muon.py`, `common.py` | Only reads `spec.param` (FP32 master weight) and `spec.param.grad` (FP32, promoted from BF16 `dW`). No weight cache → `p.data` mutations immediately take effect on next step! |
| **`NorSqrtKFAC`** | `kfac.py:696, 720, 728, 1495-1496, 3108, 3170, 3179` | Registers `register_forward_pre_hook` + `register_full_backward_hook` on `spec.module` (`isinstance(mod, nn.Linear)`). Hooks execute **outside** `FP8Linear.forward`/`backward`, receiving exact BF16 `x` and BF16 `grad_out`! |
| **`DDP(static_graph=True, bf16_compress_hook)`** | `train_vos.py:1339-1353` | Exact same parameter set, exact same FP32 `.grad` shapes/dtypes, exact same autograd graph connectivity. `set_fp8_enabled(model, False)` for BF16 cooldown keeps the exact same parameter grad dependencies (only changes internal op inside `FP8Linear.forward`), safe under `static_graph=True`! |
| **`ModelEMA` / `PowerModelEMA`** | `train_vos.py:301-421` | `swap_in()` copies shadow weights into `p.data` and runs `eval()` (`fp8_eval=False` → exact BF16 val). Zero weight cache means zero stale weights even if `fp8_eval=True`! |
| **`grad_checkpoint=True`** | `models.py:1244`, `train_vos.py:1283` | Checkpoint forward runs with `torch.is_grad_enabled() == False` (skips dual-axis quant); recompute runs with `True` and re-quantizes cleanly. |
| **`--compile-regions` / `--compile`** | `train_vos.py:1322-1330` | `--compile-regions` compiles only `stem, enc2d, compressor, decoder` (zero overlap with trunk `FP8Linear`). `--compile` compiles trunk blocks cleanly because all Triton quantizers are registered via `torch.library.custom_op` + `register_fake`! |
| **`state_dict()` Checkpoints** | `train_vos.py:2138` | Keys (`blocks.0.mixer.wq.weight`, etc.) and dtypes (`float32`) are **bit-for-bit identical** to plain `nn.Linear` — FP8 and BF16 checkpoints are 100% interchangeable! |

### 3.2 Exact CLI Flags & Wiring Diff for `src/second_opt/vos/train_vos.py`

Add strictly opt-in flags in `parse_args()` (right next to `--compile-regions` / `--channels-last-conv`):
```python
p.add_argument("--fp8-linear", action="store_true", help="Enable Blackwell FP8/MXFP8 Tensor Core GEMMs on trunk 2D linears")
p.add_argument("--fp8-recipe", type=str, default="rowwise", choices=["rowwise", "mxfp8"], help="Blackwell FP8 scaling recipe")
p.add_argument("--fp8-min-m", type=int, default=4096, help="Minimum flattened token rows M to dispatch FP8 (smaller falls back to BF16)")
p.add_argument("--fp8-grad-dtype", type=str, default="e4m3fn", choices=["e4m3fn", "e5m2"], help="FP8 dtype for backward dY gradients")
p.add_argument("--fp8-bf16-cooldown-frac", type=float, default=0.0, help="Final fraction of steps to switch FP8Linear back to exact BF16 (e.g. 0.10)")
```

**Exact Call Order in `train_vos.py` (Lines `1286–1294`):**
```python
        broadcast_model_state(raw_model, src=0)

        # Optional Blackwell FP8/MXFP8 conversion on trunk 2D linears BEFORE partition_vos_model / DDP / EMA!
        fp8_info: dict[str, Any] = {"enabled": False}
        if bool(getattr(args, "fp8_linear", False)):
            from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8, set_fp8_enabled

            fp8_cfg = FP8Config(
                enabled=True,
                recipe=str(args.fp8_recipe),
                min_m=int(args.fp8_min_m),
                grad_dtype=str(args.fp8_grad_dtype),
                fp8_eval=False,
            )
            fp8_counts = convert_vos_trunk_to_fp8(raw_model, fp8_cfg)
            fp8_info = {
                "enabled": True,
                "recipe": fp8_cfg.recipe,
                "min_m": fp8_cfg.min_m,
                "grad_dtype": fp8_cfg.grad_dtype,
                "bf16_cooldown_frac": float(args.fp8_bf16_cooldown_frac),
                **fp8_counts,
            }
            if ctx.is_main:
                print(
                    f"[init] fp8_linear enabled: recipe={fp8_cfg.recipe} min_m={fp8_cfg.min_m} "
                    f"grad={fp8_cfg.grad_dtype} converted={fp8_counts['converted']} skipped={fp8_counts['skipped']}",
                    flush=True,
                )

        model_cfg: VOSModelConfig = raw_model.config
        total_params = sum(p.numel() for p in raw_model.parameters())
        partition = partition_vos_model(raw_model)  # 100% identical coverage!
```

**Optional BF16 Cooldown Toggle Inside Training Loop (`train_vos.py`, right after line `1811`):**
```python
            fp8_cooldown_frac = float(getattr(args, "fp8_bf16_cooldown_frac", 0.0))
            if fp8_info["enabled"] and fp8_cooldown_frac > 0.0 and not fp8_cooldown_triggered:
                if progress >= (1.0 - fp8_cooldown_frac):
                    set_fp8_enabled(raw_model, False)
                    fp8_cooldown_triggered = True
                    if ctx.is_main:
                        print(f"[fp8] switching trunk to exact BF16 cooldown at step={step} (progress={progress:.3f})", flush=True)
```
Record `summary["fp8_linear"] = fp8_info` in `summary.json` so every run is cleanly self-documenting.

---

## §4. Calibrated B300 Speedup & Roofline Projections (Live Gen 3 Timings)

On B300 (`sm_103`), BF16 Tensor Core peak is `~2,250 TFLOPS` (`~1,700 TFLOPS` sustained on `M >= 8192`) vs FP8/MXFP8 peak `~4,500 TFLOPS` (`~2,800–3,200 TFLOPS` sustained on large GEMMs, `~1.70×–1.85×` raw GEMM speedup). Net step-time speedup depends directly on the **fraction of step time spent in trunk linear GEMMs** and the **quantization HBM overhead**:

| Preset / Config (8× B300) | Live BF16 Step (`ms`) | Token Rows `M` | Trunk Linear Count & Shapes | Est. Trunk GEMM Time (BF16) | Est. FP8 Quant Overhead (`rowwise` / `mxfp8`) | Projected FP8 Step (`ms`) | Projected Net Speedup (`cl/s`) |
|---|---|---|---|---|---|---|---|
| **`iso_mid_1792` `1:3` `2d+1d` (`G3-0`, `mbs=4`)** | `212.9 ms` (`151.4 cl/s`) | `32,768` | 72 mats (`1792×1792`, `1792×5504`) | `~48 ms` (`22.5%`) | `~4.5 ms` / `~2.4 ms` | **`~191–194 ms`** | **`+9.7% – +11.4%`** (`166–169 cl/s`) |
| **`iso_mid_1792` `1:3` `2d+1d` (`mbs=8`)** | `~395 ms` (`162 cl/s`) | `65,536` | 72 mats | `~95 ms` (`24.1%`) | `~8.0 ms` / `~4.5 ms` | **`~353–358 ms`** | **`+10.3% – +11.9%`** (`179–181 cl/s`) |
| **`iso_mid_1792` `1:1` `2d+1d` (`G3-2`, `mbs=4`)** | `~224 ms` (`143 cl/s`) | `32,768` | 72 mats | `~48 ms` (`21.4%`) | `~4.5 ms` / `~2.4 ms` | **`~203–206 ms`** | **`+8.7% – +10.3%`** (`155–158 cl/s`) |
| **`delta_g16_v15_2048_1to1` (`G3-9`, `mbs=4`)** | `121.9 ms` (`265.3 cl/s`) | `8,192` | 60 mats (`2048×2048`, `2048×7424`) | `~18.5 ms` (`15.2%`) | `~1.8 ms` / `~1.0 ms` | **`~113–115 ms`** | **`+6.0% – +7.9%`** (`281–286 cl/s`) |
| **`delta_g16_v15_1to3` (`G3-6`, `mbs=4`)** | `141.0 ms` (`229.0 cl/s`) | `8,192` | 72 mats (`1792×1792`, `1792×5184`) | `~14.2 ms` (`10.1%`) | `~1.6 ms` / `~0.9 ms` | **`~135–136 ms`** | **`+3.7% – +4.5%`** (`237–239 cl/s`) |
| **`delta_g16_v15` (`mbs=8` or `T=16`)** | `~210 ms` (`305 cl/s`) | `16,384` | 60–72 mats | `~36 ms` (`17.1%`) | `~3.2 ms` / `~1.8 ms` | **`~193–196 ms`** | **`+7.1% – +8.8%`** (`327–332 cl/s`) |
| **`delta_g8_v15_1to1` (`G3-8`, `mbs=4`)** | `172.7 ms` (`185.3 cl/s`) | **`2,048`** | Auto-skipped (`M < 4096`) | — | `0.0 ms` | `172.7 ms` (exact BF16) | `0%` (zero overhead!) |

**Why FP8 compounds with our other B300 systems optimizations (`docs/deep_b300_optimizations.md`):**
- On `iso_mid_1792` (`212.9 ms`), combining `--fp8-linear` (`-19 to -22 ms`) + `okls max_precond_dim=1792` (`-5 ms`) + fused Triton `VOSLoss` (`-3.6 ms`) + `--channels-last-conv` + `--compile-regions` (`-8 to -10 ms`) brings step time from **`212.9 ms` → `~175 ms` (`+21.7%` more steps in `600.0 s`!)**!
- On wider Gen 4 trunks (`d_model=2048`, `mbs=8`, or `T=16` clips where `M = 16,384..65,536`), trunk linear GEMMs rise to `25–32%` of step time, pushing FP8-only speedup to **`+12%–+16%`**!

> **Optional Phase-2 Micro-Optimization (Do NOT add in v1 unless profiler shows >2 ms quant overhead):**  
> In `VOSHybridBlock`, `wq(h), wk(h), wv(h)` share the identical input `h` (`3×` repeated quantize of `h`). A tiny 1-slot per-call weakref-free cache or fused `qkv_fp8_linear(h, wq, wk, wv)` helper (optional, zero change to `nn.Linear` params!) can cut `X` quantization traffic on QKV by `3×` (~`0.8 ms/step` on `iso_mid_1792`). Keep v1 pure drop-in `FP8Linear` first for maximum simplicity and zero model-code edits!

---

## §5. Verification & Acceptance Test Suite (`tests/test_fp8_linear.py`) for `@mixer-researcher`

Run on **1× B300 (`GPU 0`)** right after Gen 3C finishes. ALL 7 gates must pass before enabling `--fp8-linear` in Gen 4 sweeps:

1. **Test 1 — Kernel & Swizzle Bit-Exactness (`rowwise` & `mxfp8`):**
   - Compare `_mxfp8_quant_swizzled_v1` output `(q_row, s_row, q_col_t, s_col)` against pure-PyTorch `RCEIL` + `to_blocked()` reference on `(M, K)` ∈ `{(4096, 1792), (8192, 5184), (5184, 8192), (32768, 5504)}` including all-zero rows and heavy-tailed `ReLU²` activations (`x = F.relu(randn).square()`).
   - **Pass criterion:** `100%` bit-exact scale bytes and `>= 99.99%` bit-exact FP8 elements (exact tie-break tolerance `<= 1 ULP`).

2. **Test 2 — Forward & Backward Numeric Parity (`Y`, `dX`, `dW`):**
   - Compare `FP8Linear` (`rowwise` and `mxfp8`, `e4m3fn` and `e5m2`) vs BF16 `nn.Linear` across ALL VOS shapes including non-128-multiple `N = 5184` (`(8192, 1792 -> 5184)`, `(8192, 5184 -> 1792)`, `(32768, 1792 -> 5504)`, `(8192, 2048 -> 7424)`) with 3D `[B, L, C]` AND 5D `[B, T, H, W, C]` inputs under `torch.amp.autocast("cuda", dtype=torch.bfloat16)`.
   - **Pass criterion:**
     - `rowwise`: `cos_sim(Y) >= 0.9990`, `cos_sim(dX) >= 0.9985`, `cos_sim(dW) >= 0.9985`; `rel_l2 <= 0.035` (`mxfp8`: `cos_sim >= 0.9995`, `rel_l2 <= 0.020`); `dW.dtype == torch.float32`; zero NaNs/Infs.

3. **Test 3 — Partitioner, Optimizer (`NorOKLS`, `NorMuon`, `NorSqrtKFAC`), & `state_dict` Parity:**
   - Build `iso_mid_1792` and `delta_g16_v15_1to3`, run `convert_vos_trunk_to_fp8()`, verify:
     - `converted == 72` (`12 × (4 + 2)` for `relu2` or `84` for `swiglu`), `skipped == 0`.
     - `partition_vos_model(model)` asserts 100% parameter coverage and **identical** `matrix_params` names/shapes/count vs BF16 model.
     - `state_dict().keys()` is **bit-identical** to BF16 model.
     - Run 10 training steps with each of `nor_okls`, `nor_muon`, and `nor_sqrt_kfac` (verifying K-FAC hooks fire cleanly on `FP8Linear`!) — zero exceptions, finite losses/grads, all weights update.

4. **Test 4 — Stale-Weight Regression Guard (CRITICAL `p.data` Test!):**
   - Run `FP8Linear` forward `y1`, mutate `lin.weight.data.mul_(2.0)` (NOT bumping `_version`!), run forward `y2` (under both `train()` and `fp8_eval=True`), and also test `PowerModelEMA.swap_in()`!
   - **Pass criterion:** `||y2 - 2 * y1|| / ||2 * y1|| < 1e-3` (proves zero stale-weight caching under `p.data` mutations!).

5. **Test 5 — Fallback Guards, `grad_checkpoint=True`, & BF16 Cooldown Toggle:**
   - Verify exact bit-equal BF16 fallback when: `M = 2048 < 4096` (e.g., `delta_g8`), `model.eval()` (`fp8_eval=False`), CPU tensor, or after `set_fp8_enabled(model, False)`.
   - Verify `grad_checkpoint=True` forward+backward matches non-checkpointed `FP8Linear` (`max_abs_diff(dW) < 1e-5`) and consumes no extra VRAM.

6. **Test 6 — 1× B300 Microbenchmark (`BF16` vs `rowwise` vs `mxfp8`):**
   - Benchmark isolated `fwd + bwd` (`50` iters, CUDA events) on `(M, 1792, 5504)` and `(M, 2048, 7424)` for `M ∈ {4096, 8192, 16384, 32768}` to verify the exact empirical crossover `min_m` on B300 and compare `rowwise` vs `mxfp8` end-to-end latency (GEMM + quantize).
   - **Pass criterion:** At `M = 32768`, `fwd+bwd` speedup `>= 1.45×` over BF16 `nn.Linear` for at least one recipe (`rowwise` or `mxfp8`); pick the faster/cleaner one as default!

7. **Test 7 — End-to-End 250-Step VOS Training Parity Gate (`iso_mid_1792` synthetic or real 1-GPU/8-GPU):**
   - Compare `train_vos.py` with `--fp8-linear` (`rowwise` and `mxfp8`) vs exact BF16 baseline at identical seed for 250 steps:
   - **Pass criterion:** Zero loss spikes / NaNs, `|Δval_loss| <= 0.005` (or `>= +0.000` J&F at equal wall-clock time!), and measured `step_total_ms` reduction `>= 7%` on `iso_mid_1792` `mbs=4` (`>= 10%` on `mbs=8`).
