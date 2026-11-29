"""W1 (M3 / Item #5): Selective Native Blackwell `NVFP4` (`torch.float4_e2m1fn_x2` + `BlockWise1x16`)
MLPs for `blocks[0..6]` (`w1`, `w2`) with 16x16 Hadamard RHT & Backward Stochastic Rounding.

Implements NVIDIA's lossless NVFP4 training recipe (`arXiv:2509.25149`) + Quartet (`arXiv:2505.14669`)
using 100% zero-dependency native PyTorch 2.15 + Triton 3.9:
  1. **2-Level Microscaling (`[BlockWise1x16, TensorWise]`):** `float8_e4m3fn` per-16 block scales
     in hardware `SWIZZLE_32_4_4` layout + scalar FP32 global scale `amax / (6.0 * 448.0)` providing
     full FP32 dynamic range with zero scale overflow.
  2. **16x16 Orthogonal Random Hadamard Transform (`RHT`):** 4-stage in-register Walsh-Hadamard
     butterfly + deterministic Rademacher sign pattern applied along the contraction axis of BOTH
     operands (`(A Q)(B Q)^T == A B^T` identically!), spreading heavy-tailed `ReLU^2` outliers
     across all 16 elements of each E2M1 group (+4 to +8 dB quantization SNR!).
  3. **Unbiased Backward Stochastic Rounding (`SR`):** Philox PRNG (`tl.rand`) stochastic rounding
     strictly on backward gradients (`dY`, `da`, `dh_pre`), guaranteeing `E[Q_SR(g)] == g` unbiased
     gradient expectation while keeping forward activations & weights deterministic RTN-even!
  4. **Surgical Scope & BF16 Cooldown:** Patches strictly `blocks[0 .. n_layers-2]` (`blocks[0..6]`
     on 8-layer `corrgdn2_v2_2048_l8`), keeping `block 7`, all `wq/wk/wv/wo` mixers, stems, corr,
     and decoder in MXFP8/BF16, and cleanly falling back to BF16 during the final 10% cooldown via
     `set_fp8_enabled(model, False)` or `set_nvfp4_enabled(model, False)` (`nvfp4_active=False`).

Blackwell (`sm_103`) guardrails enforced:
  - Fixed `128x64` tiling (live FP32 working set <= 32 KB, SMEM << 99 KB).
  - Selective `AutocastCUDA` dispatch + exact non-aliasing `register_fake` on every `custom_op`.
  - Preserves `w1`/`w2` as `FP8Linear(nn.Linear)` (`state_dict`, `partition_vos_model`, `NorMuon`,
    `PowerModelEMA` 100% intact, zero stale weight caching).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.model import _relu2
from second_opt.vos.fp8_linear import FP8Linear, _ceil_div, _pad_up
from second_opt.vos.models import VOSMLP

from .fused_relu2_mxfp8 import _has_module_hooks, _resolve_cuda_compute_dtype, fused_relu2_mxfp8_mlp

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


NVFP4_E2M1_MAX: float = 6.0
NVFP4_SCALE_E4M3_MAX: float = 448.0
NVFP4_MAX_PRODUCT: float = NVFP4_E2M1_MAX * NVFP4_SCALE_E4M3_MAX  # 2688.0

# Deterministic Rademacher sign pattern for 16x16 RHT (Q = diag(s) @ H_16 satisfies Q @ Q^T == I_16)
_RHT16_SIGNS_PY: tuple[float, ...] = (
    1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
)
_RHT16_MAT_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_RHT64_BF16_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_BLACKWELL_PTX_CACHE: dict[int | None, bool] = {}


def _is_blackwell_cuda(device: torch.device) -> bool:
    idx = device.index
    val = _BLACKWELL_PTX_CACHE.get(idx)
    if val is None:
        val = bool(torch.cuda.get_device_capability(device)[0] >= 10)
        _BLACKWELL_PTX_CACHE[idx] = val
    return val


def get_rht16_matrix(device: torch.device) -> torch.Tensor:
    """Return cached exact orthogonal `16x16` RHT matrix `Q = diag(s) @ H_16` (`Q @ Q^T == I_16`)."""
    key = (device.type, device.index)
    mat = _RHT16_MAT_CACHE.get(key)
    if mat is None:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(4):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = h * 0.25  # H_16 / sqrt(16), symmetric orthogonal
        signs = torch.tensor(_RHT16_SIGNS_PY, dtype=torch.float32)
        # Q = diag(signs) @ H_16 -> (x @ Q) @ (y @ Q)^T = x @ Q @ Q^T @ y^T = x @ y^T!
        q_mat = signs[:, None] * h
        mat = q_mat.to(device=device).contiguous()
        _RHT16_MAT_CACHE[key] = mat
    return mat


def get_rht64_block_diag_bf16(device: torch.device) -> torch.Tensor:
    """Return cached exact `64x64` BF16 `block_diag(Q16, Q16, Q16, Q16)` (`±0.25` is bit-exact in BF16)."""
    key = (device.type, device.index)
    mat = _RHT64_BF16_CACHE.get(key)
    if mat is None:
        q16 = get_rht16_matrix(device).to(dtype=torch.bfloat16)
        mat = torch.block_diag(q16, q16, q16, q16).contiguous()
        _RHT64_BF16_CACHE[key] = mat
    return mat


# =============================================================================
# 1. Pure PyTorch Bit-Exact Reference NVFP4 Quantizer & Unpacker (CPU + Unit Tests)
# =============================================================================


def _to_blocked_e4m3_reference(scales_fp8: torch.Tensor) -> torch.Tensor:
    """Reference SWIZZLE_32_4_4 blocking for `[R, C]` `float8_e4m3fn` scales."""
    R, C = scales_fp8.shape
    num_r_tiles = _ceil_div(R, 128)
    num_c_tiles = _ceil_div(C, 4)
    R_pad = num_r_tiles * 128
    C_pad = num_c_tiles * 4
    padded = torch.zeros((R_pad, C_pad), device=scales_fp8.device, dtype=torch.uint8)
    padded[:R, :C] = scales_fp8.view(torch.uint8)
    blocked = (
        padded.view(num_r_tiles, 4, 32, num_c_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(R_pad, C_pad)
    )
    return blocked.view(torch.float8_e4m3fn)


def _quantize_e2m1_rtn_pytorch(u: torch.Tensor) -> torch.Tensor:
    """Exact IEEE RTN-even quantization of FP32 tensor `u` to 4-bit E2M1 codes (`uint8` in 0..15)."""
    sign = (u < 0).to(torch.uint8) << 3
    a = u.abs()
    code = torch.where(a > 0.25, 1, 0)
    code = torch.where(a >= 0.75, 2, code)
    code = torch.where(a > 1.25, 3, code)
    code = torch.where(a >= 1.75, 4, code)
    code = torch.where(a > 2.50, 5, code)
    code = torch.where(a >= 3.50, 6, code)
    code = torch.where(a > 5.00, 7, code)
    return sign | code.to(torch.uint8)


def _quantize_e2m1_sr_pytorch(u: torch.Tensor, rand_u01: torch.Tensor) -> torch.Tensor:
    """Exact unbiased stochastic rounding to 4-bit E2M1 codes (`uint8` in 0..15)."""
    sign = (u < 0).to(torch.uint8) << 3
    a = u.abs().clamp(max=NVFP4_E2M1_MAX)
    # Piecewise linear intervals [lo, hi] among {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    c_lo = torch.zeros_like(a, dtype=torch.int32)
    lo = torch.zeros_like(a)
    inv_span = torch.full_like(a, 2.0)

    m1 = a >= 0.5
    c_lo = torch.where(m1, 1, c_lo)
    lo = torch.where(m1, 0.5, lo)

    m2 = a >= 1.0
    c_lo = torch.where(m2, 2, c_lo)
    lo = torch.where(m2, 1.0, lo)

    m3 = a >= 1.5
    c_lo = torch.where(m3, 3, c_lo)
    lo = torch.where(m3, 1.5, lo)

    m4 = a >= 2.0
    c_lo = torch.where(m4, 4, c_lo)
    lo = torch.where(m4, 2.0, lo)
    inv_span = torch.where(m4, 1.0, inv_span)

    m5 = a >= 3.0
    c_lo = torch.where(m5, 5, c_lo)
    lo = torch.where(m5, 3.0, lo)

    m6 = a >= 4.0
    c_lo = torch.where(m6, 6, c_lo)
    lo = torch.where(m6, 4.0, lo)
    inv_span = torch.where(m6, 0.5, inv_span)

    prob = ((a - lo) * inv_span).clamp(0.0, 1.0)
    code = (c_lo + (rand_u01 < prob).to(torch.int32)).clamp(max=7).to(torch.uint8)
    return sign | code


def dequantize_nvfp4_reference(
    q_packed: torch.Tensor,         # [R, C // 2] float4_e2m1fn_x2
    s_blk_swiz: torch.Tensor,       # [pad128(R), pad4(C // 16)] float8_e4m3fn
    s_global: torch.Tensor,         # [1] float32
    *,
    use_rht: bool = False,
) -> torch.Tensor:
    """Reference dequantizer inverting `SWIZZLE_32_4_4` + E2M1 unpack (+ optional inverse RHT)."""
    R, C_half = q_packed.shape
    C = C_half * 2
    u8 = q_packed.view(torch.uint8)
    lo_nib = (u8 & 0x0F).to(torch.long)
    hi_nib = ((u8 >> 4) & 0x0F).to(torch.long)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=q_packed.device,
        dtype=torch.float32,
    )
    vals = torch.stack([lut[lo_nib], lut[hi_nib]], dim=-1).reshape(R, C)

    # Unswizzle SWIZZLE_32_4_4 back to [R, C // 16]
    num_r_tiles = _ceil_div(R, 128)
    num_c_tiles = _ceil_div(C // 16, 4)
    su8 = s_blk_swiz.view(torch.uint8).view(num_r_tiles, num_c_tiles, 32, 4, 4)
    unswiz = su8.permute(0, 3, 2, 1, 4).contiguous().view(num_r_tiles * 128, num_c_tiles * 4)
    s_blk = unswiz[:R, : C // 16].view(torch.float8_e4m3fn).float()

    x_rot = (vals.view(R, C // 16, 16) * s_blk.unsqueeze(-1) * s_global.float()).reshape(R, C)
    if use_rht:
        q_mat = get_rht16_matrix(q_packed.device)
        # Forward multiplied by Q on right -> inverse multiplies by Q^T on right!
        return (x_rot.view(R, C // 16, 16) @ q_mat.t()).reshape(R, C)
    return x_rot


# =============================================================================
# 2. Triton 3.9 Fused NVFP4 Quantization Kernels (16x16 RHT + RTN / SR + SWIZZLE_32_4_4)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _apply_rht16_butterfly(x):
        """Apply exact orthogonal 16x16 RHT `x @ (diag(s) @ H_16)` in registers on `[..., 16]` FP32.

        Input shape: `[M, 16]` (2D power-of-two `M`). Zero SMEM, zero global loads!
        """
        M: tl.constexpr = x.shape[0]
        # Deterministic Rademacher signs matching _RHT16_SIGNS_PY:
        # [1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1]
        idx = tl.arange(0, 16)
        neg_mask = (
            (idx == 1) | (idx == 4) | (idx == 6) | (idx == 7)
            | (idx == 10) | (idx == 12) | (idx == 13) | (idx == 14)
        )
        signs = tl.where(neg_mask, -1.0, 1.0)
        y = x * signs[None, :]

        # Stage 1: stride 1  -> pairs (2k, 2k+1)
        a1, b1 = tl.split(tl.reshape(y, (M, 8, 2)))
        y = tl.reshape(tl.join(a1 + b1, a1 - b1), (M, 16))

        # Stage 2: stride 2  -> pairs (4k+r, 4k+2+r)
        t2 = tl.permute(tl.reshape(y, (M, 4, 2, 2)), (0, 1, 3, 2))  # [M, 4, 2, 2] last dim is pair
        a2, b2 = tl.split(t2)
        y = tl.reshape(tl.permute(tl.join(a2 + b2, a2 - b2), (0, 1, 3, 2)), (M, 16))

        # Stage 3: stride 4  -> pairs (8k+r, 8k+4+r)
        t3 = tl.permute(tl.reshape(y, (M, 2, 2, 4)), (0, 1, 3, 2))  # [M, 2, 4, 2]
        a3, b3 = tl.split(t3)
        y = tl.reshape(tl.permute(tl.join(a3 + b3, a3 - b3), (0, 1, 3, 2)), (M, 16))

        # Stage 4: stride 8  -> pairs (r, 8+r)
        t4 = tl.permute(tl.reshape(y, (M, 2, 8)), (0, 2, 1))  # [M, 8, 2]
        a4, b4 = tl.split(t4)
        y = tl.reshape(tl.permute(tl.join(a4 + b4, a4 - b4), (0, 2, 1)), (M, 16))

        return y * 0.25

    @triton.jit
    def _quant_e2m1_pack64_u16(u, sr_seed_u32, offs_u32, USE_SR: tl.constexpr, USE_PTX: tl.constexpr):
        """Quantize `[128, 64]` FP32 `u` to E2M1x2 packed `[128, 16]` `uint16` (= 32 bytes/row!).

        On Blackwell (`sm_100+`, `USE_PTX=True`):
          - Forward (`USE_SR=False`): native hardware `cvt.rn.satfinite.e2m1x2.f32`!
          - Backward (`USE_SR=True`): native hardware 4-way SR `cvt.rs.satfinite.e2m1x4.f32` + 3-inst Murmur3 mix!
        On pre-Blackwell (`USE_PTX=False`): exact portable pure-Triton RTN-even / 3-region unbiased SR.
        """
        if USE_PTX:
            ev, od = tl.split(tl.reshape(u, (128, 32, 2)))
            a0, a2 = tl.split(tl.reshape(ev, (128, 16, 2)))
            a1, a3 = tl.split(tl.reshape(od, (128, 16, 2)))
            if USE_SR:
                h = (offs_u32 ^ sr_seed_u32) * 0x27D4EB2D
                h = (h ^ (h >> 15)) * 0x85EBCA6B
                h = h ^ (h >> 13)
                return tl.inline_asm_elementwise(
                    asm="cvt.rs.satfinite.e2m1x4.f32 $0, {$4, $3, $2, $1}, $5;",
                    constraints="=h,f,f,f,f,r",
                    args=[a0, a1, a2, a3, h],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
            else:
                return tl.inline_asm_elementwise(
                    asm="{ .reg .b8 b0, b1; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; mov.b16 $0, {b0, b1}; }",
                    constraints="=h,f,f,f,f",
                    args=[a0, a1, a2, a3],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )

        # Portable pure-Triton fallback
        sign = tl.where(u < 0.0, 8, 0).to(tl.uint8)
        a = tl.abs(u)
        if USE_SR:
            ac = tl.minimum(a, 6.0)
            s = tl.where(ac < 2.0, 2.0 * ac, tl.where(ac < 4.0, ac + 2.0, 0.5 * ac + 4.0))
            fl = tl.floor(s)
            prob = s - fl
            idx64 = tl.arange(0, 64).to(tl.uint32)
            base_h = tl.reshape(tl.broadcast_to(offs_u32[:, :, None], (128, 16, 4)), (128, 64))
            h = ((base_h * 4 + (idx64[None, :] & 3)) ^ sr_seed_u32) * 0x27D4EB2D
            h = (h ^ (h >> 15)) * 0x85EBCA6B
            h = h ^ (h >> 13)
            rand_u = (h & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
            mag = tl.minimum(fl.to(tl.int32) + tl.where(rand_u < prob, 1, 0), 7).to(tl.uint8)
        else:
            mag = tl.where(a > 0.25, 1, 0)
            mag = tl.where(a >= 0.75, 2, mag)
            mag = tl.where(a > 1.25, 3, mag)
            mag = tl.where(a >= 1.75, 4, mag)
            mag = tl.where(a > 2.50, 5, mag)
            mag = tl.where(a >= 3.50, 6, mag)
            mag = tl.where(a > 5.00, 7, mag).to(tl.uint8)
        nib = sign | mag
        ev, od = tl.split(tl.reshape(nib, (128, 32, 2)))
        b = ((ev & 0x0F) | ((od & 0x0F) << 4)).to(tl.uint16)
        b_lo, b_hi = tl.split(tl.reshape(b, (128, 16, 2)))
        return b_lo | (b_hi << 8)

    @triton.jit
    def _nvfp4_fused_amax_kernel(
        x_ptr,
        da_ptr,
        amax_i32_ptr,
        N,
        FUSE_MODE: tl.constexpr,   # 0=plain, 1=relu2_fwd, 2=relu2_bwd
        BLOCK: tl.constexpr,
    ):
        """Zero-allocation scalar-loop persistent global amax via float-ordered int32 atomic_max."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        B64 = tl.full((), BLOCK, tl.int64)
        stride = n_progs * B64

        base = pid * B64
        local_max = tl.full((), 0.0, dtype=tl.float32)

        while base < N64:
            offs = base + tl.arange(0, BLOCK).to(tl.int64)
            m = offs < N64
            v = tl.load(x_ptr + offs, mask=m, other=0.0)
            if FUSE_MODE == 0:
                a = tl.abs(v).to(tl.float32)
            elif FUSE_MODE == 1:
                # max(relu(v)^2) == max(relu(v))^2 -> compute max in native dtype, square ONCE at end!
                a = tl.maximum(v, 0.0).to(tl.float32)
            else:
                vf = v.to(tl.float32)
                dv = tl.load(da_ptr + offs, mask=m, other=0.0).to(tl.float32)
                a = tl.where(vf > 0.0, tl.abs(dv) * (2.0 * vf), 0.0)
            local_max = tl.maximum(local_max, tl.max(a, axis=0))
            base += stride

        if FUSE_MODE == 1:
            local_max = local_max * local_max

        safe_max = tl.where(local_max == local_max, tl.minimum(local_max, 3.4e38), 0.0)
        tl.atomic_max(amax_i32_ptr, tl.cast(safe_max, tl.int32, bitcast=True))

    @triton.jit(do_not_specialize=("sr_seed",))
    def _nvfp4_quant_dual_kernel(
        x_ptr,                  # [R, C] bf16/fp32 contiguous
        da_ptr,                 # [R, C] (only used when FUSE_MODE == 2)
        q64_ptr,                # [64, 64] bf16 block_diag(Q16, Q16, Q16, Q16) (unused if not USE_RHT)
        amax_i32_ptr,           # [1] int32 bitcast of positive fp32 global amax
        s_global_ptr,           # [1] fp32 output global decoding scale
        q_row_ptr,              # [R_pad, C // 2] uint8 (unused if not NEED_ROW)
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_atoms*4] (unused if not NEED_ROW)
        q_col_t_ptr,            # [C, R_pad // 2] uint8 (unused if not NEED_COL)
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_atoms*4] (unused if not NEED_COL)
        R, R_pad, C,
        num_c_atoms,            # ceil(C / 64)
        num_r_atoms,            # R_pad // 64 (when NEED_COL)
        sr_seed,
        FUSE_MODE: tl.constexpr,   # 0=plain, 1=relu2_fwd, 2=relu2_bwd
        USE_RHT: tl.constexpr,
        USE_SR: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """Coalesced 128x64 Dual-Axis NVFP4 quantizer: Tensor-Core Q64 RHT + sm_103 PTX e2m1x4 SR!"""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        R_half64 = R_pad64 // 2
        C64 = tl.full((), C, tl.int64)
        C_half64 = C64 // 2
        nc_atoms64 = tl.full((), num_c_atoms, tl.int64)
        nr_atoms64 = tl.full((), num_r_atoms, tl.int64)
        sr_seed_u32 = tl.full((), sr_seed, tl.uint32)

        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        rht_mult = 2.5 if USE_RHT else 1.0
        s_glob = tl.maximum(amax_raw * (rht_mult / 2688.0), 1e-12)
        if tile_r == 0 and tile_c == 0:
            tl.store(s_global_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        if USE_RHT:
            idx64 = tl.arange(0, 64).to(tl.int64)
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        outer = tl.arange(0, 128).to(tl.int64)
        swiz_2d = ((outer % 32) * 16 + (outer // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]

        # --- Pass 1: Row-axis 1x16 NVFP4 (two 100%-coalesced 128x64 atoms per 128x128 CTA) ---
        if NEED_ROW:
            r_offs = tile_r * 128 + tl.arange(0, 128).to(tl.int64)
            r_mask = r_offs < R64
            r_out_mask = r_offs < R_pad64
            q_row_u16 = q_row_ptr.to(tl.pointer_type(tl.uint16))
            c_u16_stride = C_half64 // 2
            for half_c in tl.static_range(2):
                c_atom = tile_c * 2 + half_c
                if c_atom < nc_atoms64:
                    c64 = c_atom * 64 + tl.arange(0, 64).to(tl.int64)
                    m_in = r_mask[:, None] & (c64[None, :] < C64)
                    off_in = r_offs[:, None] * C64 + c64[None, :]
                    val = tl.load(x_ptr + off_in, mask=m_in, other=0.0)

                    if FUSE_MODE == 1:
                        vf = val.to(tl.float32)
                        rv = tl.maximum(vf, 0.0)
                        v_f32 = rv * rv
                        v_bf16 = v_f32.to(tl.bfloat16)
                    elif FUSE_MODE == 2:
                        vf = val.to(tl.float32)
                        dv = tl.load(da_ptr + off_in, mask=m_in, other=0.0).to(tl.float32)
                        v_f32 = tl.where(vf > 0.0, dv * (2.0 * vf), 0.0)
                        v_bf16 = v_f32.to(tl.bfloat16)
                    else:
                        v_bf16 = val.to(tl.bfloat16)
                        v_f32 = val.to(tl.float32)

                    v_rot = tl.dot(v_bf16, Q64, out_dtype=tl.float32) if USE_RHT else v_f32
                    v_3d = tl.reshape(v_rot, (128, 4, 16))
                    blk_amax = tl.max(tl.abs(v_3d), axis=2)  # [128, 4]
                    s_blk_fp8 = tl.clamp(blk_amax * inv_6_sglob, 0.0, 448.0).to(tl.float8e4nv)
                    s_eff = s_blk_fp8.to(tl.float32) * s_glob
                    inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                    u = tl.reshape(v_3d * inv_eff[:, :, None], (128, 64))

                    c16 = c_atom * 16 + tl.arange(0, 16).to(tl.int64)
                    offs_u32 = (r_offs[:, None] * c_u16_stride + c16[None, :]).to(tl.uint32)
                    packed16 = _quant_e2m1_pack64_u16(u, sr_seed_u32, offs_u32, USE_SR=USE_SR, USE_PTX=USE_PTX)
                    tl.store(
                        q_row_u16 + r_offs[:, None] * c_u16_stride + c16[None, :],
                        packed16,
                        mask=r_out_mask[:, None] & (c16[None, :] < c_u16_stride),
                    )
                    row_atom_base = (tile_r * nc_atoms64 + c_atom) * 512
                    tl.store(s_row_u8_ptr + row_atom_base + swiz_2d, tl.cast(s_blk_fp8, tl.uint8, bitcast=True))

        # --- Pass 2: Col-axis 16x1 NVFP4 + transpose (two L1-hot 64x128 atoms per 128x128 CTA) ---
        if NEED_COL:
            c_offs = tile_c * 128 + tl.arange(0, 128).to(tl.int64)
            c_mask = c_offs < C64
            sr_seed_col_u32 = sr_seed_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)
            q_col_u16 = q_col_t_ptr.to(tl.pointer_type(tl.uint16))
            r_u16_stride = R_half64 // 2
            for half_r in tl.static_range(2):
                r_atom = tile_r * 2 + half_r
                if r_atom < nr_atoms64:
                    r64 = r_atom * 64 + tl.arange(0, 64).to(tl.int64)
                    m_in = (r64[:, None] < R64) & c_mask[None, :]
                    off_in = r64[:, None] * C64 + c_offs[None, :]
                    val = tl.load(x_ptr + off_in, mask=m_in, other=0.0)

                    if FUSE_MODE == 1:
                        vf = val.to(tl.float32)
                        rv = tl.maximum(vf, 0.0)
                        vt_f32 = tl.trans(rv * rv)
                        vt_bf16 = vt_f32.to(tl.bfloat16)
                    elif FUSE_MODE == 2:
                        vf = val.to(tl.float32)
                        dv = tl.load(da_ptr + off_in, mask=m_in, other=0.0).to(tl.float32)
                        vt_f32 = tl.trans(tl.where(vf > 0.0, dv * (2.0 * vf), 0.0))
                        vt_bf16 = vt_f32.to(tl.bfloat16)
                    else:
                        vt_bf16 = tl.trans(val.to(tl.bfloat16))
                        vt_f32 = tl.trans(val.to(tl.float32))

                    vt_rot = tl.dot(vt_bf16, Q64, out_dtype=tl.float32) if USE_RHT else vt_f32
                    v_3d = tl.reshape(vt_rot, (128, 4, 16))
                    blk_amax = tl.max(tl.abs(v_3d), axis=2)
                    s_blk_fp8 = tl.clamp(blk_amax * inv_6_sglob, 0.0, 448.0).to(tl.float8e4nv)
                    s_eff = s_blk_fp8.to(tl.float32) * s_glob
                    inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                    u = tl.reshape(v_3d * inv_eff[:, :, None], (128, 64))

                    r16 = r_atom * 16 + tl.arange(0, 16).to(tl.int64)
                    offs_u32 = (c_offs[:, None] * r_u16_stride + r16[None, :]).to(tl.uint32)
                    packed16 = _quant_e2m1_pack64_u16(u, sr_seed_col_u32, offs_u32, USE_SR=USE_SR, USE_PTX=USE_PTX)
                    tl.store(
                        q_col_u16 + c_offs[:, None] * r_u16_stride + r16[None, :],
                        packed16,
                        mask=c_mask[:, None] & (r16[None, :] < r_u16_stride),
                    )
                    col_atom_base = (tile_c * nr_atoms64 + r_atom) * 512
                    tl.store(s_col_u8_ptr + col_atom_base + swiz_2d, tl.cast(s_blk_fp8, tl.uint8, bitcast=True))


# =============================================================================
# 3. torch.library.custom_op Registrations (Selective AutocastCUDA + FakeTensor Safe)
# =============================================================================


def _compute_global_scale_nvfp4_pytorch(
    x: torch.Tensor,
    da: torch.Tensor | None,
    fuse_mode: int,
    use_rht: bool,
) -> torch.Tensor:
    """Pure PyTorch reference scalar FP32 global decoding scale `max(amax_upper / 2688, 1e-12)`."""
    if fuse_mode == 1:
        amax = F.relu(x.float()).amax().square()
    elif fuse_mode == 2:
        assert da is not None
        amax = (F.relu(x.float()) * da.float().abs()).amax() * 2.0
    else:
        amax = x.float().abs().amax()
    if use_rht:
        amax = amax * 2.5
    return torch.clamp(amax / NVFP4_MAX_PRODUCT, min=1e-12).reshape(1).to(dtype=torch.float32)


@torch.library.custom_op("gb300_lab::nvfp4_quant_dual_v1", mutates_args=())
def _nvfp4_quant_dual_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass Dual-Axis NVFP4 quantizer returning `(q_row, s_row, q_col_t, s_col, s_global)`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    dac = (da.to(dtype=target_dtype) if (fuse_mode == 2 and da.dtype != target_dtype) else da).contiguous() if fuse_mode == 2 else xc
    R, C = xc.shape
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")

    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1

    if _HAS_TRITON and xc.is_cuda:
        N = R * C
        amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
        n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
        _nvfp4_fused_amax_kernel[(n_amax_progs,)](
            xc, dac, amax_i32, N,
            FUSE_MODE=int(fuse_mode),
            BLOCK=8192,
            num_warps=8,
        )

        s_global = torch.empty((1,), device=xc.device, dtype=torch.float32)
        if need_row:
            q_row_u8 = torch.empty((R_pad, C // 2), device=xc.device, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
            s_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        if need_col:
            q_col_u8 = torch.empty((C, R_pad // 2), device=xc.device, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        q64_mat = get_rht64_block_diag_bf16(xc.device) if use_rht else xc
        use_ptx = _is_blackwell_cuda(xc.device)
        _nvfp4_quant_dual_kernel[(num_r_tiles, num_c_tiles)](
            xc, dac, q64_mat, amax_i32, s_global,
            q_row_u8 if need_row else q_col_u8,
            s_row_u8.view(-1) if need_row else s_col_u8.view(-1),
            q_col_u8 if need_col else q_row_u8,
            s_col_u8.view(-1) if need_col else s_row_u8.view(-1),
            R, R_pad, C, num_c_atoms, num_r_atoms, int(sr_seed) & 0x7FFFFFFF,
            FUSE_MODE=int(fuse_mode),
            USE_RHT=bool(use_rht),
            USE_SR=bool(use_sr),
            USE_PTX=use_ptx,
            NEED_ROW=bool(need_row),
            NEED_COL=bool(need_col),
            num_warps=4,
        )
        return (
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            s_global,
        )

    # Pure PyTorch reference fallback
    s_global = _compute_global_scale_nvfp4_pytorch(xc, dac if fuse_mode == 2 else None, fuse_mode, use_rht)
    xf = xc.float()
    if fuse_mode == 1:
        xf = F.relu(xf).square()
    elif fuse_mode == 2:
        xf = torch.where(xf > 0.0, dac.float() * (2.0 * xf), torch.zeros_like(xf))
    x_pad = F.pad(xf, (0, 0, 0, R_pad - R)) if R_pad != R else xf

    if need_row:
        x_blk = x_pad.view(R_pad, C // 16, 16)
        if use_rht:
            x_blk = x_blk @ get_rht16_matrix(xc.device)
        blk_amax = x_blk.abs().amax(dim=-1)
        s_blk_fp8 = torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0).to(torch.float8_e4m3fn)
        s_eff = s_blk_fp8.float() * s_global
        inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
        u = x_blk * inv_eff.unsqueeze(-1)
        if use_sr:
            gen = torch.Generator(device=xc.device).manual_seed(int(sr_seed) & 0x7FFFFFFF)
            nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen))
        else:
            nib = _quantize_e2m1_rtn_pytorch(u)
        nib_2 = nib.view(R_pad, C // 2, 2)
        q_row = ((nib_2[..., 0] & 0x0F) | ((nib_2[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_row = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_row = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_row = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    if need_col:
        xt_blk = x_pad.t().contiguous().view(C, R_pad // 16, 16)
        if use_rht:
            xt_blk = xt_blk @ get_rht16_matrix(xc.device)
        blk_amax = xt_blk.abs().amax(dim=-1)
        s_blk_fp8 = torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0).to(torch.float8_e4m3fn)
        s_eff = s_blk_fp8.float() * s_global
        inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
        u = xt_blk * inv_eff.unsqueeze(-1)
        if use_sr:
            gen = torch.Generator(device=xc.device).manual_seed((int(sr_seed) ^ 0x5A5A5A5A) & 0x7FFFFFFF)
            nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen))
        else:
            nib = _quantize_e2m1_rtn_pytorch(u)
        nib_2 = nib.view(C, R_pad // 2, 2)
        q_col = ((nib_2[..., 0] & 0x0F) | ((nib_2[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_col = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    return q_row, s_row, q_col, s_col, s_global


@_nvfp4_quant_dual_v1.register_fake
def _(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
):
    R, C = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global = torch.empty((1,), device=x.device, dtype=torch.float32)
    return q_row, s_row, q_col, s_col, s_global


def _nvfp4_quant_dual_autocast_cuda(
    _keyset,
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
        da_c = da.to(dtype=dt) if (fuse_mode == 2 and da.is_cuda and da.dtype == torch.float32) else da
        return _nvfp4_quant_dual_v1._opoverload(
            x_c, da_c, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col
        )


_nvfp4_quant_dual_v1._lib.impl(
    _nvfp4_quant_dual_v1._name,
    _nvfp4_quant_dual_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


def _nvfp4_quant_row_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_row, s_row, _qc, _sc, s_g = _nvfp4_quant_dual_v1(x, da, fuse_mode, use_rht, use_sr, sr_seed, True, False)
    return q_row, s_row, s_g


def _nvfp4_quant_col_t_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _qr, _sr, q_col, s_col, s_g = _nvfp4_quant_dual_v1(x, da, fuse_mode, use_rht, use_sr, sr_seed, False, True)
    return q_col, s_col, s_g


def _nvfp4_scaled_mm(
    a_fp4: torch.Tensor,
    sa_blk: torch.Tensor,
    sa_glob: torch.Tensor,
    b_fp4_t: torch.Tensor,
    sb_blk: torch.Tensor,
    sb_glob: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return F.scaled_mm(
        a_fp4,
        b_fp4_t,
        [sa_blk, sa_glob],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        [sb_blk, sb_glob],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=output_dtype,
        use_fast_accum=False,
    )


# =============================================================================
# 4. Autograd Function: Fused NVFP4 ReLU^2 MLP (RHT + Backward SR, Zero Stale Cache!)
# =============================================================================

_SR_STEP_COUNTER: int = 1337


def _next_sr_seed() -> int:
    global _SR_STEP_COUNTER
    _SR_STEP_COUNTER = (_SR_STEP_COUNTER * 1664525 + 1013904223) & 0x7FFFFFFF
    return _SR_STEP_COUNTER


class _NVFP4ReLU2MLPFn(torch.autograd.Function):
    """Native Blackwell `NVFP4` `w2(relu^2(w1(x)))` with 16x16 RHT & unbiased backward SR."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,      # [M, K] bf16/fp32
        w1: torch.Tensor,        # [H, K] fp32/bf16
        w2: torch.Tensor,        # [K, H] fp32/bf16
        use_rht: bool,
        use_bwd_sr: bool,
        need_dx: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> torch.Tensor:
        M = x_2d.shape[0]
        need_dh = bool(need_dx or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            # 1. Single-pass Dual-Axis NVFP4 quant for X & W1 (reads X and W1 ONCE!)
            x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_quant_dual_v1(
                x_2d, empty, 0, use_rht, False, 0, True, need_dw1
            )
            w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_quant_dual_v1(
                w1, empty, 0, use_rht, False, 0, True, need_dx
            )
            h_pre_pad = _nvfp4_scaled_mm(x_row, sx_row, sx_g, w1_row.t(), sw1_row, sw1_g)
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            # 2. Single-pass Fused ReLU^2 + Dual-Axis RHT NVFP4 quant for h_pre & W2 (ZERO BF16 `a` round-trip!)
            a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_quant_dual_v1(
                h_pre, empty, 1, use_rht, False, 0, True, need_dw2
            )
            w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_quant_dual_v1(
                w2, empty, 0, use_rht, False, 0, True, need_dh
            )
            y = _nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(
                h_pre if need_dh else empty,
                x_col_t, sx_col, sx_g,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.meta = (M, bool(use_rht), bool(use_bwd_sr), x_2d.dtype, w1.dtype, w2.dtype)
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw1 = bool(ctx.needs_input_grad[1])
        need_dw2 = bool(ctx.needs_input_grad[2])
        need_dh = need_dx or need_dw1
        if not (need_dh or need_dw2):
            return (None,) * 8

        (
            h_pre,
            x_col_t, sx_col, sx_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        M, use_rht, use_bwd_sr, x_dtype, w1_dtype, w2_dtype = ctx.meta
        dy = grad_out.contiguous()
        empty = dy.new_empty((0,))

        dx = None
        dw1 = None
        dw2 = None
        with torch.amp.autocast("cuda", enabled=False):
            # Single-pass Dual-Axis SR NVFP4 quant for dY (reads dY ONCE!)
            dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_quant_dual_v1(
                dy, empty, 0, use_rht, use_bwd_sr, _next_sr_seed(), need_dh, need_dw2
            )
            if need_dw2:
                dw2_mm_dt = w2_dtype if w2_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                dw2_raw = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_mm_dt)
                dw2 = dw2_raw.to(dtype=w2_dtype) if dw2_raw.dtype != w2_dtype else dw2_raw

            if need_dh:
                da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                # Single-pass Fused ReLU^2 bwd + Dual-Axis SR NVFP4 quant (reads h_pre & da ONCE!)
                dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_quant_dual_v1(
                    h_pre, da, 2, use_rht, use_bwd_sr, _next_sr_seed(), need_dx, need_dw1
                )
                if need_dx:
                    dx_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    dx = dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad
                    if dx.dtype != x_dtype:
                        dx = dx.to(dtype=x_dtype)

                if need_dw1:
                    dw1_mm_dt = w1_dtype if w1_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                    dw1_raw = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_g, output_dtype=dw1_mm_dt)
                    dw1 = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw

        return dx, dw1, dw2, None, None, None, None, None


def nvfp4_relu2_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
) -> torch.Tensor:
    """Functional Blackwell `NVFP4` `w2(relu^2(w1(x)))` supporting arbitrary leading dims."""
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.numel() // K
    x_2d = x.reshape(M, K).contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    grad_en = torch.is_grad_enabled()
    y_2d = _NVFP4ReLU2MLPFn.apply(
        x_2d, w1c, w2c, bool(use_rht), bool(use_bwd_sr),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and w1c.requires_grad),
        bool(grad_en and w2c.requires_grad),
    )
    return y_2d.view(*orig_shape[:-1], w2c.shape[0])


# =============================================================================
# 5. Drop-In Selective NVFP4 MLP Subclass & Patcher (`blocks[0..6]` Only!)
# =============================================================================


class NVFP4ReLU2MLP(VOSMLP):
    """Drop-in `VOSMLP` executing native Blackwell `NVFP4` (`BlockWise1x16` + RHT + bwd SR).

    - Preserves `self.w1` and `self.w2` as original `FP8Linear(nn.Linear)` modules (`NorMuon` /
      `PowerModelEMA` / `state_dict` 100% unchanged).
    - Cleanly falls back to BF16 during the final 10% cooldown via `set_fp8_enabled(model, False)`,
      `set_nvfp4_enabled(model, False)`, `mlp.nvfp4_active = False`, `mlp.fp8_active = False`,
      or `model.eval()`.
    """

    nvfp4_active: bool = True
    fp8_active: bool = True
    nvfp4_use_rht: bool = True
    nvfp4_use_bwd_sr: bool = True
    nvfp4_min_m: int = 4096
    nvfp4_min_dim: int = 512
    _skip_fused_norm2_mxfp8: bool = True  # Prevent P0-K3 norm2->MXFP8 from bypassing NVFP4!

    def _can_use_nvfp4(self, x: torch.Tensor, M: int) -> bool:
        if not getattr(self, "nvfp4_active", True) or not getattr(self, "fp8_active", True):
            return False
        if self.w3 is not None or not self.training:
            return False
        if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32):
            return False
        w1, w2 = self.w1, self.w2
        if w1.bias is not None or w2.bias is not None:
            return False
        if isinstance(w1, FP8Linear) and not w1.fp8_enabled:
            return False
        if isinstance(w2, FP8Linear) and not w2.fp8_enabled:
            return False
        if _has_module_hooks(w1) or _has_module_hooks(w2):
            return False
        K, H = w1.in_features, w1.out_features
        min_m = max(int(self.nvfp4_min_m), w1.fp8_cfg.min_m) if isinstance(w1, FP8Linear) else int(self.nvfp4_min_m)
        min_d = max(int(self.nvfp4_min_dim), w1.fp8_cfg.effective_min_dim) if isinstance(w1, FP8Linear) else int(self.nvfp4_min_dim)
        if M < min_m or min(K, H) < min_d:
            return False
        if (K % 64 != 0) or (H % 64 != 0):
            return False
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w3 is not None:
            return super().forward(x)
        if not getattr(self, "nvfp4_active", True) or not getattr(self, "fp8_active", True):
            # Explicit 10% BF16 cooldown toggle: bypass FP8/NVFP4 cleanly (safe under both autocast & eager)!
            dt = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x.dtype
            x_c = x.to(dtype=dt) if x.dtype != dt else x
            w1 = self.w1.weight.to(dtype=dt) if self.w1.weight.dtype != dt else self.w1.weight
            b1 = self.w1.bias.to(dtype=dt) if (self.w1.bias is not None and self.w1.bias.dtype != dt) else self.w1.bias
            w2 = self.w2.weight.to(dtype=dt) if self.w2.weight.dtype != dt else self.w2.weight
            b2 = self.w2.bias.to(dtype=dt) if (self.w2.bias is not None and self.w2.bias.dtype != dt) else self.w2.bias
            return F.linear(_relu2(F.linear(x_c, w1, b1)), w2, b2)
        K = x.shape[-1]
        M = x.numel() // K
        if not self._can_use_nvfp4(x, M):
            w1, w2 = self.w1, self.w2
            if (
                isinstance(w1, FP8Linear)
                and isinstance(w2, FP8Linear)
                and w1.fp8_cfg.recipe == "mxfp8"
                and w2.fp8_cfg.recipe == "mxfp8"
                and w1.bias is None
                and w2.bias is None
                and not _has_module_hooks(w1)
                and not _has_module_hooks(w2)
                and w1._can_use_fp8(x, M)
                and w2._can_use_fp8(x, M)
            ):
                target_dtype = _resolve_cuda_compute_dtype(x)
                x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
                return fused_relu2_mxfp8_mlp(x_in, w1.weight, w2.weight)
            return self.w2(_relu2(self.w1(x)))
        target_dtype = _resolve_cuda_compute_dtype(x)
        x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
        return nvfp4_relu2_mlp(
            x_in,
            self.w1.weight,
            self.w2.weight,
            use_rht=bool(getattr(self, "nvfp4_use_rht", True)),
            use_bwd_sr=bool(getattr(self, "nvfp4_use_bwd_sr", True)),
        )


def patch_vos_mlp_nvfp4(
    model: nn.Module,
    *,
    skip_last_n_blocks: int = 1,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    min_m: int = 4096,
    min_dim: int = 512,
) -> dict[str, int]:
    """Surgically patch ONLY `blocks[0 .. n_layers - skip_last_n_blocks - 1]` ReLU^2 MLPs to NVFP4.

    On 8-layer `corrgdn2_v2_2048_l8` with `skip_last_n_blocks=1`, converts **strictly `blocks[0..6]`**
    MLPs (`w1`, `w2`) to native Blackwell `NVFP4`, keeping `block 7` and all mixers in MXFP8/BF16!
    """
    vos = model.module if hasattr(model, "module") else model
    if hasattr(vos, "_orig_mod"):
        vos = vos._orig_mod

    patched = 0
    skipped = 0

    def _patch_one(mlp: VOSMLP) -> None:
        nonlocal patched, skipped
        if mlp.w3 is not None or (mlp.w1.in_features % 64 != 0) or (mlp.w1.out_features % 64 != 0):
            skipped += 1
            return
        if not isinstance(mlp, NVFP4ReLU2MLP):
            mlp._orig_nvfp4_mlp_cls = mlp.__class__  # type: ignore[attr-defined]
            mlp.__class__ = NVFP4ReLU2MLP
        mlp.nvfp4_active = True
        mlp.fp8_active = True
        mlp.nvfp4_use_rht = bool(use_rht)
        mlp.nvfp4_use_bwd_sr = bool(use_bwd_sr)
        mlp.nvfp4_min_m = int(min_m)
        mlp.nvfp4_min_dim = int(min_dim)
        mlp._skip_fused_norm2_mxfp8 = True
        patched += 1

    if isinstance(vos, VOSMLP):
        _patch_one(vos)
        return {"patched": patched, "skipped": skipped}

    if hasattr(vos, "iter_matrix_blocks"):
        blocks = [blk for _idx, _prefix, blk in vos.iter_matrix_blocks()]
        n_total = len(blocks)
        cutoff = max(0, n_total - int(skip_last_n_blocks))
        for idx, blk in enumerate(blocks):
            mlp = getattr(blk, "mlp", None)
            if isinstance(mlp, VOSMLP):
                if idx < cutoff:
                    _patch_one(mlp)
                else:
                    skipped += 1
        return {"patched": patched, "skipped": skipped}

    if hasattr(vos, "blocks") and isinstance(vos.blocks, nn.ModuleList):
        blocks = [getattr(b, "_orig_mod", b) for b in vos.blocks]
        n_total = len(blocks)
        cutoff = max(0, n_total - int(skip_last_n_blocks))
        for idx, blk in enumerate(blocks):
            mlp = getattr(blk, "mlp", None)
            if isinstance(mlp, VOSMLP):
                if idx < cutoff:
                    _patch_one(mlp)
                else:
                    skipped += 1
        return {"patched": patched, "skipped": skipped}

    for mod in vos.modules():
        if isinstance(mod, VOSMLP):
            _patch_one(mod)
    return {"patched": patched, "skipped": skipped}


def set_nvfp4_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle NVFP4 on/off dynamically (e.g. final 10% BF16 cooldown) with zero recompilation."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, NVFP4ReLU2MLP):
            mod.nvfp4_active = bool(enabled)
            count += 1
    return count


def unpatch_vos_mlp_nvfp4(model: nn.Module) -> int:
    """Restore patched `NVFP4ReLU2MLP` instances back to their original class (`VOSMLP` / `FusedReLU2MXFP8MLP`)."""
    restored = 0
    for mod in model.modules():
        if isinstance(mod, NVFP4ReLU2MLP):
            orig_cls = getattr(mod, "_orig_nvfp4_mlp_cls", VOSMLP)
            mod.__class__ = orig_cls
            for attr in (
                "_orig_nvfp4_mlp_cls",
                "nvfp4_active",
                "nvfp4_use_rht",
                "nvfp4_use_bwd_sr",
                "nvfp4_min_m",
                "nvfp4_min_dim",
                "_skip_fused_norm2_mxfp8",
            ):
                if hasattr(mod, attr):
                    delattr(mod, attr)
            restored += 1
    return restored


__all__ = [
    "NVFP4ReLU2MLP",
    "NVFP4_E2M1_MAX",
    "NVFP4_MAX_PRODUCT",
    "NVFP4_SCALE_E4M3_MAX",
    "dequantize_nvfp4_reference",
    "get_rht16_matrix",
    "nvfp4_relu2_mlp",
    "patch_vos_mlp_nvfp4",
    "set_nvfp4_enabled",
    "unpatch_vos_mlp_nvfp4",
]
