"""Native Zero-Subclass Blackwell `NVFP4[0..6]` MLPs (`float4_e2m1fn_x2` + `BlockWise1x16`) with
`16x16` Tensor-Core RHT, Per-Rank Unbiased Backward SR, & Zero-Pass Fused `Add+RMSNorm+NVFP4`.

Zero-dependency PyTorch 2.15 + Triton 3.9 implementation of NVIDIA's NVFP4 training recipe
(`arXiv:2509.25149`) + Quartet (`arXiv:2505.14669`) integrated natively into `VOSHybridBlock._apply_norm2_mlp`
and `VOSMLP.forward` with ZERO class mutation / subclassing:
  1. **2-Level Microscaling (`[BlockWise1x16, TensorWise]`):** `float8_e4m3fn` per-16 scales in
     `SWIZZLE_32_4_4` layout + scalar FP32 global scale `amax / 2688.0`.
  2. **Zero-Pass Exact RMSNorm Global Scale Theorem (`_fused_rmsnorm_nvfp4_dual_kernel`):**
     After RMSNorm (`||x_sum * rstd||_2 == sqrt(D)`), `s_glob_row = sqrt(D)*max|w|/2688`,
     `s_glob_col = 4*sqrt(D)*max|w|/2688` (if RHT else 1x) eliminates BOTH the `amax` kernel launch
     AND the `134 MB` BF16 `h2` HBM write (`-0.94 GiB` saved across `blocks[0..6]`!).
  3. **16x16 Orthogonal RHT + Per-Rank Unbiased Backward SR (`seed_nvfp4_sr_rank`):**
     `Q64 = block_diag(Q16 x 4)` Tensor-Core rotation spreads heavy-tailed `ReLU^2` activations;
     native Blackwell `sm_103` PTX `cvt.rs.satfinite.e2m1x4.f32` backward SR seeded independently
     per DDP rank reduces averaged gradient quantization variance `8x` at `0.00 ms`!
  4. **Exact FP32 `dw1`/`dw2` Accumulation (`#697`):** Passes `output_dtype=w1.dtype / w2.dtype`
     directly to Blackwell `F.scaled_mm` so `M=32.8k..65.6k` Tensor-Core FP32 accumulators are
     never truncated to 7-bit BF16 before writing master grads.
  5. **Surgical Scope & Automatic Cooldown (`min_m=10000`, `skip_last_n_blocks=1`):**
     Stage-1 `256^2` (`M < 10k`) stays fused MXFP8; `384^2`, `512^2 T=8`, and `512^2 T=16` run
     NVFP4 on `blocks[0..6]` while `block 7` stays MXFP8; `set_fp8_enabled(model, False)` or
     `set_nvfp4_enabled(model, False)` and `model.eval()` fall back cleanly to pure BF16!
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.fp8_fused import (
    _resolve_cuda_compute_dtype,
    _rmsnorm_bwd_multi_v1,
    has_module_hooks,
)
from second_opt.vos.fp8_linear import FP8Linear, _ceil_div, _pad_up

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

_RHT16_SIGNS_PY: tuple[float, ...] = (
    1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
)
_RHT16_MAT_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_RHT64_BF16_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_BLACKWELL_PTX_CACHE: dict[int | None, bool] = {}

_SR_STEP_COUNTER: int = 1337


def seed_nvfp4_sr_rank(rank: int, base_seed: int = 42) -> int:
    """Seed backward SR PRNG independently per DDP rank (`8x` lower averaged SR variance across 8 GPUs!)."""
    global _SR_STEP_COUNTER
    h = (
        1337
        ^ ((int(base_seed) * 2654435761) & 0x7FFFFFFF)
        ^ (((int(rank) + 1) * 0x9E3779B9) & 0x7FFFFFFF)
    ) & 0x7FFFFFFF
    _SR_STEP_COUNTER = h if h != 0 else 1337
    return _SR_STEP_COUNTER


def _next_sr_seed() -> int:
    global _SR_STEP_COUNTER
    _SR_STEP_COUNTER = (_SR_STEP_COUNTER * 1664525 + 1013904223) & 0x7FFFFFFF
    return _SR_STEP_COUNTER


def _is_blackwell_cuda(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index
    val = _BLACKWELL_PTX_CACHE.get(idx)
    if val is None:
        val = bool(torch.cuda.get_device_capability(device)[0] >= 10)
        _BLACKWELL_PTX_CACHE[idx] = val
    return val


def is_nvfp4_available(device: torch.device | None = None) -> bool:
    """Return True if native Blackwell (`sm_100+`) `NVFP4` `F.scaled_mm` is available."""
    if not torch.cuda.is_available() or not _HAS_TRITON:
        return False
    dev = torch.device("cuda") if device is None else device
    return _is_blackwell_cuda(dev) and hasattr(torch, "float4_e2m1fn_x2")


def get_rht16_matrix(device: torch.device) -> torch.Tensor:
    """Return cached exact orthogonal `16x16` RHT matrix `Q = diag(s) @ H_16` (`Q @ Q^T == I_16`)."""
    key = (device.type, device.index)
    mat = _RHT16_MAT_CACHE.get(key)
    if mat is None:
        with torch.inference_mode(False), torch.no_grad():
            h = torch.tensor([[1.0]], dtype=torch.float32)
            for _ in range(4):
                h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
            h = h * 0.25
            signs = torch.tensor(_RHT16_SIGNS_PY, dtype=torch.float32)
            mat = (signs[:, None] * h).to(device=device).contiguous()
        _RHT16_MAT_CACHE[key] = mat
    return mat


def get_rht64_block_diag_bf16(device: torch.device) -> torch.Tensor:
    """Return cached exact `64x64` BF16 `block_diag(Q16, Q16, Q16, Q16)` (`+-0.25` is bit-exact in BF16)."""
    key = (device.type, device.index)
    mat = _RHT64_BF16_CACHE.get(key)
    if mat is None:
        with torch.inference_mode(False), torch.no_grad():
            q16 = get_rht16_matrix(device).to(dtype=torch.bfloat16)
            mat = torch.block_diag(q16, q16, q16, q16).contiguous()
        _RHT64_BF16_CACHE[key] = mat
    return mat


# =============================================================================
# 1. Pure PyTorch Reference NVFP4 Quantizer & Unpacker (CPU + Unit Tests)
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
    c_lo = torch.zeros_like(a, dtype=torch.int32)
    lo = torch.zeros_like(a)
    inv_span = torch.full_like(a, 2.0)

    for thresh, idx, span_inv in (
        (0.5, 1, 2.0),
        (1.0, 2, 2.0),
        (1.5, 3, 2.0),
        (2.0, 4, 1.0),
        (3.0, 5, 1.0),
        (4.0, 6, 0.5),
    ):
        m = a >= thresh
        c_lo = torch.where(m, idx, c_lo)
        lo = torch.where(m, thresh, lo)
        inv_span = torch.where(m, span_inv, inv_span)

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

    num_r_tiles = _ceil_div(R, 128)
    num_c_tiles = _ceil_div(C // 16, 4)
    su8 = s_blk_swiz.view(torch.uint8).view(num_r_tiles, num_c_tiles, 32, 4, 4)
    unswiz = su8.permute(0, 3, 2, 1, 4).contiguous().view(num_r_tiles * 128, num_c_tiles * 4)
    s_blk = unswiz[:R, : C // 16].view(torch.float8_e4m3fn).float()

    x_rot = (vals.view(R, C // 16, 16) * s_blk.unsqueeze(-1) * s_global.float()).reshape(R, C)
    if use_rht:
        q_mat = get_rht16_matrix(q_packed.device)
        return (x_rot.view(R, C // 16, 16) @ q_mat.t()).reshape(R, C)
    return x_rot


# =============================================================================
# 2. Triton 3.9 NVFP4 Quantizers (Dual-Axis RHT+SR & Zero-Pass Add+RMSNorm+NVFP4)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _quant_e2m1_pack64_u16(u, sr_seed_u32, offs_u32, USE_SR: tl.constexpr, USE_PTX: tl.constexpr):
        """Quantize `[128, 64]` FP32 `u` to E2M1x2 packed `[128, 16]` `uint16`."""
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
    def _pack_e2m1_rtn_u16_64(u, USE_PTX: tl.constexpr):
        """Pack `[64, 64]` FP32 `u` -> `[64, 16]` `uint16` via RTN-even."""
        if USE_PTX:
            ev, od = tl.split(tl.reshape(u, (64, 32, 2)))
            a0, a2 = tl.split(tl.reshape(ev, (64, 16, 2)))
            a1, a3 = tl.split(tl.reshape(od, (64, 16, 2)))
            return tl.inline_asm_elementwise(
                asm="{ .reg .b8 b0, b1; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; mov.b16 $0, {b0, b1}; }",
                constraints="=h,f,f,f,f",
                args=[a0, a1, a2, a3],
                dtype=tl.uint16,
                is_pure=True,
                pack=1,
            )
        sign = tl.where(u < 0.0, 8, 0).to(tl.uint8)
        a = tl.abs(u)
        mag = tl.where(a > 0.25, 1, 0)
        mag = tl.where(a >= 0.75, 2, mag)
        mag = tl.where(a > 1.25, 3, mag)
        mag = tl.where(a >= 1.75, 4, mag)
        mag = tl.where(a > 2.50, 5, mag)
        mag = tl.where(a >= 3.50, 6, mag)
        mag = tl.where(a > 5.00, 7, mag).to(tl.uint8)
        ev, od = tl.split(tl.reshape(sign | mag, (64, 32, 2)))
        b = ((ev & 0x0F) | ((od & 0x0F) << 4)).to(tl.uint16)
        b_lo, b_hi = tl.split(tl.reshape(b, (64, 16, 2)))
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
        """Zero-allocation persistent global amax via float-ordered int32 atomic_max."""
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
        q64_ptr,                # [64, 64] bf16 block_diag(Q16 x 4)
        amax_i32_ptr,           # [1] int32 bitcast of positive fp32 global amax
        s_global_ptr,           # [1] fp32 output global decoding scale
        q_row_ptr,              # [R_pad, C // 2] uint8
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_atoms*4]
        q_col_t_ptr,            # [C, R_pad // 2] uint8
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_atoms*4]
        R, R_pad, C,
        num_c_atoms,
        num_r_atoms,
        sr_seed,
        FUSE_MODE: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_SR: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """Coalesced 128x64 Dual-Axis NVFP4 quantizer: Tensor-Core Q64 RHT + sm_103 PTX e2m1x4 SR."""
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
                    blk_amax = tl.max(tl.abs(v_3d), axis=2)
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

    @triton.jit
    def _fused_rmsnorm_nvfp4_dual_kernel(
        x_ptr,                  # [R, D] bf16/fp32 contiguous
        res_ptr,                # [R, D]
        w_ptr,                  # [D] fp32/bf16 RMSNorm weight
        q64_ptr,                # [64, 64] bf16 block_diag(Q16 x 4)
        x_sum_out_ptr,          # [R, D]
        rstd_out_ptr,           # [R] fp32
        s_global_row_ptr,       # [1] fp32 row-axis global scale (1x sqrt(D)*max|w|/2688)
        s_global_col_ptr,       # [1] fp32 col-axis global scale (4x sqrt(D)*max|w|/2688 if RHT else 1x)
        q_row_ptr,              # [R_pad, D // 2] uint8
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_atoms*4]
        q_col_t_ptr,            # [D, R_pad // 2] uint8
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_atoms*4]
        R, R_pad,
        num_c_atoms,
        num_r_atoms,
        eps: tl.constexpr,
        D: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        STORE_X_SUM: tl.constexpr,
        STORE_RSTD: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """64-row streaming CTA: `(Add+)RMSNorm + Q64 TC-RHT + Dual-Axis SWIZZLE_32_4_4 NVFP4`."""
        pid_r64 = tl.program_id(0).to(tl.int64)
        tile_r = pid_r64 // 2
        half_r = pid_r64 % 2

        R64 = tl.full((), R, tl.int64)
        Rp64 = tl.full((), R_pad, tl.int64)
        Rh64 = Rp64 // 2
        D64 = tl.full((), D, tl.int64)
        Dh64 = D64 // 2
        nc_atoms64 = tl.full((), num_c_atoms, tl.int64)
        nr_atoms64 = tl.full((), num_r_atoms, tl.int64)

        r_loc = tl.arange(0, 64).to(tl.int64)
        outer_r = half_r * 64 + r_loc
        swiz_r64 = ((outer_r % 32) * 16 + (outer_r // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]

        r_start = pid_r64 * 64
        if r_start >= Rp64:
            if NEED_ROW:
                z64x4 = tl.zeros((64, 4), dtype=tl.uint8)
                for c_atom in range(0, D // 64):
                    c_a64 = tl.full((), 1, tl.int64) * c_atom
                    tl.store(s_row_u8_ptr + (tile_r * nc_atoms64 + c_a64) * 512 + swiz_r64, z64x4)
            return

        r_offs = r_start + r_loc
        r_mask = r_offs < R64
        r_out_mask = r_offs < Rp64

        sum_sq = tl.zeros((64,), dtype=tl.float32)
        w_amax = tl.full((), 0.0, dtype=tl.float32)

        for c_atom in range(0, D // 64):
            c_a64 = tl.full((), 1, tl.int64) * c_atom
            c64 = c_a64 * 64 + tl.arange(0, 64).to(tl.int64)
            off = r_offs[:, None] * D64 + c64[None, :]
            xv = tl.load(x_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                rv = tl.load(res_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
                xv = xv + rv
            if STORE_X_SUM:
                tl.store(x_sum_out_ptr + off, xv, mask=r_mask[:, None])
            sum_sq += tl.sum(xv * xv, axis=1)
            wv = tl.load(w_ptr + c64).to(tl.float32)
            w_amax = tl.maximum(w_amax, tl.max(tl.abs(wv), axis=0))

        rstd = tl.where(r_mask, tl.math.rsqrt(sum_sq * (1.0 / D) + eps), 0.0)
        if STORE_RSTD:
            tl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)

        s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
        s_glob_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
        if pid_r64 == 0:
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)
        inv_6s_row = 1.0 / (6.0 * s_glob_row)
        inv_6s_col = 1.0 / (6.0 * s_glob_col)

        if USE_RHT:
            idx64 = tl.arange(0, 64).to(tl.int64)
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        q_row_u16 = q_row_ptr.to(tl.pointer_type(tl.uint16))
        q_col_u16 = q_col_t_ptr.to(tl.pointer_type(tl.uint16))
        d_u16_stride = Dh64 // 2
        r_u16_stride = Rh64 // 2
        r16_col = pid_r64 * 16 + tl.arange(0, 16).to(tl.int64)
        c_loc = tl.arange(0, 64).to(tl.int64)

        for c_atom in range(0, D // 64):
            c_a64 = tl.full((), 1, tl.int64) * c_atom
            c64 = c_a64 * 64 + c_loc
            off = r_offs[:, None] * D64 + c64[None, :]
            if STORE_X_SUM:
                xv = tl.load(x_sum_out_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
            else:
                xv = tl.load(x_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    xv = xv + tl.load(res_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + c64).to(tl.float32)
            y_f32 = (xv * rstd[:, None]) * wv[None, :]

            if NEED_ROW:
                v_rot = tl.dot(y_f32.to(tl.bfloat16), Q64, out_dtype=tl.float32) if USE_RHT else y_f32
                v_3d = tl.reshape(v_rot, (64, 4, 16))
                blk_amax = tl.max(tl.abs(v_3d), axis=2)
                s_blk_fp8 = tl.clamp(blk_amax * inv_6s_row, 0.0, 448.0).to(tl.float8e4nv)
                s_eff = s_blk_fp8.to(tl.float32) * s_glob_row
                inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                u = tl.reshape(v_3d * inv_eff[:, :, None], (64, 64))
                packed16 = _pack_e2m1_rtn_u16_64(u, USE_PTX=USE_PTX)
                c16 = c_a64 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_row_u16 + r_offs[:, None] * d_u16_stride + c16[None, :],
                    packed16,
                    mask=r_out_mask[:, None],
                )
                tl.store(
                    s_row_u8_ptr + (tile_r * nc_atoms64 + c_a64) * 512 + swiz_r64,
                    tl.cast(s_blk_fp8, tl.uint8, bitcast=True),
                )

            if NEED_COL:
                yt_f32 = tl.trans(y_f32)
                vt_rot = tl.dot(yt_f32.to(tl.bfloat16), Q64, out_dtype=tl.float32) if USE_RHT else yt_f32
                v_3d = tl.reshape(vt_rot, (64, 4, 16))
                blk_amax = tl.max(tl.abs(v_3d), axis=2)
                s_blk_fp8 = tl.clamp(blk_amax * inv_6s_col, 0.0, 448.0).to(tl.float8e4nv)
                s_eff = s_blk_fp8.to(tl.float32) * s_glob_col
                inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                u = tl.reshape(v_3d * inv_eff[:, :, None], (64, 64))
                packed16 = _pack_e2m1_rtn_u16_64(u, USE_PTX=USE_PTX)
                tl.store(
                    q_col_u16 + c64[:, None] * r_u16_stride + r16_col[None, :],
                    packed16,
                )
                tile_c = c_a64 // 2
                half_c = c_a64 % 2
                outer_c = half_c * 64 + c_loc
                swiz_c64 = ((outer_c % 32) * 16 + (outer_c // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]
                tl.store(
                    s_col_u8_ptr + (tile_c * nr_atoms64 + pid_r64) * 512 + swiz_c64,
                    tl.cast(s_blk_fp8, tl.uint8, bitcast=True),
                )

        if NEED_COL and ((D // 64) % 2 == 1):
            last_tile_c = tl.full((), (D // 64) // 2, tl.int64)
            outer_pad = 64 + c_loc
            swiz_pad = ((outer_pad % 32) * 16 + (outer_pad // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]
            tl.store(
                s_col_u8_ptr + (last_tile_c * nr_atoms64 + pid_r64) * 512 + swiz_pad,
                tl.zeros((64, 4), dtype=tl.uint8),
            )


# =============================================================================
# 3. torch.library.custom_op Registrations (second_opt:: + AutocastCUDA + FakeTensor)
# =============================================================================


def _compute_global_scale_nvfp4_pytorch(
    x: torch.Tensor,
    da: torch.Tensor | None,
    fuse_mode: int,
    use_rht: bool,
) -> torch.Tensor:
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


@torch.library.custom_op("second_opt::nvfp4_quant_dual_v1", mutates_args=())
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
    dac = (
        (da.to(dtype=target_dtype) if (fuse_mode == 2 and da.dtype != target_dtype) else da).contiguous()
        if fuse_mode == 2
        else xc
    )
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


@torch.library.custom_op("second_opt::nvfp4_quant_dual_auto_sr_v1", mutates_args=())
def _nvfp4_quant_dual_auto_sr_v1(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque custom_op wrapper drawing `_next_sr_seed()` at runtime -> 0 Dynamo recompiles."""
    seed = _next_sr_seed() if use_sr else 0
    return _nvfp4_quant_dual_v1(x, aux, act_mode, use_rht, use_sr, seed, need_row, need_col)


@_nvfp4_quant_dual_auto_sr_v1.register_fake
def _(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
):
    return _nvfp4_quant_dual_v1(x, aux, act_mode, use_rht, use_sr, 0, need_row, need_col)


@torch.library.custom_op("second_opt::fused_rmsnorm_nvfp4_quant_v1", mutates_args=())
def _fused_rmsnorm_nvfp4_quant_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(x_sum, rstd, q_row, s_row, q_col_t, s_col, s_global_row, s_global_col)`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    rc = (
        (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
        if has_residual
        else xc
    )
    wc = weight.contiguous()
    R, D = xc.shape
    if D % 64 != 0:
        raise ValueError(f"Fused RMSNorm+NVFP4 requires D % 64 == 0, got D={D}")

    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1

    if _HAS_TRITON and xc.is_cuda and D <= 4096 and R > 0:
        x_sum_out = torch.empty((R, D), device=xc.device, dtype=target_dtype) if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype)
        rstd_out = torch.empty((R,), device=xc.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32)
        s_global_row = torch.empty((1,), device=xc.device, dtype=torch.float32)
        s_global_col = torch.empty((1,), device=xc.device, dtype=torch.float32)

        if need_row:
            q_row_u8 = torch.empty((R_pad, D // 2), device=xc.device, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
            s_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        if need_col:
            q_col_u8 = torch.empty((D, R_pad // 2), device=xc.device, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        q64_mat = get_rht64_block_diag_bf16(xc.device) if use_rht else xc
        use_ptx = _is_blackwell_cuda(xc.device)
        grid = (num_r_tiles * 2,)
        _fused_rmsnorm_nvfp4_dual_kernel[grid](
            xc, rc, wc, q64_mat,
            x_sum_out if store_x_sum else xc,
            rstd_out if store_rstd else s_global_row,
            s_global_row,
            s_global_col,
            q_row_u8 if need_row else q_col_u8,
            s_row_u8.view(-1) if need_row else s_col_u8.view(-1),
            q_col_u8 if need_col else q_row_u8,
            s_col_u8.view(-1) if need_col else s_row_u8.view(-1),
            R, R_pad, num_c_atoms, num_r_atoms,
            eps=float(eps),
            D=D,
            SQRT_D_OVER_MAX=math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
            HAS_RESIDUAL=bool(has_residual),
            STORE_X_SUM=bool(store_x_sum),
            STORE_RSTD=bool(store_rstd),
            USE_RHT=bool(use_rht),
            USE_PTX=use_ptx,
            NEED_ROW=bool(need_row),
            NEED_COL=bool(need_col),
            num_warps=8,
        )
        return (
            x_sum_out,
            rstd_out,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            s_global_row,
            s_global_col,
        )

    # Pure PyTorch reference fallback
    xf = xc.float() + rc.float() if has_residual else xc.float()
    x_sum_out = xf.to(dtype=target_dtype) if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype)
    rstd = torch.rsqrt(xf.square().mean(dim=-1) + float(eps))
    rstd_out = rstd if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32)
    yf = xf * rstd.unsqueeze(-1) * wc.float()
    w_amax = wc.float().abs().max()
    sqrt_d_over_max = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
    s_global_row = torch.clamp(w_amax * sqrt_d_over_max, min=1e-12).reshape(1).to(dtype=torch.float32)
    s_global_col = torch.clamp(
        w_amax * ((4.0 * sqrt_d_over_max) if use_rht else sqrt_d_over_max), min=1e-12
    ).reshape(1).to(dtype=torch.float32)
    y_pad = F.pad(yf, (0, 0, 0, R_pad - R)) if R_pad != R else yf

    if need_row:
        y_blk = y_pad.view(R_pad, D // 16, 16)
        if use_rht:
            y_blk = y_blk @ get_rht16_matrix(xc.device)
        blk_amax = y_blk.abs().max(dim=-1).values
        s_blk_fp8 = torch.clamp(blk_amax / (6.0 * s_global_row), 0.0, 448.0).to(torch.float8_e4m3fn)
        s_eff = s_blk_fp8.float() * s_global_row
        u = y_blk * torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff)).unsqueeze(-1)
        nib = _quantize_e2m1_rtn_pytorch(u).view(R_pad, D // 2, 2)
        q_row = ((nib[..., 0] & 0x0F) | ((nib[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_row = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_row = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_row = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    if need_col:
        yt_blk = y_pad.t().contiguous().view(D, R_pad // 16, 16)
        if use_rht:
            yt_blk = yt_blk @ get_rht16_matrix(xc.device)
        blk_amax = yt_blk.abs().max(dim=-1).values
        s_blk_fp8 = torch.clamp(blk_amax / (6.0 * s_global_col), 0.0, 448.0).to(torch.float8_e4m3fn)
        s_eff = s_blk_fp8.float() * s_global_col
        u = yt_blk * torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff)).unsqueeze(-1)
        nib = _quantize_e2m1_rtn_pytorch(u).view(D, R_pad // 2, 2)
        q_col = ((nib[..., 0] & 0x0F) | ((nib[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_col = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    return x_sum_out, rstd_out, q_row, s_row, q_col, s_col, s_global_row, s_global_col


@_fused_rmsnorm_nvfp4_quant_v1.register_fake
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
):
    R, D = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    x_sum = torch.empty((R, D), device=x.device, dtype=x.dtype) if store_x_sum else torch.empty((0,), device=x.device, dtype=x.dtype)
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((D, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global_row = torch.empty((1,), device=x.device, dtype=torch.float32)
    s_global_col = torch.empty((1,), device=x.device, dtype=torch.float32)
    return x_sum, rstd, q_row, s_row, q_col, s_col, s_global_row, s_global_col


_SECOND_OPT_NVFP4_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")


def _nvfp4_quant_dual_autocast_cuda(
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
    x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
    da_c = da.to(dtype=dt) if (fuse_mode == 2 and da.is_cuda and da.dtype == torch.float32) else da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_quant_dual_v1(x_c, da_c, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col)


def _nvfp4_quant_dual_auto_sr_autocast_cuda(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
    a_c = aux.to(dtype=dt) if (aux.numel() > 0 and aux.is_cuda and aux.dtype == torch.float32) else aux
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_quant_dual_auto_sr_v1(x_c, a_c, act_mode, use_rht, use_sr, need_row, need_col)


def _fused_rmsnorm_nvfp4_autocast_cuda(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
    r_c = residual.to(dtype=dt) if (has_residual and residual.is_cuda and residual.dtype == torch.float32) else residual
    # Keep `weight` strictly FP32 (exact RMSNorm autocast contract)
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_rmsnorm_nvfp4_quant_v1(
            x_c, r_c, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col
        )


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("nvfp4_quant_dual_v1", _nvfp4_quant_dual_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("nvfp4_quant_dual_auto_sr_v1", _nvfp4_quant_dual_auto_sr_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("fused_rmsnorm_nvfp4_quant_v1", _fused_rmsnorm_nvfp4_autocast_cuda, "AutocastCUDA")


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


def fused_add_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    store_x_sum: bool = True,
    store_rstd: bool = True,
    use_rht: bool = True,
    need_row: bool = True,
    need_col: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public entrypoint for single-pass `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4` quantization."""
    has_res = residual is not None
    res_arg = residual if has_res else x.new_empty((0,))
    return _fused_rmsnorm_nvfp4_quant_v1(
        x, res_arg, weight, float(eps), has_res,
        bool(store_x_sum), bool(store_rstd), bool(use_rht), bool(need_row), bool(need_col),
    )


# =============================================================================
# 4. Autograd Functions: Standalone & Fused (Add+RMSNorm) NVFP4 ReLU^2 MLP
# =============================================================================


class _NVFP4ReLU2MLPFn(torch.autograd.Function):
    """Native Blackwell `NVFP4` `w2(relu^2(w1(x)))` with RHT, unbiased backward SR, & FP32 `dw`."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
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
            x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_quant_dual_v1(
                x_2d, empty, 0, use_rht, False, 0, True, need_dw1
            )
            w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_quant_dual_v1(
                w1, empty, 0, use_rht, False, 0, True, need_dx
            )
            h_pre_pad = _nvfp4_scaled_mm(x_row, sx_row, sx_g, w1_row.t(), sw1_row, sw1_g)
            del x_row, sx_row, w1_row, sw1_row
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_quant_dual_v1(
                h_pre, empty, 1, use_rht, False, 0, True, need_dw2
            )
            w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_quant_dual_v1(
                w2, empty, 0, use_rht, False, 0, True, need_dh
            )
            y = _nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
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
            dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_quant_dual_auto_sr_v1(
                dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_dw2
            )
            if need_dw2:
                # `#697` FP32 dw fix: keep TC FP32 accumulators intact when w2 is FP32 master!
                dw2_dt = w2_dtype if w2_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                dw2_raw = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_dt)
                dw2 = dw2_raw.to(dtype=w2_dtype) if dw2_raw.dtype != w2_dtype else dw2_raw
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_quant_dual_auto_sr_v1(
                    h_pre, da, 2, use_rht, use_bwd_sr, need_dx, need_dw1
                )
                del da, da_pad
                if need_dx:
                    dx_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    dx = dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad
                    if dx.dtype != x_dtype:
                        dx = dx.to(dtype=x_dtype)
                del dh_row, sdh_row

                if need_dw1:
                    dw1_dt = w1_dtype if w1_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                    dw1_raw = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_g, output_dtype=dw1_dt)
                    dw1 = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw

        return dx, dw1, dw2, None, None, None, None, None


class _FusedAddRMSNormNVFP4ReLU2MLPFn(torch.autograd.Function):
    """Fuses `x_sum, h2 = norm2.add_norm(x, res); mlp_out = NVFP4_MLP(h2)` with ZERO BF16 `h2` HBM write."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        need_norm_bwd = bool(need_dx or need_dres or need_dnw)
        need_dh = bool(need_norm_bwd or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))

        with torch.amp.autocast("cuda", enabled=False):
            x_sum, rstd, h2_row, sh2_row, h2_col_t, sh2_col, sh2_g_row, sh2_g_col = _fused_rmsnorm_nvfp4_quant_v1(
                x_2d, res_2d, nw, float(eps),
                True, True, need_norm_bwd, bool(use_rht), True, bool(need_dw1),
            )
            w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_quant_dual_v1(
                w1, empty, 0, bool(use_rht), False, 0, True, need_norm_bwd
            )
            h_pre_pad = _nvfp4_scaled_mm(h2_row, sh2_row, sh2_g_row, w1_row.t(), sw1_row, sw1_g)
            del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
            h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

            a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_quant_dual_v1(
                h_pre, empty, 1, bool(use_rht), False, 0, True, bool(need_dw2)
            )
            w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_quant_dual_v1(
                w2, empty, 0, bool(use_rht), False, 0, True, need_dh
            )
            mlp_out = _nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            if mlp_out.shape[0] != M:
                mlp_out = mlp_out.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(
                x_sum if need_norm_bwd else empty,
                rstd if need_norm_bwd else empty,
                nw if need_norm_bwd else empty,
                h_pre if need_dh else empty,
                h2_col_t, sh2_col, sh2_g_col,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.meta = (M, bool(use_rht), bool(use_bwd_sr), x_2d.dtype, res_2d.dtype, nw.dtype, w1.dtype, w2.dtype)
        return x_sum, mlp_out

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_mlp_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnw = bool(ctx.needs_input_grad[2])
        need_dw1 = bool(ctx.needs_input_grad[3])
        need_dw2 = bool(ctx.needs_input_grad[4])
        need_norm_bwd = need_dx or need_dres or need_dnw
        need_dh = need_norm_bwd or need_dw1
        if not (need_dh or need_dw2):
            return (None,) * 13

        (
            x_sum, rstd, nw, h_pre,
            h2_col_t, sh2_col, sh2_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        M, use_rht, use_bwd_sr, x_dtype, res_dtype, nw_dtype, w1_dtype, w2_dtype = ctx.meta

        if grad_mlp_out is None:
            dx_in = grad_x_sum.to(dtype=x_dtype) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dtype) if (need_dres and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dtype) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 8

        dy = grad_mlp_out.contiguous()
        empty = dy.new_empty((0,))

        dx_out = None
        dres_out = None
        dnw_out = None
        dw1_out = None
        dw2_out = None

        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_quant_dual_auto_sr_v1(
                dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_dw2
            )
            if need_dw2:
                # `#697` FP32 dw fix
                dw2_dt = w2_dtype if w2_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                dw2_raw = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_dt)
                dw2_out = dw2_raw.to(dtype=w2_dtype) if dw2_raw.dtype != w2_dtype else dw2_raw
            del dy_col_t, sdy_col

            if need_dh:
                da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                del dy_row, sdy_row
                da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad

                dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_quant_dual_auto_sr_v1(
                    h_pre, da, 2, use_rht, use_bwd_sr, need_norm_bwd, need_dw1
                )
                del da, da_pad
                if need_dw1:
                    dw1_dt = w1_dtype if w1_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                    dw1_raw = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g, output_dtype=dw1_dt)
                    dw1_out = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw
                del dh_col_t, sdh_col

                if need_norm_bwd:
                    dh2_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    dh2 = dh2_pad.narrow(0, 0, M) if dh2_pad.shape[0] != M else dh2_pad
                    has_gx = grad_x_sum is not None
                    gx_arg = (
                        (grad_x_sum.to(dtype=dh2.dtype) if grad_x_sum.dtype != dh2.dtype else grad_x_sum).contiguous()
                        if has_gx
                        else dh2
                    )
                    dx_sum, dnw_raw = _rmsnorm_bwd_multi_v1(
                        x_sum, nw, dh2, dh2, dh2, dh2, gx_arg, rstd,
                        False, False, False, has_gx,
                    )
                    del dh2, dh2_pad
                    if need_dx:
                        dx_out = dx_sum.to(dtype=x_dtype) if dx_sum.dtype != x_dtype else dx_sum
                    if need_dres:
                        dres_out = dx_sum.to(dtype=res_dtype) if dx_sum.dtype != res_dtype else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dtype) if dnw_raw.dtype != nw_dtype else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 8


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
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    x_2d = x_in.reshape(M, K).contiguous()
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


def fused_add_rmsnorm_nvfp4_relu2_mlp(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    eps: float = 1e-6,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional fused `(Add+RMSNorm) + NVFP4 ReLU^2 MLP` returning `(x_sum, mlp_out)`."""
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    r_in = residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual
    x_2d = x_in.reshape(M, D).contiguous()
    r_2d = r_in.reshape(M, D).contiguous()
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    grad_en = torch.is_grad_enabled()
    x_sum_2d, mlp_2d = _FusedAddRMSNormNVFP4ReLU2MLPFn.apply(
        x_2d, r_2d, nwc, w1c, w2c,
        float(eps), bool(use_rht), bool(use_bwd_sr),
        bool(grad_en and x_2d.requires_grad),
        bool(grad_en and r_2d.requires_grad),
        bool(grad_en and nwc.requires_grad),
        bool(grad_en and w1c.requires_grad),
        bool(grad_en and w2c.requires_grad),
    )
    return x_sum_2d.view(orig_shape), mlp_2d.view(*orig_shape[:-1], w2c.shape[0])


# =============================================================================
# 5. Zero-Subclass Eligibility Guards & Runtime Configuration API
# =============================================================================


def _nvfp4_mlp_common_eligible(mlp: nn.Module, x: torch.Tensor, M: int | None = None) -> bool:
    if (
        not _HAS_TRITON
        or not getattr(mlp, "_nvfp4_enabled", False)
        or not getattr(mlp, "_nvfp4_active", False)
        or not mlp.training
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float32)
        or not _is_blackwell_cuda(x.device)
        or getattr(mlp, "w3", None) is not None
    ):
        return False
    w1 = getattr(mlp, "w1", None)
    w2 = getattr(mlp, "w2", None)
    if not isinstance(w1, FP8Linear) or not isinstance(w2, FP8Linear):
        return False
    if not (w1.fp8_enabled and w2.fp8_enabled):
        return False
    if w1.bias is not None or w2.bias is not None:
        return False
    K = int(w1.in_features)
    H = int(w1.out_features)
    if K % 64 != 0 or H % 64 != 0 or int(w2.out_features) != K or int(w2.in_features) != H:
        return False
    min_dim = int(getattr(mlp, "_nvfp4_min_dim", 512))
    if min(K, H) < min_dim:
        return False
    if has_module_hooks(mlp) or has_module_hooks(w1) or has_module_hooks(w2):
        return False
    m_rows = int(x.numel() // max(int(x.shape[-1]), 1)) if M is None else int(M)
    min_m = max(int(getattr(mlp, "_nvfp4_min_m", 10000)), int(w1.fp8_cfg.min_m))
    return m_rows >= min_m


def can_use_nvfp4_relu2_mlp(mlp: nn.Module, x: torch.Tensor, M: int | None = None) -> bool:
    """Single-source-of-truth eligibility check for standalone `nvfp4_relu2_mlp`."""
    return _nvfp4_mlp_common_eligible(mlp, x, M=M)


def can_use_fused_add_rmsnorm_nvfp4_mlp(
    norm2: nn.Module,
    mlp: nn.Module,
    x: torch.Tensor,
    M: int | None = None,
) -> bool:
    """Single-source-of-truth eligibility check for fused `(Add+RMSNorm) + NVFP4 ReLU^2 MLP`."""
    if not _nvfp4_mlp_common_eligible(mlp, x, M=M):
        return False
    if has_module_hooks(norm2) or not hasattr(norm2, "weight") or norm2.weight is None:
        return False
    D = int(x.shape[-1])
    if D > 4096 or D % 64 != 0:
        return False
    return True


def enable_nvfp4_mlp(
    model: nn.Module,
    *,
    skip_last_n_blocks: int = 1,
    min_m: int = 10000,
    min_dim: int = 512,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
) -> dict[str, Any]:
    """Enable native zero-subclass Blackwell `NVFP4` MLPs on `blocks[0 .. n_layers - skip_last_n_blocks - 1]`.

    Keeps `block[n_layers - 1]` (last block), all mixers (`wq/wk/wv/wo`), and `M < min_m` (`256^2`)
    in MXFP8, preserves 100% of `nn.Parameter` IDs / `FP8Linear` classes / `state_dict` keys, and
    pre-warms constant 2-entry RHT caches on the model device so eval has zero dynamic cache growth.
    """
    raw = getattr(model, "_orig_mod", model)
    if hasattr(raw, "module") and isinstance(raw.module, nn.Module):
        raw = getattr(raw.module, "_orig_mod", raw.module)

    blocks = getattr(raw, "blocks", None)
    enabled_indices: list[int] = []
    skipped_indices: list[int] = []
    dev: torch.device | None = None

    if blocks is not None and isinstance(blocks, nn.ModuleList):
        n_blocks = len(blocks)
        cutoff = max(0, n_blocks - max(0, int(skip_last_n_blocks)))
        for idx, blk in enumerate(blocks):
            orig_blk = getattr(blk, "_orig_mod", blk)
            mlp = getattr(orig_blk, "mlp", None)
            if mlp is None or getattr(mlp, "w3", None) is not None:
                skipped_indices.append(idx)
                continue
            w1 = getattr(mlp, "w1", None)
            w2 = getattr(mlp, "w2", None)
            if dev is None and w1 is not None and hasattr(w1, "weight"):
                dev = w1.weight.device
            if idx < cutoff and isinstance(w1, FP8Linear) and isinstance(w2, FP8Linear):
                mlp._nvfp4_enabled = True
                mlp._nvfp4_active = True
                mlp._nvfp4_min_m = int(min_m)
                mlp._nvfp4_min_dim = int(min_dim)
                mlp._nvfp4_use_rht = bool(use_rht)
                mlp._nvfp4_use_bwd_sr = bool(use_bwd_sr)
                enabled_indices.append(idx)
            else:
                mlp._nvfp4_enabled = False
                mlp._nvfp4_active = False
                skipped_indices.append(idx)
    else:
        for mod in raw.modules():
            orig = getattr(mod, "_orig_mod", mod)
            if hasattr(orig, "w1") and hasattr(orig, "w2") and getattr(orig, "w3", None) is None:
                if isinstance(orig.w1, FP8Linear) and isinstance(orig.w2, FP8Linear):
                    if dev is None:
                        dev = orig.w1.weight.device
                    orig._nvfp4_enabled = True
                    orig._nvfp4_active = True
                    orig._nvfp4_min_m = int(min_m)
                    orig._nvfp4_min_dim = int(min_dim)
                    orig._nvfp4_use_rht = bool(use_rht)
                    orig._nvfp4_use_bwd_sr = bool(use_bwd_sr)
                    enabled_indices.append(len(enabled_indices))

    if dev is not None and dev.type == "cuda" and use_rht:
        get_rht16_matrix(dev)
        get_rht64_block_diag_bf16(dev)

    return {
        "enabled": len(enabled_indices),
        "enabled_blocks": enabled_indices,
        "skipped_blocks": skipped_indices,
        "min_m": int(min_m),
        "use_rht": bool(use_rht),
        "use_bwd_sr": bool(use_bwd_sr),
    }


def set_nvfp4_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `_nvfp4_active` across all NVFP4-enabled MLPs in `model` (`0` class mutations, `0` recompiles)."""
    flag = bool(enabled)
    count = 0
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if getattr(orig, "_nvfp4_enabled", False):
            orig._nvfp4_active = flag
            count += 1
    return count


__all__ = [
    "NVFP4_E2M1_MAX",
    "NVFP4_MAX_PRODUCT",
    "NVFP4_SCALE_E4M3_MAX",
    "_HAS_TRITON",
    "_fused_rmsnorm_nvfp4_quant_v1",
    "_nvfp4_quant_dual_auto_sr_v1",
    "_nvfp4_quant_dual_v1",
    "can_use_fused_add_rmsnorm_nvfp4_mlp",
    "can_use_nvfp4_relu2_mlp",
    "dequantize_nvfp4_reference",
    "enable_nvfp4_mlp",
    "fused_add_rmsnorm_nvfp4_quant",
    "fused_add_rmsnorm_nvfp4_relu2_mlp",
    "get_rht16_matrix",
    "get_rht64_block_diag_bf16",
    "is_nvfp4_available",
    "nvfp4_relu2_mlp",
    "seed_nvfp4_sr_rank",
    "set_nvfp4_enabled",
]
