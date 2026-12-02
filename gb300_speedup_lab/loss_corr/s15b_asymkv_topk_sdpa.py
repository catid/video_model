"""Fused `S15b` Delayed-Amax FP8 SDPA & 1-Pass BF16 QKV-Prep for Gen 9A `AsymKV-TopK` (`g9a_5` v2).

Eliminates the `~7–9 ms/step` live-400M overhead observed when `AsymKV-TopK` (`blocks[6, 7]`) fell off
`S15b`'s delayed-amax fused `QKV-prep -> cuDNN 9.26 FP8 SDPA` path onto unfused `a3d.cudnn_fp8_sdpa`
and eager partial-`L_v0` `v0_resid` `cat`/`transpose` copies!

Kernels (isolated namespace `gen9_hr64_asymkv`, Pure-Triton 3.9, `0` spills, `SMEM <= 4 KiB`, `0.0` det):
1. `_s15_asymkv_topk_qkv_prep_fp8_delayed_kernel`:
   1-pass load-balanced `Q/K-Norm + Hybrid TopK 3D-RoPE + Partial-L_v0 v0_resid -> Direct FP8 E4M3`
   with `S15b` delayed-amax ring updates (ZERO BF16 `Q/K/V` written to HBM, ZERO dynamic amax reductions!).
2. `_s15_asymkv_topk_qkv_prep_bf16_kernel`:
   1-pass load-balanced `Q/K-Norm + Hybrid TopK 3D-RoPE + Partial-L_v0 v0_resid -> Direct BHLD/BLHD BF16`
   with optional exact `amax_i32` (powers BOTH `S15b` Step-0 ring seeding AND 1-launch BF16 SDPA on
   `384²`, Step-90% BF16 cooldown, and `eval()` — replacing 7 kernels with 1!).
3. `_s15_asymkv_topk_qkv_prep_bwd_kernel`:
   Persistent, zero-atomic, bitwise-deterministic backward handling hybrid TopK inverse 3D-RoPE +
   partial-`L_v0` `v0_resid` (`dv0` masked cleanly to `l < L_v0`) + safe in-place overwrite into cuDNN's
   contiguous grad buffers!

Reuses `S15b`'s `cuDNN 9.26` execution helpers (`_s15_cudnn_fp8_exec_fwd/bwd`, `_s15_fp8_do_delayed_quant*`,
`_s15_rotate_amax_ring_kernel`, `_s15_reduce_bwd_parts_kernel`, `_s15_get_or_init_ring`) strictly read-only
from `gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa` (`0` edits to `fa3d_fused_fp8_sdpa.py`!).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as _s15
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    _flat_and_fp8_out,
    _fp8_qkv_scale_cast_kernel,
    is_cudnn_fp8_sdpa_available,
)
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_S15_TOPK_CK_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _int_spec_tag(v: int) -> int:
    if v == 1:
        return 1
    if (v % 16) == 0:
        return 16
    return 0


def _fast_launch(
    kernel: Any,
    grid: tuple[int, ...],
    ckey: tuple[Any, ...],
    *args: Any,
    **kwargs: Any,
) -> None:
    if (
        _s15._s15_has_triton_hooks()
        or torch.compiler.is_compiling()
        or any(isinstance(a, int) and not isinstance(a, bool) and a == 1 for a in args)
    ):
        kernel[grid](*args, **kwargs)
        return
    spec_sig = tuple(
        (a.dtype, (a.data_ptr() & 15) == 0)
        if isinstance(a, torch.Tensor)
        else (
            ("bool",)
            if isinstance(a, bool)
            else (
                ("int", a == 1, (a & 15) == 0, -2147483648 <= a <= 2147483647)
                if isinstance(a, int)
                else type(a)
            )
        )
        for a in args
    )
    full_key = (ckey, spec_sig)
    entry = _S15_TOPK_CK_CACHE.get(full_key)
    if entry is None:
        ck = kernel[grid](*args, **kwargs)
        if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
            _S15_TOPK_CK_CACHE[full_key] = (ck.run, ck.function, ck.packed_metadata)
        return
    run_fn, fn_handle, packed_meta = entry
    g0 = grid[0]
    g1 = grid[1] if len(grid) > 1 else 1
    g2 = grid[2] if len(grid) > 2 else 1
    # Launch on the operands' device stream (matches dense S15 `_s15_fast_triton_launch`), not the ambient device's.
    dev = next((a.device for a in args if isinstance(a, torch.Tensor) and a.is_cuda), None)
    stream = torch.cuda.current_stream(dev).cuda_stream
    run_fn(g0, g1, g2, stream, fn_handle, packed_meta, None, None, None, *args)


# =============================================================================
# 1. Pure-Triton 3.9 Kernels (`0` spills, `SMEM <= 4 KiB`, `0.0` bitwise det!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _s15_asymkv_topk_qkv_prep_fp8_delayed_kernel(
        q_in_ptr,          # [B, L_q, H, D] contiguous
        k_in_ptr,          # [B, L_kv, H, D] contiguous
        v_in_ptr,          # [B, L_kv, H, D] contiguous
        v0_ptr,            # [B, L_v0, H, D] contiguous (L_v0 == L_kv or L_base; unused if not HAS_V0)
        qw_ptr,            # [D]
        kw_ptr,            # [D]
        v_logit_ptr,       # [H] f32
        cos_q_ptr,         # [L_q - R, HALF_D] f32
        sin_q_ptr,         # [L_q - R, HALF_D] f32
        cos_k_base_ptr,    # [L_base - R, HALF_D] f32
        sin_k_base_ptr,    # [L_base - R, HALF_D] f32
        topk_ptr,          # [B, T-1, K_tok] int64/int32
        ring_ptr,          # [4, 6] int32 delayed-amax ring
        q_fp8_ptr,         # [B, H, L_q, D] if OUT_BHLD else [B, L_q, H, D] fp8e4m3
        k_fp8_ptr,         # [B, H, L_kv, D] if OUT_BHLD else [B, L_kv, H, D] fp8e4m3
        v_fp8_ptr,         # [B, H, L_kv, D] if OUT_BHLD else [B, L_kv, H, D] fp8e4m3
        qkv_scales_ptr,    # [4] f32: [s_q, s_k, s_v, amax_v]
        rstd_q_ptr,        # [B * L_q, H] f32
        rstd_k_ptr,        # [B * L_kv, H] f32
        k_bf16_ptr,        # [B, L_kv, H, D] (only written if STORE_K_BF16)
        v_bf16_ptr,        # [B, L_kv, H, D] (only written if STORE_V_BF16)
        tk_sb, tk_st, tk_sk,
        L_q,
        L_kv,
        L_base,
        L_v0,
        n_prefix,
        hw,
        K_tok,
        n_tiles_q,
        hr_q,
        hr_k,
        hr_v,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_TOPK: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        STORE_K_BF16: tl.constexpr,
        STORE_V_BF16: tl.constexpr,
        UPDATE_NEXT: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """1-Pass Fused `Q/K-Norm + Hybrid TopK 3D-RoPE + Partial-L_v0 v0_resid -> Direct FP8 E4M3`."""
        tile_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_base = (bhc % H_GROUPS) * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        if tile_id == 0 and bhc == 0:
            q_raw_i = tl.load(ring_ptr + 0 * 6 + 4)
            k_raw_i = tl.load(ring_ptr + 1 * 6 + 4)
            v_raw_i = tl.load(ring_ptr + 2 * 6 + 4)
            aq_eff = tl.maximum(tl.where(q_raw_i > 0, tl.cast(q_raw_i, tl.float32, bitcast=True) * hr_q, 4.0), 1e-12)
            ak_eff = tl.maximum(tl.where(k_raw_i > 0, tl.cast(k_raw_i, tl.float32, bitcast=True) * hr_k, 4.0), 1e-12)
            av_eff = tl.maximum(tl.where(v_raw_i > 0, tl.cast(v_raw_i, tl.float32, bitcast=True) * hr_v, 8.0), 1e-12)
            tl.store(qkv_scales_ptr + 0, aq_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 1, ak_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 2, av_eff * (1.0 / 448.0))
            tl.store(qkv_scales_ptr + 3, av_eff)

        if tile_id < n_tiles_q:
            l_offs = tile_id * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_q
            mask_2d = l_mask[:, None] & d_mask[None, :]

            q_raw_i = tl.load(ring_ptr + 0 * 6 + 4)
            aq_eff = tl.maximum(tl.where(q_raw_i > 0, tl.cast(q_raw_i, tl.float32, bitcast=True) * hr_q, 4.0), 1e-12)
            inv_sq = 448.0 / aq_eff

            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
            local_max_q = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)

                if USE_Q_NORM:
                    ss = tl.sum(x1 * x1 + x2 * x2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_q_ptr + row_b * H + h, rstd, mask=l_mask)
                    x1 = x1 * rstd[:, None] * qw1
                    x2 = x2 * rstd[:, None] * qw2

                if USE_ROPE:
                    y1 = x1 * cos_q - x2 * sin_q
                    y2 = x1 * sin_q + x2 * cos_q
                else:
                    y1, y2 = x1, x2

                if UPDATE_NEXT:
                    a1 = tl.abs(y1)
                    a2 = tl.abs(y2)
                    a1 = tl.where(mask_2d, tl.where(a1 == a1, tl.minimum(a1, 3.4e38), 3.4e38), 0.0)
                    a2 = tl.where(mask_2d, tl.where(a2 == a2, tl.minimum(a2, 3.4e38), 3.4e38), 0.0)
                    local_max_q = tl.maximum(local_max_q, tl.max(tl.maximum(a1, a2)))

                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_q + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base
                tl.store(q_fp8_ptr + out_base, tl.clamp(y1 * inv_sq, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
                tl.store(q_fp8_ptr + out_base + HALF_D, tl.clamp(y2 * inv_sq, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)

            if UPDATE_NEXT:
                tl.atomic_max(ring_ptr + 0 * 6 + 5, tl.cast(local_max_q, tl.int32, bitcast=True))
        else:
            kv_tile = tile_id - n_tiles_q
            l_offs = kv_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_kv
            mask_2d = l_mask[:, None] & d_mask[None, :]

            k_raw_i = tl.load(ring_ptr + 1 * 6 + 4)
            v_raw_i = tl.load(ring_ptr + 2 * 6 + 4)
            ak_eff = tl.maximum(tl.where(k_raw_i > 0, tl.cast(k_raw_i, tl.float32, bitcast=True) * hr_k, 4.0), 1e-12)
            av_eff = tl.maximum(tl.where(v_raw_i > 0, tl.cast(v_raw_i, tl.float32, bitcast=True) * hr_v, 8.0), 1e-12)
            inv_sk = 448.0 / ak_eff
            inv_sv = 448.0 / av_eff

            if USE_ROPE:
                is_base = (l_offs >= n_prefix) & (l_offs < L_base) & l_mask
                base_row = tl.maximum(l_offs - n_prefix, 0)
                base_cs_offs = base_row[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                if HAS_TOPK:
                    is_topk = (l_offs >= L_base) & l_mask
                    tk_pos = tl.maximum(l_offs - L_base, 0)
                    t_rest = tk_pos // K_tok
                    k_i = tk_pos - t_rest * K_tok
                    tk_val = tl.load(
                        topk_ptr + b.to(tl.int64) * tk_sb + t_rest.to(tl.int64) * tk_st + k_i.to(tl.int64) * tk_sk,
                        mask=is_topk,
                        other=0,
                    ).to(tl.int64)
                    tk_clamped = tl.minimum(tl.maximum(tk_val, 0), hw - 1)
                    q_row = (t_rest.to(tl.int64) + 1) * hw + tk_clamped
                    tk_cs_offs = q_row[:, None] * HALF_D + d_offs[None, :].to(tl.int64)
                    cos_b = tl.load(cos_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    cos_tk = tl.load(cos_q_ptr + tk_cs_offs, mask=is_topk[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    cos_k = tl.where(is_topk[:, None], cos_tk, cos_b)
                    sin_b = tl.load(sin_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    sin_tk = tl.load(sin_q_ptr + tk_cs_offs, mask=is_topk[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    sin_k = tl.where(is_topk[:, None], sin_tk, sin_b)
                else:
                    cos_k = tl.load(cos_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    sin_k = tl.load(sin_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
            v0_mask = (l_offs < L_v0) & l_mask
            v0_mask_2d = v0_mask[:, None] & d_mask[None, :]
            v0_row_b = b.to(tl.int64) * L_v0 + tl.minimum(l_offs, tl.maximum(L_v0 - 1, 0)).to(tl.int64)

            local_max_k = tl.full((), 0.0, dtype=tl.float32)
            local_max_v = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_kv + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base

                kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_K_NORM:
                    ss = tl.sum(kx1 * kx1 + kx2 * kx2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_k_ptr + row_b * H + h, rstd, mask=l_mask)
                    kx1 = kx1 * rstd[:, None] * kw1
                    kx2 = kx2 * rstd[:, None] * kw2
                if USE_ROPE:
                    ky1 = kx1 * cos_k - kx2 * sin_k
                    ky2 = kx1 * sin_k + kx2 * cos_k
                else:
                    ky1, ky2 = kx1, kx2

                if STORE_K_BF16:
                    tl.store(k_bf16_ptr + in_base, ky1, mask=mask_2d)
                    tl.store(k_bf16_ptr + in_base + HALF_D, ky2, mask=mask_2d)

                if UPDATE_NEXT:
                    ka1 = tl.abs(ky1)
                    ka2 = tl.abs(ky2)
                    ka1 = tl.where(mask_2d, tl.where(ka1 == ka1, tl.minimum(ka1, 3.4e38), 3.4e38), 0.0)
                    ka2 = tl.where(mask_2d, tl.where(ka2 == ka2, tl.minimum(ka2, 3.4e38), 3.4e38), 0.0)
                    local_max_k = tl.maximum(local_max_k, tl.max(tl.maximum(ka1, ka2)))

                tl.store(k_fp8_ptr + out_base, tl.clamp(ky1 * inv_sk, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
                tl.store(k_fp8_ptr + out_base + HALF_D, tl.clamp(ky2 * inv_sk, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)

                vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if HAS_V0:
                    v0_base = (v0_row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                    v01 = tl.load(v0_ptr + v0_base, mask=v0_mask_2d, other=0.0).to(tl.float32)
                    v02 = tl.load(v0_ptr + v0_base + HALF_D, mask=v0_mask_2d, other=0.0).to(tl.float32)
                    if HAS_V_LAM:
                        lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                    else:
                        lam = 0.5
                    vy1 = tl.where(v0_mask[:, None], (1.0 - lam) * vx1 + lam * v01, vx1)
                    vy2 = tl.where(v0_mask[:, None], (1.0 - lam) * vx2 + lam * v02, vx2)
                else:
                    vy1, vy2 = vx1, vx2

                if STORE_V_BF16:
                    tl.store(v_bf16_ptr + in_base, vy1, mask=mask_2d)
                    tl.store(v_bf16_ptr + in_base + HALF_D, vy2, mask=mask_2d)

                if UPDATE_NEXT:
                    va1 = tl.abs(vy1)
                    va2 = tl.abs(vy2)
                    va1 = tl.where(mask_2d, tl.where(va1 == va1, tl.minimum(va1, 3.4e38), 3.4e38), 0.0)
                    va2 = tl.where(mask_2d, tl.where(va2 == va2, tl.minimum(va2, 3.4e38), 3.4e38), 0.0)
                    local_max_v = tl.maximum(local_max_v, tl.max(tl.maximum(va1, va2)))

                tl.store(v_fp8_ptr + out_base, tl.clamp(vy1 * inv_sv, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
                tl.store(v_fp8_ptr + out_base + HALF_D, tl.clamp(vy2 * inv_sv, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)

            if UPDATE_NEXT:
                tl.atomic_max(ring_ptr + 1 * 6 + 5, tl.cast(local_max_k, tl.int32, bitcast=True))
                tl.atomic_max(ring_ptr + 2 * 6 + 5, tl.cast(local_max_v, tl.int32, bitcast=True))

    @triton.jit
    def _s15_asymkv_topk_qkv_prep_bf16_kernel(
        q_in_ptr,          # [B, L_q, H, D] contiguous
        k_in_ptr,          # [B, L_kv, H, D] contiguous
        v_in_ptr,          # [B, L_kv, H, D] contiguous
        v0_ptr,            # [B, L_v0, H, D] contiguous
        qw_ptr,            # [D]
        kw_ptr,            # [D]
        v_logit_ptr,       # [H] f32
        cos_q_ptr,         # [L_q - R, HALF_D] f32
        sin_q_ptr,         # [L_q - R, HALF_D] f32
        cos_k_base_ptr,    # [L_base - R, HALF_D] f32
        sin_k_base_ptr,    # [L_base - R, HALF_D] f32
        topk_ptr,          # [B, T-1, K_tok] int64/int32
        q_out_ptr,         # [B, H, L_q, D] if OUT_BHLD else [B, L_q, H, D]
        k_out_ptr,         # [B, H, L_kv, D] if OUT_BHLD else [B, L_kv, H, D]
        v_out_ptr,         # [B, H, L_kv, D] if OUT_BHLD else [B, L_kv, H, D]
        rstd_q_ptr,        # [B * L_q, H] f32
        rstd_k_ptr,        # [B * L_kv, H] f32
        amax_i32_ptr,      # [3] int32 (only written if COMPUTE_AMAX)
        tk_sb, tk_st, tk_sk,
        L_q,
        L_kv,
        L_base,
        L_v0,
        n_prefix,
        hw,
        K_tok,
        n_tiles_q,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_TOPK: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        COMPUTE_AMAX: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """1-Pass Fused BF16/FP32 `Q/K-Norm + Hybrid TopK 3D-RoPE + Partial-L_v0 v0_resid` (+ optional exact amax)."""
        tile_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_base = (bhc % H_GROUPS) * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        if tile_id < n_tiles_q:
            l_offs = tile_id * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_q
            mask_2d = l_mask[:, None] & d_mask[None, :]

            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
            local_max_q = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_Q_NORM:
                    ss = tl.sum(x1 * x1 + x2 * x2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_q_ptr + row_b * H + h, rstd, mask=l_mask)
                    x1 = x1 * rstd[:, None] * qw1
                    x2 = x2 * rstd[:, None] * qw2
                if USE_ROPE:
                    y1 = x1 * cos_q - x2 * sin_q
                    y2 = x1 * sin_q + x2 * cos_q
                else:
                    y1, y2 = x1, x2
                if COMPUTE_AMAX:
                    a1 = tl.where(mask_2d, tl.where(y1 == y1, tl.minimum(tl.abs(y1), 3.4e38), 3.4e38), 0.0)
                    a2 = tl.where(mask_2d, tl.where(y2 == y2, tl.minimum(tl.abs(y2), 3.4e38), 3.4e38), 0.0)
                    local_max_q = tl.maximum(local_max_q, tl.max(tl.maximum(a1, a2)))
                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_q + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base
                tl.store(q_out_ptr + out_base, y1, mask=mask_2d)
                tl.store(q_out_ptr + out_base + HALF_D, y2, mask=mask_2d)
            if COMPUTE_AMAX:
                tl.atomic_max(amax_i32_ptr + 0, tl.cast(local_max_q, tl.int32, bitcast=True))
        else:
            kv_tile = tile_id - n_tiles_q
            l_offs = kv_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L_kv
            mask_2d = l_mask[:, None] & d_mask[None, :]

            if USE_ROPE:
                is_base = (l_offs >= n_prefix) & (l_offs < L_base) & l_mask
                base_row = tl.maximum(l_offs - n_prefix, 0)
                base_cs_offs = base_row[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                if HAS_TOPK:
                    is_topk = (l_offs >= L_base) & l_mask
                    tk_pos = tl.maximum(l_offs - L_base, 0)
                    t_rest = tk_pos // K_tok
                    k_i = tk_pos - t_rest * K_tok
                    tk_val = tl.load(
                        topk_ptr + b.to(tl.int64) * tk_sb + t_rest.to(tl.int64) * tk_st + k_i.to(tl.int64) * tk_sk,
                        mask=is_topk,
                        other=0,
                    ).to(tl.int64)
                    tk_clamped = tl.minimum(tl.maximum(tk_val, 0), hw - 1)
                    q_row = (t_rest.to(tl.int64) + 1) * hw + tk_clamped
                    tk_cs_offs = q_row[:, None] * HALF_D + d_offs[None, :].to(tl.int64)
                    cos_b = tl.load(cos_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    cos_tk = tl.load(cos_q_ptr + tk_cs_offs, mask=is_topk[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    cos_k = tl.where(is_topk[:, None], cos_tk, cos_b)
                    sin_b = tl.load(sin_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    sin_tk = tl.load(sin_q_ptr + tk_cs_offs, mask=is_topk[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                    sin_k = tl.where(is_topk[:, None], sin_tk, sin_b)
                else:
                    cos_k = tl.load(cos_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    sin_k = tl.load(sin_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]

            row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
            v0_mask = (l_offs < L_v0) & l_mask
            v0_mask_2d = v0_mask[:, None] & d_mask[None, :]
            v0_row_b = b.to(tl.int64) * L_v0 + tl.minimum(l_offs, tl.maximum(L_v0 - 1, 0)).to(tl.int64)

            local_max_k = tl.full((), 0.0, dtype=tl.float32)
            local_max_v = tl.full((), 0.0, dtype=tl.float32)
            for hc in tl.static_range(H_CHUNK):
                h = h_base + hc
                in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                if OUT_BHLD:
                    out_base = ((b.to(tl.int64) * H + h) * L_kv + l_offs.to(tl.int64))[:, None] * D + d_offs[None, :].to(tl.int64)
                else:
                    out_base = in_base

                kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if USE_K_NORM:
                    ss = tl.sum(kx1 * kx1 + kx2 * kx2, axis=1)
                    rstd = tl.rsqrt(ss * inv_D + eps)
                    tl.store(rstd_k_ptr + row_b * H + h, rstd, mask=l_mask)
                    kx1 = kx1 * rstd[:, None] * kw1
                    kx2 = kx2 * rstd[:, None] * kw2
                if USE_ROPE:
                    ky1 = kx1 * cos_k - kx2 * sin_k
                    ky2 = kx1 * sin_k + kx2 * cos_k
                else:
                    ky1, ky2 = kx1, kx2
                if COMPUTE_AMAX:
                    ka1 = tl.where(mask_2d, tl.where(ky1 == ky1, tl.minimum(tl.abs(ky1), 3.4e38), 3.4e38), 0.0)
                    ka2 = tl.where(mask_2d, tl.where(ky2 == ky2, tl.minimum(tl.abs(ky2), 3.4e38), 3.4e38), 0.0)
                    local_max_k = tl.maximum(local_max_k, tl.max(tl.maximum(ka1, ka2)))
                tl.store(k_out_ptr + out_base, ky1, mask=mask_2d)
                tl.store(k_out_ptr + out_base + HALF_D, ky2, mask=mask_2d)

                vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if HAS_V0:
                    v0_base = (v0_row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                    v01 = tl.load(v0_ptr + v0_base, mask=v0_mask_2d, other=0.0).to(tl.float32)
                    v02 = tl.load(v0_ptr + v0_base + HALF_D, mask=v0_mask_2d, other=0.0).to(tl.float32)
                    if HAS_V_LAM:
                        lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                    else:
                        lam = 0.5
                    vy1 = tl.where(v0_mask[:, None], (1.0 - lam) * vx1 + lam * v01, vx1)
                    vy2 = tl.where(v0_mask[:, None], (1.0 - lam) * vx2 + lam * v02, vx2)
                else:
                    vy1, vy2 = vx1, vx2
                if COMPUTE_AMAX:
                    va1 = tl.where(mask_2d, tl.where(vy1 == vy1, tl.minimum(tl.abs(vy1), 3.4e38), 3.4e38), 0.0)
                    va2 = tl.where(mask_2d, tl.where(vy2 == vy2, tl.minimum(tl.abs(vy2), 3.4e38), 3.4e38), 0.0)
                    local_max_v = tl.maximum(local_max_v, tl.max(tl.maximum(va1, va2)))
                tl.store(v_out_ptr + out_base, vy1, mask=mask_2d)
                tl.store(v_out_ptr + out_base + HALF_D, vy2, mask=mask_2d)
            if COMPUTE_AMAX:
                tl.atomic_max(amax_i32_ptr + 1, tl.cast(local_max_k, tl.int32, bitcast=True))
                tl.atomic_max(amax_i32_ptr + 2, tl.cast(local_max_v, tl.int32, bitcast=True))

    @triton.jit
    def _s15_asymkv_topk_qkv_prep_bwd_kernel(
        q_in_ptr,          # [B, L_q, H, D] contiguous
        k_in_ptr,          # [B, L_kv, H, D] contiguous
        v_in_ptr,          # [B, L_kv, H, D] contiguous
        v0_ptr,            # [B, L_v0, H, D] contiguous
        qw_ptr,            # [D]
        kw_ptr,            # [D]
        v_logit_ptr,       # [H] f32
        rstd_q_ptr,        # [B * L_q, H] f32
        rstd_k_ptr,        # [B * L_kv, H] f32
        cos_q_ptr,         # [L_q - R, HALF_D] f32
        sin_q_ptr,         # [L_q - R, HALF_D] f32
        cos_k_base_ptr,    # [L_base - R, HALF_D] f32
        sin_k_base_ptr,    # [L_base - R, HALF_D] f32
        topk_ptr,          # [B, T-1, K_tok] int64/int32
        dq_out_ptr,        # [B, L_q, H, D] strided (last stride == 1)
        dk_out_ptr,        # [B, L_kv, H, D] strided (last stride == 1)
        dv_out_ptr,        # [B, L_kv, H, D] strided (last stride == 1)
        dq_in_ptr,         # [B, L_q, H, D] contiguous
        dk_in_ptr,         # [B, L_kv, H, D] contiguous
        dv_in_ptr,         # [B, L_kv, H, D] contiguous
        dv0_ptr,           # [B, L_v0, H, D] contiguous (unused if not HAS_V0)
        dqw_part_ptr,      # [B * H_GROUPS * n_ctas_q, D] f32
        dkw_part_ptr,      # [B * H_GROUPS * n_ctas_kv, D] f32
        dvlam_part_ptr,    # [B * n_ctas_kv, H] f32
        dqo_sb, dqo_sl, dqo_sh,
        dko_sb, dko_sl, dko_sh,
        dvo_sb, dvo_sl, dvo_sh,
        tk_sb, tk_st, tk_sk,
        L_q,
        L_kv,
        L_base,
        L_v0,
        n_prefix,
        hw,
        K_tok,
        n_tiles_q,
        n_tiles_kv,
        n_ctas_q,
        n_ctas_kv,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_TOPK: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        SKIP_V: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """Persistent, zero-atomic, bitwise-deterministic `Q/K-Norm + Hybrid TopK 3D-RoPE + Partial-L_v0 v0_resid` bwd."""
        cta_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        b = bhc // H_GROUPS
        h_group = bhc % H_GROUPS
        h_base = h_group * H_CHUNK

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D

        if cta_id < n_ctas_q:
            if USE_Q_NORM:
                qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                dqw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
                dqw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

            t_idx = cta_id
            while t_idx < n_tiles_q:
                l_offs = t_idx * BLOCK_L + tl.arange(0, BLOCK_L)
                l_mask = l_offs < L_q
                mask_2d = l_mask[:, None] & d_mask[None, :]

                if USE_ROPE:
                    rot_l = tl.maximum(l_offs - n_prefix, 0)
                    rot_m = (l_offs >= n_prefix) & l_mask
                    cs_offs = rot_l[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                    cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                    sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

                row_b = b.to(tl.int64) * L_q + l_offs.to(tl.int64)
                for hc in tl.static_range(H_CHUNK):
                    h = h_base + hc
                    dqo_base = (
                        b.to(tl.int64) * dqo_sb
                        + l_offs[:, None].to(tl.int64) * dqo_sl
                        + h.to(tl.int64) * dqo_sh
                        + d_offs[None, :].to(tl.int64)
                    )
                    dy1 = tl.load(dq_out_ptr + dqo_base, mask=mask_2d, other=0.0).to(tl.float32)
                    dy2 = tl.load(dq_out_ptr + dqo_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)

                    if USE_ROPE:
                        dn1 = dy1 * cos_q + dy2 * sin_q
                        dn2 = -dy1 * sin_q + dy2 * cos_q
                    else:
                        dn1, dn2 = dy1, dy2

                    in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                    if USE_Q_NORM:
                        x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                        x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_q_ptr + row_b * H + h, mask=l_mask, other=0.0).to(tl.float32)[:, None]
                        xh1 = x1 * rstd
                        xh2 = x2 * rstd
                        dqw1_acc += tl.sum(dn1 * xh1, axis=0)
                        dqw2_acc += tl.sum(dn2 * xh2, axis=0)
                        u1 = dn1 * qw1
                        u2 = dn2 * qw2
                        c_rms = tl.sum(u1 * xh1 + u2 * xh2, axis=1)[:, None] * inv_D
                        dx1 = rstd * (u1 - xh1 * c_rms)
                        dx2 = rstd * (u2 - xh2 * c_rms)
                    else:
                        dx1, dx2 = dn1, dn2

                    tl.store(dq_in_ptr + in_base, dx1, mask=mask_2d)
                    tl.store(dq_in_ptr + in_base + HALF_D, dx2, mask=mask_2d)

                t_idx += n_ctas_q

            if USE_Q_NORM:
                p_row = (bhc.to(tl.int64) * n_ctas_q + cta_id.to(tl.int64)) * D
                tl.store(dqw_part_ptr + p_row + d_offs, dqw1_acc, mask=d_mask)
                tl.store(dqw_part_ptr + p_row + HALF_D + d_offs, dqw2_acc, mask=d_mask)
        else:
            kv_cta = cta_id - n_ctas_q
            if USE_K_NORM:
                kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
                dkw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
                dkw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

            t_idx = kv_cta
            while t_idx < n_tiles_kv:
                l_offs = t_idx * BLOCK_L + tl.arange(0, BLOCK_L)
                l_mask = l_offs < L_kv
                mask_2d = l_mask[:, None] & d_mask[None, :]

                if USE_ROPE:
                    is_base = (l_offs >= n_prefix) & (l_offs < L_base) & l_mask
                    base_row = tl.maximum(l_offs - n_prefix, 0)
                    base_cs_offs = base_row[:, None].to(tl.int64) * HALF_D + d_offs[None, :].to(tl.int64)
                    if HAS_TOPK:
                        is_topk = (l_offs >= L_base) & l_mask
                        tk_pos = tl.maximum(l_offs - L_base, 0)
                        t_rest = tk_pos // K_tok
                        k_i = tk_pos - t_rest * K_tok
                        tk_val = tl.load(
                            topk_ptr + b.to(tl.int64) * tk_sb + t_rest.to(tl.int64) * tk_st + k_i.to(tl.int64) * tk_sk,
                            mask=is_topk,
                            other=0,
                        ).to(tl.int64)
                        tk_clamped = tl.minimum(tl.maximum(tk_val, 0), hw - 1)
                        q_row = (t_rest.to(tl.int64) + 1) * hw + tk_clamped
                        tk_cs_offs = q_row[:, None] * HALF_D + d_offs[None, :].to(tl.int64)
                        cos_b = tl.load(cos_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                        cos_tk = tl.load(cos_q_ptr + tk_cs_offs, mask=is_topk[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                        cos_k = tl.where(is_topk[:, None], cos_tk, cos_b)
                        sin_b = tl.load(sin_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                        sin_tk = tl.load(sin_q_ptr + tk_cs_offs, mask=is_topk[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                        sin_k = tl.where(is_topk[:, None], sin_tk, sin_b)
                    else:
                        cos_k = tl.load(cos_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                        sin_k = tl.load(sin_k_base_ptr + base_cs_offs, mask=is_base[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

                row_b = b.to(tl.int64) * L_kv + l_offs.to(tl.int64)
                v0_mask = (l_offs < L_v0) & l_mask
                v0_mask_2d = v0_mask[:, None] & d_mask[None, :]
                v0_row_b = b.to(tl.int64) * L_v0 + tl.minimum(l_offs, tl.maximum(L_v0 - 1, 0)).to(tl.int64)

                for hc in tl.static_range(H_CHUNK):
                    h = h_base + hc
                    in_base = (row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)

                    dko_base = (
                        b.to(tl.int64) * dko_sb
                        + l_offs[:, None].to(tl.int64) * dko_sl
                        + h.to(tl.int64) * dko_sh
                        + d_offs[None, :].to(tl.int64)
                    )
                    dky1 = tl.load(dk_out_ptr + dko_base, mask=mask_2d, other=0.0).to(tl.float32)
                    dky2 = tl.load(dk_out_ptr + dko_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if USE_ROPE:
                        dkn1 = dky1 * cos_k + dky2 * sin_k
                        dkn2 = -dky1 * sin_k + dky2 * cos_k
                    else:
                        dkn1, dkn2 = dky1, dky2

                    if USE_K_NORM:
                        kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                        kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        rstd = tl.load(rstd_k_ptr + row_b * H + h, mask=l_mask, other=0.0).to(tl.float32)[:, None]
                        kxh1 = kx1 * rstd
                        kxh2 = kx2 * rstd
                        dkw1_acc += tl.sum(dkn1 * kxh1, axis=0)
                        dkw2_acc += tl.sum(dkn2 * kxh2, axis=0)
                        ku1 = dkn1 * kw1
                        ku2 = dkn2 * kw2
                        kc_rms = tl.sum(ku1 * kxh1 + ku2 * kxh2, axis=1)[:, None] * inv_D
                        dkx1 = rstd * (ku1 - kxh1 * kc_rms)
                        dkx2 = rstd * (ku2 - kxh2 * kc_rms)
                    else:
                        dkx1, dkx2 = dkn1, dkn2

                    tl.store(dk_in_ptr + in_base, dkx1, mask=mask_2d)
                    tl.store(dk_in_ptr + in_base + HALF_D, dkx2, mask=mask_2d)

                    if not SKIP_V:
                        dvo_base = (
                            b.to(tl.int64) * dvo_sb
                            + l_offs[:, None].to(tl.int64) * dvo_sl
                            + h.to(tl.int64) * dvo_sh
                            + d_offs[None, :].to(tl.int64)
                        )
                        dvy1 = tl.load(dv_out_ptr + dvo_base, mask=mask_2d, other=0.0).to(tl.float32)
                        dvy2 = tl.load(dv_out_ptr + dvo_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                        if HAS_V0:
                            v0_base = (v0_row_b * H + h)[:, None] * D + d_offs[None, :].to(tl.int64)
                            if HAS_V_LAM:
                                lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                                vx1 = tl.load(v_in_ptr + in_base, mask=v0_mask_2d, other=0.0).to(tl.float32)
                                vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=v0_mask_2d, other=0.0).to(tl.float32)
                                v01 = tl.load(v0_ptr + v0_base, mask=v0_mask_2d, other=0.0).to(tl.float32)
                                v02 = tl.load(v0_ptr + v0_base + HALF_D, mask=v0_mask_2d, other=0.0).to(tl.float32)
                                dl_elem = tl.where(v0_mask_2d, dvy1 * (v01 - vx1) + dvy2 * (v02 - vx2), 0.0)
                                dl_sum = tl.sum(dl_elem) * lam * (1.0 - lam)
                                vlam_idx = (b.to(tl.int64) * n_ctas_kv + kv_cta.to(tl.int64)) * H + h
                                prev_dl = tl.load(dvlam_part_ptr + vlam_idx, mask=(t_idx > kv_cta), other=0.0)
                                tl.store(dvlam_part_ptr + vlam_idx, prev_dl + dl_sum)
                            else:
                                lam = 0.5
                            tl.store(dv_in_ptr + in_base, tl.where(v0_mask[:, None], (1.0 - lam) * dvy1, dvy1), mask=mask_2d)
                            tl.store(dv_in_ptr + in_base + HALF_D, tl.where(v0_mask[:, None], (1.0 - lam) * dvy2, dvy2), mask=mask_2d)
                            tl.store(dv0_ptr + v0_base, lam * dvy1, mask=v0_mask_2d)
                            tl.store(dv0_ptr + v0_base + HALF_D, lam * dvy2, mask=v0_mask_2d)
                        else:
                            tl.store(dv_in_ptr + in_base, dvy1, mask=mask_2d)
                            tl.store(dv_in_ptr + in_base + HALF_D, dvy2, mask=mask_2d)

                t_idx += n_ctas_kv

            if USE_K_NORM:
                p_row = (bhc.to(tl.int64) * n_ctas_kv + kv_cta.to(tl.int64)) * D
                tl.store(dkw_part_ptr + p_row + d_offs, dkw1_acc, mask=d_mask)
                tl.store(dkw_part_ptr + p_row + HALF_D + d_offs, dkw2_acc, mask=d_mask)


# =============================================================================
# 2. Pure-PyTorch Exact Hybrid Helpers (CPU / FP64 gradcheck / fallback)
# =============================================================================


def _apply_hybrid_k_rope_pt(
    t: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k_base: torch.Tensor,
    sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor,
    n_prefix: int,
    l_base: int,
    hw: int,
    *,
    inv: bool = False,
) -> torch.Tensor:
    B, L_kv, H, D = t.shape
    half_d = D // 2
    dt = t.dtype
    parts: list[torch.Tensor] = []
    if n_prefix > 0:
        parts.append(t[:, :n_prefix])
    if l_base > n_prefix:
        tb = t[:, n_prefix:l_base]
        cb = cos_k_base[: l_base - n_prefix].to(dtype=dt).view(1, l_base - n_prefix, 1, half_d)
        sb = sin_k_base[: l_base - n_prefix].to(dtype=dt).view(1, l_base - n_prefix, 1, half_d)
        b1, b2 = tb[..., :half_d], tb[..., half_d:]
        if not inv:
            parts.append(torch.cat([b1 * cb - b2 * sb, b1 * sb + b2 * cb], dim=-1))
        else:
            parts.append(torch.cat([b1 * cb + b2 * sb, -b1 * sb + b2 * cb], dim=-1))
    K_tok = int(topk_idx.shape[-1]) if topk_idx.ndim == 3 else 0
    if L_kv > l_base and K_tok > 0 and topk_idx.numel() > 0:
        tt = t[:, l_base:]
        t_rest = int(topk_idx.shape[1])
        t_off = (torch.arange(1, t_rest + 1, device=t.device, dtype=torch.long) * int(hw)).view(1, t_rest, 1)
        q_rows = (t_off + topk_idx.to(device=t.device, dtype=torch.long).clamp(0, max(0, int(hw) - 1))).reshape(-1)
        ct = cos_q.index_select(0, q_rows).view(B, t_rest * K_tok, 1, half_d).to(dtype=dt)
        st = sin_q.index_select(0, q_rows).view(B, t_rest * K_tok, 1, half_d).to(dtype=dt)
        t1, t2 = tt[..., :half_d], tt[..., half_d:]
        if not inv:
            parts.append(torch.cat([t1 * ct - t2 * st, t1 * st + t2 * ct], dim=-1))
        else:
            parts.append(torch.cat([t1 * ct + t2 * st, -t1 * st + t2 * ct], dim=-1))
    return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]


def _apply_q_rope_pt(t: torch.Tensor, cos_q: torch.Tensor, sin_q: torch.Tensor, n_prefix: int, *, inv: bool = False) -> torch.Tensor:
    half_d = t.shape[-1] // 2
    dt = t.dtype
    pre = t[:, :n_prefix] if n_prefix > 0 else None
    p = t[:, n_prefix:] if n_prefix > 0 else t
    c4 = cos_q[: p.shape[1]].to(dtype=dt).view(1, p.shape[1], 1, half_d)
    s4 = sin_q[: p.shape[1]].to(dtype=dt).view(1, p.shape[1], 1, half_d)
    p1, p2 = p[..., :half_d], p[..., half_d:]
    if not inv:
        pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
    else:
        pr = torch.cat([p1 * c4 + p2 * s4, -p1 * s4 + p2 * c4], dim=-1)
    return torch.cat([pre, pr], dim=1) if pre is not None else pr


# =============================================================================
# 3. Isolated Custom Ops (`gen9_hr64_asymkv::s15_asymkv_topk_*` & `bf16_qkv_prep`)
# =============================================================================


@torch.library.custom_op("gen9_hr64_asymkv::s15_asymkv_topk_fp8_sdpa_fwd_v1", mutates_args=("amax_ring",))
def _s15_asymkv_topk_fp8_sdpa_fwd_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k_base: torch.Tensor,
    sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor,
    amax_ring: torch.Tensor,
    eps: float,
    sm_scale: float,
    n_prefix: int,
    l_base: int,
    hw: int,
    hr_q: float,
    hr_k: float,
    hr_v: float,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
    return_kv: bool,
    rotate_ring: bool,
    use_delayed_fast: bool,
    seed_ring_from_exact: bool,
    update_next: bool,
    need_bwd: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    out_dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    qc = q if (q.dtype == out_dtype and q.is_contiguous()) else q.to(dtype=out_dtype).contiguous()
    kc = k if (k.dtype == out_dtype and k.is_contiguous()) else k.to(dtype=out_dtype).contiguous()
    vc = v if (v.dtype == out_dtype and v.is_contiguous()) else v.to(dtype=out_dtype).contiguous()
    B, L_q, H, D = qc.shape
    _, L_kv, H_kv, _ = kc.shape
    if H != H_kv or D != 128:
        raise ValueError(f"S15b AsymKV-TopK requires H_Q==H_KV and D==128; got Q={qc.shape}, K={kc.shape}")
    half_d = D // 2
    dev = qc.device

    if B == 0 or L_q == 0 or L_kv == 0:
        o_e = _s15._alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dtype, out_bhld)
        st_e = torch.empty((B, H, L_q, 1), device=dev, dtype=torch.float32)
        if o_e.numel() > 0:
            o_e.zero_()
            st_e.zero_()
        q8_e = _s15._alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        k8_e = _s15._alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        v8_e = _s15._alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
        sc_e = torch.ones((4,), device=dev, dtype=torch.float32) if need_bwd else torch.empty((0,), device=dev, dtype=torch.float32)
        rq_e = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        rk_e = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        kr_e = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
        vr_e = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
        return o_e, st_e, q8_e, k8_e, v8_e, sc_e, rq_e, rk_e, kr_e, vr_e

    L_v0 = int(v0.shape[1]) if (has_v0 and v0.ndim == 4) else 0
    K_tok = int(topk_idx.shape[-1]) if topk_idx.ndim == 3 else 0
    has_topk = bool(use_rope and (L_kv > int(l_base)) and (K_tok > 0) and topk_idx.numel() > 0)

    v0c = (v0 if (v0.dtype == out_dtype and v0.is_contiguous()) else v0.to(dtype=out_dtype).contiguous()) if has_v0 else vc
    qwc = (q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()) if use_q_norm else qc
    kwc = (k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()) if use_k_norm else kc
    vlc = (v_logit if (v_logit.dtype == torch.float32 and v_logit.is_contiguous()) else v_logit.float().contiguous()) if (has_v0 and has_v_lam) else qc
    cq = (cos_q if (cos_q.dtype == torch.float32 and cos_q.is_contiguous()) else cos_q.float().contiguous()) if use_rope else qc
    sq = (sin_q if (sin_q.dtype == torch.float32 and sin_q.is_contiguous()) else sin_q.float().contiguous()) if use_rope else qc
    ckb = (cos_k_base if (cos_k_base.dtype == torch.float32 and cos_k_base.is_contiguous()) else cos_k_base.float().contiguous()) if use_rope else kc
    skb = (sin_k_base if (sin_k_base.dtype == torch.float32 and sin_k_base.is_contiguous()) else sin_k_base.float().contiguous()) if use_rope else kc
    tkc = topk_idx.contiguous() if has_topk else torch.zeros((B, 1, 1), device=dev, dtype=torch.long)

    rstd_q = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    rstd_k = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)

    if _HAS_TRITON and qc.is_cuda and is_cudnn_fp8_sdpa_available(dev):
        if rotate_ring and amax_ring.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS:
            # Rotate the delayed-dS row too on 5-row rings (mirrors `fa3d_fused_fp8_sdpa` `#935 P1-1`).
            n_rot_sites = (
                int(_s15.S15_RING_ROWS)
                if (hasattr(_s15, "_s15_ring_has_ds") and _s15._s15_ring_has_ds(amax_ring))
                else int(_s15.S15_RING_NUM_SITES)
            )
            _fast_launch(
                _s15._s15_rotate_amax_ring_kernel,
                (1,),
                ("s15_tk_rot", dev.index, n_rot_sites),
                amax_ring,
                NUM_SITES=n_rot_sites,
                num_warps=1,
            )

        h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
        h_groups = H // h_chunk
        block_l = 32
        block_hd = 64
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        grid = (n_tiles_q + n_tiles_kv, B * h_groups)

        if use_delayed_fast:
            q_fp8 = _s15._alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld)
            k_fp8 = _s15._alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
            v_fp8 = _s15._alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld)
            qkv_scales = torch.empty((4,), device=dev, dtype=torch.float32)
            store_k_bf = bool(return_kv)
            store_v_bf = bool(return_kv and has_v0)
            k_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype) if store_k_bf else torch.empty((0,), device=dev, dtype=out_dtype)
            v_ret = (
                torch.empty((B, L_kv, H, D), device=dev, dtype=out_dtype)
                if store_v_bf
                else (vc.clone() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype))
            )
            q_fp8_base = q_fp8 if out_bhld else q_fp8.transpose(1, 2)
            k_fp8_base = k_fp8 if out_bhld else k_fp8.transpose(1, 2)
            v_fp8_base = v_fp8 if out_bhld else v_fp8.transpose(1, 2)

            ckey = (
                "s15_tk_fwd_del", dev.index, H, h_chunk, half_d, float(eps),
                bool(use_q_norm), bool(use_k_norm), bool(use_rope), bool(has_topk),
                bool(has_v0), bool(has_v_lam), bool(out_bhld), store_k_bf, store_v_bf, bool(update_next),
            )
            _fast_launch(
                _s15_asymkv_topk_qkv_prep_fp8_delayed_kernel,
                grid,
                ckey,
                qc, kc, vc, v0c, qwc, kwc, vlc,
                cq, sq, ckb, skb, tkc, amax_ring,
                q_fp8_base, k_fp8_base, v_fp8_base, qkv_scales,
                rstd_q, rstd_k, k_ret, v_ret,
                tkc.stride(0), tkc.stride(1), tkc.stride(2),
                int(L_q), int(L_kv), int(l_base), int(L_v0), int(n_prefix), int(hw), max(1, K_tok), int(n_tiles_q),
                float(hr_q), float(hr_k), float(hr_v),
                H=H, H_CHUNK=h_chunk, HALF_D=half_d, eps=float(eps),
                USE_Q_NORM=bool(use_q_norm), USE_K_NORM=bool(use_k_norm), USE_ROPE=bool(use_rope),
                HAS_TOPK=bool(has_topk), HAS_V0=bool(has_v0), HAS_V_LAM=bool(has_v_lam),
                OUT_BHLD=bool(out_bhld), STORE_K_BF16=store_k_bf, STORE_V_BF16=store_v_bf,
                UPDATE_NEXT=bool(update_next), BLOCK_L=block_l, BLOCK_HD=block_hd,
                num_warps=8, num_stages=2,
            )
        else:
            q_bf = _s15._alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dtype, out_bhld)
            k_bf = _s15._alloc_bf_sdpa_tensor(B, H, L_kv, D, dev, out_dtype, out_bhld)
            v_bf = _s15._alloc_bf_sdpa_tensor(B, H, L_kv, D, dev, out_dtype, out_bhld)
            q_bf_base = q_bf if out_bhld else q_bf.transpose(1, 2)
            k_bf_base = k_bf if out_bhld else k_bf.transpose(1, 2)
            v_bf_base = v_bf if out_bhld else v_bf.transpose(1, 2)
            amax_i32 = torch.zeros((3,), device=dev, dtype=torch.int32)

            ckey_s0 = (
                "s15_tk_fwd_bf_amax", dev.index, H, h_chunk, half_d, float(eps),
                bool(use_q_norm), bool(use_k_norm), bool(use_rope), bool(has_topk),
                bool(has_v0), bool(has_v_lam), bool(out_bhld), True,
            )
            _fast_launch(
                _s15_asymkv_topk_qkv_prep_bf16_kernel,
                grid,
                ckey_s0,
                qc, kc, vc, v0c, qwc, kwc, vlc,
                cq, sq, ckb, skb, tkc,
                q_bf_base, k_bf_base, v_bf_base, rstd_q, rstd_k, amax_i32,
                tkc.stride(0), tkc.stride(1), tkc.stride(2),
                int(L_q), int(L_kv), int(l_base), int(L_v0), int(n_prefix), int(hw), max(1, K_tok), int(n_tiles_q),
                H=H, H_CHUNK=h_chunk, HALF_D=half_d, eps=float(eps),
                USE_Q_NORM=bool(use_q_norm), USE_K_NORM=bool(use_k_norm), USE_ROPE=bool(use_rope),
                HAS_TOPK=bool(has_topk), HAS_V0=bool(has_v0), HAS_V_LAM=bool(has_v_lam),
                OUT_BHLD=bool(out_bhld), COMPUTE_AMAX=True, BLOCK_L=block_l, BLOCK_HD=block_hd,
                num_warps=8, num_stages=2,
            )

            q_src, q_dst, q_fp8 = _flat_and_fp8_out(q_bf)
            k_src, k_dst, k_fp8 = _flat_and_fp8_out(k_bf)
            v_src, v_dst, v_fp8 = _flat_and_fp8_out(v_bf)
            qkv_scales = torch.empty((4,), device=dev, dtype=torch.float32)
            N_q, N_kv = int(q_src.numel()), int(k_src.numel())
            n_b = min(_ceil_div(max(N_q, N_kv), 8192), 256)
            _fp8_qkv_scale_cast_kernel[(n_b, 3)](
                q_src, k_src, v_src, amax_i32, q_dst, k_dst, v_dst, qkv_scales, N_q, N_kv, BLOCK=8192, num_warps=8
            )
            if seed_ring_from_exact and amax_ring.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS:
                _s15._s15_seed_ring_from_qkv_scales_kernel[(1,)](qkv_scales, amax_ring, num_warps=1)

            if return_kv:
                k_ret = k_bf.transpose(1, 2).contiguous() if out_bhld else k_bf.transpose(1, 2)
                v_ret = v_bf.transpose(1, 2).contiguous() if out_bhld else v_bf.transpose(1, 2)
            else:
                k_ret = torch.empty((0,), device=dev, dtype=out_dtype)
                v_ret = torch.empty((0,), device=dev, dtype=out_dtype)
            del q_bf, k_bf, v_bf, amax_i32

        o, stats = _s15._s15_cudnn_fp8_exec_fwd(q_fp8, k_fp8, v_fp8, qkv_scales, float(sm_scale), out_dtype)
        if not need_bwd:
            return (
                o, stats,
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=dev, dtype=torch.float32),
                rstd_q, rstd_k, k_ret, v_ret,
            )
        return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret

    # Pure PyTorch fallback (CPU / non-Blackwell unit tests)
    if rotate_ring and amax_ring.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS:
        _s15._s15_rotate_amax_ring_v1(amax_ring)
    qf = qc.float()
    if use_q_norm:
        rstd_q = torch.rsqrt(qf.square().mean(dim=-1) + float(eps)).reshape(B * L_q, H)
        qf = qf * rstd_q.view(B, L_q, H, 1) * q_norm_w.float().view(1, 1, 1, D)
    kf = kc.float()
    if use_k_norm:
        rstd_k = torch.rsqrt(kf.square().mean(dim=-1) + float(eps)).reshape(B * L_kv, H)
        kf = kf * rstd_k.view(B, L_kv, H, 1) * k_norm_w.float().view(1, 1, 1, D)
    if use_rope:
        qf = _apply_q_rope_pt(qf, cq, sq, int(n_prefix), inv=False)
        kf = _apply_hybrid_k_rope_pt(kf, cq, sq, ckb, skb, topk_idx, int(n_prefix), int(l_base), int(hw), inv=False)
    vf = vc.float()
    if has_v0 and L_v0 > 0:
        lam = torch.sigmoid(vlc).view(1, 1, H, 1) if has_v_lam else 0.5
        if L_v0 == L_kv:
            vf = (1.0 - lam) * vf + lam * v0c.float()
        else:
            vf = torch.cat([(1.0 - lam) * vf[:, :L_v0] + lam * v0c.float(), vf[:, L_v0:]], dim=1)
    q_sd = qf.to(dtype=out_dtype).transpose(1, 2)
    k_sd = kf.to(dtype=out_dtype).transpose(1, 2)
    v_sd = vf.to(dtype=out_dtype).transpose(1, 2)
    if out_bhld:
        q_sd, k_sd, v_sd = q_sd.contiguous(), k_sd.contiguous(), v_sd.contiguous()
    o = F.scaled_dot_product_attention(q_sd, k_sd, v_sd, scale=float(sm_scale))
    if not out_bhld:
        o = o.transpose(1, 2).contiguous().transpose(1, 2)
    stats = torch.zeros((B, H, L_q, 1), device=dev, dtype=torch.float32)
    k_ret = kf.to(dtype=out_dtype).contiguous() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
    v_ret = vf.to(dtype=out_dtype).contiguous() if return_kv else torch.empty((0,), device=dev, dtype=out_dtype)
    if not need_bwd:
        return (
            o, stats,
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float32),
            rstd_q, rstd_k, k_ret, v_ret,
        )
    return (
        o, stats,
        _s15._alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld),
        _s15._alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld),
        _s15._alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld),
        torch.ones((4,), device=dev, dtype=torch.float32),
        rstd_q, rstd_k, k_ret, v_ret,
    )


@_s15_asymkv_topk_fp8_sdpa_fwd_v1.register_fake
def _(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k_base: torch.Tensor, sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor, amax_ring: torch.Tensor,
    eps: float, sm_scale: float, n_prefix: int, l_base: int, hw: int,
    hr_q: float, hr_k: float, hr_v: float,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    out_bhld: bool, return_kv: bool, rotate_ring: bool, use_delayed_fast: bool,
    seed_ring_from_exact: bool, update_next: bool, need_bwd: bool,
):
    B, L_q, H, D = q.shape
    L_kv = k.shape[1]
    dev = q.device
    out_dt = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    o = _s15._alloc_bf_sdpa_tensor(B, H, L_q, D, dev, out_dt, out_bhld)
    stats = torch.empty((B, H, L_q, 1), device=dev, dtype=torch.float32)
    rstd_q = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    rstd_k = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    k_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt) if return_kv else torch.empty((0,), device=dev, dtype=out_dt)
    v_ret = torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt) if return_kv else torch.empty((0,), device=dev, dtype=out_dt)
    if not need_bwd:
        return (
            o, stats,
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float32),
            rstd_q, rstd_k, k_ret, v_ret,
        )
    return (
        o, stats,
        _s15._alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld),
        _s15._alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld),
        _s15._alloc_fp8_sdpa_tensor(B, H, L_kv, D, dev, out_bhld),
        torch.empty((4,), device=dev, dtype=torch.float32),
        rstd_q, rstd_k, k_ret, v_ret,
    )


def _run_prep_bwd_triton(
    *,
    qc: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, v0c: torch.Tensor,
    qwc: torch.Tensor, kwc: torch.Tensor, vlc: torch.Tensor,
    rq: torch.Tensor, rk: torch.Tensor,
    cq: torch.Tensor, sq: torch.Tensor, ckb: torch.Tensor, skb: torch.Tensor, tkc: torch.Tensor,
    dqo: torch.Tensor, dko: torch.Tensor, dvo: torch.Tensor,
    n_prefix: int, l_base: int, hw: int, K_tok: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_topk: bool, has_v0: bool, has_v_lam: bool,
    allow_inplace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L_q, H, D = qc.shape
    L_kv = int(kc.shape[1])
    L_v0 = int(v0c.shape[1]) if (has_v0 and v0c.ndim == 4) else 0
    half_d = D // 2
    dev = qc.device
    out_dtype = qc.dtype

    dq_in = dqo if (allow_inplace and dqo.is_contiguous()) else torch.empty_like(qc)
    dk_in = dko if (allow_inplace and dko.is_contiguous()) else torch.empty_like(kc)
    skip_v = not bool(has_v0)
    if skip_v:
        dv_in = (dvo if allow_inplace else dvo.clone()) if dvo.is_contiguous() else dvo.contiguous()
        dv0 = torch.empty((0,), device=dev, dtype=out_dtype)
    else:
        dv_in = dvo if (allow_inplace and dvo.is_contiguous()) else torch.empty_like(vc)
        dv0 = torch.empty_like(v0c)

    h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
    h_groups = H // h_chunk
    n_bhc = B * h_groups
    block_l = 32
    block_hd = max(16, 1 << (half_d - 1).bit_length())
    n_tiles_q = _ceil_div(L_q, block_l)
    n_tiles_kv = _ceil_div(L_kv, block_l)
    n_ctas_q = min(n_tiles_q, max(1, _ceil_div(1024, n_bhc)))
    n_ctas_kv = min(n_tiles_kv, max(1, _ceil_div(512, n_bhc)))

    n_rows_q = n_bhc * n_ctas_q
    n_rows_k = n_bhc * n_ctas_kv
    n_rows_v = B * n_ctas_kv
    dqw_part = torch.empty((n_rows_q, D), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dkw_part = torch.empty((n_rows_k, D), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dvlam_part = torch.empty((n_rows_v, H), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)

    ckey = (
        "s15_tk_bwd_prep", dev.index, H, h_chunk, half_d, block_hd,
        bool(use_q_norm), bool(use_k_norm), bool(use_rope), bool(has_topk),
        bool(has_v0), bool(has_v_lam), bool(skip_v),
    )
    _fast_launch(
        _s15_asymkv_topk_qkv_prep_bwd_kernel,
        (n_ctas_q + n_ctas_kv, n_bhc),
        ckey,
        qc, kc, vc, v0c, qwc, kwc, vlc, rq, rk,
        cq, sq, ckb, skb, tkc,
        dqo, dko, dvo,
        dq_in, dk_in, dv_in, dv0,
        dqw_part, dkw_part, dvlam_part,
        dqo.stride(0), dqo.stride(1), dqo.stride(2),
        dko.stride(0), dko.stride(1), dko.stride(2),
        dvo.stride(0), dvo.stride(1), dvo.stride(2),
        tkc.stride(0), tkc.stride(1), tkc.stride(2),
        int(L_q), int(L_kv), int(l_base), int(L_v0), int(n_prefix), int(hw), max(1, K_tok),
        int(n_tiles_q), int(n_tiles_kv), int(n_ctas_q), int(n_ctas_kv),
        H=H, H_CHUNK=h_chunk, HALF_D=half_d,
        USE_Q_NORM=bool(use_q_norm), USE_K_NORM=bool(use_k_norm), USE_ROPE=bool(use_rope),
        HAS_TOPK=bool(has_topk), HAS_V0=bool(has_v0), HAS_V_LAM=bool(has_v_lam), SKIP_V=bool(skip_v),
        BLOCK_L=block_l, BLOCK_HD=block_hd, num_warps=8, num_stages=2,
    )

    dqw = torch.empty((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dkw = torch.empty((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
    dv_lam = torch.empty((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
    if use_q_norm or use_k_norm or (has_v0 and has_v_lam):
        if (D & (D - 1)) == 0:
            block_h = max(16, 1 << (H - 1).bit_length())
            block_r = 32
            ck_red = (
                "s15_tk_red_bwd", dev.index, D, H, block_h, block_r,
                bool(use_q_norm), bool(use_k_norm), bool(has_v0 and has_v_lam),
            )
            _fast_launch(
                _s15._s15_reduce_bwd_parts_kernel,
                (3,),
                ck_red,
                dqw_part, dkw_part, dvlam_part, dqw, dkw, dv_lam, int(n_rows_q), int(n_rows_k), int(n_rows_v),
                D=D, H=H, BLOCK_H=block_h, BLOCK_R=block_r,
                USE_Q_NORM=bool(use_q_norm), USE_K_NORM=bool(use_k_norm),
                HAS_V_LAM=bool(has_v0 and has_v_lam), num_warps=8,
            )
        else:
            if use_q_norm:
                dqw = dqw_part.sum(dim=0)
            if use_k_norm:
                dkw = dkw_part.sum(dim=0)
            if has_v0 and has_v_lam:
                dv_lam = dvlam_part.sum(dim=0)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


@torch.library.custom_op("gen9_hr64_asymkv::s15_asymkv_topk_fp8_sdpa_bwd_v1", mutates_args=("amax_ring",))
def _s15_asymkv_topk_fp8_sdpa_bwd_v1(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k_base: torch.Tensor,
    sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    amax_ring: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
    hr_do: float,
    n_prefix: int,
    l_base: int,
    hw: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    has_dk_ext: bool,
    has_dv_ext: bool,
    use_delayed_do: bool,
    seed_do_ring: bool,
    update_next_do: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out_dtype = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    B, L_q, H, D = q_in.shape
    L_kv = int(k_in.shape[1])
    L_v0 = int(v0.shape[1]) if (has_v0 and v0.ndim == 4) else 0
    dev = q_in.device

    if B == 0 or L_q == 0 or L_kv == 0:
        dq_in = torch.zeros((B, L_q, H, D), device=dev, dtype=out_dtype)
        dk_in = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv_in = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv0 = torch.zeros((B, L_v0, H, D), device=dev, dtype=out_dtype) if has_v0 else torch.empty((0,), device=dev, dtype=out_dtype)
        dqw = torch.zeros((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw = torch.zeros((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dv_lam = torch.zeros((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    K_tok = int(topk_idx.shape[-1]) if topk_idx.ndim == 3 else 0
    has_topk = bool(use_rope and (L_kv > int(l_base)) and (K_tok > 0) and topk_idx.numel() > 0)

    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o_c = o.to(dtype=out_dtype) if o.dtype != out_dtype else o
    if o_c.stride() != q_fp8.stride():
        o_c = o_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else o_c.contiguous()
    do_c = do.to(dtype=out_dtype) if do.dtype != out_dtype else do
    qkv_sc = qkv_scales.contiguous()
    stats_c = stats.contiguous()
    sm_ds_coef = float(sm_scale) * float(ds_scale_coef)
    # Mirror `fa3d_fused_fp8_sdpa` delayed observed-dS state (ring row `S15_SITE_DS`) when the S15 module has it;
    # legacy 4-row rings / older modules keep the stateless `sm_scale * ds_scale_coef` heuristic.
    ds_kernels_new = hasattr(_s15, "_s15_ring_has_ds")
    has_ds = bool(ds_kernels_new and _s15._s15_ring_has_ds(amax_ring))
    if ds_kernels_new:
        sm_ds_coef = abs(float(sm_scale)) * float(ds_scale_coef)
        ds_tail: tuple[Any, ...] = (float(_s15.S15_DS_HEADROOM), sm_ds_coef / 64.0, 0.5 * float(D) * abs(float(sm_scale)))
        ds_kw: dict[str, Any] = {"HAS_DS": has_ds}
    else:
        ds_tail = ()
        ds_kw = {}

    if _HAS_TRITON and q_in.is_cuda and is_cudnn_fp8_sdpa_available(dev):
        if use_delayed_do:
            do_fp8 = _s15._alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld=(not q_is_blhd))
            bwd_scales = torch.empty((3,), device=dev, dtype=torch.float32)
            if do_c.stride() == q_fp8.stride():
                do_src = (do_c.transpose(1, 2) if q_is_blhd else do_c).reshape(-1)
                do_dst = (do_fp8.transpose(1, 2) if q_is_blhd else do_fp8).reshape(-1)
                N_do = int(do_src.numel())
                BLOCK_DO = 8192
                n_b_do = min(_ceil_div(N_do, BLOCK_DO), 320)
                _fast_launch(
                    _s15._s15_fp8_do_delayed_quant_kernel,
                    (n_b_do,),
                    ("s15_tk_do_del", dev.index, bool(update_next_do), has_ds),
                    do_src, amax_ring, qkv_sc, do_dst, bwd_scales, N_do, float(hr_do), sm_ds_coef, *ds_tail,
                    UPDATE_NEXT=bool(update_next_do), BLOCK=BLOCK_DO, num_warps=8, **ds_kw,
                )
            elif do_c.stride(-1) == 1 and D in (64, 128, 256):
                src_sb, src_sh, src_sl, _ = do_c.stride()
                dst_sb, dst_sh, dst_sl, _ = do_fp8.stride()
                BLOCK_L = 32
                n_tiles_l = _ceil_div(L_q, BLOCK_L)
                n_progs_do = min(B * H * n_tiles_l, 512)
                _fast_launch(
                    _s15._s15_fp8_do_delayed_quant_strided_kernel,
                    (n_progs_do,),
                    ("s15_tk_do_strided", dev.index, D, bool(update_next_do), has_ds),
                    do_c, amax_ring, qkv_sc, do_fp8, bwd_scales,
                    src_sb, src_sh, src_sl, dst_sb, dst_sh, dst_sl,
                    B, H, L_q, n_tiles_l, float(hr_do), sm_ds_coef, *ds_tail,
                    D=D, BLOCK_L=BLOCK_L, UPDATE_NEXT=bool(update_next_do), num_warps=4, **ds_kw,
                )
            else:
                do_m = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()
                do_src = (do_m.transpose(1, 2) if q_is_blhd else do_m).reshape(-1)
                do_dst = (do_fp8.transpose(1, 2) if q_is_blhd else do_fp8).reshape(-1)
                N_do = int(do_src.numel())
                BLOCK_DO = 8192
                n_b_do = min(_ceil_div(N_do, BLOCK_DO), 320)
                _fast_launch(
                    _s15._s15_fp8_do_delayed_quant_kernel,
                    (n_b_do,),
                    ("s15_tk_do_del", dev.index, bool(update_next_do), has_ds),
                    do_src, amax_ring, qkv_sc, do_dst, bwd_scales, N_do, float(hr_do), sm_ds_coef, *ds_tail,
                    UPDATE_NEXT=bool(update_next_do), BLOCK=BLOCK_DO, num_warps=8, **ds_kw,
                )
        else:
            if do_c.stride() != q_fp8.stride():
                do_c = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()
            do_fp8, bwd_scales = _s15._quantize_do_fp8_fused(do_c, qkv_sc.narrow(0, 3, 1), sm_ds_coef)
            if seed_do_ring and amax_ring.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS:
                _s15._s15_seed_ring_from_do_scales_kernel[(1,)](bwd_scales, amax_ring, num_warps=1)

        if has_ds:
            ds_amax = torch.empty((4,), device=dev, dtype=torch.float32)
            dq_sdpa, dk_sdpa, dv_sdpa = _s15._s15_cudnn_fp8_exec_bwd(
                q_fp8, k_fp8, v_fp8, o_c, do_fp8, stats_c, qkv_sc, bwd_scales, float(sm_scale), out_dtype,
                amax_out=ds_amax,
            )
            # Record the observed dS coefficient for the next step's delayed `scale_dP` (fa3d `#935 P1-1`).
            _fast_launch(
                _s15._s15_ds_observe_kernel, (1,), ("s15_tk_ds_obs", dev.index),
                ds_amax, bwd_scales, qkv_sc, amax_ring, num_warps=1,
            )
        else:
            dq_sdpa, dk_sdpa, dv_sdpa = _s15._s15_cudnn_fp8_exec_bwd(
                q_fp8, k_fp8, v_fp8, o_c, do_fp8, stats_c, qkv_sc, bwd_scales, float(sm_scale), out_dtype
            )
        del do_fp8, bwd_scales

        dq_blhd = dq_sdpa.transpose(1, 2)
        dk_blhd = dk_sdpa.transpose(1, 2)
        dv_blhd = dv_sdpa.transpose(1, 2)
        if has_dk_ext:
            dk_blhd.add_(dk_ext.to(dtype=out_dtype) if dk_ext.dtype != out_dtype else dk_ext)
        if has_dv_ext:
            dv_blhd.add_(dv_ext.to(dtype=out_dtype) if dv_ext.dtype != out_dtype else dv_ext)

        qc = q_in if (q_in.dtype == out_dtype and q_in.is_contiguous()) else q_in.to(dtype=out_dtype).contiguous()
        kc = k_in if (k_in.dtype == out_dtype and k_in.is_contiguous()) else k_in.to(dtype=out_dtype).contiguous()
        vc = (v_in if (v_in.dtype == out_dtype and v_in.is_contiguous()) else v_in.to(dtype=out_dtype).contiguous()) if has_v0 else kc
        v0c = (v0 if (v0.dtype == out_dtype and v0.is_contiguous()) else v0.to(dtype=out_dtype).contiguous()) if has_v0 else kc
        qwc = (q_norm_w if q_norm_w.is_contiguous() else q_norm_w.contiguous()) if use_q_norm else qc
        kwc = (k_norm_w if k_norm_w.is_contiguous() else k_norm_w.contiguous()) if use_k_norm else kc
        vlc = (v_logit if (v_logit.dtype == torch.float32 and v_logit.is_contiguous()) else v_logit.float().contiguous()) if (has_v0 and has_v_lam) else qc
        rq = (rstd_q if (rstd_q.dtype == torch.float32 and rstd_q.is_contiguous()) else rstd_q.float().contiguous()) if use_q_norm else qc
        rk = (rstd_k if (rstd_k.dtype == torch.float32 and rstd_k.is_contiguous()) else rstd_k.float().contiguous()) if use_k_norm else kc
        cq = (cos_q if (cos_q.dtype == torch.float32 and cos_q.is_contiguous()) else cos_q.float().contiguous()) if use_rope else qc
        sq = (sin_q if (sin_q.dtype == torch.float32 and sin_q.is_contiguous()) else sin_q.float().contiguous()) if use_rope else qc
        ckb = (cos_k_base if (cos_k_base.dtype == torch.float32 and cos_k_base.is_contiguous()) else cos_k_base.float().contiguous()) if use_rope else kc
        skb = (sin_k_base if (sin_k_base.dtype == torch.float32 and sin_k_base.is_contiguous()) else sin_k_base.float().contiguous()) if use_rope else kc
        tkc = topk_idx.contiguous() if has_topk else torch.zeros((B, 1, 1), device=dev, dtype=torch.long)
        dqo = dq_blhd if dq_blhd.stride(-1) == 1 else dq_blhd.contiguous()
        dko = dk_blhd if dk_blhd.stride(-1) == 1 else dk_blhd.contiguous()
        dvo = dv_blhd if dv_blhd.stride(-1) == 1 else dv_blhd.contiguous()

        return _run_prep_bwd_triton(
            qc=qc, kc=kc, vc=vc, v0c=v0c, qwc=qwc, kwc=kwc, vlc=vlc, rq=rq, rk=rk,
            cq=cq, sq=sq, ckb=ckb, skb=skb, tkc=tkc, dqo=dqo, dko=dko, dvo=dvo,
            n_prefix=int(n_prefix), l_base=int(l_base), hw=int(hw), K_tok=K_tok,
            use_q_norm=use_q_norm, use_k_norm=use_k_norm, use_rope=use_rope,
            has_topk=has_topk, has_v0=has_v0, has_v_lam=has_v_lam, allow_inplace=True,
        )

    # Pure analytical PyTorch fallback (CPU / non-Blackwell unit tests)
    qt, kt, vt = q_in.float(), k_in.float(), v_in.float()
    xh_q = qt * rstd_q.float().view(B, L_q, H, 1) if use_q_norm else qt
    qf = xh_q * q_norm_w.float().view(1, 1, 1, D) if use_q_norm else qt
    xh_k = kt * rstd_k.float().view(B, L_kv, H, 1) if use_k_norm else kt
    kf = xh_k * k_norm_w.float().view(1, 1, 1, D) if use_k_norm else kt
    if use_rope:
        qf = _apply_q_rope_pt(qf, cos_q, sin_q, int(n_prefix), inv=False)
        kf = _apply_hybrid_k_rope_pt(kf, cos_q, sin_q, cos_k_base, sin_k_base, topk_idx, int(n_prefix), int(l_base), int(hw), inv=False)
    if has_v0 and L_v0 > 0:
        lam = torch.sigmoid(v_logit.float()).view(1, 1, H, 1) if has_v_lam else 0.5
        vf = ((1.0 - lam) * vt + lam * v0.float()) if L_v0 == L_kv else torch.cat([(1.0 - lam) * vt[:, :L_v0] + lam * v0.float(), vt[:, L_v0:]], dim=1)
    else:
        lam = 0.5
        vf = vt

    Q_b, K_b, V_b = qf.transpose(1, 2), kf.transpose(1, 2), vf.transpose(1, 2)
    S_b = torch.matmul(Q_b, K_b.transpose(-1, -2)) * float(sm_scale)
    P_b = torch.softmax(S_b, dim=-1)
    O_b = torch.matmul(P_b, V_b)
    dO_b = do.float()
    dV_b = torch.matmul(P_b.transpose(-1, -2), dO_b)
    dP_b = torch.matmul(dO_b, V_b.transpose(-1, -2))
    D_s = (dO_b * O_b).sum(dim=-1, keepdim=True)
    dS_b = P_b * (dP_b - D_s) * float(sm_scale)
    dQ_b = torch.matmul(dS_b, K_b)
    dK_b = torch.matmul(dS_b.transpose(-1, -2), Q_b)

    dq_y = dQ_b.transpose(1, 2)
    dk_y = dK_b.transpose(1, 2) + (dk_ext.float() if has_dk_ext else 0.0)
    dv_y = dV_b.transpose(1, 2) + (dv_ext.float() if has_dv_ext else 0.0)
    if use_rope:
        dq_n = _apply_q_rope_pt(dq_y, cos_q, sin_q, int(n_prefix), inv=True)
        dk_n = _apply_hybrid_k_rope_pt(dk_y, cos_q, sin_q, cos_k_base, sin_k_base, topk_idx, int(n_prefix), int(l_base), int(hw), inv=True)
    else:
        dq_n, dk_n = dq_y, dk_y

    if use_q_norm:
        dqw = (dq_n * xh_q).sum(dim=(0, 1, 2))
        u_q = dq_n * q_norm_w.float().view(1, 1, 1, D)
        c_q = (u_q * xh_q).mean(dim=-1, keepdim=True)
        dq_in = (rstd_q.float().view(B, L_q, H, 1) * (u_q - xh_q * c_q)).to(dtype=out_dtype)
    else:
        dqw = torch.empty((0,), device=dev, dtype=torch.float32)
        dq_in = dq_n.to(dtype=out_dtype)

    if use_k_norm:
        dkw = (dk_n * xh_k).sum(dim=(0, 1, 2))
        u_k = dk_n * k_norm_w.float().view(1, 1, 1, D)
        c_k = (u_k * xh_k).mean(dim=-1, keepdim=True)
        dk_in = (rstd_k.float().view(B, L_kv, H, 1) * (u_k - xh_k * c_k)).to(dtype=out_dtype)
    else:
        dkw = torch.empty((0,), device=dev, dtype=torch.float32)
        dk_in = dk_n.to(dtype=out_dtype)

    if has_v0 and L_v0 > 0:
        dv_in_pre = (1.0 - lam) * dv_y[:, :L_v0]
        dv_in = (dv_in_pre if L_v0 == L_kv else torch.cat([dv_in_pre, dv_y[:, L_v0:]], dim=1)).to(dtype=out_dtype)
        dv0 = (lam * dv_y[:, :L_v0]).to(dtype=out_dtype)
        if has_v_lam:
            lam_1d = torch.sigmoid(v_logit.float())
            dv_lam = (dv_y[:, :L_v0] * (v0.float() - vt[:, :L_v0])).sum(dim=(0, 1, 3)) * lam_1d * (1.0 - lam_1d)
        else:
            dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    else:
        dv_in = dv_y.to(dtype=out_dtype)
        dv0 = torch.empty((0,), device=dev, dtype=out_dtype)
        dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


@_s15_asymkv_topk_fp8_sdpa_bwd_v1.register_fake
def _(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k_base: torch.Tensor, sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor, q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, amax_ring: torch.Tensor,
    sm_scale: float, ds_scale_coef: float, hr_do: float, n_prefix: int, l_base: int, hw: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool, use_delayed_do: bool, seed_do_ring: bool, update_next_do: bool,
):
    B, L_q, H, D = q_in.shape
    L_kv = k_in.shape[1]
    L_v0 = v0.shape[1] if (has_v0 and v0.ndim == 4) else 0
    dev = q_in.device
    out_dt = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    return (
        torch.empty((B, L_q, H, D), device=dev, dtype=out_dt),
        torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt),
        torch.empty((B, L_kv, H, D), device=dev, dtype=out_dt),
        torch.empty((B, L_v0, H, D), device=dev, dtype=out_dt) if has_v0 else torch.empty((0,), device=dev, dtype=out_dt),
        torch.empty((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32),
        torch.empty((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32),
        torch.empty((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32),
    )


# --- 1-Pass Fused BF16/FP32 QKV-Prep Custom Op (`384²`, BF16 Cooldown, Eval!) ---


@torch.library.custom_op("gen9_hr64_asymkv::asymkv_topk_bf16_qkv_prep_fwd_v1", mutates_args=())
def _asymkv_topk_bf16_qkv_prep_fwd_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k_base: torch.Tensor,
    sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor,
    eps: float,
    n_prefix: int,
    l_base: int,
    hw: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L_q, H, D = q.shape
    L_kv = int(k.shape[1])
    L_v0 = int(v0.shape[1]) if (has_v0 and v0.ndim == 4) else 0
    dev = q.device
    dt = q.dtype

    if B == 0 or L_q == 0 or L_kv == 0:
        return (
            torch.empty((B, H, L_q, D), device=dev, dtype=dt),
            torch.empty((B, H, L_kv, D), device=dev, dtype=dt),
            torch.empty((B, H, L_kv, D), device=dev, dtype=dt),
            torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32),
        )

    K_tok = int(topk_idx.shape[-1]) if topk_idx.ndim == 3 else 0
    has_topk = bool(use_rope and (L_kv > int(l_base)) and (K_tok > 0) and topk_idx.numel() > 0)

    if _HAS_TRITON and q.is_cuda and dt in (torch.bfloat16, torch.float16, torch.float32) and (D % 2 == 0) and (D <= 256) and (H == int(k.shape[2])):
        qc = q.contiguous()
        kc = k.to(dtype=dt).contiguous() if k.dtype != dt else k.contiguous()
        vc = v.to(dtype=dt).contiguous() if v.dtype != dt else v.contiguous()
        v0c = (v0.to(dtype=dt).contiguous() if v0.dtype != dt else v0.contiguous()) if has_v0 else vc
        qwc = q_norm_w.contiguous() if use_q_norm else qc
        kwc = k_norm_w.contiguous() if use_k_norm else kc
        vlc = v_logit.float().contiguous() if (has_v0 and has_v_lam) else qc
        cq = cos_q.float().contiguous() if use_rope else qc
        sq = sin_q.float().contiguous() if use_rope else qc
        ckb = cos_k_base.float().contiguous() if use_rope else kc
        skb = sin_k_base.float().contiguous() if use_rope else kc
        tkc = topk_idx.contiguous() if has_topk else torch.zeros((B, 1, 1), device=dev, dtype=torch.long)

        q_out = torch.empty((B, H, L_q, D), device=dev, dtype=dt)
        k_out = torch.empty((B, H, L_kv, D), device=dev, dtype=dt)
        v_out = torch.empty((B, H, L_kv, D), device=dev, dtype=dt)
        rstd_q = torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        rstd_k = torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dummy_amax = torch.empty((1,), device=dev, dtype=torch.int32)

        half_d = D // 2
        h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
        block_l = 32
        block_hd = max(16, 1 << (half_d - 1).bit_length())
        n_tiles_q = _ceil_div(L_q, block_l)
        n_tiles_kv = _ceil_div(L_kv, block_l)
        ckey = (
            "tk_bf_prep_fwd", dev.index, H, h_chunk, half_d, block_hd, float(eps),
            bool(use_q_norm), bool(use_k_norm), bool(use_rope), bool(has_topk), bool(has_v0), bool(has_v_lam),
        )
        _fast_launch(
            _s15_asymkv_topk_qkv_prep_bf16_kernel,
            (n_tiles_q + n_tiles_kv, B * (H // h_chunk)),
            ckey,
            qc, kc, vc, v0c, qwc, kwc, vlc,
            cq, sq, ckb, skb, tkc,
            q_out, k_out, v_out, rstd_q, rstd_k, dummy_amax,
            tkc.stride(0), tkc.stride(1), tkc.stride(2),
            int(L_q), int(L_kv), int(l_base), int(L_v0), int(n_prefix), int(hw), max(1, K_tok), int(n_tiles_q),
            H=H, H_CHUNK=h_chunk, HALF_D=half_d, eps=float(eps),
            USE_Q_NORM=bool(use_q_norm), USE_K_NORM=bool(use_k_norm), USE_ROPE=bool(use_rope),
            HAS_TOPK=bool(has_topk), HAS_V0=bool(has_v0), HAS_V_LAM=bool(has_v_lam),
            OUT_BHLD=True, COMPUTE_AMAX=False, BLOCK_L=block_l, BLOCK_HD=block_hd,
            num_warps=8, num_stages=2,
        )
        return q_out, k_out, v_out, rstd_q, rstd_k

    # Exact PyTorch fallback (CPU / FP64 gradcheck!)
    work_dt = torch.float64 if dt == torch.float64 else torch.float32
    qf, kf, vf = q.to(dtype=work_dt), k.to(dtype=work_dt), v.to(dtype=work_dt)
    if use_q_norm:
        rq_w = torch.rsqrt(qf.square().mean(dim=-1) + float(eps))
        qf = qf * rq_w.unsqueeze(-1) * q_norm_w.to(dtype=work_dt).view(1, 1, 1, D)
        rstd_q = rq_w.reshape(B * L_q, H).to(dtype=torch.float32)
    else:
        rstd_q = torch.empty((0,), device=dev, dtype=torch.float32)
    if use_k_norm:
        rk_w = torch.rsqrt(kf.square().mean(dim=-1) + float(eps))
        kf = kf * rk_w.unsqueeze(-1) * k_norm_w.to(dtype=work_dt).view(1, 1, 1, D)
        rstd_k = rk_w.reshape(B * L_kv, H).to(dtype=torch.float32)
    else:
        rstd_k = torch.empty((0,), device=dev, dtype=torch.float32)
    if use_rope:
        qf = _apply_q_rope_pt(qf, cos_q, sin_q, int(n_prefix), inv=False)
        kf = _apply_hybrid_k_rope_pt(kf, cos_q, sin_q, cos_k_base, sin_k_base, topk_idx, int(n_prefix), int(l_base), int(hw), inv=False)
    if has_v0 and L_v0 > 0:
        lam = torch.sigmoid(v_logit.to(dtype=work_dt)).view(1, 1, -1, 1) if has_v_lam else 0.5
        v0f = v0.to(dtype=work_dt)
        vf = ((1.0 - lam) * vf + lam * v0f) if L_v0 == L_kv else torch.cat([(1.0 - lam) * vf[:, :L_v0] + lam * v0f, vf[:, L_v0:]], dim=1)
    return (
        qf.to(dtype=dt).transpose(1, 2).contiguous(),
        kf.to(dtype=dt).transpose(1, 2).contiguous(),
        vf.to(dtype=dt).transpose(1, 2).contiguous(),
        rstd_q,
        rstd_k,
    )


@_asymkv_topk_bf16_qkv_prep_fwd_v1.register_fake
def _(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k_base: torch.Tensor, sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor, eps: float, n_prefix: int, l_base: int, hw: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
):
    B, L_q, H, D = q.shape
    L_kv = k.shape[1]
    dev = q.device
    dt = q.dtype
    return (
        torch.empty((B, H, L_q, D), device=dev, dtype=dt),
        torch.empty((B, H, L_kv, D), device=dev, dtype=dt),
        torch.empty((B, H, L_kv, D), device=dev, dtype=dt),
        torch.empty((B * L_q, H), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32),
        torch.empty((B * L_kv, H), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32),
    )


@torch.library.custom_op("gen9_hr64_asymkv::asymkv_topk_bf16_qkv_prep_bwd_v1", mutates_args=())
def _asymkv_topk_bf16_qkv_prep_bwd_v1(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k_base: torch.Tensor,
    sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor,
    dq_bhld: torch.Tensor,
    dk_bhld: torch.Tensor,
    dv_bhld: torch.Tensor,
    eps: float,
    n_prefix: int,
    l_base: int,
    hw: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L_q, H, D = q_in.shape
    L_kv = int(k_in.shape[1])
    L_v0 = int(v0.shape[1]) if (has_v0 and v0.ndim == 4) else 0
    dev = q_in.device
    dt = q_in.dtype

    if B == 0 or L_q == 0 or L_kv == 0:
        return (
            torch.zeros((B, L_q, H, D), device=dev, dtype=dt),
            torch.zeros((B, L_kv, H, D), device=dev, dtype=dt),
            torch.zeros((B, L_kv, H, D), device=dev, dtype=dt),
            torch.zeros((B, L_v0, H, D), device=dev, dtype=dt) if has_v0 else torch.empty((0,), device=dev, dtype=dt),
            torch.zeros((D,), device=dev, dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32),
            torch.zeros((D,), device=dev, dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32),
            torch.zeros((H,), device=dev, dtype=v_logit.dtype) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32),
        )

    K_tok = int(topk_idx.shape[-1]) if topk_idx.ndim == 3 else 0
    has_topk = bool(use_rope and (L_kv > int(l_base)) and (K_tok > 0) and topk_idx.numel() > 0)

    if _HAS_TRITON and q_in.is_cuda and dt in (torch.bfloat16, torch.float16, torch.float32) and (D % 2 == 0) and (D <= 256) and (H == int(k_in.shape[2])):
        qc = q_in.contiguous()
        kc = k_in.to(dtype=dt).contiguous() if k_in.dtype != dt else k_in.contiguous()
        vc = (v_in.to(dtype=dt).contiguous() if v_in.dtype != dt else v_in.contiguous()) if has_v0 else kc
        v0c = (v0.to(dtype=dt).contiguous() if v0.dtype != dt else v0.contiguous()) if has_v0 else kc
        qwc = q_norm_w.contiguous() if use_q_norm else qc
        kwc = k_norm_w.contiguous() if use_k_norm else kc
        vlc = v_logit.float().contiguous() if (has_v0 and has_v_lam) else qc
        rq = rstd_q.float().contiguous() if use_q_norm else qc
        rk = rstd_k.float().contiguous() if use_k_norm else kc
        cq = cos_q.float().contiguous() if use_rope else qc
        sq = sin_q.float().contiguous() if use_rope else qc
        ckb = cos_k_base.float().contiguous() if use_rope else kc
        skb = sin_k_base.float().contiguous() if use_rope else kc
        tkc = topk_idx.contiguous() if has_topk else torch.zeros((B, 1, 1), device=dev, dtype=torch.long)

        dq_blhd = (dq_bhld.to(dtype=dt) if dq_bhld.dtype != dt else dq_bhld).transpose(1, 2)
        dk_blhd = (dk_bhld.to(dtype=dt) if dk_bhld.dtype != dt else dk_bhld).transpose(1, 2)
        dv_blhd = (dv_bhld.to(dtype=dt) if dv_bhld.dtype != dt else dv_bhld).transpose(1, 2)
        dqo = dq_blhd if dq_blhd.stride(-1) == 1 else dq_blhd.contiguous()
        dko = dk_blhd if dk_blhd.stride(-1) == 1 else dk_blhd.contiguous()
        dvo = dv_blhd if dv_blhd.stride(-1) == 1 else dv_blhd.contiguous()

        dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam = _run_prep_bwd_triton(
            qc=qc, kc=kc, vc=vc, v0c=v0c, qwc=qwc, kwc=kwc, vlc=vlc, rq=rq, rk=rk,
            cq=cq, sq=sq, ckb=ckb, skb=skb, tkc=tkc, dqo=dqo, dko=dko, dvo=dvo,
            n_prefix=int(n_prefix), l_base=int(l_base), hw=int(hw), K_tok=K_tok,
            use_q_norm=use_q_norm, use_k_norm=use_k_norm, use_rope=use_rope,
            has_topk=has_topk, has_v0=has_v0, has_v_lam=has_v_lam, allow_inplace=False,
        )
        if use_q_norm and dqw.dtype != q_norm_w.dtype:
            dqw = dqw.to(dtype=q_norm_w.dtype)
        if use_k_norm and dkw.dtype != k_norm_w.dtype:
            dkw = dkw.to(dtype=k_norm_w.dtype)
        if has_v0 and has_v_lam and dv_lam.dtype != v_logit.dtype:
            dv_lam = dv_lam.to(dtype=v_logit.dtype)
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam

    # Exact analytical PyTorch fallback (CPU / FP64 gradcheck!)
    work_dt = torch.float64 if dt == torch.float64 else torch.float32
    dq_y = dq_bhld.transpose(1, 2).to(dtype=work_dt)
    dk_y = dk_bhld.transpose(1, 2).to(dtype=work_dt)
    dv_y = dv_bhld.transpose(1, 2).to(dtype=work_dt)
    if use_rope:
        dq_n = _apply_q_rope_pt(dq_y, cos_q, sin_q, int(n_prefix), inv=True)
        dk_n = _apply_hybrid_k_rope_pt(dk_y, cos_q, sin_q, cos_k_base, sin_k_base, topk_idx, int(n_prefix), int(l_base), int(hw), inv=True)
    else:
        dq_n, dk_n = dq_y, dk_y

    if use_q_norm:
        qt = q_in.to(dtype=work_dt)
        rq_w = torch.rsqrt(qt.square().mean(dim=-1, keepdim=True) + float(eps))
        xh_q = qt * rq_w
        dqw = (dq_n * xh_q).sum(dim=(0, 1, 2)).to(dtype=q_norm_w.dtype)
        u_q = dq_n * q_norm_w.to(dtype=work_dt).view(1, 1, 1, D)
        c_q = (u_q * xh_q).mean(dim=-1, keepdim=True)
        dq_in = (rq_w * (u_q - xh_q * c_q)).to(dtype=dt).contiguous()
    else:
        dqw = torch.empty((0,), device=dev, dtype=torch.float32)
        dq_in = dq_n.to(dtype=dt).contiguous().clone()

    if use_k_norm:
        kt = k_in.to(dtype=work_dt)
        rk_w = torch.rsqrt(kt.square().mean(dim=-1, keepdim=True) + float(eps))
        xh_k = kt * rk_w
        dkw = (dk_n * xh_k).sum(dim=(0, 1, 2)).to(dtype=k_norm_w.dtype)
        u_k = dk_n * k_norm_w.to(dtype=work_dt).view(1, 1, 1, D)
        c_k = (u_k * xh_k).mean(dim=-1, keepdim=True)
        dk_in = (rk_w * (u_k - xh_k * c_k)).to(dtype=dt).contiguous()
    else:
        dkw = torch.empty((0,), device=dev, dtype=torch.float32)
        dk_in = dk_n.to(dtype=dt).contiguous().clone()

    if has_v0 and L_v0 > 0:
        lam = torch.sigmoid(v_logit.to(dtype=work_dt)).view(1, 1, -1, 1) if has_v_lam else 0.5
        dv_pre = (1.0 - lam) * dv_y[:, :L_v0]
        dv_in = (dv_pre if L_v0 == L_kv else torch.cat([dv_pre, dv_y[:, L_v0:]], dim=1)).to(dtype=dt).contiguous()
        dv0 = (lam * dv_y[:, :L_v0]).to(dtype=dt).contiguous()
        if has_v_lam:
            lam_1d = torch.sigmoid(v_logit.to(dtype=work_dt))
            dv_lam = (
                (dv_y[:, :L_v0] * (v0.to(dtype=work_dt) - v_in[:, :L_v0].to(dtype=work_dt))).sum(dim=(0, 1, 3))
                * lam_1d
                * (1.0 - lam_1d)
            ).to(dtype=v_logit.dtype)
        else:
            dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    else:
        dv_in = dv_y.to(dtype=dt).contiguous().clone()
        dv0 = torch.empty((0,), device=dev, dtype=dt)
        dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam


@_asymkv_topk_bf16_qkv_prep_bwd_v1.register_fake
def _(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k_base: torch.Tensor, sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor, dq_bhld: torch.Tensor, dk_bhld: torch.Tensor, dv_bhld: torch.Tensor,
    eps: float, n_prefix: int, l_base: int, hw: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
):
    B, L_q, H, D = q_in.shape
    L_kv = k_in.shape[1]
    L_v0 = v0.shape[1] if (has_v0 and v0.ndim == 4) else 0
    dev = q_in.device
    dt = q_in.dtype
    return (
        torch.empty((B, L_q, H, D), device=dev, dtype=dt),
        torch.empty((B, L_kv, H, D), device=dev, dtype=dt),
        torch.empty((B, L_kv, H, D), device=dev, dtype=dt),
        torch.empty((B, L_v0, H, D), device=dev, dtype=dt) if has_v0 else torch.empty((0,), device=dev, dtype=dt),
        torch.empty((D,), device=dev, dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32),
        torch.empty((D,), device=dev, dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32),
        torch.empty((H,), device=dev, dtype=v_logit.dtype) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32),
    )


# Explicit `AutocastCUDA` registrations (0 autocast mismatch warnings!)
_S15_TOPK_AUTOCAST_LIB = torch.library.Library("gen9_hr64_asymkv", "IMPL")


def _bf16_prep_fwd_autocast(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k_base: torch.Tensor, sin_k_base: torch.Tensor,
    topk_idx: torch.Tensor, eps: float, n_prefix: int, l_base: int, hw: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
):
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else q.dtype
    if q.dtype == torch.float64:
        dt = torch.float64
    q_in = q.to(dtype=dt) if (q.is_cuda and q.dtype != dt) else q
    k_in = k.to(dtype=dt) if (k.is_cuda and k.dtype != dt) else k
    v_in = v.to(dtype=dt) if (v.is_cuda and v.dtype != dt) else v
    v0_in = v0.to(dtype=dt) if (has_v0 and v0.is_cuda and v0.dtype != dt) else v0
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_topk_bf16_qkv_prep_fwd_v1(
            q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit,
            cos_q, sin_q, cos_k_base, sin_k_base, topk_idx,
            eps, n_prefix, l_base, hw, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
        )


def _bf16_prep_bwd_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_topk_bf16_qkv_prep_bwd_v1(*args)


def _s15_tk_fwd_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_asymkv_topk_fp8_sdpa_fwd_v1(*args)


def _s15_tk_bwd_autocast(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _s15_asymkv_topk_fp8_sdpa_bwd_v1(*args)


_S15_TOPK_AUTOCAST_LIB.impl("s15_asymkv_topk_fp8_sdpa_fwd_v1", _s15_tk_fwd_autocast, "AutocastCUDA")
_S15_TOPK_AUTOCAST_LIB.impl("s15_asymkv_topk_fp8_sdpa_bwd_v1", _s15_tk_bwd_autocast, "AutocastCUDA")
_S15_TOPK_AUTOCAST_LIB.impl("asymkv_topk_bf16_qkv_prep_fwd_v1", _bf16_prep_fwd_autocast, "AutocastCUDA")
_S15_TOPK_AUTOCAST_LIB.impl("asymkv_topk_bf16_qkv_prep_bwd_v1", _bf16_prep_bwd_autocast, "AutocastCUDA")


# =============================================================================
# 4. Autograd Functions & Public Functional APIs
# =============================================================================


def _normalize_v_logit(v_resid_lambda: torch.Tensor | float | None, H_kv: int, device: torch.device) -> torch.Tensor | None:
    if v_resid_lambda is None:
        return None
    if isinstance(v_resid_lambda, torch.Tensor):
        lf = v_resid_lambda if v_resid_lambda.dtype in (torch.float32, torch.float64) else v_resid_lambda.float()
        if lf.ndim == 0:
            return lf.expand(H_kv)
        if lf.ndim == 1:
            if lf.shape[0] == H_kv:
                return lf
            if lf.shape[0] == 1:
                return lf.expand(H_kv)
            raise ValueError(f"v_resid_lambda 1D length {lf.shape[0]} must be 1 or H_kv={H_kv}")
        raise ValueError(f"Expected 0D or 1D v_resid_lambda, got shape {tuple(lf.shape)}")
    f_logit = float(v_resid_lambda)
    if f_logit != 0.0:
        return torch.full((H_kv,), f_logit, device=device, dtype=torch.float32)
    return None


class _S15AsymKVTopKFP8SDPAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit: torch.Tensor | None,
        cos_q: torch.Tensor | None,
        sin_q: torch.Tensor | None,
        cos_k_base: torch.Tensor | None,
        sin_k_base: torch.Tensor | None,
        topk_idx: torch.Tensor,
        amax_ring: torch.Tensor | None,
        eps: float,
        sm_scale: float,
        ds_scale_coef: float,
        n_prefix: int,
        l_base: int,
        hw: int,
        out_bhld: bool,
        return_kv: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, float, float, float],
        need_bwd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        dev = q.device
        empty_f = q.new_empty((0,))
        empty_f32 = torch.empty((0,), device=dev, dtype=torch.float32)
        empty_i32 = torch.empty((0,), device=dev, dtype=torch.int32)

        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = (cos_q is not None) and (sin_q is not None) and (cos_k_base is not None) and (sin_k_base is not None)
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)

        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        recomp = _s15._is_checkpoint_recomputing()
        qkv_mask = (1 << _s15.S15_SITE_Q) | (1 << _s15.S15_SITE_K) | (1 << _s15.S15_SITE_V)
        qkv_seeded = bool(delayed and amax_ring is not None and _s15._is_s15_ring_seeded(amax_ring, qkv_mask))
        use_delayed_fast = bool(delayed and qkv_seeded)
        seed_ring_from_exact = bool(delayed and (not qkv_seeded) and (not recomp))
        update_next = bool(use_delayed_fast and (not recomp))
        ring_arg = amax_ring if (amax_ring is not None and delayed) else empty_i32
        rotate_ring = bool(delayed and qkv_seeded and (not recomp))

        with torch.amp.autocast("cuda", enabled=False):
            o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret = (
                _s15_asymkv_topk_fp8_sdpa_fwd_v1(
                    q, k, v,
                    v0 if has_v0 else empty_f,
                    q_norm_w if use_q_norm else empty_f32,
                    k_norm_w if use_k_norm else empty_f32,
                    v_logit if has_v_lam else empty_f32,
                    cos_q if use_rope else empty_f32,
                    sin_q if use_rope else empty_f32,
                    cos_k_base if use_rope else empty_f32,
                    sin_k_base if use_rope else empty_f32,
                    topk_idx,
                    ring_arg,
                    float(eps), float(sm_scale), int(n_prefix), int(l_base), int(hw),
                    float(headrooms[_s15.S15_SITE_Q]),
                    float(headrooms[_s15.S15_SITE_K]),
                    float(headrooms[_s15.S15_SITE_V]),
                    use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
                    bool(out_bhld), bool(return_kv), rotate_ring, use_delayed_fast,
                    seed_ring_from_exact, update_next, bool(need_bwd),
                )
            )
            if seed_ring_from_exact and amax_ring is not None:
                _s15._mark_s15_ring_seeded(amax_ring, qkv_mask)

        if need_bwd:
            ctx.save_for_backward(
                q, k, v,
                v0 if has_v0 else empty_f,
                q_norm_w if use_q_norm else empty_f32,
                k_norm_w if use_k_norm else empty_f32,
                v_logit if has_v_lam else empty_f32,
                rstd_q, rstd_k,
                cos_q if use_rope else empty_f32,
                sin_q if use_rope else empty_f32,
                cos_k_base if use_rope else empty_f32,
                sin_k_base if use_rope else empty_f32,
                topk_idx,
                q_fp8, k_fp8, v_fp8, o, stats, qkv_scales,
            )
            ctx.amax_ring = amax_ring if delayed else None
            ctx.meta = (
                float(sm_scale), float(ds_scale_coef), float(headrooms[_s15.S15_SITE_DO]),
                int(n_prefix), int(l_base), int(hw),
                use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, bool(delayed),
                q.dtype, k.dtype, v.dtype,
                v0.dtype if has_v0 and v0 is not None else v.dtype,
                q_norm_w.dtype if use_q_norm and q_norm_w is not None else torch.float32,
                k_norm_w.dtype if use_k_norm and k_norm_w is not None else torch.float32,
                v_logit.dtype if has_v_lam and v_logit is not None else torch.float32,
            )
        return o, k_ret, v_ret

    @staticmethod
    def backward(ctx: Any, grad_o: torch.Tensor | None, grad_k_ret: torch.Tensor | None, grad_v_ret: torch.Tensor | None):
        if grad_o is None and grad_k_ret is None and grad_v_ret is None:
            return (None,) * 24
        if not any(ctx.needs_input_grad[i] for i in range(7)):
            return (None,) * 24

        (
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
            rstd_q, rstd_k, cos_q, sin_q, cos_k_base, sin_k_base, topk_idx,
            q_fp8, k_fp8, v_fp8, o, stats, qkv_scales,
        ) = ctx.saved_tensors
        (
            sm_scale, ds_scale_coef, hr_do, n_prefix, l_base, hw,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, delayed,
            q_dt, k_dt, v_dt, v0_dt, qw_dt, kw_dt, vl_dt,
        ) = ctx.meta
        amax_ring = ctx.amax_ring

        dev = q_in.device
        empty_f = q_in.new_empty((0,))
        empty_i32 = torch.empty((0,), device=dev, dtype=torch.int32)
        do_eff = grad_o if grad_o is not None else torch.zeros_like(o)
        has_dk_ext = (grad_k_ret is not None) and (grad_k_ret.numel() > 0)
        has_dv_ext = (grad_v_ret is not None) and (grad_v_ret.numel() > 0)

        do_mask = 1 << _s15.S15_SITE_DO
        do_seeded = bool(delayed and amax_ring is not None and _s15._is_s15_ring_seeded(amax_ring, do_mask))
        use_delayed_do = bool(delayed and do_seeded)
        seed_do_ring = bool(delayed and (not do_seeded))
        update_next_do = bool(use_delayed_do)
        ring_arg = amax_ring if (amax_ring is not None and delayed) else empty_i32

        with torch.amp.autocast("cuda", enabled=False):
            dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam = _s15_asymkv_topk_fp8_sdpa_bwd_v1(
                q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
                rstd_q, rstd_k, cos_q, sin_q, cos_k_base, sin_k_base, topk_idx,
                q_fp8, k_fp8, v_fp8, o, do_eff,
                grad_k_ret if has_dk_ext else empty_f,
                grad_v_ret if has_dv_ext else empty_f,
                stats, qkv_scales, ring_arg,
                sm_scale, ds_scale_coef, hr_do, n_prefix, l_base, hw,
                use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
                has_dk_ext, has_dv_ext, use_delayed_do, seed_do_ring, update_next_do,
            )
            if seed_do_ring and amax_ring is not None:
                _s15._mark_s15_ring_seeded(amax_ring, do_mask)

        g_q = (dq_in.to(dtype=q_dt) if dq_in.dtype != q_dt else dq_in) if ctx.needs_input_grad[0] else None
        g_k = (dk_in.to(dtype=k_dt) if dk_in.dtype != k_dt else dk_in) if ctx.needs_input_grad[1] else None
        g_v = (dv_in.to(dtype=v_dt) if dv_in.dtype != v_dt else dv_in) if ctx.needs_input_grad[2] else None
        g_v0 = (dv0.to(dtype=v0_dt) if dv0.dtype != v0_dt else dv0) if (has_v0 and ctx.needs_input_grad[3]) else None
        g_qw = (dqw.to(dtype=qw_dt) if dqw.dtype != qw_dt else dqw) if (use_q_norm and ctx.needs_input_grad[4]) else None
        g_kw = (dkw.to(dtype=kw_dt) if dkw.dtype != kw_dt else dkw) if (use_k_norm and ctx.needs_input_grad[5]) else None
        g_vl = (dv_lam.to(dtype=vl_dt) if dv_lam.dtype != vl_dt else dv_lam) if (has_v_lam and ctx.needs_input_grad[6]) else None
        return (g_q, g_k, g_v, g_v0, g_qw, g_kw, g_vl) + (None,) * 17


class _AsymKVTopKBF16QKVPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit: torch.Tensor | None,
        cos_q: torch.Tensor | None,
        sin_q: torch.Tensor | None,
        cos_k_base: torch.Tensor | None,
        sin_k_base: torch.Tensor | None,
        topk_idx: torch.Tensor,
        eps: float,
        n_prefix: int,
        l_base: int,
        hw: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = q.device
        empty_f = q.new_empty((0,))
        empty_f32 = torch.empty((0,), device=dev, dtype=torch.float32)
        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = (cos_q is not None) and (sin_q is not None) and (cos_k_base is not None) and (sin_k_base is not None)
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)

        q_bhld, k_bhld, v_bhld, rstd_q, rstd_k = _asymkv_topk_bf16_qkv_prep_fwd_v1(
            q, k, v,
            v0 if has_v0 else empty_f,
            q_norm_w if use_q_norm else empty_f32,
            k_norm_w if use_k_norm else empty_f32,
            v_logit if has_v_lam else empty_f32,
            cos_q if use_rope else empty_f32,
            sin_q if use_rope else empty_f32,
            cos_k_base if use_rope else empty_f32,
            sin_k_base if use_rope else empty_f32,
            topk_idx,
            float(eps), int(n_prefix), int(l_base), int(hw),
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
        )
        ctx.save_for_backward(
            q, k, v,
            v0 if has_v0 else empty_f,
            q_norm_w if use_q_norm else empty_f32,
            k_norm_w if use_k_norm else empty_f32,
            v_logit if has_v_lam else empty_f32,
            rstd_q, rstd_k,
            cos_q if use_rope else empty_f32,
            sin_q if use_rope else empty_f32,
            cos_k_base if use_rope else empty_f32,
            sin_k_base if use_rope else empty_f32,
            topk_idx,
        )
        ctx.meta = (
            float(eps), int(n_prefix), int(l_base), int(hw),
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            q.dtype, k.dtype, v.dtype,
            v0.dtype if has_v0 and v0 is not None else v.dtype,
            q_norm_w.dtype if use_q_norm and q_norm_w is not None else torch.float32,
            k_norm_w.dtype if use_k_norm and k_norm_w is not None else torch.float32,
            v_logit.dtype if has_v_lam and v_logit is not None else torch.float32,
        )
        return q_bhld, k_bhld, v_bhld

    @staticmethod
    def backward(ctx: Any, dq_bhld: torch.Tensor | None, dk_bhld: torch.Tensor | None, dv_bhld: torch.Tensor | None):
        (
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
            rstd_q, rstd_k, cos_q, sin_q, cos_k_base, sin_k_base, topk_idx,
        ) = ctx.saved_tensors
        (
            eps, n_prefix, l_base, hw, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            q_dt, k_dt, v_dt, v0_dt, qw_dt, kw_dt, vl_dt,
        ) = ctx.meta
        B, L_q, H, D = q_in.shape
        L_kv = int(k_in.shape[1])
        dq_e = dq_bhld if dq_bhld is not None else torch.zeros((B, H, L_q, D), device=q_in.device, dtype=q_in.dtype)
        dk_e = dk_bhld if dk_bhld is not None else torch.zeros((B, H, L_kv, D), device=k_in.device, dtype=k_in.dtype)
        dv_e = dv_bhld if dv_bhld is not None else torch.zeros((B, H, L_kv, D), device=v_in.device, dtype=v_in.dtype)
        dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam = _asymkv_topk_bf16_qkv_prep_bwd_v1(
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
            rstd_q, rstd_k, cos_q, sin_q, cos_k_base, sin_k_base, topk_idx,
            dq_e, dk_e, dv_e, eps, n_prefix, l_base, hw,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
        )
        g_q = (dq_in.to(dtype=q_dt) if dq_in.dtype != q_dt else dq_in) if ctx.needs_input_grad[0] else None
        g_k = (dk_in.to(dtype=k_dt) if dk_in.dtype != k_dt else dk_in) if ctx.needs_input_grad[1] else None
        g_v = (dv_in.to(dtype=v_dt) if dv_in.dtype != v_dt else dv_in) if ctx.needs_input_grad[2] else None
        g_v0 = (dv0.to(dtype=v0_dt) if dv0.dtype != v0_dt else dv0) if (has_v0 and ctx.needs_input_grad[3]) else None
        g_qw = (dqw.to(dtype=qw_dt) if dqw.dtype != qw_dt else dqw) if (use_q_norm and ctx.needs_input_grad[4]) else None
        g_kw = (dkw.to(dtype=kw_dt) if dkw.dtype != kw_dt else dkw) if (use_k_norm and ctx.needs_input_grad[5]) else None
        g_vl = (dv_lam.to(dtype=vl_dt) if dv_lam.dtype != vl_dt else dv_lam) if (has_v_lam and ctx.needs_input_grad[6]) else None
        return (g_q, g_k, g_v, g_v0, g_qw, g_kw, g_vl) + (None,) * 9


def can_use_s15_asymkv_topk_on_fa3d(
    mod: FlashAttention3D,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    v0_resid: torch.Tensor | None,
    l_base: int,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
) -> bool:
    """Strict static-shape + cooldown + Blackwell guard for `S15b` fused `AsymKV-TopK` FP8 SDPA."""
    if not bool(getattr(mod, "s15_fp8_sdpa_active", True)):
        return False
    if hasattr(mod, "use_fp8_sdpa") and not bool(getattr(mod, "use_fp8_sdpa")):
        return False
    if hasattr(mod, "cudnn_fp8_attn_active") and not bool(getattr(mod, "cudnn_fp8_attn_active")):
        return False
    wo = getattr(mod, "wo", None)
    if isinstance(wo, FP8Linear) and not wo.fp8_enabled:
        return False
    if not mod.training or not q.is_cuda:
        return False
    if attn_mask is not None or is_causal or getattr(mod, "enable_gqa", False):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    B, L_q, H_q, D = q.shape
    if D != 128 or k.shape[0] != B or k.shape[2] != H_q or v.shape != k.shape:
        return False
    L_kv = int(k.shape[1])
    static_ls: frozenset[int] = getattr(mod, "_s15_static_ls", getattr(mod, "_fp8_sdpa_static_ls", _s15.S15_STATIC_TRAIN_LS))
    static_kv_ls: frozenset[int] = getattr(mod, "_s15_static_kv_ls", getattr(mod, "_fp8_sdpa_static_kv_ls", _s15.S15_STATIC_KV_LS))
    if L_q not in static_ls or (L_kv != L_q and L_kv not in static_kv_ls):
        return False
    if v0_resid is not None:
        if v0_resid.ndim != 4 or v0_resid.shape[0] != B or v0_resid.shape[2] != H_q or v0_resid.shape[3] != D:
            return False
        if int(v0_resid.shape[1]) not in (L_kv, int(l_base)):
            return False
    eff_dt = _s15._resolve_cuda_compute_dtype(q)
    if eff_dt not in (torch.bfloat16, torch.float16):
        return False
    return is_cudnn_fp8_sdpa_available(q.device)


def s15_asymkv_topk_qkv_prep_fp8_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos_q: torch.Tensor | None = None,
    sin_q: torch.Tensor | None = None,
    cos_k_base: torch.Tensor | None = None,
    sin_k_base: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    sm_scale: float | None = None,
    ds_scale_coef: float = 0.25,
    n_prefix_tokens: int = 8,
    l_base: int | None = None,
    hw: int = 1024,
    out_bhld: bool = False,
    return_kv: bool = False,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, float, float, float] = _s15.DEFAULT_S15_HEADROOMS,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Fused 1-pass `S15b` `AsymKV-TopK` `Q/K-Norm + Hybrid RoPE + Partial-L_v0 v0_resid -> FP8 SDPA`."""
    D = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    target_dtype = _s15._resolve_cuda_compute_dtype(q)
    if target_dtype not in (torch.bfloat16, torch.float16):
        target_dtype = torch.bfloat16
    ac = q.is_cuda and torch.is_autocast_enabled("cuda")
    q_in = q.to(dtype=target_dtype) if (ac and q.dtype != target_dtype) else q
    k_in = k.to(dtype=target_dtype) if (ac and k.dtype != target_dtype) else k
    v_in = v.to(dtype=target_dtype) if (ac and v.dtype != target_dtype) else v
    v0_in = (
        (v0_resid.to(dtype=target_dtype) if (ac and v0_resid.dtype != target_dtype) else v0_resid)
        if v0_resid is not None
        else None
    )
    v_logit = _normalize_v_logit(v_resid_lambda, int(k_in.shape[2]), q_in.device) if v0_in is not None else None
    tk = topk_idx if topk_idx is not None else q_in.new_empty((int(q_in.shape[0]), 0, 0), dtype=torch.long)
    eff_l_base = int(k_in.shape[1]) if l_base is None else int(l_base)
    need_bwd = bool(
        torch.is_grad_enabled()
        and any(t is not None and t.requires_grad for t in (q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit))
    )
    hr = tuple(float(h) for h in headrooms)
    o, k_ret, v_ret = _S15AsymKVTopKFP8SDPAFn.apply(
        q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, cos_k_base, sin_k_base, tk, amax_ring,
        float(eps), scale, float(ds_scale_coef), int(n_prefix_tokens), eff_l_base, int(hw),
        bool(out_bhld), bool(return_kv), bool(use_delayed_amax), hr, need_bwd,
    )
    if return_kv:
        return o, (k_ret, v_ret)
    return o


def asymkv_topk_bf16_qkv_prep(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos_q: torch.Tensor | None = None,
    sin_q: torch.Tensor | None = None,
    cos_k_base: torch.Tensor | None = None,
    sin_k_base: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    eps: float = 1e-6,
    n_prefix_tokens: int = 8,
    l_base: int | None = None,
    hw: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-Pass Fused BF16/FP32 `Q/K-Norm + Hybrid TopK 3D-RoPE + Partial-L_v0 v0_resid -> BHLD`."""
    v_logit = _normalize_v_logit(v_resid_lambda, int(k.shape[2]), q.device) if v0_resid is not None else None
    tk = topk_idx if topk_idx is not None else q.new_empty((int(q.shape[0]), 0, 0), dtype=torch.long)
    eff_l_base = int(k.shape[1]) if l_base is None else int(l_base)
    return _AsymKVTopKBF16QKVPrepFn.apply(
        q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, cos_k_base, sin_k_base, tk,
        float(eps), int(n_prefix_tokens), eff_l_base, int(hw),
    )


def get_s15_asymkv_topk_triton_kernels() -> list[Any]:
    """Return the 3 Triton JIT kernels defined in this module for spill/SMEM hardware auditing."""
    if not _HAS_TRITON:
        return []
    return [
        _s15_asymkv_topk_qkv_prep_fp8_delayed_kernel,
        _s15_asymkv_topk_qkv_prep_bf16_kernel,
        _s15_asymkv_topk_qkv_prep_bwd_kernel,
    ]


__all__ = [
    "asymkv_topk_bf16_qkv_prep",
    "can_use_s15_asymkv_topk_on_fa3d",
    "get_s15_asymkv_topk_triton_kernels",
    "s15_asymkv_topk_qkv_prep_fp8_sdpa",
]
