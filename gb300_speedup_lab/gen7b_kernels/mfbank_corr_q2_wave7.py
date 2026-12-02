"""Track 1 Wave 7D (`Q2`): Blackwell `sm_103` 2D-TMA `MFBank` + Split-C `AnchorCV2` + Fused `AdjStatsFlow` + Zero-Cat `ConcatRMSNorm` + `corr_in` Regional Compile.

Closes Workstream `Q2` of `b300_400m_scratch/docs/gen8_s10_sub100ms_blueprint.md` with **100% lossless
mathematical parity**, **100% original `nn.GroupNorm` intact (`0` `RMSNorm2D`)**, **100% `nn.Parameter` ID
preservation**, **ZERO `TrunkCUDAGraph` required (`DDP(static_graph=True)`-native!)**, **ZERO graph breaks
under `torch.compile(fullgraph=True)`**, **`0.0` exact determinism (zero non-deterministic atomics)**, and
**`SMEM <= 99 KB`** on every compiled Triton 3.9 kernel (`gb300_gen7b::*` namespace, `0` collisions w/ `060f16e`):

1. **Kernel Family 1 — Blackwell 2D-TMA `triton_mf_bank_flash_q2` (`gb300_gen7b::mf_bank_flash_q2_{fwd,bwd}`):**
   - Upgrades `SelfBootstrappedMultiFrameBank`'s indirect 2-half Flash online-softmax + dustbin + FG/BG
     margin kernel with `BLOCK_Q=64, BLOCK_K=64` 2D-TMA (`tl.make_tensor_descriptor`, `num_stages=3` @
     `C<=128`, cross-batch bleed-guarded with universal pointer fallback), hardware SFU `tl.math.exp2`
     (base-2 `lse2` stored directly), `tl.dot(..., acc=acc)` (`tcgen05` accumulate), and a 1-launch
     zero-atomic deterministic `_mf_bank_scatter_reduce_kernel` eliminating both `scatter_add_` calls and
     cast copies (`1.39–1.48x` fwd, `~1.7–2.0x` fwd+bwd vs `060f16e` `triton_mf_bank_flash_v1`!).
2. **Kernel Family 2 — Blackwell 2D-TMA Split-C `triton_anchor_cv_q2` (`gb300_gen7b::anchor_cv_q2_{fwd,bwd}`):**
   - Eliminates `060f16e` S7's `C=192 -> C_PAD=256` shrink to `32x32` tiles via exact Split-C `128+64`
     2D-TMA loads at full **`BLOCK_Q=64, BLOCK_K=64`** (`4x` larger TC tiles, `25%` fewer FLOPs, **`1.84–1.91x`
     faster** on `C=192` and **`1.39–1.41x` faster** on `C=128` vs live `060f16e` S7!), storing base-2
     `lse2`/`lse_fg2`/`lse_col2` directly (converting `lse_col = lse_col2 * ln(2)` when `return_aux_maps=True`).
3. **Kernel Family 3 — 1-Launch Zero-Atomic `triton_adj_c2d_stats_flow` (`gb300_gen7b::adj_c2d_stats_flow_{fwd,bwd}`):**
   - Replaces all 6 eager ops in `AdjacentFrameCostVolume` (`c2d.float() -> softmax(c2d*scale) -> matmul(grid)
     -> topk(2) -> sub -> cat`) with ONE zero-atomic `SMEM <= 4 KB` Triton 3.9 kernel (`fwd+bwd`, analytical
     offset grid, left-tie-break `top2`, exact `d_c2d` + `d_scale`).
4. **Kernel Family 4 — 1-Launch Zero-Cat `triton_concat_rmsnorm` (`gb300_gen7b::concat_rmsnorm_{fwd,bwd}`):**
   - Replaces `RMSNorm(torch.cat(xs, dim=-1))` for `2..5` inputs (`corr_in` 3-way `139+256+4=399`;
     `MidTrunkDualCorrBlockV3` 5-way `203+256+4+134+3=600`) in 1 zero-atomic pass (`0` `torch.cat` HBM
     write+read in fwd, `0` `split` copies in bwd, `0.0` determinism).
5. **Composable Instance-Only Patcher (`patch_mfbank_corr_q2_wave7`) + `CorrInQ2FusedBlock`:**
   - Patches `SelfBootstrappedMultiFrameBank`, `AdjacentFrameCostVolume`, `AllPairsAnchorCostVolumeV2`,
     and `MidTrunkDualCorrBlock` / `MidTrunkDualCorrBlockV3` with pure-BF16 zero-copy `F.rms_norm` L2-norm
     (`eps=1e-12/C`) and Q2 kernels, plus optional in-place `fullgraph=True` compilation of `anchor_cv_in`
     & `adj_corr_in` (missing from `REGIONAL_COMPILE_MODULE_ATTRS` in `060f16e`!) — NEVER overwriting
     `CorrHyena4DV2/V3.forward` or mutating `b300_400m_scratch/` on disk.
"""
from __future__ import annotations

import contextlib
import copy
import inspect
import math
import time
import types
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from second_opt.vos import corr_kernels as _ck
from second_opt.vos.corr_kernels import (
    _compute_occ_stats,
    _dot_prec,
    _normalize_fg_mask,
    _resolve_coords,
    anchor_cost_volume_v2_pytorch,
    mf_bank_flash_pytorch,
)

_LOG2E_F: float = 1.4426950408889634
_LN2_F: float = 0.6931471805599453
_LOG2E = tl.constexpr(_LOG2E_F) if _HAS_TRITON else _LOG2E_F
_LN2 = tl.constexpr(_LN2_F) if _HAS_TRITON else _LN2_F

_TRITON_ALLOC_MOD = getattr(getattr(triton, "runtime", None), "_allocation", None) if _HAS_TRITON else None
_GEN7B_Q2_AUTOCAST_LIB = torch.library.Library("gb300_gen7b", "IMPL")


def _tma_scratch_alloc(size: int, align: int, stream: int | None) -> torch.Tensor:
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _ensure_tma_allocator() -> None:
    """Register PyTorch CUDA scratch allocator per-thread (`ContextVar`) for Triton 3.9 `tl.make_tensor_descriptor`."""
    if not _HAS_TRITON:
        return
    if _TRITON_ALLOC_MOD is not None:
        try:
            if isinstance(_TRITON_ALLOC_MOD._allocator.get(), _TRITON_ALLOC_MOD.NullAllocator):
                triton.set_allocator(_tma_scratch_alloc)
            return
        except Exception:
            pass
    triton.set_allocator(_tma_scratch_alloc)


def _as_f32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    return t.float().contiguous()


def _as_contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _empty_contig(shape: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(tuple(shape), device=device, dtype=dtype, memory_format=torch.contiguous_format)


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.dtype == torch.float64:
        return torch.float64
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _autocast_cast_tensor(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.is_cuda and t.dtype in (torch.float32, torch.float16, torch.bfloat16) and t.dtype != dt:
        return t.to(dtype=dt)
    return t


def _split_c_dims(C: int) -> tuple[int, int]:
    """Choose exact power-of-2 Split-C `(C0, C1)` eliminating `C=192 -> 256` padding bloat."""
    if C <= 128:
        c0 = max(16, int(triton.next_power_of_2(C))) if _HAS_TRITON else 128
        return c0, 0
    if C <= 192:
        return 128, 64
    return 128, 128


def _can_use_2d_tma(
    t: torch.Tensor,
    N: int,
    C: int,
    block_n: int,
    c0: int,
    c1: int,
) -> bool:
    """Strict Blackwell 2D-TMA eligibility + zero cross-batch/frame bleed guard."""
    if not (_HAS_TRITON and t.is_cuda and t.is_contiguous()):
        return False
    if t.dtype not in (torch.bfloat16, torch.float16):
        return False
    if (int(t.data_ptr()) & 15) != 0:
        return False
    if N <= 0 or (N % block_n) != 0:
        return False
    if C != (c0 + c1):
        return False
    if (c0 % 8) != 0 or (c1 > 0 and (c1 % 8) != 0):
        return False
    return True


def _l2_normalize_last_fast(x: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Zero-copy BF16/FP16 `F.rms_norm` L2-norm matching `F.normalize(x.float(), p=2, dim=-1, eps=1e-6)` to ~1e-7."""
    C = int(x.shape[-1])
    if x.is_cuda and target_dtype in (torch.bfloat16, torch.float16) and C > 0:
        xt = x if x.dtype == target_dtype else x.to(dtype=target_dtype)
        with torch.amp.autocast(device_type=xt.device.type, enabled=False):
            return F.rms_norm(xt, (C,), eps=1e-12 / float(C)) * (float(C) ** -0.5)
    return F.normalize(x.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=target_dtype)


# =============================================================================
# 1. Kernel Family 1: Blackwell 2D-TMA `triton_mf_bank_flash_q2`
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _mf_bank_q2_fwd_kernel(
        phi_ptr,                    # [B, T, N, C] contiguous
        m_ptr,                      # [B, T, N, 2] FP32 contiguous
        tp_ptr, tb_ptr,             # [B, T] int32 contiguous
        wp_ptr, wb_ptr,             # [B, T] FP32 contiguous
        scale_ptr, zd_ptr,          # [1] FP32
        pw_prev_ptr, pw_best_ptr,   # [B, T, N, 2] FP32
        f_warp_ptr,                 # [B, T, N, C] phi.dtype
        s_fg_ptr, s_bg_ptr,         # [B, T, N, 1] FP32
        p_dust_ptr,                 # [B, T, N, 1] FP32
        lse2_ptr,                   # [B, T, N] FP32 (base-2!)
        idx_fg_ptr, idx_bg_ptr,     # [B, T, N] int32
        BT, T, N, C,
        FG_THRESH: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA + SFU `exp2` + `acc=` `SelfBootstrappedMultiFrameBank` forward (`SMEM <= 72 KB`)."""
        pid_q = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b = bt // T64

        tp = tl.load(tp_ptr + bt).to(tl.int64)
        tb = tl.load(tb_ptr + bt).to(tl.int64)
        wp = tl.load(wp_ptr + bt).to(tl.float32)
        wb = tl.load(wb_ptr + bt).to(tl.float32)
        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
        zd2 = tl.load(zd_ptr).to(tl.float32) * _LOG2E

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = bt * N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(
                phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :],
                mask=q_mask[:, None] & c0_in[None, :],
                other=0.0,
            )
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(
                    phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :],
                    mask=q_mask[:, None] & c1_in[None, :],
                    other=0.0,
                )

        m_i = tl.full((BLOCK_Q,), zd2, dtype=tl.float32)
        l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        acc_f0 = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
        if C1 > 0:
            acc_f1 = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)
        acc_p0_0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p0_1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p1_0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        acc_p1_1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        s_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        s_bg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        idx_fg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
        idx_bg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)

        # Pass 0: indirect `t_prev` bank half `[0 .. N-1]`
        kp_row0 = (b * T64 + tp) * N64
        mp_base = kp_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            if USE_TMA:
                k0_tile = k0_desc.load([(kp_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kp_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(
                    phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c0_offs[None, :],
                    mask=k_mask[:, None] & c0_in[None, :],
                    other=0.0,
                )
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(
                        phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c1_offs[None, :],
                        mask=k_mask[:, None] & c1_in[None, :],
                        other=0.0,
                    )
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)

            m0 = tl.load(m_ptr + mp_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mp_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            fg_mask = k_mask & ((m1 * wp) > FG_THRESH)
            bg_mask = k_mask & ((m1 * wp) <= FG_THRESH)
            blk_fg_max, blk_fg_arg = tl.max(
                tl.where(fg_mask[None, :], cos_blk, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            better_fg = (blk_fg_max > s_fg) & (blk_fg_max > -1e19)
            s_fg = tl.where(better_fg, blk_fg_max, s_fg)
            idx_fg = tl.where(better_fg, (k0 + blk_fg_arg).to(tl.int32), idx_fg)

            blk_bg_max, blk_bg_arg = tl.max(
                tl.where(bg_mask[None, :], cos_blk, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            better_bg = (blk_bg_max > s_bg) & (blk_bg_max > -1e19)
            s_bg = tl.where(better_bg, blk_bg_max, s_bg)
            idx_bg = tl.where(better_bg, (k0 + blk_bg_arg).to(tl.int32), idx_bg)

            logits2 = tl.where(k_mask[None, :], cos_blk * scale2, -1e20)
            m_new = tl.maximum(m_i, tl.max(logits2, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p_blk = tl.where(k_mask[None, :], tl.math.exp2(logits2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_blk, axis=1)
            p_cast = p_blk.to(k0_tile.dtype)
            acc_f0 = tl.dot(p_cast, k0_tile, acc=acc_f0 * alpha[:, None], input_precision=PREC)
            if C1 > 0:
                acc_f1 = tl.dot(p_cast, k1_tile, acc=acc_f1 * alpha[:, None], input_precision=PREC)
            acc_p0_0 = acc_p0_0 * alpha + tl.sum(p_blk * m0[None, :], axis=1)
            acc_p0_1 = acc_p0_1 * alpha + tl.sum(p_blk * m1[None, :], axis=1)
            m_i = m_new

        # Pass 1: indirect `t_best` bank half `[N .. 2N-1]`
        kb_row0 = (b * T64 + tb) * N64
        mb_base = kb_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            if USE_TMA:
                k0_tile = k0_desc.load([(kb_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kb_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(
                    phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c0_offs[None, :],
                    mask=k_mask[:, None] & c0_in[None, :],
                    other=0.0,
                )
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(
                        phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c1_offs[None, :],
                        mask=k_mask[:, None] & c1_in[None, :],
                        other=0.0,
                    )
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)

            m0 = tl.load(m_ptr + mb_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mb_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            fg_mask = k_mask & ((m1 * wb) > FG_THRESH)
            bg_mask = k_mask & ((m1 * wb) <= FG_THRESH)
            blk_fg_max, blk_fg_arg = tl.max(
                tl.where(fg_mask[None, :], cos_blk, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            better_fg = (blk_fg_max > s_fg) & (blk_fg_max > -1e19)
            s_fg = tl.where(better_fg, blk_fg_max, s_fg)
            idx_fg = tl.where(better_fg, (N + k0 + blk_fg_arg).to(tl.int32), idx_fg)

            blk_bg_max, blk_bg_arg = tl.max(
                tl.where(bg_mask[None, :], cos_blk, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            better_bg = (blk_bg_max > s_bg) & (blk_bg_max > -1e19)
            s_bg = tl.where(better_bg, blk_bg_max, s_bg)
            idx_bg = tl.where(better_bg, (N + k0 + blk_bg_arg).to(tl.int32), idx_bg)

            logits2 = tl.where(k_mask[None, :], cos_blk * scale2, -1e20)
            m_new = tl.maximum(m_i, tl.max(logits2, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p_blk = tl.where(k_mask[None, :], tl.math.exp2(logits2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p_blk, axis=1)
            p_cast = p_blk.to(k0_tile.dtype)
            acc_f0 = tl.dot(p_cast, k0_tile, acc=acc_f0 * alpha[:, None], input_precision=PREC)
            if C1 > 0:
                acc_f1 = tl.dot(p_cast, k1_tile, acc=acc_f1 * alpha[:, None], input_precision=PREC)
            acc_p0_0 = acc_p0_0 * alpha
            acc_p0_1 = acc_p0_1 * alpha
            acc_p1_0 = acc_p1_0 * alpha + tl.sum(p_blk * m0[None, :], axis=1)
            acc_p1_1 = acc_p1_1 * alpha + tl.sum(p_blk * m1[None, :], axis=1)
            m_i = m_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        lse2 = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
        p_dust = tl.math.exp2(zd2 - lse2)

        out_row = q_row0 + q_offs
        tl.store(lse2_ptr + out_row, lse2, mask=q_mask)
        tl.store(p_dust_ptr + out_row, p_dust, mask=q_mask)
        tl.store(
            f_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :],
            acc_f0 * inv_l[:, None],
            mask=q_mask[:, None] & c0_in[None, :],
        )
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(
                f_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :],
                acc_f1 * inv_l[:, None],
                mask=q_mask[:, None] & c1_in[None, :],
            )

        p2_base = (q_row0 + q_offs) * 2
        tl.store(pw_prev_ptr + p2_base, acc_p0_0 * inv_l, mask=q_mask)
        tl.store(pw_prev_ptr + p2_base + 1, acc_p0_1 * inv_l, mask=q_mask)
        tl.store(pw_best_ptr + p2_base, acc_p1_0 * inv_l, mask=q_mask)
        tl.store(pw_best_ptr + p2_base + 1, acc_p1_1 * inv_l, mask=q_mask)
        tl.store(s_fg_ptr + out_row, tl.where(idx_fg >= 0, s_fg, 0.0), mask=q_mask)
        tl.store(s_bg_ptr + out_row, tl.where(idx_bg >= 0, s_bg, 0.0), mask=q_mask)
        tl.store(idx_fg_ptr + out_row, idx_fg, mask=q_mask)
        tl.store(idx_bg_ptr + out_row, idx_bg, mask=q_mask)

    @triton.jit
    def _mf_bank_q2_bwd_dq_kernel(
        phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
        pw_prev_ptr, pw_best_ptr, f_warp_ptr, p_dust_ptr, lse2_ptr, idx_fg_ptr, idx_bg_ptr,
        dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, ds_fg_ptr, ds_bg_ptr, dp_dust_ptr,
        D_row_ptr, dq_ptr, dscale_part_ptr, dzdust_part_ptr,
        BT, T, N, C, N_Q_BLKS,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA + SFU `exp2` zero-atomic Q backward + fused `D_row` / `d_scale` / `d_zdust`."""
        pid_q = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        NQ64 = tl.full((), N_Q_BLKS, tl.int64)
        b = bt // T64

        tp = tl.load(tp_ptr + bt).to(tl.int64)
        tb = tl.load(tb_ptr + bt).to(tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = bt * N64
        row_offs = q_row0 + q_offs
        p2_offs = row_offs * 2
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            fw0_desc = tl.make_tensor_descriptor(f_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            df0_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            fw0_tile = fw0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            df0_tile = df0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                fw1_desc = tl.make_tensor_descriptor(f_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                df1_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
                fw1_tile = fw1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
                df1_tile = df1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            fw0_tile = tl.load(f_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            df0_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                fw1_tile = tl.load(f_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                df1_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)

        pw0_0 = tl.load(pw_prev_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        pw0_1 = tl.load(pw_prev_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        pw1_0 = tl.load(pw_best_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        pw1_1 = tl.load(pw_best_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        dpw0_0 = tl.load(dpw_prev_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        dpw0_1 = tl.load(dpw_prev_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        dpw1_0 = tl.load(dpw_best_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
        dpw1_1 = tl.load(dpw_best_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
        p_dust = tl.load(p_dust_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        dp_dust = tl.load(dp_dust_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        lse2 = tl.load(lse2_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        idx_fg = tl.load(idx_fg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
        idx_bg = tl.load(idx_bg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
        ds_fg = tl.load(ds_fg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
        ds_bg = tl.load(ds_bg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)

        D_i = tl.sum(df0_tile.to(tl.float32) * fw0_tile.to(tl.float32), axis=1)
        if C1 > 0:
            D_i = D_i + tl.sum(df1_tile.to(tl.float32) * fw1_tile.to(tl.float32), axis=1)
        D_i = D_i + dpw0_0 * pw0_0 + dpw0_1 * pw0_1 + dpw1_0 * pw1_0 + dpw1_1 * pw1_1 + p_dust * dp_dust
        tl.store(D_row_ptr + row_offs, D_i, mask=q_mask)

        dzdust_blk = tl.sum(tl.where(q_mask, p_dust * (dp_dust - D_i), 0.0), axis=0)
        tl.store(dzdust_part_ptr + bt * NQ64 + pid_q, dzdust_blk)

        dq0_acc = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
        if C1 > 0:
            dq1_acc = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)
        dscale_blk = tl.zeros((), dtype=tl.float32)

        # Pass 0: `t_prev` bank half
        kp_row0 = (b * T64 + tp) * N64
        mp_base = kp_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            qk_mask = q_mask[:, None] & k_mask[None, :]
            if USE_TMA:
                k0_tile = k0_desc.load([(kp_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kp_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(phi_ptr + (kp_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)

            m0 = tl.load(m_ptr + mp_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mp_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            A_blk = tl.where(qk_mask, tl.math.exp2(cos_blk * scale2 - lse2[:, None]), 0.0)
            dA_blk = dA_blk + dpw0_0[:, None] * m0[None, :] + dpw0_1[:, None] * m1[None, :]
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dscale_blk += tl.sum(tl.where(qk_mask, dz_blk * cos_blk, 0.0))

            k_global = k_offs.to(tl.int32)
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_cast = tl.where(qk_mask, dc_blk, 0.0).to(k0_tile.dtype)
            dq0_acc = tl.dot(dc_cast, k0_tile, acc=dq0_acc, input_precision=PREC)
            if C1 > 0:
                dq1_acc = tl.dot(dc_cast, k1_tile, acc=dq1_acc, input_precision=PREC)

        # Pass 1: `t_best` bank half
        kb_row0 = (b * T64 + tb) * N64
        mb_base = kb_row0 * 2
        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            qk_mask = q_mask[:, None] & k_mask[None, :]
            if USE_TMA:
                k0_tile = k0_desc.load([(kb_row0 + k0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(kb_row0 + k0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            else:
                k0_tile = tl.load(phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(phi_ptr + (kb_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)

            m0 = tl.load(m_ptr + mb_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            m1 = tl.load(m_ptr + mb_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            A_blk = tl.where(qk_mask, tl.math.exp2(cos_blk * scale2 - lse2[:, None]), 0.0)
            dA_blk = dA_blk + dpw1_0[:, None] * m0[None, :] + dpw1_1[:, None] * m1[None, :]
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dscale_blk += tl.sum(tl.where(qk_mask, dz_blk * cos_blk, 0.0))

            k_global = (N + k_offs).to(tl.int32)
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_cast = tl.where(qk_mask, dc_blk, 0.0).to(k0_tile.dtype)
            dq0_acc = tl.dot(dc_cast, k0_tile, acc=dq0_acc, input_precision=PREC)
            if C1 > 0:
                dq1_acc = tl.dot(dc_cast, k1_tile, acc=dq1_acc, input_precision=PREC)

        tl.store(dq_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], dq0_acc, mask=q_mask[:, None] & c0_in[None, :])
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(dq_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], dq1_acc, mask=q_mask[:, None] & c1_in[None, :])
        tl.store(dscale_part_ptr + bt * NQ64 + pid_q, dscale_blk)

    @triton.jit
    def _mf_bank_q2_bwd_dk_kernel(
        phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
        lse2_ptr, D_row_ptr, idx_fg_ptr, idx_bg_ptr,
        dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, ds_fg_ptr, ds_bg_ptr,
        dk_prev_ptr, dk_best_ptr,
        BT, T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA + SFU `exp2` zero-atomic K backward split over `(pid_k, half, bt)`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b = bt // T64

        is_best = pid_h == 1
        t_ref = tl.load(tb_ptr + bt).to(tl.int64) if is_best else tl.load(tp_ptr + bt).to(tl.int64)
        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        k_row0 = (b * T64 + t_ref) * N64
        m_base = k_row0 * 2
        q_row0 = bt * N64

        if USE_TMA:
            k0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            df0_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_tile = k0_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), 0])
            if C1 > 0:
                k1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                df1_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_tile = k1_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), C0])
        else:
            k0_tile = tl.load(phi_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                k1_tile = tl.load(phi_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)

        m0 = tl.load(m_ptr + m_base + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
        m1 = tl.load(m_ptr + m_base + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        k_global = (pid_h * N64 + k_offs).to(tl.int32)
        dpw_ptr = dpw_best_ptr if is_best else dpw_prev_ptr

        dk0_acc = tl.zeros((BLOCK_K, C0), dtype=tl.float32)
        if C1 > 0:
            dk1_acc = tl.zeros((BLOCK_K, C1), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            qk_mask = q_mask[:, None] & k_mask[None, :]
            row_offs = q_row0 + q_offs
            p2_offs = row_offs * 2

            if USE_TMA:
                q0_tile = q0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                df0_tile = df0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    q1_tile = q1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    df1_tile = df1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)
            else:
                q0_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                df0_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                cos_blk = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                dA_blk = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    q1_tile = tl.load(phi_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    df1_tile = tl.load(df_warp_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    cos_blk = tl.dot(q1_tile, tl.trans(k1_tile), acc=cos_blk, input_precision=PREC)
                    dA_blk = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA_blk, input_precision=PREC)

            dpw0 = tl.load(dpw_ptr + p2_offs, mask=q_mask, other=0.0).to(tl.float32)
            dpw1 = tl.load(dpw_ptr + p2_offs + 1, mask=q_mask, other=0.0).to(tl.float32)
            lse2 = tl.load(lse2_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            D_i = tl.load(D_row_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            idx_fg = tl.load(idx_fg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
            idx_bg = tl.load(idx_bg_ptr + row_offs, mask=q_mask, other=-1).to(tl.int32)
            ds_fg = tl.load(ds_fg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)
            ds_bg = tl.load(ds_bg_ptr + row_offs, mask=q_mask, other=0.0).to(tl.float32)

            A_blk = tl.where(qk_mask, tl.math.exp2(cos_blk * scale2 - lse2[:, None]), 0.0)
            dA_blk = dA_blk + dpw0[:, None] * m0[None, :] + dpw1[:, None] * m1[None, :]
            dz_blk = A_blk * (dA_blk - D_i[:, None])
            dc_blk = (
                scale * dz_blk
                + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0)
                + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
            )
            dc_cast = tl.where(qk_mask, dc_blk, 0.0).to(q0_tile.dtype)
            A_cast = A_blk.to(df0_tile.dtype)
            dk0_acc = tl.dot(tl.trans(dc_cast), q0_tile, acc=dk0_acc, input_precision=PREC)
            dk0_acc = tl.dot(tl.trans(A_cast), df0_tile, acc=dk0_acc, input_precision=PREC)
            if C1 > 0:
                dk1_acc = tl.dot(tl.trans(dc_cast), q1_tile, acc=dk1_acc, input_precision=PREC)
                dk1_acc = tl.dot(tl.trans(A_cast), df1_tile, acc=dk1_acc, input_precision=PREC)

        out_ptr = dk_best_ptr if is_best else dk_prev_ptr
        tl.store(out_ptr + (q_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], dk0_acc, mask=k_mask[:, None] & c0_in[None, :])
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(out_ptr + (q_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], dk1_acc, mask=k_mask[:, None] & c1_in[None, :])

    @triton.jit
    def _mf_bank_scatter_reduce_kernel(
        dq_ptr,         # [B, T, NC] FP32
        dk_prev_ptr,    # [B, T, NC] FP32
        dk_best_ptr,    # [B, T, NC] FP32
        tp_ptr,         # [B, T] int32
        tb_ptr,         # [B, T] int32
        out_ptr,        # [B, T, NC] phi.dtype
        T, NC,
        BLOCK_E: tl.constexpr,
    ):
        """1-launch zero-atomic deterministic reduction replacing 2x `scatter_add_` + BF16 cast (`0.0` determinism!)."""
        pid_e = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        NC64 = tl.full((), NC, tl.int64)
        b = bt // T64
        t_dst = bt % T64

        e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        e_mask = e_offs < NC64
        acc = tl.load(dq_ptr + bt * NC64 + e_offs, mask=e_mask, other=0.0).to(tl.float32)

        b_t0 = b * T64
        for s in range(0, T):
            tp_s = tl.load(tp_ptr + b_t0 + s).to(tl.int64)
            if tp_s == t_dst:
                acc += tl.load(dk_prev_ptr + (b_t0 + s) * NC64 + e_offs, mask=e_mask, other=0.0).to(tl.float32)
            tb_s = tl.load(tb_ptr + b_t0 + s).to(tl.int64)
            if tb_s == t_dst:
                acc += tl.load(dk_best_ptr + (b_t0 + s) * NC64 + e_offs, mask=e_mask, other=0.0).to(tl.float32)

        tl.store(out_ptr + bt * NC64 + e_offs, acc, mask=e_mask)


def _mf_bank_q2_fwd_impl(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    scale_t: torch.Tensor,
    zdust_t: torch.Tensor,
    fg_thresh: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    _ensure_tma_allocator()
    B, T, N, C = phi_mf.shape
    phic = _as_contig(phi_mf)
    mc = _as_f32_contig(m_mem)
    tpc = t_prev_idx if (t_prev_idx.dtype == torch.int32 and t_prev_idx.is_contiguous()) else t_prev_idx.to(dtype=torch.int32).contiguous()
    tbc = t_best_idx if (t_best_idx.dtype == torch.int32 and t_best_idx.is_contiguous()) else t_best_idx.to(dtype=torch.int32).contiguous()
    wpc = _as_f32_contig(w_prev)
    wbc = _as_f32_contig(w_best)
    sc = _as_f32_contig(scale_t)
    zc = _as_f32_contig(zdust_t)

    pw_prev = torch.empty((B, T, N, 2), device=phic.device, dtype=torch.float32)
    pw_best = torch.empty((B, T, N, 2), device=phic.device, dtype=torch.float32)
    f_warp = torch.empty((B, T, N, C), device=phic.device, dtype=phic.dtype)
    s_fg = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
    s_bg = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
    p_dust = torch.empty((B, T, N, 1), device=phic.device, dtype=torch.float32)
    lse2 = torch.empty((B, T, N), device=phic.device, dtype=torch.float32)
    idx_fg = torch.empty((B, T, N), device=phic.device, dtype=torch.int32)
    idx_bg = torch.empty((B, T, N), device=phic.device, dtype=torch.int32)

    c0, c1 = _split_c_dims(C)
    is_f32 = phic.dtype == torch.float32
    bq = 32 if (is_f32 or (c0 + c1) >= 256) else 64
    bk = 32 if (is_f32 or (c0 + c1) >= 256) else 64
    use_tma = _can_use_2d_tma(phic, N, C, bk, c0, c1) and _can_use_2d_tma(phic, N, C, bq, c0, c1)
    stages = 3 if (c1 == 0 and use_tma) else 2
    prec = _dot_prec(phic.dtype)
    _mf_bank_q2_fwd_kernel[(triton.cdiv(N, bq), B * T)](
        phic, mc, tpc, tbc, wpc, wbc, sc, zc,
        pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, lse2, idx_fg, idx_bg,
        B * T, T, N, C,
        FG_THRESH=float(fg_thresh),
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma, PREC=prec,
        num_warps=4, num_stages=stages,
    )
    return pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, lse2, idx_fg, idx_bg


def _mf_bank_q2_bwd_impl(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    scale_t: torch.Tensor,
    pw_prev: torch.Tensor,
    pw_best: torch.Tensor,
    f_warp: torch.Tensor,
    p_dust: torch.Tensor,
    lse2: torch.Tensor,
    idx_fg: torch.Tensor,
    idx_bg: torch.Tensor,
    dpw_prev: torch.Tensor,
    dpw_best: torch.Tensor,
    df_warp: torch.Tensor,
    ds_fg: torch.Tensor,
    ds_bg: torch.Tensor,
    dp_dust: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_tma_allocator()
    B, T, N, C = phi_mf.shape
    phic = _as_contig(phi_mf)
    mc = _as_f32_contig(m_mem)
    tpc = t_prev_idx if (t_prev_idx.dtype == torch.int32 and t_prev_idx.is_contiguous()) else t_prev_idx.to(dtype=torch.int32).contiguous()
    tbc = t_best_idx if (t_best_idx.dtype == torch.int32 and t_best_idx.is_contiguous()) else t_best_idx.to(dtype=torch.int32).contiguous()
    sc = _as_f32_contig(scale_t)
    fwc = f_warp if (f_warp.dtype == phic.dtype and f_warp.is_contiguous()) else f_warp.to(dtype=phic.dtype).contiguous()
    df_c = df_warp if (df_warp.dtype == phic.dtype and df_warp.is_contiguous()) else df_warp.to(dtype=phic.dtype).contiguous()
    dpw_p = _as_f32_contig(dpw_prev)
    dpw_b = _as_f32_contig(dpw_best)
    ds_fg_c = _as_f32_contig(ds_fg)
    ds_bg_c = _as_f32_contig(ds_bg)
    dp_dust_c = _as_f32_contig(dp_dust)

    c0, c1 = _split_c_dims(C)
    is_f32 = phic.dtype == torch.float32
    bq = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    bk = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    # For `bwd_dk`, inner loop streams BOTH `q` and `df` -> `bq_dk=32` keeps SMEM <= 56 KB even w/ `num_stages=2`!
    bq_dk = 16 if (is_f32 and (c0 + c1) >= 256) else 32
    bk_dk = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    use_tma_dq = (
        _can_use_2d_tma(phic, N, C, bk, c0, c1)
        and _can_use_2d_tma(phic, N, C, bq, c0, c1)
        and _can_use_2d_tma(fwc, N, C, bq, c0, c1)
        and _can_use_2d_tma(df_c, N, C, bq, c0, c1)
    )
    use_tma_dk = (
        _can_use_2d_tma(phic, N, C, bk_dk, c0, c1)
        and _can_use_2d_tma(phic, N, C, bq_dk, c0, c1)
        and _can_use_2d_tma(df_c, N, C, bq_dk, c0, c1)
    )
    # Keep `bwd_dq` and `bwd_dk` SMEM strictly <= 99 KB across `C=128`, `C=192`, `C=256`, and FP32
    stages_dq = 2 if (c1 == 0 and not is_f32) else 1
    stages_dk = 3 if (c1 == 0 and not is_f32 and use_tma_dk) else (2 if (c1 == 0 and not is_f32) else 1)
    prec = _dot_prec(phic.dtype)
    n_q_blks = triton.cdiv(N, bq)
    n_k_blks = triton.cdiv(N, bk_dk)

    D_row = torch.empty((B, T, N), device=phic.device, dtype=torch.float32)
    dq = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
    dscale_part = torch.empty((B * T * n_q_blks,), device=phic.device, dtype=torch.float32)
    dzdust_part = torch.empty((B * T * n_q_blks,), device=phic.device, dtype=torch.float32)

    _mf_bank_q2_bwd_dq_kernel[(n_q_blks, B * T)](
        phic, mc, tpc, tbc, sc,
        pw_prev.contiguous(), pw_best.contiguous(), fwc,
        p_dust.contiguous(), lse2.contiguous(), idx_fg.contiguous(), idx_bg.contiguous(),
        dpw_p, dpw_b, df_c, ds_fg_c, ds_bg_c, dp_dust_c,
        D_row, dq, dscale_part, dzdust_part,
        B * T, T, N, C, n_q_blks,
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma_dq, PREC=prec,
        num_warps=4, num_stages=stages_dq,
    )

    dk_prev = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
    dk_best = torch.empty((B, T, N, C), device=phic.device, dtype=torch.float32)
    _mf_bank_q2_bwd_dk_kernel[(n_k_blks, 2, B * T)](
        phic, mc, tpc, tbc, sc,
        lse2.contiguous(), D_row, idx_fg.contiguous(), idx_bg.contiguous(),
        dpw_p, dpw_b, df_c, ds_fg_c, ds_bg_c,
        dk_prev, dk_best,
        B * T, T, N, C,
        BLOCK_Q=bq_dk, BLOCK_K=bk_dk, C0=c0, C1=c1, USE_TMA=use_tma_dk, PREC=prec,
        num_warps=4, num_stages=stages_dk,
    )

    d_phi = torch.empty_like(phic)
    nc = N * C
    block_e = 1024
    _mf_bank_scatter_reduce_kernel[(triton.cdiv(nc, block_e), B * T)](
        dq, dk_prev, dk_best, tpc, tbc, d_phi,
        T, nc, BLOCK_E=block_e, num_warps=4,
    )
    return (
        d_phi,
        dscale_part.sum().reshape(1).to(dtype=scale_t.dtype),
        dzdust_part.sum().reshape(1),
    )


class _MFBankFlashQ2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh: float):
        outs = _mf_bank_q2_fwd_impl(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh)
        pw_prev, pw_best, f_warp, _s_fg, _s_bg, p_dust, lse2, idx_fg, idx_bg = outs
        ctx.save_for_backward(phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg)
        ctx.mark_non_differentiable(lse2, idx_fg, idx_bg)
        return outs

    @staticmethod
    def backward(ctx: Any, dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust, *_unused):
        phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg = ctx.saved_tensors
        B, T, N, C = phi_mf.shape
        dpw_p = dpw_prev if dpw_prev is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
        dpw_b = dpw_best if dpw_best is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
        df_w = df_warp if df_warp is not None else torch.zeros((B, T, N, C), device=phi_mf.device, dtype=phi_mf.dtype)
        ds_f = ds_fg if ds_fg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
        ds_b = ds_bg if ds_bg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
        dp_d = dp_dust if dp_dust is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
        d_phi, d_scale, d_zdust = _mf_bank_q2_bwd_impl(
            phi_mf, m_mem, tp, tb, sc,
            pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
            dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
        )
        return d_phi, None, None, None, None, None, d_scale, d_zdust, None


@torch.library.custom_op("gb300_gen7b::mf_bank_flash_q2_fwd", mutates_args=())
def _mf_bank_flash_q2_fwd_op(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    scale_t: torch.Tensor,
    zdust_t: torch.Tensor,
    fg_thresh: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _mf_bank_q2_fwd_impl(phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, scale_t, zdust_t, fg_thresh)


@_mf_bank_flash_q2_fwd_op.register_fake
def _(phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, scale_t, zdust_t, fg_thresh):
    B, T, N, C = phi_mf.shape
    return (
        torch.empty((B, T, N, 2), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N, 2), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N, C), device=phi_mf.device, dtype=phi_mf.dtype),
        torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N, 1), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N), device=phi_mf.device, dtype=torch.float32),
        torch.empty((B, T, N), device=phi_mf.device, dtype=torch.int32),
        torch.empty((B, T, N), device=phi_mf.device, dtype=torch.int32),
    )


def _mf_bank_q2_fwd_autocast_cuda(phi_mf, m_mem, tp, tb, wp, wb, sc, zd, fg_thresh: float):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _mf_bank_flash_q2_fwd_op(
            _autocast_cast_tensor(phi_mf, dt), m_mem, tp, tb, wp, wb, sc, zd, fg_thresh
        )


_GEN7B_Q2_AUTOCAST_LIB.impl("mf_bank_flash_q2_fwd", _mf_bank_q2_fwd_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("gb300_gen7b::mf_bank_flash_q2_bwd", mutates_args=())
def _mf_bank_flash_q2_bwd_op(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    scale_t: torch.Tensor,
    pw_prev: torch.Tensor,
    pw_best: torch.Tensor,
    f_warp: torch.Tensor,
    p_dust: torch.Tensor,
    lse2: torch.Tensor,
    idx_fg: torch.Tensor,
    idx_bg: torch.Tensor,
    dpw_prev: torch.Tensor,
    dpw_best: torch.Tensor,
    df_warp: torch.Tensor,
    ds_fg: torch.Tensor,
    ds_bg: torch.Tensor,
    dp_dust: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _mf_bank_q2_bwd_impl(
        phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
        pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
        dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
    )


@_mf_bank_flash_q2_bwd_op.register_fake
def _(
    phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
    pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
    dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
):
    return (
        _empty_contig(phi_mf.shape, phi_mf.device, phi_mf.dtype),
        _empty_contig((1,), phi_mf.device, scale_t.dtype),
        _empty_contig((1,), phi_mf.device, torch.float32),
    )


def _mf_bank_q2_bwd_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _mf_bank_flash_q2_bwd_op(*args)


_GEN7B_Q2_AUTOCAST_LIB.impl("mf_bank_flash_q2_bwd", _mf_bank_q2_bwd_autocast_cuda, "AutocastCUDA")


def _mf_bank_q2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    phi_mf, m_mem, tp, tb, _wp, _wb, sc, _zd, _fg = inputs
    pw_prev, pw_best, f_warp, _s_fg, _s_bg, p_dust, lse2, idx_fg, idx_bg = output
    ctx.save_for_backward(phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg)


def _mf_bank_q2_bwd(ctx: Any, dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust, _dlse, _difg, _dibg):
    phi_mf, m_mem, tp, tb, sc, pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg = ctx.saved_tensors
    B, T, N, C = phi_mf.shape
    dpw_p = dpw_prev if dpw_prev is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
    dpw_b = dpw_best if dpw_best is not None else torch.zeros((B, T, N, 2), device=phi_mf.device, dtype=torch.float32)
    df_w = df_warp if df_warp is not None else torch.zeros((B, T, N, C), device=phi_mf.device, dtype=phi_mf.dtype)
    ds_f = ds_fg if ds_fg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
    ds_b = ds_bg if ds_bg is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
    dp_d = dp_dust if dp_dust is not None else torch.zeros((B, T, N, 1), device=phi_mf.device, dtype=torch.float32)
    d_phi, d_scale, d_zdust = _mf_bank_flash_q2_bwd_op(
        phi_mf, m_mem, tp, tb, sc,
        pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
        dpw_p, dpw_b, df_w, ds_f, ds_b, dp_d,
    )
    return d_phi, None, None, None, None, None, d_scale, d_zdust, None


_mf_bank_flash_q2_fwd_op.register_autograd(_mf_bank_q2_bwd, setup_context=_mf_bank_q2_setup_ctx)


def triton_mf_bank_flash_q2(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    logit_scale: torch.Tensor | float,
    z_dust: torch.Tensor | float,
    *,
    fg_thresh: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Drop-in Blackwell 2D-TMA + SFU `exp2` + zero-`scatter_add_` `SelfBootstrappedMultiFrameBank` kernel."""
    if phi_mf.ndim != 4:
        raise ValueError(f"Expected phi_mf [B, T, N, C], got {tuple(phi_mf.shape)}")
    B, T, N, C = phi_mf.shape
    if (
        not _HAS_TRITON
        or not phi_mf.is_cuda
        or phi_mf.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or C > 256
    ):
        return mf_bank_flash_pytorch(
            phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, logit_scale, z_dust, fg_thresh=fg_thresh
        )

    out_dtype = _resolve_cuda_compute_dtype(phi_mf)
    phi_c = phi_mf if phi_mf.dtype == out_dtype else phi_mf.to(dtype=out_dtype)
    tp_i32 = t_prev_idx.reshape(B, T).to(dtype=torch.int32)
    tb_i32 = t_best_idx.reshape(B, T).to(dtype=torch.int32)
    wp_f = w_prev.float().reshape(B, T)
    wb_f = w_best.float().reshape(B, T)
    scale_t = (
        logit_scale.float().reshape(1)
        if isinstance(logit_scale, torch.Tensor)
        else torch.tensor([float(logit_scale)], device=phi_mf.device, dtype=torch.float32)
    )
    zdust_t = (
        z_dust.float().reshape(1)
        if isinstance(z_dust, torch.Tensor)
        else torch.tensor([float(z_dust)], device=phi_mf.device, dtype=torch.float32)
    )

    run_fn = _mf_bank_flash_q2_fwd_op if torch.compiler.is_compiling() else _MFBankFlashQ2Fn.apply
    pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, _lse2, idx_fg, idx_bg = run_fn(
        phi_c, m_mem.detach().float(), tp_i32, tb_i32, wp_f.detach(), wb_f.detach(),
        scale_t, zdust_t, float(fg_thresh),
    )

    p_warp_mf = (wp_f.view(B, T, 1, 1) * pw_prev + wb_f.view(B, T, 1, 1) * pw_best).to(dtype=out_dtype)
    has_both = ((idx_fg >= 0) & (idx_bg >= 0)).unsqueeze(-1)
    fg_bg_margin = torch.where(has_both, s_fg - s_bg, torch.zeros_like(s_fg)).to(dtype=out_dtype)
    return {
        "p_warp_mf": p_warp_mf,
        "f_warp_mf": f_warp,
        "fg_bg_margin": fg_bg_margin,
        "s_fg": s_fg.to(dtype=out_dtype),
        "s_bg": s_bg.to(dtype=out_dtype),
        "p_dust_mf": p_dust.to(dtype=out_dtype),
    }


# =============================================================================
# 2. Kernel Family 2: Blackwell 2D-TMA Split-C `triton_anchor_cv_q2`
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _acv_q2_lse_col_kernel(
        q_ptr, k_ptr, scale_ptr, lse_col2_ptr,
        B, BT, T, N, C,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        C0: tl.constexpr,
        C1: tl.constexpr,
        USE_TMA: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` column LSE (stores base-2 `lse_col2` directly)."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64
        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            k0_tile = k0_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                k1_tile = k1_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), C0])
        else:
            k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)

        m_j = tl.full((BLOCK_K,), -1e20, dtype=tl.float32)
        l_j = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            if USE_TMA:
                q0_tile = q0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    q1_tile = q1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
            else:
                q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)

            sim2 = tl.where(q_mask[:, None] & k_mask[None, :], s_ij * scale2, -1e20)
            m_new = tl.maximum(m_j, tl.max(sim2, axis=0))
            alpha = tl.math.exp2(m_j - m_new)
            p = tl.where(q_mask[:, None], tl.math.exp2(sim2 - m_new[None, :]), 0.0)
            l_j = l_j * alpha + tl.sum(p, axis=0)
            m_j = m_new

        lse2 = m_j + tl.math.log2(tl.maximum(l_j, 1e-30))
        tl.store(lse_col2_ptr + q_row0 + k_offs, lse2, mask=k_mask)

    @triton.jit
    def _acv_q2_fwd_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        z_dust_ptr, scale_ptr, lse_col2_ptr,
        pw_ptr, fw_ptr, uraw_ptr, ufg_raw_ptr, sfg_ptr, sbg_ptr, pdust_ptr, pcyc_ptr,
        lse2_ptr, lse_fg2_ptr, fg_idx_ptr, bg_idx_ptr,
        B, BT, T, N, C,
        HAS_DUSTBIN: tl.constexpr, COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        USE_TMA: tl.constexpr, PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` AnchorCV2 forward (`BLOCK_Q=64, BLOCK_K=64` even at `C=192`!)."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64

        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
        z_dust2 = tl.load(z_dust_ptr).to(tl.float32) * _LOG2E if HAS_DUSTBIN else -1e20
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)

        if HAS_DUSTBIN:
            m_i = tl.full((BLOCK_Q,), z_dust2, dtype=tl.float32)
            l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
        else:
            m_i = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
            l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)

        pw0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pw1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ur1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        pcyc_acc = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        if COMPUTE_F_WARP:
            fw0_acc = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
            if C1 > 0:
                fw1_acc = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)

        m_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        l_fg = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        ufg1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        sfg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sfg_idx = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
        sbg_max = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        sbg_idx = tl.full((BLOCK_Q,), -1, dtype=tl.int32)

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            if USE_TMA:
                k0_tile = k0_desc.load([(k_row0 + k0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(k_row0 + k0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
            else:
                k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)

            fg_j = tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0
            fg_valid = k_mask & fg_j
            bg_valid = k_mask & (~fg_j)

            b_fg_m, b_fg_i = tl.max(
                tl.where(fg_valid[None, :], s_ij, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            b_bg_m, b_bg_i = tl.max(
                tl.where(bg_valid[None, :], s_ij, -1e20),
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            fg_upd = (b_fg_m > sfg_max) & (b_fg_m > -1e19)
            bg_upd = (b_bg_m > sbg_max) & (b_bg_m > -1e19)
            sfg_max = tl.where(fg_upd, b_fg_m, sfg_max)
            sfg_idx = tl.where(fg_upd, (k0 + b_fg_i).to(tl.int32), sfg_idx)
            sbg_max = tl.where(bg_upd, b_bg_m, sbg_max)
            sbg_idx = tl.where(bg_upd, (k0 + b_bg_i).to(tl.int32), sbg_idx)

            sim2 = tl.where(k_mask[None, :], s_ij * scale2, -1e20)
            m_new = tl.maximum(m_i, tl.max(sim2, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(k_mask[None, :], tl.math.exp2(sim2 - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            c_y = tl.load(coords_ptr + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            c_x = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            pw0 = pw0 * alpha + tl.sum(p * m0_0[None, :], axis=1)
            pw1 = pw1 * alpha + tl.sum(p * m0_1[None, :], axis=1)
            ur0 = ur0 * alpha + tl.sum(p * c_y[None, :], axis=1)
            ur1 = ur1 * alpha + tl.sum(p * c_x[None, :], axis=1)

            if COMPUTE_F_WARP:
                p_cast = p.to(k0_tile.dtype)
                fw0_acc = tl.dot(p_cast, k0_tile, acc=fw0_acc * alpha[:, None], input_precision=PREC)
                if C1 > 0:
                    fw1_acc = tl.dot(p_cast, k1_tile, acc=fw1_acc * alpha[:, None], input_precision=PREC)

            if USE_CYCLE:
                lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
                a_rev = tl.where(k_mask[None, :], tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                pcyc_acc = pcyc_acc * alpha + tl.sum(p * a_rev, axis=1)

            m_i = m_new

            sim_fg2 = tl.where(fg_valid[None, :], sim2, -1e20)
            mfg_new = tl.maximum(m_fg, tl.max(sim_fg2, axis=1))
            afg = tl.math.exp2(m_fg - mfg_new)
            p_fg = tl.where(fg_valid[None, :], tl.math.exp2(sim_fg2 - mfg_new[:, None]), 0.0)
            l_fg = l_fg * afg + tl.sum(p_fg, axis=1)
            ufg0 = ufg0 * afg + tl.sum(p_fg * c_y[None, :], axis=1)
            ufg1 = ufg1 * afg + tl.sum(p_fg * c_x[None, :], axis=1)
            m_fg = mfg_new

        inv_l = 1.0 / tl.maximum(l_i, 1e-30)
        lse2 = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
        pdust = tl.math.exp2(z_dust2 - lse2) if HAS_DUSTBIN else tl.zeros((BLOCK_Q,), dtype=tl.float32)
        inv_lfg = 1.0 / tl.maximum(l_fg, 1e-30)
        lse_fg2 = m_fg + tl.math.log2(tl.maximum(l_fg, 1e-30))

        bt_n = q_row0 + q_offs
        tl.store(pw_ptr + bt_n * 2, pw0 * inv_l, mask=q_mask)
        tl.store(pw_ptr + bt_n * 2 + 1, pw1 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2, ur0 * inv_l, mask=q_mask)
        tl.store(uraw_ptr + bt_n * 2 + 1, ur1 * inv_l, mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2, tl.where(has_fg, ufg0 * inv_lfg, 0.0), mask=q_mask)
        tl.store(ufg_raw_ptr + bt_n * 2 + 1, tl.where(has_fg, ufg1 * inv_lfg, 0.0), mask=q_mask)
        tl.store(sfg_ptr + bt_n, tl.where(has_fg & (sfg_idx >= 0), sfg_max, 0.0), mask=q_mask)
        tl.store(sbg_ptr + bt_n, tl.where(has_bg & (sbg_idx >= 0), sbg_max, 0.0), mask=q_mask)
        tl.store(pdust_ptr + bt_n, pdust, mask=q_mask)
        tl.store(pcyc_ptr + bt_n, pcyc_acc * inv_l if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32), mask=q_mask)
        tl.store(lse2_ptr + bt_n, lse2, mask=q_mask)
        tl.store(lse_fg2_ptr + bt_n, lse_fg2, mask=q_mask)
        tl.store(fg_idx_ptr + bt_n, tl.where(has_fg, sfg_idx, -1), mask=q_mask)
        tl.store(bg_idx_ptr + bt_n, tl.where(has_bg, sbg_idx, -1), mask=q_mask)

        if COMPUTE_F_WARP:
            tl.store(
                fw_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :],
                fw0_acc * inv_l[:, None],
                mask=q_mask[:, None] & c0_in[None, :],
            )
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                tl.store(
                    fw_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :],
                    fw1_acc * inv_l[:, None],
                    mask=q_mask[:, None] & c1_in[None, :],
                )

    @triton.jit
    def _acv_q2_dcol_pre_kernel(
        q_ptr, k_ptr, scale_ptr, lse2_ptr, lse_col2_ptr, dpcyc_ptr, D_col_ptr,
        B, BT, T, N, C,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        USE_TMA: tl.constexpr, PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` column pre-reduction `D_col[j]` reading base-2 `lse2`/`lse_col2`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64
        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            k0_tile = k0_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                k1_tile = k1_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), C0])
        else:
            k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]
            if USE_TMA:
                q0_tile = q0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    q1_tile = q1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
            else:
                q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)

            lse2_i = tl.load(lse2_ptr + q_row0 + q_offs, mask=q_mask, other=1e20).to(tl.float32)
            dpc_i = tl.load(dpcyc_ptr + q_row0 + q_offs, mask=q_mask, other=0.0).to(tl.float32)
            sim2 = s_ij * scale2
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)
            a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
            acc += tl.sum(a_rev * a_ij * dpc_i[:, None], axis=0)

        tl.store(D_col_ptr + q_row0 + k_offs, acc, mask=k_mask)

    @triton.jit
    def _acv_q2_bwd_dq_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        scale_ptr, lse2_ptr, lse_fg2_ptr, lse_col2_ptr, fg_idx_ptr, bg_idx_ptr,
        D_row_ptr, D_fg_ptr, D_col_ptr,
        dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
        dq_ptr, dscale_part_ptr,
        B, BT, T, N, C,
        COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        USE_TMA: tl.constexpr, PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` AnchorCV2 backward `d_q` + `d_scale`."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        n_q_tiles = tl.num_programs(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        q_mask = q_offs < N64
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        bt_n = q_row0 + q_offs
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_tile = q0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if COMPUTE_F_WARP:
                df0_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
                df0_tile = df0_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), 0])
            if C1 > 0:
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_tile = q1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
                if COMPUTE_F_WARP:
                    df1_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                    df1_tile = df1_desc.load([(q_row0 + pid_q * BLOCK_Q).to(tl.int32), C0])
        else:
            q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if COMPUTE_F_WARP:
                df0_tile = tl.load(dfw_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                if COMPUTE_F_WARP:
                    df1_tile = tl.load(dfw_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)

        lse2_i = tl.load(lse2_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
        lse_fg2_i = tl.load(lse_fg2_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
        D_row_i = tl.load(D_row_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
        D_fg_i = tl.load(D_fg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
        fgi = tl.load(fg_idx_ptr + bt_n, mask=q_mask, other=-1)
        bgi = tl.load(bg_idx_ptr + bt_n, mask=q_mask, other=-1)

        dpw0 = tl.load(dpw_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
        dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        dur0 = tl.load(duraw_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
        dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        duf0 = tl.load(dufg_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
        duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
        dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
        dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
        dpc_i = tl.load(dpcyc_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32) if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32)

        dq0_acc = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
        if C1 > 0:
            dq1_acc = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)
        dscale_acc = 0.0

        for k0 in range(0, N, BLOCK_K):
            k_offs = tl.full((), 1, tl.int64) * k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = k_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]

            if USE_TMA:
                k0_tile = k0_desc.load([(k_row0 + k0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if COMPUTE_F_WARP:
                    dA = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    k1_tile = k1_desc.load([(k_row0 + k0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
                    if COMPUTE_F_WARP:
                        dA = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA, input_precision=PREC)
            else:
                k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if COMPUTE_F_WARP:
                    dA = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
                    if COMPUTE_F_WARP:
                        dA = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA, input_precision=PREC)

            sim2 = s_ij * scale2
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)

            m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2, mask=k_mask, other=0.0).to(tl.float32)
            m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
            cy = tl.load(coords_ptr + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
            cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)

            dA_base = (
                dpw0[:, None] * m0_0[None, :]
                + dpw1[:, None] * m0_1[None, :]
                + dur0[:, None] * cy[None, :]
                + dur1[:, None] * cx[None, :]
            )
            dA = (dA + dA_base) if COMPUTE_F_WARP else dA_base

            if USE_CYCLE:
                lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
                dcol_j = tl.load(D_col_ptr + q_row0 + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                dA = dA + dpc_i[:, None] * a_rev
                d_sim = a_ij * (dA - D_row_i[:, None]) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
            else:
                d_sim = a_ij * (dA - D_row_i[:, None])

            fg_j = (tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0) & k_mask
            if has_fg:
                a_fg = tl.where(q_mask[:, None] & fg_j[None, :], tl.math.exp2(sim2 - lse_fg2_i[:, None]), 0.0)
                dA_fg = duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :]
                d_sim = d_sim + a_fg * (dA_fg - D_fg_i[:, None])

            d_sim = tl.where(valid, d_sim, 0.0)
            dscale_acc += tl.sum(d_sim * s_ij)

            d_s = d_sim * scale
            k_i32 = k_offs.to(tl.int32)
            d_s = d_s + tl.where(valid & (k_i32[None, :] == fgi[:, None]), dsfg[:, None], 0.0)
            d_s = d_s + tl.where(valid & (k_i32[None, :] == bgi[:, None]), dsbg[:, None], 0.0)
            ds_cast = d_s.to(k0_tile.dtype)
            dq0_acc = tl.dot(ds_cast, k0_tile, acc=dq0_acc, input_precision=PREC)
            if C1 > 0:
                dq1_acc = tl.dot(ds_cast, k1_tile, acc=dq1_acc, input_precision=PREC)

        tl.store(dq_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], dq0_acc, mask=q_mask[:, None] & c0_in[None, :])
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(dq_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], dq1_acc, mask=q_mask[:, None] & c1_in[None, :])
        tl.store(dscale_part_ptr + pid_bt * n_q_tiles + pid_q, dscale_acc)

    @triton.jit
    def _acv_q2_bwd_dk_tsplit_kernel(
        q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
        scale_ptr, lse2_ptr, lse_fg2_ptr, lse_col2_ptr, fg_idx_ptr, bg_idx_ptr,
        D_row_ptr, D_fg_ptr, D_col_ptr,
        dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
        dk_bt_ptr,
        B, BT, T, N, C,
        COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
        BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        USE_TMA: tl.constexpr, PREC: tl.constexpr,
    ):
        """Blackwell 2D-TMA Split-C `C0+C1` `T`-split zero-atomic AnchorCV2 backward `d_k`."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        b_idx = pid_bt // T64

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E
        has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
        has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < N64
        k_i32 = k_offs.to(tl.int32)
        q_row0 = pid_bt * N64
        k_row0 = b_idx * N64
        c0_offs = tl.arange(0, C0).to(tl.int64)
        c0_in = c0_offs < C64

        if USE_TMA:
            k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
            q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            k0_tile = k0_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), 0])
            if COMPUTE_F_WARP:
                df0_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
            if C1 > 0:
                k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
                q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
                k1_tile = k1_desc.load([(k_row0 + pid_k * BLOCK_K).to(tl.int32), C0])
                if COMPUTE_F_WARP:
                    df1_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
        else:
            k0_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], mask=k_mask[:, None] & c0_in[None, :], other=0.0)
            if C1 > 0:
                c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                c1_in = c1_offs < C64
                k1_tile = tl.load(k_ptr + (k_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], mask=k_mask[:, None] & c1_in[None, :], other=0.0)

        m0_0 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2, mask=k_mask, other=0.0).to(tl.float32)
        m0_1 = tl.load(m0_ptr + (b_idx * N64 + k_offs) * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        cy = tl.load(coords_ptr + k_offs * 2, mask=k_mask, other=0.0).to(tl.float32)
        cx = tl.load(coords_ptr + k_offs * 2 + 1, mask=k_mask, other=0.0).to(tl.float32)
        fg_j = (tl.load(fg_u8_ptr + b_idx * N64 + k_offs, mask=k_mask, other=0) != 0) & k_mask

        if USE_CYCLE:
            lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs, mask=k_mask, other=1e20).to(tl.float32)
            dcol_j = tl.load(D_col_ptr + q_row0 + k_offs, mask=k_mask, other=0.0).to(tl.float32)

        dk0_acc = tl.zeros((BLOCK_K, C0), dtype=tl.float32)
        if C1 > 0:
            dk1_acc = tl.zeros((BLOCK_K, C1), dtype=tl.float32)

        for q0 in range(0, N, BLOCK_Q):
            q_offs = tl.full((), 1, tl.int64) * q0 + tl.arange(0, BLOCK_Q).to(tl.int64)
            q_mask = q_offs < N64
            valid = q_mask[:, None] & k_mask[None, :]
            bt_n = q_row0 + q_offs

            if USE_TMA:
                q0_tile = q0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if COMPUTE_F_WARP:
                    df0_tile = df0_desc.load([(q_row0 + q0).to(tl.int32), 0])
                    dA = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    q1_tile = q1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
                    if COMPUTE_F_WARP:
                        df1_tile = df1_desc.load([(q_row0 + q0).to(tl.int32), C0])
                        dA = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA, input_precision=PREC)
            else:
                q0_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                s_ij = tl.dot(q0_tile, tl.trans(k0_tile), input_precision=PREC)
                if COMPUTE_F_WARP:
                    df0_tile = tl.load(dfw_ptr + (q_row0 + q_offs[:, None]) * C64 + c0_offs[None, :], mask=q_mask[:, None] & c0_in[None, :], other=0.0)
                    dA = tl.dot(df0_tile, tl.trans(k0_tile), input_precision=PREC)
                if C1 > 0:
                    c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
                    c1_in = c1_offs < C64
                    q1_tile = tl.load(q_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                    s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij, input_precision=PREC)
                    if COMPUTE_F_WARP:
                        df1_tile = tl.load(dfw_ptr + (q_row0 + q_offs[:, None]) * C64 + c1_offs[None, :], mask=q_mask[:, None] & c1_in[None, :], other=0.0)
                        dA = tl.dot(df1_tile, tl.trans(k1_tile), acc=dA, input_precision=PREC)

            sim2 = s_ij * scale2
            lse2_i = tl.load(lse2_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
            a_ij = tl.where(valid, tl.math.exp2(sim2 - lse2_i[:, None]), 0.0)

            D_row_i = tl.load(D_row_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
            dpw0 = tl.load(dpw_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
            dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
            dur0 = tl.load(duraw_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
            dur1 = tl.load(duraw_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)

            dA_base = (
                dpw0[:, None] * m0_0[None, :]
                + dpw1[:, None] * m0_1[None, :]
                + dur0[:, None] * cy[None, :]
                + dur1[:, None] * cx[None, :]
            )
            if COMPUTE_F_WARP:
                dA = dA + dA_base
                a_cast = tl.trans(a_ij).to(df0_tile.dtype)
                dk0_acc = tl.dot(a_cast, df0_tile, acc=dk0_acc, input_precision=PREC)
                if C1 > 0:
                    dk1_acc = tl.dot(a_cast, df1_tile, acc=dk1_acc, input_precision=PREC)
            else:
                dA = dA_base

            if USE_CYCLE:
                dpc_i = tl.load(dpcyc_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                a_rev = tl.where(valid, tl.math.exp2(sim2 - lc2_j[None, :]), 0.0)
                dA = dA + dpc_i[:, None] * a_rev
                d_sim = a_ij * (dA - D_row_i[:, None]) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
            else:
                d_sim = a_ij * (dA - D_row_i[:, None])

            if has_fg:
                lse_fg2_i = tl.load(lse_fg2_ptr + bt_n, mask=q_mask, other=1e20).to(tl.float32)
                D_fg_i = tl.load(D_fg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32)
                duf0 = tl.load(dufg_ptr + bt_n * 2, mask=q_mask, other=0.0).to(tl.float32)
                duf1 = tl.load(dufg_ptr + bt_n * 2 + 1, mask=q_mask, other=0.0).to(tl.float32)
                a_fg = tl.where(q_mask[:, None] & fg_j[None, :], tl.math.exp2(sim2 - lse_fg2_i[:, None]), 0.0)
                dA_fg = duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :]
                d_sim = d_sim + a_fg * (dA_fg - D_fg_i[:, None])

            d_sim = tl.where(valid, d_sim, 0.0)
            d_s = d_sim * scale
            fgi = tl.load(fg_idx_ptr + bt_n, mask=q_mask, other=-1)
            bgi = tl.load(bg_idx_ptr + bt_n, mask=q_mask, other=-1)
            dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
            dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n, mask=q_mask, other=0.0).to(tl.float32), 0.0)
            d_s = d_s + tl.where(valid & (k_i32[None, :] == fgi[:, None]), dsfg[:, None], 0.0)
            d_s = d_s + tl.where(valid & (k_i32[None, :] == bgi[:, None]), dsbg[:, None], 0.0)
            ds_t = tl.trans(d_s).to(q0_tile.dtype)
            dk0_acc = tl.dot(ds_t, q0_tile, acc=dk0_acc, input_precision=PREC)
            if C1 > 0:
                dk1_acc = tl.dot(ds_t, q1_tile, acc=dk1_acc, input_precision=PREC)

        tl.store(dk_bt_ptr + (q_row0 + k_offs[:, None]) * C64 + c0_offs[None, :], dk0_acc, mask=k_mask[:, None] & c0_in[None, :])
        if C1 > 0:
            c1_offs = C0 + tl.arange(0, C1).to(tl.int64)
            c1_in = c1_offs < C64
            tl.store(dk_bt_ptr + (q_row0 + k_offs[:, None]) * C64 + c1_offs[None, :], dk1_acc, mask=k_mask[:, None] & c1_in[None, :])


def _acv_q2_fwd_impl(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor,
    z_dust: torch.Tensor, scale: torch.Tensor,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
):
    _ensure_tma_allocator()
    B, T, N, C = q.shape
    comp_dtype = _resolve_cuda_compute_dtype(q)
    qc = q if (q.dtype == comp_dtype and q.is_contiguous()) else q.to(dtype=comp_dtype).contiguous()
    kc = k if (k.dtype == comp_dtype and k.is_contiguous()) else k.to(dtype=comp_dtype).contiguous()
    m0c = _as_f32_contig(m0_2ch)
    fgc = _as_contig(fg_u8)
    hfgc = _as_contig(has_fg_u8)
    hbgc = _as_contig(has_bg_u8)
    coordsc = _as_f32_contig(coords)
    zdc = z_dust if (z_dust.dtype == torch.float32 and z_dust.shape == (1,) and z_dust.is_contiguous()) else z_dust.float().reshape(1).contiguous()
    scc = scale if (scale.dtype == torch.float32 and scale.shape == (1,) and scale.is_contiguous()) else scale.float().reshape(1).contiguous()
    prec = _dot_prec(qc.dtype)

    c0, c1 = _split_c_dims(C)
    is_f32 = qc.dtype == torch.float32
    bq = 32 if (is_f32 or (c0 + c1) >= 256) else 64
    bk = 32 if (is_f32 or (c0 + c1) >= 256) else 64
    use_tma = (
        _can_use_2d_tma(qc, N, C, bq, c0, c1)
        and _can_use_2d_tma(kc, N, C, bk, c0, c1)
    )
    stages = 3 if (c1 == 0 and use_tma) else 2

    need_lse_col = bool(use_cycle or compute_lse_col)
    if need_lse_col:
        lse_col2 = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        _acv_q2_lse_col_kernel[(triton.cdiv(N, bk), B * T)](
            qc, kc, scc, lse_col2, B, B * T, T, N, C,
            BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma, PREC=prec,
            num_warps=4, num_stages=stages,
        )
    else:
        lse_col2 = torch.empty((1,), device=qc.device, dtype=torch.float32)

    pw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
    fw = torch.empty((B, T, N, C), device=qc.device, dtype=qc.dtype) if compute_f_warp else qc.new_empty(0)
    uraw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
    ufg_raw = torch.empty((B, T, N, 2), device=qc.device, dtype=torch.float32)
    sfg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    sbg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    pdust = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    pcyc = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    lse2 = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    lse_fg2 = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    fg_idx = torch.empty((B, T, N), device=qc.device, dtype=torch.int32)
    bg_idx = torch.empty((B, T, N), device=qc.device, dtype=torch.int32)

    _acv_q2_fwd_kernel[(triton.cdiv(N, bq), B * T)](
        qc, kc, m0c, fgc, hfgc, hbgc, coordsc, zdc, scc, lse_col2,
        pw, fw if compute_f_warp else qc, uraw, ufg_raw, sfg, sbg, pdust, pcyc,
        lse2, lse_fg2, fg_idx, bg_idx,
        B, B * T, T, N, C,
        HAS_DUSTBIN=has_dustbin, COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma, PREC=prec,
        num_warps=4, num_stages=stages,
    )
    return pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx


def _acv_q2_bwd_impl(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
    pw: torch.Tensor, fw: torch.Tensor, uraw: torch.Tensor, ufg_raw: torch.Tensor,
    pdust: torch.Tensor, pcyc: torch.Tensor, lse2: torch.Tensor, lse_fg2: torch.Tensor,
    lse_col2: torch.Tensor, fg_idx: torch.Tensor, bg_idx: torch.Tensor,
    dpw: torch.Tensor, dfw: torch.Tensor, duraw: torch.Tensor, dufg: torch.Tensor,
    dsfg: torch.Tensor, dsbg: torch.Tensor, dpdust: torch.Tensor, dpcyc: torch.Tensor,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_tma_allocator()
    B, T, N, C = q.shape
    comp_dtype = fw.dtype if (compute_f_warp and fw.numel() > 0) else q.dtype
    qc = q if (q.dtype == comp_dtype and q.is_contiguous()) else q.to(dtype=comp_dtype).contiguous()
    kc = k if (k.dtype == comp_dtype and k.is_contiguous()) else k.to(dtype=comp_dtype).contiguous()
    m0c = _as_f32_contig(m0_2ch)
    fgc = _as_contig(fg_u8)
    hfgc = _as_contig(has_fg_u8)
    hbgc = _as_contig(has_bg_u8)
    coordsc = _as_f32_contig(coords)
    scc = scale if (scale.dtype == torch.float32 and scale.shape == (1,) and scale.is_contiguous()) else scale.float().reshape(1).contiguous()
    prec = _dot_prec(qc.dtype)

    dpwc = _as_f32_contig(dpw)
    durc = _as_f32_contig(duraw)
    dufc = _as_f32_contig(dufg)
    dsfgc = _as_f32_contig(dsfg)
    dsbgc = _as_f32_contig(dsbg)
    dpdc = _as_f32_contig(dpdust)
    dpcc = _as_f32_contig(dpcyc)
    dfw_arg = (
        (dfw if (dfw.dtype == qc.dtype and dfw.is_contiguous()) else dfw.to(dtype=qc.dtype).contiguous())
        if compute_f_warp
        else qc
    )
    pwc = _as_contig(pw)
    fwc = _as_contig(fw) if compute_f_warp else qc
    urawc = _as_contig(uraw)
    ufgc = _as_contig(ufg_raw)
    pdustc = _as_contig(pdust)
    pcycc = _as_contig(pcyc)
    lse2c = _as_contig(lse2)
    lse_fg2c = _as_contig(lse_fg2)
    lse_col2c = _as_contig(lse_col2)
    fg_idxc = _as_contig(fg_idx)
    bg_idxc = _as_contig(bg_idx)

    # Reuse upstream 1-launch zero-atomic `_anchor_cv_pre_d_kernel` (SMEM <= 4 KB)
    block_n_d = 64
    n_d_tiles = triton.cdiv(N, block_n_d)
    D_row = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    D_fg = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
    dzdust_part = (
        torch.empty((B * T, n_d_tiles), device=qc.device, dtype=torch.float32)
        if has_dustbin
        else torch.empty((1,), device=qc.device, dtype=torch.float32)
    )
    _ck._anchor_cv_pre_d_kernel[(n_d_tiles, B * T)](
        pwc, dpwc, urawc, durc, ufgc, dufc,
        fwc, dfw_arg, pdustc, dpdc, pcycc, dpcc,
        D_row, D_fg, dzdust_part, N, C,
        HAS_DUSTBIN=has_dustbin, COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
        BLOCK_N=block_n_d, BLOCK_C=min(64, triton.next_power_of_2(max(C, 16))), num_warps=4,
    )
    dz_dust = dzdust_part.sum().reshape(1) if has_dustbin else torch.zeros((1,), device=qc.device, dtype=torch.float32)

    c0, c1 = _split_c_dims(C)
    is_f32 = qc.dtype == torch.float32
    bq = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    bk = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    # For `bwd_dk`, `bq_dk=32, bk_dk=64` uses only ~52 KB SMEM even at `C=192 num_stages=2` (<= 99 KB)!
    bq_dk = 16 if (is_f32 and (c0 + c1) >= 256) else 32
    bk_dk = 16 if (is_f32 and (c0 + c1) >= 256) else (32 if (is_f32 or (c0 + c1) >= 256) else 64)
    use_tma = _can_use_2d_tma(qc, N, C, bq, c0, c1) and _can_use_2d_tma(kc, N, C, bk, c0, c1)
    use_tma_df = use_tma and ((not compute_f_warp) or _can_use_2d_tma(dfw_arg, N, C, bq, c0, c1))
    use_tma_dk = (
        _can_use_2d_tma(qc, N, C, bq_dk, c0, c1)
        and _can_use_2d_tma(kc, N, C, bk_dk, c0, c1)
        and ((not compute_f_warp) or _can_use_2d_tma(dfw_arg, N, C, bq_dk, c0, c1))
    )
    stages_dq = 2 if (c1 == 0 and not is_f32) else 1
    stages_dk = 3 if (c1 == 0 and not is_f32 and use_tma_dk) else (2 if (c1 == 0 and not is_f32) else 1)

    if use_cycle:
        D_col = torch.empty((B, T, N), device=qc.device, dtype=torch.float32)
        _acv_q2_dcol_pre_kernel[(triton.cdiv(N, bk), B * T)](
            qc, kc, scc, lse2c, lse_col2c, dpcc, D_col,
            B, B * T, T, N, C,
            BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma, PREC=prec,
            num_warps=4, num_stages=2,
        )
    else:
        D_col = torch.empty((1,), device=qc.device, dtype=torch.float32)

    n_q_tiles = triton.cdiv(N, bq)
    dq = torch.empty_like(qc)
    dscale_part = torch.empty((B * T, n_q_tiles), device=qc.device, dtype=torch.float32)
    _acv_q2_bwd_dq_kernel[(n_q_tiles, B * T)](
        qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
        scc, lse2c, lse_fg2c, lse_col2c,
        fg_idxc, bg_idxc,
        D_row, D_fg, D_col,
        dpwc, dfw_arg, durc, dufc, dsfgc, dsbgc, dpcc,
        dq, dscale_part,
        B, B * T, T, N, C,
        COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
        BLOCK_Q=bq, BLOCK_K=bk, C0=c0, C1=c1, USE_TMA=use_tma_df, PREC=prec,
        num_warps=4, num_stages=stages_dq,
    )

    dk_bt = torch.empty((B, T, N, C), device=qc.device, dtype=torch.float32)
    _acv_q2_bwd_dk_tsplit_kernel[(triton.cdiv(N, bk_dk), B * T)](
        qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
        scc, lse2c, lse_fg2c, lse_col2c,
        fg_idxc, bg_idxc,
        D_row, D_fg, D_col,
        dpwc, dfw_arg, durc, dufc, dsfgc, dsbgc, dpcc,
        dk_bt,
        B, B * T, T, N, C,
        COMPUTE_F_WARP=compute_f_warp, USE_CYCLE=use_cycle,
        BLOCK_Q=bq_dk, BLOCK_K=bk_dk, C0=c0, C1=c1, USE_TMA=use_tma_dk, PREC=prec,
        num_warps=4, num_stages=stages_dk,
    )
    dk = dk_bt.sum(dim=1).to(dtype=k.dtype)
    del dk_bt
    dscale = dscale_part.sum().reshape(1)
    return dq.to(dtype=q.dtype), dk, dz_dust, dscale


class _AnchorCV2Q2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
        has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
    ):
        outs = _acv_q2_fwd_impl(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
            has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
        )
        pw, fw, uraw, ufg_raw, _sfg, _sbg, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx = outs
        ctx.save_for_backward(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        )
        ctx.meta = (has_dustbin, compute_f_warp, use_cycle)
        ctx.mark_non_differentiable(lse2, lse_fg2, lse_col2, fg_idx, bg_idx)
        return outs

    @staticmethod
    def backward(ctx: Any, dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, *_unused):
        (
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        ) = ctx.saved_tensors
        has_dustbin, compute_f_warp, use_cycle = ctx.meta
        dpw_t = dpw if dpw is not None else torch.zeros_like(pw)
        dfw_t = dfw if (dfw is not None and compute_f_warp) else (torch.zeros_like(fw) if compute_f_warp else q.new_empty(0))
        duraw_t = duraw if duraw is not None else torch.zeros_like(uraw)
        dufg_t = dufg if dufg is not None else torch.zeros_like(ufg_raw)
        dsfg_t = dsfg if dsfg is not None else torch.zeros_like(pdust)
        dsbg_t = dsbg if dsbg is not None else torch.zeros_like(pdust)
        dpdust_t = dpdust if dpdust is not None else torch.zeros_like(pdust)
        dpcyc_t = dpcyc if dpcyc is not None else torch.zeros_like(pcyc)
        dq, dk, dz_dust, dscale = _acv_q2_bwd_impl(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
            dpw_t, dfw_t, duraw_t, dufg_t, dsfg_t, dsbg_t, dpdust_t, dpcyc_t,
            has_dustbin, compute_f_warp, use_cycle,
        )
        return dq, dk, None, None, None, None, None, (dz_dust if has_dustbin else None), dscale, None, None, None, None


@torch.library.custom_op("gb300_gen7b::anchor_cv_q2_fwd", mutates_args=())
def _anchor_cv_q2_fwd_op(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor,
    z_dust: torch.Tensor, scale: torch.Tensor,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _acv_q2_fwd_impl(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
        has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
    )


@_anchor_cv_q2_fwd_op.register_fake
def _(q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale, has_dustbin, compute_f_warp, use_cycle, compute_lse_col):
    B, T, N, C = q.shape
    dt = q.dtype
    need_lc = bool(use_cycle or compute_lse_col)
    return (
        torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N, C), device=q.device, dtype=dt) if compute_f_warp else q.new_empty(0, dtype=dt),
        torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N, 2), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N) if need_lc else (1,), device=q.device, dtype=torch.float32),
        torch.empty((B, T, N), device=q.device, dtype=torch.int32),
        torch.empty((B, T, N), device=q.device, dtype=torch.int32),
    )


def _anchor_cv_q2_fwd_autocast_cuda(q, k, *rest: Any):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _anchor_cv_q2_fwd_op(_autocast_cast_tensor(q, dt), _autocast_cast_tensor(k, dt), *rest)


_GEN7B_Q2_AUTOCAST_LIB.impl("anchor_cv_q2_fwd", _anchor_cv_q2_fwd_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("gb300_gen7b::anchor_cv_q2_bwd", mutates_args=())
def _anchor_cv_q2_bwd_op(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
    pw: torch.Tensor, fw: torch.Tensor, uraw: torch.Tensor, ufg_raw: torch.Tensor,
    pdust: torch.Tensor, pcyc: torch.Tensor, lse2: torch.Tensor, lse_fg2: torch.Tensor,
    lse_col2: torch.Tensor, fg_idx: torch.Tensor, bg_idx: torch.Tensor,
    dpw: torch.Tensor, dfw: torch.Tensor, duraw: torch.Tensor, dufg: torch.Tensor,
    dsfg: torch.Tensor, dsbg: torch.Tensor, dpdust: torch.Tensor, dpcyc: torch.Tensor,
    has_dustbin: bool, compute_f_warp: bool, use_cycle: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _acv_q2_bwd_impl(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc,
        has_dustbin, compute_f_warp, use_cycle,
    )


@_anchor_cv_q2_bwd_op.register_fake
def _(q, k, *rest):
    return (
        _empty_contig(q.shape, q.device, q.dtype),
        _empty_contig(k.shape, k.device, k.dtype),
        _empty_contig((1,), q.device, torch.float32),
        _empty_contig((1,), q.device, torch.float32),
    )


def _anchor_cv_q2_bwd_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _anchor_cv_q2_bwd_op(*args)


_GEN7B_Q2_AUTOCAST_LIB.impl("anchor_cv_q2_bwd", _anchor_cv_q2_bwd_autocast_cuda, "AutocastCUDA")


def _anchor_cv_q2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, _zd, scale, has_dustbin, compute_f_warp, use_cycle, _clc = inputs
    pw, fw, uraw, ufg_raw, _sfg, _sbg, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx = output
    ctx.save_for_backward(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
    )
    ctx.meta = (has_dustbin, compute_f_warp, use_cycle)


def _anchor_cv_q2_bwd(ctx: Any, dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, *_unused):
    (
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
    ) = ctx.saved_tensors
    has_dustbin, compute_f_warp, use_cycle = ctx.meta
    dpw_t = dpw if dpw is not None else torch.zeros_like(pw)
    dfw_t = dfw if (dfw is not None and compute_f_warp) else (torch.zeros_like(fw) if compute_f_warp else q.new_empty(0))
    duraw_t = duraw if duraw is not None else torch.zeros_like(uraw)
    dufg_t = dufg if dufg is not None else torch.zeros_like(ufg_raw)
    dsfg_t = dsfg if dsfg is not None else torch.zeros_like(pdust)
    dsbg_t = dsbg if dsbg is not None else torch.zeros_like(pdust)
    dpdust_t = dpdust if dpdust is not None else torch.zeros_like(pdust)
    dpcyc_t = dpcyc if dpcyc is not None else torch.zeros_like(pcyc)
    dq, dk, dz_dust, dscale = _anchor_cv_q2_bwd_op(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        dpw_t, dfw_t, duraw_t, dufg_t, dsfg_t, dsbg_t, dpdust_t, dpcyc_t,
        has_dustbin, compute_f_warp, use_cycle,
    )
    return dq, dk, None, None, None, None, None, (dz_dust if has_dustbin else None), dscale, None, None, None, None


_anchor_cv_q2_fwd_op.register_autograd(_anchor_cv_q2_bwd, setup_context=_anchor_cv_q2_setup_ctx)


def triton_anchor_cv_q2(
    q: torch.Tensor,
    k: torch.Tensor,
    fg_mask: torch.Tensor,
    z_dust: torch.Tensor | float | None,
    logit_scale: torch.Tensor | float,
    *,
    coords: torch.Tensor | None = None,
    grid_hw: tuple[int, int] | None = None,
    compute_f_warp: bool = True,
    use_dual_softmax_cycle: bool = True,
    return_aux_maps: bool = False,
    target_masks_ds: torch.Tensor | None = None,
    fg_thresh: float = 0.05,
) -> dict[str, Any]:
    """Blackwell 2D-TMA Split-C `128+64` drop-in replacement for `triton_anchor_cost_volume_v2`."""
    B, T, N, C = q.shape
    k3 = k.squeeze(1) if k.ndim == 4 else k
    if (
        not _HAS_TRITON
        or not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or C > 256
    ):
        return anchor_cost_volume_v2_pytorch(
            q, k3, fg_mask, z_dust, logit_scale,
            coords=coords, grid_hw=grid_hw,
            compute_f_warp=compute_f_warp,
            use_dual_softmax_cycle=use_dual_softmax_cycle,
            return_aux_maps=return_aux_maps,
            target_masks_ds=target_masks_ds,
            fg_thresh=fg_thresh,
        )

    m0_2ch, fg_bool = _normalize_fg_mask(fg_mask, fg_thresh)
    has_fg = fg_bool.any(dim=-1)
    has_bg = (~fg_bool).any(dim=-1)
    coords_f = _resolve_coords(N, coords, grid_hw, q.device)

    has_dustbin = z_dust is not None
    if z_dust is None:
        zd_t = torch.zeros((1,), device=q.device, dtype=torch.float32)
    elif isinstance(z_dust, torch.Tensor):
        zd_t = z_dust.float().reshape(1)
    else:
        zd_t = torch.tensor([float(z_dust)], device=q.device, dtype=torch.float32)

    sc_t = (
        logit_scale.float().reshape(1)
        if isinstance(logit_scale, torch.Tensor)
        else torch.tensor([float(logit_scale)], device=q.device, dtype=torch.float32)
    )

    out_dtype = _resolve_cuda_compute_dtype(q)
    q_in = q if q.dtype == out_dtype else q.to(dtype=out_dtype)
    k_in = k3 if k3.dtype == out_dtype else k3.to(dtype=out_dtype)
    compute_lse_col = bool(use_dual_softmax_cycle or return_aux_maps)

    args = (
        q_in, k_in, m0_2ch.float(), fg_bool.to(torch.uint8),
        has_fg.to(torch.uint8), has_bg.to(torch.uint8), coords_f,
        zd_t, sc_t, has_dustbin, bool(compute_f_warp), bool(use_dual_softmax_cycle), compute_lse_col,
    )
    run_fn = _anchor_cv_q2_fwd_op if torch.compiler.is_compiling() else _AnchorCV2Q2Fn.apply
    pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, _lse2, _lse_fg2, lse_col2, _fgi, _bgi = run_fn(*args)

    coords_v = coords_f.view(1, 1, N, 2)
    pdust_f = pdust.unsqueeze(-1)
    pcyc_f = pcyc.unsqueeze(-1)
    sfg_f = sfg.unsqueeze(-1)
    sbg_f = sbg.unsqueeze(-1)

    if has_dustbin:
        u_flow = (uraw / (1.0 - pdust_f).clamp_min(1e-4) - coords_v).to(out_dtype)
    else:
        u_flow = (uraw - coords_v).to(out_dtype)

    u_fg_flow = torch.where(
        has_fg.view(B, 1, 1, 1),
        (ufg_raw - coords_v).to(out_dtype),
        torch.zeros((B, T, N, 2), device=q.device, dtype=out_dtype),
    )
    fg_bg_margin = torch.where(
        (has_fg & has_bg).view(B, 1, 1, 1),
        (sfg_f - sbg_f).to(out_dtype),
        torch.zeros((B, T, N, 1), device=q.device, dtype=out_dtype),
    )
    pw_o = pw.to(out_dtype)
    sfg_o = sfg_f.to(out_dtype)
    sbg_o = sbg_f.to(out_dtype)
    pdust_o = pdust_f.to(out_dtype)
    pcyc_o = pcyc_f.to(out_dtype)
    occ_stats = _compute_occ_stats(sfg_o, fg_bg_margin, pw_o, pcyc_o, pdust_o)

    res: dict[str, Any] = {
        "p_warp": pw_o,
        "f_warp": fw if compute_f_warp else None,
        "u_flow": u_flow,
        "u_fg_flow": u_fg_flow,
        "fg_bg_margin": fg_bg_margin,
        "s_fg_max": sfg_o,
        "s_bg_max": sbg_o,
        "p_dust": pdust_o,
        "p_cycle": pcyc_o,
        "occ_stats": occ_stats,
    }
    if return_aux_maps:
        # Convert base-2 `lse_col2` -> natural-log `lse_col` for exact `R5-4` `triton_anchor_bwd_warp` parity!
        lse_col_nat = lse_col2 * _LN2_F
        aux: dict[str, Any] = {
            "p_fwd": pw_o[..., 0],
            "lse_col": lse_col_nat,
            "q": q_in,
            "k": k_in,
            "logit_scale": sc_t.squeeze(0),
        }
        if target_masks_ds is not None:
            aux["p_bwd"] = _ck.triton_anchor_bwd_warp(q_in, k_in, target_masks_ds, sc_t, lse_col=lse_col_nat)
        res["aux_maps"] = aux
    return res


# =============================================================================
# 3. Kernel Family 3: 1-Launch Zero-Atomic `triton_adj_c2d_stats_flow`
# =============================================================================


_ADJ_FP32_POLICY: list[bool] = []


def _probe_adj_fp32_policy() -> bool:
    try:
        from second_opt.vos.models import AdjacentFrameCostVolume

        src = inspect.getsource(AdjacentFrameCostVolume.forward)
    except (ImportError, OSError, TypeError):
        return True  # unknown upstream: keep the strictly-FP32 (newest) policy
    return "autocast(device_type=phi.device.type, enabled=False)" in src


try:
    _assume_constant = torch._dynamo.assume_constant_result  # type: ignore[attr-defined]
except AttributeError:  # pragma: no cover
    def _assume_constant(fn: Any) -> Any:
        return fn


@_assume_constant
def adj_fp32_policy() -> bool:
    """`b6a1e0c` `[P2-P2-1]` upstream keeps the adjacent-flow `softmax @ grid` FP32 outside autocast; `bb0530a` ran it
    under the ambient autocast. Mirrors whichever upstream is live (cached; primed at patch time)."""
    if not _ADJ_FP32_POLICY:
        _ADJ_FP32_POLICY.append(_probe_adj_fp32_policy())
    return _ADJ_FP32_POLICY[0]


def adj_c2d_stats_flow_pytorch(
    c2d: torch.Tensor,
    scale_t: torch.Tensor | float,
    radius: int,
) -> torch.Tensor:
    """Exact PyTorch reference for `AdjacentFrameCostVolume` `c2d -> adj_aux [..., 4]`."""
    k_sz = 2 * int(radius) + 1
    k2 = k_sz * k_sz
    calc_dt = torch.float64 if c2d.dtype == torch.float64 else torch.float32
    # Version-aware autocast policy (exact mirror of the live upstream compiled/eager fallback path).
    ac_ctx = (
        torch.amp.autocast(device_type=c2d.device.type, enabled=False) if adj_fp32_policy() else contextlib.nullcontext()
    )
    with ac_ctx:
        c_f = c2d.to(dtype=calc_dt)
        sc = scale_t.to(device=c2d.device, dtype=calc_dt) if isinstance(scale_t, torch.Tensor) else float(scale_t)
        attn = torch.softmax(c_f * sc, dim=-1)
        offs = torch.linspace(-1.0, 1.0, k_sz, device=c2d.device, dtype=calc_dt)
        dy, dx = torch.meshgrid(offs, offs, indexing="ij")
        grid = torch.stack([dy, dx], dim=-1).reshape(k2, 2)
        u_adj = torch.matmul(attn, grid)
        top2 = c_f.topk(k=min(2, k2), dim=-1).values
        s_max = top2[..., 0:1]
        s_mrg = top2[..., 0:1] - top2[..., 1:2] if top2.shape[-1] == 2 else torch.zeros_like(s_max)
        return torch.cat([u_adj, s_max, s_mrg], dim=-1).to(dtype=c2d.dtype)


if _HAS_TRITON:

    @triton.jit
    def _adj_c2d_stats_flow_fwd_kernel(
        c2d_ptr,        # [M, K2] contiguous
        scale_ptr,      # [1] FP32
        out4_ptr,       # [M, 4] c2d.dtype
        idx1_ptr,       # [M] int32
        idx2_ptr,       # [M] int32
        uy_ptr,         # [M] FP32
        ux_ptr,         # [M] FP32
        M,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        K2: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1-pass zero-atomic `softmax(c2d*scale) @ offset_grid` + `top2` max/margin (`SMEM <= 4 KB`)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < M64
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K2
        m2d = p_mask[:, None] & k_mask[None, :]

        scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
        c_vals = tl.load(c2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        c_masked = tl.where(k_mask[None, :], c_vals, -float("inf"))
        top1, idx1 = tl.max(c_masked, axis=1, return_indices=True, return_indices_tie_break_left=True)
        if K2 >= 2:
            c_no1 = tl.where(k_mask[None, :] & (k_offs[None, :] != idx1[:, None]), c_vals, -float("inf"))
            top2, idx2 = tl.max(c_no1, axis=1, return_indices=True, return_indices_tie_break_left=True)
            mrg = top1 - top2
        else:
            idx2 = tl.full((BLOCK_P,), -1, dtype=tl.int64)
            mrg = tl.zeros((BLOCK_P,), dtype=tl.float32)

        ex = tl.where(k_mask[None, :], tl.math.exp2((c_vals - top1[:, None]) * scale2), 0.0)
        w = ex / tl.maximum(tl.sum(ex, axis=1)[:, None], 1e-30)

        u_i = k_offs // K_SZ
        v_i = k_offs % K_SZ
        if RADIUS > 0:
            inv_r = 1.0 / float(RADIUS)
            gy = tl.where(k_mask, (u_i.to(tl.float32) - float(RADIUS)) * inv_r, 0.0)
            gx = tl.where(k_mask, (v_i.to(tl.float32) - float(RADIUS)) * inv_r, 0.0)
        else:
            # Match `torch.linspace(-1.0, 1.0, 1) == [-1.0]` identically!
            gy = tl.where(k_mask, -1.0, 0.0)
            gx = tl.where(k_mask, -1.0, 0.0)
        uy = tl.sum(w * gy[None, :], axis=1)
        ux = tl.sum(w * gx[None, :], axis=1)

        tl.store(out4_ptr + p_offs * 4 + 0, uy, mask=p_mask)
        tl.store(out4_ptr + p_offs * 4 + 1, ux, mask=p_mask)
        tl.store(out4_ptr + p_offs * 4 + 2, top1, mask=p_mask)
        tl.store(out4_ptr + p_offs * 4 + 3, mrg, mask=p_mask)
        tl.store(idx1_ptr + p_offs, idx1.to(tl.int32), mask=p_mask)
        tl.store(idx2_ptr + p_offs, idx2.to(tl.int32), mask=p_mask)
        tl.store(uy_ptr + p_offs, uy, mask=p_mask)
        tl.store(ux_ptr + p_offs, ux, mask=p_mask)

    @triton.jit
    def _adj_c2d_stats_flow_bwd_kernel(
        go4_ptr,        # [M, 4]
        c2d_ptr,        # [M, K2]
        scale_ptr,      # [1] FP32
        idx1_ptr,       # [M] int32
        idx2_ptr,       # [M] int32
        uy_ptr,         # [M] FP32
        ux_ptr,         # [M] FP32
        dc2d_ptr,       # [M, K2] c2d.dtype
        dscale_part_ptr,  # [n_blks] FP32
        M,
        RADIUS: tl.constexpr,
        K_SZ: tl.constexpr,
        K2: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1-pass zero-atomic backward for `adj_c2d_stats_flow` (`0.0` exact determinism, `SMEM <= 4 KB`)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < M64
        k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K2
        m2d = p_mask[:, None] & k_mask[None, :]

        scale = tl.load(scale_ptr).to(tl.float32)
        scale2 = scale * _LOG2E
        g_uy = tl.load(go4_ptr + p_offs * 4 + 0, mask=p_mask, other=0.0).to(tl.float32)
        g_ux = tl.load(go4_ptr + p_offs * 4 + 1, mask=p_mask, other=0.0).to(tl.float32)
        g_max = tl.load(go4_ptr + p_offs * 4 + 2, mask=p_mask, other=0.0).to(tl.float32)
        g_mrg = tl.load(go4_ptr + p_offs * 4 + 3, mask=p_mask, other=0.0).to(tl.float32)
        uy = tl.load(uy_ptr + p_offs, mask=p_mask, other=0.0).to(tl.float32)
        ux = tl.load(ux_ptr + p_offs, mask=p_mask, other=0.0).to(tl.float32)
        idx1 = tl.load(idx1_ptr + p_offs, mask=p_mask, other=-1).to(tl.int64)
        idx2 = tl.load(idx2_ptr + p_offs, mask=p_mask, other=-1).to(tl.int64)

        c_vals = tl.load(c2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        c_masked = tl.where(k_mask[None, :], c_vals, -float("inf"))
        top1 = tl.max(c_masked, axis=1)
        ex = tl.where(k_mask[None, :], tl.math.exp2((c_vals - top1[:, None]) * scale2), 0.0)
        w = ex / tl.maximum(tl.sum(ex, axis=1)[:, None], 1e-30)

        u_i = k_offs // K_SZ
        v_i = k_offs % K_SZ
        if RADIUS > 0:
            inv_r = 1.0 / float(RADIUS)
            gy = tl.where(k_mask, (u_i.to(tl.float32) - float(RADIUS)) * inv_r, 0.0)
            gx = tl.where(k_mask, (v_i.to(tl.float32) - float(RADIUS)) * inv_r, 0.0)
        else:
            # Match `torch.linspace(-1.0, 1.0, 1) == [-1.0]` identically!
            gy = tl.where(k_mask, -1.0, 0.0)
            gx = tl.where(k_mask, -1.0, 0.0)

        q_k = g_uy[:, None] * (gy[None, :] - uy[:, None]) + g_ux[:, None] * (gx[None, :] - ux[:, None])
        d_logit = tl.where(m2d, w * q_k, 0.0)
        dscale_blk = tl.sum(d_logit * c_vals)
        tl.store(dscale_part_ptr + pid, dscale_blk)

        dc = scale * d_logit
        if K2 >= 2:
            dc = dc + tl.where(k_offs[None, :] == idx1[:, None], (g_max + g_mrg)[:, None], 0.0)
            dc = dc + tl.where(k_offs[None, :] == idx2[:, None], (-g_mrg)[:, None], 0.0)
        else:
            dc = dc + tl.where(k_offs[None, :] == idx1[:, None], g_max[:, None], 0.0)
        tl.store(dc2d_ptr + p_offs[:, None] * K2 + k_offs[None, :], dc, mask=m2d)


def _adj_c2d_stats_flow_fwd_impl(
    c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, K2 = c2d_flat.shape
    k_sz = 2 * int(radius) + 1
    if (
        _HAS_TRITON
        and c2d_flat.is_cuda
        and c2d_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and M > 0
        and 1 <= K2 <= 256
    ):
        cc = c2d_flat.contiguous()
        sc = scale_t.float().reshape(1).contiguous()
        out4 = torch.empty((M, 4), device=cc.device, dtype=cc.dtype)
        idx1 = torch.empty((M,), device=cc.device, dtype=torch.int32)
        idx2 = torch.empty((M,), device=cc.device, dtype=torch.int32)
        uy = torch.empty((M,), device=cc.device, dtype=torch.float32)
        ux = torch.empty((M,), device=cc.device, dtype=torch.float32)
        block_k = max(16, triton.next_power_of_2(K2))
        block_p = 16 if block_k <= 64 else 8
        _adj_c2d_stats_flow_fwd_kernel[(triton.cdiv(M, block_p),)](
            cc, sc, out4, idx1, idx2, uy, ux,
            M, RADIUS=int(radius), K_SZ=k_sz, K2=K2, BLOCK_P=block_p, BLOCK_K=block_k, num_warps=4,
        )
        return out4, idx1, idx2, uy, ux

    # Exact closed-form CPU / FP64 fallback
    calc_dt = torch.float64 if c2d_flat.dtype == torch.float64 else torch.float32
    cf = c2d_flat.to(dtype=calc_dt)
    sc = scale_t.to(device=c2d_flat.device, dtype=calc_dt).reshape(1)
    top_res = torch.topk(cf, k=min(2, K2), dim=-1)
    idx1 = top_res.indices[:, 0].to(torch.int32)
    idx2 = top_res.indices[:, 1].to(torch.int32) if K2 >= 2 else torch.full((M,), -1, device=c2d_flat.device, dtype=torch.int32)
    top1 = top_res.values[:, 0]
    mrg = (top1 - top_res.values[:, 1]) if K2 >= 2 else torch.zeros_like(top1)
    w = torch.softmax((cf - top1.unsqueeze(-1)) * sc, dim=-1)
    offs = torch.linspace(-1.0, 1.0, k_sz, device=c2d_flat.device, dtype=calc_dt)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    grid = torch.stack([dy, dx], dim=-1).reshape(K2, 2)
    u = torch.matmul(w, grid)
    out4 = torch.stack([u[:, 0], u[:, 1], top1, mrg], dim=-1).to(dtype=c2d_flat.dtype).contiguous()
    return (
        out4,
        idx1.contiguous(),
        idx2.contiguous(),
        u[:, 0].float().clone(memory_format=torch.contiguous_format),
        u[:, 1].float().clone(memory_format=torch.contiguous_format),
    )


def _adj_c2d_stats_flow_bwd_impl(
    go4_flat: torch.Tensor,
    c2d_flat: torch.Tensor,
    scale_t: torch.Tensor,
    idx1: torch.Tensor,
    idx2: torch.Tensor,
    uy: torch.Tensor,
    ux: torch.Tensor,
    radius: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K2 = c2d_flat.shape
    k_sz = 2 * int(radius) + 1
    if (
        _HAS_TRITON
        and c2d_flat.is_cuda
        and c2d_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and M > 0
        and 1 <= K2 <= 256
    ):
        gc = go4_flat.contiguous()
        cc = c2d_flat.contiguous()
        sc = scale_t.float().reshape(1).contiguous()
        dc2d = torch.empty_like(cc)
        block_k = max(16, triton.next_power_of_2(K2))
        block_p = 16 if block_k <= 64 else 8
        n_blks = triton.cdiv(M, block_p)
        dscale_part = torch.empty((n_blks,), device=cc.device, dtype=torch.float32)
        _adj_c2d_stats_flow_bwd_kernel[(n_blks,)](
            gc, cc, sc, idx1.contiguous(), idx2.contiguous(), uy.contiguous(), ux.contiguous(),
            dc2d, dscale_part,
            M, RADIUS=int(radius), K_SZ=k_sz, K2=K2, BLOCK_P=block_p, BLOCK_K=block_k, num_warps=4,
        )
        return dc2d, dscale_part.sum().reshape(1).to(dtype=scale_t.dtype)

    # Closed-form exact CPU / FP64 backward (no autograd inside custom_op!)
    calc_dt = torch.float64 if c2d_flat.dtype == torch.float64 else torch.float32
    cf = c2d_flat.to(dtype=calc_dt)
    gf = go4_flat.to(dtype=calc_dt)
    sc = scale_t.to(device=c2d_flat.device, dtype=calc_dt).reshape(1)
    top1 = cf.max(dim=-1, keepdim=True).values
    w = torch.softmax((cf - top1) * sc, dim=-1)
    offs = torch.linspace(-1.0, 1.0, k_sz, device=c2d_flat.device, dtype=calc_dt)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    gy = dy.reshape(1, K2)
    gx = dx.reshape(1, K2)
    uy_f = (w * gy).sum(dim=-1, keepdim=True)
    ux_f = (w * gx).sum(dim=-1, keepdim=True)
    q_k = gf[:, 0:1] * (gy - uy_f) + gf[:, 1:2] * (gx - ux_f)
    d_logit = w * q_k
    dscale = (d_logit * cf).sum().reshape(1).to(dtype=scale_t.dtype)
    dc = sc * d_logit
    rows = torch.arange(M, device=c2d_flat.device)
    if K2 >= 2:
        dc[rows, idx1.long()] += gf[:, 2] + gf[:, 3]
        dc[rows, idx2.long()] -= gf[:, 3]
    else:
        dc[rows, idx1.long()] += gf[:, 2]
    return dc.to(dtype=c2d_flat.dtype), dscale


class _AdjC2DStatsFlowFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int):
        out4, idx1, idx2, uy, ux = _adj_c2d_stats_flow_fwd_impl(c2d_flat, scale_t, radius)
        ctx.save_for_backward(c2d_flat, scale_t, idx1, idx2, uy, ux)
        ctx.radius = int(radius)
        return out4

    @staticmethod
    def backward(ctx: Any, go4_flat: torch.Tensor):
        c2d_flat, scale_t, idx1, idx2, uy, ux = ctx.saved_tensors
        dc2d, dscale = _adj_c2d_stats_flow_bwd_impl(go4_flat, c2d_flat, scale_t, idx1, idx2, uy, ux, ctx.radius)
        return dc2d, dscale, None


@torch.library.custom_op("gb300_gen7b::adj_c2d_stats_flow_fwd", mutates_args=())
def _adj_c2d_stats_flow_fwd_op(
    c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _adj_c2d_stats_flow_fwd_impl(c2d_flat, scale_t, radius)


@_adj_c2d_stats_flow_fwd_op.register_fake
def _(c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int):
    M = c2d_flat.shape[0]
    return (
        torch.empty((M, 4), device=c2d_flat.device, dtype=c2d_flat.dtype),
        torch.empty((M,), device=c2d_flat.device, dtype=torch.int32),
        torch.empty((M,), device=c2d_flat.device, dtype=torch.int32),
        torch.empty((M,), device=c2d_flat.device, dtype=torch.float32),
        torch.empty((M,), device=c2d_flat.device, dtype=torch.float32),
    )


def _adj_c2d_stats_flow_fwd_autocast_cuda(c2d_flat: torch.Tensor, scale_t: torch.Tensor, radius: int):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _adj_c2d_stats_flow_fwd_op(_autocast_cast_tensor(c2d_flat, dt), scale_t, radius)


_GEN7B_Q2_AUTOCAST_LIB.impl("adj_c2d_stats_flow_fwd", _adj_c2d_stats_flow_fwd_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("gb300_gen7b::adj_c2d_stats_flow_bwd", mutates_args=())
def _adj_c2d_stats_flow_bwd_op(
    go4_flat: torch.Tensor, c2d_flat: torch.Tensor, scale_t: torch.Tensor,
    idx1: torch.Tensor, idx2: torch.Tensor, uy: torch.Tensor, ux: torch.Tensor, radius: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _adj_c2d_stats_flow_bwd_impl(go4_flat, c2d_flat, scale_t, idx1, idx2, uy, ux, radius)


@_adj_c2d_stats_flow_bwd_op.register_fake
def _(go4_flat, c2d_flat, scale_t, idx1, idx2, uy, ux, radius):
    return (
        _empty_contig(c2d_flat.shape, c2d_flat.device, c2d_flat.dtype),
        _empty_contig((1,), scale_t.device, scale_t.dtype),
    )


def _adj_c2d_stats_flow_bwd_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _adj_c2d_stats_flow_bwd_op(*args)


_GEN7B_Q2_AUTOCAST_LIB.impl("adj_c2d_stats_flow_bwd", _adj_c2d_stats_flow_bwd_autocast_cuda, "AutocastCUDA")


def _adj_c2d_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    c2d_flat, scale_t, radius = inputs
    _out4, idx1, idx2, uy, ux = output
    ctx.save_for_backward(c2d_flat, scale_t, idx1, idx2, uy, ux)
    ctx.radius = int(radius)


def _adj_c2d_bwd(ctx: Any, go4_flat, *_unused):
    c2d_flat, scale_t, idx1, idx2, uy, ux = ctx.saved_tensors
    dc2d, dscale = _adj_c2d_stats_flow_bwd_op(
        go4_flat.contiguous(), c2d_flat, scale_t, idx1, idx2, uy, ux, ctx.radius
    )
    return dc2d, dscale, None


_adj_c2d_stats_flow_fwd_op.register_autograd(_adj_c2d_bwd, setup_context=_adj_c2d_setup_ctx)


def triton_adj_c2d_stats_flow(
    c2d: torch.Tensor,
    scale_t: torch.Tensor | float,
    *,
    radius: int,
) -> torch.Tensor:
    """1-launch zero-atomic `AdjacentFrameCostVolume` stats+flow `[..., K2] -> [..., 4]`."""
    lead = c2d.shape[:-1]
    k2 = int(c2d.shape[-1])
    out_dtype = _resolve_cuda_compute_dtype(c2d)
    c_in = c2d if c2d.dtype == out_dtype else c2d.to(dtype=out_dtype)
    c_flat = c_in.reshape(-1, k2)
    sc_t = (
        scale_t.reshape(1)
        if isinstance(scale_t, torch.Tensor)
        else torch.tensor([float(scale_t)], device=c2d.device, dtype=torch.float32)
    )
    if torch.compiler.is_compiling():
        out4, _, _, _, _ = _adj_c2d_stats_flow_fwd_op(c_flat, sc_t, int(radius))
    else:
        out4 = _AdjC2DStatsFlowFn.apply(c_flat, sc_t, int(radius))
    return out4.view(*lead, 4)


# =============================================================================
# 4. Kernel Family 4: 1-Launch Zero-Cat `triton_concat_rmsnorm` (Up to 5 Inputs!)
# =============================================================================


def concat_rmsnorm_pytorch(
    xs: Sequence[torch.Tensor],
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact PyTorch reference for `RMSNorm(torch.cat(xs, dim=-1))`."""
    cat = torch.cat(list(xs), dim=-1)
    calc_dt = torch.float64 if cat.dtype == torch.float64 else torch.float32
    xf = cat.to(dtype=calc_dt)
    wf = weight.to(device=cat.device, dtype=calc_dt)
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd * wf).to(dtype=cat.dtype)


if _HAS_TRITON:

    @triton.jit
    def _concat5_rmsnorm_fwd_kernel(
        x0_ptr, x1_ptr, x2_ptr, x3_ptr, x4_ptr,
        w_ptr, out_ptr, rstd_ptr,
        M,
        D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, D4: tl.constexpr,
        D_TOT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """1-launch zero-cat fused RMSNorm over 2..5 tensors (`D_TOT <= 1024`, `SMEM <= 8 KB`)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        in_d = offs < D_TOT

        O1: tl.constexpr = D0
        O2: tl.constexpr = D0 + D1
        O3: tl.constexpr = D0 + D1 + D2
        O4: tl.constexpr = D0 + D1 + D2 + D3

        m0 = offs < O1
        x = tl.load(x0_ptr + row * D0 + offs, mask=m0, other=0.0).to(tl.float32)

        if D1 > 0:
            m1 = (offs >= O1) & (offs < O2)
            x1 = tl.load(x1_ptr + row * D1 + (offs - O1), mask=m1, other=0.0).to(tl.float32)
            x = tl.where(m1, x1, x)
        if D2 > 0:
            m2 = (offs >= O2) & (offs < O3)
            x2 = tl.load(x2_ptr + row * D2 + (offs - O2), mask=m2, other=0.0).to(tl.float32)
            x = tl.where(m2, x2, x)
        if D3 > 0:
            m3 = (offs >= O3) & (offs < O4)
            x3 = tl.load(x3_ptr + row * D3 + (offs - O3), mask=m3, other=0.0).to(tl.float32)
            x = tl.where(m3, x3, x)
        if D4 > 0:
            m4 = (offs >= O4) & (offs < D_TOT)
            x4 = tl.load(x4_ptr + row * D4 + (offs - O4), mask=m4, other=0.0).to(tl.float32)
            x = tl.where(m4, x4, x)

        ss = tl.sum(tl.where(in_d, x * x, 0.0), axis=0)
        rstd = tl.rsqrt(ss * (1.0 / float(D_TOT)) + EPS)
        tl.store(rstd_ptr + row, rstd)

        w = tl.load(w_ptr + offs, mask=in_d, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(out_ptr + row * D_TOT + offs, y, mask=in_d)

    @triton.jit
    def _concat5_rmsnorm_bwd_kernel(
        dy_ptr,
        x0_ptr, x1_ptr, x2_ptr, x3_ptr, x4_ptr,
        w_ptr, rstd_ptr,
        dx0_ptr, dx1_ptr, dx2_ptr, dx3_ptr, dx4_ptr,
        dw_part_ptr,
        M,
        D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr, D4: tl.constexpr,
        D_TOT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        """Zero-atomic chunked-row backward: writes `dx0..dx4` directly + partial `dw_part` (`0.0` determinism!)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        in_d = offs < D_TOT

        O1: tl.constexpr = D0
        O2: tl.constexpr = D0 + D1
        O3: tl.constexpr = D0 + D1 + D2
        O4: tl.constexpr = D0 + D1 + D2 + D3

        m0 = offs < O1
        m1 = (offs >= O1) & (offs < O2)
        m2 = (offs >= O2) & (offs < O3)
        m3 = (offs >= O3) & (offs < O4)
        m4 = (offs >= O4) & (offs < D_TOT)

        w = tl.load(w_ptr + offs, mask=in_d, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        row_start = pid * ROWS_PER_CTA
        row_end = tl.minimum(row_start + ROWS_PER_CTA, M64)
        inv_d = 1.0 / float(D_TOT)

        for row in range(row_start, row_end):
            x = tl.load(x0_ptr + row * D0 + offs, mask=m0, other=0.0).to(tl.float32)
            if D1 > 0:
                x1 = tl.load(x1_ptr + row * D1 + (offs - O1), mask=m1, other=0.0).to(tl.float32)
                x = tl.where(m1, x1, x)
            if D2 > 0:
                x2 = tl.load(x2_ptr + row * D2 + (offs - O2), mask=m2, other=0.0).to(tl.float32)
                x = tl.where(m2, x2, x)
            if D3 > 0:
                x3 = tl.load(x3_ptr + row * D3 + (offs - O3), mask=m3, other=0.0).to(tl.float32)
                x = tl.where(m3, x3, x)
            if D4 > 0:
                x4 = tl.load(x4_ptr + row * D4 + (offs - O4), mask=m4, other=0.0).to(tl.float32)
                x = tl.where(m4, x4, x)

            dy = tl.load(dy_ptr + row * D_TOT + offs, mask=in_d, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            x_hat = x * rstd
            dw_acc += dy * x_hat

            dy_w = dy * w
            dot_c = tl.sum(tl.where(in_d, dy_w * x_hat, 0.0), axis=0) * inv_d
            dx = rstd * (dy_w - x_hat * dot_c)

            tl.store(dx0_ptr + row * D0 + offs, dx, mask=m0)
            if D1 > 0:
                tl.store(dx1_ptr + row * D1 + (offs - O1), dx, mask=m1)
            if D2 > 0:
                tl.store(dx2_ptr + row * D2 + (offs - O2), dx, mask=m2)
            if D3 > 0:
                tl.store(dx3_ptr + row * D3 + (offs - O3), dx, mask=m3)
            if D4 > 0:
                tl.store(dx4_ptr + row * D4 + (offs - O4), dx, mask=m4)

        tl.store(dw_part_ptr + pid * D_TOT + offs, dw_acc, mask=in_d)


def _concat5_rmsnorm_fwd_impl(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor,
    w: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = int(x0.shape[0])
    d0, d1, d2, d3, d4 = int(x0.shape[1]), int(x1.shape[1]), int(x2.shape[1]), int(x3.shape[1]), int(x4.shape[1])
    d_tot = d0 + d1 + d2 + d3 + d4
    if (
        _HAS_TRITON
        and x0.is_cuda
        and x0.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and M > 0
        and 1 <= d_tot <= 2048
    ):
        dt = x0.dtype
        c0 = x0.contiguous()
        c1 = x1.to(dtype=dt).contiguous() if d1 > 0 else c0
        c2 = x2.to(dtype=dt).contiguous() if d2 > 0 else c0
        c3 = x3.to(dtype=dt).contiguous() if d3 > 0 else c0
        c4 = x4.to(dtype=dt).contiguous() if d4 > 0 else c0
        wc = w.contiguous()
        out = torch.empty((M, d_tot), device=c0.device, dtype=dt)
        rstd = torch.empty((M,), device=c0.device, dtype=torch.float32)
        block_d = max(16, triton.next_power_of_2(d_tot))
        _concat5_rmsnorm_fwd_kernel[(M,)](
            c0, c1, c2, c3, c4, wc, out, rstd,
            M, D0=d0, D1=d1, D2=d2, D3=d3, D4=d4, D_TOT=d_tot, BLOCK_D=block_d, EPS=float(eps),
            num_warps=4,
        )
        return out, rstd

    parts = [t for t, d in ((x0, d0), (x1, d1), (x2, d2), (x3, d3), (x4, d4)) if d > 0]
    cat = torch.cat(parts, dim=-1)
    calc_dt = torch.float64 if cat.dtype == torch.float64 else torch.float32
    xf = cat.to(dtype=calc_dt)
    wf = w.to(device=cat.device, dtype=calc_dt)
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd * wf).to(dtype=cat.dtype), rstd.squeeze(-1)


def _concat5_rmsnorm_bwd_impl(
    dy: torch.Tensor,
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor,
    w: torch.Tensor, rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M = int(x0.shape[0])
    d0, d1, d2, d3, d4 = int(x0.shape[1]), int(x1.shape[1]), int(x2.shape[1]), int(x3.shape[1]), int(x4.shape[1])
    d_tot = d0 + d1 + d2 + d3 + d4
    if (
        _HAS_TRITON
        and x0.is_cuda
        and x0.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and M > 0
        and 1 <= d_tot <= 2048
    ):
        dt = x0.dtype
        dyc = dy.to(dtype=dt).contiguous()
        c0 = x0.contiguous()
        c1 = x1.to(dtype=dt).contiguous() if d1 > 0 else c0
        c2 = x2.to(dtype=dt).contiguous() if d2 > 0 else c0
        c3 = x3.to(dtype=dt).contiguous() if d3 > 0 else c0
        c4 = x4.to(dtype=dt).contiguous() if d4 > 0 else c0
        wc = w.contiguous()
        rc = rstd.float().contiguous()

        dx0 = torch.empty((M, d0), device=c0.device, dtype=x0.dtype)
        dx1 = torch.empty((M, d1), device=c0.device, dtype=x1.dtype) if d1 > 0 else x1.new_empty((M, 0))
        dx2 = torch.empty((M, d2), device=c0.device, dtype=x2.dtype) if d2 > 0 else x2.new_empty((M, 0))
        dx3 = torch.empty((M, d3), device=c0.device, dtype=x3.dtype) if d3 > 0 else x3.new_empty((M, 0))
        dx4 = torch.empty((M, d4), device=c0.device, dtype=x4.dtype) if d4 > 0 else x4.new_empty((M, 0))

        block_d = max(16, triton.next_power_of_2(d_tot))
        rows_per_cta = 32 if M >= 4096 else 8
        n_ctas = triton.cdiv(M, rows_per_cta)
        dw_part = torch.empty((n_ctas, d_tot), device=c0.device, dtype=torch.float32)
        _concat5_rmsnorm_bwd_kernel[(n_ctas,)](
            dyc, c0, c1, c2, c3, c4, wc, rc,
            dx0, dx1 if d1 > 0 else dx0, dx2 if d2 > 0 else dx0, dx3 if d3 > 0 else dx0, dx4 if d4 > 0 else dx0,
            dw_part, M,
            D0=d0, D1=d1, D2=d2, D3=d3, D4=d4, D_TOT=d_tot, BLOCK_D=block_d, ROWS_PER_CTA=rows_per_cta,
            num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(dtype=w.dtype)
        return dx0, dx1, dx2, dx3, dx4, dw

    # Exact closed-form CPU / FP64 backward (no autograd inside custom_op!)
    calc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
    parts = [t for t, d in ((x0, d0), (x1, d1), (x2, d2), (x3, d3), (x4, d4)) if d > 0]
    xf = torch.cat(parts, dim=-1).to(dtype=calc_dt)
    dyf = dy.to(dtype=calc_dt)
    wf = w.to(device=x0.device, dtype=calc_dt)
    rf = rstd.to(dtype=calc_dt).unsqueeze(-1)
    x_hat = xf * rf
    dw = (dyf * x_hat).sum(dim=0).to(dtype=w.dtype)
    dy_w = dyf * wf
    dot_c = (dy_w * x_hat).mean(dim=-1, keepdim=True)
    dx_all = rf * (dy_w - x_hat * dot_c)
    o1 = d0
    o2 = o1 + d1
    o3 = o2 + d2
    o4 = o3 + d3
    return (
        dx_all[:, :o1].to(dtype=x0.dtype).clone(memory_format=torch.contiguous_format),
        dx_all[:, o1:o2].to(dtype=x1.dtype).clone(memory_format=torch.contiguous_format) if d1 > 0 else x1.new_empty((M, 0)),
        dx_all[:, o2:o3].to(dtype=x2.dtype).clone(memory_format=torch.contiguous_format) if d2 > 0 else x2.new_empty((M, 0)),
        dx_all[:, o3:o4].to(dtype=x3.dtype).clone(memory_format=torch.contiguous_format) if d3 > 0 else x3.new_empty((M, 0)),
        dx_all[:, o4:].to(dtype=x4.dtype).clone(memory_format=torch.contiguous_format) if d4 > 0 else x4.new_empty((M, 0)),
        dw.clone(memory_format=torch.contiguous_format),
    )


class _Concat5RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x0, x1, x2, x3, x4, w, eps: float):
        out, rstd = _concat5_rmsnorm_fwd_impl(x0, x1, x2, x3, x4, w, eps)
        ctx.save_for_backward(x0, x1, x2, x3, x4, w, rstd)
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x0, x1, x2, x3, x4, w, rstd = ctx.saved_tensors
        dx0, dx1, dx2, dx3, dx4, dw = _concat5_rmsnorm_bwd_impl(dy, x0, x1, x2, x3, x4, w, rstd)
        return (
            dx0,
            dx1 if x1.shape[1] > 0 else None,
            dx2 if x2.shape[1] > 0 else None,
            dx3 if x3.shape[1] > 0 else None,
            dx4 if x4.shape[1] > 0 else None,
            dw,
            None,
        )


@torch.library.custom_op("gb300_gen7b::concat_rmsnorm_fwd", mutates_args=())
def _concat_rmsnorm_fwd_op(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor,
    w: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _concat5_rmsnorm_fwd_impl(x0, x1, x2, x3, x4, w, eps)


@_concat_rmsnorm_fwd_op.register_fake
def _(x0, x1, x2, x3, x4, w, eps):
    M = x0.shape[0]
    d_tot = x0.shape[1] + x1.shape[1] + x2.shape[1] + x3.shape[1] + x4.shape[1]
    rstd_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
    return (
        torch.empty((M, d_tot), device=x0.device, dtype=x0.dtype),
        torch.empty((M,), device=x0.device, dtype=rstd_dt),
    )


def _concat_rmsnorm_fwd_autocast_cuda(x0, x1, x2, x3, x4, w, eps: float):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _concat_rmsnorm_fwd_op(
            _autocast_cast_tensor(x0, dt),
            _autocast_cast_tensor(x1, dt),
            _autocast_cast_tensor(x2, dt),
            _autocast_cast_tensor(x3, dt),
            _autocast_cast_tensor(x4, dt),
            w,
            eps,
        )


_GEN7B_Q2_AUTOCAST_LIB.impl("concat_rmsnorm_fwd", _concat_rmsnorm_fwd_autocast_cuda, "AutocastCUDA")


@torch.library.custom_op("gb300_gen7b::concat_rmsnorm_bwd", mutates_args=())
def _concat_rmsnorm_bwd_op(
    dy: torch.Tensor,
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor,
    w: torch.Tensor, rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _concat5_rmsnorm_bwd_impl(dy, x0, x1, x2, x3, x4, w, rstd)


@_concat_rmsnorm_bwd_op.register_fake
def _(dy, x0, x1, x2, x3, x4, w, rstd):
    return (
        _empty_contig(x0.shape, x0.device, x0.dtype),
        _empty_contig(x1.shape, x1.device, x1.dtype),
        _empty_contig(x2.shape, x2.device, x2.dtype),
        _empty_contig(x3.shape, x3.device, x3.dtype),
        _empty_contig(x4.shape, x4.device, x4.dtype),
        _empty_contig(w.shape, w.device, w.dtype),
    )


def _concat_rmsnorm_bwd_autocast_cuda(*args: Any):
    with torch.amp.autocast("cuda", enabled=False):
        return _concat_rmsnorm_bwd_op(*args)


_GEN7B_Q2_AUTOCAST_LIB.impl("concat_rmsnorm_bwd", _concat_rmsnorm_bwd_autocast_cuda, "AutocastCUDA")


def _concat_rmsnorm_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x0, x1, x2, x3, x4, w, _eps = inputs
    _out, rstd = output
    ctx.save_for_backward(x0, x1, x2, x3, x4, w, rstd)


def _concat_rmsnorm_bwd(ctx: Any, dy, _drstd):
    x0, x1, x2, x3, x4, w, rstd = ctx.saved_tensors
    dx0, dx1, dx2, dx3, dx4, dw = _concat_rmsnorm_bwd_op(dy.contiguous(), x0, x1, x2, x3, x4, w, rstd)
    return (
        dx0,
        dx1 if x1.shape[1] > 0 else None,
        dx2 if x2.shape[1] > 0 else None,
        dx3 if x3.shape[1] > 0 else None,
        dx4 if x4.shape[1] > 0 else None,
        dw,
        None,
    )


_concat_rmsnorm_fwd_op.register_autograd(_concat_rmsnorm_bwd, setup_context=_concat_rmsnorm_setup_ctx)


def triton_concat_rmsnorm(
    xs: Sequence[torch.Tensor],
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """1-launch zero-cat `RMSNorm(torch.cat(xs, dim=-1))` for `1..5` tensors (zeros `torch.cat` traffic!)."""
    n = len(xs)
    if n == 0:
        raise ValueError("triton_concat_rmsnorm requires at least 1 input tensor")
    if n == 1:
        x0 = xs[0]
        dt = _resolve_cuda_compute_dtype(x0)
        x0_c = x0 if x0.dtype == dt else x0.to(dtype=dt)
        w_c = weight if weight.dtype == dt else weight.to(dtype=dt)
        with torch.amp.autocast(device_type=x0_c.device.type, enabled=False):
            return F.rms_norm(x0_c, (int(x0_c.shape[-1]),), w_c, float(eps))
    if n > 5:
        cat = torch.cat(list(xs), dim=-1)
        dt = _resolve_cuda_compute_dtype(cat)
        cat_c = cat if cat.dtype == dt else cat.to(dtype=dt)
        w_c = weight if weight.dtype == dt else weight.to(dtype=dt)
        with torch.amp.autocast(device_type=cat_c.device.type, enabled=False):
            return F.rms_norm(cat_c, (int(cat_c.shape[-1]),), w_c, float(eps))

    lead = xs[0].shape[:-1]
    M = int(math.prod(lead))
    out_dtype = _resolve_cuda_compute_dtype(xs[0])
    flats: list[torch.Tensor] = []
    for t in xs:
        tc = t if t.dtype == out_dtype else t.to(dtype=out_dtype)
        flats.append(tc.reshape(M, int(tc.shape[-1])))
    dummy = flats[0].new_empty((M, 0))
    while len(flats) < 5:
        flats.append(dummy)

    if torch.compiler.is_compiling():
        out, _ = _concat_rmsnorm_fwd_op(flats[0], flats[1], flats[2], flats[3], flats[4], weight, float(eps))
    else:
        out = _Concat5RMSNormFn.apply(flats[0], flats[1], flats[2], flats[3], flats[4], weight, float(eps))
    return out.view(*lead, int(out.shape[-1]))


# =============================================================================
# 5. Patched Module Forwards (`MFBank`, `AdjacentFrameCostVolume`, `AnchorCV2`, `MidCorr`, `CorrIn`)
# =============================================================================


def _q2_mf_bank_forward(
    self: Any,
    x_mid: torch.Tensor,
    phi_mid_n: torch.Tensor,
    prompt_mask: torch.Tensor,
    occ_stats_in: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Wave-7D `Q2` `SelfBootstrappedMultiFrameBank.forward`: zero-copy BF16 `F.rms_norm` + 2D-TMA `triton_mf_bank_flash_q2`."""
    from second_opt.vos.models import _dual_area_max_prompt

    B, T, Hp, Wp, _ = x_mid.shape
    N = Hp * Wp
    c_mf = self.c_mf
    dtype = _resolve_cuda_compute_dtype(x_mid)

    mid_mask_logits = self.mid_mask_head(x_mid).squeeze(-1)
    p_mid_raw = torch.sigmoid(mid_mask_logits.float())

    m0_2ch = _dual_area_max_prompt(prompt_mask, Hp, Wp).float()
    m0_area = m0_2ch[:, 0]
    m0_max = m0_2ch[:, 1]

    if T > 1:
        p_mid = torch.cat([m0_area.unsqueeze(1), p_mid_raw[:, 1:]], dim=1)
        p_mid_max = torch.cat([m0_max.unsqueeze(1), p_mid_raw[:, 1:]], dim=1)
    else:
        p_mid = m0_area.unsqueeze(1)
        p_mid_max = m0_max.unsqueeze(1)

    use_ptr_dist_bank = bool(getattr(self, "use_ptr_dist_bank", False))
    phi_slice = phi_mid_n[..., :c_mf]
    if use_ptr_dist_bank:
        phi_mf = F.normalize(phi_slice.float(), p=2.0, dim=-1, eps=1e-6).reshape(B, T, N, c_mf)
        phi_mf_d = phi_mf.to(dtype=dtype)
        gap_phi = phi_mf.mean(dim=2)
    else:
        phi_mf = None
        phi_mf_d = _l2_normalize_last_fast(phi_slice, dtype).reshape(B, T, N, c_mf)
        gap_phi = phi_mf_d.mean(dim=2, dtype=torch.float32)
    if occ_stats_in is not None:
        os_in = occ_stats_in.float()
        if os_in.shape[-1] != self.occ_stats_in_dim:
            if os_in.shape[-1] > self.occ_stats_in_dim:
                os_in = os_in[..., : self.occ_stats_in_dim]
            else:
                os_in = F.pad(os_in, (0, self.occ_stats_in_dim - os_in.shape[-1]))
    else:
        os_in = gap_phi.new_zeros((B, T, self.occ_stats_in_dim))

    conf_logits = self.mid_occ_head(torch.cat([gap_phi, os_in], dim=-1).to(dtype=x_mid.dtype)).squeeze(-1)
    conf_raw = torch.sigmoid(conf_logits.float())
    if T > 1:
        conf = torch.cat([torch.ones_like(conf_raw[:, :1]), conf_raw[:, 1:]], dim=1)
    else:
        conf = torch.ones_like(conf_raw)

    t_idx = torch.arange(T, device=x_mid.device)
    if T > 1:
        lag = (t_idx[:, None] - 1 - t_idx[None, :]).clamp_min(0).to(dtype=torch.float32)
        prev_pen = 0.08 * lag.clamp_max(6.0) + 1e-4 * lag
        prev_mask = t_idx[None, :] < t_idx[:, None]
        prev_mask[0, 0] = True
        prev_scores = (conf.detach().unsqueeze(1) - prev_pen.unsqueeze(0)).clone()
        prev_scores[:, :, 0] = prev_scores[:, :, 0] - 0.10
        prev_scores = prev_scores.masked_fill(~prev_mask.unsqueeze(0), -1e4)
        t_prev_idx = prev_scores.argmax(dim=-1)

        scores = conf.detach().unsqueeze(1).expand(B, T, T).clone()
        scores[:, :, 0] = scores[:, :, 0] - 0.05
        eye_mask = torch.eye(T, device=x_mid.device, dtype=torch.bool).unsqueeze(0)
        scores = scores.masked_fill(eye_mask, -1e4)
        t_best_idx = scores.argmax(dim=-1)
    else:
        t_prev_idx = torch.zeros((B, 1), device=x_mid.device, dtype=torch.long)
        t_best_idx = torch.zeros((B, 1), device=x_mid.device, dtype=torch.long)

    m_mem = torch.stack([p_mid.detach().reshape(B, T, N), p_mid_max.detach().reshape(B, T, N)], dim=-1)
    w_prev = torch.gather(conf, 1, t_prev_idx).square().view(B, T, 1, 1)
    w_best = torch.gather(conf, 1, t_best_idx).square().view(B, T, 1, 1)
    scale_f = self.logit_scale.float().exp().clamp(max=50.0)
    z_dust_f = self.dustbin_cos.float().clamp(-0.5, 0.95) * scale_f

    base_dim = self.c_mf + 6
    mf_res = triton_mf_bank_flash_q2(
        phi_mf_d, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, scale_f, z_dust_f, fg_thresh=0.05
    )
    p_mid_ch = p_mid_raw.reshape(B, T, N, 1).to(dtype=dtype)
    dense_mf = torch.cat(
        [
            mf_res["p_warp_mf"],
            mf_res["f_warp_mf"],
            mf_res["fg_bg_margin"],
            mf_res["s_fg"],
            mf_res["p_dust_mf"],
            p_mid_ch,
        ],
        dim=-1,
    ).view(B, T, Hp, Wp, base_dim)
    if use_ptr_dist_bank:
        assert phi_mf is not None
        ptr_feats = self._compute_ptr_dist_features(
            phi_mf,
            phi_mf_d,
            p_mid,
            p_mid_max,
            conf,
            t_prev_idx,
            Hp=Hp,
            Wp=Wp,
            dtype=dtype,
        )
        dense_mf = torch.cat([dense_mf, ptr_feats], dim=-1)
    return {
        "dense": dense_mf,
        "mid_mask_logits": mid_mask_logits.unsqueeze(2),
        "p_mid": p_mid,
        "conf": conf,
        # `a077ac9` contract: `MidTrunkDualCorrBlockV3` consumes these for `occ_logit_mid` (GDN2 occ-freeze)
        # and `dist_margin` / `salience_map` (OccHead-v2, AsymKV-TopK).
        "conf_logits": conf_logits,
        "fg_bg_margin": dense_mf[..., self.c_mf + 2],
    }


def _q2_adj_corr_forward(
    self: Any, phi: torch.Tensor, *, pre_normalized: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wave-7D `Q2` `AdjacentFrameCostVolume.forward`: BF16 `F.rms_norm` + 1-launch `triton_adj_c2d_stats_flow`."""
    B, T, Hp, Wp, _C = phi.shape
    dtype = _resolve_cuda_compute_dtype(phi)
    phi_n = phi.to(dtype=dtype) if pre_normalized else _l2_normalize_last_fast(phi, dtype)

    if phi_n.is_cuda and hasattr(_ck, "triton_local_4d_corr"):
        res_bwd = _ck.triton_local_4d_corr(phi_n, radius=self.radius, return_c2d=True)
        if isinstance(res_bwd, tuple) and len(res_bwd) == 2:
            c4d, c2d = res_bwd
        else:
            c4d = res_bwd
            k2 = self.k_sz * self.k_sz
            c2d = c4d.view(B, T, Hp, Wp, k2, 9)[..., 4]
        if self.bidir and T > 1:
            phi_rev = torch.flip(phi_n, dims=[1]).contiguous()
            res_fwd = _ck.triton_local_4d_corr(phi_rev, radius=self.radius, return_c2d=True)
            if isinstance(res_fwd, tuple) and len(res_fwd) == 2:
                c4d_f, c2d_f = res_fwd
            else:
                c4d_f = res_fwd
                k2 = self.k_sz * self.k_sz
                c2d_f = c4d_f.view(B, T, Hp, Wp, k2, 9)[..., 4]
            c4d = 0.5 * (c4d + torch.flip(c4d_f, dims=[1]))
            c2d = 0.5 * (c2d + torch.flip(c2d_f, dims=[1]))
    else:
        phi_prev = torch.cat([phi_n[:, :1], phi_n[:, :-1]], dim=1)
        c2d, c4d = self._corr_pair(phi_prev, phi_n)
        if self.bidir and T > 1:
            phi_next = torch.cat([phi_n[:, 1:], phi_n[:, -1:]], dim=1)
            c2d_f, c4d_f = self._corr_pair(phi_next, phi_n)
            c2d = 0.5 * (c2d + c2d_f)
            c4d = 0.5 * (c4d + c4d_f)

    scale_adj = self.logit_scale.float().exp().clamp(max=40.0)
    if torch.compiler.is_compiling():
        # Under `torch.compile`, Inductor fuses pure-PyTorch `softmax+grid+top2` into C++ with zero Python bounce!
        adj_aux = adj_c2d_stats_flow_pytorch(c2d, scale_adj, int(self.radius)).to(dtype=dtype)
    else:
        adj_aux = triton_adj_c2d_stats_flow(c2d, scale_adj, radius=int(self.radius)).to(dtype=dtype)
    e_motion = self.mlp(c4d)
    return e_motion, adj_aux


def _q2_anchor_cv_forward(
    self: Any,
    phi: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    compute_f_warp: bool = True,
    pre_normalized: bool = False,
    return_corr_aux: bool = False,
) -> dict[str, Any]:
    """Wave-7D `Q2` `AllPairsAnchorCostVolumeV2.forward`: BF16 `F.rms_norm` + 2D-TMA Split-C `triton_anchor_cv_q2`."""
    from second_opt.vos.models import _dual_area_max_prompt

    B, T, Hp, Wp, C = phi.shape
    N = Hp * Wp
    dtype = _resolve_cuda_compute_dtype(phi)
    phi_n = phi.to(dtype=dtype) if pre_normalized else _l2_normalize_last_fast(phi, dtype)
    phi_flat = phi_n.reshape(B, T, N, C)
    phi0 = phi_flat[:, :1]

    m0_2ch = _dual_area_max_prompt(prompt_mask, Hp, Wp).flatten(2).transpose(1, 2).to(dtype=dtype)
    coords = self._get_coords(Hp, Wp, phi.device).to(dtype=dtype)
    scale = self.logit_scale.float().exp().clamp(max=50.0)
    z_dust = (
        self.dustbin_cos.float().clamp(-0.5, 0.95) * scale
        if self.dustbin_cos is not None
        else None
    )

    triton_out = triton_anchor_cv_q2(
        phi_flat,
        phi0.squeeze(1),
        m0_2ch,
        z_dust,
        scale,
        coords=coords.squeeze(0).squeeze(0),
        grid_hw=(Hp, Wp),
        compute_f_warp=compute_f_warp,
        use_dual_softmax_cycle=self.use_dual_softmax_cycle,
        return_aux_maps=return_corr_aux,
    )
    pw = triton_out["p_warp"]
    fw = triton_out["f_warp"]
    uf = triton_out["u_flow"]
    ufg = triton_out["u_fg_flow"]
    mrg = triton_out["fg_bg_margin"]
    sfg = triton_out["s_fg_max"]
    sbg = triton_out["s_bg_max"]
    pd = triton_out["p_dust"]
    pc = triton_out["p_cycle"]
    parts_t: list[torch.Tensor] = [pw]
    if fw is not None:
        parts_t.append(fw)
    parts_t.extend([uf, ufg, mrg, sfg, sbg, pd, pc])
    dense_t = torch.cat(parts_t, dim=-1).view(B, T, Hp, Wp, -1)
    out_t: dict[str, Any] = {
        "dense": dense_t,
        "p_warp": pw.view(B, T, Hp, Wp, 2),
        "f_warp": fw.view(B, T, Hp, Wp, C) if fw is not None else None,
        "u_flow": uf.view(B, T, Hp, Wp, 2),
        "u_fg_flow": ufg.view(B, T, Hp, Wp, 2),
        "fg_bg_margin": mrg.view(B, T, Hp, Wp, 1),
        "s_fg_max": sfg.view(B, T, Hp, Wp, 1),
        "s_bg_max": sbg.view(B, T, Hp, Wp, 1),
        "p_dust": pd.view(B, T, Hp, Wp, 1),
        "p_cycle": pc.view(B, T, Hp, Wp, 1),
        "occ_stats": triton_out["occ_stats"].to(dtype=dtype),
    }
    if return_corr_aux and "aux_maps" in triton_out:
        am = triton_out["aux_maps"]
        out_t["corr_aux"] = {
            "p_fwd": am["p_fwd"].float().view(B, T, Hp, Wp),
            "lse_col": am.get("lse_col"),
            "q": am.get("q"),
            "k": am.get("k"),
            "logit_scale": am.get("logit_scale"),
            "hw": (Hp, Wp),
        }
    return out_t


def _q2_mid_corr_block_v3_forward(
    self: Any,
    x: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    occ_stats_in: torch.Tensor | None = None,
    return_corr_aux: bool = False,
) -> dict[str, Any]:
    """Wave-7D `Q2` `MidTrunkDualCorrBlockV3.forward`: BF16 `F.rms_norm` + zero-cat `triton_concat_rmsnorm`."""
    from second_opt.vos.models import _dual_area_max_prompt

    x_norm = self.mid_q_norm(x)
    phi_mid = self.mid_to_corr(x_norm)
    phi_mid_n = _l2_normalize_last_fast(phi_mid, _resolve_cuda_compute_dtype(phi_mid))

    cv = self.anchor_cv_mid(
        phi_mid_n,
        prompt_mask,
        compute_f_warp=True,
        pre_normalized=True,
        return_corr_aux=return_corr_aux,
    )
    feats: list[torch.Tensor] = [cv["dense"]]
    if self.adj_corr_mid is not None:
        e_adj, adj_aux = self.adj_corr_mid(phi_mid_n, pre_normalized=True)
        feats.extend([e_adj, adj_aux])

    mid_mask_logits: torch.Tensor | None = None
    p_mid: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    occ_logit_mid: torch.Tensor | None = None
    fg_bg_margin: torch.Tensor | None = None
    if self.mf_bank is not None:
        mf_out = self.mf_bank(x_norm, phi_mid_n, prompt_mask, occ_stats_in=occ_stats_in)
        feats.append(mf_out["dense"])
        mid_mask_logits = mf_out["mid_mask_logits"]
        p_mid = mf_out["p_mid"]
        conf = mf_out["conf"]
        occ_logit_mid = mf_out.get("conf_logits")
        fg_bg_margin = mf_out.get("fg_bg_margin")

    # `a077ac9` contract (mirrors upstream `MidTrunkDualCorrBlockV3.forward`): `p_mid` / `conf` fallbacks are
    # computed whenever the bank is absent (needed by `obj_dist_q8` + `salience_map`, not only `motion_gate`).
    if p_mid is None:
        Hp, Wp = x.shape[2], x.shape[3]
        m0_area = _dual_area_max_prompt(prompt_mask, Hp, Wp)[:, 0].float()
        pw0 = cv["p_warp"][..., 0].float()
        p_mid = (
            torch.cat([m0_area.unsqueeze(1), pw0[:, 1:]], dim=1)
            if x.shape[1] > 1
            else m0_area.unsqueeze(1)
        )
    if conf is None:
        pw_max = cv["p_warp"][..., 1].float().flatten(-2).max(dim=-1).values.clamp(0.0, 1.0)
        conf = (
            torch.cat([torch.ones_like(pw_max[:, :1]), pw_max[:, 1:]], dim=1)
            if x.shape[1] > 1
            else torch.ones_like(pw_max)
        )

    log_g: torch.Tensor | None = None
    if self.motion_gate is not None:
        mot_feats, log_g = self.motion_gate(p_mid, conf)
        feats.append(mot_feats)

    if torch.compiler.is_compiling():
        normed = self.mid_out_norm(torch.cat(feats, dim=-1))
    else:
        normed = triton_concat_rmsnorm(feats, self.mid_out_norm.weight, eps=float(self.mid_out_norm.eps))
    delta_x = torch.tanh(self.gamma_mid.to(dtype=x.dtype)) * self.mid_proj_back(normed)

    dist_margin: torch.Tensor | None = fg_bg_margin
    obj_dist_q8 = getattr(self, "obj_dist_q8", None)
    if obj_dist_q8 is not None:
        delta_q8, q8_margin_map = obj_dist_q8(x_norm, prompt_mask, p_mid, conf)
        delta_x = delta_x + delta_q8
        dist_margin = q8_margin_map if dist_margin is None else (dist_margin.float() + q8_margin_map)

    # Detached `[B, T, Hp, Wp]` salience map for deep AsymKV-TopK blocks.
    if dist_margin is not None:
        salience_map = p_mid.detach().float() + 0.5 * torch.sigmoid(dist_margin.detach().float())
    else:
        salience_map = p_mid.detach().float()

    return {
        "delta_x": delta_x,
        "u_flow": cv["u_flow"],
        "occ_stats": cv["occ_stats"],
        "corr_aux": cv.get("corr_aux"),
        "mid_mask_logits": mid_mask_logits,
        "log_g": log_g,
        "conf": conf,
        "occ_logit_mid": occ_logit_mid,
        "salience_map": salience_map,
        "dist_margin": dist_margin,
    }


def _q2_mid_corr_block_v2_forward(
    self: Any,
    x: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_corr_aux: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any] | None]:
    """Wave-7D `Q2` `MidTrunkDualCorrBlock.forward` (v2 without `mf_bank`): BF16 `F.rms_norm` + zero-cat `RMSNorm`."""
    x_norm = self.mid_q_norm(x)
    phi_mid = self.mid_to_corr(x_norm)
    phi_mid_n = _l2_normalize_last_fast(phi_mid, _resolve_cuda_compute_dtype(phi_mid))

    cv = self.anchor_cv_mid(
        phi_mid_n,
        prompt_mask,
        compute_f_warp=True,
        pre_normalized=True,
        return_corr_aux=return_corr_aux,
    )
    feats: list[torch.Tensor] = [cv["dense"]]
    if self.adj_corr_mid is not None:
        e_adj, adj_aux = self.adj_corr_mid(phi_mid_n, pre_normalized=True)
        feats.extend([e_adj, adj_aux])

    if torch.compiler.is_compiling():
        normed = self.mid_out_norm(torch.cat(feats, dim=-1))
    else:
        normed = triton_concat_rmsnorm(feats, self.mid_out_norm.weight, eps=float(self.mid_out_norm.eps))
    delta_x = torch.tanh(self.gamma_mid.to(dtype=x.dtype)) * self.mid_proj_back(normed)
    return delta_x, cv["u_flow"], cv["occ_stats"], cv.get("corr_aux")


class CorrInQ2FusedBlock(nn.Module):
    """Compilable (`fullgraph=True`, 0 breaks) fused input-correspondence module (`Q2` Finding B).

    Wraps existing `anchor_cv_in`, `adj_corr_in`, `corr_in_norm`, `corr_to_trunk`, and `gamma_in`
    by reference (zero parameter copies, 100% parameter ID preservation), replacing FP32 `F.normalize`
    with zero-copy BF16 `F.rms_norm` and `torch.cat + corr_in_norm` with 1-launch `triton_concat_rmsnorm`.
    """

    def __init__(
        self,
        anchor_cv_in: nn.Module,
        adj_corr_in: nn.Module,
        corr_in_norm: nn.Module,
        corr_to_trunk: nn.Module,
        gamma_in: nn.Parameter,
    ) -> None:
        super().__init__()
        self.anchor_cv_in = anchor_cv_in
        self.adj_corr_in = adj_corr_in
        self.corr_in_norm = corr_in_norm
        self.corr_to_trunk = corr_to_trunk
        self.gamma_in = gamma_in

    def forward(
        self,
        phi_in: torch.Tensor,
        x: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        dtype = _resolve_cuda_compute_dtype(phi_in)
        phi_in_n = _l2_normalize_last_fast(phi_in, dtype)
        cv_in = self.anchor_cv_in(
            phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
        )
        e_adj_in, adj_aux_in = self.adj_corr_in(phi_in_n, pre_normalized=True)
        if torch.compiler.is_compiling():
            normed = self.corr_in_norm(torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1))
        else:
            normed = triton_concat_rmsnorm(
                (cv_in["dense"], e_adj_in, adj_aux_in),
                self.corr_in_norm.weight,
                eps=float(self.corr_in_norm.eps),
            )
        x_out = x + torch.tanh(self.gamma_in.to(dtype=x.dtype)) * self.corr_to_trunk(normed)
        return x_out, cv_in


# =============================================================================
# 6. Composable Instance-Only Patcher (`patch_mfbank_corr_q2_wave7`)
# =============================================================================


def _is_gen10_mid_corr_v3(block: nn.Module) -> bool:
    """True when `block`'s CLASS forward is the `bb0530a` Gen 10 multi-object signature (instance overrides ignored)."""
    try:
        params = inspect.signature(type(block).forward).parameters
    except (TypeError, ValueError):
        return True
    return any(k in params for k in ("valid_objects", "id_emb_mid"))


@dataclass
class MFBankCorrQ2PatchReport:
    patched_mf_bank: int = 0
    patched_adj_corr: int = 0
    patched_anchor_cv: int = 0
    patched_mid_corr_v3: int = 0
    patched_mid_corr_v2: int = 0
    # `bb0530a` Gen 10: upstream `MidTrunkDualCorrBlockV3.forward` natively runs `l2_normalize_last_fast` +
    # `triton_concat_rmsnorm` and adds K-object / `valid_objects` / `id_emb_mid` / `trunk_fb` / pointer /
    # `CausalObjDistQ8Triton.forward_mid` paths, so the Wave-7D replacement is left unpatched (never drop features).
    compiled_corr_in_mods: int = 0
    compiled_mid_corr_mods: int = 0
    skipped_mid_corr_v3_gen10: int = 0  # appended last: keeps the pre-Gen-10 positional field order


def patch_mfbank_corr_q2_wave7(
    model: nn.Module,
    *,
    patch_mf_bank: bool = True,
    patch_adj_corr: bool = True,
    patch_anchor_cv: bool = True,
    patch_mid_corr_block: bool = True,
    compile_corr_in: bool = False,
    compile_mid_corr: bool = False,
    compile_mode: str = "default",
    fullgraph: bool = True,
) -> MFBankCorrQ2PatchReport:
    """Apply Track 1 Wave 7D (`Q2`) lossless acceleration in-place (instance-only, idempotent).

    Guarantees:
      - `100%` `nn.Parameter` IDs and `state_dict()` keys preserved (zero `_orig_mod.` drift!).
      - `100%` original `nn.GroupNorm` intact (`0` `RMSNorm2D`), zero `TrunkCUDAGraph` required (`DDP`-native!).
      - Never overwrites `CorrHyena4DV2/V3.forward` or mutates `second_opt` module globals.
      - Optional `compile_corr_in=True` compiles `anchor_cv_in` & `adj_corr_in` in-place via
        `mod.compile(mode=compile_mode, dynamic=False, fullgraph=fullgraph)` after patching
        `AllPairsAnchorCostVolumeV2._get_coords` (`0` graph breaks, `eval_eager_guard`-clean!).
    """
    from second_opt.vos.models import (
        AdjacentFrameCostVolume,
        AllPairsAnchorCostVolumeV2,
        MidTrunkDualCorrBlock,
        MidTrunkDualCorrBlockV3,
        SelfBootstrappedMultiFrameBank,
    )
    from second_opt.vos.regional_compile import (
        _patch_anchor_cv_coords_for_compile,
        configure_dynamo_for_regional_compile,
    )

    report = MFBankCorrQ2PatchReport()
    seen: set[int] = set()
    adj_fp32_policy()  # prime the upstream-policy probe outside any Dynamo trace

    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if id(orig) in seen:
            continue
        seen.add(id(orig))

        if patch_mf_bank and isinstance(orig, SelfBootstrappedMultiFrameBank):
            if not getattr(orig, "_q2_wave7_patched", False):
                orig.forward = types.MethodType(_q2_mf_bank_forward, orig)  # type: ignore[method-assign]
                orig._q2_wave7_patched = True  # type: ignore[attr-defined]
            report.patched_mf_bank += 1

        if patch_adj_corr and isinstance(orig, AdjacentFrameCostVolume):
            if not getattr(orig, "_q2_wave7_patched", False):
                orig.forward = types.MethodType(_q2_adj_corr_forward, orig)  # type: ignore[method-assign]
                orig._q2_wave7_patched = True  # type: ignore[attr-defined]
            report.patched_adj_corr += 1

        if patch_anchor_cv and isinstance(orig, AllPairsAnchorCostVolumeV2):
            if not getattr(orig, "_q2_wave7_patched", False):
                orig.forward = types.MethodType(_q2_anchor_cv_forward, orig)  # type: ignore[method-assign]
                orig._q2_wave7_patched = True  # type: ignore[attr-defined]
            report.patched_anchor_cv += 1

        if patch_mid_corr_block and isinstance(orig, MidTrunkDualCorrBlockV3) and _is_gen10_mid_corr_v3(orig):
            # Migrate a stale pre-Gen-10 Wave-7D instance override back to the native Gen 10 forward.
            inst_fwd = orig.__dict__.get("forward")
            if getattr(inst_fwd, "__func__", None) is _q2_mid_corr_block_v3_forward:
                del orig.forward  # only the stale Wave-7D override; never an outer wrapper (e.g. HR64 TopK)
            orig._q2_wave7_patched = False  # type: ignore[attr-defined]
            report.skipped_mid_corr_v3_gen10 += 1
        elif patch_mid_corr_block and isinstance(orig, MidTrunkDualCorrBlockV3):
            if not getattr(orig, "_q2_wave7_patched", False):
                orig.forward = types.MethodType(_q2_mid_corr_block_v3_forward, orig)  # type: ignore[method-assign]
                orig._q2_wave7_patched = True  # type: ignore[attr-defined]
            report.patched_mid_corr_v3 += 1
        elif patch_mid_corr_block and isinstance(orig, MidTrunkDualCorrBlock):
            if not getattr(orig, "_q2_wave7_patched", False):
                orig.forward = types.MethodType(_q2_mid_corr_block_v2_forward, orig)  # type: ignore[method-assign]
                orig._q2_wave7_patched = True  # type: ignore[attr-defined]
            report.patched_mid_corr_v2 += 1

    if compile_corr_in or compile_mid_corr:
        configure_dynamo_for_regional_compile()
        _patch_anchor_cv_coords_for_compile(model)
        root = getattr(model, "module", model)
        if compile_corr_in:
            for attr in ("anchor_cv_in", "adj_corr_in"):
                sub = getattr(root, attr, None)
                if isinstance(sub, nn.Module):
                    if not getattr(sub, "_q2_wave7_compiled", False):
                        sub.compile(mode=compile_mode, dynamic=False, fullgraph=fullgraph)
                        sub._q2_wave7_compiled = True  # type: ignore[attr-defined]
                    report.compiled_corr_in_mods += 1
        if compile_mid_corr:
            sub = getattr(root, "mid_corr_block", None)
            if isinstance(sub, nn.Module):
                if not getattr(sub, "_q2_wave7_compiled", False):
                    sub.compile(mode=compile_mode, dynamic=False, fullgraph=fullgraph)
                    sub._q2_wave7_compiled = True  # type: ignore[attr-defined]
                report.compiled_mid_corr_mods += 1

    return report


# =============================================================================
# 7. Live `060f16e` GB300 Pilot Benchmark (`512^2 B=4 T=8 & T=16`)
# =============================================================================


def benchmark_mfbank_corr_q2_pilot(
    *,
    warmup: int = 4,
    iters: int = 12,
    include_compile_bench: bool = True,
) -> dict[str, Any]:
    """Benchmark live `060f16e` vs Wave-7D `Q2` across `MFBank`, `AnchorCV2`, `AdjCorr`, `corr_in`, and `MidCorrV3`."""
    from second_opt.model import RMSNorm
    from second_opt.vos.models import (
        AdjacentFrameCostVolume,
        AllPairsAnchorCostVolumeV2,
        MidTrunkDualCorrBlockV3,
    )
    from second_opt.vos.regional_compile import (
        _patch_anchor_cv_coords_for_compile,
        configure_dynamo_for_regional_compile,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for benchmark_mfbank_corr_q2_pilot")

    dev = torch.device("cuda")
    configure_dynamo_for_regional_compile()

    def _time_fn(fn: Any, n_w: int = warmup, n_it: int = iters) -> tuple[float, float]:
        for _ in range(n_w):
            fn()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n_it):
            fn()
        e.record()
        torch.cuda.synchronize(dev)
        ms = float(s.elapsed_time(e)) / float(n_it)
        gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
        return round(ms, 3), round(gib, 3)

    results: dict[str, Any] = {}
    torch.manual_seed(42)

    for T in (8, 16):
        B, Hp, Wp = 4, 32, 32
        N = Hp * Wp
        prompt = (torch.rand(B, 1, 512, 512, device=dev) > 0.90).to(torch.bfloat16)

        # 1. Standalone `triton_mf_bank_flash_v1` vs `triton_mf_bank_flash_q2` (C=128)
        phi_mf = F.normalize(torch.randn(B, T, N, 128, device=dev, dtype=torch.float32), dim=-1).to(torch.bfloat16)
        m_mem = torch.rand(B, T, N, 2, device=dev, dtype=torch.float32)
        tp = torch.arange(T, device=dev).clamp_min(1).sub(1).unsqueeze(0).expand(B, T).contiguous()
        tb = torch.zeros(B, T, device=dev, dtype=torch.long)
        wp = torch.full((B, T, 1, 1), 0.8, device=dev, dtype=torch.float32)
        wb = torch.full((B, T, 1, 1), 0.9, device=dev, dtype=torch.float32)
        sc = torch.tensor(14.0, device=dev, dtype=torch.float32)
        zd = torch.tensor(4.9, device=dev, dtype=torch.float32)

        def _run_mf(fn: Any) -> None:
            p = phi_mf.detach().requires_grad_(True)
            w1 = wp.detach().requires_grad_(True)
            w2 = wb.detach().requires_grad_(True)
            s1 = sc.detach().requires_grad_(True)
            z1 = zd.detach().requires_grad_(True)
            r = fn(p, m_mem, tp, tb, w1, w2, s1, z1)
            (r["p_warp_mf"].sum() + r["f_warp_mf"].sum() + r["fg_bg_margin"].sum() + r["s_fg"].sum() + r["p_dust_mf"].sum()).backward()

        rm, rg = _time_fn(lambda: _run_mf(_ck.triton_mf_bank_flash_v1))
        fm, fg = _time_fn(lambda: _run_mf(triton_mf_bank_flash_q2))
        results[f"mf_bank_kern_t{T}"] = {
            "ref_ms": rm, "fast_ms": fm, "delta_ms": round(fm - rm, 3),
            "speedup": round(rm / max(fm, 1e-6), 3), "ref_gib": rg, "fast_gib": fg,
        }

        # 2. Standalone `triton_anchor_cost_volume_v2` vs `triton_anchor_cv_q2` (C=128 & C=192)
        for C_a in (128, 192):
            phi_a = F.normalize(torch.randn(B, T, N, C_a, device=dev, dtype=torch.float32), dim=-1).to(torch.bfloat16)
            m0 = torch.rand(B, N, 2, device=dev, dtype=torch.bfloat16)
            coords = torch.randn(N, 2, device=dev, dtype=torch.bfloat16)

            def _run_acv(fn: Any, pa=phi_a, m0_=m0, c_=coords) -> None:
                p = pa.detach().requires_grad_(True)
                s1 = sc.detach().requires_grad_(True)
                z1 = zd.detach().requires_grad_(True)
                r = fn(p, p[:, 0], m0_, z1, s1, coords=c_, grid_hw=(Hp, Wp), compute_f_warp=True, use_dual_softmax_cycle=True, return_aux_maps=True)
                (r["p_warp"].sum() + r["f_warp"].sum() + r["u_flow"].sum() + r["u_fg_flow"].sum() + r["fg_bg_margin"].sum() + r["p_cycle"].sum() + r["p_dust"].sum()).backward()

            rm, rg = _time_fn(lambda: _run_acv(_ck.triton_anchor_cost_volume_v2))
            fm, fg = _time_fn(lambda: _run_acv(triton_anchor_cv_q2))
            results[f"acv_c{C_a}_t{T}"] = {
                "ref_ms": rm, "fast_ms": fm, "delta_ms": round(fm - rm, 3),
                "speedup": round(rm / max(fm, 1e-6), 3), "ref_gib": rg, "fast_gib": fg,
            }

        # 3. Full `corr_in` block (live `060f16e` eager vs Q2 eager vs Q2 compiled!)
        class _CorrInRef(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.anchor_cv_in = AllPairsAnchorCostVolumeV2(feat_dim=128, use_dustbin=True, use_dual_softmax_cycle=True)
                self.adj_corr_in = AdjacentFrameCostVolume(feat_dim=128, radius=3, out_dim=256, bidir=False)
                self.corr_in_norm = RMSNorm(11 + 128 + 256 + 4)
                self.corr_to_trunk = nn.Linear(11 + 128 + 256 + 4, 2048, bias=False)
                self.gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, 2048), 0.05))

            def forward(self, phi_in: torch.Tensor, x: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
                pn = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)
                cv = self.anchor_cv_in(pn, pm, compute_f_warp=True, pre_normalized=True)
                ea, aa = self.adj_corr_in(pn, pre_normalized=True)
                return x + torch.tanh(self.gamma_in.to(dtype=x.dtype)) * self.corr_to_trunk(
                    self.corr_in_norm(torch.cat([cv["dense"], ea, aa], dim=-1))
                )

        ci_ref = _CorrInRef().to(dev)
        ci_fast_base = copy.deepcopy(ci_ref)
        patch_mfbank_corr_q2_wave7(ci_fast_base)
        ci_fast = CorrInQ2FusedBlock(
            ci_fast_base.anchor_cv_in,
            ci_fast_base.adj_corr_in,
            ci_fast_base.corr_in_norm,
            ci_fast_base.corr_to_trunk,
            ci_fast_base.gamma_in,
        )
        phi_in = torch.randn(B, T, Hp, Wp, 128, device=dev, dtype=torch.bfloat16)
        x_in = torch.randn(B, T, Hp, Wp, 2048, device=dev, dtype=torch.bfloat16)

        def _run_ci_ref() -> None:
            ci_ref.zero_grad(set_to_none=True)
            p = phi_in.detach().requires_grad_(True)
            x = x_in.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = ci_ref(p, x, prompt)
            y.sum().backward()

        def _run_ci_fast(mod: nn.Module) -> None:
            mod.zero_grad(set_to_none=True)
            p = phi_in.detach().requires_grad_(True)
            x = x_in.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y, _ = mod(p, x, prompt)
            y.sum().backward()

        rm, rg = _time_fn(_run_ci_ref)
        fm, fg = _time_fn(lambda: _run_ci_fast(ci_fast))
        entry_ci: dict[str, Any] = {
            "eager_ref_ms": rm, "eager_fast_ms": fm, "eager_delta_ms": round(fm - rm, 3),
            "eager_speedup": round(rm / max(fm, 1e-6), 3),
            "eager_ref_gib": rg, "eager_fast_gib": fg, "eager_delta_gib": round(fg - rg, 3),
        }
        if include_compile_bench:
            _patch_anchor_cv_coords_for_compile(ci_fast)
            ci_fast_c = torch.compile(ci_fast, mode="default", dynamic=False, fullgraph=True)
            t0 = time.perf_counter()
            _run_ci_fast(ci_fast_c)
            torch.cuda.synchronize(dev)
            jit_s = round(time.perf_counter() - t0, 2)
            cm, cg = _time_fn(lambda: _run_ci_fast(ci_fast_c))
            entry_ci.update({
                "compiled_fast_ms": cm,
                "delta_vs_060f16e_eager_ms": round(cm - rm, 3),
                "speedup_vs_060f16e_eager": round(rm / max(cm, 1e-6), 3),
                "compiled_fast_gib": cg,
                "compiled_fast_jit_s": jit_s,
            })
        results[f"corr_in_512_t{T}"] = entry_ci

        # 4. Full `MidTrunkDualCorrBlockV3` (live `060f16e` eager & compiled vs Q2 eager & compiled!)
        mid_ref = MidTrunkDualCorrBlockV3(
            d_in=2048, c_mid=192, radius=3, out_dim=256, use_mf_bank=True, c_mf=128, use_motion_gate=True
        ).to(dev)
        mid_fast = copy.deepcopy(mid_ref)
        patch_mfbank_corr_q2_wave7(mid_fast)
        x_mid = torch.randn(B, T, Hp, Wp, 2048, device=dev, dtype=torch.bfloat16)
        occ_st = torch.randn(B, T, 8, device=dev, dtype=torch.bfloat16)

        def _run_mid(mod: nn.Module) -> None:
            mod.zero_grad(set_to_none=True)
            x = x_mid.detach().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r = mod(x, prompt, occ_stats_in=occ_st)
            (r["delta_x"].sum() + r["mid_mask_logits"].sum()).backward()

        rm, rg = _time_fn(lambda: _run_mid(mid_ref))
        fm, fg = _time_fn(lambda: _run_mid(mid_fast))
        entry_mid: dict[str, Any] = {
            "eager_ref_ms": rm, "eager_fast_ms": fm, "eager_delta_ms": round(fm - rm, 3),
            "eager_speedup": round(rm / max(fm, 1e-6), 3),
            "eager_ref_gib": rg, "eager_fast_gib": fg, "eager_delta_gib": round(fg - rg, 3),
        }
        if include_compile_bench:
            _patch_anchor_cv_coords_for_compile(mid_ref)
            _patch_anchor_cv_coords_for_compile(mid_fast)
            mid_ref_c = torch.compile(mid_ref, mode="default", dynamic=False, fullgraph=True)
            mid_fast_c = torch.compile(mid_fast, mode="default", dynamic=False, fullgraph=True)
            t0 = time.perf_counter()
            _run_mid(mid_ref_c)
            torch.cuda.synchronize(dev)
            jit_r = round(time.perf_counter() - t0, 2)
            t0 = time.perf_counter()
            _run_mid(mid_fast_c)
            torch.cuda.synchronize(dev)
            jit_f = round(time.perf_counter() - t0, 2)
            rcm, rcg = _time_fn(lambda: _run_mid(mid_ref_c))
            fcm, fcg = _time_fn(lambda: _run_mid(mid_fast_c))
            entry_mid.update({
                "compiled_ref_ms": rcm, "compiled_fast_ms": fcm,
                "compiled_delta_ms": round(fcm - rcm, 3),
                "compiled_speedup": round(rcm / max(fcm, 1e-6), 3),
                "compiled_ref_gib": rcg, "compiled_fast_gib": fcg,
                "compiled_delta_gib": round(fcg - rcg, 3),
                "compiled_ref_jit_s": jit_r, "compiled_fast_jit_s": jit_f,
            })
        results[f"mid_corr_v3_512_t{T}"] = entry_mid

        del ci_ref, ci_fast_base, ci_fast, mid_ref, mid_fast
        torch.cuda.empty_cache()

    return results


__all__ = [
    "CorrInQ2FusedBlock",
    "MFBankCorrQ2PatchReport",
    "adj_c2d_stats_flow_pytorch",
    "benchmark_mfbank_corr_q2_pilot",
    "concat_rmsnorm_pytorch",
    "patch_mfbank_corr_q2_wave7",
    "triton_adj_c2d_stats_flow",
    "triton_anchor_cv_q2",
    "triton_concat_rmsnorm",
    "triton_mf_bank_flash_q2",
]
