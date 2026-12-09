#!/usr/bin/env python3
"""Task G25-B2: Zero-spill `sm_103a` Flash `AnchorCV` (`C=128, 192`) + `MFBank` (`C=128`) for `1024^2` Walnut 400M H4-K4.

Targets the #1 remaining non-trunk hotspot at `1024^2` (`B=2, T=16, BT=32, N=4096` tokens per frame; task #2957 / #2958 §2):
  * `AnchorCV` (`gb300_s18` / `gb300_gen7b` / `second_opt::anchor_cv_q2_*_v1`): `anchor_cv_in` (`C=128`) +
    `mid_corr_block.anchor_cv_mid` (`C=192`).  Upstream `_acv_q2_fwd_kernel` spilled `808 B` on `sm_103a` with 13
    horizontal warp-shuffle reductions per tile, and `_s18_acv_bwd_dk_tsplit_kernel` used `BLOCK_Q=32, nw=4`, falling
    back from `tcgen05.mma` (`M >= 64`) to 128 legacy `mma.sync` instructions per iteration.
  * `MFBank` (`gb300_gen7b` / `second_opt::mf_bank_flash_q2_*_v1`): `mid_corr_block.mf_bank` (`C=128`).  Upstream
    `_mf_bank_q2_bwd_dq_kernel` spilled `708 B` (`RA2`), and `_mf_bank_q2_bwd_dk_kernel` used `BLOCK_Q=32, nw=4`
    (`mma.sync` fallback).

Key `sm_103a` silicon designs (`WORST_SPILL_BYTES == 0` under both `ptxas -O3` and `-O3 -lineinfo --regAllocOptLevel=2`,
`0` divergent barriers under `ptx_barrier_scan`, `0` atomics, bitwise-deterministic repeats):
  1. 3D-TMA `T_PACK` (`shape=[BT, N, C], block_shape=[T_PACK, Q_SUB, C0]` with `T_PACK * Q_SUB = 128`) in a single flat
     `for q0 in range(0, N, Q_SUB)` loop (`0` nested loops) for `AnchorCV` `lse_col` and `dcol`, reusing each `K` tile
     across `T_PACK` frames while issuing `128x64` `tcgen05.mma`.
  2. 2D-TMA `[B*N, 16]` `aux_k` (`[m0_0, m0_1, c_y, c_x, 0..0]`) + `TF32` `tcgen05.mma` (`BLOCK_Q=64, BLOCK_K=32,
     nw=4, ns=2, maxnreg=255`) in `AnchorCV` forward, replacing 4 strided scalar global loads and 4 horizontal shuffle
     trees with one TMA load and `64x16` `tcgen05.mma` at `2 CTAs/SM` (`<= 58 KiB` SMEM, `<= 202` regs).
  3. `dA`-first register-fused `bwd_dq` (`BLOCK_Q=64, BLOCK_K=32/64, nw=4`) with coalesced `tl.store` epilogues for
     both `MFBank` and `AnchorCV` (`0/0/0 B` spills, `2 CTAs/SM`).
  4. 3D-TMA `T_PACK` transposed `dk_T [C0, BLOCK_K=32]` accumulation (`tl.dot(tl.trans(df), a) + tl.dot(tl.trans(q), dS)`
     with `M = C0 = 128` and `M = C1 = 64` -> `100%` `tcgen05.mma`, `0` `mma.sync`, `<= 175` regs) for `AnchorCV` `bwd_dk`,
     and `64x64 nw=4 ns=3` `tcgen05.mma` `bwd_dk` + decoupled `pre_d` + zero-atomic `scatter_reduce` for `MFBank`.

Dropped after Rule-2 standalone GB300 pilots (recorded in `DROPPED_PILOTS`, stamped into bench JSON):
  * Materialized HBM `nvjet_sm103` `bmm` score decomposition (`acv_q2_sm103` + zero-copy preallocated `BF16_S` /
    `FP32_S` + 2D-TMA score kernels): `[BT=32, 4096, 4096]` is `1.00 GiB` (BF16) / `2.00 GiB` (FP32) (`8.1-16.3x` GB300's
    `126 MiB` L2), so streaming `S`/`dS` across `bmm + lse_col + fwd_row + dcol + bwd_ds` cost `8.27-10.12 ms/call`
    (`AnchorCV`) and `9.39 ms/call` (`MFBank`) vs `5.82-7.36 ms/call` for zero-workspace on-chip Flash.

Ineligible calls (CPU, non-`sm_10x` or `< 176 KiB` opt-in SMEM, FP32/FP64 `gradcheck`, `C` outside `{128, 192}` for
`AnchorCV` / `{128}` for `MFBank`, `N < 64` or `N % 64 != 0`, `B * T > 65535`, or empty `B=0`/`T=0`) fall through
unchanged to the saved upstream implementations.
"""
from __future__ import annotations

import copy
import hashlib
import math
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import triton
import triton.language as tl

_HERE = Path(__file__).resolve().parent

OWN_FILES = ("g25_1024_anchorcv_mfbank_sm103.py", "tests/test_g25_1024_anchorcv_mfbank_sm103.py")
MIN_OPTIN_SMEM = 176 * 1024  # max dynamic SMEM is 175,864 B (`_g25_acv_bwd_dk_3dtma_kernel` C=192 ns=3); sm_100/103 only

_LOG2E_F: float = 1.4426950408889634
_LN2_F: float = 0.6931471805599453
_LOG2E = tl.constexpr(1.4426950408889634)

DROPPED_PILOTS: dict[str, Any] = {
    "bmm_score_decomposition_sm103": {
        "shape": {"B": 2, "T": 16, "BT": 32, "N": 4096},
        "score_workspace_GiB": {"bf16_S": 1.000, "fp32_S": 2.000, "gb300_l2_MiB": 126.0},
        "standalone_ms_per_call": {
            "acv_q2_sm103_tchunk8_c128": 8.273,
            "acv_q2_sm103_tchunk8_c192": 8.497,
            "acv_zerocopy_prealloc_bf16_S_c128": 8.301,
            "acv_zerocopy_prealloc_fp32_S_c128": 10.124,
            "mfbank_bmm_btchunk8_c128": 9.392,
            "g25_flash_onchip_acv_c128": 6.116,
            "g25_flash_onchip_acv_c192": 7.360,
            "g25_flash_onchip_mfbank_c128": 5.821,
        },
        "decision": "dropped (HBM score traffic exceeds L2 by 8.1-16.3x and loses by 1.15-3.57 ms/call vs zero-workspace on-chip Flash)",
    },
}


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in OWN_FILES if (_HERE / f).exists()}


# =============================================================================
# 1. TMA Allocator, Alignment, & Metadata-Only Eligibility Helpers
# =============================================================================

_TRITON_ALLOC_MOD: Any = getattr(getattr(triton, "runtime", None), "_allocation", None)
_DEV_OK: dict[tuple[str, int | None], bool] = {}
LAST_COMPILED: dict[str, Any] = {}


def _tma_scratch_alloc(size: int, align: int, stream: int | None) -> torch.Tensor:
    del align, stream
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _ensure_tma_allocator() -> None:
    if _TRITON_ALLOC_MOD is not None:
        try:
            if isinstance(_TRITON_ALLOC_MOD._allocator.get(), _TRITON_ALLOC_MOD.NullAllocator):
                triton.set_allocator(_tma_scratch_alloc)
            return
        except Exception:
            pass
    triton.set_allocator(_tma_scratch_alloc)


def _contig16(t: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return a materialized canonical contiguous tensor aligned to 16 bytes (zero-copy when already contiguous,
    backed by non-null storage, non-neg/non-conj, and 16B-aligned; materializes `ZeroTensor` / lazy-neg views).
    Called strictly inside opaque custom-op `_impl` bodies so `eligible_*` stays 100% metadata-only (#2967 P2 / #2988 P1-3)."""
    out_dt = dtype if dtype is not None else t.dtype
    if bool(getattr(t, "_is_zerotensor", lambda: False)()):
        return torch.zeros(tuple(int(d) for d in t.shape), device=t.device, dtype=out_dt)
    if t.dtype != out_dt:
        c = t.to(dtype=out_dt, memory_format=torch.contiguous_format)
    elif t.numel() == 0:
        return t.contiguous()
    else:
        c = t if t.is_contiguous() else t.contiguous()
    if c.numel() > 0 and (c.is_neg() or c.is_conj() or c.data_ptr() == 0 or (c.data_ptr() % 16 != 0)):
        if c.data_ptr() == 0:
            return torch.zeros(tuple(int(d) for d in c.shape), device=c.device, dtype=c.dtype)
        return c.clone(memory_format=torch.contiguous_format)
    return c


def _empty_contig(shape: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(tuple(int(d) for d in shape), device=device, dtype=dtype, memory_format=torch.contiguous_format)


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.dtype == torch.float64:
        return torch.float64
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _device_ok(dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    compiling = torch.compiler.is_compiling()
    key = (dev.type, dev.index)
    if not compiling:
        cached = _DEV_OK.get(key)
        if cached is not None:
            return cached
    props = torch.cuda.get_device_properties(dev)
    ok = bool(int(props.major) == 10 and int(getattr(props, "shared_memory_per_block_optin", 0)) >= MIN_OPTIN_SMEM)
    if not compiling:
        _DEV_OK[key] = ok
    return ok


def _pick_tpack_128(T: int, N: int, *, max_tpack: int) -> tuple[int, int]:
    """Select `(T_PACK, Q_SUB)` with `T_PACK * Q_SUB == 128`, `T % T_PACK == 0`, `N % Q_SUB == 0`."""
    for tp in (8, 4, 2, 1):
        if tp <= max_tpack and T % tp == 0:
            qs = 128 // tp
            if N % qs == 0:
                return tp, qs
    raise ValueError(f"g25b2: no 128-row T_PACK for T={T}, N={N}")


def _pick_tpack_64(T: int, N: int) -> tuple[int, int]:
    """Select `(T_PACK, Q_SUB)` with `T_PACK * Q_SUB == 64`, `T % T_PACK == 0`, `N % Q_SUB == 0`."""
    for tp in (4, 2, 1):
        if T % tp == 0:
            qs = 64 // tp
            if N % qs == 0:
                return tp, qs
    raise ValueError(f"g25b2: no 64-row T_PACK for T={T}, N={N}")


def eligible_mfbank(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    scale_t: torch.Tensor,
    zdust_t: torch.Tensor | None = None,
    w_prev: torch.Tensor | None = None,
    w_best: torch.Tensor | None = None,
) -> bool:
    """Metadata-only Dynamo-traceable eligibility check for `MFBank` (`C=128`, BF16/FP16, `N % 64 == 0`, `sm_10x`)."""
    if not (phi_mf.is_cuda and phi_mf.dim() == 4 and phi_mf.dtype in (torch.bfloat16, torch.float16)):
        return False
    B, T, N, C = (int(d) for d in phi_mf.shape)
    if B <= 0 or T <= 0 or (B * T) > 65535 or C != 128 or N < 64 or (N % 64) != 0:
        return False
    if B * T * N * C >= (1 << 31) or (2 * N) >= (1 << 31):
        return False
    dev = phi_mf.device
    if m_mem.device != dev or m_mem.dim() != 4 or tuple(int(d) for d in m_mem.shape) != (B, T, N, 2):
        return False
    if m_mem.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    for idx_t in (t_prev_idx, t_best_idx):
        if idx_t.device != dev or idx_t.dim() != 2 or tuple(int(d) for d in idx_t.shape) != (B, T):
            return False
        if idx_t.dtype not in (torch.int32, torch.int64):
            return False
    if scale_t.device != dev or int(scale_t.numel()) != 1:
        return False
    if zdust_t is not None and (zdust_t.device != dev or int(zdust_t.numel()) != 1):
        return False
    for wt in (w_prev, w_best):
        if wt is not None and (wt.device != dev or wt.dim() != 2 or tuple(int(d) for d in wt.shape) != (B, T)):
            return False
    return _device_ok(dev)


def eligible_acv(
    q: torch.Tensor,
    k: torch.Tensor,
    m0_2ch: torch.Tensor,
    fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor,
    has_bg_u8: torch.Tensor,
    coords: torch.Tensor,
    scale: torch.Tensor,
    comp_dtype: torch.dtype,
    z_dust: torch.Tensor | None = None,
) -> bool:
    """Metadata-only Dynamo-traceable eligibility check for `AnchorCV` (`C in {128, 192}`, BF16/FP16, `sm_10x`)."""
    if not (q.is_cuda and q.dim() == 4 and k.dim() == 3 and q.device == k.device):
        return False
    if comp_dtype not in (torch.bfloat16, torch.float16) or q.dtype == torch.float64 or k.dtype == torch.float64:
        return False
    B, T, N, C = (int(d) for d in q.shape)
    if B <= 0 or T <= 0 or (B * T) > 65535 or C not in (128, 192) or N < 64 or (N % 64) != 0:
        return False
    if (T % 2) != 0 and (N % 128) != 0:
        return False
    if tuple(int(d) for d in k.shape) != (B, N, C) or (B * T * N * C) >= (1 << 31):
        return False
    dev = q.device
    if m0_2ch.device != dev or m0_2ch.dim() != 3 or tuple(int(d) for d in m0_2ch.shape) != (B, N, 2):
        return False
    if fg_u8.device != dev or fg_u8.dtype != torch.uint8 or fg_u8.dim() != 2 or tuple(int(d) for d in fg_u8.shape) != (B, N):
        return False
    for hb in (has_fg_u8, has_bg_u8):
        if hb.device != dev or hb.dtype != torch.uint8 or hb.dim() != 1 or int(hb.shape[0]) != B:
            return False
    if coords.device != dev or coords.dim() != 2 or tuple(int(d) for d in coords.shape) != (N, 2):
        return False
    if scale.device != dev or int(scale.numel()) != 1:
        return False
    if z_dust is not None and (z_dust.device != dev or int(z_dust.numel()) != 1):
        return False
    return _device_ok(dev)


def _same_dev_shape(t: torch.Tensor, dev: torch.device, shape: tuple[int, ...]) -> bool:
    return t.device == dev and t.dim() == len(shape) and tuple(int(d) for d in t.shape) == shape


def _eligible_mfbank_bwd(
    phi_mf: torch.Tensor, m_mem: torch.Tensor, t_prev_idx: torch.Tensor, t_best_idx: torch.Tensor, scale_t: torch.Tensor,
    pw_prev: torch.Tensor, pw_best: torch.Tensor, f_warp: torch.Tensor, p_dust: torch.Tensor,
    lse2: torch.Tensor, idx_fg: torch.Tensor, idx_bg: torch.Tensor,
    dpw_prev: torch.Tensor, dpw_best: torch.Tensor, df_warp: torch.Tensor,
    ds_fg: torch.Tensor, ds_bg: torch.Tensor, dp_dust: torch.Tensor,
) -> bool:
    if not eligible_mfbank(phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t):
        return False
    dev = phi_mf.device
    B, T, N, C = (int(d) for d in phi_mf.shape)
    return (
        all(_same_dev_shape(x, dev, (B, T, N, 2)) for x in (pw_prev, pw_best, dpw_prev, dpw_best))
        and all(_same_dev_shape(x, dev, (B, T, N, C)) for x in (f_warp, df_warp))
        and all(_same_dev_shape(x, dev, (B, T, N, 1)) for x in (p_dust, ds_fg, ds_bg, dp_dust))
        and all(_same_dev_shape(x, dev, (B, T, N)) for x in (lse2, idx_fg, idx_bg))
    )


def _eligible_acv_bwd(
    q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
    pw: torch.Tensor, fw: torch.Tensor, uraw: torch.Tensor, ufg_raw: torch.Tensor,
    pdust: torch.Tensor, pcyc: torch.Tensor, lse2: torch.Tensor, lse_fg2: torch.Tensor,
    lse_col2: torch.Tensor, fg_idx: torch.Tensor, bg_idx: torch.Tensor,
    dpw: torch.Tensor, dfw: torch.Tensor, duraw: torch.Tensor, dufg: torch.Tensor,
    dsfg: torch.Tensor, dsbg: torch.Tensor, dpdust: torch.Tensor, dpcyc: torch.Tensor,
    comp_dtype: torch.dtype, compute_f_warp: bool, use_cycle: bool,
) -> bool:
    if not eligible_acv(q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale, comp_dtype):
        return False
    dev = q.device
    B, T, N, C = (int(d) for d in q.shape)
    if not all(_same_dev_shape(x, dev, (B, T, N, 2)) for x in (pw, uraw, ufg_raw, dpw, duraw, dufg)):
        return False
    if not all(_same_dev_shape(x, dev, (B, T, N)) for x in (pdust, pcyc, lse2, lse_fg2, fg_idx, bg_idx, dsfg, dsbg, dpdust, dpcyc)):
        return False
    if compute_f_warp and not (_same_dev_shape(fw, dev, (B, T, N, C)) and _same_dev_shape(dfw, dev, (B, T, N, C))):
        return False
    if use_cycle and not _same_dev_shape(lse_col2, dev, (B, T, N)):
        return False
    return True


# =============================================================================
# 2. Zero-Spill `sm_103a` `MFBank` Kernels (`C=128`, `0/0/0 B`, `0` barriers, `0` atomics)
# =============================================================================


@triton.jit
def _g25_mfb_fwd_kernel(
    phi_ptr, m_ptr, tp_ptr, tb_ptr, wp_ptr, wb_ptr, scale_ptr, zd_ptr,
    pw_prev_ptr, pw_best_ptr, f_warp_ptr, s_fg_ptr, s_bg_ptr, p_dust_ptr, lse2_ptr, idx_fg_ptr, idx_bg_ptr,
    BT, T, N, C,
    FG_THRESH: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    C0: tl.constexpr,
):
    """`2-CTA/SM` (`82.9 KiB` SMEM, `237` regs, `0/0/0 B` spills) 2D-TMA Flash `MFBank` forward."""
    pid_q = tl.program_id(0)
    bt = tl.program_id(1)
    b = bt // T

    tp = tl.minimum(tl.maximum(tl.load(tp_ptr + bt), 0), T - 1)
    tb = tl.minimum(tl.maximum(tl.load(tb_ptr + bt), 0), T - 1)
    wp = tl.load(wp_ptr + bt).to(tl.float32)
    wb = tl.load(wb_ptr + bt).to(tl.float32)
    scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
    zd2 = tl.load(zd_ptr).to(tl.float32) * _LOG2E

    q_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
    k_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
    fw_desc = tl.make_tensor_descriptor(f_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])

    q_start = bt * N + pid_q * BLOCK_Q
    q_tile = q_desc.load([q_start, 0])

    m_i = tl.full((BLOCK_Q,), zd2, dtype=tl.float32)
    l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
    acc_f = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
    acc_p0_0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc_p0_1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc_p1_0 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc_p1_1 = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    s_fg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
    s_bg = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
    idx_fg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
    idx_bg = tl.full((BLOCK_Q,), -1, dtype=tl.int32)
    k_ar = tl.arange(0, BLOCK_K)

    kp_row0 = (b * T + tp) * N
    mp_base = kp_row0 * 2
    for k0 in range(0, N, BLOCK_K):
        k_tile = k_desc.load([kp_row0 + k0, 0])
        cos_blk = tl.dot(q_tile, tl.trans(k_tile))
        k_idx = k0 + k_ar
        m0 = tl.load(m_ptr + mp_base + k_idx * 2).to(tl.float32)
        m1 = tl.load(m_ptr + mp_base + k_idx * 2 + 1).to(tl.float32)

        is_fg = (m1 * wp) > FG_THRESH
        bfg_m, bfg_i = tl.max(tl.where(is_fg[None, :], cos_blk, -1e20), axis=1, return_indices=True, return_indices_tie_break_left=True)
        uf = (bfg_m > s_fg) & (bfg_m > -1e19)
        s_fg = tl.where(uf, bfg_m, s_fg)
        idx_fg = tl.where(uf, (k0 + bfg_i).to(tl.int32), idx_fg)

        is_bg = (m1 * wp) <= FG_THRESH
        bbg_m, bbg_i = tl.max(tl.where(is_bg[None, :], cos_blk, -1e20), axis=1, return_indices=True, return_indices_tie_break_left=True)
        ub = (bbg_m > s_bg) & (bbg_m > -1e19)
        s_bg = tl.where(ub, bbg_m, s_bg)
        idx_bg = tl.where(ub, (k0 + bbg_i).to(tl.int32), idx_bg)

        logits2 = cos_blk * scale2
        m_new = tl.maximum(m_i, tl.max(logits2, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p_blk = tl.math.exp2(logits2 - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_blk, axis=1)
        acc_f = tl.dot(p_blk.to(k_tile.dtype), k_tile, acc=acc_f * alpha[:, None])
        acc_p0_0 = acc_p0_0 * alpha + tl.sum(p_blk * m0[None, :], axis=1)
        acc_p0_1 = acc_p0_1 * alpha + tl.sum(p_blk * m1[None, :], axis=1)
        m_i = m_new

    kb_row0 = (b * T + tb) * N
    mb_base = kb_row0 * 2
    for k0 in range(0, N, BLOCK_K):
        k_tile = k_desc.load([kb_row0 + k0, 0])
        cos_blk = tl.dot(q_tile, tl.trans(k_tile))
        k_idx = k0 + k_ar
        m0 = tl.load(m_ptr + mb_base + k_idx * 2).to(tl.float32)
        m1 = tl.load(m_ptr + mb_base + k_idx * 2 + 1).to(tl.float32)

        is_fg = (m1 * wb) > FG_THRESH
        bfg_m, bfg_i = tl.max(tl.where(is_fg[None, :], cos_blk, -1e20), axis=1, return_indices=True, return_indices_tie_break_left=True)
        uf = (bfg_m > s_fg) & (bfg_m > -1e19)
        s_fg = tl.where(uf, bfg_m, s_fg)
        idx_fg = tl.where(uf, (N + k0 + bfg_i).to(tl.int32), idx_fg)

        is_bg = (m1 * wb) <= FG_THRESH
        bbg_m, bbg_i = tl.max(tl.where(is_bg[None, :], cos_blk, -1e20), axis=1, return_indices=True, return_indices_tie_break_left=True)
        ub = (bbg_m > s_bg) & (bbg_m > -1e19)
        s_bg = tl.where(ub, bbg_m, s_bg)
        idx_bg = tl.where(ub, (N + k0 + bbg_i).to(tl.int32), idx_bg)

        logits2 = cos_blk * scale2
        m_new = tl.maximum(m_i, tl.max(logits2, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p_blk = tl.math.exp2(logits2 - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p_blk, axis=1)
        acc_f = tl.dot(p_blk.to(k_tile.dtype), k_tile, acc=acc_f * alpha[:, None])
        acc_p0_0 = acc_p0_0 * alpha
        acc_p0_1 = acc_p0_1 * alpha
        acc_p1_0 = acc_p1_0 * alpha + tl.sum(p_blk * m0[None, :], axis=1)
        acc_p1_1 = acc_p1_1 * alpha + tl.sum(p_blk * m1[None, :], axis=1)
        m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    lse2 = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
    p_dust = tl.math.exp2(zd2 - lse2)

    fw_desc.store([q_start, 0], (acc_f * inv_l[:, None]).to(q_tile.dtype))
    out_row = q_start + tl.arange(0, BLOCK_Q)
    tl.store(lse2_ptr + out_row, lse2)
    tl.store(p_dust_ptr + out_row, p_dust)
    p2_base = out_row * 2
    tl.store(pw_prev_ptr + p2_base, acc_p0_0 * inv_l)
    tl.store(pw_prev_ptr + p2_base + 1, acc_p0_1 * inv_l)
    tl.store(pw_best_ptr + p2_base, acc_p1_0 * inv_l)
    tl.store(pw_best_ptr + p2_base + 1, acc_p1_1 * inv_l)
    tl.store(s_fg_ptr + out_row, tl.where(idx_fg >= 0, s_fg, 0.0))
    tl.store(s_bg_ptr + out_row, tl.where(idx_bg >= 0, s_bg, 0.0))
    tl.store(idx_fg_ptr + out_row, idx_fg)
    tl.store(idx_bg_ptr + out_row, idx_bg)


@triton.jit
def _g25_mfb_pre_d_kernel(
    pw_prev_ptr, pw_best_ptr, f_warp_ptr, p_dust_ptr,
    dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, dp_dust_ptr,
    D_row_ptr, dzdust_part_ptr,
    N, C,
    BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Decoupled `D_row` + `dz_dust` pre-reduction (`48` regs, `256 B` SMEM, `0/0/0 B` spills, `0` atomics)."""
    pid_n = tl.program_id(0)
    bt = tl.program_id(1)
    n_tiles = tl.num_programs(0)
    row = bt * N + pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    p2 = row * 2
    d_i = (
        tl.load(pw_prev_ptr + p2).to(tl.float32) * tl.load(dpw_prev_ptr + p2).to(tl.float32)
        + tl.load(pw_prev_ptr + p2 + 1).to(tl.float32) * tl.load(dpw_prev_ptr + p2 + 1).to(tl.float32)
        + tl.load(pw_best_ptr + p2).to(tl.float32) * tl.load(dpw_best_ptr + p2).to(tl.float32)
        + tl.load(pw_best_ptr + p2 + 1).to(tl.float32) * tl.load(dpw_best_ptr + p2 + 1).to(tl.float32)
    )
    c_offs = tl.arange(0, BLOCK_C)
    fw = tl.load(f_warp_ptr + row[:, None] * C + c_offs[None, :]).to(tl.float32)
    df = tl.load(df_warp_ptr + row[:, None] * C + c_offs[None, :]).to(tl.float32)
    d_i += tl.sum(fw * df, axis=1)
    pd = tl.load(p_dust_ptr + row).to(tl.float32)
    dpd = tl.load(dp_dust_ptr + row).to(tl.float32)
    d_i += pd * dpd
    tl.store(D_row_ptr + row, d_i)
    tl.store(dzdust_part_ptr + bt * n_tiles + pid_n, tl.sum(pd * (dpd - d_i), axis=0))


@triton.jit
def _g25_mfb_bwd_dq_kernel(
    phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
    lse2_ptr, D_row_ptr, idx_fg_ptr, idx_bg_ptr,
    dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, ds_fg_ptr, ds_bg_ptr,
    dq_ptr, dscale_part_ptr,
    BT, T, N, C, N_Q_BLKS,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    C0: tl.constexpr,
):
    """`dA`-first register-fused `MFBank` `bwd_dq` (`BLOCK_Q=64, BLOCK_K=32, nw=4, ns=3`: `225` regs, `66.6 KiB` SMEM,
    `2 CTAs/SM`, `0/0/0 B` spills, replacing upstream's `708 B`-spilling kernel)."""
    pid_q = tl.program_id(0)
    bt = tl.program_id(1)
    b = bt // T
    tp = tl.minimum(tl.maximum(tl.load(tp_ptr + bt), 0), T - 1)
    tb = tl.minimum(tl.maximum(tl.load(tb_ptr + bt), 0), T - 1)
    scale = tl.load(scale_ptr).to(tl.float32)
    scale2 = scale * _LOG2E

    q_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
    df_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
    k_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])

    q_start = bt * N + pid_q * BLOCK_Q
    row_offs = q_start + tl.arange(0, BLOCK_Q)
    p2_offs = row_offs * 2

    q_tile = q_desc.load([q_start, 0])
    df_tile = df_desc.load([q_start, 0])

    dpw0_0 = tl.load(dpw_prev_ptr + p2_offs).to(tl.float32)
    dpw0_1 = tl.load(dpw_prev_ptr + p2_offs + 1).to(tl.float32)
    dpw1_0 = tl.load(dpw_best_ptr + p2_offs).to(tl.float32)
    dpw1_1 = tl.load(dpw_best_ptr + p2_offs + 1).to(tl.float32)
    lse2 = tl.load(lse2_ptr + row_offs).to(tl.float32)
    D_i = tl.load(D_row_ptr + row_offs).to(tl.float32)
    idx_fg = tl.load(idx_fg_ptr + row_offs)
    idx_bg = tl.load(idx_bg_ptr + row_offs)
    ds_fg = tl.load(ds_fg_ptr + row_offs).to(tl.float32)
    ds_bg = tl.load(ds_bg_ptr + row_offs).to(tl.float32)

    dq_acc = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
    dscale_blk = tl.zeros((), dtype=tl.float32)
    k_ar = tl.arange(0, BLOCK_K)

    kp_row0 = (b * T + tp) * N
    mp_base = kp_row0 * 2
    for k0 in range(0, N, BLOCK_K):
        k_tile = k_desc.load([kp_row0 + k0, 0])
        k_idx = k0 + k_ar
        m0 = tl.load(m_ptr + mp_base + k_idx * 2).to(tl.float32)
        m1 = tl.load(m_ptr + mp_base + k_idx * 2 + 1).to(tl.float32)
        dA_m = tl.dot(df_tile, tl.trans(k_tile)) + dpw0_0[:, None] * m0[None, :] + dpw0_1[:, None] * m1[None, :] - D_i[:, None]
        cos_blk = tl.dot(q_tile, tl.trans(k_tile))
        dz_blk = tl.math.exp2(cos_blk * scale2 - lse2[:, None]) * dA_m
        dscale_blk += tl.sum(dz_blk * cos_blk)
        dc_blk = scale * dz_blk + tl.where(idx_fg[:, None] == k_idx[None, :], ds_fg[:, None], 0.0) + tl.where(idx_bg[:, None] == k_idx[None, :], ds_bg[:, None], 0.0)
        dq_acc = tl.dot(dc_blk.to(k_tile.dtype), k_tile, acc=dq_acc)

    kb_row0 = (b * T + tb) * N
    mb_base = kb_row0 * 2
    for k0 in range(0, N, BLOCK_K):
        k_tile = k_desc.load([kb_row0 + k0, 0])
        k_idx = k0 + k_ar
        m0 = tl.load(m_ptr + mb_base + k_idx * 2).to(tl.float32)
        m1 = tl.load(m_ptr + mb_base + k_idx * 2 + 1).to(tl.float32)
        dA_m = tl.dot(df_tile, tl.trans(k_tile)) + dpw1_0[:, None] * m0[None, :] + dpw1_1[:, None] * m1[None, :] - D_i[:, None]
        cos_blk = tl.dot(q_tile, tl.trans(k_tile))
        dz_blk = tl.math.exp2(cos_blk * scale2 - lse2[:, None]) * dA_m
        dscale_blk += tl.sum(dz_blk * cos_blk)
        kg = N + k_idx
        dc_blk = scale * dz_blk + tl.where(idx_fg[:, None] == kg[None, :], ds_fg[:, None], 0.0) + tl.where(idx_bg[:, None] == kg[None, :], ds_bg[:, None], 0.0)
        dq_acc = tl.dot(dc_blk.to(k_tile.dtype), k_tile, acc=dq_acc)

    c_offs = tl.arange(0, C0)
    tl.store(dq_ptr + row_offs[:, None] * C + c_offs[None, :], dq_acc)
    tl.store(dscale_part_ptr + bt * N_Q_BLKS + pid_q, dscale_blk)


@triton.jit
def _g25_mfb_bwd_dk_kernel(
    phi_ptr, m_ptr, tp_ptr, tb_ptr, scale_ptr,
    lse2_ptr, D_row_ptr, idx_fg_ptr, idx_bg_ptr,
    dpw_prev_ptr, dpw_best_ptr, df_warp_ptr, ds_fg_ptr, ds_bg_ptr,
    dk_prev_ptr, dk_best_ptr,
    BT, T, N, C,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    C0: tl.constexpr,
):
    """`64x64 nw=4 ns=3` `tcgen05.mma` `MFBank` `bwd_dk` (`254` regs, `168,032 B` SMEM, `0/0/0 B` spills, `0` atomics)."""
    pid_k = tl.program_id(0)
    pid_h = tl.program_id(1)
    bt = tl.program_id(2)
    b = bt // T
    is_best = pid_h == 1
    t_ref = tl.minimum(tl.maximum(tl.load(tb_ptr + bt) if is_best else tl.load(tp_ptr + bt), 0), T - 1)
    scale = tl.load(scale_ptr).to(tl.float32)
    scale2 = scale * _LOG2E

    k_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
    q_desc = tl.make_tensor_descriptor(phi_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
    df_desc = tl.make_tensor_descriptor(df_warp_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])

    k_row0 = (b * T + t_ref) * N
    q_row0 = bt * N
    k_start = pid_k * BLOCK_K
    k_offs = k_start + tl.arange(0, BLOCK_K)
    k_tile = k_desc.load([k_row0 + k_start, 0])

    m_base = k_row0 * 2
    m0 = tl.load(m_ptr + m_base + k_offs * 2).to(tl.float32)
    m1 = tl.load(m_ptr + m_base + k_offs * 2 + 1).to(tl.float32)
    k_global = pid_h * N + k_offs
    dpw_ptr = dpw_best_ptr if is_best else dpw_prev_ptr

    dk_acc = tl.zeros((BLOCK_K, C0), dtype=tl.float32)
    q_ar = tl.arange(0, BLOCK_Q)
    for q0 in range(0, N, BLOCK_Q):
        row_offs = q_row0 + q0 + q_ar
        p2_offs = row_offs * 2
        q_tile = q_desc.load([q_row0 + q0, 0])
        df_tile = df_desc.load([q_row0 + q0, 0])
        cos_blk = tl.dot(q_tile, tl.trans(k_tile))
        dA_blk = tl.dot(df_tile, tl.trans(k_tile))

        dpw0 = tl.load(dpw_ptr + p2_offs).to(tl.float32)
        dpw1 = tl.load(dpw_ptr + p2_offs + 1).to(tl.float32)
        lse2 = tl.load(lse2_ptr + row_offs).to(tl.float32)
        D_i = tl.load(D_row_ptr + row_offs).to(tl.float32)
        idx_fg = tl.load(idx_fg_ptr + row_offs)
        idx_bg = tl.load(idx_bg_ptr + row_offs)
        ds_fg = tl.load(ds_fg_ptr + row_offs).to(tl.float32)
        ds_bg = tl.load(ds_bg_ptr + row_offs).to(tl.float32)

        A_blk = tl.math.exp2(cos_blk * scale2 - lse2[:, None])
        dA_blk = dA_blk + dpw0[:, None] * m0[None, :] + dpw1[:, None] * m1[None, :]
        dz_blk = A_blk * (dA_blk - D_i[:, None])
        dc_blk = scale * dz_blk + tl.where(idx_fg[:, None] == k_global[None, :], ds_fg[:, None], 0.0) + tl.where(idx_bg[:, None] == k_global[None, :], ds_bg[:, None], 0.0)
        dk_acc = tl.dot(tl.trans(dc_blk.to(q_tile.dtype)), q_tile, acc=dk_acc)
        dk_acc = tl.dot(tl.trans(A_blk.to(df_tile.dtype)), df_tile, acc=dk_acc)

    out_ptr = dk_best_ptr if is_best else dk_prev_ptr
    c_offs = tl.arange(0, C0)
    tl.store(out_ptr + (q_row0 + k_offs)[:, None] * C + c_offs[None, :], dk_acc)


@triton.jit
def _g25_mfb_scatter_reduce_kernel(
    dq_ptr,
    dk_prev_ptr,
    dk_best_ptr,
    tp_ptr,
    tb_ptr,
    out_ptr,
    T,
    NC,
    BLOCK_E: tl.constexpr,
):
    """Zero-atomic deterministic `MFBank` frame reduction (`0` barriers, `0` atomics, `0.0` bitwise determinism)."""
    pid_e = tl.program_id(0)
    bt = tl.program_id(1)
    b = bt // T
    t_dst = bt % T

    e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    acc = tl.load(dq_ptr + bt * NC + e_offs).to(tl.float32)

    b_t0 = b * T
    for s in range(0, T):
        tp_s = tl.minimum(tl.maximum(tl.load(tp_ptr + b_t0 + s), 0), T - 1)
        if tp_s == t_dst:
            acc += tl.load(dk_prev_ptr + (b_t0 + s) * NC + e_offs).to(tl.float32)
        tb_s = tl.minimum(tl.maximum(tl.load(tb_ptr + b_t0 + s), 0), T - 1)
        if tb_s == t_dst:
            acc += tl.load(dk_best_ptr + (b_t0 + s) * NC + e_offs).to(tl.float32)

    tl.store(out_ptr + bt * NC + e_offs, acc)


# =============================================================================
# 3. Zero-Spill `sm_103a` `AnchorCV` Kernels (`C in {128, 192}`, `0/0/0 B`, `0` barriers, `0` atomics)
# =============================================================================


@triton.jit
def _g25_acv_lse_col_3dtma_kernel(
    q_ptr, k_ptr, scale_ptr, lse_col2_ptr,
    B, BT, T, N, C,
    T_PACK: tl.constexpr, Q_SUB: tl.constexpr, BLOCK_K: tl.constexpr,
    C0: tl.constexpr, C1: tl.constexpr,
):
    """Single flat loop (`0` nested loops) loading `[T_PACK, Q_SUB, C]` via 3D-TMA -> `128x64` `tcgen05.mma` `lse_col`."""
    pid_k = tl.program_id(0)
    pid_bg = tl.program_id(1)
    n_grp = T // T_PACK
    b_idx = pid_bg // n_grp
    g_idx = pid_bg % n_grp
    bt0 = b_idx * T + g_idx * T_PACK

    scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
    k_start = pid_k * BLOCK_K
    k_row0 = b_idx * N
    BQ: tl.constexpr = T_PACK * Q_SUB

    k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
    q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT, N, C], strides=[N * C, C, 1], block_shape=[T_PACK, Q_SUB, C0])
    k0_tile = k0_desc.load([k_row0 + k_start, 0])
    if C1 > 0:
        k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
        q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT, N, C], strides=[N * C, C, 1], block_shape=[T_PACK, Q_SUB, C1])
        k1_tile = k1_desc.load([k_row0 + k_start, C0])

    m_j = tl.full((T_PACK, BLOCK_K), -1e20, dtype=tl.float32)
    l_j = tl.zeros((T_PACK, BLOCK_K), dtype=tl.float32)

    for q0 in range(0, N, Q_SUB):
        q0_t = tl.reshape(q0_desc.load([bt0, q0, 0]), (BQ, C0))
        s_ij = tl.dot(q0_t, tl.trans(k0_tile))
        if C1 > 0:
            q1_t = tl.reshape(q1_desc.load([bt0, q0, C0]), (BQ, C1))
            s_ij = tl.dot(q1_t, tl.trans(k1_tile), acc=s_ij)
        sim3 = tl.reshape(s_ij * scale2, (T_PACK, Q_SUB, BLOCK_K))
        m_new = tl.maximum(m_j, tl.max(sim3, axis=1))
        alpha = tl.math.exp2(m_j - m_new)
        p = tl.math.exp2(sim3 - m_new[:, None, :])
        l_j = l_j * alpha + tl.sum(p, axis=1)
        m_j = m_new

    lse2 = m_j + tl.math.log2(tl.maximum(l_j, 1e-30))
    t_offs = bt0 + tl.arange(0, T_PACK)
    k_offs = k_start + tl.arange(0, BLOCK_K)
    tl.store(lse_col2_ptr + t_offs[:, None] * N + k_offs[None, :], lse2)


@triton.jit
def _g25_acv_fwd_auxtc_kernel(
    q_ptr, k_ptr, aux_ptr, coords_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr,
    z_dust_ptr, scale_ptr, lse_col2_ptr,
    pw_ptr, fw_ptr, uraw_ptr, ufg_raw_ptr, sfg_ptr, sbg_ptr, pdust_ptr, pcyc_ptr,
    lse2_ptr, lse_fg2_ptr, fg_idx_ptr, bg_idx_ptr,
    B, BT, T, N, C,
    HAS_DUSTBIN: tl.constexpr, COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
    C0: tl.constexpr, C1: tl.constexpr,
):
    """2D-TMA `[B*N, 16]` `aux_k` (`[m0_0, m0_1, c_y, c_x, 0..0]`) + `TF32` `tcgen05.mma` `AnchorCV` forward
    (`BLOCK_Q=64, BLOCK_K=32, nw=4, ns=2, maxnreg=255`: `197-202` regs, `49-57 KiB` SMEM, `2 CTAs/SM`, `0/0/0 B` spills)."""
    pid_q = tl.program_id(0)
    pid_bt = tl.program_id(1)
    b_idx = pid_bt // T

    scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
    z_dust2 = tl.load(z_dust_ptr).to(tl.float32) * _LOG2E if HAS_DUSTBIN else -1e20
    has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
    has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

    q_row0 = pid_bt * N
    k_row0 = b_idx * N
    q_start = q_row0 + pid_q * BLOCK_Q

    q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
    k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
    aux_desc = tl.make_tensor_descriptor(aux_ptr, shape=[B * N, 16], strides=[16, 1], block_shape=[BLOCK_K, 16])
    q0_tile = q0_desc.load([q_start, 0])
    if COMPUTE_F_WARP:
        fw0_desc = tl.make_tensor_descriptor(fw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
    if C1 > 0:
        q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
        k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
        q1_tile = q1_desc.load([q_start, C0])
        if COMPUTE_F_WARP:
            fw1_desc = tl.make_tensor_descriptor(fw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])

    if HAS_DUSTBIN:
        m_i = tl.full((BLOCK_Q,), z_dust2, dtype=tl.float32)
        l_i = tl.full((BLOCK_Q,), 1.0, dtype=tl.float32)
    else:
        m_i = tl.full((BLOCK_Q,), -1e20, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)

    aux_acc = tl.zeros((BLOCK_Q, 16), dtype=tl.float32)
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
    k_ar = tl.arange(0, BLOCK_K)

    for k0 in range(0, N, BLOCK_K):
        k_offs = k0 + k_ar
        k0_tile = k0_desc.load([k_row0 + k0, 0])
        s_ij = tl.dot(q0_tile, tl.trans(k0_tile))
        if C1 > 0:
            k1_tile = k1_desc.load([k_row0 + k0, C0])
            s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij)

        fg_j = tl.load(fg_u8_ptr + k_row0 + k_offs) != 0
        b_fg_m, b_fg_i = tl.max(tl.where(fg_j[None, :], s_ij, -1e20), axis=1, return_indices=True, return_indices_tie_break_left=True)
        b_bg_m, b_bg_i = tl.max(tl.where((~fg_j)[None, :], s_ij, -1e20), axis=1, return_indices=True, return_indices_tie_break_left=True)
        fg_upd = (b_fg_m > sfg_max) & (b_fg_m > -1e19)
        bg_upd = (b_bg_m > sbg_max) & (b_bg_m > -1e19)
        sfg_max = tl.where(fg_upd, b_fg_m, sfg_max)
        sfg_idx = tl.where(fg_upd, (k0 + b_fg_i).to(tl.int32), sfg_idx)
        sbg_max = tl.where(bg_upd, b_bg_m, sbg_max)
        sbg_idx = tl.where(bg_upd, (k0 + b_bg_i).to(tl.int32), sbg_idx)

        sim2 = s_ij * scale2
        m_new = tl.maximum(m_i, tl.max(sim2, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(sim2 - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        aux_tile = aux_desc.load([k_row0 + k0, 0])
        aux_acc = tl.dot(p, aux_tile, acc=aux_acc * alpha[:, None], input_precision="tf32")

        if COMPUTE_F_WARP:
            p_cast = p.to(k0_tile.dtype)
            fw0_acc = tl.dot(p_cast, k0_tile, acc=fw0_acc * alpha[:, None])
            if C1 > 0:
                fw1_acc = tl.dot(p_cast, k1_tile, acc=fw1_acc * alpha[:, None])

        if USE_CYCLE:
            lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs).to(tl.float32)
            a_rev = tl.math.exp2(sim2 - lc2_j[None, :])
            pcyc_acc = pcyc_acc * alpha + tl.sum(p * a_rev, axis=1)
        m_i = m_new

        sim_fg2 = tl.where(fg_j[None, :], sim2, -1e20)
        mfg_new = tl.maximum(m_fg, tl.max(sim_fg2, axis=1))
        afg = tl.math.exp2(m_fg - mfg_new)
        p_fg = tl.where(fg_j[None, :], tl.math.exp2(sim_fg2 - mfg_new[:, None]), 0.0)
        l_fg = l_fg * afg + tl.sum(p_fg, axis=1)
        c_y = tl.load(coords_ptr + k_offs * 2).to(tl.float32)
        c_x = tl.load(coords_ptr + k_offs * 2 + 1).to(tl.float32)
        ufg0 = ufg0 * afg + tl.sum(p_fg * c_y[None, :], axis=1)
        ufg1 = ufg1 * afg + tl.sum(p_fg * c_x[None, :], axis=1)
        m_fg = mfg_new

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    lse2 = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))
    pdust = tl.math.exp2(z_dust2 - lse2) if HAS_DUSTBIN else tl.zeros((BLOCK_Q,), dtype=tl.float32)
    inv_lfg = 1.0 / tl.maximum(l_fg, 1e-30)
    lse_fg2 = m_fg + tl.math.log2(tl.maximum(l_fg, 1e-30))

    bt_n = q_start + tl.arange(0, BLOCK_Q)
    c16 = tl.arange(0, 16)
    aux_norm = aux_acc * inv_l[:, None]
    tl.store(pw_ptr + bt_n[:, None] * 2 + c16[None, :], aux_norm, mask=c16[None, :] < 2)
    tl.store(uraw_ptr + bt_n[:, None] * 2 + (c16[None, :] - 2), aux_norm, mask=(c16[None, :] >= 2) & (c16[None, :] < 4))
    tl.store(ufg_raw_ptr + bt_n * 2, tl.where(has_fg, ufg0 * inv_lfg, 0.0))
    tl.store(ufg_raw_ptr + bt_n * 2 + 1, tl.where(has_fg, ufg1 * inv_lfg, 0.0))
    tl.store(sfg_ptr + bt_n, tl.where(has_fg & (sfg_idx >= 0), sfg_max, 0.0))
    tl.store(sbg_ptr + bt_n, tl.where(has_bg & (sbg_idx >= 0), sbg_max, 0.0))
    tl.store(pdust_ptr + bt_n, pdust)
    tl.store(pcyc_ptr + bt_n, pcyc_acc * inv_l if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32))
    tl.store(lse2_ptr + bt_n, lse2)
    tl.store(lse_fg2_ptr + bt_n, lse_fg2)
    tl.store(fg_idx_ptr + bt_n, tl.where(has_fg, sfg_idx, -1))
    tl.store(bg_idx_ptr + bt_n, tl.where(has_bg, sbg_idx, -1))

    if COMPUTE_F_WARP:
        fw0_desc.store([q_start, 0], (fw0_acc * inv_l[:, None]).to(q0_tile.dtype))
        if C1 > 0:
            fw1_desc.store([q_start, C0], (fw1_acc * inv_l[:, None]).to(q0_tile.dtype))


@triton.jit
def _g25_acv_pre_d_kernel(
    pw_ptr, dpw_ptr, uraw_ptr, duraw_ptr, ufg_ptr, dufg_ptr,
    fw_ptr, dfw_ptr, pdust_ptr, dpdust_ptr, pcyc_ptr, dpcyc_ptr,
    D_row_ptr, D_fg_ptr, dzdust_part_ptr,
    N, C,
    HAS_DUSTBIN: tl.constexpr, COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Unmasked `int32` zero-atomic `D_row` / `D_fg` / `dz_dust` pre-reduction (`0/0/0 B` spills, `0` barriers)."""
    pid_n = tl.program_id(0)
    pid_bt = tl.program_id(1)
    n_tiles = tl.num_programs(0)
    bt_n = pid_bt * N + pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    p2 = bt_n * 2

    d_row = (
        tl.load(pw_ptr + p2).to(tl.float32) * tl.load(dpw_ptr + p2).to(tl.float32)
        + tl.load(pw_ptr + p2 + 1).to(tl.float32) * tl.load(dpw_ptr + p2 + 1).to(tl.float32)
        + tl.load(uraw_ptr + p2).to(tl.float32) * tl.load(duraw_ptr + p2).to(tl.float32)
        + tl.load(uraw_ptr + p2 + 1).to(tl.float32) * tl.load(duraw_ptr + p2 + 1).to(tl.float32)
    )
    d_fg = (
        tl.load(ufg_ptr + p2).to(tl.float32) * tl.load(dufg_ptr + p2).to(tl.float32)
        + tl.load(ufg_ptr + p2 + 1).to(tl.float32) * tl.load(dufg_ptr + p2 + 1).to(tl.float32)
    )

    if COMPUTE_F_WARP:
        fw_base = bt_n[:, None] * C
        c_ar = tl.arange(0, BLOCK_C)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + c_ar
            fv = tl.load(fw_ptr + fw_base + c_offs[None, :]).to(tl.float32)
            dfv = tl.load(dfw_ptr + fw_base + c_offs[None, :]).to(tl.float32)
            d_row += tl.sum(fv * dfv, axis=1)

    if USE_CYCLE:
        d_row += tl.load(pcyc_ptr + bt_n).to(tl.float32) * tl.load(dpcyc_ptr + bt_n).to(tl.float32)

    if HAS_DUSTBIN:
        pd = tl.load(pdust_ptr + bt_n).to(tl.float32)
        dpd = tl.load(dpdust_ptr + bt_n).to(tl.float32)
        d_row += pd * dpd
        tl.store(dzdust_part_ptr + pid_bt * n_tiles + pid_n, tl.sum(pd * (dpd - d_row), axis=0))

    tl.store(D_row_ptr + bt_n, d_row)
    tl.store(D_fg_ptr + bt_n, d_fg)


@triton.jit
def _g25_acv_dcol_3dtma_kernel(
    q_ptr, k_ptr, scale_ptr, lse2_ptr, lse_col2_ptr, dpcyc_ptr, D_col_ptr,
    B, BT, T, N, C,
    T_PACK: tl.constexpr, Q_SUB: tl.constexpr, BLOCK_K: tl.constexpr,
    C0: tl.constexpr, C1: tl.constexpr,
):
    """Single flat loop (`0` nested loops) 3D-TMA `[T_PACK, Q_SUB, C]` `128x64` `tcgen05.mma` `dcol_pre` (`128` regs)."""
    pid_k = tl.program_id(0)
    pid_bg = tl.program_id(1)
    n_grp = T // T_PACK
    b_idx = pid_bg // n_grp
    g_idx = pid_bg % n_grp
    bt0 = b_idx * T + g_idx * T_PACK

    scale2 = tl.load(scale_ptr).to(tl.float32) * _LOG2E
    k_start = pid_k * BLOCK_K
    k_row0 = b_idx * N
    BQ: tl.constexpr = T_PACK * Q_SUB

    k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
    q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT, N, C], strides=[N * C, C, 1], block_shape=[T_PACK, Q_SUB, C0])
    k0_tile = k0_desc.load([k_row0 + k_start, 0])
    if C1 > 0:
        k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
        q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT, N, C], strides=[N * C, C, 1], block_shape=[T_PACK, Q_SUB, C1])
        k1_tile = k1_desc.load([k_row0 + k_start, C0])

    t_offs = bt0 + tl.arange(0, T_PACK)
    k_offs = k_start + tl.arange(0, BLOCK_K)
    q_sub_ar = tl.arange(0, Q_SUB)
    lc2_j = tl.load(lse_col2_ptr + t_offs[:, None] * N + k_offs[None, :]).to(tl.float32)
    acc = tl.zeros((T_PACK, BLOCK_K), dtype=tl.float32)

    for q0 in range(0, N, Q_SUB):
        q0_t = tl.reshape(q0_desc.load([bt0, q0, 0]), (BQ, C0))
        s_ij = tl.dot(q0_t, tl.trans(k0_tile))
        if C1 > 0:
            q1_t = tl.reshape(q1_desc.load([bt0, q0, C0]), (BQ, C1))
            s_ij = tl.dot(q1_t, tl.trans(k1_tile), acc=s_ij)
        sim3 = tl.reshape(s_ij * scale2, (T_PACK, Q_SUB, BLOCK_K))
        rq_offs = t_offs[:, None] * N + (q0 + q_sub_ar)[None, :]
        lse2_i = tl.load(lse2_ptr + rq_offs).to(tl.float32)
        dpc_i = tl.load(dpcyc_ptr + rq_offs).to(tl.float32)
        a_ij = tl.math.exp2(sim3 - lse2_i[:, :, None])
        a_rev = tl.math.exp2(sim3 - lc2_j[:, None, :])
        acc += tl.sum(a_rev * a_ij * dpc_i[:, :, None], axis=1)

    tl.store(D_col_ptr + t_offs[:, None] * N + k_offs[None, :], acc)


@triton.jit
def _g25_acv_bwd_dq_kernel(
    q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
    scale_ptr, lse2_ptr, lse_fg2_ptr, lse_col2_ptr, fg_idx_ptr, bg_idx_ptr,
    D_row_ptr, D_fg_ptr, D_col_ptr,
    dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
    dq_ptr, dscale_part_ptr,
    B, BT, T, N, C,
    COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
    C0: tl.constexpr, C1: tl.constexpr,
):
    """`dA`-first register-fused `AnchorCV` `bwd_dq` (`nw=4`, `2 CTAs/SM`, `0/0/0 B` spills at `C=128` & `C=192`)."""
    pid_q = tl.program_id(0)
    pid_bt = tl.program_id(1)
    n_q_tiles = tl.num_programs(0)
    b_idx = pid_bt // T

    scale = tl.load(scale_ptr).to(tl.float32)
    scale2 = scale * _LOG2E
    has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
    has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

    q_row0 = pid_bt * N
    k_row0 = b_idx * N
    q_start = q_row0 + pid_q * BLOCK_Q
    bt_n = q_start + tl.arange(0, BLOCK_Q)

    q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
    k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
    q0_tile = q0_desc.load([q_start, 0])
    if COMPUTE_F_WARP:
        df0_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C0])
        df0_tile = df0_desc.load([q_start, 0])
    if C1 > 0:
        q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
        k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
        q1_tile = q1_desc.load([q_start, C0])
        if COMPUTE_F_WARP:
            df1_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT * N, C], strides=[C, 1], block_shape=[BLOCK_Q, C1])
            df1_tile = df1_desc.load([q_start, C0])

    lse2_i = tl.load(lse2_ptr + bt_n).to(tl.float32)
    lse_fg2_i = tl.load(lse_fg2_ptr + bt_n).to(tl.float32)
    D_row_i = tl.load(D_row_ptr + bt_n).to(tl.float32)
    D_fg_i = tl.load(D_fg_ptr + bt_n).to(tl.float32)
    fgi = tl.load(fg_idx_ptr + bt_n)
    bgi = tl.load(bg_idx_ptr + bt_n)

    dpw0 = tl.load(dpw_ptr + bt_n * 2).to(tl.float32)
    dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1).to(tl.float32)
    dur0 = tl.load(duraw_ptr + bt_n * 2).to(tl.float32)
    dur1 = tl.load(duraw_ptr + bt_n * 2 + 1).to(tl.float32)
    duf0 = tl.load(dufg_ptr + bt_n * 2).to(tl.float32)
    duf1 = tl.load(dufg_ptr + bt_n * 2 + 1).to(tl.float32)
    dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n).to(tl.float32), 0.0)
    dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n).to(tl.float32), 0.0)
    dpc_i = tl.load(dpcyc_ptr + bt_n).to(tl.float32) if USE_CYCLE else tl.zeros((BLOCK_Q,), dtype=tl.float32)

    dq0_acc = tl.zeros((BLOCK_Q, C0), dtype=tl.float32)
    if C1 > 0:
        dq1_acc = tl.zeros((BLOCK_Q, C1), dtype=tl.float32)
    dscale_acc = tl.zeros((), dtype=tl.float32)
    k_ar = tl.arange(0, BLOCK_K)

    for k0 in range(0, N, BLOCK_K):
        k_offs = k0 + k_ar
        k0_tile = k0_desc.load([k_row0 + k0, 0])
        m0_0 = tl.load(m0_ptr + (k_row0 + k_offs) * 2).to(tl.float32)
        m0_1 = tl.load(m0_ptr + (k_row0 + k_offs) * 2 + 1).to(tl.float32)
        cy = tl.load(coords_ptr + k_offs * 2).to(tl.float32)
        cx = tl.load(coords_ptr + k_offs * 2 + 1).to(tl.float32)
        dA = dpw0[:, None] * m0_0[None, :] + dpw1[:, None] * m0_1[None, :] + dur0[:, None] * cy[None, :] + dur1[:, None] * cx[None, :] - D_row_i[:, None]
        if COMPUTE_F_WARP:
            dA = dA + tl.dot(df0_tile, tl.trans(k0_tile))
        s_ij = tl.dot(q0_tile, tl.trans(k0_tile))
        if C1 > 0:
            k1_tile = k1_desc.load([k_row0 + k0, C0])
            if COMPUTE_F_WARP:
                dA = dA + tl.dot(df1_tile, tl.trans(k1_tile))
            s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij)

        sim2 = s_ij * scale2
        a_ij = tl.math.exp2(sim2 - lse2_i[:, None])
        if USE_CYCLE:
            lc2_j = tl.load(lse_col2_ptr + q_row0 + k_offs).to(tl.float32)
            dcol_j = tl.load(D_col_ptr + q_row0 + k_offs).to(tl.float32)
            a_rev = tl.math.exp2(sim2 - lc2_j[None, :])
            d_sim = a_ij * (dA + dpc_i[:, None] * a_rev) + a_rev * (a_ij * dpc_i[:, None] - dcol_j[None, :])
        else:
            d_sim = a_ij * dA

        fg_j = (tl.load(fg_u8_ptr + k_row0 + k_offs) != 0) & has_fg
        d_sim = d_sim + tl.where(
            fg_j[None, :],
            tl.math.exp2(sim2 - lse_fg2_i[:, None]) * (duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :] - D_fg_i[:, None]),
            0.0,
        )

        dscale_acc += tl.sum(d_sim * s_ij)
        d_s = d_sim * scale + tl.where(k_offs[None, :] == fgi[:, None], dsfg[:, None], 0.0) + tl.where(k_offs[None, :] == bgi[:, None], dsbg[:, None], 0.0)
        ds_cast = d_s.to(k0_tile.dtype)
        dq0_acc = tl.dot(ds_cast, k0_tile, acc=dq0_acc)
        if C1 > 0:
            dq1_acc = tl.dot(ds_cast, k1_tile, acc=dq1_acc)

    c0_offs = tl.arange(0, C0)
    tl.store(dq_ptr + bt_n[:, None] * C + c0_offs[None, :], dq0_acc)
    if C1 > 0:
        c1_offs = C0 + tl.arange(0, C1)
        tl.store(dq_ptr + bt_n[:, None] * C + c1_offs[None, :], dq1_acc)
    tl.store(dscale_part_ptr + pid_bt * n_q_tiles + pid_q, dscale_acc)


@triton.jit
def _g25_acv_bwd_dk_3dtma_kernel(
    q_ptr, k_ptr, m0_ptr, fg_u8_ptr, has_fg_u8_ptr, has_bg_u8_ptr, coords_ptr,
    scale_ptr, lse2_ptr, lse_fg2_ptr, lse_col2_ptr, fg_idx_ptr, bg_idx_ptr,
    D_row_ptr, D_fg_ptr, D_col_ptr,
    dpw_ptr, dfw_ptr, duraw_ptr, dufg_ptr, dsfg_ptr, dsbg_ptr, dpcyc_ptr,
    dk_grp_ptr,
    B, BT, T, N, C,
    COMPUTE_F_WARP: tl.constexpr, USE_CYCLE: tl.constexpr,
    T_PACK: tl.constexpr, Q_SUB: tl.constexpr, BLOCK_K: tl.constexpr,
    C0: tl.constexpr, C1: tl.constexpr,
):
    """3D-TMA `[T_PACK, Q_SUB, C]` (`BQ=64, BLOCK_K=32, nw=8`) transposed `dk_T [C0, 32]` `bwd_dk`
    (`M=128/64` -> `100%` `tcgen05.mma`, `0` `mma.sync`, `145-172` regs, `0/0/0 B` spills, `0` atomics)."""
    pid_k = tl.program_id(0)
    pid_bg = tl.program_id(1)
    n_grp = T // T_PACK
    b_idx = pid_bg // n_grp
    g_idx = pid_bg % n_grp
    bt0 = b_idx * T + g_idx * T_PACK
    BQ: tl.constexpr = T_PACK * Q_SUB

    scale = tl.load(scale_ptr).to(tl.float32)
    scale2 = scale * _LOG2E
    has_fg = tl.load(has_fg_u8_ptr + b_idx) != 0
    has_bg = tl.load(has_bg_u8_ptr + b_idx) != 0

    k_start = pid_k * BLOCK_K
    k_offs = k_start + tl.arange(0, BLOCK_K)
    k_row0 = b_idx * N

    k0_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C0])
    q0_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT, N, C], strides=[N * C, C, 1], block_shape=[T_PACK, Q_SUB, C0])
    k0_tile = k0_desc.load([k_row0 + k_start, 0])
    if COMPUTE_F_WARP:
        df0_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT, N, C], strides=[N * C, C, 1], block_shape=[T_PACK, Q_SUB, C0])
    if C1 > 0:
        k1_desc = tl.make_tensor_descriptor(k_ptr, shape=[B * N, C], strides=[C, 1], block_shape=[BLOCK_K, C1])
        q1_desc = tl.make_tensor_descriptor(q_ptr, shape=[BT, N, C], strides=[N * C, C, 1], block_shape=[T_PACK, Q_SUB, C1])
        k1_tile = k1_desc.load([k_row0 + k_start, C0])
        if COMPUTE_F_WARP:
            df1_desc = tl.make_tensor_descriptor(dfw_ptr, shape=[BT, N, C], strides=[N * C, C, 1], block_shape=[T_PACK, Q_SUB, C1])

    m0_0 = tl.load(m0_ptr + (k_row0 + k_offs) * 2).to(tl.float32)
    m0_1 = tl.load(m0_ptr + (k_row0 + k_offs) * 2 + 1).to(tl.float32)
    cy = tl.load(coords_ptr + k_offs * 2).to(tl.float32)
    cx = tl.load(coords_ptr + k_offs * 2 + 1).to(tl.float32)
    fg_j = (tl.load(fg_u8_ptr + k_row0 + k_offs) != 0) & has_fg

    t_offs = bt0 + tl.arange(0, T_PACK)
    if USE_CYCLE:
        lc2_tk = tl.load(lse_col2_ptr + t_offs[:, None] * N + k_offs[None, :]).to(tl.float32)
        dcol_tk = tl.load(D_col_ptr + t_offs[:, None] * N + k_offs[None, :]).to(tl.float32)

    dk0_t = tl.zeros((C0, BLOCK_K), dtype=tl.float32)
    if C1 > 0:
        dk1_t = tl.zeros((C1, BLOCK_K), dtype=tl.float32)
    q_sub_ar = tl.arange(0, Q_SUB)

    for q0 in range(0, N, Q_SUB):
        bt_n = tl.reshape(t_offs[:, None] * N + (q0 + q_sub_ar)[None, :], (BQ,))

        q0_tile = tl.reshape(q0_desc.load([bt0, q0, 0]), (BQ, C0))
        s_ij = tl.dot(q0_tile, tl.trans(k0_tile))
        if C1 > 0:
            q1_tile = tl.reshape(q1_desc.load([bt0, q0, C0]), (BQ, C1))
            s_ij = tl.dot(q1_tile, tl.trans(k1_tile), acc=s_ij)

        sim2 = s_ij * scale2
        lse_fg2_i = tl.load(lse_fg2_ptr + bt_n).to(tl.float32)
        D_fg_i = tl.load(D_fg_ptr + bt_n).to(tl.float32)
        duf0 = tl.load(dufg_ptr + bt_n * 2).to(tl.float32)
        duf1 = tl.load(dufg_ptr + bt_n * 2 + 1).to(tl.float32)
        d_sim = tl.where(
            fg_j[None, :],
            tl.math.exp2(sim2 - lse_fg2_i[:, None]) * (duf0[:, None] * cy[None, :] + duf1[:, None] * cx[None, :] - D_fg_i[:, None]),
            0.0,
        )

        lse2_i = tl.load(lse2_ptr + bt_n).to(tl.float32)
        a_ij = tl.math.exp2(sim2 - lse2_i[:, None])
        if USE_CYCLE:
            a_rev = tl.reshape(tl.math.exp2(tl.reshape(sim2, (T_PACK, Q_SUB, BLOCK_K)) - lc2_tk[:, None, :]), (BQ, BLOCK_K))

        D_row_i = tl.load(D_row_ptr + bt_n).to(tl.float32)
        dpw0 = tl.load(dpw_ptr + bt_n * 2).to(tl.float32)
        dpw1 = tl.load(dpw_ptr + bt_n * 2 + 1).to(tl.float32)
        dur0 = tl.load(duraw_ptr + bt_n * 2).to(tl.float32)
        dur1 = tl.load(duraw_ptr + bt_n * 2 + 1).to(tl.float32)
        dA = dpw0[:, None] * m0_0[None, :] + dpw1[:, None] * m0_1[None, :] + dur0[:, None] * cy[None, :] + dur1[:, None] * cx[None, :] - D_row_i[:, None]

        if COMPUTE_F_WARP:
            a_cast = a_ij.to(q0_tile.dtype)
            df0_tile = tl.reshape(df0_desc.load([bt0, q0, 0]), (BQ, C0))
            dA = dA + tl.dot(df0_tile, tl.trans(k0_tile))
            dk0_t = tl.dot(tl.trans(df0_tile), a_cast, acc=dk0_t)
            if C1 > 0:
                df1_tile = tl.reshape(df1_desc.load([bt0, q0, C0]), (BQ, C1))
                dA = dA + tl.dot(df1_tile, tl.trans(k1_tile))
                dk1_t = tl.dot(tl.trans(df1_tile), a_cast, acc=dk1_t)

        if USE_CYCLE:
            dpc_i = tl.load(dpcyc_ptr + bt_n).to(tl.float32)
            dcol_2d = tl.reshape(a_rev, (T_PACK, Q_SUB, BLOCK_K)) * dcol_tk[:, None, :]
            d_sim = d_sim + a_ij * (dA + dpc_i[:, None] * (a_rev + a_rev)) - tl.reshape(dcol_2d, (BQ, BLOCK_K))
        else:
            d_sim = d_sim + a_ij * dA

        fgi = tl.load(fg_idx_ptr + bt_n)
        bgi = tl.load(bg_idx_ptr + bt_n)
        dsfg = tl.where(has_fg, tl.load(dsfg_ptr + bt_n).to(tl.float32), 0.0)
        dsbg = tl.where(has_bg, tl.load(dsbg_ptr + bt_n).to(tl.float32), 0.0)
        d_s = (d_sim * scale + tl.where(k_offs[None, :] == fgi[:, None], dsfg[:, None], 0.0) + tl.where(k_offs[None, :] == bgi[:, None], dsbg[:, None], 0.0)).to(q0_tile.dtype)
        dk0_t = tl.dot(tl.trans(q0_tile), d_s, acc=dk0_t)
        if C1 > 0:
            dk1_t = tl.dot(tl.trans(q1_tile), d_s, acc=dk1_t)

    out_row0 = pid_bg * N
    c0_offs = tl.arange(0, C0)
    tl.store(dk_grp_ptr + (out_row0 + k_offs)[:, None] * C + c0_offs[None, :], tl.trans(dk0_t))
    if C1 > 0:
        c1_offs = C0 + tl.arange(0, C1)
        tl.store(dk_grp_ptr + (out_row0 + k_offs)[:, None] * C + c1_offs[None, :], tl.trans(dk1_t))


# =============================================================================
# 4. Production `sm_103a` Launchers (`g25_mfbank_{fwd,bwd}_impl`, `g25_acv_{fwd,bwd}_impl`)
# =============================================================================


def g25_mfbank_fwd_impl(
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
    if not eligible_mfbank(phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t, zdust_t=zdust_t, w_prev=w_prev, w_best=w_best):
        raise ValueError("g25_mfbank_fwd_impl: ineligible inputs (shape, dtype, device, or sm_10x gate failed)")
    _ensure_tma_allocator()
    dev = phi_mf.device
    B, T, N, C = (int(d) for d in phi_mf.shape)
    BT = B * T
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        phic = _contig16(phi_mf)
        mc = _contig16(m_mem, dtype=torch.float32)
        tpc = _contig16(t_prev_idx.clamp(0, T - 1), dtype=torch.int32)
        tbc = _contig16(t_best_idx.clamp(0, T - 1), dtype=torch.int32)
        wpc = _contig16(w_prev, dtype=torch.float32)
        wbc = _contig16(w_best, dtype=torch.float32)
        sc = _contig16(scale_t.reshape(1), dtype=torch.float32)
        zc = _contig16(zdust_t.reshape(1), dtype=torch.float32)

        pw_prev = _empty_contig((B, T, N, 2), dev, torch.float32)
        pw_best = _empty_contig((B, T, N, 2), dev, torch.float32)
        f_warp = _empty_contig((B, T, N, C), dev, phic.dtype)
        s_fg = _empty_contig((B, T, N, 1), dev, torch.float32)
        s_bg = _empty_contig((B, T, N, 1), dev, torch.float32)
        p_dust = _empty_contig((B, T, N, 1), dev, torch.float32)
        lse2 = _empty_contig((B, T, N), dev, torch.float32)
        idx_fg = _empty_contig((B, T, N), dev, torch.int32)
        idx_bg = _empty_contig((B, T, N), dev, torch.int32)

        LAST_COMPILED["mfb_fwd"] = _g25_mfb_fwd_kernel[(N // 64, BT)](
            phic, mc, tpc, tbc, wpc, wbc, sc, zc,
            pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, lse2, idx_fg, idx_bg,
            BT, T, N, C,
            FG_THRESH=float(fg_thresh),
            BLOCK_Q=64, BLOCK_K=64, C0=128,
            num_warps=4, num_stages=3,
        )
    return pw_prev, pw_best, f_warp, s_fg, s_bg, p_dust, lse2, idx_fg, idx_bg


def g25_mfbank_bwd_impl(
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
    if not _eligible_mfbank_bwd(
        phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
        pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
        dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
    ):
        raise ValueError("g25_mfbank_bwd_impl: ineligible inputs (shape, dtype, device, or sm_10x gate failed)")
    _ensure_tma_allocator()
    dev = phi_mf.device
    B, T, N, C = (int(d) for d in phi_mf.shape)
    BT = B * T
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        phic = _contig16(phi_mf)
        mc = _contig16(m_mem, dtype=torch.float32)
        tpc = _contig16(t_prev_idx.clamp(0, T - 1), dtype=torch.int32)
        tbc = _contig16(t_best_idx.clamp(0, T - 1), dtype=torch.int32)
        sc = _contig16(scale_t.reshape(1), dtype=torch.float32)

        pw_p = _contig16(pw_prev, dtype=torch.float32)
        pw_b = _contig16(pw_best, dtype=torch.float32)
        fwc = _contig16(f_warp, dtype=phic.dtype)
        pdc = _contig16(p_dust, dtype=torch.float32)
        lse_c = _contig16(lse2, dtype=torch.float32)
        ifg_c = _contig16(idx_fg, dtype=torch.int32)
        ibg_c = _contig16(idx_bg, dtype=torch.int32)

        dpw_p = _contig16(dpw_prev, dtype=torch.float32)
        dpw_b = _contig16(dpw_best, dtype=torch.float32)
        df_c = _contig16(df_warp, dtype=phic.dtype)
        ds_f = _contig16(ds_fg, dtype=torch.float32)
        ds_b = _contig16(ds_bg, dtype=torch.float32)
        dp_d = _contig16(dp_dust, dtype=torch.float32)

        nqb = N // 64
        D_row = _empty_contig((B, T, N), dev, torch.float32)
        dzdust_part = _empty_contig((BT * nqb,), dev, torch.float32)
        LAST_COMPILED["mfb_pre_d"] = _g25_mfb_pre_d_kernel[(nqb, BT)](
            pw_p, pw_b, fwc, pdc, dpw_p, dpw_b, df_c, dp_d,
            D_row, dzdust_part, N, C,
            BLOCK_N=64, BLOCK_C=128, num_warps=4,
        )

        dq = _empty_contig((B, T, N, C), dev, torch.float32)
        dscale_part = _empty_contig((BT * nqb,), dev, torch.float32)
        LAST_COMPILED["mfb_bwd_dq"] = _g25_mfb_bwd_dq_kernel[(nqb, BT)](
            phic, mc, tpc, tbc, sc,
            lse_c, D_row, ifg_c, ibg_c,
            dpw_p, dpw_b, df_c, ds_f, ds_b,
            dq, dscale_part,
            BT, T, N, C, nqb,
            BLOCK_Q=64, BLOCK_K=32, C0=128,
            num_warps=4, num_stages=3,
        )

        dk_prev = _empty_contig((B, T, N, C), dev, torch.float32)
        dk_best = _empty_contig((B, T, N, C), dev, torch.float32)
        LAST_COMPILED["mfb_bwd_dk"] = _g25_mfb_bwd_dk_kernel[(N // 64, 2, BT)](
            phic, mc, tpc, tbc, sc,
            lse_c, D_row, ifg_c, ibg_c,
            dpw_p, dpw_b, df_c, ds_f, ds_b,
            dk_prev, dk_best,
            BT, T, N, C,
            BLOCK_Q=64, BLOCK_K=64, C0=128,
            num_warps=4, num_stages=3,
        )

        d_phi = _empty_contig((B, T, N, C), dev, phic.dtype)
        nc = N * C
        LAST_COMPILED["mfb_scatter_reduce"] = _g25_mfb_scatter_reduce_kernel[(nc // 1024, BT)](
            dq, dk_prev, dk_best, tpc, tbc, d_phi,
            T, nc, BLOCK_E=1024, num_warps=4,
        )
        d_scale = dscale_part.sum().reshape(1).to(dtype=scale_t.dtype)
        d_zdust = dzdust_part.sum().reshape(1)
    return d_phi, d_scale, d_zdust


def g25_acv_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    m0_2ch: torch.Tensor,
    fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor,
    has_bg_u8: torch.Tensor,
    coords: torch.Tensor,
    z_dust: torch.Tensor,
    scale: torch.Tensor,
    has_dustbin: bool,
    compute_f_warp: bool,
    use_cycle: bool,
    compute_lse_col: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    comp_dtype = _resolve_cuda_compute_dtype(q)
    if not eligible_acv(q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale, comp_dtype, z_dust=z_dust):
        raise ValueError("g25_acv_fwd_impl: ineligible inputs (shape, dtype, device, or sm_10x gate failed)")
    _ensure_tma_allocator()
    dev = q.device
    B, T, N, C = (int(d) for d in q.shape)
    BT = B * T
    c0, c1 = (128, 0) if C == 128 else (128, 64)

    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        qc = _contig16(q, dtype=comp_dtype)
        kc = _contig16(k, dtype=comp_dtype)
        m0c = _contig16(m0_2ch, dtype=torch.float32)
        fgc = _contig16(fg_u8)
        hfgc = _contig16(has_fg_u8)
        hbgc = _contig16(has_bg_u8)
        coordsc = _contig16(coords, dtype=torch.float32)
        zdc = _contig16(z_dust.reshape(1), dtype=torch.float32)
        scc = _contig16(scale.reshape(1), dtype=torch.float32)

        aux_k = torch.zeros((B, N, 16), device=dev, dtype=torch.float32)
        aux_k[:, :, 0:2] = m0c
        aux_k[:, :, 2:4] = coordsc.unsqueeze(0).expand(B, N, 2)

        need_lse_col = bool(use_cycle or compute_lse_col)
        if need_lse_col:
            lse_col2 = _empty_contig((B, T, N), dev, torch.float32)
            tp_lc, qs_lc = _pick_tpack_128(T, N, max_tpack=4)
            LAST_COMPILED[f"acv_lse_col_c{C}"] = _g25_acv_lse_col_3dtma_kernel[(N // 64, B * (T // tp_lc))](
                qc, kc, scc, lse_col2,
                B, BT, T, N, C,
                T_PACK=tp_lc, Q_SUB=qs_lc, BLOCK_K=64,
                C0=c0, C1=c1,
                num_warps=8, num_stages=3, maxnreg=255,
            )
        else:
            lse_col2 = torch.zeros((1,), device=dev, dtype=torch.float32)

        pw = _empty_contig((B, T, N, 2), dev, torch.float32)
        fw = _empty_contig((B, T, N, C), dev, qc.dtype) if compute_f_warp else qc.new_empty((0,), dtype=qc.dtype)
        uraw = _empty_contig((B, T, N, 2), dev, torch.float32)
        ufg_raw = _empty_contig((B, T, N, 2), dev, torch.float32)
        sfg = _empty_contig((B, T, N), dev, torch.float32)
        sbg = _empty_contig((B, T, N), dev, torch.float32)
        pdust = _empty_contig((B, T, N), dev, torch.float32)
        pcyc = _empty_contig((B, T, N), dev, torch.float32)
        lse2 = _empty_contig((B, T, N), dev, torch.float32)
        lse_fg2 = _empty_contig((B, T, N), dev, torch.float32)
        fg_idx = _empty_contig((B, T, N), dev, torch.int32)
        bg_idx = _empty_contig((B, T, N), dev, torch.int32)

        LAST_COMPILED[f"acv_fwd_c{C}"] = _g25_acv_fwd_auxtc_kernel[(N // 64, BT)](
            qc, kc, aux_k, coordsc, fgc, hfgc, hbgc, zdc, scc, lse_col2,
            pw, fw if compute_f_warp else qc, uraw, ufg_raw, sfg, sbg, pdust, pcyc,
            lse2, lse_fg2, fg_idx, bg_idx,
            B, BT, T, N, C,
            HAS_DUSTBIN=bool(has_dustbin), COMPUTE_F_WARP=bool(compute_f_warp), USE_CYCLE=bool(use_cycle),
            BLOCK_Q=64, BLOCK_K=32, C0=c0, C1=c1,
            num_warps=4, num_stages=2, maxnreg=255,
        )
    return pw, fw, uraw, ufg_raw, sfg, sbg, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx


def g25_acv_bwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    m0_2ch: torch.Tensor,
    fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor,
    has_bg_u8: torch.Tensor,
    coords: torch.Tensor,
    scale: torch.Tensor,
    pw: torch.Tensor,
    fw: torch.Tensor,
    uraw: torch.Tensor,
    ufg_raw: torch.Tensor,
    pdust: torch.Tensor,
    pcyc: torch.Tensor,
    lse2: torch.Tensor,
    lse_fg2: torch.Tensor,
    lse_col2: torch.Tensor,
    fg_idx: torch.Tensor,
    bg_idx: torch.Tensor,
    dpw: torch.Tensor,
    dfw: torch.Tensor,
    duraw: torch.Tensor,
    dufg: torch.Tensor,
    dsfg: torch.Tensor,
    dsbg: torch.Tensor,
    dpdust: torch.Tensor,
    dpcyc: torch.Tensor,
    has_dustbin: bool,
    compute_f_warp: bool,
    use_cycle: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    comp_dtype = fw.dtype if (compute_f_warp and fw.numel() > 0) else q.dtype
    if not _eligible_acv_bwd(
        q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
        pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
        dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc,
        comp_dtype, compute_f_warp, use_cycle,
    ):
        raise ValueError("g25_acv_bwd_impl: ineligible inputs (shape, dtype, device, or sm_10x gate failed)")
    _ensure_tma_allocator()
    dev = q.device
    B, T, N, C = (int(d) for d in q.shape)
    BT = B * T
    c0, c1 = (128, 0) if C == 128 else (128, 64)

    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        qc = _contig16(q, dtype=comp_dtype)
        kc = _contig16(k, dtype=comp_dtype)
        m0c = _contig16(m0_2ch, dtype=torch.float32)
        fgc = _contig16(fg_u8)
        hfgc = _contig16(has_fg_u8)
        hbgc = _contig16(has_bg_u8)
        coordsc = _contig16(coords, dtype=torch.float32)
        scc = _contig16(scale.reshape(1), dtype=torch.float32)

        pwc = _contig16(pw, dtype=torch.float32)
        fwc = _contig16(fw, dtype=qc.dtype) if compute_f_warp else qc
        urawc = _contig16(uraw, dtype=torch.float32)
        ufgc = _contig16(ufg_raw, dtype=torch.float32)
        pdustc = _contig16(pdust, dtype=torch.float32)
        pcycc = _contig16(pcyc, dtype=torch.float32)
        lse2c = _contig16(lse2, dtype=torch.float32)
        lse_fg2c = _contig16(lse_fg2, dtype=torch.float32)
        lse_col2c = _contig16(lse_col2, dtype=torch.float32)
        fg_idxc = _contig16(fg_idx, dtype=torch.int32)
        bg_idxc = _contig16(bg_idx, dtype=torch.int32)

        dpwc = _contig16(dpw, dtype=torch.float32)
        dfw_arg = _contig16(dfw, dtype=qc.dtype) if compute_f_warp else qc
        durc = _contig16(duraw, dtype=torch.float32)
        dufc = _contig16(dufg, dtype=torch.float32)
        dsfgc = _contig16(dsfg, dtype=torch.float32)
        dsbgc = _contig16(dsbg, dtype=torch.float32)
        dpdc = _contig16(dpdust, dtype=torch.float32)
        dpcc = _contig16(dpcyc, dtype=torch.float32)

        n_d_tiles = N // 64
        D_row = _empty_contig((B, T, N), dev, torch.float32)
        D_fg = _empty_contig((B, T, N), dev, torch.float32)
        dzdust_part = _empty_contig((BT, n_d_tiles), dev, torch.float32) if has_dustbin else torch.zeros((1,), device=dev, dtype=torch.float32)
        LAST_COMPILED[f"acv_pre_d_c{C}"] = _g25_acv_pre_d_kernel[(n_d_tiles, BT)](
            pwc, dpwc, urawc, durc, ufgc, dufc, fwc, dfw_arg, pdustc, dpdc, pcycc, dpcc,
            D_row, D_fg, dzdust_part, N, C,
            HAS_DUSTBIN=bool(has_dustbin), COMPUTE_F_WARP=bool(compute_f_warp), USE_CYCLE=bool(use_cycle),
            BLOCK_N=64, BLOCK_C=64, num_warps=4,
        )
        dz_dust = dzdust_part.sum().reshape(1) if has_dustbin else dzdust_part

        if use_cycle:
            D_col = _empty_contig((B, T, N), dev, torch.float32)
            tp_dc, qs_dc = _pick_tpack_128(T, N, max_tpack=8)
            LAST_COMPILED[f"acv_dcol_c{C}"] = _g25_acv_dcol_3dtma_kernel[(N // 64, B * (T // tp_dc))](
                qc, kc, scc, lse2c, lse_col2c, dpcc, D_col,
                B, BT, T, N, C,
                T_PACK=tp_dc, Q_SUB=qs_dc, BLOCK_K=64,
                C0=c0, C1=c1,
                num_warps=8, num_stages=2,
            )
        else:
            D_col = torch.zeros((1,), device=dev, dtype=torch.float32)

        n_q_tiles = N // 64
        dq = _empty_contig((B, T, N, C), dev, qc.dtype)
        dscale_part = _empty_contig((BT, n_q_tiles), dev, torch.float32)
        LAST_COMPILED[f"acv_bwd_dq_c{C}"] = _g25_acv_bwd_dq_kernel[(n_q_tiles, BT)](
            qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
            scc, lse2c, lse_fg2c, lse_col2c, fg_idxc, bg_idxc,
            D_row, D_fg, D_col,
            dpwc, dfw_arg, durc, dufc, dsfgc, dsbgc, dpcc,
            dq, dscale_part,
            B, BT, T, N, C,
            COMPUTE_F_WARP=bool(compute_f_warp), USE_CYCLE=bool(use_cycle),
            BLOCK_Q=64, BLOCK_K=32, C0=c0, C1=c1,
            num_warps=4, num_stages=3, maxnreg=255,
        )

        tp_dk, qs_dk = _pick_tpack_64(T, N)
        ns_dk = 3 if tp_dk == 4 else 2
        dk_grp = _empty_contig((B, T // tp_dk, N, C), dev, torch.float32)
        LAST_COMPILED[f"acv_bwd_dk_c{C}"] = _g25_acv_bwd_dk_3dtma_kernel[(N // 32, B * (T // tp_dk))](
            qc, kc, m0c, fgc, hfgc, hbgc, coordsc,
            scc, lse2c, lse_fg2c, lse_col2c, fg_idxc, bg_idxc,
            D_row, D_fg, D_col,
            dpwc, dfw_arg, durc, dufc, dsfgc, dsbgc, dpcc,
            dk_grp,
            B, BT, T, N, C,
            COMPUTE_F_WARP=bool(compute_f_warp), USE_CYCLE=bool(use_cycle),
            T_PACK=tp_dk, Q_SUB=qs_dk, BLOCK_K=32, C0=c0, C1=c1,
            num_warps=8, num_stages=ns_dk, maxnreg=255,
        )

        dk_out = dk_grp.sum(dim=1).to(dtype=k.dtype, memory_format=torch.contiguous_format)
        del dk_grp
        dscale = dscale_part.sum().reshape(1)
        dq_out = dq if dq.dtype == q.dtype else dq.to(dtype=q.dtype, memory_format=torch.contiguous_format)
    return dq_out, dk_out, dz_dust, dscale


# =============================================================================
# 5. Refcounted, Reversible, Buried-Safe Process-Wide Patcher (`s18`, `q2`, `corr_kernels`)
# =============================================================================

_LOCK = threading.RLock()
_TLS = threading.local()
_STATE: dict[str, Any] = {"refs": 0, "epoch": 0, "active_recs": [], "live_tokens": set()}
G25B2_STATS: dict[str, int] = {"acv_fwd": 0, "acv_bwd": 0, "mfb_fwd": 0, "mfb_bwd": 0, "fallback": 0}


def reset_g25b2_stats() -> None:
    for k in G25B2_STATS:
        G25B2_STATS[k] = 0


def _bump_stat(key: str) -> None:
    if not torch.compiler.is_compiling():
        G25B2_STATS[key] += 1


def _call_fallback(orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    if torch.compiler.is_compiling():
        return orig_fn(*args, **kwargs)
    depth = getattr(_TLS, "fb_depth", 0)
    if depth == 0:
        _bump_stat("fallback")
    _TLS.fb_depth = depth + 1
    try:
        return orig_fn(*args, **kwargs)
    finally:
        _TLS.fb_depth = depth


def _make_acv_fwd_wrapper(rec: dict[str, Any]) -> Callable[..., Any]:
    orig_fn = rec["orig"]

    def _wrapped_acv_fwd(
        q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
        has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor,
        z_dust: torch.Tensor, scale: torch.Tensor,
        has_dustbin: bool, compute_f_warp: bool, use_cycle: bool, compute_lse_col: bool,
    ) -> Any:
        comp_dtype = _resolve_cuda_compute_dtype(q)
        if rec["active"] and eligible_acv(q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale, comp_dtype, z_dust=z_dust):
            _bump_stat("acv_fwd")
            return g25_acv_fwd_impl(
                q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
                has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
            )
        return _call_fallback(
            orig_fn, q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, z_dust, scale,
            has_dustbin, compute_f_warp, use_cycle, compute_lse_col,
        )

    _wrapped_acv_fwd.__name__ = f"g25b2_{rec['attr']}"
    return _wrapped_acv_fwd


def _make_acv_bwd_wrapper(rec: dict[str, Any]) -> Callable[..., Any]:
    orig_fn = rec["orig"]

    def _wrapped_acv_bwd(
        q: torch.Tensor, k: torch.Tensor, m0_2ch: torch.Tensor, fg_u8: torch.Tensor,
        has_fg_u8: torch.Tensor, has_bg_u8: torch.Tensor, coords: torch.Tensor, scale: torch.Tensor,
        pw: torch.Tensor, fw: torch.Tensor, uraw: torch.Tensor, ufg_raw: torch.Tensor,
        pdust: torch.Tensor, pcyc: torch.Tensor, lse2: torch.Tensor, lse_fg2: torch.Tensor,
        lse_col2: torch.Tensor, fg_idx: torch.Tensor, bg_idx: torch.Tensor,
        dpw: torch.Tensor, dfw: torch.Tensor, duraw: torch.Tensor, dufg: torch.Tensor,
        dsfg: torch.Tensor, dsbg: torch.Tensor, dpdust: torch.Tensor, dpcyc: torch.Tensor,
        has_dustbin: bool, compute_f_warp: bool, use_cycle: bool,
    ) -> Any:
        comp_dtype = fw.dtype if (compute_f_warp and fw.numel() > 0) else q.dtype
        if rec["active"] and _eligible_acv_bwd(
            q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
            dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc,
            comp_dtype, compute_f_warp, use_cycle,
        ):
            _bump_stat("acv_bwd")
            return g25_acv_bwd_impl(
                q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
                pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
                dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc,
                has_dustbin, compute_f_warp, use_cycle,
            )
        return _call_fallback(
            orig_fn, q, k, m0_2ch, fg_u8, has_fg_u8, has_bg_u8, coords, scale,
            pw, fw, uraw, ufg_raw, pdust, pcyc, lse2, lse_fg2, lse_col2, fg_idx, bg_idx,
            dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc,
            has_dustbin, compute_f_warp, use_cycle,
        )

    _wrapped_acv_bwd.__name__ = f"g25b2_{rec['attr']}"
    return _wrapped_acv_bwd


def _make_mfb_fwd_wrapper(rec: dict[str, Any]) -> Callable[..., Any]:
    orig_fn = rec["orig"]

    def _wrapped_mfb_fwd(
        phi_mf: torch.Tensor, m_mem: torch.Tensor, t_prev_idx: torch.Tensor, t_best_idx: torch.Tensor,
        w_prev: torch.Tensor, w_best: torch.Tensor, scale_t: torch.Tensor, zdust_t: torch.Tensor, fg_thresh: float,
    ) -> Any:
        if rec["active"] and eligible_mfbank(phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t, zdust_t=zdust_t, w_prev=w_prev, w_best=w_best):
            _bump_stat("mfb_fwd")
            return g25_mfbank_fwd_impl(phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, scale_t, zdust_t, fg_thresh)
        return _call_fallback(orig_fn, phi_mf, m_mem, t_prev_idx, t_best_idx, w_prev, w_best, scale_t, zdust_t, fg_thresh)

    _wrapped_mfb_fwd.__name__ = f"g25b2_{rec['attr']}"
    return _wrapped_mfb_fwd


def _make_mfb_bwd_wrapper(rec: dict[str, Any]) -> Callable[..., Any]:
    orig_fn = rec["orig"]

    def _wrapped_mfb_bwd(
        phi_mf: torch.Tensor, m_mem: torch.Tensor, t_prev_idx: torch.Tensor, t_best_idx: torch.Tensor, scale_t: torch.Tensor,
        pw_prev: torch.Tensor, pw_best: torch.Tensor, f_warp: torch.Tensor, p_dust: torch.Tensor,
        lse2: torch.Tensor, idx_fg: torch.Tensor, idx_bg: torch.Tensor,
        dpw_prev: torch.Tensor, dpw_best: torch.Tensor, df_warp: torch.Tensor,
        ds_fg: torch.Tensor, ds_bg: torch.Tensor, dp_dust: torch.Tensor,
    ) -> Any:
        if rec["active"] and _eligible_mfbank_bwd(
            phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
            pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
            dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
        ):
            _bump_stat("mfb_bwd")
            return g25_mfbank_bwd_impl(
                phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
                pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
                dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
            )
        return _call_fallback(
            orig_fn, phi_mf, m_mem, t_prev_idx, t_best_idx, scale_t,
            pw_prev, pw_best, f_warp, p_dust, lse2, idx_fg, idx_bg,
            dpw_prev, dpw_best, df_warp, ds_fg, ds_bg, dp_dust,
        )

    _wrapped_mfb_bwd.__name__ = f"g25b2_{rec['attr']}"
    return _wrapped_mfb_bwd


def _target_slots() -> list[tuple[Any, str, Callable[[dict[str, Any]], Callable[..., Any]]]]:
    from gb300_speedup_lab.gen7b_kernels import mfbank_corr_q2_wave7 as q2
    from gb300_speedup_lab.loss_corr import s18_corr_loss_640_fast as s18
    from second_opt.vos import corr_kernels as ck

    return [
        (s18, "_s18_acv_fwd_impl", _make_acv_fwd_wrapper),
        (s18, "_s18_acv_bwd_impl", _make_acv_bwd_wrapper),
        (q2, "_acv_q2_fwd_impl", _make_acv_fwd_wrapper),
        (q2, "_acv_q2_bwd_impl", _make_acv_bwd_wrapper),
        (ck, "_acv_q2_fwd_impl", _make_acv_fwd_wrapper),
        (ck, "_acv_q2_bwd_impl", _make_acv_bwd_wrapper),
        (q2, "_mf_bank_q2_fwd_impl", _make_mfb_fwd_wrapper),
        (q2, "_mf_bank_q2_bwd_impl", _make_mfb_bwd_wrapper),
        (ck, "_mf_bank_q2_fwd_impl", _make_mfb_fwd_wrapper),
        (ck, "_mf_bank_q2_bwd_impl", _make_mfb_bwd_wrapper),
    ]


def patch_g25_anchorcv_mfbank(model: Any = None) -> dict[str, Any]:
    """Install G25-B2 `AnchorCV` + `MFBank` `sm_103a` kernels across `s18`, `q2`, and `corr_kernels` (refcounted,
    transactional, reversible, buried-safe, and cross-epoch closure-safe; zero Dynamo recompiles when toggled)."""
    del model
    with _LOCK:
        if _STATE["refs"] == 0:
            new_recs: list[dict[str, Any]] = []
            try:
                for mod, attr, builder in _target_slots():
                    cur = getattr(mod, attr)
                    rec: dict[str, Any] = {"mod": mod, "attr": attr, "orig": cur, "active": True}
                    wrapper = builder(rec)
                    rec["wrapper"] = wrapper
                    setattr(mod, attr, wrapper)
                    new_recs.append(rec)
            except BaseException:
                for rec in reversed(new_recs):
                    rec["active"] = False
                    setattr(rec["mod"], rec["attr"], rec["orig"])
                raise
            _STATE["active_recs"] = new_recs
            _STATE["live_tokens"].clear()
            _STATE["epoch"] += 1
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "epoch": _STATE["epoch"], "n_slots": len(_STATE["active_recs"])}


def unpatch_g25_anchorcv_mfbank(model: Any = None) -> int:
    del model
    with _LOCK:
        if _STATE["refs"] == 0:
            return 0
        _STATE["refs"] -= 1
        if _STATE["refs"] == 0:
            for rec in _STATE["active_recs"]:
                rec["active"] = False
                if getattr(rec["mod"], rec["attr"]) is rec["wrapper"]:
                    setattr(rec["mod"], rec["attr"], rec["orig"])
            _STATE["active_recs"] = []
            _STATE["live_tokens"].clear()
        return _STATE["refs"]


class G25B2Handle:
    """Single-release, epoch-stamped, `copy`/`deepcopy`-safe handle / context manager returned by `install_g25b2`."""

    def __init__(self, report: dict[str, Any], *, _token: object | None = None) -> None:
        self.report = report
        self._epoch = int(report["epoch"])
        self._token = _token

    def uninstall(self) -> int:
        with _LOCK:
            tok = self._token
            self._token = None
            if tok is None or _STATE["refs"] <= 0 or self._epoch != int(_STATE["epoch"]) or tok not in _STATE["live_tokens"]:
                return int(_STATE["refs"])
            _STATE["live_tokens"].discard(tok)
            return unpatch_g25_anchorcv_mfbank()

    def __copy__(self) -> "G25B2Handle":
        return G25B2Handle(dict(self.report), _token=None)

    def __deepcopy__(self, memo: dict[int, Any]) -> "G25B2Handle":
        return G25B2Handle(copy.deepcopy(self.report, memo), _token=None)

    def __enter__(self) -> "G25B2Handle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()


def install_g25b2(model: Any = None) -> G25B2Handle:
    with _LOCK:
        rep = patch_g25_anchorcv_mfbank(model)
        tok = object()
        _STATE["live_tokens"].add(tok)
        return G25B2Handle(rep, _token=tok)


# =============================================================================
# 6. Pure-PyTorch Float64 CPU Reference Emulators (Mirroring Exact Kernel Math)
# =============================================================================


def _argmax_masked_tie_break_left(scores: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`scores [..., K]` float64, `mask [..., K]` bool -> `(max_val [...], idx [...] int32)` with leftmost tie-break
    and `(0.0, -1)` when a row has zero valid entries."""
    neg = torch.full_like(scores, -1e20)
    masked = torch.where(mask, scores, neg)
    any_valid = mask.any(dim=-1)
    max_v, max_i = masked.max(dim=-1)  # PyTorch `Tensor.max(dim)` breaks ties to the smallest (leftmost) index
    out_v = torch.where(any_valid, max_v, torch.zeros_like(max_v))
    out_i = torch.where(any_valid, max_i.to(torch.int32), torch.full_like(max_i, -1, dtype=torch.int32))
    return out_v, out_i


def emulate_mfbank_g25_f64(
    phi_mf: torch.Tensor,
    m_mem: torch.Tensor,
    t_prev_idx: torch.Tensor,
    t_best_idx: torch.Tensor,
    w_prev: torch.Tensor,
    w_best: torch.Tensor,
    scale_t: torch.Tensor,
    zdust_t: torch.Tensor,
    fg_thresh: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Pure-PyTorch float64 CPU-runnable mirror of `_g25_mfb_fwd_kernel` (2-pass prev/best bank + dustbin + leftmost
    tie-break FG/BG argmax over global `[0..2N)`)."""
    B, T, N, C = phi_mf.shape
    phi = phi_mf.double()
    mm = m_mem.double()
    sc = scale_t.double().reshape(())
    zd = zdust_t.double().reshape(())

    pw_prev = torch.empty((B, T, N, 2), device=phi.device, dtype=torch.float64)
    pw_best = torch.empty((B, T, N, 2), device=phi.device, dtype=torch.float64)
    f_warp = torch.empty((B, T, N, C), device=phi.device, dtype=torch.float64)
    s_fg = torch.empty((B, T, N, 1), device=phi.device, dtype=torch.float64)
    s_bg = torch.empty((B, T, N, 1), device=phi.device, dtype=torch.float64)
    p_dust = torch.empty((B, T, N, 1), device=phi.device, dtype=torch.float64)
    lse2 = torch.empty((B, T, N), device=phi.device, dtype=torch.float64)
    idx_fg = torch.empty((B, T, N), device=phi.device, dtype=torch.int32)
    idx_bg = torch.empty((B, T, N), device=phi.device, dtype=torch.int32)

    for b in range(B):
        for t in range(T):
            q = phi[b, t]
            tp = max(0, min(T - 1, int(t_prev_idx[b, t].item())))
            tb = max(0, min(T - 1, int(t_best_idx[b, t].item())))
            kp, kb = phi[b, tp], phi[b, tb]
            mp, mb = mm[b, tp], mm[b, tb]
            cos_p = q @ kp.t()
            cos_b = q @ kb.t()
            cos_all = torch.cat([cos_p, cos_b], dim=-1)  # [N, 2N]

            fg_p = (mp[:, 1] * float(w_prev[b, t].item())) > float(fg_thresh)
            fg_b = (mb[:, 1] * float(w_best[b, t].item())) > float(fg_thresh)
            bg_p = (mp[:, 1] * float(w_prev[b, t].item())) <= float(fg_thresh)
            bg_b = (mb[:, 1] * float(w_best[b, t].item())) <= float(fg_thresh)
            fg_all = torch.cat([fg_p, fg_b], dim=0).unsqueeze(0).expand(N, 2 * N)
            bg_all = torch.cat([bg_p, bg_b], dim=0).unsqueeze(0).expand(N, 2 * N)

            sf, ifg = _argmax_masked_tie_break_left(cos_all, fg_all)
            sb, ibg = _argmax_masked_tie_break_left(cos_all, bg_all)

            logits = torch.cat([cos_all * sc, zd.expand(N, 1)], dim=-1)
            lse_ln = torch.logsumexp(logits, dim=-1)
            probs = torch.exp(logits - lse_ln.unsqueeze(-1))
            pp, pb, pd = probs[:, :N], probs[:, N : 2 * N], probs[:, 2 * N :]

            pw_prev[b, t] = pp @ mp
            pw_best[b, t] = pb @ mb
            f_warp[b, t] = pp @ kp + pb @ kb
            s_fg[b, t] = sf.unsqueeze(-1)
            s_bg[b, t] = sb.unsqueeze(-1)
            p_dust[b, t] = pd
            lse2[b, t] = lse_ln / _LN2_F
            idx_fg[b, t] = ifg
            idx_bg[b, t] = ibg

    return {
        "pw_prev": pw_prev, "pw_best": pw_best, "f_warp": f_warp,
        "s_fg": s_fg, "s_bg": s_bg, "p_dust": p_dust,
        "lse2": lse2, "idx_fg": idx_fg, "idx_bg": idx_bg,
    }


def emulate_acv_g25_f64(
    q: torch.Tensor,
    k: torch.Tensor,
    m0_2ch: torch.Tensor,
    fg_u8: torch.Tensor,
    has_fg_u8: torch.Tensor,
    has_bg_u8: torch.Tensor,
    coords: torch.Tensor,
    z_dust: torch.Tensor,
    scale: torch.Tensor,
    *,
    has_dustbin: bool = True,
    compute_f_warp: bool = True,
    use_cycle: bool = True,
    compute_lse_col: bool = True,
) -> dict[str, torch.Tensor]:
    """Pure-PyTorch float64 CPU-runnable mirror of `_g25_acv_lse_col_3dtma_kernel` + `_g25_acv_fwd_auxtc_kernel`."""
    B, T, N, C = q.shape
    qd, kd = q.double(), k.double()
    m0d = m0_2ch.double()
    cd = coords.double()
    sc = scale.double().reshape(())
    zd = z_dust.double().reshape(())

    aux_k = torch.zeros((B, N, 16), device=q.device, dtype=torch.float64)
    aux_k[:, :, 0:2] = m0d
    aux_k[:, :, 2:4] = cd.unsqueeze(0).expand(B, N, 2)

    s_all = torch.einsum("btnc,bmk->btnm", qd, kd.transpose(-1, -2)) if False else torch.matmul(qd, kd.unsqueeze(1).transpose(-1, -2))
    sim = s_all * sc

    need_lc = bool(use_cycle or compute_lse_col)
    lse_col_ln = torch.logsumexp(sim, dim=2)  # [B, T, N] over query axis
    lse_col2 = (lse_col_ln / _LN2_F) if need_lc else torch.zeros((1,), device=q.device, dtype=torch.float64)

    if has_dustbin:
        logits_row = torch.cat([sim, zd.expand(B, T, N, 1)], dim=-1)
    else:
        logits_row = sim
    lse_ln = torch.logsumexp(logits_row, dim=-1)
    probs_full = torch.exp(logits_row - lse_ln.unsqueeze(-1))
    a_ij = probs_full[..., :N]
    pdust = probs_full[..., N] if has_dustbin else torch.zeros((B, T, N), device=q.device, dtype=torch.float64)

    aux_out = torch.matmul(a_ij, aux_k.unsqueeze(1))  # [B, T, N, 16]
    pw = aux_out[..., 0:2]
    uraw = aux_out[..., 2:4]
    fw = torch.matmul(a_ij, kd.unsqueeze(1)) if compute_f_warp else qd.new_empty((0,))

    if use_cycle:
        a_rev = torch.exp(sim - lse_col_ln.unsqueeze(2))
        pcyc = (a_ij * a_rev).sum(dim=-1)
    else:
        pcyc = torch.zeros((B, T, N), device=q.device, dtype=torch.float64)

    ufg_raw = torch.zeros((B, T, N, 2), device=q.device, dtype=torch.float64)
    sfg = torch.zeros((B, T, N), device=q.device, dtype=torch.float64)
    sbg = torch.zeros((B, T, N), device=q.device, dtype=torch.float64)
    fg_idx = torch.full((B, T, N), -1, device=q.device, dtype=torch.int32)
    bg_idx = torch.full((B, T, N), -1, device=q.device, dtype=torch.int32)
    lse_fg2 = torch.full((B, T, N), -1e20, device=q.device, dtype=torch.float64)

    for b in range(B):
        fg_b = (fg_u8[b] != 0).unsqueeze(0).unsqueeze(0).expand(T, N, N)
        hfg = bool(int(has_fg_u8[b].item()) != 0)
        hbg = bool(int(has_bg_u8[b].item()) != 0)
        sf_b, fi_b = _argmax_masked_tie_break_left(s_all[b], fg_b)
        sb_b, bi_b = _argmax_masked_tie_break_left(s_all[b], ~fg_b)
        if hfg:
            sfg[b], fg_idx[b] = sf_b, fi_b
            sim_fg = torch.where(fg_b, sim[b], torch.full_like(sim[b], -1e20))
            if bool((fg_u8[b] != 0).any()):
                lfg_ln = torch.logsumexp(sim_fg, dim=-1)
                pfg = torch.where(fg_b, torch.exp(sim_fg - lfg_ln.unsqueeze(-1)), torch.zeros_like(sim_fg))
                ufg_raw[b] = torch.matmul(pfg, cd)
                lse_fg2[b] = lfg_ln / _LN2_F
        if hbg:
            sbg[b], bg_idx[b] = sb_b, bi_b

    return {
        "pw": pw, "fw": fw, "uraw": uraw, "ufg_raw": ufg_raw,
        "sfg": sfg, "sbg": sbg, "pdust": pdust, "pcyc": pcyc,
        "lse2": lse_ln / _LN2_F, "lse_fg2": lse_fg2, "lse_col2": lse_col2,
        "fg_idx": fg_idx, "bg_idx": bg_idx,
    }


__all__ = [
    "OWN_FILES",
    "MIN_OPTIN_SMEM",
    "DROPPED_PILOTS",
    "LAST_COMPILED",
    "G25B2_STATS",
    "files_sha256",
    "reset_g25b2_stats",
    "eligible_mfbank",
    "eligible_acv",
    "g25_mfbank_fwd_impl",
    "g25_mfbank_bwd_impl",
    "g25_acv_fwd_impl",
    "g25_acv_bwd_impl",
    "patch_g25_anchorcv_mfbank",
    "unpatch_g25_anchorcv_mfbank",
    "install_g25b2",
    "G25B2Handle",
    "emulate_mfbank_g25_f64",
    "emulate_acv_g25_f64",
]
