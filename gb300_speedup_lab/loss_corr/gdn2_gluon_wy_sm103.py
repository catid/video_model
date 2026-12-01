"""Walnut CUPTI Priority 5a: Blackwell sm_103 Gluon tcgen05 GDN2 core with FUSED qkv-prep prologues.

Upstream (`second_opt/vos/gdn2_gluon_sm103.py`, bb0530a) materializes three ``[B, T, H, N, 128]`` BF16 tensors
(``q_f``, ``k_w``, ``v_w``) in a separate ``_gdn2_qkv_prep_full_fwd_kernel`` pass and then CACHES ``q_f`` / ``k_w``
/ ``o_mem`` across fwd -> bwd (+52 % peak VRAM vs Wave-6). This module fuses the row-local prep
(``silu -> row-L2 -> RoPE -> sqrt(pi) scale``) directly into the register -> SMEM prologues of the tcgen05 GEMM
kernels so ``q_f`` / ``k_w`` / ``v_w`` NEVER touch HBM:

  * ``_wy_gu_prep_fwd_kernel``     : 1 CTA per (b, t, h). Streams raw K/V token tiles (64 tok) through registers,
                                     applies prep, stores BF16 ``k_w`` / ``v_w`` tiles into double-buffered NVMMA
                                     SMEM and accumulates ``G = K_w^T K_w`` and ``U = K_w^T V_w`` in TMEM.
  * ``_wy_readout_prep_fwd_kernel``: 1 CTA per (128-token tile, b, t, h). Fuses q-prep into the Q-operand
                                     prologue (overlapping the TMA load of ``S_t``), runs ``Q_f @ S_t`` on
                                     tcgen05, then the exact upstream ``+ d_skip * v`` + per-head RMSNorm epilogue.

The state scan and the R-prefix kernels are reused read-only from upstream. Forward numerics match upstream
Gluon (same BF16 rounding points: k_w / v_w / q_f are rounded to BF16 before the MMA exactly like the upstream
materialized tensors).

Status: FULL FORWARD + BACKWARD + CUSTOM_OP + PATCHER (zero cached q_f / k_w / v_w / o_mem).
"""
from __future__ import annotations

import atexit
import ctypes
import math
import os
import sys
import threading
import types
import weakref
from typing import Any

import torch
from torch._library import custom_ops as _torch_custom_ops
from torch._library.custom_ops import CustomOpDef

try:
    import triton
    import triton.language as tl
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout,
        allocate_tensor_memory,
        fence_async_shared,
        mbarrier,
        tcgen05_mma,
        tma,
    )
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    _HAS_GLUON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    gluon = None  # type: ignore[assignment]
    gl = None  # type: ignore[assignment]
    _HAS_GLUON = False

_COMPILED: dict[Any, Any] = {}


def is_gdn2_wy_available(device: torch.device | None = None) -> bool:
    if not _HAS_GLUON or not torch.cuda.is_available():
        return False
    dev = torch.device("cuda") if device is None else device
    return dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] == 10


def get_gdn2_wy_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def _record(key: Any, ck: Any) -> None:
    if ck is not None:
        _COMPILED[(key, id(ck))] = ck


if _HAS_GLUON:

    # -------------------------------------------------------------------------------------------------
    # Fused prep helper: silu -> row-L2 normalize (over the full 128-wide head) -> optional RoPE.
    # Operates on the two 64-wide halves (x1 = cols [0, 64), x2 = cols [64, 128)) held in registers.
    # Returns (r1, r2, rstd) with rstd = 1 / max(||silu(x)||_2, 1e-6) (exact upstream definition).
    # -------------------------------------------------------------------------------------------------
    @gluon.jit
    def _wy_prep_rows(x1, x2, cos, sin, USE_ROPE: gl.constexpr):
        s1 = x1 * (1.0 / (1.0 + gl.exp(-x1)))
        s2 = x2 * (1.0 / (1.0 + gl.exp(-x2)))
        nrm = gl.sqrt(gl.sum(s1 * s1, axis=1) + gl.sum(s2 * s2, axis=1))
        rstd = 1.0 / gl.maximum(nrm, 1e-6)
        u1 = s1 * rstd[:, None]
        u2 = s2 * rstd[:, None]
        if USE_ROPE:
            r1 = u1 * cos - u2 * sin
            r2 = u1 * sin + u2 * cos
        else:
            r1 = u1
            r2 = u2
        return r1, r2, rstd

    # =================================================================================================
    # Kernel A: fused k/v prep + G = K_w^T K_w, U = K_w^T V_w   (1 CTA per (b, t, h); 64 KiB SMEM)
    # =================================================================================================
    @gluon.jit(do_not_specialize=["R", "T", "N", "H"])
    def _wy_gu_prep_fwd_kernel(
        k_ptr, v_ptr,                 # [B, L, H, 128] bf16 (L = R + T*N), unit inner stride, head stride 128
        spi_ptr,                      # [B, T, N, H] fp32
        cos_ptr, sin_ptr,             # [T*N, 64] fp32
        G_ptr, U_ptr,                 # [B*T*H, 128, 128] bf16
        rstd_k_ptr,                   # [B*T*N, H] fp32
        sk_b, sk_l, sv_b, sv_l,
        R, T, N, H,
        USE_ROPE: gl.constexpr,
        BLOCK_TOK: gl.constexpr,      # 64
        NW: gl.constexpr,
    ):
        bth = gl.program_id(0)
        h_idx = bth % H
        bt = bth // H
        b_idx = bt // T
        t_idx = bt % T

        smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_TOK, 128], gl.bfloat16)
        K_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BLOCK_TOK, 128], smem_lay)
        V_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BLOCK_TOK, 128], smem_lay)
        mma_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        mbarrier.init(mma_bars.index(0), count=1)
        mbarrier.init(mma_bars.index(1), count=1)

        tmem_lay: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        G_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)
        U_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)

        # Coalesced 16-byte loads: 8 bf16 per thread, 8 threads span one 64-wide half row.
        half_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_ar = gl.arange(0, BLOCK_TOK, layout=gl.SliceLayout(1, half_lay)).to(gl.int64)
        c_ar = gl.arange(0, 64, layout=gl.SliceLayout(0, half_lay)).to(gl.int64)

        b64 = b_idx.to(gl.int64)
        h64 = h_idx.to(gl.int64)
        t64 = t_idx.to(gl.int64)
        bt64 = bt.to(gl.int64)
        N64 = gl.to_tensor(N).to(gl.int64)
        H64 = gl.to_tensor(H).to(gl.int64)
        R64 = gl.to_tensor(R).to(gl.int64)

        n_tiles = (N + BLOCK_TOK - 1) // BLOCK_TOK
        for i in range(0, n_tiles):
            slot = i & 1
            n0 = i * BLOCK_TOK
            n_rows = n0 + r_ar                       # token index within the frame
            rmask = n_rows < N64
            m2 = rmask[:, None]
            l_rows = R64 + t64 * N64 + n_rows        # sequence index
            tn = t64 * N64 + n_rows                  # rope row
            k_row = k_ptr + b64 * sk_b + l_rows[:, None] * sk_l + h64 * 128
            v_row = v_ptr + b64 * sv_b + l_rows[:, None] * sv_l + h64 * 128
            k1 = gl.load(k_row + c_ar[None, :], mask=m2, other=0.0).to(gl.float32)
            k2 = gl.load(k_row + 64 + c_ar[None, :], mask=m2, other=0.0).to(gl.float32)
            v1 = gl.load(v_row + c_ar[None, :], mask=m2, other=0.0).to(gl.float32)
            v2 = gl.load(v_row + 64 + c_ar[None, :], mask=m2, other=0.0).to(gl.float32)
            spi = gl.load(spi_ptr + (bt64 * N64 + n_rows) * H64 + h64, mask=rmask, other=0.0).to(gl.float32)
            if USE_ROPE:
                cs = gl.load(cos_ptr + tn[:, None] * 64 + c_ar[None, :], mask=m2, other=1.0).to(gl.float32)
                sn = gl.load(sin_ptr + tn[:, None] * 64 + c_ar[None, :], mask=m2, other=0.0).to(gl.float32)
            else:
                cs = k1
                sn = k1
            r1, r2, rstd = _wy_prep_rows(k1, k2, cs, sn, USE_ROPE)
            gl.store(rstd_k_ptr + (bt64 * N64 + n_rows) * H64 + h64, rstd, mask=rmask)
            # Masked (ragged) rows: k = 0 -> silu = 0 -> rstd = 1e6 but u = 0 * 1e6 = 0 and spi = 0 -> exact 0 rows.
            kw1 = (r1 * spi[:, None]).to(gl.bfloat16)
            kw2 = (r2 * spi[:, None]).to(gl.bfloat16)
            vw1 = (v1 * spi[:, None]).to(gl.bfloat16)
            vw2 = (v2 * spi[:, None]).to(gl.bfloat16)

            # The MMA issued two tiles ago read this SMEM slot; wait for it before overwriting.
            if i >= 2:
                mbarrier.wait(mma_bars.index(slot), ((i - 2) >> 1) & 1)
            ks = K_smem.index(slot)
            vs = V_smem.index(slot)
            ks.slice(0, 64, dim=1).store(kw1)
            ks.slice(64, 64, dim=1).store(kw2)
            vs.slice(0, 64, dim=1).store(vw1)
            vs.slice(64, 64, dim=1).store(vw2)
            fence_async_shared()
            gl.barrier()
            kt = ks.permute((1, 0))                  # [128 (D), BLOCK_TOK]
            tcgen05_mma(kt, ks, G_tmem, use_acc=(i > 0))
            tcgen05_mma(kt, vs, U_tmem, use_acc=(i > 0), mbarriers=[mma_bars.index(slot)])

        last = n_tiles - 1
        mbarrier.wait(mma_bars.index(last & 1), (last >> 1) & 1)

        # Epilogue: TMEM -> regs (32-col slices, 0 spills) -> bf16 -> direct coalesced global stores.
        sub_lay: gl.constexpr = G_tmem.slice(0, 32).get_reg_layout()
        r_s = gl.arange(0, 128, layout=gl.SliceLayout(1, sub_lay)).to(gl.int64)
        c_s = gl.arange(0, 32, layout=gl.SliceLayout(0, sub_lay)).to(gl.int64)
        base = bth.to(gl.int64) * (128 * 128) + r_s[:, None] * 128
        for c0 in gl.static_range(0, 128, 32):
            g_s = G_tmem.slice(c0, 32).load(sub_lay).to(gl.bfloat16)
            gl.store(G_ptr + base + c0 + c_s[None, :], g_s)
            u_s = U_tmem.slice(c0, 32).load(sub_lay).to(gl.bfloat16)
            gl.store(U_ptr + base + c0 + c_s[None, :], u_s)

        mbarrier.invalidate(mma_bars.index(0))
        mbarrier.invalidate(mma_bars.index(1))

    # =================================================================================================
    # Kernel B: fused q prep + (Q_f @ S_t) + d_skip*v + per-head RMSNorm  (1 CTA per (n-tile, b, t, h))
    # =================================================================================================
    @gluon.jit(do_not_specialize=["R", "T", "N", "H"])
    def _wy_readout_prep_fwd_kernel(
        q_ptr, v_ptr,                 # [B, L, H, 128] bf16
        cos_ptr, sin_ptr,             # [T*N, 64] fp32
        S_desc,                       # [B*T*H, 128, 128] bf16, block [1, 128, 128]
        onw_ptr, ds_ptr,              # [128] fp32, [H] fp32
        out_ptr,                      # [B, L, H, 128] bf16
        rstd_q_ptr, rstd_o_ptr,       # [B*T*N, H] fp32
        sq_b, sq_l, sv_b, sv_l, so_b,
        R, T, N, H,
        eps: gl.constexpr,
        USE_ROPE: gl.constexpr,
        NW: gl.constexpr,
    ):
        pid_n = gl.program_id(0)
        bth = gl.program_id(1)
        h_idx = bth % H
        bt = bth // H
        b_idx = bt // T
        t_idx = bt % T
        n_off = pid_n * 128

        q_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([128, 128], gl.bfloat16)
        Q_smem = gl.allocate_shared_memory(gl.bfloat16, [128, 128], q_lay)
        S_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 128, 128], S_desc.layout)
        bar_load = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_load, count=1)
        mbarrier.init(bar_mma, count=1)

        tmem_lay: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        om_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)

        # Kick off the S_t TMA load first so it overlaps the fused q prep.
        mbarrier.expect(bar_load, S_desc.nbytes_per_cta)
        tma.async_load(S_desc, [bth, 0, 0], bar_load, S_smem)

        b64 = b_idx.to(gl.int64)
        h64 = h_idx.to(gl.int64)
        t64 = t_idx.to(gl.int64)
        bt64 = bt.to(gl.int64)
        N64 = gl.to_tensor(N).to(gl.int64)
        H64 = gl.to_tensor(H).to(gl.int64)
        R64 = gl.to_tensor(R).to(gl.int64)
        n_off64 = n_off.to(gl.int64)

        # Fused q prep in two 64-row halves (keeps the prep working set at ~16 fp32 regs / tensor / thread).
        half_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_h = gl.arange(0, 64, layout=gl.SliceLayout(1, half_lay)).to(gl.int64)
        c_h = gl.arange(0, 64, layout=gl.SliceLayout(0, half_lay)).to(gl.int64)
        for rh in gl.static_range(2):
            n_rows = n_off64 + rh * 64 + r_h
            rmask = n_rows < N64
            m2 = rmask[:, None]
            l_rows = R64 + t64 * N64 + n_rows
            tn = t64 * N64 + n_rows
            q_row = q_ptr + b64 * sq_b + l_rows[:, None] * sq_l + h64 * 128
            q1 = gl.load(q_row + c_h[None, :], mask=m2, other=0.0).to(gl.float32)
            q2 = gl.load(q_row + 64 + c_h[None, :], mask=m2, other=0.0).to(gl.float32)
            if USE_ROPE:
                cs = gl.load(cos_ptr + tn[:, None] * 64 + c_h[None, :], mask=m2, other=1.0).to(gl.float32)
                sn = gl.load(sin_ptr + tn[:, None] * 64 + c_h[None, :], mask=m2, other=0.0).to(gl.float32)
            else:
                cs = q1
                sn = q1
            r1, r2, rstd = _wy_prep_rows(q1, q2, cs, sn, USE_ROPE)
            gl.store(rstd_q_ptr + (bt64 * N64 + n_rows) * H64 + h64, rstd, mask=rmask)
            # Ragged rows must contribute exact zeros (upstream TMA OOB zero-fill semantics).
            r1 = gl.where(m2, r1, 0.0)
            r2 = gl.where(m2, r2, 0.0)
            qh = Q_smem.slice(rh * 64, 64, dim=0)
            qh.slice(0, 64, dim=1).store(r1.to(gl.bfloat16))
            qh.slice(64, 64, dim=1).store(r2.to(gl.bfloat16))
        fence_async_shared()
        gl.barrier()

        mbarrier.wait(bar_load, 0)
        tcgen05_mma(Q_smem, S_smem.reshape((128, 128)), om_tmem, use_acc=False, mbarriers=[bar_mma])

        # Exact upstream epilogue (no o_mem cache): z = om + ds*v ; rstd_o ; y = z * rstd_o * onw.
        blk_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[2, 16], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_blk = gl.arange(0, 128, layout=gl.SliceLayout(1, blk_lay)).to(gl.int64)
        c_blk = gl.arange(0, 128, layout=gl.SliceLayout(0, blk_lay)).to(gl.int64)
        l_blk = R64 + t64 * N64 + n_off64 + r_blk
        m_blk = (n_off64 + r_blk) < N64
        v_blk = gl.load(v_ptr + b64 * sv_b + l_blk[:, None] * sv_l + h64 * 128 + c_blk[None, :], mask=m_blk[:, None], other=0.0)
        ds_val = gl.load(ds_ptr + h64).to(gl.float32)

        mbarrier.wait(bar_mma, 0)
        S2 = S_smem.reshape((128, 128))
        S2.store(v_blk)          # S_smem is free after the MMA: reuse it as the v / y staging buffer
        gl.barrier()

        sub_lay: gl.constexpr = om_tmem.slice(0, 32).get_reg_layout()
        r_sub = gl.arange(0, 128, layout=gl.SliceLayout(1, sub_lay)).to(gl.int64)
        c32 = gl.arange(0, 32, layout=gl.SliceLayout(0, sub_lay)).to(gl.int64)
        msq = gl.full((128,), 0.0, gl.float32, layout=gl.SliceLayout(1, sub_lay))
        for c0 in gl.static_range(0, 128, 32):
            om_s = om_tmem.slice(c0, 32).load(sub_lay)
            v_s = S2.slice(c0, 32, dim=1).load(sub_lay).to(gl.float32)
            z_s = om_s + ds_val * v_s
            msq = msq + gl.sum(z_s * z_s, axis=1)
            om_tmem.slice(c0, 32).store(z_s)
        gl.barrier()
        rstd_o = gl.rsqrt(msq * (1.0 / 128.0) + eps)
        m_sub = (n_off64 + r_sub) < N64
        gl.store(rstd_o_ptr + (bt64 * N64 + n_off64 + r_sub) * H64 + h64, rstd_o, mask=m_sub)
        for c0 in gl.static_range(0, 128, 32):
            z_s = om_tmem.slice(c0, 32).load(sub_lay)
            onw_s = gl.load(onw_ptr + c0 + c32).to(gl.float32)
            S2.slice(c0, 32, dim=1).store((z_s * rstd_o[:, None] * onw_s[None, :]).to(gl.bfloat16))
        gl.barrier()
        y_blk = S2.load(blk_lay)
        gl.store(out_ptr + b64 * so_b + l_blk[:, None] * (H64 * 128) + h64 * 128 + c_blk[None, :], y_blk, mask=m_blk[:, None])

        mbarrier.invalidate(bar_load)
        mbarrier.invalidate(bar_mma)

    # =================================================================================================
    # v2 (TMA-staged, in-place prep): raw tiles arrive by TMA directly in the NVMMA operand buffers, are
    # read to registers, prepped, and written back in place. TMA(i+1) overlaps prep(i) and MMA(i-1).
    # =================================================================================================
    @gluon.jit(do_not_specialize=["R", "T", "N", "H"])
    def _wy_gu_prep_tma_fwd_kernel(
        k_desc, v_desc,               # 3D [B, L, H*128] bf16, block [1, BLOCK_TOK, 128]
        spi_ptr, cos_ptr, sin_ptr,
        G_ptr, U_ptr, rstd_k_ptr,
        R, T, N, H,
        USE_ROPE: gl.constexpr,
        BLOCK_TOK: gl.constexpr,
        NW: gl.constexpr,
    ):
        bth = gl.program_id(0)
        h_idx = bth % H
        bt = bth // H
        b_idx = bt // T
        t_idx = bt % T

        K_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 1, BLOCK_TOK, 128], k_desc.layout)
        V_smem = gl.allocate_shared_memory(gl.bfloat16, [2, 1, BLOCK_TOK, 128], v_desc.layout)
        load_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        mma_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        for s in gl.static_range(2):
            mbarrier.init(load_bars.index(s), count=1)
            mbarrier.init(mma_bars.index(s), count=1)

        tmem_lay: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        G_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)
        U_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)

        half_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_ar = gl.arange(0, BLOCK_TOK, layout=gl.SliceLayout(1, half_lay)).to(gl.int64)
        c_ar = gl.arange(0, 64, layout=gl.SliceLayout(0, half_lay)).to(gl.int64)
        h64 = h_idx.to(gl.int64)
        t64 = t_idx.to(gl.int64)
        bt64 = bt.to(gl.int64)
        N64 = gl.to_tensor(N).to(gl.int64)
        H64 = gl.to_tensor(H).to(gl.int64)
        row_base = R + t_idx * N
        col0 = h_idx * 128
        nbytes: gl.constexpr = k_desc.nbytes_per_cta + v_desc.nbytes_per_cta

        n_tiles = (N + BLOCK_TOK - 1) // BLOCK_TOK
        mbarrier.expect(load_bars.index(0), nbytes)
        tma.async_load(k_desc, [b_idx, row_base, col0], load_bars.index(0), K_smem.index(0))
        tma.async_load(v_desc, [b_idx, row_base, col0], load_bars.index(0), V_smem.index(0))

        for i in range(0, n_tiles):
            slot = i & 1
            if i + 1 < n_tiles:
                nslot = (i + 1) & 1
                if i >= 1:
                    # tile i-1 (same slot as i+1) must have been consumed by its MMA before the TMA overwrite
                    mbarrier.wait(mma_bars.index(nslot), ((i - 1) >> 1) & 1)
                mbarrier.expect(load_bars.index(nslot), nbytes)
                tma.async_load(k_desc, [b_idx, row_base + (i + 1) * BLOCK_TOK, col0], load_bars.index(nslot), K_smem.index(nslot))
                tma.async_load(v_desc, [b_idx, row_base + (i + 1) * BLOCK_TOK, col0], load_bars.index(nslot), V_smem.index(nslot))

            n_rows = i * BLOCK_TOK + r_ar
            rmask = n_rows < N64
            m2 = rmask[:, None]
            tn = t64 * N64 + n_rows
            spi = gl.load(spi_ptr + (bt64 * N64 + n_rows) * H64 + h64, mask=rmask, other=0.0).to(gl.float32)
            if USE_ROPE:
                cs = gl.load(cos_ptr + tn[:, None] * 64 + c_ar[None, :], mask=m2, other=1.0).to(gl.float32)
                sn = gl.load(sin_ptr + tn[:, None] * 64 + c_ar[None, :], mask=m2, other=0.0).to(gl.float32)

            mbarrier.wait(load_bars.index(slot), (i >> 1) & 1)
            ks = K_smem.index(slot).reshape((BLOCK_TOK, 128))
            vs = V_smem.index(slot).reshape((BLOCK_TOK, 128))
            k1 = ks.slice(0, 64, dim=1).load(half_lay).to(gl.float32)
            k2 = ks.slice(64, 64, dim=1).load(half_lay).to(gl.float32)
            v1 = vs.slice(0, 64, dim=1).load(half_lay).to(gl.float32)
            v2 = vs.slice(64, 64, dim=1).load(half_lay).to(gl.float32)
            gl.barrier()  # every thread finished reading the raw tile before anyone overwrites it in place
            # Rows beyond N belong to the next frame (or are TMA OOB zeros): zero them explicitly.
            k1 = gl.where(m2, k1, 0.0)
            k2 = gl.where(m2, k2, 0.0)
            v1 = gl.where(m2, v1, 0.0)
            v2 = gl.where(m2, v2, 0.0)
            if not USE_ROPE:
                cs = k1
                sn = k1
            r1, r2, rstd = _wy_prep_rows(k1, k2, cs, sn, USE_ROPE)
            gl.store(rstd_k_ptr + (bt64 * N64 + n_rows) * H64 + h64, rstd, mask=rmask)
            ks.slice(0, 64, dim=1).store((r1 * spi[:, None]).to(gl.bfloat16))
            ks.slice(64, 64, dim=1).store((r2 * spi[:, None]).to(gl.bfloat16))
            vs.slice(0, 64, dim=1).store((v1 * spi[:, None]).to(gl.bfloat16))
            vs.slice(64, 64, dim=1).store((v2 * spi[:, None]).to(gl.bfloat16))
            fence_async_shared()
            gl.barrier()
            kt = ks.permute((1, 0))
            tcgen05_mma(kt, ks, G_tmem, use_acc=(i > 0))
            tcgen05_mma(kt, vs, U_tmem, use_acc=(i > 0), mbarriers=[mma_bars.index(slot)])

        last = n_tiles - 1
        mbarrier.wait(mma_bars.index(last & 1), (last >> 1) & 1)
        sub_lay: gl.constexpr = G_tmem.slice(0, 32).get_reg_layout()
        r_s = gl.arange(0, 128, layout=gl.SliceLayout(1, sub_lay)).to(gl.int64)
        c_s = gl.arange(0, 32, layout=gl.SliceLayout(0, sub_lay)).to(gl.int64)
        base = bth.to(gl.int64) * (128 * 128) + r_s[:, None] * 128
        for c0 in gl.static_range(0, 128, 32):
            gl.store(G_ptr + base + c0 + c_s[None, :], G_tmem.slice(c0, 32).load(sub_lay).to(gl.bfloat16))
            gl.store(U_ptr + base + c0 + c_s[None, :], U_tmem.slice(c0, 32).load(sub_lay).to(gl.bfloat16))
        for s in gl.static_range(2):
            mbarrier.invalidate(load_bars.index(s))
            mbarrier.invalidate(mma_bars.index(s))

    @gluon.jit(do_not_specialize=["R", "T", "N", "H"])
    def _wy_readout_prep_tma_fwd_kernel(
        q_desc,                       # 3D [B, L, H*128] bf16, block [1, 128, 128]
        v_ptr, cos_ptr, sin_ptr,
        S_desc,                       # [B*T*H, 128, 128] bf16, block [1, 128, 128]
        onw_ptr, ds_ptr, out_ptr, rstd_q_ptr, rstd_o_ptr,
        sv_b, sv_l, so_b,
        R, T, N, H,
        eps: gl.constexpr,
        USE_ROPE: gl.constexpr,
        NW: gl.constexpr,
    ):
        pid_n = gl.program_id(0)
        bth = gl.program_id(1)
        h_idx = bth % H
        bt = bth // H
        b_idx = bt // T
        t_idx = bt % T
        n_off = pid_n * 128

        Q_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 128, 128], q_desc.layout)
        S_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 128, 128], S_desc.layout)
        bar_q = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_s = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_q, count=1)
        mbarrier.init(bar_s, count=1)
        mbarrier.init(bar_mma, count=1)
        tmem_lay: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        om_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)

        mbarrier.expect(bar_q, q_desc.nbytes_per_cta)
        tma.async_load(q_desc, [b_idx, R + t_idx * N + n_off, h_idx * 128], bar_q, Q_smem.index(0))
        mbarrier.expect(bar_s, S_desc.nbytes_per_cta)
        tma.async_load(S_desc, [bth, 0, 0], bar_s, S_smem)

        b64 = b_idx.to(gl.int64)
        h64 = h_idx.to(gl.int64)
        t64 = t_idx.to(gl.int64)
        bt64 = bt.to(gl.int64)
        N64 = gl.to_tensor(N).to(gl.int64)
        H64 = gl.to_tensor(H).to(gl.int64)
        R64 = gl.to_tensor(R).to(gl.int64)
        n_off64 = n_off.to(gl.int64)

        half_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_h = gl.arange(0, 64, layout=gl.SliceLayout(1, half_lay)).to(gl.int64)
        c_h = gl.arange(0, 64, layout=gl.SliceLayout(0, half_lay)).to(gl.int64)
        Q2 = Q_smem.index(0).reshape((128, 128))
        mbarrier.wait(bar_q, 0)
        for rh in gl.static_range(2):
            n_rows = n_off64 + rh * 64 + r_h
            rmask = n_rows < N64
            m2 = rmask[:, None]
            tn = t64 * N64 + n_rows
            qh = Q2.slice(rh * 64, 64, dim=0)
            q1 = qh.slice(0, 64, dim=1).load(half_lay).to(gl.float32)
            q2 = qh.slice(64, 64, dim=1).load(half_lay).to(gl.float32)
            if USE_ROPE:
                cs = gl.load(cos_ptr + tn[:, None] * 64 + c_h[None, :], mask=m2, other=1.0).to(gl.float32)
                sn = gl.load(sin_ptr + tn[:, None] * 64 + c_h[None, :], mask=m2, other=0.0).to(gl.float32)
            else:
                cs = q1
                sn = q1
            gl.barrier()
            q1 = gl.where(m2, q1, 0.0)
            q2 = gl.where(m2, q2, 0.0)
            r1, r2, rstd = _wy_prep_rows(q1, q2, cs, sn, USE_ROPE)
            gl.store(rstd_q_ptr + (bt64 * N64 + n_rows) * H64 + h64, rstd, mask=rmask)
            r1 = gl.where(m2, r1, 0.0)
            r2 = gl.where(m2, r2, 0.0)
            qh.slice(0, 64, dim=1).store(r1.to(gl.bfloat16))
            qh.slice(64, 64, dim=1).store(r2.to(gl.bfloat16))
        fence_async_shared()
        gl.barrier()

        mbarrier.wait(bar_s, 0)
        tcgen05_mma(Q2, S_smem.reshape((128, 128)), om_tmem, use_acc=False, mbarriers=[bar_mma])

        blk_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[2, 16], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_blk = gl.arange(0, 128, layout=gl.SliceLayout(1, blk_lay)).to(gl.int64)
        c_blk = gl.arange(0, 128, layout=gl.SliceLayout(0, blk_lay)).to(gl.int64)
        l_blk = R64 + t64 * N64 + n_off64 + r_blk
        m_blk = (n_off64 + r_blk) < N64
        v_blk = gl.load(v_ptr + b64 * sv_b + l_blk[:, None] * sv_l + h64 * 128 + c_blk[None, :], mask=m_blk[:, None], other=0.0)
        ds_val = gl.load(ds_ptr + h64).to(gl.float32)

        mbarrier.wait(bar_mma, 0)
        S2 = S_smem.reshape((128, 128))
        S2.store(v_blk)
        gl.barrier()
        sub_lay: gl.constexpr = om_tmem.slice(0, 32).get_reg_layout()
        r_sub = gl.arange(0, 128, layout=gl.SliceLayout(1, sub_lay)).to(gl.int64)
        c32 = gl.arange(0, 32, layout=gl.SliceLayout(0, sub_lay)).to(gl.int64)
        msq = gl.full((128,), 0.0, gl.float32, layout=gl.SliceLayout(1, sub_lay))
        for c0 in gl.static_range(0, 128, 32):
            om_s = om_tmem.slice(c0, 32).load(sub_lay)
            v_s = S2.slice(c0, 32, dim=1).load(sub_lay).to(gl.float32)
            z_s = om_s + ds_val * v_s
            msq = msq + gl.sum(z_s * z_s, axis=1)
            om_tmem.slice(c0, 32).store(z_s)
        gl.barrier()
        rstd_o = gl.rsqrt(msq * (1.0 / 128.0) + eps)
        m_sub = (n_off64 + r_sub) < N64
        gl.store(rstd_o_ptr + (bt64 * N64 + n_off64 + r_sub) * H64 + h64, rstd_o, mask=m_sub)
        for c0 in gl.static_range(0, 128, 32):
            z_s = om_tmem.slice(c0, 32).load(sub_lay)
            onw_s = gl.load(onw_ptr + c0 + c32).to(gl.float32)
            S2.slice(c0, 32, dim=1).store((z_s * rstd_o[:, None] * onw_s[None, :]).to(gl.bfloat16))
        gl.barrier()
        y_blk = S2.load(blk_lay)
        gl.store(out_ptr + b64 * so_b + l_blk[:, None] * (H64 * 128) + h64 * 128 + c_blk[None, :], y_blk, mask=m_blk[:, None])
        mbarrier.invalidate(bar_q)
        mbarrier.invalidate(bar_s)
        mbarrier.invalidate(bar_mma)

    # =================================================================================================
    # Backward kernel K (fast, NW=8 = 256 threads):
    #   * 96 KiB SMEM (X, dG, dU) + 256 TMEM cols (dvw, dkw), 0.0 MiB HBM scratch.
    #   * Stages dV_w / dK_w as BF16 into X_smem and runs v-prep / k-prep backwards in `prep_lay`
    #     (128B-aligned 100% coalesced global loads/stores, RoPE-orthogonal <dK_w, R u_k> == <R^T dK_w, u_k>
    #     single-pass silu/L2/RoPE backward, zero TMEM scratch).
    #   * Grid = (N_GROUPS, B*T*H) with power-of-two N_GROUPS in {1, 2, 4}.
    # =================================================================================================
    @gluon.jit(do_not_specialize=["R", "T", "N", "H"])
    def _wy_k_side_bwd_fast_kernel(
        k_desc,                       # 3D [B, L, H*128] bf16 (raw k), block [1, 128, 128]
        dG_desc, dU_desc,             # [B*T*H, 128, 128] bf16, block [1, 128, 128]
        k_ptr, v_ptr,                 # [B, L, H, 128] bf16 raw
        spi_ptr, cos_ptr, sin_ptr,    # [B, T, N, H] fp32 ; [T*N, 64] fp32
        rstd_k_ptr,                   # [B*T*N, H] fp32
        dk_ptr, dv_ptr,               # [B, L, H, 128]: dk rows >= R ; dv rows >= R (+= spi * dV_w)
        dspi_ptr,                     # [B, T, N, H] fp32 (out)
        sk_b, sk_l, sv_b, sv_l, sdk_b, sdk_l, sdv_b, sdv_l,
        R, T, N, H,
        N_GROUPS: gl.constexpr,
        USE_ROPE: gl.constexpr,
        NW: gl.constexpr,
    ):
        pid_g = gl.program_id(0)
        bth = gl.program_id(1)
        h_idx = bth % H
        bt = bth // H
        b_idx = bt // T
        t_idx = bt % T

        n_tiles = (N + 127) // 128
        t_start = (pid_g * n_tiles) // N_GROUPS
        t_end = ((pid_g + 1) * n_tiles) // N_GROUPS
        n_my = t_end - t_start

        X_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 128, 128], k_desc.layout)
        dG_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 128, 128], dG_desc.layout)
        dU_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 128, 128], dU_desc.layout)
        bar_mat = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_x = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_m1 = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_m2 = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_mat, count=1)
        mbarrier.init(bar_x, count=1)
        mbarrier.init(bar_m1, count=1)
        mbarrier.init(bar_m2, count=1)

        tmem_lay: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        dvw_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)
        dkw_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)

        row_base = R + t_idx * N
        col0 = h_idx * 128
        mbarrier.expect(bar_mat, dG_desc.nbytes_per_cta + dU_desc.nbytes_per_cta)
        tma.async_load(dG_desc, [bth, 0, 0], bar_mat, dG_smem)
        tma.async_load(dU_desc, [bth, 0, 0], bar_mat, dU_smem)
        mbarrier.expect(bar_x, k_desc.nbytes_per_cta)
        tma.async_load(k_desc, [b_idx, row_base + t_start * 128, col0], bar_x, X_smem.index(0))

        b64 = b_idx.to(gl.int64)
        h64 = h_idx.to(gl.int64)
        N64 = gl.to_tensor(N).to(gl.int64)
        H64 = gl.to_tensor(H).to(gl.int64)
        tn0 = t_idx.to(gl.int64) * N64
        l0 = gl.to_tensor(R).to(gl.int64) + tn0
        s0 = bt.to(gl.int64) * N64 * H64 + h64
        kb = b64 * sk_b + h64 * 128
        vb = b64 * sv_b + h64 * 128
        dkb = b64 * sdk_b + h64 * 128
        dvb = b64 * sdv_b + h64 * 128

        prep_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_p = gl.arange(0, 32, layout=gl.SliceLayout(1, prep_lay)).to(gl.int64)
        c_p = gl.arange(0, 64, layout=gl.SliceLayout(0, prep_lay)).to(gl.int64)
        sub_lay: gl.constexpr = dvw_tmem.slice(0, 32).get_reg_layout()

        X2 = X_smem.index(0).reshape((128, 128))
        dG2 = dG_smem.reshape((128, 128))
        dU2 = dU_smem.reshape((128, 128))
        mbarrier.wait(bar_mat, 0)
        for step in range(0, n_my):
            ph = step & 1
            i = t_start + step
            n_off64 = i.to(gl.int64) * 128

            # ---- 1. fused k prep (k_w = rope(l2(silu(k))) * spi) in place in X_smem ----
            mbarrier.wait(bar_x, ph)
            for rq in gl.static_range(4):
                n_rows = n_off64 + rq * 32 + r_p
                rmask = n_rows < N64
                m2 = rmask[:, None]
                tn = tn0 + n_rows
                spi_p = gl.load(spi_ptr + s0 + n_rows * H64, mask=rmask, other=0.0).to(gl.float32)
                kh = X2.slice(rq * 32, 32, dim=0)
                k1 = kh.slice(0, 64, dim=1).load(prep_lay).to(gl.float32)
                k2 = kh.slice(64, 64, dim=1).load(prep_lay).to(gl.float32)
                if USE_ROPE:
                    cs = gl.load(cos_ptr + tn[:, None] * 64 + c_p[None, :], mask=m2, other=1.0).to(gl.float32)
                    sn = gl.load(sin_ptr + tn[:, None] * 64 + c_p[None, :], mask=m2, other=0.0).to(gl.float32)
                else:
                    cs = k1
                    sn = k1
                gl.barrier()
                k1 = gl.where(m2, k1, 0.0)
                k2 = gl.where(m2, k2, 0.0)
                r1, r2, rstd_unused = _wy_prep_rows(k1, k2, cs, sn, USE_ROPE)
                kh.slice(0, 64, dim=1).store((r1 * spi_p[:, None]).to(gl.bfloat16))
                kh.slice(64, 64, dim=1).store((r2 * spi_p[:, None]).to(gl.bfloat16))
            fence_async_shared()
            gl.barrier()
            tcgen05_mma(X2, dU2, dvw_tmem, use_acc=False)
            tcgen05_mma(X2, dG2, dkw_tmem, use_acc=False, mbarriers=[bar_m1])
            mbarrier.wait(bar_m1, ph)
            gl.barrier()
            for c0 in gl.static_range(0, 128, 32):
                X2.slice(c0, 32, dim=1).store(dvw_tmem.slice(c0, 32).load(sub_lay).to(gl.bfloat16))
            gl.barrier()

            # ---- 2. coalesced v-prep backward (dv += spi*dV_w, dspi_v) + v_w = v*spi in place in X_smem ----
            for rq in gl.static_range(4):
                n_rows = n_off64 + rq * 32 + r_p
                rmask = n_rows < N64
                m2 = rmask[:, None]
                l_r = l0 + n_rows
                spi_p = gl.load(spi_ptr + s0 + n_rows * H64, mask=rmask, other=0.0).to(gl.float32)
                xh = X2.slice(rq * 32, 32, dim=0)
                dvw1 = xh.slice(0, 64, dim=1).load(prep_lay).to(gl.float32)
                dvw2 = xh.slice(64, 64, dim=1).load(prep_lay).to(gl.float32)
                vrow = v_ptr + vb + l_r[:, None] * sv_l
                v1 = gl.load(vrow + c_p[None, :], mask=m2, other=0.0).to(gl.float32)
                v2 = gl.load(vrow + 64 + c_p[None, :], mask=m2, other=0.0).to(gl.float32)
                dvrow = dv_ptr + dvb + l_r[:, None] * sdv_l
                dvo1 = gl.load(dvrow + c_p[None, :], mask=m2, other=0.0).to(gl.float32)
                dvo2 = gl.load(dvrow + 64 + c_p[None, :], mask=m2, other=0.0).to(gl.float32)
                gl.store(dvrow + c_p[None, :], (dvw1 * spi_p[:, None] + dvo1).to(dv_ptr.dtype.element_ty), mask=m2)
                gl.store(dvrow + 64 + c_p[None, :], (dvw2 * spi_p[:, None] + dvo2).to(dv_ptr.dtype.element_ty), mask=m2)
                dspi_v = gl.sum(dvw1 * v1, axis=1) + gl.sum(dvw2 * v2, axis=1)
                gl.store(dspi_ptr + s0 + n_rows * H64, dspi_v, mask=rmask)
                gl.barrier()
                xh.slice(0, 64, dim=1).store((v1 * spi_p[:, None]).to(gl.bfloat16))
                xh.slice(64, 64, dim=1).store((v2 * spi_p[:, None]).to(gl.bfloat16))
            fence_async_shared()
            gl.barrier()

            # ---- 3. dK_w += v_w @ dU^T -> BF16 X_smem ----
            tcgen05_mma(X2, dU2.permute((1, 0)), dkw_tmem, use_acc=True, mbarriers=[bar_m2])
            mbarrier.wait(bar_m2, ph)
            gl.barrier()
            for c0 in gl.static_range(0, 128, 32):
                X2.slice(c0, 32, dim=1).store(dkw_tmem.slice(c0, 32).load(sub_lay).to(gl.bfloat16))
            gl.barrier()

            # ---- 4. single-pass coalesced k-prep backward -> dk, dspi (RoPE orthogonality) ----
            for rq in gl.static_range(4):
                n_rows = n_off64 + rq * 32 + r_p
                rmask = n_rows < N64
                m2 = rmask[:, None]
                l_r = l0 + n_rows
                tn = tn0 + n_rows
                btn_r = s0 + n_rows * H64
                xh = X2.slice(rq * 32, 32, dim=0)
                dkw1 = xh.slice(0, 64, dim=1).load(prep_lay).to(gl.float32)
                dkw2 = xh.slice(64, 64, dim=1).load(prep_lay).to(gl.float32)
                if USE_ROPE:
                    cs = gl.load(cos_ptr + tn[:, None] * 64 + c_p[None, :], mask=m2, other=1.0).to(gl.float32)
                    sn = gl.load(sin_ptr + tn[:, None] * 64 + c_p[None, :], mask=m2, other=0.0).to(gl.float32)
                    rot1 = dkw1 * cs + dkw2 * sn
                    rot2 = dkw2 * cs - dkw1 * sn
                else:
                    rot1 = dkw1
                    rot2 = dkw2
                krow = k_ptr + kb + l_r[:, None] * sk_l
                x1 = gl.load(krow + c_p[None, :], mask=m2, other=0.0).to(gl.float32)
                x2 = gl.load(krow + 64 + c_p[None, :], mask=m2, other=0.0).to(gl.float32)
                rstd_k = gl.load(rstd_k_ptr + btn_r, mask=rmask, other=0.0).to(gl.float32)
                sg1 = 1.0 / (1.0 + gl.exp(-x1))
                sg2 = 1.0 / (1.0 + gl.exp(-x2))
                uk1 = x1 * sg1 * rstd_k[:, None]
                uk2 = x2 * sg2 * rstd_k[:, None]
                dspi_v = gl.load(dspi_ptr + btn_r, mask=rmask, other=0.0).to(gl.float32)
                dspi_k = gl.sum(rot1 * uk1, axis=1) + gl.sum(rot2 * uk2, axis=1)
                gl.store(dspi_ptr + btn_r, dspi_v + dspi_k, mask=rmask)
                spi_p = gl.load(spi_ptr + btn_r, mask=rmask, other=0.0).to(gl.float32)
                duk1 = rot1 * spi_p[:, None]
                duk2 = rot2 * spi_p[:, None]
                dot = gl.where(rstd_k < 1000000.0, gl.sum(duk1 * uk1, axis=1) + gl.sum(duk2 * uk2, axis=1), 0.0)
                dk1 = ((duk1 - uk1 * dot[:, None]) * rstd_k[:, None]) * (sg1 * (1.0 + x1 * (1.0 - sg1)))
                dk2 = ((duk2 - uk2 * dot[:, None]) * rstd_k[:, None]) * (sg2 * (1.0 + x2 * (1.0 - sg2)))
                dkrow = dk_ptr + dkb + l_r[:, None] * sdk_l
                gl.store(dkrow + c_p[None, :], dk1.to(dk_ptr.dtype.element_ty), mask=m2)
                gl.store(dkrow + 64 + c_p[None, :], dk2.to(dk_ptr.dtype.element_ty), mask=m2)
                gl.barrier()
            if step + 1 < n_my:
                mbarrier.expect(bar_x, k_desc.nbytes_per_cta)
                tma.async_load(k_desc, [b_idx, row_base + (i + 1) * 128, col0], bar_x, X_smem.index(0))

        mbarrier.invalidate(bar_mat)
        mbarrier.invalidate(bar_x)
        mbarrier.invalidate(bar_m1)
        mbarrier.invalidate(bar_m2)

    # =================================================================================================
    # L2-chunked backward Stage-Q1 (`_wy_q_recomp_dom_kernel`):
    #   Grid = (cdiv(N, 128), B_c * T * H), NW = 8 (256 threads), 64 KiB SMEM (Q + S), 128 TMEM cols -> 2 CTAs/SM!
    #   Fuses: TMA load raw q -> in-place q_f prep -> async TMA store q_f_chunk + tcgen05_mma(q_f, S_t) ->
    #          100% coalesced V/dY loads -> out-norm/skip backward -> async TMA store dom_chunk + coalesced dv_skip.
    #   Pairs with upstream's double-buffered `gdn2_gluon_ds_dqf_bwd` + 50%-occupancy `_gdn2_q_prep_bwd_kernel`
    #   over L2-sized batch chunks so q_f / o_mem / dom / dq_f stay in L2 and are NEVER saved across fwd -> bwd.
    # =================================================================================================
    @gluon.jit(do_not_specialize=["R", "T", "N", "H"])
    def _wy_q_recomp_dom_kernel(
        q_desc,                       # 3D [B_c, L, H*128] bf16, block [1, 128, 128]
        S_desc,                       # 3D [B_c*T*H, 128, 128] bf16, block [1, 128, 128]
        qf_desc,                      # 3D [B_c*T*H, N, 128] bf16, block [1, 128, 128] (out via TMA)
        dom_desc,                     # 3D [B_c*T*H, N, 128] bf16, block [1, 128, 128] (out via TMA)
        v_ptr, dy_ptr,                # [B_c, L, H, 128] bf16
        cos_ptr, sin_ptr, onw_ptr, ds_ptr,
        rstd_o_ptr,                   # [B_c*T*N, H] fp32
        dv_ptr,                       # [B_c, L, H, 128] (out: skip part rows >= R)
        dw_part_ptr, dds_part_ptr,    # [B_c*T*H*n_tiles, 128] fp32, [B_c*T*H*n_tiles] fp32 (out)
        sv_b, sv_l, sdy_b, sdy_l, sdv_b, sdv_l,
        R, T, N, H,
        USE_ROPE: gl.constexpr,
        NW: gl.constexpr,
    ):
        pid_n = gl.program_id(0)
        bth = gl.program_id(1)
        n_tiles = gl.num_programs(0)
        h_idx = bth % H
        bt = bth // H
        b_idx = bt // T
        t_idx = bt % T
        n_off = pid_n * 128

        Q_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 1, 128, 128], q_desc.layout)
        S_smem = gl.allocate_shared_memory(gl.bfloat16, [1, 128, 128], S_desc.layout)
        bar_q = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_s = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_q, count=1)
        mbarrier.init(bar_s, count=1)
        mbarrier.init(bar_mma, count=1)
        tmem_lay: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        om_tmem = allocate_tensor_memory(gl.float32, [128, 128], tmem_lay)

        mbarrier.expect(bar_q, q_desc.nbytes_per_cta)
        tma.async_load(q_desc, [b_idx, R + t_idx * N + n_off, h_idx * 128], bar_q, Q_smem.index(0))
        mbarrier.expect(bar_s, S_desc.nbytes_per_cta)
        tma.async_load(S_desc, [bth, 0, 0], bar_s, S_smem)

        b64 = b_idx.to(gl.int64)
        h64 = h_idx.to(gl.int64)
        t64 = t_idx.to(gl.int64)
        bt64 = bt.to(gl.int64)
        N64 = gl.to_tensor(N).to(gl.int64)
        H64 = gl.to_tensor(H).to(gl.int64)
        R64 = gl.to_tensor(R).to(gl.int64)
        n_off64 = n_off.to(gl.int64)

        half_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[4, 8], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_h = gl.arange(0, 64, layout=gl.SliceLayout(1, half_lay)).to(gl.int64)
        c_h = gl.arange(0, 64, layout=gl.SliceLayout(0, half_lay)).to(gl.int64)
        Q2 = Q_smem.index(0).reshape((128, 128))
        mbarrier.wait(bar_q, 0)
        for rh in gl.static_range(2):
            n_rows = n_off64 + rh * 64 + r_h
            rmask = n_rows < N64
            m2 = rmask[:, None]
            tn = t64 * N64 + n_rows
            qh = Q2.slice(rh * 64, 64, dim=0)
            q1 = qh.slice(0, 64, dim=1).load(half_lay).to(gl.float32)
            q2 = qh.slice(64, 64, dim=1).load(half_lay).to(gl.float32)
            if USE_ROPE:
                cs = gl.load(cos_ptr + tn[:, None] * 64 + c_h[None, :], mask=m2, other=1.0).to(gl.float32)
                sn = gl.load(sin_ptr + tn[:, None] * 64 + c_h[None, :], mask=m2, other=0.0).to(gl.float32)
            else:
                cs = q1
                sn = q1
            gl.barrier()
            q1 = gl.where(m2, q1, 0.0)
            q2 = gl.where(m2, q2, 0.0)
            r1, r2, rstd_unused = _wy_prep_rows(q1, q2, cs, sn, USE_ROPE)
            r1 = gl.where(m2, r1, 0.0)
            r2 = gl.where(m2, r2, 0.0)
            qh.slice(0, 64, dim=1).store(r1.to(gl.bfloat16))
            qh.slice(64, 64, dim=1).store(r2.to(gl.bfloat16))
        fence_async_shared()
        gl.barrier()

        tma.async_store(qf_desc, [bth, n_off, 0], Q_smem.index(0))
        mbarrier.wait(bar_s, 0)
        tcgen05_mma(Q2, S_smem.reshape((128, 128)), om_tmem, use_acc=False, mbarriers=[bar_mma])

        blk_lay: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[2, 16], warps_per_cta=[NW, 1], order=[1, 0]
        )
        r_blk = gl.arange(0, 128, layout=gl.SliceLayout(1, blk_lay)).to(gl.int64)
        c_blk = gl.arange(0, 128, layout=gl.SliceLayout(0, blk_lay)).to(gl.int64)
        l_blk = R64 + t64 * N64 + n_off64 + r_blk
        m_blk = (n_off64 + r_blk) < N64
        v_blk = gl.load(v_ptr + b64 * sv_b + l_blk[:, None] * sv_l + h64 * 128 + c_blk[None, :], mask=m_blk[:, None], other=0.0)
        ds_val = gl.load(ds_ptr + h64).to(gl.float32)

        mbarrier.wait(bar_mma, 0)
        tma.store_wait(0)
        gl.barrier()  # all warps observe MMA + TMA store completion before overwriting Q_smem / S_smem
        IS_FAST_BF16: gl.constexpr = (dy_ptr.dtype.element_ty == gl.bfloat16) and (
            dv_ptr.dtype.element_ty == gl.bfloat16
        )
        S2 = S_smem.reshape((128, 128))
        S2.store(v_blk)
        gl.barrier()
        if IS_FAST_BF16:
            dy_blk = gl.load(
                dy_ptr + b64 * sdy_b + l_blk[:, None] * sdy_l + h64 * 128 + c_blk[None, :],
                mask=m_blk[:, None],
                other=0.0,
            )
            Q2.store(dy_blk.to(gl.bfloat16))
            gl.barrier()

        sub_lay: gl.constexpr = om_tmem.slice(0, 16).get_reg_layout()
        r_sub = gl.arange(0, 128, layout=gl.SliceLayout(1, sub_lay)).to(gl.int64)
        c32 = gl.arange(0, 16, layout=gl.SliceLayout(0, sub_lay)).to(gl.int64)
        l_sub = R64 + t64 * N64 + n_off64 + r_sub
        m_sub = (n_off64 + r_sub) < N64
        rstd_o = gl.load(rstd_o_ptr + (bt64 * N64 + n_off64 + r_sub) * H64 + h64, mask=m_sub, other=0.0).to(gl.float32)
        cta_id = bth.to(gl.int64) * n_tiles.to(gl.int64) + pid_n.to(gl.int64)

        rowdot = gl.full((128,), 0.0, gl.float32, layout=gl.SliceLayout(1, sub_lay))
        for c0 in gl.static_range(0, 128, 16):
            om_s = om_tmem.slice(c0, 16).load(sub_lay)
            v_s = S2.slice(c0, 16, dim=1).load(sub_lay).to(gl.float32)
            if IS_FAST_BF16:
                dy_s = gl.where(m_sub[:, None], Q2.slice(c0, 16, dim=1).load(sub_lay).to(gl.float32), 0.0)
            else:
                dy_s = gl.load(
                    dy_ptr + b64 * sdy_b + l_sub[:, None] * sdy_l + h64 * 128 + c0 + c32[None, :],
                    mask=m_sub[:, None],
                    other=0.0,
                ).to(gl.float32)
            onw_s = gl.load(onw_ptr + c0 + c32).to(gl.float32)
            zh = (om_s + ds_val * v_s) * rstd_o[:, None]
            rowdot = rowdot + gl.sum(dy_s * onw_s[None, :] * zh, axis=1)
            gl.store(dw_part_ptr + cta_id * 128 + c0 + c32, gl.sum(dy_s * zh, axis=0))
            om_tmem.slice(c0, 16).store(zh)
        cmean = rowdot * (1.0 / 128.0)
        gl.barrier()

        dds = gl.full((128,), 0.0, gl.float32, layout=gl.SliceLayout(1, sub_lay))
        for c0 in gl.static_range(0, 128, 16):
            zh = om_tmem.slice(c0, 16).load(sub_lay)
            if IS_FAST_BF16:
                dy_s = Q2.slice(c0, 16, dim=1).load(sub_lay).to(gl.float32)
            else:
                dy_s = gl.load(
                    dy_ptr + b64 * sdy_b + l_sub[:, None] * sdy_l + h64 * 128 + c0 + c32[None, :],
                    mask=m_sub[:, None],
                    other=0.0,
                ).to(gl.float32)
            onw_s = gl.load(onw_ptr + c0 + c32).to(gl.float32)
            dz = gl.where(m_sub[:, None], (dy_s * onw_s[None, :] - zh * cmean[:, None]) * rstd_o[:, None], 0.0)
            v_s = S2.slice(c0, 16, dim=1).load(sub_lay).to(gl.float32)
            dds = dds + gl.sum(dz * v_s, axis=1)
            Q2.slice(c0, 16, dim=1).store(dz.to(gl.bfloat16))
            if IS_FAST_BF16:
                S2.slice(c0, 16, dim=1).store((dz * ds_val).to(gl.bfloat16))
            else:
                gl.store(
                    dv_ptr + b64 * sdv_b + l_sub[:, None] * sdv_l + h64 * 128 + c0 + c32[None, :],
                    (dz * ds_val).to(dv_ptr.dtype.element_ty),
                    mask=m_sub[:, None],
                )
        gl.store(dds_part_ptr + cta_id, gl.sum(dds, axis=0))
        fence_async_shared()
        gl.barrier()

        tma.async_store(dom_desc, [bth, n_off, 0], Q_smem.index(0))
        if IS_FAST_BF16:
            dv_out = S2.load(blk_lay)
            gl.store(
                dv_ptr + b64 * sdv_b + l_blk[:, None] * sdv_l + h64 * 128 + c_blk[None, :],
                dv_out.to(dv_ptr.dtype.element_ty),
                mask=m_blk[:, None],
            )
        tma.store_wait(0)
        mbarrier.invalidate(bar_q)
        mbarrier.invalidate(bar_s)
        mbarrier.invalidate(bar_mma)

    @triton.jit(do_not_specialize=["R", "T", "N"])
    def _wy_k_prep_only_kernel(
        k_ptr, spi_ptr, rstd_k_ptr, cos_ptr, sin_ptr, kw_out_ptr,
        sk_b, sk_l, R, T, N,
        H: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        b = bt // T64
        t = bt % T64
        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, 64).to(tl.int64)
        n_mask = n_offs < N64
        m = n_mask[:, None]
        tn_offs = t * N64 + n_offs
        l_offs = tl.full((), R, tl.int64) + tn_offs
        btn_offs = bt * N64 + n_offs
        if USE_ROPE:
            cs = tl.load(cos_ptr + tn_offs[:, None] * 64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sn = tl.load(sin_ptr + tn_offs[:, None] * 64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        k_b_base = b * sk_b + l_offs[:, None] * sk_l
        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), h, tl.int64)
                k_base = k_b_base + h64 * 128
                out_base = (bt * H64 + h64) * (N64 * 128) + n_offs[:, None] * 128
                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + 64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                uk1 = (k1 * tl.sigmoid(k1)) * rstd_k[:, None]
                uk2 = (k2 * tl.sigmoid(k2)) * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cs - uk2 * sn
                    rk2 = uk1 * sn + uk2 * cs
                else:
                    rk1, rk2 = uk1, uk2
                tl.store(kw_out_ptr + out_base + d_offs[None, :], (rk1 * spi[:, None]).to(tl.bfloat16), mask=m)
                tl.store(kw_out_ptr + out_base + 64 + d_offs[None, :], (rk2 * spi[:, None]).to(tl.bfloat16), mask=m)

# =====================================================================================================
# Host wrappers
# =====================================================================================================

_LAY_S = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16) if _HAS_GLUON else None


_CTX_TLS = threading.local()
_CTX_LOCK = threading.Lock()
_RETAINED_CTX_BY_DEV: dict[int, ctypes.c_void_p] = {}
_LIBCUDA: Any = None


def _release_retained_ctxs() -> None:
    if _LIBCUDA is None:
        return
    with _CTX_LOCK:
        for idx, _ctx in list(_RETAINED_CTX_BY_DEV.items()):
            dev = ctypes.c_int()
            if _LIBCUDA.cuDeviceGet(ctypes.byref(dev), int(idx)) == 0:
                _LIBCUDA.cuDevicePrimaryCtxRelease(dev)
        _RETAINED_CTX_BY_DEV.clear()


atexit.register(_release_retained_ctxs)


def _ensure_cuda_ctx(device: torch.device) -> None:
    """Bind the device's primary CUDA driver context on this host thread (retaining once per device per process).

    Host-side TMA descriptor encoding (`cuTensorMapEncodeTiled`) requires an active driver context on the
    calling thread, which PyTorch's C++ autograd worker threads may not have bound yet before the first launch.
    """
    global _LIBCUDA
    if device.type != "cuda":
        return
    idx = int(device.index if device.index is not None else torch.cuda.current_device())
    ctx = _RETAINED_CTX_BY_DEV.get(idx)
    if ctx is not None and getattr(_CTX_TLS, "active_dev", None) == idx:
        return
    with _CTX_LOCK:
        if _LIBCUDA is None:
            _LIBCUDA = ctypes.CDLL("libcuda.so.1")
        ctx = _RETAINED_CTX_BY_DEV.get(idx)
        if ctx is None:
            dev = ctypes.c_int()
            ctx_new = ctypes.c_void_p()
            if (
                _LIBCUDA.cuDeviceGet(ctypes.byref(dev), idx) != 0
                or _LIBCUDA.cuDevicePrimaryCtxRetain(ctypes.byref(ctx_new), dev) != 0
            ):
                raise RuntimeError(f"failed to retain primary CUDA context for cuda:{idx}")
            _RETAINED_CTX_BY_DEV[idx] = ctx_new
            ctx = ctx_new
    if _LIBCUDA.cuCtxSetCurrent(ctx) != 0:
        raise RuntimeError(f"failed to bind primary CUDA context for cuda:{idx}")
    _CTX_TLS.active_dev = idx


def _is_fake_or_compiling(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return True
    if bool(torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE)):
        return True
    for t in tensors:
        if t.device.type == "meta" or torch._subclasses.fake_tensor.is_fake(t):
            return True
    return False


def _has_symbolic_ints(vals: tuple[Any, ...]) -> bool:
    return any(not isinstance(v, int) for v in vals)


def _ptr_aligned16(t: torch.Tensor) -> bool:
    if t.is_neg() or t.is_conj():
        return False
    if _is_fake_or_compiling(t):
        off = t.storage_offset()
        if not isinstance(off, int):
            return False
        return ((off * t.element_size()) & 15) == 0
    return (t.data_ptr() & 15) == 0


def _materialize_neg_conj(t: torch.Tensor) -> torch.Tensor:
    return t.clone(memory_format=torch.contiguous_format) if (t.is_neg() or t.is_conj()) else t


def _align16_contig(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return a contiguous tensor of ``dtype`` whose base pointer is 16-byte aligned (cloning odd-offset/neg views)."""
    out = t if (dtype is None or t.dtype == dtype) else t.to(dtype=dtype)
    if out.is_neg() or out.is_conj():
        out = out.clone(memory_format=torch.contiguous_format)
    elif _is_fake_or_compiling(out) and _has_symbolic_ints(tuple(out.shape) + tuple(out.stride())):
        out = out.clone(memory_format=torch.contiguous_format)
    elif not out.is_contiguous():
        out = out.contiguous()
    if not _ptr_aligned16(out):
        buf = torch.empty(out.shape, device=out.device, dtype=out.dtype)
        buf.copy_(out)
        return buf
    return out


def _is_align16_4d(t: torch.Tensor, D: int = 128, *, require_contig_l: bool = False) -> bool:
    if t.ndim != 4 or t.is_neg() or t.is_conj():
        return False
    if _is_fake_or_compiling(t) and _has_symbolic_ints(tuple(t.shape) + tuple(t.stride()) + (t.storage_offset(),)):
        return False
    es = t.element_size()
    if t.stride(3) != 1 or t.stride(2) != D:
        return False
    s0, s1 = t.stride(0), t.stride(1)
    if s0 <= 0 or s1 <= 0:
        return False
    hd = t.shape[2] * D
    if require_contig_l and s1 != hd:
        return False
    if t.shape[1] > 1 and s1 < hd:
        return False
    if t.shape[0] > 1 and s0 < max(1, t.shape[1]) * max(s1, hd):
        return False
    if (s0 * es) >= (1 << 40) or (s1 * es) >= (1 << 40):
        return False
    if not _ptr_aligned16(t):
        return False
    return ((s0 * es) & 15) == 0 and ((s1 * es) & 15) == 0


def _has_stride_self_overlap(shape: tuple[Any, ...], strides: tuple[Any, ...]) -> bool:
    if _has_symbolic_ints(tuple(shape) + tuple(strides)):
        return False
    if any(sz == 0 for sz in shape):
        return False
    if any(sz > 1 and st <= 0 for sz, st in zip(shape, strides)):
        return True
    pairs = sorted((abs(st), sz) for sz, st in zip(shape, strides) if sz > 1)
    max_span = 0
    for st, sz in pairs:
        if max_span >= st:
            return True
        max_span += (sz - 1) * st
    return False


def _views_overlap_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    if _has_symbolic_ints(tuple(a.shape) + tuple(a.stride()) + tuple(b.shape) + tuple(b.stride())):
        return False
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    is_fake = _is_fake_or_compiling(a, b)
    if is_fake:
        if _has_symbolic_ints((a.storage_offset(), b.storage_offset())):
            return a is b
        if a.untyped_storage() is not b.untyped_storage():
            return False
        base_a = a.storage_offset() * a.element_size()
        base_b = b.storage_offset() * b.element_size()
    else:
        if a.untyped_storage().nbytes() == 0 or b.untyped_storage().nbytes() == 0:
            return False
        base_a = a.data_ptr()
        base_b = b.data_ptr()
    es_a, es_b = a.element_size(), b.element_size()
    lo_a = base_a + sum((sz - 1) * st for sz, st in zip(a.shape, a.stride()) if sz > 1 and st < 0) * es_a
    hi_a = base_a + sum((sz - 1) * st for sz, st in zip(a.shape, a.stride()) if sz > 1 and st > 0) * es_a + es_a
    lo_b = base_b + sum((sz - 1) * st for sz, st in zip(b.shape, b.stride()) if sz > 1 and st < 0) * es_b
    hi_b = base_b + sum((sz - 1) * st for sz, st in zip(b.shape, b.stride()) if sz > 1 and st > 0) * es_b + es_b
    if hi_a <= lo_b or hi_b <= lo_a:
        return False
    cand_m = sorted(
        {abs(st) * es_a for sz, st in zip(a.shape, a.stride()) if sz > 1 and st != 0}
        | {abs(st) * es_b for sz, st in zip(b.shape, b.stride()) if sz > 1 and st != 0}
    )
    for m in cand_m:
        lg_a = [abs(st) * es_a for sz, st in zip(a.shape, a.stride()) if sz > 1 and abs(st) * es_a >= m]
        lg_b = [abs(st) * es_b for sz, st in zip(b.shape, b.stride()) if sz > 1 and abs(st) * es_b >= m]
        g = math.gcd(*(lg_a + lg_b)) if (lg_a or lg_b) else 0
        if g <= 0:
            continue
        sa_lo = base_a + sum((sz - 1) * st for sz, st in zip(a.shape, a.stride()) if sz > 1 and abs(st) * es_a < m and st < 0) * es_a
        sa_hi = base_a + sum((sz - 1) * st for sz, st in zip(a.shape, a.stride()) if sz > 1 and abs(st) * es_a < m and st > 0) * es_a + es_a
        sb_lo = base_b + sum((sz - 1) * st for sz, st in zip(b.shape, b.stride()) if sz > 1 and abs(st) * es_b < m and st < 0) * es_b
        sb_hi = base_b + sum((sz - 1) * st for sz, st in zip(b.shape, b.stride()) if sz > 1 and abs(st) * es_b < m and st > 0) * es_b + es_b
        wa, wb = sa_hi - sa_lo, sb_hi - sb_lo
        if wa + wb <= g and (sb_lo - sa_lo) % g >= wa and (sa_lo - sb_lo) % g >= wb:
            return False
    return True


def _check_writable_4d(t: torch.Tensor, R: int, name: str, fn_name: str) -> None:
    if t.is_neg() or t.is_conj():
        raise ValueError(f"{fn_name}: writable output {name} must not be a negated/conjugated view")
    if t.ndim != 4 or R < 0 or R > t.shape[1]:
        return
    if _has_symbolic_ints(tuple(t.shape) + tuple(t.stride())):
        return
    if t.is_contiguous():
        return
    sp = t[:, R:]
    if not _has_symbolic_ints(tuple(sp.shape)) and sp.numel() == 0:
        return
    if _has_stride_self_overlap(tuple(sp.shape), tuple(sp.stride())):
        raise ValueError(f"{fn_name}: writable output {name} has overlapping or non-positive strides {tuple(sp.stride())}")
    if not _is_fake_or_compiling(sp) and torch._debug_has_internal_overlap(sp) == 1:
        raise ValueError(f"{fn_name}: writable output {name} has overlapping memory")
    if R > 0 and _views_overlap_bytes(t[:, :R], sp):
        raise ValueError(f"{fn_name}: writable output {name} spatial slice overlaps prefix rows")


def _check_writable_slice_disjoint(out_4d: torch.Tensor, R: int, other: torch.Tensor, fn_name: str) -> None:
    if out_4d.ndim != 4 or R < 0 or R > out_4d.shape[1]:
        return
    if (
        type(out_4d) is torch.Tensor
        and type(other) is torch.Tensor
        and out_4d.device.type != "meta"
        and other.device.type != "meta"
        and not torch.compiler.is_compiling()
        and out_4d.is_contiguous()
        and other.is_contiguous()
    ):
        if out_4d.device != other.device:
            return
        na = out_4d.numel()
        nb = other.numel()
        if na == 0 or nb == 0 or out_4d.shape[1] == R:
            return
        pa = out_4d.data_ptr()
        pb = other.data_ptr()
        if pa > 0 and pb > 0 and (pa + na * out_4d.element_size() <= pb or pb + nb * other.element_size() <= pa):
            return
    if _views_overlap_bytes(out_4d[:, R:], other):
        raise ValueError(f"{fn_name}: writable output buffer overlaps another input/output tensor")


def _check_disjoint_writable_4d(a: torch.Tensor, b: torch.Tensor, R: int, fn_name: str) -> None:
    if a.ndim != 4 or b.ndim != 4 or R < 0 or R > min(a.shape[1], b.shape[1]):
        return
    _check_writable_slice_disjoint(a, R, b, fn_name)
    _check_writable_slice_disjoint(b, R, a, fn_name)


def _align16_4d(t: torch.Tensor, D: int = 128) -> torch.Tensor:
    if _is_align16_4d(t, D):
        return t
    buf = torch.empty(t.shape, device=t.device, dtype=t.dtype)
    buf.copy_(t)
    return buf


def _inner_ok(t: torch.Tensor, D: int = 128) -> bool:
    return _is_align16_4d(t, D)


def _raw_desc(x: torch.Tensor, block_tok: int):
    """3D TMA descriptor over a 16B-aligned [B, L, H, 128] activation viewed as [B, L, H*128]."""
    B, L, H, D = x.shape
    lay = gl.NVMMASharedLayout.get_default_for([1, block_tok, 128], gl.bfloat16)
    return TensorDescriptor(x, [B, L, H * D], [x.stride(0), x.stride(1), 1], [1, block_tok, 128], lay)


_VALID_WY_BWD_IMPLS = ("auto", "chunk", "fast")
WY_FWD_IMPL = "tma"  # "tma" (v2, TMA-staged in-place prep) or "reg" (v1, register-path prep)
WY_BWD_IMPL = os.environ.get("WY_BWD_IMPL", "auto")  # "auto" (hybrid fast/L2-chunked), "chunk", or "fast"
WY_CHUNK_FRAMES = int(os.environ.get("WY_CHUNK_FRAMES", "0"))  # 0 = auto (<=128 MiB L2-resident pair, >=256 CTAs)


def _pick_b_chunk(B: int, T: int, H: int = 16, n_tok: int = 1024) -> int:
    if WY_CHUNK_FRAMES > 0:
        return max(1, min(B, max(1, WY_CHUNK_FRAMES // max(1, T))))
    rows_per_b = max(1, T) * max(1, H) * max(128, n_tok)
    return max(1, min(B, max(1, 262144 // rows_per_b)))


_VALID_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _require_wy_kernel_launch(
    x_4d: torch.Tensor,
    R: int,
    T: int,
    N: int,
    fn_name: str,
    extra_tensors: tuple[torch.Tensor, ...] = (),
    *,
    grid_1d_bth: bool = False,
) -> tuple[int, int, int, int]:
    if x_4d.ndim != 4:
        raise ValueError(f"{fn_name}: expected 4D activation, got shape {tuple(x_4d.shape)}")
    B, L, H, D = x_4d.shape
    if D != 128:
        raise ValueError(f"{fn_name}: expected head_dim=128, got {D}")
    if B < 1 or T < 1 or N < 1 or H < 1 or R < 0 or L != R + T * N:
        raise ValueError(f"{fn_name}: invalid geometry B={B}, L={L}, R={R}, T={T}, N={N}, H={H}")
    bth_limit = ((1 << 31) - 1) if grid_1d_bth else 65535
    if (B * T * H) > bth_limit or ((N + 15) // 16) > 65535 or (B * L) > ((1 << 31) - 1):
        raise ValueError(f"{fn_name}: grid/index extent exceeded for B={B}, L={L}, T={T}, N={N}, H={H}")
    if x_4d.dtype != torch.bfloat16:
        raise ValueError(f"{fn_name}: expected bfloat16 activation, got {x_4d.dtype}")
    if not is_gdn2_wy_available(x_4d.device):
        raise RuntimeError(f"{fn_name}: requires Blackwell sm_100/sm_103 CUDA device with Gluon enabled, got {x_4d.device}")
    dev = x_4d.device
    for t in extra_tensors:
        if t.device != dev:
            raise ValueError(f"{fn_name}: expected all tensors on {dev}, got {t.device}")
        if t.dtype not in _VALID_FLOAT_DTYPES:
            raise ValueError(f"{fn_name}: unsupported dtype {t.dtype}")
    return int(B), int(L), int(H), int(D)


def wy_gu_prep_fwd(k_all, v_all, sqrt_pi, cos, sin, R: int, T: int, N: int, use_rope: bool):
    """Fused k/v prep + G/U summary (register-path v1). Returns ``(G, U, rstd_k)``."""
    B, L, H, D = _require_wy_kernel_launch(
        k_all, R, T, N, "wy_gu_prep_fwd", (v_all, sqrt_pi) + ((cos, sin) if use_rope else ()), grid_1d_bth=True
    )
    if v_all.shape != (B, L, H, D) or v_all.dtype != torch.bfloat16:
        raise ValueError(f"wy_gu_prep_fwd: expected bfloat16 v_all {(B, L, H, D)}, got {tuple(v_all.shape)} {v_all.dtype}")
    if sqrt_pi.shape != (B, T, N, H):
        raise ValueError(f"wy_gu_prep_fwd: expected sqrt_pi {(B, T, N, H)}, got {tuple(sqrt_pi.shape)}")
    if use_rope and (cos.shape != (T * N, 64) or sin.shape != (T * N, 64)):
        raise ValueError(f"wy_gu_prep_fwd: expected cos/sin {(T * N, 64)}")
    dev = k_all.device
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        _ensure_cuda_ctx(dev)
        kc = _align16_4d(k_all)
        vc = _align16_4d(v_all)
        spic = _align16_contig(sqrt_pi, torch.float32)
        cosc = _align16_contig(cos, torch.float32)
        sinc = _align16_contig(sin, torch.float32)
        BTH = B * T * H
        G = torch.empty((B, T, H, 128, 128), device=dev, dtype=torch.bfloat16)
        U = torch.empty((B, T, H, 128, 128), device=dev, dtype=torch.bfloat16)
        rstd_k = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        ck = _wy_gu_prep_fwd_kernel[(BTH,)](
            kc, vc, spic, cosc, sinc, G, U, rstd_k,
            kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
            int(R), int(T), int(N), int(H),
            USE_ROPE=bool(use_rope), BLOCK_TOK=64, NW=8, num_warps=8,
        )
        _record(("wy_gu_prep_fwd", bool(use_rope)), ck)
        return G, U, rstd_k


def wy_gu_prep_tma_fwd(k_all, v_all, sqrt_pi, cos, sin, R: int, T: int, N: int, use_rope: bool, block_tok: int = 32):
    """TMA-staged double-buffered fused k/v prep + G/U summary (v2 default). Returns ``(G, U, rstd_k)``."""
    if block_tok not in (32, 64):
        raise ValueError(f"wy_gu_prep_tma_fwd: block_tok must be 32 or 64, got {block_tok}")
    B, L, H, D = _require_wy_kernel_launch(
        k_all, R, T, N, "wy_gu_prep_tma_fwd", (v_all, sqrt_pi) + ((cos, sin) if use_rope else ()), grid_1d_bth=True
    )
    if v_all.shape != (B, L, H, D) or v_all.dtype != torch.bfloat16:
        raise ValueError(f"wy_gu_prep_tma_fwd: expected bfloat16 v_all {(B, L, H, D)}, got {tuple(v_all.shape)} {v_all.dtype}")
    if sqrt_pi.shape != (B, T, N, H):
        raise ValueError(f"wy_gu_prep_tma_fwd: expected sqrt_pi {(B, T, N, H)}, got {tuple(sqrt_pi.shape)}")
    if use_rope and (cos.shape != (T * N, 64) or sin.shape != (T * N, 64)):
        raise ValueError(f"wy_gu_prep_tma_fwd: expected cos/sin {(T * N, 64)}")
    dev = k_all.device
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        _ensure_cuda_ctx(dev)
        kc = _align16_4d(k_all)
        vc = _align16_4d(v_all)
        BTH = B * T * H
        G = torch.empty((B, T, H, 128, 128), device=dev, dtype=torch.bfloat16)
        U = torch.empty((B, T, H, 128, 128), device=dev, dtype=torch.bfloat16)
        rstd_k = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        ck = _wy_gu_prep_tma_fwd_kernel[(BTH,)](
            _raw_desc(kc, block_tok), _raw_desc(vc, block_tok),
            _align16_contig(sqrt_pi, torch.float32),
            _align16_contig(cos, torch.float32),
            _align16_contig(sin, torch.float32),
            G, U, rstd_k, int(R), int(T), int(N), int(H),
            USE_ROPE=bool(use_rope), BLOCK_TOK=block_tok, NW=4, num_warps=4,
        )
        _record(("wy_gu_prep_tma_fwd", bool(use_rope), block_tok), ck)
        return G, U, rstd_k


def wy_readout_prep_tma_fwd(
    q_all, v_all, cos, sin, S_all, o_norm_w, d_skip, out_4d, R: int, T: int, N: int, use_rope: bool, rms_norm_eps: float,
):
    """TMA-staged fused q prep + readout + skip + RMSNorm into ``out_4d`` (rows >= R). Returns ``(rstd_q, rstd_o)``."""
    _check_writable_4d(out_4d, R, "out_4d", "wy_readout_prep_tma_fwd")
    for _in_t in (q_all, v_all, S_all, o_norm_w, d_skip) + ((cos, sin) if use_rope else ()):
        _check_writable_slice_disjoint(out_4d, R, _in_t, "wy_readout_prep_tma_fwd")
    B, L, H, D = _require_wy_kernel_launch(
        q_all, R, T, N, "wy_readout_prep_tma_fwd",
        (v_all, S_all, o_norm_w, d_skip, out_4d) + ((cos, sin) if use_rope else ()),
    )
    if v_all.shape != (B, L, H, D) or v_all.dtype != torch.bfloat16 or out_4d.shape != (B, L, H, D):
        raise ValueError("wy_readout_prep_tma_fwd: mismatched v_all/out_4d shape or dtype")
    if S_all.shape != (B, T, H, 128, 128) or o_norm_w.shape != (128,) or d_skip.shape != (H,):
        raise ValueError("wy_readout_prep_tma_fwd: mismatched S_all/o_norm_w/d_skip shape")
    if use_rope and (cos.shape != (T * N, 64) or sin.shape != (T * N, 64)):
        raise ValueError(f"wy_readout_prep_tma_fwd: expected cos/sin {(T * N, 64)}")
    dev = q_all.device
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        _ensure_cuda_ctx(dev)
        qc = _align16_4d(q_all)
        vc = _align16_4d(v_all)
        need_stage_out = not _is_align16_4d(out_4d, require_contig_l=True) or out_4d.dtype != torch.bfloat16
        out_buf = torch.empty((B, L, H, D), device=dev, dtype=torch.bfloat16) if need_stage_out else out_4d
        BTH = B * T * H
        Sc = _align16_contig(S_all, torch.bfloat16).view(BTH, 128, 128)
        rstd_q = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        rstd_o = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        ck = _wy_readout_prep_tma_fwd_kernel[(triton.cdiv(N, 128), BTH)](
            _raw_desc(qc, 128), vc,
            _align16_contig(cos, torch.float32), _align16_contig(sin, torch.float32),
            TensorDescriptor.from_tensor(Sc, [1, 128, 128], _LAY_S),
            _align16_contig(o_norm_w, torch.float32), _align16_contig(d_skip, torch.float32),
            out_buf, rstd_q, rstd_o,
            vc.stride(0), vc.stride(1), out_buf.stride(0),
            int(R), int(T), int(N), int(H),
            eps=float(rms_norm_eps), USE_ROPE=bool(use_rope), NW=8, num_warps=8,
        )
        _record(("wy_readout_prep_tma_fwd", bool(use_rope)), ck)
        if need_stage_out:
            out_4d[:, R:].copy_(out_buf[:, R:].to(dtype=out_4d.dtype))
        return rstd_q, rstd_o


def wy_readout_prep_fwd(
    q_all, v_all, cos, sin, S_all, o_norm_w, d_skip, out_4d, R: int, T: int, N: int, use_rope: bool, rms_norm_eps: float,
):
    """Register-path fused q prep + readout + skip + RMSNorm into ``out_4d`` (rows >= R). Returns ``(rstd_q, rstd_o)``."""
    _check_writable_4d(out_4d, R, "out_4d", "wy_readout_prep_fwd")
    for _in_t in (q_all, v_all, S_all, o_norm_w, d_skip) + ((cos, sin) if use_rope else ()):
        _check_writable_slice_disjoint(out_4d, R, _in_t, "wy_readout_prep_fwd")
    B, L, H, D = _require_wy_kernel_launch(
        q_all, R, T, N, "wy_readout_prep_fwd",
        (v_all, S_all, o_norm_w, d_skip, out_4d) + ((cos, sin) if use_rope else ()),
    )
    if v_all.shape != (B, L, H, D) or v_all.dtype != torch.bfloat16 or out_4d.shape != (B, L, H, D):
        raise ValueError("wy_readout_prep_fwd: mismatched v_all/out_4d shape or dtype")
    if S_all.shape != (B, T, H, 128, 128) or o_norm_w.shape != (128,) or d_skip.shape != (H,):
        raise ValueError("wy_readout_prep_fwd: mismatched S_all/o_norm_w/d_skip shape")
    if use_rope and (cos.shape != (T * N, 64) or sin.shape != (T * N, 64)):
        raise ValueError(f"wy_readout_prep_fwd: expected cos/sin {(T * N, 64)}")
    dev = q_all.device
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        _ensure_cuda_ctx(dev)
        qc = _align16_4d(q_all)
        vc = _align16_4d(v_all)
        need_stage_out = not _is_align16_4d(out_4d, require_contig_l=True) or out_4d.dtype != torch.bfloat16
        out_buf = torch.empty((B, L, H, D), device=dev, dtype=torch.bfloat16) if need_stage_out else out_4d
        BTH = B * T * H
        Sc = _align16_contig(S_all, torch.bfloat16).view(BTH, 128, 128)
        rstd_q = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        rstd_o = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        ck = _wy_readout_prep_fwd_kernel[(triton.cdiv(N, 128), BTH)](
            qc, vc, _align16_contig(cos, torch.float32), _align16_contig(sin, torch.float32),
            TensorDescriptor.from_tensor(Sc, [1, 128, 128], _LAY_S),
            _align16_contig(o_norm_w, torch.float32), _align16_contig(d_skip, torch.float32),
            out_buf, rstd_q, rstd_o,
            qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), out_buf.stride(0),
            int(R), int(T), int(N), int(H),
            eps=float(rms_norm_eps), USE_ROPE=bool(use_rope), NW=8, num_warps=8,
        )
        _record(("wy_readout_prep_fwd", bool(use_rope)), ck)
        if need_stage_out:
            out_4d[:, R:].copy_(out_buf[:, R:].to(dtype=out_4d.dtype))
        return rstd_q, rstd_o


def wy_q_side_bwd(
    q_all, v_all, dy_4d, cos, sin, S_all, o_norm_w, d_skip, rstd_q, rstd_o, dq_all, dv_all,
    R: int, T: int, N: int, use_rope: bool,
):
    """Fused q-side backward. Writes ``dq_all`` / ``dv_all`` (skip part) rows >= R in place.

    Returns ``(dS_all [B,T,H,128,128] bf16, d_o_norm_w [128] fp32, d_d_skip [H] fp32)``.
    """
    if WY_BWD_IMPL not in _VALID_WY_BWD_IMPLS:
        raise ValueError(f"Unknown WY_BWD_IMPL={WY_BWD_IMPL!r}; expected one of {_VALID_WY_BWD_IMPLS}")
    _check_writable_4d(dq_all, R, "dq_all", "wy_q_side_bwd")
    _check_writable_4d(dv_all, R, "dv_all", "wy_q_side_bwd")
    _check_disjoint_writable_4d(dq_all, dv_all, R, "wy_q_side_bwd")
    _q_live_ins = (q_all, v_all, dy_4d, S_all, o_norm_w, d_skip, rstd_q, rstd_o) + ((cos, sin) if use_rope else ())
    for _out_t in (dq_all, dv_all):
        for _in_t in _q_live_ins:
            _check_writable_slice_disjoint(_out_t, R, _in_t, "wy_q_side_bwd")
    B, L, H, D = _require_wy_kernel_launch(
        q_all, R, T, N, "wy_q_side_bwd",
        (v_all, dy_4d, S_all, o_norm_w, d_skip, rstd_q, rstd_o, dq_all, dv_all) + ((cos, sin) if use_rope else ()),
    )
    if v_all.shape != (B, L, H, D) or v_all.dtype != torch.bfloat16:
        raise ValueError("wy_q_side_bwd: expected bfloat16 v_all matching q_all")
    if dy_4d.shape != (B, L, H, D) or dq_all.shape != (B, L, H, D) or dv_all.shape != (B, L, H, D):
        raise ValueError("wy_q_side_bwd: expected dy_4d/dq_all/dv_all matching q_all shape")
    if S_all.shape != (B, T, H, 128, 128) or o_norm_w.shape != (128,) or d_skip.shape != (H,):
        raise ValueError("wy_q_side_bwd: mismatched S_all/o_norm_w/d_skip shape")
    if rstd_q.shape != (B * T * N, H) or rstd_o.shape != (B * T * N, H):
        raise ValueError("wy_q_side_bwd: mismatched rstd_q/rstd_o shape")
    if use_rope and (cos.shape != (T * N, 64) or sin.shape != (T * N, 64)):
        raise ValueError(f"wy_q_side_bwd: expected cos/sin {(T * N, 64)}")

    from second_opt.vos.gdn2 import _gdn2_q_prep_bwd_kernel
    from second_opt.vos.gdn2_gluon_sm103 import gdn2_gluon_ds_dqf_bwd

    dev = q_all.device
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        _ensure_cuda_ctx(dev)
        qc = _align16_4d(q_all)
        vc = _align16_4d(v_all)
        dy_in = dy_4d.to(dtype=torch.float32) if dy_4d.dtype == torch.float64 else dy_4d
        dyc = _align16_4d(dy_in)
        stage_dq = not _is_align16_4d(dq_all, require_contig_l=True) or dq_all.dtype != torch.bfloat16
        dv_stage_dt = torch.float32 if dv_all.dtype == torch.float64 else dv_all.dtype
        stage_dv = not _is_align16_4d(dv_all, require_contig_l=True) or dv_all.dtype == torch.float64
        dq_buf = torch.empty((B, L, H, D), device=dev, dtype=torch.bfloat16) if stage_dq else dq_all
        dv_buf = torch.empty((B, L, H, D), device=dev, dtype=dv_stage_dt) if stage_dv else dv_all
        BTH = B * T * H
        n_tiles = triton.cdiv(N, 128)
        n_pad = n_tiles * 128
        cosc, sinc = _align16_contig(cos, torch.float32), _align16_contig(sin, torch.float32)
        onwc, dsc = _align16_contig(o_norm_w, torch.float32), _align16_contig(d_skip, torch.float32)
        rq_c, ro_c = _align16_contig(rstd_q, torch.float32), _align16_contig(rstd_o, torch.float32)
        Sc_full = _align16_contig(S_all, torch.bfloat16)

        b_chunk = _pick_b_chunk(B, T, H, n_pad)
        max_bth_c = b_chunk * T * H
        qf_buf = torch.empty((max_bth_c, n_pad, 128), device=dev, dtype=torch.bfloat16)
        dom_buf = torch.empty((max_bth_c, n_pad, 128), device=dev, dtype=torch.bfloat16)
        dS_all = None if b_chunk == B else torch.empty((B, T, H, 128, 128), device=dev, dtype=torch.bfloat16)
        dw_part = torch.empty((BTH * n_tiles, 128), device=dev, dtype=torch.float32)
        dds_part = torch.empty((BTH * n_tiles,), device=dev, dtype=torch.float32)
        blk_h = min(2, triton.next_power_of_2(H))
        for b0 in range(0, B, b_chunk):
            b1 = min(B, b0 + b_chunk)
            bc = b1 - b0
            bth_c = bc * T * H
            qf_c = qf_buf[:bth_c]
            dom_c = dom_buf[:bth_c]
            p0, p1 = b0 * T * H * n_tiles, b1 * T * H * n_tiles
            ck = _wy_q_recomp_dom_kernel[(n_tiles, bth_c)](
                _raw_desc(qc[b0:b1], 128),
                TensorDescriptor.from_tensor(Sc_full[b0:b1].view(bth_c, 128, 128), [1, 128, 128], _LAY_S),
                TensorDescriptor.from_tensor(qf_c, [1, 128, 128], _LAY_S),
                TensorDescriptor.from_tensor(dom_c, [1, 128, 128], _LAY_S),
                vc[b0:b1], dyc[b0:b1], cosc, sinc, onwc, dsc,
                ro_c.view(B, T * N, H)[b0:b1].view(-1, H),
                dv_buf[b0:b1], dw_part[p0:p1], dds_part[p0:p1],
                vc.stride(0), vc.stride(1), dyc.stride(0), dyc.stride(1), dv_buf.stride(0), dv_buf.stride(1),
                int(R), int(T), int(N), int(H),
                USE_ROPE=bool(use_rope), NW=8, num_warps=8,
            )
            _record(("wy_q_recomp_dom", bool(use_rope), str(dyc.dtype), str(dv_buf.dtype)), ck)
            dS_c, dqf_pad = gdn2_gluon_ds_dqf_bwd(
                qf_c.view(bc, T, H, n_pad, 128), dom_c.view(bc, T, H, n_pad, 128), Sc_full[b0:b1],
            )
            dqf_c = dqf_pad if n_pad == N else dqf_pad[:, :, :, :N, :].contiguous()
            del dqf_pad
            if dS_all is None:
                dS_all = dS_c
            else:
                dS_all[b0:b1].copy_(dS_c)
                del dS_c
            _gdn2_q_prep_bwd_kernel[(triton.cdiv(N, 16), triton.cdiv(H, blk_h), bc * T)](
                qc[b0:b1], rq_c.view(B, T * N, H)[b0:b1].view(-1, H), cosc, sinc, dqf_c, dq_buf[b0:b1],
                qc.stride(0), qc.stride(1), dq_buf.stride(0), int(R), int(T), int(N),
                H=H, HALF_D=64, USE_ROPE=bool(use_rope), BLOCK_N_TOK=16, BLOCK_H=blk_h, BLOCK_HD=64, num_warps=4,
            )
            del dqf_c
        del qf_buf, dom_buf
        assert dS_all is not None
        d_onw = dw_part.sum(dim=0)
        d_ds = dds_part.view(B * T, H, n_tiles).sum(dim=(0, 2))

        if stage_dq:
            dq_all[:, R:].copy_(dq_buf[:, R:].to(dtype=dq_all.dtype))
        if stage_dv:
            dv_all[:, R:].copy_(dv_buf[:, R:].to(dtype=dv_all.dtype))
        return dS_all, d_onw, d_ds


def wy_k_side_bwd(
    k_all, v_all, sqrt_pi, cos, sin, rstd_k, dG_sym, dU, dk_all, dv_all,
    R: int, T: int, N: int, use_rope: bool,
):
    """Fused k-side backward. Writes ``dk_all`` rows >= R and accumulates ``spi * dV_w`` into ``dv_all`` rows >= R
    (which must already hold the out-norm skip gradient). Returns ``dspi [B, T, N, H] fp32``.
    """
    if WY_BWD_IMPL not in _VALID_WY_BWD_IMPLS:
        raise ValueError(f"Unknown WY_BWD_IMPL={WY_BWD_IMPL!r}; expected one of {_VALID_WY_BWD_IMPLS}")
    _check_writable_4d(dk_all, R, "dk_all", "wy_k_side_bwd")
    _check_writable_4d(dv_all, R, "dv_all", "wy_k_side_bwd")
    _check_disjoint_writable_4d(dk_all, dv_all, R, "wy_k_side_bwd")
    _k_live_ins = (k_all, v_all, sqrt_pi, rstd_k, dG_sym, dU) + ((cos, sin) if use_rope else ())
    for _out_t in (dk_all, dv_all):
        for _in_t in _k_live_ins:
            _check_writable_slice_disjoint(_out_t, R, _in_t, "wy_k_side_bwd")
    B, L, H, D = _require_wy_kernel_launch(
        k_all, R, T, N, "wy_k_side_bwd",
        (v_all, sqrt_pi, rstd_k, dG_sym, dU, dk_all, dv_all) + ((cos, sin) if use_rope else ()),
    )
    if v_all.shape != (B, L, H, D) or v_all.dtype != torch.bfloat16:
        raise ValueError("wy_k_side_bwd: expected bfloat16 v_all matching k_all")
    if dk_all.shape != (B, L, H, D) or dv_all.shape != (B, L, H, D):
        raise ValueError("wy_k_side_bwd: expected dk_all/dv_all matching k_all shape")
    if sqrt_pi.shape != (B, T, N, H) or rstd_k.shape != (B * T * N, H):
        raise ValueError("wy_k_side_bwd: mismatched sqrt_pi/rstd_k shape")
    if dG_sym.shape != (B, T, H, 128, 128) or dU.shape != (B, T, H, 128, 128):
        raise ValueError("wy_k_side_bwd: mismatched dG_sym/dU shape")
    if use_rope and (cos.shape != (T * N, 64) or sin.shape != (T * N, 64)):
        raise ValueError(f"wy_k_side_bwd: expected cos/sin {(T * N, 64)}")
    dev = k_all.device
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        _ensure_cuda_ctx(dev)
        kc = _align16_4d(k_all)
        vc = _align16_4d(v_all)
        stage_dk = not _is_align16_4d(dk_all, require_contig_l=True) or dk_all.dtype != torch.bfloat16
        stage_dv = not _is_align16_4d(dv_all, require_contig_l=True) or dv_all.dtype != torch.bfloat16
        dk_buf = torch.empty((B, L, H, D), device=dev, dtype=torch.bfloat16) if stage_dk else dk_all
        if stage_dv:
            dv_buf = torch.zeros((B, L, H, D), device=dev, dtype=torch.bfloat16)
        else:
            dv_buf = dv_all
        BTH = B * T * H
        n_tiles = triton.cdiv(N, 128)
        dspi = torch.empty((B, T, N, H), device=dev, dtype=torch.float32)
        spic = _align16_contig(sqrt_pi, torch.float32)
        cosc, sinc = _align16_contig(cos, torch.float32), _align16_contig(sin, torch.float32)
        rk_c = _align16_contig(rstd_k, torch.float32)
        dGc = _align16_contig(dG_sym, torch.bfloat16)
        dUc = _align16_contig(dU, torch.bfloat16)

        use_k_chunk = (
            N >= 128
            and (N % 16 == 0)
            and (WY_BWD_IMPL == "chunk" or (WY_BWD_IMPL == "auto" and BTH > 1024))
        )
        if use_k_chunk:
            from second_opt.vos.gdn2 import _gdn2_k_prep_bwd_accum_spi_kernel, _gdn2_v_prep_bwd_accum_inplace_vw_kernel
            from second_opt.vos.gdn2_gluon_sm103 import gdn2_gluon_dkw_fused_bwd

            b_chunk = _pick_b_chunk(B, T, H, N)
            max_bth_c = b_chunk * T * H
            kw_buf = torch.empty((max_bth_c, N, 128), device=dev, dtype=torch.bfloat16)
            vw_buf = torch.empty((max_bth_c, N, 128), device=dev, dtype=torch.bfloat16)
            blk_h = min(2, triton.next_power_of_2(H))
            for b0 in range(0, B, b_chunk):
                b1 = min(B, b0 + b_chunk)
                bc = b1 - b0
                bth_c = bc * T * H
                kw_c = kw_buf[:bth_c]
                buf_c = vw_buf[:bth_c]
                grid_qkv = (triton.cdiv(N, 16), triton.cdiv(H, blk_h), bc * T)
                ck = _wy_k_prep_only_kernel[grid_qkv](
                    kc[b0:b1], spic[b0:b1], rk_c.view(B, T * N, H)[b0:b1].view(-1, H), cosc, sinc, kw_c,
                    kc.stride(0), kc.stride(1), int(R), int(T), int(N),
                    H=H, USE_ROPE=bool(use_rope), BLOCK_N_TOK=16, BLOCK_H=blk_h, num_warps=4,
                )
                _record(("wy_k_prep_only", bool(use_rope), H), ck)
                torch.bmm(kw_c, dUc[b0:b1].view(bth_c, 128, 128), out=buf_c)
                _gdn2_v_prep_bwd_accum_inplace_vw_kernel[grid_qkv](
                    vc[b0:b1], spic[b0:b1], buf_c, dv_buf[b0:b1], dspi[b0:b1],
                    vc.stride(0), vc.stride(1), dv_buf.stride(0), int(R), int(T), int(N),
                    H=H, HALF_D=64, BLOCK_N_TOK=16, BLOCK_H=blk_h, BLOCK_HD=64, num_warps=4,
                )
                dkw_c = gdn2_gluon_dkw_fused_bwd(
                    kw_c, buf_c, dGc[b0:b1].view(bth_c, 128, 128), dUc[b0:b1].view(bth_c, 128, 128),
                )
                _gdn2_k_prep_bwd_accum_spi_kernel[grid_qkv](
                    kc[b0:b1], spic[b0:b1], rk_c.view(B, T * N, H)[b0:b1].view(-1, H), cosc, sinc,
                    dkw_c, dk_buf[b0:b1], dspi[b0:b1],
                    kc.stride(0), kc.stride(1), dk_buf.stride(0), int(R), int(T), int(N),
                    H=H, HALF_D=64, USE_ROPE=bool(use_rope), BLOCK_N_TOK=16, BLOCK_H=blk_h, BLOCK_HD=64, num_warps=4,
                )
                del dkw_c
            del kw_buf, vw_buf
        else:
            dG_td = TensorDescriptor.from_tensor(dGc.view(BTH, 128, 128), [1, 128, 128], _LAY_S)
            dU_td = TensorDescriptor.from_tensor(dUc.view(BTH, 128, 128), [1, 128, 128], _LAY_S)
            max_ng = max(1, min(n_tiles, min(4, 2048 // max(1, BTH))))
            n_groups = 4 if max_ng >= 4 else (2 if max_ng >= 2 else 1)
            ck = _wy_k_side_bwd_fast_kernel[(n_groups, BTH)](
                _raw_desc(kc, 128), dG_td, dU_td,
                kc, vc, spic, cosc, sinc, rk_c, dk_buf, dv_buf, dspi,
                kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
                dk_buf.stride(0), dk_buf.stride(1), dv_buf.stride(0), dv_buf.stride(1),
                int(R), int(T), int(N), int(H),
                N_GROUPS=int(n_groups), USE_ROPE=bool(use_rope), NW=8, num_warps=8,
            )
            _record(("wy_k_side_bwd_fast", bool(use_rope), int(n_groups)), ck)

        if stage_dk:
            dk_all[:, R:].copy_(dk_buf[:, R:].to(dtype=dk_all.dtype))
        if stage_dv:
            dv_all[:, R:].add_(dv_buf[:, R:].to(dtype=dv_all.dtype))
        return dspi


def _validate_core_fwd_inputs(
    q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
    sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
    o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    init_state: torch.Tensor | None, has_init: bool,
    R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool,
) -> None:
    if q_all.ndim != 4 or k_all.shape != q_all.shape or v_all.shape != q_all.shape:
        raise ValueError(
            f"Expected 4D matching q/k/v, got {tuple(q_all.shape)}, {tuple(k_all.shape)}, {tuple(v_all.shape)}"
        )
    B, L, H, D = q_all.shape
    if R < 0 or T < 0 or N < 0 or L != R + T * N:
        raise ValueError(f"Invalid token geometry L={L}, R={R}, T={T}, N={N}")
    if H <= 0 or D <= 0 or (D % 2) != 0:
        raise ValueError(f"Expected H > 0 and positive even head_dim D, got H={H}, D={D}")
    if n_fwd_heads < 0 or n_fwd_heads > H:
        raise ValueError(f"Expected 0 <= n_fwd_heads <= H={H}, got {n_fwd_heads}")
    if sqrt_pi.shape != (B, T, N, H):
        raise ValueError(f"Expected sqrt_pi shape {(B, T, N, H)}, got {tuple(sqrt_pi.shape)}")
    if a_t.shape != (B, T, H, D) or sb_t.shape != (B, T, H, D) or w_t.shape != (B, T, H, D):
        raise ValueError(
            f"Expected gate shapes {(B, T, H, D)}, got {tuple(a_t.shape)}, {tuple(sb_t.shape)}, {tuple(w_t.shape)}"
        )
    if o_norm_w.shape != (D,) or d_skip.shape != (H,):
        raise ValueError(f"Expected o_norm_w {(D,)}, d_skip {(H,)}, got {tuple(o_norm_w.shape)}, {tuple(d_skip.shape)}")
    if use_rope and (cos.shape != (T * N, D // 2) or sin.shape != (T * N, D // 2)):
        raise ValueError(f"Expected cos/sin shape {(T * N, D // 2)}, got {tuple(cos.shape)}, {tuple(sin.shape)}")
    if has_init and (init_state is None or init_state.shape != (B, H, D, D)):
        raise ValueError(f"Expected init_state shape {(B, H, D, D)} when has_init=True")
    dev = q_all.device
    if q_all.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected float16/bfloat16/float32/float64 q_all, got {q_all.dtype}")
    tensors = [k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip]
    if use_rope:
        tensors.extend([cos, sin])
    if has_init and init_state is not None:
        tensors.append(init_state)
    for t in tensors:
        if t.dtype not in _VALID_FLOAT_DTYPES:
            raise ValueError(f"Expected float16/bfloat16/float32/float64 tensor, got {t.dtype}")
    for t in [k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin] + (
        [init_state] if (has_init and init_state is not None) else []
    ):
        if t.device != dev:
            raise ValueError(f"All tensors must be on {dev}, found {t.device}")


def _stat_dtype(q_all: torch.Tensor) -> torch.dtype:
    return torch.float64 if q_all.dtype == torch.float64 else torch.float32


_AUTOCAST_ELIGIBLE = (torch.float16, torch.bfloat16, torch.float32)


def _resolve_gemm_dtype(q_all: torch.Tensor, gemm_dt_override: torch.dtype | None = None) -> torch.dtype:
    if gemm_dt_override is not None:
        return gemm_dt_override
    if q_all.is_cuda and torch.is_autocast_enabled("cuda") and q_all.dtype in _AUTOCAST_ELIGIBLE:
        return torch.get_autocast_dtype("cuda")
    if q_all.device.type == "cpu" and torch.is_autocast_enabled("cpu") and q_all.dtype in _AUTOCAST_ELIGIBLE:
        return torch.get_autocast_dtype("cpu")
    return q_all.dtype


def _validate_core_bwd_saved_tensors(
    q_all: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor | None,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    *,
    require_eff_init_tensor: bool = True,
) -> None:
    B, _L, H, D = q_all.shape
    dev = q_all.device
    sdt = _stat_dtype(q_all)
    for name, st in (("rstd_q", rstd_q), ("rstd_k", rstd_k), ("rstd_o", rstd_o)):
        if st.ndim != 2 or st.shape != (B * T * N, H) or st.device != dev or st.dtype != sdt:
            raise ValueError(
                f"Expected {name} shape {(B * T * N, H)} dtype {sdt} on {dev}, "
                f"got {tuple(st.shape)} {st.dtype} on {st.device}"
            )
    if G.dtype not in _VALID_FLOAT_DTYPES or (G.dtype == torch.float64) != (q_all.dtype == torch.float64):
        raise ValueError(f"Unsupported saved G dtype {G.dtype} for q_all dtype {q_all.dtype}")
    for name, mt in (("G", G), ("U", U), ("S_all", S_all)):
        if mt.ndim != 5 or mt.shape != (B, T, H, D, D) or mt.device != dev or mt.dtype != G.dtype:
            raise ValueError(
                f"Expected {name} shape {(B, T, H, D, D)} dtype {G.dtype} on {dev}, "
                f"got {tuple(mt.shape)} {mt.dtype} on {mt.device}"
            )
    if S_final.ndim != 4 or S_final.shape != (B, H, D, D) or S_final.device != dev or S_final.dtype != sdt:
        raise ValueError(
            f"Expected S_final shape {(B, H, D, D)} dtype {sdt} on {dev}, "
            f"got {tuple(S_final.shape)} {S_final.dtype} on {S_final.device}"
        )
    eff_has_init = has_init or (R > 0)
    if eff_has_init:
        if (
            eff_init is None
            or eff_init.ndim != 4
            or eff_init.shape != (B, H, D, D)
            or eff_init.device != dev
            or eff_init.dtype != sdt
        ):
            raise ValueError(f"Expected eff_init shape {(B, H, D, D)} dtype {sdt} on {dev}")
    elif require_eff_init_tensor:
        if eff_init is None or eff_init.device != dev or eff_init.dtype != sdt:
            raise ValueError(f"Expected placeholder eff_init dtype {sdt} on {dev}")
    elif eff_init is not None and (eff_init.device != dev or eff_init.dtype not in _VALID_FLOAT_DTYPES):
        raise ValueError(f"Expected eff_init on {dev} with floating-point dtype")


def _gdn2_core_pytorch_fwd_impl(
    q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
    sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
    o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    init_state: torch.Tensor | None, has_init: bool,
    R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    gemm_dt_override: torch.dtype | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Exact pure-PyTorch reference core (CPU, CUDA, BF16/FP16/FP32/FP64, and degenerate B=0/T=0/N=0)."""
    import torch.nn.functional as F

    B, L, H, D = q_all.shape
    hd = D // 2
    dev = q_all.device
    wdt = _stat_dtype(q_all)
    gemm_dt = _resolve_gemm_dtype(q_all, gemm_dt_override)

    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        if T * N > 0:
            q_sp = F.silu(q_all[:, R:].to(wdt))
            rstd_q_3d = 1.0 / q_sp.norm(p=2.0, dim=-1).clamp_min(1e-6)
            uq = q_sp * rstd_q_3d.unsqueeze(-1)
            k_sp = F.silu(k_all[:, R:].to(wdt))
            rstd_k_3d = 1.0 / k_sp.norm(p=2.0, dim=-1).clamp_min(1e-6)
            uk = k_sp * rstd_k_3d.unsqueeze(-1)
            if use_rope:
                cs = cos.to(wdt).view(1, T * N, 1, hd)
                sn = sin.to(wdt).view(1, T * N, 1, hd)
                uq1, uq2 = uq[..., :hd], uq[..., hd:]
                rq = torch.cat((uq1 * cs - uq2 * sn, uq1 * sn + uq2 * cs), dim=-1)
                uk1, uk2 = uk[..., :hd], uk[..., hd:]
                rk = torch.cat((uk1 * cs - uk2 * sn, uk1 * sn + uk2 * cs), dim=-1)
            else:
                rq, rk = uq, uk
            q_f = rq.to(gemm_dt).view(B, T, N, H, D).permute(0, 1, 3, 2, 4)
            spi_5d = sqrt_pi.to(wdt).permute(0, 1, 3, 2).unsqueeze(-1)
            k_w = (rk.view(B, T, N, H, D).permute(0, 1, 3, 2, 4) * spi_5d).to(gemm_dt)
            v_w = (v_all[:, R:].to(wdt).view(B, T, N, H, D).permute(0, 1, 3, 2, 4) * spi_5d).to(gemm_dt)
            G = torch.matmul(k_w.to(wdt).transpose(-1, -2), k_w.to(wdt)).to(gemm_dt).contiguous()
            U = torch.matmul(k_w.to(wdt).transpose(-1, -2), v_w.to(wdt)).to(gemm_dt).contiguous()
            rstd_q = rstd_q_3d.reshape(B * T * N, H).to(wdt).contiguous()
            rstd_k = rstd_k_3d.reshape(B * T * N, H).to(wdt).contiguous()
        else:
            q_f = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dt)
            G = torch.zeros((B, T, H, D, D), device=dev, dtype=gemm_dt)
            U = torch.zeros((B, T, H, D, D), device=dev, dtype=gemm_dt)
            rstd_q = torch.empty((B * T * N, H), device=dev, dtype=wdt)
            rstd_k = torch.empty((B * T * N, H), device=dev, dtype=wdt)

        eff_has_init = has_init or (R > 0)
        if R > 0:
            kp_s = F.silu(k_all[:, :R].to(wdt))
            kp = (kp_s / kp_s.norm(p=2.0, dim=-1, keepdim=True).clamp_min(1e-6)).to(gemm_dt).to(wdt).permute(0, 2, 1, 3)
            vp = v_all[:, :R].to(gemm_dt).to(wdt).permute(0, 2, 1, 3)
            s_pre = torch.matmul(kp.transpose(-1, -2), vp) / float(R)
            eff_init = ((init_state.to(wdt) + s_pre) if (has_init and init_state is not None) else s_pre).clone().contiguous()
        elif has_init and init_state is not None:
            eff_init = init_state.to(wdt).clone().contiguous()
        else:
            eff_init = torch.zeros((1,), device=dev, dtype=wdt)

        s0 = eff_init.clone() if eff_has_init else torch.zeros((B, H, D, D), device=dev, dtype=wdt)
        if T > 0:
            nf = int(n_fwd_heads)
            Gf = G.to(wdt)
            Uf = U.to(wdt)
            af = a_t.to(wdt)
            sbf = sb_t.to(wdt)
            wf = w_t.to(wdt)
            if nf < H:
                G_in = torch.cat((Gf[:, :, :nf], Gf[:, :, nf:].flip(1)), dim=2)
                U_in = torch.cat((Uf[:, :, :nf], Uf[:, :, nf:].flip(1)), dim=2)
                a_in = torch.cat((af[:, :, :nf], af[:, :, nf:].flip(1)), dim=2)
                sb_in = torch.cat((sbf[:, :, :nf], sbf[:, :, nf:].flip(1)), dim=2)
                w_in = torch.cat((wf[:, :, :nf], wf[:, :, nf:].flip(1)), dim=2)
            else:
                G_in, U_in, a_in, sb_in, w_in = Gf, Uf, af, sbf, wf
            S = s0
            states = []
            for t_idx in range(T):
                S_dec = a_in[:, t_idx, :, :, None] * S
                sb_step = sb_in[:, t_idx, :, :, None]
                X = (sb_step * S_dec).to(gemm_dt).to(wdt)
                S = S_dec - sb_step * torch.matmul(G_in[:, t_idx], X) + U_in[:, t_idx] * w_in[:, t_idx, :, None, :]
                states.append(S.to(gemm_dt))
            S_scan = torch.stack(states, dim=1)
            S_all = (
                torch.cat((S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)), dim=2).contiguous()
                if nf < H
                else S_scan.contiguous()
            )
            S_final = S.clone().contiguous()
        else:
            S_all = torch.empty((B, 0, H, D, D), device=dev, dtype=gemm_dt)
            S_final = s0.clone().contiguous()

        onw_f = o_norm_w.to(wdt)
        ds_f = d_skip.to(wdt)
        out_4d = torch.empty((B, L, H, D), device=dev, dtype=gemm_dt)
        if R > 0:
            qp_s = F.silu(q_all[:, :R].to(wdt))
            qp = (qp_s / qp_s.norm(p=2.0, dim=-1, keepdim=True).clamp_min(1e-6)).to(gemm_dt).to(wdt).permute(0, 2, 1, 3)
            vp = v_all[:, :R].to(gemm_dt).to(wdt).permute(0, 2, 1, 3)
            z_pre = torch.matmul(qp, S_final.to(gemm_dt).to(wdt)).to(gemm_dt).to(wdt) + ds_f.view(1, H, 1, 1) * vp
            rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
            out_4d[:, :R].copy_((z_pre * rstd_pre * onw_f).to(gemm_dt).permute(0, 2, 1, 3))

        if T * N > 0:
            o_mem = torch.matmul(q_f.to(wdt), S_all.to(wdt))
            v_sp = v_all[:, R:].to(wdt).reshape(B, T, N, H, D).permute(0, 1, 3, 2, 4)
            z_sp = o_mem + ds_f.view(1, 1, H, 1, 1) * v_sp
            rstd_sp = torch.rsqrt(z_sp.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
            out_sp = (z_sp * rstd_sp * onw_f).to(gemm_dt).permute(0, 1, 3, 2, 4).reshape(B, T * N, H, D)
            out_4d[:, R:].copy_(out_sp)
            rstd_o = rstd_sp.squeeze(-1).permute(0, 1, 3, 2).reshape(B * T * N, H).to(wdt).contiguous()
        else:
            rstd_o = torch.empty((B * T * N, H), device=dev, dtype=wdt)

        return out_4d.contiguous(), S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init


def _silu_l2_bwd_exact(x_raw: torch.Tensor, du: torch.Tensor) -> torch.Tensor:
    sig = torch.sigmoid(x_raw)
    sx = x_raw * sig
    nrm = sx.norm(p=2.0, dim=-1, keepdim=True)
    rstd = 1.0 / nrm.clamp_min(1e-6)
    u = sx * rstd
    dot = torch.where(nrm > 1e-6, (du * u).sum(dim=-1, keepdim=True), torch.zeros_like(nrm))
    dsx = (du - u * dot) * rstd
    return dsx * (sig * (1.0 + x_raw * (1.0 - sig)))


def _gdn2_core_pytorch_bwd_impl(
    dy_4d: torch.Tensor, dS_fin_ext: torch.Tensor, has_dS_fin_ext: bool,
    q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
    sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
    o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool, R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    gemm_dt_override: torch.dtype | None = None,
    has_dy: bool = True,
    _return_drope: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Exact analytical pure-PyTorch backward (safe inside custom_op / _after_autograd_keyset, exact in FP64)."""
    import torch.nn.functional as F

    B, L, H, D = q_all.shape
    hd = D // 2
    dev = q_all.device
    wdt = _stat_dtype(q_all)
    gemm_dt = _resolve_gemm_dtype(q_all, gemm_dt_override)
    bwd_gdt = wdt if gemm_dt == torch.float16 else gemm_dt
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        if B == 0:
            base_zero = (
                torch.zeros(q_all.shape, device=dev, dtype=q_all.dtype),
                torch.zeros(k_all.shape, device=dev, dtype=k_all.dtype),
                torch.zeros(v_all.shape, device=dev, dtype=v_all.dtype),
                torch.zeros(sqrt_pi.shape, device=dev, dtype=sqrt_pi.dtype),
                torch.zeros(a_t.shape, device=dev, dtype=a_t.dtype),
                torch.zeros(sb_t.shape, device=dev, dtype=sb_t.dtype),
                torch.zeros(w_t.shape, device=dev, dtype=w_t.dtype),
                torch.zeros(o_norm_w.shape, device=dev, dtype=o_norm_w.dtype),
                torch.zeros(d_skip.shape, device=dev, dtype=d_skip.dtype),
                torch.zeros((B, H, D, D), device=dev, dtype=wdt) if has_init else torch.zeros((1,), device=dev, dtype=wdt),
            )
            if _return_drope:
                return base_zero + (
                    torch.zeros(cos.shape, device=dev, dtype=cos.dtype),
                    torch.zeros(sin.shape, device=dev, dtype=sin.dtype),
                )
            return base_zero

        onw_f = o_norm_w.to(wdt)
        ds_f = d_skip.to(wdt)
        dq_all = torch.zeros((B, L, H, D), device=dev, dtype=wdt)
        dk_all = torch.zeros((B, L, H, D), device=dev, dtype=wdt)
        dv_all = torch.zeros((B, L, H, D), device=dev, dtype=wdt)
        d_onw = torch.zeros((D,), device=dev, dtype=wdt)
        d_ds = torch.zeros((H,), device=dev, dtype=wdt)
        dcos = torch.zeros(cos.shape, device=dev, dtype=wdt) if (_return_drope and use_rope) else None
        dsin = torch.zeros(sin.shape, device=dev, dtype=wdt) if (_return_drope and use_rope) else None

        if T * N > 0:
            q_raw_sp = q_all[:, R:].to(wdt)
            sq = F.silu(q_raw_sp)
            uq = sq * (1.0 / sq.norm(p=2.0, dim=-1, keepdim=True).clamp_min(1e-6))
            k_raw_sp = k_all[:, R:].to(wdt)
            sk = F.silu(k_raw_sp)
            uk = sk * (1.0 / sk.norm(p=2.0, dim=-1, keepdim=True).clamp_min(1e-6))
            if use_rope:
                cs = cos.to(wdt).reshape(1, T * N, 1, hd)
                sn = sin.to(wdt).reshape(1, T * N, 1, hd)
                rq = torch.cat((uq[..., :hd] * cs - uq[..., hd:] * sn, uq[..., :hd] * sn + uq[..., hd:] * cs), dim=-1)
                rk = torch.cat((uk[..., :hd] * cs - uk[..., hd:] * sn, uk[..., :hd] * sn + uk[..., hd:] * cs), dim=-1)
            else:
                cs = sn = None
                rq, rk = uq, uk
            q_f = rq.to(gemm_dt).to(wdt).reshape(B, T, N, H, D).permute(0, 1, 3, 2, 4)
            rk_5d = rk.reshape(B, T, N, H, D).permute(0, 1, 3, 2, 4)
            vf_5d = v_all[:, R:].to(wdt).reshape(B, T, N, H, D).permute(0, 1, 3, 2, 4)
            spi_5d = sqrt_pi.to(wdt).permute(0, 1, 3, 2).unsqueeze(-1)
            k_w = (rk_5d * spi_5d).to(gemm_dt).to(wdt)
            v_w = (vf_5d * spi_5d).to(gemm_dt).to(wdt)
            G_f = torch.matmul(k_w.transpose(-1, -2), k_w).to(gemm_dt).to(wdt)
            U_f = torch.matmul(k_w.transpose(-1, -2), v_w).to(gemm_dt).to(wdt)
        else:
            q_raw_sp = k_raw_sp = uq = uk = cs = sn = q_f = rk_5d = vf_5d = spi_5d = k_w = v_w = None
            G_f = torch.zeros((B, T, H, D, D), device=dev, dtype=wdt)
            U_f = torch.zeros((B, T, H, D, D), device=dev, dtype=wdt)

        eff_has_init = has_init or (R > 0)
        s0 = eff_init.to(wdt).clone() if eff_has_init else torch.zeros((B, H, D, D), device=dev, dtype=wdt)

        nf = int(n_fwd_heads)
        if T > 0:
            af = a_t.to(wdt)
            sbf = sb_t.to(wdt)
            wf = w_t.to(wdt)
            if nf < H:
                G_in = torch.cat((G_f[:, :, :nf], G_f[:, :, nf:].flip(1)), dim=2)
                U_in = torch.cat((U_f[:, :, :nf], U_f[:, :, nf:].flip(1)), dim=2)
                a_in = torch.cat((af[:, :, :nf], af[:, :, nf:].flip(1)), dim=2)
                sb_in = torch.cat((sbf[:, :, :nf], sbf[:, :, nf:].flip(1)), dim=2)
                w_in = torch.cat((wf[:, :, :nf], wf[:, :, nf:].flip(1)), dim=2)
            else:
                G_in, U_in, a_in, sb_in, w_in = G_f, U_f, af, sbf, wf
            s_hist = [s0]
            S = s0
            s_stored = []
            for t_idx in range(T):
                S_dec = a_in[:, t_idx, :, :, None] * S
                sb_step = sb_in[:, t_idx, :, :, None]
                X = (sb_step * S_dec).to(gemm_dt).to(wdt)
                S = S_dec - sb_step * torch.matmul(G_in[:, t_idx], X) + U_in[:, t_idx] * w_in[:, t_idx, :, None, :]
                s_hist.append(S)
                s_stored.append(S.to(gemm_dt).to(wdt))
            S_scan = torch.stack(s_stored, dim=1)
            S_all_f = torch.cat((S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)), dim=2) if nf < H else S_scan
            S_final_f = S
        else:
            G_in = U_in = a_in = sb_in = w_in = s_hist = None
            S_all_f = torch.empty((B, 0, H, D, D), device=dev, dtype=wdt)
            S_final_f = s0

        if has_dy and T * N > 0:
            assert q_f is not None and vf_5d is not None and q_raw_sp is not None and uq is not None
            o_mem = torch.matmul(q_f, S_all_f)
            z_sp = o_mem + ds_f.view(1, 1, H, 1, 1) * vf_5d
            rstd_sp = torch.rsqrt(z_sp.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
            zh_sp = z_sp * rstd_sp
            dy_sp = dy_4d[:, R:].to(wdt).reshape(B, T, N, H, D).permute(0, 1, 3, 2, 4)
            d_onw = d_onw + (dy_sp * zh_sp).sum(dim=(0, 1, 2, 3))
            wdy_sp = dy_sp * onw_f
            dz_sp = (wdy_sp - zh_sp * (wdy_sp * zh_sp).mean(dim=-1, keepdim=True)) * rstd_sp
            d_ds = d_ds + (dz_sp * vf_5d).sum(dim=(0, 1, 3, 4))
            dv_all[:, R:] = (dz_sp * ds_f.view(1, 1, H, 1, 1)).permute(0, 1, 3, 2, 4).reshape(B, T * N, H, D)
            dom = dz_sp.to(bwd_gdt).to(wdt)
            dS_all = torch.matmul(q_f.transpose(-1, -2), dom).to(bwd_gdt).to(wdt)
            dq_f = torch.matmul(dom, S_all_f.transpose(-1, -2)).to(bwd_gdt).to(wdt)
            drq = dq_f.permute(0, 1, 3, 2, 4).reshape(B, T * N, H, D)
            if use_rope:
                assert cs is not None and sn is not None
                if dcos is not None and dsin is not None:
                    dcos = dcos + (drq[..., :hd] * uq[..., :hd] + drq[..., hd:] * uq[..., hd:]).sum(dim=(0, 2))
                    dsin = dsin + (-drq[..., :hd] * uq[..., hd:] + drq[..., hd:] * uq[..., :hd]).sum(dim=(0, 2))
                duq = torch.cat((drq[..., :hd] * cs + drq[..., hd:] * sn, -drq[..., :hd] * sn + drq[..., hd:] * cs), dim=-1)
            else:
                duq = drq
            dq_all[:, R:] = _silu_l2_bwd_exact(q_raw_sp, duq)
        else:
            dS_all = torch.zeros((B, T, H, D, D), device=dev, dtype=wdt)

        if has_dy and R > 0:
            qp_raw = q_all[:, :R].to(wdt)
            qp_s = F.silu(qp_raw)
            qp = (qp_s / qp_s.norm(p=2.0, dim=-1, keepdim=True).clamp_min(1e-6)).to(gemm_dt).to(wdt).permute(0, 2, 1, 3)
            vp = v_all[:, :R].to(gemm_dt).to(wdt).permute(0, 2, 1, 3)
            sf_g = S_final_f.to(gemm_dt).to(wdt)
            z_pre = torch.matmul(qp, sf_g).to(gemm_dt).to(wdt) + ds_f.view(1, H, 1, 1) * vp
            rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
            zh_pre = z_pre * rstd_pre
            dy_pre = dy_4d[:, :R].to(wdt).permute(0, 2, 1, 3)
            d_onw = d_onw + (dy_pre * zh_pre).sum(dim=(0, 1, 2))
            wdy_pre = dy_pre * onw_f
            dz_pre = (wdy_pre - zh_pre * (wdy_pre * zh_pre).mean(dim=-1, keepdim=True)) * rstd_pre
            d_ds = d_ds + (dz_pre * vp).sum(dim=(0, 2, 3))
            dv_pre_skip = (dz_pre * ds_f.view(1, H, 1, 1)).permute(0, 2, 1, 3)
            dz_pre_g = dz_pre.to(bwd_gdt).to(wdt)
            dqp = torch.matmul(dz_pre_g, sf_g.transpose(-1, -2)).permute(0, 2, 1, 3)
            dq_all[:, :R] = _silu_l2_bwd_exact(qp_raw, dqp)
            dS_fin_pre = torch.matmul(qp.transpose(-1, -2), dz_pre_g)
            dS_run = (dS_fin_pre + dS_fin_ext.to(wdt)) if has_dS_fin_ext else dS_fin_pre
        else:
            dv_pre_skip = torch.zeros((B, R, H, D), device=dev, dtype=wdt) if R > 0 else None
            dS_run = dS_fin_ext.to(wdt).clone() if has_dS_fin_ext else torch.zeros((B, H, D, D), device=dev, dtype=wdt)

        if T > 0:
            assert G_in is not None and U_in is not None and a_in is not None and sb_in is not None and w_in is not None and s_hist is not None
            dS_in = torch.cat((dS_all[:, :, :nf], dS_all[:, :, nf:].flip(1)), dim=2) if nf < H else dS_all
            dG_list, dU_list, da_list, dsb_list, dw_list = [], [], [], [], []
            for t_idx in range(T - 1, -1, -1):
                S_prev = s_hist[t_idx]
                a_st = a_in[:, t_idx]
                sb_st = sb_in[:, t_idx]
                w_st = w_in[:, t_idx]
                G_st = G_in[:, t_idx]
                U_st = U_in[:, t_idx]
                S_dec = a_st[:, :, :, None] * S_prev
                X = (sb_st[:, :, :, None] * S_dec).to(gemm_dt).to(wdt)
                GX = torch.matmul(G_st, X)

                dS_cur = dS_run + dS_in[:, t_idx]
                dU_t = (dS_cur * w_st[:, :, None, :]).to(bwd_gdt).to(wdt)
                dw_t = (dS_cur * U_st).sum(dim=-2)
                P_t = sb_st[:, :, :, None] * dS_cur
                dG_t = -torch.matmul(P_t, X.transpose(-1, -2))
                dX = -torch.matmul(G_st.transpose(-1, -2), P_t).to(bwd_gdt).to(wdt)
                dsb_t = -(dS_cur * GX).sum(dim=-1) + (dX * S_dec).sum(dim=-1)
                dS_dec = dS_cur + sb_st[:, :, :, None] * dX
                da_t = (dS_dec * S_prev).sum(dim=-1)
                dS_run = a_st[:, :, :, None] * dS_dec

                dG_list.append(dG_t)
                dU_list.append(dU_t)
                da_list.append(da_t)
                dsb_list.append(dsb_t)
                dw_list.append(dw_t)

            dG_in = torch.stack(dG_list[::-1], dim=1)
            dU_in = torch.stack(dU_list[::-1], dim=1)
            da_in = torch.stack(da_list[::-1], dim=1)
            dsb_in = torch.stack(dsb_list[::-1], dim=1)
            dw_in = torch.stack(dw_list[::-1], dim=1)
            if nf < H:
                dG_f = torch.cat((dG_in[:, :, :nf], dG_in[:, :, nf:].flip(1)), dim=2)
                dU_f = torch.cat((dU_in[:, :, :nf], dU_in[:, :, nf:].flip(1)), dim=2)
                da_f = torch.cat((da_in[:, :, :nf], da_in[:, :, nf:].flip(1)), dim=2)
                dsb_f = torch.cat((dsb_in[:, :, :nf], dsb_in[:, :, nf:].flip(1)), dim=2)
                dw_f = torch.cat((dw_in[:, :, :nf], dw_in[:, :, nf:].flip(1)), dim=2)
            else:
                dG_f, dU_f, da_f, dsb_f, dw_f = dG_in, dU_in, da_in, dsb_in, dw_in
            d_eff_init = dS_run
        else:
            dG_f = torch.zeros((B, 0, H, D, D), device=dev, dtype=wdt)
            dU_f = torch.zeros((B, 0, H, D, D), device=dev, dtype=wdt)
            da_f = torch.zeros((B, 0, H, D), device=dev, dtype=wdt)
            dsb_f = torch.zeros((B, 0, H, D), device=dev, dtype=wdt)
            dw_f = torch.zeros((B, 0, H, D), device=dev, dtype=wdt)
            d_eff_init = dS_run

        if T * N > 0:
            assert k_w is not None and v_w is not None and rk_5d is not None and vf_5d is not None and spi_5d is not None and k_raw_sp is not None and uk is not None
            dG_sym = (dG_f + dG_f.transpose(-1, -2)).to(bwd_gdt).to(wdt)
            dU_g = dU_f.to(bwd_gdt).to(wdt)
            dv_w = torch.matmul(k_w, dU_g).to(bwd_gdt).to(wdt)
            dk_w = (torch.matmul(k_w, dG_sym) + torch.matmul(v_w, dU_g.transpose(-1, -2))).to(bwd_gdt).to(wdt)
            dspi = (dv_w * vf_5d + dk_w * rk_5d).sum(dim=-1).permute(0, 1, 3, 2)
            dv_all[:, R:] = dv_all[:, R:] + (dv_w * spi_5d).permute(0, 1, 3, 2, 4).reshape(B, T * N, H, D)
            drk = (dk_w * spi_5d).permute(0, 1, 3, 2, 4).reshape(B, T * N, H, D)
            if use_rope:
                assert cs is not None and sn is not None
                if dcos is not None and dsin is not None:
                    dcos = dcos + (drk[..., :hd] * uk[..., :hd] + drk[..., hd:] * uk[..., hd:]).sum(dim=(0, 2))
                    dsin = dsin + (-drk[..., :hd] * uk[..., hd:] + drk[..., hd:] * uk[..., :hd]).sum(dim=(0, 2))
                duk = torch.cat((drk[..., :hd] * cs + drk[..., hd:] * sn, -drk[..., :hd] * sn + drk[..., hd:] * cs), dim=-1)
            else:
                duk = drk
            dk_all[:, R:] = _silu_l2_bwd_exact(k_raw_sp, duk)
        else:
            dspi = torch.zeros((B, T, N, H), device=dev, dtype=wdt)

        if R > 0:
            assert dv_pre_skip is not None
            kp_raw = k_all[:, :R].to(wdt)
            kp_s = F.silu(kp_raw)
            kp = (kp_s / kp_s.norm(p=2.0, dim=-1, keepdim=True).clamp_min(1e-6)).to(gemm_dt).to(wdt).permute(0, 2, 1, 3)
            vp = v_all[:, :R].to(gemm_dt).to(wdt).permute(0, 2, 1, 3)
            d_s_pre = d_eff_init / float(R)
            dkp = torch.matmul(vp, d_s_pre.transpose(-1, -2)).permute(0, 2, 1, 3)
            dvp = torch.matmul(kp, d_s_pre).permute(0, 2, 1, 3)
            dk_all[:, :R] = _silu_l2_bwd_exact(kp_raw, dkp)
            dv_all[:, :R] = dv_pre_skip + dvp

        d_init = d_eff_init.to(wdt).clone().contiguous() if has_init else torch.zeros((1,), device=dev, dtype=wdt)
        res = (
            dq_all.to(dtype=q_all.dtype).contiguous(),
            dk_all.to(dtype=k_all.dtype).contiguous(),
            dv_all.to(dtype=v_all.dtype).contiguous(),
            dspi.to(dtype=sqrt_pi.dtype).contiguous(),
            da_f.to(dtype=a_t.dtype).contiguous(),
            dsb_f.to(dtype=sb_t.dtype).contiguous(),
            dw_f.to(dtype=w_t.dtype).contiguous(),
            d_onw.to(dtype=o_norm_w.dtype).contiguous(),
            d_ds.to(dtype=d_skip.dtype).contiguous(),
            d_init,
        )
        if _return_drope:
            dc_out = dcos.to(dtype=cos.dtype).contiguous() if dcos is not None else torch.zeros_like(cos)
            ds_out = dsin.to(dtype=sin.dtype).contiguous() if dsin is not None else torch.zeros_like(sin)
            return res + (dc_out, ds_out)
        return res

def gdn2_wy_core_fwd(
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
    init_state, has_init: bool, R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
):
    """Forward of the GDN2 core with fused-prologue Gluon kernels (no q_f / k_w / v_w HBM materialization).

    Returns ``(out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init)`` -- the same tuple layout as
    upstream ``_gdn2_gluon_core_fwd_impl(..., cache_for_bwd=False)`` minus the three cached tensors.
    """
    import torch.nn.functional as F
    from second_opt.vos.gdn2 import (
        _dot_prec,
        _gdn2_prefix_readout_fwd_kernel,
        _gdn2_prefix_s_pre_fwd_kernel,
        _triton_dtype,
    )
    from second_opt.vos.gdn2_gluon_sm103 import gdn2_gluon_state_scan_fwd

    if WY_FWD_IMPL not in ("tma", "reg"):
        raise ValueError(f"Unknown WY_FWD_IMPL={WY_FWD_IMPL!r}; expected 'tma' or 'reg'")
    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        init_state, has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, L, H, D = _require_wy_kernel_launch(
        q_all,
        R,
        T,
        N,
        "gdn2_wy_core_fwd",
        (k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip)
        + ((cos, sin) if use_rope else ())
        + ((init_state,) if (has_init and init_state is not None) else ()),
    )
    if k_all.dtype != torch.bfloat16 or v_all.dtype != torch.bfloat16:
        raise ValueError(f"gdn2_wy_core_fwd: expected bfloat16 k_all/v_all, got {k_all.dtype}/{v_all.dtype}")
    HALF_D = D // 2
    dev = q_all.device
    gemm_dtype = torch.bfloat16
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        _ensure_cuda_ctx(dev)
        qc = _align16_4d(q_all)
        kc = _align16_4d(k_all)
        vc = _align16_4d(v_all)
        onw_f = _align16_contig(o_norm_w, torch.float32)
        ds_f = _align16_contig(d_skip, torch.float32)
        cosc = _align16_contig(cos, torch.float32)
        sinc = _align16_contig(sin, torch.float32)

        if WY_FWD_IMPL == "tma":
            G, U, rstd_k = wy_gu_prep_tma_fwd(kc, vc, sqrt_pi, cosc, sinc, R, T, N, use_rope)
        else:
            G, U, rstd_k = wy_gu_prep_fwd(kc, vc, sqrt_pi, cosc, sinc, R, T, N, use_rope)

        eff_has_init = has_init or (R > 0)
        prec = _dot_prec(gemm_dtype)
        g_dt = _triton_dtype(gemm_dtype)
        if R > 0:
            if R <= 32:
                eff_init = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
                R_PAD = 16 if R <= 16 else 32
                init_arg_k = _align16_contig(init_state, torch.float32) if has_init else eff_init
                _gdn2_prefix_s_pre_fwd_kernel[(D // 32, B * H)](
                    kc, vc, init_arg_k, eff_init,
                    kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), R,
                    H=H, D=D, R_PAD=R_PAD, BLOCK_C=32, HAS_INIT=has_init, GEMM_DT=g_dt, num_warps=4,
                )
            else:
                kp_norm = F.normalize(F.silu(kc[:, :R].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                s_pre = (
                    torch.matmul(
                        kp_norm.permute(0, 2, 1, 3).float().transpose(-1, -2),
                        vc[:, :R].permute(0, 2, 1, 3).float(),
                    )
                    / float(R)
                )
                eff_init = _align16_contig((init_state.float() + s_pre) if has_init else s_pre, torch.float32).clone()
        elif has_init:
            eff_init = _align16_contig(init_state, torch.float32).clone()
        else:
            eff_init = torch.zeros((1,), device=dev, dtype=torch.float32)

        S_all, S_final = gdn2_gluon_state_scan_fwd(
            G, U, _align16_contig(a_t, torch.float32), _align16_contig(sb_t, torch.float32),
            _align16_contig(w_t, torch.float32), eff_init if eff_has_init else None, n_fwd_heads,
        )

        out_4d = torch.empty((B, L, H, D), device=dev, dtype=gemm_dtype)
        if R > 0:
            if R <= 32:
                R_PAD = 16 if R <= 16 else 32
                _gdn2_prefix_readout_fwd_kernel[(B * H,)](
                    qc, vc, S_final, onw_f, ds_f, out_4d,
                    qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), out_4d.stride(0), R,
                    H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps, PREC=prec, GEMM_DT=g_dt, num_warps=4,
                )
            else:
                qp = F.normalize(F.silu(qc[:, :R].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                vp = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                z_pre = torch.matmul(qp, S_final.to(dtype=gemm_dtype)).to(dtype=gemm_dtype).float() + ds_f.view(1, H, 1, 1) * vp.float()
                rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                out_4d[:, :R].copy_((z_pre * rstd_pre * onw_f).to(dtype=gemm_dtype).permute(0, 2, 1, 3))

        ro_fn = wy_readout_prep_tma_fwd if WY_FWD_IMPL == "tma" else wy_readout_prep_fwd
        rstd_q, rstd_o = ro_fn(qc, vc, cosc, sinc, S_all, onw_f, ds_f, out_4d, R, T, N, use_rope, rms_norm_eps)
        return out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init


def gdn2_wy_core_bwd(
    dy_4d, dS_fin_ext, has_dS_fin_ext: bool,
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
    rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    has_init: bool, R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    has_dy: bool = True,
):
    """Backward of the GDN2 core with fused-prologue Gluon kernels (no cached q_f / k_w / o_mem needed).

    Mirrors upstream ``_gdn2_gluon_core_bwd_impl`` stage-for-stage and returns the same tuple
    ``(dq, dk, dv, dspi, da, dsb, dw, d_o_norm_w, d_d_skip, d_init)``.
    """
    import torch.nn.functional as F
    from second_opt.vos.gdn2 import (
        _dot_prec,
        _gdn2_prefix_readout_bwd_kernel,
        _gdn2_prefix_s_pre_bwd_kernel,
        _silu_l2norm_bwd_fp32,
        _triton_dtype,
    )
    from second_opt.vos.gdn2_gluon_sm103 import gdn2_gluon_state_scan_bwd

    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        eff_init if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, L, H, D = _require_wy_kernel_launch(
        q_all, R, T, N, "gdn2_wy_core_bwd", (k_all, v_all) + ((dy_4d,) if has_dy else ())
    )
    if k_all.dtype != torch.bfloat16 or v_all.dtype != torch.bfloat16:
        raise ValueError(f"gdn2_wy_core_bwd: expected bfloat16 k_all/v_all, got {k_all.dtype}/{v_all.dtype}")
    if has_dy:
        if dy_4d.shape != q_all.shape or dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
            raise ValueError(
                f"Expected floating-point dy_4d shape {tuple(q_all.shape)} on {q_all.device}, "
                f"got {tuple(dy_4d.shape)} on {dy_4d.device}"
            )
    elif dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point placeholder dy_4d on {q_all.device}")
    if has_dS_fin_ext and (
        dS_fin_ext.shape != (B, H, D, D)
        or dS_fin_ext.device != q_all.device
        or dS_fin_ext.dtype not in _VALID_FLOAT_DTYPES
    ):
        raise ValueError(f"Expected floating-point dS_fin_ext shape {(B, H, D, D)} on {q_all.device}")
    _validate_core_bwd_saved_tensors(
        q_all, rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init, has_init, R, T, N,
        require_eff_init_tensor=False,
    )

    HALF_D = D // 2
    dev = q_all.device
    gemm_dtype = torch.bfloat16
    prec = _dot_prec(gemm_dtype)
    g_dt = _triton_dtype(gemm_dtype)
    eff_has_init = has_init or (R > 0)
    with torch.cuda.device(dev), torch.amp.autocast("cuda", enabled=False):
        _ensure_cuda_ctx(dev)
        qc = _align16_4d(q_all)
        kc = _align16_4d(k_all)
        vc = _align16_4d(v_all)
        spic = _align16_contig(sqrt_pi, torch.float32)
        cosc = _align16_contig(cos, torch.float32)
        sinc = _align16_contig(sin, torch.float32)
        onw_f = _align16_contig(o_norm_w, torch.float32)
        ds_f = _align16_contig(d_skip, torch.float32)

        rstd_q_c = _align16_contig(rstd_q, torch.float32)
        rstd_k_c = _align16_contig(rstd_k, torch.float32)
        rstd_o_c = _align16_contig(rstd_o, torch.float32)
        G_c = _align16_contig(G, torch.bfloat16)
        U_c = _align16_contig(U, torch.bfloat16)
        S_all_c = _align16_contig(S_all, torch.bfloat16)
        S_final_c = _align16_contig(S_final, torch.float32)
        eff_init_c = _align16_contig(eff_init, torch.float32) if eff_has_init else None

        if has_dy:
            dy_in = dy_4d.to(dtype=torch.float32) if dy_4d.dtype == torch.float64 else dy_4d
            dyc = _align16_4d(dy_in)
            dq_all = torch.empty((B, L, H, D), device=dev, dtype=q_all.dtype)
            dv_all = torch.empty((B, L, H, D), device=dev, dtype=v_all.dtype)
            dS_all, d_o_norm_w, d_d_skip = wy_q_side_bwd(
                qc, vc, dyc, cosc, sinc, S_all_c, onw_f, ds_f, rstd_q_c, rstd_o_c, dq_all, dv_all, R, T, N, use_rope
            )

            if R > 0:
                if R <= 32:
                    R_PAD = 16 if R <= 16 else 32
                    dv_pre_skip = torch.empty((B, R, H, D), device=dev, dtype=torch.float32)
                    dS_fin_tot = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
                    dw_pre_part = torch.empty((B * H, D), device=dev, dtype=torch.float32)
                    dds_pre_part = torch.empty((B, H), device=dev, dtype=torch.float32)
                    dsf_ext_arg = _align16_contig(dS_fin_ext, torch.float32) if has_dS_fin_ext else dS_fin_tot
                    _gdn2_prefix_readout_bwd_kernel[(B * H,)](
                        qc, vc, S_final_c, onw_f, ds_f, dyc, dsf_ext_arg,
                        dq_all, dv_pre_skip, dS_fin_tot, dw_pre_part, dds_pre_part,
                        qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), dyc.stride(0), dyc.stride(1), dq_all.stride(0), R,
                        H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps,
                        HAS_DSF_EXT=has_dS_fin_ext, PREC=prec, GEMM_DT=g_dt, num_warps=4,
                    )
                    d_o_norm_w = d_o_norm_w + dw_pre_part.sum(dim=0)
                    d_d_skip = d_d_skip + dds_pre_part.sum(dim=0)
                else:
                    qp_raw = qc[:, :R].float()
                    vp_raw = vc[:, :R].to(dtype=gemm_dtype)
                    qp = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                    vp = vp_raw.permute(0, 2, 1, 3)
                    sf_g = S_final_c.to(dtype=gemm_dtype)
                    z_pre = torch.matmul(qp, sf_g).to(dtype=gemm_dtype).float() + ds_f.view(1, H, 1, 1) * vp.float()
                    rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                    zh_pre = z_pre * rstd_pre
                    dy_pre = dyc[:, :R].permute(0, 2, 1, 3).float()
                    d_o_norm_w = d_o_norm_w + (dy_pre * zh_pre).sum(dim=(0, 1, 2))
                    wdy_pre = dy_pre * onw_f
                    dz_pre = (wdy_pre - zh_pre * (wdy_pre * zh_pre).mean(dim=-1, keepdim=True)) * rstd_pre
                    d_d_skip = d_d_skip + (dz_pre * vp.float()).sum(dim=(0, 2, 3))
                    dv_pre_skip = (dz_pre * ds_f.view(1, H, 1, 1)).permute(0, 2, 1, 3)
                    dz_pre_g = dz_pre.to(dtype=gemm_dtype)
                    dqp_perm = torch.matmul(dz_pre_g.float(), sf_g.float().transpose(-1, -2))
                    dS_fin_pre = torch.matmul(qp.float().transpose(-1, -2), dz_pre_g.float())
                    dq_all[:, :R].copy_(_silu_l2norm_bwd_fp32(qp_raw, dqp_perm.permute(0, 2, 1, 3)).to(dtype=q_all.dtype))
                    dS_fin_tot = (dS_fin_pre + dS_fin_ext.float()) if has_dS_fin_ext else dS_fin_pre
                has_ds_fin_scan = True
            else:
                dv_pre_skip = None
                dS_fin_tot = _align16_contig(dS_fin_ext, torch.float32) if has_dS_fin_ext else None
                has_ds_fin_scan = has_dS_fin_ext
        else:
            dq_all = torch.zeros((B, L, H, D), device=dev, dtype=q_all.dtype)
            dv_all = torch.zeros((B, L, H, D), device=dev, dtype=v_all.dtype)
            dS_all = torch.zeros((B, T, H, D, D), device=dev, dtype=gemm_dtype)
            d_o_norm_w = torch.zeros((D,), device=dev, dtype=torch.float32)
            d_d_skip = torch.zeros((H,), device=dev, dtype=torch.float32)
            dv_pre_skip = torch.zeros((B, R, H, D), device=dev, dtype=torch.float32) if R > 0 else None
            dS_fin_tot = _align16_contig(dS_fin_ext, torch.float32) if has_dS_fin_ext else None
            has_ds_fin_scan = has_dS_fin_ext

        dG_sym, dU, da, dsb, dw, d_eff_init = gdn2_gluon_state_scan_bwd(
            G_c, U_c, _align16_contig(a_t, torch.float32), _align16_contig(sb_t, torch.float32),
            _align16_contig(w_t, torch.float32), eff_init_c, S_all_c, dS_all,
            dS_fin_tot if has_ds_fin_scan else None, n_fwd_heads,
        )
        del dS_all, dS_fin_tot

        dk_all = torch.empty((B, L, H, D), device=dev, dtype=k_all.dtype)
        dspi = wy_k_side_bwd(kc, vc, spic, cosc, sinc, rstd_k_c, dG_sym, dU, dk_all, dv_all, R, T, N, use_rope)
        del dG_sym, dU

        if R > 0:
            assert dv_pre_skip is not None
            if R <= 32:
                R_PAD = 16 if R <= 16 else 32
                _gdn2_prefix_s_pre_bwd_kernel[(B * H,)](
                    kc, vc, d_eff_init, dv_pre_skip, dk_all, dv_all,
                    kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), dk_all.stride(0), dv_all.stride(0), R,
                    H=H, HALF_D=HALF_D, R_PAD=R_PAD, GEMM_DT=g_dt, num_warps=4,
                )
            else:
                kp_raw = kc[:, :R].float()
                kp_f = F.normalize(F.silu(kp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype).permute(0, 2, 1, 3).float()
                vp_f = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3).float()
                d_s_pre = d_eff_init * (1.0 / float(R))
                dkp_perm = torch.matmul(vp_f, d_s_pre.transpose(-1, -2))
                dvp_init = torch.matmul(kp_f, d_s_pre).permute(0, 2, 1, 3)
                dk_all[:, :R].copy_(_silu_l2norm_bwd_fp32(kp_raw, dkp_perm.permute(0, 2, 1, 3)).to(dtype=k_all.dtype))
                dv_all[:, :R].copy_((dv_pre_skip + dvp_init).to(dtype=v_all.dtype))

        d_init_out = d_eff_init.clone().contiguous() if has_init else torch.zeros((1,), device=dev, dtype=torch.float32)
        return (
            dq_all,
            dk_all,
            dv_all,
            dspi.to(dtype=sqrt_pi.dtype),
            da.to(dtype=a_t.dtype),
            dsb.to(dtype=sb_t.dtype),
            dw.to(dtype=w_t.dtype),
            d_o_norm_w.to(dtype=o_norm_w.dtype),
            d_d_skip.to(dtype=d_skip.dtype),
            d_init_out,
        )


def _wy_eligible_tensors(q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, T: int, N: int) -> bool:
    B, L, H, D = q_all.shape
    return (
        is_gdn2_wy_available(q_all.device)
        and D == 128
        and B > 0
        and T > 0
        and H > 0
        and N >= 1
        and (B * T * H) <= 65535
        and ((N + 15) // 16) <= 65535
        and (B * L) <= ((1 << 31) - 1)
        and q_all.dtype == torch.bfloat16
        and k_all.dtype == torch.bfloat16
        and v_all.dtype == torch.bfloat16
    )


def _can_use_cuda_triton_fallback(
    q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, B: int, T: int, N: int, D: int
) -> bool:
    L, H = q_all.shape[1], q_all.shape[2]
    return (
        triton is not None
        and q_all.is_cuda
        and B > 0
        and T > 0
        and N > 0
        and D in (16, 32, 64, 128)
        and (B * T * H) <= 65535
        and ((N + 15) // 16) <= 65535
        and (B * L) <= ((1 << 31) - 1)
        and q_all.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and k_all.dtype == q_all.dtype
        and v_all.dtype == q_all.dtype
    )


# =====================================================================================================
# torch.library Custom Ops + FakeTensor + Autograd + AutocastCUDA/CPU (fullgraph torch.compile & opcheck)
# =====================================================================================================

def _tag_fwd_exec_dtypes(
    G: torch.Tensor,
    q_dt: torch.dtype,
    k_dt: torch.dtype,
    v_dt: torch.dtype,
    ac_dt: torch.dtype | None = None,
) -> None:
    try:
        G._gdn2_wy_exec_qkv_dt = (q_dt, k_dt, v_dt)  # type: ignore[attr-defined]
        if ac_dt is not None:
            G._gdn2_wy_from_autocast = ac_dt  # type: ignore[attr-defined]
    except Exception:
        pass


@torch.library.custom_op("gb300_lab::gdn2_wy_core_fwd", mutates_args=())
def gdn2_wy_core_fwd_op(
    q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
    sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
    o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    init_state: torch.Tensor, has_init: bool,
    R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        init_state if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, _L, _H, D = q_all.shape
    if _wy_eligible_tensors(q_all, k_all, v_all, T, N):
        out = gdn2_wy_core_fwd(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            init_state if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
        _tag_fwd_exec_dtypes(out[4], q_all.dtype, k_all.dtype, v_all.dtype)
        return out
    if _can_use_cuda_triton_fallback(q_all, k_all, v_all, B, T, N, D):
        from second_opt.vos.gdn2 import _gdn2_core_fwd_impl, _gdn2_core_w6_fwd_impl

        fn = _gdn2_core_w6_fwd_impl if D == 128 else _gdn2_core_fwd_impl
        with torch.cuda.device(q_all.device), torch.amp.autocast("cuda", enabled=False):
            qm = _materialize_neg_conj(q_all)
            km = _materialize_neg_conj(k_all)
            vm = _materialize_neg_conj(v_all)
            spim = _materialize_neg_conj(sqrt_pi)
            am = _materialize_neg_conj(a_t)
            sbm = _materialize_neg_conj(sb_t)
            wm = _materialize_neg_conj(w_t)
            onwm = _materialize_neg_conj(o_norm_w)
            dsm = _materialize_neg_conj(d_skip)
            cosm = _materialize_neg_conj(cos)
            sinm = _materialize_neg_conj(sin)
            initm = _materialize_neg_conj(init_state) if has_init else init_state
            res = list(
                fn(
                    qm, km, vm, spim, am, sbm, wm, onwm, dsm, cosm, sinm,
                    initm, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                )
            )
            res[1] = res[1].clone().contiguous()
            res[8] = res[8].clone().contiguous()
            out_fb = tuple(t.contiguous() for t in res)
            _tag_fwd_exec_dtypes(out_fb[4], q_all.dtype, k_all.dtype, v_all.dtype)
            return out_fb  # type: ignore[return-value]
    out_py = _gdn2_core_pytorch_fwd_impl(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        init_state if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    )
    _tag_fwd_exec_dtypes(out_py[4], q_all.dtype, k_all.dtype, v_all.dtype)
    return out_py


@gdn2_wy_core_fwd_op.register_fake
def _gdn2_wy_core_fwd_fake(
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
):
    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        init_state if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, L, H, D = q_all.shape
    dev = q_all.device
    dt = _resolve_gemm_dtype(q_all)
    sdt = _stat_dtype(q_all)
    eff_has_init = has_init or (R > 0)
    out_fk = (
        torch.empty((B, L, H, D), device=dev, dtype=dt),
        torch.empty((B, H, D, D), device=dev, dtype=sdt),
        torch.empty((B * T * N, H), device=dev, dtype=sdt),
        torch.empty((B * T * N, H), device=dev, dtype=sdt),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B * T * N, H), device=dev, dtype=sdt),
        torch.empty((B, H, D, D), device=dev, dtype=sdt) if eff_has_init else torch.empty((1,), device=dev, dtype=sdt),
    )
    _tag_fwd_exec_dtypes(out_fk[4], q_all.dtype, k_all.dtype, v_all.dtype)
    return out_fk


@torch.library.custom_op("gb300_lab::gdn2_wy_core_bwd", mutates_args=())
def gdn2_wy_core_bwd_op(
    dy_4d: torch.Tensor, dS_fin_ext: torch.Tensor, has_dS_fin_ext: bool,
    q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
    sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
    o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor, G: torch.Tensor, U: torch.Tensor,
    S_all: torch.Tensor, S_final: torch.Tensor, rstd_o: torch.Tensor, eff_init: torch.Tensor,
    has_init: bool, R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    has_dy: bool = True,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        eff_init if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, _L, H, D = q_all.shape
    if has_dy:
        if dy_4d.shape != q_all.shape or dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
            raise ValueError(f"Expected floating-point dy_4d shape {tuple(q_all.shape)} on {q_all.device}")
    elif dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point placeholder dy_4d on {q_all.device}")
    if has_dS_fin_ext and (
        dS_fin_ext.shape != (B, H, D, D)
        or dS_fin_ext.device != q_all.device
        or dS_fin_ext.dtype not in _VALID_FLOAT_DTYPES
    ):
        raise ValueError(f"Expected floating-point dS_fin_ext shape {(B, H, D, D)} on {q_all.device}")
    _validate_core_bwd_saved_tensors(
        q_all, rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init, has_init, R, T, N
    )
    if _wy_eligible_tensors(q_all, k_all, v_all, T, N) and G.dtype == torch.bfloat16:
        return gdn2_wy_core_bwd(
            dy_4d, dS_fin_ext, has_dS_fin_ext,
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            has_dy=has_dy,
        )
    if (
        has_dy
        and _can_use_cuda_triton_fallback(q_all, k_all, v_all, B, T, N, D)
        and G.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        import torch.nn.functional as F
        from second_opt.vos.gdn2 import _gdn2_core_bwd_impl, _gdn2_core_w6_bwd_impl, _silu_l2norm_bwd_fp32

        fn = _gdn2_core_w6_bwd_impl if D == 128 else _gdn2_core_bwd_impl
        eff_has_init = has_init or (R > 0)
        with torch.cuda.device(q_all.device), torch.amp.autocast("cuda", enabled=False):
            qm = _materialize_neg_conj(q_all)
            km = _materialize_neg_conj(k_all)
            vm = _materialize_neg_conj(v_all)
            spim = _materialize_neg_conj(sqrt_pi)
            am = _materialize_neg_conj(a_t)
            sbm = _materialize_neg_conj(sb_t)
            wm = _materialize_neg_conj(w_t)
            onwm = _materialize_neg_conj(o_norm_w)
            dsm = _materialize_neg_conj(d_skip)
            cosm = _materialize_neg_conj(cos)
            sinm = _materialize_neg_conj(sin)
            dy_fb = _align16_contig(dy_4d, torch.float32 if dy_4d.dtype == torch.float64 else None)
            if R <= 32:
                dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = fn(
                    dy_fb,
                    _align16_contig(dS_fin_ext) if has_dS_fin_ext else dS_fin_ext,
                    has_dS_fin_ext,
                    qm, km, vm, spim, am, sbm, wm, onwm, dsm, cosm, sinm,
                    _align16_contig(rstd_q),
                    _align16_contig(rstd_k),
                    _align16_contig(G),
                    _align16_contig(U),
                    _align16_contig(S_all),
                    _align16_contig(S_final),
                    _align16_contig(rstd_o),
                    _align16_contig(eff_init) if eff_has_init else eff_init,
                    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                )
            else:
                g_dt = G.dtype
                sf_c = _align16_contig(S_final, torch.float32)
                ei_c = _align16_contig(eff_init, torch.float32)
                onw_f = onwm.float()
                ds_f = dsm.float()
                qp_raw = qm[:, :R].float()
                vp_raw = vm[:, :R].to(dtype=g_dt)
                qp = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=g_dt).permute(0, 2, 1, 3)
                vp = vp_raw.permute(0, 2, 1, 3)
                sf_g = sf_c.to(dtype=g_dt)
                z_pre = torch.matmul(qp, sf_g).float() + ds_f.view(1, H, 1, 1) * vp.float()
                rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                zh_pre = z_pre * rstd_pre
                dy_pre = dy_fb[:, :R].permute(0, 2, 1, 3).float()
                dw_pre = (dy_pre * zh_pre).sum(dim=(0, 1, 2))
                wdy_pre = dy_pre * onw_f
                dz_pre = (wdy_pre - zh_pre * (wdy_pre * zh_pre).mean(dim=-1, keepdim=True)) * rstd_pre
                dds_pre = (dz_pre * vp.float()).sum(dim=(0, 2, 3))
                dv_pre_skip = (dz_pre * ds_f.view(1, H, 1, 1)).permute(0, 2, 1, 3)
                dz_pre_g = dz_pre.to(dtype=g_dt)
                dqp_perm = torch.matmul(dz_pre_g.float(), sf_g.float().transpose(-1, -2))
                dS_fin_pre = torch.matmul(qp.float().transpose(-1, -2), dz_pre_g.float())
                dq_pre = _silu_l2norm_bwd_fp32(qp_raw, dqp_perm.permute(0, 2, 1, 3)).to(dtype=q_all.dtype)
                dS_fin_tot = _align16_contig(
                    (dS_fin_pre + dS_fin_ext.float()) if has_dS_fin_ext else dS_fin_pre, torch.float32
                )
                dq_sp, dk_sp, dv_sp, dspi, da, dsb, dw, donw_sp, dds_sp, d_eff_init = fn(
                    _align16_contig(dy_fb[:, R:]),
                    dS_fin_tot,
                    True,
                    qm[:, R:], km[:, R:], vm[:, R:],
                    spim, am, sbm, wm, onwm, dsm, cosm, sinm,
                    _align16_contig(rstd_q),
                    _align16_contig(rstd_k),
                    _align16_contig(G),
                    _align16_contig(U),
                    _align16_contig(S_all),
                    sf_c,
                    _align16_contig(rstd_o),
                    ei_c,
                    True, 0, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                )
                kp_raw = km[:, :R].float()
                kp_f = F.normalize(F.silu(kp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=g_dt).permute(0, 2, 1, 3).float()
                vp_f = vm[:, :R].to(dtype=g_dt).permute(0, 2, 1, 3).float()
                d_s_pre = d_eff_init.float() * (1.0 / float(R))
                dkp_perm = torch.matmul(vp_f, d_s_pre.transpose(-1, -2))
                dvp_init = torch.matmul(kp_f, d_s_pre).permute(0, 2, 1, 3)
                dk_pre = _silu_l2norm_bwd_fp32(kp_raw, dkp_perm.permute(0, 2, 1, 3)).to(dtype=k_all.dtype)
                dv_pre = (dv_pre_skip + dvp_init).to(dtype=v_all.dtype)
                dq = torch.cat((dq_pre, dq_sp), dim=1)
                dk = torch.cat((dk_pre, dk_sp), dim=1)
                dv = torch.cat((dv_pre, dv_sp), dim=1)
                donw = donw_sp.float() + dw_pre
                dds = dds_sp.float() + dds_pre
                d_init = d_eff_init if has_init else torch.zeros((1,), device=q_all.device, dtype=torch.float32)
            return (
                dq.contiguous(),
                dk.contiguous(),
                dv.contiguous(),
                dspi.to(dtype=sqrt_pi.dtype).contiguous(),
                da.to(dtype=a_t.dtype).contiguous(),
                dsb.to(dtype=sb_t.dtype).contiguous(),
                dw.to(dtype=w_t.dtype).contiguous(),
                donw.to(dtype=o_norm_w.dtype).contiguous(),
                dds.to(dtype=d_skip.dtype).contiguous(),
                d_init.clone().contiguous(),
            )
    return _gdn2_core_pytorch_bwd_impl(  # type: ignore[return-value]
        dy_4d, dS_fin_ext, has_dS_fin_ext,
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        gemm_dt_override=G.dtype,
        has_dy=has_dy,
    )


@gdn2_wy_core_bwd_op.register_fake
def _gdn2_wy_core_bwd_fake(
    dy_4d, dS_fin_ext, has_dS_fin_ext, q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t,
    o_norm_w, d_skip, cos, sin, rstd_q, rstd_k, G, U, S_all, S_final,
    rstd_o, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    has_dy=True,
):
    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        eff_init if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, _L, H, D = q_all.shape
    if has_dy:
        if dy_4d.shape != q_all.shape or dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
            raise ValueError(f"Expected floating-point dy_4d shape {tuple(q_all.shape)} on {q_all.device}")
    elif dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point placeholder dy_4d on {q_all.device}")
    if has_dS_fin_ext and (
        dS_fin_ext.shape != (B, H, D, D)
        or dS_fin_ext.device != q_all.device
        or dS_fin_ext.dtype not in _VALID_FLOAT_DTYPES
    ):
        raise ValueError(f"Expected floating-point dS_fin_ext shape {(B, H, D, D)} on {q_all.device}")
    _validate_core_bwd_saved_tensors(
        q_all, rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init, has_init, R, T, N
    )
    dev = q_all.device
    sdt = _stat_dtype(q_all)
    return (
        torch.empty(q_all.shape, device=dev, dtype=q_all.dtype),
        torch.empty(k_all.shape, device=dev, dtype=k_all.dtype),
        torch.empty(v_all.shape, device=dev, dtype=v_all.dtype),
        torch.empty((B, T, N, H), device=dev, dtype=sqrt_pi.dtype),
        torch.empty((B, T, H, D), device=dev, dtype=a_t.dtype),
        torch.empty((B, T, H, D), device=dev, dtype=sb_t.dtype),
        torch.empty((B, T, H, D), device=dev, dtype=w_t.dtype),
        torch.empty(o_norm_w.shape, device=dev, dtype=o_norm_w.dtype),
        torch.empty(d_skip.shape, device=dev, dtype=d_skip.dtype),
        torch.empty((B, H, D, D), device=dev, dtype=sdt) if has_init else torch.empty((1,), device=dev, dtype=sdt),
    )


@torch.library.custom_op("gb300_lab::gdn2_wy_core_drope_bwd", mutates_args=())
def gdn2_wy_core_drope_bwd_op(
    dy_4d: torch.Tensor, dS_fin_ext: torch.Tensor, has_dS_fin_ext: bool,
    q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
    sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
    o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    G: torch.Tensor, eff_init: torch.Tensor,
    has_init: bool, R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    has_dy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        eff_init if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, _L, H, D = q_all.shape
    if has_dy:
        if dy_4d.shape != q_all.shape or dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
            raise ValueError(f"Expected floating-point dy_4d shape {tuple(q_all.shape)} on {q_all.device}")
    elif dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point placeholder dy_4d on {q_all.device}")
    if has_dS_fin_ext and (
        dS_fin_ext.shape != (B, H, D, D)
        or dS_fin_ext.device != q_all.device
        or dS_fin_ext.dtype not in _VALID_FLOAT_DTYPES
    ):
        raise ValueError(f"Expected floating-point dS_fin_ext shape {(B, H, D, D)} on {q_all.device}")
    if G.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point G, got {G.dtype}")
    dcos, dsin = _gdn2_core_pytorch_bwd_impl(
        dy_4d, dS_fin_ext, has_dS_fin_ext,
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        gemm_dt_override=G.dtype, has_dy=has_dy, _return_drope=True,
    )[-2:]
    return dcos.clone().contiguous(), dsin.clone().contiguous()


@gdn2_wy_core_drope_bwd_op.register_fake
def _gdn2_wy_core_drope_bwd_fake(
    dy_4d, dS_fin_ext, has_dS_fin_ext,
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
    G, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    has_dy=True,
):
    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        eff_init if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope,
    )
    B, _L, H, D = q_all.shape
    if has_dy:
        if dy_4d.shape != q_all.shape or dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
            raise ValueError(f"Expected floating-point dy_4d shape {tuple(q_all.shape)} on {q_all.device}")
    elif dy_4d.device != q_all.device or dy_4d.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point placeholder dy_4d on {q_all.device}")
    if has_dS_fin_ext and (
        dS_fin_ext.shape != (B, H, D, D)
        or dS_fin_ext.device != q_all.device
        or dS_fin_ext.dtype not in _VALID_FLOAT_DTYPES
    ):
        raise ValueError(f"Expected floating-point dS_fin_ext shape {(B, H, D, D)} on {q_all.device}")
    if G.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point G, got {G.dtype}")
    return (
        torch.empty(cos.shape, device=cos.device, dtype=cos.dtype),
        torch.empty(sin.shape, device=sin.device, dtype=sin.dtype),
    )


def _wy_core_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state, has_init, R, T, N, nf, ur, eps = inputs
    _out, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = output
    ctx.mark_non_differentiable(rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    )
    ctx.meta = (has_init, R, T, N, nf, ur, eps, init_state.dtype)


def _wy_core_op_bwd(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None, *_unused: Any):
    if dy_4d is None and dS_fin is None:
        return (None,) * 19
    (
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    ) = ctx.saved_tensors
    has_init, R, T, N, nf, ur, eps, init_dt = ctx.meta
    has_dy = dy_4d is not None
    dy_arg = dy_4d if has_dy else torch.empty((1,), device=q_all.device, dtype=G.dtype)
    has_dsf = dS_fin is not None
    dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=_stat_dtype(q_all))
    need_dc = bool(ur and ctx.needs_input_grad[9])
    need_ds = bool(ur and ctx.needs_input_grad[10])
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = gdn2_wy_core_bwd_op(
            dy_arg, dsf_arg, has_dsf,
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, nf, ur, eps,
            has_dy=has_dy,
        )
        if need_dc or need_ds:
            dcos, dsin = gdn2_wy_core_drope_bwd_op(
                dy_arg, dsf_arg, has_dsf,
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                G, eff_init, has_init, R, T, N, nf, ur, eps,
                has_dy=has_dy,
            )
        else:
            dcos = dsin = None
    return (
        dq if has_dy else None,
        dk,
        dv,
        dspi,
        da,
        dsb,
        dw,
        donw if has_dy else None,
        dds if has_dy else None,
        dcos if need_dc else None,
        dsin if need_ds else None,
        d_init.to(dtype=init_dt) if has_init else None,
        None, None, None, None, None, None, None,
    )


gdn2_wy_core_fwd_op.register_autograd(_wy_core_op_bwd, setup_context=_wy_core_setup_ctx)


def _validate_autocast_bwd_dtypes(dy_4d, has_dy: bool, dS_fin_ext, has_dS_fin_ext: bool, q_all, k_all, v_all, G) -> None:
    for t in (q_all, k_all, v_all, G):
        if t.dtype not in _VALID_FLOAT_DTYPES:
            raise ValueError(f"Expected floating-point tensor, got {t.dtype}")
    if has_dy and dy_4d.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point dy_4d, got {dy_4d.dtype}")
    if has_dS_fin_ext and dS_fin_ext.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Expected floating-point dS_fin_ext, got {dS_fin_ext.dtype}")


def _cast_ac_in(t: torch.Tensor, on_dev: bool, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (on_dev and t.dtype in _AUTOCAST_ELIGIBLE and t.dtype != dt) else t


def _resolve_bwd_autocast_inputs(
    dy_4d: torch.Tensor,
    has_dy: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    G: torch.Tensor,
    dev_type: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    exec_dts = getattr(G, "_gdn2_wy_exec_qkv_dt", None)
    ac_fwd_dt = getattr(G, "_gdn2_wy_from_autocast", None)
    on_q = q_all.device.type == dev_type
    on_k = k_all.device.type == dev_type
    on_v = v_all.device.type == dev_type
    on_dy = bool(has_dy) and dy_4d.device.type == dev_type
    eff_ac_dt = ac_fwd_dt if ac_fwd_dt is not None else (G.dtype if G.dtype in (torch.float16, torch.bfloat16) else None)
    dy_c = _cast_ac_in(dy_4d, on_dy, eff_ac_dt) if eff_ac_dt is not None else dy_4d
    if exec_dts is None:
        if G.dtype in (torch.float16, torch.bfloat16) and q_all.dtype != G.dtype:
            ac_dt = G.dtype
            return (
                _cast_ac_in(q_all, on_q, ac_dt),
                _cast_ac_in(k_all, on_k, ac_dt),
                _cast_ac_in(v_all, on_v, ac_dt),
                dy_c,
            )
        return q_all, k_all, v_all, dy_c
    qd, kd, vd = exec_dts
    q_c = _cast_ac_in(q_all, on_q, qd)
    k_c = _cast_ac_in(k_all, on_k, kd)
    v_c = _cast_ac_in(v_all, on_v, vd)
    return q_c, k_c, v_c, dy_c


def _gdn2_wy_core_fwd_autocast_cuda(
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
):
    dt = torch.get_autocast_dtype("cuda")
    q_c = _cast_ac_in(q_all, q_all.is_cuda, dt)
    k_c = _cast_ac_in(k_all, k_all.is_cuda, dt)
    v_c = _cast_ac_in(v_all, v_all.is_cuda, dt)
    with torch.amp.autocast("cuda", enabled=False):
        res = gdn2_wy_core_fwd_op(
            q_c, k_c, v_c, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
    _tag_fwd_exec_dtypes(res[4], q_c.dtype, k_c.dtype, v_c.dtype, ac_dt=dt)
    return res


def _gdn2_wy_core_bwd_autocast_cuda(
    dy_4d, dS_fin_ext, has_dS_fin_ext,
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
    rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    has_dy=True,
):
    _validate_autocast_bwd_dtypes(dy_4d, bool(has_dy), dS_fin_ext, bool(has_dS_fin_ext), q_all, k_all, v_all, G)
    q_c, k_c, v_c, dy_c = _resolve_bwd_autocast_inputs(dy_4d, bool(has_dy), q_all, k_all, v_all, G, "cuda")
    with torch.amp.autocast("cuda", enabled=False):
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = gdn2_wy_core_bwd_op(
            dy_c, dS_fin_ext, has_dS_fin_ext,
            q_c, k_c, v_c, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            has_dy=has_dy,
        )
    return (
        dq if dq.dtype == q_all.dtype else dq.to(dtype=q_all.dtype),
        dk if dk.dtype == k_all.dtype else dk.to(dtype=k_all.dtype),
        dv if dv.dtype == v_all.dtype else dv.to(dtype=v_all.dtype),
        dspi if dspi.dtype == sqrt_pi.dtype else dspi.to(dtype=sqrt_pi.dtype),
        da if da.dtype == a_t.dtype else da.to(dtype=a_t.dtype),
        dsb if dsb.dtype == sb_t.dtype else dsb.to(dtype=sb_t.dtype),
        dw if dw.dtype == w_t.dtype else dw.to(dtype=w_t.dtype),
        donw if donw.dtype == o_norm_w.dtype else donw.to(dtype=o_norm_w.dtype),
        dds if dds.dtype == d_skip.dtype else dds.to(dtype=d_skip.dtype),
        d_init,
    )


def _gdn2_wy_core_drope_bwd_autocast_cuda(
    dy_4d, dS_fin_ext, has_dS_fin_ext,
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
    G, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    has_dy=True,
):
    _validate_autocast_bwd_dtypes(dy_4d, bool(has_dy), dS_fin_ext, bool(has_dS_fin_ext), q_all, k_all, v_all, G)
    q_c, k_c, v_c, dy_c = _resolve_bwd_autocast_inputs(dy_4d, bool(has_dy), q_all, k_all, v_all, G, "cuda")
    with torch.amp.autocast("cuda", enabled=False):
        dcos, dsin = gdn2_wy_core_drope_bwd_op(
            dy_c, dS_fin_ext, has_dS_fin_ext,
            q_c, k_c, v_c, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            G, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            has_dy=has_dy,
        )
    return (
        dcos if dcos.dtype == cos.dtype else dcos.to(dtype=cos.dtype),
        dsin if dsin.dtype == sin.dtype else dsin.to(dtype=sin.dtype),
    )


def _gdn2_wy_core_fwd_autocast_cpu(
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
):
    dt = torch.get_autocast_dtype("cpu")
    q_c = _cast_ac_in(q_all, q_all.device.type == "cpu", dt)
    k_c = _cast_ac_in(k_all, k_all.device.type == "cpu", dt)
    v_c = _cast_ac_in(v_all, v_all.device.type == "cpu", dt)
    with torch.amp.autocast("cpu", enabled=False):
        res = gdn2_wy_core_fwd_op(
            q_c, k_c, v_c, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
    _tag_fwd_exec_dtypes(res[4], q_c.dtype, k_c.dtype, v_c.dtype, ac_dt=dt)
    return res


def _gdn2_wy_core_bwd_autocast_cpu(
    dy_4d, dS_fin_ext, has_dS_fin_ext,
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
    rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    has_dy=True,
):
    _validate_autocast_bwd_dtypes(dy_4d, bool(has_dy), dS_fin_ext, bool(has_dS_fin_ext), q_all, k_all, v_all, G)
    q_c, k_c, v_c, dy_c = _resolve_bwd_autocast_inputs(dy_4d, bool(has_dy), q_all, k_all, v_all, G, "cpu")
    with torch.amp.autocast("cpu", enabled=False):
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = gdn2_wy_core_bwd_op(
            dy_c, dS_fin_ext, has_dS_fin_ext,
            q_c, k_c, v_c, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            has_dy=has_dy,
        )
    return (
        dq if dq.dtype == q_all.dtype else dq.to(dtype=q_all.dtype),
        dk if dk.dtype == k_all.dtype else dk.to(dtype=k_all.dtype),
        dv if dv.dtype == v_all.dtype else dv.to(dtype=v_all.dtype),
        dspi if dspi.dtype == sqrt_pi.dtype else dspi.to(dtype=sqrt_pi.dtype),
        da if da.dtype == a_t.dtype else da.to(dtype=a_t.dtype),
        dsb if dsb.dtype == sb_t.dtype else dsb.to(dtype=sb_t.dtype),
        dw if dw.dtype == w_t.dtype else dw.to(dtype=w_t.dtype),
        donw if donw.dtype == o_norm_w.dtype else donw.to(dtype=o_norm_w.dtype),
        dds if dds.dtype == d_skip.dtype else dds.to(dtype=d_skip.dtype),
        d_init,
    )


def _gdn2_wy_core_drope_bwd_autocast_cpu(
    dy_4d, dS_fin_ext, has_dS_fin_ext,
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
    G, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    has_dy=True,
):
    _validate_autocast_bwd_dtypes(dy_4d, bool(has_dy), dS_fin_ext, bool(has_dS_fin_ext), q_all, k_all, v_all, G)
    q_c, k_c, v_c, dy_c = _resolve_bwd_autocast_inputs(dy_4d, bool(has_dy), q_all, k_all, v_all, G, "cpu")
    with torch.amp.autocast("cpu", enabled=False):
        dcos, dsin = gdn2_wy_core_drope_bwd_op(
            dy_c, dS_fin_ext, has_dS_fin_ext,
            q_c, k_c, v_c, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            G, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            has_dy=has_dy,
        )
    return (
        dcos if dcos.dtype == cos.dtype else dcos.to(dtype=cos.dtype),
        dsin if dsin.dtype == sin.dtype else dsin.to(dtype=sin.dtype),
    )


_WY_IMPL_LIB = torch.library.Library("gb300_lab", "IMPL")
_WY_IMPL_LIB.impl("gdn2_wy_core_fwd", _gdn2_wy_core_fwd_autocast_cuda, "AutocastCUDA")
_WY_IMPL_LIB.impl("gdn2_wy_core_bwd", _gdn2_wy_core_bwd_autocast_cuda, "AutocastCUDA")
_WY_IMPL_LIB.impl("gdn2_wy_core_drope_bwd", _gdn2_wy_core_drope_bwd_autocast_cuda, "AutocastCUDA")
_WY_IMPL_LIB.impl("gdn2_wy_core_fwd", _gdn2_wy_core_fwd_autocast_cpu, "AutocastCPU")
_WY_IMPL_LIB.impl("gdn2_wy_core_bwd", _gdn2_wy_core_bwd_autocast_cpu, "AutocastCPU")
_WY_IMPL_LIB.impl("gdn2_wy_core_drope_bwd", _gdn2_wy_core_drope_bwd_autocast_cpu, "AutocastCPU")


class _GDN2WyCoreFn(torch.autograd.Function):
    """Fast eager autograd wrapper: fused-prologue forward + backward, saving only per-row/per-frame stats
    (rstd_q/k/o, G, U, S_all, S_final, eff_init) -- never q_f / k_w / v_w / o_mem."""

    @staticmethod
    def forward(
        ctx, q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        init_state, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    ):
        out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = gdn2_wy_core_fwd(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            init_state if has_init else None, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        )
        ctx.meta = (has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps, init_state.dtype)
        return out_4d, S_final

    @staticmethod
    def backward(ctx, dy_4d, dS_fin):
        if dy_4d is None and dS_fin is None:
            return (None,) * 19
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps, init_dt = ctx.meta
        (
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        ) = ctx.saved_tensors
        has_dy = dy_4d is not None
        dy_arg = dy_4d if has_dy else torch.empty((1,), device=q_all.device, dtype=G.dtype)
        has_dsf = dS_fin is not None
        dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
            dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = gdn2_wy_core_bwd(
                dy_arg, dsf_arg, has_dsf,
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                has_dy=has_dy,
            )
        need_dc = bool(use_rope and ctx.needs_input_grad[9])
        need_ds = bool(use_rope and ctx.needs_input_grad[10])
        if need_dc or need_ds:
            dcos, dsin = _gdn2_core_pytorch_bwd_impl(
                dy_arg, dsf_arg, has_dsf,
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                gemm_dt_override=G.dtype, has_dy=has_dy, _return_drope=True,
            )[-2:]
        else:
            dcos = dsin = None
        return (
            dq if has_dy else None,
            dk,
            dv,
            dspi,
            da,
            dsb,
            dw,
            donw if has_dy else None,
            dds if has_dy else None,
            dcos if need_dc else None,
            dsin if need_ds else None,
            d_init.to(dtype=init_dt) if has_init else None,
            None, None, None, None, None, None, None,
        )


def can_use_gdn2_wy(q_all: torch.Tensor, N: int, *, T: int | None = None, allow_compiling: bool = False) -> bool:
    if not is_gdn2_wy_available(q_all.device):
        return False
    if not allow_compiling and torch.compiler.is_compiling():
        return False
    if q_all.ndim != 4 or q_all.shape[-1] != 128 or N < 1 or q_all.shape[0] < 1 or q_all.shape[2] < 1:
        return False
    B, L, H, _D = q_all.shape
    if T is not None:
        if T < 1 or L < T * N:
            return False
        t_est = T
    else:
        if L < N:
            return False
        t_est = L // N
    if (B * t_est * H) > 65535 or ((N + 15) // 16) > 65535 or (B * L) > ((1 << 31) - 1):
        return False
    if q_all.is_cuda and torch.is_autocast_enabled("cuda"):
        return bool(q_all.dtype in _AUTOCAST_ELIGIBLE and torch.get_autocast_dtype("cuda") == torch.bfloat16)
    return q_all.dtype == torch.bfloat16


def gdn2_wy_core(
    q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
    sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
    o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    init_state: torch.Tensor | None,
    *,
    R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool = True, rms_norm_eps: float = 1e-6,
    cache_fwd_intermediates: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for upstream ``gdn2_gluon_core`` (same signature & outputs; never caches q_f/k_w/o_mem).

    Supports eager execution, CPU/FP64 reference execution, ``torch.amp.autocast("cuda" / "cpu")``, and
    ``torch.compile(..., fullgraph=True)``.
    """
    del cache_fwd_intermediates  # WY core never caches q_f / k_w / o_mem across fwd -> bwd
    has_init = init_state is not None
    init_arg = init_state if has_init else q_all.new_empty((1,), dtype=_stat_dtype(q_all))
    _validate_core_fwd_inputs(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        init_state, bool(has_init), int(R), int(T), int(N), int(n_fwd_heads), bool(use_rope),
    )
    if (
        not _is_fake_or_compiling(q_all, k_all, v_all)
        and not (q_all.is_cuda and torch.is_autocast_enabled("cuda"))
        and _wy_eligible_tensors(q_all, k_all, v_all, T, N)
    ):
        return _GDN2WyCoreFn.apply(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            init_arg, bool(has_init), int(R), int(T), int(N), int(n_fwd_heads), bool(use_rope), float(rms_norm_eps),
        )
    out = gdn2_wy_core_fwd_op(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        init_arg, bool(has_init), int(R), int(T), int(N), int(n_fwd_heads), bool(use_rope), float(rms_norm_eps),
    )
    return out[0], out[1]


# =====================================================================================================
# Composable, Picklable, Identity-Checked Module Patcher (`FrameChunkGatedDeltaNet2`)
# =====================================================================================================

class GDN2WyPatchReport:
    def __init__(
        self,
        patched_modules: int = 0,
        skipped_already_patched: int = 0,
        skipped_m3_modules: int = 0,
        skipped_non_d128_modules: int = 0,
        skipped_foreign_post_qkv: int = 0,
    ) -> None:
        self.patched_modules = int(patched_modules)
        self.skipped_already_patched = int(skipped_already_patched)
        self.skipped_m3_modules = int(skipped_m3_modules)
        self.skipped_non_d128_modules = int(skipped_non_d128_modules)
        self.skipped_foreign_post_qkv = int(skipped_foreign_post_qkv)

    @property
    def patched_gdn2_modules(self) -> int:
        return self.patched_modules

    def __repr__(self) -> str:
        return (
            f"GDN2WyPatchReport(patched_modules={self.patched_modules}, "
            f"skipped_already_patched={self.skipped_already_patched}, "
            f"skipped_m3_modules={self.skipped_m3_modules}, "
            f"skipped_non_d128_modules={self.skipped_non_d128_modules}, "
            f"skipped_foreign_post_qkv={self.skipped_foreign_post_qkv})"
        )


def _call_wo(wo: Any, o_flat: torch.Tensor, wo_fn: Any) -> torch.Tensor:
    if wo_fn is not None:
        return wo_fn(o_flat)
    ov = getattr(wo, "_wave7_nvfp4_override", None)
    if ov is None or getattr(wo, "_wave7_wo_hooked", False):
        return wo(o_flat)
    has_hooks = bool(
        getattr(wo, "_forward_hooks", None)
        or getattr(wo, "_forward_pre_hooks", None)
        or getattr(wo, "_backward_hooks", None)
        or getattr(wo, "_backward_pre_hooks", None)
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_backward_pre_hooks
        or torch.nn.modules.module._global_backward_hooks
    )
    if not has_hooks:
        return ov(o_flat)
    had_fwd = "forward" in wo.__dict__
    prev_fwd = wo.__dict__.get("forward")
    wo.__dict__["forward"] = ov
    try:
        return wo(o_flat)
    finally:
        if had_fwd:
            wo.__dict__["forward"] = prev_fwd
        else:
            wo.__dict__.pop("forward", None)


def _wy_forward_from_qkv(
    self: Any,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int],
    is_5d: bool,
    n_prefix_tokens: int = 0,
    frame_vis: torch.Tensor | None = None,
    occ_logit: torch.Tensor | None = None,
    occ_logit_mid: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    return_state: bool = False,
    wo_fn: Any = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Top-level picklable ``FrameChunkGatedDeltaNet2._forward_from_qkv`` routing D=128 core through ``gdn2_wy_core``."""
    import contextlib
    import torch.nn.functional as F
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
    N = H_sp * W_sp
    R = int(n_prefix_tokens)
    H = self.n_heads
    D = self.head_dim
    compiling = _is_fake_or_compiling(x_flat, q_flat, k_flat, v_flat)
    same_dev = (
        x_flat.device == q_flat.device
        and k_flat.device == q_flat.device
        and v_flat.device == q_flat.device
    )
    same_dev_dt = same_dev and k_flat.dtype == q_flat.dtype and v_flat.dtype == q_flat.dtype
    valid_dts = (
        x_flat.dtype in _VALID_FLOAT_DTYPES
        and q_flat.dtype in _VALID_FLOAT_DTYPES
        and k_flat.dtype in _VALID_FLOAT_DTYPES
        and v_flat.dtype in _VALID_FLOAT_DTYPES
    )
    pool_overflow = R > 0 and (((R + T * N + 31) // 32) > 65535 or B > 65535 or (B * T) > 65535)

    if (
        self.backend == "pytorch"
        and (not getattr(self, "use_m3", False))
        and same_dev_dt
        and valid_dts
        and B > 0
        and T > 0
        and N > 0
        and R >= 0
        and L == R + T * N
        and (
            wo_fn is not None
            or self.wo is None
            or getattr(self.wo, "_wave7_nvfp4_override", None) is None
            or getattr(self.wo, "_wave7_wo_hooked", False)
        )
    ):
        cls_fn = getattr(type(self), "_forward_from_qkv", FrameChunkGatedDeltaNet2._forward_from_qkv)
        return cls_fn(
            self,
            x_flat if x_flat.is_contiguous() else x_flat.contiguous(),
            q_flat if q_flat.is_contiguous() else q_flat.contiguous(),
            k_flat if k_flat.is_contiguous() else k_flat.contiguous(),
            v_flat if v_flat.is_contiguous() else v_flat.contiguous(),
            B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
            frame_vis=frame_vis, occ_logit=occ_logit, occ_logit_mid=occ_logit_mid,
            init_state=init_state, return_state=return_state, wo_fn=wo_fn,
        )

    can_fast = (
        same_dev_dt
        and (not getattr(self, "use_m3", False))
        and (self.backend != "pytorch")
        and getattr(_gdn2, "_HAS_TRITON", False)
        and q_flat.is_cuda
        and q_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and D == 128
        and T > 0
        and N > 0
        and B > 0
        and H <= 65535
        and (B * T) <= ((1 << 31) - 1)
        and (B * L) <= ((1 << 31) - 1)
    )
    if (
        not can_fast
        and same_dev
        and valid_dts
        and (not getattr(self, "use_m3", False))
        and (D == 128 or (pool_overflow and D > 0 and (D % 2 == 0)))
        and B >= 0
        and T >= 0
        and N >= 0
        and R >= 0
        and L == R + T * N
    ):
        C_in = x_flat.shape[-1]
        eff_occ_logit = occ_logit if occ_logit is not None else occ_logit_mid
        x_sp = (x_flat[:, R:] if R > 0 else x_flat).reshape(B, T, N, C_in)
        x_pool = (x_sp.float().mean(dim=2).to(dtype=x_flat.dtype)) if N > 0 else x_sp.sum(dim=2)
        raw_g = self.gate_up(F.silu(self.gate_down(x_pool)))
        pin_t0 = bool(self.pin_t0_vis and T > 0)
        if frame_vis is not None:
            vis_raw = frame_vis.float().reshape(B, T).clamp(0.0, 1.0)
        else:
            vis_raw = torch.sigmoid(self.vis_proj(x_pool).reshape(B, T).float())
        if pin_t0 and T > 0:
            if T > 1:
                vis_f = torch.cat([torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32), vis_raw[:, 1:]], dim=1)
            else:
                vis_f = torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32) + 0.0 * vis_raw
        else:
            vis_f = vis_raw
        rg_f = raw_g.reshape(B, T, H, 3, D).float()
        a_t = torch.sigmoid(rg_f[:, :, :, 0, :])
        sb_t = vis_f.reshape(B, T, 1, 1) * torch.sqrt(2.0 * torch.sigmoid(rg_f[:, :, :, 1, :]))
        w_t = vis_f.reshape(B, T, 1, 1) * torch.sigmoid(rg_f[:, :, :, 2, :])
        if T > 0:
            a_t, sb_t, w_t, _ = self._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)
        elif self.use_occ_freeze and torch.is_grad_enabled():
            assert self.occ_freeze_scale is not None and self.occ_freeze_bias is not None
            a_t = a_t + 0.0 * (self.occ_freeze_scale.float() + self.occ_freeze_bias.float())
        sal_all = self.salience_proj(x_flat)
        sal_sp = (sal_all[:, R:] if R > 0 else sal_all).reshape(B, T, N, H).float()
        sqrt_pi = torch.sqrt(torch.softmax(sal_sp, dim=2).clamp_min(1e-12)) if N > 0 else (0.0 * sal_sp)
        q_all = q_flat.reshape(B, L, H, D)
        k_all = k_flat.reshape(B, L, H, D)
        v_all = v_flat.reshape(B, L, H, D)
        use_rope_deg = bool(self.use_2d_rope)
        if use_rope_deg:
            if T > 0 and N > 0:
                cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
            else:
                cos = torch.empty((0, D // 2), device=x_flat.device, dtype=torch.float32)
                sin = torch.empty((0, D // 2), device=x_flat.device, dtype=torch.float32)
        else:
            cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)
        nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H
        if self.backend == "pytorch":
            out_4d, S_final = _gdn2_core_pytorch_fwd_impl(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                cos, sin, init_state, init_state is not None,
                R, T, N, nf, use_rope_deg, float(self.rms_norm_eps),
            )[:2]
        elif compiling:
            has_init = init_state is not None
            init_arg = init_state if has_init else q_all.new_empty((1,), dtype=_stat_dtype(q_all))
            out_4d, S_final = gdn2_wy_core_fwd_op(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                cos, sin, init_arg, has_init, R, T, N, nf, use_rope_deg, float(self.rms_norm_eps),
            )[:2]
        else:
            out_4d, S_final = gdn2_wy_core(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                cos, sin, init_state,
                R=R, T=T, N=N, n_fwd_heads=nf,
                use_rope=use_rope_deg, rms_norm_eps=float(self.rms_norm_eps),
            )
        o_flat = out_4d.reshape(B, L, self.d_attn)
        out = _call_wo(self.wo, o_flat, wo_fn) if self.wo is not None else o_flat
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.reshape(B, T, H_sp, W_sp, out_dim)
        if return_state:
            return out, S_final
        return out

    if not can_fast:
        cls_fn = getattr(type(self), "_forward_from_qkv", FrameChunkGatedDeltaNet2._forward_from_qkv)
        if pool_overflow and not compiling and getattr(self, "backend", None) != "pytorch":
            prev_be = self.backend
            self.backend = "pytorch"
            try:
                return cls_fn(
                    self, x_flat, q_flat, k_flat, v_flat,
                    B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
                    frame_vis=frame_vis, occ_logit=occ_logit, occ_logit_mid=occ_logit_mid,
                    init_state=init_state, return_state=return_state, wo_fn=wo_fn,
                )
            finally:
                self.backend = prev_be
        return cls_fn(
            self, x_flat, q_flat, k_flat, v_flat,
            B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
            frame_vis=frame_vis, occ_logit=occ_logit, occ_logit_mid=occ_logit_mid,
            init_state=init_state, return_state=return_state, wo_fn=wo_fn,
        )

    dev_ctx = torch.cuda.device(x_flat.device) if (x_flat.is_cuda and torch.cuda.is_available()) else contextlib.nullcontext()
    with dev_ctx:
        C_in = x_flat.shape[-1]
        eff_occ_logit = occ_logit if occ_logit is not None else occ_logit_mid

        if R > 0:
            can_triton_pool = not pool_overflow
            if can_triton_pool:
                x_pool = (
                    _gdn2._gdn2_x_pool_fwd_op(x_flat, R, T, N)
                    if compiling
                    else _gdn2._GDN2XPoolFn.apply(x_flat, R, T, N)
                )
            else:
                x_pool = x_flat[:, R:].reshape(B, T, N, C_in).float().mean(dim=2).to(dtype=x_flat.dtype)
        else:
            x_pool = x_flat.reshape(B, T, N, C_in).mean(dim=2)

        raw_g = self.gate_up(F.silu(self.gate_down(x_pool)))
        pin_t0 = bool(self.pin_t0_vis and T > 0)
        if pin_t0 and T == 1:
            vis_in = torch.ones((B, 1), device=x_flat.device, dtype=torch.float32)
            if frame_vis is None and torch.is_grad_enabled():
                vis_in = vis_in + 0.0 * self.vis_proj(x_pool).reshape(B, 1).float()
            vis_is_logit = False
        elif frame_vis is not None:
            vis_in = frame_vis.reshape(B, T)
            vis_is_logit = False
        else:
            vis_in = self.vis_proj(x_pool).reshape(B, T)
            vis_is_logit = True

        if compiling:
            a_t, sb_t, w_t = _gdn2._gdn2_gate_vis_fwd_op(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
        else:
            a_t, sb_t, w_t = _gdn2._GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
        a_t, sb_t, w_t, _ = self._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)

        sal_all = self.salience_proj(x_flat)
        sqrt_pi = (
            _gdn2._gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N)
            if compiling
            else _gdn2._GDN2SalSqrtPiFn.apply(sal_all, R, T, N)
        )

        q_all = q_flat.reshape(B, L, H, D)
        k_all = k_flat.reshape(B, L, H, D)
        v_all = v_flat.reshape(B, L, H, D)
        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H
        if compiling:
            has_init = init_state is not None
            init_arg = init_state.float() if has_init else torch.empty((1,), device=x_flat.device, dtype=torch.float32)
            out_4d, S_final = gdn2_wy_core_fwd_op(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
            )[:2]
        else:
            out_4d, S_final = gdn2_wy_core(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                cos, sin, init_state,
                R=R, T=T, N=N, n_fwd_heads=nf,
                use_rope=bool(self.use_2d_rope), rms_norm_eps=float(self.rms_norm_eps),
            )

        o_flat = out_4d.reshape(B, L, self.d_attn)
        out = _call_wo(self.wo, o_flat, wo_fn) if self.wo is not None else o_flat
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.reshape(B, T, H_sp, W_sp, out_dim)
        if return_state:
            return out, S_final
        return out


_UPSTREAM_W6_OP_CACHE: list[Any] = []


def _get_upstream_w6_op() -> Any:
    if _UPSTREAM_W6_OP_CACHE:
        return _UPSTREAM_W6_OP_CACHE[0]
    from second_opt.vos import gdn2 as _gdn2

    cur = _gdn2._gdn2_core_w6_fwd_op
    while isinstance(cur, _WyCompiledCoreFwdShim):
        cur = cur._orig_op
    _UPSTREAM_W6_OP_CACHE.append(cur)
    return cur


class _WyGluonModuleShim:
    """Per-install picklable proxy for ``second_opt.vos.gdn2._GDN2_GLUON_SM103_MOD`` (global mode)."""

    def __init__(self, orig_mod: Any = None) -> None:
        self._orig_mod = orig_mod
        self._active = True

    def _fallback_mod(self) -> Any:
        orig = self.__dict__.get("_orig_mod")
        if isinstance(orig, types.ModuleType):
            return orig
        from second_opt.vos import gdn2_gluon_sm103 as _ggm

        return _ggm

    def is_gdn2_gluon_sm103_available(self, device: torch.device | None = None) -> bool:
        if not self._active:
            return self._fallback_mod().is_gdn2_gluon_sm103_available(device)
        return is_gdn2_wy_available(device)

    def _can_use_gluon_gdn2_core(self, q_all: torch.Tensor, N: int, D: int) -> bool:
        if not self._active:
            return self._fallback_mod()._can_use_gluon_gdn2_core(q_all, N, D)
        return D == 128 and can_use_gdn2_wy(q_all, N, allow_compiling=False)

    def gdn2_gluon_core(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._active:
            return self._fallback_mod().gdn2_gluon_core(*args, **kwargs)
        return gdn2_wy_core(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._fallback_mod(), name)

    def __getstate__(self) -> tuple[str, Any, bool]:
        if isinstance(self._orig_mod, types.ModuleType):
            return ("module", self._orig_mod.__name__, bool(self._active))
        return ("obj", self._orig_mod, bool(self._active))

    def __setstate__(self, state: tuple[str, Any, bool]) -> None:
        import importlib

        kind, val, active = state
        self._orig_mod = importlib.import_module(val) if kind == "module" else val
        self._active = bool(active)


def _find_module_attr_for_obj(target: Any) -> tuple[str, str] | None:
    for mname, mod in list(sys.modules.items()):
        if not isinstance(mod, types.ModuleType):
            continue
        for attr, val in list(getattr(mod, "__dict__", {}).items()):
            if val is target:
                return (mname, attr)
    return None


class _WyCompiledCoreFwdShim(CustomOpDef):
    """Per-install picklable, Dynamo-traceable proxy for ``second_opt.vos.gdn2._gdn2_core_w6_fwd_op`` (global mode)."""

    def __init__(self, orig_op: Any) -> None:
        self._orig_op = orig_op
        self._active = True

    def __call__(
        self,
        q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
        sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
        o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        init_state: torch.Tensor, has_init: bool,
        R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    ):
        if self._active and q_all.ndim == 4 and q_all.shape[-1] == 128 and q_all.is_cuda:
            return gdn2_wy_core_fwd_op(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                init_state, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            )
        return self._orig_op(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            init_state, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )

    @property
    def _qualname(self) -> str:
        return self._orig_op._qualname

    def __repr__(self) -> str:
        return repr(self._orig_op)

    def set_kernel_enabled(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_op.set_kernel_enabled(*args, **kwargs)

    def register_kernel(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_op.register_kernel(*args, **kwargs)

    def register_fake(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_op.register_fake(*args, **kwargs)

    def register_effect(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_op.register_effect(*args, **kwargs)

    def register_torch_dispatch(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_op.register_torch_dispatch(*args, **kwargs)

    def register_autograd(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_op.register_autograd(*args, **kwargs)

    def register_vmap(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_op.register_vmap(*args, **kwargs)

    def register_autocast(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_op.register_autocast(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        orig = self.__dict__.get("_orig_op")
        if orig is None:
            raise AttributeError(name)
        return getattr(orig, name)

    def __getstate__(self) -> tuple[str, Any, bool]:
        orig = self._orig_op
        active = bool(self._active)
        if orig is _get_upstream_w6_op():
            return ("upstream_w6_op", None, active)
        if isinstance(orig, CustomOpDef):
            loc = _find_module_attr_for_obj(orig)
            if loc is not None:
                return ("mod_attr", loc, active)
            qname = getattr(orig, "_qualname", None)
            if isinstance(qname, str):
                return ("qualname", qname, active)
        return ("obj", orig, active)

    def __setstate__(self, state: tuple[str, Any, bool]) -> None:
        import importlib

        kind, val, active = state
        if kind == "upstream_w6_op":
            orig = _get_upstream_w6_op()
        elif kind == "mod_attr":
            mname, attr = val
            orig = getattr(importlib.import_module(mname), attr)
        elif kind == "qualname":
            orig = _torch_custom_ops._maybe_get_opdef(val)
            if orig is None:
                raise RuntimeError(f"Unable to resolve CustomOpDef {val!r} on unpickle")
        else:
            orig = val
        self._orig_op = orig
        self._active = bool(active)


_GLOBAL_SHIMS: list[Any] = []
_GLOBAL_PATCH_EXPLICIT: bool = False
_GLOBAL_PATCH_MODEL_REFS: list[weakref.ref[Any]] = []
_REPLICA_BOUNDS_BY_OWNER: dict[int, list[weakref.ref[Any]]] = {}
_WY_META = (
    "_gdn2_wy_patched",
    "_gdn2_wy_patched_globals",
    "_gdn2_wy_prev_post_qkv",
    "_gdn2_wy_prev_replicate",
    "_gdn2_wy_prev_wave7",
    "_gdn2_wy_prev_flags",
    "_gdn2_wy_bound",
    "_gdn2_wy_bounds",
    "_gdn2_wy_rep",
)


def _rebind_bound_callable(fn_obj: Any, old_mod: Any, new_mod: Any) -> Any:
    if fn_obj is None:
        return None
    if isinstance(fn_obj, types.MethodType) and fn_obj.__self__ is old_mod:
        return types.MethodType(fn_obj.__func__, new_mod)
    if isinstance(fn_obj, _BoundWyPostQKV) and fn_obj.__self__ is old_mod:
        rb = _BoundWyPostQKV(new_mod, _rebind_bound_callable(fn_obj._prev_pq, old_mod, new_mod))
        rb._active = fn_obj._active
        return rb
    if isinstance(fn_obj, _BoundWyReplicate) and fn_obj.__self__ is old_mod:
        rr = _BoundWyReplicate(new_mod, _rebind_bound_callable(fn_obj._prev_rep, old_mod, new_mod))
        rr._active = fn_obj._active
        return rr
    if type(fn_obj).__name__ == "_W7Bound":
        inst = getattr(fn_obj, "inst", getattr(fn_obj, "__self__", None))
        raw_fn = getattr(fn_obj, "fn", getattr(fn_obj, "__func__", None))
        if inst is old_mod and raw_fn is not None:
            try:
                return type(fn_obj)(raw_fn, new_mod)
            except Exception:
                return types.MethodType(raw_fn, new_mod)
    return fn_obj


class _BoundWyPostQKV:
    """Picklable, deepcopy-safe, disarmable bound callable for ``FrameChunkGatedDeltaNet2._forward_from_qkv``."""

    def __init__(self, mod: Any, prev_pq: Any = None) -> None:
        self.__self__ = mod
        self.__func__ = _wy_forward_from_qkv
        self._prev_pq = prev_pq
        self._active = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self._active:
            if self._prev_pq is not None:
                return self._prev_pq(*args, **kwargs)
            from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

            cls_fn = getattr(type(self.__self__), "_forward_from_qkv", FrameChunkGatedDeltaNet2._forward_from_qkv)
            return cls_fn(self.__self__, *args, **kwargs)
        return _wy_forward_from_qkv(self.__self__, *args, **kwargs)


class _BoundWyReplicate:
    """Picklable, deepcopy-safe bound ``_replicate_for_data_parallel`` rebinding ``_BoundWyPostQKV`` per replica."""

    def __init__(self, mod: Any, prev_rep: Any = None) -> None:
        self.__self__ = mod
        self._prev_rep = prev_rep
        self._active = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        mod = self.__self__
        if self._prev_rep is not None:
            replica = self._prev_rep(*args, **kwargs)
        else:
            cls_rep = getattr(type(mod), "_replicate_for_data_parallel", torch.nn.Module._replicate_for_data_parallel)
            replica = cls_rep(mod, *args, **kwargs)
        if not self._active:
            return replica
        wrefs = [r for r in _REPLICA_BOUNDS_BY_OWNER.get(id(mod), ()) if r() is not None]
        cur_pq = replica.__dict__.get("_forward_from_qkv")
        if isinstance(cur_pq, _BoundWyPostQKV) and cur_pq.__self__ is mod:
            reb_prev = _rebind_bound_callable(cur_pq._prev_pq, mod, replica)
            reb_b = _BoundWyPostQKV(replica, reb_prev)
            reb_b._active = cur_pq._active
            replica._forward_from_qkv = reb_b
            replica._gdn2_wy_bound = reb_b
            replica._gdn2_wy_bounds = [reb_b]
            replica._gdn2_wy_prev_post_qkv = reb_prev
            wrefs.append(weakref.ref(reb_b))
        elif isinstance(cur_pq, types.MethodType) and cur_pq.__func__ is _wy_forward_from_qkv and cur_pq.__self__ is mod:
            replica._forward_from_qkv = types.MethodType(_wy_forward_from_qkv, replica)
        w6_saved = replica.__dict__.get("_orig_gdn2_wave6_post_qkv")
        if isinstance(w6_saved, _BoundWyPostQKV) and w6_saved.__self__ is mod:
            reb_w6 = _rebind_bound_callable(w6_saved, mod, replica)
            replica._orig_gdn2_wave6_post_qkv = reb_w6
            if isinstance(reb_w6, _BoundWyPostQKV):
                wrefs.append(weakref.ref(reb_w6))
        reb_prev_rep = _rebind_bound_callable(self._prev_rep, mod, replica)
        reb_rep = _BoundWyReplicate(replica, reb_prev_rep)
        reb_rep._active = self._active
        replica._gdn2_wy_prev_replicate = reb_prev_rep
        replica._gdn2_wy_rep = reb_rep
        replica._replicate_for_data_parallel = reb_rep
        wrefs.append(weakref.ref(reb_rep))
        _REPLICA_BOUNDS_BY_OWNER[id(mod)] = wrefs
        return replica


def _is_our_post_qkv(obj: Any) -> bool:
    return isinstance(obj, (_BoundWyPostQKV, types.MethodType)) and getattr(obj, "__func__", None) is _wy_forward_from_qkv


def _is_wave7_post_qkv(obj: Any) -> bool:
    if obj is None:
        return False
    return (
        type(obj).__name__ == "_W7Bound"
        or getattr(obj, "__name__", "") == "_wave7_gdn2_post_qkv"
        or getattr(getattr(obj, "__func__", None), "__name__", "") == "_wave7_gdn2_post_qkv"
    )


def _reaches_target(obj: Any, targets: tuple[Any, ...], depth: int = 0) -> bool:
    if obj is None or depth > 6:
        return False
    if isinstance(obj, _BoundWyPostQKV):
        if obj._active and (_BoundWyPostQKV in targets or _wy_forward_from_qkv in targets or obj in targets):
            return True
        return _reaches_target(obj._prev_pq, targets, depth + 1)
    if isinstance(obj, _BoundWyReplicate):
        if obj._active and (_BoundWyReplicate in targets or obj in targets):
            return True
        return _reaches_target(obj._prev_rep, targets, depth + 1)
    if isinstance(obj, _WyGluonModuleShim):
        if obj._active and (_WyGluonModuleShim in targets or obj in targets):
            return True
        return _reaches_target(obj._orig_mod, targets, depth + 1)
    if isinstance(obj, _WyCompiledCoreFwdShim):
        if obj._active and (_WyCompiledCoreFwdShim in targets or obj in targets):
            return True
        return _reaches_target(obj._orig_op, targets, depth + 1)
    for tgt in targets:
        if obj is tgt or (isinstance(tgt, type) and isinstance(obj, tgt) and getattr(obj, "_active", True)):
            return True
    if _is_our_post_qkv(obj) and getattr(obj, "_active", True) and _wy_forward_from_qkv in targets:
        return True
    for nxt in (getattr(obj, "__wrapped__", None), getattr(obj, "__func__", None)):
        if nxt is not None and nxt is not obj and _reaches_target(nxt, targets, depth + 1):
            return True
    for cell in getattr(obj, "__closure__", None) or ():
        try:
            if _reaches_target(cell.cell_contents, targets, depth + 1):
                return True
        except ValueError:
            continue
    return False


def _is_known_module_wrapper(mod: torch.nn.Module) -> bool:
    if isinstance(mod, (torch.nn.parallel.DistributedDataParallel, torch.nn.DataParallel)):
        return True
    fsdp_mod = sys.modules.get("torch.distributed.fsdp")
    fsdp_cls = getattr(fsdp_mod, "FullyShardedDataParallel", None) if fsdp_mod is not None else None
    if fsdp_cls is not None and isinstance(mod, fsdp_cls):
        return True
    return (
        type(mod).__name__ == "FullyShardedDataParallel"
        and type(mod).__module__.startswith("torch.distributed.fsdp")
        and isinstance(getattr(mod, "module", None), torch.nn.Module)
    )


def _is_optimized_module_wrapper(mod: torch.nn.Module) -> bool:
    return (
        type(mod).__name__ == "OptimizedModule"
        and type(mod).__module__.startswith("torch._dynamo")
        and isinstance(getattr(mod, "_orig_mod", None), torch.nn.Module)
    )


def _unwrap_wrapper_root(mod: torch.nn.Module) -> torch.nn.Module:
    seen_ids: set[int] = set()
    while id(mod) not in seen_ids:
        seen_ids.add(id(mod))
        if _is_known_module_wrapper(mod) and isinstance(getattr(mod, "module", None), torch.nn.Module):
            mod = mod.module
        elif _is_optimized_module_wrapper(mod):
            mod = mod._orig_mod
        else:
            break
    return mod


def _unwrap_orig(mod: torch.nn.Module) -> torch.nn.Module:
    return _unwrap_wrapper_root(mod)


def _iter_modules_by_id(root: torch.nn.Module) -> list[torch.nn.Module]:
    out: list[torch.nn.Module] = []
    visited: set[int] = set()
    stack: list[torch.nn.Module] = [root]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in visited:
            continue
        visited.add(cid)
        out.append(cur)
        children = getattr(cur, "_modules", None)
        if isinstance(children, dict):
            vals = [c for c in children.values() if isinstance(c, torch.nn.Module)]
            stack.extend(reversed(vals))
    return out


def _prune_global_owner_refs(exclude: torch.nn.Module | None = None) -> list[weakref.ref[Any]]:
    global _GLOBAL_PATCH_MODEL_REFS
    alive: list[weakref.ref[Any]] = []
    for ref in _GLOBAL_PATCH_MODEL_REFS:
        obj = ref()
        if obj is not None and obj is not exclude:
            alive.append(ref)
    _GLOBAL_PATCH_MODEL_REFS = alive
    return alive


def _add_global_owner_ref(mod: torch.nn.Module) -> None:
    alive = _prune_global_owner_refs(exclude=mod)
    alive.append(weakref.ref(mod))


def patch_gdn2_gluon_wy(
    model: torch.nn.Module | None = None,
    *,
    override_foreign: bool = False,
    patch_globals: bool = False,
) -> GDN2WyPatchReport:
    """Route ``FrameChunkGatedDeltaNet2`` through the fused-prologue Gluon WY core (zero cached q_f/k_w/o_mem).

    - When ``model`` is provided (recommended): installs a picklable, ``copy.deepcopy``-safe per-module
      ``_forward_from_qkv`` method on each eligible ``FrameChunkGatedDeltaNet2`` (``head_dim == 128``,
      ``use_m3 == False``), skipping foreign hooks by default (``override_foreign=False``), with zero global
      cross-model side effects and 100% ``state_dict()`` / ``nn.Parameter`` / ``occ_logit`` / ``wo_fn`` /
      Wave-7 ``_wave7_nvfp4_override`` / ``torch.compile(fullgraph=True)`` preservation.
    - When ``model is None`` (or ``patch_globals=True``): installs the global ``_GDN2_GLUON_SM103_MOD`` +
      ``_gdn2_core_w6_fwd_op`` shims on ``second_opt.vos.gdn2``.
    """
    global _GLOBAL_PATCH_EXPLICIT
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError(f"patch_gdn2_gluon_wy expected nn.Module or None, got {type(model).__name__}")
    raw: torch.nn.Module | None = _unwrap_wrapper_root(model) if model is not None else None
    walked_mods: list[torch.nn.Module] = _iter_modules_by_id(raw) if raw is not None else []

    report = GDN2WyPatchReport()
    patch_plan: list[tuple[torch.nn.Module, Any, bool]] = []
    already_patched_list: list[torch.nn.Module] = []
    if raw is not None:
        seen: set[int] = set()
        for mod in walked_mods:
            orig = _unwrap_orig(mod)
            oid = id(orig)
            if oid in seen or not isinstance(orig, FrameChunkGatedDeltaNet2):
                continue
            seen.add(oid)
            if getattr(orig, "use_m3", False):
                report.skipped_m3_modules += 1
                continue
            if orig.head_dim != 128:
                report.skipped_non_d128_modules += 1
                continue
            cur_pq = orig.__dict__.get("_forward_from_qkv")
            while isinstance(cur_pq, _BoundWyPostQKV) and not cur_pq._active:
                cur_pq = cur_pq._prev_pq
            already_wy = bool(getattr(orig, "_gdn2_wy_patched", False))
            if already_wy and _is_our_post_qkv(cur_pq) and getattr(cur_pq, "_active", True):
                already_patched_list.append(orig)
                report.skipped_already_patched += 1
                continue
            cls_pq = getattr(type(orig), "_forward_from_qkv", FrameChunkGatedDeltaNet2._forward_from_qkv)
            has_cls_foreign = cls_pq is not FrameChunkGatedDeltaNet2._forward_from_qkv
            if (cur_pq is not None or has_cls_foreign) and not override_foreign:
                report.skipped_foreign_post_qkv += 1
                continue
            patch_plan.append((orig, cur_pq, already_wy))

    if model is None or patch_globals:
        _get_upstream_w6_op()
        cur_mod = _gdn2._GDN2_GLUON_SM103_MOD
        while isinstance(cur_mod, _WyGluonModuleShim) and not cur_mod._active:
            cur_mod = cur_mod._orig_mod
        if not (isinstance(cur_mod, _WyGluonModuleShim) and cur_mod._active):
            mod_shim = _WyGluonModuleShim(cur_mod)
            _GLOBAL_SHIMS.append(mod_shim)
            _gdn2._GDN2_GLUON_SM103_MOD = mod_shim

        cur_op = _gdn2._gdn2_core_w6_fwd_op
        while isinstance(cur_op, _WyCompiledCoreFwdShim) and not cur_op._active:
            cur_op = cur_op._orig_op
        if not (isinstance(cur_op, _WyCompiledCoreFwdShim) and cur_op._active):
            op_shim = _WyCompiledCoreFwdShim(cur_op)
            _GLOBAL_SHIMS.append(op_shim)
            _gdn2._gdn2_core_w6_fwd_op = op_shim

        if raw is None:
            _GLOBAL_PATCH_EXPLICIT = True
            _prune_global_owner_refs()
        else:
            raw._gdn2_wy_patched_globals = True  # type: ignore[attr-defined]
            _add_global_owner_ref(raw)

    if raw is None:
        return report

    if patch_globals:
        for orig in already_patched_list:
            orig._gdn2_wy_patched_globals = True  # type: ignore[attr-defined]

    for orig, cur_pq, already_wy in patch_plan:
        if not already_wy:
            orig._gdn2_wy_prev_flags = (  # type: ignore[attr-defined]
                bool(getattr(orig, "cache_fwd_intermediates", True)),
                "_gdn2_fast_patched" in orig.__dict__,
                orig.__dict__.get("_gdn2_fast_patched", False),
                bool(getattr(orig, "_gdn2_core_wave6_patched", False)),
            )
            bounds_list: list[_BoundWyPostQKV] = []
        else:
            bounds_list = list(orig.__dict__.get("_gdn2_wy_bounds") or ())
            old_b = orig.__dict__.get("_gdn2_wy_bound")
            if isinstance(old_b, _BoundWyPostQKV) and old_b not in bounds_list:
                bounds_list.append(old_b)
            for b in bounds_list:
                b._active = False
        prev_is_w7 = _is_wave7_post_qkv(cur_pq)
        orig._gdn2_wy_prev_wave7 = (  # type: ignore[attr-defined]
            prev_is_w7,
            orig.__dict__.get("_orig_wave7_gdn2_post_qkv") if prev_is_w7 else None,
        )
        cur_rep = orig.__dict__.get("_replicate_for_data_parallel")
        while isinstance(cur_rep, _BoundWyReplicate) and not cur_rep._active:
            cur_rep = cur_rep._prev_rep
        old_rep = orig.__dict__.get("_gdn2_wy_rep")
        if isinstance(old_rep, _BoundWyReplicate):
            old_rep._active = False
        orig._gdn2_wy_prev_replicate = cur_rep  # type: ignore[attr-defined]
        rep_bound = _BoundWyReplicate(orig, cur_rep)
        orig._gdn2_wy_rep = rep_bound  # type: ignore[attr-defined]
        orig._replicate_for_data_parallel = rep_bound  # type: ignore[method-assign]
        orig._gdn2_wy_prev_post_qkv = cur_pq  # type: ignore[attr-defined]
        orig._gdn2_wy_patched = True  # type: ignore[attr-defined]
        if patch_globals:
            orig._gdn2_wy_patched_globals = True  # type: ignore[attr-defined]
        orig._gdn2_fast_patched = True  # type: ignore[attr-defined]
        orig.cache_fwd_intermediates = False
        bound = _BoundWyPostQKV(orig, cur_pq)
        bounds_list.append(bound)
        orig._gdn2_wy_bound = bound  # type: ignore[attr-defined]
        orig._gdn2_wy_bounds = bounds_list  # type: ignore[attr-defined]
        orig._forward_from_qkv = bound  # type: ignore[method-assign]
        report.patched_modules += 1
    return report


def unpatch_gdn2_gluon_wy(model: torch.nn.Module | None = None, *, restore_globals: bool | None = None) -> int:
    """Identity-checked restore of ``patch_gdn2_gluon_wy``. Pre-validates before mutating any state."""
    global _GLOBAL_PATCH_EXPLICIT
    from second_opt.vos import gdn2 as _gdn2
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    raw: torch.nn.Module | None = _unwrap_wrapper_root(model) if model is not None else None
    targets: list[torch.nn.Module] = []
    if raw is not None:
        seen: set[int] = set()
        for mod in _iter_modules_by_id(raw):
            orig = _unwrap_orig(mod)
            if id(orig) in seen or not isinstance(orig, FrameChunkGatedDeltaNet2):
                continue
            seen.add(id(orig))
            if getattr(orig, "_gdn2_wy_patched", False):
                targets.append(orig)

    had_pg = False
    if raw is not None:
        owns_global_ref = any(r() is raw for r in _GLOBAL_PATCH_MODEL_REFS)
        had_pg = (
            owns_global_ref
            or bool(raw.__dict__.get("_gdn2_wy_patched_globals", False))
            or any(bool(t.__dict__.get("_gdn2_wy_patched_globals", False)) for t in targets)
        )
    if restore_globals is not None:
        do_globals = bool(restore_globals)
    elif raw is None:
        do_globals = True
    elif had_pg:
        rem_live = [r for r in _GLOBAL_PATCH_MODEL_REFS if r() is not None and r() is not raw]
        do_globals = (not _GLOBAL_PATCH_EXPLICIT) and (not rem_live)
    else:
        do_globals = False

    if do_globals:
        cur_mod = _gdn2._GDN2_GLUON_SM103_MOD
        if not isinstance(cur_mod, _WyGluonModuleShim) and _reaches_target(cur_mod, (_WyGluonModuleShim,)):
            raise RuntimeError("Refusing to unpatch _GDN2_GLUON_SM103_MOD: outer wrapper still chains to _WY_SHIM")
        cur_op = _gdn2._gdn2_core_w6_fwd_op
        if not isinstance(cur_op, _WyCompiledCoreFwdShim) and _reaches_target(cur_op, (_WyCompiledCoreFwdShim,)):
            raise RuntimeError("Refusing to unpatch _gdn2_core_w6_fwd_op: outer wrapper still chains to WY shim")

    for orig in targets:
        cur = orig.__dict__.get("_forward_from_qkv")
        cur_rep = orig.__dict__.get("_replicate_for_data_parallel")
        flags_chk = getattr(orig, "_gdn2_wy_prev_flags", (True, False, False, False))
        had_w6_chk = flags_chk[3] if len(flags_chk) > 3 else False
        w6_after_chk = (not had_w6_chk) and bool(getattr(orig, "_gdn2_core_wave6_patched", False))
        w6_spliced_chk = w6_after_chk and _is_our_post_qkv(orig.__dict__.get("_orig_gdn2_wave6_post_qkv"))
        skip_keys = ("_forward_from_qkv", "_replicate_for_data_parallel") + _WY_META + (
            ("_orig_gdn2_wave6_post_qkv",) if w6_spliced_chk else ()
        )
        holders = [
            k
            for k, v in orig.__dict__.items()
            if k not in skip_keys and _reaches_target(v, (_wy_forward_from_qkv, _BoundWyReplicate))
        ]
        cur_fn_name = getattr(getattr(cur, "__func__", cur), "__name__", "")
        cur_is_w6 = w6_spliced_chk and cur_fn_name in ("_bound_post_qkv", "_gdn2_wave6_post_qkv")
        rep_wrapped = (
            cur_rep is not None
            and not isinstance(cur_rep, _BoundWyReplicate)
            and _reaches_target(cur_rep, (_BoundWyReplicate,))
        )
        if holders or rep_wrapped or (
            cur is not None and not _is_our_post_qkv(cur) and not cur_is_w6 and _reaches_target(cur, (_wy_forward_from_qkv,))
        ):
            raise RuntimeError(
                f"unpatch_gdn2_gluon_wy: {type(orig).__name__} has an outer wrapper chaining to _wy_forward_from_qkv "
                f"({holders or (['_replicate_for_data_parallel'] if rep_wrapped else ['_forward_from_qkv'])}); "
                "unpatch the outer wrapper first"
            )

    restored = 0
    for orig in targets:
        cur = orig.__dict__.get("_forward_from_qkv")
        cur_rep = orig.__dict__.get("_replicate_for_data_parallel")
        prev_pq = orig.__dict__.get("_gdn2_wy_prev_post_qkv")
        prev_rep = orig.__dict__.get("_gdn2_wy_prev_replicate")
        prev_is_w7, w7_prev_orig = orig.__dict__.get("_gdn2_wy_prev_wave7", (False, None))
        flags = getattr(orig, "_gdn2_wy_prev_flags", (True, False, False, False))
        prev_cache = flags[0]
        had_fast = flags[1] if len(flags) > 1 else False
        prev_fast = flags[2] if len(flags) > 2 else False
        had_w6_at_patch = flags[3] if len(flags) > 3 else False
        for b in orig.__dict__.get("_gdn2_wy_bounds") or ():
            if isinstance(b, _BoundWyPostQKV):
                b._active = False
        bound = orig.__dict__.get("_gdn2_wy_bound")
        if isinstance(bound, _BoundWyPostQKV):
            bound._active = False
        rep_b = orig.__dict__.get("_gdn2_wy_rep")
        if isinstance(rep_b, _BoundWyReplicate):
            rep_b._active = False
        for wr in _REPLICA_BOUNDS_BY_OWNER.pop(id(orig), ()):
            ro = wr()
            if ro is not None:
                ro._active = False
        if isinstance(cur_rep, _BoundWyReplicate):
            cur_rep._active = False
            if prev_rep is None:
                orig.__dict__.pop("_replicate_for_data_parallel", None)
            else:
                orig._replicate_for_data_parallel = prev_rep  # type: ignore[method-assign]
        w6_added_after = (not had_w6_at_patch) and bool(getattr(orig, "_gdn2_core_wave6_patched", False))
        w6_saved_pq = orig.__dict__.get("_orig_gdn2_wave6_post_qkv")
        w6_spliced_us = w6_added_after and _is_our_post_qkv(w6_saved_pq)
        if w6_added_after:
            orig._gdn2_fast_patched = True  # type: ignore[attr-defined]
            orig._gdn2_core_wave6_prev_cache_fwd = prev_cache  # type: ignore[attr-defined]
        else:
            orig.cache_fwd_intermediates = prev_cache
            if had_fast:
                orig._gdn2_fast_patched = prev_fast  # type: ignore[attr-defined]
            else:
                orig.__dict__.pop("_gdn2_fast_patched", None)
        use_w7_prev = prev_is_w7 and not bool(getattr(orig, "_wave7_gdn2_wo_patched", False))
        raw_prev = w7_prev_orig if use_w7_prev else prev_pq
        eff_prev = None if (raw_prev is None or type(raw_prev).__name__ == "_W7ClassMethodRef") else raw_prev
        if _is_our_post_qkv(cur):
            if isinstance(cur, _BoundWyPostQKV):
                cur._active = False
            if w6_added_after and getattr(orig, "_gdn2_core_wave6_delegated_upstream", False):
                orig.__dict__.pop("_forward_from_qkv", None)
            elif eff_prev is None:
                orig.__dict__.pop("_forward_from_qkv", None)
            else:
                orig._forward_from_qkv = eff_prev  # type: ignore[method-assign]
            restored += 1
        elif w6_spliced_us:
            if isinstance(w6_saved_pq, _BoundWyPostQKV):
                w6_saved_pq._active = False
            if eff_prev is None:
                orig.__dict__.pop("_orig_gdn2_wave6_post_qkv", None)
            else:
                orig._orig_gdn2_wave6_post_qkv = eff_prev  # type: ignore[attr-defined]
            restored += 1
        elif w6_added_after and "_forward_from_qkv" not in orig.__dict__:
            restored += 1
        for k in _WY_META:
            orig.__dict__.pop(k, None)

    if raw is not None:
        raw.__dict__.pop("_gdn2_wy_patched_globals", None)
        if had_pg and restore_globals is not False:
            _prune_global_owner_refs(exclude=raw)
    if do_globals:
        _GLOBAL_PATCH_EXPLICIT = False
        _GLOBAL_PATCH_MODEL_REFS.clear()
        for sh in _GLOBAL_SHIMS:
            sh._active = False
        _GLOBAL_SHIMS.clear()
        if isinstance(_gdn2._GDN2_GLUON_SM103_MOD, _WyGluonModuleShim):
            _gdn2._GDN2_GLUON_SM103_MOD = _gdn2._GDN2_GLUON_SM103_MOD._orig_mod
        if isinstance(_gdn2._gdn2_core_w6_fwd_op, _WyCompiledCoreFwdShim):
            _gdn2._gdn2_core_w6_fwd_op = _gdn2._gdn2_core_w6_fwd_op._orig_op
    return restored


__all__ = [
    "GDN2WyPatchReport",
    "can_use_gdn2_wy",
    "gdn2_wy_core",
    "gdn2_wy_core_bwd",
    "gdn2_wy_core_bwd_op",
    "gdn2_wy_core_fwd",
    "gdn2_wy_core_fwd_op",
    "get_gdn2_wy_compiled_kernels",
    "is_gdn2_wy_available",
    "patch_gdn2_gluon_wy",
    "unpatch_gdn2_gluon_wy",
    "wy_gu_prep_fwd",
    "wy_gu_prep_tma_fwd",
    "wy_k_side_bwd",
    "wy_q_side_bwd",
    "wy_readout_prep_fwd",
    "wy_readout_prep_tma_fwd",
]
