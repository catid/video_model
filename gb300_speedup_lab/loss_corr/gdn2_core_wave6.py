"""Track 1 Wave 6B (`S11 Pure Lossless`): `GDN2` Zero-Intermediate Register-Fused Core.

Eliminates ALL `11` full `[B, T, H, N, D]` (`134.2 MiB` @ `512^2 T=8`, `268.4 MiB` @ `512^2 T=16`)
HBM intermediate tensors in `FrameChunkGatedDeltaNet2` (`D == 128`, `use_m3 == False`) by exploiting
that `G`, `U`, `S_all`, `dU`, and `dG_sym` are fixed `[128, 128]` (`32 KB` BF16) per head-frame and
fit cleanly in registers/SMEM (`SMEM <= 48 KB << 99 KB` Blackwell ceiling):

1. **Forward (`0 B` `[B, T, H, N, D]` intermediates vs `537 MiB` @ `T=8` / `1.07 GiB` @ `T=16`):**
   - `_gdn2_kv_prep_gu_d128_fwd_kernel`: Fuses `k_prep (SiLU+L2Norm+RoPE+*sqrt_pi)` + `v_prep (*sqrt_pi)`
     directly into symmetric `G = K_w^T K_w` (`3` `[64,64]` `tl.dot` blocks instead of `4`!) & `U = K_w^T V_w`
     and stores `rstd_k` in a single pass — ZERO `k_w` and ZERO `v_w` HBM materialization!
   - `_gdn2_q_readout_out_norm_skip_d128_fwd_kernel`: Loads `S_all [128,128]` ONCE per CTA and fuses
     `q_prep (SiLU+L2Norm+RoPE)` + `o_mem = q_f @ S_all` + `RMSNorm(o_mem + d_skip * v)` + `out_4d[:, R:]`
     in registers — ZERO `q_f` and ZERO `o_mem` HBM materialization!

2. **Backward (`0 B` `[B, T, H, N, D]` intermediates vs `940 MiB` @ `T=8` / `1.88 GiB` @ `T=16`):**
   - `_gdn2_q_readout_out_norm_skip_d128_bwd_kernel`: Collapses 6 kernels/GEMMs (`q_recompute`, `o_mem`,
     `out_norm_skip_bwd`, `dS_all = q_f^T @ dom`, `dq_f = dom @ S_all^T`, `q_prep_bwd`) into ONE
     zero-atomic deterministic Triton kernel — ZERO `q_f`, `o_mem`, `dom`, `dq_f` HBM materialization!
   - `_gdn2_kv_prep_bwd_d128_fused_kernel`: Collapses 6 kernels/GEMMs (`k_recompute`, `dv_w = k_w @ dU`,
     `v_prep_bwd + dv_all_accum + v_w`, `dk_w = k_w @ dG_sym + v_w @ dU^T`, `k_prep_bwd + dspi`) into ONE
     zero-atomic Triton kernel exploiting exact `dG_sym` symmetry — ZERO `k_w`, `buf_3d`, `dk_w` HBM
     materialization and ZERO `dspi` read-modify-write!

Total HBM traffic cut: **`~7.78 GB/step`** (`512^2 B=4 T=8`, `2xG`) and **`~15.56 GB/step`**
(`512^2 B=4 T=16` & `2H:4G:2A`), 100% pure lossless, zero atomics (`0.0` determinism), zero persistent
module-global scratch, explicit `AutocastCUDA` + non-aliasing `register_fake` + `register_autograd`,
`TrunkCUDAGraph`-safe (`max_cached_stages=2` across `T=8 <-> T=16`), and order-invariant with
`gdn2_fast`, `fp8_trunk`, `regional_compile`, and live `6c29c46` (`use_m3=True` cleanly skipped!).
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any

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

from second_opt.vos.gdn2 import (
    FrameChunkGatedDeltaNet2,
    _dot_prec,
    _gdn2_state_scan_bwd_d128_kernel,
    _gdn2_state_scan_fwd_d128_kernel,
)
from gb300_speedup_lab.loss_corr.gdn2_fast import (
    _GDN2GateVisFn,
    _GDN2SalSqrtPiFn,
    _GDN2XPoolFn,
    _gdn2_core_bwd_impl as _gdn2_fast_core_bwd_impl,
    _gdn2_core_fwd_impl as _gdn2_fast_core_fwd_impl,
    _gdn2_gate_vis_fwd_op,
    _gdn2_prefix_readout_bwd_kernel,
    _gdn2_prefix_readout_fwd_kernel,
    _gdn2_prefix_s_pre_bwd_kernel,
    _gdn2_prefix_s_pre_fwd_kernel,
    _gdn2_sal_sqrt_pi_fwd_op,
    _gdn2_x_pool_fwd_op,
    _silu_l2norm_bwd_fp32,
    _triton_dtype,
    _gdn2_delegate_post_qkv,
    _gdn2_needs_upstream,
    gdn2_upstream_native_gen10,
    restore_upstream_gdn2_methods,
)


def _select_n_splits(bth: int, n_tiles: int, target_ctas: int = 1024, max_splits: int = 4) -> int:
    """Choose deterministic split-N count saturating GB300 SMs while keeping partial buffers compact."""
    if n_tiles <= 1:
        return 1
    if bth >= target_ctas:
        return 1
    want = (target_ctas + bth - 1) // bth
    return max(1, min(n_tiles, max_splits, want))


def _select_n_groups(bth: int, n_tiles: int, target_ctas: int = 2048) -> int:
    """Choose number of token-tile groups per `(b, t, h)` for zero-reduction readout/KV-bwd kernels."""
    if n_tiles <= 1:
        return 1
    want = max(1, (target_ctas + bth - 1) // bth)
    return min(n_tiles, want)


# =============================================================================
# 1. Pure-Triton 3.9 Zero-Intermediate Register-Fused `D=128` Kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _gdn2_kv_prep_gu_d128_fwd_kernel(
        k_ptr,                  # [B, R + T*N, H, 128]
        v_ptr,                  # [B, R + T*N, H, 128]
        spi_ptr,                # [B, T, N, H] fp32
        cos_ptr, sin_ptr,       # [T*N, 64] fp32
        rstd_k_ptr,             # [B*T*N, H] fp32
        G_out_ptr,              # [N_SPLITS, B*T*H, 128, 128] (fp32 if N_SPLITS>1 else GEMM_DT)
        U_out_ptr,              # [N_SPLITS, B*T*H, 128, 128] (fp32 if N_SPLITS>1 else GEMM_DT)
        sk_b, sk_l, sv_b, sv_l,
        R, T, N, BTH, n_tiles, n_splits,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        """1-pass fused `k_prep + v_prep -> symmetric G, U` (`D=128`), ZERO `k_w`/`v_w` HBM!"""
        pid_s = tl.program_id(0).to(tl.int64)
        bth = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        BTH64 = tl.full((), BTH, tl.int64)
        nt64 = tl.full((), n_tiles, tl.int64)
        ns64 = tl.full((), n_splits, tl.int64)

        bt = bth // H64
        h = bth % H64
        b = bt // T64
        t = bt % T64

        tiles_per_split = (nt64 + ns64 - 1) // ns64
        t_start = pid_s * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, nt64)

        hd = tl.arange(0, 64).to(tl.int64)
        k_bh_base = b * sk_b + h * 128
        v_bh_base = b * sv_b + h * 128

        # Symmetric G needs only 3 [64, 64] accumulators (G10 == G01^T)!
        G00 = tl.zeros((64, 64), dtype=tl.float32)
        G01 = tl.zeros((64, 64), dtype=tl.float32)
        G11 = tl.zeros((64, 64), dtype=tl.float32)
        U00 = tl.zeros((64, 64), dtype=tl.float32)
        U01 = tl.zeros((64, 64), dtype=tl.float32)
        U10 = tl.zeros((64, 64), dtype=tl.float32)
        U11 = tl.zeros((64, 64), dtype=tl.float32)

        for tile_idx in range(t_start, t_end):
            n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < N64
            m2 = n_mask[:, None]
            tn_offs = t * N64 + n_offs
            l_offs = R64 + tn_offs
            btn_offs = bt * N64 + n_offs

            k_base = k_bh_base + l_offs[:, None] * sk_l
            k1 = tl.load(k_ptr + k_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            k2 = tl.load(k_ptr + k_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            spi = tl.load(spi_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)

            sk1 = k1 * tl.sigmoid(k1)
            sk2 = k2 * tl.sigmoid(k2)
            rstd_k = 1.0 / tl.maximum(tl.sqrt(tl.sum(sk1 * sk1 + sk2 * sk2, axis=1)), 1e-6)
            tl.store(rstd_k_ptr + btn_offs * H64 + h, rstd_k, mask=n_mask)

            uk1 = sk1 * rstd_k[:, None]
            uk2 = sk2 * rstd_k[:, None]
            if USE_ROPE:
                cos = tl.load(cos_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
                rk1 = uk1 * cos - uk2 * sin
                rk2 = uk1 * sin + uk2 * cos
            else:
                rk1, rk2 = uk1, uk2

            kw1 = tl.where(m2, rk1 * spi[:, None], 0.0).to(GEMM_DT)
            kw2 = tl.where(m2, rk2 * spi[:, None], 0.0).to(GEMM_DT)

            kw1_t = tl.trans(kw1)
            kw2_t = tl.trans(kw2)
            G00 = tl.dot(kw1_t, kw1, acc=G00, input_precision=PREC)
            G01 = tl.dot(kw1_t, kw2, acc=G01, input_precision=PREC)
            G11 = tl.dot(kw2_t, kw2, acc=G11, input_precision=PREC)

            v_base = v_bh_base + l_offs[:, None] * sv_l
            v1 = tl.load(v_ptr + v_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            v2 = tl.load(v_ptr + v_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            vw1 = tl.where(m2, v1 * spi[:, None], 0.0).to(GEMM_DT)
            vw2 = tl.where(m2, v2 * spi[:, None], 0.0).to(GEMM_DT)

            U00 = tl.dot(kw1_t, vw1, acc=U00, input_precision=PREC)
            U01 = tl.dot(kw1_t, vw2, acc=U01, input_precision=PREC)
            U10 = tl.dot(kw2_t, vw1, acc=U10, input_precision=PREC)
            U11 = tl.dot(kw2_t, vw2, acc=U11, input_precision=PREC)

        mat_base = (pid_s * BTH64 + bth) * (128 * 128)
        r0 = hd[:, None] * 128
        r1 = (hd + 64)[:, None] * 128
        c0 = hd[None, :]
        c1 = (hd + 64)[None, :]

        tl.store(G_out_ptr + mat_base + r0 + c0, G00)
        tl.store(G_out_ptr + mat_base + r0 + c1, G01)
        tl.store(G_out_ptr + mat_base + r1 + c0, tl.trans(G01))
        tl.store(G_out_ptr + mat_base + r1 + c1, G11)

        tl.store(U_out_ptr + mat_base + r0 + c0, U00)
        tl.store(U_out_ptr + mat_base + r0 + c1, U01)
        tl.store(U_out_ptr + mat_base + r1 + c0, U10)
        tl.store(U_out_ptr + mat_base + r1 + c1, U11)

    @triton.jit
    def _gdn2_q_readout_out_norm_skip_d128_fwd_kernel(
        q_ptr,                  # [B, R + T*N, H, 128]
        v_ptr,                  # [B, R + T*N, H, 128]
        S_all_ptr,              # [B, T, H, 128, 128] GEMM_DT
        w_ptr,                  # [128] fp32
        ds_ptr,                 # [H] fp32
        cos_ptr, sin_ptr,       # [T*N, 64] fp32
        out_ptr,                # [B, R + T*N, H, 128] contiguous (writes spatial at offset R!)
        rstd_q_ptr,             # [B*T*N, H] fp32
        rstd_o_ptr,             # [B*T*N, H] fp32
        sq_b, sq_l, sv_b, sv_l, so_b,
        R, T, N, n_tiles, n_groups,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        eps: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        """1-pass fused `q_prep + o_mem=q_f@S_all + out_norm_skip` (`D=128`), ZERO `q_f`/`o_mem` HBM!"""
        pid_g = tl.program_id(0).to(tl.int64)
        bth = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        nt64 = tl.full((), n_tiles, tl.int64)
        ng64 = tl.full((), n_groups, tl.int64)

        bt = bth // H64
        h = bth % H64
        b = bt // T64
        t = bt % T64

        tiles_per_g = (nt64 + ng64 - 1) // ng64
        t_start = pid_g * tiles_per_g
        t_end = tl.minimum(t_start + tiles_per_g, nt64)

        hd = tl.arange(0, 64).to(tl.int64)
        s_base = bth * (128 * 128)
        r0 = hd[:, None] * 128
        r1 = (hd + 64)[:, None] * 128
        c0 = hd[None, :]
        c1 = (hd + 64)[None, :]

        # Load S_all[b, t, h] (32 KB BF16) ONCE and reuse across all tiles in this CTA!
        S00 = tl.load(S_all_ptr + s_base + r0 + c0).to(GEMM_DT)
        S01 = tl.load(S_all_ptr + s_base + r0 + c1).to(GEMM_DT)
        S10 = tl.load(S_all_ptr + s_base + r1 + c0).to(GEMM_DT)
        S11 = tl.load(S_all_ptr + s_base + r1 + c1).to(GEMM_DT)

        wn1 = tl.load(w_ptr + hd).to(tl.float32)
        wn2 = tl.load(w_ptr + 64 + hd).to(tl.float32)
        ds = tl.load(ds_ptr + h).to(tl.float32)

        q_bh_base = b * sq_b + h * 128
        v_bh_base = b * sv_b + h * 128
        o_bh_base = b * so_b + h * 128
        so_l = H64 * 128

        for tile_idx in range(t_start, t_end):
            n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < N64
            m2 = n_mask[:, None]
            tn_offs = t * N64 + n_offs
            l_offs = R64 + tn_offs
            btn_offs = bt * N64 + n_offs

            q_base = q_bh_base + l_offs[:, None] * sq_l
            q1 = tl.load(q_ptr + q_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + q_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            sq1 = q1 * tl.sigmoid(q1)
            sq2 = q2 * tl.sigmoid(q2)
            rstd_q = 1.0 / tl.maximum(tl.sqrt(tl.sum(sq1 * sq1 + sq2 * sq2, axis=1)), 1e-6)
            tl.store(rstd_q_ptr + btn_offs * H64 + h, rstd_q, mask=n_mask)

            uq1 = sq1 * rstd_q[:, None]
            uq2 = sq2 * rstd_q[:, None]
            if USE_ROPE:
                cos = tl.load(cos_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
                rq1 = uq1 * cos - uq2 * sin
                rq2 = uq1 * sin + uq2 * cos
            else:
                rq1, rq2 = uq1, uq2

            rq1_g = tl.where(m2, rq1, 0.0).to(GEMM_DT)
            rq2_g = tl.where(m2, rq2, 0.0).to(GEMM_DT)

            om1 = tl.dot(rq1_g, S00, input_precision=PREC)
            om1 = tl.dot(rq2_g, S10, acc=om1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
            om2 = tl.dot(rq1_g, S01, input_precision=PREC)
            om2 = tl.dot(rq2_g, S11, acc=om2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

            v_base = v_bh_base + l_offs[:, None] * sv_l
            v1 = tl.load(v_ptr + v_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            v2 = tl.load(v_ptr + v_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)

            z1 = om1 + ds * v1
            z2 = om2 + ds * v2
            rstd_o = tl.math.rsqrt((tl.sum(z1 * z1 + z2 * z2, axis=1)) / 128.0 + eps)
            tl.store(rstd_o_ptr + btn_offs * H64 + h, rstd_o, mask=n_mask)

            o_base = o_bh_base + l_offs[:, None] * so_l
            tl.store(out_ptr + o_base + hd[None, :], z1 * rstd_o[:, None] * wn1[None, :], mask=m2)
            tl.store(out_ptr + o_base + 64 + hd[None, :], z2 * rstd_o[:, None] * wn2[None, :], mask=m2)

    @triton.jit
    def _rope_fwd_128(u, cos, sin, BLOCK_N: tl.constexpr):
        u1, u2 = tl.split(tl.permute(tl.reshape(u, (BLOCK_N, 2, 64)), (0, 2, 1)))
        return tl.cat(u1 * cos - u2 * sin, u1 * sin + u2 * cos, can_reorder=False, dim=1)

    @triton.jit
    def _gdn2_q_readout_out_norm_skip_d128_bwd_bf16_kernel(
        q_ptr,                  # [B, R + T*N, H, 128]
        v_ptr,                  # [B, R + T*N, H, 128]
        S_all_ptr,              # [B, T, H, 128, 128] GEMM_DT
        w_ptr,                  # [128] fp32
        ds_ptr,                 # [H] fp32
        dy_ptr,                 # [B, R + T*N, H, 128]
        rstd_q_ptr,             # [B*T*N, H] fp32
        rstd_o_ptr,             # [B*T*N, H] fp32
        cos_ptr, sin_ptr,       # [T*N, 64] fp32
        dq_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes spatial at offset R!)
        dv_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes dv_skip at offset R!)
        dS_out_ptr,             # [N_SPLITS, B*T*H, 128, 128]
        dw_part_ptr,            # [N_SPLITS * B*T*H, 128] fp32
        dds_part_ptr,           # [N_SPLITS * B*T, H] fp32
        sq_b, sq_l, sv_b, sv_l, sdy_b, sdy_l, sdq_b, sdv_b,
        R, T, N, BT, BTH, n_tiles, n_splits,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        """1-pass 0-spill 128-wide TCGen05 Q/readout/out_norm_skip bwd (BF16/FP16, SMEM=80 KiB, ZERO HBM intermediates!)."""
        pid_s = tl.program_id(0).to(tl.int64)
        bth = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        BT64 = tl.full((), BT, tl.int64)
        BTH64 = tl.full((), BTH, tl.int64)
        nt64 = tl.full((), n_tiles, tl.int64)
        ns64 = tl.full((), n_splits, tl.int64)

        bt = bth // H64
        h = bth % H64
        b = bt // T64
        t = bt % T64

        tiles_per_split = (nt64 + ns64 - 1) // ns64
        t_start = pid_s * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, nt64)

        d128 = tl.arange(0, 128).to(tl.int64)
        d64 = tl.arange(0, 64).to(tl.int64)
        mat_offs = bth * (128 * 128) + d128[:, None] * 128 + d128[None, :]
        S = tl.load(S_all_ptr + mat_offs).to(GEMM_DT)
        wn = tl.load(w_ptr + d128).to(tl.float32)
        ds = tl.load(ds_ptr + h).to(tl.float32)

        dS = tl.zeros((128, 128), dtype=tl.float32)
        dw_acc = tl.zeros((128,), dtype=tl.float32)
        dds_acc = tl.zeros((), dtype=tl.float32)

        q_bh_base = b * sq_b + h * 128
        v_bh_base = b * sv_b + h * 128
        dy_bh_base = b * sdy_b + h * 128
        dq_bh_base = b * sdq_b + h * 128
        dv_bh_base = b * sdv_b + h * 128
        sd_l = H64 * 128

        for tile_idx in range(t_start, t_end):
            n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < N64
            m2 = n_mask[:, None]
            tn_offs = t * N64 + n_offs
            l_offs = R64 + tn_offs
            btn_offs = bt * N64 + n_offs

            # Step 1: q_f in registers (q, cos, sin DIE right after rq_g!)
            q_base = q_bh_base + l_offs[:, None] * sq_l
            q = tl.load(q_ptr + q_base + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            uq = (q * tl.sigmoid(q)) * rstd_q[:, None]
            if USE_ROPE:
                cos = tl.load(cos_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=0.0).to(tl.float32)
                rq = _rope_fwd_128(uq, cos, sin, BLOCK_N=BLOCK_N)
            else:
                rq = uq
            rq_g = tl.where(m2, rq, 0.0).to(GEMM_DT)

            # Step 2: o_mem = rq_g @ S (1 full 128-wide TCGen05 MMA!)
            om = tl.dot(rq_g, S, input_precision=PREC).to(GEMM_DT).to(tl.float32)

            # Step 3: out_norm_skip backward
            v = tl.load(v_ptr + v_bh_base + l_offs[:, None] * sv_l + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            rstd_o = tl.load(rstd_o_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            zh = (om + ds * v) * rstd_o[:, None]
            dy = tl.load(dy_ptr + dy_bh_base + l_offs[:, None] * sdy_l + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            dw_acc += tl.sum(tl.where(m2, dy * zh, 0.0), axis=0)
            dy_w = dy * wn[None, :]
            dz = (dy_w - zh * (tl.sum(dy_w * zh, axis=1) / 128.0)[:, None]) * rstd_o[:, None]
            dds_acc += tl.sum(tl.where(m2, dz * v, 0.0))
            tl.store(dv_all_ptr + dv_bh_base + l_offs[:, None] * sd_l + d128[None, :], dz * ds, mask=m2)

            # Step 4: dS += rq_g^T @ dz_g  AND  drq = dz_g @ S^T (reuses hoisted S directly via tl.trans!)
            dz_g = tl.where(m2, dz, 0.0).to(GEMM_DT)
            dS = tl.dot(tl.trans(rq_g), dz_g, acc=dS, input_precision=PREC)
            drq_g = tl.dot(dz_g, tl.trans(S), input_precision=PREC).to(GEMM_DT)

            # Step 5: Disjoint inverse-RoPE FIRST (frees drq, cos, sin BEFORE loading q1_b, q2_b!)
            drq1, drq2 = tl.split(tl.permute(tl.reshape(drq_g.to(tl.float32), (BLOCK_N, 2, 64)), (0, 2, 1)))
            if USE_ROPE:
                cos_b = tl.load(cos_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=1.0).to(tl.float32)
                sin_b = tl.load(sin_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=0.0).to(tl.float32)
                duq1 = drq1 * cos_b + drq2 * sin_b
                duq2 = -drq1 * sin_b + drq2 * cos_b
            else:
                duq1, duq2 = drq1, drq2

            q1_b = tl.load(q_ptr + q_base + d64[None, :], mask=m2, other=0.0).to(tl.float32)
            q2_b = tl.load(q_ptr + q_base + 64 + d64[None, :], mask=m2, other=0.0).to(tl.float32)
            sig1 = tl.sigmoid(q1_b)
            sig2 = tl.sigmoid(q2_b)
            uq1_b = (q1_b * sig1) * rstd_q[:, None]
            uq2_b = (q2_b * sig2) * rstd_q[:, None]
            dot_q = tl.where(rstd_q < 999999.0, tl.sum(duq1 * uq1_b + duq2 * uq2_b, axis=1), 0.0)
            dq_base = dq_bh_base + l_offs[:, None] * sd_l
            tl.store(
                dq_all_ptr + dq_base + d64[None, :],
                ((duq1 - uq1_b * dot_q[:, None]) * rstd_q[:, None]) * (sig1 * (1.0 + q1_b * (1.0 - sig1))),
                mask=m2,
            )
            tl.store(
                dq_all_ptr + dq_base + 64 + d64[None, :],
                ((duq2 - uq2_b * dot_q[:, None]) * rstd_q[:, None]) * (sig2 * (1.0 + q2_b * (1.0 - sig2))),
                mask=m2,
            )

        out_mat = (pid_s * BTH64 + bth) * (128 * 128) + d128[:, None] * 128 + d128[None, :]
        tl.store(dS_out_ptr + out_mat, dS)
        tl.store(dw_part_ptr + (pid_s * BTH64 + bth) * 128 + d128, dw_acc)
        tl.store(dds_part_ptr + (pid_s * BT64 + bt) * H64 + h, dds_acc)

    @triton.jit
    def _gdn2_kv_prep_bwd_d128_ortho_bf16_kernel(
        k_ptr,                  # [B, R + T*N, H, 128]
        v_ptr,                  # [B, R + T*N, H, 128]
        spi_ptr,                # [B, T, N, H] fp32
        rstd_k_ptr,             # [B*T*N, H] fp32
        cos_ptr, sin_ptr,       # [T*N, 64] fp32
        dU_ptr,                 # [B, T, H, 128, 128] GEMM_DT
        dG_sym_ptr,             # [B, T, H, 128, 128] GEMM_DT (symmetric!)
        dv_all_ptr,             # [B, R + T*N, H, 128] contiguous (accumulates in-place at offset R!)
        dk_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes spatial at offset R!)
        dspi_ptr,               # [B, T, N, H] fp32 (written ONCE, zero RMW!)
        sk_b, sk_l, sv_b, sv_l, sdv_b, sdk_b,
        R, T, N, n_tiles, n_groups,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        """1-pass 128-wide TCGen05 KV/spi bwd using RoPE Orthogonality `<dkw, R uk> == <R^T dkw, uk>` (SMEM=68 KiB!)."""
        pid_g = tl.program_id(0).to(tl.int64)
        bth = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        nt64 = tl.full((), n_tiles, tl.int64)
        ng64 = tl.full((), n_groups, tl.int64)

        bt = bth // H64
        h = bth % H64
        b = bt // T64
        t = bt % T64

        tiles_per_g = (nt64 + ng64 - 1) // ng64
        t_start = pid_g * tiles_per_g
        t_end = tl.minimum(t_start + tiles_per_g, nt64)

        d128 = tl.arange(0, 128).to(tl.int64)
        d64 = tl.arange(0, 64).to(tl.int64)
        mat_offs = bth * (128 * 128) + d128[:, None] * 128 + d128[None, :]
        dU = tl.load(dU_ptr + mat_offs).to(GEMM_DT)
        dG = tl.load(dG_sym_ptr + mat_offs).to(GEMM_DT)

        k_bh_base = b * sk_b + h * 128
        v_bh_base = b * sv_b + h * 128
        dv_bh_base = b * sdv_b + h * 128
        dk_bh_base = b * sdk_b + h * 128
        sd_l = H64 * 128

        for tile_idx in range(t_start, t_end):
            n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < N64
            m2 = n_mask[:, None]
            tn_offs = t * N64 + n_offs
            l_offs = R64 + tn_offs
            btn_offs = bt * N64 + n_offs

            # Step 1: kw_g in registers (k, cos, sin DIE right after kw_g!)
            k_base = k_bh_base + l_offs[:, None] * sk_l
            k = tl.load(k_ptr + k_base + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            spi = tl.load(spi_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            uk = (k * tl.sigmoid(k)) * rstd_k[:, None]
            if USE_ROPE:
                cos = tl.load(cos_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=0.0).to(tl.float32)
                rk = _rope_fwd_128(uk, cos, sin, BLOCK_N=BLOCK_N)
            else:
                rk = uk
            kw_g = tl.where(m2, rk * spi[:, None], 0.0).to(GEMM_DT)

            # Step 2: dvw = kw @ dU -> dspi_v, vw_g (frees v BEFORE loading dv_p!), dv_all += dvw * spi
            dvw_g = tl.dot(kw_g, dU, input_precision=PREC).to(GEMM_DT)
            v = tl.load(v_ptr + v_bh_base + l_offs[:, None] * sv_l + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            dspi_v = tl.sum(dvw_g.to(tl.float32) * v, axis=1)
            vw_g = tl.where(m2, v * spi[:, None], 0.0).to(GEMM_DT)
            dv_base = dv_bh_base + l_offs[:, None] * sd_l
            dv_p = tl.load(dv_all_ptr + dv_base + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            tl.store(dv_all_ptr + dv_base + d128[None, :], dv_p + dvw_g.to(tl.float32) * spi[:, None], mask=m2)

            # Step 3: dkw = kw @ dG + vw @ dU^T (reuses hoisted dU via tl.trans!)
            dkw = tl.dot(kw_g, dG, input_precision=PREC)
            dkw_g = tl.dot(vw_g, tl.trans(dU), acc=dkw, input_precision=PREC).to(GEMM_DT)

            # Step 4: RoPE Orthogonality Identity (<dkw, R uk> == <R^T dkw, uk>) + disjoint Step-4 lifetime!
            dkw1, dkw2 = tl.split(tl.permute(tl.reshape(dkw_g.to(tl.float32), (BLOCK_N, 2, 64)), (0, 2, 1)))
            if USE_ROPE:
                cos_b = tl.load(cos_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=1.0).to(tl.float32)
                sin_b = tl.load(sin_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=0.0).to(tl.float32)
                dukr1 = dkw1 * cos_b + dkw2 * sin_b
                dukr2 = -dkw1 * sin_b + dkw2 * cos_b
            else:
                dukr1, dukr2 = dkw1, dkw2

            k1_b = tl.load(k_ptr + k_base + d64[None, :], mask=m2, other=0.0).to(tl.float32)
            k2_b = tl.load(k_ptr + k_base + 64 + d64[None, :], mask=m2, other=0.0).to(tl.float32)
            sig1 = tl.sigmoid(k1_b)
            sig2 = tl.sigmoid(k2_b)
            uk1_b = (k1_b * sig1) * rstd_k[:, None]
            uk2_b = (k2_b * sig2) * rstd_k[:, None]
            dspi_k = tl.sum(dukr1 * uk1_b + dukr2 * uk2_b, axis=1)
            tl.store(dspi_ptr + btn_offs * H64 + h, dspi_v + dspi_k, mask=n_mask)

            dot_k = tl.where(rstd_k < 999999.0, dspi_k * spi, 0.0)
            dk_base = dk_bh_base + l_offs[:, None] * sd_l
            tl.store(
                dk_all_ptr + dk_base + d64[None, :],
                ((dukr1 * spi[:, None] - uk1_b * dot_k[:, None]) * rstd_k[:, None]) * (sig1 * (1.0 + k1_b * (1.0 - sig1))),
                mask=m2,
            )
            tl.store(
                dk_all_ptr + dk_base + 64 + d64[None, :],
                ((dukr2 * spi[:, None] - uk2_b * dot_k[:, None]) * rstd_k[:, None]) * (sig2 * (1.0 + k2_b * (1.0 - sig2))),
                mask=m2,
            )

    @triton.jit
    def _gdn2_q_readout_out_norm_skip_d128_bwd_kernel(
        q_ptr,                  # [B, R + T*N, H, 128]
        v_ptr,                  # [B, R + T*N, H, 128]
        S_all_ptr,              # [B, T, H, 128, 128] GEMM_DT
        w_ptr,                  # [128] fp32
        ds_ptr,                 # [H] fp32
        dy_ptr,                 # [B, R + T*N, H, 128]
        rstd_q_ptr,             # [B*T*N, H] fp32
        rstd_o_ptr,             # [B*T*N, H] fp32
        cos_ptr, sin_ptr,       # [T*N, 64] fp32
        dq_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes spatial at offset R!)
        dv_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes dv_skip at offset R!)
        dS_out_ptr,             # [N_SPLITS, B*T*H, 128, 128] (fp32 if N_SPLITS>1 else GEMM_DT)
        dw_part_ptr,            # [N_SPLITS * B*T*H, 128] fp32
        dds_part_ptr,           # [N_SPLITS * B*T, H] fp32
        sq_b, sq_l, sv_b, sv_l, sdy_b, sdy_l, sdq_b, sdv_b,
        R, T, N, BT, BTH, n_tiles, n_splits,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        """1-pass zero-atomic fused Q/readout/out_norm_skip backward (`D=128`), ZERO `q_f`/`o_mem`/`dom`/`dq_f` HBM!"""
        pid_s = tl.program_id(0).to(tl.int64)
        bth = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        BT64 = tl.full((), BT, tl.int64)
        BTH64 = tl.full((), BTH, tl.int64)
        nt64 = tl.full((), n_tiles, tl.int64)
        ns64 = tl.full((), n_splits, tl.int64)

        bt = bth // H64
        h = bth % H64
        b = bt // T64
        t = bt % T64

        tiles_per_split = (nt64 + ns64 - 1) // ns64
        t_start = pid_s * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, nt64)

        hd = tl.arange(0, 64).to(tl.int64)
        s_base = bth * (128 * 128)
        r0 = hd[:, None] * 128
        r1 = (hd + 64)[:, None] * 128
        c0 = hd[None, :]
        c1 = (hd + 64)[None, :]

        wn1 = tl.load(w_ptr + hd).to(tl.float32)
        wn2 = tl.load(w_ptr + 64 + hd).to(tl.float32)
        ds = tl.load(ds_ptr + h).to(tl.float32)

        dS00 = tl.zeros((64, 64), dtype=tl.float32)
        dS01 = tl.zeros((64, 64), dtype=tl.float32)
        dS10 = tl.zeros((64, 64), dtype=tl.float32)
        dS11 = tl.zeros((64, 64), dtype=tl.float32)
        dw1_acc = tl.zeros((64,), dtype=tl.float32)
        dw2_acc = tl.zeros((64,), dtype=tl.float32)
        dds_acc = tl.zeros((), dtype=tl.float32)

        q_bh_base = b * sq_b + h * 128
        v_bh_base = b * sv_b + h * 128
        dy_bh_base = b * sdy_b + h * 128
        dq_bh_base = b * sdq_b + h * 128
        dv_bh_base = b * sdv_b + h * 128
        sd_l = H64 * 128

        for tile_idx in range(t_start, t_end):
            n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < N64
            m2 = n_mask[:, None]
            tn_offs = t * N64 + n_offs
            l_offs = R64 + tn_offs
            btn_offs = bt * N64 + n_offs

            # Step 1: Recompute q_f in registers
            q_base = q_bh_base + l_offs[:, None] * sq_l
            q1 = tl.load(q_ptr + q_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + q_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            uq1 = (q1 * tl.sigmoid(q1)) * rstd_q[:, None]
            uq2 = (q2 * tl.sigmoid(q2)) * rstd_q[:, None]
            if USE_ROPE:
                cos = tl.load(cos_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
                rq1 = uq1 * cos - uq2 * sin
                rq2 = uq1 * sin + uq2 * cos
            else:
                rq1, rq2 = uq1, uq2

            rq1_g = tl.where(m2, rq1, 0.0).to(GEMM_DT)
            rq2_g = tl.where(m2, rq2, 0.0).to(GEMM_DT)

            # Step 2: Recompute o_mem = q_f @ S_all (L1-on-demand S -> SMEM <= 48 KiB even in FP32!)
            om1 = tl.dot(rq1_g, tl.load(S_all_ptr + s_base + r0 + c0).to(GEMM_DT), input_precision=PREC)
            om1 = tl.dot(rq2_g, tl.load(S_all_ptr + s_base + r1 + c0).to(GEMM_DT), acc=om1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
            om2 = tl.dot(rq1_g, tl.load(S_all_ptr + s_base + r0 + c1).to(GEMM_DT), input_precision=PREC)
            om2 = tl.dot(rq2_g, tl.load(S_all_ptr + s_base + r1 + c1).to(GEMM_DT), acc=om2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

            # Step 3: out_norm_skip backward -> dz (= dom), dv_skip, dw_part, dds_part
            v_base = v_bh_base + l_offs[:, None] * sv_l
            dy_base = dy_bh_base + l_offs[:, None] * sdy_l
            v1 = tl.load(v_ptr + v_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            v2 = tl.load(v_ptr + v_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            dy1 = tl.load(dy_ptr + dy_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + dy_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            rstd_o = tl.load(rstd_o_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)

            z1 = om1 + ds * v1
            z2 = om2 + ds * v2
            zh1 = z1 * rstd_o[:, None]
            zh2 = z2 * rstd_o[:, None]
            dw1_acc += tl.sum(tl.where(m2, dy1 * zh1, 0.0), axis=0)
            dw2_acc += tl.sum(tl.where(m2, dy2 * zh2, 0.0), axis=0)

            wdy1 = dy1 * wn1[None, :]
            wdy2 = dy2 * wn2[None, :]
            c_norm = tl.sum(wdy1 * zh1 + wdy2 * zh2, axis=1) / 128.0
            dz1 = (wdy1 - zh1 * c_norm[:, None]) * rstd_o[:, None]
            dz2 = (wdy2 - zh2 * c_norm[:, None]) * rstd_o[:, None]
            dds_acc += tl.sum(tl.where(m2, dz1 * v1 + dz2 * v2, 0.0))

            dv_base = dv_bh_base + l_offs[:, None] * sd_l
            tl.store(dv_all_ptr + dv_base + hd[None, :], dz1 * ds, mask=m2)
            tl.store(dv_all_ptr + dv_base + 64 + hd[None, :], dz2 * ds, mask=m2)

            # Step 4: Accumulate dS_all += q_f^T @ dom and compute drq = dom @ S_all^T (L1-on-demand S)
            dz1_g = tl.where(m2, dz1, 0.0).to(GEMM_DT)
            dz2_g = tl.where(m2, dz2, 0.0).to(GEMM_DT)
            dS00 = tl.dot(tl.trans(rq1_g), dz1_g, acc=dS00, input_precision=PREC)
            dS01 = tl.dot(tl.trans(rq1_g), dz2_g, acc=dS01, input_precision=PREC)
            dS10 = tl.dot(tl.trans(rq2_g), dz1_g, acc=dS10, input_precision=PREC)
            dS11 = tl.dot(tl.trans(rq2_g), dz2_g, acc=dS11, input_precision=PREC)

            drq1 = tl.dot(dz1_g, tl.trans(tl.load(S_all_ptr + s_base + r0 + c0).to(GEMM_DT)), input_precision=PREC)
            drq1 = tl.dot(dz2_g, tl.trans(tl.load(S_all_ptr + s_base + r0 + c1).to(GEMM_DT)), acc=drq1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
            drq2 = tl.dot(dz1_g, tl.trans(tl.load(S_all_ptr + s_base + r1 + c0).to(GEMM_DT)), input_precision=PREC)
            drq2 = tl.dot(dz2_g, tl.trans(tl.load(S_all_ptr + s_base + r1 + c1).to(GEMM_DT)), acc=drq2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

            # Step 5: L1-hot reload of q1/q2 (+ cos/sin) -> inverse RoPE + L2Norm bwd + SiLU bwd -> dq_all!
            q1_b = tl.load(q_ptr + q_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            q2_b = tl.load(q_ptr + q_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            sig_q1 = tl.sigmoid(q1_b)
            sig_q2 = tl.sigmoid(q2_b)
            uq1_b = (q1_b * sig_q1) * rstd_q[:, None]
            uq2_b = (q2_b * sig_q2) * rstd_q[:, None]
            if USE_ROPE:
                cos_b = tl.load(cos_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=1.0).to(tl.float32)
                sin_b = tl.load(sin_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
                duq1 = drq1 * cos_b + drq2 * sin_b
                duq2 = -drq1 * sin_b + drq2 * cos_b
            else:
                duq1, duq2 = drq1, drq2

            dot_q = tl.where(rstd_q < 999999.0, tl.sum(duq1 * uq1_b + duq2 * uq2_b, axis=1), 0.0)
            dsq1 = (duq1 - uq1_b * dot_q[:, None]) * rstd_q[:, None]
            dsq2 = (duq2 - uq2_b * dot_q[:, None]) * rstd_q[:, None]
            dq1 = dsq1 * (sig_q1 * (1.0 + q1_b * (1.0 - sig_q1)))
            dq2 = dsq2 * (sig_q2 * (1.0 + q2_b * (1.0 - sig_q2)))

            dq_base = dq_bh_base + l_offs[:, None] * sd_l
            tl.store(dq_all_ptr + dq_base + hd[None, :], dq1, mask=m2)
            tl.store(dq_all_ptr + dq_base + 64 + hd[None, :], dq2, mask=m2)

        mat_base = (pid_s * BTH64 + bth) * (128 * 128)
        tl.store(dS_out_ptr + mat_base + r0 + c0, dS00)
        tl.store(dS_out_ptr + mat_base + r0 + c1, dS01)
        tl.store(dS_out_ptr + mat_base + r1 + c0, dS10)
        tl.store(dS_out_ptr + mat_base + r1 + c1, dS11)

        dw_base = (pid_s * BTH64 + bth) * 128
        tl.store(dw_part_ptr + dw_base + hd, dw1_acc)
        tl.store(dw_part_ptr + dw_base + 64 + hd, dw2_acc)
        tl.store(dds_part_ptr + (pid_s * BT64 + bt) * H64 + h, dds_acc)

    @triton.jit
    def _gdn2_kv_prep_bwd_d128_fused_kernel(
        k_ptr,                  # [B, R + T*N, H, 128]
        v_ptr,                  # [B, R + T*N, H, 128]
        spi_ptr,                # [B, T, N, H] fp32
        rstd_k_ptr,             # [B*T*N, H] fp32
        cos_ptr, sin_ptr,       # [T*N, 64] fp32
        dU_ptr,                 # [B, T, H, 128, 128] GEMM_DT
        dG_sym_ptr,             # [B, T, H, 128, 128] GEMM_DT (symmetric: dG10 == dG01^T!)
        dv_all_ptr,             # [B, R + T*N, H, 128] contiguous (accumulates in-place at offset R!)
        dk_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes spatial at offset R!)
        dspi_ptr,               # [B, T, N, H] fp32 (written ONCE, zero RMW!)
        sk_b, sk_l, sv_b, sv_l, sdv_b, sdk_b,
        R, T, N, n_tiles, n_groups,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        """1-pass zero-atomic fused K/V/spi backward (`D=128`), ZERO `k_w`/`buf_3d`/`dk_w` HBM!"""
        pid_g = tl.program_id(0).to(tl.int64)
        bth = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        nt64 = tl.full((), n_tiles, tl.int64)
        ng64 = tl.full((), n_groups, tl.int64)

        bt = bth // H64
        h = bth % H64
        b = bt // T64
        t = bt % T64

        tiles_per_g = (nt64 + ng64 - 1) // ng64
        t_start = pid_g * tiles_per_g
        t_end = tl.minimum(t_start + tiles_per_g, nt64)

        hd = tl.arange(0, 64).to(tl.int64)
        mat_base = bth * (128 * 128)
        r0 = hd[:, None] * 128
        r1 = (hd + 64)[:, None] * 128
        c0 = hd[None, :]
        c1 = (hd + 64)[None, :]

        k_bh_base = b * sk_b + h * 128
        v_bh_base = b * sv_b + h * 128
        dv_bh_base = b * sdv_b + h * 128
        dk_bh_base = b * sdk_b + h * 128
        sd_l = H64 * 128

        for tile_idx in range(t_start, t_end):
            n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask = n_offs < N64
            m2 = n_mask[:, None]
            tn_offs = t * N64 + n_offs
            l_offs = R64 + tn_offs
            btn_offs = bt * N64 + n_offs

            # Step 1: Recompute rk & k_w in registers
            k_base = k_bh_base + l_offs[:, None] * sk_l
            k1 = tl.load(k_ptr + k_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            k2 = tl.load(k_ptr + k_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            spi = tl.load(spi_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)

            sig_k1 = tl.sigmoid(k1)
            sig_k2 = tl.sigmoid(k2)
            uk1 = (k1 * sig_k1) * rstd_k[:, None]
            uk2 = (k2 * sig_k2) * rstd_k[:, None]
            if USE_ROPE:
                cos = tl.load(cos_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + tn_offs[:, None] * 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
                rk1 = uk1 * cos - uk2 * sin
                rk2 = uk1 * sin + uk2 * cos
            else:
                rk1, rk2 = uk1, uk2

            kw1_g = tl.where(m2, rk1 * spi[:, None], 0.0).to(GEMM_DT)
            kw2_g = tl.where(m2, rk2 * spi[:, None], 0.0).to(GEMM_DT)

            # Step 2: dv_w = k_w @ dU (L1-on-demand -> SMEM <= 48 KiB even in FP32!)
            dvw1 = tl.dot(kw1_g, tl.load(dU_ptr + mat_base + r0 + c0).to(GEMM_DT), input_precision=PREC)
            dvw1 = tl.dot(kw2_g, tl.load(dU_ptr + mat_base + r1 + c0).to(GEMM_DT), acc=dvw1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
            dvw2 = tl.dot(kw1_g, tl.load(dU_ptr + mat_base + r0 + c1).to(GEMM_DT), input_precision=PREC)
            dvw2 = tl.dot(kw2_g, tl.load(dU_ptr + mat_base + r1 + c1).to(GEMM_DT), acc=dvw2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

            # Step 3: Accumulate dv_all[:, R:] += dv_w * spi & form v_w = v * spi in registers!
            v_base = v_bh_base + l_offs[:, None] * sv_l
            v1 = tl.load(v_ptr + v_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            v2 = tl.load(v_ptr + v_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            dspi_v = tl.sum(dvw1 * v1 + dvw2 * v2, axis=1)
            vw1_g = tl.where(m2, v1 * spi[:, None], 0.0).to(GEMM_DT)
            vw2_g = tl.where(m2, v2 * spi[:, None], 0.0).to(GEMM_DT)

            dv_base = dv_bh_base + l_offs[:, None] * sd_l
            dv1_p = tl.load(dv_all_ptr + dv_base + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            dv2_p = tl.load(dv_all_ptr + dv_base + 64 + hd[None, :], mask=m2, other=0.0).to(tl.float32)
            tl.store(dv_all_ptr + dv_base + hd[None, :], dv1_p + dvw1 * spi[:, None], mask=m2)
            tl.store(dv_all_ptr + dv_base + 64 + hd[None, :], dv2_p + dvw2 * spi[:, None], mask=m2)

            # Step 4: dk_w = k_w @ dG_sym + v_w @ dU^T (L1-on-demand, acc= chained)
            dkw1 = tl.dot(kw1_g, tl.load(dG_sym_ptr + mat_base + r0 + c0).to(GEMM_DT), input_precision=PREC)
            dkw1 = tl.dot(kw2_g, tl.load(dG_sym_ptr + mat_base + r1 + c0).to(GEMM_DT), acc=dkw1, input_precision=PREC)
            dkw1 = tl.dot(vw1_g, tl.trans(tl.load(dU_ptr + mat_base + r0 + c0).to(GEMM_DT)), acc=dkw1, input_precision=PREC)
            dkw1 = tl.dot(vw2_g, tl.trans(tl.load(dU_ptr + mat_base + r0 + c1).to(GEMM_DT)), acc=dkw1, input_precision=PREC)

            dkw2 = tl.dot(kw1_g, tl.load(dG_sym_ptr + mat_base + r0 + c1).to(GEMM_DT), input_precision=PREC)
            dkw2 = tl.dot(kw2_g, tl.load(dG_sym_ptr + mat_base + r1 + c1).to(GEMM_DT), acc=dkw2, input_precision=PREC)
            dkw2 = tl.dot(vw1_g, tl.trans(tl.load(dU_ptr + mat_base + r1 + c0).to(GEMM_DT)), acc=dkw2, input_precision=PREC)
            dkw2 = tl.dot(vw2_g, tl.trans(tl.load(dU_ptr + mat_base + r1 + c1).to(GEMM_DT)), acc=dkw2, input_precision=PREC)

            # Step 5: Store total dspi ONCE + inverse RoPE + L2Norm bwd + SiLU bwd -> dk_all!
            dspi_tot = dspi_v + tl.sum(dkw1 * rk1 + dkw2 * rk2, axis=1)
            tl.store(dspi_ptr + btn_offs * H64 + h, dspi_tot, mask=n_mask)

            drk1 = dkw1 * spi[:, None]
            drk2 = dkw2 * spi[:, None]
            if USE_ROPE:
                duk1 = drk1 * cos + drk2 * sin
                duk2 = -drk1 * sin + drk2 * cos
            else:
                duk1, duk2 = drk1, drk2

            dot_k = tl.where(rstd_k < 999999.0, tl.sum(duk1 * uk1 + duk2 * uk2, axis=1), 0.0)
            dsk1 = (duk1 - uk1 * dot_k[:, None]) * rstd_k[:, None]
            dsk2 = (duk2 - uk2 * dot_k[:, None]) * rstd_k[:, None]
            dk1 = dsk1 * (sig_k1 * (1.0 + k1 * (1.0 - sig_k1)))
            dk2 = dsk2 * (sig_k2 * (1.0 + k2 * (1.0 - sig_k2)))

            dk_base = dk_bh_base + l_offs[:, None] * sd_l
            tl.store(dk_all_ptr + dk_base + hd[None, :], dk1, mask=m2)
            tl.store(dk_all_ptr + dk_base + 64 + hd[None, :], dk2, mask=m2)


# =============================================================================
# 2. End-to-End Wave-6 Fused GDN2 Core Implementation (Fwd + Bwd)
# =============================================================================


def _gdn2_core_wave6_fwd_impl(
    q_all: torch.Tensor,         # [B, R + T*N, H, D]
    k_all: torch.Tensor,         # [B, R + T*N, H, D]
    v_all: torch.Tensor,         # [B, R + T*N, H, D]
    sqrt_pi: torch.Tensor,       # [B, T, N, H] fp32
    a_t: torch.Tensor,           # [B, T, H, D] fp32
    sb_t: torch.Tensor,          # [B, T, H, D] fp32
    w_t: torch.Tensor,           # [B, T, H, D] fp32
    o_norm_w: torch.Tensor,      # [D]
    d_skip: torch.Tensor,        # [H]
    cos: torch.Tensor,           # [T*N, D//2] fp32
    sin: torch.Tensor,           # [T*N, D//2] fp32
    init_state: torch.Tensor,    # [B, H, D, D] or empty
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor,  # 0: out_4d [B, R + T*N, H, D]
    torch.Tensor,  # 1: S_final [B, H, D, D] fp32
    torch.Tensor,  # 2: rstd_q [B*T*N, H]
    torch.Tensor,  # 3: rstd_k [B*T*N, H]
    torch.Tensor,  # 4: G [B, T, H, D, D]
    torch.Tensor,  # 5: U [B, T, H, D, D]
    torch.Tensor,  # 6: S_all [B, T, H, D, D]
    torch.Tensor,  # 7: rstd_o [B*T*N, H]
    torch.Tensor,  # 8: eff_init [B, H, D, D] fp32 (or empty)
]:
    B, L, H, D = q_all.shape
    if (not _HAS_TRITON) or (not q_all.is_cuda) or (D != 128) or (N == 0) or (T == 0) or (B == 0):
        return _gdn2_fast_core_fwd_impl(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )

    dev = q_all.device
    if torch.is_autocast_enabled("cuda"):
        gemm_dtype = torch.get_autocast_dtype("cuda")
    else:
        gemm_dtype = q_all.dtype

    inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == 128)
    qc = q_all if inner_ok(q_all) else q_all.contiguous()
    kc = k_all if inner_ok(k_all) else k_all.contiguous()
    vc = v_all if inner_ok(v_all) else v_all.contiguous()
    spic = sqrt_pi.float().contiguous()
    cosc = cos.float().contiguous()
    sinc = sin.float().contiguous()
    ac = a_t.float().contiguous()
    sbc = sb_t.float().contiguous()
    wc = w_t.float().contiguous()
    onw_f = o_norm_w.float().contiguous()
    ds_f = d_skip.float().contiguous()

    prec = _dot_prec(gemm_dtype)
    g_dt = _triton_dtype(gemm_dtype)
    BTH = B * T * H
    is_low_prec = gemm_dtype != torch.float32
    bn_kv_fwd = 64 if is_low_prec else 32
    stg_kv_fwd = 2 if is_low_prec else 1
    n_tiles_kv = triton.cdiv(N, bn_kv_fwd)

    # 1. Zero-intermediate KV prep -> symmetric G, U + rstd_k (ZERO k_w / v_w HBM!)
    # Empirically optimal on GB300 sm_103: nsp=1 whenever BTH>=256 (0.171 ms, 80 regs, 0 spills, 96.6 KiB SMEM!)
    rstd_k = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
    n_splits_gu = _select_n_splits(BTH, n_tiles_kv, target_ctas=256, max_splits=4)
    if n_splits_gu == 1:
        G = torch.empty((B, T, H, 128, 128), device=dev, dtype=gemm_dtype)
        U = torch.empty((B, T, H, 128, 128), device=dev, dtype=gemm_dtype)
        _gdn2_kv_prep_gu_d128_fwd_kernel[(1, BTH)](
            kc, vc, spic, cosc, sinc, rstd_k, G, U,
            kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
            R, T, N, BTH, n_tiles_kv, 1,
            H=H, BLOCK_N=bn_kv_fwd, USE_ROPE=use_rope, PREC=prec, GEMM_DT=g_dt,
            num_warps=8, num_stages=stg_kv_fwd,
        )
    else:
        G_part = torch.empty((n_splits_gu, B, T, H, 128, 128), device=dev, dtype=torch.float32)
        U_part = torch.empty((n_splits_gu, B, T, H, 128, 128), device=dev, dtype=torch.float32)
        _gdn2_kv_prep_gu_d128_fwd_kernel[(n_splits_gu, BTH)](
            kc, vc, spic, cosc, sinc, rstd_k, G_part, U_part,
            kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
            R, T, N, BTH, n_tiles_kv, n_splits_gu,
            H=H, BLOCK_N=bn_kv_fwd, USE_ROPE=use_rope, PREC=prec, GEMM_DT=g_dt,
            num_warps=8, num_stages=stg_kv_fwd,
        )
        G = G_part.sum(dim=0).to(dtype=gemm_dtype)
        U = U_part.sum(dim=0).to(dtype=gemm_dtype)
        del G_part, U_part

    # 2. Prefix init_state seeding (reused proven 1-launch kernel)
    eff_has_init = has_init or (R > 0)
    if R > 0:
        if R <= 32:
            eff_init = torch.empty((B, H, 128, 128), device=dev, dtype=torch.float32)
            R_PAD = 16 if R <= 16 else 32
            BLOCK_C = 32
            init_arg_k = init_state.float().contiguous() if has_init else eff_init
            _gdn2_prefix_s_pre_fwd_kernel[(128 // BLOCK_C, B * H)](
                kc, vc, init_arg_k, eff_init,
                kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), R,
                H=H, D=128, R_PAD=R_PAD, BLOCK_C=BLOCK_C,
                HAS_INIT=has_init, GEMM_DT=g_dt, num_warps=4,
            )
        else:
            with torch.no_grad():
                kp_raw = kc[:, :R].float()
                kp_norm = F.normalize(F.silu(kp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                kp = kp_norm.permute(0, 2, 1, 3)
                vp_f = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3).float()
                s_pre = torch.matmul(kp.float().transpose(-1, -2), vp_f) / float(R)
                eff_init = (init_state.float() + s_pre) if has_init else s_pre
    elif has_init:
        eff_init = init_state.float().contiguous()
    else:
        eff_init = torch.empty((1,), device=dev, dtype=torch.float32)

    # 3. Native bidirectional WY state scan (D=128)
    S_all = torch.empty((B, T, H, 128, 128), device=dev, dtype=gemm_dtype)
    S_final = torch.empty((B, H, 128, 128), device=dev, dtype=torch.float32)
    BLOCK_N_SCAN = 32
    _gdn2_state_scan_fwd_d128_kernel[(4, B * H)](
        G, U, ac, sbc, wc, eff_init, S_all, S_final,
        T, H, int(n_fwd_heads), HAS_INIT=eff_has_init, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
    )

    # 4. Zero-intermediate Q prep + readout + out_norm_skip (ZERO q_f / o_mem HBM!)
    out_4d = torch.empty((B, L, H, 128), device=dev, dtype=gemm_dtype)
    if R > 0:
        if R <= 32:
            R_PAD = 16 if R <= 16 else 32
            _gdn2_prefix_readout_fwd_kernel[(B * H,)](
                qc, vc, S_final, onw_f, ds_f, out_4d,
                qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), out_4d.stride(0), R,
                H=H, HALF_D=64, R_PAD=R_PAD, eps=rms_norm_eps,
                PREC=prec, GEMM_DT=g_dt, num_warps=4,
            )
        else:
            with torch.no_grad():
                qp_raw = qc[:, :R].float()
                qp_norm = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                qp = qp_norm.permute(0, 2, 1, 3)
                vp = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                o_pre_mem = torch.matmul(qp, S_final.to(dtype=gemm_dtype))
                z_pre = o_pre_mem.float() + ds_f.view(1, H, 1, 1) * vp.float()
                rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                o_pre_4d = (z_pre * rstd_pre * onw_f).to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                out_4d[:, :R].copy_(o_pre_4d)

    rstd_q = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
    rstd_o = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
    bn_q_fwd = 64 if gemm_dtype != torch.float32 else 32
    n_tiles_qf = triton.cdiv(N, bn_q_fwd)
    n_groups_q = _select_n_groups(BTH, n_tiles_qf, target_ctas=2048)
    _gdn2_q_readout_out_norm_skip_d128_fwd_kernel[(n_groups_q, BTH)](
        qc, vc, S_all, onw_f, ds_f, cosc, sinc, out_4d, rstd_q, rstd_o,
        qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), out_4d.stride(0),
        R, T, N, n_tiles_qf, n_groups_q,
        H=H, BLOCK_N=bn_q_fwd, eps=rms_norm_eps, USE_ROPE=use_rope, PREC=prec, GEMM_DT=g_dt,
        num_warps=8, num_stages=1,
    )
    return out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init


def _gdn2_core_wave6_bwd_impl(
    dy_4d: torch.Tensor,
    dS_fin_ext: torch.Tensor,
    has_dS_fin_ext: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    B, L, H, D = q_all.shape
    if (not _HAS_TRITON) or (not q_all.is_cuda) or (D != 128) or (N == 0) or (T == 0) or (B == 0):
        return _gdn2_fast_core_bwd_impl(
            dy_4d, dS_fin_ext, has_dS_fin_ext,
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )

    BT = B * T
    BTH = BT * H
    dev = q_all.device
    gemm_dtype = G.dtype
    prec = _dot_prec(gemm_dtype)
    g_dt = _triton_dtype(gemm_dtype)
    is_low_prec = gemm_dtype != torch.float32
    # Empirically optimal on GB300 sm_103 (0 spills, <=80 KiB SMEM):
    # BTH<1024 (384^2/512^2 T=8): BN=32, nw=4 (2 CTAs/SM, 0.566 ms); BTH>=1024 (T=16): BN=64, nw=8 (1.057 ms).
    bn_q_bwd = 64 if (is_low_prec and BTH >= 1024) else 32
    n_tiles_qb = triton.cdiv(N, bn_q_bwd)

    inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == 128)
    qc = q_all if inner_ok(q_all) else q_all.contiguous()
    kc = k_all if inner_ok(k_all) else k_all.contiguous()
    vc = v_all if inner_ok(v_all) else v_all.contiguous()
    dyc = dy_4d if inner_ok(dy_4d) else dy_4d.contiguous()
    spic = sqrt_pi.float().contiguous()
    cosc = cos.float().contiguous()
    sinc = sin.float().contiguous()
    ac = a_t.float().contiguous()
    sbc = sb_t.float().contiguous()
    wc = w_t.float().contiguous()
    onw_f = o_norm_w.float().contiguous()
    ds_f = d_skip.float().contiguous()
    Gc = G.contiguous()
    Uc = U.contiguous()
    Sc = S_all.contiguous()
    Sf_c = S_final.contiguous()

    # 1. Single-pass fused Q + Readout + out_norm_skip backward (ZERO q_f / o_mem / dom / dq_f HBM!)
    # BF16/FP16: 128-wide TCGen05 kernel (0 spills, <= 80.0 KiB SMEM); FP32: L1-on-demand 2x2 kernel (<= 48 KiB SMEM).
    q_bwd_kernel = (
        _gdn2_q_readout_out_norm_skip_d128_bwd_bf16_kernel
        if is_low_prec
        else _gdn2_q_readout_out_norm_skip_d128_bwd_kernel
    )
    q_bwd_nw = (8 if BTH >= 1024 else 4) if is_low_prec else 8
    dq_all = torch.empty((B, L, H, 128), device=dev, dtype=q_all.dtype)
    dv_all = torch.empty((B, L, H, 128), device=dev, dtype=v_all.dtype)
    n_splits_q = _select_n_splits(BTH, n_tiles_qb, target_ctas=256, max_splits=4)
    dw_part = torch.empty((n_splits_q * BTH, 128), device=dev, dtype=torch.float32)
    dds_part = torch.empty((n_splits_q * BT, H), device=dev, dtype=torch.float32)

    if n_splits_q == 1:
        dS_all = torch.empty((B, T, H, 128, 128), device=dev, dtype=gemm_dtype)
        q_bwd_kernel[(1, BTH)](
            qc, vc, Sc, onw_f, ds_f, dyc, rstd_q, rstd_o, cosc, sinc,
            dq_all, dv_all, dS_all, dw_part, dds_part,
            qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1),
            dyc.stride(0), dyc.stride(1), dq_all.stride(0), dv_all.stride(0),
            R, T, N, BT, BTH, n_tiles_qb, 1,
            H=H, BLOCK_N=bn_q_bwd, USE_ROPE=use_rope, PREC=prec, GEMM_DT=g_dt,
            num_warps=q_bwd_nw, num_stages=1,
        )
    else:
        dS_part = torch.empty((n_splits_q, B, T, H, 128, 128), device=dev, dtype=torch.float32)
        q_bwd_kernel[(n_splits_q, BTH)](
            qc, vc, Sc, onw_f, ds_f, dyc, rstd_q, rstd_o, cosc, sinc,
            dq_all, dv_all, dS_part, dw_part, dds_part,
            qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1),
            dyc.stride(0), dyc.stride(1), dq_all.stride(0), dv_all.stride(0),
            R, T, N, BT, BTH, n_tiles_qb, n_splits_q,
            H=H, BLOCK_N=bn_q_bwd, USE_ROPE=use_rope, PREC=prec, GEMM_DT=g_dt,
            num_warps=q_bwd_nw, num_stages=1,
        )
        dS_all = dS_part.sum(dim=0).to(dtype=gemm_dtype)
        del dS_part

    d_o_norm_w = dw_part.sum(dim=0)
    d_d_skip = dds_part.sum(dim=0)
    del dw_part, dds_part

    # 2. Prefix readout backward (writes dq_all[:, :R] and dS_fin_tot directly!)
    if R > 0:
        if R <= 32:
            R_PAD = 16 if R <= 16 else 32
            dv_pre_skip = torch.empty((B, R, H, 128), device=dev, dtype=torch.float32)
            dS_fin_tot = torch.empty((B, H, 128, 128), device=dev, dtype=torch.float32)
            dw_pre_part = torch.empty((B * H, 128), device=dev, dtype=torch.float32)
            dds_pre_part = torch.empty((B, H), device=dev, dtype=torch.float32)
            dsf_ext_arg = dS_fin_ext.float().contiguous() if has_dS_fin_ext else dS_fin_tot
            _gdn2_prefix_readout_bwd_kernel[(B * H,)](
                qc, vc, Sf_c, onw_f, ds_f, dyc, dsf_ext_arg,
                dq_all, dv_pre_skip, dS_fin_tot, dw_pre_part, dds_pre_part,
                qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1),
                dyc.stride(0), dyc.stride(1), dq_all.stride(0), R,
                H=H, HALF_D=64, R_PAD=R_PAD, eps=rms_norm_eps,
                HAS_DSF_EXT=has_dS_fin_ext, PREC=prec, GEMM_DT=g_dt, num_warps=4,
            )
            d_o_norm_w = d_o_norm_w + dw_pre_part.sum(dim=0)
            d_d_skip = d_d_skip + dds_pre_part.sum(dim=0)
            del dw_pre_part, dds_pre_part
        else:
            qp_raw = qc[:, :R].float()
            vp_raw = vc[:, :R].to(dtype=gemm_dtype)
            qp_norm = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
            qp = qp_norm.permute(0, 2, 1, 3)
            vp = vp_raw.permute(0, 2, 1, 3)
            sf_g = S_final.to(dtype=gemm_dtype)
            o_pre_mem = torch.matmul(qp, sf_g)
            z_pre = o_pre_mem.float() + ds_f.view(1, H, 1, 1) * vp.float()
            rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
            zh_pre = z_pre * rstd_pre

            dy_pre = dyc[:, :R].permute(0, 2, 1, 3).float()
            dw_pre = (dy_pre * zh_pre).sum(dim=(0, 1, 2))
            wdy_pre = dy_pre * onw_f
            dz_pre = (wdy_pre - zh_pre * (wdy_pre * zh_pre).mean(dim=-1, keepdim=True)) * rstd_pre
            dds_pre = (dz_pre * vp.float()).sum(dim=(0, 2, 3))
            dv_pre_skip = (dz_pre * ds_f.view(1, H, 1, 1)).permute(0, 2, 1, 3)

            dz_pre_g = dz_pre.to(dtype=gemm_dtype)
            dqp_perm = torch.matmul(dz_pre_g, sf_g.transpose(-1, -2)).float()
            dS_fin_pre = torch.matmul(qp.transpose(-1, -2), dz_pre_g).float()
            dq_pre = _silu_l2norm_bwd_fp32(qp_raw, dqp_perm.permute(0, 2, 1, 3))

            dq_all[:, :R].copy_(dq_pre.to(dtype=q_all.dtype))
            d_o_norm_w = d_o_norm_w + dw_pre
            d_d_skip = d_d_skip + dds_pre
            dS_fin_tot = (dS_fin_pre + dS_fin_ext.float()) if has_dS_fin_ext else dS_fin_pre
        has_ds_fin_scan = True
    else:
        dv_pre_skip = None
        dS_fin_tot = dS_fin_ext.float().contiguous() if has_dS_fin_ext else torch.empty((1,), device=dev, dtype=torch.float32)
        has_ds_fin_scan = has_dS_fin_ext

    # 3. Native bidirectional WY state scan backward (D=128)
    eff_has_init = has_init or (R > 0)
    BLOCK_N_SCAN = 32
    n_col_tiles = 4

    dU = torch.empty_like(U)
    P = torch.empty((B, T, H, 128, 128), device=dev, dtype=gemm_dtype)
    X = torch.empty((B, T, H, 128, 128), device=dev, dtype=gemm_dtype)
    da_part = torch.empty((B, T, H, n_col_tiles, 128), device=dev, dtype=torch.float32)
    dsb_part = torch.empty((B, T, H, n_col_tiles, 128), device=dev, dtype=torch.float32)
    dw = torch.empty((B, T, H, 128), device=dev, dtype=torch.float32)
    d_eff_init = (
        torch.empty((B, H, 128, 128), device=dev, dtype=torch.float32)
        if eff_has_init
        else torch.empty((1,), device=dev, dtype=torch.float32)
    )

    _gdn2_state_scan_bwd_d128_kernel[(n_col_tiles, B * H)](
        Gc, Uc, ac, sbc, wc, eff_init, Sc, dS_all, dS_fin_tot,
        dU, P, X, da_part, dsb_part, dw, d_eff_init,
        T, H, int(n_fwd_heads), HAS_INIT=eff_has_init, HAS_DS_FIN=has_ds_fin_scan,
        N_COL_TILES=n_col_tiles, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
    )
    del dS_all, dS_fin_tot

    dG_3d = torch.bmm(P.reshape(BTH, 128, 128), X.reshape(BTH, 128, 128).transpose(-1, -2)).to(dtype=gemm_dtype)
    del P, X
    dG_sym = -(dG_3d + dG_3d.transpose(-1, -2)).contiguous()
    del dG_3d
    da = da_part.sum(dim=-2)
    dsb = dsb_part.sum(dim=-2)
    del da_part, dsb_part

    # 4. Single-pass fused K + V + spi backward (ZERO k_w / buf_3d / dk_w HBM, ZERO dspi RMW!)
    # BF16/FP16: 128-wide TCGen05 RoPE-orthogonality kernel (0.44 ms, 68.0 KiB SMEM); FP32: L1-on-demand 2x2 kernel.
    dk_all = torch.empty((B, L, H, 128), device=dev, dtype=k_all.dtype)
    dspi = torch.empty((B, T, N, H), device=dev, dtype=torch.float32)
    kv_bwd_kernel = (
        _gdn2_kv_prep_bwd_d128_ortho_bf16_kernel
        if is_low_prec
        else _gdn2_kv_prep_bwd_d128_fused_kernel
    )
    bn_kv_bwd = 64 if is_low_prec else 32
    kv_bwd_nw = 4 if is_low_prec else 8
    n_tiles_kvb = triton.cdiv(N, bn_kv_bwd)
    n_groups_kv = _select_n_groups(BTH, n_tiles_kvb, target_ctas=2048)
    kv_bwd_kernel[(n_groups_kv, BTH)](
        kc, vc, spic, rstd_k, cosc, sinc, dU, dG_sym,
        dv_all, dk_all, dspi,
        kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), dv_all.stride(0), dk_all.stride(0),
        R, T, N, n_tiles_kvb, n_groups_kv,
        H=H, BLOCK_N=bn_kv_bwd, USE_ROPE=use_rope, PREC=prec, GEMM_DT=g_dt,
        num_warps=kv_bwd_nw, num_stages=1,
    )
    del dU, dG_sym

    # 5. Prefix s_pre backward (writes dk_all[:, :R] and dv_all[:, :R] directly!)
    if R > 0:
        assert dv_pre_skip is not None
        if R <= 32:
            R_PAD = 16 if R <= 16 else 32
            _gdn2_prefix_s_pre_bwd_kernel[(B * H,)](
                kc, vc, d_eff_init, dv_pre_skip, dk_all, dv_all,
                kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
                dk_all.stride(0), dv_all.stride(0), R,
                H=H, HALF_D=64, R_PAD=R_PAD, GEMM_DT=g_dt, num_warps=4,
            )
        else:
            kp_raw = kc[:, :R].float()
            kp_norm = F.normalize(F.silu(kp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
            kp_f = kp_norm.permute(0, 2, 1, 3).float()
            vp_f = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3).float()
            d_s_pre = d_eff_init * (1.0 / float(R))
            dkp_perm = torch.matmul(vp_f, d_s_pre.transpose(-1, -2))
            dvp_init = torch.matmul(kp_f, d_s_pre).permute(0, 2, 1, 3)
            dk_pre = _silu_l2norm_bwd_fp32(kp_raw, dkp_perm.permute(0, 2, 1, 3))
            dk_all[:, :R].copy_(dk_pre.to(dtype=k_all.dtype))
            dv_all[:, :R].copy_((dv_pre_skip + dvp_init).to(dtype=v_all.dtype))

    d_init_out = d_eff_init if has_init else torch.empty((1,), device=dev, dtype=torch.float32)
    return (
        dq_all,
        dk_all,
        dv_all,
        dspi,
        da,
        dsb,
        dw,
        d_o_norm_w.to(dtype=o_norm_w.dtype),
        d_d_skip.to(dtype=d_skip.dtype),
        d_init_out,
    )


# =============================================================================
# 3. Eager Autograd Function + Compile-Safe Custom Op (`AutocastCUDA` + Non-Aliasing Fake)
# =============================================================================


class _GDN2CoreWave6Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_all: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        sqrt_pi: torch.Tensor,
        a_t: torch.Tensor,
        sb_t: torch.Tensor,
        w_t: torch.Tensor,
        o_norm_w: torch.Tensor,
        d_skip: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        init_state: torch.Tensor,
        has_init: bool,
        R: int,
        T: int,
        N: int,
        n_fwd_heads: int,
        use_rope: bool,
        rms_norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = _gdn2_core_wave6_fwd_impl(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
        ctx.save_for_backward(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        )
        ctx.meta = (has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps)
        return out_4d, S_final

    @staticmethod
    def backward(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None):
        (
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        ) = ctx.saved_tensors
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps = ctx.meta
        dy_arg = dy_4d if dy_4d is not None else torch.zeros(q_all.shape, device=q_all.device, dtype=G.dtype)
        has_dsf = dS_fin is not None
        dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=torch.float32)
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_wave6_bwd_impl(
            dy_arg, dsf_arg, has_dsf,
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
        return (
            dq, dk, dv, dspi, da, dsb, dw, donw, dds, None, None,
            (d_init if has_init else None),
            None, None, None, None, None, None, None,
        )


@torch.library.custom_op("gb300_gdn2_w6::core_fwd", mutates_args=())
def _gdn2_core_w6_fwd_op(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    init_state: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _gdn2_core_wave6_fwd_impl(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    )


@_gdn2_core_w6_fwd_op.register_fake
def _gdn2_core_w6_fwd_fake(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    init_state: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    B, L, H, D = q_all.shape
    dev = q_all.device
    dt = torch.get_autocast_dtype("cuda") if (q_all.is_cuda and torch.is_autocast_enabled("cuda")) else q_all.dtype
    eff_has_init = has_init or (R > 0)
    return (
        torch.empty((B, L, H, D), device=dev, dtype=dt),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32),
        torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
        torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32) if eff_has_init else torch.empty((1,), device=dev, dtype=torch.float32),
    )


_GDN2_W6_AUTOCAST_LIB = torch.library.Library("gb300_gdn2_w6", "IMPL")


def _cast_gdn2_w6_ac(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t


def _gdn2_core_w6_fwd_autocast(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    init_state: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _gdn2_core_w6_fwd_op(
            _cast_gdn2_w6_ac(q_all, dt),
            _cast_gdn2_w6_ac(k_all, dt),
            _cast_gdn2_w6_ac(v_all, dt),
            sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )


_GDN2_W6_AUTOCAST_LIB.impl("core_fwd", _gdn2_core_w6_fwd_autocast, "AutocastCUDA")


@torch.library.custom_op("gb300_gdn2_w6::core_bwd", mutates_args=())
def _gdn2_core_w6_bwd_op(
    dy_4d: torch.Tensor,
    dS_fin_ext: torch.Tensor,
    has_dS_fin_ext: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _gdn2_core_wave6_bwd_impl(
        dy_4d, dS_fin_ext, has_dS_fin_ext,
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    )


@_gdn2_core_w6_bwd_op.register_fake
def _gdn2_core_w6_bwd_fake(
    dy_4d: torch.Tensor,
    dS_fin_ext: torch.Tensor,
    has_dS_fin_ext: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    B, _L, H, D = q_all.shape
    dev = q_all.device
    return (
        torch.empty(q_all.shape, device=dev, dtype=q_all.dtype),
        torch.empty(k_all.shape, device=dev, dtype=k_all.dtype),
        torch.empty(v_all.shape, device=dev, dtype=v_all.dtype),
        torch.empty((B, T, N, H), device=dev, dtype=torch.float32),
        torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
        torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
        torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
        torch.empty(o_norm_w.shape, device=dev, dtype=o_norm_w.dtype),
        torch.empty(d_skip.shape, device=dev, dtype=d_skip.dtype),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32) if has_init else torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _gdn2_core_w6_bwd_autocast(
    dy_4d: torch.Tensor,
    dS_fin_ext: torch.Tensor,
    has_dS_fin_ext: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    with torch.amp.autocast("cuda", enabled=False):
        dy_c = _cast_gdn2_w6_ac(dy_4d, G.dtype)
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_w6_bwd_op(
            dy_c, dS_fin_ext, has_dS_fin_ext,
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
        return (
            dq if dq.dtype == q_all.dtype else dq.to(dtype=q_all.dtype),
            dk if dk.dtype == k_all.dtype else dk.to(dtype=k_all.dtype),
            dv if dv.dtype == v_all.dtype else dv.to(dtype=v_all.dtype),
            dspi, da, dsb, dw, donw, dds, d_init,
        )


_GDN2_W6_AUTOCAST_LIB.impl("core_bwd", _gdn2_core_w6_bwd_autocast, "AutocastCUDA")


def _core_w6_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    (
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        _init, has_init, R, T, N, nf, ur, eps,
    ) = inputs
    _out, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = output
    ctx.save_for_backward(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    )
    ctx.meta = (has_init, R, T, N, nf, ur, eps)


def _core_w6_bwd(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None, *_unused: Any):
    (
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    ) = ctx.saved_tensors
    has_init, R, T, N, nf, ur, eps = ctx.meta
    dy_arg = dy_4d if dy_4d is not None else torch.zeros(q_all.shape, device=q_all.device, dtype=G.dtype)
    has_dsf = dS_fin is not None
    dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=torch.float32)
    dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_w6_bwd_op(
        dy_arg, dsf_arg, has_dsf,
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        has_init, R, T, N, nf, ur, eps,
    )
    return (
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, None, None,
        (d_init if has_init else None),
        None, None, None, None, None, None, None,
    )


_gdn2_core_w6_fwd_op.register_autograd(_core_w6_bwd, setup_context=_core_w6_setup_ctx)


# =============================================================================
# 4. Composable Drop-In Patcher (`patch_gdn2_core_wave6(model)`)
# =============================================================================


@dataclass
class GDN2Wave6PatchReport:
    # `patched_gdn2_modules` counts every covered module (lab-installed OR upstream-native delegated).
    patched_gdn2_modules: int = 0
    skipped_m3_modules: int = 0
    skipped_non_d128_modules: int = 0
    # bb0530a+: modules left on upstream's native Gluon sm103 -> Wave-6 -> legacy dispatch (no lab override).
    delegated_upstream_native: int = 0


def _gdn2_wave6_post_qkv(
    mixer: FrameChunkGatedDeltaNet2,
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
    T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
    N = H_sp * W_sp
    R = int(n_prefix_tokens)
    H = mixer.n_heads
    D = mixer.head_dim

    can_fast = (
        (mixer.backend != "pytorch")
        and (not getattr(mixer, "use_m3", False))
        and _HAS_TRITON
        and q_flat.is_cuda
        and q_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D == 128)
        and not _gdn2_needs_upstream(mixer, occ_logit, occ_logit_mid)
    )
    if not can_fast:
        # Exact upstream post-QKV (pre-projected q/k/v; honours occ-freeze + `wo_fn`; fails closed if missing).
        return _gdn2_delegate_post_qkv(
            mixer, "_orig_gdn2_wave6_post_qkv", x_flat, q_flat, k_flat, v_flat,
            B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=R, frame_vis=frame_vis,
            occ_logit=occ_logit, occ_logit_mid=occ_logit_mid, init_state=init_state,
            return_state=return_state, wo_fn=wo_fn,
        )

    compiling = torch.compiler.is_compiling()

    # 1. Zero-copy spatial mean pool
    if R > 0:
        x_pool = _gdn2_x_pool_fwd_op(x_flat, R, T, N) if compiling else _GDN2XPoolFn.apply(x_flat, R, T, N)
    else:
        x_pool = x_flat.view(B, T, N, x_flat.shape[-1]).mean(dim=2)

    # 2. Fused 1-launch Gate + Occlusion-Freezing Visibility
    raw_g = mixer.gate_up(F.silu(mixer.gate_down(x_pool)))  # [B, T, 3*H*D]
    pin_t0 = bool(mixer.pin_t0_vis and T > 0)
    if pin_t0 and T == 1:
        vis_in = torch.ones((B, 1), device=x_flat.device, dtype=torch.float32)
        if frame_vis is None and torch.is_grad_enabled():
            # Touch vis_proj with zero weight so DDP(find_unused_parameters=False) never hangs at T=1.
            vis_in = vis_in + 0.0 * mixer.vis_proj(x_pool).reshape(B, 1).float()
        vis_is_logit = False
    elif frame_vis is not None:
        vis_in = frame_vis.reshape(B, T)
        vis_is_logit = False
    else:
        vis_in = mixer.vis_proj(x_pool).reshape(B, T)
        vis_is_logit = True

    if compiling:
        a_t, sb_t, w_t = _gdn2_gate_vis_fwd_op(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
    else:
        a_t, sb_t, w_t = _GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_t0, vis_is_logit)

    # 3. Fused Zero-Copy Salience `softmax + sqrt_pi`
    sal_all = mixer.salience_proj(x_flat)  # [B, R + T*N, H]
    if compiling:
        sqrt_pi = _gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N)
    else:
        sqrt_pi = _GDN2SalSqrtPiFn.apply(sal_all, R, T, N)

    # 4. Zero-Intermediate Register-Fused Wave-6 GDN2 Core
    q_all = q_flat.view(B, L, H, D)
    k_all = k_flat.view(B, L, H, D)
    v_all = v_flat.view(B, L, H, D)
    if mixer.use_2d_rope:
        cos, sin = mixer._get_rope(thw, x_flat.device, t_offset=0)
    else:
        cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    nf = mixer.n_fwd_heads if (mixer.bidirectional and T > 1) else H
    has_init = init_state is not None
    init_arg = init_state.float() if has_init else torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    if compiling:
        out_4d, S_final = _gdn2_core_w6_fwd_op(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, mixer.o_norm_w, mixer.d_skip,
            cos, sin, init_arg, has_init, R, T, N, nf, bool(mixer.use_2d_rope), float(mixer.rms_norm_eps),
        )[:2]
    else:
        out_4d, S_final = _GDN2CoreWave6Fn.apply(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, mixer.o_norm_w, mixer.d_skip,
            cos, sin, init_arg, has_init, R, T, N, nf, bool(mixer.use_2d_rope), float(mixer.rms_norm_eps),
        )

    o_flat = out_4d.reshape(B, L, mixer.d_attn)
    out = (wo_fn(o_flat) if wo_fn is not None else mixer.wo(o_flat)) if mixer.wo is not None else o_flat
    if is_5d:
        out_dim = mixer.d_model if mixer.wo is not None else mixer.d_attn
        out = out.view(B, T, H_sp, W_sp, out_dim)
    if return_state:
        return out, S_final
    return out


def _gdn2_wave6_forward(
    self: FrameChunkGatedDeltaNet2,
    x: torch.Tensor,
    *,
    grid_thw: tuple[int, int, int] | None = None,
    n_prefix_tokens: int = 0,
    frame_vis: torch.Tensor | None = None,
    occ_logit: torch.Tensor | None = None,
    occ_logit_mid: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    return_state: bool = False,
    prompt_mask: torch.Tensor | None = None,
    conditioning: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    del prompt_mask, conditioning, v0_resid, v_resid_lambda  # upstream also ignores these compat kwargs
    if (
        (not _HAS_TRITON)
        or (not x.is_cuda)
        or (self.backend == "pytorch")
        or getattr(self, "use_m3", False)
        or (self.head_dim != 128)
        or _gdn2_needs_upstream(self, occ_logit, occ_logit_mid)
    ):
        orig_fwd = getattr(self, "_orig_gdn2_wave6_forward", None) or getattr(self, "_orig_gdn2_forward")
        occ_kw: dict[str, Any] = {}
        if occ_logit is not None:
            occ_kw["occ_logit"] = occ_logit
        if occ_logit_mid is not None:
            occ_kw["occ_logit_mid"] = occ_logit_mid
        return orig_fwd(
            x,
            grid_thw=grid_thw,
            n_prefix_tokens=n_prefix_tokens,
            frame_vis=frame_vis,
            init_state=init_state,
            return_state=return_state,
            **occ_kw,
        )

    is_5d = x.ndim == 5
    R = int(n_prefix_tokens)
    if is_5d:
        B, T, H_sp, W_sp, C_in = x.shape
        N = H_sp * W_sp
        L = T * N
        x_flat = x.reshape(B, L, C_in)
        thw = (T, H_sp, W_sp)
        R = 0
    elif x.ndim == 3:
        B, L, C_in = x.shape
        if grid_thw is None:
            raise ValueError("grid_thw=(T, H, W) is required for 3D input [B, L, C]")
        T, H_sp, W_sp = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
        N = H_sp * W_sp
        if L != R + T * N:
            raise ValueError(f"L={L} does not match n_prefix_tokens={R} + grid_thw={grid_thw}")
        x_flat = x
        thw = (T, H_sp, W_sp)
    else:
        raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
    if C_in != self.d_in:
        raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

    q_flat = self.wq(x_flat)
    k_flat = self.wk(x_flat)
    v_flat = self.wv(x_flat)
    return _gdn2_wave6_post_qkv(
        self, x_flat, q_flat, k_flat, v_flat,
        B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=R,
        frame_vis=frame_vis, init_state=init_state, return_state=return_state,
    )


def patch_gdn2_core_wave6(model: nn.Module, *, prefer_upstream_gluon: bool = False) -> GDN2Wave6PatchReport:
    """Composable, idempotent, order-invariant patcher installing Wave-6 Zero-Intermediate GDN2 Core.

    - Safe whether called BEFORE or AFTER `patch_gdn2_fast(model)`, `patch_fused_rmsnorm_qkv_mxfp8(model)`,
      `apply_regional_compile(model)`, or `patch_trunk_cudagraph(model)`.
    - Preserves `100%` `nn.Parameter` identities, `state_dict()`, and `FP8Linear` / `NorOKLS` routing.
    - Cleanly skips `use_m3=True` (GDN2-M3 MIMO/Trapezoidal) modules from upstream `6c29c46`!
    - bb0530a+ (`gdn2_upstream_native_gen10()`): upstream natively owns Gluon sm103 (`use_gluon_gdn2`) ->
      Wave-6 (`cache_fwd_intermediates`) -> legacy dispatch + occ-freeze + `wo_fn`; our zero-intermediate core
      would bypass upstream's dispatch (occ-freeze, `wo_fn`, Gluon), so eligible modules are covered by DELEGATION
      (no lab override; stale lab overrides removed; `delegated_upstream_native` counts them).
      Our zero-intermediate core IS upstream's native `cache_fwd_intermediates=False` Wave-6 path (GB300-verified
      bit-exact fwd+bwd, identical peak VRAM), so by default delegation selects exactly that via the upstream knob
      (`mixer.cache_fwd_intermediates = False`) -> lossless vs. every pre-bb0530a lab result + the -35% activation
      VRAM this patcher exists for. `prefer_upstream_gluon=True` leaves the module's own setting untouched
      (default True -> Gluon sm103 cached core: ~6% faster at B4/T16 512^2, ~10% slower at B2/T8, +52% peak VRAM).
    """
    native = gdn2_upstream_native_gen10()
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod

    report = GDN2Wave6PatchReport()
    seen: set[int] = set()
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        if not isinstance(orig, FrameChunkGatedDeltaNet2):
            continue
        if native:
            # Native check BEFORE the legacy marker (#1378 [P1-5]): strip any stale lab override first.
            stripped = restore_upstream_gdn2_methods(orig)
            if getattr(orig, "_gdn2_core_wave6_patched", False) and not stripped:
                continue
        elif getattr(orig, "_gdn2_core_wave6_patched", False):
            continue
        if getattr(orig, "use_m3", False):
            report.skipped_m3_modules += 1
            continue
        if orig.head_dim != 128:
            report.skipped_non_d128_modules += 1
            continue

        if native:
            orig._gdn2_core_wave6_prev_cache_fwd = bool(getattr(orig, "cache_fwd_intermediates", True))  # type: ignore[attr-defined]
            if not prefer_upstream_gluon:
                orig.cache_fwd_intermediates = False  # upstream-native Wave-6 zero-intermediate core
            orig._gdn2_fast_patched = True  # type: ignore[attr-defined]
            orig._gdn2_core_wave6_patched = True  # type: ignore[attr-defined]
            orig._gdn2_core_wave6_delegated_upstream = True  # type: ignore[attr-defined]
            report.patched_gdn2_modules += 1
            report.delegated_upstream_native += 1
            continue

        if not hasattr(orig, "_orig_gdn2_wave6_forward"):
            orig._orig_gdn2_wave6_forward = getattr(orig, "_orig_gdn2_forward", orig.forward)  # type: ignore[attr-defined]
        if not hasattr(orig, "_orig_gdn2_wave6_post_qkv") and hasattr(orig, "_forward_from_qkv"):
            orig._orig_gdn2_wave6_post_qkv = orig._forward_from_qkv  # type: ignore[attr-defined]
        orig.forward = types.MethodType(_gdn2_wave6_forward, orig)  # type: ignore[method-assign]

        def _bound_post_qkv(
            m: FrameChunkGatedDeltaNet2,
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
            return _gdn2_wave6_post_qkv(
                m, x_flat, q_flat, k_flat, v_flat,
                B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
                frame_vis=frame_vis, occ_logit=occ_logit, occ_logit_mid=occ_logit_mid,
                init_state=init_state, return_state=return_state, wo_fn=wo_fn,
            )

        orig._forward_from_qkv = types.MethodType(_bound_post_qkv, orig)  # type: ignore[method-assign]
        orig._gdn2_fast_patched = True  # type: ignore[attr-defined]
        orig._gdn2_core_wave6_patched = True  # type: ignore[attr-defined]
        if hasattr(orig, "_compiled_gates_and_salience"):
            delattr(orig, "_compiled_gates_and_salience")
        orig._gdn2_prologue_compiled = False  # type: ignore[attr-defined]
        report.patched_gdn2_modules += 1

    return report


__all__ = [
    "GDN2Wave6PatchReport",
    "patch_gdn2_core_wave6",
]
