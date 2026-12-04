#!/usr/bin/env python3
"""Task G16-A1b: fused glue for the G_st-v2 WY4 GDN2 port (sm_103a). A1 (`g16_gst_v2_wy4_sm103.py`,
`g16_gst_v2_wy4_gdn2.py`) stays frozen; this file adds a drop-in subclass on top of `GDN2WY4Mixer`.

Profile of A1 inside the 128M student (board #2586): the WY4 recurrence costs ~0.07 ms vs the stock scan's ~0.6 ms,
but the unfused torch glue (q/k silu -> FP32 L2 norm -> RoPE -> permute, FP32 token upcasts in slot formation, the
epilogue) made the mixer slower than stock. This module removes that glue:

  1. `slot_pool`: ONE cleanroom Triton kernel per (b, t, h) that reads RAW k / v tokens ([B, L, H, D], any float
     dtype) and the 4 slot-salience logits, recomputes k_n = RoPE(normalize(silu(k_n))) in registers (FP32), runs a
     4-way online softmax over the N tokens and pools k / v with FP32 accumulation, then L2-normalises the slot keys.
     Its backward (one more kernel) recomputes k_n and emits dk_raw / dv / dsalience directly. No [B, T, H, N, D]
     intermediate (FP32 or otherwise) is ever materialised.
  2. Readout + epilogue: the stock, already-audited fused GDN2 op `second_opt::gdn2_m3_readout_fwd` (read-only import:
     q silu / L2 norm / RoPE prep kernel, q @ S_t, d_skip * v, per-head RMSNorm with `o_norm_w`, prefix rows read S_T;
     with its own backward) consumes the per-frame WY4 states directly.
  3. Streaming: `fused_wy4_gdn2_step` = gates + slot_pool (T = 1) + in-place WY4 update kernel + the same readout op
     (CUDA-graph safe), routed by a refcounted, buried-safe dispatcher on `stateful_streaming_128m._gdn2_step` that
     sends `FusedGDN2WY4Mixer`s to the fused step and delegates everything else to whatever was installed before.

Semantics are A1's (`GDN2WY4Mixer`: gates / vis / occ-freeze / prefix seed / spatial RoPE table `_get_rope((1, H, W))`
for every frame); only the floating-point evaluation order differs (k / q prep in FP32 registers instead of
FP32-normalise -> cast -> RoPE). Outputs of `slot_pool` are FP32 by design (they feed the FP32 WY4 recurrence, like
v1 / A1's autocast-disabled recurrence region).
"""
from __future__ import annotations

import contextlib
import threading
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_gdn2 as GD
from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_sm103 as W4

M_SLOTS = W4.M_SLOTS

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

# =============================================================================
# 1. Reference (FP64-capable)
# =============================================================================


def slot_pool_reference(k_all, v_all, sal, cos, sin, R: int, T: int, N: int, use_rope: bool):
    """k_all / v_all [B, L, H, D] (L = R + T*N, raw projections), sal [B, L, H*M] slot logits, cos / sin [N, D/2]
    (spatial table, same for every frame). -> FP32-or-wider `(k_slots unit-L2, v_slots)` [B, T, H, M, D]."""
    B, L, H, D = k_all.shape
    dt = torch.float64 if k_all.dtype == torch.float64 else torch.float32
    k = k_all[:, R:].to(dt).view(B, T, N, H, D)
    v = v_all[:, R:].to(dt).view(B, T, N, H, D)
    s = sal[:, R:].to(dt).view(B, T, N, H, M_SLOTS)
    u = F.normalize(F.silu(k), p=2.0, dim=-1, eps=1e-6)
    if use_rope:
        c = cos.to(dt).view(1, 1, N, 1, D // 2)
        si = sin.to(dt).view(1, 1, N, 1, D // 2)
        u1, u2 = u[..., : D // 2], u[..., D // 2:]
        u = torch.cat([u1 * c - u2 * si, u1 * si + u2 * c], -1)
    pi = torch.softmax(s, dim=2).permute(0, 1, 3, 4, 2)                  # [B, T, H, M, N]
    kt = torch.matmul(pi, u.permute(0, 1, 3, 2, 4))                        # [B, T, H, M, D]
    vs = torch.matmul(pi, v.permute(0, 1, 3, 2, 4))
    return F.normalize(kt, p=2.0, dim=-1, eps=1e-6), vs


# =============================================================================
# 2. Triton slot-pool kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _rope_unit(k_ptrs1, k_ptrs2, cos, sin, m2, USE_ROPE: tl.constexpr):
        k1 = tl.load(k_ptrs1, mask=m2, other=0.0).to(tl.float32)
        k2 = tl.load(k_ptrs2, mask=m2, other=0.0).to(tl.float32)
        s1 = k1 * tl.sigmoid(k1)
        s2 = k2 * tl.sigmoid(k2)
        nrm = tl.sqrt(tl.sum(s1 * s1 + s2 * s2, axis=1))
        # F.normalize(x, eps) = x / max(||x||, eps); rstd < 0 flags the eps branch (||x|| <= eps) for the backward
        rstd = 1.0 / tl.maximum(nrm, 1e-6)
        u1 = s1 * rstd[:, None]
        u2 = s2 * rstd[:, None]
        if USE_ROPE:
            r1 = u1 * cos - u2 * sin
            r2 = u1 * sin + u2 * cos
        else:
            r1 = u1
            r2 = u2
        return k1, k2, s1, s2, tl.where(nrm > 1e-6, rstd, -rstd), u1, u2, r1, r2

    @triton.jit
    def _slot_pool_part_kernel(K, V, SAL, COS, SIN, PMX, PL, PA, PB,
                               sk_b, sk_l, sv_b, sv_l, ss_b, ss_l, R, T, N, CHUNK, NS,
                               H: tl.constexpr, HALF_D: tl.constexpr, USE_ROPE: tl.constexpr, BN: tl.constexpr):
        """grid (B*T*H, NS, 2): program (bth, s, z) runs the 4-way online softmax (slots padded to 16 rows for tl.dot)
        over tokens [s*CHUNK, (s+1)*CHUNK) of its frame and pools the prepared keys (z = 0, also writes the softmax
        max / sum) or the values (z = 1); partials of the 4 real slots feed the deterministic fixed-order combine.
        Both z programs evaluate the identical logit / max / exp sequence, so their weights are bit-identical."""
        pid = tl.program_id(0)
        sp = tl.program_id(1)
        pz = tl.program_id(2)
        h = pid % H
        bt = pid // H
        b = bt // T
        t = bt % T
        D: tl.constexpr = 2 * HALF_D
        d = tl.arange(0, HALF_D)
        mi = tl.arange(0, 16)
        mreal = mi < 4
        zero = tl.zeros((HALF_D,), dtype=tl.float32)
        mx = tl.full((16,), -1.0e30, tl.float32)
        ls = tl.zeros((16,), dtype=tl.float32)
        a1 = tl.zeros((16, HALF_D), dtype=tl.float32)
        a2 = tl.zeros((16, HALF_D), dtype=tl.float32)
        kb = K + b.to(tl.int64) * sk_b + h * D
        vb = V + b.to(tl.int64) * sv_b + h * D
        sb = SAL + b.to(tl.int64) * ss_b + h * 4
        n_lo = sp * CHUNK
        n_hi = tl.minimum(n_lo + CHUNK, N)
        for n0 in range(n_lo, n_hi, BN):
            n = n0 + tl.arange(0, BN)
            nm = n < n_hi
            m2 = nm[:, None]
            lo = (R + t * N + n).to(tl.int64)
            s = tl.load(sb + lo[:, None] * ss_l + mi[None, :], mask=m2 & mreal[None, :], other=-1.0e30).to(tl.float32)
            new_mx = tl.maximum(mx, tl.max(s, axis=0))
            sc = tl.exp(mx - new_mx)
            p = tl.where(m2 & mreal[None, :], tl.exp(s - new_mx[None, :]), 0.0)           # [BN, 16]
            ls = ls * sc + tl.sum(p, axis=0)
            pt = tl.trans(p)                                                                 # [16, BN]
            if pz == 0:
                if USE_ROPE:
                    cos = tl.load(COS + n[:, None] * HALF_D + d[None, :], mask=m2, other=1.0)
                    sin = tl.load(SIN + n[:, None] * HALF_D + d[None, :], mask=m2, other=0.0)
                else:
                    cos = zero[None, :]
                    sin = zero[None, :]
                _k1, _k2, _s1, _s2, _rs, _u1, _u2, x1, x2 = _rope_unit(
                    kb + lo[:, None] * sk_l + d[None, :], kb + lo[:, None] * sk_l + HALF_D + d[None, :], cos, sin,
                    m2, USE_ROPE)
            else:
                x1 = tl.load(vb + lo[:, None] * sv_l + d[None, :], mask=m2, other=0.0).to(tl.float32)
                x2 = tl.load(vb + lo[:, None] * sv_l + HALF_D + d[None, :], mask=m2, other=0.0).to(tl.float32)
            a1 = a1 * sc[:, None] + tl.dot(pt, x1, input_precision="ieee")
            a2 = a2 * sc[:, None] + tl.dot(pt, x2, input_precision="ieee")
            mx = new_mx
        base = pid * NS + sp
        rows = (base * 4 + mi)
        o = rows[:, None] * (2 * HALF_D) + d[None, :]
        rm = mreal[:, None]
        if pz == 0:
            tl.store(PA + o, a1, mask=rm)
            tl.store(PA + o + HALF_D, a2, mask=rm)
            tl.store(PMX + rows, mx, mask=mreal)
            tl.store(PL + rows, ls, mask=mreal)
        else:
            tl.store(PB + o, a1, mask=rm)
            tl.store(PB + o + HALF_D, a2, mask=rm)

    @triton.jit
    def _slot_pool_combine_kernel(PMX, PL, PA, PB, KS, VS, KT, MX, LS, NS, HALF_D: tl.constexpr,
                                  BS: tl.constexpr):
        """grid (B*T*H*4,): fixed-order log-sum-exp merge of the NS partials of one (b, t, h, slot)."""
        q = tl.program_id(0)
        pid = q // 4
        m = q % 4
        d = tl.arange(0, HALF_D)
        si = tl.arange(0, BS)
        sm = si < NS
        pmx = tl.load(PMX + (pid * NS + si) * 4 + m, mask=sm, other=-1.0e30)
        pl = tl.load(PL + (pid * NS + si) * 4 + m, mask=sm, other=0.0)
        M = tl.max(pmx, axis=0)
        wgt = tl.where(sm, tl.exp(pmx - M), 0.0)
        ls = tl.sum(pl * wgt, axis=0)
        o = ((pid * NS + si) * 4 + m)[:, None] * (2 * HALF_D) + d[None, :]
        a1 = tl.sum(tl.load(PA + o, mask=sm[:, None], other=0.0) * wgt[:, None], axis=0)
        a2 = tl.sum(tl.load(PA + o + HALF_D, mask=sm[:, None], other=0.0) * wgt[:, None], axis=0)
        b1 = tl.sum(tl.load(PB + o, mask=sm[:, None], other=0.0) * wgt[:, None], axis=0)
        b2 = tl.sum(tl.load(PB + o + HALF_D, mask=sm[:, None], other=0.0) * wgt[:, None], axis=0)
        inv = 1.0 / ls
        kt1 = a1 * inv
        kt2 = a2 * inv
        nrm = tl.sqrt(tl.sum(kt1 * kt1 + kt2 * kt2, axis=0))
        rn = 1.0 / tl.maximum(nrm, 1e-6)
        oo = q * (2 * HALF_D)
        tl.store(KS + oo + d, kt1 * rn)
        tl.store(KS + oo + HALF_D + d, kt2 * rn)
        tl.store(KT + oo + d, kt1)
        tl.store(KT + oo + HALF_D + d, kt2)
        tl.store(VS + oo + d, b1 * inv)
        tl.store(VS + oo + HALF_D + d, b2 * inv)
        tl.store(MX + q, M)
        tl.store(LS + q, ls)

    @triton.jit
    def _slot_grad_prep(KS, KT, VS, DKS, DVS, base, m: tl.constexpr, d, HALF_D: tl.constexpr):
        """Grad wrt the pre-normalisation pooled key + the softmax-centering constant c = dkt.kt + dvs.vs."""
        o = (base * 4 + m) * (2 * HALF_D)
        ks1 = tl.load(KS + o + d)
        ks2 = tl.load(KS + o + HALF_D + d)
        kt1 = tl.load(KT + o + d)
        kt2 = tl.load(KT + o + HALF_D + d)
        vs1 = tl.load(VS + o + d)
        vs2 = tl.load(VS + o + HALF_D + d)
        g1 = tl.load(DKS + o + d)
        g2 = tl.load(DKS + o + HALF_D + d)
        dv1 = tl.load(DVS + o + d)
        dv2 = tl.load(DVS + o + HALF_D + d)
        nrm = tl.sqrt(tl.sum(kt1 * kt1 + kt2 * kt2, axis=0))
        rn = 1.0 / tl.maximum(nrm, 1e-6)
        dot = tl.sum(ks1 * g1 + ks2 * g2, axis=0)
        # F.normalize(x, eps) = x / max(||x||, eps): projected grad when ||x|| > eps, plain scale otherwise
        use_proj = nrm > 1e-6
        dk1 = tl.where(use_proj, (g1 - ks1 * dot) * rn, g1 * rn)
        dk2 = tl.where(use_proj, (g2 - ks2 * dot) * rn, g2 * rn)
        c = tl.sum(dk1 * kt1 + dk2 * kt2 + dv1 * vs1 + dv2 * vs2, axis=0)
        return dk1, dk2, dv1, dv2, c

    @triton.jit
    def _slot_pool_bwd_kernel(K, V, SAL, COS, SIN, KS, VS, KT, MX, LS, DKS, DVS, DK, DV, DSAL,
                              sk_b, sk_l, sv_b, sv_l, ss_b, ss_l, R, T, N, CHUNK,
                              H: tl.constexpr, HALF_D: tl.constexpr, USE_ROPE: tl.constexpr, BN: tl.constexpr):
        """grid (B*T*H, cdiv(N, CHUNK)). Per-token grads need only the saved per-slot statistics, so token chunks are
        independent. DK / DV are [B, L, H, D] contiguous (k / v dtype), DSAL [B, L, H*4] (sal dtype); every
        (frame token, head) element is written by exactly one program (prefix rows are zeroed by the host)."""
        pid = tl.program_id(0)
        cp = tl.program_id(1)
        h = pid % H
        bt = pid // H
        b = bt // T
        t = bt % T
        D: tl.constexpr = 2 * HALF_D
        d = tl.arange(0, HALF_D)
        zero = tl.zeros((HALF_D,), dtype=tl.float32)
        g01, g02, w01, w02, c0 = _slot_grad_prep(KS, KT, VS, DKS, DVS, pid, 0, d, HALF_D)
        g11, g12, w11, w12, c1 = _slot_grad_prep(KS, KT, VS, DKS, DVS, pid, 1, d, HALF_D)
        g21, g22, w21, w22, c2 = _slot_grad_prep(KS, KT, VS, DKS, DVS, pid, 2, d, HALF_D)
        g31, g32, w31, w32, c3 = _slot_grad_prep(KS, KT, VS, DKS, DVS, pid, 3, d, HALF_D)
        mx0 = tl.load(MX + pid * 4)
        mx1 = tl.load(MX + pid * 4 + 1)
        mx2 = tl.load(MX + pid * 4 + 2)
        mx3 = tl.load(MX + pid * 4 + 3)
        il0 = 1.0 / tl.load(LS + pid * 4)
        il1 = 1.0 / tl.load(LS + pid * 4 + 1)
        il2 = 1.0 / tl.load(LS + pid * 4 + 2)
        il3 = 1.0 / tl.load(LS + pid * 4 + 3)
        kb = K + b.to(tl.int64) * sk_b + h * D
        vb = V + b.to(tl.int64) * sv_b + h * D
        sb = SAL + b.to(tl.int64) * ss_b + h * 4
        Lt = R + T * N
        dkb = DK + b.to(tl.int64) * Lt * H * D + h * D
        dvb = DV + b.to(tl.int64) * Lt * H * D + h * D
        dsb = DSAL + b.to(tl.int64) * Lt * H * 4 + h * 4
        n_lo = cp * CHUNK
        n_hi = tl.minimum(n_lo + CHUNK, N)
        for n0 in range(n_lo, n_hi, BN):
            n = n0 + tl.arange(0, BN)
            nm = n < n_hi
            m2 = nm[:, None]
            lo = (R + t * N + n).to(tl.int64)
            if USE_ROPE:
                cos = tl.load(COS + n[:, None] * HALF_D + d[None, :], mask=m2, other=1.0)
                sin = tl.load(SIN + n[:, None] * HALF_D + d[None, :], mask=m2, other=0.0)
            else:
                cos = zero[None, :]
                sin = zero[None, :]
            k1, k2, s1, s2, rstd, u1, u2, r1, r2 = _rope_unit(
                kb + lo[:, None] * sk_l + d[None, :], kb + lo[:, None] * sk_l + HALF_D + d[None, :], cos, sin, m2,
                USE_ROPE)
            v1 = tl.load(vb + lo[:, None] * sv_l + d[None, :], mask=m2, other=0.0).to(tl.float32)
            v2 = tl.load(vb + lo[:, None] * sv_l + HALF_D + d[None, :], mask=m2, other=0.0).to(tl.float32)
            so = sb + lo * ss_l
            p0 = tl.where(nm, tl.exp(tl.load(so, mask=nm, other=0.0).to(tl.float32) - mx0) * il0, 0.0)
            p1 = tl.where(nm, tl.exp(tl.load(so + 1, mask=nm, other=0.0).to(tl.float32) - mx1) * il1, 0.0)
            p2 = tl.where(nm, tl.exp(tl.load(so + 2, mask=nm, other=0.0).to(tl.float32) - mx2) * il2, 0.0)
            p3 = tl.where(nm, tl.exp(tl.load(so + 3, mask=nm, other=0.0).to(tl.float32) - mx3) * il3, 0.0)
            # dpi_mn = dkt_m . r_n + dvs_m . v_n ; dsal = pi (dpi - c)
            dp0 = tl.sum(g01[None, :] * r1 + g02[None, :] * r2 + w01[None, :] * v1 + w02[None, :] * v2, axis=1)
            dp1 = tl.sum(g11[None, :] * r1 + g12[None, :] * r2 + w11[None, :] * v1 + w12[None, :] * v2, axis=1)
            dp2 = tl.sum(g21[None, :] * r1 + g22[None, :] * r2 + w21[None, :] * v1 + w22[None, :] * v2, axis=1)
            dp3 = tl.sum(g31[None, :] * r1 + g32[None, :] * r2 + w31[None, :] * v1 + w32[None, :] * v2, axis=1)
            do = dsb + lo * (H * 4)
            tl.store(do, (p0 * (dp0 - c0)).to(DSAL.dtype.element_ty), mask=nm)
            tl.store(do + 1, (p1 * (dp1 - c1)).to(DSAL.dtype.element_ty), mask=nm)
            tl.store(do + 2, (p2 * (dp2 - c2)).to(DSAL.dtype.element_ty), mask=nm)
            tl.store(do + 3, (p3 * (dp3 - c3)).to(DSAL.dtype.element_ty), mask=nm)
            # dv_n = sum_m pi_mn dvs_m ; dr_n = sum_m pi_mn dkt_m
            dvv1 = p0[:, None] * w01[None, :] + p1[:, None] * w11[None, :] + p2[:, None] * w21[None, :] \
                + p3[:, None] * w31[None, :]
            dvv2 = p0[:, None] * w02[None, :] + p1[:, None] * w12[None, :] + p2[:, None] * w22[None, :] \
                + p3[:, None] * w32[None, :]
            vo = dvb + lo[:, None] * (H * D)
            tl.store(vo + d[None, :], dvv1.to(DV.dtype.element_ty), mask=m2)
            tl.store(vo + HALF_D + d[None, :], dvv2.to(DV.dtype.element_ty), mask=m2)
            dr1 = p0[:, None] * g01[None, :] + p1[:, None] * g11[None, :] + p2[:, None] * g21[None, :] \
                + p3[:, None] * g31[None, :]
            dr2 = p0[:, None] * g02[None, :] + p1[:, None] * g12[None, :] + p2[:, None] * g22[None, :] \
                + p3[:, None] * g32[None, :]
            if USE_ROPE:
                du1 = dr1 * cos + dr2 * sin
                du2 = dr2 * cos - dr1 * sin
            else:
                du1 = dr1
                du2 = dr2
            dot = tl.sum(u1 * du1 + u2 * du2, axis=1)
            # F.normalize(x, eps): projected grad when ||x|| > eps (flag rstd > 0), plain 1/eps scale otherwise
            prj = (rstd > 0.0)[:, None]
            ra = tl.abs(rstd)[:, None]
            ds1 = tl.where(prj, (du1 - u1 * dot[:, None]) * ra, du1 * ra)
            ds2 = tl.where(prj, (du2 - u2 * dot[:, None]) * ra, du2 * ra)
            sg1 = tl.sigmoid(k1)
            sg2 = tl.sigmoid(k2)
            dk1 = ds1 * (sg1 + k1 * sg1 * (1.0 - sg1))
            dk2 = ds2 * (sg2 + k2 * sg2 * (1.0 - sg2))
            ko = dkb + lo[:, None] * (H * D)
            tl.store(ko + d[None, :], dk1.to(DK.dtype.element_ty), mask=m2)
            tl.store(ko + HALF_D + d[None, :], dk2.to(DK.dtype.element_ty), mask=m2)


_BN = 16
_TARGET_PROGRAMS = 1024
_MAX_SPLITS = 256     # combine kernel loads [next_pow2(NS), D/2] tiles: NS <= 256 keeps it 0/0/0 B (ptxas-audited)
_NW_PART = 4          # vectorised tl.dot part kernel: 0/0/0 B, SMEM <= 52 KiB
_NW_BWD = 4
_BN_BWD = 8           # ptxas-audited: BN 16 spills one D=128 bwd variant; BN 8 is 0/0/0 and faster


def _split(N: int, bth: int) -> tuple[int, int]:
    """(CHUNK, NS): token chunk (multiple of _BN) and number of chunks so that bth * NS ~ _TARGET_PROGRAMS."""
    tiles = -(-N // _BN)
    ns = max(1, min(tiles, _MAX_SPLITS, -(-_TARGET_PROGRAMS // max(1, bth))))
    chunk = -(-tiles // ns) * _BN
    return chunk, -(-N // chunk)


def _rope_or_dummy(cos, sin, dev):
    if cos is None:
        z = torch.zeros((1,), device=dev, dtype=torch.float32)
        return z, z
    return cos.float().contiguous(), sin.float().contiguous()


def _inner_ok(t: torch.Tensor) -> bool:
    return t.dim() == 4 and t.stride(3) == 1 and t.stride(2) == t.shape[3]


@torch.library.custom_op("g16wy4f::slot_pool_fwd", mutates_args=())
def _slot_pool_fwd_op(k_all: torch.Tensor, v_all: torch.Tensor, sal: torch.Tensor, cos: torch.Tensor,
                      sin: torch.Tensor, R: int, T: int, N: int, use_rope: bool
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, H, D = k_all.shape
    dev = k_all.device
    kc = k_all if _inner_ok(k_all) else k_all.contiguous()
    vc = v_all if _inner_ok(v_all) else v_all.contiguous()
    sc = sal if sal.stride(-1) == 1 else sal.contiguous()
    ks = torch.empty((B, T, H, M_SLOTS, D), device=dev, dtype=torch.float32)
    vs = torch.empty_like(ks)
    kt = torch.empty_like(ks)
    mx = torch.empty((B, T, H, M_SLOTS), device=dev, dtype=torch.float32)
    ls = torch.empty_like(mx)
    bth = B * T * H
    chunk, ns = _split(N, bth)
    pmx = torch.empty((bth, ns, M_SLOTS), device=dev, dtype=torch.float32)
    pl = torch.empty_like(pmx)
    pa = torch.empty((bth, ns, M_SLOTS, D), device=dev, dtype=torch.float32)
    pb = torch.empty_like(pa)
    _slot_pool_part_kernel[(bth, ns, 2)](kc, vc, sc, cos, sin, pmx, pl, pa, pb,
                                      kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), sc.stride(0),
                                      sc.stride(1), R, T, N, chunk, ns, H=H, HALF_D=D // 2, USE_ROPE=bool(use_rope),
                                      BN=_BN, num_warps=_NW_PART)
    _slot_pool_combine_kernel[(bth * M_SLOTS,)](pmx, pl, pa, pb, ks, vs, kt, mx, ls, ns, HALF_D=D // 2,
                                                BS=max(2, triton.next_power_of_2(ns)), num_warps=4)
    return ks, vs, kt, mx, ls


@_slot_pool_fwd_op.register_fake
def _(k_all, v_all, sal, cos, sin, R, T, N, use_rope):
    B, L, H, D = k_all.shape
    ks = k_all.new_empty((B, T, H, M_SLOTS, D), dtype=torch.float32)
    mx = k_all.new_empty((B, T, H, M_SLOTS), dtype=torch.float32)
    return ks, torch.empty_like(ks), torch.empty_like(ks), mx, torch.empty_like(mx)


@torch.library.custom_op("g16wy4f::slot_pool_bwd", mutates_args=())
def _slot_pool_bwd_op(dks: torch.Tensor, dvs: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
                      sal: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor,
                      kt: torch.Tensor, mx: torch.Tensor, ls: torch.Tensor, R: int, T: int, N: int, use_rope: bool
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, H, D = k_all.shape
    kc = k_all if _inner_ok(k_all) else k_all.contiguous()
    vc = v_all if _inner_ok(v_all) else v_all.contiguous()
    sc = sal if sal.stride(-1) == 1 else sal.contiguous()
    dk = torch.empty((B, L, H, D), device=k_all.device, dtype=k_all.dtype)
    dv = torch.empty((B, L, H, D), device=v_all.device, dtype=v_all.dtype)
    dsal = torch.empty((B, L, H * M_SLOTS), device=sal.device, dtype=sal.dtype)
    if R > 0:
        dk[:, :R].zero_()
        dv[:, :R].zero_()
        dsal[:, :R].zero_()
    chunk, nch = _split(N, B * T * H)
    _slot_pool_bwd_kernel[(B * T * H, nch)](kc, vc, sc, cos, sin, ks, vs, kt, mx, ls, dks.float().contiguous(),
                                            dvs.float().contiguous(), dk, dv, dsal,
                                            kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), sc.stride(0),
                                            sc.stride(1), R, T, N, chunk, H=H, HALF_D=D // 2,
                                            USE_ROPE=bool(use_rope), BN=_BN_BWD, num_warps=_NW_BWD)
    return dk, dv, dsal


@_slot_pool_bwd_op.register_fake
def _(dks, dvs, k_all, v_all, sal, cos, sin, ks, vs, kt, mx, ls, R, T, N, use_rope):
    B, L, H, D = k_all.shape
    return (k_all.new_empty((B, L, H, D)), v_all.new_empty((B, L, H, D)),
            sal.new_empty((B, L, H * M_SLOTS)))


def _sp_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    k_all, v_all, sal, cos, sin, R, T, N, use_rope = inputs
    ks, vs, kt, mx, ls = output
    ctx.save_for_backward(k_all, v_all, sal, cos, sin, ks, vs, kt, mx, ls)
    ctx.meta = (int(R), int(T), int(N), bool(use_rope))


def _sp_backward(ctx: Any, dks, dvs, _dkt, _dmx, _dls):
    k_all, v_all, sal, cos, sin, ks, vs, kt, mx, ls = ctx.saved_tensors
    R, T, N, use_rope = ctx.meta
    if dks is None:
        dks = torch.zeros_like(ks)
    if dvs is None:
        dvs = torch.zeros_like(vs)
    dk, dv, dsal = _slot_pool_bwd_op(dks, dvs, k_all, v_all, sal, cos, sin, ks, vs, kt, mx, ls, R, T, N, use_rope)
    return dk, dv, dsal, None, None, None, None, None, None


_slot_pool_fwd_op.register_autograd(_sp_backward, setup_context=_sp_setup)


def slot_pool(k_all, v_all, sal, cos, sin, R: int, T: int, N: int, use_rope: bool):
    """Fused slot formation -> FP32 `(k_slots unit-L2, v_slots)` [B, T, H, 4, D] (kernel on CUDA, D in {64, 128};
    FP64-capable torch reference otherwise). cos / sin: [N, D/2] spatial table (ignored when `use_rope` is False)."""
    D = int(k_all.shape[-1])
    if _HAS_TRITON and k_all.is_cuda and D in (64, 128) and k_all.dtype != torch.float64:
        c, s = _rope_or_dummy(cos if use_rope else None, sin if use_rope else None, k_all.device)
        ks, vs, _kt, _mx, _ls = _slot_pool_fwd_op(k_all, v_all, sal, c, s, int(R), int(T), int(N), bool(use_rope))
        return ks, vs
    return slot_pool_reference(k_all, v_all, sal, cos, sin, R, T, N, use_rope)


# =============================================================================
# 3. Fused mixer (drop-in subclass of A1's GDN2WY4Mixer)
# =============================================================================


def _prefix_seed_fp32(m: GD.GDN2WY4Mixer, k_pre_raw: torch.Tensor, v_pre: torch.Tensor) -> torch.Tensor:
    """A1's prefix seed (GDN2 formula) evaluated with autocast DISABLED, so the seeded S0 is FP32-exact in clip and
    step alike (A1's own call runs its matmul in BF16 under autocast and upcasts afterwards)."""
    with torch.autocast(device_type=k_pre_raw.device.type, enabled=False):
        return m._wy4_prefix_seed(k_pre_raw.float(), v_pre.float()).float()


def _readout_op():
    from second_opt.vos.gdn2 import _gdn2_m3_readout_fwd_op
    return _gdn2_m3_readout_fwd_op


class FusedGDN2WY4Mixer(GD.GDN2WY4Mixer):
    """`GDN2WY4Mixer` with the fused slot-pool + stock fused readout/epilogue clip path (CUDA, D in {64, 128});
    falls back to A1's path elsewhere. Parameters / state_dict are identical to A1's mixer."""

    def _wy4f_eligible(self, q_flat: torch.Tensor) -> bool:
        return (_HAS_TRITON and q_flat.is_cuda and self.head_dim in (64, 128)
                and q_flat.dtype in (torch.bfloat16, torch.float16, torch.float32))

    def _wy4f_rope(self, T: int, H_sp: int, W_sp: int, device) -> tuple[torch.Tensor, torch.Tensor,
                                                                           torch.Tensor, torch.Tensor]:
        """(cos_n, sin_n) [N, D/2] spatial table (A1: `_get_rope((1, H, W))` for every frame) and its T-tiled copy
        [T*N, D/2] for the stock readout op (indexed t*N + n)."""
        if not self.use_2d_rope:
            z = torch.zeros((1,), device=device, dtype=torch.float32)
            return z, z, z, z
        cos, sin = self._get_rope((1, H_sp, W_sp), device, t_offset=0)
        cos, sin = cos.float().contiguous(), sin.float().contiguous()
        if T == 1:
            return cos, sin, cos, sin
        return cos, sin, cos.repeat(T, 1), sin.repeat(T, 1)

    def _forward_from_qkv(self, x_flat, q_flat, k_flat, v_flat, *, B, L, thw, is_5d, n_prefix_tokens=0,
                          frame_vis=None, occ_logit=None, occ_logit_mid=None, init_state=None, return_state=False,
                          wo_fn=None):
        if not self._wy4f_eligible(q_flat):
            return super()._forward_from_qkv(x_flat, q_flat, k_flat, v_flat, B=B, L=L, thw=thw, is_5d=is_5d,
                                             n_prefix_tokens=n_prefix_tokens, frame_vis=frame_vis,
                                             occ_logit=occ_logit, occ_logit_mid=occ_logit_mid,
                                             init_state=init_state, return_state=return_state, wo_fn=wo_fn)
        T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
        N = H_sp * W_sp
        R = int(n_prefix_tokens)
        H, D = self.n_heads, self.head_dim
        C_in = x_flat.shape[-1]
        if L != R + T * N:
            raise ValueError(f"FusedGDN2WY4Mixer: L={L} != n_prefix_tokens={R} + T*H*W={T * N}")
        eff_occ = occ_logit if occ_logit is not None else occ_logit_mid
        q_all = q_flat.view(B, L, H, D)
        k_all = k_flat.view(B, L, H, D)
        v_all = v_flat.view(B, L, H, D)
        x_sp = x_flat[:, R:] if R > 0 else x_flat
        x_pool = x_sp.reshape(B, T, N, C_in).mean(dim=2)
        alpha, beta, w = self._wy4_gates_for_frames(x_pool, frame_vis, eff_occ, first_is_t0=True)
        sal = self.wy4_salience_proj(x_flat)                                       # [B, L, H*4]
        cos_n, sin_n, cos_t, sin_t = self._wy4f_rope(T, H_sp, W_sp, x_flat.device)
        use_rope = bool(self.use_2d_rope)
        ks, vs = slot_pool(k_all, v_all, sal, cos_n, sin_n, R, T, N, use_rope)
        S0 = init_state.float() if init_state is not None else None
        if R > 0:
            s_pre = _prefix_seed_fp32(self, k_all[:, :R], v_all[:, :R])
            S0 = s_pre if S0 is None else (S0 + s_pre)
        if S0 is None:
            S0 = torch.zeros((B, H, D, D), device=x_flat.device, dtype=torch.float32)
        # S0 may come back BF16 from the prefix seed under autocast: the recurrence state is always FP32
        S_all = W4.wy4_states(ks, vs, alpha.float().contiguous(), beta.float().contiguous(),
                              w.float().contiguous(), S0.float().contiguous())
        S_T = S_all[:, -1]
        out_4d = _readout_op()(q_all, v_all, S_all, S_T, self.o_norm_w, self.d_skip, cos_t, sin_t, R, T, N,
                               use_rope, float(self.rms_norm_eps))[0]
        o_flat = out_4d.reshape(B, L, self.d_attn)
        out = (wo_fn(o_flat) if wo_fn is not None else self.wo(o_flat)) if self.wo is not None else o_flat
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, T, H_sp, W_sp, out_dim)
        if return_state:
            return out, S_T
        return out

    def extra_repr(self) -> str:
        return super().extra_repr() + ", fused_glue=True"


# =============================================================================
# 4. Fused streaming step (exact `stateful_streaming_128m._gdn2_step` contract)
# =============================================================================


def fused_wy4_gdn2_step(mixer: FusedGDN2WY4Mixer, x_t: torch.Tensor, state: Any, *, step_idx: int,
                        occ_logit: torch.Tensor | None = None, frame_vis: torch.Tensor | None = None,
                        prefix_tokens: torch.Tensor | None = None) -> torch.Tensor:
    """One O(1) fused WY4 frame step; assigns a fresh FP32 `state.S` and returns [B, 1, Hp, Wp, out_dim]."""
    m = getattr(mixer, "_orig_mod", mixer)
    if not isinstance(m, FusedGDN2WY4Mixer):
        raise TypeError(f"fused_wy4_gdn2_step expects a FusedGDN2WY4Mixer, got {type(m).__name__}")
    B, one_t, H_sp, W_sp, C_in = x_t.shape
    if one_t != 1:
        raise ValueError(f"fused_wy4_gdn2_step expects x_t [B, 1, Hp, Wp, C], got {tuple(x_t.shape)}")
    if not m._wy4f_eligible(x_t):
        return GD.gst_v2_wy4_gdn2_step(m, x_t, state, step_idx=step_idx, occ_logit=occ_logit, frame_vis=frame_vis,
                                       prefix_tokens=prefix_tokens)
    N = H_sp * W_sp
    H, D = m.n_heads, m.head_dim
    x_flat = x_t.reshape(B, N, C_in)
    q_all = m.wq(x_flat).view(B, N, H, D)
    k_all = m.wk(x_flat).view(B, N, H, D)
    v_all = m.wv(x_flat).view(B, N, H, D)
    if step_idx == 0 and prefix_tokens is not None and prefix_tokens.shape[1] > 0:
        R = int(prefix_tokens.shape[1])
        s_pre = _prefix_seed_fp32(m, m.wk(prefix_tokens).view(B, R, H, D), m.wv(prefix_tokens).view(B, R, H, D))
        state.S = s_pre if state.S is None else (state.S.float() + s_pre)
    x_pool = x_flat.view(B, 1, N, C_in).mean(dim=2)
    alpha, beta, w = m._wy4_gates_for_frames(
        x_pool, frame_vis.reshape(B, 1) if frame_vis is not None else None,
        occ_logit.reshape(B, 1) if (occ_logit is not None and m.use_occ_freeze) else None,
        first_is_t0=(step_idx == 0))
    sal = m.wy4_salience_proj(x_flat)
    cos_n, sin_n, _ct, _st = m._wy4f_rope(1, H_sp, W_sp, x_t.device)
    use_rope = bool(m.use_2d_rope)
    ks, vs = slot_pool(k_all, v_all, sal, cos_n, sin_n, 0, 1, N, use_rope)
    S_prev = state.S.float() if state.S is not None else torch.zeros((B, H, D, D), device=x_t.device,
                                                                     dtype=torch.float32)
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (ks, vs, alpha, beta, w, S_prev))
    if needs_grad:
        S_new = W4.wy4_states(ks, vs, alpha.float().contiguous(), beta.float().contiguous(),
                              w.float().contiguous(), S_prev.float().contiguous())[:, 0]
    else:
        S_new = S_prev.clone(memory_format=torch.contiguous_format)          # never mutate a caller-held tensor
        BV, nw, _ = W4._cfg(D)
        W4._wy4_fwd_kernel[(B * H, D // BV)](ks[:, 0], vs[:, 0], alpha[:, 0].float().contiguous(),
                                             beta[:, 0].float().contiguous(), w[:, 0].float().contiguous(),
                                             S_new, S_new, 1, H, D=D, BV=BV, num_warps=nw)
    state.S = S_new
    out_4d = _readout_op()(q_all, v_all, S_new[:, None], S_new, m.o_norm_w, m.d_skip, cos_n, sin_n, 0, 1, N,
                           use_rope, float(m.rms_norm_eps))[0]
    o_flat = out_4d.reshape(B, N, m.d_attn)
    out = m.wo(o_flat) if m.wo is not None else o_flat
    out_dim = m.d_model if m.wo is not None else m.d_attn
    return out.view(B, 1, H_sp, W_sp, out_dim)


# =============================================================================
# 5. Convert / unconvert + streaming dispatcher (refcounted, buried-safe)
# =============================================================================


def convert_gdn2_to_wy4_fused_(model: nn.Module, *, seed: int = 0, inherit_v1_alpha: bool = False) -> dict[str, Any]:
    """Stock `FrameChunkGatedDeltaNet2` -> A1 `GDN2WY4Mixer` (A1's atomic convert) -> `FusedGDN2WY4Mixer` (class
    swap only: identical parameters / state_dict). Already-A1 mixers are upgraded in place; idempotent (already-fused
    mixers are reported as A1's `already_wy4`). Undo with `unconvert_gdn2_from_wy4_fused_` (A1's own unconvert /
    `verify_wy4_intact` use exact type checks and skip fused mixers). Convert BEFORE building the optimizer / DDP."""
    for mod in model.modules():
        if type(mod) is FusedGDN2WY4Mixer:
            mod.__class__ = GD.GDN2WY4Mixer
    rep = GD.convert_gdn2_to_wy4_(model, seed=seed, inherit_v1_alpha=inherit_v1_alpha)
    names = []
    for name, mod in model.named_modules():
        if type(mod) is GD.GDN2WY4Mixer:
            mod.__class__ = FusedGDN2WY4Mixer
            names.append(name)
    rep["fused"] = names
    return rep


def unconvert_gdn2_from_wy4_fused_(model: nn.Module, *, to_stock: bool = True) -> dict[str, Any]:
    """`FusedGDN2WY4Mixer` -> `GDN2WY4Mixer`; with `to_stock` also A1's bit-exact unconvert back to stock GDN2."""
    names = []
    for name, mod in model.named_modules():
        if type(mod) is FusedGDN2WY4Mixer:
            mod.__class__ = GD.GDN2WY4Mixer
            names.append(name)
    rep: dict[str, Any] = {"unfused": names}
    if to_stock:
        rep["a1"] = GD.unconvert_gdn2_from_wy4_(model)
    return rep


def is_fused_wy4_mixer(mixer: Any) -> bool:
    return isinstance(getattr(mixer, "_orig_mod", mixer), FusedGDN2WY4Mixer)


_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "prev": None, "active": False}
FUSED_STATS: dict[str, int] = {"fused": 0, "delegated": 0}


def _ss() -> Any:
    from gb300_speedup_lab.walnut_h4k4_lab import stateful_streaming_128m as ss
    return ss


def _dispatch_fused(mixer: Any, x_t: torch.Tensor, state: Any, **kw: Any) -> torch.Tensor:
    if _STATE["active"] and is_fused_wy4_mixer(mixer):
        FUSED_STATS["fused"] += 1
        return fused_wy4_gdn2_step(mixer, x_t, state, **kw)
    FUSED_STATS["delegated"] += 1
    prev = _STATE["prev"]
    if prev is None:  # pragma: no cover
        raise RuntimeError("g16 fused wy4 dispatcher: previous _gdn2_step not recorded")
    return prev(mixer, x_t, state, **kw)


_dispatch_fused.__g16_wy4_fused_dispatch__ = True  # type: ignore[attr-defined]


def install_fused_wy4_stream_dispatch() -> dict[str, Any]:
    """Route `FusedGDN2WY4Mixer`s to `fused_wy4_gdn2_step`; everything else to the step installed before (e.g. A1's
    dispatcher or the original). Refcounted; a buried uninstall keeps us as a valid pass-through. A streamer that
    already captured its CUDA graph keeps the captured routing until it re-captures. Install this dispatcher LAST
    (on top of A1's): if A1's dispatcher sits on top, fused mixers (isinstance GDN2WY4Mixer) take A1's correct but
    slower unfused step."""
    ss = _ss()
    with _LOCK:
        if _STATE["refs"] == 0:
            cur = ss._gdn2_step
            if cur is not _dispatch_fused and (_STATE["prev"] is None or cur is _STATE["prev"]):
                _STATE["prev"] = cur
                ss._gdn2_step = _dispatch_fused
            _STATE["active"] = True
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "installed": ss._gdn2_step is _dispatch_fused}


def uninstall_fused_wy4_stream_dispatch() -> dict[str, Any]:
    ss = _ss()
    with _LOCK:
        if _STATE["refs"] == 0:
            return {"refs": 0}
        _STATE["refs"] -= 1
        if _STATE["refs"] > 0:
            return {"refs": _STATE["refs"]}
        _STATE["active"] = False
        if ss._gdn2_step is _dispatch_fused:
            ss._gdn2_step = _STATE["prev"]
            _STATE["prev"] = None
            return {"refs": 0, "restored": 1, "buried": 0}
        return {"refs": 0, "restored": 0, "buried": 1}


@contextlib.contextmanager
def fused_wy4_stream_dispatch() -> Iterator[dict[str, Any]]:
    rep = install_fused_wy4_stream_dispatch()
    try:
        yield rep
    finally:
        uninstall_fused_wy4_stream_dispatch()


def dispatch_state() -> dict[str, Any]:
    return {"refs": _STATE["refs"], "active": _STATE["active"], "prev_recorded": _STATE["prev"] is not None,
            "installed": _ss()._gdn2_step is _dispatch_fused}


__all__ = [
    "FUSED_STATS",
    "FusedGDN2WY4Mixer",
    "convert_gdn2_to_wy4_fused_",
    "dispatch_state",
    "fused_wy4_gdn2_step",
    "fused_wy4_stream_dispatch",
    "install_fused_wy4_stream_dispatch",
    "is_fused_wy4_mixer",
    "slot_pool",
    "slot_pool_reference",
    "uninstall_fused_wy4_stream_dispatch",
    "unconvert_gdn2_from_wy4_fused_",
]


# =============================================================================
# 6. Benchmark JSON (`python -m ...g16_gst_v2_wy4_fused_glue_sm103 --out <json>`; CPU `--audit-dir` merges ptxas)
# =============================================================================


def _bench_student(img: int) -> dict[str, Any]:
    import copy

    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    from gb300_speedup_lab.walnut_h4k4_lab import stateful_streaming_128m as ss
    from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import build_phase7_student_128m

    dev = torch.device("cuda")
    B, T = (4, 8) if img == 384 else (2, 8)
    torch.manual_seed(0)
    stock_model = build_phase7_student_128m(dev, img_size=img, t_len=T, with_qm=False, sm103_stack="bf16")
    m_stock = [m for m in stock_model.modules() if isinstance(m, FrameChunkGatedDeltaNet2)][0]
    torch.manual_seed(0)
    plain = build_phase7_student_128m(dev, img_size=img, t_len=T, with_qm=False, sm103_stack="none")
    m_plain = [m for m in plain.modules() if isinstance(m, FrameChunkGatedDeltaNet2)][0]

    class Hold(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

    a1 = Hold(copy.deepcopy(m_plain))
    GD.convert_gdn2_to_wy4_(a1)
    fu = Hold(copy.deepcopy(m_plain))
    convert_gdn2_to_wy4_fused_(fu)
    fu.m.load_state_dict(a1.m.state_dict())
    Hp = img // 16
    C = getattr(m_stock, "d_in", None) or m_stock.d_model
    x = torch.randn(B, T, Hp, Hp, C, device=dev, dtype=torch.bfloat16, requires_grad=True)
    res: dict[str, Any] = {"img": img, "B": B, "T": T, "H": m_plain.n_heads, "D": m_plain.head_dim, "N": Hp * Hp}

    def timed(fn, iters):
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        ts.sort()
        return ts[len(ts) // 2]

    for tag, m in (("stock_gdn2", m_stock), ("a1_wy4", a1.m), ("a1b_fused_wy4", fu.m)):
        def run(m=m):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = m(x)
            (y[0] if isinstance(y, tuple) else y).float().square().mean().backward()
        run()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        m0 = torch.cuda.memory_allocated()
        ms = timed(run, 21)
        res[f"{tag}_train_fwd_bwd_ms"] = ms
        res[f"{tag}_train_peak_delta_gib"] = (torch.cuda.max_memory_allocated() - m0) / 2 ** 30
    for tag, m, stepfn in (("stock_gdn2", m_plain, ss._gdn2_step), ("a1_wy4", a1.m, GD.gst_v2_wy4_gdn2_step),
                           ("a1b_fused_wy4", fu.m, fused_wy4_gdn2_step)):
        mm = copy.deepcopy(m).to(torch.bfloat16).eval()
        xt = torch.randn(1, 1, Hp, Hp, C, device=dev, dtype=torch.bfloat16)
        st = ss._GDN2BlockState()
        with torch.no_grad():
            stepfn(mm, xt, st, step_idx=0)
            S_static = st.S.clone()
            st.S = S_static

            def body(mm=mm, stepfn=stepfn, st=st, S_static=S_static, xt=xt):
                stepfn(mm, xt, st, step_idx=1)
                S_static.copy_(st.S)
                st.S = S_static
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                body()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                body()
            res[f"{tag}_step_graphed_us"] = timed(g.replay, 300) * 1e3
    print("[g16a1b]", res, flush=True)
    return res


def main() -> None:
    import argparse
    import hashlib
    import json
    import os
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit-dir", default="")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    files = ("g16_gst_v2_wy4_fused_glue_sm103.py", "test_g16_gst_v2_wy4_fused_glue_sm103.py",
             "g16_gst_v2_wy4_sm103.py", "g16_gst_v2_wy4_gdn2.py")
    sha = {fn: hashlib.sha256(open(os.path.join(here, fn), "rb").read()).hexdigest() for fn in files}
    if a.audit_dir:
        from gb300_speedup_lab.walnut_h4k4_lab.g15_phase8_400m_e2e_verify import audit_compiled_ptx

        res = json.load(open(a.out)) if os.path.exists(a.out) else {}
        pa = audit_compiled_ptx(a.audit_dir)
        rows = [r for r in pa["rows"] if ("slot_pool" in r["kernel"] or "wy4" in r["kernel"])]
        for r in rows:
            meta = os.path.join(a.audit_dir, r["path"].split(os.sep)[-2], r["kernel"] + ".json")
            try:
                mj = json.load(open(meta))
                r["shared_bytes"], r["num_warps"] = int(mj.get("shared", 0)), int(mj.get("num_warps", 0))
            except OSError:
                r["shared_bytes"] = None
        res.setdefault("ptx_audit", {})[os.path.basename(os.path.normpath(a.audit_dir))] = {
            "n_ptx": len(rows), "kernels": sorted({r["kernel"] for r in rows}), "rows": rows,
            "spilling": sorted({r["kernel"] for r in rows if r.get("stack") or r.get("spill_st") or r.get("spill_ld")}),
            "scan_findings": sorted({r["kernel"] for r in rows if r.get("scan_findings")}),
            "float_atomics": sorted({r["kernel"] for r in rows if r.get("float_atomics")}),
            "max_shared_bytes": max([r.get("shared_bytes") or 0 for r in rows] or [0]),
            "errors": sum(1 for r in rows if "error" in r)}
        res["files_sha256_at_audit"] = sha
        res["files_sha256_audit_matches_run"] = sha == res.get("files_sha256")
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=str)
        last = res["ptx_audit"][os.path.basename(os.path.normpath(a.audit_dir))]
        print("[g16a1b] ptx", json.dumps({k: v for k, v in last.items() if k != "rows"}), flush=True)
        return
    import triton as _tr

    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": _tr.__version__,
           "files_sha256": sha, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": "per G-layer numbers on the real build_phase7_student_128m G mixer (H8 D128); train = eager "
                   "BF16 autocast fwd+bwd; step = BF16-precast weights, graphed `_gdn2_step`-contract call."}
    res["student"] = {str(img): _bench_student(img) for img in (384, 512)}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
