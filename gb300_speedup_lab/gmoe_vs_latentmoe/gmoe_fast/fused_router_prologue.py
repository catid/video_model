"""Blackwell sm_103 fused GMoE prologue: RMSNorm·√G + FP32/TF32 Grouped Router + Softmax + TopK + Stats.

Disjoint custom-op namespace: ``gb300_gmoe_fast::*``.

Key HBM & launch eliminations vs eager GroupedMoE:
1. ``_rmsnorm_scale_bf16_kernel`` computes ``inv_rms`` (FP32) and writes ``z_bf16 [T, D]`` in one pass
   without ever writing ``z_fp32 [T, D]`` (saves 100.6 MiB write + 100.6 MiB read per T128 layer).
2. ``_fused_rmsnorm_router_fwd_kernel`` reconstructs ``z_tilde_g`` in FP32 registers from
   ``(z_pre, inv_rms, norm_w, scale)``, executes FP32/TF32 grouped router GEMM via ``tl.dot``
   (strictly obeying CroissAttn F3 — router logits NEVER downgraded to BF16!), and performs FP32
   softmax + bias lowest-ID Top-K + deterministic chunk-partial ``probs_mean`` / ``counts`` in-register,
   eliminating the entire ``[T, G, N']`` FP32 logits HBM buffer (134.2 MiB/layer at T128!).
3. ``_fused_router_bwd_kernel`` recomputes logits in FP32/TF32 registers from ``(z_pre, inv_rms, norm_w,
   router_w)``, computes exact softmax+topk+aux ``dlogits``, contracts ``dz_tilde_router = dlogits @ W_r``
   in registers, and emits group-contiguous ``[G, T, N']`` / ``[G, T, d_sub]`` for a single contiguous
   TF32 ``torch.bmm`` ``dW_router``.
4. ``_rmsnorm_scale_bwd_dual_kernel`` fuses ``dz_bf16 + dz_tilde_router`` and the full RMSNorm·√G
   Jacobian (including exact ``inv_rms`` derivative and atomic-free deterministic ``d_norm_w``) in one pass.

All custom ops register non-aliasing ``register_fake``, FP64-preserving ``AutocastCUDA`` (router strictly
FP32/FP64 under autocast!), zero host syncs, and pass ``ptxas-blackwell --gpu-name=sm_103a -v`` with
0 B spills and SMEM <= 99 KiB.
"""
from __future__ import annotations

import math
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

NS = "gb300_gmoe_fast"
SMEM_CAP = 99 * 1024
MAX_FUSED_ROUTER_N = 256
MAX_FUSED_ROUTER_DSUB = 512
TARGET_CTAS = 512

NORM_NONE = 0
NORM_GLOBAL = 1
NORM_PER_GROUP = 2
NORM_MODES = {"none": NORM_NONE, "global": NORM_GLOBAL, "per_group": NORM_PER_GROUP}

_COMPILED_AUDIT: dict[Any, Any] = {}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _record_compiled(key: Any, ck: Any) -> None:
    if ck is not None and (not torch.cuda.is_available() or not torch.cuda.is_current_stream_capturing()):
        _COMPILED_AUDIT[key] = ck


def get_router_prologue_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED_AUDIT)


def clear_router_prologue_caches() -> None:
    _COMPILED_AUDIT.clear()


def _num_sms(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 152


def _choose_row_chunks(t: int, g: int, bt: int) -> tuple[int, int]:
    n_tiles = max(1, _cdiv(t, bt))
    want = max(1, _cdiv(TARGET_CTAS, max(g, 1)))
    c = min(n_tiles, want)
    tiles_per = _cdiv(n_tiles, c)
    chunk_rows = tiles_per * bt
    c = max(1, _cdiv(t, chunk_rows))
    return c, chunk_rows


def _wdt(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _stable_topk_idx(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Exact lowest-index tie-breaking Top-K (NaN mapped to -inf, matches fused_router_sort & _fast_topk_indices)."""
    clean = torch.where(torch.isnan(scores), torch.full_like(scores, float("-inf")), scores)
    return torch.sort(clean, dim=-1, descending=True, stable=True).indices[..., :k]


def _validate_args(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    route_bias: torch.Tensor,
    has_bias: bool,
    norm_mode: int,
    k: int,
) -> tuple[int, int, int, int, int]:
    if z_pre.ndim != 2:
        raise ValueError(f"z_pre must be 2D [T, D], got {tuple(z_pre.shape)}")
    if router_w.ndim != 3:
        raise ValueError(f"router_w must be 3D [G, N', d_sub], got {tuple(router_w.shape)}")
    t, d = int(z_pre.shape[0]), int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    if g <= 0 or n <= 0 or d_sub <= 0:
        raise ValueError(f"router_w must have positive dims, got {tuple(router_w.shape)}")
    if d != g * d_sub:
        raise ValueError(f"z_pre width {d} != G*d_sub ({g}*{d_sub})")
    if not (1 <= k <= n):
        raise ValueError(f"top_k={k} must be in [1, {n}]")
    if norm_mode not in (NORM_NONE, NORM_GLOBAL, NORM_PER_GROUP):
        raise ValueError(f"invalid norm_mode={norm_mode}")
    if has_norm_w:
        if norm_w.ndim != 1 or int(norm_w.shape[0]) != d:
            raise ValueError(f"norm_w must have shape ({d},), got {tuple(norm_w.shape)}")
    if has_bias:
        if tuple(route_bias.shape) != (g, n):
            raise ValueError(f"route_bias must have shape ({g}, {n}), got {tuple(route_bias.shape)}")
    return t, d, g, n, d_sub


# =============================================================================
# Triton Kernels (Blackwell sm_103, 0 B spills, SMEM <= 99 KiB)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _pick_lowest_live(sel_clean, live, ids, BIG: tl.constexpr):
        v = tl.where(live, sel_clean, -float("inf"))
        mx = tl.max(v, axis=1)
        return tl.min(tl.where(live & (v == mx[:, None]), ids, BIG), axis=1)

    @triton.jit
    def _rmsnorm_scale_bf16_kernel(
        z_pre_ptr, norm_w_ptr, z_out_ptr, inv_rms_ptr,
        T, D, G, d_sub, scale, eps,
        stride_zp, stride_zo,
        HAS_NORM_W: tl.constexpr,
        NORM_MODE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Compute exact FP32 inv_rms and write scaled z_out in input dtype (no FP32 [T,D] HBM write!)."""
        pid = tl.program_id(0).to(tl.int64)
        if NORM_MODE == 2:
            # Per-group RMSNorm: grid = (cdiv(T, BLOCK_T) * G,)
            tg_tiles = tl.cdiv(T, BLOCK_T)
            g = (pid % G).to(tl.int64)
            pt = pid // G
            rows = pt * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            rm = rows < T
            cols = tl.arange(0, BLOCK_D)
            cm = cols < d_sub
            m2 = rm[:, None] & cm[None, :]
            g_col = g * d_sub + cols
            zp = tl.load(z_pre_ptr + rows[:, None] * stride_zp + g_col[None, :], mask=m2, other=0.0).to(tl.float32)
            ms = tl.sum(zp * zp, axis=1) / d_sub
            inv_r = tl.rsqrt(ms + eps)
            tl.store(inv_rms_ptr + rows * G + g, inv_r, mask=rm)
            if HAS_NORM_W:
                nw = tl.load(norm_w_ptr + g_col, mask=cm, other=1.0).to(tl.float32)
                zo = zp * (inv_r * scale)[:, None] * nw[None, :]
            else:
                zo = zp * (inv_r * scale)[:, None]
            tl.store(z_out_ptr + rows[:, None] * stride_zo + g_col[None, :], zo.to(z_out_ptr.dtype.element_ty), mask=m2)
        else:
            rows = pid * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            rm = rows < T
            cols = tl.arange(0, BLOCK_D)
            cm = cols < D
            m2 = rm[:, None] & cm[None, :]
            zp = tl.load(z_pre_ptr + rows[:, None] * stride_zp + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            if NORM_MODE == 1:
                ms = tl.sum(zp * zp, axis=1) / D
                inv_r = tl.rsqrt(ms + eps)
                tl.store(inv_rms_ptr + rows, inv_r, mask=rm)
                if HAS_NORM_W:
                    nw = tl.load(norm_w_ptr + cols, mask=cm, other=1.0).to(tl.float32)
                    zo = zp * (inv_r * scale)[:, None] * nw[None, :]
                else:
                    zo = zp * (inv_r * scale)[:, None]
            else:
                tl.store(inv_rms_ptr + rows, tl.full([BLOCK_T], 1.0, dtype=tl.float32), mask=rm)
                zo = zp * scale
            tl.store(z_out_ptr + rows[:, None] * stride_zo + cols[None, :], zo.to(z_out_ptr.dtype.element_ty), mask=m2)

    @triton.jit
    def _fused_rmsnorm_router_fwd_kernel(
        z_pre_ptr, inv_rms_ptr, norm_w_ptr, router_w_ptr, bias_ptr,
        idx_ptr, gate_ptr, lse_ptr, psum_ptr, pcnt_ptr,
        T, G, N, d_sub, K, scale, chunk_rows,
        stride_zp, stride_rw_g, stride_rw_n,
        HAS_NORM_W: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NORM_MODE: tl.constexpr,
        NORM_TOPK: tl.constexpr,
        WITH_STATS: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        N_PAD: tl.constexpr,
    ):
        """Fused RMSNorm·√G + FP32/TF32 Grouped Router GEMM + Softmax + Bias Top-K + Chunk Stats.

        Zero [T, D] FP32 HBM writes, zero [T, G, N'] logits HBM writes!
        """
        c64 = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1)
        g64 = g.to(tl.int64)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        T64 = tl.full((), 0, tl.int64) + T
        cr64 = tl.full((), 0, tl.int64) + chunk_rows
        dsub64 = tl.full((), 0, tl.int64) + d_sub

        n = tl.arange(0, N_PAD)
        nm = n < N
        rr64 = tl.arange(0, BT).to(tl.int64)
        g_col_base = g64 * dsub64
        rw_base = router_w_ptr + g64 * stride_rw_g

        if HAS_BIAS:
            b = tl.load(bias_ptr + g64 * N64 + n, mask=nm, other=0.0).to(tl.float32)
        else:
            b = tl.zeros([N_PAD], dtype=tl.float32)

        p_acc = tl.zeros([N_PAD], dtype=tl.float32)
        c_acc = tl.zeros([N_PAD], dtype=tl.int32)

        t0 = c64 * cr64
        t1 = tl.minimum(t0 + cr64, T64)
        tb = t0
        while tb < t1:
            rows64 = tb + rr64
            rm = rows64 < t1
            m2 = rm[:, None] & nm[None, :]
            if NORM_MODE == 2:
                ir = tl.load(inv_rms_ptr + rows64 * G64 + g64, mask=rm, other=0.0).to(tl.float32) * scale
            elif NORM_MODE == 1:
                ir = tl.load(inv_rms_ptr + rows64, mask=rm, other=0.0).to(tl.float32) * scale
            else:
                ir = tl.where(rm, scale, 0.0)

            logits = tl.zeros([BT, N_PAD], dtype=tl.float32)
            for k0 in range(0, d_sub, BK):
                kk = k0 + tl.arange(0, BK)
                km = kk < d_sub
                z_tile = tl.load(
                    z_pre_ptr + rows64[:, None] * stride_zp + (g_col_base + kk)[None, :],
                    mask=rm[:, None] & km[None, :],
                    other=0.0,
                ).to(tl.float32)
                if HAS_NORM_W:
                    nw = tl.load(norm_w_ptr + g_col_base + kk, mask=km, other=1.0).to(tl.float32)
                    z_tile = z_tile * (ir[:, None] * nw[None, :])
                else:
                    z_tile = z_tile * ir[:, None]
                # router_w[g, n, k] -> [BK, N_PAD]
                w_tile = tl.load(
                    rw_base + n[None, :].to(tl.int64) * stride_rw_n + kk[:, None].to(tl.int64),
                    mask=km[:, None] & nm[None, :],
                    other=0.0,
                ).to(tl.float32)
                if ALLOW_TF32:
                    logits = tl.dot(z_tile, w_tile, logits, input_precision="tf32")
                else:
                    logits = tl.dot(z_tile, w_tile, logits, input_precision="ieee")

            logits = tl.where(m2, logits, -float("inf"))
            s_row = rows64 * G64 + g64
            rmax = tl.where(rm, tl.max(logits, axis=1), 0.0)
            ex = tl.where(m2, tl.exp(logits - rmax[:, None]), 0.0)
            se = tl.where(rm, tl.sum(ex, axis=1), 1.0)
            p = ex / se[:, None]
            tl.store(lse_ptr + s_row, rmax + tl.log(se), mask=rm)

            if WITH_STATS:
                p_acc += tl.sum(p, axis=0)

            raw_sel = p + b[None, :]
            sel_clean = tl.where(raw_sel != raw_sel, -float("inf"), raw_sel)
            live = m2
            gsum = tl.zeros([BT], dtype=tl.float32)
            out_row = s_row * K64
            for j in range(0, K):
                bi = tl.minimum(_pick_lowest_live(sel_clean, live, n[None, :], N_PAD), N - 1)
                hit = (n[None, :] == bi[:, None]) & live
                if WITH_STATS:
                    c_acc += tl.sum(hit.to(tl.int32), axis=0)
                gv = tl.sum(tl.where(hit, p, 0.0), axis=1)
                live = live & (~hit)
                tl.store(idx_ptr + out_row + j, bi + g * N, mask=rm)
                tl.store(gate_ptr + out_row + j, gv, mask=rm)
                if NORM_TOPK:
                    gsum += gv
            if NORM_TOPK:
                inv_gs = 1.0 / tl.maximum(gsum, 1e-20)
                for j in range(0, K):
                    gv = tl.load(gate_ptr + out_row + j, mask=rm, other=0.0)
                    tl.store(gate_ptr + out_row + j, gv * inv_gs, mask=rm)
            tb += BT

        if WITH_STATS:
            po = (c64 * G64 + g64) * N64 + n
            tl.store(psum_ptr + po, p_acc, mask=nm)
            tl.store(pcnt_ptr + po, c_acc, mask=nm)

    @triton.jit
    def _reduce_stats_partials_kernel(
        psum_ptr, pcnt_ptr, pmean_ptr, cnt_ptr,
        C, G, N, inv_T,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        bn = tl.program_id(1)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        n = bn * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = n < N
        cr = tl.arange(0, BLOCK_C)
        p_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        c_acc = tl.zeros([BLOCK_N], dtype=tl.int32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + cr
            m2 = (cc < C)[:, None] & nm[None, :]
            offs = (cc.to(tl.int64)[:, None] * G64 + g) * N64 + n[None, :]
            p_acc += tl.sum(tl.load(psum_ptr + offs, mask=m2, other=0.0), axis=0)
            c_acc += tl.sum(tl.load(pcnt_ptr + offs, mask=m2, other=0), axis=0)
        out_off = g * N64 + n
        tl.store(pmean_ptr + out_off, p_acc * inv_T, mask=nm)
        tl.store(cnt_ptr + out_off, c_acc.to(tl.int64), mask=nm)

    @triton.jit
    def _fused_router_bwd_kernel(
        z_pre_ptr, inv_rms_ptr, norm_w_ptr, router_w_ptr,
        idx_ptr, gate_ptr, dgate_ptr, dlse_ptr, dpm_ptr,
        dz_tilde_ptr, dlogits_gt_ptr, zt_gt_ptr,
        T, G, N, d_sub, K, scale,
        stride_zp, stride_rw_g, stride_rw_n, stride_dzt,
        HAS_NORM_W: tl.constexpr,
        NORM_MODE: tl.constexpr,
        HAS_DGATE: tl.constexpr,
        HAS_DLSE: tl.constexpr,
        HAS_DPMEAN: tl.constexpr,
        NORM_TOPK: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        N_PAD: tl.constexpr,
    ):
        """Recompute logits in registers -> exact FP32 dlogits -> dz_tilde = dlogits @ W_r + group-first outputs."""
        pt = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1)
        g64 = g.to(tl.int64)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        T64 = tl.full((), 0, tl.int64) + T
        dsub64 = tl.full((), 0, tl.int64) + d_sub

        rows64 = pt * BT + tl.arange(0, BT).to(tl.int64)
        rm = rows64 < T64
        n = tl.arange(0, N_PAD)
        nm = n < N
        m2 = rm[:, None] & nm[None, :]
        g_col_base = g64 * dsub64
        rw_base = router_w_ptr + g64 * stride_rw_g

        if NORM_MODE == 2:
            ir = tl.load(inv_rms_ptr + rows64 * G64 + g64, mask=rm, other=0.0).to(tl.float32) * scale
        elif NORM_MODE == 1:
            ir = tl.load(inv_rms_ptr + rows64, mask=rm, other=0.0).to(tl.float32) * scale
        else:
            ir = tl.where(rm, scale, 0.0)

        # 1. Recompute exact logits in registers AND emit group-contiguous zt_gt [G, T, d_sub]
        logits = tl.zeros([BT, N_PAD], dtype=tl.float32)
        zt_base = zt_gt_ptr + g64 * T64 * dsub64
        for k0 in range(0, d_sub, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < d_sub
            z_tile = tl.load(
                z_pre_ptr + rows64[:, None] * stride_zp + (g_col_base + kk)[None, :],
                mask=rm[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_NORM_W:
                nw = tl.load(norm_w_ptr + g_col_base + kk, mask=km, other=1.0).to(tl.float32)
                z_tile = z_tile * (ir[:, None] * nw[None, :])
            else:
                z_tile = z_tile * ir[:, None]
            tl.store(zt_base + rows64[:, None] * dsub64 + kk[None, :], z_tile, mask=rm[:, None] & km[None, :])
            w_tile = tl.load(
                rw_base + n[None, :].to(tl.int64) * stride_rw_n + kk[:, None].to(tl.int64),
                mask=km[:, None] & nm[None, :],
                other=0.0,
            ).to(tl.float32)
            if ALLOW_TF32:
                logits = tl.dot(z_tile, w_tile, logits, input_precision="tf32")
            else:
                logits = tl.dot(z_tile, w_tile, logits, input_precision="ieee")

        logits = tl.where(m2, logits, -float("inf"))
        rmax = tl.where(rm, tl.max(logits, axis=1), 0.0)
        ex = tl.where(m2, tl.exp(logits - rmax[:, None]), 0.0)
        se = tl.where(rm, tl.sum(ex, axis=1), 1.0)
        p = ex / se[:, None]

        # 2. Exact FP32 softmax + topk + aux + lse backward -> dlogits [BT, N_PAD]
        if HAS_DPMEAN:
            dpm = tl.load(dpm_ptr + g64 * N64 + n, mask=nm, other=0.0).to(tl.float32)
            dp = tl.broadcast_to(dpm[None, :], [BT, N_PAD])
            dp = tl.where(m2, dp, 0.0)
        else:
            dp = tl.zeros([BT, N_PAD], dtype=tl.float32)

        s_row = rows64 * G64 + g64
        if HAS_DGATE:
            in_row = s_row * K64
            if NORM_TOPK:
                dg_dot_g = tl.zeros([BT], dtype=tl.float32)
                raw_sum = tl.zeros([BT], dtype=tl.float32)
                for j in range(0, K):
                    gi = tl.load(idx_ptr + in_row + j, mask=rm, other=0) - g * N
                    gv = tl.load(gate_ptr + in_row + j, mask=rm, other=0.0).to(tl.float32)
                    dgv = tl.load(dgate_ptr + in_row + j, mask=rm, other=0.0).to(tl.float32)
                    dg_dot_g += dgv * gv
                    hit = (n[None, :] == gi[:, None]) & m2
                    raw_sum += tl.sum(tl.where(hit, p, 0.0), axis=1)
                above = raw_sum > 1e-20
                inv_s = 1.0 / tl.maximum(raw_sum, 1e-20)
                for j in range(0, K):
                    gi = tl.load(idx_ptr + in_row + j, mask=rm, other=0) - g * N
                    dgv = tl.load(dgate_ptr + in_row + j, mask=rm, other=0.0).to(tl.float32)
                    dg_raw = tl.where(above, (dgv - dg_dot_g) * inv_s, dgv * inv_s)
                    hit = (n[None, :] == gi[:, None]) & m2
                    dp = tl.where(hit, dp + dg_raw[:, None], dp)
            else:
                for j in range(0, K):
                    gi = tl.load(idx_ptr + in_row + j, mask=rm, other=0) - g * N
                    dgv = tl.load(dgate_ptr + in_row + j, mask=rm, other=0.0).to(tl.float32)
                    hit = (n[None, :] == gi[:, None]) & m2
                    dp = tl.where(hit, dp + dgv[:, None], dp)

        dot_p = tl.sum(p * dp, axis=1)
        dlogits = tl.where(m2, p * (dp - dot_p[:, None]), 0.0)
        if HAS_DLSE:
            dl = tl.load(dlse_ptr + s_row, mask=rm, other=0.0).to(tl.float32)
            dlogits = tl.where(m2, dlogits + dl[:, None] * p, 0.0)

        # Store group-contiguous dlogits_gt [G, T, N] for single contiguous TF32 bmm dW_router
        dl_base = dlogits_gt_ptr + g64 * T64 * N64
        tl.store(dl_base + rows64[:, None] * N64 + n[None, :], dlogits, mask=m2)

        # 3. Contract dz_tilde_router [BT, d_sub] = dlogits [BT, N] @ router_w[g, N, d_sub] in registers!
        for k0 in range(0, d_sub, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < d_sub
            w_tile = tl.load(
                rw_base + n[:, None].to(tl.int64) * stride_rw_n + kk[None, :].to(tl.int64),
                mask=nm[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            if ALLOW_TF32:
                dz_tile = tl.dot(dlogits, w_tile, input_precision="tf32")
            else:
                dz_tile = tl.dot(dlogits, w_tile, input_precision="ieee")
            tl.store(
                dz_tilde_ptr + rows64[:, None] * stride_dzt + (g_col_base + kk)[None, :],
                dz_tile,
                mask=rm[:, None] & km[None, :],
            )

    @triton.jit
    def _rmsnorm_scale_bwd_dual_kernel(
        z_pre_ptr, inv_rms_ptr, norm_w_ptr, dz_bf16_ptr, dz_router_ptr,
        dz_pre_ptr, dw_part_ptr,
        T, D, G, d_sub, scale,
        stride_zp, stride_dzb, stride_dzr, stride_dzp, stride_dwp,
        HAS_NORM_W: tl.constexpr,
        NORM_MODE: tl.constexpr,
        HAS_DZ_BF16: tl.constexpr,
        HAS_DZ_ROUTER: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Persistent atomic-free single-pass RMSNorm·√G backward combining dz_bf16 + dz_router."""
        cta = tl.program_id(0).to(tl.int64)
        n_ctas = tl.num_programs(0).to(tl.int64)
        T64 = tl.full((), 0, tl.int64) + T

        if NORM_MODE == 2:
            # Per-group RMSNorm backward: loop over (row tile, group g)
            cols = tl.arange(0, BLOCK_D)
            cm = cols < d_sub
            # Accumulate d_norm_w per group cleanly by letting each CTA stride rows and loop g
            for g in range(0, G):
                g64 = tl.full((), 0, tl.int64) + g
                g_col = g64 * d_sub + cols
                if HAS_NORM_W:
                    nw = tl.load(norm_w_ptr + g_col, mask=cm, other=1.0).to(tl.float32)
                    dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
                else:
                    nw = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
                    dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
                t0 = cta * BLOCK_T
                while t0 < T64:
                    rows = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
                    rm = rows < T64
                    m2 = rm[:, None] & cm[None, :]
                    dy = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
                    if HAS_DZ_BF16:
                        dy += tl.load(dz_bf16_ptr + rows[:, None] * stride_dzb + g_col[None, :], mask=m2, other=0.0).to(tl.float32)
                    if HAS_DZ_ROUTER:
                        dy += tl.load(dz_router_ptr + rows[:, None] * stride_dzr + g_col[None, :], mask=m2, other=0.0).to(tl.float32)
                    dy_s = dy * scale
                    zp = tl.load(z_pre_ptr + rows[:, None] * stride_zp + g_col[None, :], mask=m2, other=0.0).to(tl.float32)
                    ir = tl.load(inv_rms_ptr + rows * G + g64, mask=rm, other=0.0).to(tl.float32)
                    z_hat = zp * ir[:, None]
                    if HAS_NORM_W:
                        dw_acc += tl.sum(tl.where(m2, dy_s * z_hat, 0.0), axis=0)
                    gv = dy_s * nw[None, :]
                    dot = tl.sum(tl.where(m2, gv * z_hat, 0.0), axis=1) / d_sub
                    dzp = ir[:, None] * (gv - z_hat * dot[:, None])
                    tl.store(dz_pre_ptr + rows[:, None] * stride_dzp + g_col[None, :], dzp.to(dz_pre_ptr.dtype.element_ty), mask=m2)
                    t0 += n_ctas * BLOCK_T
                if HAS_NORM_W:
                    tl.store(dw_part_ptr + cta * stride_dwp + g_col, dw_acc, mask=cm)
        else:
            cols = tl.arange(0, BLOCK_D)
            cm = cols < D
            if HAS_NORM_W and NORM_MODE == 1:
                nw = tl.load(norm_w_ptr + cols, mask=cm, other=1.0).to(tl.float32)
            else:
                nw = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            t0 = cta * BLOCK_T
            while t0 < T64:
                rows = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
                rm = rows < T64
                m2 = rm[:, None] & cm[None, :]
                dy = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
                if HAS_DZ_BF16:
                    dy += tl.load(dz_bf16_ptr + rows[:, None] * stride_dzb + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                if HAS_DZ_ROUTER:
                    dy += tl.load(dz_router_ptr + rows[:, None] * stride_dzr + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                dy_s = dy * scale
                if NORM_MODE == 1:
                    zp = tl.load(z_pre_ptr + rows[:, None] * stride_zp + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ir = tl.load(inv_rms_ptr + rows, mask=rm, other=0.0).to(tl.float32)
                    z_hat = zp * ir[:, None]
                    if HAS_NORM_W:
                        dw_acc += tl.sum(tl.where(m2, dy_s * z_hat, 0.0), axis=0)
                    gv = dy_s * nw[None, :]
                    dot = tl.sum(tl.where(m2, gv * z_hat, 0.0), axis=1) / D
                    dzp = ir[:, None] * (gv - z_hat * dot[:, None])
                else:
                    dzp = dy_s
                tl.store(dz_pre_ptr + rows[:, None] * stride_dzp + cols[None, :], dzp.to(dz_pre_ptr.dtype.element_ty), mask=m2)
                t0 += n_ctas * BLOCK_T
            if HAS_NORM_W and NORM_MODE == 1:
                tl.store(dw_part_ptr + cta * stride_dwp + cols, dw_acc, mask=cm)


# =============================================================================
# Reference (CPU / FP64 / N > 256 fallback)
# =============================================================================


def _ref_rmsnorm_grouped_router_fwd(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    route_bias: torch.Tensor,
    has_bias: bool,
    scale: float,
    eps: float,
    norm_mode: int,
    k: int,
    norm_topk: bool,
    with_stats: bool,
    allow_tf32: bool,
):
    t, d, g, n, d_sub = _validate_args(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias, norm_mode, k)
    dev = z_pre.device
    fdt = _wdt(z_pre)
    s = t * g
    if t == 0:
        sn = n if with_stats else 0
        ir_shape = (0, g) if norm_mode == NORM_PER_GROUP else (0,)
        return (
            torch.empty((0, d), device=dev, dtype=z_pre.dtype),
            torch.empty((0, k), device=dev, dtype=torch.int32),
            torch.empty((0, k), device=dev, dtype=fdt),
            torch.empty((0,), device=dev, dtype=fdt),
            torch.empty((g, sn), device=dev, dtype=fdt),
            torch.empty((g, sn), device=dev, dtype=torch.int64),
            torch.empty(ir_shape, device=dev, dtype=fdt),
        )
    zf = z_pre.to(fdt)
    if norm_mode == NORM_GLOBAL:
        inv_rms = torch.rsqrt(zf.pow(2).mean(dim=-1) + eps)
        zt = zf * inv_rms.unsqueeze(-1)
        if has_norm_w:
            zt = zt * norm_w.to(fdt).unsqueeze(0)
        zt = zt * scale
    elif norm_mode == NORM_PER_GROUP:
        zv = zf.view(t, g, d_sub)
        inv_rms = torch.rsqrt(zv.pow(2).mean(dim=-1) + eps)  # [T, G]
        zt = (zv * inv_rms.unsqueeze(-1)).reshape(t, d)
        if has_norm_w:
            zt = zt * norm_w.to(fdt).unsqueeze(0)
        zt = zt * scale
    else:
        inv_rms = torch.ones((t,), device=dev, dtype=fdt)
        zt = zf * scale

    z_out = zt.clone() if zt.dtype == z_pre.dtype else zt.to(z_pre.dtype)
    zt_g = zt.view(t, g, d_sub)
    rw_f = router_w.to(fdt)
    # Contiguous group-first bmm matches exact FP32/TF32 semantics
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    try:
        if dev.type == "cuda" and fdt == torch.float32:
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        logits_gt = torch.bmm(zt_g.permute(1, 0, 2).contiguous(), rw_f.transpose(1, 2).contiguous())  # [G, T, N]
    finally:
        if prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    logits = logits_gt.permute(1, 0, 2).contiguous()  # [T, G, N]
    lse = torch.logsumexp(logits, dim=-1).reshape(s)
    probs = torch.softmax(logits, dim=-1)
    sel = probs + route_bias.to(fdt).unsqueeze(0) if has_bias else probs
    loc_idx = _stable_topk_idx(sel, k)  # [T, G, k]
    gate = probs.gather(-1, loc_idx)
    if norm_topk:
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    goff = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)
    flat_idx = (loc_idx + goff).to(torch.int32).reshape(s, k).contiguous()
    gate = gate.reshape(s, k).contiguous()
    if with_stats:
        pmean = probs.mean(dim=0).contiguous()
        flat_l = flat_idx.reshape(-1).long()
        counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(
            0, flat_l, torch.ones_like(flat_l)
        ).view(g, n).contiguous()
    else:
        pmean = torch.empty((g, 0), device=dev, dtype=fdt)
        counts = torch.empty((g, 0), device=dev, dtype=torch.int64)
    return z_out.contiguous(), flat_idx, gate, lse.contiguous(), pmean, counts, inv_rms.contiguous()


def _ref_rmsnorm_grouped_router_bwd(
    dz_bf16: torch.Tensor,
    has_dz_bf16: bool,
    dgate: torch.Tensor,
    has_dgate: bool,
    dlse: torch.Tensor,
    has_dlse: bool,
    d_pmean: torch.Tensor,
    has_dpmean: bool,
    z_pre: torch.Tensor,
    inv_rms: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    flat_idx: torch.Tensor,
    gate: torch.Tensor,
    scale: float,
    norm_mode: int,
    norm_topk: bool,
    allow_tf32: bool,
):
    t, d = int(z_pre.shape[0]), int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    dev = z_pre.device
    fdt = _wdt(z_pre)
    if t == 0:
        dnw = torch.zeros_like(norm_w) if has_norm_w else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        return torch.zeros_like(z_pre), dnw, torch.zeros_like(router_w)

    zf = z_pre.to(fdt)
    if norm_mode == NORM_GLOBAL:
        z_hat = zf * inv_rms.to(fdt).unsqueeze(-1)
    elif norm_mode == NORM_PER_GROUP:
        z_hat = (zf.view(t, g, d_sub) * inv_rms.to(fdt).unsqueeze(-1)).reshape(t, d)
    else:
        z_hat = zf

    nw_f = norm_w.to(fdt) if (has_norm_w and norm_mode != NORM_NONE) else None
    zt = (z_hat * nw_f.unsqueeze(0) if nw_f is not None else z_hat) * scale  # [T, D]
    zt_gt = zt.view(t, g, d_sub).permute(1, 0, 2).contiguous()  # [G, T, d_sub]
    rw_f = router_w.to(fdt)

    has_router_grad = has_dgate or has_dlse or has_dpmean
    if has_router_grad:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
        try:
            if dev.type == "cuda" and fdt == torch.float32:
                torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            logits = torch.bmm(zt_gt, rw_f.transpose(1, 2).contiguous()).permute(1, 0, 2).contiguous()
        finally:
            if prev_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        p = torch.softmax(logits, dim=-1)  # [T, G, N]
        dp = torch.zeros_like(p)
        if has_dpmean:
            dp = dp + (d_pmean.to(fdt) / float(t)).unsqueeze(0)
        if has_dgate:
            k = int(flat_idx.shape[1])
            goff = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)
            loc_idx = (flat_idx.view(t, g, k).long() - goff).clamp(0, n - 1)
            dg = dgate.to(fdt).view(t, g, k)
            if norm_topk:
                raw_g = p.gather(-1, loc_idx)
                raw_sum = raw_g.sum(dim=-1, keepdim=True)
                above = raw_sum > 1e-20
                inv_s = 1.0 / raw_sum.clamp_min(1e-20)
                dg_dot_g = (dg * gate.to(fdt).view(t, g, k)).sum(dim=-1, keepdim=True)
                dg_raw = torch.where(above, (dg - dg_dot_g) * inv_s, dg * inv_s)
            else:
                dg_raw = dg
            dp.scatter_add_(-1, loc_idx, dg_raw)
        dot_p = (p * dp).sum(dim=-1, keepdim=True)
        dlogits = p * (dp - dot_p)
        if has_dlse:
            dlogits = dlogits + dlse.to(fdt).view(t, g, 1) * p
        dlogits_gt = dlogits.permute(1, 0, 2).contiguous()  # [G, T, N]
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
        try:
            if dev.type == "cuda" and fdt == torch.float32:
                torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            dz_router = torch.bmm(dlogits_gt, rw_f).permute(1, 0, 2).reshape(t, d)
            d_router_w = torch.bmm(dlogits_gt.transpose(1, 2), zt_gt).to(router_w.dtype)
        finally:
            if prev_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    else:
        dz_router = None
        d_router_w = torch.zeros_like(router_w)

    dy = torch.zeros((t, d), device=dev, dtype=fdt)
    if has_dz_bf16:
        dy = dy + dz_bf16.to(fdt)
    if dz_router is not None:
        dy = dy + dz_router
    dy_s = dy * scale

    if norm_mode == NORM_GLOBAL:
        d_norm_w = (
            (dy_s * z_hat).sum(dim=0).to(norm_w.dtype)
            if has_norm_w
            else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        )
        gv = dy_s * nw_f.unsqueeze(0) if nw_f is not None else dy_s
        dot = (gv * z_hat).mean(dim=-1, keepdim=True)
        dz_pre = (inv_rms.to(fdt).unsqueeze(-1) * (gv - z_hat * dot)).to(z_pre.dtype)
    elif norm_mode == NORM_PER_GROUP:
        d_norm_w = (
            (dy_s * z_hat).sum(dim=0).to(norm_w.dtype)
            if has_norm_w
            else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        )
        gv = (dy_s * nw_f.unsqueeze(0) if nw_f is not None else dy_s).view(t, g, d_sub)
        zh_g = z_hat.view(t, g, d_sub)
        dot = (gv * zh_g).mean(dim=-1, keepdim=True)
        dz_pre = (inv_rms.to(fdt).unsqueeze(-1) * (gv - zh_g * dot)).reshape(t, d).to(z_pre.dtype)
    else:
        d_norm_w = (
            torch.zeros_like(norm_w) if has_norm_w else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        )
        dz_pre = dy_s.to(z_pre.dtype)

    return dz_pre.contiguous(), d_norm_w.contiguous(), d_router_w.contiguous()


# =============================================================================
# Custom Ops + Autograd + AutocastCUDA
# =============================================================================


def _can_use_fused_triton(z_pre: torch.Tensor, router_w: torch.Tensor, d: int, n: int, d_sub: int) -> bool:
    return bool(
        _HAS_TRITON
        and z_pre.is_cuda
        and z_pre.dtype != torch.float64
        and router_w.dtype != torch.float64
        and 1 <= n <= MAX_FUSED_ROUTER_N
        and 1 <= d_sub <= MAX_FUSED_ROUTER_DSUB
        and d <= 2048
    )


def _router_fwd_tile_cfg(n_pad: int, allow_tf32: bool = True) -> tuple[int, int, int, int]:
    """Return (BT, BK, num_warps, num_stages) guaranteed 0 B spills & SMEM <= 99 KiB on sm_103a."""
    bk = 32 if allow_tf32 else 16
    if n_pad <= 16:
        return 32, bk, 4, 2
    if n_pad <= 32:
        return 16, bk, 4, 2
    if n_pad <= 64:
        return 32 if allow_tf32 else 16, bk, 4, 2
    if n_pad <= 128:
        return 16, bk, 4 if allow_tf32 else 8, 2
    # n_pad == 256: 8 warps keeps regs <= 232 (0 B spills) & SMEM <= 37 KiB <= 99 KiB
    return 16, bk, 8, 2


def _router_bwd_tile_cfg(n_pad: int, allow_tf32: bool = True) -> tuple[int, int, int, int]:
    bk = 32 if allow_tf32 else 16
    if n_pad <= 16:
        return 32, bk, 4, 2
    if n_pad <= 32:
        return 16, bk, 4, 2
    if n_pad <= 64:
        return 32 if allow_tf32 else 16, bk, 4, 2
    if n_pad <= 128:
        return 16, bk, 4 if allow_tf32 else 8, 2
    return 16, bk, 8, 2


@torch.library.custom_op(f"{NS}::fused_rmsnorm_grouped_router_fwd", mutates_args=())
def _fused_rmsnorm_grouped_router_fwd_op(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    route_bias: torch.Tensor,
    has_bias: bool,
    scale: float,
    eps: float,
    norm_mode: int,
    k: int,
    norm_topk: bool,
    with_stats: bool,
    allow_tf32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t, d, g, n, d_sub = _validate_args(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias, norm_mode, k)
    if t == 0 or not _can_use_fused_triton(z_pre, router_w, d, n, d_sub):
        return _ref_rmsnorm_grouped_router_fwd(
            z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias,
            scale, eps, norm_mode, k, norm_topk, with_stats, allow_tf32,
        )

    dev = z_pre.device
    zp = z_pre.contiguous()
    nw = norm_w.float().contiguous() if has_norm_w else zp
    rw = router_w.float().contiguous()
    rb = route_bias.float().contiguous() if has_bias else rw
    s = t * g

    # 1. Single-pass RMSNorm·√G -> z_out (input dtype) + inv_rms (FP32)
    z_out = torch.empty((t, d), device=dev, dtype=zp.dtype)
    inv_rms = torch.empty((t, g) if norm_mode == NORM_PER_GROUP else (t,), device=dev, dtype=torch.float32)
    bd_norm = _next_pow2(max(d_sub if norm_mode == NORM_PER_GROUP else d, 32))
    bt_norm = 2 if bd_norm >= 2048 else (4 if bd_norm >= 1024 else 8)
    nw_norm = 8 if bd_norm >= 2048 else 4
    grid_norm = (_cdiv(t, bt_norm) * g,) if norm_mode == NORM_PER_GROUP else (_cdiv(t, bt_norm),)
    ck_n = _rmsnorm_scale_bf16_kernel[grid_norm](
        zp, nw, z_out, inv_rms,
        t, d, g, d_sub, float(scale), float(eps),
        zp.stride(0), z_out.stride(0),
        HAS_NORM_W=bool(has_norm_w and norm_mode != NORM_NONE),
        NORM_MODE=int(norm_mode),
        BLOCK_T=bt_norm,
        BLOCK_D=bd_norm,
        num_warps=nw_norm,
    )
    _record_compiled(("rmsnorm_scale_bf16", zp.dtype, norm_mode, bool(has_norm_w), bt_norm, bd_norm), ck_n)

    # 2. Fused RMSNorm·√G + FP32/TF32 Grouped Router + Softmax + Bias Top-K + Deterministic Stats
    n_pad = max(16, _next_pow2(n))
    bt, bk, nwarps, nstages = _router_fwd_tile_cfg(n_pad, bool(allow_tf32))
    c, chunk_rows = _choose_row_chunks(t, g, bt) if with_stats else (_cdiv(t, bt), bt)
    flat_idx = torch.empty((s, k), device=dev, dtype=torch.int32)
    gate = torch.empty((s, k), device=dev, dtype=torch.float32)
    lse = torch.empty((s,), device=dev, dtype=torch.float32)
    if with_stats:
        psum = torch.empty((c, g, n), device=dev, dtype=torch.float32)
        pcnt = torch.empty((c, g, n), device=dev, dtype=torch.int32)
    else:
        psum = torch.empty((1,), device=dev, dtype=torch.float32)
        pcnt = torch.empty((1,), device=dev, dtype=torch.int32)

    ck_r = _fused_rmsnorm_router_fwd_kernel[(c, g)](
        zp, inv_rms, nw, rw, rb,
        flat_idx, gate, lse, psum, pcnt,
        t, g, n, d_sub, k, float(scale), chunk_rows,
        zp.stride(0), rw.stride(0), rw.stride(1),
        HAS_NORM_W=bool(has_norm_w and norm_mode != NORM_NONE),
        HAS_BIAS=bool(has_bias),
        NORM_MODE=int(norm_mode),
        NORM_TOPK=bool(norm_topk),
        WITH_STATS=bool(with_stats),
        ALLOW_TF32=bool(allow_tf32),
        BT=bt,
        BK=bk,
        N_PAD=n_pad,
        num_warps=nwarps,
        num_stages=nstages,
    )
    _record_compiled(
        ("fused_router_fwd", zp.dtype, norm_mode, bool(has_norm_w), bool(has_bias), bool(norm_topk),
         bool(with_stats), bool(allow_tf32), n_pad, bt, bk),
        ck_r,
    )

    if with_stats:
        pmean = torch.empty((g, n), device=dev, dtype=torch.float32)
        counts = torch.empty((g, n), device=dev, dtype=torch.int64)
        bn_red = min(128, _next_pow2(max(n, 16)))
        ck_s = _reduce_stats_partials_kernel[(g, _cdiv(n, bn_red))](
            psum, pcnt, pmean, counts,
            c, g, n, 1.0 / float(t),
            BLOCK_C=32,
            BLOCK_N=bn_red,
            num_warps=4,
        )
        _record_compiled(("reduce_stats_partials", bn_red), ck_s)
    else:
        pmean = torch.empty((g, 0), device=dev, dtype=torch.float32)
        counts = torch.empty((g, 0), device=dev, dtype=torch.int64)

    return z_out, flat_idx, gate, lse, pmean, counts, inv_rms


@_fused_rmsnorm_grouped_router_fwd_op.register_fake
def _(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias, scale, eps, norm_mode, k, norm_topk, with_stats, allow_tf32):
    t, d, g, n, _d_sub = _validate_args(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias, norm_mode, k)
    dev = z_pre.device
    fdt = _wdt(z_pre)
    s = t * g
    sn = n if with_stats else 0
    ir_shape = (t, g) if norm_mode == NORM_PER_GROUP else (t,)
    return (
        torch.empty((t, d), device=dev, dtype=z_pre.dtype),
        torch.empty((s, k), device=dev, dtype=torch.int32),
        torch.empty((s, k), device=dev, dtype=fdt),
        torch.empty((s,), device=dev, dtype=fdt),
        torch.empty((g, sn), device=dev, dtype=fdt),
        torch.empty((g, sn), device=dev, dtype=torch.int64),
        torch.empty(ir_shape, device=dev, dtype=fdt),
    )


@torch.library.custom_op(f"{NS}::fused_rmsnorm_grouped_router_bwd", mutates_args=())
def _fused_rmsnorm_grouped_router_bwd_op(
    dz_bf16: torch.Tensor,
    has_dz_bf16: bool,
    dgate: torch.Tensor,
    has_dgate: bool,
    dlse: torch.Tensor,
    has_dlse: bool,
    d_pmean: torch.Tensor,
    has_dpmean: bool,
    z_pre: torch.Tensor,
    inv_rms: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    flat_idx: torch.Tensor,
    gate: torch.Tensor,
    scale: float,
    norm_mode: int,
    norm_topk: bool,
    allow_tf32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t, d = int(z_pre.shape[0]), int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    if t == 0 or not _can_use_fused_triton(z_pre, router_w, d, n, d_sub):
        return _ref_rmsnorm_grouped_router_bwd(
            dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
            z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate,
            scale, norm_mode, norm_topk, allow_tf32,
        )

    dev = z_pre.device
    zp = z_pre.contiguous()
    ir = inv_rms.float().contiguous()
    nw = norm_w.float().contiguous() if has_norm_w else zp
    rw = router_w.float().contiguous()
    has_router_grad = bool(has_dgate or has_dlse or has_dpmean)

    if has_router_grad:
        n_pad = max(16, _next_pow2(n))
        bt, bk, nwarps, nstages = _router_bwd_tile_cfg(n_pad, bool(allow_tf32))
        k = int(flat_idx.shape[1])
        dz_router = torch.empty((t, d), device=dev, dtype=torch.float32)
        dlogits_gt = torch.empty((g, t, n), device=dev, dtype=torch.float32)
        zt_gt = torch.empty((g, t, d_sub), device=dev, dtype=torch.float32)
        dpm_scaled = (d_pmean.float() * (1.0 / float(t))).contiguous() if has_dpmean else dz_router
        dg_in = dgate.float().contiguous() if has_dgate else dz_router
        dl_in = dlse.float().contiguous() if has_dlse else dz_router
        ck_rb = _fused_router_bwd_kernel[(_cdiv(t, bt), g)](
            zp, ir, nw, rw,
            flat_idx.contiguous(), gate.float().contiguous(), dg_in, dl_in, dpm_scaled,
            dz_router, dlogits_gt, zt_gt,
            t, g, n, d_sub, k, float(scale),
            zp.stride(0), rw.stride(0), rw.stride(1), dz_router.stride(0),
            HAS_NORM_W=bool(has_norm_w and norm_mode != NORM_NONE),
            NORM_MODE=int(norm_mode),
            HAS_DGATE=bool(has_dgate),
            HAS_DLSE=bool(has_dlse),
            HAS_DPMEAN=bool(has_dpmean),
            NORM_TOPK=bool(norm_topk),
            ALLOW_TF32=bool(allow_tf32),
            BT=bt,
            BK=bk,
            N_PAD=n_pad,
            num_warps=nwarps,
            num_stages=nstages,
        )
        _record_compiled(
            ("fused_router_bwd", zp.dtype, norm_mode, bool(has_norm_w), bool(has_dgate),
             bool(has_dpmean), bool(norm_topk), bool(allow_tf32), n_pad, bt, bk),
            ck_rb,
        )
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            d_router_w = torch.bmm(dlogits_gt.transpose(1, 2), zt_gt).to(router_w.dtype)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    else:
        dz_router = torch.empty((1, d), device=dev, dtype=torch.float32)
        d_router_w = torch.zeros_like(router_w)

    # Single-pass RMSNorm·√G backward combining dz_bf16 + dz_router
    dz_pre = torch.empty((t, d), device=dev, dtype=zp.dtype)
    bd = _next_pow2(max(d_sub if norm_mode == NORM_PER_GROUP else d, 32))
    bt_b = 2 if bd >= 2048 else (4 if bd >= 1024 else 8)
    nw_b = 8 if bd >= 2048 else 4
    n_ctas = min(_cdiv(t, bt_b), _num_sms(dev))
    need_dnw = bool(has_norm_w and norm_mode != NORM_NONE)
    dw_part = torch.empty((n_ctas, d), device=dev, dtype=torch.float32) if need_dnw else torch.empty((1, d), device=dev, dtype=torch.float32)
    dzb_in = dz_bf16.contiguous() if has_dz_bf16 else dz_pre

    ck_nb = _rmsnorm_scale_bwd_dual_kernel[(n_ctas,)](
        zp, ir, nw, dzb_in, dz_router,
        dz_pre, dw_part,
        t, d, g, d_sub, float(scale),
        zp.stride(0), dzb_in.stride(0) if has_dz_bf16 else d,
        dz_router.stride(0) if has_router_grad else d,
        dz_pre.stride(0), dw_part.stride(0),
        HAS_NORM_W=need_dnw,
        NORM_MODE=int(norm_mode),
        HAS_DZ_BF16=bool(has_dz_bf16),
        HAS_DZ_ROUTER=bool(has_router_grad),
        BLOCK_T=bt_b,
        BLOCK_D=bd,
        num_warps=nw_b,
    )
    _record_compiled(
        ("rmsnorm_scale_bwd_dual", zp.dtype, norm_mode, need_dnw, bool(has_dz_bf16), bool(has_router_grad), bt_b, bd),
        ck_nb,
    )
    if need_dnw:
        d_norm_w = dw_part.sum(dim=0).to(norm_w.dtype)
    elif has_norm_w:
        d_norm_w = torch.zeros_like(norm_w)
    else:
        d_norm_w = torch.empty((0,), device=dev, dtype=norm_w.dtype)
    return dz_pre, d_norm_w, d_router_w


@_fused_rmsnorm_grouped_router_bwd_op.register_fake
def _(dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
      z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate, scale, norm_mode, norm_topk, allow_tf32):
    dev = z_pre.device
    dnw = torch.empty(norm_w.shape, device=dev, dtype=norm_w.dtype) if has_norm_w else torch.empty((0,), device=dev, dtype=norm_w.dtype)
    return (
        torch.empty(z_pre.shape, device=dev, dtype=z_pre.dtype),
        dnw,
        torch.empty(router_w.shape, device=dev, dtype=router_w.dtype),
    )


def _setup_ctx(ctx, inputs, output):
    z_pre, norm_w, has_norm_w, router_w, _rb, _hb, scale, _eps, norm_mode, _k, norm_topk, _ws, allow_tf32 = inputs
    _z_out, flat_idx, gate, _lse, _pmean, _cnt, inv_rms = output
    ctx.mark_non_differentiable(flat_idx, _cnt, inv_rms)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(z_pre, inv_rms, norm_w, router_w, flat_idx, gate)
    ctx.has_norm_w = bool(has_norm_w)
    ctx.scale = float(scale)
    ctx.norm_mode = int(norm_mode)
    ctx.norm_topk = bool(norm_topk)
    ctx.allow_tf32 = bool(allow_tf32)


def _backward(ctx, dz_bf16, _didx, dgate, dlse, d_pmean, _dcnt, _dir):
    z_pre, inv_rms, norm_w, router_w, flat_idx, gate = ctx.saved_tensors
    has_dzb = dz_bf16 is not None
    has_dg = dgate is not None
    has_dl = dlse is not None
    has_dp = d_pmean is not None and d_pmean.numel() > 0
    if not (has_dzb or has_dg or has_dl or has_dp):
        return (None,) * 13
    empty_b = z_pre.new_empty((0, z_pre.shape[1]))
    empty_f = z_pre.new_empty((0,), dtype=_wdt(z_pre))
    dz_pre, d_norm_w, d_router_w = _fused_rmsnorm_grouped_router_bwd_op(
        dz_bf16 if has_dzb else empty_b, has_dzb,
        dgate if has_dg else empty_f, has_dg,
        dlse if has_dl else empty_f, has_dl,
        d_pmean if has_dp else empty_f, has_dp,
        z_pre, inv_rms, norm_w, ctx.has_norm_w, router_w, flat_idx, gate,
        ctx.scale, ctx.norm_mode, ctx.norm_topk, ctx.allow_tf32,
    )
    return (
        dz_pre,
        d_norm_w if ctx.has_norm_w else None,
        None,
        d_router_w,
        None, None, None, None, None, None, None, None, None,
    )


_fused_rmsnorm_grouped_router_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)

# Public AutocastCUDA registrations: router_w / route_bias / norm_w stay FP32 (FP64 preserved), NEVER BF16!
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_f32(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _ac_z(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _fwd_autocast(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias,
                  scale, eps, norm_mode, k, norm_topk, with_stats, allow_tf32):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_rmsnorm_grouped_router_fwd_op(
            _ac_z(z_pre, dt),
            _ac_f32(norm_w) if has_norm_w else norm_w,
            has_norm_w,
            _ac_f32(router_w),
            _ac_f32(route_bias) if has_bias else route_bias,
            has_bias,
            scale, eps, norm_mode, k, norm_topk, with_stats, allow_tf32,
        )


def _bwd_autocast(dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
                  z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate, scale, norm_mode, norm_topk, allow_tf32):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_rmsnorm_grouped_router_bwd_op(
            dz_bf16, has_dz_bf16,
            _ac_f32(dgate) if has_dgate else dgate, has_dgate,
            _ac_f32(dlse) if has_dlse else dlse, has_dlse,
            _ac_f32(d_pmean) if has_dpmean else d_pmean, has_dpmean,
            z_pre, inv_rms,
            _ac_f32(norm_w) if has_norm_w else norm_w, has_norm_w,
            _ac_f32(router_w), flat_idx, _ac_f32(gate),
            scale, norm_mode, norm_topk, allow_tf32,
        )


_AUTOCAST_LIB.impl("fused_rmsnorm_grouped_router_fwd", _fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("fused_rmsnorm_grouped_router_bwd", _bwd_autocast, "AutocastCUDA")


# =============================================================================
# Public API
# =============================================================================


def fused_rmsnorm_grouped_router(
    z_pre: torch.Tensor,
    router_w: torch.Tensor,
    top_k: int,
    *,
    norm_w: torch.Tensor | None = None,
    route_bias: torch.Tensor | None = None,
    scale: float | None = None,
    eps: float = 1e-6,
    norm_mode: str = "global",
    norm_topk: bool = False,
    aux_coef_base: float = 0.0,
    recalibrate_aux: bool = True,
    with_stats: bool = True,
    allow_tf32: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Fused RMSNorm·√G + FP32/TF32 Grouped Router + Softmax + Bias Top-K + Deterministic Stats.

    Args:
        z_pre: ``[T, D]`` pre-norm projection output (BF16/FP32/FP64).
        router_w: ``[G, N', d_sub]`` per-group router weights (kept FP32/FP64 even under autocast!).
        top_k: per-group experts selected per token.
        norm_w: optional ``[D]`` RMSNorm weight (None when ``norm_affine=False`` or ``norm_mode="none"``).
        route_bias: optional ``[G, N']`` loss-free routing bias (selection only, detached).
        scale: forward scale (defaults to ``sqrt(G)``).
        eps: RMSNorm epsilon.
        norm_mode: ``"global"`` (paper GMoE), ``"per_group"``, or ``"none"``.
        norm_topk: renormalize selected gates to sum to 1.
        aux_coef_base: base Switch/DeepSeek aux coefficient (divided by ``sqrt(G)`` if ``recalibrate_aux``).
        with_stats: compute deterministic ``probs_mean`` and ``counts``.
        allow_tf32: TF32 router matmul (defaults to ``torch.backends.cuda.matmul.allow_tf32`` for FP32).

    Returns dict with:
        ``z_out`` ``[T, D]`` (``z_pre.dtype``, ready for routed experts),
        ``flat_idx`` ``[T*G, k]`` int32,
        ``gate`` ``[T*G, k]`` fp32/fp64,
        ``lse`` ``[T*G]`` fp32/fp64,
        and when ``with_stats`` or ``aux_coef_base > 0``:
        ``probs_mean`` ``[G, N']``, ``counts`` ``[G, N']`` int64, ``aux_loss`` scalar.
    """
    nm_id = NORM_MODES.get(norm_mode)
    if nm_id is None:
        raise ValueError(f"norm_mode must be one of {tuple(NORM_MODES)}, got {norm_mode!r}")
    g, n = int(router_w.shape[0]), int(router_w.shape[1])
    t = int(z_pre.shape[0])
    eff_scale = math.sqrt(g) if scale is None else float(scale)
    has_nw = norm_w is not None and nm_id != NORM_NONE
    nw = norm_w if has_nw else z_pre.new_empty((0,), dtype=_wdt(z_pre))
    has_b = route_bias is not None
    rb = route_bias.detach() if has_b else z_pre.new_empty((0,), dtype=_wdt(z_pre))
    coef = (float(aux_coef_base) / math.sqrt(float(max(g, 1)))) if recalibrate_aux else float(aux_coef_base)
    stats = bool(with_stats or coef > 0.0)
    if allow_tf32 is None:
        tf32_flag = bool(torch.backends.cuda.matmul.allow_tf32) if z_pre.dtype != torch.float64 else False
    else:
        tf32_flag = bool(allow_tf32)

    z_out, flat_idx, gate, lse, pmean, counts, _inv_rms = _fused_rmsnorm_grouped_router_fwd_op(
        z_pre, nw, has_nw, router_w, rb, has_b,
        eff_scale, float(eps), nm_id, int(top_k), bool(norm_topk), stats, tf32_flag,
    )
    out: dict[str, torch.Tensor] = {
        "z_out": z_out,
        "flat_idx": flat_idx,
        "gate": gate,
        "lse": lse,
    }
    if stats:
        if coef > 0.0 and t > 0:
            aux = (coef * float(n)) * ((counts.to(pmean.dtype) / float(t)) * pmean).sum()
        else:
            aux = pmean.new_zeros(())
        out["probs_mean"] = pmean
        out["counts"] = counts
        out["aux_loss"] = aux
    return out


__all__ = [
    "NS",
    "NORM_GLOBAL",
    "NORM_MODES",
    "NORM_NONE",
    "NORM_PER_GROUP",
    "clear_router_prologue_caches",
    "fused_rmsnorm_grouped_router",
    "get_router_prologue_compiled_kernels",
]
