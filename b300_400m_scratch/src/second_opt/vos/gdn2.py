"""B300-Optimized Bidirectional Frame-Chunk Gated DeltaNet-2 (`FrameChunkGatedDeltaNet2`).

Zero-external-dependency implementation of NVIDIA's Gated DeltaNet-2 (`arXiv:2605.22791`)
tailored to 3D Video Object Segmentation (`~400M` `CorrGDN2-2048x8`, `docs/gen6_arch_spec.md` §5.2):

  - **Exact `4 x d_model^2` Tier-1 Linear Parity:** Separate bias-free `wq, wk, wv, wo`
    `nn.Linear` projections (`100%` `FP8Linear`/`MXFP8` & single-block `NorOKLS(2048)` compatible!).
  - **Bidirectional Occlusion-Freezing Frame-Chunk WY Recurrence:**
    - `n_heads` split cleanly into `n_fwd = n_heads // 2` forward-in-time (`0 -> T-1`) and
      `n_bwd = n_heads - n_fwd` backward-in-time (`T-1 -> 0`) heads (or all causal forward heads
      when `bidirectional=False` for `O(1)`-memory streaming rollout across `T=1..360` frames!).
    - Decoupled channel-wise retention `a_t in (0, 1)^{d_h}`, generalized Householder key-erase
      `b_t in (0, 2)^{d_h}` (strictly contractive `||I - diag(sqrt(b_eff)) G_t diag(sqrt(b_eff))||_2 <= 1`
      because salience-weighted unit-norm keys guarantee `0 <= G_t <= I`!), and value-write
      `w_t in (0, 1)^{d_h}` (`~0.11M` aux params/layer at `d=2048`).
    - Occlusion freeze: multiplies erase/write by frame visibility `v_t` (`v_0 = 1.0` pinned) so
      occluded frames preserve `S_t = Diag(a_t) S_{t-1}` with zero background corruption!
  - **Ultra-Fast Fused B300 Triton Execution (`<= 6 ms` fwd+bwd @ `(4, 8, 32, 32, 2048)`, `O(1)` state in `T`):**
    1. Fused zero-atomic `gdn2_qkv_prep_v1` (SiLU + L2-norm + 2D-Spatial-RoPE + `sqrt_pi` + layout transpose).
    2. Batched BF16 Tensor-Core frame summaries `G_t = K_w^T K_w`, `U_t = K_w^T V_w`, readout `O_t = Q_t S_t`.
    3. Fused zero-atomic FP32-state `gdn2_state_scan_v1` (`128x128` tiled Tensor Core scan).
    4. Fused zero-atomic `gdn2_out_norm_skip_v1` (`o_mem + d_skip * v_sp` + per-head RMSNorm + transpose).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import _RoPECacheMixin, apply_3d_rope_pytorch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _prefix_state(states: torch.Tensor, final: torch.Tensor, n_fwd_heads: int) -> torch.Tensor:
    """Shared causal registers can read only the prompt. Kernels index a packed B,H,D,D tensor."""
    if states.shape[1] > 1 and n_fwd_heads == states.shape[2]:
        return states[:, 0].contiguous()
    return final.contiguous()


def _dot_prec(dtype: torch.dtype) -> str:
    return "ieee" if dtype == torch.float32 else "tf32"


# =============================================================================
# 1. Exact PyTorch Reference & Fused Zero-Atomic B300 Triton Kernels
# =============================================================================


def gdn2_state_scan_pytorch(
    G: torch.Tensor,                    # [B, T, H, D, D] symmetric key Gram (0 <= G <= I)
    U: torch.Tensor,                    # [B, T, H, D, D] key-value chunk summary
    a: torch.Tensor,                    # [B, T, H, D] retention in (0, 1)
    sb: torch.Tensor,                   # [B, T, H, D] sqrt(b_eff) in [0, sqrt(2))
    w: torch.Tensor,                    # [B, T, H, D] write gate w_eff in [0, 1)
    init_state: torch.Tensor | None = None,  # [B, H, D, D]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference for the decoupled GDN2 frame-chunk matrix recurrence.

    Recurrence for `t = 0 .. T-1`:
        S_dec = diag(a_t) @ S_{t-1}
        X     = diag(sb_t) @ S_dec
        S_t   = S_dec - diag(sb_t) @ (G_t @ X) + U_t @ diag(w_t)
    Returns `(S_all [B, T, H, D, D] in G.dtype, S_final [B, H, D, D] in FP32)`.
    """
    B, T, H, D, _ = G.shape
    Gf = G.float()
    Uf = U.float()
    af = a.float()
    sbf = sb.float()
    wf = w.float()
    S = (
        init_state.float().clone()
        if init_state is not None
        else torch.zeros((B, H, D, D), device=G.device, dtype=torch.float32)
    )
    states: list[torch.Tensor] = []
    for t in range(T):
        S_dec = af[:, t, :, :, None] * S
        sb_t = sbf[:, t, :, :, None]
        X = sb_t * S_dec
        GX = torch.matmul(Gf[:, t], X)
        S = S_dec - sb_t * GX + Uf[:, t] * wf[:, t, :, None, :]
        states.append(S.to(dtype=G.dtype))
    return torch.stack(states, dim=1), S


if _HAS_TRITON:

    # -------------------------------------------------------------------------
    # Kernel A (Gen 6C P2-1): 2D-Retiled Zero-Atomic QKV Prep
    #   Grid: (cdiv(N, BLOCK_N_TOK), cdiv(H, BLOCK_H), B * T)
    #   Eliminates 16-head x 256KB L2 scatter thrash with contiguous token bursts!
    # -------------------------------------------------------------------------

    @triton.jit
    def _gdn2_qkv_prep_fwd_kernel(
        q_ptr, k_ptr, v_ptr,            # [B, T*N, H, D] (stride_b handles n_prefix zero-copy!)
        spi_ptr,                        # [B, T, N, H] FP32
        cos_ptr, sin_ptr,               # [T*N, HALF_D] FP32 (unused if not USE_ROPE)
        q_out_ptr, kw_out_ptr, vw_out_ptr,  # [B, T, H, N, D] contiguous
        rstd_q_ptr, rstd_k_ptr,         # [B*T*N, H] FP32
        sq_b, sk_b, sv_b,
        T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        btn_offs = bt * N64 + n_offs

        # Load RoPE cos/sin ONCE for all BLOCK_H heads!
        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + tn_offs[:, None] * (H64 * D64)
        k_b_base = b * sk_b + tn_offs[:, None] * (H64 * D64)
        v_b_base = b * sv_b + tn_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                k_base = k_b_base + h64 * D64
                v_base = v_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                # 1. Q: SiLU + exact L2-norm + 2D-RoPE -> contiguous [BLOCK_N_TOK, D] burst!
                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sq1 = q1 * tl.sigmoid(q1)
                sq2 = q2 * tl.sigmoid(q2)
                qn = tl.maximum(tl.sqrt(tl.sum(sq1 * sq1 + sq2 * sq2, axis=1)), 1e-6)
                rstd_q = 1.0 / qn
                tl.store(rstd_q_ptr + btn_offs * H64 + h64, rstd_q, mask=n_mask)
                uq1 = sq1 * rstd_q[:, None]
                uq2 = sq2 * rstd_q[:, None]
                if USE_ROPE:
                    rq1 = uq1 * cos - uq2 * sin
                    rq2 = uq1 * sin + uq2 * cos
                else:
                    rq1 = uq1
                    rq2 = uq2
                tl.store(q_out_ptr + out_base + d_offs[None, :], rq1, mask=m)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], rq2, mask=m)

                # 2. K: SiLU + exact L2-norm + 2D-RoPE + sqrt_pi -> contiguous burst!
                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sk1 = k1 * tl.sigmoid(k1)
                sk2 = k2 * tl.sigmoid(k2)
                kn = tl.maximum(tl.sqrt(tl.sum(sk1 * sk1 + sk2 * sk2, axis=1)), 1e-6)
                rstd_k = 1.0 / kn
                tl.store(rstd_k_ptr + btn_offs * H64 + h64, rstd_k, mask=n_mask)
                uk1 = sk1 * rstd_k[:, None]
                uk2 = sk2 * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1 = uk1
                    rk2 = uk2
                tl.store(kw_out_ptr + out_base + d_offs[None, :], rk1 * spi[:, None], mask=m)
                tl.store(kw_out_ptr + out_base + HD64 + d_offs[None, :], rk2 * spi[:, None], mask=m)

                # 3. V: sqrt_pi + transpose -> contiguous burst!
                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                tl.store(vw_out_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
                tl.store(vw_out_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)

    @triton.jit
    def _gdn2_qkv_prep_bwd_kernel(
        q_ptr, k_ptr, v_ptr,
        spi_ptr, rstd_q_ptr, rstd_k_ptr,
        cos_ptr, sin_ptr,
        dq_out_ptr, dkw_out_ptr, dvw_out_ptr,
        dq_in_ptr, dk_in_ptr, dv_in_ptr,
        dspi_ptr,
        sq_b, sk_b, sv_b,
        T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """2D-retiled zero-atomic fused backward for QKV prep."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + tn_offs[:, None] * (H64 * D64)
        k_b_base = b * sk_b + tn_offs[:, None] * (H64 * D64)
        v_b_base = b * sv_b + tn_offs[:, None] * (H64 * D64)
        din_b_base = btn_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                k_base = k_b_base + h64 * D64
                v_base = v_b_base + h64 * D64
                din_base = din_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)

                # 1. V backward + d_sqrt_pi from V
                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dvw1 = tl.load(dvw_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dvw2 = tl.load(dvw_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dspi = tl.sum(dvw1 * v1 + dvw2 * v2, axis=1)
                tl.store(dv_in_ptr + din_base + d_offs[None, :], dvw1 * spi[:, None], mask=m)
                tl.store(dv_in_ptr + din_base + HD64 + d_offs[None, :], dvw2 * spi[:, None], mask=m)

                # 2. K backward + d_sqrt_pi from K
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sig_k1 = tl.sigmoid(k1)
                sig_k2 = tl.sigmoid(k2)
                rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uk1 = (k1 * sig_k1) * rstd_k[:, None]
                uk2 = (k2 * sig_k2) * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1 = uk1
                    rk2 = uk2
                dkw1 = tl.load(dkw_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dkw2 = tl.load(dkw_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dspi += tl.sum(dkw1 * rk1 + dkw2 * rk2, axis=1)
                tl.store(dspi_ptr + btn_offs * H64 + h64, dspi, mask=n_mask)

                drk1 = dkw1 * spi[:, None]
                drk2 = dkw2 * spi[:, None]
                if USE_ROPE:
                    duk1 = drk1 * cos + drk2 * sin
                    duk2 = -drk1 * sin + drk2 * cos
                else:
                    duk1 = drk1
                    duk2 = drk2
                dot_k = tl.where(rstd_k < 999999.0, tl.sum(duk1 * uk1 + duk2 * uk2, axis=1), 0.0)
                dsk1 = (duk1 - uk1 * dot_k[:, None]) * rstd_k[:, None]
                dsk2 = (duk2 - uk2 * dot_k[:, None]) * rstd_k[:, None]
                dk1 = dsk1 * (sig_k1 * (1.0 + k1 * (1.0 - sig_k1)))
                dk2 = dsk2 * (sig_k2 * (1.0 + k2 * (1.0 - sig_k2)))
                tl.store(dk_in_ptr + din_base + d_offs[None, :], dk1, mask=m)
                tl.store(dk_in_ptr + din_base + HD64 + d_offs[None, :], dk2, mask=m)

                # 3. Q backward
                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sig_q1 = tl.sigmoid(q1)
                sig_q2 = tl.sigmoid(q2)
                rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uq1 = (q1 * sig_q1) * rstd_q[:, None]
                uq2 = (q2 * sig_q2) * rstd_q[:, None]
                drq1 = tl.load(dq_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                drq2 = tl.load(dq_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_ROPE:
                    duq1 = drq1 * cos + drq2 * sin
                    duq2 = -drq1 * sin + drq2 * cos
                else:
                    duq1 = drq1
                    duq2 = drq2
                dot_q = tl.where(rstd_q < 999999.0, tl.sum(duq1 * uq1 + duq2 * uq2, axis=1), 0.0)
                dsq1 = (duq1 - uq1 * dot_q[:, None]) * rstd_q[:, None]
                dsq2 = (duq2 - uq2 * dot_q[:, None]) * rstd_q[:, None]
                dq1 = dsq1 * (sig_q1 * (1.0 + q1 * (1.0 - sig_q1)))
                dq2 = dsq2 * (sig_q2 * (1.0 + q2 * (1.0 - sig_q2)))
                tl.store(dq_in_ptr + din_base + d_offs[None, :], dq1, mask=m)
                tl.store(dq_in_ptr + din_base + HD64 + d_offs[None, :], dq2, mask=m)

    @torch.library.custom_op("second_opt::gdn2_qkv_prep_v2_fwd", mutates_args=())
    def _gdn2_qkv_prep_v1_fwd_op(
        q_sp: torch.Tensor,             # [B, T*N, H, D] (contiguous along dims 1..3; arbitrary stride(0)!)
        k_sp: torch.Tensor,
        v_sp: torch.Tensor,
        sqrt_pi: torch.Tensor,          # [B, T, N, H] FP32
        cos: torch.Tensor,              # [T*N, D//2] FP32
        sin: torch.Tensor,              # [T*N, D//2] FP32
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _TN, H, D = q_sp.shape
        HALF_D = D // 2
        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D and t.stride(1) == H * D)
        qc = q_sp if inner_ok(q_sp) else q_sp.contiguous()
        kc = k_sp if inner_ok(k_sp) else k_sp.contiguous()
        vc = v_sp if inner_ok(v_sp) else v_sp.contiguous()
        spic = sqrt_pi.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        q_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        kw_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        vw_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        rstd_q = torch.empty((B * T * N, H), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((B * T * N, H), device=qc.device, dtype=torch.float32)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
        _gdn2_qkv_prep_fwd_kernel[grid](
            qc, kc, vc, spic, cosc, sinc,
            q_out, kw_out, vw_out, rstd_q, rstd_k,
            qc.stride(0), kc.stride(0), vc.stride(0),
            T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return q_out, kw_out, vw_out, rstd_q, rstd_k

    @_gdn2_qkv_prep_v1_fwd_op.register_fake
    def _(q_sp, k_sp, v_sp, sqrt_pi, cos, sin, T, N, use_rope):
        B, _TN, H, D = q_sp.shape
        return (
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B * T * N, H), device=q_sp.device, dtype=torch.float32),
            torch.empty((B * T * N, H), device=q_sp.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::gdn2_qkv_prep_v2_bwd", mutates_args=())
    def _gdn2_qkv_prep_v1_bwd_op(
        q_sp: torch.Tensor,
        k_sp: torch.Tensor,
        v_sp: torch.Tensor,
        sqrt_pi: torch.Tensor,
        rstd_q: torch.Tensor,
        rstd_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        dq_out: torch.Tensor,
        dkw_out: torch.Tensor,
        dvw_out: torch.Tensor,
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, TN, H, D = q_sp.shape
        HALF_D = D // 2
        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D and t.stride(1) == H * D)
        qc = q_sp if inner_ok(q_sp) else q_sp.contiguous()
        kc = k_sp if inner_ok(k_sp) else k_sp.contiguous()
        vc = v_sp if inner_ok(v_sp) else v_sp.contiguous()
        spic = sqrt_pi.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        dq_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dk_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dv_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dspi = torch.empty((B, T, N, H), device=qc.device, dtype=torch.float32)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
        _gdn2_qkv_prep_bwd_kernel[grid](
            qc, kc, vc, spic, rstd_q.contiguous(), rstd_k.contiguous(), cosc, sinc,
            dq_out.contiguous(), dkw_out.contiguous(), dvw_out.contiguous(),
            dq_in, dk_in, dv_in, dspi,
            qc.stride(0), kc.stride(0), vc.stride(0),
            T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return dq_in, dk_in, dv_in, dspi

    @_gdn2_qkv_prep_v1_bwd_op.register_fake
    def _(q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin, dq_out, dkw_out, dvw_out, T, N, use_rope):
        B, TN, H, D = q_sp.shape
        return (
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, N, H), device=q_sp.device, dtype=torch.float32),
        )

    def _qkv_prep_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q_sp, k_sp, v_sp, sqrt_pi, cos, sin, T, N, use_rope = inputs
        _qo, _kwo, _vwo, rstd_q, rstd_k = output
        ctx.save_for_backward(q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin)
        ctx.meta = (int(T), int(N), bool(use_rope))

    def _qkv_prep_bwd(ctx: Any, dqo, dkwo, dvwo, _drq, _drk):
        q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin = ctx.saved_tensors
        T, N, use_rope = ctx.meta
        B, _TN, H, D = q_sp.shape
        dq_arg = dqo if dqo is not None else torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        dkw_arg = dkwo if dkwo is not None else torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        dvw_arg = dvwo if dvwo is not None else torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        dq, dk, dv, dspi = _gdn2_qkv_prep_v1_bwd_op(
            q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin, dq_arg, dkw_arg, dvw_arg, T, N, use_rope
        )
        return dq, dk, dv, dspi, None, None, None, None, None

    _gdn2_qkv_prep_v1_fwd_op.register_autograd(_qkv_prep_bwd, setup_context=_qkv_prep_setup_ctx)

    # -------------------------------------------------------------------------
    # Kernel B (Gen 6C P2-1): 2D-Retiled Zero-Atomic Output Skip + RMSNorm + Transpose
    # -------------------------------------------------------------------------

    @triton.jit
    def _gdn2_out_norm_skip_fwd_kernel(
        om_ptr,                         # [B, T, H, N, D] contiguous
        v_ptr,                          # [B, T*N, H, D] (arbitrary stride_b!)
        w_ptr,                          # [D] FP32
        ds_ptr,                         # [H] FP32
        out_ptr,                        # [B, R + T*N, H, D] contiguous (writes at offset R!)
        rstd_ptr,                       # [B*T*N, H] FP32
        sv_b, so_b,
        R, T, N,
        H: tl.constexpr,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < D64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        btn_offs = bt * N64 + n_offs
        wn = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        v_b_base = b * sv_b + tn_offs[:, None] * (H64 * D64)
        out_b_base = b * so_b + (R64 + tn_offs[:, None]) * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                om_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64
                v_base = v_b_base + h64 * D64
                out_base = out_b_base + h64 * D64

                om = tl.load(om_ptr + om_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                vs = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                ds = tl.load(ds_ptr + h64).to(tl.float32)

                z = om + ds * vs
                ms = tl.sum(z * z, axis=1) / D
                rstd = tl.math.rsqrt(ms + eps)
                tl.store(rstd_ptr + btn_offs * H64 + h64, rstd, mask=n_mask)
                y = z * rstd[:, None] * wn[None, :]
                tl.store(out_ptr + out_base + d_offs[None, :], y, mask=m)

    @triton.jit
    def _gdn2_out_norm_skip_bwd_kernel(
        om_ptr, v_ptr, w_ptr, ds_ptr, dy_ptr, rstd_ptr,
        dom_ptr, dv_ptr, dw_part_ptr, dds_part_ptr,
        sv_b, sdy_b,
        R, T, N, N_TILES, N_SPLITS_N, N_H_TILES, BT,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """2D-retiled striped zero-atomic backward streaming sequentially along N per head."""
        pid_ns = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), D, tl.int64)
        BT64 = tl.full((), BT, tl.int64)
        NH64 = tl.full((), N_H_TILES, tl.int64)

        b = bt // T64
        t = bt % T64

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64
        wn = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                ds = tl.load(ds_ptr + h64).to(tl.float32)
                dds_h = tl.zeros((), dtype=tl.float32)
                om_head_base = (bt * H64 + h64) * (N64 * D64)

                for tile_n in range(pid_ns, N_TILES, N_SPLITS_N):
                    n_offs = tl.full((), 1, tl.int64) * tile_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
                    n_mask = n_offs < N64
                    m = n_mask[:, None] & d_mask[None, :]
                    tn_offs = t * N64 + n_offs
                    btn_offs = bt * N64 + n_offs

                    om_base = om_head_base + n_offs[:, None] * D64
                    v_base = b * sv_b + tn_offs[:, None] * (H64 * D64) + h64 * D64
                    dy_base = b * sdy_b + (R64 + tn_offs[:, None]) * (H64 * D64) + h64 * D64
                    dv_base = btn_offs[:, None] * (H64 * D64) + h64 * D64

                    om = tl.load(om_ptr + om_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    vs = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    dy = tl.load(dy_ptr + dy_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)

                    z = om + ds * vs
                    zh = z * rstd[:, None]
                    dw_acc += tl.sum(tl.where(m, dy * zh, 0.0), axis=0)
                    wdy = dy * wn[None, :]
                    c = tl.sum(wdy * zh, axis=1) / D
                    dz = (wdy - zh * c[:, None]) * rstd[:, None]
                    dds_h += tl.sum(tl.where(m, dz * vs, 0.0))

                    tl.store(dom_ptr + om_base + d_offs[None, :], dz, mask=m)
                    tl.store(dv_ptr + dv_base + d_offs[None, :], dz * ds, mask=m)

                tl.store(dds_part_ptr + (pid_ns * BT64 + bt) * H64 + h64, dds_h)

        prog_id = (pid_ns * BT64 + bt) * NH64 + pid_h
        tl.store(dw_part_ptr + prog_id * D64 + d_offs, dw_acc, mask=d_mask)

    @torch.library.custom_op("second_opt::gdn2_out_norm_skip_v3_fwd", mutates_args=())
    def _gdn2_out_norm_skip_v1_fwd_op(
        o_mem: torch.Tensor,            # [B, T, H, N, D]
        v_sp: torch.Tensor,             # [B, T*N, H, D]
        o_pre: torch.Tensor,            # [B, R, H, D] (empty if R == 0; fused zero-copy into out[:, :R]!)
        o_norm_w: torch.Tensor,         # [D]
        d_skip: torch.Tensor,           # [H]
        eps: float,
        n_prefix: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, N, D = o_mem.shape
        R = int(n_prefix)
        omc = o_mem.contiguous()
        inner_ok = v_sp.stride(3) == 1 and v_sp.stride(2) == D and v_sp.stride(1) == H * D
        vc = v_sp if inner_ok else v_sp.contiguous()
        wc = o_norm_w.float().contiguous()
        dsc = d_skip.float().contiguous()

        out = torch.empty((B, R + T * N, H, D), device=omc.device, dtype=omc.dtype)
        if R > 0:
            out[:, :R].copy_(o_pre)
        rstd = torch.empty((B * T * N, H), device=omc.device, dtype=torch.float32)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_D = triton.next_power_of_2(D)
        grid = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
        _gdn2_out_norm_skip_fwd_kernel[grid](
            omc, vc, wc, dsc, out, rstd,
            vc.stride(0), out.stride(0), R, T, N, H=H, D=D, eps=eps,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out, rstd

    @_gdn2_out_norm_skip_v1_fwd_op.register_fake
    def _(o_mem, v_sp, o_pre, o_norm_w, d_skip, eps, n_prefix):
        B, T, H, N, D = o_mem.shape
        return (
            torch.empty((B, int(n_prefix) + T * N, H, D), device=o_mem.device, dtype=o_mem.dtype),
            torch.empty((B * T * N, H), device=o_mem.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::gdn2_out_norm_skip_v3_bwd", mutates_args=())
    def _gdn2_out_norm_skip_v1_bwd_op(
        o_mem: torch.Tensor,
        v_sp: torch.Tensor,
        o_norm_w: torch.Tensor,
        d_skip: torch.Tensor,
        dy: torch.Tensor,
        rstd: torch.Tensor,
        n_prefix: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, N, D = o_mem.shape
        R = int(n_prefix)
        BT = B * T
        omc = o_mem.contiguous()
        inner_ok = v_sp.stride(3) == 1 and v_sp.stride(2) == D and v_sp.stride(1) == H * D
        vc = v_sp if inner_ok else v_sp.contiguous()
        wc = o_norm_w.float().contiguous()
        dsc = d_skip.float().contiguous()
        dyc = dy.contiguous()

        dom = torch.empty_like(omc)
        dv = torch.empty((B, T * N, H, D), device=omc.device, dtype=vc.dtype)
        do_pre = dyc[:, :R].clone() if R > 0 else omc.new_empty(0)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_D = triton.next_power_of_2(D)
        n_tiles = triton.cdiv(N, BLOCK_N_TOK)
        n_h_tiles = triton.cdiv(H, BLOCK_H)
        n_splits_n = min(n_tiles, max(1, 592 // max(1, BT * n_h_tiles)))

        dw_part = torch.empty((n_splits_n * BT * n_h_tiles, D), device=omc.device, dtype=torch.float32)
        dds_part = torch.empty((n_splits_n * BT, H), device=omc.device, dtype=torch.float32)

        grid = (n_splits_n, n_h_tiles, BT)
        _gdn2_out_norm_skip_bwd_kernel[grid](
            omc, vc, wc, dsc, dyc, rstd.contiguous(),
            dom, dv, dw_part, dds_part,
            vc.stride(0), dyc.stride(0), R, T, N, n_tiles, n_splits_n, n_h_tiles, BT,
            H=H, D=D, BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return dom, dv, do_pre, dw_part.sum(dim=0).to(dtype=o_norm_w.dtype), dds_part.sum(dim=0).to(dtype=d_skip.dtype)

    @_gdn2_out_norm_skip_v1_bwd_op.register_fake
    def _(o_mem, v_sp, o_norm_w, d_skip, dy, rstd, n_prefix):
        B, T, H, N, D = o_mem.shape
        R = int(n_prefix)
        return (
            torch.empty_like(o_mem),
            torch.empty((B, T * N, H, D), device=o_mem.device, dtype=v_sp.dtype),
            torch.empty((B, R, H, D), device=o_mem.device, dtype=dy.dtype) if R > 0 else o_mem.new_empty(0),
            torch.empty_like(o_norm_w),
            torch.empty_like(d_skip),
        )

    def _out_norm_skip_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        o_mem, v_sp, _o_pre, o_norm_w, d_skip, _eps, n_prefix = inputs
        _out, rstd = output
        ctx.save_for_backward(o_mem, v_sp, o_norm_w, d_skip, rstd)
        ctx.n_prefix = int(n_prefix)

    def _out_norm_skip_bwd(ctx: Any, dy, _drstd):
        o_mem, v_sp, o_norm_w, d_skip, rstd = ctx.saved_tensors
        R = ctx.n_prefix
        dom, dv, do_pre, dw, dds = _gdn2_out_norm_skip_v1_bwd_op(o_mem, v_sp, o_norm_w, d_skip, dy, rstd, R)
        return dom, dv, (do_pre if R > 0 else None), dw, dds, None, None

    _gdn2_out_norm_skip_v1_fwd_op.register_autograd(_out_norm_skip_bwd, setup_context=_out_norm_skip_setup_ctx)

    # -------------------------------------------------------------------------
    # Kernel C: Fused Zero-Atomic FP32-State 128x128 Frame-Chunk WY Scan
    # -------------------------------------------------------------------------

    @triton.jit
    def _gdn2_state_scan_fwd_d128_kernel(
        G_ptr,                          # [B, T, H, 128, 128]
        U_ptr,                          # [B, T, H, 128, 128]
        a_ptr,                          # [B, T, H, 128] FP32
        sb_ptr,                         # [B, T, H, 128] FP32
        w_ptr,                          # [B, T, H, 128] FP32
        init_ptr,                       # [B, H, 128, 128] FP32 (used if HAS_INIT)
        S_all_ptr,                      # [B, T, H, 128, 128] (G.dtype)
        S_fin_ptr,                      # [B, H, 128, 128] FP32
        T, H, N_FWD_HEADS,
        HAS_INIT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """FP32 register-resident 128x128 native bidirectional frame-chunk GDN2 forward scan."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b_idx = pid_bh // H
        h_idx = pid_bh % H
        H64 = tl.full((), H, tl.int64)
        T64 = tl.full((), T, tl.int64)
        is_bwd = h_idx >= N_FWD_HEADS

        r0 = tl.arange(0, 64).to(tl.int64)
        r1 = r0 + 64
        c_offs = pid_c * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_mask = c_offs < 128

        bh_mat = pid_bh * (128 * 128)
        if HAS_INIT:
            S0 = tl.load(init_ptr + bh_mat + r0[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            S1 = tl.load(init_ptr + bh_mat + r1[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
        else:
            S0 = tl.zeros((64, BLOCK_N), dtype=tl.float32)
            S1 = tl.zeros((64, BLOCK_N), dtype=tl.float32)

        for step in range(0, T):
            t = (T - 1 - step) if is_bwd else step
            t64 = tl.full((), 1, tl.int64) * t
            bth = (b_idx * T64 + t64) * H64 + h_idx
            vec_base = bth * 128
            mat_base = bth * (128 * 128)

            a0 = tl.load(a_ptr + vec_base + r0).to(tl.float32)
            a1 = tl.load(a_ptr + vec_base + r1).to(tl.float32)
            sb0 = tl.load(sb_ptr + vec_base + r0).to(tl.float32)
            sb1 = tl.load(sb_ptr + vec_base + r1).to(tl.float32)
            wc = tl.load(w_ptr + vec_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)

            S_dec0 = a0[:, None] * S0
            S_dec1 = a1[:, None] * S1
            X0 = sb0[:, None] * S_dec0
            X1 = sb1[:, None] * S_dec1

            G00 = tl.load(G_ptr + mat_base + r0[:, None] * 128 + r0[None, :])
            G01 = tl.load(G_ptr + mat_base + r0[:, None] * 128 + r1[None, :])
            G10 = tl.load(G_ptr + mat_base + r1[:, None] * 128 + r0[None, :])
            G11 = tl.load(G_ptr + mat_base + r1[:, None] * 128 + r1[None, :])

            X0_d = X0.to(G00.dtype)
            X1_d = X1.to(G00.dtype)
            GX0 = tl.dot(G00, X0_d, input_precision=PREC) + tl.dot(G01, X1_d, input_precision=PREC)
            GX1 = tl.dot(G10, X0_d, input_precision=PREC) + tl.dot(G11, X1_d, input_precision=PREC)

            U0 = tl.load(U_ptr + mat_base + r0[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            U1 = tl.load(U_ptr + mat_base + r1[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)

            S0 = S_dec0 - sb0[:, None] * GX0 + U0 * wc[None, :]
            S1 = S_dec1 - sb1[:, None] * GX1 + U1 * wc[None, :]

            tl.store(S_all_ptr + mat_base + r0[:, None] * 128 + c_offs[None, :], S0, mask=c_mask[None, :])
            tl.store(S_all_ptr + mat_base + r1[:, None] * 128 + c_offs[None, :], S1, mask=c_mask[None, :])

        tl.store(S_fin_ptr + bh_mat + r0[:, None] * 128 + c_offs[None, :], S0, mask=c_mask[None, :])
        tl.store(S_fin_ptr + bh_mat + r1[:, None] * 128 + c_offs[None, :], S1, mask=c_mask[None, :])

    @triton.jit
    def _gdn2_state_scan_fwd_small_kernel(
        G_ptr, U_ptr, a_ptr, sb_ptr, w_ptr, init_ptr,
        S_all_ptr, S_fin_ptr,
        T, H, N_FWD_HEADS,
        D: tl.constexpr,
        HAS_INIT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """FP32 register-resident native bidirectional frame-chunk GDN2 forward scan for D <= 64."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b_idx = pid_bh // H
        h_idx = pid_bh % H
        H64 = tl.full((), H, tl.int64)
        T64 = tl.full((), T, tl.int64)
        D64 = tl.full((), D, tl.int64)
        is_bwd = h_idx >= N_FWD_HEADS

        r_offs = tl.arange(0, D).to(tl.int64)
        c_offs = pid_c * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_mask = c_offs < D64

        bh_mat = pid_bh * (D64 * D64)
        if HAS_INIT:
            S = tl.load(init_ptr + bh_mat + r_offs[:, None] * D64 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
        else:
            S = tl.zeros((D, BLOCK_N), dtype=tl.float32)

        for step in range(0, T):
            t = (T - 1 - step) if is_bwd else step
            t64 = tl.full((), 1, tl.int64) * t
            bth = (b_idx * T64 + t64) * H64 + h_idx
            vec_base = bth * D64
            mat_base = bth * (D64 * D64)

            a_v = tl.load(a_ptr + vec_base + r_offs).to(tl.float32)
            sb_v = tl.load(sb_ptr + vec_base + r_offs).to(tl.float32)
            wc = tl.load(w_ptr + vec_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)

            S_dec = a_v[:, None] * S
            X = sb_v[:, None] * S_dec
            G_mat = tl.load(G_ptr + mat_base + r_offs[:, None] * D64 + r_offs[None, :])
            GX = tl.dot(G_mat, X.to(G_mat.dtype), input_precision=PREC)
            U_tile = tl.load(U_ptr + mat_base + r_offs[:, None] * D64 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            S = S_dec - sb_v[:, None] * GX + U_tile * wc[None, :]
            tl.store(S_all_ptr + mat_base + r_offs[:, None] * D64 + c_offs[None, :], S, mask=c_mask[None, :])

        tl.store(S_fin_ptr + bh_mat + r_offs[:, None] * D64 + c_offs[None, :], S, mask=c_mask[None, :])

    @triton.jit
    def _gdn2_state_scan_bwd_d128_kernel(
        G_ptr, U_ptr, a_ptr, sb_ptr, w_ptr, init_ptr, S_all_ptr,
        dS_all_ptr, dS_fin_ptr,
        dU_ptr, P_ptr, X_ptr,
        da_part_ptr, dsb_part_ptr, dw_ptr, d_init_ptr,
        T, H, N_FWD_HEADS,
        HAS_INIT: tl.constexpr,
        HAS_DS_FIN: tl.constexpr,
        N_COL_TILES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-atomic FP32 native bidirectional reverse scan backward for D=128."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b_idx = pid_bh // H
        h_idx = pid_bh % H
        H64 = tl.full((), H, tl.int64)
        T64 = tl.full((), T, tl.int64)
        is_bwd = h_idx >= N_FWD_HEADS

        r0 = tl.arange(0, 64).to(tl.int64)
        r1 = r0 + 64
        c_offs = pid_c * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_mask = c_offs < 128

        bh_mat = pid_bh * (128 * 128)
        if HAS_DS_FIN:
            dC0 = tl.load(dS_fin_ptr + bh_mat + r0[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            dC1 = tl.load(dS_fin_ptr + bh_mat + r1[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
        else:
            dC0 = tl.zeros((64, BLOCK_N), dtype=tl.float32)
            dC1 = tl.zeros((64, BLOCK_N), dtype=tl.float32)

        for step in range(0, T):
            t = step if is_bwd else (T - 1 - step)
            t64 = tl.full((), 1, tl.int64) * t
            bth = (b_idx * T64 + t64) * H64 + h_idx
            vec_base = bth * 128
            mat_base = bth * (128 * 128)
            part_base = (bth * N_COL_TILES + pid_c) * 128

            dS0 = tl.load(dS_all_ptr + mat_base + r0[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32) + dC0
            dS1 = tl.load(dS_all_ptr + mat_base + r1[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32) + dC1

            a0 = tl.load(a_ptr + vec_base + r0).to(tl.float32)
            a1 = tl.load(a_ptr + vec_base + r1).to(tl.float32)
            sb0 = tl.load(sb_ptr + vec_base + r0).to(tl.float32)
            sb1 = tl.load(sb_ptr + vec_base + r1).to(tl.float32)
            wc = tl.load(w_ptr + vec_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)

            U0 = tl.load(U_ptr + mat_base + r0[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            U1 = tl.load(U_ptr + mat_base + r1[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            tl.store(dU_ptr + mat_base + r0[:, None] * 128 + c_offs[None, :], dS0 * wc[None, :], mask=c_mask[None, :])
            tl.store(dU_ptr + mat_base + r1[:, None] * 128 + c_offs[None, :], dS1 * wc[None, :], mask=c_mask[None, :])
            dw_c = tl.sum(dS0 * U0, axis=0) + tl.sum(dS1 * U1, axis=0)
            tl.store(dw_ptr + vec_base + c_offs, dw_c, mask=c_mask)

            if step < (T - 1):
                t_prev = (t64 + 1) if is_bwd else (t64 - 1)
                prev_mat = ((b_idx * T64 + t_prev) * H64 + h_idx) * (128 * 128)
                Sp0 = tl.load(S_all_ptr + prev_mat + r0[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
                Sp1 = tl.load(S_all_ptr + prev_mat + r1[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            else:
                if HAS_INIT:
                    Sp0 = tl.load(init_ptr + bh_mat + r0[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
                    Sp1 = tl.load(init_ptr + bh_mat + r1[:, None] * 128 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
                else:
                    Sp0 = tl.zeros((64, BLOCK_N), dtype=tl.float32)
                    Sp1 = tl.zeros((64, BLOCK_N), dtype=tl.float32)

            S_dec0 = a0[:, None] * Sp0
            S_dec1 = a1[:, None] * Sp1
            X0 = sb0[:, None] * S_dec0
            X1 = sb1[:, None] * S_dec1
            P0 = sb0[:, None] * dS0
            P1 = sb1[:, None] * dS1

            tl.store(P_ptr + mat_base + r0[:, None] * 128 + c_offs[None, :], P0, mask=c_mask[None, :])
            tl.store(P_ptr + mat_base + r1[:, None] * 128 + c_offs[None, :], P1, mask=c_mask[None, :])
            tl.store(X_ptr + mat_base + r0[:, None] * 128 + c_offs[None, :], X0, mask=c_mask[None, :])
            tl.store(X_ptr + mat_base + r1[:, None] * 128 + c_offs[None, :], X1, mask=c_mask[None, :])

            G00 = tl.load(G_ptr + mat_base + r0[:, None] * 128 + r0[None, :])
            G01 = tl.load(G_ptr + mat_base + r0[:, None] * 128 + r1[None, :])
            G10 = tl.load(G_ptr + mat_base + r1[:, None] * 128 + r0[None, :])
            G11 = tl.load(G_ptr + mat_base + r1[:, None] * 128 + r1[None, :])

            X0_d = X0.to(G00.dtype)
            X1_d = X1.to(G00.dtype)
            P0_d = P0.to(G00.dtype)
            P1_d = P1.to(G00.dtype)

            GX0 = tl.dot(G00, X0_d, input_precision=PREC) + tl.dot(G01, X1_d, input_precision=PREC)
            GX1 = tl.dot(G10, X0_d, input_precision=PREC) + tl.dot(G11, X1_d, input_precision=PREC)
            GtP0 = tl.dot(tl.trans(G00), P0_d, input_precision=PREC) + tl.dot(tl.trans(G10), P1_d, input_precision=PREC)
            GtP1 = tl.dot(tl.trans(G01), P0_d, input_precision=PREC) + tl.dot(tl.trans(G11), P1_d, input_precision=PREC)

            dsb0 = -tl.sum(dS0 * GX0 + GtP0 * S_dec0, axis=1)
            dsb1 = -tl.sum(dS1 * GX1 + GtP1 * S_dec1, axis=1)
            tl.store(dsb_part_ptr + part_base + r0, dsb0)
            tl.store(dsb_part_ptr + part_base + r1, dsb1)

            dS_dec0 = dS0 - sb0[:, None] * GtP0
            dS_dec1 = dS1 - sb1[:, None] * GtP1
            da0 = tl.sum(dS_dec0 * Sp0, axis=1)
            da1 = tl.sum(dS_dec1 * Sp1, axis=1)
            tl.store(da_part_ptr + part_base + r0, da0)
            tl.store(da_part_ptr + part_base + r1, da1)

            dC0 = a0[:, None] * dS_dec0
            dC1 = a1[:, None] * dS_dec1

        if HAS_INIT:
            tl.store(d_init_ptr + bh_mat + r0[:, None] * 128 + c_offs[None, :], dC0, mask=c_mask[None, :])
            tl.store(d_init_ptr + bh_mat + r1[:, None] * 128 + c_offs[None, :], dC1, mask=c_mask[None, :])

    @triton.jit
    def _gdn2_state_scan_bwd_small_kernel(
        G_ptr, U_ptr, a_ptr, sb_ptr, w_ptr, init_ptr, S_all_ptr,
        dS_all_ptr, dS_fin_ptr,
        dU_ptr, P_ptr, X_ptr,
        da_part_ptr, dsb_part_ptr, dw_ptr, d_init_ptr,
        T, H, N_FWD_HEADS,
        D: tl.constexpr,
        HAS_INIT: tl.constexpr,
        HAS_DS_FIN: tl.constexpr,
        N_COL_TILES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-atomic FP32 native bidirectional reverse scan backward for D <= 64."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b_idx = pid_bh // H
        h_idx = pid_bh % H
        H64 = tl.full((), H, tl.int64)
        T64 = tl.full((), T, tl.int64)
        D64 = tl.full((), D, tl.int64)
        is_bwd = h_idx >= N_FWD_HEADS

        r_offs = tl.arange(0, D).to(tl.int64)
        c_offs = pid_c * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_mask = c_offs < D64

        bh_mat = pid_bh * (D64 * D64)
        if HAS_DS_FIN:
            dC = tl.load(dS_fin_ptr + bh_mat + r_offs[:, None] * D64 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
        else:
            dC = tl.zeros((D, BLOCK_N), dtype=tl.float32)

        for step in range(0, T):
            t = step if is_bwd else (T - 1 - step)
            t64 = tl.full((), 1, tl.int64) * t
            bth = (b_idx * T64 + t64) * H64 + h_idx
            vec_base = bth * D64
            mat_base = bth * (D64 * D64)
            part_base = (bth * N_COL_TILES + pid_c) * D64

            dS = tl.load(dS_all_ptr + mat_base + r_offs[:, None] * D64 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32) + dC
            a_v = tl.load(a_ptr + vec_base + r_offs).to(tl.float32)
            sb_v = tl.load(sb_ptr + vec_base + r_offs).to(tl.float32)
            wc = tl.load(w_ptr + vec_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)

            U_tile = tl.load(U_ptr + mat_base + r_offs[:, None] * D64 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            tl.store(dU_ptr + mat_base + r_offs[:, None] * D64 + c_offs[None, :], dS * wc[None, :], mask=c_mask[None, :])
            tl.store(dw_ptr + vec_base + c_offs, tl.sum(dS * U_tile, axis=0), mask=c_mask)

            if step < (T - 1):
                t_prev = (t64 + 1) if is_bwd else (t64 - 1)
                prev_mat = ((b_idx * T64 + t_prev) * H64 + h_idx) * (D64 * D64)
                Sp = tl.load(S_all_ptr + prev_mat + r_offs[:, None] * D64 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
            else:
                if HAS_INIT:
                    Sp = tl.load(init_ptr + bh_mat + r_offs[:, None] * D64 + c_offs[None, :], mask=c_mask[None, :], other=0.0).to(tl.float32)
                else:
                    Sp = tl.zeros((D, BLOCK_N), dtype=tl.float32)

            S_dec = a_v[:, None] * Sp
            X = sb_v[:, None] * S_dec
            P = sb_v[:, None] * dS
            tl.store(P_ptr + mat_base + r_offs[:, None] * D64 + c_offs[None, :], P, mask=c_mask[None, :])
            tl.store(X_ptr + mat_base + r_offs[:, None] * D64 + c_offs[None, :], X, mask=c_mask[None, :])

            G_mat = tl.load(G_ptr + mat_base + r_offs[:, None] * D64 + r_offs[None, :])
            GX = tl.dot(G_mat, X.to(G_mat.dtype), input_precision=PREC)
            GtP = tl.dot(tl.trans(G_mat), P.to(G_mat.dtype), input_precision=PREC)

            tl.store(dsb_part_ptr + part_base + r_offs, -tl.sum(dS * GX + GtP * S_dec, axis=1))
            dS_dec = dS - sb_v[:, None] * GtP
            tl.store(da_part_ptr + part_base + r_offs, tl.sum(dS_dec * Sp, axis=1))
            dC = a_v[:, None] * dS_dec

        if HAS_INIT:
            tl.store(d_init_ptr + bh_mat + r_offs[:, None] * D64 + c_offs[None, :], dC, mask=c_mask[None, :])

    @torch.library.custom_op("second_opt::gdn2_state_scan_v3_fwd", mutates_args=())
    def _gdn2_state_scan_v1_fwd_op(
        G: torch.Tensor,
        U: torch.Tensor,
        a: torch.Tensor,
        sb: torch.Tensor,
        w: torch.Tensor,
        init_state: torch.Tensor,
        has_init: bool,
        n_fwd_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, D, _ = G.shape
        Gc = G.contiguous()
        Uc = U.to(dtype=Gc.dtype).contiguous()
        ac = a.float().contiguous()
        sbc = sb.float().contiguous()
        wc = w.float().contiguous()
        ic = init_state.float().contiguous() if has_init else Gc.new_empty(0, dtype=torch.float32)

        S_all = torch.empty((B, T, H, D, D), device=Gc.device, dtype=Gc.dtype)
        S_fin = torch.empty((B, H, D, D), device=Gc.device, dtype=torch.float32)
        prec = _dot_prec(Gc.dtype)
        BLOCK_N = min(32, D)
        grid = (triton.cdiv(D, BLOCK_N), B * H)

        if D == 128:
            _gdn2_state_scan_fwd_d128_kernel[grid](
                Gc, Uc, ac, sbc, wc, ic, S_all, S_fin,
                T, H, int(n_fwd_heads), HAS_INIT=has_init, BLOCK_N=BLOCK_N, PREC=prec, num_warps=4,
            )
        else:
            _gdn2_state_scan_fwd_small_kernel[grid](
                Gc, Uc, ac, sbc, wc, ic, S_all, S_fin,
                T, H, int(n_fwd_heads), D=D, HAS_INIT=has_init, BLOCK_N=BLOCK_N, PREC=prec, num_warps=4,
            )
        return S_all, S_fin

    @_gdn2_state_scan_v1_fwd_op.register_fake
    def _(G, U, a, sb, w, init_state, has_init, n_fwd_heads):
        B, T, H, D, _ = G.shape
        return (
            torch.empty((B, T, H, D, D), device=G.device, dtype=G.dtype),
            torch.empty((B, H, D, D), device=G.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::gdn2_state_scan_v3_bwd", mutates_args=())
    def _gdn2_state_scan_v1_bwd_op(
        G: torch.Tensor,
        U: torch.Tensor,
        a: torch.Tensor,
        sb: torch.Tensor,
        w: torch.Tensor,
        init_state: torch.Tensor,
        S_all: torch.Tensor,
        dS_all: torch.Tensor,
        dS_fin: torch.Tensor,
        has_init: bool,
        has_ds_fin: bool,
        n_fwd_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, D, _ = G.shape
        Gc = G.contiguous()
        Uc = U.to(dtype=Gc.dtype).contiguous()
        ac = a.float().contiguous()
        sbc = sb.float().contiguous()
        wc = w.float().contiguous()
        ic = init_state.float().contiguous() if has_init else Gc.new_empty(0, dtype=torch.float32)
        Sc = S_all.contiguous()
        dSc = dS_all.contiguous()
        dSfc = dS_fin.float().contiguous() if has_ds_fin else Gc.new_empty(0, dtype=torch.float32)

        BLOCK_N = min(32, D)
        n_col_tiles = triton.cdiv(D, BLOCK_N)
        prec = _dot_prec(Gc.dtype)

        dU = torch.empty_like(Uc)
        P = torch.empty((B, T, H, D, D), device=Gc.device, dtype=Gc.dtype)
        X = torch.empty((B, T, H, D, D), device=Gc.device, dtype=Gc.dtype)
        da_part = torch.empty((B, T, H, n_col_tiles, D), device=Gc.device, dtype=torch.float32)
        dsb_part = torch.empty((B, T, H, n_col_tiles, D), device=Gc.device, dtype=torch.float32)
        dw = torch.empty((B, T, H, D), device=Gc.device, dtype=torch.float32)
        d_init = (
            torch.empty((B, H, D, D), device=Gc.device, dtype=torch.float32)
            if has_init
            else Gc.new_empty(0, dtype=torch.float32)
        )

        grid = (n_col_tiles, B * H)
        if D == 128:
            _gdn2_state_scan_bwd_d128_kernel[grid](
                Gc, Uc, ac, sbc, wc, ic, Sc, dSc, dSfc,
                dU, P, X, da_part, dsb_part, dw, d_init,
                T, H, int(n_fwd_heads), HAS_INIT=has_init, HAS_DS_FIN=has_ds_fin,
                N_COL_TILES=n_col_tiles, BLOCK_N=BLOCK_N, PREC=prec, num_warps=4,
            )
        else:
            _gdn2_state_scan_bwd_small_kernel[grid](
                Gc, Uc, ac, sbc, wc, ic, Sc, dSc, dSfc,
                dU, P, X, da_part, dsb_part, dw, d_init,
                T, H, int(n_fwd_heads), D=D, HAS_INIT=has_init, HAS_DS_FIN=has_ds_fin,
                N_COL_TILES=n_col_tiles, BLOCK_N=BLOCK_N, PREC=prec, num_warps=4,
            )

        dG = -torch.matmul(P, X.transpose(-1, -2)).to(dtype=Gc.dtype)
        da = da_part.sum(dim=-2)
        dsb = dsb_part.sum(dim=-2)
        return dG, dU, da, dsb, dw, d_init

    @_gdn2_state_scan_v1_bwd_op.register_fake
    def _(G, U, a, sb, w, init_state, S_all, dS_all, dS_fin, has_init, has_ds_fin, n_fwd_heads):
        B, T, H, D, _ = G.shape
        return (
            torch.empty_like(G),
            torch.empty_like(U),
            torch.empty((B, T, H, D), device=G.device, dtype=torch.float32),
            torch.empty((B, T, H, D), device=G.device, dtype=torch.float32),
            torch.empty((B, T, H, D), device=G.device, dtype=torch.float32),
            torch.empty((B, H, D, D), device=G.device, dtype=torch.float32)
            if has_init
            else G.new_empty(0, dtype=torch.float32),
        )

    def _gdn2_scan_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        G, U, a, sb, w, init_state, has_init, n_fwd_heads = inputs
        S_all, _S_fin = output
        ctx.save_for_backward(G, U, a, sb, w, init_state, S_all)
        ctx.meta = (bool(has_init), int(n_fwd_heads))

    def _gdn2_scan_bwd(ctx: Any, dS_all: torch.Tensor | None, dS_fin: torch.Tensor | None):
        G, U, a, sb, w, init_state, S_all = ctx.saved_tensors
        has_init, n_fwd_heads = ctx.meta
        dSa = dS_all if dS_all is not None else torch.zeros_like(S_all)
        has_ds_fin = dS_fin is not None
        dSf = dS_fin if dS_fin is not None else G.new_empty(0, dtype=torch.float32)
        dG, dU, da, dsb, dw, d_init = _gdn2_state_scan_v1_bwd_op(
            G, U, a, sb, w, init_state, S_all, dSa, dSf, has_init, has_ds_fin, n_fwd_heads
        )
        return dG, dU, da, dsb, dw, (d_init if has_init else None), None, None

    _gdn2_state_scan_v1_fwd_op.register_autograd(_gdn2_scan_bwd, setup_context=_gdn2_scan_setup_ctx)


def triton_gdn2_state_scan(
    G: torch.Tensor,
    U: torch.Tensor,
    a: torch.Tensor,
    sb: torch.Tensor,
    w: torch.Tensor,
    init_state: torch.Tensor | None = None,
    *,
    n_fwd_heads: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused B300 Triton FP32-state native bidirectional GDN2 frame-chunk scan with exact PyTorch fallback."""
    H = int(G.shape[2])
    D = int(G.shape[-1])
    nf = H if n_fwd_heads is None else int(n_fwd_heads)
    if (
        not _HAS_TRITON
        or not G.is_cuda
        or G.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or D not in (16, 32, 64, 128)
    ):
        if nf < H and G.shape[1] > 1:
            G_in = torch.cat([G[:, :, :nf], G[:, :, nf:].flip(1)], dim=2)
            U_in = torch.cat([U[:, :, :nf], U[:, :, nf:].flip(1)], dim=2)
            a_in = torch.cat([a[:, :, :nf], a[:, :, nf:].flip(1)], dim=2)
            sb_in = torch.cat([sb[:, :, :nf], sb[:, :, nf:].flip(1)], dim=2)
            w_in = torch.cat([w[:, :, :nf], w[:, :, nf:].flip(1)], dim=2)
            S_sc, S_fin = gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=init_state)
            return torch.cat([S_sc[:, :, :nf], S_sc[:, :, nf:].flip(1)], dim=2), S_fin
        return gdn2_state_scan_pytorch(G, U, a, sb, w, init_state=init_state)

    has_init = init_state is not None
    init_arg = (
        init_state.float()
        if init_state is not None
        else torch.empty((1,), device=G.device, dtype=torch.float32)
    )
    return _gdn2_state_scan_v1_fwd_op(G, U, a.float(), sb.float(), w.float(), init_arg, has_init, nf)


# =============================================================================
# 1b. Gen 6E S4 Fast Zero-Copy Prefix GDN2 Kernels + M3 Temporal RoPE Kernels
# =============================================================================


def _dtype_code(dt: torch.dtype) -> int:
    return 1 if dt == torch.bfloat16 else (2 if dt == torch.float16 else 0)


def _code_to_dtype(code: int) -> torch.dtype:
    return torch.bfloat16 if code == 1 else (torch.float16 if code == 2 else torch.float32)


def _silu_l2norm_bwd_fp32(x_raw: torch.Tensor, du: torch.Tensor) -> torch.Tensor:
    """Exact closed-form backward of `F.normalize(F.silu(x_raw), p=2, dim=-1, eps=1e-6)`."""
    sig = torch.sigmoid(x_raw)
    sx = x_raw * sig
    nrm = sx.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    u = sx / nrm
    dot = torch.where(nrm > 1e-6, (du * u).sum(dim=-1, keepdim=True), torch.zeros_like(nrm))
    dsx = (du - u * dot) / nrm
    return dsx * (sig * (1.0 + x_raw * (1.0 - sig)))


def _apply_temp_rope_pytorch(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Apply cumulative temporal RoPE `theta [B, T, H, D//2]` (FP32) to `x [B, T, H, N, D]`."""
    cos_t = torch.cos(theta.float()).unsqueeze(3)
    sin_t = torch.sin(theta.float()).unsqueeze(3)
    x1, x2 = x.float().chunk(2, dim=-1)
    y1 = x1 * cos_t - x2 * sin_t
    y2 = x1 * sin_t + x2 * cos_t
    return torch.cat((y1, y2), dim=-1).to(dtype=x.dtype)


if _HAS_TRITON:

    def _triton_dtype(dt: torch.dtype):
        if dt == torch.bfloat16:
            return tl.bfloat16
        if dt == torch.float16:
            return tl.float16
        return tl.float32

    @triton.jit
    def _gdn2_x_pool_fwd_kernel(
        x_ptr,       # [B, R + T*N, C]
        out_ptr,     # [B, T, C]
        sx_b,
        sx_l,
        R,
        T,
        N,
        C,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        b = bt // T
        t = bt - b * T

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < C
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        base_bt = b * sx_b + (R + t * N) * sx_l
        for n0 in range(0, N, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
            m = (n_offs < N)[:, None] & c_mask[None, :]
            vals = tl.load(x_ptr + base_bt + n_offs[:, None] * sx_l + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
            acc += tl.sum(vals, axis=0)

        mean_val = acc * (1.0 / tl.full((), N, tl.float32))
        tl.store(out_ptr + bt * C + c_offs, mean_val, mask=c_mask)

    @triton.jit
    def _gdn2_x_pool_bwd_kernel(
        dout_ptr,    # [B, T, C]
        dx_ptr,      # [B, R + T*N, C]
        R,
        T,
        N,
        C,
        L,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_l = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        l_mask = l_offs < L
        c_mask = c_offs < C
        m = l_mask[:, None] & c_mask[None, :]

        is_sp = l_mask & (l_offs >= R)
        t_idx = tl.where(is_sp, (l_offs - R) // N, 0)
        inv_n = 1.0 / tl.full((), N, tl.float32)
        g = tl.load(
            dout_ptr + (b * T + t_idx)[:, None] * C + c_offs[None, :],
            mask=is_sp[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.store(dx_ptr + (b * L + l_offs)[:, None] * C + c_offs[None, :], g * inv_n, mask=m)

    @triton.jit
    def _gdn2_gate_vis_fwd_kernel(
        raw_g_ptr,    # [B*T, H, 3, D]
        vis_in_ptr,   # [B*T]
        a_out_ptr,    # [B*T, H, D] fp32
        sb_out_ptr,   # [B*T, H, D] fp32
        w_out_ptr,    # [B*T, H, D] fp32
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        PIN_T0_VIS: tl.constexpr,
        VIS_IS_LOGIT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        t = bt % T

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        if PIN_T0_VIS:
            is_t0 = t == 0
        else:
            is_t0 = False

        v_raw = tl.load(vis_in_ptr + bt).to(tl.float32)
        if VIS_IS_LOGIT:
            vis_val = tl.sigmoid(v_raw)
        else:
            vis_val = tl.minimum(tl.maximum(v_raw, 0.0), 1.0)
        vis = tl.where(is_t0, 1.0, vis_val)

        g_base = (bt * H + h) * (3 * D)
        g0 = tl.load(raw_g_ptr + g_base + 0 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        g1 = tl.load(raw_g_ptr + g_base + 1 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        g2 = tl.load(raw_g_ptr + g_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        a = tl.sigmoid(g0)
        sb = vis * tl.sqrt(2.0 * tl.sigmoid(g1))
        w = vis * tl.sigmoid(g2)

        out_base = (bt * H + h) * D
        tl.store(a_out_ptr + out_base + d_offs, a, mask=d_mask)
        tl.store(sb_out_ptr + out_base + d_offs, sb, mask=d_mask)
        tl.store(w_out_ptr + out_base + d_offs, w, mask=d_mask)

    @triton.jit
    def _gdn2_gate_vis_bwd_kernel(
        raw_g_ptr,
        vis_in_ptr,
        da_ptr,
        dsb_ptr,
        dw_ptr,
        dg_out_ptr,      # [B*T, H, 3, D]
        dvis_out_ptr,    # [B*T] fp32
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        PIN_T0_VIS: tl.constexpr,
        VIS_IS_LOGIT: tl.constexpr,
        COMPUTE_DVIS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        t = bt % T

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        if PIN_T0_VIS:
            is_t0 = t == 0
        else:
            is_t0 = False

        v_raw = tl.load(vis_in_ptr + bt).to(tl.float32)
        if VIS_IS_LOGIT:
            vis_val = tl.sigmoid(v_raw)
        else:
            vis_val = tl.minimum(tl.maximum(v_raw, 0.0), 1.0)
        vis = tl.where(is_t0, 1.0, vis_val)

        g_base = (bt * H + h) * (3 * D)
        out_base = (bt * H + h) * D

        g0 = tl.load(raw_g_ptr + g_base + 0 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        g1 = tl.load(raw_g_ptr + g_base + 1 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        g2 = tl.load(raw_g_ptr + g_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        da = tl.load(da_ptr + out_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dsb = tl.load(dsb_ptr + out_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw = tl.load(dw_ptr + out_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        a = tl.sigmoid(g0)
        sig1 = tl.sigmoid(g1)
        sb_base = tl.sqrt(2.0 * sig1)
        w_base = tl.sigmoid(g2)

        dg0 = da * a * (1.0 - a)
        dg1 = dsb * vis * (0.5 * sb_base * (1.0 - sig1))
        dg2 = dw * vis * w_base * (1.0 - w_base)

        tl.store(dg_out_ptr + g_base + 0 * D + d_offs, dg0, mask=d_mask)
        tl.store(dg_out_ptr + g_base + 1 * D + d_offs, dg1, mask=d_mask)
        tl.store(dg_out_ptr + g_base + 2 * D + d_offs, dg2, mask=d_mask)

        if COMPUTE_DVIS:
            if not is_t0:
                dv_h = tl.sum(tl.where(d_mask, dsb * sb_base + dw * w_base, 0.0))
                if VIS_IS_LOGIT:
                    dv_raw = dv_h * vis_val * (1.0 - vis_val)
                else:
                    in_rng = (v_raw >= 0.0) & (v_raw <= 1.0)
                    dv_raw = tl.where(in_rng, dv_h, 0.0)
            else:
                dv_raw = tl.full((), 0.0, tl.float32)
            tl.store(dvis_out_ptr + bt * H + h, dv_raw)

    @triton.jit
    def _gdn2_sal_sqrt_pi_fwd_kernel(
        sal_ptr,     # [B, R + T*N, H]
        spi_ptr,     # [B, T, N, H] fp32
        ss_b,
        ss_l,
        R,
        T,
        N,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = bt // T
        t = bt - b * T

        base_s = b * ss_b + (R + t * N) * ss_l + h
        base_o = bt * (N * H) + h

        m_max = -1.0e30
        l_sum = 0.0
        for n0 in range(0, N, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
            mask = n_offs < N
            s = tl.load(sal_ptr + base_s + n_offs * ss_l, mask=mask, other=-1.0e30).to(tl.float32)
            b_max = tl.max(s, axis=0)
            new_max = tl.maximum(m_max, b_max)
            l_sum = l_sum * tl.exp(m_max - new_max) + tl.sum(tl.where(mask, tl.exp(s - new_max), 0.0), axis=0)
            m_max = new_max

        inv_l = 1.0 / l_sum
        for n0 in range(0, N, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
            mask = n_offs < N
            s = tl.load(sal_ptr + base_s + n_offs * ss_l, mask=mask, other=-1.0e30).to(tl.float32)
            pi = tl.exp(s - m_max) * inv_l
            spi = tl.sqrt(tl.maximum(pi, 1.0e-12))
            tl.store(spi_ptr + base_o + n_offs * H, spi, mask=mask)

    @triton.jit
    def _gdn2_sal_sqrt_pi_bwd_kernel(
        spi_ptr,     # [B, T, N, H] fp32
        dspi_ptr,    # [B, T, N, H] fp32
        dsal_ptr,    # [B, R + T*N, H]
        R,
        T,
        N,
        L,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = bt // T
        t = bt - b * T

        base_o = bt * (N * H) + h
        base_d = b * (L * H) + (R + t * N) * H + h

        if (R > 0) & (t == 0):
            r_offs = tl.arange(0, 64).to(tl.int64)
            for r0 in range(0, R, 64):
                ro = r0 + r_offs
                tl.store(dsal_ptr + b * (L * H) + ro * H + h, 0.0, mask=ro < R)

        dot = 0.0
        for n0 in range(0, N, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
            mask = n_offs < N
            q = tl.load(spi_ptr + base_o + n_offs * H, mask=mask, other=0.0).to(tl.float32)
            gq = tl.load(dspi_ptr + base_o + n_offs * H, mask=mask, other=0.0).to(tl.float32)
            u = tl.where(mask & (q > 1.000001e-6), 0.5 * q * gq, 0.0)
            dot += tl.sum(u, axis=0)

        for n0 in range(0, N, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
            mask = n_offs < N
            q = tl.load(spi_ptr + base_o + n_offs * H, mask=mask, other=0.0).to(tl.float32)
            gq = tl.load(dspi_ptr + base_o + n_offs * H, mask=mask, other=0.0).to(tl.float32)
            active = q > 1.000001e-6
            u = tl.where(active, 0.5 * q * gq, 0.0)
            pi = tl.where(active, q * q, 0.0)
            ds = u - pi * dot
            tl.store(dsal_ptr + base_d + n_offs * H, ds, mask=mask)

    @triton.jit
    def _gdn2_qkv_prep_full_fwd_kernel(
        q_ptr, k_ptr, v_ptr,            # [B, R + T*N, H, D]
        spi_ptr,                        # [B, T, N, H] FP32
        cos_ptr, sin_ptr,               # [T*N, HALF_D] FP32
        q_out_ptr, kw_out_ptr, vw_out_ptr,  # [B, T, H, N, D] contiguous
        rstd_q_ptr, rstd_k_ptr,         # [B*T*N, H] FP32
        sq_b, sq_l, sk_b, sk_l, sv_b, sv_l,
        R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + l_offs[:, None] * sq_l
        k_b_base = b * sk_b + l_offs[:, None] * sk_l
        v_b_base = b * sv_b + l_offs[:, None] * sv_l

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                k_base = k_b_base + h64 * D64
                v_base = v_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sq1 = q1 * tl.sigmoid(q1)
                sq2 = q2 * tl.sigmoid(q2)
                rstd_q = 1.0 / tl.maximum(tl.sqrt(tl.sum(sq1 * sq1 + sq2 * sq2, axis=1)), 1e-6)
                tl.store(rstd_q_ptr + btn_offs * H64 + h64, rstd_q, mask=n_mask)
                uq1 = sq1 * rstd_q[:, None]
                uq2 = sq2 * rstd_q[:, None]
                if USE_ROPE:
                    rq1 = uq1 * cos - uq2 * sin
                    rq2 = uq1 * sin + uq2 * cos
                else:
                    rq1, rq2 = uq1, uq2
                tl.store(q_out_ptr + out_base + d_offs[None, :], rq1, mask=m)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], rq2, mask=m)

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sk1 = k1 * tl.sigmoid(k1)
                sk2 = k2 * tl.sigmoid(k2)
                rstd_k = 1.0 / tl.maximum(tl.sqrt(tl.sum(sk1 * sk1 + sk2 * sk2, axis=1)), 1e-6)
                tl.store(rstd_k_ptr + btn_offs * H64 + h64, rstd_k, mask=n_mask)
                uk1 = sk1 * rstd_k[:, None]
                uk2 = sk2 * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1, rk2 = uk1, uk2
                tl.store(kw_out_ptr + out_base + d_offs[None, :], rk1 * spi[:, None], mask=m)
                tl.store(kw_out_ptr + out_base + HD64 + d_offs[None, :], rk2 * spi[:, None], mask=m)

                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                tl.store(vw_out_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
                tl.store(vw_out_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)

    @triton.jit
    def _gdn2_q_recompute_fwd_kernel(
        q_ptr, rstd_q_ptr, cos_ptr, sin_ptr, q_out_ptr,
        sq_b, sq_l, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + l_offs[:, None] * sq_l
        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uq1 = (q1 * tl.sigmoid(q1)) * rstd_q[:, None]
                uq2 = (q2 * tl.sigmoid(q2)) * rstd_q[:, None]
                if USE_ROPE:
                    rq1 = uq1 * cos - uq2 * sin
                    rq2 = uq1 * sin + uq2 * cos
                else:
                    rq1, rq2 = uq1, uq2
                tl.store(q_out_ptr + out_base + d_offs[None, :], rq1, mask=m)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], rq2, mask=m)

    @triton.jit
    def _gdn2_k_recompute_fwd_kernel(
        k_ptr, spi_ptr, rstd_k_ptr, cos_ptr, sin_ptr, kw_out_ptr,
        sk_b, sk_l, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        k_b_base = b * sk_b + l_offs[:, None] * sk_l
        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                k_base = k_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                uk1 = (k1 * tl.sigmoid(k1)) * rstd_k[:, None]
                uk2 = (k2 * tl.sigmoid(k2)) * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1, rk2 = uk1, uk2
                tl.store(kw_out_ptr + out_base + d_offs[None, :], rk1 * spi[:, None], mask=m)
                tl.store(kw_out_ptr + out_base + HD64 + d_offs[None, :], rk2 * spi[:, None], mask=m)

    @triton.jit
    def _gdn2_q_prep_bwd_kernel(
        q_ptr, rstd_q_ptr, cos_ptr, sin_ptr, dq_out_ptr, dq_all_ptr,
        sq_b, sq_l, sda_b, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + l_offs[:, None] * sq_l
        da_b_base = b * sda_b + l_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                da_base = da_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sig_q1 = tl.sigmoid(q1)
                sig_q2 = tl.sigmoid(q2)
                rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uq1 = (q1 * sig_q1) * rstd_q[:, None]
                uq2 = (q2 * sig_q2) * rstd_q[:, None]
                drq1 = tl.load(dq_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                drq2 = tl.load(dq_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_ROPE:
                    duq1 = drq1 * cos + drq2 * sin
                    duq2 = -drq1 * sin + drq2 * cos
                else:
                    duq1, duq2 = drq1, drq2
                dot_q = tl.where(rstd_q < 999999.0, tl.sum(duq1 * uq1 + duq2 * uq2, axis=1), 0.0)
                dsq1 = (duq1 - uq1 * dot_q[:, None]) * rstd_q[:, None]
                dsq2 = (duq2 - uq2 * dot_q[:, None]) * rstd_q[:, None]
                dq1 = dsq1 * (sig_q1 * (1.0 + q1 * (1.0 - sig_q1)))
                dq2 = dsq2 * (sig_q2 * (1.0 + q2 * (1.0 - sig_q2)))
                tl.store(dq_all_ptr + da_base + d_offs[None, :], dq1, mask=m)
                tl.store(dq_all_ptr + da_base + HD64 + d_offs[None, :], dq2, mask=m)

    @triton.jit
    def _gdn2_v_prep_bwd_accum_inplace_vw_kernel(
        v_ptr, spi_ptr, buf_ptr, dv_all_ptr, dspi_ptr,
        sv_b, sv_l, sdv_b, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs

        v_b_base = b * sv_b + l_offs[:, None] * sv_l
        dv_b_base = b * sdv_b + l_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                v_base = v_b_base + h64 * D64
                dv_base = dv_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dvw1 = tl.load(buf_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dvw2 = tl.load(buf_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

                dspi = tl.sum(dvw1 * v1 + dvw2 * v2, axis=1)
                tl.store(dspi_ptr + btn_offs * H64 + h64, dspi, mask=n_mask)

                dv1 = dvw1 * spi[:, None] + tl.load(dv_all_ptr + dv_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dv2 = dvw2 * spi[:, None] + tl.load(dv_all_ptr + dv_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                tl.store(dv_all_ptr + dv_base + d_offs[None, :], dv1, mask=m)
                tl.store(dv_all_ptr + dv_base + HD64 + d_offs[None, :], dv2, mask=m)

                tl.store(buf_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
                tl.store(buf_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)

    @triton.jit
    def _gdn2_k_prep_bwd_accum_spi_kernel(
        k_ptr, spi_ptr, rstd_k_ptr, cos_ptr, sin_ptr, dkw_out_ptr, dk_all_ptr, dspi_ptr,
        sk_b, sk_l, sda_b, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        ACCUM_DK: tl.constexpr = False,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        k_b_base = b * sk_b + l_offs[:, None] * sk_l
        da_b_base = b * sda_b + l_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                k_base = k_b_base + h64 * D64
                da_base = da_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sig_k1 = tl.sigmoid(k1)
                sig_k2 = tl.sigmoid(k2)
                rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uk1 = (k1 * sig_k1) * rstd_k[:, None]
                uk2 = (k2 * sig_k2) * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1, rk2 = uk1, uk2

                dkw1 = tl.load(dkw_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dkw2 = tl.load(dkw_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dspi_prev = tl.load(dspi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                dspi_new = dspi_prev + tl.sum(dkw1 * rk1 + dkw2 * rk2, axis=1)
                tl.store(dspi_ptr + btn_offs * H64 + h64, dspi_new, mask=n_mask)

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
                if ACCUM_DK:
                    dk1 = dk1 + tl.load(dk_all_ptr + da_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    dk2 = dk2 + tl.load(dk_all_ptr + da_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                tl.store(dk_all_ptr + da_base + d_offs[None, :], dk1, mask=m)
                tl.store(dk_all_ptr + da_base + HD64 + d_offs[None, :], dk2, mask=m)

    @triton.jit
    def _gdn2_kv_prep_fwd_kernel(
        k_ptr, v_ptr, spi_ptr, cos_ptr, sin_ptr,
        kw_out_ptr, vw_out_ptr, rstd_k_ptr,
        sk_b, sk_l, sv_b, sv_l, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64
        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        k_b_base = b * sk_b + l_offs[:, None] * sk_l
        v_b_base = b * sv_b + l_offs[:, None] * sv_l

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                k_base = k_b_base + h64 * D64
                v_base = v_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sk1 = k1 * tl.sigmoid(k1)
                sk2 = k2 * tl.sigmoid(k2)
                rstd_k = 1.0 / tl.maximum(tl.sqrt(tl.sum(sk1 * sk1 + sk2 * sk2, axis=1)), 1e-6)
                tl.store(rstd_k_ptr + btn_offs * H64 + h64, rstd_k, mask=n_mask)
                uk1 = sk1 * rstd_k[:, None]
                uk2 = sk2 * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1, rk2 = uk1, uk2
                tl.store(kw_out_ptr + out_base + d_offs[None, :], rk1 * spi[:, None], mask=m)
                tl.store(kw_out_ptr + out_base + HD64 + d_offs[None, :], rk2 * spi[:, None], mask=m)

                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                tl.store(vw_out_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
                tl.store(vw_out_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)

    @triton.jit
    def _gdn2_v_scale_fwd_kernel(
        v_ptr, spi_ptr, vw_out_ptr,
        sv_b, sv_l, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64
        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        l_offs = R64 + t * N64 + n_offs
        btn_offs = bt * N64 + n_offs
        v_b_base = b * sv_b + l_offs[:, None] * sv_l

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                v_base = v_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64
                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                tl.store(vw_out_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
                tl.store(vw_out_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)

    @triton.jit
    def _gdn2_q_prep_only_fwd_kernel(
        q_ptr, cos_ptr, sin_ptr, q_out_ptr, rstd_q_ptr,
        sq_b, sq_l, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64
        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + l_offs[:, None] * sq_l
        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64
                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sq1 = q1 * tl.sigmoid(q1)
                sq2 = q2 * tl.sigmoid(q2)
                rstd_q = 1.0 / tl.maximum(tl.sqrt(tl.sum(sq1 * sq1 + sq2 * sq2, axis=1)), 1e-6)
                tl.store(rstd_q_ptr + btn_offs * H64 + h64, rstd_q, mask=n_mask)
                uq1 = sq1 * rstd_q[:, None]
                uq2 = sq2 * rstd_q[:, None]
                if USE_ROPE:
                    rq1 = uq1 * cos - uq2 * sin
                    rq2 = uq1 * sin + uq2 * cos
                else:
                    rq1, rq2 = uq1, uq2
                tl.store(q_out_ptr + out_base + d_offs[None, :], rq1, mask=m)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], rq2, mask=m)

    @triton.jit
    def _gdn2_prefix_s_pre_fwd_kernel(
        k_all_ptr, v_all_ptr, init_ptr, eff_init_ptr,
        sk_b, sk_l, sv_b, sv_l,
        R,
        H: tl.constexpr,
        D: tl.constexpr,
        R_PAD: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_INIT: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), D, tl.int64)
        b = bh // H64
        h = bh % H64

        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        d_offs = tl.arange(0, D).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        r_mask = r_offs < R

        k_base = b * sk_b + r_offs[:, None] * sk_l + h * D64
        v_base = b * sv_b + r_offs[:, None] * sv_l + h * D64

        kp_raw = tl.load(k_all_ptr + k_base + d_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        sk = kp_raw * tl.sigmoid(kp_raw)
        rstd_k = 1.0 / tl.maximum(tl.sqrt(tl.sum(sk * sk, axis=1)), 1e-6)
        kp_f = tl.where(r_mask[:, None], (sk * rstd_k[:, None]).to(GEMM_DT).to(tl.float32), 0.0)

        vp_c = tl.load(v_all_ptr + v_base + c_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
        vp_c = tl.where(r_mask[:, None], vp_c, 0.0)

        s_tile = tl.dot(tl.trans(kp_f), vp_c, input_precision="ieee") * (1.0 / tl.full((), R, tl.float32))
        out_off = bh * (D64 * D64) + d_offs[:, None] * D64 + c_offs[None, :]
        if HAS_INIT:
            s_tile += tl.load(init_ptr + out_off).to(tl.float32)
        tl.store(eff_init_ptr + out_off, s_tile)

    @triton.jit
    def _gdn2_prefix_readout_fwd_kernel(
        q_all_ptr, v_all_ptr, sf_ptr, w_ptr, ds_ptr, out_ptr,
        sq_b, sq_l, sv_b, sv_l, so_b,
        R,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        R_PAD: tl.constexpr,
        eps: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = 2 * HD64
        b = bh // H64
        h = bh % H64

        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        hd_offs = tl.arange(0, HALF_D).to(tl.int64)
        d_offs = tl.arange(0, 2 * HALF_D).to(tl.int64)
        r_mask = r_offs < R

        q_base = b * sq_b + r_offs[:, None] * sq_l + h * D64
        v_base = b * sv_b + r_offs[:, None] * sv_l + h * D64
        o_base = b * so_b + r_offs[:, None] * (H64 * D64) + h * D64
        sf_base = bh * (D64 * D64)

        qp_raw = tl.load(q_all_ptr + q_base + d_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        sq = qp_raw * tl.sigmoid(qp_raw)
        rstd_q = 1.0 / tl.maximum(tl.sqrt(tl.sum(sq * sq, axis=1)), 1e-6)
        qp_g = tl.where(r_mask[:, None], sq * rstd_q[:, None], 0.0).to(GEMM_DT)

        sf1 = tl.load(sf_ptr + sf_base + d_offs[:, None] * D64 + hd_offs[None, :]).to(GEMM_DT)
        sf2 = tl.load(sf_ptr + sf_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :]).to(GEMM_DT)
        om1 = tl.dot(qp_g, sf1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
        om2 = tl.dot(qp_g, sf2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

        v1 = tl.load(v_all_ptr + v_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
        v2 = tl.load(v_all_ptr + v_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
        ds = tl.load(ds_ptr + h).to(tl.float32)
        wn1 = tl.load(w_ptr + hd_offs).to(tl.float32)
        wn2 = tl.load(w_ptr + HD64 + hd_offs).to(tl.float32)

        z1 = om1 + ds * v1
        z2 = om2 + ds * v2
        rstd = tl.math.rsqrt((tl.sum(z1 * z1 + z2 * z2, axis=1)) / (2 * HALF_D) + eps)
        tl.store(out_ptr + o_base + hd_offs[None, :], z1 * rstd[:, None] * wn1[None, :], mask=r_mask[:, None])
        tl.store(out_ptr + o_base + HD64 + hd_offs[None, :], z2 * rstd[:, None] * wn2[None, :], mask=r_mask[:, None])

    @triton.jit
    def _gdn2_prefix_readout_bwd_kernel(
        q_all_ptr, v_all_ptr, sf_ptr, w_ptr, ds_ptr, dy_ptr, dsf_ext_ptr,
        dq_all_ptr, dv_pre_skip_ptr, dsf_tot_ptr, dw_pre_part_ptr, dds_pre_part_ptr,
        sq_b, sq_l, sv_b, sv_l, sdy_b, sdy_l, sdq_b,
        R,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        R_PAD: tl.constexpr,
        eps: tl.constexpr,
        HAS_DSF_EXT: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = 2 * HD64
        b = bh // H64
        h = bh % H64

        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        hd_offs = tl.arange(0, HALF_D).to(tl.int64)
        d_offs = tl.arange(0, 2 * HALF_D).to(tl.int64)
        r_mask = r_offs < R

        q_base = b * sq_b + r_offs[:, None] * sq_l + h * D64
        v_base = b * sv_b + r_offs[:, None] * sv_l + h * D64
        dy_base = b * sdy_b + r_offs[:, None] * sdy_l + h * D64
        dq_base = b * sdq_b + r_offs[:, None] * (H64 * D64) + h * D64
        dvp_base = (b * R + r_offs[:, None]) * (H64 * D64) + h * D64
        sf_base = bh * (D64 * D64)

        qp_raw = tl.load(q_all_ptr + q_base + d_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        sig_q = tl.sigmoid(qp_raw)
        sq = qp_raw * sig_q
        rstd_q = 1.0 / tl.maximum(tl.sqrt(tl.sum(sq * sq, axis=1)), 1e-6)
        uq = sq * rstd_q[:, None]
        qp_g = tl.where(r_mask[:, None], uq, 0.0).to(GEMM_DT)

        sf1 = tl.load(sf_ptr + sf_base + d_offs[:, None] * D64 + hd_offs[None, :]).to(GEMM_DT)
        sf2 = tl.load(sf_ptr + sf_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :]).to(GEMM_DT)
        om1 = tl.dot(qp_g, sf1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
        om2 = tl.dot(qp_g, sf2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

        v1 = tl.load(v_all_ptr + v_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
        v2 = tl.load(v_all_ptr + v_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
        ds = tl.load(ds_ptr + h).to(tl.float32)
        wn1 = tl.load(w_ptr + hd_offs).to(tl.float32)
        wn2 = tl.load(w_ptr + HD64 + hd_offs).to(tl.float32)

        z1 = om1 + ds * v1
        z2 = om2 + ds * v2
        rstd = tl.math.rsqrt((tl.sum(z1 * z1 + z2 * z2, axis=1)) / (2 * HALF_D) + eps)
        zh1 = tl.where(r_mask[:, None], z1 * rstd[:, None], 0.0)
        zh2 = tl.where(r_mask[:, None], z2 * rstd[:, None], 0.0)

        dy1 = tl.load(dy_ptr + dy_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        dy2 = tl.load(dy_ptr + dy_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)

        tl.store(dw_pre_part_ptr + bh * D64 + hd_offs, tl.sum(dy1 * zh1, axis=0))
        tl.store(dw_pre_part_ptr + bh * D64 + HD64 + hd_offs, tl.sum(dy2 * zh2, axis=0))

        wdy1 = dy1 * wn1[None, :]
        wdy2 = dy2 * wn2[None, :]
        c = tl.sum(wdy1 * zh1 + wdy2 * zh2, axis=1) / (2 * HALF_D)
        dz1 = tl.where(r_mask[:, None], (wdy1 - zh1 * c[:, None]) * rstd[:, None], 0.0)
        dz2 = tl.where(r_mask[:, None], (wdy2 - zh2 * c[:, None]) * rstd[:, None], 0.0)

        tl.store(dds_pre_part_ptr + bh, tl.sum(dz1 * v1 + dz2 * v2))
        tl.store(dv_pre_skip_ptr + dvp_base + hd_offs[None, :], dz1 * ds, mask=r_mask[:, None])
        tl.store(dv_pre_skip_ptr + dvp_base + HD64 + hd_offs[None, :], dz2 * ds, mask=r_mask[:, None])

        dz1_g = dz1.to(GEMM_DT)
        dz2_g = dz2.to(GEMM_DT)

        dsf1 = tl.dot(tl.trans(qp_g), dz1_g, input_precision=PREC)
        dsf2 = tl.dot(tl.trans(qp_g), dz2_g, input_precision=PREC)
        if HAS_DSF_EXT:
            dsf1 += tl.load(dsf_ext_ptr + sf_base + d_offs[:, None] * D64 + hd_offs[None, :]).to(tl.float32)
            dsf2 += tl.load(dsf_ext_ptr + sf_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :]).to(tl.float32)
        tl.store(dsf_tot_ptr + sf_base + d_offs[:, None] * D64 + hd_offs[None, :], dsf1)
        tl.store(dsf_tot_ptr + sf_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :], dsf2)

        dqp = tl.dot(dz1_g, tl.trans(sf1), input_precision=PREC) + tl.dot(dz2_g, tl.trans(sf2), input_precision=PREC)
        dot_q = tl.where(rstd_q < 999999.0, tl.sum(dqp * uq, axis=1), 0.0)
        dsq = (dqp - uq * dot_q[:, None]) * rstd_q[:, None]
        dq = dsq * (sig_q * (1.0 + qp_raw * (1.0 - sig_q)))
        tl.store(dq_all_ptr + dq_base + d_offs[None, :], dq, mask=r_mask[:, None])

    @triton.jit
    def _gdn2_prefix_s_pre_bwd_kernel(
        k_all_ptr, v_all_ptr, d_eff_init_ptr, dv_pre_skip_ptr,
        dk_all_ptr, dv_all_ptr,
        sk_b, sk_l, sv_b, sv_l, sdk_b, sdv_b,
        R,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        R_PAD: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = 2 * HD64
        b = bh // H64
        h = bh % H64

        r_offs = tl.arange(0, R_PAD).to(tl.int64)
        hd_offs = tl.arange(0, HALF_D).to(tl.int64)
        d_offs = tl.arange(0, 2 * HALF_D).to(tl.int64)
        r_mask = r_offs < R

        k_base = b * sk_b + r_offs[:, None] * sk_l + h * D64
        v_base = b * sv_b + r_offs[:, None] * sv_l + h * D64
        dk_base = b * sdk_b + r_offs[:, None] * (H64 * D64) + h * D64
        dv_base = b * sdv_b + r_offs[:, None] * (H64 * D64) + h * D64
        dvp_base = (b * R + r_offs[:, None]) * (H64 * D64) + h * D64
        ds_base = bh * (D64 * D64)

        kp_raw = tl.load(k_all_ptr + k_base + d_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        sig_k = tl.sigmoid(kp_raw)
        sk = kp_raw * sig_k
        rstd_k = 1.0 / tl.maximum(tl.sqrt(tl.sum(sk * sk, axis=1)), 1e-6)
        uk = sk * rstd_k[:, None]
        kp_f = tl.where(r_mask[:, None], uk.to(GEMM_DT).to(tl.float32), 0.0)

        v1 = tl.load(v_all_ptr + v_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
        v2 = tl.load(v_all_ptr + v_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
        v1 = tl.where(r_mask[:, None], v1, 0.0)
        v2 = tl.where(r_mask[:, None], v2, 0.0)

        inv_r = 1.0 / tl.full((), R, tl.float32)
        ds1 = tl.load(d_eff_init_ptr + ds_base + d_offs[:, None] * D64 + hd_offs[None, :]).to(tl.float32) * inv_r
        ds2 = tl.load(d_eff_init_ptr + ds_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :]).to(tl.float32) * inv_r

        dvp1 = tl.dot(kp_f, ds1, input_precision="ieee") + tl.load(dv_pre_skip_ptr + dvp_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        dvp2 = tl.dot(kp_f, ds2, input_precision="ieee") + tl.load(dv_pre_skip_ptr + dvp_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
        tl.store(dv_all_ptr + dv_base + hd_offs[None, :], dvp1, mask=r_mask[:, None])
        tl.store(dv_all_ptr + dv_base + HD64 + hd_offs[None, :], dvp2, mask=r_mask[:, None])

        dkp = tl.dot(v1, tl.trans(ds1), input_precision="ieee") + tl.dot(v2, tl.trans(ds2), input_precision="ieee")
        dot_k = tl.where(rstd_k < 999999.0, tl.sum(dkp * uk, axis=1), 0.0)
        dsk = (dkp - uk * dot_k[:, None]) * rstd_k[:, None]
        dk = dsk * (sig_k * (1.0 + kp_raw * (1.0 - sig_k)))
        tl.store(dk_all_ptr + dk_base + d_offs[None, :], dk, mask=r_mask[:, None])

    @triton.jit
    def _gdn2_out_norm_skip_full_fwd_kernel(
        om_ptr,                         # [B, T, H, N, D] contiguous
        v_all_ptr,                      # [B, R + T*N, H, D]
        w_ptr,                          # [D] FP32
        ds_ptr,                         # [H] FP32
        out_ptr,                        # [B, R + T*N, H, D] contiguous
        rstd_ptr,                       # [B*T*N, H] FP32
        sv_b, sv_l, so_b,
        R, T, N,
        H: tl.constexpr,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < D64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        btn_offs = bt * N64 + n_offs
        wn = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        v_b_base = b * sv_b + l_offs[:, None] * sv_l
        out_b_base = b * so_b + l_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                om_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64
                v_base = v_b_base + h64 * D64
                out_base = out_b_base + h64 * D64

                om = tl.load(om_ptr + om_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                vs = tl.load(v_all_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                ds = tl.load(ds_ptr + h64).to(tl.float32)

                z = om + ds * vs
                rstd = tl.math.rsqrt(tl.sum(z * z, axis=1) / D + eps)
                tl.store(rstd_ptr + btn_offs * H64 + h64, rstd, mask=n_mask)
                y = z * rstd[:, None] * wn[None, :]
                tl.store(out_ptr + out_base + d_offs[None, :], y, mask=m)

    @triton.jit
    def _gdn2_out_norm_skip_full_bwd_kernel(
        om_ptr, v_all_ptr, w_ptr, ds_ptr, dy_ptr, rstd_ptr,
        dom_ptr, dv_all_ptr, dw_part_ptr, dds_part_ptr,
        sv_b, sv_l, sdy_b, sdy_l, sdv_b,
        R, T, N, N_TILES, N_SPLITS_N, N_H_TILES, BT,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_ns = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), D, tl.int64)
        BT64 = tl.full((), BT, tl.int64)
        NH64 = tl.full((), N_H_TILES, tl.int64)

        b = bt // T64
        t = bt % T64

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64
        wn = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                ds = tl.load(ds_ptr + h64).to(tl.float32)
                dds_h = tl.zeros((), dtype=tl.float32)
                om_head_base = (bt * H64 + h64) * (N64 * D64)

                for tile_n in range(pid_ns, N_TILES, N_SPLITS_N):
                    n_offs = tl.full((), 1, tl.int64) * tile_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
                    n_mask = n_offs < N64
                    m = n_mask[:, None] & d_mask[None, :]
                    tn_offs = t * N64 + n_offs
                    l_offs = R64 + tn_offs
                    btn_offs = bt * N64 + n_offs

                    om_base = om_head_base + n_offs[:, None] * D64
                    v_base = b * sv_b + l_offs[:, None] * sv_l + h64 * D64
                    dy_base = b * sdy_b + l_offs[:, None] * sdy_l + h64 * D64
                    dv_base = b * sdv_b + l_offs[:, None] * (H64 * D64) + h64 * D64

                    om = tl.load(om_ptr + om_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    vs = tl.load(v_all_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    dy = tl.load(dy_ptr + dy_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)

                    z = om + ds * vs
                    zh = z * rstd[:, None]
                    dw_acc += tl.sum(tl.where(m, dy * zh, 0.0), axis=0)
                    wdy = dy * wn[None, :]
                    c = tl.sum(wdy * zh, axis=1) / D
                    dz = (wdy - zh * c[:, None]) * rstd[:, None]
                    dds_h += tl.sum(tl.where(m, dz * vs, 0.0))

                    tl.store(dom_ptr + om_base + d_offs[None, :], dz, mask=m)
                    tl.store(dv_all_ptr + dv_base + d_offs[None, :], dz * ds, mask=m)

                tl.store(dds_part_ptr + (pid_ns * BT64 + bt) * H64 + h64, dds_h)

        prog_id = (pid_ns * BT64 + bt) * NH64 + pid_h
        tl.store(dw_part_ptr + prog_id * D64 + d_offs, dw_acc, mask=d_mask)

    @triton.jit
    def _gdn2_temp_rope_fwd_kernel(
        x_ptr,          # [BTH, N, D] contiguous
        theta_ptr,      # [BTH, HALF_D] fp32
        y_ptr,          # [BTH, N, D] contiguous
        N,
        HALF_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        bth = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = 2 * HD64

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        nm = n_offs < N64
        dm = d_offs < HD64
        m = nm[:, None] & dm[None, :]

        th = tl.load(theta_ptr + bth * HD64 + d_offs, mask=dm, other=0.0).to(tl.float32)
        ct = tl.cos(th)[None, :]
        st = tl.sin(th)[None, :]

        base = bth * (N64 * D64) + n_offs[:, None] * D64
        x1 = tl.load(x_ptr + base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        tl.store(y_ptr + base + d_offs[None, :], x1 * ct - x2 * st, mask=m)
        tl.store(y_ptr + base + HD64 + d_offs[None, :], x1 * st + x2 * ct, mask=m)

    @triton.jit
    def _gdn2_temp_rope_bwd_kernel(
        x_ptr,          # [BTH, N, D] contiguous
        theta_ptr,      # [BTH, HALF_D] fp32
        dy_ptr,         # [BTH, N, D] contiguous
        dx_ptr,         # [BTH, N, D] contiguous
        dth_part_ptr,   # [BTH, n_tiles_n, HALF_D] fp32
        N, n_tiles_n,
        HALF_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        bth = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        NT64 = tl.full((), n_tiles_n, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = 2 * HD64

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        nm = n_offs < N64
        dm = d_offs < HD64
        m = nm[:, None] & dm[None, :]

        th = tl.load(theta_ptr + bth * HD64 + d_offs, mask=dm, other=0.0).to(tl.float32)
        ct = tl.cos(th)[None, :]
        st = tl.sin(th)[None, :]

        base = bth * (N64 * D64) + n_offs[:, None] * D64
        x1 = tl.load(x_ptr + base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_ptr + base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_ptr + base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        dx1 = dy1 * ct + dy2 * st
        dx2 = -dy1 * st + dy2 * ct
        tl.store(dx_ptr + base + d_offs[None, :], dx1, mask=m)
        tl.store(dx_ptr + base + HD64 + d_offs[None, :], dx2, mask=m)

        # dy1 * (-x1*sin - x2*cos) + dy2 * (x1*cos - x2*sin) = dy2 * y1 - dy1 * y2
        y1 = x1 * ct - x2 * st
        y2 = x1 * st + x2 * ct
        dth = tl.sum(tl.where(m, dy2 * y1 - dy1 * y2, 0.0), axis=0)
        tl.store(dth_part_ptr + (bth * NT64 + pid_n) * HD64 + d_offs, dth, mask=dm)

    # ---- S4 Eager/Compile Dual Implementations (second_opt:: namespace) ----

    def _gdn2_x_pool_fwd_impl(x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
        B, _L, C = x_flat.shape
        xc = x_flat if x_flat.stride(2) == 1 else x_flat.contiguous()
        out = torch.empty((B, T, C), device=xc.device, dtype=xc.dtype)
        BLOCK_C = 128
        BLOCK_N = 32
        _gdn2_x_pool_fwd_kernel[(triton.cdiv(C, BLOCK_C), B * T)](
            xc, out, xc.stride(0), xc.stride(1), R, T, N, C, BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N, num_warps=4
        )
        return out

    def _gdn2_x_pool_bwd_impl(dout: torch.Tensor, R: int, T: int, N: int, out_dtype: torch.dtype) -> torch.Tensor:
        B, _T, C = dout.shape
        L = R + T * N
        dc = dout.contiguous()
        dx = torch.empty((B, L, C), device=dc.device, dtype=out_dtype)
        BLOCK_L, BLOCK_C = 32, 128
        _gdn2_x_pool_bwd_kernel[(triton.cdiv(C, BLOCK_C), triton.cdiv(L, BLOCK_L), B)](
            dc, dx, R, T, N, C, L, BLOCK_L=BLOCK_L, BLOCK_C=BLOCK_C, num_warps=4
        )
        return dx

    class _GDN2XPoolFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
            ctx.meta = (R, T, N, x_flat.dtype)
            return _gdn2_x_pool_fwd_impl(x_flat, R, T, N)

        @staticmethod
        def backward(ctx: Any, dout: torch.Tensor):
            R, T, N, out_dtype = ctx.meta
            return _gdn2_x_pool_bwd_impl(dout, R, T, N, out_dtype), None, None, None

    @torch.library.custom_op("second_opt::gdn2_x_pool_fwd", mutates_args=())
    def _gdn2_x_pool_fwd_op(x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
        return _gdn2_x_pool_fwd_impl(x_flat, R, T, N)

    @_gdn2_x_pool_fwd_op.register_fake
    def _(x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
        B, _L, C = x_flat.shape
        return torch.empty((B, T, C), device=x_flat.device, dtype=x_flat.dtype)

    @torch.library.custom_op("second_opt::gdn2_x_pool_bwd", mutates_args=())
    def _gdn2_x_pool_bwd_op(dout: torch.Tensor, R: int, T: int, N: int, target_dtype_code: int) -> torch.Tensor:
        return _gdn2_x_pool_bwd_impl(dout, R, T, N, _code_to_dtype(target_dtype_code))

    @_gdn2_x_pool_bwd_op.register_fake
    def _(dout: torch.Tensor, R: int, T: int, N: int, target_dtype_code: int) -> torch.Tensor:
        B, _T, C = dout.shape
        return torch.empty((B, R + T * N, C), device=dout.device, dtype=_code_to_dtype(target_dtype_code))

    def _x_pool_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del output
        x_flat, R, T, N = inputs
        ctx.meta = (R, T, N, _dtype_code(x_flat.dtype))

    def _x_pool_bwd(ctx: Any, dout: torch.Tensor):
        R, T, N, dc = ctx.meta
        return _gdn2_x_pool_bwd_op(dout, R, T, N, dc), None, None, None

    _gdn2_x_pool_fwd_op.register_autograd(_x_pool_bwd, setup_context=_x_pool_setup_ctx)

    def _gdn2_gate_vis_fwd_impl(
        raw_g: torch.Tensor, vis_in: torch.Tensor, H: int, D: int, pin_t0_vis: bool, vis_is_logit: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = raw_g.shape[0], raw_g.shape[1]
        rgc = raw_g.contiguous()
        vic = vis_in.reshape(B * T).contiguous()
        a = torch.empty((B, T, H, D), device=rgc.device, dtype=torch.float32)
        sb = torch.empty((B, T, H, D), device=rgc.device, dtype=torch.float32)
        w = torch.empty((B, T, H, D), device=rgc.device, dtype=torch.float32)
        _gdn2_gate_vis_fwd_kernel[(B * T, H)](
            rgc, vic, a, sb, w, T, H=H, D=D,
            PIN_T0_VIS=pin_t0_vis, VIS_IS_LOGIT=vis_is_logit,
            BLOCK_D=triton.next_power_of_2(D), num_warps=4,
        )
        return a, sb, w

    def _gdn2_gate_vis_bwd_impl(
        raw_g: torch.Tensor, vis_in: torch.Tensor, da: torch.Tensor, dsb: torch.Tensor, dw: torch.Tensor,
        H: int, D: int, pin_t0_vis: bool, vis_is_logit: bool, compute_dvis: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = raw_g.shape[0], raw_g.shape[1]
        rgc = raw_g.contiguous()
        vic = vis_in.reshape(B * T).contiguous()
        dg = torch.empty_like(rgc)
        dvis_part = (
            torch.empty((B * T, H), device=rgc.device, dtype=torch.float32)
            if compute_dvis
            else torch.empty((1,), device=rgc.device, dtype=torch.float32)
        )
        _gdn2_gate_vis_bwd_kernel[(B * T, H)](
            rgc, vic, da.contiguous(), dsb.contiguous(), dw.contiguous(), dg, dvis_part,
            T, H=H, D=D, PIN_T0_VIS=pin_t0_vis, VIS_IS_LOGIT=vis_is_logit,
            COMPUTE_DVIS=compute_dvis, BLOCK_D=triton.next_power_of_2(D), num_warps=4,
        )
        if compute_dvis:
            dvis = dvis_part.sum(dim=-1).reshape(vis_in.shape).to(dtype=vis_in.dtype)
        else:
            dvis = dvis_part
        return dg, dvis

    class _GDN2GateVisFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, raw_g: torch.Tensor, vis_in: torch.Tensor, H: int, D: int, pin_t0_vis: bool, vis_is_logit: bool):
            ctx.save_for_backward(raw_g, vis_in)
            ctx.meta = (H, D, pin_t0_vis, vis_is_logit)
            return _gdn2_gate_vis_fwd_impl(raw_g, vis_in, H, D, pin_t0_vis, vis_is_logit)

        @staticmethod
        def backward(ctx: Any, da: torch.Tensor | None, dsb: torch.Tensor | None, dw: torch.Tensor | None):
            raw_g, vis_in = ctx.saved_tensors
            H, D, pin_t0_vis, vis_is_logit = ctx.meta
            B, T = raw_g.shape[0], raw_g.shape[1]
            z_g = lambda t: t if t is not None else torch.zeros((B, T, H, D), device=raw_g.device, dtype=torch.float32)
            need_dvis = bool(ctx.needs_input_grad[1])
            dg, dvis = _gdn2_gate_vis_bwd_impl(
                raw_g, vis_in, z_g(da), z_g(dsb), z_g(dw), H, D, pin_t0_vis, vis_is_logit, need_dvis
            )
            return dg, (dvis if need_dvis else None), None, None, None, None

    @torch.library.custom_op("second_opt::gdn2_gate_vis_fwd", mutates_args=())
    def _gdn2_gate_vis_fwd_op(
        raw_g: torch.Tensor, vis_in: torch.Tensor, H: int, D: int, pin_t0_vis: bool, vis_is_logit: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _gdn2_gate_vis_fwd_impl(raw_g, vis_in, H, D, pin_t0_vis, vis_is_logit)

    @_gdn2_gate_vis_fwd_op.register_fake
    def _(raw_g, vis_in, H, D, pin_t0_vis, vis_is_logit):
        B, T = raw_g.shape[0], raw_g.shape[1]
        return (
            torch.empty((B, T, H, D), device=raw_g.device, dtype=torch.float32),
            torch.empty((B, T, H, D), device=raw_g.device, dtype=torch.float32),
            torch.empty((B, T, H, D), device=raw_g.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::gdn2_gate_vis_bwd", mutates_args=())
    def _gdn2_gate_vis_bwd_op(
        raw_g: torch.Tensor, vis_in: torch.Tensor, da: torch.Tensor, dsb: torch.Tensor, dw: torch.Tensor,
        H: int, D: int, pin_t0_vis: bool, vis_is_logit: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _gdn2_gate_vis_bwd_impl(raw_g, vis_in, da, dsb, dw, H, D, pin_t0_vis, vis_is_logit, True)

    @_gdn2_gate_vis_bwd_op.register_fake
    def _(raw_g, vis_in, da, dsb, dw, H, D, pin_t0_vis, vis_is_logit):
        return torch.empty_like(raw_g), torch.empty_like(vis_in)

    def _gate_vis_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        del output
        raw_g, vis_in, H, D, pin_t0_vis, vis_is_logit = inputs
        ctx.save_for_backward(raw_g, vis_in)
        ctx.meta = (H, D, pin_t0_vis, vis_is_logit)

    def _gate_vis_bwd(ctx: Any, da: torch.Tensor | None, dsb: torch.Tensor | None, dw: torch.Tensor | None):
        raw_g, vis_in = ctx.saved_tensors
        H, D, pin_t0_vis, vis_is_logit = ctx.meta
        B, T = raw_g.shape[0], raw_g.shape[1]
        z_g = lambda t: t if t is not None else torch.zeros((B, T, H, D), device=raw_g.device, dtype=torch.float32)
        dg, dvis = _gdn2_gate_vis_bwd_op(raw_g, vis_in, z_g(da), z_g(dsb), z_g(dw), H, D, pin_t0_vis, vis_is_logit)
        return dg, dvis, None, None, None, None

    _gdn2_gate_vis_fwd_op.register_autograd(_gate_vis_bwd, setup_context=_gate_vis_setup_ctx)

    def _gdn2_sal_sqrt_pi_fwd_impl(sal_all: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
        B, _L, H = sal_all.shape
        sc = sal_all if sal_all.stride(2) == 1 else sal_all.contiguous()
        spi = torch.empty((B, T, N, H), device=sc.device, dtype=torch.float32)
        BLOCK_N = min(1024, triton.next_power_of_2(max(16, N)))
        _gdn2_sal_sqrt_pi_fwd_kernel[(B * T, H)](
            sc, spi, sc.stride(0), sc.stride(1), R, T, N, H=H, BLOCK_N=BLOCK_N, num_warps=4
        )
        return spi

    def _gdn2_sal_sqrt_pi_bwd_impl(
        spi: torch.Tensor, dspi: torch.Tensor, R: int, out_dtype: torch.dtype
    ) -> torch.Tensor:
        B, T, N, H = spi.shape
        L = R + T * N
        dsal = torch.empty((B, L, H), device=spi.device, dtype=out_dtype)
        BLOCK_N = min(1024, triton.next_power_of_2(max(16, N)))
        _gdn2_sal_sqrt_pi_bwd_kernel[(B * T, H)](
            spi.contiguous(), dspi.contiguous(), dsal, R, T, N, L, H=H, BLOCK_N=BLOCK_N, num_warps=4
        )
        return dsal

    class _GDN2SalSqrtPiFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, sal_all: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
            spi = _gdn2_sal_sqrt_pi_fwd_impl(sal_all, R, T, N)
            ctx.save_for_backward(spi)
            ctx.meta = (R, sal_all.dtype)
            return spi

        @staticmethod
        def backward(ctx: Any, dspi: torch.Tensor):
            (spi,) = ctx.saved_tensors
            R, out_dtype = ctx.meta
            return _gdn2_sal_sqrt_pi_bwd_impl(spi, dspi, R, out_dtype), None, None, None

    @torch.library.custom_op("second_opt::gdn2_sal_sqrt_pi_fwd", mutates_args=())
    def _gdn2_sal_sqrt_pi_fwd_op(sal_all: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
        return _gdn2_sal_sqrt_pi_fwd_impl(sal_all, R, T, N)

    @_gdn2_sal_sqrt_pi_fwd_op.register_fake
    def _(sal_all: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
        B, _L, H = sal_all.shape
        return torch.empty((B, T, N, H), device=sal_all.device, dtype=torch.float32)

    @torch.library.custom_op("second_opt::gdn2_sal_sqrt_pi_bwd", mutates_args=())
    def _gdn2_sal_sqrt_pi_bwd_op(spi: torch.Tensor, dspi: torch.Tensor, R: int, out_dtype_code: int) -> torch.Tensor:
        return _gdn2_sal_sqrt_pi_bwd_impl(spi, dspi, R, _code_to_dtype(out_dtype_code))

    @_gdn2_sal_sqrt_pi_bwd_op.register_fake
    def _(spi: torch.Tensor, dspi: torch.Tensor, R: int, out_dtype_code: int) -> torch.Tensor:
        B, T, N, H = spi.shape
        return torch.empty((B, R + T * N, H), device=spi.device, dtype=_code_to_dtype(out_dtype_code))

    def _sal_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        sal_all, R, _T, _N = inputs
        ctx.save_for_backward(output)
        ctx.meta = (R, _dtype_code(sal_all.dtype))

    def _sal_bwd(ctx: Any, dspi: torch.Tensor):
        (spi,) = ctx.saved_tensors
        R, dc = ctx.meta
        return _gdn2_sal_sqrt_pi_bwd_op(spi, dspi, R, dc), None, None, None

    _gdn2_sal_sqrt_pi_fwd_op.register_autograd(_sal_bwd, setup_context=_sal_setup_ctx)

    def _gdn2_temp_rope_fwd_impl(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        B, T, H, N, D = x.shape
        HALF_D = D // 2
        xc = x.contiguous()
        thc = theta.float().contiguous()
        y = torch.empty_like(xc)
        BLOCK_N = 32
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        _gdn2_temp_rope_fwd_kernel[(triton.cdiv(N, BLOCK_N), B * T * H)](
            xc.view(B * T * H, N, D), thc.view(B * T * H, HALF_D), y.view(B * T * H, N, D),
            N, HALF_D=HALF_D, BLOCK_N=BLOCK_N, BLOCK_HD=BLOCK_HD, num_warps=4,
        )
        return y

    def _gdn2_temp_rope_bwd_impl(x: torch.Tensor, theta: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, N, D = x.shape
        HALF_D = D // 2
        xc = x.contiguous()
        thc = theta.float().contiguous()
        dyc = dy.contiguous()
        dx = torch.empty_like(xc)
        BLOCK_N = 32
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        n_tiles_n = triton.cdiv(N, BLOCK_N)
        dth_part = torch.empty((B * T * H, n_tiles_n, HALF_D), device=xc.device, dtype=torch.float32)
        _gdn2_temp_rope_bwd_kernel[(n_tiles_n, B * T * H)](
            xc.view(B * T * H, N, D), thc.view(B * T * H, HALF_D), dyc.view(B * T * H, N, D),
            dx.view(B * T * H, N, D), dth_part, N, n_tiles_n,
            HALF_D=HALF_D, BLOCK_N=BLOCK_N, BLOCK_HD=BLOCK_HD, num_warps=4,
        )
        dth = dth_part.sum(dim=1).view(B, T, H, HALF_D).to(dtype=theta.dtype)
        return dx, dth

    class _GDN2TempRoPEFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(x, theta)
            return _gdn2_temp_rope_fwd_impl(x, theta)

        @staticmethod
        def backward(ctx: Any, dy: torch.Tensor):
            x, theta = ctx.saved_tensors
            return _gdn2_temp_rope_bwd_impl(x, theta, dy)

    @torch.library.custom_op("second_opt::gdn2_temp_rope_fwd", mutates_args=())
    def _gdn2_temp_rope_fwd_op(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return _gdn2_temp_rope_fwd_impl(x, theta)

    @_gdn2_temp_rope_fwd_op.register_fake
    def _(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op("second_opt::gdn2_temp_rope_bwd", mutates_args=())
    def _gdn2_temp_rope_bwd_op(x: torch.Tensor, theta: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _gdn2_temp_rope_bwd_impl(x, theta, dy)

    @_gdn2_temp_rope_bwd_op.register_fake
    def _(x: torch.Tensor, theta: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(x), torch.empty_like(theta)

    def _temp_rope_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del output
        ctx.save_for_backward(inputs[0], inputs[1])

    def _temp_rope_bwd(ctx: Any, dy: torch.Tensor):
        x, theta = ctx.saved_tensors
        return _gdn2_temp_rope_bwd_op(x, theta, dy)

    _gdn2_temp_rope_fwd_op.register_autograd(_temp_rope_bwd, setup_context=_temp_rope_setup_ctx)

    def _is_grad_checkpoint_active() -> bool:
        """True iff executing inside `torch.utils.checkpoint` (reentrant or non-reentrant)."""
        ckpt_mod = getattr(torch.utils, "checkpoint", None)
        if ckpt_mod is not None:
            is_rec = getattr(ckpt_mod, "_is_recomputing", None)
            if callable(is_rec) and bool(is_rec()):
                return True
        try:
            hooks = torch._C._autograd._top_saved_tensors_default_hooks(False)
            if hooks is not None and len(hooks) > 0 and bool(getattr(hooks[0], "_checkpoint_internal", False)):
                return True
        except Exception:
            pass
        try:
            if torch._C._current_graph_task_id() >= 0:
                return True
        except Exception:
            pass
        return False

    def _gdn2_core_fwd_impl(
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
        *,
        return_cached: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        B, L, H, D = q_all.shape
        HALF_D = D // 2
        dev = q_all.device
        if q_all.is_cuda and torch.is_autocast_enabled("cuda"):
            gemm_dtype = torch.get_autocast_dtype("cuda")
        else:
            gemm_dtype = q_all.dtype

        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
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

        q_f = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
        k_w = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
        v_w = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
        rstd_q = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        rstd_k = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
        _gdn2_qkv_prep_full_fwd_kernel[grid_qkv](
            qc, kc, vc, spic, cosc, sinc,
            q_f, k_w, v_w, rstd_q, rstd_k,
            qc.stride(0), qc.stride(1), kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
            R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )

        k_w_t = k_w.transpose(-1, -2)
        G = torch.matmul(k_w_t, k_w)
        U = torch.matmul(k_w_t, v_w)
        del k_w_t, v_w
        if not return_cached:
            del k_w

        eff_has_init = has_init or (R > 0)
        prec = _dot_prec(gemm_dtype)
        g_dt = _triton_dtype(gemm_dtype)
        if R > 0:
            if R <= 32 and D >= 32:
                eff_init = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
                R_PAD = 16 if R <= 16 else 32
                BLOCK_C = min(32, D)
                init_arg_k = init_state.float().contiguous() if has_init else eff_init
                _gdn2_prefix_s_pre_fwd_kernel[(D // BLOCK_C, B * H)](
                    kc, vc, init_arg_k, eff_init,
                    kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), R,
                    H=H, D=D, R_PAD=R_PAD, BLOCK_C=BLOCK_C,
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

        S_all = torch.empty((B, T, H, D, D), device=dev, dtype=gemm_dtype)
        S_final = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
        BLOCK_N_SCAN = min(32, D)
        grid_scan = (triton.cdiv(D, BLOCK_N_SCAN), B * H)
        if D == 128:
            _gdn2_state_scan_fwd_d128_kernel[grid_scan](
                G, U, ac, sbc, wc, eff_init, S_all, S_final,
                T, H, int(n_fwd_heads), HAS_INIT=eff_has_init, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
            )
        else:
            _gdn2_state_scan_fwd_small_kernel[grid_scan](
                G, U, ac, sbc, wc, eff_init, S_all, S_final,
                T, H, int(n_fwd_heads), D=D, HAS_INIT=eff_has_init, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
            )

        o_mem = torch.matmul(q_f, S_all)
        if not return_cached:
            del q_f
        out_4d = torch.empty((B, L, H, D), device=dev, dtype=gemm_dtype)

        if R > 0:
            S_prefix = _prefix_state(S_all, S_final, n_fwd_heads)
            if R <= 32 and D >= 32:
                R_PAD = 16 if R <= 16 else 32
                _gdn2_prefix_readout_fwd_kernel[(B * H,)](
                    qc, vc, S_prefix, onw_f, ds_f, out_4d,
                    qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), out_4d.stride(0), R,
                    H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps,
                    PREC=prec, GEMM_DT=g_dt, num_warps=4,
                )
            else:
                with torch.no_grad():
                    qp_raw = qc[:, :R].float()
                    qp_norm = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                    qp = qp_norm.permute(0, 2, 1, 3)
                    vp = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                    o_pre_mem = torch.matmul(qp, S_prefix.to(dtype=gemm_dtype))
                    z_pre = o_pre_mem.float() + ds_f.view(1, H, 1, 1) * vp.float()
                    rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                    o_pre_4d = (z_pre * rstd_pre * onw_f).to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                    out_4d[:, :R].copy_(o_pre_4d)

        rstd_o = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        _gdn2_out_norm_skip_full_fwd_kernel[grid_qkv](
            o_mem, vc, onw_f, ds_f, out_4d, rstd_o,
            vc.stride(0), vc.stride(1), out_4d.stride(0), R, T, N,
            H=H, D=D, eps=rms_norm_eps,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        if return_cached:
            return out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init, q_f, k_w, o_mem
        del o_mem
        return out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init

    def _gdn2_core_bwd_impl(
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
        *,
        cached_q_f: torch.Tensor | None = None,
        cached_k_w: torch.Tensor | None = None,
        cached_o_mem: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        B, L, H, D = q_all.shape
        HALF_D = D // 2
        BT = B * T
        BTH = BT * H
        dev = q_all.device
        gemm_dtype = G.dtype
        prec = _dot_prec(gemm_dtype)
        g_dt = _triton_dtype(gemm_dtype)

        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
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

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), BT)

        if cached_q_f is not None and cached_q_f.numel() > 0:
            q_f = cached_q_f
        else:
            q_f = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
            _gdn2_q_recompute_fwd_kernel[grid_qkv](
                qc, rstd_q, cosc, sinc, q_f,
                qc.stride(0), qc.stride(1), R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
                BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
                num_warps=4,
            )
        if cached_o_mem is not None and cached_o_mem.numel() > 0:
            o_mem = cached_o_mem
        else:
            o_mem = torch.matmul(q_f, S_all)

        dom = torch.empty_like(o_mem)
        dv_all = torch.empty((B, L, H, D), device=dev, dtype=v_all.dtype)
        n_tiles = triton.cdiv(N, BLOCK_N_TOK)
        n_h_tiles = triton.cdiv(H, BLOCK_H)
        n_splits_n = min(n_tiles, max(1, 592 // max(1, BT * n_h_tiles)))
        dw_part = torch.empty((n_splits_n * BT * n_h_tiles, D), device=dev, dtype=torch.float32)
        dds_part = torch.empty((n_splits_n * BT, H), device=dev, dtype=torch.float32)

        _gdn2_out_norm_skip_full_bwd_kernel[(n_splits_n, n_h_tiles, BT)](
            o_mem, vc, onw_f, ds_f, dyc, rstd_o,
            dom, dv_all, dw_part, dds_part,
            vc.stride(0), vc.stride(1), dyc.stride(0), dyc.stride(1), dv_all.stride(0),
            R, T, N, n_tiles, n_splits_n, n_h_tiles, BT,
            H=H, D=D, BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        del o_mem
        d_o_norm_w = dw_part.sum(dim=0)
        d_d_skip = dds_part.sum(dim=0)
        del dw_part, dds_part

        dS_all = torch.matmul(q_f.transpose(-1, -2), dom)
        del q_f
        dq_f = torch.matmul(dom, S_all.transpose(-1, -2))
        del dom

        dq_all = torch.empty((B, L, H, D), device=dev, dtype=q_all.dtype)
        _gdn2_q_prep_bwd_kernel[grid_qkv](
            qc, rstd_q, cosc, sinc, dq_f, dq_all,
            qc.stride(0), qc.stride(1), dq_all.stride(0), R, T, N,
            H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        del dq_f

        if R > 0:
            S_prefix = _prefix_state(S_all, S_final, n_fwd_heads)
            prompt_read = T > 1 and n_fwd_heads == H
            combine_ext = has_dS_fin_ext and not prompt_read
            if R <= 32 and D >= 32:
                R_PAD = 16 if R <= 16 else 32
                dv_pre_skip = torch.empty((B, R, H, D), device=dev, dtype=torch.float32)
                dS_fin_tot = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
                dw_pre_part = torch.empty((B * H, D), device=dev, dtype=torch.float32)
                dds_pre_part = torch.empty((B, H), device=dev, dtype=torch.float32)
                dsf_ext_arg = dS_fin_ext.float().contiguous() if combine_ext else dS_fin_tot
                _gdn2_prefix_readout_bwd_kernel[(B * H,)](
                    qc, vc, S_prefix, onw_f, ds_f, dyc, dsf_ext_arg,
                    dq_all, dv_pre_skip, dS_fin_tot, dw_pre_part, dds_pre_part,
                    qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), dyc.stride(0), dyc.stride(1), dq_all.stride(0), R,
                    H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps,
                    HAS_DSF_EXT=combine_ext, PREC=prec, GEMM_DT=g_dt, num_warps=4,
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
                sf_g = S_prefix.to(dtype=gemm_dtype)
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
                dS_fin_tot = (dS_fin_pre + dS_fin_ext.float()) if combine_ext else dS_fin_pre
            has_ds_fin_scan = True
            if prompt_read:
                # External state gradients still belong to the last frame.
                dS_all[:, 0].add_(dS_fin_tot)
                dS_fin_tot = dS_fin_ext.float().contiguous() if has_dS_fin_ext else dS_fin_tot
                has_ds_fin_scan = has_dS_fin_ext
        else:
            dv_pre_skip = None
            dS_fin_tot = dS_fin_ext.float().contiguous() if has_dS_fin_ext else torch.empty((1,), device=dev, dtype=torch.float32)
            has_ds_fin_scan = has_dS_fin_ext

        eff_has_init = has_init or (R > 0)
        BLOCK_N_SCAN = min(32, D)
        n_col_tiles = triton.cdiv(D, BLOCK_N_SCAN)

        dU = torch.empty_like(U)
        P = torch.empty((B, T, H, D, D), device=dev, dtype=gemm_dtype)
        X = torch.empty((B, T, H, D, D), device=dev, dtype=gemm_dtype)
        da_part = torch.empty((B, T, H, n_col_tiles, D), device=dev, dtype=torch.float32)
        dsb_part = torch.empty((B, T, H, n_col_tiles, D), device=dev, dtype=torch.float32)
        dw = torch.empty((B, T, H, D), device=dev, dtype=torch.float32)
        d_eff_init = (
            torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
            if eff_has_init
            else torch.empty((1,), device=dev, dtype=torch.float32)
        )

        grid_scan = (n_col_tiles, B * H)
        if D == 128:
            _gdn2_state_scan_bwd_d128_kernel[grid_scan](
                G, U, ac, sbc, wc, eff_init, S_all, dS_all, dS_fin_tot,
                dU, P, X, da_part, dsb_part, dw, d_eff_init,
                T, H, int(n_fwd_heads), HAS_INIT=eff_has_init, HAS_DS_FIN=has_ds_fin_scan,
                N_COL_TILES=n_col_tiles, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
            )
        else:
            _gdn2_state_scan_bwd_small_kernel[grid_scan](
                G, U, ac, sbc, wc, eff_init, S_all, dS_all, dS_fin_tot,
                dU, P, X, da_part, dsb_part, dw, d_eff_init,
                T, H, int(n_fwd_heads), D=D, HAS_INIT=eff_has_init, HAS_DS_FIN=has_ds_fin_scan,
                N_COL_TILES=n_col_tiles, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
            )
        del dS_all, dS_fin_tot

        dG_3d = torch.bmm(P.reshape(BTH, D, D), X.reshape(BTH, D, D).transpose(-1, -2)).to(dtype=gemm_dtype)
        del P, X
        dG_sym_3d = -(dG_3d + dG_3d.transpose(-1, -2))
        del dG_3d
        da = da_part.sum(dim=-2)
        dsb = dsb_part.sum(dim=-2)
        del da_part, dsb_part

        if cached_k_w is not None and cached_k_w.numel() > 0:
            k_w = cached_k_w
        else:
            k_w = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
            _gdn2_k_recompute_fwd_kernel[grid_qkv](
                kc, spic, rstd_k, cosc, sinc, k_w,
                kc.stride(0), kc.stride(1), R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
                BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
                num_warps=4,
            )
        k_w_3d = k_w.reshape(BTH, N, D)
        dU_3d = dU.reshape(BTH, D, D)

        buf_3d = torch.bmm(k_w_3d, dU_3d)
        dspi = torch.empty((B, T, N, H), device=dev, dtype=torch.float32)
        _gdn2_v_prep_bwd_accum_inplace_vw_kernel[grid_qkv](
            vc, spic, buf_3d, dv_all, dspi,
            vc.stride(0), vc.stride(1), dv_all.stride(0), R, T, N,
            H=H, HALF_D=HALF_D,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )

        dk_w_3d = torch.bmm(k_w_3d, dG_sym_3d)
        del k_w, k_w_3d, dG_sym_3d
        dk_w_3d.baddbmm_(buf_3d, dU_3d.transpose(-1, -2))
        del buf_3d, dU, dU_3d

        dk_all = torch.empty((B, L, H, D), device=dev, dtype=k_all.dtype)
        _gdn2_k_prep_bwd_accum_spi_kernel[grid_qkv](
            kc, spic, rstd_k, cosc, sinc, dk_w_3d, dk_all, dspi,
            kc.stride(0), kc.stride(1), dk_all.stride(0), R, T, N,
            H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        del dk_w_3d

        if R > 0:
            assert dv_pre_skip is not None
            if R <= 32 and D >= 32:
                R_PAD = 16 if R <= 16 else 32
                _gdn2_prefix_s_pre_bwd_kernel[(B * H,)](
                    kc, vc, d_eff_init, dv_pre_skip, dk_all, dv_all,
                    kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), dk_all.stride(0), dv_all.stride(0), R,
                    H=H, HALF_D=HALF_D, R_PAD=R_PAD, GEMM_DT=g_dt, num_warps=4,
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

    class _GDN2CoreFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
            sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
            o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
            init_state: torch.Tensor, has_init: bool,
            R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
            cache_fwd_intermediates: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            any_req_grad = any(
                t.requires_grad
                for t in (q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, init_state)
            )
            cache_active = bool(cache_fwd_intermediates) and any_req_grad and (not _is_grad_checkpoint_active())
            res = _gdn2_core_fwd_impl(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
                has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                return_cached=cache_active,
            )
            if cache_active:
                out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init, q_f, k_w, o_mem = res
            else:
                out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = res
                empty = q_all.new_empty((0,))
                q_f = k_w = o_mem = empty
            ctx.save_for_backward(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                q_f, k_w, o_mem,
            )
            ctx.meta = (has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps)
            return out_4d, S_final

        @staticmethod
        def backward(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None):
            (
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                cached_q_f, cached_k_w, cached_o_mem,
            ) = ctx.saved_tensors
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps = ctx.meta
            dy_arg = dy_4d if dy_4d is not None else torch.zeros_like(q_all, dtype=G.dtype)
            has_dsf = dS_fin is not None
            dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=torch.float32)
            dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_bwd_impl(
                dy_arg, dsf_arg, has_dsf,
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                cached_q_f=cached_q_f,
                cached_k_w=cached_k_w,
                cached_o_mem=cached_o_mem,
            )
            return (
                dq, dk, dv, dspi, da, dsb, dw, donw, dds, None, None,
                (d_init if has_init else None),
                None, None, None, None, None, None, None, None,
            )

    @torch.library.custom_op("second_opt::gdn2_core_fwd", mutates_args=())
    def _gdn2_core_fwd_op(
        q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
        sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
        o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        init_state: torch.Tensor, has_init: bool,
        R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        return _gdn2_core_fwd_impl(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )

    @_gdn2_core_fwd_op.register_fake
    def _(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    ):
        B, L, H, D = q_all.shape
        dev = q_all.device
        dt = q_all.dtype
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

    @torch.library.custom_op("second_opt::gdn2_core_bwd", mutates_args=())
    def _gdn2_core_bwd_op(
        dy_4d: torch.Tensor, dS_fin_ext: torch.Tensor, has_dS_fin_ext: bool,
        q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
        sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
        o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        rstd_q: torch.Tensor, rstd_k: torch.Tensor, G: torch.Tensor, U: torch.Tensor,
        S_all: torch.Tensor, S_final: torch.Tensor, rstd_o: torch.Tensor, eff_init: torch.Tensor,
        has_init: bool, R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        return _gdn2_core_bwd_impl(
            dy_4d, dS_fin_ext, has_dS_fin_ext,
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )

    @_gdn2_core_bwd_op.register_fake
    def _(
        dy_4d, dS_fin_ext, has_dS_fin_ext, q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t,
        o_norm_w, d_skip, cos, sin, rstd_q, rstd_k, G, U, S_all, S_final,
        rstd_o, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    ):
        B, _L, H, D = q_all.shape
        dev = q_all.device
        return (
            torch.empty_like(q_all),
            torch.empty_like(k_all),
            torch.empty_like(v_all),
            torch.empty((B, T, N, H), device=dev, dtype=torch.float32),
            torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
            torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
            torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
            torch.empty_like(o_norm_w),
            torch.empty_like(d_skip),
            torch.empty((B, H, D, D), device=dev, dtype=torch.float32) if has_init else torch.empty((1,), device=dev, dtype=torch.float32),
        )

    def _core_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, _init, has_init, R, T, N, nf, ur, eps = inputs
        _out, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = output
        ctx.save_for_backward(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        )
        ctx.meta = (has_init, R, T, N, nf, ur, eps)

    def _core_bwd(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None, *_unused: Any):
        (
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        ) = ctx.saved_tensors
        has_init, R, T, N, nf, ur, eps = ctx.meta
        dy_arg = dy_4d if dy_4d is not None else torch.zeros_like(q_all, dtype=G.dtype)
        has_dsf = dS_fin is not None
        dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=torch.float32)
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_bwd_op(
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

    _gdn2_core_fwd_op.register_autograd(_core_bwd, setup_context=_core_setup_ctx)

    def _gdn2_core_fwd_autocast_cuda(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    ):
        dt = torch.get_autocast_dtype("cuda")
        q_c = q_all.to(dtype=dt) if (q_all.is_cuda and q_all.dtype == torch.float32) else q_all
        k_c = k_all.to(dtype=dt) if (k_all.is_cuda and k_all.dtype == torch.float32) else k_all
        v_c = v_all.to(dtype=dt) if (v_all.is_cuda and v_all.dtype == torch.float32) else v_all
        with torch.amp.autocast("cuda", enabled=False):
            return _gdn2_core_fwd_op(
                q_c, k_c, v_c, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
                has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            )

    _SECOND_OPT_GDN2_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")
    _SECOND_OPT_GDN2_AUTOCAST_LIB.impl("gdn2_core_fwd", _gdn2_core_fwd_autocast_cuda, "AutocastCUDA")

    # ---- Wave-6B (S11) Zero-Intermediate Register-Fused D=128 GDN2 Core ----

    def _w6_select_n_splits(bth: int, n_tiles: int, target_ctas: int = 1024, max_splits: int = 4) -> int:
        """Choose deterministic split-N count saturating B300 SMs while keeping partial buffers compact."""
        if n_tiles <= 1:
            return 1
        if bth >= target_ctas:
            return 1
        want = (target_ctas + bth - 1) // bth
        return max(1, min(n_tiles, max_splits, want))

    def _w6_select_n_groups(bth: int, n_tiles: int, target_ctas: int = 2048) -> int:
        """Choose number of token-tile groups per (b, t, h) for zero-reduction readout/KV-bwd kernels."""
        if n_tiles <= 1:
            return 1
        want = max(1, (target_ctas + bth - 1) // bth)
        return min(n_tiles, want)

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
        """1-pass fused k_prep + v_prep -> symmetric G, U (D=128), ZERO k_w/v_w HBM."""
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

        # Symmetric G needs only 3 [64, 64] accumulators (G10 == G01^T).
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
        out_ptr,                # [B, R + T*N, H, 128] contiguous (writes spatial at offset R)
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
        """1-pass fused q_prep + o_mem=q_f@S_all + out_norm_skip (D=128), ZERO q_f/o_mem HBM."""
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

        # Load S_all[b, t, h] (32 KB BF16) ONCE and reuse across all tiles in this CTA.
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
    def _gdn2_rope_fwd_128(u, cos, sin, BLOCK_N: tl.constexpr):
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
        dq_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes spatial at offset R)
        dv_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes dv_skip at offset R)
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
        """1-pass 0-spill 128-wide TCGen05 Q/readout/out_norm_skip bwd (BF16/FP16, SMEM=80 KiB)."""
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

            q_base = q_bh_base + l_offs[:, None] * sq_l
            q = tl.load(q_ptr + q_base + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            uq = (q * tl.sigmoid(q)) * rstd_q[:, None]
            if USE_ROPE:
                cos = tl.load(cos_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=0.0).to(tl.float32)
                rq = _gdn2_rope_fwd_128(uq, cos, sin, BLOCK_N=BLOCK_N)
            else:
                rq = uq
            rq_g = tl.where(m2, rq, 0.0).to(GEMM_DT)

            om = tl.dot(rq_g, S, input_precision=PREC).to(GEMM_DT).to(tl.float32)

            v = tl.load(v_ptr + v_bh_base + l_offs[:, None] * sv_l + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            rstd_o = tl.load(rstd_o_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            zh = (om + ds * v) * rstd_o[:, None]
            dy = tl.load(dy_ptr + dy_bh_base + l_offs[:, None] * sdy_l + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            dw_acc += tl.sum(tl.where(m2, dy * zh, 0.0), axis=0)
            dy_w = dy * wn[None, :]
            dz = (dy_w - zh * (tl.sum(dy_w * zh, axis=1) / 128.0)[:, None]) * rstd_o[:, None]
            dds_acc += tl.sum(tl.where(m2, dz * v, 0.0))
            tl.store(dv_all_ptr + dv_bh_base + l_offs[:, None] * sd_l + d128[None, :], dz * ds, mask=m2)

            dz_g = tl.where(m2, dz, 0.0).to(GEMM_DT)
            dS = tl.dot(tl.trans(rq_g), dz_g, acc=dS, input_precision=PREC)
            drq_g = tl.dot(dz_g, tl.trans(S), input_precision=PREC).to(GEMM_DT)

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
        dG_sym_ptr,             # [B, T, H, 128, 128] GEMM_DT (symmetric)
        dv_all_ptr,             # [B, R + T*N, H, 128] contiguous (accumulates in-place at offset R)
        dk_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes spatial at offset R)
        dspi_ptr,               # [B, T, N, H] fp32 (written ONCE, zero RMW)
        sk_b, sk_l, sv_b, sv_l, sdv_b, sdk_b,
        R, T, N, n_tiles, n_groups,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        """1-pass 128-wide TCGen05 KV/spi bwd using RoPE Orthogonality <dkw, R uk> == <R^T dkw, uk> (SMEM=68 KiB)."""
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

            k_base = k_bh_base + l_offs[:, None] * sk_l
            k = tl.load(k_ptr + k_base + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            spi = tl.load(spi_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h, mask=n_mask, other=0.0).to(tl.float32)
            uk = (k * tl.sigmoid(k)) * rstd_k[:, None]
            if USE_ROPE:
                cos = tl.load(cos_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + tn_offs[:, None] * 64 + d64[None, :], mask=m2, other=0.0).to(tl.float32)
                rk = _gdn2_rope_fwd_128(uk, cos, sin, BLOCK_N=BLOCK_N)
            else:
                rk = uk
            kw_g = tl.where(m2, rk * spi[:, None], 0.0).to(GEMM_DT)

            dvw_g = tl.dot(kw_g, dU, input_precision=PREC).to(GEMM_DT)
            v = tl.load(v_ptr + v_bh_base + l_offs[:, None] * sv_l + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            dspi_v = tl.sum(dvw_g.to(tl.float32) * v, axis=1)
            vw_g = tl.where(m2, v * spi[:, None], 0.0).to(GEMM_DT)
            dv_base = dv_bh_base + l_offs[:, None] * sd_l
            dv_p = tl.load(dv_all_ptr + dv_base + d128[None, :], mask=m2, other=0.0).to(tl.float32)
            tl.store(dv_all_ptr + dv_base + d128[None, :], dv_p + dvw_g.to(tl.float32) * spi[:, None], mask=m2)

            dkw = tl.dot(kw_g, dG, input_precision=PREC)
            dkw_g = tl.dot(vw_g, tl.trans(dU), acc=dkw, input_precision=PREC).to(GEMM_DT)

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
    def _gdn2_q_readout_out_norm_skip_d128_bwd_fp32_kernel(
        q_ptr,                  # [B, R + T*N, H, 128]
        v_ptr,                  # [B, R + T*N, H, 128]
        S_all_ptr,              # [B, T, H, 128, 128] GEMM_DT
        w_ptr,                  # [128] fp32
        ds_ptr,                 # [H] fp32
        dy_ptr,                 # [B, R + T*N, H, 128]
        rstd_q_ptr,             # [B*T*N, H] fp32
        rstd_o_ptr,             # [B*T*N, H] fp32
        cos_ptr, sin_ptr,       # [T*N, 64] fp32
        dq_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes spatial at offset R)
        dv_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes dv_skip at offset R)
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
        """1-pass zero-atomic fused Q/readout/out_norm_skip backward (D=128 FP32, SMEM <= 48 KiB)."""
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

            om1 = tl.dot(rq1_g, tl.load(S_all_ptr + s_base + r0 + c0).to(GEMM_DT), input_precision=PREC)
            om1 = tl.dot(rq2_g, tl.load(S_all_ptr + s_base + r1 + c0).to(GEMM_DT), acc=om1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
            om2 = tl.dot(rq1_g, tl.load(S_all_ptr + s_base + r0 + c1).to(GEMM_DT), input_precision=PREC)
            om2 = tl.dot(rq2_g, tl.load(S_all_ptr + s_base + r1 + c1).to(GEMM_DT), acc=om2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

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
    def _gdn2_kv_prep_bwd_d128_ortho_fp32_kernel(
        k_ptr,                  # [B, R + T*N, H, 128]
        v_ptr,                  # [B, R + T*N, H, 128]
        spi_ptr,                # [B, T, N, H] fp32
        rstd_k_ptr,             # [B*T*N, H] fp32
        cos_ptr, sin_ptr,       # [T*N, 64] fp32
        dU_ptr,                 # [B, T, H, 128, 128] GEMM_DT
        dG_sym_ptr,             # [B, T, H, 128, 128] GEMM_DT (symmetric: dG10 == dG01^T)
        dv_all_ptr,             # [B, R + T*N, H, 128] contiguous (accumulates in-place at offset R)
        dk_all_ptr,             # [B, R + T*N, H, 128] contiguous (writes spatial at offset R)
        dspi_ptr,               # [B, T, N, H] fp32 (written ONCE, zero RMW)
        sk_b, sk_l, sv_b, sv_l, sdv_b, sdk_b,
        R, T, N, n_tiles, n_groups,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PREC: tl.constexpr,
        GEMM_DT: tl.constexpr,
    ):
        """1-pass zero-atomic fused K/V/spi backward (D=128 FP32, SMEM <= 48 KiB)."""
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

            dvw1 = tl.dot(kw1_g, tl.load(dU_ptr + mat_base + r0 + c0).to(GEMM_DT), input_precision=PREC)
            dvw1 = tl.dot(kw2_g, tl.load(dU_ptr + mat_base + r1 + c0).to(GEMM_DT), acc=dvw1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
            dvw2 = tl.dot(kw1_g, tl.load(dU_ptr + mat_base + r0 + c1).to(GEMM_DT), input_precision=PREC)
            dvw2 = tl.dot(kw2_g, tl.load(dU_ptr + mat_base + r1 + c1).to(GEMM_DT), acc=dvw2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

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

            dkw1 = tl.dot(kw1_g, tl.load(dG_sym_ptr + mat_base + r0 + c0).to(GEMM_DT), input_precision=PREC)
            dkw1 = tl.dot(kw2_g, tl.load(dG_sym_ptr + mat_base + r1 + c0).to(GEMM_DT), acc=dkw1, input_precision=PREC)
            dkw1 = tl.dot(vw1_g, tl.trans(tl.load(dU_ptr + mat_base + r0 + c0).to(GEMM_DT)), acc=dkw1, input_precision=PREC)
            dkw1 = tl.dot(vw2_g, tl.trans(tl.load(dU_ptr + mat_base + r0 + c1).to(GEMM_DT)), acc=dkw1, input_precision=PREC)

            dkw2 = tl.dot(kw1_g, tl.load(dG_sym_ptr + mat_base + r0 + c1).to(GEMM_DT), input_precision=PREC)
            dkw2 = tl.dot(kw2_g, tl.load(dG_sym_ptr + mat_base + r1 + c1).to(GEMM_DT), acc=dkw2, input_precision=PREC)
            dkw2 = tl.dot(vw1_g, tl.trans(tl.load(dU_ptr + mat_base + r1 + c0).to(GEMM_DT)), acc=dkw2, input_precision=PREC)
            dkw2 = tl.dot(vw2_g, tl.trans(tl.load(dU_ptr + mat_base + r1 + c1).to(GEMM_DT)), acc=dkw2, input_precision=PREC)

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

    def _gdn2_core_w6_fwd_impl(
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
        if (not _HAS_TRITON) or (not q_all.is_cuda) or (D != 128) or (N == 0) or (T == 0) or (B == 0):
            return _gdn2_core_fwd_impl(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
                has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            )

        dev = q_all.device
        if q_all.is_cuda and torch.is_autocast_enabled("cuda"):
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

        # 1. Zero-intermediate KV prep -> symmetric G, U + rstd_k (ZERO k_w / v_w HBM)
        rstd_k = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        n_splits_gu = _w6_select_n_splits(BTH, n_tiles_kv, target_ctas=256, max_splits=4)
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

        # 2. Prefix init_state seeding (reuses native _gdn2_prefix_s_pre_fwd_kernel)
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

        # 4. Zero-intermediate Q prep + readout + out_norm_skip (ZERO q_f / o_mem HBM)
        out_4d = torch.empty((B, L, H, 128), device=dev, dtype=gemm_dtype)
        if R > 0:
            S_prefix = _prefix_state(S_all, S_final, n_fwd_heads)
            if R <= 32:
                R_PAD = 16 if R <= 16 else 32
                _gdn2_prefix_readout_fwd_kernel[(B * H,)](
                    qc, vc, S_prefix, onw_f, ds_f, out_4d,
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
                    o_pre_mem = torch.matmul(qp, S_prefix.to(dtype=gemm_dtype))
                    z_pre = o_pre_mem.float() + ds_f.view(1, H, 1, 1) * vp.float()
                    rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                    o_pre_4d = (z_pre * rstd_pre * onw_f).to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                    out_4d[:, :R].copy_(o_pre_4d)

        rstd_q = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        rstd_o = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        bn_q_fwd = 64 if gemm_dtype != torch.float32 else 32
        n_tiles_qf = triton.cdiv(N, bn_q_fwd)
        n_groups_q = _w6_select_n_groups(BTH, n_tiles_qf, target_ctas=2048)
        _gdn2_q_readout_out_norm_skip_d128_fwd_kernel[(n_groups_q, BTH)](
            qc, vc, S_all, onw_f, ds_f, cosc, sinc, out_4d, rstd_q, rstd_o,
            qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), out_4d.stride(0),
            R, T, N, n_tiles_qf, n_groups_q,
            H=H, BLOCK_N=bn_q_fwd, eps=rms_norm_eps, USE_ROPE=use_rope, PREC=prec, GEMM_DT=g_dt,
            num_warps=8, num_stages=1,
        )
        return out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init

    def _gdn2_core_w6_bwd_impl(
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
            return _gdn2_core_bwd_impl(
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

        # 1. Single-pass fused Q + Readout + out_norm_skip backward (ZERO q_f / o_mem / dom / dq_f HBM)
        q_bwd_kernel = (
            _gdn2_q_readout_out_norm_skip_d128_bwd_bf16_kernel
            if is_low_prec
            else _gdn2_q_readout_out_norm_skip_d128_bwd_fp32_kernel
        )
        q_bwd_nw = (8 if BTH >= 1024 else 4) if is_low_prec else 8
        dq_all = torch.empty((B, L, H, 128), device=dev, dtype=q_all.dtype)
        dv_all = torch.empty((B, L, H, 128), device=dev, dtype=v_all.dtype)
        n_splits_q = _w6_select_n_splits(BTH, n_tiles_qb, target_ctas=256, max_splits=4)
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

        # 2. Prefix readout backward (writes dq_all[:, :R] and dS_fin_tot directly)
        if R > 0:
            S_prefix = _prefix_state(S_all, S_final, n_fwd_heads)
            prompt_read = T > 1 and n_fwd_heads == H
            combine_ext = has_dS_fin_ext and not prompt_read
            if R <= 32:
                R_PAD = 16 if R <= 16 else 32
                dv_pre_skip = torch.empty((B, R, H, 128), device=dev, dtype=torch.float32)
                dS_fin_tot = torch.empty((B, H, 128, 128), device=dev, dtype=torch.float32)
                dw_pre_part = torch.empty((B * H, 128), device=dev, dtype=torch.float32)
                dds_pre_part = torch.empty((B, H), device=dev, dtype=torch.float32)
                dsf_ext_arg = dS_fin_ext.float().contiguous() if combine_ext else dS_fin_tot
                _gdn2_prefix_readout_bwd_kernel[(B * H,)](
                    qc, vc, S_prefix, onw_f, ds_f, dyc, dsf_ext_arg,
                    dq_all, dv_pre_skip, dS_fin_tot, dw_pre_part, dds_pre_part,
                    qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1),
                    dyc.stride(0), dyc.stride(1), dq_all.stride(0), R,
                    H=H, HALF_D=64, R_PAD=R_PAD, eps=rms_norm_eps,
                    HAS_DSF_EXT=combine_ext, PREC=prec, GEMM_DT=g_dt, num_warps=4,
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
                sf_g = S_prefix.to(dtype=gemm_dtype)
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
                dS_fin_tot = (dS_fin_pre + dS_fin_ext.float()) if combine_ext else dS_fin_pre
            has_ds_fin_scan = True
            if prompt_read:
                # External state gradients still belong to the last frame.
                dS_all[:, 0].add_(dS_fin_tot)
                dS_fin_tot = dS_fin_ext.float().contiguous() if has_dS_fin_ext else dS_fin_tot
                has_ds_fin_scan = has_dS_fin_ext
        else:
            dv_pre_skip = None
            dS_fin_tot = dS_fin_ext.float().contiguous() if has_dS_fin_ext else torch.empty((1,), device=dev, dtype=torch.float32)
            has_ds_fin_scan = has_dS_fin_ext

        # 3. Native bidirectional WY state scan backward (D=128)
        eff_has_init = has_init or (R > 0)
        BLOCK_N_SCAN = 32
        n_col_tiles = 4

        dU = torch.empty_like(Uc)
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

        # 4. Single-pass fused K + V + spi backward (ZERO k_w / buf_3d / dk_w HBM, ZERO dspi RMW)
        dk_all = torch.empty((B, L, H, 128), device=dev, dtype=k_all.dtype)
        dspi = torch.empty((B, T, N, H), device=dev, dtype=torch.float32)
        kv_bwd_kernel = (
            _gdn2_kv_prep_bwd_d128_ortho_bf16_kernel
            if is_low_prec
            else _gdn2_kv_prep_bwd_d128_ortho_fp32_kernel
        )
        bn_kv_bwd = 64 if is_low_prec else 32
        kv_bwd_nw = 4 if is_low_prec else 8
        n_tiles_kvb = triton.cdiv(N, bn_kv_bwd)
        n_groups_kv = _w6_select_n_groups(BTH, n_tiles_kvb, target_ctas=2048)
        kv_bwd_kernel[(n_groups_kv, BTH)](
            kc, vc, spic, rstd_k, cosc, sinc, dU, dG_sym,
            dv_all, dk_all, dspi,
            kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), dv_all.stride(0), dk_all.stride(0),
            R, T, N, n_tiles_kvb, n_groups_kv,
            H=H, BLOCK_N=bn_kv_bwd, USE_ROPE=use_rope, PREC=prec, GEMM_DT=g_dt,
            num_warps=kv_bwd_nw, num_stages=1,
        )
        del dU, dG_sym

        # 5. Prefix s_pre backward (writes dk_all[:, :R] and dv_all[:, :R] directly)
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

    class _GDN2CoreWave6Fn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
            sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
            o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
            init_state: torch.Tensor, has_init: bool,
            R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
            cache_fwd_intermediates: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            use_core_impl = bool(cache_fwd_intermediates)
            if use_core_impl:
                any_req_grad = any(
                    t.requires_grad
                    for t in (q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, init_state)
                )
                cache_active = any_req_grad and (not _is_grad_checkpoint_active())
                res = _gdn2_core_fwd_impl(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
                    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                    return_cached=cache_active,
                )
                if cache_active:
                    out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init, q_f, k_w, o_mem = res
                else:
                    out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = res
                    empty = q_all.new_empty((0,))
                    q_f = k_w = o_mem = empty
            else:
                out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = _gdn2_core_w6_fwd_impl(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
                    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                )
                empty = q_all.new_empty((0,))
                q_f = k_w = o_mem = empty
            ctx.save_for_backward(
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                q_f, k_w, o_mem,
            )
            ctx.meta = (has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps, use_core_impl)
            return out_4d, S_final

        @staticmethod
        def backward(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None):
            (
                q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                cached_q_f, cached_k_w, cached_o_mem,
            ) = ctx.saved_tensors
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps, use_core_impl = ctx.meta
            dy_arg = dy_4d if dy_4d is not None else torch.zeros(q_all.shape, device=q_all.device, dtype=G.dtype)
            has_dsf = dS_fin is not None
            dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=torch.float32)
            if use_core_impl:
                dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_bwd_impl(
                    dy_arg, dsf_arg, has_dsf,
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                    rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                    cached_q_f=cached_q_f,
                    cached_k_w=cached_k_w,
                    cached_o_mem=cached_o_mem,
                )
            else:
                dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_w6_bwd_impl(
                    dy_arg, dsf_arg, has_dsf,
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
                    rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
                    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
                )
            return (
                dq, dk, dv, dspi, da, dsb, dw, donw, dds, None, None,
                (d_init if has_init else None),
                None, None, None, None, None, None, None, None,
            )

    @torch.library.custom_op("second_opt::gdn2_core_w6_fwd", mutates_args=())
    def _gdn2_core_w6_fwd_op(
        q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
        sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
        o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        init_state: torch.Tensor, has_init: bool,
        R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        return _gdn2_core_w6_fwd_impl(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )

    @_gdn2_core_w6_fwd_op.register_fake
    def _(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    ):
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

    @torch.library.custom_op("second_opt::gdn2_core_w6_bwd", mutates_args=())
    def _gdn2_core_w6_bwd_op(
        dy_4d: torch.Tensor, dS_fin_ext: torch.Tensor, has_dS_fin_ext: bool,
        q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
        sqrt_pi: torch.Tensor, a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor,
        o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        rstd_q: torch.Tensor, rstd_k: torch.Tensor, G: torch.Tensor, U: torch.Tensor,
        S_all: torch.Tensor, S_final: torch.Tensor, rstd_o: torch.Tensor, eff_init: torch.Tensor,
        has_init: bool, R: int, T: int, N: int, n_fwd_heads: int, use_rope: bool, rms_norm_eps: float,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        return _gdn2_core_w6_bwd_impl(
            dy_4d, dS_fin_ext, has_dS_fin_ext,
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )

    @_gdn2_core_w6_bwd_op.register_fake
    def _(
        dy_4d, dS_fin_ext, has_dS_fin_ext, q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t,
        o_norm_w, d_skip, cos, sin, rstd_q, rstd_k, G, U, S_all, S_final,
        rstd_o, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    ):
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

    def _core_w6_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, _init, has_init, R, T, N, nf, ur, eps = inputs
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

    def _gdn2_core_w6_fwd_autocast_cuda(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    ):
        dt = torch.get_autocast_dtype("cuda")
        q_c = q_all.to(dtype=dt) if (q_all.is_cuda and q_all.dtype == torch.float32) else q_all
        k_c = k_all.to(dtype=dt) if (k_all.is_cuda and k_all.dtype == torch.float32) else k_all
        v_c = v_all.to(dtype=dt) if (v_all.is_cuda and v_all.dtype == torch.float32) else v_all
        with torch.amp.autocast("cuda", enabled=False):
            return _gdn2_core_w6_fwd_op(
                q_c, k_c, v_c, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
                has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
            )

    def _gdn2_core_w6_bwd_autocast_cuda(
        dy_4d, dS_fin_ext, has_dS_fin_ext,
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    ):
        dy_c = dy_4d.to(dtype=G.dtype) if (dy_4d.is_cuda and dy_4d.dtype != G.dtype) else dy_4d
        with torch.amp.autocast("cuda", enabled=False):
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

    _SECOND_OPT_GDN2_AUTOCAST_LIB.impl("gdn2_core_w6_fwd", _gdn2_core_w6_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_GDN2_AUTOCAST_LIB.impl("gdn2_core_w6_bwd", _gdn2_core_w6_bwd_autocast_cuda, "AutocastCUDA")

    # ---- S4-Fused GDN2-M3 Ops (Zero Saved [B,T,H,N,D] Activations, Zero slice_backward!) ----

    def _gdn2_m3_summary_fwd_impl(
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        spi1: torch.Tensor,
        spi2: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        has_mimo2: bool,
        R: int,
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _L, H, D = k_all.shape
        HALF_D = D // 2
        dev = k_all.device
        gemm_dtype = (
            torch.get_autocast_dtype("cuda")
            if (k_all.is_cuda and torch.is_autocast_enabled("cuda"))
            else k_all.dtype
        )
        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
        kc = k_all if inner_ok(k_all) else k_all.contiguous()
        vc = v_all if inner_ok(v_all) else v_all.contiguous()
        spi1c = spi1.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)

        k_w1 = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
        v_w1 = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
        rstd_k = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        _gdn2_kv_prep_fwd_kernel[grid_qkv](
            kc, vc, spi1c, cosc, sinc, k_w1, v_w1, rstd_k,
            kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), R, T, N,
            H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        k_w1_t = k_w1.transpose(-1, -2)
        G1 = torch.matmul(k_w1_t, k_w1)
        U1 = torch.matmul(k_w1_t, v_w1)
        del k_w1, k_w1_t, v_w1

        if has_mimo2:
            spi2c = spi2.float().contiguous()
            k_w2 = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
            v_w2 = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
            _gdn2_k_recompute_fwd_kernel[grid_qkv](
                kc, spi2c, rstd_k, cosc, sinc, k_w2,
                kc.stride(0), kc.stride(1), R, T, N,
                H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
                BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
                num_warps=4,
            )
            _gdn2_v_scale_fwd_kernel[grid_qkv](
                vc, spi2c, v_w2, vc.stride(0), vc.stride(1), R, T, N,
                H=H, HALF_D=HALF_D,
                BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
                num_warps=4,
            )
            k_w2_t = k_w2.transpose(-1, -2)
            G2 = torch.matmul(k_w2_t, k_w2)
            U2 = torch.matmul(k_w2_t, v_w2)
            del k_w2, k_w2_t, v_w2
        else:
            G2 = torch.empty((1,), device=dev, dtype=gemm_dtype)
            U2 = torch.empty((1,), device=dev, dtype=gemm_dtype)

        if R > 0:
            g_dt = _triton_dtype(gemm_dtype)
            if R <= 32 and D >= 32:
                s_pre = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
                R_PAD = 16 if R <= 16 else 32
                BLOCK_C = min(32, D)
                _gdn2_prefix_s_pre_fwd_kernel[(D // BLOCK_C, B * H)](
                    kc, vc, s_pre, s_pre,
                    kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), R,
                    H=H, D=D, R_PAD=R_PAD, BLOCK_C=BLOCK_C,
                    HAS_INIT=False, GEMM_DT=g_dt, num_warps=4,
                )
            else:
                with torch.no_grad():
                    kp_raw = kc[:, :R].float()
                    kp_norm = F.normalize(F.silu(kp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                    kp = kp_norm.permute(0, 2, 1, 3)
                    vp_f = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3).float()
                    s_pre = torch.matmul(kp.float().transpose(-1, -2), vp_f) / float(R)
        else:
            s_pre = torch.empty((1,), device=dev, dtype=torch.float32)

        return G1, U1, G2, U2, s_pre, rstd_k

    def _gdn2_m3_summary_bwd_impl(
        dG1: torch.Tensor,
        dU1: torch.Tensor,
        dG2: torch.Tensor,
        dU2: torch.Tensor,
        ds_pre: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        spi1: torch.Tensor,
        spi2: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rstd_k: torch.Tensor,
        has_mimo2: bool,
        R: int,
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, H, D = k_all.shape
        HALF_D = D // 2
        BT = B * T
        BTH = BT * H
        dev = k_all.device
        gemm_dtype = dG1.dtype
        g_dt = _triton_dtype(gemm_dtype)

        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
        kc = k_all if inner_ok(k_all) else k_all.contiguous()
        vc = v_all if inner_ok(v_all) else v_all.contiguous()
        spi1c = spi1.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), BT)

        dk_all = torch.zeros((B, L, H, D), device=dev, dtype=k_all.dtype)
        dv_all = torch.zeros((B, L, H, D), device=dev, dtype=v_all.dtype)

        # Stream 1
        k_w1 = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
        _gdn2_k_recompute_fwd_kernel[grid_qkv](
            kc, spi1c, rstd_k, cosc, sinc, k_w1,
            kc.stride(0), kc.stride(1), R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        k_w1_3d = k_w1.reshape(BTH, N, D)
        dU1_3d = dU1.to(dtype=gemm_dtype).reshape(BTH, D, D)
        dG1_3d = dG1.to(dtype=gemm_dtype).reshape(BTH, D, D)
        dG1_sym = dG1_3d + dG1_3d.transpose(-1, -2)

        buf_3d = torch.bmm(k_w1_3d, dU1_3d)
        dspi1 = torch.empty((B, T, N, H), device=dev, dtype=torch.float32)
        _gdn2_v_prep_bwd_accum_inplace_vw_kernel[grid_qkv](
            vc, spi1c, buf_3d, dv_all, dspi1,
            vc.stride(0), vc.stride(1), dv_all.stride(0), R, T, N,
            H=H, HALF_D=HALF_D,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        dk_w1_3d = torch.bmm(k_w1_3d, dG1_sym)
        del k_w1, k_w1_3d, dG1_sym
        dk_w1_3d.baddbmm_(buf_3d, dU1_3d.transpose(-1, -2))
        del buf_3d, dU1_3d
        _gdn2_k_prep_bwd_accum_spi_kernel[grid_qkv](
            kc, spi1c, rstd_k, cosc, sinc, dk_w1_3d, dk_all, dspi1,
            kc.stride(0), kc.stride(1), dk_all.stride(0), R, T, N,
            H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            ACCUM_DK=False, num_warps=4,
        )
        del dk_w1_3d

        # Stream 2 (Rank-2 MIMO)
        if has_mimo2:
            spi2c = spi2.float().contiguous()
            k_w2 = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
            _gdn2_k_recompute_fwd_kernel[grid_qkv](
                kc, spi2c, rstd_k, cosc, sinc, k_w2,
                kc.stride(0), kc.stride(1), R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
                BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
                num_warps=4,
            )
            k_w2_3d = k_w2.reshape(BTH, N, D)
            dU2_3d = dU2.to(dtype=gemm_dtype).reshape(BTH, D, D)
            dG2_3d = dG2.to(dtype=gemm_dtype).reshape(BTH, D, D)
            dG2_sym = dG2_3d + dG2_3d.transpose(-1, -2)

            buf2_3d = torch.bmm(k_w2_3d, dU2_3d)
            dspi2 = torch.empty((B, T, N, H), device=dev, dtype=torch.float32)
            _gdn2_v_prep_bwd_accum_inplace_vw_kernel[grid_qkv](
                vc, spi2c, buf2_3d, dv_all, dspi2,
                vc.stride(0), vc.stride(1), dv_all.stride(0), R, T, N,
                H=H, HALF_D=HALF_D,
                BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
                num_warps=4,
            )
            dk_w2_3d = torch.bmm(k_w2_3d, dG2_sym)
            del k_w2, k_w2_3d, dG2_sym
            dk_w2_3d.baddbmm_(buf2_3d, dU2_3d.transpose(-1, -2))
            del buf2_3d, dU2_3d
            _gdn2_k_prep_bwd_accum_spi_kernel[grid_qkv](
                kc, spi2c, rstd_k, cosc, sinc, dk_w2_3d, dk_all, dspi2,
                kc.stride(0), kc.stride(1), dk_all.stride(0), R, T, N,
                H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
                BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
                ACCUM_DK=True, num_warps=4,
            )
            del dk_w2_3d
        else:
            dspi2 = torch.empty((1,), device=dev, dtype=torch.float32)

        if R > 0 and ds_pre.numel() > 1:
            ds_pre_c = ds_pre.float().contiguous()
            if R <= 32 and D >= 32:
                R_PAD = 16 if R <= 16 else 32
                zero_dv_pre = torch.zeros((B, R, H, D), device=dev, dtype=torch.float32)
                _gdn2_prefix_s_pre_bwd_kernel[(B * H,)](
                    kc, vc, ds_pre_c, zero_dv_pre, dk_all, dv_all,
                    kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), dk_all.stride(0), dv_all.stride(0), R,
                    H=H, HALF_D=HALF_D, R_PAD=R_PAD, GEMM_DT=g_dt, num_warps=4,
                )
            else:
                kp_raw = kc[:, :R].float()
                kp_norm = F.normalize(F.silu(kp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                kp_f = kp_norm.permute(0, 2, 1, 3).float()
                vp_f = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3).float()
                d_s_pre = ds_pre_c * (1.0 / float(R))
                dkp_perm = torch.matmul(vp_f, d_s_pre.transpose(-1, -2))
                dvp_init = torch.matmul(kp_f, d_s_pre).permute(0, 2, 1, 3)
                dk_pre = _silu_l2norm_bwd_fp32(kp_raw, dkp_perm.permute(0, 2, 1, 3))
                dk_all[:, :R].copy_(dk_pre.to(dtype=k_all.dtype))
                dv_all[:, :R].copy_(dvp_init.to(dtype=v_all.dtype))

        return dk_all, dv_all, dspi1, dspi2

    class _GDN2M3SummaryFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            k_all: torch.Tensor, v_all: torch.Tensor, spi1: torch.Tensor, spi2: torch.Tensor,
            cos: torch.Tensor, sin: torch.Tensor, has_mimo2: bool, R: int, T: int, N: int, use_rope: bool,
        ):
            G1, U1, G2, U2, s_pre, rstd_k = _gdn2_m3_summary_fwd_impl(
                k_all, v_all, spi1, spi2, cos, sin, has_mimo2, R, T, N, use_rope
            )
            ctx.save_for_backward(k_all, v_all, spi1, spi2, cos, sin, rstd_k)
            ctx.meta = (has_mimo2, R, T, N, use_rope, G1.dtype)
            return G1, U1, G2, U2, s_pre

        @staticmethod
        def backward(ctx: Any, dG1, dU1, dG2, dU2, ds_pre):
            k_all, v_all, spi1, spi2, cos, sin, rstd_k = ctx.saved_tensors
            has_mimo2, R, T, N, use_rope, g_dt = ctx.meta
            B, _L, H, D = k_all.shape
            dev = k_all.device
            z_dd = lambda t: t if t is not None else torch.zeros((B, T, H, D, D), device=dev, dtype=g_dt)
            dG1_a = z_dd(dG1)
            dU1_a = z_dd(dU1)
            dG2_a = z_dd(dG2) if has_mimo2 else torch.empty((1,), device=dev, dtype=g_dt)
            dU2_a = z_dd(dU2) if has_mimo2 else torch.empty((1,), device=dev, dtype=g_dt)
            dsp_a = ds_pre if (R > 0 and ds_pre is not None) else torch.empty((1,), device=dev, dtype=torch.float32)
            dk, dv, dspi1, dspi2 = _gdn2_m3_summary_bwd_impl(
                dG1_a, dU1_a, dG2_a, dU2_a, dsp_a,
                k_all, v_all, spi1, spi2, cos, sin, rstd_k,
                has_mimo2, R, T, N, use_rope,
            )
            return dk, dv, dspi1, (dspi2 if has_mimo2 else None), None, None, None, None, None, None, None

    @torch.library.custom_op("second_opt::gdn2_m3_summary_fwd", mutates_args=())
    def _gdn2_m3_summary_fwd_op(
        k_all: torch.Tensor, v_all: torch.Tensor, spi1: torch.Tensor, spi2: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, has_mimo2: bool, R: int, T: int, N: int, use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _gdn2_m3_summary_fwd_impl(k_all, v_all, spi1, spi2, cos, sin, has_mimo2, R, T, N, use_rope)

    @_gdn2_m3_summary_fwd_op.register_fake
    def _(k_all, v_all, spi1, spi2, cos, sin, has_mimo2, R, T, N, use_rope):
        B, _L, H, D = k_all.shape
        dev, dt = k_all.device, k_all.dtype
        g2 = torch.empty((B, T, H, D, D), device=dev, dtype=dt) if has_mimo2 else torch.empty((1,), device=dev, dtype=dt)
        u2 = torch.empty((B, T, H, D, D), device=dev, dtype=dt) if has_mimo2 else torch.empty((1,), device=dev, dtype=dt)
        sp = torch.empty((B, H, D, D), device=dev, dtype=torch.float32) if R > 0 else torch.empty((1,), device=dev, dtype=torch.float32)
        return (
            torch.empty((B, T, H, D, D), device=dev, dtype=dt),
            torch.empty((B, T, H, D, D), device=dev, dtype=dt),
            g2,
            u2,
            sp,
            torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::gdn2_m3_summary_bwd", mutates_args=())
    def _gdn2_m3_summary_bwd_op(
        dG1: torch.Tensor, dU1: torch.Tensor, dG2: torch.Tensor, dU2: torch.Tensor, ds_pre: torch.Tensor,
        k_all: torch.Tensor, v_all: torch.Tensor, spi1: torch.Tensor, spi2: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, rstd_k: torch.Tensor,
        has_mimo2: bool, R: int, T: int, N: int, use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _gdn2_m3_summary_bwd_impl(
            dG1, dU1, dG2, dU2, ds_pre, k_all, v_all, spi1, spi2, cos, sin, rstd_k, has_mimo2, R, T, N, use_rope
        )

    @_gdn2_m3_summary_bwd_op.register_fake
    def _(dG1, dU1, dG2, dU2, ds_pre, k_all, v_all, spi1, spi2, cos, sin, rstd_k, has_mimo2, R, T, N, use_rope):
        B, _L, H, _D = k_all.shape
        dev = k_all.device
        return (
            torch.empty_like(k_all),
            torch.empty_like(v_all),
            torch.empty((B, T, N, H), device=dev, dtype=torch.float32),
            torch.empty((B, T, N, H), device=dev, dtype=torch.float32) if has_mimo2 else torch.empty((1,), device=dev, dtype=torch.float32),
        )

    def _m3_summary_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        k_all, v_all, spi1, spi2, cos, sin, has_mimo2, R, T, N, use_rope = inputs
        G1, _U1, _G2, _U2, _sp, rstd_k = output
        ctx.save_for_backward(k_all, v_all, spi1, spi2, cos, sin, rstd_k)
        ctx.meta = (has_mimo2, R, T, N, use_rope, G1.dtype)

    def _m3_summary_bwd(ctx: Any, dG1, dU1, dG2, dU2, ds_pre, _drk):
        k_all, v_all, spi1, spi2, cos, sin, rstd_k = ctx.saved_tensors
        has_mimo2, R, T, N, use_rope, g_dt = ctx.meta
        B, _L, H, D = k_all.shape
        dev = k_all.device
        z_dd = lambda t: t if t is not None else torch.zeros((B, T, H, D, D), device=dev, dtype=g_dt)
        dG1_a = z_dd(dG1)
        dU1_a = z_dd(dU1)
        dG2_a = z_dd(dG2) if has_mimo2 else torch.empty((1,), device=dev, dtype=g_dt)
        dU2_a = z_dd(dU2) if has_mimo2 else torch.empty((1,), device=dev, dtype=g_dt)
        dsp_a = ds_pre if (R > 0 and ds_pre is not None) else torch.empty((1,), device=dev, dtype=torch.float32)
        dk, dv, dspi1, dspi2 = _gdn2_m3_summary_bwd_op(
            dG1_a, dU1_a, dG2_a, dU2_a, dsp_a,
            k_all, v_all, spi1, spi2, cos, sin, rstd_k,
            has_mimo2, R, T, N, use_rope,
        )
        return dk, dv, dspi1, (dspi2 if has_mimo2 else None), None, None, None, None, None, None, None

    _gdn2_m3_summary_fwd_op.register_autograd(_m3_summary_bwd, setup_context=_m3_summary_setup_ctx)

    def _gdn2_m3_summary_fwd_autocast(k_all, v_all, spi1, spi2, cos, sin, has_mimo2, R, T, N, use_rope):
        dt = torch.get_autocast_dtype("cuda")
        k_c = k_all.to(dtype=dt) if (k_all.is_cuda and k_all.dtype == torch.float32) else k_all
        v_c = v_all.to(dtype=dt) if (v_all.is_cuda and v_all.dtype == torch.float32) else v_all
        with torch.amp.autocast("cuda", enabled=False):
            return _gdn2_m3_summary_fwd_op(k_c, v_c, spi1, spi2, cos, sin, has_mimo2, R, T, N, use_rope)

    _SECOND_OPT_GDN2_AUTOCAST_LIB.impl("gdn2_m3_summary_fwd", _gdn2_m3_summary_fwd_autocast, "AutocastCUDA")

    def _gdn2_m3_readout_fwd_impl(
        q_all: torch.Tensor,
        v_all: torch.Tensor,
        S_read: torch.Tensor,
        S_final: torch.Tensor,
        o_norm_w: torch.Tensor,
        d_skip: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        R: int,
        T: int,
        N: int,
        use_rope: bool,
        rms_norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, H, D = q_all.shape
        HALF_D = D // 2
        dev = q_all.device
        gemm_dtype = (
            torch.get_autocast_dtype("cuda")
            if (q_all.is_cuda and torch.is_autocast_enabled("cuda"))
            else q_all.dtype
        )
        prec = _dot_prec(gemm_dtype)
        g_dt = _triton_dtype(gemm_dtype)

        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
        qc = q_all if inner_ok(q_all) else q_all.contiguous()
        vc = v_all if inner_ok(v_all) else v_all.contiguous()
        sr_g = S_read.to(dtype=gemm_dtype).contiguous()
        sf_f = S_final.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()
        onw_f = o_norm_w.float().contiguous()
        ds_f = d_skip.float().contiguous()

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)

        q_f = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
        rstd_q = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        _gdn2_q_prep_only_fwd_kernel[grid_qkv](
            qc, cosc, sinc, q_f, rstd_q,
            qc.stride(0), qc.stride(1), R, T, N,
            H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        o_mem = torch.matmul(q_f, sr_g)
        del q_f

        out_4d = torch.empty((B, L, H, D), device=dev, dtype=gemm_dtype)
        if R > 0:
            if R <= 32 and D >= 32:
                R_PAD = 16 if R <= 16 else 32
                _gdn2_prefix_readout_fwd_kernel[(B * H,)](
                    qc, vc, sf_f, onw_f, ds_f, out_4d,
                    qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), out_4d.stride(0), R,
                    H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps,
                    PREC=prec, GEMM_DT=g_dt, num_warps=4,
                )
            else:
                with torch.no_grad():
                    qp_raw = qc[:, :R].float()
                    qp_norm = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                    qp = qp_norm.permute(0, 2, 1, 3)
                    vp = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                    o_pre_mem = torch.matmul(qp, sf_f.to(dtype=gemm_dtype))
                    z_pre = o_pre_mem.float() + ds_f.view(1, H, 1, 1) * vp.float()
                    rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                    o_pre_4d = (z_pre * rstd_pre * onw_f).to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                    out_4d[:, :R].copy_(o_pre_4d)

        rstd_o = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        _gdn2_out_norm_skip_full_fwd_kernel[grid_qkv](
            o_mem, vc, onw_f, ds_f, out_4d, rstd_o,
            vc.stride(0), vc.stride(1), out_4d.stride(0), R, T, N,
            H=H, D=D, eps=rms_norm_eps,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        del o_mem
        return out_4d, rstd_q, rstd_o

    def _gdn2_m3_readout_bwd_impl(
        dy_4d: torch.Tensor,
        q_all: torch.Tensor,
        v_all: torch.Tensor,
        S_read: torch.Tensor,
        S_final: torch.Tensor,
        o_norm_w: torch.Tensor,
        d_skip: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rstd_q: torch.Tensor,
        rstd_o: torch.Tensor,
        R: int,
        T: int,
        N: int,
        use_rope: bool,
        rms_norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, H, D = q_all.shape
        HALF_D = D // 2
        BT = B * T
        dev = q_all.device
        gemm_dtype = dy_4d.dtype
        prec = _dot_prec(gemm_dtype)
        g_dt = _triton_dtype(gemm_dtype)

        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
        qc = q_all if inner_ok(q_all) else q_all.contiguous()
        vc = v_all if inner_ok(v_all) else v_all.contiguous()
        dyc = dy_4d if inner_ok(dy_4d) else dy_4d.contiguous()
        sr_g = S_read.to(dtype=gemm_dtype).contiguous()
        sf_f = S_final.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()
        onw_f = o_norm_w.float().contiguous()
        ds_f = d_skip.float().contiguous()

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), BT)

        q_f = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
        _gdn2_q_recompute_fwd_kernel[grid_qkv](
            qc, rstd_q, cosc, sinc, q_f,
            qc.stride(0), qc.stride(1), R, T, N,
            H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        o_mem = torch.matmul(q_f, sr_g)

        dom = torch.empty_like(o_mem)
        dv_all = torch.empty((B, L, H, D), device=dev, dtype=v_all.dtype)
        n_tiles = triton.cdiv(N, BLOCK_N_TOK)
        n_h_tiles = triton.cdiv(H, BLOCK_H)
        n_splits_n = min(n_tiles, max(1, 592 // max(1, BT * n_h_tiles)))
        dw_part = torch.empty((n_splits_n * BT * n_h_tiles, D), device=dev, dtype=torch.float32)
        dds_part = torch.empty((n_splits_n * BT, H), device=dev, dtype=torch.float32)

        _gdn2_out_norm_skip_full_bwd_kernel[(n_splits_n, n_h_tiles, BT)](
            o_mem, vc, onw_f, ds_f, dyc, rstd_o,
            dom, dv_all, dw_part, dds_part,
            vc.stride(0), vc.stride(1), dyc.stride(0), dyc.stride(1), dv_all.stride(0),
            R, T, N, n_tiles, n_splits_n, n_h_tiles, BT,
            H=H, D=D, BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        del o_mem
        d_o_norm_w = dw_part.sum(dim=0)
        d_d_skip = dds_part.sum(dim=0)
        del dw_part, dds_part

        dS_read = torch.matmul(q_f.transpose(-1, -2), dom).to(dtype=S_read.dtype)
        del q_f
        dq_f = torch.matmul(dom, sr_g.transpose(-1, -2))
        del dom

        dq_all = torch.empty((B, L, H, D), device=dev, dtype=q_all.dtype)
        _gdn2_q_prep_bwd_kernel[grid_qkv](
            qc, rstd_q, cosc, sinc, dq_f, dq_all,
            qc.stride(0), qc.stride(1), dq_all.stride(0), R, T, N,
            H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        del dq_f

        if R > 0:
            if R <= 32 and D >= 32:
                R_PAD = 16 if R <= 16 else 32
                dv_pre_skip = torch.empty((B, R, H, D), device=dev, dtype=torch.float32)
                dS_fin_pre = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
                dw_pre_part = torch.empty((B * H, D), device=dev, dtype=torch.float32)
                dds_pre_part = torch.empty((B, H), device=dev, dtype=torch.float32)
                _gdn2_prefix_readout_bwd_kernel[(B * H,)](
                    qc, vc, sf_f, onw_f, ds_f, dyc, dS_fin_pre,
                    dq_all, dv_pre_skip, dS_fin_pre, dw_pre_part, dds_pre_part,
                    qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), dyc.stride(0), dyc.stride(1), dq_all.stride(0), R,
                    H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps,
                    HAS_DSF_EXT=False, PREC=prec, GEMM_DT=g_dt, num_warps=4,
                )
                dv_all[:, :R].copy_(dv_pre_skip.to(dtype=dv_all.dtype))
                d_o_norm_w = d_o_norm_w + dw_pre_part.sum(dim=0)
                d_d_skip = d_d_skip + dds_pre_part.sum(dim=0)
                del dw_pre_part, dds_pre_part
            else:
                qp_raw = qc[:, :R].float()
                vp_raw = vc[:, :R].to(dtype=gemm_dtype)
                qp_norm = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                qp = qp_norm.permute(0, 2, 1, 3)
                vp = vp_raw.permute(0, 2, 1, 3)
                sf_g = sf_f.to(dtype=gemm_dtype)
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
                dv_all[:, :R].copy_(dv_pre_skip.to(dtype=dv_all.dtype))
                d_o_norm_w = d_o_norm_w + dw_pre
                d_d_skip = d_d_skip + dds_pre
        else:
            dS_fin_pre = torch.zeros_like(sf_f)

        return (
            dq_all,
            dv_all,
            dS_read,
            dS_fin_pre.to(dtype=S_final.dtype),
            d_o_norm_w.to(dtype=o_norm_w.dtype),
            d_d_skip.to(dtype=d_skip.dtype),
        )

    class _GDN2M3ReadoutFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q_all: torch.Tensor, v_all: torch.Tensor, S_read: torch.Tensor, S_final: torch.Tensor,
            o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
            R: int, T: int, N: int, use_rope: bool, rms_norm_eps: float,
        ) -> torch.Tensor:
            out_4d, rstd_q, rstd_o = _gdn2_m3_readout_fwd_impl(
                q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, R, T, N, use_rope, rms_norm_eps
            )
            ctx.save_for_backward(q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, rstd_q, rstd_o)
            ctx.meta = (R, T, N, use_rope, rms_norm_eps)
            return out_4d

        @staticmethod
        def backward(ctx: Any, dy_4d: torch.Tensor):
            q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, rstd_q, rstd_o = ctx.saved_tensors
            R, T, N, use_rope, rms_norm_eps = ctx.meta
            dq, dv, dsr, dsf, donw, dds = _gdn2_m3_readout_bwd_impl(
                dy_4d, q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, rstd_q, rstd_o,
                R, T, N, use_rope, rms_norm_eps,
            )
            return dq, dv, dsr, (dsf if R > 0 else None), donw, dds, None, None, None, None, None, None, None

    @torch.library.custom_op("second_opt::gdn2_m3_readout_fwd", mutates_args=())
    def _gdn2_m3_readout_fwd_op(
        q_all: torch.Tensor, v_all: torch.Tensor, S_read: torch.Tensor, S_final: torch.Tensor,
        o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        R: int, T: int, N: int, use_rope: bool, rms_norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _gdn2_m3_readout_fwd_impl(
            q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, R, T, N, use_rope, rms_norm_eps
        )

    @_gdn2_m3_readout_fwd_op.register_fake
    def _(q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, R, T, N, use_rope, rms_norm_eps):
        B, L, H, D = q_all.shape
        dev = q_all.device
        return (
            torch.empty((B, L, H, D), device=dev, dtype=q_all.dtype),
            torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
            torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::gdn2_m3_readout_bwd", mutates_args=())
    def _gdn2_m3_readout_bwd_op(
        dy_4d: torch.Tensor,
        q_all: torch.Tensor, v_all: torch.Tensor, S_read: torch.Tensor, S_final: torch.Tensor,
        o_norm_w: torch.Tensor, d_skip: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        rstd_q: torch.Tensor, rstd_o: torch.Tensor,
        R: int, T: int, N: int, use_rope: bool, rms_norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _gdn2_m3_readout_bwd_impl(
            dy_4d, q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, rstd_q, rstd_o,
            R, T, N, use_rope, rms_norm_eps,
        )

    @_gdn2_m3_readout_bwd_op.register_fake
    def _(dy_4d, q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, rstd_q, rstd_o, R, T, N, use_rope, rms_norm_eps):
        return (
            torch.empty_like(q_all),
            torch.empty_like(v_all),
            torch.empty_like(S_read),
            torch.empty_like(S_final),
            torch.empty_like(o_norm_w),
            torch.empty_like(d_skip),
        )

    def _m3_readout_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, R, T, N, use_rope, rms_norm_eps = inputs
        _out, rstd_q, rstd_o = output
        ctx.save_for_backward(q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, rstd_q, rstd_o)
        ctx.meta = (R, T, N, use_rope, rms_norm_eps)

    def _m3_readout_bwd(ctx: Any, dy_4d: torch.Tensor, _drq: Any, _dro: Any):
        q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, rstd_q, rstd_o = ctx.saved_tensors
        R, T, N, use_rope, rms_norm_eps = ctx.meta
        dq, dv, dsr, dsf, donw, dds = _gdn2_m3_readout_bwd_op(
            dy_4d, q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, rstd_q, rstd_o,
            R, T, N, use_rope, rms_norm_eps,
        )
        return dq, dv, dsr, (dsf if R > 0 else None), donw, dds, None, None, None, None, None, None, None

    _gdn2_m3_readout_fwd_op.register_autograd(_m3_readout_bwd, setup_context=_m3_readout_setup_ctx)

    def _gdn2_m3_readout_fwd_autocast(
        q_all, v_all, S_read, S_final, o_norm_w, d_skip, cos, sin, R, T, N, use_rope, rms_norm_eps
    ):
        dt = torch.get_autocast_dtype("cuda")
        q_c = q_all.to(dtype=dt) if (q_all.is_cuda and q_all.dtype == torch.float32) else q_all
        v_c = v_all.to(dtype=dt) if (v_all.is_cuda and v_all.dtype == torch.float32) else v_all
        sr_c = S_read.to(dtype=dt) if (S_read.is_cuda and S_read.dtype == torch.float32) else S_read
        with torch.amp.autocast("cuda", enabled=False):
            return _gdn2_m3_readout_fwd_op(
                q_c, v_c, sr_c, S_final, o_norm_w, d_skip, cos, sin, R, T, N, use_rope, rms_norm_eps
            )

    _SECOND_OPT_GDN2_AUTOCAST_LIB.impl("gdn2_m3_readout_fwd", _gdn2_m3_readout_fwd_autocast, "AutocastCUDA")


def _rot_dd_left(X: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Apply exact frame-level temporal complex RoPE R(theta) on the row axis of [B, T, H, D, D]."""
    hd = X.shape[-2] // 2
    x1, x2 = X[..., :hd, :], X[..., hd:, :]
    cu, su = c.unsqueeze(-1), s.unsqueeze(-1)
    return torch.cat((x1 * cu - x2 * su, x1 * su + x2 * cu), dim=-2)


def _rot_dd_left_t(X: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Apply exact inverse temporal complex RoPE R(theta)^T on the row axis of [B, T, H, D, D]."""
    hd = X.shape[-2] // 2
    x1, x2 = X[..., :hd, :], X[..., hd:, :]
    cu, su = c.unsqueeze(-1), s.unsqueeze(-1)
    return torch.cat((x1 * cu + x2 * su, -x1 * su + x2 * cu), dim=-2)


def _rot_dd_bilin(G: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Exact bilinear temporal complex RoPE (k R)^T (k R) on [B, T, H, D, D] Gram matrix."""
    A = _rot_dd_left(G, c, s)
    hd = A.shape[-1] // 2
    a1, a2 = A[..., :, :hd], A[..., :, hd:]
    cu, su = c.unsqueeze(-2), s.unsqueeze(-2)
    return torch.cat((a1 * cu - a2 * su, a1 * su + a2 * cu), dim=-1)


# =============================================================================
# 2. Bidirectional Occlusion-Freezing FrameChunkGatedDeltaNet2 Mixer Module
# =============================================================================


_GDN2_GLUON_SM103_MOD: Any = False


def _get_gdn2_gluon_sm103() -> Any:
    global _GDN2_GLUON_SM103_MOD
    if _GDN2_GLUON_SM103_MOD is False:
        try:
            from second_opt.vos import gdn2_gluon_sm103 as _ggm

            _GDN2_GLUON_SM103_MOD = _ggm if _ggm.is_gdn2_gluon_sm103_available() else None
        except Exception:
            _GDN2_GLUON_SM103_MOD = None
    return _GDN2_GLUON_SM103_MOD


class FrameChunkGatedDeltaNet2(nn.Module, _RoPECacheMixin):
    """Bidirectional Frame-Chunk Gated DeltaNet-2 (`arXiv:2605.22791`) 3D Video Mixer.

    Drop-in peer to `FlashAttention3D` & `HyenaND3D` inside `VOSHybridBlock`:
      - Exact `4 x d_model^2` bias-free `nn.Linear` projections (`wq, wk, wv, wo`) -> `100%`
        `FP8Linear`/`MXFP8` and single-block `NorOKLS(2048)` compatible!
      - Accepts 5D `[B, T, H, W, C_in]` OR 3D `[B, n_prefix + T*H*W, C_in]` with `grid_thw=(T,H,W)`
        and `n_prefix_tokens=R` (unrotated prefix prompt-anchors/registers seed & read memory!).
      - Bidirectional (`n_fwd = n_heads // 2` forward + `n_bwd` backward) or causal streaming
        (`bidirectional=False`, supporting `init_state` & `return_state=True` for `O(1)` rollout!).
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_in: int | None = None,
        use_out_proj: bool = True,
        n_heads: int | None = None,
        head_dim: int | None = 128,
        bidirectional: bool = True,
        gate_rank: int = 8,
        use_2d_rope: bool = True,
        rope_theta: float = 10000.0,
        default_grid_thw: tuple[int, int, int] | None = (8, 32, 32),
        fov_norm_rope: bool = False,
        rope_ref_hw: tuple[int, int] | None = None,
        pin_t0_vis: bool = True,
        rms_norm_eps: float = 1e-6,
        backend: str = "auto",
        use_m3: bool = False,
        m3_theta_rank: int = 8,
        m3_mimo_rank: int = 2,
        cache_fwd_intermediates: bool = True,
        use_occ_freeze: bool = False,
        use_gluon_gdn2: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_in = self.d_model if d_in is None else int(d_in)
        self.use_out_proj = bool(use_out_proj)
        if n_heads is None:
            if head_dim is None:
                head_dim = 128 if d_model % 128 == 0 else 64
            if d_model % head_dim != 0:
                raise ValueError(f"d_model={d_model} not divisible by head_dim={head_dim}")
            n_heads = d_model // head_dim
        else:
            if head_dim is None:
                if d_model % n_heads != 0:
                    raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
                head_dim = d_model // n_heads

        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.d_attn = self.n_heads * self.head_dim
        self.bidirectional = bool(bidirectional)
        if self.bidirectional and self.n_heads < 2:
            raise ValueError(f"bidirectional=True requires n_heads >= 2, got {self.n_heads}")
        self.n_fwd_heads = self.n_heads // 2 if self.bidirectional else self.n_heads
        self.n_bwd_heads = self.n_heads - self.n_fwd_heads
        self.gate_rank = max(4, min(int(gate_rank), self.d_in))
        self.use_2d_rope = bool(use_2d_rope)
        self.pin_t0_vis = bool(pin_t0_vis)
        self.rms_norm_eps = float(rms_norm_eps)
        self.backend = backend
        self.use_m3 = bool(use_m3)
        self.m3_theta_rank = max(4, min(int(m3_theta_rank), self.d_in))
        self.m3_mimo_rank = max(1, int(m3_mimo_rank))
        self.cache_fwd_intermediates = bool(cache_fwd_intermediates)
        self.use_occ_freeze = bool(use_occ_freeze)
        self.use_gluon_gdn2 = bool(use_gluon_gdn2)
        # Signal to regional_compile that S4 fused Triton prologue is natively built in
        self._gdn2_fast_patched = True

        # 1. Exact 4 x d_model^2 Tier-1 Linear projections (MXFP8 & NorOKLS(2048) parity!)
        self.wq = nn.Linear(self.d_in, self.d_attn, bias=False)
        self.wk = nn.Linear(self.d_in, self.d_attn, bias=False)
        self.wv = nn.Linear(self.d_in, self.d_attn, bias=False)
        self.wo: nn.Linear | None
        if self.use_out_proj:
            self.wo = nn.Linear(self.d_attn, self.d_model, bias=False)
        else:
            self.register_module("wo", None)

        # 2. Compact decoupled channel-wise retention (a), erase (b), write (w) gates (~0.11M @ d=2048!)
        self.gate_down = nn.Linear(self.d_in, self.gate_rank, bias=False)
        self.gate_up = nn.Linear(self.gate_rank, 3 * self.d_attn, bias=True)
        nn.init.normal_(self.gate_down.weight, std=0.02)
        nn.init.zeros_(self.gate_up.weight)
        with torch.no_grad():
            b_view = self.gate_up.bias.view(self.n_heads, 3, self.head_dim)
            b_view[:, 0, :].fill_(2.2)    # retention a_t ~ sigmoid(2.2) = 0.90
            b_view[:, 1, :].fill_(-0.85)  # erase b_t ~ 2*sigmoid(-0.85) = 0.60 (range (0, 2))
            b_view[:, 2, :].fill_(0.0)    # write w_t ~ sigmoid(0.0) = 0.50
        # Zero-init dynamic gate projections MUST NOT receive weight decay (#620 / recipes.py:168)
        self.gate_down.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.gate_up.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.gate_up.bias._no_weight_decay = True  # type: ignore[attr-defined]

        # 3. Tiny-object-aware per-token write salience (softmax -> exact tr(G_t) = 1.0!)
        self.salience_proj = nn.Linear(self.d_in, self.n_heads, bias=False)
        nn.init.zeros_(self.salience_proj.weight)
        self.salience_proj.weight._no_weight_decay = True  # type: ignore[attr-defined]

        # 4. Self-predicted occlusion-freezing frame visibility v_t (t=0 pinned to 1.0)
        self.vis_proj = nn.Linear(self.d_in, 1, bias=True)
        nn.init.zeros_(self.vis_proj.weight)
        nn.init.constant_(self.vis_proj.bias, 2.2)
        self.vis_proj.bias._no_weight_decay = True  # type: ignore[attr-defined]

        # 4b. Opt-in external occlusion-gated fast-weight freeze (§B3.2, zero params when False)
        self.occ_freeze_scale: nn.Parameter | None
        self.occ_freeze_bias: nn.Parameter | None
        if self.use_occ_freeze:
            self.occ_freeze_scale = nn.Parameter(torch.tensor(1.0))
            self.occ_freeze_scale._no_weight_decay = True  # type: ignore[attr-defined]
            self.occ_freeze_bias = nn.Parameter(torch.tensor(2.0))
            self.occ_freeze_bias._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("occ_freeze_scale", None)
            self.register_parameter("occ_freeze_bias", None)

        # 5. Per-head output RMSNorm & direct intra-token value skip (Mamba-2 / GDN2 style)
        self.o_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.o_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
        self.d_skip = nn.Parameter(torch.full((self.n_heads,), 0.5))
        self.d_skip._no_weight_decay = True  # type: ignore[attr-defined]

        # 5b. Optional GDN2-M3 upgrades (Exponential-Trapezoidal + Data-Dependent Temporal Complex RoPE + Rank-2 MIMO)
        self.tau_proj: nn.Linear | None
        self.theta_proj: nn.Sequential | None
        self.mimo_proj: nn.Linear | None
        self.mimo_mix_proj: nn.Linear | None
        self.mimo_v_scale: nn.Parameter | None
        if self.use_m3:
            if self.head_dim % 2 != 0:
                raise ValueError(f"GDN2-M3 requires even head_dim for complex RoPE, got {self.head_dim}")
            # (a) Exponential-Trapezoidal discretization gate lambda_t = 0.1 + 0.8 * sigmoid(tau_proj(x_pool))
            self.tau_proj = nn.Linear(self.d_in, self.n_heads, bias=True)
            nn.init.zeros_(self.tau_proj.weight)
            nn.init.constant_(self.tau_proj.bias, 1.5)  # starts near Euler (lambda ~ 0.75)
            for p in self.tau_proj.parameters():
                p._no_weight_decay = True  # type: ignore[attr-defined]
                p._lr_scale = 0.5  # type: ignore[attr-defined]

            # (b) Data-dependent temporal complex RoPE (low-rank r=8, zero-init output -> exact identity at step 0!)
            th_down = nn.Linear(self.d_in, self.m3_theta_rank, bias=False)
            th_up = nn.Linear(self.m3_theta_rank, self.n_heads * (self.head_dim // 2), bias=False)
            nn.init.normal_(th_down.weight, std=0.02)
            nn.init.zeros_(th_up.weight)
            self.theta_proj = nn.Sequential(th_down, nn.SiLU(), th_up)
            for p in self.theta_proj.parameters():
                p._no_weight_decay = True  # type: ignore[attr-defined]
                p._lr_scale = 0.5  # type: ignore[attr-defined]

            # (c) Rank-2 MIMO complementary foreground/context state write (exact tr(G_t) = 1.0!)
            if self.m3_mimo_rank >= 2:
                self.mimo_proj = nn.Linear(self.d_in, self.n_heads, bias=False)
                nn.init.zeros_(self.mimo_proj.weight)
                self.mimo_proj.weight._no_weight_decay = True  # type: ignore[attr-defined]
                self.mimo_mix_proj = nn.Linear(self.d_in, self.n_heads, bias=True)
                nn.init.zeros_(self.mimo_mix_proj.weight)
                nn.init.constant_(self.mimo_mix_proj.bias, -2.0)  # mix ~ 0.06 at step 0
                for p in self.mimo_mix_proj.parameters():
                    p._no_weight_decay = True  # type: ignore[attr-defined]
                self.mimo_v_scale = nn.Parameter(torch.zeros(self.n_heads, self.head_dim))
                self.mimo_v_scale._no_weight_decay = True  # type: ignore[attr-defined]
            else:
                self.register_module("mimo_proj", None)
                self.register_module("mimo_mix_proj", None)
                self.register_parameter("mimo_v_scale", None)
        else:
            self.register_module("tau_proj", None)
            self.register_module("theta_proj", None)
            self.register_module("mimo_proj", None)
            self.register_module("mimo_mix_proj", None)
            self.register_parameter("mimo_v_scale", None)

        # 6. Optional shift-invariant 2D-Spatial-RoPE (orthogonal -> preserves exact ||k||_2 = 1!)
        if self.use_2d_rope:
            self._init_rope_cache(
                self.head_dim,
                None,
                rope_theta,
                None,
                default_grid_thw,
                temporal_rope=False,
                rope_mode="2d_spatial",
                fov_norm_rope=fov_norm_rope,
                rope_ref_hw=rope_ref_hw,
            )
        else:
            self.rope_dims = (0, 0, 0)
            self._rope_tables = {}
            self._default_grid_thw = None
            self._fov_norm_rope = bool(fov_norm_rope)
            self._rope_ref_hw = (
                (int(rope_ref_hw[0]), int(rope_ref_hw[1]))
                if rope_ref_hw is not None
                else ((int(default_grid_thw[1]), int(default_grid_thw[2])) if default_grid_thw is not None else None)
            )

    def _apply_occ_freeze(
        self,
        a_t: torch.Tensor,
        sb_t: torch.Tensor,
        w_t: torch.Tensor,
        occ_logit: torch.Tensor | None,
        B: int,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply opt-in §B3.2 occlusion-gated fast-weight freeze (`g_vis(0) === 1`, `DDP(static_graph)` safe)."""
        if not self.use_occ_freeze:
            return a_t, sb_t, w_t, None
        assert self.occ_freeze_scale is not None and self.occ_freeze_bias is not None
        if occ_logit is None:
            if torch.is_grad_enabled():
                z0 = 0.0 * (self.occ_freeze_scale.float() + self.occ_freeze_bias.float())
                a_t = a_t + z0
            return a_t, sb_t, w_t, None
        ol = occ_logit.float().reshape(B, T)
        g_raw = torch.sigmoid(self.occ_freeze_scale.float() * ol + self.occ_freeze_bias.float())
        if T > 1:
            g_vis = torch.cat(
                [torch.ones((B, 1), device=a_t.device, dtype=torch.float32), g_raw[:, 1:]],
                dim=1,
            )
        else:
            g_vis = torch.ones((B, 1), device=a_t.device, dtype=torch.float32)
            if torch.is_grad_enabled():
                g_vis = g_vis + 0.0 * g_raw
        g4 = g_vis.view(B, T, 1, 1)
        a_eff = 1.0 - g4 * (1.0 - a_t)
        sb_eff = torch.sqrt(g4.clamp_min(1e-12)) * sb_t
        w_eff = g4 * w_t
        return a_eff, sb_eff, w_eff, g_vis

    def _head_rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        return (xf * rstd * self.o_norm_w.float()).to(dtype=x.dtype)

    def _run_m3_temporal_scan(
        self,
        G1: torch.Tensor,
        U1: torch.Tensor,
        G2: torch.Tensor | None,
        U2: torch.Tensor | None,
        x_pool: torch.Tensor,
        vis_f: torch.Tensor,
        a_t: torch.Tensor,
        sb_t: torch.Tensor,
        w_t: torch.Tensor,
        *,
        eff_init: torch.Tensor | None = None,
        use_triton: bool = True,
        return_prefix: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared GDN2-M3 temporal scan (Rank-2 MIMO + Complex-RoPE + Exponential-Trapezoidal + WY scan).

        Used identically by dense S4-fused `FrameChunkGatedDeltaNet2._forward_from_qkv` AND sparse
        `SPRINT-VOS` (`sprint_vos.py`), guaranteeing exact mathematical & gradient parity.
        Returns `(S_read, S_final)` where `S_read = R(theta_t)^T @ S_all` ready for `Q_spatial @ S_read`.
        """
        assert self.tau_proj is not None and self.theta_proj is not None
        B, T, H, D, _ = G1.shape
        gemm_dt = G1.dtype
        use_mimo2 = (
            (self.m3_mimo_rank >= 2)
            and (G2 is not None)
            and (U2 is not None)
            and (self.mimo_mix_proj is not None)
            and (self.mimo_v_scale is not None)
        )
        if use_mimo2:
            assert G2 is not None and U2 is not None and self.mimo_mix_proj is not None and self.mimo_v_scale is not None
            U2_sc = U2.float() * (1.0 + self.mimo_v_scale.float().view(1, 1, H, 1, D))
            mix = (0.5 * torch.sigmoid(self.mimo_mix_proj(x_pool).float())).view(B, T, H, 1, 1)
            G_raw = (1.0 - mix) * G1.float() + mix * G2.float()
            U_raw = (1.0 - mix) * U1.float() + mix * U2_sc
        else:
            G_raw = G1.float()
            U_raw = U1.float()

        # Exact frame-level temporal complex RoPE directly on tiny [B, T, H, D, D] summaries!
        dtheta = math.pi * torch.tanh(self.theta_proj(x_pool).float().view(B, T, H, D // 2))
        dtheta = dtheta * vis_f.view(B, T, 1, 1)
        if T > 1:
            theta = torch.cat(
                [torch.zeros((B, 1, H, D // 2), device=G1.device, dtype=torch.float32), dtheta[:, 1:].cumsum(dim=1)],
                dim=1,
            )
        else:
            theta = torch.zeros((B, 1, H, D // 2), device=G1.device, dtype=torch.float32)
        c_th = torch.cos(theta)
        s_th = torch.sin(theta)
        G_rot = _rot_dd_bilin(G_raw, c_th, s_th).to(dtype=gemm_dt)
        U_rot = _rot_dd_left(U_raw, c_th, s_th)

        # Exact exponential-trapezoidal discretization on [B, T, H, D, D]
        nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H
        lam = (0.1 + 0.8 * torch.sigmoid(self.tau_proj(x_pool).float())).view(B, T, H, 1, 1)
        WU = U_rot * w_t.unsqueeze(-2)
        if T > 1:
            vis_5d = vis_f.view(B, T, 1, 1, 1)
            u_fwd_0 = WU[:, :1, :nf]
            u_fwd_rest = (
                lam[:, 1:, :nf] * WU[:, 1:, :nf]
                + (1.0 - lam[:, 1:, :nf]) * vis_5d[:, 1:] * a_t[:, 1:, :nf, :, None] * WU[:, :-1, :nf]
            )
            u_fwd = torch.cat((u_fwd_0, u_fwd_rest), dim=1)
            if nf < H:
                u_bwd_rest = (
                    lam[:, :-1, nf:] * WU[:, :-1, nf:]
                    + (1.0 - lam[:, :-1, nf:]) * vis_5d[:, :-1] * a_t[:, :-1, nf:, :, None] * WU[:, 1:, nf:]
                )
                u_bwd_last = WU[:, -1:, nf:]
                u_bwd = torch.cat((u_bwd_rest, u_bwd_last), dim=1)
                U_scan = torch.cat((u_fwd, u_bwd), dim=2).to(dtype=gemm_dt)
            else:
                U_scan = u_fwd.to(dtype=gemm_dt)
        else:
            U_scan = WU.to(dtype=gemm_dt)
        w_scan = torch.ones_like(w_t)

        if use_triton and _HAS_TRITON and G_rot.is_cuda:
            S_all, S_final = triton_gdn2_state_scan(
                G_rot, U_scan, a_t, sb_t, w_scan, init_state=eff_init, n_fwd_heads=nf
            )
        else:
            if nf < H:
                G_in = torch.cat([G_rot[:, :, :nf], G_rot[:, :, nf:].flip(1)], dim=2)
                U_in = torch.cat([U_scan[:, :, :nf], U_scan[:, :, nf:].flip(1)], dim=2)
                a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
                sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
                w_in = torch.cat([w_scan[:, :, :nf], w_scan[:, :, nf:].flip(1)], dim=2)
                S_scan, S_final = gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=eff_init)
                S_all = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
            else:
                S_all, S_final = gdn2_state_scan_pytorch(G_rot, U_scan, a_t, sb_t, w_scan, init_state=eff_init)

        S_read = _rot_dd_left_t(S_all.float(), c_th, s_th).to(dtype=gemm_dt)
        if return_prefix:
            # The prompt reads the unrotated state, just like the dense reference.
            return S_read, S_final, _prefix_state(S_all, S_final, nf)
        return S_read, S_final

    def _forward_from_qkv(
        self,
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
        wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Execute post-QKV GDN2 / GDN2-M3 pipeline from pre-projected `[B, L, d_attn]` Q, K, V tensors.

        Shared directly by `forward()`, fused `(RMSNorm + 1x MXFP8 QKV)` dispatch, and `S5b` flat registers.
        Natively executes the `S4` zero-copy prefix Triton fast path (`-1.8 GiB` on `4xG`, zero `slice_backward`)
        when `use_m3=False`, and the fused `GDN2-M3` (Trapezoidal + Complex Temporal RoPE + Rank-2 MIMO) path
        when `use_m3=True`.
        """
        T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
        N = H_sp * W_sp
        R = int(n_prefix_tokens)
        H = self.n_heads
        D = self.head_dim
        C_in = x_flat.shape[-1]
        eff_occ_logit = occ_logit if occ_logit is not None else occ_logit_mid

        can_triton_base = (
            (self.backend != "pytorch")
            and _HAS_TRITON
            and q_flat.is_cuda
            and q_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (D % 2 == 0)
        )
        can_s4_fast = can_triton_base and (D in (16, 32, 64, 128))
        compiling = torch.compiler.is_compiling()

        # ---- Fast Native S4 Zero-Copy Prefix Path (use_m3=False) ----
        if (not self.use_m3) and can_s4_fast:
            if R > 0:
                x_pool = _gdn2_x_pool_fwd_op(x_flat, R, T, N) if compiling else _GDN2XPoolFn.apply(x_flat, R, T, N)
            else:
                x_pool = x_flat.view(B, T, N, C_in).mean(dim=2)

            raw_g = self.gate_up(F.silu(self.gate_down(x_pool)))  # [B, T, 3*H*D]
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
                a_t, sb_t, w_t = _gdn2_gate_vis_fwd_op(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
            else:
                a_t, sb_t, w_t = _GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
            a_t, sb_t, w_t, _ = self._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)

            sal_all = self.salience_proj(x_flat)  # [B, R + T*N, H]
            sqrt_pi = _gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N) if compiling else _GDN2SalSqrtPiFn.apply(sal_all, R, T, N)

            q_all = q_flat.view(B, L, H, D)
            k_all = k_flat.view(B, L, H, D)
            v_all = v_flat.view(B, L, H, D)
            if self.use_2d_rope:
                cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
            else:
                cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

            nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H
            has_init = init_state is not None
            init_arg = init_state.float() if has_init else torch.empty((1,), device=x_flat.device, dtype=torch.float32)

            use_w6_d128 = (D == 128) and q_all.is_cuda and _HAS_TRITON
            if use_w6_d128:
                if compiling:
                    out_4d, S_final = _gdn2_core_w6_fwd_op(
                        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                        cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
                    )[:2]
                else:
                    _gluon_mod = _get_gdn2_gluon_sm103() if bool(getattr(self, "use_gluon_gdn2", True)) else None
                    if (
                        _gluon_mod is not None
                        and bool(self.cache_fwd_intermediates)
                        and _gluon_mod._can_use_gluon_gdn2_core(q_all, N, D)
                    ):
                        out_4d, S_final = _gluon_mod.gdn2_gluon_core(
                            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                            cos, sin, init_state,
                            R=R, T=T, N=N, n_fwd_heads=nf,
                            use_rope=bool(self.use_2d_rope), rms_norm_eps=float(self.rms_norm_eps),
                            cache_fwd_intermediates=True,
                        )
                    else:
                        out_4d, S_final = _GDN2CoreWave6Fn.apply(
                            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                            cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
                            bool(self.cache_fwd_intermediates),
                        )
            else:
                if compiling:
                    out_4d, S_final = _gdn2_core_fwd_op(
                        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                        cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
                    )[:2]
                else:
                    out_4d, S_final = _GDN2CoreFn.apply(
                        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                        cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
                        bool(self.cache_fwd_intermediates),
                    )

            o_flat = out_4d.reshape(B, L, self.d_attn)
            out = (wo_fn(o_flat) if wo_fn is not None else self.wo(o_flat)) if self.wo is not None else o_flat
            if is_5d:
                out_dim = self.d_model if self.wo is not None else self.d_attn
                out = out.view(B, T, H_sp, W_sp, out_dim)
            if return_state:
                return out, S_final
            return out

        # ---- Fast Native S4-Fused GDN2-M3 Path (Zero Saved [B,T,H,N,D], [B,T,H,D,D] Exact Temp-RoPE!) ----
        if self.use_m3 and can_s4_fast:
            assert self.tau_proj is not None and self.theta_proj is not None
            use_mimo2 = (
                (self.m3_mimo_rank >= 2)
                and (self.mimo_proj is not None)
                and (self.mimo_mix_proj is not None)
                and (self.mimo_v_scale is not None)
            )
            if R > 0:
                x_pool = _gdn2_x_pool_fwd_op(x_flat, R, T, N) if compiling else _GDN2XPoolFn.apply(x_flat, R, T, N)
            else:
                x_pool = x_flat.view(B, T, N, C_in).mean(dim=2)

            raw_g = self.gate_up(F.silu(self.gate_down(x_pool)))  # [B, T, 3*H*D]
            pin_t0 = bool(self.pin_t0_vis and T > 0)
            if frame_vis is not None:
                vis_raw = frame_vis.float().reshape(B, T).clamp(0.0, 1.0)
                vis_in = frame_vis.reshape(B, T)
                vis_is_logit = False
            else:
                vis_logit = self.vis_proj(x_pool).reshape(B, T)
                vis_raw = torch.sigmoid(vis_logit.float())
                vis_in = vis_logit
                vis_is_logit = True

            if pin_t0 and T > 0:
                if T > 1:
                    vis_f = torch.cat(
                        [torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32), vis_raw[:, 1:]], dim=1
                    )
                else:
                    vis_f = torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32)
            else:
                vis_f = vis_raw

            if pin_t0 and T == 1:
                vis_in_arg = torch.ones((B, 1), device=x_flat.device, dtype=torch.float32)
                vis_logit_flag = False
            else:
                vis_in_arg = vis_in
                vis_logit_flag = vis_is_logit
            if compiling:
                a_t, sb_t, w_t = _gdn2_gate_vis_fwd_op(raw_g, vis_in_arg, H, D, pin_t0, vis_logit_flag)
            else:
                a_t, sb_t, w_t = _GDN2GateVisFn.apply(raw_g, vis_in_arg, H, D, pin_t0, vis_logit_flag)
            a_t, sb_t, w_t, g_occ = self._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)
            if g_occ is not None:
                vis_f = vis_f * g_occ

            sal_all = self.salience_proj(x_flat)
            sqrt_pi = _gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N) if compiling else _GDN2SalSqrtPiFn.apply(sal_all, R, T, N)
            if use_mimo2:
                assert self.mimo_proj is not None
                sal2_all = self.mimo_proj(x_flat)
                sqrt_pi2 = (
                    _gdn2_sal_sqrt_pi_fwd_op(sal2_all, R, T, N)
                    if compiling
                    else _GDN2SalSqrtPiFn.apply(sal2_all, R, T, N)
                )
            else:
                sqrt_pi2 = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

            q_all = q_flat.view(B, L, H, D)
            k_all = k_flat.view(B, L, H, D)
            v_all = v_flat.view(B, L, H, D)
            if self.use_2d_rope:
                cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
            else:
                cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

            if compiling:
                G1, U1, G2, U2, s_pre, _ = _gdn2_m3_summary_fwd_op(
                    k_all, v_all, sqrt_pi, sqrt_pi2, cos, sin, use_mimo2, R, T, N, bool(self.use_2d_rope)
                )
            else:
                G1, U1, G2, U2, s_pre = _GDN2M3SummaryFn.apply(
                    k_all, v_all, sqrt_pi, sqrt_pi2, cos, sin, use_mimo2, R, T, N, bool(self.use_2d_rope)
                )

            eff_init = init_state.float() if init_state is not None else None
            if R > 0:
                eff_init = s_pre if eff_init is None else (eff_init + s_pre)

            S_read, S_final, S_prefix = self._run_m3_temporal_scan(
                G1,
                U1,
                G2 if use_mimo2 else None,
                U2 if use_mimo2 else None,
                x_pool,
                vis_f,
                a_t,
                sb_t,
                w_t,
                eff_init=eff_init,
                use_triton=True,
                return_prefix=True,
            )

            if compiling:
                out_4d = _gdn2_m3_readout_fwd_op(
                    q_all, v_all, S_read, S_prefix, self.o_norm_w, self.d_skip, cos, sin,
                    R, T, N, bool(self.use_2d_rope), float(self.rms_norm_eps),
                )[0]
            else:
                out_4d = _GDN2M3ReadoutFn.apply(
                    q_all, v_all, S_read, S_prefix, self.o_norm_w, self.d_skip, cos, sin,
                    R, T, N, bool(self.use_2d_rope), float(self.rms_norm_eps),
                )

            o_flat = out_4d.reshape(B, L, self.d_attn)
            out = (wo_fn(o_flat) if wo_fn is not None else self.wo(o_flat)) if self.wo is not None else o_flat
            if is_5d:
                out_dim = self.d_model if self.wo is not None else self.d_attn
                out = out.view(B, T, H_sp, W_sp, out_dim)
            if return_state:
                return out, S_final
            return out

        # ---- Reference / Fallback Path ----
        q_all = q_flat.view(B, L, H, D)
        k_all = k_flat.view(B, L, H, D)
        v_all = v_flat.view(B, L, H, D)

        if R > 0:
            q_pre_raw = q_all[:, :R]
            k_pre_raw = k_all[:, :R]
            v_pre = v_all[:, :R]
            q_sp_raw = q_all[:, R:]
            k_sp_raw = k_all[:, R:]
            v_sp = v_all[:, R:]
        else:
            q_pre_raw = k_pre_raw = v_pre = None
            q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all

        if can_triton_base and R > 0:
            x_pool = _gdn2_x_pool_fwd_op(x_flat, R, T, N) if compiling else _GDN2XPoolFn.apply(x_flat, R, T, N)
        elif R > 0:
            x_pool = x_flat[:, R:].view(B, T, N, C_in).mean(dim=2)
        else:
            x_pool = x_flat.view(B, T, N, C_in).mean(dim=2)

        raw_g = self.gate_up(F.silu(self.gate_down(x_pool)))  # [B, T, 3*H*D]
        pin_t0 = bool(self.pin_t0_vis and T > 0)
        if frame_vis is not None:
            vis_raw = frame_vis.float().reshape(B, T).clamp(0.0, 1.0)
            vis_in = frame_vis.reshape(B, T)
            vis_is_logit = False
        else:
            vis_logit = self.vis_proj(x_pool).reshape(B, T)
            vis_raw = torch.sigmoid(vis_logit.float())
            vis_in = vis_logit
            vis_is_logit = True

        if pin_t0 and T > 0:
            if T > 1:
                vis_f = torch.cat(
                    [torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32), vis_raw[:, 1:]], dim=1
                )
            else:
                vis_f = torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32)
        else:
            vis_f = vis_raw

        if can_triton_base:
            if pin_t0 and T == 1:
                vis_in_arg = torch.ones((B, 1), device=x_flat.device, dtype=torch.float32)
                vis_logit_flag = False
            else:
                vis_in_arg = vis_in
                vis_logit_flag = vis_is_logit
            if compiling:
                a_t, sb_t, w_t = _gdn2_gate_vis_fwd_op(raw_g, vis_in_arg, H, D, pin_t0, vis_logit_flag)
            else:
                a_t, sb_t, w_t = _GDN2GateVisFn.apply(raw_g, vis_in_arg, H, D, pin_t0, vis_logit_flag)
        else:
            rg_f = raw_g.view(B, T, H, 3, D).float()
            a_t = torch.sigmoid(rg_f[:, :, :, 0, :])
            sb_base = torch.sqrt(2.0 * torch.sigmoid(rg_f[:, :, :, 1, :]))
            w_base = torch.sigmoid(rg_f[:, :, :, 2, :])
            vis_4d = vis_f.view(B, T, 1, 1)
            sb_t = vis_4d * sb_base
            w_t = vis_4d * w_base
        a_t, sb_t, w_t, g_occ = self._apply_occ_freeze(a_t, sb_t, w_t, eff_occ_logit, B, T)
        if g_occ is not None:
            vis_f = vis_f * g_occ

        sal_all = self.salience_proj(x_flat)  # [B, R + T*N, H]
        if can_triton_base:
            sqrt_pi = _gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N) if compiling else _GDN2SalSqrtPiFn.apply(sal_all, R, T, N)
        else:
            sal_logits = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, H).float()
            sqrt_pi = torch.sqrt(torch.softmax(sal_logits, dim=2).clamp_min(1e-12))

        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        # ---- M3 Path: Data-Dependent Temporal Complex RoPE + Rank-2 MIMO + Exponential-Trapezoidal ----
        if self.use_m3:
            assert self.tau_proj is not None and self.theta_proj is not None
            use_mimo2 = (self.m3_mimo_rank >= 2) and (self.mimo_proj is not None) and (self.mimo_mix_proj is not None) and (self.mimo_v_scale is not None)

            if can_triton_base:
                ones_spi = torch.ones((B, T, N, H), device=x_flat.device, dtype=torch.float32)
                q_f, k_f, v_f, _rq, _rk = _gdn2_qkv_prep_v1_fwd_op(
                    q_sp_raw, k_sp_raw, v_sp, ones_spi, cos, sin, T, N, self.use_2d_rope
                )
            else:
                q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
                k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
                if self.use_2d_rope:
                    q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
                    k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)
                q_f = q_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
                k_f = k_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
                v_f = v_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()

            # (a) Data-Dependent Temporal Complex RoPE (cumulative phase, frozen on occluded frames, t=0 pinned to 0)
            dtheta = math.pi * torch.tanh(self.theta_proj(x_pool).float().view(B, T, H, D // 2))
            dtheta = dtheta * vis_f.view(B, T, 1, 1)
            if T > 1:
                theta = torch.cat(
                    [torch.zeros((B, 1, H, D // 2), device=x_flat.device, dtype=torch.float32), dtheta[:, 1:].cumsum(dim=1)],
                    dim=1,
                )
            else:
                theta = torch.zeros((B, 1, H, D // 2), device=x_flat.device, dtype=torch.float32)

            if can_triton_base:
                rope_fn = _gdn2_temp_rope_fwd_op if compiling else _GDN2TempRoPEFn.apply
                q_f = rope_fn(q_f, theta)
                k_f = rope_fn(k_f, theta)
            else:
                q_f = _apply_temp_rope_pytorch(q_f, theta)
                k_f = _apply_temp_rope_pytorch(k_f, theta)

            # (b) Rank-2 MIMO frame summary (exact tr(G_t) = 1.0, strictly contractive!)
            spi1_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
            k_w1 = k_f * spi1_bth
            v_w1 = v_f * spi1_bth
            k_w1_t = k_w1.transpose(-1, -2)
            G1 = torch.matmul(k_w1_t, k_w1)
            U1 = torch.matmul(k_w1_t, v_w1)

            if use_mimo2:
                assert self.mimo_proj is not None and self.mimo_mix_proj is not None and self.mimo_v_scale is not None
                sal2_all = self.mimo_proj(x_flat)
                if can_triton_base:
                    sqrt_pi2 = (
                        _gdn2_sal_sqrt_pi_fwd_op(sal2_all, R, T, N)
                        if compiling
                        else _GDN2SalSqrtPiFn.apply(sal2_all, R, T, N)
                    )
                else:
                    sal2_logits = (sal2_all[:, R:] if R > 0 else sal2_all).view(B, T, N, H).float()
                    sqrt_pi2 = torch.sqrt(torch.softmax(sal2_logits, dim=2).clamp_min(1e-12))
                spi2_bth = sqrt_pi2.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
                k_w2 = k_f * spi2_bth
                v_w2 = (v_f * (1.0 + self.mimo_v_scale.view(1, 1, H, 1, D).to(dtype=v_f.dtype))) * spi2_bth
                k_w2_t = k_w2.transpose(-1, -2)
                G2 = torch.matmul(k_w2_t, k_w2)
                U2 = torch.matmul(k_w2_t, v_w2)
                mix = (0.5 * torch.sigmoid(self.mimo_mix_proj(x_pool).float())).view(B, T, H, 1, 1).to(dtype=G1.dtype)
                G = (1.0 - mix) * G1 + mix * G2
                U = (1.0 - mix) * U1 + mix * U2
            else:
                G = G1
                U = U1

            # (c) Exponential-Trapezoidal Discretization (exact occlusion-freeze & bidirectional symmetry!)
            nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H
            lam = (0.1 + 0.8 * torch.sigmoid(self.tau_proj(x_pool).float())).view(B, T, H, 1, 1)
            WU = U.float() * w_t.unsqueeze(-2)  # [B, T, H, D, D] = U_t @ diag(w_t)
            if T > 1:
                vis_5d = vis_f.view(B, T, 1, 1, 1)
                u_fwd_0 = WU[:, :1, :nf]
                u_fwd_rest = (
                    lam[:, 1:, :nf] * WU[:, 1:, :nf]
                    + (1.0 - lam[:, 1:, :nf]) * vis_5d[:, 1:] * a_t[:, 1:, :nf, :, None] * WU[:, :-1, :nf]
                )
                u_fwd = torch.cat((u_fwd_0, u_fwd_rest), dim=1)
                if nf < H:
                    u_bwd_rest = (
                        lam[:, :-1, nf:] * WU[:, :-1, nf:]
                        + (1.0 - lam[:, :-1, nf:]) * vis_5d[:, :-1] * a_t[:, :-1, nf:, :, None] * WU[:, 1:, nf:]
                    )
                    u_bwd_last = WU[:, -1:, nf:]
                    u_bwd = torch.cat((u_bwd_rest, u_bwd_last), dim=1)
                    U_scan = torch.cat((u_fwd, u_bwd), dim=2).to(dtype=U.dtype)
                else:
                    U_scan = u_fwd.to(dtype=U.dtype)
            else:
                U_scan = WU.to(dtype=U.dtype)
            w_scan = torch.ones_like(w_t)
        else:
            if can_triton_base:
                q_f, k_w, v_w, _rq, _rk = _gdn2_qkv_prep_v1_fwd_op(
                    q_sp_raw, k_sp_raw, v_sp, sqrt_pi, cos, sin, T, N, self.use_2d_rope
                )
            else:
                q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
                k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
                if self.use_2d_rope:
                    q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
                    k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)
                q_f = q_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
                k_f = k_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
                v_f = v_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
                spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
                k_w = k_f * spi_bth
                v_w = v_f * spi_bth

            k_w_t = k_w.transpose(-1, -2)
            G = torch.matmul(k_w_t, k_w)
            U_scan = torch.matmul(k_w_t, v_w)
            w_scan = w_t
            nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H

        eff_init = init_state.float() if init_state is not None else None
        if R > 0:
            assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
            q_pre = F.normalize(F.silu(q_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
            k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
            kp = k_pre.permute(0, 2, 1, 3)  # [B, H, R, D]
            vp = v_pre.permute(0, 2, 1, 3)
            s_pre = torch.matmul(kp.float().transpose(-1, -2), vp.float()) / float(R)
            eff_init = s_pre if eff_init is None else (eff_init + s_pre)
        else:
            q_pre = None

        if can_s4_fast:
            S_all, S_final = triton_gdn2_state_scan(G, U_scan, a_t, sb_t, w_scan, init_state=eff_init, n_fwd_heads=nf)
        else:
            if nf < H:
                G_in = torch.cat([G[:, :, :nf], G[:, :, nf:].flip(1)], dim=2)
                U_in = torch.cat([U_scan[:, :, :nf], U_scan[:, :, nf:].flip(1)], dim=2)
                a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
                sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
                w_in = torch.cat([w_scan[:, :, :nf], w_scan[:, :, nf:].flip(1)], dim=2)
                S_scan, S_final = gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=eff_init)
                S_all = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
            else:
                S_all, S_final = gdn2_state_scan_pytorch(G, U_scan, a_t, sb_t, w_scan, init_state=eff_init)

        o_mem = torch.matmul(q_f, S_all)  # [B, T, H, N, D]
        if R > 0:
            assert q_pre is not None and v_pre is not None
            qp = q_pre.permute(0, 2, 1, 3)  # [B, H, R, D]
            vp = v_pre.permute(0, 2, 1, 3)
            # [P0 fix #1271/#1272] Under causal_temporal (bidirectional=False), prefix tokens must
            # NEVER read S_final (t=T-1) or future frames leak into earlier frames at the next layer!
            s_pre = S_final if self.bidirectional else S_all[:, 0]
            o_pre_mem = torch.matmul(qp, s_pre.to(dtype=qp.dtype))
            o_pre_4d = self._head_rms_norm(
                o_pre_mem.float() + self.d_skip.float().view(1, H, 1, 1) * vp.float()
            ).to(dtype=qp.dtype).permute(0, 2, 1, 3).contiguous()  # [B, R, H, D]
        else:
            o_pre_4d = o_mem.new_empty(0)

        if can_triton_base:
            o_flat_4d, _ = _gdn2_out_norm_skip_v1_fwd_op(
                o_mem, v_sp, o_pre_4d, self.o_norm_w, self.d_skip, self.rms_norm_eps, R
            )
            o_flat = o_flat_4d.reshape(B, R + T * N, self.d_attn)
        else:
            v_f_sp = v_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4)
            skip_s = self.d_skip.float().view(1, 1, H, 1, 1)
            o_sp = self._head_rms_norm(o_mem.float() + skip_s * v_f_sp.float()).to(dtype=o_mem.dtype)
            o_sp = o_sp.permute(0, 1, 3, 2, 4).reshape(B, T * N, self.d_attn)
            o_flat = torch.cat([o_pre_4d.reshape(B, R, self.d_attn), o_sp], dim=1) if R > 0 else o_sp

        out = (wo_fn(o_flat) if wo_fn is not None else self.wo(o_flat)) if self.wo is not None else o_flat
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, T, H_sp, W_sp, out_dim)
        if return_state:
            return out, S_final
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        n_prefix_tokens: int = 0,
        frame_vis: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        occ_logit_mid: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
        # Unused compatibility kwargs accepted cleanly from VOSHybridBlock
        prompt_mask: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del prompt_mask, conditioning, v0_resid, v_resid_lambda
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

        # 1. Exact 4x2048^2 MXFP8-compatible projections on full sequence [B, R + T*N, C_in]
        q_flat = self.wq(x_flat)
        k_flat = self.wk(x_flat)
        v_flat = self.wv(x_flat)
        return self._forward_from_qkv(
            x_flat,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            n_prefix_tokens=R,
            frame_vis=frame_vis,
            occ_logit=occ_logit,
            occ_logit_mid=occ_logit_mid,
            init_state=init_state,
            return_state=return_state,
        )

    def gdn2_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        """Partition 100% of parameters for `partition_vos_model()` & single-block `NorOKLS(2048)`.

        - `matrix_params`: exact `4 x d_model^2` Tier-1 projections (`wq, wk, wv, wo`).
        - `aux_no_wd`: `o_norm_w`, `d_skip`, `vis_proj.bias`, plus ALL zero-init dynamic gate/M3/occ-freeze
          projections (`gate_down`, `gate_up`, `salience_proj`, `occ_freeze_{scale,bias}`, and when `use_m3=True`:
          `tau_proj`, `theta_proj`, `mimo_proj`, `mimo_mix_proj`, `mimo_v_scale`).
        - `aux_decay`: `vis_proj.weight`.
        """
        p = f"{prefix}." if prefix else ""
        matrix_params: list[tuple[str, nn.Parameter, nn.Linear]] = []
        for role in ("wq", "wk", "wv", "wo"):
            lin = getattr(self, role)
            if lin is not None:
                matrix_params.append((f"{p}{role}.weight", lin.weight, lin))
        aux_no_wd: list[tuple[str, nn.Parameter]] = [
            (f"{p}o_norm_w", self.o_norm_w),
            (f"{p}d_skip", self.d_skip),
            (f"{p}gate_down.weight", self.gate_down.weight),
            (f"{p}gate_up.weight", self.gate_up.weight),
            (f"{p}gate_up.bias", self.gate_up.bias),
            (f"{p}salience_proj.weight", self.salience_proj.weight),
            (f"{p}vis_proj.bias", self.vis_proj.bias),
        ]
        if self.use_occ_freeze:
            if self.occ_freeze_scale is not None:
                aux_no_wd.append((f"{p}occ_freeze_scale", self.occ_freeze_scale))
            if self.occ_freeze_bias is not None:
                aux_no_wd.append((f"{p}occ_freeze_bias", self.occ_freeze_bias))
        if self.use_m3:
            if self.tau_proj is not None:
                aux_no_wd.append((f"{p}tau_proj.weight", self.tau_proj.weight))
                if self.tau_proj.bias is not None:
                    aux_no_wd.append((f"{p}tau_proj.bias", self.tau_proj.bias))
            if self.theta_proj is not None:
                for sub_name, param in self.theta_proj.named_parameters():
                    aux_no_wd.append((f"{p}theta_proj.{sub_name}", param))
            if self.mimo_proj is not None:
                aux_no_wd.append((f"{p}mimo_proj.weight", self.mimo_proj.weight))
            if self.mimo_mix_proj is not None:
                aux_no_wd.append((f"{p}mimo_mix_proj.weight", self.mimo_mix_proj.weight))
                if self.mimo_mix_proj.bias is not None:
                    aux_no_wd.append((f"{p}mimo_mix_proj.bias", self.mimo_mix_proj.bias))
            if self.mimo_v_scale is not None:
                aux_no_wd.append((f"{p}mimo_v_scale", self.mimo_v_scale))
        aux_decay: list[tuple[str, nn.Parameter]] = [
            (f"{p}vis_proj.weight", self.vis_proj.weight),
        ]
        return {
            "matrix_params": matrix_params,
            "aux_no_wd": aux_no_wd,
            "aux_decay": aux_decay,
        }

    attention_param_group_tags = gdn2_param_group_tags

    def extra_repr(self) -> str:
        m3_s = f", use_m3=True(theta_r={self.m3_theta_rank}, mimo_r={self.m3_mimo_rank})" if self.use_m3 else ""
        occ_s = ", use_occ_freeze=True" if self.use_occ_freeze else ""
        return (
            f"d_model={self.d_model}, n_heads={self.n_heads} "
            f"(fwd={self.n_fwd_heads}, bwd={self.n_bwd_heads}), "
            f"head_dim={self.head_dim}, gate_rank={self.gate_rank}, "
            f"bidirectional={self.bidirectional}, use_2d_rope={self.use_2d_rope}{m3_s}{occ_s}"
        )


def gdn2_param_group_tags(module: FrameChunkGatedDeltaNet2, prefix: str = "") -> dict[str, Any]:
    """Module-level helper calling `module.gdn2_param_group_tags(prefix=prefix)`."""
    return module.gdn2_param_group_tags(prefix=prefix)


__all__ = [
    "FrameChunkGatedDeltaNet2",
    "gdn2_param_group_tags",
    "gdn2_state_scan_pytorch",
    "triton_gdn2_state_scan",
]
