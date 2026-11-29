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

from typing import Any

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
# 2. Bidirectional Occlusion-Freezing FrameChunkGatedDeltaNet2 Mixer Module
# =============================================================================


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
        self.gate_up.bias._no_weight_decay = True  # type: ignore[attr-defined]

        # 3. Tiny-object-aware per-token write salience (softmax -> exact tr(G_t) = 1.0!)
        self.salience_proj = nn.Linear(self.d_in, self.n_heads, bias=False)
        nn.init.zeros_(self.salience_proj.weight)

        # 4. Self-predicted occlusion-freezing frame visibility v_t (t=0 pinned to 1.0)
        self.vis_proj = nn.Linear(self.d_in, 1, bias=True)
        nn.init.zeros_(self.vis_proj.weight)
        nn.init.constant_(self.vis_proj.bias, 2.2)
        self.vis_proj.bias._no_weight_decay = True  # type: ignore[attr-defined]

        # 5. Per-head output RMSNorm & direct intra-token value skip (Mamba-2 / GDN2 style)
        self.o_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.o_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
        self.d_skip = nn.Parameter(torch.full((self.n_heads,), 0.5))
        self.d_skip._no_weight_decay = True  # type: ignore[attr-defined]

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

    def _head_rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        return (xf * rstd * self.o_norm_w.float()).to(dtype=x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        n_prefix_tokens: int = 0,
        frame_vis: torch.Tensor | None = None,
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
        q_all = self.wq(x_flat).view(B, L, self.n_heads, self.head_dim)
        k_all = self.wk(x_flat).view(B, L, self.n_heads, self.head_dim)
        v_all = self.wv(x_flat).view(B, L, self.n_heads, self.head_dim)

        if R > 0:
            q_pre_raw = q_all[:, :R]
            k_pre_raw = k_all[:, :R]
            v_pre = v_all[:, :R]
            q_sp_raw = q_all[:, R:]
            k_sp_raw = k_all[:, R:]
            v_sp = v_all[:, R:]
            x_sp = x_flat[:, R:].view(B, T, N, C_in)
        else:
            q_pre_raw = k_pre_raw = v_pre = None
            q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all
            x_sp = x_flat.view(B, T, N, C_in)

        # 2. Frame-level decoupled channel gates (a, b, w) & occlusion-freezing visibility v_t
        x_pool = x_sp.mean(dim=2)  # [B, T, C_in]
        raw_g = self.gate_up(F.silu(self.gate_down(x_pool))).view(B, T, self.n_heads, 3, self.head_dim).float()
        a_t = torch.sigmoid(raw_g[:, :, :, 0, :])
        sb_base = torch.sqrt(2.0 * torch.sigmoid(raw_g[:, :, :, 1, :]))
        w_base = torch.sigmoid(raw_g[:, :, :, 2, :])

        if frame_vis is not None:
            vis = frame_vis.float().reshape(B, T, 1, 1).clamp(0.0, 1.0)
        else:
            vis = torch.sigmoid(self.vis_proj(x_pool).float()).view(B, T, 1, 1)
        if self.pin_t0_vis and T > 0:
            if T > 1:
                vis = torch.cat([torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32), vis[:, 1:]], dim=1)
            else:
                vis = torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32)

        sb_t = vis * sb_base
        w_t = vis * w_base

        # 3. Tiny-object-aware normalized token write salience (run on contiguous x_flat -> ZERO 134MB copy!)
        sal_all = self.salience_proj(x_flat)                # [B, R + T*N, H]
        sal_logits = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, self.n_heads).float()
        pi = torch.softmax(sal_logits, dim=2)               # [B, T, N, H]
        sqrt_pi = torch.sqrt(pi.clamp_min(1e-12))           # [B, T, N, H] FP32

        # 4. Fused QKV Prep (SiLU + L2-norm + 2D-Spatial-RoPE + sqrt_pi + transpose -> [B, T, H, N, D])
        use_triton = (
            (self.backend != "pytorch")
            and _HAS_TRITON
            and q_sp_raw.is_cuda
            and q_sp_raw.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (self.head_dim % 2 == 0)
        )
        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        if use_triton:
            q_f, k_w, v_w, _rq, _rk = _gdn2_qkv_prep_v1_fwd_op(
                q_sp_raw, k_sp_raw, v_sp, sqrt_pi, cos, sin, T, N, self.use_2d_rope
            )
        else:
            q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
            k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
            if self.use_2d_rope:
                q_sp = apply_3d_rope_pytorch(q_sp, cos, sin)
                k_sp = apply_3d_rope_pytorch(k_sp, cos, sin)
            q_f = q_sp.view(B, T, N, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()
            k_f = k_sp.view(B, T, N, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()
            v_f = v_sp.view(B, T, N, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()
            spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
            k_w = k_f * spi_bth
            v_w = v_f * spi_bth

        # 5. Batched BF16 Tensor-Core frame summaries: G_t = K_w^T K_w, U_t = K_w^T V_w
        k_w_t = k_w.transpose(-1, -2)  # [B, T, H, D, N]
        G = torch.matmul(k_w_t, k_w)   # [B, T, H, D, D]
        U = torch.matmul(k_w_t, v_w)   # [B, T, H, D, D]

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

        # 6. Native Bidirectional / Causal Frame-Chunk WY Recurrence (ZERO cat/flip copies!)
        nf = self.n_fwd_heads if (self.bidirectional and T > 1) else self.n_heads
        if use_triton:
            S_all, S_final = triton_gdn2_state_scan(G, U, a_t, sb_t, w_t, init_state=eff_init, n_fwd_heads=nf)
        else:
            if nf < self.n_heads:
                G_in = torch.cat([G[:, :, :nf], G[:, :, nf:].flip(1)], dim=2)
                U_in = torch.cat([U[:, :, :nf], U[:, :, nf:].flip(1)], dim=2)
                a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
                sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
                w_in = torch.cat([w_t[:, :, :nf], w_t[:, :, nf:].flip(1)], dim=2)
                S_scan, S_final = gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=eff_init)
                S_all = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
            else:
                S_all, S_final = gdn2_state_scan_pytorch(G, U, a_t, sb_t, w_t, init_state=eff_init)

        # 7. Batched Tensor-Core readout O_t = Q_t @ S_t + Fused Skip + Head RMSNorm + Zero-Copy Prefix Merge
        o_mem = torch.matmul(q_f, S_all)  # [B, T, H, N, D]
        if R > 0:
            assert q_pre is not None and v_pre is not None
            qp = q_pre.permute(0, 2, 1, 3)  # [B, H, R, D]
            vp = v_pre.permute(0, 2, 1, 3)
            o_pre_mem = torch.matmul(qp, S_final.to(dtype=qp.dtype))
            o_pre_4d = self._head_rms_norm(
                o_pre_mem.float() + self.d_skip.float().view(1, self.n_heads, 1, 1) * vp.float()
            ).to(dtype=qp.dtype).permute(0, 2, 1, 3).contiguous()  # [B, R, H, D]
        else:
            o_pre_4d = o_mem.new_empty(0)

        if use_triton:
            o_flat_4d, _ = _gdn2_out_norm_skip_v1_fwd_op(
                o_mem, v_sp, o_pre_4d, self.o_norm_w, self.d_skip, self.rms_norm_eps, R
            )
            o_flat = o_flat_4d.reshape(B, R + T * N, self.d_attn)
        else:
            v_f = v_sp.view(B, T, N, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
            skip_s = self.d_skip.float().view(1, 1, self.n_heads, 1, 1)
            o_sp = self._head_rms_norm(o_mem.float() + skip_s * v_f.float()).to(dtype=o_mem.dtype)
            o_sp = o_sp.permute(0, 1, 3, 2, 4).reshape(B, T * N, self.d_attn)
            o_flat = torch.cat([o_pre_4d.reshape(B, R, self.d_attn), o_sp], dim=1) if R > 0 else o_sp

        out = self.wo(o_flat) if self.wo is not None else o_flat
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, T, H_sp, W_sp, out_dim)
        if return_state:
            return out, S_final
        return out

    def gdn2_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        """Partition 100% of parameters for `partition_vos_model()` & single-block `NorOKLS(2048)`.

        - `matrix_params`: exact `4 x d_model^2` Tier-1 projections (`wq, wk, wv, wo`).
        - `aux_no_wd`: `o_norm_w`, `d_skip`, `gate_up.bias`, `vis_proj.bias`.
        - `aux_decay`: compact low-rank gate/salience/visibility weights (`~0.10M` @ `d=2048`).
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
            (f"{p}gate_up.bias", self.gate_up.bias),
            (f"{p}vis_proj.bias", self.vis_proj.bias),
        ]
        aux_decay: list[tuple[str, nn.Parameter]] = [
            (f"{p}gate_down.weight", self.gate_down.weight),
            (f"{p}gate_up.weight", self.gate_up.weight),
            (f"{p}salience_proj.weight", self.salience_proj.weight),
            (f"{p}vis_proj.weight", self.vis_proj.weight),
        ]
        return {
            "matrix_params": matrix_params,
            "aux_no_wd": aux_no_wd,
            "aux_decay": aux_decay,
        }

    attention_param_group_tags = gdn2_param_group_tags

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, n_heads={self.n_heads} "
            f"(fwd={self.n_fwd_heads}, bwd={self.n_bwd_heads}), "
            f"head_dim={self.head_dim}, gate_rank={self.gate_rank}, "
            f"bidirectional={self.bidirectional}, use_2d_rope={self.use_2d_rope}"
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
