"""Standard (`eigh` / `chol_inv`) and Fast "It Cancels" Double-Sided Cholesky K-FAC.

Implements Section 5 of `docs/algorithm_spec.md` built on the shared "It Cancels"
O(r^2) Cholesky inverse-factor & double-sided whitened operator engine
(`second_opt.optimizers.it_cancels`):

  1. Standard K-FAC (`decomp_mode="eigh"` or `"chol_inv"`, default `update_freq=10`):
     - Full-token empirical Fisher covariance EMA accumulated via forward/backward
       hooks ONLY on owned `nn.Linear` layers:
         A_batch = (1 / N_tok) * X^T X,   B_batch = N_tok * (D_bar^T D_bar).
     - Factored Martens-Grosse OR scale-invariant trace-relative Tikhonov damping,
       periodic exact inversion, natural gradient U_t = B_inv @ G_t @ A_inv, exact
       KL-norm trust-region clipping phi_t = max(<U_t, B_t U_t A_t>, eps) (constant or
       cosine-annealed kl_clip), bias-corrected momentum, decoupled WD.

  2. Fast "It Cancels" K-FAC (`decomp_mode="it_cancels"`, zero-staleness T=1):
     - Sub-block Rademacher token sketching inside hooks on owned layers only:
       shared S-token subset I (S=256) and Rademacher Omega (S, k) (k=4) across
       forward and backward hooks of the same layer & micro-step, fused into a single
       zero-allocation Triton gather+project kernel writing directly into `bucket.Z_buf`:
         Z_A = X_I^T @ Omega / sqrt(k * S),
         Z_B = N_tok * D_bar_I^T @ Omega / sqrt(k * S).
     - Shape-bucketed FP32 state (P, Aw, S) ordered contiguously by matrix shape so
       both factor updates (22x1536, 6x4096) AND natural-gradient apply (8x1536^2,
       4x4096x1536, 2x1536x4096) run as zero-copy batched BMMs + fused Triton epilogues.
     - Periodic centered-damping refresh every `refresh_freq=25` steps via
       `batched_cholesky_inv_and_aw_refresh` (using `.copy_()` to preserve static tensor
       addresses for CUDA Graphs).
     - Steady-state zero-staleness update (24 of 25 steps) via Kernel 2
       `batched_doublesided_sym_rankk_update_(P, Aw, sqrt(gamma_dt) * Z, symmetrize=True)`,
       transporting both P = L^{-1} and Aw = L^{-1} M L^{-T} in O(k d^2).
     - Exact natural gradient + exact whitened Fisher-norm KL trust-region clipping:
         Gt = P_B @ G @ P_A^T,  s_ema = beta2^(-2 * dt),
         U_t = s_ema * (P_B^T @ Gt @ P_A),
         phi_t = max(s_ema * <Gt, Aw_B @ Gt @ Aw_A>, eps).
     - Steady-state 3-phase CUDA Graph capture (`use_cudagraph=True` with safe fallback).
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.distributed import ShardingPlan
from second_opt.model import MatrixParamSpec, ParameterPartition
from second_opt.optimizers.common import (
    DeferredTimingDict,
    StepTimingRecorder,
    build_hybrid_matrix_optimizer,
    exact_eigh_power,
    fused_cautious_mask_scale_,
    fused_kfac_clip_mom_update_,
    fused_kfac_gen_idx_omega_batch_,
    fused_kfac_indexed_sketch_mm_,
    fused_kfac_inner_prod_phi_,
    fused_sym_rank4_ema_,
    orthogonalize_sketch_columns_,
    select_owned_specs,
    symmetrize_inplace_,
)
from second_opt.optimizers.it_cancels import (
    apply_poles_left,
    apply_poles_right,
    batched_cholesky_inv_and_aw_refresh,
    batched_cholesky_inv_rankk_update_,
    batched_cholesky_inv_refresh,
    batched_doublesided_sym_rankk_update_,
    compute_rational_poles,
    estimate_max_eigenvalue,
    materialize_poles,
    no_tf32,
)
from second_opt.optimizers.okls import _apply_normuon_rms_inplace_
from second_opt.train import HybridOptimizer, register_optimizer

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_VALID_DECOMP_MODES = ("eigh", "chol_inv", "it_cancels")
_VALID_DAMPING_MODES = ("factored", "relative")
_VALID_KL_SCHEDULES = ("constant", "cosine")
_VALID_SKETCH_MODES = ("rademacher", "ortho")
_VALID_UPDATE_NORM_MODES = ("kl", "rms", "none")


# =============================================================================
# Pure Mathematical Primitives (also directly unit-tested in tests/test_kfac.py)
# =============================================================================


@torch.no_grad()
def sample_subblock_indices_and_omega(
    n_tok: int,
    *,
    subblock_size: int = 256,
    sketch_rank: int = 4,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, int]:
    """Sample shared token subset indices I (if n_tok > subblock_size) and Rademacher Omega."""
    s_eff = min(int(subblock_size), int(n_tok))
    if n_tok > s_eff:
        idx: torch.Tensor | None = torch.randint(
            0, n_tok, (s_eff,), device=device, dtype=torch.int64, generator=generator
        )
    else:
        idx = None
    omega = (
        torch.randint(
            0, 2, (s_eff, int(sketch_rank)), device=device, dtype=torch.int8, generator=generator
        )
        .to(dtype)
        .mul_(2.0)
        .sub_(1.0)
    )
    return idx, omega, s_eff


@torch.no_grad()
def compute_subblock_rademacher_sketch(
    X_2d: torch.Tensor,
    D_bar_2d: torch.Tensor,
    *,
    subblock_size: int = 256,
    sketch_rank: int = 4,
    grad_accum: int = 1,
    generator: torch.Generator | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unbiased sub-block Rademacher sketches (Z_A, Z_B) with shared (I, Omega).

    Satisfies:
      E[Z_A Z_A^T] = (1 / N_tok) * X_2d^T X_2d = A_batch,
      E[Z_B Z_B^T] = N_tok * (grad_accum^2) * D_bar_2d^T D_bar_2d = B_batch.
    """
    if X_2d.ndim != 2 or D_bar_2d.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors (N_tok, d_in) and (N_tok, d_out), got {tuple(X_2d.shape)} and {tuple(D_bar_2d.shape)}"
        )
    if X_2d.shape[0] != D_bar_2d.shape[0]:
        raise ValueError(
            f"Token count mismatch: X has {X_2d.shape[0]}, D_bar has {D_bar_2d.shape[0]}"
        )
    n_tok = int(X_2d.shape[0])
    work_dtype = dtype or (torch.float64 if X_2d.dtype == torch.float64 else torch.float32)
    idx, omega, s_eff = sample_subblock_indices_and_omega(
        n_tok,
        subblock_size=subblock_size,
        sketch_rank=sketch_rank,
        device=X_2d.device,
        dtype=work_dtype,
        generator=generator,
    )
    X_sub = X_2d.index_select(0, idx) if idx is not None else X_2d
    D_sub = D_bar_2d.index_select(0, idx) if idx is not None else D_bar_2d
    inv_sqrt_ks = 1.0 / math.sqrt(float(sketch_rank) * float(s_eff))
    with torch.amp.autocast(X_2d.device.type, enabled=False):
        Z_A = torch.mm(X_sub.to(work_dtype).t(), omega).mul_(inv_sqrt_ks)
        Z_B = torch.mm(D_sub.to(work_dtype).t(), omega).mul_(
            float(n_tok) * float(grad_accum) * inv_sqrt_ks
        )
    return Z_A, Z_B


@torch.no_grad()
def compute_factored_damping(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    damping: float,
    eps: float = 1e-8,
    pi_min: float = 1e-4,
    pi_max: float = 1e4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Martens-Grosse factored Tikhonov damping (gamma_A, gamma_B) with gamma_A * gamma_B = damping.

    pi = clip(sqrt((tr(A)/d_in + eps) / (tr(B)/d_out + eps)), pi_min, pi_max),
    gamma_A = sqrt(damping) * pi,  gamma_B = sqrt(damping) / pi.
    Supports both 2D `(r, r)` and 3D batched `(K, r, r)` factor tensors.
    """
    d_in = A.shape[-1]
    d_out = B.shape[-1]
    tr_a = torch.diagonal(A, dim1=-2, dim2=-1).sum(dim=-1) / float(d_in)
    tr_b = torch.diagonal(B, dim1=-2, dim2=-1).sum(dim=-1) / float(d_out)
    pi = torch.sqrt((tr_a.clamp_min(0.0) + eps) / (tr_b.clamp_min(0.0) + eps)).clamp(
        min=float(pi_min), max=float(pi_max)
    )
    sqrt_gamma = math.sqrt(float(damping))
    return sqrt_gamma * pi, sqrt_gamma / pi


@torch.no_grad()
def compute_relative_damping(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    rel_damping: float = 0.05,
    eps_damp: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-invariant trace-relative Tikhonov damping (gamma_A, gamma_B).

    gamma_A = rel_damping * (tr(A) / d_in) + eps_damp,
    gamma_B = rel_damping * (tr(B) / d_out) + eps_damp.

    Eliminates 1,000x-40,000x over-damping of B on deep Transformer layers where
    tr(A)/d_in ~ 1.0 while tr(B)/d_out ~ 1e-7..1e-5, and bounds factor condition numbers
    cleanly for FP32 Cholesky updates. Supports both 2D and 3D batched factor tensors.
    """
    d_in = A.shape[-1]
    d_out = B.shape[-1]
    tr_a = torch.diagonal(A, dim1=-2, dim2=-1).sum(dim=-1) / float(d_in)
    tr_b = torch.diagonal(B, dim1=-2, dim2=-1).sum(dim=-1) / float(d_out)
    # Guard all-zero / uninitialized factors (e.g., Step 1 under --lm-head-zero-init)
    # with safe identity damping gamma = 1.0 instead of eps_damp (~1e-10 -> 1e10 * I!).
    zero_tol = max(float(eps_damp), 1e-30)
    gamma_a = torch.where(
        tr_a > zero_tol,
        float(rel_damping) * tr_a.clamp_min(0.0) + float(eps_damp),
        torch.ones_like(tr_a),
    )
    gamma_b = torch.where(
        tr_b > zero_tol,
        float(rel_damping) * tr_b.clamp_min(0.0) + float(eps_damp),
        torch.ones_like(tr_b),
    )
    return gamma_a, gamma_b


@torch.no_grad()
def kfac_whitened_apply_and_kl_norm(
    G: torch.Tensor,
    P_A: torch.Tensor,
    P_B: torch.Tensor,
    Aw_A: torch.Tensor,
    Aw_B: torch.Tensor,
    *,
    s_ema: float = 1.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact natural gradient U_t and exact undamped Fisher quadratic norm phi_t.

    Given inverse Cholesky factors P_A, P_B and whitened operators Aw_A, Aw_B at unscaled-EMA
    offset dt (so s_ema = beta2^(-2 * dt)):
      Gt    = P_B @ G @ P_A^T
      U_t   = s_ema * (P_B^T @ Gt @ P_A)
      phi_t = max(s_ema * <Gt, Aw_B @ Gt @ Aw_A>, eps)
            == max(<U_t, B_t U_t A_t>, eps)  algebraically identically.
    """
    Gt = torch.mm(torch.mm(P_B, G), P_A.t())
    U_t = torch.mm(torch.mm(P_B.t(), Gt), P_A).mul_(s_ema)
    Aw_Gt_Aw = torch.mm(torch.mm(Aw_B, Gt), Aw_A)
    phi_t = (torch.sum(Gt * Aw_Gt_Aw) * s_ema).clamp_min(float(eps))
    return U_t, phi_t


@torch.no_grad()
def _compute_full_gram_into_(
    M_2d: torch.Tensor,
    scale: float,
    out: torch.Tensor,
    *,
    accumulate: bool,
) -> None:
    """Compute `out (+)= scale * (M_2d^T @ M_2d)` directly into `out`."""
    dev_type = M_2d.device.type
    if not M_2d.is_contiguous():
        M_2d = M_2d.contiguous()
    with torch.amp.autocast(dev_type, enabled=False):
        if (
            M_2d.is_cuda
            and M_2d.dtype == torch.bfloat16
            and out.dtype == torch.float32
        ):
            gram = torch.mm(M_2d.t(), M_2d, out_dtype=torch.float32)
            if accumulate:
                out.add_(gram, alpha=scale)
            else:
                out.copy_(gram).mul_(scale)
            return
        Mf = M_2d.to(out.dtype)
        if accumulate:
            out.addmm_(Mf.t(), Mf, beta=1.0, alpha=scale)
        else:
            torch.mm(Mf.t(), Mf, out=out)
            out.mul_(scale)


@torch.no_grad()
def _compute_sketch_into_(
    M_2d: torch.Tensor,
    omega: torch.Tensor,
    scale: float,
    out_Z: torch.Tensor,
    *,
    accumulate: bool,
) -> None:
    """Compute `out_Z (+)= scale * (M_2d^T @ omega)` directly into `out_Z`."""
    dev_type = M_2d.device.type
    with torch.amp.autocast(dev_type, enabled=False):
        if (
            M_2d.is_cuda
            and M_2d.dtype == torch.bfloat16
            and out_Z.dtype == torch.float32
        ):
            z_part = torch.mm(M_2d.t(), omega.to(torch.bfloat16), out_dtype=torch.float32)
            if accumulate:
                out_Z.add_(z_part, alpha=scale)
            else:
                out_Z.copy_(z_part).mul_(scale)
            return
        Mf = M_2d.to(out_Z.dtype)
        om = omega.to(out_Z.dtype)
        if accumulate:
            out_Z.addmm_(Mf.t(), om, beta=1.0, alpha=scale)
        else:
            torch.mm(Mf.t(), om, out=out_Z)
            out_Z.mul_(scale)


if _HAS_TRITON:

    @triton.jit
    def _kfac_direct_update_kernel(
        param_ptrs_ptr,
        U_ptr,
        G_ptr,
        caut_ptr,
        scalars_ptr,
        n_per_mat,
        IS_BF16: tl.constexpr,
        CAUTIOUS: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused K-FAC/SqrtKFAC decoupled/cautious WD + optional cautious mask + param write-back."""
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        n64 = tl.full((), n_per_mat, tl.int64)
        offs = pid_blk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n64

        lr = tl.load(scalars_ptr + 0).to(tl.float32)
        if lr <= 0.0:
            return
        wd_factor = tl.load(scalars_ptr + 2).to(tl.float32)
        step_size = tl.load(scalars_ptr + 5).to(tl.float32)

        idx = pid_b * n64 + offs
        u_val = tl.load(U_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        if CAUTIOUS:
            g_val = tl.load(G_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            c_sc = tl.load(caut_ptr + pid_b).to(tl.float32)
            u_val = tl.where((u_val * g_val) > 0.0, u_val * c_sc, 0.0)

        raw_ptr = tl.load(param_ptrs_ptr + pid_b)
        if IS_BF16:
            p_ptr = raw_ptr.to(tl.pointer_type(tl.bfloat16))
        else:
            p_ptr = raw_ptr.to(tl.pointer_type(tl.float32))
        p_val = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if CAUTIOUS_WD:
            eff_wd = tl.where((u_val * p_val) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = eff_wd * p_val + step_size * u_val
        if IS_BF16:
            tl.store(p_ptr + offs, p_new.to(tl.bfloat16), mask=mask)
        else:
            tl.store(p_ptr + offs, p_new, mask=mask)


@torch.no_grad()
def _fused_kfac_direct_update_(
    params: list[nn.Parameter],
    param_ptrs: torch.Tensor | None,
    U: torch.Tensor,
    scalars_buf: torch.Tensor,
    *,
    all_fp32: bool,
    all_bf16: bool,
    G: torch.Tensor | None = None,
    cautious_scales: torch.Tensor | None = None,
    cautious: bool = False,
    cautious_wd: bool = False,
) -> None:
    """Fused decoupled/cautious WD + optional cautious masking + FP32/BF16 param write-back."""
    K = len(params)
    n_per_mat = int(U.numel() // K) if K > 0 else 0
    if K == 0 or n_per_mat == 0:
        return
    use_caut = bool(cautious and G is not None and cautious_scales is not None)
    if (
        _HAS_TRITON
        and U.is_cuda
        and U.dtype == torch.float32
        and U.is_contiguous()
        and param_ptrs is not None
        and param_ptrs.is_cuda
        and (all_fp32 or all_bf16)
        and all(p.is_contiguous() for p in params)
        and (not use_caut or (G is not None and G.is_cuda and G.dtype == torch.float32 and G.is_contiguous()))
    ):
        block = 1024
        grid = (triton.cdiv(n_per_mat, block), K)
        g_arg = G if (use_caut and G is not None) else U
        c_arg = cautious_scales if (use_caut and cautious_scales is not None) else scalars_buf
        _kfac_direct_update_kernel[grid](
            param_ptrs,
            U,
            g_arg,
            c_arg,
            scalars_buf,
            n_per_mat=n_per_mat,
            IS_BF16=all_bf16,
            CAUTIOUS=use_caut,
            CAUTIOUS_WD=bool(cautious_wd),
            BLOCK=block,
            num_warps=4,
        )
        return

    lr = float(scalars_buf[0].item())
    if lr <= 0.0:
        return
    wd_factor = float(scalars_buf[2].item())
    step_size = float(scalars_buf[5].item())
    for i, p in enumerate(params):
        u_i = U[i]
        if use_caut and G is not None and cautious_scales is not None:
            u_i = torch.where((u_i * G[i]) > 0.0, u_i * cautious_scales[i], torch.zeros_like(u_i))
        if p.dtype in (torch.float32, torch.float64):
            u_p = u_i.to(p.dtype)
            if wd_factor != 1.0:
                if cautious_wd:
                    p.data.mul_(torch.where((u_p * p.data) > 0.0, wd_factor, 1.0))
                else:
                    p.data.mul_(wd_factor)
            p.data.add_(u_p, alpha=step_size)
        else:
            p_fp32 = p.data.float()
            u_f = u_i.float()
            if wd_factor != 1.0:
                if cautious_wd:
                    p_fp32.mul_(torch.where((u_f * p_fp32) > 0.0, wd_factor, 1.0))
                else:
                    p_fp32.mul_(wd_factor)
            p_fp32.add_(u_f, alpha=step_size)
            p.data.copy_(p_fp32)


@torch.no_grad()
def _batched_chol_inv(
    G: torch.Tensor,
    *,
    jitter: float = 1e-6,
    max_tries: int = 5,
) -> torch.Tensor:
    """Batched exact Cholesky inverse (B, r, r) in FP32/FP64 (no TF32) with jitter escalation."""
    work_dtype = torch.float64 if G.dtype == torch.float64 else torch.float32
    A = G.to(work_dtype)
    A = 0.5 * (A + A.mT)
    with no_tf32():
        L, info = torch.linalg.cholesky_ex(A)
        bad = info != 0
        if bad.any():
            A = A.clone()
            cur_jitter = float(jitter)
            for _ in range(max_tries):
                bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                if bad_idx.numel() == 0:
                    break
                A_bad = A.index_select(0, bad_idx)
                A_bad.diagonal(dim1=-2, dim2=-1).add_(cur_jitter)
                A.index_copy_(0, bad_idx, A_bad)
                L_bad, info_bad = torch.linalg.cholesky_ex(A_bad)
                ok = info_bad == 0
                if ok.any():
                    ok_idx = bad_idx[ok]
                    L.index_copy_(0, ok_idx, L_bad[ok])
                    info.index_fill_(0, ok_idx, 0)
                bad = info != 0
                cur_jitter *= 10.0

            if bad.any():
                bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                A_bad = A.index_select(0, bad_idx)
                diag_safe = A_bad.diagonal(dim1=-2, dim2=-1).clamp_min(max(jitter, 1e-12))
                L.index_copy_(0, bad_idx, torch.diag_embed(torch.sqrt(diag_safe)))

        inv = torch.cholesky_inverse(L, upper=False)
        inv = (0.5 * (inv + inv.mT)).contiguous()
    return inv


# =============================================================================
# Internal Shape-Bucketed State Containers
# =============================================================================


@dataclass
class _FactorBucket:
    """Contiguous shape-bucketed state for all owned A/B factors sharing (device, dtype, dim)."""

    device: torch.device
    dtype: torch.dtype
    dim: int
    count: int
    decomp_mode: str
    sketch_rank: int
    fractional_power: bool = False
    q_poles: int = 4
    exact_cov_tracking: bool = False
    use_bf16_apply: bool = True
    S: torch.Tensor = field(init=False)
    damping_buf: torch.Tensor = field(init=False)
    P: torch.Tensor | None = field(init=False, default=None)
    P_bf16: torch.Tensor | None = field(init=False, default=None)
    Q_bf16: torch.Tensor | None = field(init=False, default=None)
    Aw: torch.Tensor | None = field(init=False, default=None)
    Z_buf: torch.Tensor | None = field(init=False, default=None)
    Z_scaled: torch.Tensor | None = field(init=False, default=None)
    z_scale_buf: torch.Tensor | None = field(init=False, default=None)
    s0: torch.Tensor | None = field(init=False, default=None)
    s0_neg_alpha: torch.Tensor | None = field(init=False, default=None)
    eta_buf: torch.Tensor | None = field(init=False, default=None)
    S_inv: torch.Tensor | None = field(init=False, default=None)
    batch_cov: torch.Tensor | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.S = torch.zeros((self.count, self.dim, self.dim), device=self.device, dtype=self.dtype)
        self.damping_buf = torch.empty((self.count,), device=self.device, dtype=self.dtype)
        if self.decomp_mode == "it_cancels":
            if self.fractional_power:
                self.P = torch.zeros(
                    (self.count, self.q_poles, self.dim, self.dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                use_bf16 = self.use_bf16_apply and self.device.type == "cuda" and self.dtype == torch.float32
                self.P_bf16 = (
                    torch.zeros(
                        (self.count, self.q_poles, self.dim, self.dim),
                        device=self.device,
                        dtype=torch.bfloat16,
                    )
                    if use_bf16
                    else None
                )
                self.Q_bf16 = (
                    torch.empty(
                        (self.count, self.dim, self.dim),
                        device=self.device,
                        dtype=torch.bfloat16,
                    )
                    if use_bf16
                    else None
                )
                self.z_scale_buf = torch.empty((self.count, 1, 1), device=self.device, dtype=self.dtype)
                self.s0 = torch.ones((self.count,), device=self.device, dtype=self.dtype)
                self.s0_neg_alpha = torch.ones((self.count,), device=self.device, dtype=self.dtype)
                self.eta_buf = torch.ones((self.count,), device=self.device, dtype=self.dtype)
            else:
                self.P = torch.zeros(
                    (self.count, self.dim, self.dim), device=self.device, dtype=self.dtype
                )
                self.Aw = torch.zeros(
                    (self.count, self.dim, self.dim), device=self.device, dtype=self.dtype
                )
            self.Z_buf = torch.zeros(
                (self.count, self.dim, self.sketch_rank), device=self.device, dtype=self.dtype
            )
            self.Z_scaled = torch.empty_like(self.Z_buf)
            if self.exact_cov_tracking:
                self.batch_cov = torch.zeros(
                    (self.count, self.dim, self.dim), device=self.device, dtype=self.dtype
                )
        else:
            self.S_inv = torch.zeros(
                (self.count, self.dim, self.dim), device=self.device, dtype=self.dtype
            )
            self.batch_cov = torch.zeros(
                (self.count, self.dim, self.dim), device=self.device, dtype=self.dtype
            )


@dataclass
class _LayerEntry:
    """Bookkeeping for a single owned nn.Linear layer."""

    layer_idx: int
    module: nn.Module
    param: nn.Parameter
    group_idx: int
    d_out: int
    d_in: int
    state_dtype: torch.dtype
    bucket_A: _FactorBucket
    slot_A: int
    bucket_B: _FactorBucket
    slot_B: int
    fwd_stack: list[Any] = field(default_factory=list)
    pending_A: torch.Tensor | None = None
    pending_B: torch.Tensor | None = None
    micro_A: int = 0
    micro_B: int = 0
    warm_A_done: bool = False
    warm_B_done: bool = False
    used_warm_hook: bool = False
    # Pre-allocated per-micro-step scratch pools for zero-alloc hooks
    idx_pool: list[torch.Tensor] = field(default_factory=list)
    bits_pool: list[torch.Tensor] = field(default_factory=list)
    omega_pool: list[torch.Tensor] = field(default_factory=list)

    def clear_pending(self) -> None:
        self.fwd_stack.clear()
        self.pending_A = None
        self.pending_B = None
        self.micro_A = 0
        self.micro_B = 0


@dataclass
class _MatrixBucket:
    """Contiguous matrix bucket sharing `(group_idx, device, state_dtype, d_out, d_in)`."""

    group_idx: int
    device: torch.device
    state_dtype: torch.dtype
    d_out: int
    d_in: int
    entries: list[_LayerEntry]
    params: list[nn.Parameter]
    param_ptrs: torch.Tensor
    param_ptrs_tuple: tuple[int, ...]
    bucket_A: _FactorBucket
    slice_A: slice
    bucket_B: _FactorBucket
    slice_B: slice
    M: torch.Tensor
    G_buf: torch.Tensor
    G_views: list[torch.Tensor]
    tmp_buf: torch.Tensor
    Gt_buf: torch.Tensor
    U_buf: torch.Tensor
    AwGtAw_buf: torch.Tensor
    partial_buf: torch.Tensor
    phi_buf: torch.Tensor
    scalars_buf: torch.Tensor
    scalars_cpu: torch.Tensor
    all_fp32_params: bool
    all_bf16_params: bool
    src_bf16: torch.Tensor | None = None
    Y_bf16: torch.Tensor | None = None
    eta_ab_buf: torch.Tensor | None = None
    rms_buf: torch.Tensor | None = None
    cautious_partial_buf: torch.Tensor | None = None
    cautious_scales: torch.Tensor | None = None
    norm_row_wise: bool = True
    nor_v: torch.Tensor | None = None
    nor_v_cur: torch.Tensor | None = None
    nor_scale: torch.Tensor | None = None
    nor_steps: list[int] = field(default_factory=list)
    h2d_slot: int = 0


# =============================================================================
# Input Normalization Helper
# =============================================================================


def _normalize_modules_and_params(
    modules_and_params: (
        nn.Module
        | Mapping[Any, Any]
        | Iterable[nn.Module | tuple[Any, Any] | MatrixParamSpec | dict[str, Any]]
    ),
) -> list[dict[str, Any]]:
    """Normalize flexible constructor inputs into group dicts with `params` and `modules`."""

    def _extract_pair(item: Any) -> tuple[nn.Module, nn.Parameter]:
        if isinstance(item, nn.Linear):
            return (item, item.weight)
        if hasattr(item, "module") and hasattr(item, "param"):
            mod = getattr(item, "module")
            param = getattr(item, "param")
            if mod is None or not isinstance(mod, nn.Module):
                raise ValueError(
                    f"MatrixParamSpec {getattr(item, 'name', item)!r} has invalid module={mod!r}; "
                    "K-FAC requires an nn.Linear module reference."
                )
            if not isinstance(param, nn.Parameter):
                raise TypeError(f"Expected nn.Parameter on spec, got {type(param).__name__}")
            return (mod, param)
        if isinstance(item, tuple) and len(item) == 2:
            a, b = item
            if isinstance(a, nn.Module) and isinstance(b, nn.Parameter):
                return (a, b)
            if isinstance(b, nn.Module) and isinstance(a, nn.Parameter):
                return (b, a)
        raise TypeError(
            "Expected nn.Linear, MatrixParamSpec, or (nn.Module, nn.Parameter) pair; "
            f"got {type(item).__name__}"
        )

    if isinstance(modules_and_params, nn.Linear):
        pairs = [(modules_and_params, modules_and_params.weight)]
        return [{"modules": [m for m, _ in pairs], "params": [p for _, p in pairs]}]

    if isinstance(modules_and_params, nn.Module):
        pairs = []
        seen_pids: set[int] = set()
        for mod in modules_and_params.modules():
            if isinstance(mod, nn.Linear) and mod.weight.requires_grad:
                pid = id(mod.weight)
                if pid not in seen_pids:
                    seen_pids.add(pid)
                    pairs.append((mod, mod.weight))
        if not pairs:
            raise ValueError(
                f"No trainable nn.Linear layers found inside {type(modules_and_params).__name__}"
            )
        return [{"modules": [m for m, _ in pairs], "params": [p for _, p in pairs]}]

    if isinstance(modules_and_params, Mapping):
        pairs = [_extract_pair((k, v)) for k, v in modules_and_params.items()]
        if not pairs:
            raise ValueError("modules_and_params mapping is empty")
        return [{"modules": [m for m, _ in pairs], "params": [p for _, p in pairs]}]

    items = list(modules_and_params)
    if not items:
        raise ValueError("modules_and_params is empty")

    if isinstance(items[0], dict):
        groups: list[dict[str, Any]] = []
        for g in items:
            if not isinstance(g, dict):
                raise TypeError("Mixed dict and non-dict entries in modules_and_params")
            g_copy = dict(g)
            if "modules_and_params" in g_copy:
                sub = g_copy.pop("modules_and_params")
                sub_pairs = [_extract_pair(el) for el in sub]
                g_copy["modules"] = [m for m, _ in sub_pairs]
                g_copy["params"] = [p for _, p in sub_pairs]
            elif "modules" in g_copy and "params" in g_copy:
                mods = list(g_copy["modules"])
                params = list(g_copy["params"])
                if len(mods) != len(params):
                    raise ValueError(
                        f"Param group modules ({len(mods)}) and params ({len(params)}) length mismatch"
                    )
                g_copy["modules"] = mods
                g_copy["params"] = params
            elif "params" in g_copy:
                sub_pairs = [_extract_pair(el) for el in g_copy["params"]]
                g_copy["modules"] = [m for m, _ in sub_pairs]
                g_copy["params"] = [p for _, p in sub_pairs]
            else:
                raise ValueError(
                    "Param group dict must provide 'modules_and_params' or 'modules'+'params'"
                )
            groups.append(g_copy)
        return groups

    pairs = [_extract_pair(el) for el in items]
    return [{"modules": [m for m, _ in pairs], "params": [p for _, p in pairs]}]


# =============================================================================
# K-FAC Optimizer
# =============================================================================


class KFACOptimizer(torch.optim.Optimizer):
    """Kronecker-Factored Approximate Curvature optimizer (Standard & Fast "It Cancels").

    Supports `decomp_mode in {"eigh", "chol_inv", "it_cancels"}`,
    `damping_mode in {"factored", "relative"}`, and
    `kl_clip_schedule in {"constant", "cosine"}`.
    """

    def __init__(
        self,
        modules_and_params: (
            nn.Module
            | Mapping[Any, Any]
            | Iterable[nn.Module | tuple[Any, Any] | MatrixParamSpec | dict[str, Any]]
        ),
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.95,
        damping: float = 1e-2,
        kl_clip: float = 1e-3,
        weight_decay: float = 0.1,
        eps: float = 1e-8,
        decomp_mode: str = "eigh",
        update_freq: int = 10,
        refresh_freq: int = 25,
        subblock_size: int = 256,
        sketch_rank: int = 4,
        damping_mode: str = "factored",
        rel_damping: float = 0.05,
        eps_damp: float = 1e-10,
        damping_pi_min: float = 1e-4,
        damping_pi_max: float = 1e4,
        kl_clip_schedule: str = "constant",
        max_update_rms: float | None = None,
        power: float = -1.0,
        q_poles: int = 4,
        pole_lmin: float = 1e-4,
        pole_lmax: float = 4.0,
        use_bf16_apply: bool = True,
        exact_cov_tracking: bool = False,
        sketch_mode: str = "rademacher",
        cautious: bool = False,
        cautious_wd: bool = False,
        update_norm_mode: str | None = None,
        target_rms: float = 1.0,
        precond_momentum: bool = False,
        normuon_norm: bool = False,
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-10,
        normuon_axis: str = "long",
        grad_accum: int = 1,
        replicated_distributed: bool = False,
        seed: int | None = None,
        record_hook_timings: bool = True,
        profile_timings: bool = True,
        use_cudagraph: bool = True,
        jitter: float = 1e-6,
        max_chol_tries: int = 5,
    ) -> None:
        if decomp_mode not in _VALID_DECOMP_MODES:
            raise ValueError(
                f"Invalid decomp_mode={decomp_mode!r}. Expected one of {_VALID_DECOMP_MODES}."
            )
        if damping_mode not in _VALID_DAMPING_MODES:
            raise ValueError(
                f"Invalid damping_mode={damping_mode!r}. Expected one of {_VALID_DAMPING_MODES}."
            )
        if kl_clip_schedule not in _VALID_KL_SCHEDULES:
            raise ValueError(
                f"Invalid kl_clip_schedule={kl_clip_schedule!r}. Expected one of {_VALID_KL_SCHEDULES}."
            )
        norm_sketch_mode = str(sketch_mode).lower()
        if norm_sketch_mode not in _VALID_SKETCH_MODES:
            raise ValueError(
                f"Invalid sketch_mode={sketch_mode!r}. Expected one of {_VALID_SKETCH_MODES}."
            )
        power_f = float(power)
        is_frac_power = not math.isclose(power_f, -1.0, rel_tol=0.0, abs_tol=1e-12)
        if is_frac_power and not (-1.0 < power_f < 0.0):
            raise ValueError(f"power must be -1.0 or strictly in (-1.0, 0.0), got {power}")
        if is_frac_power and decomp_mode == "chol_inv":
            raise ValueError(
                "Fractional power requires decomp_mode='eigh' or 'it_cancels' (not 'chol_inv')."
            )
        if q_poles < 1:
            raise ValueError(f"q_poles must be >= 1, got {q_poles}")
        if not (0.0 < pole_lmin < pole_lmax):
            raise ValueError(f"Require 0 < pole_lmin < pole_lmax, got {pole_lmin}, {pole_lmax}")
        resolved_norm_mode = (
            ("rms" if is_frac_power else "kl")
            if update_norm_mode is None
            else str(update_norm_mode).lower()
        )
        if resolved_norm_mode not in _VALID_UPDATE_NORM_MODES:
            raise ValueError(
                f"Invalid update_norm_mode={update_norm_mode!r}. Expected one of {_VALID_UPDATE_NORM_MODES}."
            )
        if is_frac_power and decomp_mode == "it_cancels" and resolved_norm_mode == "kl":
            raise ValueError(
                "update_norm_mode='kl' is not supported with fractional-power it_cancels; "
                "use update_norm_mode='rms' or 'none'."
            )
        if target_rms <= 0.0:
            raise ValueError(f"target_rms must be > 0, got {target_rms}")
        if not (0.0 < normuon_beta2 < 1.0):
            raise ValueError(f"normuon_beta2 must be in (0, 1), got {normuon_beta2}")
        if normuon_eps <= 0.0:
            raise ValueError(f"normuon_eps must be > 0, got {normuon_eps}")
        norm_axis = str(normuon_axis).lower()
        if norm_axis not in ("long", "row"):
            raise ValueError(f"Invalid normuon_axis={normuon_axis!r} (expected 'long' or 'row')")
        if lr < 0.0:
            raise ValueError(f"Invalid lr={lr}")
        if not (0.0 <= beta1 < 1.0):
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
        if not (0.0 < beta2 < 1.0):
            raise ValueError(f"beta2 must be in (0, 1), got {beta2}")
        if damping <= 0.0:
            raise ValueError(f"damping must be > 0, got {damping}")
        if rel_damping < 0.0:
            raise ValueError(f"rel_damping must be >= 0, got {rel_damping}")
        if eps_damp < 0.0:
            raise ValueError(f"eps_damp must be >= 0, got {eps_damp}")
        if kl_clip <= 0.0:
            raise ValueError(f"kl_clip must be > 0, got {kl_clip}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if update_freq < 1:
            raise ValueError(f"update_freq must be >= 1, got {update_freq}")
        if refresh_freq < 1:
            raise ValueError(f"refresh_freq must be >= 1, got {refresh_freq}")
        if subblock_size < 1:
            raise ValueError(f"subblock_size must be >= 1, got {subblock_size}")
        if sketch_rank < 1:
            raise ValueError(f"sketch_rank must be >= 1, got {sketch_rank}")
        if grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")

        raw_groups = _normalize_modules_and_params(modules_and_params)
        group_modules: list[list[nn.Module]] = []
        torch_groups: list[dict[str, Any]] = []
        seen_params: set[int] = set()
        seen_modules: set[int] = set()

        for g in raw_groups:
            mods = list(g.pop("modules"))
            params = list(g["params"])
            for mod, param in zip(mods, params):
                if param.ndim != 2:
                    raise ValueError(
                        f"K-FAC requires 2D linear weight matrices, got shape {tuple(param.shape)}"
                    )
                if id(param) in seen_params:
                    raise ValueError("Duplicate parameter passed to KFACOptimizer")
                if id(mod) in seen_modules:
                    raise ValueError("Duplicate module passed to KFACOptimizer")
                seen_params.add(id(param))
                seen_modules.add(id(mod))
            group_modules.append(mods)
            g.setdefault("group_name", "matrix_2d")
            g.setdefault("is_aux", False)
            torch_groups.append(g)

        defaults = dict(
            lr=float(lr),
            beta1=float(beta1),
            beta2=float(beta2),
            damping=float(damping),
            kl_clip=float(kl_clip),
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(torch_groups, defaults)
        for g in self.param_groups:
            g.setdefault("base_lr", float(g["lr"]))

        self.decomp_mode = str(decomp_mode)
        self.update_freq = int(update_freq)
        self.refresh_freq = int(refresh_freq)
        self.subblock_size = int(subblock_size)
        self.sketch_rank = int(sketch_rank)
        self.damping_mode = str(damping_mode)
        self.rel_damping = float(rel_damping)
        self.eps_damp = float(eps_damp)
        self.damping_pi_min = float(damping_pi_min)
        self.damping_pi_max = float(damping_pi_max)
        self.kl_clip_schedule = str(kl_clip_schedule)
        # In scale-invariant relative damping mode, combine KL trust-region with a Euclidean
        # update-RMS cap (default 1.0, matching AdamW/OKLS/Shampoo) so tiny-Fisher phases
        # (e.g., Step 2 under --lm-head-zero-init where lm_head ~ 1e-4 => B ~ 1e-10) can
        # never explode hidden weights while linearized KL stays O(1).
        if max_update_rms is None:
            self.max_update_rms: float = 1.0 if self.damping_mode == "relative" else 0.0
        else:
            self.max_update_rms = float(max_update_rms)
        self.power: float = -1.0 if not is_frac_power else power_f
        self._is_fractional_power: bool = bool(is_frac_power)
        self._alpha: float = -self.power
        self.q_poles: int = int(q_poles)
        self.pole_lmin: float = float(pole_lmin)
        self.pole_lmax: float = float(pole_lmax)
        self.use_bf16_apply: bool = bool(use_bf16_apply)
        self.exact_cov_tracking: bool = bool(exact_cov_tracking)
        self.sketch_mode: str = norm_sketch_mode
        self.cautious: bool = bool(cautious)
        self.cautious_wd: bool = bool(cautious_wd)
        self.update_norm_mode: str = resolved_norm_mode
        self.target_rms: float = float(target_rms)
        self.precond_momentum: bool = bool(precond_momentum)
        self.normuon_norm: bool = bool(normuon_norm)
        self.normuon_beta2: float = float(normuon_beta2)
        self.normuon_eps: float = float(normuon_eps)
        self.normuon_axis: str = norm_axis
        self._use_upgraded_apply: bool = bool(
            self._is_fractional_power
            or self.update_norm_mode != "kl"
            or self.precond_momentum
            or self.cautious
            or self.normuon_norm
        )
        self._poles_cache: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, float]
        ] = {}
        if self._is_fractional_power and self.decomp_mode == "it_cancels":
            self._cpu_sigmas, self._cpu_weights, self._c0 = compute_rational_poles(
                alpha=self._alpha,
                lmin=self.pole_lmin,
                lmax=self.pole_lmax,
                q=self.q_poles,
            )
        else:
            self._cpu_sigmas = None
            self._cpu_weights = None
            self._c0 = 0.0
        self.grad_accum = int(grad_accum)
        self.replicated_distributed = bool(replicated_distributed)
        self.seed = seed
        self.record_hook_timings = bool(record_hook_timings)
        self.profile_timings = bool(profile_timings)
        self.use_cudagraph = bool(use_cudagraph)
        self.jitter = float(jitter)
        self.max_chol_tries = int(max_chol_tries)

        self._step_count: int = 0
        self._dt: int = 0
        self._all_layers_warmed: bool = False
        self._hooks_enabled: bool = True
        self._hook_handles: list[torch.utils.hooks.RemovableHandle] = []
        self._generators: dict[torch.device, torch.Generator] = {}

        # Separate fwd / bwd hook timing accumulators (zero-sync lazy resolution on CUDA)
        self._hook_fwd_cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._hook_bwd_cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._hook_fwd_cpu_ms: float = 0.0
        self._hook_bwd_cpu_ms: float = 0.0
        self._last_hook_fwd_ms: float = 0.0
        self._last_hook_bwd_ms: float = 0.0
        self._last_hook_ms: float = 0.0
        self._last_kfac_stats: dict[str, float] = {
            "med_nu": 1.0,
            "clip_frac": 0.0,
            "med_pi": 1.0,
        }
        self._pending_pi_tensor: torch.Tensor | None = None
        self._pending_timing_dict: DeferredTimingDict | None = None
        self.last_step_timings: dict[str, float] = {
            "stats_ms": 0.0,
            "decomp_ms": 0.0,
            "apply_ms": 0.0,
            "hook_fwd_ms": 0.0,
            "hook_bwd_ms": 0.0,
        }

        # Build matrix-bucket-ordered factor state across all owned layers
        self._buckets: dict[tuple[torch.device, torch.dtype, int], _FactorBucket] = {}
        self._matrix_buckets: list[_MatrixBucket] = []
        self._layers: list[_LayerEntry] = []
        self._all_params: list[nn.Parameter] = []
        self._all_G_views: list[torch.Tensor] = []
        self._all_param_ptrs_tuple: tuple[int, ...] = ()
        self._build_buckets_and_layers(group_modules)

        devices = {e.param.device for e in self._layers}
        self._single_device: torch.device | None = next(iter(devices)) if len(devices) == 1 else None
        self._is_cuda: bool = any(entry.param.is_cuda for entry in self._layers)
        self._is_single_cuda: bool = (
            self._single_device is not None and self._single_device.type == "cuda"
        )
        self._recorder = StepTimingRecorder(use_cuda=self._is_cuda, enabled=self.profile_timings)

        # Static GPU scalars for steady-state decomp/apply (CUDA Graph safe!)
        # Layout of _step_kfac_buf: [0]=sqrt(gamma_dt), [1]=gamma_dt, [2]=beta2^(-alpha * dt)
        self._step_kfac_buf: torch.Tensor | None = (
            torch.empty((3,), device=self._single_device, dtype=torch.float32)
            if self._is_single_cuda
            else None
        )
        self._step_kfac_cpu: torch.Tensor | None = (
            torch.empty((64, 3), dtype=torch.float32, pin_memory=True)
            if self._is_single_cuda
            else None
        )
        self._sqrt_gamma_buf: torch.Tensor | None = (
            self._step_kfac_buf[0] if self._step_kfac_buf is not None else None
        )
        self._gamma_slot: int = 0
        self._refresh_streams: list[torch.cuda.Stream] = []
        self._steady_warmup_done: bool = False
        self._steady_graphs: (
            tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph, torch.cuda.CUDAGraph] | None
        ) = None
        self._steady_graph_meta: tuple[Any, ...] | None = None

        # Batched 1-launch Philox hook RNG buffers (reused across steps with zero allocations!)
        self._hook_rng_counter: int = 0
        self._hook_batch_pool: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._hook_batch_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

        self._attach_hooks()

    def _build_buckets_and_layers(self, group_modules: list[list[nn.Module]]) -> None:
        # Group layers by (group_idx, device, state_dtype, d_out, d_in) so factor slots
        # are contiguous per matrix bucket (enabling zero-copy batched BMMs in apply_ms!).
        grouped: dict[
            tuple[int, torch.device, torch.dtype, int, int],
            list[tuple[nn.Module, nn.Parameter]],
        ] = {}
        for g_idx, (group, mods) in enumerate(zip(self.param_groups, group_modules)):
            for mod, param in zip(mods, group["params"]):
                d_out, d_in = int(param.shape[0]), int(param.shape[1])
                st_dtype = torch.float64 if param.dtype == torch.float64 else torch.float32
                mkey = (g_idx, param.device, st_dtype, d_out, d_in)
                grouped.setdefault(mkey, []).append((mod, param))

        # Count factor slots per (device, state_dtype, dim) and assign contiguous slices per matrix bucket
        bucket_counts: dict[tuple[torch.device, torch.dtype, int], int] = {}
        bucket_slices: list[
            tuple[
                tuple[int, torch.device, torch.dtype, int, int],
                list[tuple[nn.Module, nn.Parameter]],
                slice,
                slice,
            ]
        ] = []

        for mkey, pairs in grouped.items():
            _, dev, st_dtype, d_out, d_in = mkey
            k_cnt = len(pairs)
            key_a = (dev, st_dtype, d_in)
            a_start = bucket_counts.get(key_a, 0)
            slice_a = slice(a_start, a_start + k_cnt)
            bucket_counts[key_a] = a_start + k_cnt

            key_b = (dev, st_dtype, d_out)
            b_start = bucket_counts.get(key_b, 0)
            slice_b = slice(b_start, b_start + k_cnt)
            bucket_counts[key_b] = b_start + k_cnt

            bucket_slices.append((mkey, pairs, slice_a, slice_b))

        # Allocate contiguous FactorBuckets
        for key, cnt in bucket_counts.items():
            dev, st_dtype, dim = key
            self._buckets[key] = _FactorBucket(
                device=dev,
                dtype=st_dtype,
                dim=dim,
                count=cnt,
                decomp_mode=self.decomp_mode,
                sketch_rank=self.sketch_rank,
                fractional_power=self._is_fractional_power,
                q_poles=self.q_poles,
                exact_cov_tracking=self.exact_cov_tracking,
                use_bf16_apply=self.use_bf16_apply,
            )

        # Allocate MatrixBuckets and link LayerEntries + zero-copy self.state[param]["exp_avg"]
        for mkey, pairs, slice_a, slice_b in bucket_slices:
            g_idx, dev, st_dtype, d_out, d_in = mkey
            k_cnt = len(pairs)
            bkt_a = self._buckets[(dev, st_dtype, d_in)]
            bkt_b = self._buckets[(dev, st_dtype, d_out)]

            M = torch.zeros((k_cnt, d_out, d_in), device=dev, dtype=st_dtype)
            G_buf = torch.empty((k_cnt, d_out, d_in), device=dev, dtype=st_dtype)
            G_views = [G_buf[i] for i in range(k_cnt)]
            tmp_buf = torch.empty((k_cnt, d_out, d_in), device=dev, dtype=st_dtype)
            Gt_buf = torch.empty((k_cnt, d_out, d_in), device=dev, dtype=st_dtype)
            U_buf = torch.empty((k_cnt, d_out, d_in), device=dev, dtype=st_dtype)
            AwGtAw_buf = (
                torch.empty((k_cnt, d_out, d_in), device=dev, dtype=st_dtype)
                if (not self._is_fractional_power or self.update_norm_mode == "kl")
                else torch.empty((0,), device=dev, dtype=st_dtype)
            )
            num_blocks = min(256, max(1, (d_out * d_in + 1023) // 1024))
            partial_buf = torch.empty((k_cnt, 2, num_blocks), device=dev, dtype=st_dtype)
            phi_buf = torch.empty((k_cnt,), device=dev, dtype=st_dtype)
            scalars_buf = torch.empty((12,), device=dev, dtype=torch.float32)
            scalars_cpu = torch.empty((64, 12), dtype=torch.float32, pin_memory=(dev.type == "cuda"))

            use_bf16_mb = (
                self.decomp_mode == "it_cancels"
                and self._is_fractional_power
                and self.use_bf16_apply
                and dev.type == "cuda"
                and st_dtype == torch.float32
            )
            src_bf16 = (
                torch.empty((k_cnt, d_out, d_in), device=dev, dtype=torch.bfloat16)
                if use_bf16_mb
                else None
            )
            Y_bf16 = (
                torch.empty((k_cnt, d_out, d_in), device=dev, dtype=torch.bfloat16)
                if use_bf16_mb
                else None
            )
            eta_ab_buf = (
                torch.empty((k_cnt, 1, 1), device=dev, dtype=st_dtype)
                if (self.decomp_mode == "it_cancels" and self._is_fractional_power)
                else None
            )
            rms_buf = (
                torch.empty((k_cnt,), device=dev, dtype=st_dtype)
                if self.update_norm_mode == "rms"
                else None
            )
            cautious_partial_buf = (
                torch.empty((k_cnt, num_blocks), device=dev, dtype=st_dtype)
                if self.cautious
                else None
            )
            cautious_scales = (
                torch.ones((k_cnt,), device=dev, dtype=st_dtype)
                if self.cautious
                else None
            )
            norm_row_wise = (self.normuon_axis == "row") or (d_out >= d_in)
            v_len = d_out if norm_row_wise else d_in
            nor_v = (
                torch.zeros((k_cnt, v_len), device=dev, dtype=st_dtype)
                if self.normuon_norm
                else None
            )
            nor_v_cur = (
                torch.empty((k_cnt, v_len), device=dev, dtype=st_dtype)
                if self.normuon_norm
                else None
            )
            nor_scale = (
                torch.ones((k_cnt, v_len), device=dev, dtype=st_dtype)
                if self.normuon_norm
                else None
            )

            mb_entries: list[_LayerEntry] = []
            mb_params: list[nn.Parameter] = []
            for i, (mod, param) in enumerate(pairs):
                entry = _LayerEntry(
                    layer_idx=len(self._layers),
                    module=mod,
                    param=param,
                    group_idx=g_idx,
                    d_out=d_out,
                    d_in=d_in,
                    state_dtype=st_dtype,
                    bucket_A=bkt_a,
                    slot_A=slice_a.start + i,
                    bucket_B=bkt_b,
                    slot_B=slice_b.start + i,
                )
                mb_entries.append(entry)
                mb_params.append(param)
                self._layers.append(entry)
                self.state[param]["exp_avg"] = M[i]
                if nor_v is not None:
                    self.state[param]["normuon_v"] = nor_v[i]

            ptrs_tuple = tuple(p.data_ptr() for p in mb_params)
            param_ptrs = torch.tensor(ptrs_tuple, device=dev, dtype=torch.int64)
            mb = _MatrixBucket(
                group_idx=g_idx,
                device=dev,
                state_dtype=st_dtype,
                d_out=d_out,
                d_in=d_in,
                entries=mb_entries,
                params=mb_params,
                param_ptrs=param_ptrs,
                param_ptrs_tuple=ptrs_tuple,
                bucket_A=bkt_a,
                slice_A=slice_a,
                bucket_B=bkt_b,
                slice_B=slice_b,
                M=M,
                G_buf=G_buf,
                G_views=G_views,
                tmp_buf=tmp_buf,
                Gt_buf=Gt_buf,
                U_buf=U_buf,
                AwGtAw_buf=AwGtAw_buf,
                partial_buf=partial_buf,
                phi_buf=phi_buf,
                scalars_buf=scalars_buf,
                scalars_cpu=scalars_cpu,
                all_fp32_params=all(p.dtype == torch.float32 for p in mb_params),
                all_bf16_params=all(p.dtype == torch.bfloat16 for p in mb_params),
                src_bf16=src_bf16,
                Y_bf16=Y_bf16,
                eta_ab_buf=eta_ab_buf,
                rms_buf=rms_buf,
                cautious_partial_buf=cautious_partial_buf,
                cautious_scales=cautious_scales,
                norm_row_wise=norm_row_wise,
                nor_v=nor_v,
                nor_v_cur=nor_v_cur,
                nor_scale=nor_scale,
                nor_steps=[0] * k_cnt,
            )
            self._matrix_buckets.append(mb)
            self._all_params.extend(mb_params)
            self._all_G_views.extend(G_views)

        self._all_param_ptrs_tuple = tuple(p.data_ptr() for p in self._all_params)

    def _get_poles(
        self,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        key = (device, dtype)
        cached = self._poles_cache.get(key)
        if cached is None:
            assert self._cpu_sigmas is not None and self._cpu_weights is not None
            cached = (
                self._cpu_sigmas.to(device=device, dtype=dtype),
                self._cpu_weights.to(device=device, dtype=dtype),
                self._c0,
            )
            self._poles_cache[key] = cached
        return cached

    def _get_generator(self, device: torch.device) -> torch.Generator:
        """Always return an isolated per-device Generator (never mutating global RNG)."""
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            base_seed = int(self.seed) if self.seed is not None else 20260420
            rank_offset = 0
            if dist.is_initialized():
                rank_offset = dist.get_rank() * 1_000_003
            gen.manual_seed((base_seed + rank_offset) & 0x7FFF_FFFF_FFFF_FFFF)
            self._generators[device] = gen
        return gen

    def _ensure_timings_resolved(self) -> None:
        pending = self._pending_timing_dict
        if pending is not None and not pending.is_resolved:
            pending.resolve()
        self._pending_timing_dict = None

    @property
    def last_hook_fwd_ms(self) -> float:
        self._ensure_timings_resolved()
        return self._last_hook_fwd_ms

    @last_hook_fwd_ms.setter
    def last_hook_fwd_ms(self, val: float) -> None:
        self._last_hook_fwd_ms = float(val)

    @property
    def last_hook_bwd_ms(self) -> float:
        self._ensure_timings_resolved()
        return self._last_hook_bwd_ms

    @last_hook_bwd_ms.setter
    def last_hook_bwd_ms(self, val: float) -> None:
        self._last_hook_bwd_ms = float(val)

    @property
    def last_hook_ms(self) -> float:
        self._ensure_timings_resolved()
        return self._last_hook_ms

    @last_hook_ms.setter
    def last_hook_ms(self, val: float) -> None:
        self._last_hook_ms = float(val)

    @property
    def last_kfac_stats(self) -> dict[str, float]:
        self._ensure_timings_resolved()
        if self._pending_pi_tensor is not None:
            self._last_kfac_stats["med_pi"] = float(self._pending_pi_tensor.median().item())
            self._pending_pi_tensor = None
        return self._last_kfac_stats

    def _begin_hook_timer(self, is_cuda: bool) -> Any:
        if not self.record_hook_timings or not self.profile_timings:
            return None
        if is_cuda:
            s_ev = self._recorder._acquire_event()
            e_ev = self._recorder._acquire_event()
            s_ev.record()
            return (s_ev, e_ev)
        return time.perf_counter()

    def _end_hook_timer(self, token: Any, is_cuda: bool, *, is_fwd: bool) -> None:
        if token is None:
            return
        if is_cuda:
            s_ev, e_ev = token
            e_ev.record()
            if is_fwd:
                self._hook_fwd_cuda_events.append((s_ev, e_ev))
            else:
                self._hook_bwd_cuda_events.append((s_ev, e_ev))
        else:
            dt_ms = (time.perf_counter() - float(token)) * 1000.0
            if is_fwd:
                self._hook_fwd_cpu_ms += dt_ms
            else:
                self._hook_bwd_cpu_ms += dt_ms

    def _reset_hook_timers(self) -> None:
        for s_ev, e_ev in self._hook_fwd_cuda_events:
            self._recorder._event_pool.append(s_ev)
            self._recorder._event_pool.append(e_ev)
        self._hook_fwd_cuda_events.clear()
        for s_ev, e_ev in self._hook_bwd_cuda_events:
            self._recorder._event_pool.append(s_ev)
            self._recorder._event_pool.append(e_ev)
        self._hook_bwd_cuda_events.clear()
        self._hook_fwd_cpu_ms = 0.0
        self._hook_bwd_cpu_ms = 0.0

    def _finalize_step_timings(
        self,
        rec: StepTimingRecorder,
        step_id: int,
    ) -> dict[str, float]:
        """Hand hook + phase events to StepTimingRecorder for lazy zero-sync resolution."""
        if self._hook_fwd_cpu_ms != 0.0:
            rec.add_ms("hook_fwd_ms", self._hook_fwd_cpu_ms)
            self._hook_fwd_cpu_ms = 0.0
        if self._hook_bwd_cpu_ms != 0.0:
            rec.add_ms("hook_bwd_ms", self._hook_bwd_cpu_ms)
            self._hook_bwd_cpu_ms = 0.0
        if self._hook_fwd_cuda_events:
            rec.add_cuda_intervals("hook_fwd_ms", self._hook_fwd_cuda_events)
            self._hook_fwd_cuda_events.clear()
        if self._hook_bwd_cuda_events:
            rec.add_cuda_intervals("hook_bwd_ms", self._hook_bwd_cuda_events)
            self._hook_bwd_cuda_events.clear()

        def _on_resolve(d: dict[str, float]) -> None:
            fwd_ms = float(dict.__getitem__(d, "hook_fwd_ms"))
            bwd_ms = float(dict.__getitem__(d, "hook_bwd_ms"))
            hook_total = fwd_ms + bwd_ms
            dict.__setitem__(d, "stats_ms", float(dict.__getitem__(d, "stats_ms")) + hook_total)
            self._last_hook_fwd_ms = fwd_ms
            self._last_hook_bwd_ms = bwd_ms
            self._last_hook_ms = hook_total
            if step_id == self._step_count and (self.profile_timings or not self._is_cuda):
                self._update_post_sync_kfac_stats()

        timings = rec.collect(
            keys=("stats_ms", "decomp_ms", "apply_ms", "hook_fwd_ms", "hook_bwd_ms"),
            lazy=True,
            on_resolve=_on_resolve,
        )
        self.last_step_timings = timings
        self._pending_timing_dict = timings if isinstance(timings, DeferredTimingDict) else None
        return timings

    def _acquire_hook_scratch(
        self,
        entry: _LayerEntry,
        slot_idx: int,
        s_eff: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return pre-allocated (idx_buf, bits_buf, omega_buf) slices for micro-step `slot_idx`."""
        while len(entry.idx_pool) <= slot_idx:
            entry.idx_pool.append(
                torch.empty((self.subblock_size,), device=device, dtype=torch.int64)
            )
            entry.bits_pool.append(
                torch.empty((self.subblock_size, self.sketch_rank), device=device, dtype=torch.int8)
            )
            entry.omega_pool.append(
                torch.empty(
                    (self.subblock_size, self.sketch_rank), device=device, dtype=entry.state_dtype
                )
            )
        return (
            entry.idx_pool[slot_idx][:s_eff],
            entry.bits_pool[slot_idx][:s_eff],
            entry.omega_pool[slot_idx][:s_eff],
        )

    def _attach_hooks(self) -> None:
        for entry in self._layers:
            fwd_hook = self._make_forward_pre_hook(entry)
            bwd_hook = self._make_backward_hook(entry)
            self._hook_handles.append(entry.module.register_forward_pre_hook(fwd_hook))
            self._hook_handles.append(entry.module.register_full_backward_hook(bwd_hook))

    def _make_forward_pre_hook(self, entry: _LayerEntry):
        @torch.compiler.disable
        def _forward_pre_hook(module: nn.Module, inputs: tuple[Any, ...]) -> None:
            if not self._hooks_enabled or not module.training or not torch.is_grad_enabled():
                return
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            inp = inputs[0]
            is_cuda = inp.is_cuda
            tok = self._begin_hook_timer(is_cuda)
            try:
                with torch.no_grad():
                    X_2d = inp.detach().reshape(-1, entry.d_in)
                    n_tok = int(X_2d.shape[0])
                    if n_tok == 0:
                        return
                    if self.decomp_mode == "it_cancels":
                        if not (entry.warm_A_done and entry.warm_B_done):
                            # Exact full-rank warm start until both A and B observe their first
                            # non-zero factor (handles Step-1 zero backprop under --lm-head-zero-init
                            # with zero extra VRAM and zero steady-state overhead once warmed).
                            _compute_full_gram_into_(
                                X_2d,
                                1.0 / float(n_tok),
                                entry.bucket_A.S[entry.slot_A],
                                accumulate=(entry.micro_A > 0),
                            )
                            entry.fwd_stack.append(("warm", n_tok))
                            entry.micro_A += 1
                            entry.used_warm_hook = True
                            return
                        assert entry.bucket_A.Z_buf is not None
                        s_eff = min(self.subblock_size, n_tok)
                        if self._is_single_cuda and entry.state_dtype == torch.float32:
                            cache_key = (entry.micro_A, n_tok)
                            cached = self._hook_batch_cache.get(cache_key)
                            if cached is None:
                                pool_slot = len(self._hook_batch_cache)
                                while len(self._hook_batch_pool) <= pool_slot:
                                    self._hook_batch_pool.append(
                                        (
                                            torch.empty(
                                                (len(self._layers), self.subblock_size),
                                                device=X_2d.device,
                                                dtype=torch.int64,
                                            ),
                                            torch.empty(
                                                (
                                                    len(self._layers),
                                                    self.subblock_size,
                                                    self.sketch_rank,
                                                ),
                                                device=X_2d.device,
                                                dtype=torch.float32,
                                            ),
                                        )
                                    )
                                idx_all, om_all = self._hook_batch_pool[pool_slot]
                                self._hook_rng_counter += 1
                                base_seed = int(self.seed) if self.seed is not None else 20260420
                                rank_off = dist.get_rank() * 1_000_003 if dist.is_initialized() else 0
                                batch_seed = (
                                    base_seed + rank_off + self._hook_rng_counter * 1009
                                ) & 0x7FFF_FFFF
                                fused_kfac_gen_idx_omega_batch_(
                                    idx_all,
                                    om_all,
                                    seed=batch_seed,
                                    n_tok=n_tok,
                                    s_eff=s_eff,
                                    has_idx=(n_tok > s_eff),
                                )
                                if self.sketch_mode == "ortho" and s_eff >= self.sketch_rank:
                                    if s_eff == self.subblock_size:
                                        orthogonalize_sketch_columns_(
                                            om_all,
                                            scale=math.sqrt(float(s_eff)),
                                        )
                                    else:
                                        om_sub = om_all[:, :s_eff, :].contiguous()
                                        orthogonalize_sketch_columns_(
                                            om_sub,
                                            scale=math.sqrt(float(s_eff)),
                                        )
                                        om_all[:, :s_eff, :].copy_(om_sub)
                                cached = (idx_all, om_all)
                                self._hook_batch_cache[cache_key] = cached
                            idx_all, om_all = cached
                            idx: torch.Tensor | None = (
                                idx_all[entry.layer_idx, :s_eff] if n_tok > s_eff else None
                            )
                            omega_buf = om_all[entry.layer_idx, :s_eff]
                        else:
                            gen = self._get_generator(X_2d.device)
                            idx_buf, bits_buf, omega_buf = self._acquire_hook_scratch(
                                entry, entry.micro_A, s_eff, X_2d.device
                            )
                            if n_tok > s_eff:
                                torch.randint(0, n_tok, (s_eff,), out=idx_buf, generator=gen)
                                idx = idx_buf
                            else:
                                idx = None
                            torch.randint(
                                0, 2, (s_eff, self.sketch_rank), out=bits_buf, generator=gen
                            )
                            omega_buf.copy_(bits_buf).mul_(2.0).sub_(1.0)
                            if self.sketch_mode == "ortho" and s_eff >= self.sketch_rank:
                                orthogonalize_sketch_columns_(
                                    omega_buf.unsqueeze(0),
                                    scale=math.sqrt(float(s_eff)),
                                )
                        scale_a = 1.0 / math.sqrt(float(self.sketch_rank) * float(s_eff))
                        if self.exact_cov_tracking:
                            assert entry.bucket_A.batch_cov is not None
                            X_sub = X_2d.index_select(0, idx) if idx is not None else X_2d
                            _compute_full_gram_into_(
                                X_sub,
                                1.0 / float(s_eff),
                                entry.bucket_A.batch_cov[entry.slot_A],
                                accumulate=(entry.micro_A > 0),
                            )
                            _compute_sketch_into_(
                                X_sub,
                                omega_buf,
                                scale_a,
                                entry.bucket_A.Z_buf[entry.slot_A],
                                accumulate=(entry.micro_A > 0),
                            )
                        else:
                            fused_kfac_indexed_sketch_mm_(
                                X_2d,
                                idx,
                                omega_buf,
                                entry.bucket_A.Z_buf[entry.slot_A],
                                scale=scale_a,
                                accumulate=(entry.micro_A > 0),
                            )
                        entry.fwd_stack.append((idx, omega_buf, n_tok, s_eff))
                        entry.micro_A += 1
                    else:
                        assert entry.bucket_A.batch_cov is not None
                        _compute_full_gram_into_(
                            X_2d,
                            1.0 / float(n_tok),
                            entry.bucket_A.batch_cov[entry.slot_A],
                            accumulate=(entry.micro_A > 0),
                        )
                        entry.fwd_stack.append(n_tok)
                        entry.micro_A += 1
            finally:
                self._end_hook_timer(tok, is_cuda, is_fwd=True)

        return _forward_pre_hook

    def _make_backward_hook(self, entry: _LayerEntry):
        @torch.compiler.disable
        def _full_backward_hook(
            module: nn.Module,
            grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            if not self._hooks_enabled or not module.training:
                return
            if not grad_output or grad_output[0] is None:
                return
            if not entry.fwd_stack:
                return
            grad_out = grad_output[0]
            is_cuda = grad_out.is_cuda
            tok = self._begin_hook_timer(is_cuda)
            try:
                with torch.no_grad():
                    D_2d = grad_out.detach().reshape(-1, entry.d_out)
                    n_tok = int(D_2d.shape[0])
                    if n_tok == 0:
                        entry.fwd_stack.pop()
                        return
                    if self.decomp_mode == "it_cancels":
                        tok_info = entry.fwd_stack.pop()
                        if isinstance(tok_info, tuple) and len(tok_info) == 2 and tok_info[0] == "warm":
                            scale_b = float(n_tok) * (float(self.grad_accum) ** 2)
                            _compute_full_gram_into_(
                                D_2d,
                                scale_b,
                                entry.bucket_B.S[entry.slot_B],
                                accumulate=(entry.micro_B > 0),
                            )
                            entry.micro_B += 1
                            return
                        assert entry.bucket_B.Z_buf is not None
                        idx, omega, _n_tok_fwd, s_eff = tok_info
                        if self.exact_cov_tracking:
                            assert entry.bucket_B.batch_cov is not None
                            D_sub = D_2d.index_select(0, idx) if idx is not None else D_2d
                            if idx is not None:
                                # Scale fresh gathered copy to per-token grad magnitude (prevents FP32 subnormal underflow on large N_tok)
                                D_sub.mul_(float(n_tok))
                                scale_b_cov = (float(self.grad_accum) ** 2) / float(s_eff)
                                scale_b_z = float(self.grad_accum) / math.sqrt(
                                    float(self.sketch_rank) * float(s_eff)
                                )
                            else:
                                scale_b_cov = float(n_tok) * (float(self.grad_accum) ** 2)
                                scale_b_z = (float(n_tok) * float(self.grad_accum)) / math.sqrt(
                                    float(self.sketch_rank) * float(s_eff)
                                )
                            _compute_full_gram_into_(
                                D_sub,
                                scale_b_cov,
                                entry.bucket_B.batch_cov[entry.slot_B],
                                accumulate=(entry.micro_B > 0),
                            )
                            _compute_sketch_into_(
                                D_sub,
                                omega,
                                scale_b_z,
                                entry.bucket_B.Z_buf[entry.slot_B],
                                accumulate=(entry.micro_B > 0),
                            )
                        else:
                            scale_b = (float(n_tok) * float(self.grad_accum)) / math.sqrt(
                                float(self.sketch_rank) * float(s_eff)
                            )
                            fused_kfac_indexed_sketch_mm_(
                                D_2d,
                                idx,
                                omega,
                                entry.bucket_B.Z_buf[entry.slot_B],
                                scale=scale_b,
                                accumulate=(entry.micro_B > 0),
                            )
                        entry.micro_B += 1
                    else:
                        assert entry.bucket_B.batch_cov is not None
                        _n_tok_fwd = entry.fwd_stack.pop()
                        scale_b = float(n_tok) * (float(self.grad_accum) ** 2)
                        _compute_full_gram_into_(
                            D_2d,
                            scale_b,
                            entry.bucket_B.batch_cov[entry.slot_B],
                            accumulate=(entry.micro_B > 0),
                        )
                        entry.micro_B += 1
            finally:
                self._end_hook_timer(tok, is_cuda, is_fwd=False)

        return _full_backward_hook

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear parameter gradients AND flush any stale pending hook state / timers."""
        super().zero_grad(set_to_none=set_to_none)
        for entry in self._layers:
            if self.decomp_mode == "it_cancels" and entry.used_warm_hook:
                if entry.micro_A > 0 and not entry.warm_A_done:
                    entry.bucket_A.S[entry.slot_A].zero_()
                if entry.micro_B > 0 and not entry.warm_B_done:
                    entry.bucket_B.S[entry.slot_B].zero_()
                entry.used_warm_hook = False
            entry.clear_pending()
        self._hook_batch_cache.clear()
        self._reset_hook_timers()

    @property
    def num_hooks(self) -> int:
        return len(self._hook_handles)

    @property
    def buckets(self) -> dict[tuple[torch.device, torch.dtype, int], _FactorBucket]:
        return self._buckets

    def get_layer_factors(self, module_or_idx: nn.Module | int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return views of the tracked FP32/FP64 covariances `(A_t, B_t)` for an owned layer."""
        if isinstance(module_or_idx, int):
            entry = self._layers[module_or_idx]
        else:
            matches = [e for e in self._layers if e.module is module_or_idx]
            if not matches:
                raise KeyError(f"Module {module_or_idx!r} is not owned by this KFACOptimizer")
            entry = matches[0]
        return (
            entry.bucket_A.S[entry.slot_A],
            entry.bucket_B.S[entry.slot_B],
        )

    def close(self) -> None:
        """Remove all forward/backward hook handles and clear any buffered hook state."""
        self._hooks_enabled = False
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        for entry in self._layers:
            entry.clear_pending()
            entry.idx_pool.clear()
            entry.bits_pool.clear()
            entry.omega_pool.clear()
        self._hook_fwd_cuda_events.clear()
        self._hook_bwd_cuda_events.clear()
        self._hook_batch_cache.clear()
        self._hook_batch_pool.clear()
        self._pending_timing_dict = None
        self._pending_pi_tensor = None
        self._hook_fwd_cpu_ms = 0.0
        self._hook_bwd_cpu_ms = 0.0

    def __enter__(self) -> "KFACOptimizer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _effective_kl_clip(self, group: dict[str, Any]) -> float:
        kl_clip = float(group["kl_clip"])
        if self.kl_clip_schedule == "cosine":
            lr = float(group["lr"])
            base_lr = float(group.get("base_lr", lr))
            if base_lr > 0.0:
                ratio = lr / base_lr
                return max(kl_clip * (ratio * ratio), 1e-30)
        return kl_clip

    def _refresh_param_ptrs_if_needed(self, mb: _MatrixBucket) -> None:
        cur_ptrs = tuple(p.data_ptr() for p in mb.params)
        if cur_ptrs != mb.param_ptrs_tuple:
            mb.param_ptrs_tuple = cur_ptrs
            mb.param_ptrs.copy_(torch.tensor(cur_ptrs, dtype=torch.int64, device=mb.device))

    def _populate_mb_scalars(
        self,
        mb: _MatrixBucket,
        *,
        t: int,
        s_ema: float,
        inv_bc2_nor: float = 1.0,
    ) -> None:
        group = self.param_groups[mb.group_idx]
        lr = float(group["lr"])
        beta1 = float(group["beta1"])
        wd = float(group["weight_decay"])
        kl_clip = self._effective_kl_clip(group)
        eps = float(group["eps"])
        bias_corr = 1.0 - (beta1**t)
        wd_factor = (1.0 - lr * wd) if (wd != 0.0 and lr > 0.0) else 1.0
        if self.precond_momentum and self.update_norm_mode == "rms":
            # RMS normalization already absorbs 1/bias_corr on M; step magnitude is lr * target_rms
            step_size = -lr if lr > 0.0 else 0.0
        else:
            step_size = (-lr / bias_corr) if lr > 0.0 else 0.0
        s = mb.scalars_cpu[mb.h2d_slot & 63]
        mb.h2d_slot += 1
        s[0] = lr
        s[1] = beta1
        s[2] = wd_factor
        s[3] = kl_clip
        s[4] = s_ema
        s[5] = step_size
        s[6] = eps
        s[7] = self.max_update_rms
        s[8] = inv_bc2_nor
        s[9] = self.target_rms
        mb.scalars_buf.copy_(s, non_blocking=(mb.device.type == "cuda"))

    def _compute_batched_damping(self, *, center_scale: float) -> None:
        """Vectorized per-matrix-bucket damping calculation (zero per-layer Python loop!)."""
        pi_vals: list[torch.Tensor] = []
        for mb in self._matrix_buckets:
            group = self.param_groups[mb.group_idx]
            eps = float(group["eps"])
            A_sl = mb.bucket_A.S[mb.slice_A]
            B_sl = mb.bucket_B.S[mb.slice_B]
            tr_a = torch.diagonal(A_sl, dim1=-2, dim2=-1).sum(dim=-1) / float(mb.d_in)
            tr_b = torch.diagonal(B_sl, dim1=-2, dim2=-1).sum(dim=-1) / float(mb.d_out)
            raw_pi = torch.sqrt((tr_a.clamp_min(0.0) + eps) / (tr_b.clamp_min(0.0) + eps))
            pi_vals.append(raw_pi.detach())

            if self.damping_mode == "relative":
                zero_tol = max(self.eps_damp, 1e-30)
                gamma_a = torch.where(
                    tr_a > zero_tol,
                    self.rel_damping * tr_a.clamp_min(0.0) + self.eps_damp,
                    torch.ones_like(tr_a),
                )
                gamma_b = torch.where(
                    tr_b > zero_tol,
                    self.rel_damping * tr_b.clamp_min(0.0) + self.eps_damp,
                    torch.ones_like(tr_b),
                )
            else:
                pi_clamped = raw_pi.clamp(min=self.damping_pi_min, max=self.damping_pi_max)
                sqrt_g = math.sqrt(float(group["damping"]))
                gamma_a = torch.where(tr_a > 1e-30, sqrt_g * pi_clamped, torch.ones_like(tr_a))
                gamma_b = torch.where(tr_b > 1e-30, sqrt_g / pi_clamped, torch.ones_like(tr_b))

            if center_scale != 1.0:
                gamma_a = gamma_a * center_scale
                gamma_b = gamma_b * center_scale

            mb.bucket_A.damping_buf[mb.slice_A].copy_(gamma_a)
            mb.bucket_B.damping_buf[mb.slice_B].copy_(gamma_b)

        if pi_vals:
            self._pending_pi_tensor = torch.cat(pi_vals, dim=0)

    @torch.no_grad()
    def _materialize_bucket_q_bf16_(self, bucket: _FactorBucket) -> None:
        """Materialize symmetric Q_bf16 = c0*I + sum_j w_j P_j^T P_j directly into bucket.Q_bf16."""
        if bucket.Q_bf16 is None or bucket.P_bf16 is None or bucket.P is None:
            return
        _, weights, c0 = self._get_poles(bucket.device, bucket.dtype)
        materialize_poles(
            bucket.P,
            weights,
            c0,
            use_bf16_bmm=True,
            P_bf16=bucket.P_bf16,
            out_dtype=torch.bfloat16,
            out=bucket.Q_bf16,
        )

    @torch.no_grad()
    def _refresh_fractional_buckets_(self, *, materialize_q: bool = False) -> None:
        """Refresh fractional-power rational Cholesky factors P_j = chol((S+gamma I)/s0 + sigma_j I)^{-1}."""
        buckets = list(self._buckets.values())
        if not buckets:
            return
        m_norms: list[torch.Tensor] = []
        sigmas_list: list[torch.Tensor] = []
        for bucket in buckets:
            assert (
                bucket.P is not None
                and bucket.s0 is not None
                and bucket.s0_neg_alpha is not None
            )
            symmetrize_inplace_(bucket.S)
            m0 = bucket.S.clone()
            m0.diagonal(dim1=-2, dim2=-1).add_(bucket.damping_buf.unsqueeze(-1))
            s0 = estimate_max_eigenvalue(m0).clamp_min(1e-12)
            bucket.s0.copy_(s0)
            bucket.s0_neg_alpha.copy_(s0.pow(-self._alpha))
            m_norms.append(m0 / s0[:, None, None])
            sigmas, _, _ = self._get_poles(bucket.device, bucket.dtype)
            sigmas_list.append(sigmas)

        can_par = (
            len(buckets) > 1
            and self._is_single_cuda
            and not torch.cuda.is_current_stream_capturing()
        )
        if can_par:
            while len(self._refresh_streams) < len(buckets):
                self._refresh_streams.append(torch.cuda.Stream(device=self._single_device))
            main_stream = torch.cuda.current_stream(device=self._single_device)
            ev_start = torch.cuda.Event()
            ev_start.record(main_stream)
            done_events: list[torch.cuda.Event] = []
            for st, bucket, m_norm, sigmas in zip(self._refresh_streams, buckets, m_norms, sigmas_list):
                st.wait_event(ev_start)
                with torch.cuda.stream(st):
                    assert bucket.P is not None
                    batched_cholesky_inv_refresh(
                        m_norm,
                        shifts=sigmas,
                        jitter=self.jitter,
                        max_tries=self.max_chol_tries,
                        out=bucket.P,
                        out_bf16=bucket.P_bf16,
                        already_sym=True,
                    )
                    if materialize_q:
                        self._materialize_bucket_q_bf16_(bucket)
                    ev = torch.cuda.Event()
                    ev.record(st)
                    done_events.append(ev)
            for ev in done_events:
                main_stream.wait_event(ev)
            return

        for bucket, m_norm, sigmas in zip(buckets, m_norms, sigmas_list):
            assert bucket.P is not None
            batched_cholesky_inv_refresh(
                m_norm,
                shifts=sigmas,
                jitter=self.jitter,
                max_tries=self.max_chol_tries,
                out=bucket.P,
                out_bf16=bucket.P_bf16,
                already_sym=True,
            )
            if materialize_q:
                self._materialize_bucket_q_bf16_(bucket)

    def _run_steady_stats(self, beta2: float) -> None:
        if self.exact_cov_tracking:
            for bucket in self._buckets.values():
                assert bucket.batch_cov is not None
                bucket.S.mul_(beta2).add_(bucket.batch_cov, alpha=1.0 - beta2)
            return
        for bucket in self._buckets.values():
            assert bucket.Z_buf is not None
            fused_sym_rank4_ema_(bucket.S, bucket.Z_buf, beta=beta2, alpha=1.0 - beta2)

    def _run_steady_decomp(self) -> None:
        assert self._step_kfac_buf is not None
        if self._is_fractional_power:
            gamma_dt_t = self._step_kfac_buf[1]
            for bucket in self._buckets.values():
                assert (
                    bucket.P is not None
                    and bucket.Z_buf is not None
                    and bucket.Z_scaled is not None
                    and bucket.z_scale_buf is not None
                    and bucket.s0 is not None
                )
                torch.div(gamma_dt_t, bucket.s0, out=bucket.z_scale_buf.view(-1))
                bucket.z_scale_buf.sqrt_()
                torch.mul(bucket.Z_buf, bucket.z_scale_buf, out=bucket.Z_scaled)
                batched_cholesky_inv_rankk_update_(
                    bucket.P, bucket.Z_scaled, out_bf16=bucket.P_bf16
                )
            return

        assert self._sqrt_gamma_buf is not None
        for bucket in self._buckets.values():
            assert (
                bucket.P is not None
                and bucket.Aw is not None
                and bucket.Z_buf is not None
                and bucket.Z_scaled is not None
            )
            torch.mul(bucket.Z_buf, self._sqrt_gamma_buf, out=bucket.Z_scaled)
            batched_doublesided_sym_rankk_update_(
                bucket.P,
                bucket.Aw,
                bucket.Z_scaled,
                symmetrize=True,
            )

    def _apply_mb_upgraded_(
        self,
        mb: _MatrixBucket,
        *,
        t: int,
        inv_bc2_nor: float,
        active_mask: list[bool] | None = None,
        is_steady_cuda: bool = False,
    ) -> None:
        """Apply fractional-power / RMS-norm / precond-momentum / cautious / NorMuon update."""
        group = self.param_groups[mb.group_idx]
        beta1 = float(group["beta1"])
        eps = float(group["eps"])

        if self.precond_momentum:
            if active_mask is None:
                mb.M.mul_(beta1).add_(mb.G_buf, alpha=1.0 - beta1)
            else:
                for i, is_act in enumerate(active_mask):
                    if is_act:
                        mb.M[i].mul_(beta1).add_(mb.G_buf[i], alpha=1.0 - beta1)
            src = mb.M
        else:
            src = mb.G_buf

        if self.decomp_mode == "it_cancels" and self._is_fractional_power:
            assert mb.bucket_A.eta_buf is not None and mb.bucket_B.eta_buf is not None
            eta_a = mb.bucket_A.eta_buf[mb.slice_A]
            eta_b = mb.bucket_B.eta_buf[mb.slice_B]
            if (
                mb.src_bf16 is not None
                and mb.Y_bf16 is not None
                and mb.eta_ab_buf is not None
                and mb.bucket_A.Q_bf16 is not None
                and mb.bucket_B.Q_bf16 is not None
            ):
                mb.src_bf16.copy_(src)
                q_a = mb.bucket_A.Q_bf16[mb.slice_A]
                q_b = mb.bucket_B.Q_bf16[mb.slice_B]
                torch.bmm(q_b, mb.src_bf16, out=mb.Y_bf16)
                torch.bmm(mb.Y_bf16, q_a, out_dtype=torch.float32, out=mb.U_buf)
                torch.mul(eta_b, eta_a, out=mb.eta_ab_buf.view(-1))
                mb.U_buf.mul_(mb.eta_ab_buf)
            else:
                assert mb.bucket_A.P is not None and mb.bucket_B.P is not None
                _, weights, c0 = self._get_poles(mb.device, mb.state_dtype)
                P_A = mb.bucket_A.P[mb.slice_A]
                P_B = mb.bucket_B.P[mb.slice_B]
                Y = apply_poles_left(P_B, weights, c0, src, scale=eta_b, use_bf16_bmm=False)
                U_res = apply_poles_right(P_A, weights, c0, Y, scale=eta_a, use_bf16_bmm=False)
                mb.U_buf.copy_(U_res)
        elif self.decomp_mode == "it_cancels":
            assert mb.bucket_A.P is not None and mb.bucket_B.P is not None
            P_A = mb.bucket_A.P[mb.slice_A]
            P_B = mb.bucket_B.P[mb.slice_B]
            torch.bmm(P_B, src, out=mb.tmp_buf)
            torch.bmm(mb.tmp_buf, P_A.mT, out=mb.Gt_buf)
            torch.bmm(P_B.mT, mb.Gt_buf, out=mb.tmp_buf)
            torch.bmm(mb.tmp_buf, P_A, out=mb.U_buf)
            if self.update_norm_mode == "kl":
                assert mb.bucket_A.Aw is not None and mb.bucket_B.Aw is not None
                Aw_A = mb.bucket_A.Aw[mb.slice_A]
                Aw_B = mb.bucket_B.Aw[mb.slice_B]
                torch.bmm(Aw_B, mb.Gt_buf, out=mb.tmp_buf)
                torch.bmm(mb.tmp_buf, Aw_A, out=mb.AwGtAw_buf)
                fused_kfac_inner_prod_phi_(
                    mb.Gt_buf,
                    mb.AwGtAw_buf,
                    mb.partial_buf,
                    mb.phi_buf,
                    mb.scalars_buf,
                    U=mb.U_buf,
                    has_rms_cap=(self.max_update_rms > 0.0),
                )
                lr_t = mb.scalars_buf[0]
                kl_t = mb.scalars_buf[3]
                s_ema_t = mb.scalars_buf[4]
                denom = (mb.phi_buf * (lr_t * lr_t)).clamp_min(1e-30)
                nu = torch.where(
                    lr_t > 0.0,
                    torch.sqrt(kl_t / denom).clamp_max(1.0),
                    torch.ones_like(mb.phi_buf),
                )
                mb.U_buf.mul_((nu * s_ema_t)[:, None, None])
            else:
                mb.U_buf.mul_(mb.scalars_buf[4])
        else:
            assert mb.bucket_A.S_inv is not None and mb.bucket_B.S_inv is not None
            A_inv = mb.bucket_A.S_inv[mb.slice_A]
            B_inv = mb.bucket_B.S_inv[mb.slice_B]
            torch.bmm(B_inv, src, out=mb.tmp_buf)
            torch.bmm(mb.tmp_buf, A_inv, out=mb.U_buf)
            if self.update_norm_mode == "kl":
                A_t = mb.bucket_A.S[mb.slice_A]
                B_t = mb.bucket_B.S[mb.slice_B]
                torch.bmm(B_t, mb.U_buf, out=mb.tmp_buf)
                torch.bmm(mb.tmp_buf, A_t, out=mb.AwGtAw_buf)
                fused_kfac_inner_prod_phi_(
                    mb.U_buf,
                    mb.AwGtAw_buf,
                    mb.partial_buf,
                    mb.phi_buf,
                    mb.scalars_buf,
                    U=mb.U_buf,
                    has_rms_cap=(self.max_update_rms > 0.0),
                )
                lr_t = mb.scalars_buf[0]
                kl_t = mb.scalars_buf[3]
                denom = (mb.phi_buf * (lr_t * lr_t)).clamp_min(1e-30)
                nu = torch.where(
                    lr_t > 0.0,
                    torch.sqrt(kl_t / denom).clamp_max(1.0),
                    torch.ones_like(mb.phi_buf),
                )
                mb.U_buf.mul_(nu[:, None, None])

        if self.update_norm_mode == "rms":
            assert mb.rms_buf is not None
            inv_sqrt_mn = 1.0 / math.sqrt(float(mb.d_out * mb.d_in))
            torch.linalg.vector_norm(mb.U_buf, dim=(1, 2), out=mb.rms_buf)
            mb.rms_buf.mul_(inv_sqrt_mn)
            target_t = mb.scalars_buf[9].to(dtype=mb.state_dtype)
            scale_u = torch.where(
                mb.rms_buf > eps,
                target_t / mb.rms_buf.clamp_min(eps),
                torch.zeros_like(mb.rms_buf),
            )
            mb.U_buf.mul_(scale_u[:, None, None])
            mb.phi_buf.copy_(mb.rms_buf)

        if not self.precond_momentum:
            if active_mask is None:
                mb.M.mul_(beta1).add_(mb.U_buf, alpha=1.0 - beta1)
            else:
                for i, is_act in enumerate(active_mask):
                    if is_act:
                        mb.M[i].mul_(beta1).add_(mb.U_buf[i], alpha=1.0 - beta1)
            if self.normuon_norm:
                mb.U_buf.copy_(mb.M)
                step_dir = mb.U_buf
            else:
                step_dir = mb.M
        else:
            step_dir = mb.U_buf

        if self.normuon_norm:
            assert mb.nor_v is not None and mb.nor_v_cur is not None and mb.nor_scale is not None
            if is_steady_cuda or (active_mask is None and all(s == t - 1 for s in mb.nor_steps)):
                if not is_steady_cuda:
                    mb.nor_steps = [s + 1 for s in mb.nor_steps]
                _apply_normuon_rms_inplace_(
                    step_dir,
                    mb.nor_v,
                    mb.nor_v_cur,
                    mb.nor_scale,
                    mb.scalars_buf[8].to(dtype=mb.state_dtype),
                    beta2=self.normuon_beta2,
                    eps=self.normuon_eps,
                    row_wise=mb.norm_row_wise,
                )
            else:
                act_list = active_mask if active_mask is not None else [True] * len(mb.params)
                _apply_normuon_rms_inplace_(
                    step_dir,
                    mb.nor_v,
                    mb.nor_v_cur,
                    mb.nor_scale,
                    inv_bc2_nor,
                    beta2=self.normuon_beta2,
                    eps=self.normuon_eps,
                    row_wise=mb.norm_row_wise,
                    active_mask=act_list,
                    nor_steps=mb.nor_steps,
                )

        if self.cautious:
            assert mb.cautious_partial_buf is not None and mb.cautious_scales is not None
            fused_cautious_mask_scale_(
                step_dir, mb.G_buf, mb.cautious_partial_buf, mb.cautious_scales
            )

        if active_mask is None:
            _fused_kfac_direct_update_(
                mb.params,
                mb.param_ptrs,
                step_dir,
                mb.scalars_buf,
                all_fp32=mb.all_fp32_params,
                all_bf16=mb.all_bf16_params,
                G=mb.G_buf,
                cautious_scales=mb.cautious_scales,
                cautious=self.cautious,
                cautious_wd=self.cautious_wd,
            )
        else:
            lr = float(group["lr"])
            if lr > 0.0:
                wd = float(group["weight_decay"])
                bias_corr = 1.0 - (beta1**t)
                wd_factor = (1.0 - lr * wd) if wd != 0.0 else 1.0
                step_size = -lr if (self.precond_momentum and self.update_norm_mode == "rms") else (-lr / bias_corr)
                for i, (p, is_act) in enumerate(zip(mb.params, active_mask)):
                    if not is_act:
                        continue
                    u_i = step_dir[i]
                    if self.cautious and mb.cautious_scales is not None:
                        u_i = torch.where(
                            (u_i * mb.G_buf[i]) > 0.0,
                            u_i * mb.cautious_scales[i],
                            torch.zeros_like(u_i),
                        )
                    if p.dtype in (torch.float32, torch.float64):
                        u_p = u_i.to(p.dtype)
                        if wd_factor != 1.0:
                            if self.cautious_wd:
                                p.data.mul_(torch.where((u_p * p.data) > 0.0, wd_factor, 1.0))
                            else:
                                p.data.mul_(wd_factor)
                        p.data.add_(u_p, alpha=step_size)
                    else:
                        p_fp32 = p.data.float()
                        u_f = u_i.float()
                        if wd_factor != 1.0:
                            if self.cautious_wd:
                                p_fp32.mul_(torch.where((u_f * p_fp32) > 0.0, wd_factor, 1.0))
                            else:
                                p_fp32.mul_(wd_factor)
                        p_fp32.add_(u_f, alpha=step_size)
                        p.data.copy_(p_fp32)

    def _run_steady_apply(self) -> None:
        if self._use_upgraded_apply:
            if self._is_fractional_power:
                assert self._step_kfac_buf is not None
                eta_dt_t = self._step_kfac_buf[2]
                for bucket in self._buckets.values():
                    assert bucket.s0_neg_alpha is not None and bucket.eta_buf is not None
                    torch.mul(bucket.s0_neg_alpha, eta_dt_t, out=bucket.eta_buf)
                    if bucket.Q_bf16 is not None:
                        self._materialize_bucket_q_bf16_(bucket)
            for mb in self._matrix_buckets:
                self._apply_mb_upgraded_(mb, t=1, inv_bc2_nor=1.0, active_mask=None, is_steady_cuda=True)
            return

        for mb in self._matrix_buckets:
            assert (
                mb.bucket_A.P is not None
                and mb.bucket_B.P is not None
                and mb.bucket_A.Aw is not None
                and mb.bucket_B.Aw is not None
            )
            P_A = mb.bucket_A.P[mb.slice_A]
            P_B = mb.bucket_B.P[mb.slice_B]
            Aw_A = mb.bucket_A.Aw[mb.slice_A]
            Aw_B = mb.bucket_B.Aw[mb.slice_B]

            torch.bmm(P_B, mb.G_buf, out=mb.tmp_buf)
            torch.bmm(mb.tmp_buf, P_A.mT, out=mb.Gt_buf)
            torch.bmm(P_B.mT, mb.Gt_buf, out=mb.tmp_buf)
            torch.bmm(mb.tmp_buf, P_A, out=mb.U_buf)
            torch.bmm(Aw_B, mb.Gt_buf, out=mb.tmp_buf)
            torch.bmm(mb.tmp_buf, Aw_A, out=mb.AwGtAw_buf)

            fused_kfac_inner_prod_phi_(
                mb.Gt_buf,
                mb.AwGtAw_buf,
                mb.partial_buf,
                mb.phi_buf,
                mb.scalars_buf,
                U=mb.U_buf,
                has_rms_cap=(self.max_update_rms > 0.0),
            )
            fused_kfac_clip_mom_update_(
                mb.params,
                mb.param_ptrs,
                mb.U_buf,
                mb.M,
                mb.phi_buf,
                mb.scalars_buf,
                all_fp32=mb.all_fp32_params,
                all_bf16=mb.all_bf16_params,
                cautious_wd=self.cautious_wd,
            )

    def _update_post_sync_kfac_stats(self) -> None:
        """Compute med_nu, clip_frac, and pending med_pi AFTER stream sync (zero extra sync!)."""
        if self._pending_pi_tensor is not None:
            self._last_kfac_stats["med_pi"] = float(self._pending_pi_tensor.median().item())
            self._pending_pi_tensor = None
        if self.update_norm_mode == "rms":
            nu_chunks: list[torch.Tensor] = []
            for mb in self._matrix_buckets:
                eps = float(self.param_groups[mb.group_idx]["eps"])
                nu_eff = torch.where(
                    mb.phi_buf > eps,
                    self.target_rms / mb.phi_buf.clamp_min(eps),
                    torch.zeros_like(mb.phi_buf),
                )
                nu_chunks.append(nu_eff)
            if nu_chunks:
                all_nu = torch.cat(nu_chunks, dim=0)
                self._last_kfac_stats["med_nu"] = float(all_nu.median().item())
                self._last_kfac_stats["clip_frac"] = float((all_nu > 0.0).float().mean().item())
            return
        if self.update_norm_mode == "none":
            self._last_kfac_stats["med_nu"] = 1.0
            self._last_kfac_stats["clip_frac"] = 0.0
            return
        nu_chunks = []
        for mb in self._matrix_buckets:
            group = self.param_groups[mb.group_idx]
            lr = float(group["lr"])
            if lr > 0.0:
                kl_clip = self._effective_kl_clip(group)
                denom = (mb.phi_buf * (lr * lr)).clamp_min(1e-30)
                nu = torch.sqrt(kl_clip / denom).clamp_max(1.0)
                nu_chunks.append(nu)
            else:
                nu_chunks.append(torch.ones_like(mb.phi_buf))
        if nu_chunks:
            all_nu = torch.cat(nu_chunks, dim=0)
            self._last_kfac_stats["med_nu"] = float(all_nu.median().item())
            self._last_kfac_stats["clip_frac"] = float((all_nu < 1.0 - 1e-6).float().mean().item())

    @torch.no_grad()
    def step(self, closure: Any = None) -> dict[str, float]:
        """Perform one K-FAC optimization step and return granular phase timings (ms)."""
        if closure is not None:
            with torch.enable_grad():
                closure()

        if not self._layers:
            self._pending_timing_dict = None
            self.last_hook_fwd_ms = 0.0
            self.last_hook_bwd_ms = 0.0
            self.last_hook_ms = 0.0
            self.last_step_timings = {
                "stats_ms": 0.0,
                "decomp_ms": 0.0,
                "apply_ms": 0.0,
                "hook_fwd_ms": 0.0,
                "hook_bwd_ms": 0.0,
            }
            return dict(self.last_step_timings)

        # Guard against grad=None no-op step corrupting _step_count, _dt, and S (bug #48-2b)
        all_grads = [p.grad for p in self._all_params]
        if not any(g is not None for g in all_grads):
            for entry in self._layers:
                entry.clear_pending()
            self._hook_batch_cache.clear()
            self._reset_hook_timers()
            self._pending_timing_dict = None
            self.last_hook_fwd_ms = 0.0
            self.last_hook_bwd_ms = 0.0
            self.last_hook_ms = 0.0
            self.last_step_timings = {
                "stats_ms": 0.0,
                "decomp_ms": 0.0,
                "apply_ms": 0.0,
                "hook_fwd_ms": 0.0,
                "hook_bwd_ms": 0.0,
            }
            return dict(self.last_step_timings)

        beta2_set = {float(g["beta2"]) for g in self.param_groups}
        single_beta2 = len(beta2_set) == 1
        beta2 = float(self.param_groups[0]["beta2"])

        self._step_count += 1
        t = self._step_count

        rec = self._recorder
        rec.configure(use_cuda=self._is_cuda, enabled=self.profile_timings)
        rec.reset()

        all_grads_present = all(g is not None for g in all_grads)
        all_hooks_single = all(e.micro_A == 1 and e.micro_B == 1 for e in self._layers)
        is_refresh = (t == 1) or ((t - 1) % self.refresh_freq == 0)
        needs_replicated_sync = (
            self.replicated_distributed and dist.is_initialized() and dist.get_world_size() > 1
        )

        # ------------------------------------------------------------------
        # Fast steady-state CUDA path for `kfac_fast` / `sqrt_kfac` (with 3-phase CUDA Graphs)
        # ------------------------------------------------------------------
        uniform_nor_steps = (not self.normuon_norm) or all(
            all(s == t - 1 for s in mb.nor_steps) for mb in self._matrix_buckets
        )
        inv_bc2_nor = (
            1.0 / (1.0 - (self.normuon_beta2**t)) if self.normuon_norm else 1.0
        )
        can_steady_fast = (
            self.decomp_mode == "it_cancels"
            and self._is_single_cuda
            and self._all_layers_warmed
            and t > 1
            and not is_refresh
            and not needs_replicated_sync
            and single_beta2
            and all_grads_present
            and all_hooks_single
            and uniform_nor_steps
            and all(
                mb.state_dtype == torch.float32
                and (mb.all_fp32_params or mb.all_bf16_params)
                and all(p.is_contiguous() for p in mb.params)
                for mb in self._matrix_buckets
            )
        )

        if can_steady_fast:
            for entry in self._layers:
                entry.clear_pending()
            self._hook_batch_cache.clear()

            self._dt += 1
            gamma_dt = (1.0 - beta2) * (beta2 ** (-self._dt))
            eta_dt = beta2 ** (-self._alpha * self._dt)
            assert self._step_kfac_buf is not None and self._step_kfac_cpu is not None
            g_slot = self._step_kfac_cpu[self._gamma_slot & 63]
            self._gamma_slot += 1
            g_slot[0] = math.sqrt(gamma_dt)
            g_slot[1] = gamma_dt
            g_slot[2] = eta_dt
            self._step_kfac_buf.copy_(g_slot, non_blocking=True)

            s_ema = beta2 ** (-2.0 * self._dt)
            for mb in self._matrix_buckets:
                self._populate_mb_scalars(mb, t=t, s_ema=s_ema, inv_bc2_nor=inv_bc2_nor)

            cur_ptrs = tuple(p.data_ptr() for p in self._all_params)
            if cur_ptrs != self._all_param_ptrs_tuple:
                self._all_param_ptrs_tuple = cur_ptrs
                for mb in self._matrix_buckets:
                    self._refresh_param_ptrs_if_needed(mb)
                self._steady_graphs = None
                self._steady_graph_meta = None

            graph_meta = (
                beta2,
                self.power,
                self.exact_cov_tracking,
                self.cautious,
                self.cautious_wd,
                self.update_norm_mode,
                self.precond_momentum,
                self.normuon_norm,
                self.normuon_beta2,
                self.normuon_eps,
                self.normuon_axis,
                self.use_bf16_apply,
                bool(torch.backends.cuda.matmul.allow_tf32),
                cur_ptrs,
            )
            g_detached = [g.detach() for g in all_grads if g is not None]

            if self.use_cudagraph and self._steady_warmup_done:
                if self._steady_graphs is None or self._steady_graph_meta != graph_meta:
                    g_stats = torch.cuda.CUDAGraph()
                    g_decomp = torch.cuda.CUDAGraph()
                    g_apply = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_stats):
                        self._run_steady_stats(beta2)
                    with torch.cuda.graph(g_decomp):
                        self._run_steady_decomp()
                    with torch.cuda.graph(g_apply):
                        self._run_steady_apply()
                    self._steady_graphs = (g_stats, g_decomp, g_apply)
                    self._steady_graph_meta = graph_meta

                g_stats, g_decomp, g_apply = self._steady_graphs
                with rec.record("stats_ms"):
                    g_stats.replay()
                with rec.record("decomp_ms"):
                    g_decomp.replay()
                with rec.record("apply_ms"):
                    torch._foreach_copy_(self._all_G_views, g_detached)
                    g_apply.replay()
            else:
                with rec.record("stats_ms"):
                    self._run_steady_stats(beta2)
                with rec.record("decomp_ms"):
                    self._run_steady_decomp()
                with rec.record("apply_ms"):
                    torch._foreach_copy_(self._all_G_views, g_detached)
                    self._run_steady_apply()
                self._steady_warmup_done = True

            if self.normuon_norm:
                for mb in self._matrix_buckets:
                    mb.nor_steps = [s + 1 for s in mb.nor_steps]
            return self._finalize_step_timings(rec, t)

        # ------------------------------------------------------------------
        # General Phase 1: stats_ms — finalize hook buffers, sync if replicated, EMA
        # ------------------------------------------------------------------
        just_warmed = False
        any_warm_hook = False
        with rec.record("stats_ms"):
            self._hook_batch_cache.clear()
            if self.decomp_mode == "it_cancels":
                all_warm_hook = all(e.used_warm_hook for e in self._layers)
                any_warm_hook = all_warm_hook or any(e.used_warm_hook for e in self._layers)
                if all_warm_hook:
                    for entry in self._layers:
                        if entry.micro_A == 0:
                            entry.bucket_A.S[entry.slot_A].zero_()
                        elif entry.micro_A > 1:
                            entry.bucket_A.S[entry.slot_A].mul_(1.0 / float(entry.micro_A))
                        if entry.micro_B == 0:
                            entry.bucket_B.S[entry.slot_B].zero_()
                        elif entry.micro_B > 1:
                            entry.bucket_B.S[entry.slot_B].mul_(1.0 / float(entry.micro_B))
                        entry.used_warm_hook = False
                        entry.clear_pending()
                    if needs_replicated_sync:
                        for bucket in self._buckets.values():
                            dist.all_reduce(bucket.S, op=dist.ReduceOp.AVG)
                elif any_warm_hook:
                    # Mixed step (some layers warming full-rank into S, others updating via Z_buf)
                    warm_entries: list[_LayerEntry] = []
                    sketch_entries: list[_LayerEntry] = []
                    for entry in self._layers:
                        if entry.used_warm_hook:
                            if entry.micro_A == 0:
                                entry.bucket_A.S[entry.slot_A].zero_()
                            elif entry.micro_A > 1:
                                entry.bucket_A.S[entry.slot_A].mul_(1.0 / float(entry.micro_A))
                            if entry.micro_B == 0:
                                entry.bucket_B.S[entry.slot_B].zero_()
                            elif entry.micro_B > 1:
                                entry.bucket_B.S[entry.slot_B].mul_(1.0 / float(entry.micro_B))
                            entry.used_warm_hook = False
                            warm_entries.append(entry)
                        else:
                            assert (
                                entry.bucket_A.Z_buf is not None
                                and entry.bucket_B.Z_buf is not None
                            )
                            if entry.micro_A == 0:
                                entry.bucket_A.Z_buf[entry.slot_A].zero_()
                                if self.exact_cov_tracking:
                                    assert entry.bucket_A.batch_cov is not None
                                    entry.bucket_A.batch_cov[entry.slot_A].zero_()
                            elif entry.micro_A > 1:
                                entry.bucket_A.Z_buf[entry.slot_A].mul_(
                                    1.0 / math.sqrt(float(entry.micro_A))
                                )
                                if self.exact_cov_tracking:
                                    assert entry.bucket_A.batch_cov is not None
                                    entry.bucket_A.batch_cov[entry.slot_A].mul_(
                                        1.0 / float(entry.micro_A)
                                    )
                            if entry.micro_B == 0:
                                entry.bucket_B.Z_buf[entry.slot_B].zero_()
                                if self.exact_cov_tracking:
                                    assert entry.bucket_B.batch_cov is not None
                                    entry.bucket_B.batch_cov[entry.slot_B].zero_()
                            elif entry.micro_B > 1:
                                entry.bucket_B.Z_buf[entry.slot_B].mul_(
                                    1.0 / math.sqrt(float(entry.micro_B))
                                )
                                if self.exact_cov_tracking:
                                    assert entry.bucket_B.batch_cov is not None
                                    entry.bucket_B.batch_cov[entry.slot_B].mul_(
                                        1.0 / float(entry.micro_B)
                                    )
                            sketch_entries.append(entry)
                        entry.clear_pending()
                    with no_tf32():
                        for entry in sketch_entries:
                            b2 = float(self.param_groups[entry.group_idx]["beta2"])
                            if self.exact_cov_tracking:
                                assert (
                                    entry.bucket_A.batch_cov is not None
                                    and entry.bucket_B.batch_cov is not None
                                )
                                entry.bucket_A.S[entry.slot_A].mul_(b2).add_(
                                    entry.bucket_A.batch_cov[entry.slot_A], alpha=1.0 - b2
                                )
                                entry.bucket_B.S[entry.slot_B].mul_(b2).add_(
                                    entry.bucket_B.batch_cov[entry.slot_B], alpha=1.0 - b2
                                )
                            else:
                                assert (
                                    entry.bucket_A.Z_buf is not None
                                    and entry.bucket_B.Z_buf is not None
                                )
                                za = entry.bucket_A.Z_buf[entry.slot_A]
                                zb = entry.bucket_B.Z_buf[entry.slot_B]
                                entry.bucket_A.S[entry.slot_A].addmm_(
                                    za, za.t(), beta=b2, alpha=1.0 - b2
                                )
                                entry.bucket_B.S[entry.slot_B].addmm_(
                                    zb, zb.t(), beta=b2, alpha=1.0 - b2
                                )
                    if needs_replicated_sync:
                        for bucket in self._buckets.values():
                            dist.all_reduce(bucket.S, op=dist.ReduceOp.AVG)
                else:
                    for entry in self._layers:
                        assert entry.bucket_A.Z_buf is not None and entry.bucket_B.Z_buf is not None
                        if entry.micro_A == 0:
                            entry.bucket_A.Z_buf[entry.slot_A].zero_()
                            if self.exact_cov_tracking:
                                assert entry.bucket_A.batch_cov is not None
                                entry.bucket_A.batch_cov[entry.slot_A].zero_()
                        elif entry.micro_A > 1:
                            entry.bucket_A.Z_buf[entry.slot_A].mul_(
                                1.0 / math.sqrt(float(entry.micro_A))
                            )
                            if self.exact_cov_tracking:
                                assert entry.bucket_A.batch_cov is not None
                                entry.bucket_A.batch_cov[entry.slot_A].mul_(
                                    1.0 / float(entry.micro_A)
                                )

                        if entry.micro_B == 0:
                            entry.bucket_B.Z_buf[entry.slot_B].zero_()
                            if self.exact_cov_tracking:
                                assert entry.bucket_B.batch_cov is not None
                                entry.bucket_B.batch_cov[entry.slot_B].zero_()
                        elif entry.micro_B > 1:
                            entry.bucket_B.Z_buf[entry.slot_B].mul_(
                                1.0 / math.sqrt(float(entry.micro_B))
                            )
                            if self.exact_cov_tracking:
                                assert entry.bucket_B.batch_cov is not None
                                entry.bucket_B.batch_cov[entry.slot_B].mul_(
                                    1.0 / float(entry.micro_B)
                                )
                        entry.clear_pending()

                    if needs_replicated_sync:
                        ws_scale = math.sqrt(float(dist.get_world_size()))
                        for bucket in self._buckets.values():
                            assert bucket.Z_buf is not None
                            dist.all_reduce(bucket.Z_buf, op=dist.ReduceOp.AVG)
                            bucket.Z_buf.mul_(ws_scale)
                            if self.exact_cov_tracking:
                                assert bucket.batch_cov is not None
                                dist.all_reduce(bucket.batch_cov, op=dist.ReduceOp.AVG)

                    if self.exact_cov_tracking:
                        if single_beta2:
                            for bucket in self._buckets.values():
                                assert bucket.batch_cov is not None
                                bucket.S.mul_(beta2).add_(bucket.batch_cov, alpha=1.0 - beta2)
                        else:
                            for mb in self._matrix_buckets:
                                b2 = float(self.param_groups[mb.group_idx]["beta2"])
                                assert (
                                    mb.bucket_A.batch_cov is not None
                                    and mb.bucket_B.batch_cov is not None
                                )
                                mb.bucket_A.S[mb.slice_A].mul_(b2).add_(
                                    mb.bucket_A.batch_cov[mb.slice_A], alpha=1.0 - b2
                                )
                                mb.bucket_B.S[mb.slice_B].mul_(b2).add_(
                                    mb.bucket_B.batch_cov[mb.slice_B], alpha=1.0 - b2
                                )
                    elif single_beta2:
                        for bucket in self._buckets.values():
                            assert bucket.Z_buf is not None
                            fused_sym_rank4_ema_(
                                bucket.S, bucket.Z_buf, beta=beta2, alpha=1.0 - beta2
                            )
                    else:
                        with no_tf32():
                            for mb in self._matrix_buckets:
                                b2 = float(self.param_groups[mb.group_idx]["beta2"])
                                assert mb.bucket_A.Z_buf is not None and mb.bucket_B.Z_buf is not None
                                za = mb.bucket_A.Z_buf[mb.slice_A]
                                zb = mb.bucket_B.Z_buf[mb.slice_B]
                                mb.bucket_A.S[mb.slice_A].baddbmm_(za, za.mT, beta=b2, alpha=1.0 - b2)
                                mb.bucket_B.S[mb.slice_B].baddbmm_(zb, zb.mT, beta=b2, alpha=1.0 - b2)
            else:
                for entry in self._layers:
                    assert (
                        entry.bucket_A.batch_cov is not None
                        and entry.bucket_B.batch_cov is not None
                    )
                    if entry.micro_A == 0:
                        entry.bucket_A.batch_cov[entry.slot_A].zero_()
                    elif entry.micro_A > 1:
                        entry.bucket_A.batch_cov[entry.slot_A].mul_(1.0 / float(entry.micro_A))

                    if entry.micro_B == 0:
                        entry.bucket_B.batch_cov[entry.slot_B].zero_()
                    elif entry.micro_B > 1:
                        entry.bucket_B.batch_cov[entry.slot_B].mul_(1.0 / float(entry.micro_B))
                    entry.clear_pending()

                if needs_replicated_sync:
                    for bucket in self._buckets.values():
                        assert bucket.batch_cov is not None
                        dist.all_reduce(bucket.batch_cov, op=dist.ReduceOp.AVG)

                if single_beta2 or t == 1:
                    for bucket in self._buckets.values():
                        assert bucket.batch_cov is not None
                        if t == 1:
                            bucket.S.copy_(bucket.batch_cov)
                        else:
                            bucket.S.mul_(beta2).add_(bucket.batch_cov, alpha=1.0 - beta2)
                else:
                    for mb in self._matrix_buckets:
                        b2 = float(self.param_groups[mb.group_idx]["beta2"])
                        assert mb.bucket_A.batch_cov is not None and mb.bucket_B.batch_cov is not None
                        mb.bucket_A.S[mb.slice_A].mul_(b2).add_(
                            mb.bucket_A.batch_cov[mb.slice_A], alpha=1.0 - b2
                        )
                        mb.bucket_B.S[mb.slice_B].mul_(b2).add_(
                            mb.bucket_B.batch_cov[mb.slice_B], alpha=1.0 - b2
                        )

                # For any factor still uninitialized after Step 1 (e.g. B_1 == 0 under
                # --lm-head-zero-init), replace S with the full batch_cov instead of 0.05*batch_cov!
                if t > 1 and not self._all_layers_warmed:
                    for entry in self._layers:
                        assert (
                            entry.bucket_A.batch_cov is not None
                            and entry.bucket_B.batch_cov is not None
                        )
                        if not entry.warm_A_done:
                            entry.bucket_A.S[entry.slot_A].copy_(
                                entry.bucket_A.batch_cov[entry.slot_A]
                            )
                        if not entry.warm_B_done:
                            entry.bucket_B.S[entry.slot_B].copy_(
                                entry.bucket_B.batch_cov[entry.slot_B]
                            )

            # Track first non-zero A/B arrival (runs only on Steps 1-2 until all layers warm up;
            # zero steady-state overhead once self._all_layers_warmed is True).
            if not self._all_layers_warmed:
                warm_thresh = (
                    max(self.eps_damp, 1e-30) if self.damping_mode == "relative" else 1e-30
                )
                tr_by_bucket = {
                    id(b): (b.S.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(b.dim)).tolist()
                    for b in self._buckets.values()
                }
                for entry in self._layers:
                    prev_ready = entry.warm_A_done and entry.warm_B_done
                    if (
                        not entry.warm_A_done
                        and tr_by_bucket[id(entry.bucket_A)][entry.slot_A] > warm_thresh
                    ):
                        entry.warm_A_done = True
                    if (
                        not entry.warm_B_done
                        and tr_by_bucket[id(entry.bucket_B)][entry.slot_B] > warm_thresh
                    ):
                        entry.warm_B_done = True
                    if not prev_ready and (entry.warm_A_done and entry.warm_B_done):
                        just_warmed = True
                self._all_layers_warmed = all(
                    e.warm_A_done and e.warm_B_done for e in self._layers
                )

        # ------------------------------------------------------------------
        # General Phase 2: decomp_ms — exact inversion OR "It Cancels" update
        # ------------------------------------------------------------------
        with rec.record("decomp_ms"):
            if self.decomp_mode == "it_cancels":
                if is_refresh or just_warmed or any_warm_hook:
                    center_scale = (
                        1.0 / (beta2 ** (0.5 * float(self.refresh_freq)))
                        if self.refresh_freq > 1
                        else 1.0
                    )
                    self._compute_batched_damping(center_scale=center_scale)

                    if self._is_fractional_power:
                        self._refresh_fractional_buckets_(materialize_q=False)
                    else:
                        for bucket in self._buckets.values():
                            assert bucket.P is not None and bucket.Aw is not None
                            symmetrize_inplace_(bucket.S)
                            p_new, aw_new = batched_cholesky_inv_and_aw_refresh(
                                bucket.S,
                                bucket.damping_buf,
                                jitter=self.jitter,
                                max_tries=self.max_chol_tries,
                            )
                            # In-place .copy_() preserves static CUDA-graph tensor pointers!
                            bucket.P.copy_(p_new)
                            bucket.Aw.copy_(aw_new)
                    self._dt = 0
                else:
                    self._dt += 1
                    gamma_dt = (1.0 - beta2) * (beta2 ** (-self._dt))
                    if self._is_fractional_power:
                        for bucket in self._buckets.values():
                            assert (
                                bucket.P is not None
                                and bucket.Z_buf is not None
                                and bucket.Z_scaled is not None
                                and bucket.z_scale_buf is not None
                                and bucket.s0 is not None
                            )
                            torch.sqrt(gamma_dt / bucket.s0, out=bucket.z_scale_buf.view(-1))
                            torch.mul(bucket.Z_buf, bucket.z_scale_buf, out=bucket.Z_scaled)
                            batched_cholesky_inv_rankk_update_(
                                bucket.P, bucket.Z_scaled, out_bf16=bucket.P_bf16
                            )
                    else:
                        sqrt_gamma_dt = math.sqrt(gamma_dt)
                        for bucket in self._buckets.values():
                            assert (
                                bucket.P is not None
                                and bucket.Aw is not None
                                and bucket.Z_buf is not None
                                and bucket.Z_scaled is not None
                            )
                            torch.mul(bucket.Z_buf, sqrt_gamma_dt, out=bucket.Z_scaled)
                            batched_doublesided_sym_rankk_update_(
                                bucket.P,
                                bucket.Aw,
                                bucket.Z_scaled,
                                symmetrize=True,
                            )
            else:
                is_update = (t == 1) or ((t - 1) % self.update_freq == 0) or just_warmed
                if is_update:
                    self._compute_batched_damping(center_scale=1.0)
                    for bucket in self._buckets.values():
                        assert bucket.S_inv is not None
                        symmetrize_inplace_(bucket.S)
                        G_damp = bucket.S.clone()
                        G_damp.diagonal(dim1=-2, dim2=-1).add_(bucket.damping_buf.unsqueeze(-1))
                        if self.decomp_mode == "eigh":
                            inv_new = exact_eigh_power(G_damp, power=self.power, eps=0.0)
                        else:
                            inv_new = _batched_chol_inv(
                                G_damp, jitter=self.jitter, max_tries=self.max_chol_tries
                            )
                        bucket.S_inv.copy_(inv_new)

        # ------------------------------------------------------------------
        # General Phase 3: apply_ms — batched natural gradient, KL/RMS norm, momentum, WD
        # ------------------------------------------------------------------
        with rec.record("apply_ms"):
            s_ema = beta2 ** (-2.0 * self._dt) if self.decomp_mode == "it_cancels" else 1.0
            if self.decomp_mode == "it_cancels" and self._is_fractional_power:
                eta_dt = beta2 ** (-self._alpha * self._dt)
                for bucket in self._buckets.values():
                    assert bucket.s0_neg_alpha is not None and bucket.eta_buf is not None
                    torch.mul(bucket.s0_neg_alpha, eta_dt, out=bucket.eta_buf)
                    if bucket.Q_bf16 is not None:
                        self._materialize_bucket_q_bf16_(bucket)

            if all_grads_present and self._is_single_cuda:
                torch._foreach_copy_(
                    self._all_G_views, [g.detach() for g in all_grads if g is not None]
                )

            for mb in self._matrix_buckets:
                mb_grads = [p.grad for p in mb.params]
                if not any(g is not None for g in mb_grads):
                    continue
                mb_all_present = all(g is not None for g in mb_grads)
                if not (all_grads_present and self._is_single_cuda):
                    for i, g in enumerate(mb_grads):
                        if g is not None:
                            mb.G_buf[i].copy_(g.detach())
                        else:
                            mb.G_buf[i].zero_()

                self._refresh_param_ptrs_if_needed(mb)
                self._populate_mb_scalars(mb, t=t, s_ema=s_ema, inv_bc2_nor=inv_bc2_nor)

                if self._use_upgraded_apply:
                    active_mask = None if mb_all_present else [g is not None for g in mb_grads]
                    self._apply_mb_upgraded_(
                        mb,
                        t=t,
                        inv_bc2_nor=inv_bc2_nor,
                        active_mask=active_mask,
                        is_steady_cuda=False,
                    )
                    continue

                if self.decomp_mode == "it_cancels":
                    assert (
                        mb.bucket_A.P is not None
                        and mb.bucket_B.P is not None
                        and mb.bucket_A.Aw is not None
                        and mb.bucket_B.Aw is not None
                    )
                    P_A = mb.bucket_A.P[mb.slice_A]
                    P_B = mb.bucket_B.P[mb.slice_B]
                    Aw_A = mb.bucket_A.Aw[mb.slice_A]
                    Aw_B = mb.bucket_B.Aw[mb.slice_B]

                    torch.bmm(P_B, mb.G_buf, out=mb.tmp_buf)
                    torch.bmm(mb.tmp_buf, P_A.mT, out=mb.Gt_buf)
                    torch.bmm(P_B.mT, mb.Gt_buf, out=mb.tmp_buf)
                    torch.bmm(mb.tmp_buf, P_A, out=mb.U_buf)
                    torch.bmm(Aw_B, mb.Gt_buf, out=mb.tmp_buf)
                    torch.bmm(mb.tmp_buf, Aw_A, out=mb.AwGtAw_buf)

                    fused_kfac_inner_prod_phi_(
                        mb.Gt_buf,
                        mb.AwGtAw_buf,
                        mb.partial_buf,
                        mb.phi_buf,
                        mb.scalars_buf,
                        U=mb.U_buf,
                        has_rms_cap=(self.max_update_rms > 0.0),
                    )
                else:
                    assert mb.bucket_A.S_inv is not None and mb.bucket_B.S_inv is not None
                    A_inv = mb.bucket_A.S_inv[mb.slice_A]
                    B_inv = mb.bucket_B.S_inv[mb.slice_B]
                    A_t = mb.bucket_A.S[mb.slice_A]
                    B_t = mb.bucket_B.S[mb.slice_B]

                    torch.bmm(B_inv, mb.G_buf, out=mb.tmp_buf)
                    torch.bmm(mb.tmp_buf, A_inv, out=mb.U_buf)
                    torch.bmm(B_t, mb.U_buf, out=mb.tmp_buf)
                    torch.bmm(mb.tmp_buf, A_t, out=mb.AwGtAw_buf)

                    fused_kfac_inner_prod_phi_(
                        mb.U_buf,
                        mb.AwGtAw_buf,
                        mb.partial_buf,
                        mb.phi_buf,
                        mb.scalars_buf,
                        U=mb.U_buf,
                        has_rms_cap=(self.max_update_rms > 0.0),
                    )

                if mb_all_present:
                    fused_kfac_clip_mom_update_(
                        mb.params,
                        mb.param_ptrs,
                        mb.U_buf,
                        mb.M,
                        mb.phi_buf,
                        mb.scalars_buf,
                        all_fp32=mb.all_fp32_params,
                        all_bf16=mb.all_bf16_params,
                        cautious_wd=self.cautious_wd,
                    )
                else:
                    group = self.param_groups[mb.group_idx]
                    lr = float(group["lr"])
                    beta1 = float(group["beta1"])
                    wd = float(group["weight_decay"])
                    kl_clip = self._effective_kl_clip(group)
                    bias_corr = 1.0 - (beta1**t)
                    wd_factor = (1.0 - lr * wd) if (wd != 0.0 and lr > 0.0) else 1.0
                    step_size = (-lr / bias_corr) if lr > 0.0 else 0.0
                    for i, (p, g) in enumerate(zip(mb.params, mb_grads)):
                        if g is None:
                            continue
                        if lr > 0.0:
                            denom = max(float(mb.phi_buf[i].item()) * lr * lr, 1e-30)
                            nu = min(math.sqrt(kl_clip / denom), 1.0)
                        else:
                            nu = 1.0
                        mb.M[i].mul_(beta1).add_(mb.U_buf[i], alpha=(1.0 - beta1) * nu * s_ema)
                        if lr > 0.0:
                            if p.dtype in (torch.float32, torch.float64):
                                m_p = mb.M[i].to(p.dtype)
                                if wd_factor != 1.0:
                                    if self.cautious_wd:
                                        p.data.mul_(torch.where((m_p * p.data) > 0.0, wd_factor, 1.0))
                                    else:
                                        p.data.mul_(wd_factor)
                                p.data.add_(m_p, alpha=step_size)
                            else:
                                p_fp32 = p.data.float()
                                m_f = mb.M[i].float()
                                if wd_factor != 1.0:
                                    if self.cautious_wd:
                                        p_fp32.mul_(torch.where((m_f * p_fp32) > 0.0, wd_factor, 1.0))
                                    else:
                                        p_fp32.mul_(wd_factor)
                                p_fp32.add_(m_f, alpha=step_size)
                                p.data.copy_(p_fp32)

        # Collect granular timings lazily (zero mid-step sync in HybridOptimizer.step_async!)
        return self._finalize_step_timings(rec, t)


# =============================================================================
# Registry Integration (`second_opt.train.create_optimizer`)
# =============================================================================


def _build_kfac_hybrid(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
    default_decomp_mode: str,
    default_update_freq: int = 10,
    default_power: float = -1.0,
    default_q_poles: int = 4,
    default_subblock_size: int = 256,
    default_sketch_rank: int = 4,
    default_damping_mode: str = "factored",
    default_rel_damping: float = 0.05,
    default_exact_cov_tracking: bool = False,
    default_sketch_mode: str = "rademacher",
    default_cautious: bool = False,
    default_cautious_wd: bool = False,
    default_update_norm_mode: str | None = None,
    default_precond_momentum: bool = False,
    default_normuon_norm: bool = False,
) -> HybridOptimizer:
    owned_specs = select_owned_specs(partition, sharding, shard_optimizer)
    replicated_dist = bool(
        (not shard_optimizer) and sharding is not None and sharding.world_size > 1
    )

    beta1 = float(kwargs.get("beta1", betas[0]))
    beta2 = float(kwargs.get("beta2", betas[1]))
    damping = float(kwargs.get("damping", 1e-2))
    kl_clip = float(kwargs.get("kl_clip", 1e-3))
    decomp_mode = str(kwargs.get("decomp_mode", default_decomp_mode))
    update_freq = int(kwargs.get("update_freq", default_update_freq))
    refresh_freq = int(kwargs.get("refresh_freq", kwargs.get("q_ref", 25)))
    subblock_size = int(kwargs.get("subblock_size", default_subblock_size))
    sketch_rank = int(kwargs.get("sketch_rank", kwargs.get("k", default_sketch_rank)))
    damping_mode = str(kwargs.get("damping_mode", default_damping_mode))
    rel_damping = float(kwargs.get("rel_damping", default_rel_damping))
    eps_damp = float(kwargs.get("eps_damp", 1e-10))
    damping_pi_min = float(kwargs.get("damping_pi_min", 1e-4))
    damping_pi_max = float(kwargs.get("damping_pi_max", 1e4))
    kl_clip_schedule = str(kwargs.get("kl_clip_schedule", "constant"))
    max_update_rms_val = kwargs.get("max_update_rms", None)
    max_update_rms = None if max_update_rms_val is None else float(max_update_rms_val)
    power = float(kwargs.get("power", default_power))
    q_poles = int(kwargs.get("q_poles", kwargs.get("q", default_q_poles)))
    pole_lmin = float(kwargs.get("pole_lmin", 1e-4))
    pole_lmax = float(kwargs.get("pole_lmax", 4.0))
    use_bf16_apply = bool(kwargs.get("use_bf16_apply", True))
    exact_cov_tracking = bool(kwargs.get("exact_cov_tracking", default_exact_cov_tracking))
    sketch_mode = str(kwargs.get("sketch_mode", default_sketch_mode))
    cautious = bool(kwargs.get("cautious", default_cautious))
    cautious_wd = bool(kwargs.get("cautious_wd", default_cautious_wd))
    update_norm_mode = kwargs.get("update_norm_mode", default_update_norm_mode)
    target_rms = float(kwargs.get("target_rms", 1.0))
    precond_momentum = bool(kwargs.get("precond_momentum", default_precond_momentum))
    normuon_norm = bool(kwargs.get("normuon_norm", default_normuon_norm))
    normuon_beta2 = float(kwargs.get("normuon_beta2", 0.95))
    normuon_eps = float(kwargs.get("normuon_eps", 1e-10))
    normuon_axis = str(kwargs.get("normuon_axis", "long"))
    grad_accum = int(kwargs.get("grad_accum", 1))
    seed_val = kwargs.get("seed", 42)
    seed = None if seed_val is None else int(seed_val)
    record_hook_timings = bool(kwargs.get("record_hook_timings", True))
    profile_timings = bool(kwargs.get("profile_timings", True))
    use_cudagraph = bool(kwargs.get("use_cudagraph", True))
    jitter = float(kwargs.get("jitter", 1e-6))
    max_chol_tries = int(kwargs.get("max_chol_tries", 5))

    matrix_opt: KFACOptimizer | None = None
    fallback_matrix_params: list[tuple[str, nn.Parameter]] = []
    if owned_specs:
        modules_and_params: list[tuple[nn.Linear, nn.Parameter]] = []
        for spec in owned_specs:
            if isinstance(spec.module, nn.Linear) and spec.param.ndim == 2:
                modules_and_params.append((spec.module, spec.param))
            else:
                # Non-Linear matrix specs (e.g. Conv2d when include_conv2d=True or raw 2D weights)
                # fall back cleanly to auxiliary AdamW so K-FAC works on arbitrary VOS/Vision models.
                fallback_matrix_params.append((spec.name, spec.param))

        if modules_and_params:
            matrix_opt = KFACOptimizer(
                modules_and_params,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                damping=damping,
                kl_clip=kl_clip,
                weight_decay=weight_decay,
                eps=eps,
                decomp_mode=decomp_mode,
                update_freq=update_freq,
                refresh_freq=refresh_freq,
                subblock_size=subblock_size,
                sketch_rank=sketch_rank,
                damping_mode=damping_mode,
                rel_damping=rel_damping,
                eps_damp=eps_damp,
                damping_pi_min=damping_pi_min,
                damping_pi_max=damping_pi_max,
                kl_clip_schedule=kl_clip_schedule,
                max_update_rms=max_update_rms,
                power=power,
                q_poles=q_poles,
                pole_lmin=pole_lmin,
                pole_lmax=pole_lmax,
                use_bf16_apply=use_bf16_apply,
                exact_cov_tracking=exact_cov_tracking,
                sketch_mode=sketch_mode,
                cautious=cautious,
                cautious_wd=cautious_wd,
                update_norm_mode=update_norm_mode,
                target_rms=target_rms,
                precond_momentum=precond_momentum,
                normuon_norm=normuon_norm,
                normuon_beta2=normuon_beta2,
                normuon_eps=normuon_eps,
                normuon_axis=normuon_axis,
                grad_accum=grad_accum,
                replicated_distributed=replicated_dist,
                seed=seed,
                record_hook_timings=record_hook_timings,
                profile_timings=profile_timings,
                use_cudagraph=use_cudagraph,
                jitter=jitter,
                max_chol_tries=max_chol_tries,
            )

    # Also route non-owned fallback matrix specs to aux_opt (replicated across ranks) if any exist
    if not shard_optimizer or sharding is None:
        all_fallback = fallback_matrix_params
    else:
        all_fallback = [
            (spec.name, spec.param)
            for spec in partition.matrix_params
            if not (isinstance(spec.module, nn.Linear) and spec.param.ndim == 2)
        ]

    eff_partition = partition
    if all_fallback:
        eff_partition = ParameterPartition(
            matrix_params=[
                s
                for s in partition.matrix_params
                if isinstance(s.module, nn.Linear) and s.param.ndim == 2
            ],
            embedding_params=list(partition.embedding_params) + all_fallback,
            norm_params=list(partition.norm_params),
        )

    # Lock aux AdamW hyperparams identically to Shampoo/OKLS unless explicitly overridden
    raw_aux_betas = kwargs.get("aux_betas", (0.9, 0.95))
    aux_betas = (float(raw_aux_betas[0]), float(raw_aux_betas[1]))
    aux_eps = float(kwargs.get("aux_eps", 1e-8))

    return build_hybrid_matrix_optimizer(
        matrix_opt=matrix_opt,
        partition=eff_partition,
        sharding=sharding,
        aux_lr=aux_lr,
        embed_weight_decay=embed_weight_decay,
        aux_betas=aux_betas,
        aux_eps=aux_eps,
        shard_optimizer=shard_optimizer,
        handles_own_sync=False,
    )


@register_optimizer("kfac_eigh")
def build_kfac_eigh(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    return _build_kfac_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_decomp_mode="eigh",
        default_update_freq=10,
    )


@register_optimizer("kfac_std")
def build_kfac_std(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    return _build_kfac_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_decomp_mode="eigh",
        default_update_freq=10,
    )


@register_optimizer("kfac_chol")
def build_kfac_chol(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    return _build_kfac_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_decomp_mode="chol_inv",
        default_update_freq=10,
    )


@register_optimizer("kfac_fast")
def build_kfac_fast(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    return _build_kfac_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_decomp_mode="it_cancels",
        default_update_freq=1,
    )


@register_optimizer("sqrt_kfac")
def build_sqrt_kfac(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build Square-Root 'It Cancels' K-FAC (`power=-0.5`, exact sub-block cov tracking, cautious)."""
    return _build_kfac_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_decomp_mode="it_cancels",
        default_update_freq=1,
        default_power=-0.5,
        default_q_poles=4,
        default_subblock_size=1024,
        default_sketch_rank=8,
        default_damping_mode="relative",
        default_rel_damping=0.05,
        default_exact_cov_tracking=True,
        default_sketch_mode="ortho",
        default_cautious=True,
        default_update_norm_mode="rms",
        default_precond_momentum=True,
        default_normuon_norm=False,
    )


@register_optimizer("nor_sqrt_kfac")
def build_nor_sqrt_kfac(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build NorSqrtKFAC: Square-Root 'It Cancels' K-FAC + post-momentum NorMuon per-neuron RMS norm."""
    return _build_kfac_hybrid(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        default_decomp_mode="it_cancels",
        default_update_freq=1,
        default_power=-0.5,
        default_q_poles=4,
        default_subblock_size=1024,
        default_sketch_rank=8,
        default_damping_mode="relative",
        default_rel_damping=0.05,
        default_exact_cov_tracking=True,
        default_sketch_mode="ortho",
        default_cautious=True,
        default_update_norm_mode="rms",
        default_precond_momentum=True,
        default_normuon_norm=True,
    )


__all__ = [
    "KFACOptimizer",
    "sample_subblock_indices_and_omega",
    "compute_subblock_rademacher_sketch",
    "compute_factored_damping",
    "compute_relative_damping",
    "kfac_whitened_apply_and_kl_norm",
    "build_kfac_eigh",
    "build_kfac_std",
    "build_kfac_chol",
    "build_kfac_fast",
    "build_sqrt_kfac",
    "build_nor_sqrt_kfac",
]
