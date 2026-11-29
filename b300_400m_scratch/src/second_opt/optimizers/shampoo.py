"""Standard `eigh` Shampoo and Fast "It Cancels" Rational-Cholesky Shampoo optimizers.

Implements Section 3 of `docs/algorithm_spec.md`:
  - Section 3.1: Standard Shampoo baseline with FP32 bias-corrected momentum, Adam
    step-size grafting, exact Kronecker factor EMAs (L_t, R_t), periodic or per-step
    exact `eigh` matrix root inverses (canonical alpha=0.25), and decoupled weight decay.
  - Section 3.2: Fast "It Cancels" Rational-Cholesky Shampoo achieving zero staleness
    (T_inv=1) via unbiased rank-k Rademacher gradient sketches, q-pole Zolotarev-Lawson
    positive-weight SPD rational approximations on [1e-4, 4.0], periodic Cholesky refresh
    every `refresh_freq` steps, and shape-bucketed batched O(r^2) Triton inverse-Cholesky
    updates across all owned layers of equal factor dimension.

B300 Optimizations:
  - Single-kernel multi-tensor `_foreach_copy_` gradient staging into contiguous shape buckets.
  - Fused deterministic Triton momentum + Adam grafting kernel (eliminating m_hat/denom/u_graft
    allocations and cutting HBM traffic by >4x).
  - Zero-allocation Philox Triton Rademacher sketch generation directly into factor buckets.
  - Fused graft-rescale + decoupled weight decay + FP32/BF16 param write-back kernel (doing
    BF16 weight decay in FP32 so small lr*wd never underflows in BF16).
  - Event-pooled, stream-local `StepTimingRecorder` (zero mid-step syncs, optional
    `profile_timings=False` for async stepping).
  - Steady-state per-phase CUDA Graph capture (`use_cudagraph=True` with automatic safe fallback)
    using a tiny static GPU scalar table so cosine LR schedules and varying `dt` replay
    without recapturing.

Registers:
  - `shampoo_eigh`: Standard `eigh` Shampoo (default `update_freq=10`, overridable).
  - `shampoo_fast`: Fast "It Cancels" Shampoo (`q_poles=4`, `sketch_rank=4`, `refresh_freq=25`).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

import torch

from second_opt.distributed import ShardingPlan
from second_opt.model import ParameterPartition
from second_opt.optimizers.common import (
    StepTimingRecorder,
    build_hybrid_matrix_optimizer,
    exact_eigh_power,
    fill_ortho_rademacher_philox_,
    fill_rademacher_philox_,
    fused_bf16_syrk_ema_,
    fused_cautious_mask_scale_,
    fused_norm_deterministic_,
    fused_shampoo_apply_update_,
    fused_shampoo_mom_graft_,
    fused_sym_rankk_ema_,
    matrix_shape_2d,
    orthogonalize_sketch_columns_,
    param_as_2d,
    select_owned_specs,
    symmetrize_inplace_,
)
from second_opt.optimizers.it_cancels import (
    apply_poles_left,
    apply_poles_right,
    batched_cholesky_inv_rankk_update_,
    batched_cholesky_inv_refresh,
    compute_rational_poles,
    estimate_max_eigenvalue,
    materialize_poles,
    no_tf32,
)
from second_opt.optimizers.okls import _apply_normuon_rms_inplace_
from second_opt.train import HybridOptimizer, register_optimizer

_MATRIX_TIMING_KEYS = ("stats_ms", "decomp_ms", "apply_ms")


@contextlib.contextmanager
def _apply_tf32_context(enable: bool) -> Iterator[None]:
    """Optionally enable TF32 Tensor Core matmuls for preconditioner apply only, restoring on exit."""
    if not enable or not torch.cuda.is_available():
        yield
        return
    prev = torch.backends.cuda.matmul.allow_tf32
    if prev:
        yield
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


@torch.no_grad()
def sample_rademacher_sketch(
    G: torch.Tensor,
    sketch_rank: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw unbiased rank-k Rademacher left/right gradient sketches (Z_L, Z_R).

    For `G` of shape `(m, n)` or `(K, m, n)`:
      Omega_R ~ Uniform({-1, +1}^{..., n, k}) / sqrt(k),  Z_L = G @ Omega_R
      Omega_L ~ Uniform({-1, +1}^{..., m, k}) / sqrt(k),  Z_R = G^T @ Omega_L
    satisfying E[Z_L @ Z_L^T] = G @ G^T and E[Z_R @ Z_R^T] = G^T @ G identically.
    """
    if sketch_rank < 1:
        raise ValueError(f"sketch_rank must be >= 1, got {sketch_rank}")
    if G.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D gradient tensor G, got shape {tuple(G.shape)}")

    work_dtype = torch.float64 if G.dtype == torch.float64 else torch.float32
    G_w = G if G.dtype == work_dtype else G.to(work_dtype)
    inv_sqrt_k = 1.0 / math.sqrt(float(sketch_rank))
    batch_shape = G_w.shape[:-2]
    m, n = int(G_w.shape[-2]), int(G_w.shape[-1])

    bits_r = torch.randint(
        0,
        2,
        (*batch_shape, n, sketch_rank),
        device=G_w.device,
        dtype=torch.int8,
        generator=generator,
    )
    omega_r = bits_r.to(work_dtype).mul_(2.0 * inv_sqrt_k).sub_(inv_sqrt_k)

    bits_l = torch.randint(
        0,
        2,
        (*batch_shape, m, sketch_rank),
        device=G_w.device,
        dtype=torch.int8,
        generator=generator,
    )
    omega_l = bits_l.to(work_dtype).mul_(2.0 * inv_sqrt_k).sub_(inv_sqrt_k)

    with no_tf32():
        if G_w.ndim == 3:
            z_l = torch.bmm(G_w, omega_r)
            z_r = torch.bmm(G_w.mT, omega_l)
        else:
            z_l = torch.matmul(G_w, omega_r)
            z_r = torch.matmul(G_w.T, omega_l)

    return z_l, z_r


@dataclass
class _DimBucket:
    """Contiguous FP32 factor bucket holding all owned Kronecker factors of dimension `d`."""

    device: torch.device
    dim: int
    count: int
    S: torch.Tensor
    P: torch.Tensor
    P_bf16: torch.Tensor | None = None
    Z: torch.Tensor | None = None
    Z_scaled: torch.Tensor | None = None
    z_scale_buf: torch.Tensor | None = None
    s0: torch.Tensor | None = None
    s0_neg_alpha: torch.Tensor | None = None
    eta_l_buf: torch.Tensor | None = None
    eta_r_buf: torch.Tensor | None = None
    degenerate_mask: torch.Tensor | None = None
    dt: int = 0
    has_degenerate_anchor: bool = False


@dataclass
class _MatrixBucket:
    """Contiguous FP32 matrix bucket for parameters sharing `(device, m, n)`."""

    device: torch.device
    m: int
    n: int
    params: list[torch.nn.Parameter]
    param_ptrs: torch.Tensor
    param_ptrs_tuple: tuple[int, ...]
    M: torch.Tensor
    V: torch.Tensor | None
    G_buf: torch.Tensor
    G_views: list[torch.Tensor]
    omega_r: torch.Tensor | None
    omega_l: torch.Tensor | None
    gram_r_buf: torch.Tensor | None
    gram_l_buf: torch.Tensor | None
    eye_k: torch.Tensor | None
    partial_buf: torch.Tensor | None
    graft_norms: torch.Tensor | None
    u_norms: torch.Tensor | None
    cautious_partial_buf: torch.Tensor | None
    cautious_scales: torch.Tensor | None
    norm_row_wise: bool
    nor_v: torch.Tensor | None
    nor_v_cur: torch.Tensor | None
    nor_scale: torch.Tensor | None
    nor_steps: list[int]
    Y_buf: torch.Tensor | None
    U_buf: torch.Tensor | None
    M_bf16: torch.Tensor | None
    Y_bf16: torch.Tensor | None
    eta_lr_buf: torch.Tensor | None
    left_bucket: _DimBucket
    left_slice: slice
    right_bucket: _DimBucket
    right_slice: slice
    all_fp32_params: bool
    all_bf16_params: bool


@dataclass
class _GroupPlan:
    """Shape-bucketed execution plan for a single optimizer parameter group."""

    param_ids: tuple[int, ...]
    device: torch.device | None
    is_single_cuda_device: bool
    step: int = 0
    rng_counter: int = 0
    matrix_buckets: list[_MatrixBucket] = field(default_factory=list)
    dim_buckets: list[_DimBucket] = field(default_factory=list)
    all_params: list[torch.nn.Parameter] = field(default_factory=list)
    all_G_views: list[torch.Tensor] = field(default_factory=list)
    all_param_ptrs_tuple: tuple[int, ...] = ()
    scalars_buf: torch.Tensor | None = None
    scalars_cpu: torch.Tensor | None = None
    rng_seed_buf: torch.Tensor | None = None
    rng_seed_cpu: torch.Tensor | None = None
    refresh_streams: list[torch.cuda.Stream] = field(default_factory=list)
    h2d_slot: int = 0
    rng_slot: int = 0
    # CUDA graph state for steady-state it_cancels steps
    steady_warmup_done: bool = False
    steady_graphs: tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph, torch.cuda.CUDAGraph] | None = (
        None
    )
    steady_graph_meta: tuple[Any, ...] | None = None


def _stack_grads_fp32(
    params: list[torch.nn.Parameter],
    out: torch.Tensor,
    out_views: list[torch.Tensor],
) -> tuple[bool, list[bool] | None]:
    """Copy parameter gradients into FP32 buffer `out` of shape `(K, m, n)`.

    Returns `(all_present, active_mask)`. If every param has a gradient, `active_mask`
    is None (fast path). If no param has a gradient, returns `(False, [])`.
    """
    grads: list[torch.Tensor | None] = [p.grad for p in params]
    if all(g is not None for g in grads):
        g_list = [param_as_2d(g.detach(), allow_conv2d=True) for g in grads if g is not None]
        if len(g_list) == 1:
            out[0].copy_(g_list[0])
        elif out.is_cuda:
            torch._foreach_copy_(out_views, g_list)
        elif all(g.dtype == torch.float32 for g in g_list):
            torch.stack(g_list, dim=0, out=out)
        else:
            for idx, g in enumerate(g_list):
                out[idx].copy_(g)
        return True, None

    if all(g is None for g in grads):
        return False, []

    active: list[bool] = []
    for idx, g in enumerate(grads):
        if g is None:
            out[idx].zero_()
            active.append(False)
        else:
            out[idx].copy_(param_as_2d(g.detach(), allow_conv2d=True))
            active.append(True)
    return False, active


class ShampooOptimizer(torch.optim.Optimizer):
    """Shampoo 2D-matrix optimizer supporting Standard `eigh` and Fast "It Cancels" modes.

    Works both standalone on arbitrary 2D parameters and inside `HybridOptimizer` via
    `@register_optimizer("shampoo_eigh")` and `@register_optimizer("shampoo_fast")`.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        *,
        betas: tuple[float, float] = (0.9, 0.95),
        beta2_graft: float | None = None,
        eps: float = 1e-6,
        eps_graft: float = 1e-8,
        eps_norm: float = 1e-12,
        weight_decay: float = 0.1,
        alpha: float = 0.25,
        decomp_mode: str = "eigh",
        update_freq: int | None = None,
        refresh_freq: int = 25,
        q_poles: int = 4,
        sketch_rank: int = 4,
        lmin: float = 1e-4,
        lmax: float = 4.0,
        use_grafting: bool = True,
        use_bf16_apply: bool = True,
        allow_tf32_apply: bool = True,
        exact_cov_tracking: bool = False,
        sketch_mode: str = "rademacher",
        cautious: bool = False,
        cautious_wd: bool = False,
        normuon_norm: bool = False,
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-10,
        normuon_axis: str = "long",
        seed: int | None = 42,
        profile_timings: bool = True,
        use_cudagraph: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        beta1, beta2 = float(betas[0]), float(betas[1])
        if not (0.0 <= beta1 < 1.0):
            raise ValueError(f"Invalid beta1: {beta1}")
        if not (0.0 < beta2 <= 1.0):
            raise ValueError(f"Invalid beta2: {beta2}")
        b2_graft = beta2 if beta2_graft is None else float(beta2_graft)
        if not (0.0 < b2_graft <= 1.0):
            raise ValueError(f"Invalid beta2_graft: {b2_graft}")
        if eps <= 0.0:
            raise ValueError(f"Invalid matrix eps: {eps}")
        if eps_graft < 0.0:
            raise ValueError(f"Invalid eps_graft: {eps_graft}")
        if eps_norm <= 0.0:
            raise ValueError(f"Invalid eps_norm: {eps_norm}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"Invalid alpha (root exponent): {alpha}")

        mode = decomp_mode.lower()
        if mode not in ("eigh", "it_cancels"):
            raise ValueError(f"decomp_mode must be 'eigh' or 'it_cancels', got {decomp_mode!r}")
        norm_sketch_mode = str(sketch_mode).lower()
        if norm_sketch_mode not in ("rademacher", "ortho"):
            raise ValueError(
                f"sketch_mode must be 'rademacher' or 'ortho', got {sketch_mode!r}"
            )

        if update_freq is None:
            resolved_update_freq = 10 if mode == "eigh" else 1
        else:
            resolved_update_freq = int(update_freq)
        if resolved_update_freq < 1:
            raise ValueError(f"update_freq must be >= 1, got {resolved_update_freq}")
        if mode == "it_cancels" and resolved_update_freq != 1:
            raise ValueError(
                f"decomp_mode='it_cancels' requires zero-staleness update_freq=1, got {resolved_update_freq}"
            )
        if refresh_freq < 1:
            raise ValueError(f"refresh_freq must be >= 1, got {refresh_freq}")
        if q_poles < 1:
            raise ValueError(f"q_poles must be >= 1, got {q_poles}")
        if sketch_rank < 1:
            raise ValueError(f"sketch_rank must be >= 1, got {sketch_rank}")
        if not (0.0 < lmin < lmax):
            raise ValueError(f"Require 0 < lmin < lmax, got lmin={lmin}, lmax={lmax}")
        if not (0.0 < normuon_beta2 < 1.0):
            raise ValueError(f"Invalid normuon_beta2: {normuon_beta2} (expected (0, 1))")
        if normuon_eps <= 0.0:
            raise ValueError(f"Invalid normuon_eps: {normuon_eps}")
        norm_axis = str(normuon_axis).lower()
        if norm_axis not in ("long", "row"):
            raise ValueError(f"Invalid normuon_axis: {normuon_axis!r} (expected 'long' or 'row')")

        defaults: dict[str, Any] = dict(
            lr=float(lr),
            betas=(beta1, beta2),
            beta2_graft=b2_graft,
            eps=float(eps),
            eps_graft=float(eps_graft),
            eps_norm=float(eps_norm),
            weight_decay=float(weight_decay),
            alpha=float(alpha),
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim not in (2, 4):
                    raise ValueError(
                        f"ShampooOptimizer expects 2D matrix parameters (or 4D Conv2d weights), "
                        f"got shape {tuple(p.shape)}"
                    )

        self.decomp_mode = mode
        self.update_freq = resolved_update_freq
        self.refresh_freq = int(refresh_freq)
        self.q_poles = int(q_poles)
        self.sketch_rank = int(sketch_rank)
        self.lmin = float(lmin)
        self.lmax = float(lmax)
        self.use_grafting = bool(use_grafting)
        self.use_bf16_apply = bool(use_bf16_apply)
        self.allow_tf32_apply = bool(allow_tf32_apply)
        self.exact_cov_tracking = bool(exact_cov_tracking)
        self.sketch_mode = norm_sketch_mode
        self.cautious = bool(cautious)
        self.cautious_wd = bool(cautious_wd)
        self.normuon_norm = bool(normuon_norm)
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_eps = float(normuon_eps)
        self.normuon_axis = norm_axis
        self.seed = None if seed is None else int(seed)
        self._base_philox_seed: int = (
            (int(seed) & 0x3FFF_FFFF)
            if seed is not None
            else int(torch.randint(0, 0x3FFF_FFFF, (1,)).item())
        )
        self.profile_timings = bool(profile_timings)
        self.use_cudagraph = bool(use_cudagraph)

        self.last_step_timings: dict[str, float] = {k: 0.0 for k in _MATRIX_TIMING_KEYS}
        self._recorder = StepTimingRecorder(use_cuda=False, enabled=self.profile_timings)
        self._group_plans: dict[int, _GroupPlan] = {}
        self._generators: dict[torch.device, torch.Generator] = {}
        self._pole_cache: dict[tuple[float, torch.device], tuple[torch.Tensor, torch.Tensor, float]] = {}

        if self.decomp_mode == "it_cancels":
            alphas = {float(g["alpha"]) for g in self.param_groups} or {float(alpha)}
            for a in alphas:
                compute_rational_poles(a, lmin=self.lmin, lmax=self.lmax, q=self.q_poles)

    def _get_generator(self, device: torch.device) -> torch.Generator | None:
        if self.seed is None:
            return None
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed)
            self._generators[device] = gen
        return gen

    def _get_poles(
        self,
        alpha: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        key = (float(alpha), device)
        cached = self._pole_cache.get(key)
        if cached is None:
            cached = compute_rational_poles(
                alpha,
                lmin=self.lmin,
                lmax=self.lmax,
                q=self.q_poles,
                device=device,
            )
            self._pole_cache[key] = cached
        return cached

    def _get_or_build_plan(self, group_idx: int, group: dict[str, Any]) -> _GroupPlan:
        params: list[torch.nn.Parameter] = list(group["params"])
        param_ids = tuple(id(p) for p in params)
        existing = self._group_plans.get(group_idx)
        if existing is not None and existing.param_ids == param_ids:
            return existing

        by_shape: dict[tuple[torch.device, int, int], list[torch.nn.Parameter]] = {}
        devices: set[torch.device] = set()
        for p in params:
            if p.ndim not in (2, 4):
                raise ValueError(
                    f"ShampooOptimizer expects 2D matrix parameters (or 4D Conv2d weights), "
                    f"got shape {tuple(p.shape)}"
                )
            devices.add(p.device)
            pm, pn = matrix_shape_2d(p, allow_conv2d=True)
            key = (p.device, pm, pn)
            by_shape.setdefault(key, []).append(p)

        dim_counts: dict[tuple[torch.device, int], int] = {}
        left_slices: dict[tuple[torch.device, int, int], slice] = {}
        right_slices: dict[tuple[torch.device, int, int], slice] = {}

        for shape_key, plist in by_shape.items():
            device, m, n = shape_key
            k_cnt = len(plist)
            l_key = (device, m)
            l_start = dim_counts.get(l_key, 0)
            left_slices[shape_key] = slice(l_start, l_start + k_cnt)
            dim_counts[l_key] = l_start + k_cnt

            r_key = (device, n)
            r_start = dim_counts.get(r_key, 0)
            right_slices[shape_key] = slice(r_start, r_start + k_cnt)
            dim_counts[r_key] = r_start + k_cnt

        dim_buckets_map: dict[tuple[torch.device, int], _DimBucket] = {}
        for (device, dim), count in dim_counts.items():
            S = torch.zeros((count, dim, dim), dtype=torch.float32, device=device)
            if self.decomp_mode == "eigh":
                P = torch.empty((count, dim, dim), dtype=torch.float32, device=device)
                P_bf16 = None
                Z = None
                Z_scaled = None
                z_scale_buf = None
                s0 = None
                s0_neg_alpha = None
                eta_l_buf = None
                eta_r_buf = None
                deg_mask = None
            else:
                P = torch.empty((count, self.q_poles, dim, dim), dtype=torch.float32, device=device)
                P_bf16 = (
                    torch.zeros(
                        (count, self.q_poles, dim, dim), dtype=torch.bfloat16, device=device
                    )
                    if (self.use_bf16_apply and device.type == "cuda")
                    else None
                )
                Z = torch.empty((count, dim, self.sketch_rank), dtype=torch.float32, device=device)
                Z_scaled = torch.empty_like(Z)
                z_scale_buf = torch.empty((count, 1, 1), dtype=torch.float32, device=device)
                s0 = torch.ones((count,), dtype=torch.float32, device=device)
                s0_neg_alpha = torch.ones((count,), dtype=torch.float32, device=device)
                eta_l_buf = torch.ones((count,), dtype=torch.float32, device=device)
                eta_r_buf = torch.ones((count,), dtype=torch.float32, device=device)
                deg_mask = torch.zeros((count,), dtype=torch.bool, device=device)
            dim_buckets_map[(device, dim)] = _DimBucket(
                device=device,
                dim=dim,
                count=count,
                S=S,
                P=P,
                P_bf16=P_bf16,
                Z=Z,
                Z_scaled=Z_scaled,
                z_scale_buf=z_scale_buf,
                s0=s0,
                s0_neg_alpha=s0_neg_alpha,
                eta_l_buf=eta_l_buf,
                eta_r_buf=eta_r_buf,
                degenerate_mask=deg_mask,
                dt=0,
                has_degenerate_anchor=False,
            )

        matrix_buckets: list[_MatrixBucket] = []
        all_params: list[torch.nn.Parameter] = []
        all_G_views: list[torch.Tensor] = []

        for shape_key, plist in by_shape.items():
            device, m, n = shape_key
            k_cnt = len(plist)
            M = torch.zeros((k_cnt, m, n), dtype=torch.float32, device=device)
            V = (
                torch.zeros((k_cnt, m, n), dtype=torch.float32, device=device)
                if self.use_grafting
                else None
            )
            G_buf = torch.empty((k_cnt, m, n), dtype=torch.float32, device=device)
            G_views = [G_buf[i] for i in range(k_cnt)]
            ptrs_tuple = tuple(p.data_ptr() for p in plist)
            param_ptrs = torch.tensor(ptrs_tuple, dtype=torch.int64, device=device)

            omega_r = (
                torch.empty((k_cnt, n, self.sketch_rank), dtype=torch.float32, device=device)
                if self.decomp_mode == "it_cancels"
                else None
            )
            omega_l = (
                torch.empty((k_cnt, m, self.sketch_rank), dtype=torch.float32, device=device)
                if self.decomp_mode == "it_cancels"
                else None
            )
            use_ortho_mb = self.decomp_mode == "it_cancels" and self.sketch_mode == "ortho"
            gram_r_buf = (
                torch.empty(
                    (k_cnt, self.sketch_rank, self.sketch_rank), dtype=torch.float32, device=device
                )
                if use_ortho_mb
                else None
            )
            gram_l_buf = (
                torch.empty(
                    (k_cnt, self.sketch_rank, self.sketch_rank), dtype=torch.float32, device=device
                )
                if use_ortho_mb
                else None
            )
            eye_k = (
                torch.eye(self.sketch_rank, dtype=torch.float32, device=device).unsqueeze(0)
                if use_ortho_mb
                else None
            )
            num_blocks = min(256, max(1, (m * n + 1023) // 1024))
            partial_buf = (
                torch.empty((k_cnt, num_blocks), dtype=torch.float32, device=device)
                if self.use_grafting
                else None
            )
            graft_norms = (
                torch.empty((k_cnt,), dtype=torch.float32, device=device)
                if self.use_grafting
                else None
            )
            u_norms = (
                torch.empty((k_cnt,), dtype=torch.float32, device=device)
                if self.use_grafting
                else None
            )
            cautious_partial_buf = (
                torch.empty((k_cnt, num_blocks), dtype=torch.float32, device=device)
                if self.cautious
                else None
            )
            cautious_scales = (
                torch.ones((k_cnt,), dtype=torch.float32, device=device)
                if self.cautious
                else None
            )
            norm_row_wise = (self.normuon_axis == "row") or (m >= n)
            v_len = m if norm_row_wise else n
            nor_v = (
                torch.zeros((k_cnt, v_len), dtype=torch.float32, device=device)
                if self.normuon_norm
                else None
            )
            nor_v_cur = (
                torch.empty((k_cnt, v_len), dtype=torch.float32, device=device)
                if self.normuon_norm
                else None
            )
            nor_scale = (
                torch.ones((k_cnt, v_len), dtype=torch.float32, device=device)
                if self.normuon_norm
                else None
            )
            use_bf16_mb = (
                self.decomp_mode == "it_cancels" and self.use_bf16_apply and device.type == "cuda"
            )
            Y_buf = (
                torch.empty((k_cnt, m, n), dtype=torch.float32, device=device)
                if self.decomp_mode == "eigh"
                else None
            )
            U_buf = (
                torch.empty((k_cnt, m, n), dtype=torch.float32, device=device)
                if (self.decomp_mode == "eigh" or use_bf16_mb)
                else None
            )
            M_bf16 = (
                torch.empty((k_cnt, m, n), dtype=torch.bfloat16, device=device)
                if use_bf16_mb
                else None
            )
            Y_bf16 = (
                torch.empty((k_cnt, m, n), dtype=torch.bfloat16, device=device)
                if use_bf16_mb
                else None
            )
            eta_lr_buf = (
                torch.empty((k_cnt, 1, 1), dtype=torch.float32, device=device)
                if use_bf16_mb
                else None
            )

            l_bucket = dim_buckets_map[(device, m)]
            r_bucket = dim_buckets_map[(device, n)]
            l_sl = left_slices[shape_key]
            r_sl = right_slices[shape_key]

            mb = _MatrixBucket(
                device=device,
                m=m,
                n=n,
                params=plist,
                param_ptrs=param_ptrs,
                param_ptrs_tuple=ptrs_tuple,
                M=M,
                V=V,
                G_buf=G_buf,
                G_views=G_views,
                omega_r=omega_r,
                omega_l=omega_l,
                gram_r_buf=gram_r_buf,
                gram_l_buf=gram_l_buf,
                eye_k=eye_k,
                partial_buf=partial_buf,
                graft_norms=graft_norms,
                u_norms=u_norms,
                cautious_partial_buf=cautious_partial_buf,
                cautious_scales=cautious_scales,
                norm_row_wise=norm_row_wise,
                nor_v=nor_v,
                nor_v_cur=nor_v_cur,
                nor_scale=nor_scale,
                nor_steps=[0] * k_cnt,
                Y_buf=Y_buf,
                U_buf=U_buf,
                M_bf16=M_bf16,
                Y_bf16=Y_bf16,
                eta_lr_buf=eta_lr_buf,
                left_bucket=l_bucket,
                left_slice=l_sl,
                right_bucket=r_bucket,
                right_slice=r_sl,
                all_fp32_params=all(p.dtype == torch.float32 for p in plist),
                all_bf16_params=all(p.dtype == torch.bfloat16 for p in plist),
            )
            matrix_buckets.append(mb)
            all_params.extend(plist)
            all_G_views.extend(G_views)

            for i, p in enumerate(plist):
                st = self.state[p]
                st["step"] = 0
                st["exp_avg"] = M[i]
                if V is not None:
                    st["exp_avg_sq"] = V[i]
                st["L"] = l_bucket.S[l_sl.start + i]
                st["R"] = r_bucket.S[r_sl.start + i]
                st["P_L"] = l_bucket.P[l_sl.start + i]
                st["P_R"] = r_bucket.P[r_sl.start + i]
                if nor_v is not None:
                    st["normuon_v"] = nor_v[i]

        single_dev = next(iter(devices)) if len(devices) == 1 else None
        is_single_cuda = single_dev is not None and single_dev.type == "cuda"
        scalars_buf = (
            torch.empty((16,), dtype=torch.float32, device=single_dev)
            if single_dev is not None
            else None
        )
        scalars_cpu = (
            torch.empty((64, 16), dtype=torch.float32, pin_memory=is_single_cuda)
            if single_dev is not None
            else None
        )
        rng_seed_buf = (
            torch.empty((1,), dtype=torch.int32, device=single_dev)
            if is_single_cuda and self.decomp_mode == "it_cancels"
            else None
        )
        rng_seed_cpu = (
            torch.empty((64, 1), dtype=torch.int32, pin_memory=True)
            if is_single_cuda and self.decomp_mode == "it_cancels"
            else None
        )

        plan = _GroupPlan(
            param_ids=param_ids,
            device=single_dev,
            is_single_cuda_device=is_single_cuda,
            step=0,
            rng_counter=0,
            matrix_buckets=matrix_buckets,
            dim_buckets=list(dim_buckets_map.values()),
            all_params=all_params,
            all_G_views=all_G_views,
            all_param_ptrs_tuple=tuple(p.data_ptr() for p in all_params),
            scalars_buf=scalars_buf,
            scalars_cpu=scalars_cpu,
            rng_seed_buf=rng_seed_buf,
            rng_seed_cpu=rng_seed_cpu,
        )
        self._group_plans[group_idx] = plan
        return plan

    def _refresh_param_ptrs_if_needed(self, mb: _MatrixBucket) -> None:
        cur_ptrs = tuple(p.data_ptr() for p in mb.params)
        if cur_ptrs != mb.param_ptrs_tuple:
            mb.param_ptrs_tuple = cur_ptrs
            mb.param_ptrs.copy_(torch.tensor(cur_ptrs, dtype=torch.int64, device=mb.device))

    def _populate_step_scalars(
        self,
        plan: _GroupPlan,
        *,
        beta1: float,
        beta2: float,
        beta2_graft: float,
        inv_bc1: float,
        inv_bc2_graft: float,
        eps_graft: float,
        eps_norm: float,
        lr: float,
        wd_factor: float,
        u_post_scale: float,
        alpha: float,
        dt: int,
        inv_bc2_nor: float = 1.0,
    ) -> None:
        assert plan.scalars_buf is not None and plan.scalars_cpu is not None
        gamma_dt = (1.0 - beta2) * (beta2 ** (-dt))
        eta_dt = beta2 ** (-alpha * dt)
        s = plan.scalars_cpu[plan.h2d_slot & 63]
        plan.h2d_slot += 1
        s[0] = beta1
        s[1] = beta2_graft
        s[2] = inv_bc1
        s[3] = inv_bc2_graft
        s[4] = eps_graft
        s[5] = eps_norm
        s[6] = lr
        s[7] = wd_factor
        s[8] = u_post_scale
        s[9] = gamma_dt
        s[10] = eta_dt
        s[11] = inv_bc1 * eta_dt
        s[12] = inv_bc2_nor
        plan.scalars_buf.copy_(s, non_blocking=plan.is_single_cuda_device)

    def _run_steady_stats_body(
        self,
        plan: _GroupPlan,
        beta2: float,
        inv_sqrt_k: float,
    ) -> None:
        assert plan.scalars_buf is not None and plan.rng_seed_buf is not None
        for b_idx, mb in enumerate(plan.matrix_buckets):
            fused_shampoo_mom_graft_(
                mb.G_buf,
                mb.M,
                mb.V,
                mb.partial_buf,
                mb.graft_norms,
                plan.scalars_buf,
                use_grafting=self.use_grafting,
            )
            assert mb.omega_r is not None and mb.omega_l is not None
            assert mb.left_bucket.Z is not None and mb.right_bucket.Z is not None
            if self.sketch_mode == "ortho":
                fill_ortho_rademacher_philox_(
                    mb.omega_r,
                    plan.rng_seed_buf,
                    scale=math.sqrt(float(mb.n) / float(self.sketch_rank)),
                    seed_offset=2 * b_idx,
                    gram_buf=mb.gram_r_buf,
                    eye_k=mb.eye_k,
                )
                fill_ortho_rademacher_philox_(
                    mb.omega_l,
                    plan.rng_seed_buf,
                    scale=math.sqrt(float(mb.m) / float(self.sketch_rank)),
                    seed_offset=2 * b_idx + 1,
                    gram_buf=mb.gram_l_buf,
                    eye_k=mb.eye_k,
                )
            else:
                fill_rademacher_philox_(
                    mb.omega_r, plan.rng_seed_buf, inv_sqrt_k, seed_offset=2 * b_idx
                )
                fill_rademacher_philox_(
                    mb.omega_l, plan.rng_seed_buf, inv_sqrt_k, seed_offset=2 * b_idx + 1
                )
            with no_tf32():
                torch.bmm(mb.G_buf, mb.omega_r, out=mb.left_bucket.Z[mb.left_slice])
                torch.bmm(mb.G_buf.mT, mb.omega_l, out=mb.right_bucket.Z[mb.right_slice])

            if self.exact_cov_tracking:
                S_l = mb.left_bucket.S[mb.left_slice]
                S_r = mb.right_bucket.S[mb.right_slice]
                if mb.M_bf16 is not None:
                    # Reuse idle M_bf16 buffer (zero extra VRAM!) for BF16 Tensor Core SYRK EMA
                    mb.M_bf16.copy_(mb.G_buf)
                    fused_bf16_syrk_ema_(
                        S_l, mb.M_bf16, beta=beta2, alpha=1.0 - beta2, transpose_a=False
                    )
                    fused_bf16_syrk_ema_(
                        S_r, mb.M_bf16, beta=beta2, alpha=1.0 - beta2, transpose_a=True
                    )
                else:
                    S_l.baddbmm_(mb.G_buf, mb.G_buf.mT, beta=beta2, alpha=1.0 - beta2)
                    S_r.baddbmm_(mb.G_buf.mT, mb.G_buf, beta=beta2, alpha=1.0 - beta2)
                    symmetrize_inplace_(S_l)
                    symmetrize_inplace_(S_r)

        if not self.exact_cov_tracking:
            for db in plan.dim_buckets:
                assert db.Z is not None
                fused_sym_rankk_ema_(db.S, db.Z, beta=beta2, alpha=1.0 - beta2)

    def _run_steady_decomp_body(self, plan: _GroupPlan) -> None:
        assert plan.scalars_buf is not None
        gamma_dt_t = plan.scalars_buf[9]
        for db in plan.dim_buckets:
            assert (
                db.s0 is not None
                and db.Z is not None
                and db.Z_scaled is not None
                and db.z_scale_buf is not None
            )
            torch.div(gamma_dt_t, db.s0, out=db.z_scale_buf.view(-1))
            db.z_scale_buf.sqrt_()
            torch.mul(db.Z, db.z_scale_buf, out=db.Z_scaled)
            batched_cholesky_inv_rankk_update_(db.P, db.Z_scaled, out_bf16=db.P_bf16)

    def _run_steady_apply_body(
        self,
        plan: _GroupPlan,
        alpha: float,
    ) -> None:
        assert plan.scalars_buf is not None and plan.device is not None
        _, weights, c0 = self._get_poles(alpha, plan.device)
        eta_r_dt_t = plan.scalars_buf[10]
        eta_l_dt_t = plan.scalars_buf[11]
        q_by_bucket: dict[int, torch.Tensor] | None = (
            {} if (self.use_bf16_apply and plan.is_single_cuda_device) else None
        )
        for db in plan.dim_buckets:
            assert (
                db.s0_neg_alpha is not None
                and db.eta_l_buf is not None
                and db.eta_r_buf is not None
            )
            torch.mul(db.s0_neg_alpha, eta_l_dt_t, out=db.eta_l_buf)
            torch.mul(db.s0_neg_alpha, eta_r_dt_t, out=db.eta_r_buf)
            if q_by_bucket is not None:
                # Materialize Q = c0*I + sum_j w_j P_j^T P_j ONCE per dim bucket (~0.99 ms total!)
                q_by_bucket[id(db)] = materialize_poles(
                    db.P,
                    weights,
                    c0,
                    use_bf16_bmm=True,
                    P_bf16=db.P_bf16,
                    out_dtype=torch.bfloat16,
                    use_workspace=True,
                )

        with _apply_tf32_context(self.allow_tf32_apply):
            for mb in plan.matrix_buckets:
                assert mb.left_bucket.eta_l_buf is not None and mb.right_bucket.eta_r_buf is not None
                eta_l = mb.left_bucket.eta_l_buf[mb.left_slice]
                eta_r = mb.right_bucket.eta_r_buf[mb.right_slice]
                if q_by_bucket is not None:
                    assert (
                        mb.M_bf16 is not None
                        and mb.Y_bf16 is not None
                        and mb.U_buf is not None
                        and mb.eta_lr_buf is not None
                    )
                    q_l = q_by_bucket[id(mb.left_bucket)][mb.left_slice]
                    q_r = q_by_bucket[id(mb.right_bucket)][mb.right_slice]
                    mb.M_bf16.copy_(mb.M)
                    torch.bmm(q_l, mb.M_bf16, out=mb.Y_bf16)
                    torch.bmm(mb.Y_bf16, q_r, out_dtype=torch.float32, out=mb.U_buf)
                    torch.mul(eta_l, eta_r, out=mb.eta_lr_buf.view(-1))
                    mb.U_buf.mul_(mb.eta_lr_buf)
                    u = mb.U_buf
                else:
                    p_l = mb.left_bucket.P[mb.left_slice]
                    p_r = mb.right_bucket.P[mb.right_slice]
                    y = apply_poles_left(
                        p_l,
                        weights,
                        c0,
                        mb.M,
                        scale=eta_l,
                        use_bf16_bmm=False,
                    )
                    u = apply_poles_right(
                        p_r,
                        weights,
                        c0,
                        y,
                        scale=eta_r,
                        use_bf16_bmm=False,
                    )
                if self.normuon_norm:
                    assert mb.nor_v is not None and mb.nor_v_cur is not None and mb.nor_scale is not None
                    _apply_normuon_rms_inplace_(
                        u,
                        mb.nor_v,
                        mb.nor_v_cur,
                        mb.nor_scale,
                        plan.scalars_buf[12],
                        beta2=self.normuon_beta2,
                        eps=self.normuon_eps,
                        row_wise=mb.norm_row_wise,
                    )
                if self.use_grafting:
                    assert mb.partial_buf is not None and mb.u_norms is not None
                    fused_norm_deterministic_(u, mb.partial_buf, mb.u_norms)
                if self.cautious:
                    assert mb.cautious_partial_buf is not None and mb.cautious_scales is not None
                    fused_cautious_mask_scale_(
                        u, mb.G_buf, mb.cautious_partial_buf, mb.cautious_scales
                    )
                fused_shampoo_apply_update_(
                    mb.params,
                    mb.param_ptrs,
                    u,
                    mb.graft_norms,
                    mb.u_norms,
                    plan.scalars_buf,
                    use_grafting=self.use_grafting,
                    all_fp32=mb.all_fp32_params,
                    all_bf16=mb.all_bf16_params,
                    G=mb.G_buf,
                    cautious_scales=mb.cautious_scales,
                    cautious=self.cautious,
                    cautious_wd=self.cautious_wd,
                )

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> dict[str, float]:
        """Perform a single optimization step and return granular CUDA/CPU timings."""
        if closure is not None:
            with torch.enable_grad():
                closure()

        has_any_grad = any(
            p.grad is not None for group in self.param_groups for p in group["params"]
        )
        if not has_any_grad:
            self.last_step_timings = {k: 0.0 for k in _MATRIX_TIMING_KEYS}
            return dict(self.last_step_timings)

        use_cuda = any(
            p.is_cuda for group in self.param_groups for p in group["params"]
        )
        recorder = self._recorder
        recorder.configure(use_cuda=use_cuda, enabled=self.profile_timings)
        recorder.reset()

        for group_idx, group in enumerate(self.param_groups):
            if not group["params"]:
                continue
            if not any(p.grad is not None for p in group["params"]):
                continue

            plan = self._get_or_build_plan(group_idx, group)
            plan.step += 1
            t = plan.step

            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            beta2_graft = float(group["beta2_graft"])
            matrix_eps = float(group["eps"])
            eps_graft = float(group["eps_graft"])
            eps_norm = float(group["eps_norm"])
            weight_decay = float(group["weight_decay"])
            alpha = float(group["alpha"])

            bc1 = 1.0 - (beta1**t)
            bc2_graft = 1.0 - (beta2_graft**t)
            inv_bc1 = 1.0 / bc1
            inv_bc2_graft = 1.0 / bc2_graft
            wd_factor = 1.0 - lr * weight_decay

            # -----------------------------------------------------------------
            # Fast steady-state path for CUDA `it_cancels` (with optional CUDA Graphs)
            # -----------------------------------------------------------------
            scheduled_refresh = (t == 1) or ((t - 1) % self.refresh_freq == 0)
            all_grads = [p.grad for p in plan.all_params]
            all_group_grads_present = all(g is not None for g in all_grads)
            any_deg = any(db.has_degenerate_anchor for db in plan.dim_buckets)
            uniform_dt = bool(plan.dim_buckets) and all(
                db.dt == plan.dim_buckets[0].dt for db in plan.dim_buckets
            )
            uniform_nor_steps = (not self.normuon_norm) or all(
                all(s == t - 1 for s in mb.nor_steps) for mb in plan.matrix_buckets
            )
            inv_bc2_nor = (
                1.0 / (1.0 - (self.normuon_beta2**t)) if self.normuon_norm else 1.0
            )

            can_steady_fast = (
                self.decomp_mode == "it_cancels"
                and plan.is_single_cuda_device
                and t > 1
                and not scheduled_refresh
                and not any_deg
                and all_group_grads_present
                and uniform_dt
                and uniform_nor_steps
                and all(
                    (mb.all_fp32_params or mb.all_bf16_params)
                    and all(p.is_contiguous() for p in mb.params)
                    for mb in plan.matrix_buckets
                )
            )

            if can_steady_fast:
                next_dt = plan.dim_buckets[0].dt + 1
                for db in plan.dim_buckets:
                    db.dt = next_dt
                plan.rng_counter += 1
                assert plan.rng_seed_buf is not None and plan.rng_seed_cpu is not None
                step_seed = (
                    self._base_philox_seed + group_idx * 1_000_003 + plan.rng_counter * 1009
                ) & 0x7FFF_FFFF
                r_slot = plan.rng_seed_cpu[plan.rng_slot & 63]
                plan.rng_slot += 1
                r_slot[0] = step_seed
                plan.rng_seed_buf.copy_(r_slot, non_blocking=True)

                self._populate_step_scalars(
                    plan,
                    beta1=beta1,
                    beta2=beta2,
                    beta2_graft=beta2_graft,
                    inv_bc1=inv_bc1,
                    inv_bc2_graft=inv_bc2_graft,
                    eps_graft=eps_graft,
                    eps_norm=eps_norm,
                    lr=lr,
                    wd_factor=wd_factor,
                    u_post_scale=1.0,
                    alpha=alpha,
                    dt=next_dt,
                    inv_bc2_nor=inv_bc2_nor,
                )

                cur_ptrs = tuple(p.data_ptr() for p in plan.all_params)
                if cur_ptrs != plan.all_param_ptrs_tuple:
                    plan.all_param_ptrs_tuple = cur_ptrs
                    for mb in plan.matrix_buckets:
                        self._refresh_param_ptrs_if_needed(mb)
                    plan.steady_graphs = None
                    plan.steady_graph_meta = None

                graph_meta = (
                    beta2,
                    alpha,
                    self.use_bf16_apply,
                    self.allow_tf32_apply,
                    self.cautious,
                    self.cautious_wd,
                    self.normuon_norm,
                    self.normuon_beta2,
                    self.normuon_eps,
                    self.normuon_axis,
                    bool(torch.backends.cuda.matmul.allow_tf32),
                    cur_ptrs,
                )
                inv_sqrt_k = 1.0 / math.sqrt(float(self.sketch_rank))
                g_detached = [
                    param_as_2d(g.detach(), allow_conv2d=True) for g in all_grads if g is not None
                ]

                if self.use_cudagraph and plan.steady_warmup_done:
                    if plan.steady_graphs is None or plan.steady_graph_meta != graph_meta:
                        g_stats = torch.cuda.CUDAGraph()
                        g_decomp = torch.cuda.CUDAGraph()
                        g_apply = torch.cuda.CUDAGraph()
                        # Capture all 3 subgraphs cleanly (does not mutate state until replay)
                        with torch.cuda.graph(g_stats):
                            self._run_steady_stats_body(plan, beta2, inv_sqrt_k)
                        with torch.cuda.graph(g_decomp):
                            self._run_steady_decomp_body(plan)
                        with torch.cuda.graph(g_apply):
                            self._run_steady_apply_body(plan, alpha)
                        plan.steady_graphs = (g_stats, g_decomp, g_apply)
                        plan.steady_graph_meta = graph_meta

                    g_stats, g_decomp, g_apply = plan.steady_graphs
                    with recorder.record("stats_ms"):
                        torch._foreach_copy_(plan.all_G_views, g_detached)
                        g_stats.replay()
                    with recorder.record("decomp_ms"):
                        g_decomp.replay()
                    with recorder.record("apply_ms"):
                        g_apply.replay()
                else:
                    # First steady-state step warms up Triton JIT + cuBLAS handles cleanly
                    with recorder.record("stats_ms"):
                        torch._foreach_copy_(plan.all_G_views, g_detached)
                        self._run_steady_stats_body(plan, beta2, inv_sqrt_k)
                    with recorder.record("decomp_ms"):
                        self._run_steady_decomp_body(plan)
                    with recorder.record("apply_ms"):
                        self._run_steady_apply_body(plan, alpha)
                    plan.steady_warmup_done = True

                if self.normuon_norm:
                    for mb in plan.matrix_buckets:
                        mb.nor_steps = [s + 1 for s in mb.nor_steps]
                for p in plan.all_params:
                    self.state[p]["step"] = t
                continue

            # -----------------------------------------------------------------
            # General path (step 1, refresh steps, eigh mode, partial grads, CPU)
            # -----------------------------------------------------------------
            if plan.scalars_buf is not None:
                self._populate_step_scalars(
                    plan,
                    beta1=beta1,
                    beta2=beta2,
                    beta2_graft=beta2_graft,
                    inv_bc1=inv_bc1,
                    inv_bc2_graft=inv_bc2_graft,
                    eps_graft=eps_graft,
                    eps_norm=eps_norm,
                    lr=lr,
                    wd_factor=wd_factor,
                    u_post_scale=inv_bc1 if self.decomp_mode == "eigh" else 1.0,
                    alpha=alpha,
                    dt=0,
                    inv_bc2_nor=inv_bc2_nor,
                )

            bucket_active: list[tuple[bool, list[bool] | None]] = []
            inv_sqrt_k = 1.0 / math.sqrt(float(self.sketch_rank))

            if (
                self.decomp_mode == "it_cancels"
                and t > 1
                and plan.rng_seed_buf is not None
                and plan.rng_seed_cpu is not None
            ):
                plan.rng_counter += 1
                step_seed = (
                    self._base_philox_seed + group_idx * 1_000_003 + plan.rng_counter * 1009
                ) & 0x7FFF_FFFF
                r_slot = plan.rng_seed_cpu[plan.rng_slot & 63]
                plan.rng_slot += 1
                r_slot[0] = step_seed
                plan.rng_seed_buf.copy_(r_slot, non_blocking=True)

            # -----------------------------------------------------------------
            # Phase 1: stats_ms (Momentum, Adam Grafting, Sketches, Cov EMA)
            # -----------------------------------------------------------------
            with recorder.record("stats_ms"):
                if all_group_grads_present and plan.is_single_cuda_device:
                    torch._foreach_copy_(
                        plan.all_G_views,
                        [
                            param_as_2d(g.detach(), allow_conv2d=True)
                            for g in all_grads
                            if g is not None
                        ],
                    )

                for b_idx, mb in enumerate(plan.matrix_buckets):
                    if all_group_grads_present and plan.is_single_cuda_device:
                        all_present, active_mask = True, None
                    else:
                        all_present, active_mask = _stack_grads_fp32(
                            mb.params, mb.G_buf, mb.G_views
                        )

                    if not all_present and active_mask == []:
                        bucket_active.append((False, []))
                        if self.decomp_mode == "it_cancels" and t > 1:
                            assert mb.left_bucket.Z is not None and mb.right_bucket.Z is not None
                            mb.left_bucket.Z[mb.left_slice].zero_()
                            mb.right_bucket.Z[mb.right_slice].zero_()
                        continue

                    bucket_active.append((True, active_mask))
                    G = mb.G_buf

                    if all_present:
                        if plan.scalars_buf is not None:
                            fused_shampoo_mom_graft_(
                                G,
                                mb.M,
                                mb.V,
                                mb.partial_buf,
                                mb.graft_norms,
                                plan.scalars_buf,
                                use_grafting=self.use_grafting,
                            )
                        else:
                            mb.M.lerp_(G, 1.0 - beta1)
                            if self.use_grafting:
                                assert mb.V is not None and mb.graft_norms is not None
                                mb.V.mul_(beta2_graft).addcmul_(G, G, value=1.0 - beta2_graft)
                                denom = (mb.V * inv_bc2_graft).sqrt_().add_(eps_graft)
                                mb.graft_norms.copy_(
                                    torch.linalg.vector_norm((mb.M * inv_bc1) / denom, dim=(1, 2))
                                )
                    else:
                        assert active_mask is not None
                        mask_t = torch.tensor(active_mask, device=mb.device, dtype=torch.bool)
                        mask_3d = mask_t[:, None, None]
                        mb.M.copy_(
                            torch.where(mask_3d, mb.M * beta1 + (1.0 - beta1) * G, mb.M)
                        )
                        if self.use_grafting:
                            assert mb.V is not None and mb.graft_norms is not None
                            mb.V.copy_(
                                torch.where(
                                    mask_3d,
                                    mb.V * beta2_graft + (1.0 - beta2_graft) * (G * G),
                                    mb.V,
                                )
                            )
                            denom = (mb.V * inv_bc2_graft).sqrt_().add_(eps_graft)
                            mb.graft_norms.copy_(
                                torch.linalg.vector_norm((mb.M * inv_bc1) / denom, dim=(1, 2))
                            )

                    # Kronecker factor covariance accumulation
                    if t == 1:
                        with no_tf32():
                            torch.bmm(G, G.mT, out=mb.left_bucket.S[mb.left_slice])
                            torch.bmm(G.mT, G, out=mb.right_bucket.S[mb.right_slice])
                    elif self.decomp_mode == "eigh":
                        if all_present:
                            mb.left_bucket.S[mb.left_slice].baddbmm_(
                                G, G.mT, beta=beta2, alpha=1.0 - beta2
                            )
                            mb.right_bucket.S[mb.right_slice].baddbmm_(
                                G.mT, G, beta=beta2, alpha=1.0 - beta2
                            )
                        else:
                            assert active_mask is not None
                            for i, is_act in enumerate(active_mask):
                                if is_act:
                                    gi = G[i]
                                    mb.left_bucket.S[mb.left_slice.start + i].addmm_(
                                        gi, gi.T, beta=beta2, alpha=1.0 - beta2
                                    )
                                    mb.right_bucket.S[mb.right_slice.start + i].addmm_(
                                        gi.T, gi, beta=beta2, alpha=1.0 - beta2
                                    )
                    else:
                        assert mb.left_bucket.Z is not None and mb.right_bucket.Z is not None
                        if plan.rng_seed_buf is not None and mb.omega_r is not None and mb.omega_l is not None:
                            if self.sketch_mode == "ortho":
                                fill_ortho_rademacher_philox_(
                                    mb.omega_r,
                                    plan.rng_seed_buf,
                                    scale=math.sqrt(float(mb.n) / float(self.sketch_rank)),
                                    seed_offset=2 * b_idx,
                                    gram_buf=mb.gram_r_buf,
                                    eye_k=mb.eye_k,
                                )
                                fill_ortho_rademacher_philox_(
                                    mb.omega_l,
                                    plan.rng_seed_buf,
                                    scale=math.sqrt(float(mb.m) / float(self.sketch_rank)),
                                    seed_offset=2 * b_idx + 1,
                                    gram_buf=mb.gram_l_buf,
                                    eye_k=mb.eye_k,
                                )
                            else:
                                fill_rademacher_philox_(
                                    mb.omega_r, plan.rng_seed_buf, inv_sqrt_k, seed_offset=2 * b_idx
                                )
                                fill_rademacher_philox_(
                                    mb.omega_l, plan.rng_seed_buf, inv_sqrt_k, seed_offset=2 * b_idx + 1
                                )
                            with no_tf32():
                                torch.bmm(G, mb.omega_r, out=mb.left_bucket.Z[mb.left_slice])
                                torch.bmm(G.mT, mb.omega_l, out=mb.right_bucket.Z[mb.right_slice])
                        else:
                            gen = self._get_generator(mb.device)
                            if self.sketch_mode == "ortho" and mb.omega_r is not None and mb.omega_l is not None:
                                b_r = torch.randint(
                                    0, 2, mb.omega_r.shape, device=mb.device, dtype=torch.int8, generator=gen
                                )
                                b_l = torch.randint(
                                    0, 2, mb.omega_l.shape, device=mb.device, dtype=torch.int8, generator=gen
                                )
                                mb.omega_r.copy_(b_r.to(torch.float32).mul_(2.0).sub_(1.0))
                                mb.omega_l.copy_(b_l.to(torch.float32).mul_(2.0).sub_(1.0))
                                orthogonalize_sketch_columns_(
                                    mb.omega_r,
                                    scale=math.sqrt(float(mb.n) / float(self.sketch_rank)),
                                    gram_buf=mb.gram_r_buf,
                                    eye_k=mb.eye_k,
                                )
                                orthogonalize_sketch_columns_(
                                    mb.omega_l,
                                    scale=math.sqrt(float(mb.m) / float(self.sketch_rank)),
                                    gram_buf=mb.gram_l_buf,
                                    eye_k=mb.eye_k,
                                )
                                with no_tf32():
                                    torch.bmm(G, mb.omega_r, out=mb.left_bucket.Z[mb.left_slice])
                                    torch.bmm(G.mT, mb.omega_l, out=mb.right_bucket.Z[mb.right_slice])
                            else:
                                z_l, z_r = sample_rademacher_sketch(
                                    G, self.sketch_rank, generator=gen
                                )
                                mb.left_bucket.Z[mb.left_slice].copy_(z_l)
                                mb.right_bucket.Z[mb.right_slice].copy_(z_r)

                        if self.exact_cov_tracking:
                            S_l = mb.left_bucket.S[mb.left_slice]
                            S_r = mb.right_bucket.S[mb.right_slice]
                            if all_present and mb.M_bf16 is not None:
                                mb.M_bf16.copy_(G)
                                fused_bf16_syrk_ema_(
                                    S_l, mb.M_bf16, beta=beta2, alpha=1.0 - beta2, transpose_a=False
                                )
                                fused_bf16_syrk_ema_(
                                    S_r, mb.M_bf16, beta=beta2, alpha=1.0 - beta2, transpose_a=True
                                )
                            elif all_present:
                                S_l.baddbmm_(G, G.mT, beta=beta2, alpha=1.0 - beta2)
                                S_r.baddbmm_(G.mT, G, beta=beta2, alpha=1.0 - beta2)
                                symmetrize_inplace_(S_l)
                                symmetrize_inplace_(S_r)
                            else:
                                assert active_mask is not None
                                for i, is_act in enumerate(active_mask):
                                    if is_act:
                                        gi = G[i]
                                        S_l[i].addmm_(gi, gi.T, beta=beta2, alpha=1.0 - beta2)
                                        S_r[i].addmm_(gi.T, gi, beta=beta2, alpha=1.0 - beta2)
                                symmetrize_inplace_(S_l)
                                symmetrize_inplace_(S_r)

                    for idx_p, p in enumerate(mb.params):
                        if all_present or (active_mask is not None and active_mask[idx_p]):
                            self.state[p]["step"] = t

                if self.decomp_mode == "it_cancels" and t > 1:
                    if not self.exact_cov_tracking:
                        for db in plan.dim_buckets:
                            assert db.Z is not None
                            fused_sym_rankk_ema_(db.S, db.Z, beta=beta2, alpha=1.0 - beta2)
                    # Full-rank warm-start recovery for any slice that was all-zero/degenerate
                    # (e.g., Step 2 under --lm-head-zero-init): initialize S = G G^T / G^T G
                    # instead of 0.05 * Z Z^T so all ranks exit degenerate state simultaneously!
                    if any_deg:
                        with no_tf32():
                            for mb, (is_active, _) in zip(plan.matrix_buckets, bucket_active):
                                if not is_active:
                                    continue
                                G = mb.G_buf
                                if mb.left_bucket.has_degenerate_anchor:
                                    assert mb.left_bucket.degenerate_mask is not None
                                    deg_l = mb.left_bucket.degenerate_mask[mb.left_slice]
                                    if bool(deg_l.any().item()):
                                        g_full_l = torch.bmm(G, G.mT)
                                        s_l = mb.left_bucket.S[mb.left_slice]
                                        s_l.copy_(torch.where(deg_l[:, None, None], g_full_l, s_l))
                                if mb.right_bucket.has_degenerate_anchor:
                                    assert mb.right_bucket.degenerate_mask is not None
                                    deg_r = mb.right_bucket.degenerate_mask[mb.right_slice]
                                    if bool(deg_r.any().item()):
                                        g_full_r = torch.bmm(G.mT, G)
                                        s_r = mb.right_bucket.S[mb.right_slice]
                                        s_r.copy_(torch.where(deg_r[:, None, None], g_full_r, s_r))
                elif t == 1:
                    for db in plan.dim_buckets:
                        symmetrize_inplace_(db.S)

            # -----------------------------------------------------------------
            # Phase 2: decomp_ms (Exact eigh OR Batched "It Cancels" Cholesky)
            # -----------------------------------------------------------------
            with recorder.record("decomp_ms"):
                if self.decomp_mode == "eigh":
                    should_update = (t == 1) or ((t - 1) % self.update_freq == 0)
                    if should_update:
                        for db in plan.dim_buckets:
                            p_new = exact_eigh_power(db.S, -alpha, eps=matrix_eps)
                            db.P.copy_(p_new)
                else:
                    # True zero/degenerate threshold (1e-12, NOT matrix_eps=1e-6!) so valid small
                    # 530M clipped-gradient factors (~1e-7..1e-6) do NOT trigger repeated refreshes!
                    deg_thresh = 1e-12
                    refresh_items: list[tuple[_DimBucket, torch.Tensor, torch.Tensor]] = []
                    update_dbs: list[_DimBucket] = []
                    for db in plan.dim_buckets:
                        assert (
                            db.s0 is not None
                            and db.s0_neg_alpha is not None
                            and db.Z is not None
                            and db.Z_scaled is not None
                            and db.z_scale_buf is not None
                            and db.degenerate_mask is not None
                        )
                        need_reanchor = False
                        if db.has_degenerate_anchor and not scheduled_refresh:
                            s_nonzero = estimate_max_eigenvalue(db.S) > deg_thresh
                            need_reanchor = bool((db.degenerate_mask & s_nonzero).any().item())
                        is_refresh = scheduled_refresh or need_reanchor

                        if is_refresh:
                            if t > 1:
                                symmetrize_inplace_(db.S)
                            sigmas, _, _ = self._get_poles(alpha, db.device)
                            raw_s0 = estimate_max_eigenvalue(db.S)
                            deg_mask = raw_s0 <= deg_thresh
                            db.degenerate_mask.copy_(deg_mask)
                            db.has_degenerate_anchor = bool(deg_mask.any().item())
                            s0 = raw_s0.clamp_min(deg_thresh)
                            db.s0.copy_(s0)
                            db.s0_neg_alpha.copy_(s0.pow(-alpha))

                            s_norm = db.S / s0[:, None, None]
                            s_norm.diagonal(dim1=-2, dim2=-1).add_(self.lmin)
                            db.dt = 0
                            refresh_items.append((db, s_norm, sigmas))
                        else:
                            update_dbs.append(db)

                    if refresh_items:
                        can_par = (
                            len(refresh_items) > 1
                            and plan.is_single_cuda_device
                            and not torch.cuda.is_current_stream_capturing()
                        )
                        if can_par:
                            while len(plan.refresh_streams) < len(refresh_items):
                                plan.refresh_streams.append(torch.cuda.Stream(device=plan.device))
                            main_st = torch.cuda.current_stream(device=plan.device)
                            ev0 = torch.cuda.Event()
                            ev0.record(main_st)
                            done_evs: list[torch.cuda.Event] = []
                            for st, (db, s_norm, sigmas) in zip(plan.refresh_streams, refresh_items):
                                st.wait_event(ev0)
                                with torch.cuda.stream(st):
                                    batched_cholesky_inv_refresh(
                                        s_norm,
                                        shifts=sigmas,
                                        jitter=max(matrix_eps, 1e-6),
                                        out=db.P,
                                        out_bf16=db.P_bf16,
                                        already_sym=True,
                                    )
                                    ev = torch.cuda.Event()
                                    ev.record(st)
                                    done_evs.append(ev)
                            for ev in done_evs:
                                main_st.wait_event(ev)
                        else:
                            for db, s_norm, sigmas in refresh_items:
                                batched_cholesky_inv_refresh(
                                    s_norm,
                                    shifts=sigmas,
                                    jitter=max(matrix_eps, 1e-6),
                                    out=db.P,
                                    out_bf16=db.P_bf16,
                                    already_sym=True,
                                )

                    for db in update_dbs:
                        assert (
                            db.s0 is not None
                            and db.Z is not None
                            and db.Z_scaled is not None
                            and db.z_scale_buf is not None
                        )
                        db.dt += 1
                        gamma_dt = (1.0 - beta2) * (beta2 ** (-db.dt))
                        torch.sqrt(gamma_dt / db.s0, out=db.z_scale_buf.view(-1))
                        torch.mul(db.Z, db.z_scale_buf, out=db.Z_scaled)
                        batched_cholesky_inv_rankk_update_(
                            db.P, db.Z_scaled, out_bf16=db.P_bf16
                        )

            # -----------------------------------------------------------------
            # Phase 3: apply_ms (Precondition, Graft Rescale, Decoupled WD, Step)
            # -----------------------------------------------------------------
            with recorder.record("apply_ms"), _apply_tf32_context(self.allow_tf32_apply):
                q_by_bucket_gen: dict[int, torch.Tensor] | None = None
                if self.decomp_mode == "it_cancels" and self.use_bf16_apply:
                    q_by_bucket_gen = {}
                    for db in plan.dim_buckets:
                        if db.P_bf16 is not None:
                            _, weights_db, c0_db = self._get_poles(alpha, db.device)
                            q_by_bucket_gen[id(db)] = materialize_poles(
                                db.P,
                                weights_db,
                                c0_db,
                                use_bf16_bmm=True,
                                P_bf16=db.P_bf16,
                                out_dtype=torch.bfloat16,
                                use_workspace=True,
                            )

                for mb, (is_active, active_mask) in zip(plan.matrix_buckets, bucket_active):
                    if not is_active:
                        continue
                    self._refresh_param_ptrs_if_needed(mb)

                    p_l = mb.left_bucket.P[mb.left_slice]
                    p_r = mb.right_bucket.P[mb.right_slice]

                    if self.decomp_mode == "eigh":
                        assert mb.Y_buf is not None and mb.U_buf is not None
                        torch.bmm(p_l, mb.M, out=mb.Y_buf)
                        torch.bmm(mb.Y_buf, p_r, out=mb.U_buf)
                        u = mb.U_buf
                    else:
                        _, weights, c0 = self._get_poles(alpha, mb.device)
                        assert (
                            mb.left_bucket.s0_neg_alpha is not None
                            and mb.right_bucket.s0_neg_alpha is not None
                        )
                        eta_l = mb.left_bucket.s0_neg_alpha[mb.left_slice] * (
                            inv_bc1 * (beta2 ** (-alpha * mb.left_bucket.dt))
                        )
                        eta_r = mb.right_bucket.s0_neg_alpha[mb.right_slice] * (
                            beta2 ** (-alpha * mb.right_bucket.dt)
                        )
                        if (
                            q_by_bucket_gen is not None
                            and id(mb.left_bucket) in q_by_bucket_gen
                            and id(mb.right_bucket) in q_by_bucket_gen
                            and mb.M_bf16 is not None
                            and mb.Y_bf16 is not None
                            and mb.U_buf is not None
                            and mb.eta_lr_buf is not None
                        ):
                            q_l = q_by_bucket_gen[id(mb.left_bucket)][mb.left_slice]
                            q_r = q_by_bucket_gen[id(mb.right_bucket)][mb.right_slice]
                            mb.M_bf16.copy_(mb.M)
                            torch.bmm(q_l, mb.M_bf16, out=mb.Y_bf16)
                            torch.bmm(mb.Y_bf16, q_r, out_dtype=torch.float32, out=mb.U_buf)
                            torch.mul(eta_l, eta_r, out=mb.eta_lr_buf.view(-1))
                            mb.U_buf.mul_(mb.eta_lr_buf)
                            u = mb.U_buf
                        else:
                            y = apply_poles_left(
                                p_l,
                                weights,
                                c0,
                                mb.M,
                                scale=eta_l,
                                use_bf16_bmm=self.use_bf16_apply,
                                P_bf16=(
                                    mb.left_bucket.P_bf16[mb.left_slice]
                                    if mb.left_bucket.P_bf16 is not None
                                    else None
                                ),
                            )
                            u = apply_poles_right(
                                p_r,
                                weights,
                                c0,
                                y,
                                scale=eta_r,
                                use_bf16_bmm=self.use_bf16_apply,
                                P_bf16=(
                                    mb.right_bucket.P_bf16[mb.right_slice]
                                    if mb.right_bucket.P_bf16 is not None
                                    else None
                                ),
                            )

                    if self.normuon_norm:
                        assert (
                            mb.nor_v is not None
                            and mb.nor_v_cur is not None
                            and mb.nor_scale is not None
                        )
                        if active_mask is None and all(s == t - 1 for s in mb.nor_steps):
                            mb.nor_steps = [s + 1 for s in mb.nor_steps]
                            inv_bc_arg: torch.Tensor | float = (
                                plan.scalars_buf[12] if plan.scalars_buf is not None else inv_bc2_nor
                            )
                            _apply_normuon_rms_inplace_(
                                u,
                                mb.nor_v,
                                mb.nor_v_cur,
                                mb.nor_scale,
                                inv_bc_arg,
                                beta2=self.normuon_beta2,
                                eps=self.normuon_eps,
                                row_wise=mb.norm_row_wise,
                            )
                        else:
                            act_list = (
                                active_mask if active_mask is not None else [True] * len(mb.params)
                            )
                            _apply_normuon_rms_inplace_(
                                u,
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

                    if self.use_grafting:
                        assert mb.partial_buf is not None and mb.u_norms is not None
                        fused_norm_deterministic_(u, mb.partial_buf, mb.u_norms)
                    if self.cautious:
                        assert mb.cautious_partial_buf is not None and mb.cautious_scales is not None
                        fused_cautious_mask_scale_(
                            u, mb.G_buf, mb.cautious_partial_buf, mb.cautious_scales
                        )

                    if active_mask is None and plan.scalars_buf is not None:
                        fused_shampoo_apply_update_(
                            mb.params,
                            mb.param_ptrs,
                            u,
                            mb.graft_norms,
                            mb.u_norms,
                            plan.scalars_buf,
                            use_grafting=self.use_grafting,
                            all_fp32=mb.all_fp32_params,
                            all_bf16=mb.all_bf16_params,
                            G=mb.G_buf,
                            cautious_scales=mb.cautious_scales,
                            cautious=self.cautious,
                            cautious_wd=self.cautious_wd,
                        )
                    else:
                        u_post = inv_bc1 if self.decomp_mode == "eigh" else 1.0
                        if self.use_grafting:
                            assert mb.graft_norms is not None and mb.u_norms is not None
                            eff_scales = (
                                -lr
                                * (mb.graft_norms / (mb.u_norms * abs(u_post) + eps_norm))
                                * u_post
                            )
                        else:
                            eff_scales = None

                        for idx_p, p in enumerate(mb.params):
                            if active_mask is not None and not active_mask[idx_p]:
                                continue
                            alpha_i = (
                                float(eff_scales[idx_p].item())
                                if eff_scales is not None
                                else (-lr * u_post)
                            )
                            u_i = u[idx_p]
                            if self.cautious and mb.cautious_scales is not None:
                                u_i = torch.where(
                                    (u_i * mb.G_buf[idx_p]) > 0.0,
                                    u_i * mb.cautious_scales[idx_p],
                                    torch.zeros_like(u_i),
                                )
                            p_2d = param_as_2d(p.data, allow_conv2d=True)
                            if p.dtype in (torch.float32, torch.float64):
                                u_p = u_i.to(dtype=p.dtype)
                                if weight_decay != 0.0:
                                    if self.cautious_wd:
                                        p_2d.mul_(torch.where((u_p * p_2d) > 0.0, wd_factor, 1.0))
                                    else:
                                        p_2d.mul_(wd_factor)
                                p_2d.add_(u_p, alpha=alpha_i)
                            else:
                                # Always apply WD + step in FP32 so small lr*wd never underflows BF16
                                p_fp32 = p_2d.float()
                                if weight_decay != 0.0:
                                    if self.cautious_wd:
                                        p_fp32.mul_(torch.where((u_i * p_fp32) > 0.0, wd_factor, 1.0))
                                    else:
                                        p_fp32.mul_(wd_factor)
                                p_fp32.add_(u_i, alpha=alpha_i)
                                p_2d.copy_(p_fp32)

        timings = recorder.collect(keys=_MATRIX_TIMING_KEYS, lazy=True)
        self.last_step_timings = timings
        return timings


def _build_shampoo_hybrid(
    *,
    default_mode: str,
    default_update_freq: int,
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
    default_sketch_rank: int = 4,
    default_exact_cov_tracking: bool = False,
    default_sketch_mode: str = "rademacher",
    default_cautious: bool = False,
    default_cautious_wd: bool = False,
    default_normuon_norm: bool = False,
) -> HybridOptimizer:
    owned_specs = select_owned_specs(partition, sharding, shard_optimizer)
    owned_params = [spec.param for spec in owned_specs]

    mode = str(kwargs.get("decomp_mode", default_mode)).lower()
    beta1 = float(kwargs.get("beta1", betas[0]))
    beta2 = float(kwargs.get("beta2", betas[1]))
    beta2_graft = float(kwargs.get("beta2_graft", beta2))
    default_matrix_eps = (
        1e-6 if math.isclose(eps, 1e-8, rel_tol=0.0, abs_tol=1e-15) else float(eps)
    )
    matrix_eps = float(kwargs.get("matrix_eps", kwargs.get("eps", default_matrix_eps)))
    eps_graft = float(kwargs.get("eps_graft", 1e-8))
    eps_norm = float(kwargs.get("eps_norm", 1e-12))
    alpha = float(kwargs.get("alpha", 0.25))
    update_freq = int(
        kwargs.get(
            "update_freq",
            kwargs.get(
                "T_inv",
                default_update_freq if mode == default_mode else (10 if mode == "eigh" else 1),
            ),
        )
    )
    refresh_freq = int(kwargs.get("refresh_freq", kwargs.get("q_ref", 25)))
    q_poles = int(kwargs.get("q_poles", kwargs.get("q", 4)))
    sketch_rank = int(kwargs.get("sketch_rank", kwargs.get("k", default_sketch_rank)))
    lmin = float(kwargs.get("lmin", 1e-4))
    lmax = float(kwargs.get("lmax", 4.0))
    use_grafting = bool(kwargs.get("use_grafting", True))
    use_bf16_apply = bool(kwargs.get("use_bf16_apply", True))
    allow_tf32_apply = bool(kwargs.get("allow_tf32_apply", True))
    exact_cov_tracking = bool(kwargs.get("exact_cov_tracking", default_exact_cov_tracking))
    sketch_mode = str(kwargs.get("sketch_mode", default_sketch_mode))
    cautious = bool(kwargs.get("cautious", default_cautious))
    cautious_wd = bool(kwargs.get("cautious_wd", default_cautious_wd))
    normuon_norm = bool(kwargs.get("normuon_norm", default_normuon_norm))
    normuon_beta2 = float(kwargs.get("normuon_beta2", 0.95))
    normuon_eps = float(kwargs.get("normuon_eps", 1e-10))
    normuon_axis = str(kwargs.get("normuon_axis", "long"))
    seed_val = kwargs.get("seed", 42)
    seed = None if seed_val is None else int(seed_val)
    profile_timings = bool(kwargs.get("profile_timings", True))
    use_cudagraph = bool(kwargs.get("use_cudagraph", True))

    matrix_opt: ShampooOptimizer | None = None
    if owned_params:
        matrix_opt = ShampooOptimizer(
            [
                {
                    "params": owned_params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "group_name": "matrix_2d",
                    "is_aux": False,
                }
            ],
            lr=lr,
            betas=(beta1, beta2),
            beta2_graft=beta2_graft,
            eps=matrix_eps,
            eps_graft=eps_graft,
            eps_norm=eps_norm,
            weight_decay=weight_decay,
            alpha=alpha,
            decomp_mode=mode,
            update_freq=update_freq,
            refresh_freq=refresh_freq,
            q_poles=q_poles,
            sketch_rank=sketch_rank,
            lmin=lmin,
            lmax=lmax,
            use_grafting=use_grafting,
            use_bf16_apply=use_bf16_apply,
            allow_tf32_apply=allow_tf32_apply,
            exact_cov_tracking=exact_cov_tracking,
            sketch_mode=sketch_mode,
            cautious=cautious,
            cautious_wd=cautious_wd,
            normuon_norm=normuon_norm,
            normuon_beta2=normuon_beta2,
            normuon_eps=normuon_eps,
            normuon_axis=normuon_axis,
            seed=seed,
            profile_timings=profile_timings,
            use_cudagraph=use_cudagraph,
        )

    aux_betas_raw = kwargs.get("aux_betas", (0.9, 0.95))
    aux_betas = (float(aux_betas_raw[0]), float(aux_betas_raw[1]))
    aux_eps = float(kwargs.get("aux_eps", 1e-8))

    return build_hybrid_matrix_optimizer(
        matrix_opt=matrix_opt,
        partition=partition,
        sharding=sharding,
        aux_lr=aux_lr,
        embed_weight_decay=embed_weight_decay,
        aux_betas=aux_betas,
        aux_eps=aux_eps,
        shard_optimizer=shard_optimizer,
        handles_own_sync=False,
    )


@register_optimizer("shampoo_eigh")
def build_shampoo_eigh_optimizer(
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
    return _build_shampoo_hybrid(
        default_mode="eigh",
        default_update_freq=10,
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
    )


@register_optimizer("shampoo_fast")
def build_shampoo_fast_optimizer(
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
    return _build_shampoo_hybrid(
        default_mode="it_cancels",
        default_update_freq=1,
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
    )


@register_optimizer("nor_shampoo")
def build_nor_shampoo_optimizer(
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
    """Build NorShampoo: Fast 'It Cancels' Shampoo + Frobenius-preserving per-neuron EMA RMS norm."""
    return _build_shampoo_hybrid(
        default_mode="it_cancels",
        default_update_freq=1,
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
        default_sketch_rank=8,
        default_exact_cov_tracking=True,
        default_sketch_mode="ortho",
        default_cautious=True,
        default_normuon_norm=True,
    )


__all__ = [
    "ShampooOptimizer",
    "sample_rademacher_sketch",
    "build_shampoo_eigh_optimizer",
    "build_shampoo_fast_optimizer",
    "build_nor_shampoo_optimizer",
]
