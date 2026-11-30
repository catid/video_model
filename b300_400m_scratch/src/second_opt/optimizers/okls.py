"""Online KL Shampoo (OKLS) optimizers: Exact `eigh`, Official Scaled-CANS, and Fast "It Cancels".

Implements Section 4 and Appendix A.2 of `docs/algorithm_spec.md` (verified against
arXiv:2509.03378 and Tilde Research's `online-kl-shampoo-release`):
  - Exact OKLS equations:
      * Step-0 balanced warm start (`init_okls_covariances`)
      * Nesterov momentum with exact variance correction `c_mom = v_nesterov^(-1/2)`
      * Coupled KL covariance EMAs `S_a`, `S_b` with `1/n` and `1/m` normalization
      * Two-sided whitening `U_t = P_{a,t} N_t P_{b,t}` (no Adam grafting)
      * muP shape scaling `s_shape = sqrt(m/n) / (sqrt(m) + sqrt(n))`
      * AdamC decoupled weight decay `wd_eff = wd * lr * (lr / peak_lr)` using group's `base_lr`
  - Three decomposition backends (`decomp_mode`):
      * `"eigh"`: Periodic or per-step exact `eigh` inverse square root (`power=-0.5`)
      * `"cans"`: Official 10-step Scaled-CANS coupled Newton-Schulz in FP16 with FP32
        accumulation / residuals (`CANS_COEFFS`, `_M=16384`, `_Z_MAX`, `_Y_MAX`, `_P_MAX`),
        B300-tuned with pre-allocated FP16/FP32 scratch workspaces and fused Triton
        residual-update+cast & final symmetrization kernels (zero allocations per step).
      * `"it_cancels"`: Fast "It Cancels" Rational-Cholesky OKLS (`alpha=0.5`, `q=4`
        Zolotarev-Lawson poles on `[1e-4, 4.0]`, `k=4` KL-coupled Rademacher sketches,
        zero-staleness `update_freq=1`, periodic Cholesky refresh every `refresh_freq=25`),
        shape-bucketed into contiguous `(M, q, r, r)` factor tensors across all owned layers.

B300 Optimizations:
  - Single-kernel `_foreach_copy_` grad staging, zero-alloc Philox Rademacher sketches,
    in-place tiled Triton symmetrization, fused single-pass Nesterov momentum, fused
    AdamC + muP FP32/BF16 parameter write-back, and zero-alloc fused Scaled-CANS.
  - Event-pooled, stream-local `StepTimingRecorder` (zero mid-step syncs, `profile_timings` toggle).
  - Steady-state 3-phase CUDA Graph capture (`use_cudagraph=True` with automatic safe fallback)
    for both `okls_fast` and `okls_cans`.

Registers with `second_opt.train.OPTIMIZER_REGISTRY`:
  - `okls_eigh`: Standard exact `eigh` OKLS (`update_freq=10` default, overridable)
  - `okls_cans`: Official 10-step Scaled-CANS OKLS (`update_freq=1` default)
  - `okls_fast`: Fast "It Cancels" Rational-Cholesky OKLS (`q_poles=4`, `sketch_rank=4`, `refresh_freq=25`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import torch

from second_opt.distributed import ShardingPlan
from second_opt.model import ParameterPartition
from second_opt.optimizers.common import (
    StepTimingRecorder,
    _EventGuardedPinnedRing,
    _safe_scale_tensor,
    _supports_host_tma,
    build_hybrid_matrix_optimizer,
    exact_eigh_power,
    fill_ortho_rademacher_philox_,
    fill_rademacher_philox_,
    fused_bf16_syrk_ema_,
    fused_cans_dual_axpby_cast_,
    fused_cans_final_sym_scale_,
    fused_cans_single_axpby_cast_,
    fused_cans_step0_init_,
    fused_cautious_mask_scale_,
    fused_okls_nesterov_,
    fused_okls_param_update_,
    fused_sym_rankk_ema_,
    is_flat_contiguous,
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
from second_opt.train import HybridOptimizer, register_optimizer

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_MATRIX_TIMING_KEYS = ("stats_ms", "decomp_ms", "apply_ms")


if _HAS_TRITON:

    @triton.jit
    def _okls_guarded_copy_kernel(
        Src_ptr,
        Dst_ptr,
        Ok_ptr,             # (M,) int32: 1 = accept slice, 0 = keep Dst unchanged
        n_per_slice,
        blocks_per_slice,
        BLOCK: tl.constexpr,
    ):
        """Self-healing refresh commit: copy slice `s` of `Src` into `Dst` only if `Ok[s] != 0`."""
        pid = tl.program_id(0)
        s = pid // blocks_per_slice
        ok = tl.load(Ok_ptr + s)
        if ok == 0:
            return
        b = pid - s * blocks_per_slice
        offs = b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_per_slice
        base = s.to(tl.int64) * n_per_slice
        v = tl.load(Src_ptr + base + offs, mask=mask, eviction_policy="evict_first")
        tl.store(Dst_ptr + base + offs, v, mask=mask)

    @triton.jit
    def _okls_stack_scale_kernel(
        G_ptrs_ptr,
        Dst_ptrs_ptr,
        Dst_bf16_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        ClipScale_ptr,
        WRITE_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch fused OKLS grad stack + Pass-1 `clip_scale` multiply (+ optional BF16 shadow write)."""
        pid = tl.program_id(0)
        t_idx = tl.load(BlkTIdx_ptr + pid)
        start = tl.load(BlkOff_ptr + pid)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el
        scale = tl.load(ClipScale_ptr)
        src_ptr = tl.load(G_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        dst_ptr = tl.load(Dst_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        g = tl.load(src_ptr + offs, mask=mask, other=0.0)
        g_scaled = tl.where(scale == 0.0, 0.0, g * scale)
        tl.store(dst_ptr + offs, g_scaled, mask=mask)
        if WRITE_BF16:
            dst_bf_ptr = tl.load(Dst_bf16_ptrs_ptr + t_idx).to(tl.pointer_type(tl.bfloat16))
            tl.store(dst_bf_ptr + offs, g_scaled.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _okls_stack_copy_kernel(
        G_ptrs_ptr,
        Dst_ptrs_ptr,
        Dst_bf16_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        WRITE_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch CUDAGraph-safe OKLS grad stack (no `clip_scale`, + optional BF16 shadow write)."""
        pid = tl.program_id(0)
        t_idx = tl.load(BlkTIdx_ptr + pid)
        start = tl.load(BlkOff_ptr + pid)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_el
        src_ptr = tl.load(G_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        dst_ptr = tl.load(Dst_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        g = tl.load(src_ptr + offs, mask=mask, other=0.0)
        tl.store(dst_ptr + offs, g, mask=mask)
        if WRITE_BF16:
            dst_bf_ptr = tl.load(Dst_bf16_ptrs_ptr + t_idx).to(tl.pointer_type(tl.bfloat16))
            tl.store(dst_bf_ptr + offs, g.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _okls_syrk_ema_epilogue_kernel(
        S_ptr,      # (M, R, R) FP32 in-place
        T_ptr,      # (M, R, R) FP32 from cuBLAS bmm(Y, Y.mT)
        Alpha_ptr,  # (M,) FP32 per-matrix alpha_vec
        beta,
        diag_add,
        R,
        BLOCK: tl.constexpr,
    ):
        """Fused symmetric covariance EMA epilogue: `S = beta * S + alpha[m] * T + diag_add * I`."""
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1).to(tl.int64)
        alpha = tl.load(Alpha_ptr + pid_m)
        r64 = tl.full((), R, tl.int64)
        rr = r64 * r64
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < rr
        base = pid_m * rr + offs
        sv = tl.load(S_ptr + base, mask=mask, other=0.0)
        tv = tl.load(T_ptr + base, mask=mask, other=0.0)
        row = offs // r64
        col = offs - row * r64
        out = beta * sv + alpha * tv + tl.where(row == col, diag_add, 0.0)
        tl.store(S_ptr + base, out, mask=mask)


class _CachedOKLSGradStackScaler:
    """Cached 1-launch Triton grad stack + `clip_scale` multiply using a 64-slot pinned ring."""

    def __init__(self, device: torch.device, block_size: int = 4096) -> None:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.block_size = int(block_size)
        self._cached_key: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self._cached_bf16_ptrs: tuple[int, ...] | None = None
        self._cached_g_ptrs: tuple[int, ...] | None = None
        self._alloc_gen: int = 0
        self._total_blocks: int = 0
        self._g_ptrs_dev: torch.Tensor | None = None
        self._dst_ptrs_dev: torch.Tensor | None = None
        self._dst_bf16_ptrs_dev: torch.Tensor | None = None
        self._write_bf16: bool = False
        self._sizes_dev: torch.Tensor | None = None
        self._blk_tidx_dev: torch.Tensor | None = None
        self._blk_off_dev: torch.Tensor | None = None
        self._g_ptr_ring: _EventGuardedPinnedRing | None = None

    @torch.no_grad()
    def prepare_ptrs(
        self,
        dst_list: list[torch.Tensor],
        src_list: list[torch.Tensor],
        clip_scale: torch.Tensor | None,
        *,
        dst_bf16_list: list[torch.Tensor] | None = None,
    ) -> bool:
        """Prepare static block schedule & async-copy changed grad pointers via 64-slot pinned ring.

        Must run OUTSIDE CUDAGraph capture/replay; returns True iff `launch(clip_scale)` can
        then run inside the captured CUDAGraph. Never reallocates base schedule tensors when
        `dst_bf16_list` toggles between steady (`N_bf16`) and refresh (`None`) steps!
        """
        if not dst_list:
            return False
        can_triton = (
            _HAS_TRITON
            and self.device.type == "cuda"
            and (clip_scale is None or clip_scale.device == self.device)
            and all(
                d.device == self.device
                and s.device == self.device
                and d.dtype == torch.float32
                and s.dtype == torch.float32
                and d.is_contiguous()
                and s.is_contiguous()
                for d, s in zip(dst_list, src_list)
            )
        )
        if not can_triton:
            self._write_bf16 = False
            return False

        use_bf16 = bool(
            dst_bf16_list is not None
            and len(dst_bf16_list) == len(dst_list)
            and all(
                b.device == self.device
                and b.dtype == torch.bfloat16
                and b.is_contiguous()
                and b.numel() == d.numel()
                for b, d in zip(dst_bf16_list, dst_list)
            )
        )

        sizes = tuple(int(d.numel()) for d in dst_list)
        dst_ptrs = tuple(int(d.data_ptr()) for d in dst_list)
        g_ptrs = tuple(int(s.data_ptr()) for s in src_list)
        sched_key = (sizes, dst_ptrs)
        if sched_key != self._cached_key:
            block = self.block_size
            blk_tidx: list[int] = []
            blk_off: list[int] = []
            for tidx, n_el in enumerate(sizes):
                n_blks = (n_el + block - 1) // block
                for b in range(n_blks):
                    blk_tidx.append(tidx)
                    blk_off.append(b * block)
            n_t = len(sizes)
            self._total_blocks = len(blk_tidx)
            self._g_ptrs_dev = torch.empty((n_t,), device=self.device, dtype=torch.int64)
            self._dst_ptrs_dev = torch.tensor(dst_ptrs, device=self.device, dtype=torch.int64)
            self._dst_bf16_ptrs_dev = None
            self._cached_bf16_ptrs = None
            self._sizes_dev = torch.tensor(sizes, device=self.device, dtype=torch.int32)
            self._blk_tidx_dev = torch.tensor(blk_tidx, device=self.device, dtype=torch.int32)
            self._blk_off_dev = torch.tensor(blk_off, device=self.device, dtype=torch.int32)
            self._g_ptr_ring = _EventGuardedPinnedRing(n_t, torch.int64, self.device)
            self._cached_key = sched_key
            self._cached_g_ptrs = None
            self._alloc_gen += 1

        if use_bf16 and dst_bf16_list is not None:
            bf16_ptrs = tuple(int(b.data_ptr()) for b in dst_bf16_list)
            if bf16_ptrs != self._cached_bf16_ptrs or self._dst_bf16_ptrs_dev is None:
                self._dst_bf16_ptrs_dev = torch.tensor(
                    bf16_ptrs, device=self.device, dtype=torch.int64
                )
                self._cached_bf16_ptrs = bf16_ptrs
                self._alloc_gen += 1
            self._write_bf16 = True
        else:
            self._write_bf16 = False

        if g_ptrs != self._cached_g_ptrs:
            assert self._g_ptrs_dev is not None and self._g_ptr_ring is not None
            self._g_ptr_ring.copy_to_device(g_ptrs, self._g_ptrs_dev)
            self._cached_g_ptrs = g_ptrs
        return self._total_blocks > 0

    @torch.no_grad()
    def launch(self, clip_scale: torch.Tensor | None) -> None:
        """100% CUDAGraph-capturable 1-launch grad stack (+ optional `clip_scale` & BF16 shadow write)."""
        assert (
            self._g_ptrs_dev is not None
            and self._dst_ptrs_dev is not None
            and self._sizes_dev is not None
            and self._blk_tidx_dev is not None
            and self._blk_off_dev is not None
        )
        bf16_ptrs_arg = (
            self._dst_bf16_ptrs_dev
            if (self._write_bf16 and self._dst_bf16_ptrs_dev is not None)
            else self._dst_ptrs_dev
        )
        if clip_scale is not None:
            _okls_stack_scale_kernel[(self._total_blocks,)](
                self._g_ptrs_dev,
                self._dst_ptrs_dev,
                bf16_ptrs_arg,
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                clip_scale,
                WRITE_BF16=self._write_bf16,
                BLOCK=self.block_size,
                num_warps=8,
            )
        else:
            _okls_stack_copy_kernel[(self._total_blocks,)](
                self._g_ptrs_dev,
                self._dst_ptrs_dev,
                bf16_ptrs_arg,
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                WRITE_BF16=self._write_bf16,
                BLOCK=self.block_size,
                num_warps=8,
            )

    @torch.no_grad()
    def stack_and_scale(
        self,
        dst_list: list[torch.Tensor],
        src_list: list[torch.Tensor],
        clip_scale: torch.Tensor | None,
    ) -> None:
        if not dst_list:
            return
        if self.prepare_ptrs(dst_list, src_list, clip_scale):
            self.launch(clip_scale)
            return
        if clip_scale is not None:
            for dst, src in zip(dst_list, src_list):
                dst.copy_(_safe_scale_tensor(src.to(torch.float32), clip_scale))
        else:
            torch._foreach_copy_(dst_list, src_list)

# =============================================================================
# Official Scaled-CANS Coupled Newton-Schulz Constants (Appendix A.2, arXiv:2506.10935)
# =============================================================================

CANS_COEFFS: list[tuple[float, float]] = [
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
]

_M: float = 16384.0
_Z_MAX: list[float] = [
    1.0,
    5.183,
    13.403,
    34.409,
    86.731,
    209.09,
    457.55,
    850.85,
    1352.0,
    2035.0,
    3052.5,
]
_Y_MAX: list[float] = [1.0, 1.297, 1.726, 1.473, 1.545, 1.415, 1.273, 1.148, 1.0, 1.0, 1.0]
_P_MAX: list[float] = [1.0, 3.98, 3.95, 3.88, 3.71, 3.32, 2.60, 1.73, 1.15, 1.008, 1.0]

_S_Z: list[float] = [_M / z for z in _Z_MAX]
_S_Y: list[float] = [_M / y for y in _Y_MAX]
_S_P: list[float] = [_M / p for p in _P_MAX]

# Precomputed Step-0 constants
_ALPHA_Y_0: float = CANS_COEFFS[0][1] * _S_Y[1] / (_S_Y[0] ** 2)
_BETA_Y_0: float = CANS_COEFFS[0][0] * _S_Y[1] / _S_Y[0]
_Z_SCALE_0: float = CANS_COEFFS[0][1] * _S_Z[1] / _S_Y[0]
_Z_DIAG_ADD_0: float = CANS_COEFFS[0][0] * _S_Z[1]

# Precomputed Steps 1-9 constants (with 1/_S_Z[10] fused into Step 9 Z coefficients)
_ALPHA_P: list[float] = []
_ALPHA_Y: list[float] = []
_BETA_Y: list[float] = []
_ALPHA_Z: list[float] = []
_BETA_Z: list[float] = []
for _k in range(1, 10):
    _a, _b = CANS_COEFFS[_k]
    _ALPHA_P.append(_S_P[_k] / (_S_Z[_k] * _S_Y[_k]))
    _ALPHA_Y.append(_b * _S_Y[_k + 1] / (_S_Y[_k] * _S_P[_k]))
    _BETA_Y.append(_a * _S_Y[_k + 1] / _S_Y[_k])
    _ALPHA_Z.append(_b * _S_Z[_k + 1] / (_S_Z[_k] * _S_P[_k]))
    _BETA_Z.append(_a * _S_Z[_k + 1] / _S_Z[_k])

_ALPHA_Z[8] /= _S_Z[10]
_BETA_Z[8] /= _S_Z[10]

# Default OKLS hyperparameters (Spec Section 4.1)
OKLS_DEFAULT_LR: float = 0.09434
OKLS_DEFAULT_BETA1: float = 0.9684
OKLS_DEFAULT_BETA2: float = 0.9482
OKLS_DEFAULT_EPS: float = 1e-9
OKLS_DEFAULT_WD: float = 0.0303


@dataclass
class _CansWorkspace:
    """Pre-allocated FP32/FP16 scratch buffers for zero-allocation Scaled-CANS on CUDA."""

    Y: torch.Tensor
    Z: torch.Tensor
    tmpY: torch.Tensor
    tmpZ: torch.Tensor
    Yh: torch.Tensor
    Zh: torch.Tensor
    Ph: torch.Tensor

    @classmethod
    def allocate(cls, count: int, dim: int, device: torch.device) -> "_CansWorkspace":
        shape = (count, dim, dim)
        return cls(
            Y=torch.empty(shape, device=device, dtype=torch.float32),
            Z=torch.empty(shape, device=device, dtype=torch.float32),
            tmpY=torch.empty(shape, device=device, dtype=torch.float32),
            tmpZ=torch.empty(shape, device=device, dtype=torch.float32),
            Yh=torch.empty(shape, device=device, dtype=torch.float16),
            Zh=torch.empty(shape, device=device, dtype=torch.float16),
            Ph=torch.zeros(shape, device=device, dtype=torch.float16),
        )


@torch.no_grad()
def scaled_cans_coupled_ns(
    S: torch.Tensor,
    *,
    workspace: _CansWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute approximate S^{-1/2} via official 10-step Scaled-CANS coupled Newton-Schulz.

    On CUDA, runs the exact official mixed-precision schedule (FP16 GEMM inputs with
    FP32 residual & FP32 accumulation) using fused Triton residual-update+cast kernels
    and optional pre-allocated workspace buffers (zero allocations per step!).
    On CPU, executes the identical 10-step scaled polynomial in pure FP32.

    Args:
        S: SPD tensor of shape `(r, r)` or `(B, r, r)`.
        workspace: optional pre-allocated `_CansWorkspace` for zero-alloc CUDA execution.
        out: optional pre-allocated FP32 destination tensor of shape `(B, r, r)`.
    Returns:
        Symmetrized approximate `S^{-1/2}` with same shape and dtype as `S`.
    """
    if S.ndim not in (2, 3) or S.shape[-1] != S.shape[-2]:
        raise ValueError(f"Expected square 2D or 3D SPD tensor, got shape {tuple(S.shape)}")

    is_2d = S.ndim == 2
    orig_dtype = S.dtype
    S_3d = S.unsqueeze(0) if is_2d else S
    B, r, _ = S_3d.shape
    S_fp32 = S_3d if S_3d.dtype == torch.float32 and S_3d.is_contiguous() else S_3d.float().contiguous()

    # Normalize eigenvalues of Y0 into (0, 1] using strict O(r^2) spectral upper bound
    lam = (estimate_max_eigenvalue(S_fp32) * 1.01).clamp_min(1e-30)

    if S_fp32.is_cuda:
        ws = workspace if workspace is not None else _CansWorkspace.allocate(B, r, S_fp32.device)
        Y, Z, tmpY, tmpZ = ws.Y, ws.Z, ws.tmpY, ws.tmpZ
        Yh, Zh, Ph = ws.Yh, ws.Zh, ws.Ph
        out_fp32 = (
            out
            if (out is not None and out.dtype == torch.float32 and out.is_contiguous())
            else torch.empty_like(S_fp32)
        )

        # Step 0: fused init + FP16 cast, then Y1 = beta_y0 * Y0 + alpha_y0 * (Y0_h @ Y0_h).
        # Tiny relative diagonal shift (1e-6 on S/lam) guards against FP32 Gram rounding
        # producing negative eigenvalues ~ -1e-7*lam on rank-deficient / step-0 zero-grad S.
        fused_cans_step0_init_(
            S_fp32,
            lam,
            Y,
            Z,
            Yh,
            s_y0=_S_Y[0],
            z_scale0=_Z_SCALE_0,
            z_diag0=_Z_DIAG_ADD_0,
            y_diag_eps=1e-6 * _S_Y[0],
        )
        torch.bmm(Yh, Yh, out_dtype=torch.float32, out=tmpY)
        fused_cans_single_axpby_cast_(Y, tmpY, Yh, beta=_BETA_Y_0, alpha=_ALPHA_Y_0)
        Zh.copy_(Z)

        # Steps 1-8: 3 FP16 Tensor Core GEMMs per step (FP32 accumulation into static tmpY/tmpZ)
        # + 1 fused Triton kernel updating FP32 residuals (Y, Z) and casting to (Yh, Zh)
        for k in range(8):
            torch.baddbmm(Zh, Zh, Yh, beta=0.0, alpha=_ALPHA_P[k], out=Ph)
            torch.bmm(Yh, Ph, out_dtype=torch.float32, out=tmpY)
            torch.bmm(Ph, Zh, out_dtype=torch.float32, out=tmpZ)
            fused_cans_dual_axpby_cast_(
                Y,
                tmpY,
                Yh,
                Z,
                tmpZ,
                Zh,
                beta_y=_BETA_Y[k],
                alpha_y=_ALPHA_Y[k],
                beta_z=_BETA_Z[k],
                alpha_z=_ALPHA_Z[k],
            )

        # Step 9: Z only + fused rsqrt(lam) scaling + tiled symmetrization directly into out_fp32
        torch.baddbmm(Zh, Zh, Yh, beta=0.0, alpha=_ALPHA_P[8], out=Ph)
        torch.bmm(Ph, Zh, out_dtype=torch.float32, out=tmpZ)
        fused_cans_final_sym_scale_(
            Z,
            tmpZ,
            lam,
            out_fp32,
            beta_z=_BETA_Z[8],
            alpha_z=_ALPHA_Z[8],
        )

        if out is not None and out is not out_fp32:
            out.copy_(out_fp32)
            out_res = out
        else:
            out_res = out_fp32
        res = out_res.squeeze(0) if is_2d else out_res
        return res if res.dtype == orig_dtype else res.to(orig_dtype)

    # Pure FP32 CPU path
    Y = S_fp32 * (_S_Y[0] / lam.view(B, 1, 1))
    Y.diagonal(dim1=-2, dim2=-1).add_(1e-6 * _S_Y[0])
    Z = Y.mul(_Z_SCALE_0)
    Z.diagonal(dim1=-2, dim2=-1).add_(_Z_DIAG_ADD_0)
    Y = torch.baddbmm(Y, Y, Y, beta=_BETA_Y_0, alpha=_ALPHA_Y_0)
    for k in range(8):
        P = torch.bmm(Z, Y).mul_(_ALPHA_P[k])
        Y, Z = (
            torch.baddbmm(Y, Y, P, beta=_BETA_Y[k], alpha=_ALPHA_Y[k]),
            torch.baddbmm(Z, P, Z, beta=_BETA_Z[k], alpha=_ALPHA_Z[k]),
        )
    P = torch.bmm(Z, Y).mul_(_ALPHA_P[8])
    W = torch.baddbmm(Z, P, Z, beta=_BETA_Z[8], alpha=_ALPHA_Z[8])
    W.mul_(torch.rsqrt(lam).view(B, 1, 1))
    W = 0.5 * (W + W.mT)
    if out is not None:
        out.copy_(W)
        W = out
    res = W.squeeze(0) if is_2d else W
    return res.to(orig_dtype)


@torch.no_grad()
def init_okls_covariances(
    grad: torch.Tensor,
    eps: float = OKLS_DEFAULT_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Step-0 balanced OKLS warm-start covariances (S_a0, S_b0) (Spec Section 4.1 Step 1).

    Supports both 2D `(m, n)` and 3D `(N, m, n)` gradients.
    """
    if grad.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D gradient tensor, got shape {tuple(grad.shape)}")
    is_2d = grad.ndim == 2
    G = (grad.unsqueeze(0) if is_2d else grad).float()
    N, m, n = G.shape

    frob_sq = G.square().sum(dim=(-2, -1))

    GGt = torch.bmm(G, G.mT)
    scale_a = torch.sqrt(float(m) / (float(n) * frob_sq + eps)).view(N, 1, 1)
    S_a = scale_a * GGt
    symmetrize_inplace_(S_a)
    k_a = S_a.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(float(m))
    S_a.diagonal(dim1=-2, dim2=-1).add_(k_a.unsqueeze(-1) + eps)

    GtG = torch.bmm(G.mT, G)
    scale_b = torch.sqrt(float(n) / (float(m) * frob_sq + eps)).view(N, 1, 1)
    S_b = scale_b * GtG
    symmetrize_inplace_(S_b)
    k_b = S_b.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(float(n))
    S_b.diagonal(dim1=-2, dim2=-1).add_(k_b.unsqueeze(-1) + eps)

    if is_2d:
        return S_a.squeeze(0), S_b.squeeze(0)
    return S_a, S_b


@torch.no_grad()
def sample_kl_rademacher_sketches(
    G: torch.Tensor,
    P_a: torch.Tensor,
    P_b: torch.Tensor,
    weights: torch.Tensor,
    c0: float,
    sketch_rank: int = 4,
    *,
    eta_a: torch.Tensor | float = 1.0,
    eta_b: torch.Tensor | float = 1.0,
    use_bf16_bmm: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw unbiased KL-coupled rank-k Rademacher sketches (Z_a, Z_b) (Spec Section 4.3)."""
    if sketch_rank < 1:
        raise ValueError(f"sketch_rank must be >= 1, got {sketch_rank}")
    if G.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D G, got shape {tuple(G.shape)}")

    work_dtype = torch.float64 if P_a.dtype == torch.float64 else torch.float32
    G_w = G.to(device=P_a.device, dtype=work_dtype)
    batch_shape = G_w.shape[:-2]
    m, n = int(G_w.shape[-2]), int(G_w.shape[-1])
    inv_sqrt_k = 1.0 / math.sqrt(float(sketch_rank))

    bits_b = torch.randint(
        0, 2, (*batch_shape, n, sketch_rank), device=P_a.device, dtype=torch.int8, generator=generator
    )
    omega_b = bits_b.to(work_dtype).mul_(2.0 * inv_sqrt_k).sub_(inv_sqrt_k)

    bits_a = torch.randint(
        0, 2, (*batch_shape, m, sketch_rank), device=P_a.device, dtype=torch.int8, generator=generator
    )
    omega_a = bits_a.to(work_dtype).mul_(2.0 * inv_sqrt_k).sub_(inv_sqrt_k)

    V_b = apply_poles_left(P_b, weights, c0, omega_b, scale=eta_b, use_bf16_bmm=use_bf16_bmm)
    V_a = apply_poles_left(P_a, weights, c0, omega_a, scale=eta_a, use_bf16_bmm=use_bf16_bmm)

    if G_w.ndim == 3:
        Z_a = torch.bmm(G_w, V_b).mul_(1.0 / math.sqrt(float(n)))
        Z_b = torch.bmm(G_w.mT, V_a).mul_(1.0 / math.sqrt(float(m)))
    else:
        Z_a = torch.matmul(G_w, V_b).mul_(1.0 / math.sqrt(float(n)))
        Z_b = torch.matmul(G_w.T, V_a).mul_(1.0 / math.sqrt(float(m)))

    return Z_a, Z_b


def compute_nesterov_variance_correction(beta1: float, nesterov_alpha: float = 1.0) -> float:
    """Exact OKLS Nesterov / zero-buffer MARS-alpha variance correction c_mom = v^(-1/2).

    For `M_t = beta1 * M_{t-1} + (1 - beta1) * G_t` and `N_t = n_beta * M_t + (1 - n_beta) * G_t`
    where `n_beta = beta1 / (beta1 + nesterov_alpha * (1 - beta1))`:
      - `nesterov_alpha == 1.0` matches exact Spec Section 4.1 `v = ((1-b)/(1+b))*(1+2b-2b^3)`.
      - `nesterov_alpha == 0.5` matches exact MARS-M (`gamma ~= 0.025` at `beta1 = 0.95`).
      - `nesterov_alpha == 0.0` matches exact Heavy-Ball EMA `v = (1 - b) / (1 + b)`.
    """
    b1 = float(beta1)
    alpha = float(nesterov_alpha)
    if b1 == 0.0:
        return 1.0
    if alpha == 1.0:
        v_nesterov = ((1.0 - b1) / (1.0 + b1)) * (1.0 + 2.0 * b1 - 2.0 * (b1**3))
        return float(v_nesterov**-0.5)
    denom = b1 + alpha * (1.0 - b1)
    w_m = b1 / denom
    w_g = 1.0 - w_m
    v_mars = ((w_g + w_m * (1.0 - b1)) ** 2) + (w_m * w_m * b1 * b1) * ((1.0 - b1) / (1.0 + b1))
    return float(v_mars**-0.5)


def compute_mup_shape_scale(m: int, n: int) -> float:
    """Exact OKLS muP shape scaling s_shape = sqrt(m/n) / (sqrt(m) + sqrt(n)) (Spec Section 4.1)."""
    return float(math.sqrt(float(m) / float(n)) / (math.sqrt(float(m)) + math.sqrt(float(n))))


def compute_one_sided_mup_shape_scale(m: int, n: int, mup_gamma: float = 0.5) -> float:
    """Calibrated muP shape scaling for One-Sided Short-Axis NorOKLS (Gen 6 Spec Section 3.1).

    Matches NorMuon v2.5 (`mup_gamma=0.5`) entry-RMS calibration on both fan-out (`w1`, `m > n`)
    and fan-in (`w2`, `m < n`) rectangular MLP projections, while reducing continuously to
    `compute_mup_shape_scale(d, d) = 0.5 / sqrt(d)` on square matrices.
    """
    return float(
        (0.5 / math.sqrt(float(min(m, n))))
        * (min(1.0, math.sqrt(float(m) / float(n))) ** float(mup_gamma))
    )


def _compute_block_split(dim: int, max_precond_dim: int) -> tuple[int, int]:
    """Split `dim` into `(n_blocks, block_dim)` with `n_blocks * block_dim == dim` and `block_dim <= max_precond_dim`."""
    if max_precond_dim <= 0 or dim <= max_precond_dim:
        return 1, dim
    min_blocks = (dim + max_precond_dim - 1) // max_precond_dim
    for nb in range(min_blocks, dim + 1):
        if dim % nb == 0:
            return nb, dim // nb
    return 1, dim


# =============================================================================
# Shape-Bucketed State Plan
# =============================================================================


@dataclass
class _PendingBgRefresh:
    """In-flight or queued G9-S3c zero-lag background slice refresh."""

    sl: slice
    eps: float
    target_step: int
    materialize_q: bool = True
    launched: bool = False
    discard: bool = False


@dataclass
class _DimBucket:
    """Contiguous FP32 factor bucket holding all owned OKLS factors of dimension `dim`."""

    device: torch.device
    dim: int
    count: int
    S: torch.Tensor
    P: torch.Tensor
    Z: torch.Tensor | None = None
    Z_scaled: torch.Tensor | None = None
    z_scale_buf: torch.Tensor | None = None
    omega_buf: torch.Tensor | None = None
    omega_bf16: torch.Tensor | None = None
    P_bf16: torch.Tensor | None = None
    Q_bf16: torch.Tensor | None = None
    V_buf: torch.Tensor | None = None
    V: torch.Tensor | None = None
    s0: torch.Tensor | None = None
    s0_rsqrt: torch.Tensor | None = None
    eta_prev_buf: torch.Tensor | None = None
    eta_cur_buf: torch.Tensor | None = None
    gram_buf: torch.Tensor | None = None
    eye_k: torch.Tensor | None = None
    degenerate_mask: torch.Tensor | None = None
    cans_ws: _CansWorkspace | None = None
    dt: int = 0
    dt_vec: list[int] = field(default_factory=list)
    stag_slices: list[slice] = field(default_factory=list)
    stag_cursor: int = 0
    stag_scalars_buf: torch.Tensor | None = None  # (3, count): [gamma_dt, eta_prev_dt, eta_cur_dt]
    stag_ring: _EventGuardedPinnedRing | None = None
    stag_cg_warmed_keys: set[tuple[Any, ...]] = field(default_factory=set)
    stag_cg_graph: torch.cuda.CUDAGraph | None = None
    stag_cg_meta: tuple[Any, ...] | None = None
    stag_cg_capture_count: int = 0
    stag_cg_S_buf: torch.Tensor | None = None
    stag_cg_P_buf: torch.Tensor | None = None
    stag_cg_P_bf16_buf: torch.Tensor | None = None
    stag_cg_Q_bf16_buf: torch.Tensor | None = None
    stag_cg_s0_buf: torch.Tensor | None = None
    stag_cg_s0_rsqrt_buf: torch.Tensor | None = None
    has_degenerate_anchor: bool = False
    last_stag_step: int = -1
    stag_bg_pending: _PendingBgRefresh | None = None
    stag_bg_s_ready_ev: torch.cuda.Event | None = None
    stag_bg_done_ev: torch.cuda.Event | None = None
    stag_bg_cg_graph: torch.cuda.CUDAGraph | None = None
    stag_bg_cg_meta: tuple[Any, ...] | None = None
    stag_bg_cg_capture_count: int = 0
    stag_bg_cg_warmed_keys: set[tuple[Any, ...]] = field(default_factory=set)
    stag_bg_S_buf: torch.Tensor | None = None
    stag_bg_P_buf: torch.Tensor | None = None
    stag_bg_P_bf16_buf: torch.Tensor | None = None
    stag_bg_Q_bf16_buf: torch.Tensor | None = None
    stag_bg_s0_buf: torch.Tensor | None = None
    stag_bg_s0_rsqrt_buf: torch.Tensor | None = None


@dataclass
class _MatrixBucket:
    """Contiguous FP32 matrix bucket for parameters sharing `(group, device, m_orig, n_orig)`."""

    device: torch.device
    local_group_idx: int
    one_sided_mode: str
    m: int
    n: int
    m_orig: int
    n_orig: int
    bm: int
    bn: int
    n_blk: int
    is_blocked: bool
    params: list[torch.nn.Parameter]
    param_ptrs: torch.Tensor
    param_ptrs_tuple: tuple[int, ...]
    M: torch.Tensor
    N_buf: torch.Tensor
    G_buf: torch.Tensor
    G_views: list[torch.Tensor]
    G_raw_buf: torch.Tensor | None
    U_raw_buf: torch.Tensor | None
    GPb_buf: torch.Tensor | None
    PaG_buf: torch.Tensor | None
    Y_buf: torch.Tensor | None
    U_buf: torch.Tensor | None
    N_bf16: torch.Tensor | None
    Y_bf16: torch.Tensor | None
    eta_ab_buf: torch.Tensor | None
    exact_alpha_a_buf: torch.Tensor | None
    exact_alpha_b_buf: torch.Tensor | None
    one_sided_omega_buf: torch.Tensor | None
    one_sided_omega_bf16: torch.Tensor | None
    one_sided_gram_buf: torch.Tensor | None
    one_sided_eye_k: torch.Tensor | None
    cautious_partial_buf: torch.Tensor | None
    cautious_scales: torch.Tensor | None
    norm_row_wise: bool
    nor_v: torch.Tensor | None
    nor_v_cur: torch.Tensor | None
    nor_scale: torch.Tensor | None
    nor_steps: list[int]
    left_bucket: _DimBucket | None
    left_slice: slice | None
    right_bucket: _DimBucket | None
    right_slice: slice | None
    all_fp32_params: bool
    all_bf16_params: bool
    s_shape: float


@dataclass
class _GroupPlan:
    """Shape-bucketed execution plan for one (or unified multi-) optimizer parameter group(s)."""

    param_ids: tuple[Any, ...]
    group_indices: tuple[int, ...]
    device: torch.device | None
    is_single_cuda_device: bool
    step: int = 0
    rng_counter: int = 0
    force_refresh: bool = False
    refresh_count: int = 0
    staggered_refresh_count: int = 0
    matrix_buckets: list[_MatrixBucket] = field(default_factory=list)
    dim_buckets: list[_DimBucket] = field(default_factory=list)
    all_params: list[torch.nn.Parameter] = field(default_factory=list)
    all_G_views: list[torch.Tensor] = field(default_factory=list)
    all_G_bf16_views: list[torch.Tensor] | None = None
    all_param_ptrs_tuple: tuple[int, ...] = ()
    scalars_buf: torch.Tensor | None = None
    scalars_cpu: torch.Tensor | None = None
    group_scalars_views: list[torch.Tensor] = field(default_factory=list)
    rng_seed_buf: torch.Tensor | None = None
    rng_seed_cpu: torch.Tensor | None = None
    refresh_streams: list[torch.cuda.Stream] = field(default_factory=list)
    bg_refresh_stream: torch.cuda.Stream | None = None
    bg_refresh_count: int = 0
    h2d_slot: int = 0
    rng_slot: int = 0
    steady_warmup_done: bool = False
    steady_warmed_streams: set[int] = field(default_factory=set)
    steady_mono_graph: torch.cuda.CUDAGraph | None = None
    steady_mono_meta: tuple[Any, ...] | None = None
    steady_mono_capture_count: int = 0
    steady_mono_packed_sendbuf: bool = False
    steady_mono_graphs: dict[bool, tuple[torch.cuda.CUDAGraph, tuple[Any, ...], bool]] = field(
        default_factory=dict
    )
    steady_graphs: tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph, torch.cuda.CUDAGraph] | None = (
        None
    )
    steady_graph_meta: tuple[Any, ...] | None = None
    steady_phase_capture_count: int = 0
    steady_phase_packed_sendbuf: bool = False
    steady_phase_graphs: dict[
        bool,
        tuple[
            tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph, torch.cuda.CUDAGraph],
            tuple[Any, ...],
            bool,
        ],
    ] = field(default_factory=dict)
    steady_packed_sendbuf: bool = False


def _stack_grads_fp32(
    params: list[torch.nn.Parameter],
    out: torch.Tensor,
    out_views: list[torch.Tensor],
    *,
    clip_scale: torch.Tensor | None = None,
) -> tuple[bool, list[bool] | None]:
    """Copy parameter gradients into contiguous FP32 staging buffer `out` (with optional `clip_scale`)."""
    grads = [p.grad for p in params]
    if all(g is not None for g in grads):
        g_list = [param_as_2d(g.detach(), allow_conv2d=True) for g in grads if g is not None]
        if len(g_list) == 1:
            out[0].copy_(g_list[0])
        elif out.is_cuda:
            torch._foreach_copy_(out_views, g_list)
        elif all(g.dtype == torch.float32 for g in g_list):
            torch.stack(g_list, dim=0, out=out)
        else:
            for i, g in enumerate(g_list):
                out[i].copy_(g)
        if clip_scale is not None:
            out.copy_(_safe_scale_tensor(out, clip_scale))
        return True, None

    active_mask = [g is not None for g in grads]
    if not any(active_mask):
        return False, active_mask
    for i, g in enumerate(grads):
        if g is not None:
            g_2d = param_as_2d(g.detach(), allow_conv2d=True).to(torch.float32)
            if clip_scale is not None:
                g_2d = _safe_scale_tensor(g_2d, clip_scale)
            out[i].copy_(g_2d)
        else:
            out[i].zero_()
    return True, active_mask


@torch.no_grad()
def _apply_normuon_rms_inplace_(
    U: torch.Tensor,
    nor_v: torch.Tensor,
    nor_v_cur: torch.Tensor,
    nor_scale: torch.Tensor,
    inv_bc2_t: torch.Tensor | float,
    *,
    beta2: float,
    eps: float,
    row_wise: bool,
    active_mask: list[bool] | None = None,
    nor_steps: list[int] | None = None,
) -> None:
    """Frobenius-norm-preserving per-neuron EMA RMS normalization (NorMuon-style) in-place on `U`.

    CUDA-Graph safe when `active_mask is None` and `inv_bc2_t` is a 0D GPU scalar tensor:
    uses `torch.linalg.vector_norm(..., out=nor_v_cur)` (zero `(K, m, n)` temporary allocation!)
    and strictly preserves `||U[i]||_F` identically for every matrix `i` while balancing
    per-neuron update RMS across rows (if `row_wise`) or columns (otherwise).
    """
    red_dim = 2 if row_wise else 1
    red_len = int(U.shape[red_dim])
    inv_red_len = 1.0 / float(max(1, red_len))

    if active_mask is None:
        torch.linalg.vector_norm(U, dim=red_dim, out=nor_v_cur)
        nor_v_cur.square_().mul_(inv_red_len)
        nor_v.lerp_(nor_v_cur, 1.0 - beta2)
        inv_rms = (nor_v * inv_bc2_t).clamp_min(eps).rsqrt_()
        orig_sq = nor_v_cur.sum(dim=-1, keepdim=True)
        new_sq = (nor_v_cur * (inv_rms * inv_rms)).sum(dim=-1, keepdim=True)
        ratio = torch.where(
            orig_sq > 0.0,
            torch.sqrt(orig_sq / new_sq.clamp_min(1e-30)),
            torch.ones_like(orig_sq),
        )
        torch.mul(inv_rms, ratio, out=nor_scale)
        U.mul_(nor_scale.unsqueeze(2) if row_wise else nor_scale.unsqueeze(1))
        return

    for i, is_act in enumerate(active_mask):
        if not is_act:
            continue
        u_i = U[i]
        v_cur_i = torch.linalg.vector_norm(u_i, dim=1 if row_wise else 0).square_().mul_(inv_red_len)
        nor_v[i].lerp_(v_cur_i, 1.0 - beta2)
        if nor_steps is not None:
            nor_steps[i] += 1
            inv_bc_i = 1.0 / (1.0 - (beta2 ** nor_steps[i]))
        else:
            inv_bc_i = inv_bc2_t
        inv_rms_i = (nor_v[i] * inv_bc_i).clamp_min(eps).rsqrt_()
        orig_sq_i = v_cur_i.sum()
        new_sq_i = (v_cur_i * (inv_rms_i * inv_rms_i)).sum()
        ratio_i = torch.where(
            orig_sq_i > 0.0,
            torch.sqrt(orig_sq_i / new_sq_i.clamp_min(1e-30)),
            torch.ones_like(orig_sq_i),
        )
        sc_i = inv_rms_i * ratio_i
        nor_scale[i].copy_(sc_i)
        u_i.mul_(sc_i.unsqueeze(1) if row_wise else sc_i.unsqueeze(0))


# =============================================================================
# OKLSOptimizer
# =============================================================================


class OKLSOptimizer(torch.optim.Optimizer):
    """Online KL Shampoo (OKLS) optimizer supporting `eigh`, `cans`, and `it_cancels` backends."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        lr: float = OKLS_DEFAULT_LR,
        beta1: float = OKLS_DEFAULT_BETA1,
        beta2: float = OKLS_DEFAULT_BETA2,
        nesterov_alpha: float = 1.0,
        eps: float = OKLS_DEFAULT_EPS,
        weight_decay: float = OKLS_DEFAULT_WD,
        decomp_mode: str = "eigh",
        update_freq: int | None = None,
        q_poles: int = 4,
        sketch_rank: int = 4,
        refresh_freq: int = 25,
        pole_lmin: float = 1e-4,
        pole_lmax: float = 4.0,
        use_bf16_apply: bool = True,
        exact_cov_tracking: bool = False,
        sketch_mode: str = "rademacher",
        cautious: bool = False,
        cautious_wd: bool = False,
        max_precond_dim: int = 0,
        one_sided_dim_threshold: int = 0,
        mup_gamma: float = 0.5,
        normuon_norm: bool = False,
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-10,
        normuon_axis: str = "long",
        sketch_seed: int = 12345,
        profile_timings: bool = True,
        use_cudagraph: bool = True,
        schur_min_block: int = 256,
        fast_wy_tf32: bool = True,
        fast_syrk_cublas: bool = True,
        use_tma_syrk: bool = True,
        exact_cov_every: int = 1,
        staggered_refresh: bool = False,
        stag_max_chunks: int = 8,
        split_pole_streams: bool = True,
        max_refresh_streams: int = 2,
        bg_staggered_refresh: bool = False,
    ) -> None:
        mode = decomp_mode.lower()
        if mode not in ("eigh", "cans", "it_cancels"):
            raise ValueError(
                f"decomp_mode must be one of 'eigh', 'cans', 'it_cancels'; got {decomp_mode!r}"
            )
        norm_sketch_mode = str(sketch_mode).lower()
        if norm_sketch_mode not in ("rademacher", "ortho"):
            raise ValueError(
                f"sketch_mode must be one of 'rademacher', 'ortho'; got {sketch_mode!r}"
            )
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta1: {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta2: {beta2}")
        if nesterov_alpha < 0.0 or not math.isfinite(float(nesterov_alpha)):
            raise ValueError(f"Invalid nesterov_alpha: {nesterov_alpha} (expected >= 0)")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")

        if update_freq is None:
            resolved_update_freq = 10 if mode == "eigh" else 1
        else:
            resolved_update_freq = int(update_freq)
        if resolved_update_freq < 1:
            raise ValueError(f"update_freq must be >= 1, got {resolved_update_freq}")
        if q_poles < 1:
            raise ValueError(f"q_poles must be >= 1, got {q_poles}")
        if sketch_rank < 1:
            raise ValueError(f"sketch_rank must be >= 1, got {sketch_rank}")
        if not 0.0 < normuon_beta2 < 1.0:
            raise ValueError(f"Invalid normuon_beta2: {normuon_beta2} (expected (0, 1))")
        if normuon_eps <= 0.0:
            raise ValueError(f"Invalid normuon_eps: {normuon_eps}")
        norm_axis = str(normuon_axis).lower()
        if norm_axis not in ("long", "row"):
            raise ValueError(f"Invalid normuon_axis: {normuon_axis!r} (expected 'long' or 'row')")
        if max_precond_dim < 0:
            raise ValueError(f"max_precond_dim must be >= 0, got {max_precond_dim}")
        if one_sided_dim_threshold < 0:
            raise ValueError(
                f"one_sided_dim_threshold must be >= 0, got {one_sided_dim_threshold}"
            )
        if not math.isfinite(float(mup_gamma)):
            raise ValueError(f"Invalid mup_gamma: {mup_gamma}")
        if refresh_freq < 1:
            raise ValueError(f"refresh_freq must be >= 1, got {refresh_freq}")
        if int(exact_cov_every) < 1:
            raise ValueError(f"exact_cov_every must be >= 1, got {exact_cov_every}")
        if int(stag_max_chunks) < 1:
            raise ValueError(f"stag_max_chunks must be >= 1, got {stag_max_chunks}")
        if int(max_refresh_streams) < 1:
            raise ValueError(f"max_refresh_streams must be >= 1, got {max_refresh_streams}")

        # NOTE: Do NOT put `base_lr` in `defaults`! Otherwise `super().__init__` overwrites
        # each param group's `base_lr` with the top-level `lr` before setdefault() runs.
        defaults = dict(
            lr=float(lr),
            beta1=float(beta1),
            beta2=float(beta2),
            eps=float(eps),
            weight_decay=float(weight_decay),
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            group.setdefault("base_lr", float(group["lr"]))
            for p in group["params"]:
                if p.ndim not in (2, 4):
                    raise ValueError(
                        f"OKLSOptimizer only supports 2D matrix parameters (or 4D Conv2d weights), "
                        f"got shape {tuple(p.shape)}"
                    )

        self.decomp_mode: str = mode
        self.update_freq: int = resolved_update_freq
        self.q_poles: int = int(q_poles)
        self.sketch_rank: int = int(sketch_rank)
        self.refresh_freq: int = int(refresh_freq)
        self.pole_lmin: float = float(pole_lmin)
        self.pole_lmax: float = float(pole_lmax)
        self.use_bf16_apply: bool = bool(use_bf16_apply)
        self.exact_cov_tracking: bool = bool(exact_cov_tracking)
        self.sketch_mode: str = norm_sketch_mode
        self.cautious: bool = bool(cautious)
        self.cautious_wd: bool = bool(cautious_wd)
        self.nesterov_alpha: float = float(nesterov_alpha)
        self.max_precond_dim: int = int(max_precond_dim)
        self.one_sided_dim_threshold: int = int(one_sided_dim_threshold)
        self.mup_gamma: float = float(mup_gamma)
        self.normuon_norm: bool = bool(normuon_norm)
        self.normuon_beta2: float = float(normuon_beta2)
        self.normuon_eps: float = float(normuon_eps)
        self.normuon_axis: str = norm_axis
        self.sketch_seed: int = int(sketch_seed)
        self._base_philox_seed: int = int(sketch_seed) & 0x3FFF_FFFF
        self.profile_timings: bool = bool(profile_timings)
        self.use_cudagraph: bool = bool(use_cudagraph)
        self.schur_min_block: int = int(schur_min_block)
        self.fast_wy_tf32: bool = bool(fast_wy_tf32)
        self.fast_syrk_cublas: bool = bool(fast_syrk_cublas)
        self.use_tma_syrk: bool = bool(use_tma_syrk)
        self.exact_cov_every: int = int(exact_cov_every)
        self.staggered_refresh: bool = bool(staggered_refresh)
        self.stag_max_chunks: int = int(stag_max_chunks)
        self.split_pole_streams: bool = bool(split_pole_streams)
        self.max_refresh_streams: int = int(max_refresh_streams)
        self.bg_staggered_refresh: bool = bool(bg_staggered_refresh)
        self._pending_refresh_freq: int | None = None
        # Self-healing refresh guard: device-side count of refreshed factor slices rejected as non-finite.
        self._refresh_reject_counts: dict[torch.device, torch.Tensor] = {}
        self._supports_native_clip_scale: bool = True

        self.last_step_timings: dict[str, float] = {k: 0.0 for k in _MATRIX_TIMING_KEYS}
        self._recorder = StepTimingRecorder(use_cuda=False, enabled=self.profile_timings)
        self._group_plans: dict[int, _GroupPlan] = {}
        self._restored_okls_meta_plans: dict[int, dict[str, Any]] = {}
        self._poles_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor, float]] = {}
        self._generators: dict[torch.device, torch.Generator] = {}
        self._fused_clip_scale: torch.Tensor | None = None
        self._grad_scalers: dict[int, _CachedOKLSGradStackScaler] = {}
        self._sendbuf_sharding: Any = None
        self._sendbuf_phase: str = "attn"
        self._sendbuf_cache: dict[int, tuple[tuple[int, ...], Any]] = {}
        self._sendbuf_packed_this_step: bool = False

        if self.decomp_mode == "it_cancels":
            self._cpu_sigmas, self._cpu_weights, self._c0 = compute_rational_poles(
                alpha=0.5, lmin=self.pole_lmin, lmax=self.pole_lmax, q=self.q_poles
            )
        else:
            self._cpu_sigmas = None
            self._cpu_weights = None
            self._c0 = 0.0

    def _invalidate_steady_graphs(self) -> None:
        for plan in self._group_plans.values():
            plan.steady_mono_graph = None
            plan.steady_mono_meta = None
            plan.steady_mono_capture_count = 0
            plan.steady_mono_graphs.clear()
            plan.steady_graphs = None
            plan.steady_graph_meta = None
            plan.steady_phase_capture_count = 0
            plan.steady_phase_graphs.clear()
            for db in plan.dim_buckets:
                if db.stag_bg_pending is not None and db.stag_bg_pending.launched and db.stag_bg_done_ev is not None:
                    torch.cuda.current_stream(device=db.device).wait_event(db.stag_bg_done_ev)
                    db.stag_bg_pending = None
                db.stag_cg_graph = None
                db.stag_cg_meta = None
                db.stag_cg_capture_count = 0
                db.stag_cg_warmed_keys.clear()
                db.stag_bg_cg_graph = None
                db.stag_bg_cg_meta = None
                db.stag_bg_cg_capture_count = 0
                db.stag_bg_cg_warmed_keys.clear()

    def set_profile_timings(self, enabled: bool) -> None:
        """Toggle per-phase CUDA timing without invalidating cached dual-slot CUDAGraphs."""
        en = bool(enabled)
        self.profile_timings = en
        self._recorder.configure(enabled=en)

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        """Bind or clear a static 0-D GPU `clip_scale` buffer for Pass-1 fused grad staging."""
        self._fused_clip_scale = clip_scale
        self._invalidate_steady_graphs()

    def set_fused_sendbuf(self, sharding: Any | None, phase: str = "attn") -> None:
        """Bind or clear fused BF16 `send_buf` writeback inside `fused_okls_param_update_`."""
        self._sendbuf_sharding = sharding
        self._sendbuf_phase = str(phase)
        self._sendbuf_cache.clear()
        self._invalidate_steady_graphs()

    def _resolve_sendbuf_entry(self, mb: _MatrixBucket) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        if self._sendbuf_sharding is None:
            return None
        p_ids = tuple(id(p) for p in mb.params)
        cached = self._sendbuf_cache.get(id(mb))
        if cached is not None and cached[0] == p_ids:
            return cached[1]
        entry = self._sendbuf_sharding.get_send_buf_and_offsets(
            self._sendbuf_phase, mb.params, comm_dtype=torch.bfloat16
        )
        self._sendbuf_cache[id(mb)] = (p_ids, entry)
        return entry

    def _stack_plan_grads_(self, plan_key: int, plan: _GroupPlan, g_detached: list[torch.Tensor]) -> None:
        cs = self._fused_clip_scale
        if cs is None:
            torch._foreach_copy_(plan.all_G_views, g_detached)
            return
        scaler = self._grad_scalers.get(plan_key)
        if scaler is None or scaler.device != plan.device:
            scaler = _CachedOKLSGradStackScaler(plan.device)
            self._grad_scalers[plan_key] = scaler
        scaler.stack_and_scale(plan.all_G_views, g_detached, cs)

    def on_precision_switch(self, *_args: Any, **_kwargs: Any) -> int:
        """Request an immediate clean preconditioner refresh on the next `step()` (e.g. MXFP8 -> BF16).

        Leaves `db.dt` intact so Phase-1 covariance tracking uses the exact elapsed `eta_prev`
        before Phase-2 executes a clean Cholesky/eigh/CANS refresh and resets `db.dt = 0`.
        """
        marked = 0
        for plan in self._group_plans.values():
            if plan.step > 0 and plan.dim_buckets:
                plan.force_refresh = True
                marked += len(plan.dim_buckets)
            for db in plan.dim_buckets:
                if db.stag_bg_pending is not None:
                    if db.stag_bg_pending.launched:
                        db.stag_bg_pending.discard = True
                    else:
                        db.stag_bg_pending = None
        return marked

    request_refresh = on_precision_switch

    def set_refresh_freq(self, refresh_freq: int) -> int:
        """Update `refresh_freq` dynamically without invalidating `steady_mono_graph` (`CG == 1`).

        Under `bg_staggered_refresh=True` after Step 0, defers the effective period switch
        until right before the current step's post-replay `_enqueue_bg_refresh_if_needed_`
        so mid-run annealing (`24->32->48`) stays 100% synchronized with the previous step's
        BG enqueue decision and never triggers an unintended inline fallback.
        """
        new_rf = max(1, int(refresh_freq))
        if (
            self.bg_staggered_refresh
            and self.staggered_refresh
            and any(plan.step > 0 for plan in self._group_plans.values())
        ):
            old_rf = (
                self._pending_refresh_freq
                if self._pending_refresh_freq is not None
                else self.refresh_freq
            )
            self._pending_refresh_freq = new_rf
            return old_rf
        old_rf = self.refresh_freq
        self.refresh_freq = new_rf
        self._pending_refresh_freq = None
        return old_rf

    def wait_bg_refresh(self) -> None:
        """Join any in-flight G9-S3c background refresh onto each device's current stream."""
        for plan in self._group_plans.values():
            for db in plan.dim_buckets:
                pend = db.stag_bg_pending
                if pend is not None and pend.launched and db.stag_bg_done_ev is not None:
                    torch.cuda.current_stream(device=db.device).wait_event(db.stag_bg_done_ev)
                    pend.discard = True

    def close(self) -> None:
        """Drain any in-flight G9-S3c background refresh before teardown."""
        self.wait_bg_refresh()
        for plan in self._group_plans.values():
            for db in plan.dim_buckets:
                db.stag_bg_pending = None

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        plans_meta: dict[int, dict[str, Any]] = {}
        for plan_key, plan in self._group_plans.items():
            dim_metas: list[dict[str, Any]] = []
            for db in plan.dim_buckets:
                dim_metas.append(
                    {
                        "dim": int(db.dim),
                        "count": int(db.count),
                        "dt": int(db.dt),
                        "dt_vec": [int(d) for d in db.dt_vec],
                        "stag_cursor": int(db.stag_cursor),
                        "last_stag_step": int(db.last_stag_step),
                        "has_degenerate_anchor": bool(db.has_degenerate_anchor),
                        "s0": db.s0.detach().clone() if db.s0 is not None else None,
                        "s0_rsqrt": (
                            db.s0_rsqrt.detach().clone() if db.s0_rsqrt is not None else None
                        ),
                        "degenerate_mask": (
                            db.degenerate_mask.detach().clone()
                            if db.degenerate_mask is not None
                            else None
                        ),
                    }
                )
            mat_metas: list[dict[str, Any]] = []
            for mb in plan.matrix_buckets:
                mat_metas.append(
                    {
                        "local_group_idx": int(mb.local_group_idx),
                        "m_orig": int(mb.m_orig),
                        "n_orig": int(mb.n_orig),
                        "one_sided_mode": str(mb.one_sided_mode),
                        "nor_steps": [int(s) for s in mb.nor_steps],
                    }
                )
            plans_meta[int(plan_key)] = {
                "group_indices": [int(g) for g in plan.group_indices],
                "step": int(plan.step),
                "rng_counter": int(plan.rng_counter),
                "force_refresh": bool(plan.force_refresh),
                "refresh_count": int(plan.refresh_count),
                "staggered_refresh_count": int(plan.staggered_refresh_count),
                "bg_refresh_count": int(plan.bg_refresh_count),
                "dim_buckets": dim_metas,
                "matrix_buckets": mat_metas,
            }
        gen_metas: list[dict[str, Any]] = []
        for dev, gen in self._generators.items():
            gen_metas.append(
                {
                    "device_type": str(dev.type),
                    "device_index": -1 if dev.index is None else int(dev.index),
                    "state": gen.get_state().detach().to(device="cpu", dtype=torch.uint8).clone(),
                }
            )
        sd["okls_meta"] = {
            "version": 1,
            "decomp_mode": str(self.decomp_mode),
            "refresh_freq": int(self.refresh_freq),
            "pending_refresh_freq": (
                int(self._pending_refresh_freq)
                if self._pending_refresh_freq is not None
                else None
            ),
            "plans": plans_meta,
            "generators": gen_metas,
        }
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.wait_bg_refresh()
        old_pg_list = self.param_groups
        old_groups = list(old_pg_list)
        super().load_state_dict(state_dict)
        if len(old_groups) == len(self.param_groups):
            for old_g, new_g in zip(old_groups, self.param_groups):
                if old_g is not new_g:
                    old_g.clear()
                    old_g.update(new_g)
                old_g.setdefault("base_lr", float(old_g["lr"]))
            old_pg_list[:] = old_groups
            self.param_groups = old_pg_list
        else:
            for g in self.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
        self._group_plans.clear()
        self._generators.clear()
        self._sendbuf_cache.clear()
        self._grad_scalers.clear()
        self._restored_okls_meta_plans.clear()

        okls_meta = state_dict.get("okls_meta")
        if isinstance(okls_meta, dict):
            saved_rf = okls_meta.get("refresh_freq")
            if saved_rf is not None:
                self.refresh_freq = max(1, int(saved_rf))
            saved_pending_rf = okls_meta.get("pending_refresh_freq")
            self._pending_refresh_freq = (
                max(1, int(saved_pending_rf)) if saved_pending_rf is not None else None
            )
            if okls_meta.get("decomp_mode") == self.decomp_mode:
                raw_plans = okls_meta.get("plans")
                if isinstance(raw_plans, dict):
                    for k, v in raw_plans.items():
                        if isinstance(v, dict):
                            try:
                                self._restored_okls_meta_plans[int(k)] = v
                            except (TypeError, ValueError):
                                continue
            raw_gens = okls_meta.get("generators")
            if isinstance(raw_gens, list):
                target_cuda_devs = sorted(
                    {p.device for g in self.param_groups for p in g["params"] if p.is_cuda},
                    key=lambda d: -1 if d.index is None else int(d.index),
                )
                for g_entry in raw_gens:
                    if not isinstance(g_entry, dict):
                        continue
                    g_state = g_entry.get("state")
                    if not isinstance(g_state, torch.Tensor):
                        continue
                    g_state_cpu = (
                        g_state.detach().to(device="cpu", dtype=torch.uint8).contiguous().clone()
                    )
                    dev_type = str(g_entry.get("device_type", "cpu"))
                    dev_idx = int(g_entry.get("device_index", -1))
                    if dev_type == "cpu":
                        dev_obj = torch.device("cpu")
                    elif dev_type == "cuda" and torch.cuda.is_available():
                        if (
                            0 <= dev_idx < torch.cuda.device_count()
                            and (
                                not target_cuda_devs
                                or any(d.index == dev_idx for d in target_cuda_devs)
                            )
                        ):
                            dev_obj = torch.device("cuda", dev_idx)
                        elif len(target_cuda_devs) == 1:
                            dev_obj = target_cuda_devs[0]
                        else:
                            continue
                    else:
                        continue
                    gen = torch.Generator(device=dev_obj)
                    gen.set_state(g_state_cpu)
                    self._generators[dev_obj] = gen

        if self._restored_okls_meta_plans or any(
            bool(self.state.get(p)) for g in self.param_groups for p in g["params"]
        ):
            can_unify, non_empty_groups = self._can_use_unified_plan()
            plan_specs: list[tuple[int, list[int]]] = (
                [(0, non_empty_groups)]
                if can_unify
                else [(g_idx, [g_idx]) for g_idx in non_empty_groups]
            )
            for plan_key, grp_indices in plan_specs:
                self._get_or_build_plan(plan_key, grp_indices)

    def _get_poles(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, float]:
        cached = self._poles_cache.get(device)
        if cached is None:
            assert self._cpu_sigmas is not None and self._cpu_weights is not None
            cached = (
                self._cpu_sigmas.to(device=device),
                self._cpu_weights.to(device=device),
                self._c0,
            )
            self._poles_cache[device] = cached
        return cached

    def _get_generator(self, device: torch.device) -> torch.Generator:
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.sketch_seed)
            self._generators[device] = gen
        return gen

    def _can_use_unified_plan(self) -> tuple[bool, list[int]]:
        """Return `(can_unify, non_empty_group_indices)` when multiple groups share `(beta1, beta2, eps)`."""
        non_empty = [idx for idx, g in enumerate(self.param_groups) if g["params"]]
        if len(non_empty) <= 1:
            return False, non_empty
        g0 = self.param_groups[non_empty[0]]
        ref = (float(g0["beta1"]), float(g0["beta2"]), float(g0["eps"]))
        for idx in non_empty[1:]:
            gi = self.param_groups[idx]
            cur = (float(gi["beta1"]), float(gi["beta2"]), float(gi["eps"]))
            if cur != ref:
                return False, non_empty
        return True, non_empty

    def _resolve_one_sided_mode(self, m_orig: int, n_orig: int, group_one_sided: bool) -> str:
        """Resolve whether `(m_orig, n_orig)` uses 2-sided ('none') or 1-sided ('left'/'right') OKLS."""
        if m_orig == n_orig:
            return "none"
        d_short = min(m_orig, n_orig)
        d_long = max(m_orig, n_orig)
        if self.max_precond_dim > 0 and d_short > self.max_precond_dim:
            return "none"
        if group_one_sided or (
            self.one_sided_dim_threshold > 0
            and d_long > self.one_sided_dim_threshold >= d_short
        ):
            return "right" if m_orig > n_orig else "left"
        return "none"

    def _get_or_build_plan(self, plan_key: int, group_indices: list[int]) -> _GroupPlan:
        group_indices_t = tuple(group_indices)
        param_ids = tuple(
            (g_idx, id(p), bool(self.param_groups[g_idx].get("one_sided", False)))
            for g_idx in group_indices_t
            for p in self.param_groups[g_idx]["params"]
        )
        existing = self._group_plans.get(plan_key)
        if (
            existing is not None
            and existing.param_ids == param_ids
            and existing.group_indices == group_indices_t
        ):
            return existing

        shape_groups: dict[
            tuple[int, torch.device, int, int, str], list[torch.nn.Parameter]
        ] = {}
        devices: set[torch.device] = set()
        for local_g_idx, g_idx in enumerate(group_indices_t):
            group = self.param_groups[g_idx]
            group_one_sided = bool(group.get("one_sided", False))
            for p in group["params"]:
                devices.add(p.device)
                pm, pn = matrix_shape_2d(p, allow_conv2d=True)
                os_mode = self._resolve_one_sided_mode(pm, pn, group_one_sided)
                key = (local_g_idx, p.device, pm, pn, os_mode)
                shape_groups.setdefault(key, []).append(p)

        dim_counts: dict[tuple[torch.device, int], int] = {}
        slice_assignments: list[
            tuple[
                tuple[int, torch.device, int, int, str],
                list[torch.nn.Parameter],
                int,
                int,
                int,
                int,
                slice | None,
                slice | None,
            ]
        ] = []
        for (local_g_idx, dev, m_orig, n_orig, os_mode), plist in shape_groups.items():
            if os_mode == "none":
                bm, m_blk = _compute_block_split(m_orig, self.max_precond_dim)
                bn, n_blk = _compute_block_split(n_orig, self.max_precond_dim)
                count_eff = len(plist) * bm * bn
                l_start = dim_counts.get((dev, m_blk), 0)
                dim_counts[(dev, m_blk)] = l_start + count_eff
                left_slice: slice | None = slice(l_start, l_start + count_eff)

                r_start = dim_counts.get((dev, n_blk), 0)
                dim_counts[(dev, n_blk)] = r_start + count_eff
                right_slice: slice | None = slice(r_start, r_start + count_eff)
            elif os_mode == "right":
                bm, m_blk = 1, m_orig
                bn, n_blk = 1, n_orig
                count_eff = len(plist)
                left_slice = None
                r_start = dim_counts.get((dev, n_blk), 0)
                dim_counts[(dev, n_blk)] = r_start + count_eff
                right_slice = slice(r_start, r_start + count_eff)
            else:  # os_mode == "left"
                bm, m_blk = 1, m_orig
                bn, n_blk = 1, n_orig
                count_eff = len(plist)
                l_start = dim_counts.get((dev, m_blk), 0)
                dim_counts[(dev, m_blk)] = l_start + count_eff
                left_slice = slice(l_start, l_start + count_eff)
                right_slice = None

            slice_assignments.append(
                (
                    (local_g_idx, dev, m_orig, n_orig, os_mode),
                    plist,
                    bm,
                    m_blk,
                    bn,
                    n_blk,
                    left_slice,
                    right_slice,
                )
            )

        dim_buckets_map: dict[tuple[torch.device, int], _DimBucket] = {}
        for (dev, dim), total_count in dim_counts.items():
            S = torch.zeros((total_count, dim, dim), device=dev, dtype=torch.float32)
            if self.decomp_mode == "it_cancels":
                use_bf16_db = self.use_bf16_apply and dev.type == "cuda"
                P = torch.zeros(
                    (total_count, self.q_poles, dim, dim), device=dev, dtype=torch.float32
                )
                P_bf16 = (
                    torch.zeros(
                        (total_count, self.q_poles, dim, dim), device=dev, dtype=torch.bfloat16
                    )
                    if use_bf16_db
                    else None
                )
                Q_bf16 = (
                    torch.empty((total_count, dim, dim), device=dev, dtype=torch.bfloat16)
                    if use_bf16_db
                    else None
                )
                Z = torch.zeros(
                    (total_count, dim, self.sketch_rank), device=dev, dtype=torch.float32
                )
                Z_scaled = torch.empty_like(Z)
                z_scale_buf = torch.empty((total_count, 1, 1), device=dev, dtype=torch.float32)
                omega_buf = torch.empty(
                    (total_count, dim, self.sketch_rank), device=dev, dtype=torch.float32
                )
                omega_bf16 = (
                    torch.empty(
                        (total_count, dim, self.sketch_rank), device=dev, dtype=torch.bfloat16
                    )
                    if use_bf16_db
                    else None
                )
                V_buf = (
                    torch.empty(
                        (total_count, dim, self.sketch_rank), device=dev, dtype=torch.float32
                    )
                    if use_bf16_db
                    else None
                )
                s0 = torch.ones((total_count,), device=dev, dtype=torch.float32)
                s0_rsqrt = torch.ones((total_count,), device=dev, dtype=torch.float32)
                eta_prev_buf = torch.ones((total_count,), device=dev, dtype=torch.float32)
                eta_cur_buf = torch.ones((total_count,), device=dev, dtype=torch.float32)
                gram_buf = (
                    torch.empty(
                        (total_count, self.sketch_rank, self.sketch_rank),
                        device=dev,
                        dtype=torch.float32,
                    )
                    if self.sketch_mode == "ortho"
                    else None
                )
                eye_k = (
                    torch.eye(self.sketch_rank, device=dev, dtype=torch.float32).unsqueeze(0)
                    if self.sketch_mode == "ortho"
                    else None
                )
                deg_mask = torch.zeros((total_count,), device=dev, dtype=torch.bool)
                cans_ws = None
                if self.staggered_refresh:
                    n_chunks = min(self.stag_max_chunks, total_count) if total_count >= 1 else 1
                    stag_slices = [
                        slice((i * total_count) // n_chunks, ((i + 1) * total_count) // n_chunks)
                        for i in range(n_chunks)
                    ]
                    stag_scalars_buf: torch.Tensor | None = torch.empty(
                        (3, total_count), device=dev, dtype=torch.float32
                    )
                    stag_ring: _EventGuardedPinnedRing | None = _EventGuardedPinnedRing(
                        3 * total_count, torch.float32, dev, ring_size=64
                    )
                else:
                    stag_slices = []
                    stag_scalars_buf = None
                    stag_ring = None
            else:
                P = torch.zeros((total_count, dim, dim), device=dev, dtype=torch.float32)
                P_bf16 = None
                Q_bf16 = None
                Z = None
                Z_scaled = None
                z_scale_buf = None
                omega_buf = None
                omega_bf16 = None
                V_buf = None
                s0 = None
                s0_rsqrt = None
                eta_prev_buf = None
                eta_cur_buf = None
                gram_buf = None
                eye_k = None
                deg_mask = None
                stag_slices = []
                stag_scalars_buf = None
                stag_ring = None
                cans_ws = (
                    _CansWorkspace.allocate(total_count, dim, dev)
                    if (self.decomp_mode == "cans" and dev.type == "cuda")
                    else None
                )
            dim_buckets_map[(dev, dim)] = _DimBucket(
                device=dev,
                dim=dim,
                count=total_count,
                S=S,
                P=P,
                Z=Z,
                Z_scaled=Z_scaled,
                z_scale_buf=z_scale_buf,
                omega_buf=omega_buf,
                omega_bf16=omega_bf16,
                P_bf16=P_bf16,
                Q_bf16=Q_bf16,
                V_buf=V_buf,
                s0=s0,
                s0_rsqrt=s0_rsqrt,
                eta_prev_buf=eta_prev_buf,
                eta_cur_buf=eta_cur_buf,
                gram_buf=gram_buf,
                eye_k=eye_k,
                degenerate_mask=deg_mask,
                cans_ws=cans_ws,
                dt=0,
                dt_vec=[0] * total_count,
                stag_slices=stag_slices,
                stag_cursor=0,
                stag_scalars_buf=stag_scalars_buf,
                stag_ring=stag_ring,
            )

        matrix_buckets: list[_MatrixBucket] = []
        all_params: list[torch.nn.Parameter] = []
        all_G_views: list[torch.Tensor] = []
        expected_cov_slices = 0
        restored_cov_slices = 0
        restored_p_slices = 0

        for (
            (local_g_idx, dev, m_orig, n_orig, os_mode),
            plist,
            bm,
            m,
            bn,
            n,
            left_slice,
            right_slice,
        ) in slice_assignments:
            k_params = len(plist)
            n_blk_tot = bm * bn
            count = k_params * n_blk_tot
            is_blocked = n_blk_tot > 1
            is_one_sided = os_mode != "none"
            G_buf = torch.empty((count, m, n), device=dev, dtype=torch.float32)
            if is_blocked:
                G_raw_buf: torch.Tensor | None = torch.empty(
                    (k_params, m_orig, n_orig), device=dev, dtype=torch.float32
                )
                U_raw_buf: torch.Tensor | None = torch.empty(
                    (k_params, m_orig, n_orig), device=dev, dtype=torch.float32
                )
                G_views = [G_raw_buf[i] for i in range(k_params)]
            else:
                G_raw_buf = None
                U_raw_buf = None
                G_views = [G_buf[i] for i in range(k_params)]
            ptrs_tuple = tuple(p.data_ptr() for p in plist)
            param_ptrs = torch.tensor(ptrs_tuple, device=dev, dtype=torch.int64)
            is_dense_mode = self.decomp_mode in ("eigh", "cans")
            use_bf16_mb = (
                self.decomp_mode == "it_cancels" and self.use_bf16_apply and dev.type == "cuda"
            )
            norm_row_wise = (self.normuon_axis == "row") or (m_orig >= n_orig)
            v_len = m_orig if norm_row_wise else n_orig
            nor_v = (
                torch.zeros((k_params, v_len), device=dev, dtype=torch.float32)
                if self.normuon_norm
                else None
            )
            nor_v_cur = (
                torch.empty((k_params, v_len), device=dev, dtype=torch.float32)
                if self.normuon_norm
                else None
            )
            nor_scale = (
                torch.ones((k_params, v_len), device=dev, dtype=torch.float32)
                if self.normuon_norm
                else None
            )
            d_long = m if os_mode == "right" else n
            one_sided_omega_buf = (
                torch.empty((count, d_long, self.sketch_rank), device=dev, dtype=torch.float32)
                if (is_one_sided and self.decomp_mode == "it_cancels")
                else None
            )
            one_sided_omega_bf16 = (
                torch.empty((count, d_long, self.sketch_rank), device=dev, dtype=torch.bfloat16)
                if (is_one_sided and use_bf16_mb)
                else None
            )
            one_sided_gram_buf = (
                torch.empty(
                    (count, self.sketch_rank, self.sketch_rank), device=dev, dtype=torch.float32
                )
                if (is_one_sided and self.decomp_mode == "it_cancels" and self.sketch_mode == "ortho")
                else None
            )
            one_sided_eye_k = (
                torch.eye(self.sketch_rank, device=dev, dtype=torch.float32).unsqueeze(0)
                if (is_one_sided and self.decomp_mode == "it_cancels" and self.sketch_mode == "ortho")
                else None
            )
            l_bkt = dim_buckets_map[(dev, m)] if left_slice is not None else None
            r_bkt = dim_buckets_map[(dev, n)] if right_slice is not None else None
            s_shape_val = (
                compute_one_sided_mup_shape_scale(m_orig, n_orig, self.mup_gamma)
                if is_one_sided
                else compute_mup_shape_scale(m_orig, n_orig)
            )
            mb = _MatrixBucket(
                device=dev,
                local_group_idx=local_g_idx,
                one_sided_mode=os_mode,
                m=m,
                n=n,
                m_orig=m_orig,
                n_orig=n_orig,
                bm=bm,
                bn=bn,
                n_blk=n_blk_tot,
                is_blocked=is_blocked,
                params=plist,
                param_ptrs=param_ptrs,
                param_ptrs_tuple=ptrs_tuple,
                M=torch.zeros((count, m, n), device=dev, dtype=torch.float32),
                N_buf=torch.empty((count, m, n), device=dev, dtype=torch.float32),
                G_buf=G_buf,
                G_views=G_views,
                G_raw_buf=G_raw_buf,
                U_raw_buf=U_raw_buf,
                GPb_buf=(
                    torch.empty((count, m, n), device=dev, dtype=torch.float32)
                    if (is_dense_mode and not is_one_sided)
                    else None
                ),
                PaG_buf=(
                    torch.empty((count, m, n), device=dev, dtype=torch.float32)
                    if (is_dense_mode and not is_one_sided)
                    else None
                ),
                Y_buf=(
                    torch.empty((count, m, n), device=dev, dtype=torch.float32)
                    if (is_dense_mode and not is_one_sided)
                    else None
                ),
                U_buf=(
                    torch.empty((count, m, n), device=dev, dtype=torch.float32)
                    if (is_dense_mode or use_bf16_mb)
                    else None
                ),
                N_bf16=(
                    torch.empty((count, m, n), device=dev, dtype=torch.bfloat16)
                    if use_bf16_mb
                    else None
                ),
                Y_bf16=(
                    torch.empty((count, m, n), device=dev, dtype=torch.bfloat16)
                    if (use_bf16_mb and not is_one_sided)
                    else None
                ),
                eta_ab_buf=(
                    torch.empty((count, 1, 1), device=dev, dtype=torch.float32)
                    if (use_bf16_mb and not is_one_sided)
                    else None
                ),
                exact_alpha_a_buf=(
                    torch.empty((count,), device=dev, dtype=torch.float32)
                    if (
                        self.decomp_mode == "it_cancels"
                        and self.exact_cov_tracking
                        and os_mode in ("none", "left")
                    )
                    else None
                ),
                exact_alpha_b_buf=(
                    torch.empty((count,), device=dev, dtype=torch.float32)
                    if (
                        self.decomp_mode == "it_cancels"
                        and self.exact_cov_tracking
                        and os_mode in ("none", "right")
                    )
                    else None
                ),
                one_sided_omega_buf=one_sided_omega_buf,
                one_sided_omega_bf16=one_sided_omega_bf16,
                one_sided_gram_buf=one_sided_gram_buf,
                one_sided_eye_k=one_sided_eye_k,
                cautious_partial_buf=(
                    torch.empty(
                        (k_params, min(256, max(1, (m_orig * n_orig + 1023) // 1024))),
                        device=dev,
                        dtype=torch.float32,
                    )
                    if self.cautious
                    else None
                ),
                cautious_scales=(
                    torch.ones((k_params,), device=dev, dtype=torch.float32)
                    if self.cautious
                    else None
                ),
                norm_row_wise=norm_row_wise,
                nor_v=nor_v,
                nor_v_cur=nor_v_cur,
                nor_scale=nor_scale,
                nor_steps=[0] * k_params,
                left_bucket=l_bkt,
                left_slice=left_slice,
                right_bucket=r_bkt,
                right_slice=right_slice,
                all_fp32_params=all(p.dtype == torch.float32 for p in plist),
                all_bf16_params=all(p.dtype == torch.bfloat16 for p in plist),
                s_shape=s_shape_val,
            )
            matrix_buckets.append(mb)
            all_params.extend(plist)
            all_G_views.extend(G_views)

            # Populate zero-copy state views (restoring checkpoint buffers if load_state_dict ran)
            for i, p in enumerate(plist):
                st = self.state[p]
                if is_blocked:
                    sl_b = slice(i * n_blk_tot, (i + 1) * n_blk_tot)
                    m_view = mb.M[sl_b]
                    ex_m = st.get("exp_avg")
                    if isinstance(ex_m, torch.Tensor) and ex_m.shape == m_view.shape:
                        m_view.copy_(ex_m.to(device=dev, dtype=torch.float32))
                    st["exp_avg"] = m_view
                    if l_bkt is not None and left_slice is not None:
                        expected_cov_slices += 1
                        sl_l = slice(
                            left_slice.start + i * n_blk_tot,
                            left_slice.start + (i + 1) * n_blk_tot,
                        )
                        sa_v, pa_v = l_bkt.S[sl_l], l_bkt.P[sl_l]
                        ex_sa = st.get("S_a")
                        if isinstance(ex_sa, torch.Tensor) and ex_sa.shape == sa_v.shape:
                            sa_v.copy_(ex_sa.to(device=dev, dtype=torch.float32))
                            restored_cov_slices += 1
                        ex_pa = st.get("P_a")
                        if isinstance(ex_pa, torch.Tensor) and ex_pa.shape == pa_v.shape:
                            pa_v.copy_(ex_pa.to(device=dev, dtype=torch.float32))
                            restored_p_slices += 1
                        st["S_a"] = sa_v
                        st["P_a"] = pa_v
                    if r_bkt is not None and right_slice is not None:
                        expected_cov_slices += 1
                        sl_r = slice(
                            right_slice.start + i * n_blk_tot,
                            right_slice.start + (i + 1) * n_blk_tot,
                        )
                        sb_v, pb_v = r_bkt.S[sl_r], r_bkt.P[sl_r]
                        ex_sb = st.get("S_b")
                        if isinstance(ex_sb, torch.Tensor) and ex_sb.shape == sb_v.shape:
                            sb_v.copy_(ex_sb.to(device=dev, dtype=torch.float32))
                            restored_cov_slices += 1
                        ex_pb = st.get("P_b")
                        if isinstance(ex_pb, torch.Tensor) and ex_pb.shape == pb_v.shape:
                            pb_v.copy_(ex_pb.to(device=dev, dtype=torch.float32))
                            restored_p_slices += 1
                        st["S_b"] = sb_v
                        st["P_b"] = pb_v
                else:
                    m_view = mb.M[i]
                    ex_m = st.get("exp_avg")
                    if isinstance(ex_m, torch.Tensor) and ex_m.shape == m_view.shape:
                        m_view.copy_(ex_m.to(device=dev, dtype=torch.float32))
                    st["exp_avg"] = m_view
                    if l_bkt is not None and left_slice is not None:
                        expected_cov_slices += 1
                        sa_v = l_bkt.S[left_slice.start + i]
                        pa_v = l_bkt.P[left_slice.start + i]
                        ex_sa = st.get("S_a")
                        if isinstance(ex_sa, torch.Tensor) and ex_sa.shape == sa_v.shape:
                            sa_v.copy_(ex_sa.to(device=dev, dtype=torch.float32))
                            restored_cov_slices += 1
                        ex_pa = st.get("P_a")
                        if isinstance(ex_pa, torch.Tensor) and ex_pa.shape == pa_v.shape:
                            pa_v.copy_(ex_pa.to(device=dev, dtype=torch.float32))
                            restored_p_slices += 1
                        st["S_a"] = sa_v
                        st["P_a"] = pa_v
                    if r_bkt is not None and right_slice is not None:
                        expected_cov_slices += 1
                        sb_v = r_bkt.S[right_slice.start + i]
                        pb_v = r_bkt.P[right_slice.start + i]
                        ex_sb = st.get("S_b")
                        if isinstance(ex_sb, torch.Tensor) and ex_sb.shape == sb_v.shape:
                            sb_v.copy_(ex_sb.to(device=dev, dtype=torch.float32))
                            restored_cov_slices += 1
                        ex_pb = st.get("P_b")
                        if isinstance(ex_pb, torch.Tensor) and ex_pb.shape == pb_v.shape:
                            pb_v.copy_(ex_pb.to(device=dev, dtype=torch.float32))
                            restored_p_slices += 1
                        st["S_b"] = sb_v
                        st["P_b"] = pb_v
                if mb.nor_v is not None:
                    nv_v = mb.nor_v[i]
                    ex_nv = st.get("normuon_v")
                    if isinstance(ex_nv, torch.Tensor) and ex_nv.shape == nv_v.shape:
                        nv_v.copy_(ex_nv.to(device=dev, dtype=torch.float32))
                    st["normuon_v"] = nv_v

        single_dev = next(iter(devices)) if len(devices) == 1 else None
        is_single_cuda = single_dev is not None and single_dev.type == "cuda"
        n_groups_plan = len(group_indices_t)
        n_scalars = 6 + 2 * n_groups_plan
        scalars_buf = (
            torch.empty((n_scalars,), dtype=torch.float32, device=single_dev)
            if single_dev is not None
            else None
        )
        scalars_cpu = (
            torch.empty((64, n_scalars), dtype=torch.float32, pin_memory=is_single_cuda)
            if single_dev is not None
            else None
        )
        group_scalars_views = (
            [scalars_buf[6 + 2 * lg : 8 + 2 * lg] for lg in range(n_groups_plan)]
            if scalars_buf is not None
            else []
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

        all_G_bf16_views: list[torch.Tensor] | None = None
        if matrix_buckets and all(
            (not mb.is_blocked) and (mb.N_bf16 is not None) for mb in matrix_buckets
        ):
            all_G_bf16_views = [
                mb.N_bf16[i]
                for mb in matrix_buckets
                if mb.N_bf16 is not None
                for i in range(len(mb.params))
            ]

        restored_any_cov = restored_cov_slices > 0
        restored_all_p = (expected_cov_slices > 0) and (restored_p_slices == expected_cov_slices)
        plan = _GroupPlan(
            param_ids=param_ids,
            group_indices=group_indices_t,
            device=single_dev,
            is_single_cuda_device=is_single_cuda,
            step=1 if restored_any_cov else 0,
            rng_counter=0,
            force_refresh=restored_any_cov,
            matrix_buckets=matrix_buckets,
            dim_buckets=list(dim_buckets_map.values()),
            all_params=all_params,
            all_G_views=all_G_views,
            all_G_bf16_views=all_G_bf16_views,
            all_param_ptrs_tuple=tuple(p.data_ptr() for p in all_params),
            scalars_buf=scalars_buf,
            scalars_cpu=scalars_cpu,
            group_scalars_views=group_scalars_views,
            rng_seed_buf=rng_seed_buf,
            rng_seed_cpu=rng_seed_cpu,
        )
        plan_meta = self._restored_okls_meta_plans.pop(int(plan_key), None)
        restored_exact_meta = False
        if isinstance(plan_meta, dict):
            dim_metas = plan_meta.get("dim_buckets")
            mat_metas = plan_meta.get("matrix_buckets")
            grp_meta = plan_meta.get("group_indices")
            if (
                isinstance(dim_metas, list)
                and isinstance(mat_metas, list)
                and isinstance(grp_meta, (list, tuple))
                and tuple(int(g) for g in grp_meta) == group_indices_t
                and len(dim_metas) == len(plan.dim_buckets)
                and len(mat_metas) == len(plan.matrix_buckets)
                and all(
                    isinstance(dm, dict)
                    and int(dm.get("dim", -1)) == db.dim
                    and int(dm.get("count", -1)) == db.count
                    for db, dm in zip(plan.dim_buckets, dim_metas)
                )
                and all(
                    isinstance(mm, dict)
                    and int(mm.get("local_group_idx", -1)) == mb.local_group_idx
                    and int(mm.get("m_orig", -1)) == mb.m_orig
                    and int(mm.get("n_orig", -1)) == mb.n_orig
                    and str(mm.get("one_sided_mode", "")) == mb.one_sided_mode
                    and isinstance(mm.get("nor_steps"), list)
                    and len(mm["nor_steps"]) == len(mb.params)
                    for mb, mm in zip(plan.matrix_buckets, mat_metas)
                )
            ):
                plan.step = int(plan_meta.get("step", 0))
                plan.rng_counter = int(plan_meta.get("rng_counter", 0))
                plan.force_refresh = bool(plan_meta.get("force_refresh", False))
                plan.refresh_count = int(plan_meta.get("refresh_count", 0))
                plan.staggered_refresh_count = int(plan_meta.get("staggered_refresh_count", 0))
                plan.bg_refresh_count = int(plan_meta.get("bg_refresh_count", 0))
                for mb, mm in zip(plan.matrix_buckets, mat_metas):
                    mb.nor_steps = [int(s) for s in mm["nor_steps"]]
                restored_all_s0 = True
                for db, dm in zip(plan.dim_buckets, dim_metas):
                    db.dt = int(dm.get("dt", 0))
                    dt_vec_raw = dm.get("dt_vec", [])
                    db.dt_vec = (
                        [int(x) for x in dt_vec_raw]
                        if isinstance(dt_vec_raw, list) and len(dt_vec_raw) == db.count
                        else [db.dt] * db.count
                    )
                    db.stag_cursor = int(dm.get("stag_cursor", 0))
                    db.last_stag_step = int(dm.get("last_stag_step", -1))
                    db.has_degenerate_anchor = bool(dm.get("has_degenerate_anchor", False))
                    if db.degenerate_mask is not None:
                        dm_deg = dm.get("degenerate_mask")
                        if isinstance(dm_deg, torch.Tensor) and tuple(dm_deg.shape) == tuple(
                            db.degenerate_mask.shape
                        ):
                            db.degenerate_mask.copy_(dm_deg.to(device=db.device, dtype=torch.bool))
                    if db.s0 is not None:
                        dm_s0 = dm.get("s0")
                        if isinstance(dm_s0, torch.Tensor) and tuple(dm_s0.shape) == tuple(
                            db.s0.shape
                        ):
                            db.s0.copy_(dm_s0.to(device=db.device, dtype=torch.float32))
                            if db.s0_rsqrt is not None:
                                dm_s0_rsqrt = dm.get("s0_rsqrt")
                                if (
                                    isinstance(dm_s0_rsqrt, torch.Tensor)
                                    and tuple(dm_s0_rsqrt.shape) == tuple(db.s0_rsqrt.shape)
                                ):
                                    db.s0_rsqrt.copy_(
                                        dm_s0_rsqrt.to(device=db.device, dtype=torch.float32)
                                    )
                                else:
                                    db.s0_rsqrt.copy_(db.s0.rsqrt())
                        else:
                            restored_all_s0 = False

                if plan.step > 0:
                    if self.decomp_mode == "it_cancels":
                        if restored_all_p and restored_all_s0:
                            for db in plan.dim_buckets:
                                if db.P_bf16 is not None:
                                    db.P_bf16.copy_(db.P)
                                if db.Q_bf16 is not None:
                                    self._materialize_db_q_bf16_(db)
                        else:
                            eps0 = float(self.param_groups[group_indices_t[0]]["eps"])
                            self._refresh_it_cancels_buckets_(
                                plan, plan.dim_buckets, eps0, materialize_q=True
                            )
                            plan.force_refresh = False
                    elif not restored_all_p:
                        for db in plan.dim_buckets:
                            symmetrize_inplace_(db.S)
                        plan.force_refresh = True
                restored_exact_meta = True

        if restored_any_cov and not restored_exact_meta:
            for mb in plan.matrix_buckets:
                mb.nor_steps = [1] * len(mb.params)
            if self.decomp_mode == "it_cancels":
                eps0 = float(self.param_groups[group_indices_t[0]]["eps"])
                self._refresh_it_cancels_buckets_(plan, plan.dim_buckets, eps0, materialize_q=True)
                plan.force_refresh = False
            else:
                for db in plan.dim_buckets:
                    symmetrize_inplace_(db.S)
        self._group_plans[plan_key] = plan
        return plan

    def _refresh_param_ptrs_if_needed(self, mb: _MatrixBucket) -> None:
        cur_ptrs = tuple(p.data_ptr() for p in mb.params)
        if cur_ptrs != mb.param_ptrs_tuple:
            mb.param_ptrs_tuple = cur_ptrs
            mb.param_ptrs.copy_(torch.tensor(cur_ptrs, dtype=torch.int64, device=mb.device))

    @staticmethod
    def _pack_blocked_grads_(mb: _MatrixBucket) -> None:
        """Pack raw `(K, m_orig, n_orig)` grads into `(K*bm*bn, m_blk, n_blk)` `mb.G_buf`."""
        if not mb.is_blocked:
            return
        assert mb.G_raw_buf is not None
        k_p = len(mb.params)
        packed = (
            mb.G_raw_buf.view(k_p, mb.bm, mb.m, mb.bn, mb.n)
            .permute(0, 1, 3, 2, 4)
            .reshape(k_p * mb.n_blk, mb.m, mb.n)
        )
        mb.G_buf.copy_(packed)

    @staticmethod
    def _unpack_blocked_updates_(mb: _MatrixBucket, U_blk: torch.Tensor) -> torch.Tensor:
        """Unpack `(K*bm*bn, m_blk, n_blk)` updates into `(K, m_orig, n_orig)` `mb.U_raw_buf`."""
        if not mb.is_blocked:
            return U_blk
        assert mb.U_raw_buf is not None
        k_p = len(mb.params)
        unpacked = (
            U_blk.view(k_p, mb.bm, mb.bn, mb.m, mb.n)
            .permute(0, 1, 3, 2, 4)
            .reshape(k_p, mb.m_orig, mb.n_orig)
        )
        mb.U_raw_buf.copy_(unpacked)
        return mb.U_raw_buf

    def _populate_step_scalars(
        self,
        plan: _GroupPlan,
        *,
        group_lr_decay: list[tuple[float, float]],
        beta2: float,
        dt_prev: int,
        dt_cur: int,
        inv_bc2_nor: float = 1.0,
    ) -> None:
        assert plan.scalars_buf is not None and plan.scalars_cpu is not None
        gamma_dt = (1.0 - beta2) * (beta2 ** (-dt_cur))
        eta_prev_dt = beta2 ** (-0.5 * dt_prev)
        eta_cur_dt = beta2 ** (-0.5 * dt_cur)
        s = plan.scalars_cpu[plan.h2d_slot & 63]
        plan.h2d_slot += 1
        s[0] = group_lr_decay[0][0]
        s[1] = group_lr_decay[0][1]
        s[2] = gamma_dt
        s[3] = eta_prev_dt
        s[4] = eta_cur_dt
        s[5] = inv_bc2_nor
        for lg, (lr_cmom_g, dec_g) in enumerate(group_lr_decay):
            s[6 + 2 * lg] = lr_cmom_g
            s[7 + 2 * lg] = dec_g
        plan.scalars_buf.copy_(s, non_blocking=plan.is_single_cuda_device)

    @torch.no_grad()
    def _fill_one_sided_omega_(
        self,
        plan: _GroupPlan,
        mb: _MatrixBucket,
        *,
        seed_offset: int,
        inv_sqrt_k: float,
    ) -> None:
        """Populate unbiased long-axis sketch matrix `mb.one_sided_omega_buf` (`E[Omega Omega^T] = I`)."""
        assert mb.one_sided_omega_buf is not None
        d_long = mb.m if mb.one_sided_mode == "right" else mb.n
        if plan.rng_seed_buf is not None:
            if self.sketch_mode == "ortho":
                fill_ortho_rademacher_philox_(
                    mb.one_sided_omega_buf,
                    plan.rng_seed_buf,
                    scale=math.sqrt(float(d_long) / float(self.sketch_rank)),
                    seed_offset=seed_offset,
                    out_bf16=mb.one_sided_omega_bf16,
                    gram_buf=mb.one_sided_gram_buf,
                    eye_k=mb.one_sided_eye_k,
                )
            else:
                fill_rademacher_philox_(
                    mb.one_sided_omega_buf,
                    plan.rng_seed_buf,
                    inv_sqrt_k,
                    seed_offset=seed_offset,
                )
                if mb.one_sided_omega_bf16 is not None:
                    mb.one_sided_omega_bf16.copy_(mb.one_sided_omega_buf)
            return

        gen = self._get_generator(mb.device)
        bits = torch.randint(
            0,
            2,
            mb.one_sided_omega_buf.shape,
            device=mb.device,
            dtype=torch.int8,
            generator=gen,
        )
        sc_rad = 1.0 if self.sketch_mode == "ortho" else inv_sqrt_k
        mb.one_sided_omega_buf.copy_(bits.to(torch.float32).mul_(2.0 * sc_rad).sub_(sc_rad))
        if self.sketch_mode == "ortho":
            orthogonalize_sketch_columns_(
                mb.one_sided_omega_buf,
                scale=math.sqrt(float(d_long) / float(self.sketch_rank)),
                gram_buf=mb.one_sided_gram_buf,
                eye_k=mb.one_sided_eye_k,
            )
        if mb.one_sided_omega_bf16 is not None:
            mb.one_sided_omega_bf16.copy_(mb.one_sided_omega_buf)

    @torch.no_grad()
    def _warm_start_covariances(
        self,
        plan: _GroupPlan,
        eps: float,
    ) -> None:
        """Step-0 balanced OKLS warm start for S_a0 and S_b0 (2-sided & 1-sided short-axis)."""
        for mb in plan.matrix_buckets:
            G = mb.G_buf
            N, m, n = G.shape
            frob_sq = G.square().sum(dim=(-2, -1))

            if mb.one_sided_mode == "right":
                assert mb.right_bucket is not None and mb.right_slice is not None
                Sb = mb.right_bucket.S[mb.right_slice]
                torch.bmm(G.mT, G, out=Sb)
                Sb.mul_(1.0 / float(m))
                symmetrize_inplace_(Sb)
                k_b = Sb.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(float(n))
                Sb.diagonal(dim1=-2, dim2=-1).add_(k_b.unsqueeze(-1) + eps)
                if self.decomp_mode == "it_cancels":
                    assert mb.right_bucket.degenerate_mask is not None
                    zero_mask = frob_sq == 0.0
                    if bool(zero_mask.any().item()):
                        mb.right_bucket.degenerate_mask[mb.right_slice].copy_(zero_mask)
                        mb.right_bucket.has_degenerate_anchor = True
                continue

            if mb.one_sided_mode == "left":
                assert mb.left_bucket is not None and mb.left_slice is not None
                Sa = mb.left_bucket.S[mb.left_slice]
                torch.bmm(G, G.mT, out=Sa)
                Sa.mul_(1.0 / float(n))
                symmetrize_inplace_(Sa)
                k_a = Sa.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(float(m))
                Sa.diagonal(dim1=-2, dim2=-1).add_(k_a.unsqueeze(-1) + eps)
                if self.decomp_mode == "it_cancels":
                    assert mb.left_bucket.degenerate_mask is not None
                    zero_mask = frob_sq == 0.0
                    if bool(zero_mask.any().item()):
                        mb.left_bucket.degenerate_mask[mb.left_slice].copy_(zero_mask)
                        mb.left_bucket.has_degenerate_anchor = True
                continue

            assert (
                mb.left_bucket is not None
                and mb.left_slice is not None
                and mb.right_bucket is not None
                and mb.right_slice is not None
            )
            # Left covariance S_a0
            Sa = mb.left_bucket.S[mb.left_slice]
            torch.bmm(G, G.mT, out=Sa)
            scale_a = torch.sqrt(float(m) / (float(n) * frob_sq + eps)).view(N, 1, 1)
            Sa.mul_(scale_a)
            symmetrize_inplace_(Sa)
            k_a = Sa.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(float(m))
            Sa.diagonal(dim1=-2, dim2=-1).add_(k_a.unsqueeze(-1) + eps)

            # Right covariance S_b0
            Sb = mb.right_bucket.S[mb.right_slice]
            torch.bmm(G.mT, G, out=Sb)
            scale_b = torch.sqrt(float(n) / (float(m) * frob_sq + eps)).view(N, 1, 1)
            Sb.mul_(scale_b)
            symmetrize_inplace_(Sb)
            k_b = Sb.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(float(n))
            Sb.diagonal(dim1=-2, dim2=-1).add_(k_b.unsqueeze(-1) + eps)

            if self.decomp_mode == "it_cancels":
                assert (
                    mb.left_bucket.degenerate_mask is not None
                    and mb.right_bucket.degenerate_mask is not None
                )
                zero_mask = frob_sq == 0.0
                if bool(zero_mask.any().item()):
                    mb.left_bucket.degenerate_mask[mb.left_slice].copy_(zero_mask)
                    mb.right_bucket.degenerate_mask[mb.right_slice].copy_(zero_mask)
                    mb.left_bucket.has_degenerate_anchor = True
                    mb.right_bucket.has_degenerate_anchor = True

    def refresh_reject_count(self) -> int:
        """Total refreshed factor slices rejected as non-finite (host sync: call only for logging/tests)."""
        return int(sum(int(c.item()) for c in self._refresh_reject_counts.values()))

    def _add_refresh_rejects_(self, device: torch.device, n_rej: torch.Tensor) -> None:
        """Accumulate a device-side reject count (call on the stream that owns the counter; zero host sync)."""
        cnt = self._refresh_reject_counts.get(device)
        if cnt is None:
            cnt = torch.zeros((), device=device, dtype=torch.int64)
            self._refresh_reject_counts[device] = cnt
        cnt.add_(n_rej.to(device=device, dtype=torch.int64))

    @staticmethod
    def _guarded_copy_(
        src: torch.Tensor, dst: torch.Tensor, ok: torch.Tensor, ok_i32: torch.Tensor | None = None
    ) -> None:
        """`dst[m] = src[m]` iff `ok[m]` (per leading-dim slice), single pass, zero host sync."""
        M = int(src.shape[0])
        if (
            _HAS_TRITON
            and src.is_cuda
            and src.dtype == dst.dtype
            and src.shape == dst.shape
            and src.is_contiguous()
            and dst.is_contiguous()
            and src.numel() > 0
        ):
            n_per = src.numel() // M
            block = 4096
            bps = triton.cdiv(n_per, block)
            _okls_guarded_copy_kernel[(M * bps,)](
                src, dst, ok_i32 if ok_i32 is not None else ok.to(torch.int32), n_per, bps,
                BLOCK=block, num_warps=8,
            )
            return
        torch.where(ok.view((M,) + (1,) * (src.ndim - 1)), src.to(dst.dtype), dst, out=dst)

    @torch.no_grad()
    def _guarded_refresh_commit_(
        self,
        db: _DimBucket,
        sl: slice,
        P_new: torch.Tensor,
        s0_new: torch.Tensor,
        s0_rsqrt_new: torch.Tensor,
        *,
        P_bf16_new: torch.Tensor | None = None,
        Q_bf16_new: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Commit refreshed `(s0, s0_rsqrt, P, P_bf16, Q_bf16)` for slice `sl` only where finite.

        Each factor slice `m` is accepted iff `P_new[m]` and `s0_new[m]` are finite; rejected slices keep
        their previous (consistent) `(s0, P, P_bf16, Q_bf16)`, so a singular / Inf / NaN refresh can never
        poison the persistent Woodbury factor. Finiteness is tested with a single-pass `vector_norm`
        (Inf/NaN propagate), and the commit is a Triton guarded copy that skips rejected slices: one extra
        read of `P_new` over a plain copy, zero host syncs, CUDA-graph-safe.
        Returns the number of rejected slices as a 0-D device tensor.
        """
        assert db.s0 is not None and db.s0_rsqrt is not None
        M = int(P_new.shape[0])
        s0_f = s0_new.reshape(M)
        # `vector_norm` propagates Inf/NaN (and overflows to Inf for |P| >~ 1e19), so a finite P-norm
        # also guarantees a finite `Q = c0*I + sum_j w_j P_j^T P_j`; `s0` is clamped >= eps upstream.
        ok = torch.isfinite(torch.linalg.vector_norm(P_new.reshape(M, -1), dim=1)) & torch.isfinite(s0_f)
        s0_v = db.s0[sl]
        sr_v = db.s0_rsqrt[sl]
        torch.where(ok, s0_f, s0_v, out=s0_v)
        torch.where(ok, s0_rsqrt_new.reshape(M), sr_v, out=sr_v)
        P_v = db.P[sl]
        ok_i = ok.to(torch.int32)
        self._guarded_copy_(P_new, P_v, ok, ok_i)
        if db.P_bf16 is not None:
            Pb_v = db.P_bf16[sl]
            if P_bf16_new is not None:
                self._guarded_copy_(P_bf16_new, Pb_v, ok, ok_i)
            else:
                Pb_v.copy_(P_v)
        if Q_bf16_new is not None and db.Q_bf16 is not None:
            self._guarded_copy_(Q_bf16_new, db.Q_bf16[sl], ok, ok_i)
        return (~ok).sum()

    @torch.no_grad()
    def _materialize_db_q_bf16_(self, db: _DimBucket) -> None:
        """Materialize symmetric Q_bf16 = c0*I + sum_j w_j P_j^T P_j directly into db.Q_bf16."""
        if db.Q_bf16 is None or db.P_bf16 is None:
            return
        _, weights, c0 = self._get_poles(db.device)
        materialize_poles(
            db.P,
            weights,
            c0,
            use_bf16_bmm=True,
            P_bf16=db.P_bf16,
            out_dtype=torch.bfloat16,
            out=db.Q_bf16,
        )

    def _refresh_it_cancels_buckets_(
        self,
        plan: _GroupPlan,
        refresh_dbs: list[_DimBucket],
        eps: float,
        *,
        materialize_q: bool = False,
    ) -> None:
        """Refresh one or more `it_cancels` dim buckets (concurrent multi-stream on CUDA)."""
        if not refresh_dbs:
            return
        plan.refresh_count += 1
        safe_eps = eps if eps > 0.0 else 1e-12
        # Step 1: symmetrize + spectral anchor on main stream (fast O(r^2), populates poles cache).
        # `s0` is committed together with `P` by `_guarded_refresh_commit_` (self-healing guard).
        s_norms: list[torch.Tensor] = []
        s0_list: list[torch.Tensor] = []
        sigmas_list: list[torch.Tensor] = []
        for db in refresh_dbs:
            assert (
                db.s0 is not None
                and db.s0_rsqrt is not None
                and db.degenerate_mask is not None
            )
            symmetrize_inplace_(db.S)
            raw_s0 = estimate_max_eigenvalue(db.S)
            s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
            s0_list.append(s0)
            s_norms.append(db.S / s0[:, None, None])
            sigmas, _, _ = self._get_poles(db.device)
            sigmas_list.append(sigmas)
            deg_mask = raw_s0 <= 10.0 * max(safe_eps, 1e-12)
            db.degenerate_mask.copy_(deg_mask)
            if plan.step == 0 or db.has_degenerate_anchor or plan.force_refresh:
                db.has_degenerate_anchor = bool(deg_mask.any().item())
            db.dt = 0
            db.dt_vec = [0] * db.count
            db.stag_cursor = 0

        # Zero-sync steady-state refresh: when non-degenerate & pole-shifted (sigma_min >= 1e-5),
        # G = sym(S)/s0 + sigma*I is strictly SPD -> skip synchronous D2H `info != 0` check!
        do_check_info = bool(
            plan.step == 0
            or plan.force_refresh
            or any(db.has_degenerate_anchor for db in refresh_dbs)
            or self.pole_lmin < 1e-5
        )

        # Step 2: run Cholesky+Inverse refresh concurrently across dim buckets on CUDA!
        can_par = (
            len(refresh_dbs) > 1
            and plan.is_single_cuda_device
            and not torch.cuda.is_current_stream_capturing()
        )
        if can_par:
            while len(plan.refresh_streams) < len(refresh_dbs):
                plan.refresh_streams.append(torch.cuda.Stream(device=plan.device))
            main_stream = torch.cuda.current_stream(device=plan.device)
            ev_start = torch.cuda.Event()
            ev_start.record(main_stream)
            done_events: list[torch.cuda.Event] = []
            rej_list: list[torch.Tensor] = []
            for st, db, s_norm, s0, sigmas in zip(
                plan.refresh_streams, refresh_dbs, s_norms, s0_list, sigmas_list
            ):
                st.wait_event(ev_start)
                s_norm.record_stream(st)
                s0.record_stream(st)
                with torch.cuda.stream(st):
                    P_new = batched_cholesky_inv_refresh(
                        s_norm,
                        shifts=sigmas,
                        already_sym=True,
                        min_block=self.schur_min_block,
                        check_info=do_check_info,
                    )
                    n_rej = self._guarded_refresh_commit_(db, slice(None), P_new, s0, s0.rsqrt())
                    if materialize_q:
                        self._materialize_db_q_bf16_(db)
                    ev = torch.cuda.Event()
                    ev.record(st)
                    done_events.append(ev)
                    n_rej.record_stream(main_stream)
                    rej_list.append(n_rej)
            for ev in done_events:
                main_stream.wait_event(ev)
            for db, n_rej in zip(refresh_dbs, rej_list):
                self._add_refresh_rejects_(db.device, n_rej)
            return

        for db, s_norm, s0, sigmas in zip(refresh_dbs, s_norms, s0_list, sigmas_list):
            P_new = batched_cholesky_inv_refresh(
                s_norm,
                shifts=sigmas,
                already_sym=True,
                min_block=self.schur_min_block,
                check_info=do_check_info,
            )
            n_rej = self._guarded_refresh_commit_(db, slice(None), P_new, s0, s0.rsqrt())
            self._add_refresh_rejects_(db.device, n_rej)
            if materialize_q:
                self._materialize_db_q_bf16_(db)

    @torch.no_grad()
    def _refresh_it_cancels_slice_(
        self,
        plan: _GroupPlan,
        db: _DimBucket,
        sl: slice,
        eps: float,
        *,
        materialize_q: bool = True,
    ) -> None:
        """Refresh a single factor slice `sl` of `db` in-place (zero-sync W3-2b / G9-S3b refresh).

        Under `use_cudagraph=True` and `split_pole_streams=True` on steady-state single-factor
        slices (`M_sl == 1`, `do_check_info == False`), captures ONE reusable fork-join N-stream
        CUDAGraph per `_DimBucket` (`1` pole per sub-stream, `min_block=512` for `dim >= 2048`),
        cutting B300 `r=2048, q=4` slice refresh from `6.03 ms` -> `~2.36 ms` (`2.55x` faster)
        and CPU dispatch from `~4.0 ms` -> `~0.015 ms` with zero host-device syncs on replay.
        """
        assert (
            db.s0 is not None
            and db.s0_rsqrt is not None
            and db.degenerate_mask is not None
        )
        plan.staggered_refresh_count += 1
        safe_eps = eps if eps > 0.0 else 1e-12
        S_sl = db.S[sl]
        P_sl = db.P[sl]
        P_bf16_sl = db.P_bf16[sl] if db.P_bf16 is not None else None
        Q_bf16_sl = db.Q_bf16[sl] if db.Q_bf16 is not None else None

        sigmas, weights, c0 = self._get_poles(db.device)
        do_check_info = bool(db.has_degenerate_anchor or self.pole_lmin < 1e-5)
        M_sl = int(S_sl.shape[0])
        q_cnt = int(sigmas.shape[0])

        can_fork_join_cg = (
            self.use_cudagraph
            and (self.split_pole_streams or self.bg_staggered_refresh)
            and not do_check_info
            and M_sl == 1
            and q_cnt >= 2
            and plan.is_single_cuda_device
            and not torch.cuda.is_current_stream_capturing()
        )
        if can_fork_join_cg:
            assert plan.device is not None
            use_bg_buf_fallback = bool(self.bg_staggered_refresh)
            if use_bg_buf_fallback:
                n_str = 1
                eff_mb = self.schur_min_block
                self._ensure_stag_bg_buffers_(db, M_sl=M_sl, q_cnt=q_cnt)
                assert (
                    db.stag_bg_S_buf is not None
                    and db.stag_bg_P_buf is not None
                    and db.stag_bg_s0_buf is not None
                    and db.stag_bg_s0_rsqrt_buf is not None
                )
                S_buf = db.stag_bg_S_buf
                P_buf = db.stag_bg_P_buf
                P_bf16_buf = db.stag_bg_P_bf16_buf
                Q_bf16_buf = db.stag_bg_Q_bf16_buf
                s0_buf = db.stag_bg_s0_buf
                s0_rsqrt_buf = db.stag_bg_s0_rsqrt_buf
            else:
                n_str = min(q_cnt, max(1, int(self.max_refresh_streams)))
                eff_mb = max(self.schur_min_block, 512) if (db.dim >= 2048 and n_str >= 2) else self.schur_min_block
                if db.stag_cg_S_buf is None or tuple(db.stag_cg_S_buf.shape) != (M_sl, db.dim, db.dim):
                    db.stag_cg_S_buf = torch.empty((M_sl, db.dim, db.dim), device=db.device, dtype=torch.float32)
                    db.stag_cg_P_buf = torch.empty((M_sl, q_cnt, db.dim, db.dim), device=db.device, dtype=torch.float32)
                    db.stag_cg_P_bf16_buf = (
                        torch.empty((M_sl, q_cnt, db.dim, db.dim), device=db.device, dtype=torch.bfloat16)
                        if db.P_bf16 is not None
                        else None
                    )
                    db.stag_cg_Q_bf16_buf = (
                        torch.empty((M_sl, db.dim, db.dim), device=db.device, dtype=torch.bfloat16)
                        if db.Q_bf16 is not None
                        else None
                    )
                    db.stag_cg_s0_buf = torch.empty((M_sl,), device=db.device, dtype=torch.float32)
                    db.stag_cg_s0_rsqrt_buf = torch.empty((M_sl,), device=db.device, dtype=torch.float32)
                    db.stag_cg_graph = None
                    db.stag_cg_meta = None
                    db.stag_cg_warmed_keys.clear()
                if n_str >= 2:
                    while len(plan.refresh_streams) < n_str:
                        plan.refresh_streams.append(torch.cuda.Stream(device=plan.device, priority=0))
                assert (
                    db.stag_cg_S_buf is not None
                    and db.stag_cg_P_buf is not None
                    and db.stag_cg_s0_buf is not None
                    and db.stag_cg_s0_rsqrt_buf is not None
                )
                S_buf = db.stag_cg_S_buf
                P_buf = db.stag_cg_P_buf
                P_bf16_buf = db.stag_cg_P_bf16_buf
                Q_bf16_buf = db.stag_cg_Q_bf16_buf
                s0_buf = db.stag_cg_s0_buf
                s0_rsqrt_buf = db.stag_cg_s0_rsqrt_buf

            cur_s = torch.cuda.current_stream(device=plan.device)
            cg_key = (
                int(cur_s.cuda_stream),
                M_sl,
                q_cnt,
                db.dim,
                eff_mb,
                n_str,
                use_bg_buf_fallback,
                int(S_buf.data_ptr()),
                bool(materialize_q),
                bool(P_bf16_sl is not None),
                bool(Q_bf16_sl is not None),
                float(safe_eps),
            )

            def _run_fork_join_body() -> None:
                symmetrize_inplace_(S_buf)
                raw_s0 = estimate_max_eigenvalue(S_buf)
                s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
                s0_buf.copy_(s0)
                s0_rsqrt_buf.copy_(s0.rsqrt())
                s_norm = S_buf / s0[:, None, None]
                if n_str == 1:
                    batched_cholesky_inv_refresh(
                        s_norm,
                        shifts=sigmas,
                        out=P_buf,
                        out_bf16=P_bf16_buf,
                        already_sym=True,
                        min_block=eff_mb,
                        check_info=False,
                    )
                else:
                    c_stream = torch.cuda.current_stream(device=plan.device)
                    ev_start = torch.cuda.Event()
                    ev_start.record(c_stream)
                    is_cap = torch.cuda.is_current_stream_capturing()
                    done_events: list[torch.cuda.Event] = []
                    for idx_s in range(n_str):
                        p0 = (idx_s * q_cnt) // n_str
                        p1 = ((idx_s + 1) * q_cnt) // n_str
                        if p1 <= p0:
                            continue
                        p_slice = slice(p0, p1)
                        st = plan.refresh_streams[idx_s]
                        st.wait_event(ev_start)
                        if not is_cap:
                            s_norm.record_stream(st)
                        with torch.cuda.stream(st):
                            batched_cholesky_inv_refresh(
                                s_norm,
                                shifts=sigmas[p_slice],
                                out=P_buf[:, p_slice],
                                out_bf16=P_bf16_buf[:, p_slice] if P_bf16_buf is not None else None,
                                already_sym=True,
                                min_block=eff_mb,
                                check_info=False,
                            )
                            ev = torch.cuda.Event()
                            ev.record(st)
                            done_events.append(ev)
                    for ev in done_events:
                        c_stream.wait_event(ev)
                if materialize_q and Q_bf16_buf is not None and P_bf16_buf is not None:
                    materialize_poles(
                        P_buf,
                        weights,
                        c0,
                        use_bf16_bmm=True,
                        P_bf16=P_bf16_buf,
                        out_dtype=torch.bfloat16,
                        out=Q_bf16_buf,
                    )

            S_buf.copy_(S_sl)
            if db.stag_cg_graph is not None and db.stag_cg_meta == cg_key:
                db.stag_cg_graph.replay()
            elif cg_key in db.stag_cg_warmed_keys:
                cap_stream = None if cur_s == torch.cuda.default_stream(device=plan.device) else cur_s
                g_ref = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_ref, stream=cap_stream):
                    _run_fork_join_body()
                db.stag_cg_graph = g_ref
                db.stag_cg_meta = cg_key
                db.stag_cg_capture_count += 1
                g_ref.replay()
            else:
                _run_fork_join_body()
                db.stag_cg_warmed_keys.add(cg_key)

            n_rej = self._guarded_refresh_commit_(
                db,
                sl,
                P_buf,
                s0_buf,
                s0_rsqrt_buf,
                P_bf16_new=P_bf16_buf if P_bf16_sl is not None else None,
                Q_bf16_new=(
                    Q_bf16_buf if (materialize_q and Q_bf16_sl is not None and Q_bf16_buf is not None) else None
                ),
            )
            self._add_refresh_rejects_(db.device, n_rej)
            start, stop, _ = sl.indices(db.count)
            for idx in range(start, stop):
                db.dt_vec[idx] = 0
            return

        symmetrize_inplace_(S_sl)
        raw_s0 = estimate_max_eigenvalue(S_sl)
        s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
        s_norm = S_sl / s0[:, None, None]
        P_new = torch.empty_like(P_sl)

        can_split_eager = (
            self.split_pole_streams
            and not self.use_cudagraph
            and M_sl == 1
            and q_cnt >= 4
            and plan.is_single_cuda_device
            and not torch.cuda.is_current_stream_capturing()
        )
        if can_split_eager and self.max_refresh_streams >= 2:
            while len(plan.refresh_streams) < 2:
                plan.refresh_streams.append(torch.cuda.Stream(device=plan.device, priority=0))
            mid = q_cnt // 2
            main_stream = torch.cuda.current_stream(device=plan.device)
            ev_start = torch.cuda.Event()
            ev_start.record(main_stream)
            done_events = []
            for st, p_slice in zip(plan.refresh_streams[:2], (slice(0, mid), slice(mid, q_cnt))):
                st.wait_event(ev_start)
                s_norm.record_stream(st)
                P_new.record_stream(st)
                with torch.cuda.stream(st):
                    batched_cholesky_inv_refresh(
                        s_norm,
                        shifts=sigmas[p_slice],
                        out=P_new[:, p_slice],
                        already_sym=True,
                        min_block=self.schur_min_block,
                        check_info=do_check_info,
                    )
                    ev = torch.cuda.Event()
                    ev.record(st)
                    done_events.append(ev)
            for ev in done_events:
                main_stream.wait_event(ev)
        else:
            batched_cholesky_inv_refresh(
                s_norm,
                shifts=sigmas,
                out=P_new,
                already_sym=True,
                min_block=self.schur_min_block,
                check_info=do_check_info,
            )
        n_rej = self._guarded_refresh_commit_(db, sl, P_new, s0, s0.rsqrt())
        self._add_refresh_rejects_(db.device, n_rej)
        if materialize_q and Q_bf16_sl is not None and P_bf16_sl is not None:
            materialize_poles(
                P_sl,
                weights,
                c0,
                use_bf16_bmm=True,
                P_bf16=P_bf16_sl,
                out_dtype=torch.bfloat16,
                out=Q_bf16_sl,
            )
        start, stop, _ = sl.indices(db.count)
        for idx in range(start, stop):
            db.dt_vec[idx] = 0

    def _should_stagger_refresh(self, step_idx: int, n_chunks: int) -> bool:
        if step_idx <= 0 or n_chunks <= 0:
            return False
        stag_period = max(1, (self.refresh_freq + n_chunks - 1) // n_chunks)
        if self.exact_cov_every > 1 and (stag_period % self.exact_cov_every == 0):
            return (step_idx >= stag_period) and ((step_idx - 1) % stag_period == 0)
        return (step_idx % stag_period) == 0

    def _ensure_stag_bg_buffers_(self, db: _DimBucket, *, M_sl: int, q_cnt: int) -> None:
        if db.stag_bg_S_buf is None or tuple(db.stag_bg_S_buf.shape) != (M_sl, db.dim, db.dim):
            db.stag_bg_S_buf = torch.empty((M_sl, db.dim, db.dim), device=db.device, dtype=torch.float32)
            db.stag_bg_P_buf = torch.empty((M_sl, q_cnt, db.dim, db.dim), device=db.device, dtype=torch.float32)
            db.stag_bg_P_bf16_buf = (
                torch.empty((M_sl, q_cnt, db.dim, db.dim), device=db.device, dtype=torch.bfloat16)
                if db.P_bf16 is not None
                else None
            )
            db.stag_bg_Q_bf16_buf = (
                torch.empty((M_sl, db.dim, db.dim), device=db.device, dtype=torch.bfloat16)
                if db.Q_bf16 is not None
                else None
            )
            db.stag_bg_s0_buf = torch.empty((M_sl,), device=db.device, dtype=torch.float32)
            db.stag_bg_s0_rsqrt_buf = torch.empty((M_sl,), device=db.device, dtype=torch.float32)
            db.stag_bg_cg_graph = None
            db.stag_bg_cg_meta = None
            db.stag_bg_cg_warmed_keys.clear()
        if db.stag_bg_s_ready_ev is None:
            db.stag_bg_s_ready_ev = torch.cuda.Event()
        if db.stag_bg_done_ev is None:
            db.stag_bg_done_ev = torch.cuda.Event()

    @torch.no_grad()
    def _enqueue_bg_refresh_if_needed_(
        self,
        plan: _GroupPlan,
        *,
        next_step: int,
        eps: float,
    ) -> None:
        """G9-S3c post-replay snapshot of `db.S[sl]` (16 MB, ~4 us) for zero-lag BG Cholesky."""
        if (
            not self.bg_staggered_refresh
            or not self.staggered_refresh
            or self.decomp_mode != "it_cancels"
            or not plan.is_single_cuda_device
            or plan.device is None
            or plan.force_refresh
        ):
            return
        cur_s = torch.cuda.current_stream(device=plan.device)
        for db in plan.dim_buckets:
            if db.has_degenerate_anchor or not db.stag_slices or db.stag_bg_pending is not None:
                continue
            n_chunks = len(db.stag_slices)
            if not self._should_stagger_refresh(next_step, n_chunks):
                continue
            do_check_info = bool(db.has_degenerate_anchor or self.pole_lmin < 1e-5)
            if do_check_info:
                continue
            sl = db.stag_slices[db.stag_cursor % n_chunks]
            M_sl = int(db.S[sl].shape[0])
            if M_sl <= 0:
                continue
            sigmas, _, _ = self._get_poles(db.device)
            self._ensure_stag_bg_buffers_(db, M_sl=M_sl, q_cnt=int(sigmas.shape[0]))
            assert db.stag_bg_S_buf is not None and db.stag_bg_s_ready_ev is not None
            db.stag_bg_S_buf.copy_(db.S[sl])
            db.stag_bg_s_ready_ev.record(cur_s)
            db.stag_bg_pending = _PendingBgRefresh(
                sl=sl,
                eps=float(eps),
                target_step=int(next_step),
                materialize_q=True,
                launched=False,
                discard=False,
            )

    @torch.no_grad()
    def _commit_stag_bg_slice_(
        self,
        plan: _GroupPlan,
        db: _DimBucket,
        sl: slice,
        *,
        materialize_q: bool = True,
    ) -> None:
        assert (
            db.s0 is not None
            and db.s0_rsqrt is not None
            and db.stag_bg_s0_buf is not None
            and db.stag_bg_s0_rsqrt_buf is not None
            and db.stag_bg_P_buf is not None
        )
        plan.staggered_refresh_count += 1
        n_rej = self._guarded_refresh_commit_(
            db,
            sl,
            db.stag_bg_P_buf,
            db.stag_bg_s0_buf,
            db.stag_bg_s0_rsqrt_buf,
            P_bf16_new=db.stag_bg_P_bf16_buf if db.P_bf16 is not None else None,
            Q_bf16_new=(
                db.stag_bg_Q_bf16_buf
                if (materialize_q and db.Q_bf16 is not None and db.stag_bg_Q_bf16_buf is not None)
                else None
            ),
        )
        self._add_refresh_rejects_(db.device, n_rej)
        start, stop, _ = sl.indices(db.count)
        for idx in range(start, stop):
            db.dt_vec[idx] = 0

    @torch.no_grad()
    def launch_pending_bg_refresh(
        self,
        *,
        after_event: torch.cuda.Event | None = None,
    ) -> int:
        """Launch any queued G9-S3c Cholesky slices on 1 low-priority `bg_refresh_stream`."""
        launched_cnt = 0
        for plan in self._group_plans.values():
            if not plan.is_single_cuda_device or plan.device is None or plan.force_refresh:
                continue
            for db in plan.dim_buckets:
                pend = db.stag_bg_pending
                if pend is None or pend.launched or pend.discard:
                    continue
                if plan.bg_refresh_stream is None or plan.bg_refresh_stream.device != plan.device:
                    plan.bg_refresh_stream = torch.cuda.Stream(device=plan.device, priority=0)
                bg_s = plan.bg_refresh_stream
                assert (
                    db.stag_bg_s_ready_ev is not None
                    and db.stag_bg_done_ev is not None
                    and db.stag_bg_S_buf is not None
                    and db.stag_bg_P_buf is not None
                    and db.stag_bg_s0_buf is not None
                    and db.stag_bg_s0_rsqrt_buf is not None
                )
                bg_s.wait_event(db.stag_bg_s_ready_ev)
                if after_event is not None:
                    bg_s.wait_event(after_event)
                sigmas, weights, c0 = self._get_poles(db.device)
                safe_eps = pend.eps if pend.eps > 0.0 else 1e-12
                M_sl = int(db.stag_bg_S_buf.shape[0])
                q_cnt = int(sigmas.shape[0])
                S_buf = db.stag_bg_S_buf
                P_buf = db.stag_bg_P_buf
                P_bf16_buf = db.stag_bg_P_bf16_buf
                Q_bf16_buf = db.stag_bg_Q_bf16_buf
                s0_buf = db.stag_bg_s0_buf
                s0_rsqrt_buf = db.stag_bg_s0_rsqrt_buf
                eff_mb = self.schur_min_block

                def _run_bg_body() -> None:
                    symmetrize_inplace_(S_buf)
                    raw_s0 = estimate_max_eigenvalue(S_buf)
                    s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
                    s0_buf.copy_(s0)
                    s0_rsqrt_buf.copy_(s0.rsqrt())
                    s_norm = S_buf / s0[:, None, None]
                    batched_cholesky_inv_refresh(
                        s_norm,
                        shifts=sigmas,
                        out=P_buf,
                        out_bf16=P_bf16_buf,
                        already_sym=True,
                        min_block=eff_mb,
                        check_info=False,
                    )
                    if pend.materialize_q and Q_bf16_buf is not None and P_bf16_buf is not None:
                        materialize_poles(
                            P_buf,
                            weights,
                            c0,
                            use_bf16_bmm=True,
                            P_bf16=P_bf16_buf,
                            out_dtype=torch.bfloat16,
                            out=Q_bf16_buf,
                        )

                cg_key = (
                    int(bg_s.cuda_stream),
                    M_sl,
                    q_cnt,
                    db.dim,
                    eff_mb,
                    bool(pend.materialize_q),
                    bool(P_bf16_buf is not None),
                    bool(Q_bf16_buf is not None),
                    float(safe_eps),
                )
                with torch.cuda.stream(bg_s):
                    if self.use_cudagraph and not torch.cuda.is_current_stream_capturing():
                        if db.stag_bg_cg_graph is not None and db.stag_bg_cg_meta == cg_key:
                            db.stag_bg_cg_graph.replay()
                        elif cg_key in db.stag_bg_cg_warmed_keys:
                            g_bg = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_bg, stream=bg_s):
                                _run_bg_body()
                            db.stag_bg_cg_graph = g_bg
                            db.stag_bg_cg_meta = cg_key
                            db.stag_bg_cg_capture_count += 1
                            g_bg.replay()
                        else:
                            _run_bg_body()
                            db.stag_bg_cg_warmed_keys.add(cg_key)
                    else:
                        _run_bg_body()
                    db.stag_bg_done_ev.record(bg_s)
                pend.launched = True
                plan.bg_refresh_count += 1
                launched_cnt += 1
        return launched_cnt

    @torch.no_grad()
    def _decompose_dim_buckets(
        self,
        plan: _GroupPlan,
        eps: float,
    ) -> None:
        """Compute/refresh preconditioners P from current tracked covariances S."""
        safe_eps = eps if eps > 0.0 else 1e-12
        if self.decomp_mode == "it_cancels":
            self._refresh_it_cancels_buckets_(plan, plan.dim_buckets, eps, materialize_q=True)
            return
        plan.refresh_count += 1
        for db in plan.dim_buckets:
            if self.decomp_mode == "eigh":
                P_new = exact_eigh_power(db.S, -0.5, eps=safe_eps)
            elif self.decomp_mode == "cans":
                P_new = torch.empty_like(db.P)
                scaled_cans_coupled_ns(db.S, workspace=db.cans_ws, out=P_new)
            else:
                continue
            # Self-healing guard: keep the previous factor for any non-finite slice (zero host sync).
            M = int(P_new.shape[0])
            ok = torch.isfinite(P_new.reshape(M, -1)).all(dim=1)
            torch.where(ok.view((M,) + (1,) * (P_new.ndim - 1)), P_new.to(db.P.dtype), db.P, out=db.P)
            self._add_refresh_rejects_(db.device, (~ok).sum())

    def _run_steady_fast_stats(
        self,
        plan: _GroupPlan,
        beta2: float,
        eps: float,
        inv_sqrt_k: float,
        *,
        do_exact_syrk: bool = True,
        n_bf16_prepopulated: bool = False,
    ) -> None:
        assert plan.scalars_buf is not None and plan.rng_seed_buf is not None and plan.device is not None
        _, weights, c0 = self._get_poles(plan.device)
        eta_prev_dt_t = plan.scalars_buf[3]

        if self.exact_cov_every > 1:
            beta2_syrk = beta2 ** self.exact_cov_every
            alpha_syrk = 1.0 - beta2_syrk
            eps_syrk = eps * alpha_syrk / max(1.0 - beta2, 1e-12)
        else:
            beta2_syrk = beta2
            alpha_syrk = 1.0 - beta2
            eps_syrk = eps

        # When exact_cov_tracking + BF16 apply are active, we compute Y_a = G @ Q_b and
        # Y_b = Q_a @ G anyway for exact BF16 SYRK; reusing them for Z_a = (Y_a @ omega_b) * eta_b/sqrt(n)
        # and Z_b = (Y_b^T @ omega_a) * eta_a/sqrt(m) completely eliminates Q @ omega across all dim buckets!
        reuse_y_sketch = bool(
            self.exact_cov_tracking
            and plan.dim_buckets
            and all(db.Q_bf16 is not None and db.omega_bf16 is not None for db in plan.dim_buckets)
            and all(
                mb.N_bf16 is not None
                and (
                    (
                        mb.one_sided_mode == "none"
                        and mb.Y_bf16 is not None
                        and mb.exact_alpha_a_buf is not None
                        and mb.exact_alpha_b_buf is not None
                    )
                    or (
                        mb.one_sided_mode == "right"
                        and mb.exact_alpha_b_buf is not None
                        and mb.one_sided_omega_bf16 is not None
                    )
                    or (
                        mb.one_sided_mode == "left"
                        and mb.exact_alpha_a_buf is not None
                        and mb.one_sided_omega_bf16 is not None
                    )
                )
                for mb in plan.matrix_buckets
            )
        )

        # When exact_cov_every > 1 skips SYRK on odd steps and V_buf is ready, skip the two
        # full (K, R, R) Y_a/Y_b GEMMs and compute Z directly via lightweight Q @ omega -> V_buf.
        if (
            (not do_exact_syrk)
            and reuse_y_sketch
            and all(db.V_buf is not None for db in plan.dim_buckets)
            and all(mb.one_sided_mode == "none" for mb in plan.matrix_buckets)
        ):
            reuse_y_sketch = False

        prefer_tma_syrk = bool(self.use_tma_syrk and _supports_host_tma(plan.device))

        for db_idx, db in enumerate(plan.dim_buckets):
            assert db.omega_buf is not None and db.s0_rsqrt is not None and db.eta_prev_buf is not None
            if db.stag_scalars_buf is not None:
                torch.mul(db.s0_rsqrt, db.stag_scalars_buf[1], out=db.eta_prev_buf)
            else:
                torch.mul(db.s0_rsqrt, eta_prev_dt_t, out=db.eta_prev_buf)
            if self.sketch_mode == "ortho":
                fill_ortho_rademacher_philox_(
                    db.omega_buf,
                    plan.rng_seed_buf,
                    scale=math.sqrt(float(db.dim) / float(self.sketch_rank)),
                    seed_offset=db_idx,
                    out_bf16=db.omega_bf16,
                    gram_buf=db.gram_buf,
                    eye_k=db.eye_k,
                )
            else:
                fill_rademacher_philox_(
                    db.omega_buf, plan.rng_seed_buf, inv_sqrt_k, seed_offset=db_idx
                )
                if db.omega_bf16 is not None:
                    db.omega_bf16.copy_(db.omega_buf)

            if not reuse_y_sketch:
                if db.Q_bf16 is not None and db.omega_bf16 is not None and db.V_buf is not None:
                    torch.bmm(db.Q_bf16, db.omega_bf16, out_dtype=torch.float32, out=db.V_buf)
                    db.V_buf.mul_(db.eta_prev_buf[:, None, None])
                    db.V = db.V_buf
                else:
                    db.V = apply_poles_left(
                        db.P,
                        weights,
                        c0,
                        db.omega_buf,
                        scale=db.eta_prev_buf,
                        use_bf16_bmm=False,
                    )

        n_dbs = len(plan.dim_buckets)
        for mb_idx, mb in enumerate(plan.matrix_buckets):
            self._pack_blocked_grads_(mb)
            G = mb.G_buf
            need_n_bf16_copy = not (n_bf16_prepopulated and not mb.is_blocked)

            if mb.one_sided_mode == "right":
                assert mb.right_bucket is not None and mb.right_slice is not None
                assert mb.right_bucket.Z is not None and mb.one_sided_omega_buf is not None
                self._fill_one_sided_omega_(
                    plan, mb, seed_offset=n_dbs + mb_idx, inv_sqrt_k=inv_sqrt_k
                )
                z_b = mb.right_bucket.Z[mb.right_slice]
                if reuse_y_sketch:
                    assert (
                        mb.N_bf16 is not None
                        and mb.one_sided_omega_bf16 is not None
                        and mb.exact_alpha_b_buf is not None
                    )
                    if need_n_bf16_copy:
                        mb.N_bf16.copy_(G)
                    torch.bmm(
                        mb.N_bf16.mT, mb.one_sided_omega_bf16, out_dtype=torch.float32, out=z_b
                    )
                    z_b.mul_(1.0 / math.sqrt(float(mb.m)))
                    if do_exact_syrk:
                        S_b = mb.right_bucket.S[mb.right_slice]
                        mb.exact_alpha_b_buf.fill_(alpha_syrk / float(mb.m))
                        fused_bf16_syrk_ema_(
                            S_b,
                            mb.N_bf16,
                            beta=beta2_syrk,
                            alpha_vec=mb.exact_alpha_b_buf,
                            diag_add=eps_syrk,
                            transpose_a=True,
                            assume_symmetric_s=True,
                            use_tma=self.use_tma_syrk,
                        )
                else:
                    torch.bmm(G.mT, mb.one_sided_omega_buf, out=z_b)
                    z_b.mul_(1.0 / math.sqrt(float(mb.m)))
                    if self.exact_cov_tracking and do_exact_syrk:
                        S_b = mb.right_bucket.S[mb.right_slice]
                        S_b.baddbmm_(G.mT, G, beta=beta2_syrk, alpha=alpha_syrk / float(mb.m))
                        symmetrize_inplace_(S_b, diag_add=eps_syrk)
                continue

            if mb.one_sided_mode == "left":
                assert mb.left_bucket is not None and mb.left_slice is not None
                assert mb.left_bucket.Z is not None and mb.one_sided_omega_buf is not None
                self._fill_one_sided_omega_(
                    plan, mb, seed_offset=n_dbs + mb_idx, inv_sqrt_k=inv_sqrt_k
                )
                z_a = mb.left_bucket.Z[mb.left_slice]
                if reuse_y_sketch:
                    assert (
                        mb.N_bf16 is not None
                        and mb.one_sided_omega_bf16 is not None
                        and mb.exact_alpha_a_buf is not None
                    )
                    if need_n_bf16_copy:
                        mb.N_bf16.copy_(G)
                    torch.bmm(
                        mb.N_bf16, mb.one_sided_omega_bf16, out_dtype=torch.float32, out=z_a
                    )
                    z_a.mul_(1.0 / math.sqrt(float(mb.n)))
                    if do_exact_syrk:
                        S_a = mb.left_bucket.S[mb.left_slice]
                        mb.exact_alpha_a_buf.fill_(alpha_syrk / float(mb.n))
                        fused_bf16_syrk_ema_(
                            S_a,
                            mb.N_bf16,
                            beta=beta2_syrk,
                            alpha_vec=mb.exact_alpha_a_buf,
                            diag_add=eps_syrk,
                            transpose_a=False,
                            assume_symmetric_s=True,
                            use_tma=self.use_tma_syrk,
                        )
                else:
                    torch.bmm(G, mb.one_sided_omega_buf, out=z_a)
                    z_a.mul_(1.0 / math.sqrt(float(mb.n)))
                    if self.exact_cov_tracking and do_exact_syrk:
                        S_a = mb.left_bucket.S[mb.left_slice]
                        S_a.baddbmm_(G, G.mT, beta=beta2_syrk, alpha=alpha_syrk / float(mb.n))
                        symmetrize_inplace_(S_a, diag_add=eps_syrk)
                continue

            assert (
                mb.left_bucket is not None
                and mb.left_slice is not None
                and mb.right_bucket is not None
                and mb.right_slice is not None
                and mb.left_bucket.Z is not None
                and mb.right_bucket.Z is not None
            )
            z_a = mb.left_bucket.Z[mb.left_slice]
            z_b = mb.right_bucket.Z[mb.right_slice]

            if reuse_y_sketch:
                assert (
                    mb.N_bf16 is not None
                    and mb.Y_bf16 is not None
                    and mb.exact_alpha_a_buf is not None
                    and mb.exact_alpha_b_buf is not None
                    and mb.left_bucket.Q_bf16 is not None
                    and mb.right_bucket.Q_bf16 is not None
                    and mb.left_bucket.omega_bf16 is not None
                    and mb.right_bucket.omega_bf16 is not None
                    and mb.left_bucket.eta_prev_buf is not None
                    and mb.right_bucket.eta_prev_buf is not None
                )
                eta_a = mb.left_bucket.eta_prev_buf[mb.left_slice]
                eta_b = mb.right_bucket.eta_prev_buf[mb.right_slice]
                S_a = mb.left_bucket.S[mb.left_slice]
                S_b = mb.right_bucket.S[mb.right_slice]
                q_a = mb.left_bucket.Q_bf16[mb.left_slice]
                q_b = mb.right_bucket.Q_bf16[mb.right_slice]
                om_a = mb.left_bucket.omega_bf16[mb.left_slice]
                om_b = mb.right_bucket.omega_bf16[mb.right_slice]

                if need_n_bf16_copy:
                    mb.N_bf16.copy_(G)
                # On Blackwell/Hopper (sm >= 90) with use_tma_syrk=True, bypass cuBLAS+U_buf
                # directly to the 1-launch 2D-TMA upper-tri SYRK+EMA (deletes U_buf HBM traffic!).
                can_ubuf_syrk = (
                    do_exact_syrk
                    and (not prefer_tma_syrk)
                    and self.fast_syrk_cublas
                    and _HAS_TRITON
                    and mb.m == mb.n
                    and mb.U_buf is not None
                    and tuple(mb.U_buf.shape) == tuple(S_a.shape)
                    and tuple(mb.U_buf.shape) == tuple(S_b.shape)
                    and mb.U_buf.dtype == torch.float32
                    and S_a.is_contiguous()
                    and S_b.is_contiguous()
                )
                K_mb = int(S_a.shape[0])
                R_mb = int(S_a.shape[1])

                # Left side: Y_a = G @ Q_b -> Z_a = (Y_a @ omega_b) * (eta_b / sqrt(n)) & optional exact SYRK S_a
                torch.bmm(mb.N_bf16, q_b, out=mb.Y_bf16)
                torch.bmm(mb.Y_bf16, om_b, out_dtype=torch.float32, out=z_a)
                torch.mul(eta_b, 1.0 / math.sqrt(float(mb.n)), out=mb.exact_alpha_a_buf)
                z_a.mul_(mb.exact_alpha_a_buf[:, None, None])
                if do_exact_syrk:
                    mb.exact_alpha_a_buf.square_().mul_(alpha_syrk)
                    if can_ubuf_syrk:
                        assert mb.U_buf is not None
                        torch.bmm(mb.Y_bf16, mb.Y_bf16.mT, out_dtype=torch.float32, out=mb.U_buf)
                        _okls_syrk_ema_epilogue_kernel[(triton.cdiv(R_mb * R_mb, 1024), K_mb)](
                            S_a,
                            mb.U_buf,
                            mb.exact_alpha_a_buf,
                            beta2_syrk,
                            eps_syrk,
                            R_mb,
                            BLOCK=1024,
                            num_warps=8,
                        )
                    else:
                        fused_bf16_syrk_ema_(
                            S_a,
                            mb.Y_bf16,
                            beta=beta2_syrk,
                            alpha_vec=mb.exact_alpha_a_buf,
                            diag_add=eps_syrk,
                            transpose_a=False,
                            assume_symmetric_s=True,
                            use_tma=self.use_tma_syrk,
                        )

                # Right side: Y_b = Q_a @ G -> Z_b = (Y_b^T @ omega_a) * (eta_a / sqrt(m)) & optional exact SYRK S_b
                torch.bmm(q_a, mb.N_bf16, out=mb.Y_bf16)
                torch.bmm(mb.Y_bf16.mT, om_a, out_dtype=torch.float32, out=z_b)
                torch.mul(eta_a, 1.0 / math.sqrt(float(mb.m)), out=mb.exact_alpha_b_buf)
                z_b.mul_(mb.exact_alpha_b_buf[:, None, None])
                if do_exact_syrk:
                    mb.exact_alpha_b_buf.square_().mul_(alpha_syrk)
                    if can_ubuf_syrk:
                        assert mb.U_buf is not None
                        torch.bmm(mb.Y_bf16.mT, mb.Y_bf16, out_dtype=torch.float32, out=mb.U_buf)
                        _okls_syrk_ema_epilogue_kernel[(triton.cdiv(R_mb * R_mb, 1024), K_mb)](
                            S_b,
                            mb.U_buf,
                            mb.exact_alpha_b_buf,
                            beta2_syrk,
                            eps_syrk,
                            R_mb,
                            BLOCK=1024,
                            num_warps=8,
                        )
                    else:
                        fused_bf16_syrk_ema_(
                            S_b,
                            mb.Y_bf16,
                            beta=beta2_syrk,
                            alpha_vec=mb.exact_alpha_b_buf,
                            diag_add=eps_syrk,
                            transpose_a=True,
                            assume_symmetric_s=True,
                            use_tma=self.use_tma_syrk,
                        )
                continue

            assert mb.left_bucket.V is not None and mb.right_bucket.V is not None
            V_b = mb.right_bucket.V[mb.right_slice]
            V_a = mb.left_bucket.V[mb.left_slice]
            torch.bmm(G, V_b, out=z_a)
            z_a.mul_(1.0 / math.sqrt(float(mb.n)))
            torch.bmm(G.mT, V_a, out=z_b)
            z_b.mul_(1.0 / math.sqrt(float(mb.m)))

            if self.exact_cov_tracking and do_exact_syrk:
                assert (
                    mb.left_bucket.eta_prev_buf is not None
                    and mb.right_bucket.eta_prev_buf is not None
                )
                eta_a = mb.left_bucket.eta_prev_buf[mb.left_slice]
                eta_b = mb.right_bucket.eta_prev_buf[mb.right_slice]
                S_a = mb.left_bucket.S[mb.left_slice]
                S_b = mb.right_bucket.S[mb.right_slice]
                P_a = mb.left_bucket.P[mb.left_slice]
                P_b = mb.right_bucket.P[mb.right_slice]
                GPb = apply_poles_right(P_b, weights, c0, G, scale=eta_b, use_bf16_bmm=False)
                PaG = apply_poles_left(P_a, weights, c0, G, scale=eta_a, use_bf16_bmm=False)
                S_a.baddbmm_(GPb, GPb.mT, beta=beta2_syrk, alpha=alpha_syrk / float(mb.n))
                S_b.baddbmm_(PaG.mT, PaG, beta=beta2_syrk, alpha=alpha_syrk / float(mb.m))
                symmetrize_inplace_(S_a, diag_add=eps_syrk)
                symmetrize_inplace_(S_b, diag_add=eps_syrk)

        for db in plan.dim_buckets:
            assert db.Z is not None
            db.V = None
            if not self.exact_cov_tracking:
                fused_sym_rankk_ema_(db.S, db.Z, beta=beta2, alpha=1.0 - beta2, diag_add=eps)

    def _run_steady_fast_decomp(self, plan: _GroupPlan) -> None:
        assert plan.scalars_buf is not None
        gamma_dt_scalar = plan.scalars_buf[2:3]
        for db in plan.dim_buckets:
            assert db.s0 is not None and db.Z is not None
            gamma_arg = db.stag_scalars_buf[0] if db.stag_scalars_buf is not None else gamma_dt_scalar
            batched_cholesky_inv_rankk_update_(
                db.P,
                db.Z,
                out_bf16=db.P_bf16,
                use_tf32_wy=(self.fast_wy_tf32 and self.use_bf16_apply),
                gamma_dt=gamma_arg,
                s0=db.s0,
            )

    def _run_steady_fast_apply(self, plan: _GroupPlan, beta1: float) -> None:
        assert plan.scalars_buf is not None and plan.device is not None
        plan.steady_packed_sendbuf = bool(
            self._sendbuf_sharding is not None and plan.matrix_buckets
        )
        _, weights, c0 = self._get_poles(plan.device)
        eta_cur_dt_t = plan.scalars_buf[4]
        for db in plan.dim_buckets:
            assert db.s0_rsqrt is not None and db.eta_cur_buf is not None
            if db.stag_scalars_buf is not None:
                torch.mul(db.s0_rsqrt, db.stag_scalars_buf[2], out=db.eta_cur_buf)
            else:
                torch.mul(db.s0_rsqrt, eta_cur_dt_t, out=db.eta_cur_buf)
            if db.Q_bf16 is not None:
                # Materialize Q_t ONCE per dim bucket for both apply AND next step's KL sketch!
                self._materialize_db_q_bf16_(db)

        for mb in plan.matrix_buckets:
            if mb.one_sided_mode == "right":
                assert (
                    mb.right_bucket is not None
                    and mb.right_slice is not None
                    and mb.right_bucket.eta_cur_buf is not None
                )
                eta_b = mb.right_bucket.eta_cur_buf[mb.right_slice]
                if (
                    mb.N_bf16 is not None
                    and mb.U_buf is not None
                    and mb.right_bucket.Q_bf16 is not None
                ):
                    fused_okls_nesterov_(
                        mb.G_buf,
                        mb.M,
                        mb.N_buf,
                        beta1,
                        self.nesterov_alpha,
                        N_bf16_out=mb.N_bf16,
                        write_fp32_n=False,
                    )
                    q_b = mb.right_bucket.Q_bf16[mb.right_slice]
                    torch.bmm(mb.N_bf16, q_b, out_dtype=torch.float32, out=mb.U_buf)
                    mb.U_buf.mul_(eta_b[:, None, None])
                    U = mb.U_buf
                else:
                    fused_okls_nesterov_(mb.G_buf, mb.M, mb.N_buf, beta1, self.nesterov_alpha)
                    P_b = mb.right_bucket.P[mb.right_slice]
                    U = apply_poles_right(
                        P_b, weights, c0, mb.N_buf, scale=eta_b, use_bf16_bmm=False
                    )
            elif mb.one_sided_mode == "left":
                assert (
                    mb.left_bucket is not None
                    and mb.left_slice is not None
                    and mb.left_bucket.eta_cur_buf is not None
                )
                eta_a = mb.left_bucket.eta_cur_buf[mb.left_slice]
                if (
                    mb.N_bf16 is not None
                    and mb.U_buf is not None
                    and mb.left_bucket.Q_bf16 is not None
                ):
                    fused_okls_nesterov_(
                        mb.G_buf,
                        mb.M,
                        mb.N_buf,
                        beta1,
                        self.nesterov_alpha,
                        N_bf16_out=mb.N_bf16,
                        write_fp32_n=False,
                    )
                    q_a = mb.left_bucket.Q_bf16[mb.left_slice]
                    torch.bmm(q_a, mb.N_bf16, out_dtype=torch.float32, out=mb.U_buf)
                    mb.U_buf.mul_(eta_a[:, None, None])
                    U = mb.U_buf
                else:
                    fused_okls_nesterov_(mb.G_buf, mb.M, mb.N_buf, beta1, self.nesterov_alpha)
                    P_a = mb.left_bucket.P[mb.left_slice]
                    U = apply_poles_left(
                        P_a, weights, c0, mb.N_buf, scale=eta_a, use_bf16_bmm=False
                    )
            else:
                assert (
                    mb.left_bucket is not None
                    and mb.left_slice is not None
                    and mb.right_bucket is not None
                    and mb.right_slice is not None
                    and mb.left_bucket.eta_cur_buf is not None
                    and mb.right_bucket.eta_cur_buf is not None
                )
                eta_a = mb.left_bucket.eta_cur_buf[mb.left_slice]
                eta_b = mb.right_bucket.eta_cur_buf[mb.right_slice]
                if (
                    mb.N_bf16 is not None
                    and mb.Y_bf16 is not None
                    and mb.U_buf is not None
                    and mb.eta_ab_buf is not None
                    and mb.left_bucket.Q_bf16 is not None
                    and mb.right_bucket.Q_bf16 is not None
                ):
                    fused_okls_nesterov_(
                        mb.G_buf,
                        mb.M,
                        mb.N_buf,
                        beta1,
                        self.nesterov_alpha,
                        N_bf16_out=mb.N_bf16,
                        write_fp32_n=False,
                    )
                    q_a = mb.left_bucket.Q_bf16[mb.left_slice]
                    q_b = mb.right_bucket.Q_bf16[mb.right_slice]
                    torch.bmm(q_a, mb.N_bf16, out=mb.Y_bf16)
                    torch.bmm(mb.Y_bf16, q_b, out_dtype=torch.float32, out=mb.U_buf)
                    torch.mul(eta_a, eta_b, out=mb.eta_ab_buf.view(-1))
                    mb.U_buf.mul_(mb.eta_ab_buf)
                    U = mb.U_buf
                else:
                    fused_okls_nesterov_(mb.G_buf, mb.M, mb.N_buf, beta1, self.nesterov_alpha)
                    P_a = mb.left_bucket.P[mb.left_slice]
                    P_b = mb.right_bucket.P[mb.right_slice]
                    Y = apply_poles_left(
                        P_a, weights, c0, mb.N_buf, scale=eta_a, use_bf16_bmm=False
                    )
                    U = apply_poles_right(
                        P_b, weights, c0, Y, scale=eta_b, use_bf16_bmm=False
                    )
            U_full = self._unpack_blocked_updates_(mb, U)
            G_full = mb.G_raw_buf if (mb.is_blocked and mb.G_raw_buf is not None) else mb.G_buf
            if self.normuon_norm:
                assert mb.nor_v is not None and mb.nor_v_cur is not None and mb.nor_scale is not None
                _apply_normuon_rms_inplace_(
                    U_full,
                    mb.nor_v,
                    mb.nor_v_cur,
                    mb.nor_scale,
                    plan.scalars_buf[5],
                    beta2=self.normuon_beta2,
                    eps=self.normuon_eps,
                    row_wise=mb.norm_row_wise,
                )
            if self.cautious:
                assert mb.cautious_partial_buf is not None and mb.cautious_scales is not None
                fused_cautious_mask_scale_(
                    U_full, G_full, mb.cautious_partial_buf, mb.cautious_scales
                )
            sb_entry = self._resolve_sendbuf_entry(mb)
            sb_buf = sb_entry[0] if (sb_entry is not None and sb_entry[2]) else None
            sb_offs = sb_entry[1] if (sb_entry is not None and sb_entry[2]) else None
            mb_sent = fused_okls_param_update_(
                mb.params,
                mb.param_ptrs,
                U_full,
                plan.group_scalars_views[mb.local_group_idx],
                mb.s_shape,
                all_fp32=mb.all_fp32_params,
                all_bf16=mb.all_bf16_params,
                G=G_full,
                cautious_scales=mb.cautious_scales,
                cautious=self.cautious,
                cautious_wd=self.cautious_wd,
                send_buf=sb_buf,
                send_offsets=sb_offs,
            )
            if not mb_sent:
                plan.steady_packed_sendbuf = False

    def _run_steady_cans_stats(self, plan: _GroupPlan, beta2: float, eps: float) -> None:
        for mb in plan.matrix_buckets:
            self._pack_blocked_grads_(mb)
            G = mb.G_buf
            if mb.one_sided_mode == "right":
                assert mb.right_bucket is not None and mb.right_slice is not None
                S_b = mb.right_bucket.S[mb.right_slice]
                S_b.baddbmm_(G.mT, G, beta=beta2, alpha=(1.0 - beta2) / float(mb.m))
            elif mb.one_sided_mode == "left":
                assert mb.left_bucket is not None and mb.left_slice is not None
                S_a = mb.left_bucket.S[mb.left_slice]
                S_a.baddbmm_(G, G.mT, beta=beta2, alpha=(1.0 - beta2) / float(mb.n))
            else:
                assert (
                    mb.GPb_buf is not None
                    and mb.PaG_buf is not None
                    and mb.left_bucket is not None
                    and mb.left_slice is not None
                    and mb.right_bucket is not None
                    and mb.right_slice is not None
                )
                P_a = mb.left_bucket.P[mb.left_slice]
                P_b = mb.right_bucket.P[mb.right_slice]
                S_a = mb.left_bucket.S[mb.left_slice]
                S_b = mb.right_bucket.S[mb.right_slice]
                torch.bmm(G, P_b, out=mb.GPb_buf)
                torch.bmm(P_a, G, out=mb.PaG_buf)
                S_a.baddbmm_(
                    mb.GPb_buf, mb.GPb_buf.mT, beta=beta2, alpha=(1.0 - beta2) / float(mb.n)
                )
                S_b.baddbmm_(
                    mb.PaG_buf.mT, mb.PaG_buf, beta=beta2, alpha=(1.0 - beta2) / float(mb.m)
                )
        for db in plan.dim_buckets:
            symmetrize_inplace_(db.S, diag_add=eps)

    def _run_steady_cans_decomp(self, plan: _GroupPlan) -> None:
        for db in plan.dim_buckets:
            # Self-healing guard (CUDA-graph safe): keep the previous factor for non-finite slices.
            P_new = torch.empty_like(db.P)
            scaled_cans_coupled_ns(db.S, workspace=db.cans_ws, out=P_new)
            M = int(P_new.shape[0])
            ok = torch.isfinite(P_new.reshape(M, -1)).all(dim=1)
            torch.where(ok.view((M,) + (1,) * (P_new.ndim - 1)), P_new, db.P, out=db.P)

    def _run_steady_dense_apply(self, plan: _GroupPlan, beta1: float) -> None:
        assert plan.scalars_buf is not None
        plan.steady_packed_sendbuf = bool(
            self._sendbuf_sharding is not None and plan.matrix_buckets
        )
        for mb in plan.matrix_buckets:
            assert mb.U_buf is not None
            fused_okls_nesterov_(mb.G_buf, mb.M, mb.N_buf, beta1, self.nesterov_alpha)
            if mb.one_sided_mode == "right":
                assert mb.right_bucket is not None and mb.right_slice is not None
                P_b = mb.right_bucket.P[mb.right_slice]
                torch.bmm(mb.N_buf, P_b, out=mb.U_buf)
            elif mb.one_sided_mode == "left":
                assert mb.left_bucket is not None and mb.left_slice is not None
                P_a = mb.left_bucket.P[mb.left_slice]
                torch.bmm(P_a, mb.N_buf, out=mb.U_buf)
            else:
                assert (
                    mb.Y_buf is not None
                    and mb.left_bucket is not None
                    and mb.left_slice is not None
                    and mb.right_bucket is not None
                    and mb.right_slice is not None
                )
                P_a = mb.left_bucket.P[mb.left_slice]
                P_b = mb.right_bucket.P[mb.right_slice]
                torch.bmm(P_a, mb.N_buf, out=mb.Y_buf)
                torch.bmm(mb.Y_buf, P_b, out=mb.U_buf)
            U_full = self._unpack_blocked_updates_(mb, mb.U_buf)
            G_full = mb.G_raw_buf if (mb.is_blocked and mb.G_raw_buf is not None) else mb.G_buf
            if self.normuon_norm:
                assert mb.nor_v is not None and mb.nor_v_cur is not None and mb.nor_scale is not None
                _apply_normuon_rms_inplace_(
                    U_full,
                    mb.nor_v,
                    mb.nor_v_cur,
                    mb.nor_scale,
                    plan.scalars_buf[5],
                    beta2=self.normuon_beta2,
                    eps=self.normuon_eps,
                    row_wise=mb.norm_row_wise,
                )
            if self.cautious:
                assert mb.cautious_partial_buf is not None and mb.cautious_scales is not None
                fused_cautious_mask_scale_(
                    U_full, G_full, mb.cautious_partial_buf, mb.cautious_scales
                )
            sb_entry = self._resolve_sendbuf_entry(mb)
            sb_buf = sb_entry[0] if (sb_entry is not None and sb_entry[2]) else None
            sb_offs = sb_entry[1] if (sb_entry is not None and sb_entry[2]) else None
            mb_sent = fused_okls_param_update_(
                mb.params,
                mb.param_ptrs,
                U_full,
                plan.group_scalars_views[mb.local_group_idx],
                mb.s_shape,
                all_fp32=mb.all_fp32_params,
                all_bf16=mb.all_bf16_params,
                G=G_full,
                cautious_scales=mb.cautious_scales,
                cautious=self.cautious,
                cautious_wd=self.cautious_wd,
                send_buf=sb_buf,
                send_offsets=sb_offs,
            )
            if not mb_sent:
                plan.steady_packed_sendbuf = False

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> dict[str, float]:
        """Perform one OKLS optimization step and return granular phase timings."""
        if closure is not None:
            with torch.enable_grad():
                closure()

        self._sendbuf_packed_this_step = False
        has_any_grad = any(
            p.grad is not None for group in self.param_groups for p in group["params"]
        )
        if not has_any_grad:
            self.last_step_timings = {k: 0.0 for k in _MATRIX_TIMING_KEYS}
            return dict(self.last_step_timings)

        has_cuda = any(
            p.is_cuda for group in self.param_groups for p in group["params"] if p.grad is not None
        )
        recorder = self._recorder
        recorder.configure(use_cuda=has_cuda, enabled=self.profile_timings)
        recorder.reset()

        can_unify, non_empty_groups = self._can_use_unified_plan()
        plan_specs: list[tuple[int, list[int]]] = (
            [(0, non_empty_groups)] if can_unify else [(g_idx, [g_idx]) for g_idx in non_empty_groups]
        )

        all_plans_packed = self._sendbuf_sharding is not None
        any_plan_ran = False
        step_base_rf = self.refresh_freq
        step_next_rf = self._pending_refresh_freq
        for plan_key, grp_indices in plan_specs:
            any_plan_ran = True
            plan = self._get_or_build_plan(plan_key, grp_indices)
            g0 = self.param_groups[grp_indices[0]]
            beta1 = float(g0["beta1"])
            beta2 = float(g0["beta2"])
            eps = float(g0["eps"])
            c_mom = compute_nesterov_variance_correction(beta1, self.nesterov_alpha)

            group_lr_decay: list[tuple[float, float]] = []
            group_fallback_meta: list[tuple[float, float, float]] = []
            for g_idx in grp_indices:
                grp = self.param_groups[g_idx]
                lr_g = float(grp["lr"])
                peak_lr_g = float(grp.get("base_lr", lr_g))
                wd_g = float(grp["weight_decay"])
                wd_eff_g = (wd_g * lr_g * (lr_g / peak_lr_g)) if peak_lr_g > 0.0 else 0.0
                dec_g = 1.0 - wd_eff_g
                group_lr_decay.append((lr_g * c_mom, dec_g))
                group_fallback_meta.append((lr_g, wd_eff_g, dec_g))

            cur_step = plan.step
            force_refresh = bool(plan.force_refresh)

            all_grads = [p.grad for p in plan.all_params]
            all_group_grads_present = all(g is not None for g in all_grads)
            if not any(g is not None for g in all_grads):
                continue

            # -----------------------------------------------------------------
            # Fast steady-state path for CUDA `okls_fast` & `okls_cans` (with CUDA Graphs)
            # -----------------------------------------------------------------
            if self.staggered_refresh:
                is_fast_steady = (
                    self.decomp_mode == "it_cancels"
                    and cur_step > 0
                    and not force_refresh
                    and not any(db.has_degenerate_anchor for db in plan.dim_buckets)
                    and bool(plan.dim_buckets)
                )
            else:
                is_fast_steady = (
                    self.decomp_mode == "it_cancels"
                    and cur_step > 0
                    and not force_refresh
                    and (cur_step % self.refresh_freq != 0)
                    and not any(db.dt >= self.refresh_freq for db in plan.dim_buckets)
                    and not any(db.has_degenerate_anchor for db in plan.dim_buckets)
                    and bool(plan.dim_buckets)
                    and all(db.dt == plan.dim_buckets[0].dt for db in plan.dim_buckets)
                )
            is_cans_steady = (
                self.decomp_mode == "cans"
                and cur_step > 0
                and not force_refresh
                and self.update_freq == 1
            )
            uniform_nor_steps = (not self.normuon_norm) or all(
                all(s == cur_step for s in mb.nor_steps) for mb in plan.matrix_buckets
            )
            can_steady_fast = (
                (is_fast_steady or is_cans_steady)
                and uniform_nor_steps
                and plan.is_single_cuda_device
                and all_group_grads_present
                and all(
                    (mb.all_fp32_params or mb.all_bf16_params)
                    and all(p.is_contiguous() for p in mb.params)
                    for mb in plan.matrix_buckets
                )
            )
            inv_bc2_nor = (
                1.0 / (1.0 - (self.normuon_beta2 ** (cur_step + 1)))
                if self.normuon_norm
                else 1.0
            )
            do_exact_syrk = (
                (not self.exact_cov_tracking)
                or (self.exact_cov_every <= 1)
                or (cur_step % self.exact_cov_every == 0)
            )

            if can_steady_fast:
                dt_prev = plan.dim_buckets[0].dt if (is_fast_steady and not self.staggered_refresh) else 0
                dt_cur = dt_prev + 1 if (is_fast_steady and not self.staggered_refresh) else 0
                if is_fast_steady:
                    if self.staggered_refresh:
                        for db in plan.dim_buckets:
                            assert db.stag_scalars_buf is not None and db.stag_ring is not None
                            n_chunks = max(1, len(db.stag_slices))
                            do_stag = self._should_stagger_refresh(cur_step, n_chunks)
                            pend = db.stag_bg_pending
                            committed_bg = False
                            if pend is not None:
                                db.stag_bg_pending = None
                                if pend.launched:
                                    assert db.stag_bg_done_ev is not None
                                    cur_s_bg = torch.cuda.current_stream(device=plan.device)
                                    cur_s_bg.wait_event(db.stag_bg_done_ev)
                                    if not pend.discard:
                                        with recorder.record("decomp_ms"):
                                            self._commit_stag_bg_slice_(
                                                plan, db, pend.sl, materialize_q=pend.materialize_q
                                            )
                                        db.stag_cursor = (db.stag_cursor + 1) % n_chunks
                                        db.last_stag_step = cur_step
                                        committed_bg = True
                            if (
                                (not committed_bg)
                                and do_stag
                                and db.stag_slices
                                and db.last_stag_step != cur_step
                            ):
                                sl = db.stag_slices[db.stag_cursor % n_chunks]
                                db.stag_cursor = (db.stag_cursor + 1) % n_chunks
                                db.last_stag_step = cur_step
                                with recorder.record("decomp_ms"):
                                    self._refresh_it_cancels_slice_(
                                        plan, db, sl, eps, materialize_q=True
                                    )
                            dt_prev_vec = list(db.dt_vec) if len(db.dt_vec) == db.count else [db.dt] * db.count
                            dt_cur_vec = [d + 1 for d in dt_prev_vec]
                            db.dt_vec = dt_cur_vec
                            db.dt = max(dt_cur_vec) if dt_cur_vec else 0
                            gamma_vec = [(1.0 - beta2) * (beta2 ** (-d)) for d in dt_cur_vec]
                            eta_prev_vec = [beta2 ** (-0.5 * d) for d in dt_prev_vec]
                            eta_cur_vec = [beta2 ** (-0.5 * d) for d in dt_cur_vec]
                            db.stag_ring.copy_to_device(
                                gamma_vec + eta_prev_vec + eta_cur_vec,
                                db.stag_scalars_buf.view(-1),
                            )
                    else:
                        for db in plan.dim_buckets:
                            db.dt = dt_cur
                            db.dt_vec = [dt_cur] * db.count
                    plan.rng_counter += 1
                    assert plan.rng_seed_buf is not None and plan.rng_seed_cpu is not None
                    step_seed = (
                        self._base_philox_seed + plan_key * 1_000_003 + plan.rng_counter * 1009
                    ) & 0x7FFF_FFFF
                    r_slot = plan.rng_seed_cpu[plan.rng_slot & 63]
                    plan.rng_slot += 1
                    r_slot[0] = step_seed
                    plan.rng_seed_buf.copy_(r_slot, non_blocking=True)

                self._populate_step_scalars(
                    plan,
                    group_lr_decay=group_lr_decay,
                    beta2=beta2,
                    dt_prev=dt_prev,
                    dt_cur=dt_cur,
                    inv_bc2_nor=inv_bc2_nor,
                )

                cur_ptrs = tuple(p.data_ptr() for p in plan.all_params)
                if cur_ptrs != plan.all_param_ptrs_tuple:
                    plan.all_param_ptrs_tuple = cur_ptrs
                    for mb in plan.matrix_buckets:
                        self._refresh_param_ptrs_if_needed(mb)
                    plan.steady_mono_graph = None
                    plan.steady_mono_meta = None
                    plan.steady_mono_graphs.clear()
                    plan.steady_graphs = None
                    plan.steady_graph_meta = None
                    plan.steady_phase_graphs.clear()

                cs = self._fused_clip_scale
                cs_ptr = int(cs.data_ptr()) if cs is not None else 0
                sb_id = id(self._sendbuf_sharding) if self._sendbuf_sharding is not None else 0
                sb_phase = self._sendbuf_phase if self._sendbuf_sharding is not None else ""
                cur_stream = torch.cuda.current_stream(device=plan.device)
                cur_stream_id = int(cur_stream.cuda_stream)
                cap_stream = (
                    None if cur_stream == torch.cuda.default_stream(device=plan.device) else cur_stream
                )
                inv_sqrt_k = 1.0 / math.sqrt(float(self.sketch_rank))
                g_detached = [
                    param_as_2d(g.detach(), allow_conv2d=True) for g in all_grads if g is not None
                ]

                scaler = self._grad_scalers.get(plan_key)
                if scaler is None or scaler.device != plan.device:
                    scaler = _CachedOKLSGradStackScaler(plan.device)
                    self._grad_scalers[plan_key] = scaler
                bf16_gather_dst = (
                    plan.all_G_bf16_views
                    if (is_fast_steady and self.exact_cov_tracking and plan.all_G_bf16_views is not None)
                    else None
                )
                can_in_graph_gather = scaler.prepare_ptrs(
                    plan.all_G_views, g_detached, cs, dst_bf16_list=bf16_gather_dst
                )
                n_bf16_prepop = bool(can_in_graph_gather and scaler._write_bf16)
                scaler_gen = int(scaler._alloc_gen) if can_in_graph_gather else 0
                syrk_key = bool(do_exact_syrk) if is_fast_steady else True

                graph_meta = (
                    self.decomp_mode,
                    beta1,
                    beta2,
                    self.nesterov_alpha,
                    eps,
                    self.use_bf16_apply,
                    self.cautious,
                    self.cautious_wd,
                    self.max_precond_dim,
                    self.one_sided_dim_threshold,
                    self.mup_gamma,
                    self.normuon_norm,
                    self.normuon_beta2,
                    self.normuon_eps,
                    self.normuon_axis,
                    self.fast_wy_tf32,
                    self.fast_syrk_cublas,
                    self.use_tma_syrk,
                    self.exact_cov_every,
                    self.staggered_refresh,
                    syrk_key,
                    n_bf16_prepop,
                    bool(torch.backends.cuda.matmul.allow_tf32),
                    cur_ptrs,
                    cs_ptr,
                    sb_id,
                    sb_phase,
                    cur_stream_id,
                    can_in_graph_gather,
                    scaler_gen,
                )

                if (
                    self.use_cudagraph
                    and plan.steady_warmup_done
                    and cur_stream_id in plan.steady_warmed_streams
                ):
                    if not self.profile_timings:
                        mono_entry = plan.steady_mono_graphs.get(syrk_key)
                        if mono_entry is None or mono_entry[1] != graph_meta:
                            g_all = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_all, stream=cap_stream):
                                if can_in_graph_gather:
                                    scaler.launch(cs)
                                if is_fast_steady:
                                    self._run_steady_fast_stats(
                                        plan,
                                        beta2,
                                        eps,
                                        inv_sqrt_k,
                                        do_exact_syrk=do_exact_syrk,
                                        n_bf16_prepopulated=n_bf16_prepop,
                                    )
                                    self._run_steady_fast_decomp(plan)
                                    self._run_steady_fast_apply(plan, beta1)
                                else:
                                    self._run_steady_cans_stats(plan, beta2, eps)
                                    self._run_steady_cans_decomp(plan)
                                    self._run_steady_dense_apply(plan, beta1)
                            mono_entry = (g_all, graph_meta, bool(plan.steady_packed_sendbuf))
                            plan.steady_mono_graphs[syrk_key] = mono_entry
                            plan.steady_mono_graph = g_all
                            plan.steady_mono_meta = graph_meta
                            plan.steady_mono_packed_sendbuf = mono_entry[2]
                            plan.steady_mono_capture_count += 1
                        if not can_in_graph_gather:
                            self._stack_plan_grads_(plan_key, plan, g_detached)
                        mono_entry[0].replay()
                        plan.steady_packed_sendbuf = bool(mono_entry[2])
                    else:
                        phase_entry = plan.steady_phase_graphs.get(syrk_key)
                        if phase_entry is None or phase_entry[1] != graph_meta:
                            g_stats = torch.cuda.CUDAGraph()
                            g_decomp = torch.cuda.CUDAGraph()
                            g_apply = torch.cuda.CUDAGraph()
                            if is_fast_steady:
                                with torch.cuda.graph(g_stats, stream=cap_stream):
                                    if can_in_graph_gather:
                                        scaler.launch(cs)
                                    self._run_steady_fast_stats(
                                        plan,
                                        beta2,
                                        eps,
                                        inv_sqrt_k,
                                        do_exact_syrk=do_exact_syrk,
                                        n_bf16_prepopulated=n_bf16_prepop,
                                    )
                                with torch.cuda.graph(g_decomp, stream=cap_stream):
                                    self._run_steady_fast_decomp(plan)
                                with torch.cuda.graph(g_apply, stream=cap_stream):
                                    self._run_steady_fast_apply(plan, beta1)
                            else:
                                with torch.cuda.graph(g_stats, stream=cap_stream):
                                    if can_in_graph_gather:
                                        scaler.launch(cs)
                                    self._run_steady_cans_stats(plan, beta2, eps)
                                with torch.cuda.graph(g_decomp, stream=cap_stream):
                                    self._run_steady_cans_decomp(plan)
                                with torch.cuda.graph(g_apply, stream=cap_stream):
                                    self._run_steady_dense_apply(plan, beta1)
                            phase_entry = (
                                (g_stats, g_decomp, g_apply),
                                graph_meta,
                                bool(plan.steady_packed_sendbuf),
                            )
                            plan.steady_phase_graphs[syrk_key] = phase_entry
                            plan.steady_graphs = phase_entry[0]
                            plan.steady_graph_meta = graph_meta
                            plan.steady_phase_packed_sendbuf = phase_entry[2]
                            plan.steady_phase_capture_count += 1

                        g_stats, g_decomp, g_apply = phase_entry[0]
                        with recorder.record("stats_ms"):
                            if not can_in_graph_gather:
                                self._stack_plan_grads_(plan_key, plan, g_detached)
                            g_stats.replay()
                        with recorder.record("decomp_ms"):
                            g_decomp.replay()
                        with recorder.record("apply_ms"):
                            g_apply.replay()
                        plan.steady_packed_sendbuf = bool(phase_entry[2])
                else:
                    if is_fast_steady:
                        with recorder.record("stats_ms"):
                            if can_in_graph_gather:
                                scaler.launch(cs)
                            else:
                                self._stack_plan_grads_(plan_key, plan, g_detached)
                            self._run_steady_fast_stats(
                                plan,
                                beta2,
                                eps,
                                inv_sqrt_k,
                                do_exact_syrk=do_exact_syrk,
                                n_bf16_prepopulated=n_bf16_prepop,
                            )
                        with recorder.record("decomp_ms"):
                            self._run_steady_fast_decomp(plan)
                        with recorder.record("apply_ms"):
                            self._run_steady_fast_apply(plan, beta1)
                    else:
                        with recorder.record("stats_ms"):
                            if can_in_graph_gather:
                                scaler.launch(cs)
                            else:
                                self._stack_plan_grads_(plan_key, plan, g_detached)
                            self._run_steady_cans_stats(plan, beta2, eps)
                        with recorder.record("decomp_ms"):
                            self._run_steady_cans_decomp(plan)
                        with recorder.record("apply_ms"):
                            self._run_steady_dense_apply(plan, beta1)
                    plan.steady_warmup_done = True
                    plan.steady_warmed_streams.add(cur_stream_id)

                if not plan.steady_packed_sendbuf:
                    all_plans_packed = False
                if self.normuon_norm:
                    for mb in plan.matrix_buckets:
                        mb.nor_steps = [s + 1 for s in mb.nor_steps]
                if is_fast_steady:
                    if step_next_rf is not None:
                        self.refresh_freq = step_next_rf
                    self._enqueue_bg_refresh_if_needed_(plan, next_step=cur_step + 1, eps=eps)
                    if step_next_rf is not None:
                        self.refresh_freq = step_base_rf
                plan.step += 1
                continue

            # -----------------------------------------------------------------
            # General path (step 0 warm start, refresh, eigh, partial grads, CPU)
            # -----------------------------------------------------------------
            if plan.is_single_cuda_device and plan.device is not None:
                cur_s_gen = torch.cuda.current_stream(device=plan.device)
                for db in plan.dim_buckets:
                    pend_gen = db.stag_bg_pending
                    if pend_gen is not None:
                        if pend_gen.launched and db.stag_bg_done_ev is not None:
                            cur_s_gen.wait_event(db.stag_bg_done_ev)
                        db.stag_bg_pending = None
            if plan.scalars_buf is not None:
                self._populate_step_scalars(
                    plan,
                    group_lr_decay=group_lr_decay,
                    beta2=beta2,
                    dt_prev=0,
                    dt_cur=0,
                    inv_bc2_nor=inv_bc2_nor,
                )

            bucket_activity: list[tuple[bool, list[bool] | None]] = []
            with recorder.record("stats_ms"):
                if all_group_grads_present and plan.is_single_cuda_device:
                    self._stack_plan_grads_(
                        plan_key,
                        plan,
                        [
                            param_as_2d(g.detach(), allow_conv2d=True)
                            for g in all_grads
                            if g is not None
                        ],
                    )
                    for mb in plan.matrix_buckets:
                        self._pack_blocked_grads_(mb)
                    bucket_activity = [(True, None) for _ in plan.matrix_buckets]
                else:
                    for mb in plan.matrix_buckets:
                        g_dst = mb.G_raw_buf if (mb.is_blocked and mb.G_raw_buf is not None) else mb.G_buf
                        active, mask = _stack_grads_fp32(
                            mb.params, g_dst, mb.G_views, clip_scale=self._fused_clip_scale
                        )
                        if active and mb.is_blocked:
                            self._pack_blocked_grads_(mb)
                        bucket_activity.append((active, mask))

            # Step-0 balanced warm start
            if cur_step == 0:
                with recorder.record("stats_ms"):
                    self._warm_start_covariances(plan, eps)
                with recorder.record("decomp_ms"):
                    self._decompose_dim_buckets(plan, eps)

            # Phase 1: Coupled KL covariance EMA / KL-coupled Rademacher sketch (stats_ms)
            with recorder.record("stats_ms"):
                if self.decomp_mode in ("eigh", "cans"):
                    for mb, (active, _) in zip(plan.matrix_buckets, bucket_activity):
                        if not active:
                            continue
                        G = mb.G_buf
                        if mb.one_sided_mode == "right":
                            assert mb.right_bucket is not None and mb.right_slice is not None
                            S_b = mb.right_bucket.S[mb.right_slice]
                            S_b.baddbmm_(G.mT, G, beta=beta2, alpha=(1.0 - beta2) / float(mb.m))
                        elif mb.one_sided_mode == "left":
                            assert mb.left_bucket is not None and mb.left_slice is not None
                            S_a = mb.left_bucket.S[mb.left_slice]
                            S_a.baddbmm_(G, G.mT, beta=beta2, alpha=(1.0 - beta2) / float(mb.n))
                        else:
                            assert (
                                mb.GPb_buf is not None
                                and mb.PaG_buf is not None
                                and mb.left_bucket is not None
                                and mb.left_slice is not None
                                and mb.right_bucket is not None
                                and mb.right_slice is not None
                            )
                            P_a = mb.left_bucket.P[mb.left_slice]
                            P_b = mb.right_bucket.P[mb.right_slice]
                            S_a = mb.left_bucket.S[mb.left_slice]
                            S_b = mb.right_bucket.S[mb.right_slice]
                            torch.bmm(G, P_b, out=mb.GPb_buf)
                            torch.bmm(P_a, G, out=mb.PaG_buf)
                            S_a.baddbmm_(
                                mb.GPb_buf,
                                mb.GPb_buf.mT,
                                beta=beta2,
                                alpha=(1.0 - beta2) / float(mb.n),
                            )
                            S_b.baddbmm_(
                                mb.PaG_buf.mT,
                                mb.PaG_buf,
                                beta=beta2,
                                alpha=(1.0 - beta2) / float(mb.m),
                            )

                    for db in plan.dim_buckets:
                        symmetrize_inplace_(db.S, diag_add=eps)
                else:
                    inv_sqrt_k = 1.0 / math.sqrt(float(self.sketch_rank))
                    if plan.rng_seed_buf is not None and plan.rng_seed_cpu is not None:
                        plan.rng_counter += 1
                        step_seed = (
                            self._base_philox_seed + plan_key * 1_000_003 + plan.rng_counter * 1009
                        ) & 0x7FFF_FFFF
                        r_slot = plan.rng_seed_cpu[plan.rng_slot & 63]
                        plan.rng_slot += 1
                        r_slot[0] = step_seed
                        plan.rng_seed_buf.copy_(r_slot, non_blocking=True)

                    for db_idx, db in enumerate(plan.dim_buckets):
                        assert db.s0_rsqrt is not None and db.omega_buf is not None
                        _, weights, c0 = self._get_poles(db.device)
                        if plan.rng_seed_buf is not None:
                            if self.sketch_mode == "ortho":
                                fill_ortho_rademacher_philox_(
                                    db.omega_buf,
                                    plan.rng_seed_buf,
                                    scale=math.sqrt(float(db.dim) / float(self.sketch_rank)),
                                    seed_offset=db_idx,
                                    out_bf16=db.omega_bf16,
                                    gram_buf=db.gram_buf,
                                    eye_k=db.eye_k,
                                )
                            else:
                                fill_rademacher_philox_(
                                    db.omega_buf,
                                    plan.rng_seed_buf,
                                    inv_sqrt_k,
                                    seed_offset=db_idx,
                                )
                                if db.omega_bf16 is not None:
                                    db.omega_bf16.copy_(db.omega_buf)
                        else:
                            gen = self._get_generator(db.device)
                            bits = torch.randint(
                                0,
                                2,
                                (db.count, db.dim, self.sketch_rank),
                                device=db.device,
                                dtype=torch.int8,
                                generator=gen,
                            )
                            sc_rad = 1.0 if self.sketch_mode == "ortho" else inv_sqrt_k
                            db.omega_buf.copy_(
                                bits.to(torch.float32).mul_(2.0 * sc_rad).sub_(sc_rad)
                            )
                            if self.sketch_mode == "ortho":
                                orthogonalize_sketch_columns_(
                                    db.omega_buf,
                                    scale=math.sqrt(float(db.dim) / float(self.sketch_rank)),
                                    gram_buf=db.gram_buf,
                                    eye_k=db.eye_k,
                                )
                            if db.omega_bf16 is not None:
                                db.omega_bf16.copy_(db.omega_buf)
                        if self.staggered_refresh and len(db.dt_vec) == db.count:
                            eta_prev = db.s0_rsqrt * torch.tensor(
                                [beta2 ** (-0.5 * d) for d in db.dt_vec],
                                device=db.device,
                                dtype=torch.float32,
                            )
                        else:
                            eta_prev = db.s0_rsqrt * (beta2 ** (-0.5 * db.dt))
                        if db.eta_prev_buf is not None:
                            db.eta_prev_buf.copy_(eta_prev)
                        if (
                            db.Q_bf16 is not None
                            and db.omega_bf16 is not None
                            and db.V_buf is not None
                        ):
                            torch.bmm(
                                db.Q_bf16, db.omega_bf16, out_dtype=torch.float32, out=db.V_buf
                            )
                            db.V_buf.mul_(eta_prev[:, None, None])
                            db.V = db.V_buf
                        else:
                            db.V = apply_poles_left(
                                db.P,
                                weights,
                                c0,
                                db.omega_buf,
                                scale=eta_prev,
                                use_bf16_bmm=self.use_bf16_apply,
                                P_bf16=db.P_bf16,
                            )

                    n_dbs = len(plan.dim_buckets)
                    for mb_idx, (mb, (active, _)) in enumerate(
                        zip(plan.matrix_buckets, bucket_activity)
                    ):
                        if not active:
                            if mb.left_bucket is not None and mb.left_slice is not None:
                                assert mb.left_bucket.Z is not None
                                mb.left_bucket.Z[mb.left_slice].zero_()
                                if self.exact_cov_tracking:
                                    S_a = mb.left_bucket.S[mb.left_slice]
                                    S_a.mul_(beta2)
                                    symmetrize_inplace_(S_a, diag_add=eps)
                            if mb.right_bucket is not None and mb.right_slice is not None:
                                assert mb.right_bucket.Z is not None
                                mb.right_bucket.Z[mb.right_slice].zero_()
                                if self.exact_cov_tracking:
                                    S_b = mb.right_bucket.S[mb.right_slice]
                                    S_b.mul_(beta2)
                                    symmetrize_inplace_(S_b, diag_add=eps)
                            continue

                        G = mb.G_buf
                        if mb.one_sided_mode == "right":
                            assert mb.right_bucket is not None and mb.right_slice is not None
                            assert mb.right_bucket.Z is not None and mb.one_sided_omega_buf is not None
                            self._fill_one_sided_omega_(
                                plan, mb, seed_offset=n_dbs + mb_idx, inv_sqrt_k=inv_sqrt_k
                            )
                            z_b = mb.right_bucket.Z[mb.right_slice]
                            if mb.N_bf16 is not None and mb.one_sided_omega_bf16 is not None:
                                mb.N_bf16.copy_(G)
                                torch.bmm(
                                    mb.N_bf16.mT,
                                    mb.one_sided_omega_bf16,
                                    out_dtype=torch.float32,
                                    out=z_b,
                                )
                                z_b.mul_(1.0 / math.sqrt(float(mb.m)))
                                if self.exact_cov_tracking and mb.exact_alpha_b_buf is not None:
                                    S_b = mb.right_bucket.S[mb.right_slice]
                                    mb.exact_alpha_b_buf.fill_((1.0 - beta2) / float(mb.m))
                                    fused_bf16_syrk_ema_(
                                        S_b,
                                        mb.N_bf16,
                                        beta=beta2,
                                        alpha_vec=mb.exact_alpha_b_buf,
                                        diag_add=eps,
                                        transpose_a=True,
                                        assume_symmetric_s=True,
                                        use_tma=self.use_tma_syrk,
                                    )
                            else:
                                torch.bmm(G.mT, mb.one_sided_omega_buf, out=z_b)
                                z_b.mul_(1.0 / math.sqrt(float(mb.m)))
                                if self.exact_cov_tracking:
                                    S_b = mb.right_bucket.S[mb.right_slice]
                                    S_b.baddbmm_(
                                        G.mT, G, beta=beta2, alpha=(1.0 - beta2) / float(mb.m)
                                    )
                                    symmetrize_inplace_(S_b, diag_add=eps)
                            continue

                        if mb.one_sided_mode == "left":
                            assert mb.left_bucket is not None and mb.left_slice is not None
                            assert mb.left_bucket.Z is not None and mb.one_sided_omega_buf is not None
                            self._fill_one_sided_omega_(
                                plan, mb, seed_offset=n_dbs + mb_idx, inv_sqrt_k=inv_sqrt_k
                            )
                            z_a = mb.left_bucket.Z[mb.left_slice]
                            if mb.N_bf16 is not None and mb.one_sided_omega_bf16 is not None:
                                mb.N_bf16.copy_(G)
                                torch.bmm(
                                    mb.N_bf16,
                                    mb.one_sided_omega_bf16,
                                    out_dtype=torch.float32,
                                    out=z_a,
                                )
                                z_a.mul_(1.0 / math.sqrt(float(mb.n)))
                                if self.exact_cov_tracking and mb.exact_alpha_a_buf is not None:
                                    S_a = mb.left_bucket.S[mb.left_slice]
                                    mb.exact_alpha_a_buf.fill_((1.0 - beta2) / float(mb.n))
                                    fused_bf16_syrk_ema_(
                                        S_a,
                                        mb.N_bf16,
                                        beta=beta2,
                                        alpha_vec=mb.exact_alpha_a_buf,
                                        diag_add=eps,
                                        transpose_a=False,
                                        assume_symmetric_s=True,
                                        use_tma=self.use_tma_syrk,
                                    )
                            else:
                                torch.bmm(G, mb.one_sided_omega_buf, out=z_a)
                                z_a.mul_(1.0 / math.sqrt(float(mb.n)))
                                if self.exact_cov_tracking:
                                    S_a = mb.left_bucket.S[mb.left_slice]
                                    S_a.baddbmm_(
                                        G, G.mT, beta=beta2, alpha=(1.0 - beta2) / float(mb.n)
                                    )
                                    symmetrize_inplace_(S_a, diag_add=eps)
                            continue

                        assert (
                            mb.left_bucket is not None
                            and mb.left_slice is not None
                            and mb.right_bucket is not None
                            and mb.right_slice is not None
                            and mb.left_bucket.Z is not None
                            and mb.right_bucket.Z is not None
                            and mb.left_bucket.V is not None
                            and mb.right_bucket.V is not None
                        )
                        V_b = mb.right_bucket.V[mb.right_slice]
                        V_a = mb.left_bucket.V[mb.left_slice]
                        z_a = mb.left_bucket.Z[mb.left_slice]
                        z_b = mb.right_bucket.Z[mb.right_slice]
                        torch.bmm(G, V_b, out=z_a)
                        z_a.mul_(1.0 / math.sqrt(float(mb.n)))
                        torch.bmm(G.mT, V_a, out=z_b)
                        z_b.mul_(1.0 / math.sqrt(float(mb.m)))

                        if self.exact_cov_tracking:
                            assert (
                                mb.left_bucket.eta_prev_buf is not None
                                and mb.right_bucket.eta_prev_buf is not None
                            )
                            eta_a = mb.left_bucket.eta_prev_buf[mb.left_slice]
                            eta_b = mb.right_bucket.eta_prev_buf[mb.right_slice]
                            S_a = mb.left_bucket.S[mb.left_slice]
                            S_b = mb.right_bucket.S[mb.right_slice]
                            if (
                                mb.N_bf16 is not None
                                and mb.Y_bf16 is not None
                                and mb.exact_alpha_a_buf is not None
                                and mb.exact_alpha_b_buf is not None
                                and mb.left_bucket.Q_bf16 is not None
                                and mb.right_bucket.Q_bf16 is not None
                            ):
                                q_a = mb.left_bucket.Q_bf16[mb.left_slice]
                                q_b = mb.right_bucket.Q_bf16[mb.right_slice]
                                mb.N_bf16.copy_(G)
                                torch.bmm(mb.N_bf16, q_b, out=mb.Y_bf16)
                                torch.square(eta_b, out=mb.exact_alpha_a_buf)
                                mb.exact_alpha_a_buf.mul_((1.0 - beta2) / float(mb.n))
                                fused_bf16_syrk_ema_(
                                    S_a,
                                    mb.Y_bf16,
                                    beta=beta2,
                                    alpha_vec=mb.exact_alpha_a_buf,
                                    diag_add=eps,
                                    transpose_a=False,
                                    assume_symmetric_s=True,
                                    use_tma=self.use_tma_syrk,
                                )
                                torch.bmm(q_a, mb.N_bf16, out=mb.Y_bf16)
                                torch.square(eta_a, out=mb.exact_alpha_b_buf)
                                mb.exact_alpha_b_buf.mul_((1.0 - beta2) / float(mb.m))
                                fused_bf16_syrk_ema_(
                                    S_b,
                                    mb.Y_bf16,
                                    beta=beta2,
                                    alpha_vec=mb.exact_alpha_b_buf,
                                    diag_add=eps,
                                    transpose_a=True,
                                    assume_symmetric_s=True,
                                    use_tma=self.use_tma_syrk,
                                )
                            else:
                                _, w_mb, c0_mb = self._get_poles(mb.device)
                                P_a = mb.left_bucket.P[mb.left_slice]
                                P_b = mb.right_bucket.P[mb.right_slice]
                                GPb = apply_poles_right(
                                    P_b,
                                    w_mb,
                                    c0_mb,
                                    G,
                                    scale=eta_b,
                                    use_bf16_bmm=self.use_bf16_apply,
                                    P_bf16=mb.right_bucket.P_bf16[mb.right_slice]
                                    if mb.right_bucket.P_bf16 is not None
                                    else None,
                                )
                                PaG = apply_poles_left(
                                    P_a,
                                    w_mb,
                                    c0_mb,
                                    G,
                                    scale=eta_a,
                                    use_bf16_bmm=self.use_bf16_apply,
                                    P_bf16=mb.left_bucket.P_bf16[mb.left_slice]
                                    if mb.left_bucket.P_bf16 is not None
                                    else None,
                                )
                                S_a.baddbmm_(
                                    GPb, GPb.mT, beta=beta2, alpha=(1.0 - beta2) / float(mb.n)
                                )
                                S_b.baddbmm_(
                                    PaG.mT, PaG, beta=beta2, alpha=(1.0 - beta2) / float(mb.m)
                                )
                                symmetrize_inplace_(S_a, diag_add=eps)
                                symmetrize_inplace_(S_b, diag_add=eps)

                    for db in plan.dim_buckets:
                        assert db.Z is not None
                        db.V = None
                        if not self.exact_cov_tracking:
                            fused_sym_rankk_ema_(
                                db.S, db.Z, beta=beta2, alpha=1.0 - beta2, diag_add=eps
                            )

            # Phase 2: Preconditioner decomposition / O(r^2) "It Cancels" update (decomp_ms)
            if self.decomp_mode in ("eigh", "cans"):
                should_decomp = (cur_step == 0 and self.update_freq == 1) or (
                    cur_step > 0 and (force_refresh or cur_step % self.update_freq == 0)
                )
                if should_decomp:
                    with recorder.record("decomp_ms"):
                        self._decompose_dim_buckets(plan, eps)
                    plan.force_refresh = False
            else:
                with recorder.record("decomp_ms"):
                    scheduled_refresh = cur_step > 0 and (
                        force_refresh
                        or (cur_step % self.refresh_freq == 0)
                        or any(db.dt >= self.refresh_freq for db in plan.dim_buckets)
                    )
                    refresh_dbs: list[_DimBucket] = []
                    update_dbs: list[_DimBucket] = []
                    for db in plan.dim_buckets:
                        assert (
                            db.s0 is not None
                            and db.s0_rsqrt is not None
                            and db.Z is not None
                            and db.Z_scaled is not None
                            and db.z_scale_buf is not None
                            and db.degenerate_mask is not None
                        )
                        need_reanchor = False
                        if cur_step > 0 and db.has_degenerate_anchor and not scheduled_refresh:
                            # Per-slice recovery: re-anchor only if a degenerate slice got non-zero Z
                            z_nonzero = db.Z.abs().amax(dim=(-2, -1)) > 0.0
                            need_reanchor = bool((db.degenerate_mask & z_nonzero).any().item())
                        if scheduled_refresh or need_reanchor:
                            refresh_dbs.append(db)
                        else:
                            update_dbs.append(db)

                    if refresh_dbs:
                        self._refresh_it_cancels_buckets_(plan, refresh_dbs, eps, materialize_q=False)
                        plan.force_refresh = False

                    for db in update_dbs:
                        assert (
                            db.s0 is not None
                            and db.Z is not None
                            and db.Z_scaled is not None
                            and db.z_scale_buf is not None
                        )
                        db.dt += 1
                        if len(db.dt_vec) == db.count:
                            db.dt_vec = [d + 1 for d in db.dt_vec]
                        else:
                            db.dt_vec = [db.dt] * db.count
                        if self.staggered_refresh:
                            gamma_dt_t = torch.tensor(
                                [(1.0 - beta2) * (beta2 ** (-d)) for d in db.dt_vec],
                                device=db.device,
                                dtype=torch.float32,
                            )
                            torch.sqrt(gamma_dt_t / db.s0, out=db.z_scale_buf.view(-1))
                        else:
                            gamma_dt = (1.0 - beta2) * (beta2 ** (-db.dt))
                            torch.sqrt(gamma_dt / db.s0, out=db.z_scale_buf.view(-1))
                        torch.mul(db.Z, db.z_scale_buf, out=db.Z_scaled)
                        batched_cholesky_inv_rankk_update_(
                            db.P, db.Z_scaled, out_bf16=db.P_bf16
                        )

            # Phase 3: Nesterov momentum, 2-sided / 1-sided whitening, muP + AdamC update (apply_ms)
            with recorder.record("apply_ms"):
                eta_by_bucket: dict[int, torch.Tensor] = {}
                if self.decomp_mode == "it_cancels":
                    for db in plan.dim_buckets:
                        assert db.s0_rsqrt is not None
                        if self.staggered_refresh and len(db.dt_vec) == db.count:
                            eta_by_bucket[id(db)] = db.s0_rsqrt * torch.tensor(
                                [beta2 ** (-0.5 * d) for d in db.dt_vec],
                                device=db.device,
                                dtype=torch.float32,
                            )
                        else:
                            eta_by_bucket[id(db)] = db.s0_rsqrt * (beta2 ** (-0.5 * db.dt))
                        if db.Q_bf16 is not None:
                            self._materialize_db_q_bf16_(db)

                for mb, (active, mask) in zip(plan.matrix_buckets, bucket_activity):
                    if not active:
                        continue
                    self._refresh_param_ptrs_if_needed(mb)

                    G = mb.G_buf
                    if mask is None:
                        fused_okls_nesterov_(G, mb.M, mb.N_buf, beta1, self.nesterov_alpha)
                        N_t = mb.N_buf
                    else:
                        if mb.is_blocked:
                            active_idx = [
                                i * mb.n_blk + b
                                for i, flag in enumerate(mask)
                                if flag
                                for b in range(mb.n_blk)
                            ]
                        else:
                            active_idx = [i for i, flag in enumerate(mask) if flag]
                        idx_t = torch.tensor(active_idx, device=mb.device, dtype=torch.long)
                        mb.M.index_copy_(
                            0,
                            idx_t,
                            torch.lerp(
                                mb.M.index_select(0, idx_t), G.index_select(0, idx_t), 1.0 - beta1
                            ),
                        )
                        nb_denom = beta1 + self.nesterov_alpha * (1.0 - beta1)
                        n_beta = (beta1 / nb_denom) if nb_denom > 0.0 else 0.0
                        torch.lerp(G, mb.M, n_beta, out=mb.N_buf)
                        N_t = mb.N_buf

                    if self.decomp_mode in ("eigh", "cans"):
                        assert mb.U_buf is not None
                        if mb.one_sided_mode == "right":
                            assert mb.right_bucket is not None and mb.right_slice is not None
                            P_b = mb.right_bucket.P[mb.right_slice]
                            torch.bmm(N_t, P_b, out=mb.U_buf)
                        elif mb.one_sided_mode == "left":
                            assert mb.left_bucket is not None and mb.left_slice is not None
                            P_a = mb.left_bucket.P[mb.left_slice]
                            torch.bmm(P_a, N_t, out=mb.U_buf)
                        else:
                            assert (
                                mb.Y_buf is not None
                                and mb.left_bucket is not None
                                and mb.left_slice is not None
                                and mb.right_bucket is not None
                                and mb.right_slice is not None
                            )
                            P_a = mb.left_bucket.P[mb.left_slice]
                            P_b = mb.right_bucket.P[mb.right_slice]
                            torch.bmm(P_a, N_t, out=mb.Y_buf)
                            torch.bmm(mb.Y_buf, P_b, out=mb.U_buf)
                        U = mb.U_buf
                    else:
                        _, weights, c0 = self._get_poles(mb.device)
                        if mb.one_sided_mode == "right":
                            assert mb.right_bucket is not None and mb.right_slice is not None
                            eta_b = eta_by_bucket[id(mb.right_bucket)][mb.right_slice]
                            if (
                                mb.N_bf16 is not None
                                and mb.U_buf is not None
                                and mb.right_bucket.Q_bf16 is not None
                            ):
                                mb.N_bf16.copy_(N_t)
                                q_b = mb.right_bucket.Q_bf16[mb.right_slice]
                                torch.bmm(mb.N_bf16, q_b, out_dtype=torch.float32, out=mb.U_buf)
                                mb.U_buf.mul_(eta_b[:, None, None])
                                U = mb.U_buf
                            else:
                                P_b = mb.right_bucket.P[mb.right_slice]
                                U = apply_poles_right(
                                    P_b,
                                    weights,
                                    c0,
                                    N_t,
                                    scale=eta_b,
                                    use_bf16_bmm=self.use_bf16_apply,
                                    P_bf16=(
                                        mb.right_bucket.P_bf16[mb.right_slice]
                                        if mb.right_bucket.P_bf16 is not None
                                        else None
                                    ),
                                )
                        elif mb.one_sided_mode == "left":
                            assert mb.left_bucket is not None and mb.left_slice is not None
                            eta_a = eta_by_bucket[id(mb.left_bucket)][mb.left_slice]
                            if (
                                mb.N_bf16 is not None
                                and mb.U_buf is not None
                                and mb.left_bucket.Q_bf16 is not None
                            ):
                                mb.N_bf16.copy_(N_t)
                                q_a = mb.left_bucket.Q_bf16[mb.left_slice]
                                torch.bmm(q_a, mb.N_bf16, out_dtype=torch.float32, out=mb.U_buf)
                                mb.U_buf.mul_(eta_a[:, None, None])
                                U = mb.U_buf
                            else:
                                P_a = mb.left_bucket.P[mb.left_slice]
                                U = apply_poles_left(
                                    P_a,
                                    weights,
                                    c0,
                                    N_t,
                                    scale=eta_a,
                                    use_bf16_bmm=self.use_bf16_apply,
                                    P_bf16=(
                                        mb.left_bucket.P_bf16[mb.left_slice]
                                        if mb.left_bucket.P_bf16 is not None
                                        else None
                                    ),
                                )
                        else:
                            assert (
                                mb.left_bucket is not None
                                and mb.left_slice is not None
                                and mb.right_bucket is not None
                                and mb.right_slice is not None
                            )
                            eta_a = eta_by_bucket[id(mb.left_bucket)][mb.left_slice]
                            eta_b = eta_by_bucket[id(mb.right_bucket)][mb.right_slice]
                            if (
                                mb.N_bf16 is not None
                                and mb.Y_bf16 is not None
                                and mb.U_buf is not None
                                and mb.eta_ab_buf is not None
                                and mb.left_bucket.Q_bf16 is not None
                                and mb.right_bucket.Q_bf16 is not None
                            ):
                                mb.N_bf16.copy_(N_t)
                                q_a = mb.left_bucket.Q_bf16[mb.left_slice]
                                q_b = mb.right_bucket.Q_bf16[mb.right_slice]
                                torch.bmm(q_a, mb.N_bf16, out=mb.Y_bf16)
                                torch.bmm(mb.Y_bf16, q_b, out_dtype=torch.float32, out=mb.U_buf)
                                torch.mul(eta_a, eta_b, out=mb.eta_ab_buf.view(-1))
                                mb.U_buf.mul_(mb.eta_ab_buf)
                                U = mb.U_buf
                            else:
                                P_a = mb.left_bucket.P[mb.left_slice]
                                P_b = mb.right_bucket.P[mb.right_slice]
                                Y = apply_poles_left(
                                    P_a,
                                    weights,
                                    c0,
                                    N_t,
                                    scale=eta_a,
                                    use_bf16_bmm=self.use_bf16_apply,
                                    P_bf16=(
                                        mb.left_bucket.P_bf16[mb.left_slice]
                                        if mb.left_bucket.P_bf16 is not None
                                        else None
                                    ),
                                )
                                U = apply_poles_right(
                                    P_b,
                                    weights,
                                    c0,
                                    Y,
                                    scale=eta_b,
                                    use_bf16_bmm=self.use_bf16_apply,
                                    P_bf16=(
                                        mb.right_bucket.P_bf16[mb.right_slice]
                                        if mb.right_bucket.P_bf16 is not None
                                        else None
                                    ),
                                )

                    U_full = self._unpack_blocked_updates_(mb, U)
                    G_full = mb.G_raw_buf if (mb.is_blocked and mb.G_raw_buf is not None) else G
                    if self.normuon_norm:
                        assert (
                            mb.nor_v is not None
                            and mb.nor_v_cur is not None
                            and mb.nor_scale is not None
                        )
                        if mask is None and all(s == cur_step for s in mb.nor_steps):
                            mb.nor_steps = [s + 1 for s in mb.nor_steps]
                            inv_bc_arg: torch.Tensor | float = (
                                plan.scalars_buf[5] if plan.scalars_buf is not None else inv_bc2_nor
                            )
                            _apply_normuon_rms_inplace_(
                                U_full,
                                mb.nor_v,
                                mb.nor_v_cur,
                                mb.nor_scale,
                                inv_bc_arg,
                                beta2=self.normuon_beta2,
                                eps=self.normuon_eps,
                                row_wise=mb.norm_row_wise,
                            )
                        else:
                            act_list = mask if mask is not None else [True] * len(mb.params)
                            _apply_normuon_rms_inplace_(
                                U_full,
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
                            U_full, G_full, mb.cautious_partial_buf, mb.cautious_scales
                        )

                    if mask is None and plan.group_scalars_views:
                        sb_entry = self._resolve_sendbuf_entry(mb)
                        sb_buf = sb_entry[0] if (sb_entry is not None and sb_entry[2]) else None
                        sb_offs = sb_entry[1] if (sb_entry is not None and sb_entry[2]) else None
                        mb_sent = fused_okls_param_update_(
                            mb.params,
                            mb.param_ptrs,
                            U_full,
                            plan.group_scalars_views[mb.local_group_idx],
                            mb.s_shape,
                            all_fp32=mb.all_fp32_params,
                            all_bf16=mb.all_bf16_params,
                            G=G_full,
                            cautious_scales=mb.cautious_scales,
                            cautious=self.cautious,
                            cautious_wd=self.cautious_wd,
                            send_buf=sb_buf,
                            send_offsets=sb_offs,
                        )
                        if not mb_sent:
                            all_plans_packed = False
                    else:
                        all_plans_packed = False
                        lr_g, wd_eff_g, decay_factor_g = group_fallback_meta[mb.local_group_idx]
                        step_scale = lr_g * c_mom * mb.s_shape
                        for i, p in enumerate(mb.params):
                            if mask is not None and not mask[i]:
                                continue
                            u_i = U_full[i]
                            if self.cautious and mb.cautious_scales is not None:
                                u_i = torch.where(
                                    (u_i * G_full[i]) > 0.0,
                                    u_i * mb.cautious_scales[i],
                                    torch.zeros_like(u_i),
                                )
                            p_2d = param_as_2d(p.data, allow_conv2d=True)
                            if p.dtype in (torch.float32, torch.float64):
                                u_p = u_i.to(dtype=p.dtype)
                                if wd_eff_g != 0.0:
                                    if self.cautious_wd:
                                        p_2d.mul_(
                                            torch.where((u_p * p_2d) > 0.0, decay_factor_g, 1.0)
                                        )
                                    else:
                                        p_2d.mul_(decay_factor_g)
                                p_2d.add_(u_p, alpha=-step_scale)
                            else:
                                p_fp32 = p_2d.float()
                                if wd_eff_g != 0.0:
                                    if self.cautious_wd:
                                        p_fp32.mul_(
                                            torch.where((u_i * p_fp32) > 0.0, decay_factor_g, 1.0)
                                        )
                                    else:
                                        p_fp32.mul_(decay_factor_g)
                                p_fp32.add_(u_i, alpha=-step_scale)
                                p_2d.copy_(p_fp32)

            if self.decomp_mode == "it_cancels":
                if step_next_rf is not None:
                    self.refresh_freq = step_next_rf
                self._enqueue_bg_refresh_if_needed_(plan, next_step=cur_step + 1, eps=eps)
                if step_next_rf is not None:
                    self.refresh_freq = step_base_rf
            plan.step += 1

        if step_next_rf is not None:
            self.refresh_freq = step_next_rf
            self._pending_refresh_freq = None
        self._sendbuf_packed_this_step = bool(any_plan_ran and all_plans_packed)
        timings = recorder.collect(keys=_MATRIX_TIMING_KEYS, lazy=True)
        self.last_step_timings = timings
        return timings


# =============================================================================
# Registry Integration Factories (`okls_eigh`, `okls_cans`, `okls_fast`)
# =============================================================================


def _resolve_okls_hparams(
    *,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    kwargs: dict[str, Any],
) -> tuple[float, float, float, float]:
    """Resolve OKLS hyperparameters, honoring explicit overrides while preserving OKLS defaults."""
    is_cli_default_betas = (
        math.isclose(betas[0], 0.9, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(betas[1], 0.95, rel_tol=0.0, abs_tol=1e-12)
    )
    if "beta1" in kwargs:
        beta1 = float(kwargs["beta1"])
    else:
        beta1 = OKLS_DEFAULT_BETA1 if is_cli_default_betas else float(betas[0])

    if "beta2" in kwargs:
        beta2 = float(kwargs["beta2"])
    else:
        beta2 = OKLS_DEFAULT_BETA2 if is_cli_default_betas else float(betas[1])

    if "eps" in kwargs:
        okls_eps = float(kwargs["eps"])
    elif math.isclose(eps, 1e-8, rel_tol=0.0, abs_tol=1e-15):
        okls_eps = OKLS_DEFAULT_EPS
    else:
        okls_eps = float(eps)

    if "weight_decay" in kwargs:
        okls_wd = float(kwargs["weight_decay"])
    elif math.isclose(weight_decay, 0.1, rel_tol=0.0, abs_tol=1e-12):
        okls_wd = OKLS_DEFAULT_WD
    else:
        okls_wd = float(weight_decay)

    return beta1, beta2, okls_eps, okls_wd


def _build_okls_hybrid(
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
    decomp_mode: str,
    default_update_freq: int,
    default_q_poles: int = 4,
    default_sketch_rank: int = 4,
    default_exact_cov_tracking: bool = False,
    default_sketch_mode: str = "rademacher",
    default_normuon_norm: bool = False,
    default_cautious_wd: bool = False,
    default_max_precond_dim: int = 0,
) -> HybridOptimizer:
    owned_specs = select_owned_specs(partition, sharding, shard_optimizer)
    matrix_params = [spec.param for spec in owned_specs]
    beta1, beta2, okls_eps, okls_wd = _resolve_okls_hparams(
        weight_decay=weight_decay, betas=betas, eps=eps, kwargs=kwargs
    )

    sketch_seed_val = kwargs.get("sketch_seed", kwargs.get("seed", 12345))
    sketch_seed = 12345 if sketch_seed_val is None else int(sketch_seed_val)

    matrix_opt: OKLSOptimizer | None = None
    if matrix_params:
        matrix_opt = OKLSOptimizer(
            [
                {
                    "params": matrix_params,
                    "lr": float(lr),
                    "base_lr": float(lr),
                    "weight_decay": okls_wd,
                    "group_name": "matrix_2d",
                    "is_aux": False,
                }
            ],
            lr=float(lr),
            beta1=beta1,
            beta2=beta2,
            nesterov_alpha=float(kwargs.get("nesterov_alpha", 1.0)),
            eps=okls_eps,
            weight_decay=okls_wd,
            decomp_mode=decomp_mode,
            update_freq=int(kwargs.get("update_freq", default_update_freq)),
            q_poles=int(kwargs.get("q_poles", kwargs.get("q", default_q_poles))),
            sketch_rank=int(kwargs.get("sketch_rank", kwargs.get("k", default_sketch_rank))),
            refresh_freq=int(kwargs.get("refresh_freq", kwargs.get("q_ref", 25))),
            pole_lmin=float(kwargs.get("pole_lmin", 1e-4)),
            pole_lmax=float(kwargs.get("pole_lmax", 4.0)),
            use_bf16_apply=bool(kwargs.get("use_bf16_apply", True)),
            exact_cov_tracking=bool(kwargs.get("exact_cov_tracking", default_exact_cov_tracking)),
            sketch_mode=str(kwargs.get("sketch_mode", default_sketch_mode)),
            cautious=bool(kwargs.get("cautious", False)),
            cautious_wd=bool(kwargs.get("cautious_wd", default_cautious_wd)),
            max_precond_dim=int(kwargs.get("max_precond_dim", default_max_precond_dim)),
            one_sided_dim_threshold=int(kwargs.get("one_sided_dim_threshold", 0)),
            mup_gamma=float(kwargs.get("mup_gamma", 0.5)),
            normuon_norm=bool(kwargs.get("normuon_norm", default_normuon_norm)),
            normuon_beta2=float(kwargs.get("normuon_beta2", 0.95)),
            normuon_eps=float(kwargs.get("normuon_eps", 1e-10)),
            normuon_axis=str(kwargs.get("normuon_axis", "long")),
            sketch_seed=sketch_seed,
            profile_timings=bool(kwargs.get("profile_timings", True)),
            use_cudagraph=bool(kwargs.get("use_cudagraph", True)),
            use_tma_syrk=bool(kwargs.get("use_tma_syrk", True)),
            exact_cov_every=int(kwargs.get("exact_cov_every", 1)),
            staggered_refresh=bool(kwargs.get("staggered_refresh", False)),
            stag_max_chunks=int(kwargs.get("stag_max_chunks", 8)),
            split_pole_streams=bool(kwargs.get("split_pole_streams", True)),
            max_refresh_streams=int(kwargs.get("max_refresh_streams", 2)),
            bg_staggered_refresh=bool(kwargs.get("bg_staggered_refresh", False)),
        )

    from second_opt.optimizers.common import resolve_aux_opt_kwargs

    aux_kw = resolve_aux_opt_kwargs(
        kwargs,
        default_aux_opt_mode="adamw",
        default_aux_conv_normuon=False,
    )
    return build_hybrid_matrix_optimizer(
        matrix_opt=matrix_opt,
        partition=partition,
        sharding=sharding,
        aux_lr=aux_lr,
        embed_weight_decay=embed_weight_decay,
        shard_optimizer=shard_optimizer,
        handles_own_sync=False,
        **aux_kw,
    )


@register_optimizer("okls_eigh")
def build_okls_eigh_optimizer(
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
    """Build exact `eigh` OKLS (`update_freq=10` default, overridable via `kwargs`)."""
    return _build_okls_hybrid(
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
        decomp_mode="eigh",
        default_update_freq=10,
    )


@register_optimizer("okls_cans")
def build_okls_cans_optimizer(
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
    """Build official 10-step Scaled-CANS OKLS (`update_freq=1` default)."""
    return _build_okls_hybrid(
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
        decomp_mode="cans",
        default_update_freq=1,
    )


@register_optimizer("okls_fast")
def build_okls_fast_optimizer(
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
    """Build Fast "It Cancels" Rational-Cholesky OKLS (`q=4, k=4, refresh_freq=25`)."""
    return _build_okls_hybrid(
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
        decomp_mode="it_cancels",
        default_update_freq=1,
    )


@register_optimizer("nor_okls")
def build_nor_okls_optimizer(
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
    """Build NorOKLS: Fast 'It Cancels' OKLS + Frobenius-preserving per-neuron EMA RMS norm."""
    return _build_okls_hybrid(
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
        decomp_mode="it_cancels",
        default_update_freq=1,
        default_q_poles=6,
        default_sketch_rank=8,
        default_exact_cov_tracking=True,
        default_sketch_mode="ortho",
        default_normuon_norm=True,
    )


__all__ = [
    "CANS_COEFFS",
    "OKLS_DEFAULT_BETA1",
    "OKLS_DEFAULT_BETA2",
    "OKLS_DEFAULT_EPS",
    "OKLS_DEFAULT_LR",
    "OKLS_DEFAULT_WD",
    "OKLSOptimizer",
    "build_nor_okls_optimizer",
    "build_okls_cans_optimizer",
    "build_okls_eigh_optimizer",
    "build_okls_fast_optimizer",
    "compute_mup_shape_scale",
    "compute_nesterov_variance_correction",
    "compute_one_sided_mup_shape_scale",
    "init_okls_covariances",
    "sample_kl_rademacher_sketches",
    "scaled_cans_coupled_ns",
]
