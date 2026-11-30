"""Unified 1-Group `aux_conv_normuon` (`4` SuperBuckets w/ Per-Matrix `lr_mult` & `wd_mult`) (Milestone 2).

Eliminates Finding 4 (`speedup_optimizers_b300.md`):
  - In `hyb_norokls_normuon_v3` / `normuon_v3`, setting `aux_corr_lr_scale=1.5` splits
    `aux_conv_normuon` into 2 separate `param_groups` and halves `eff_max_sb = 4 // 2 = 2`,
    creating `2.03x` NS FLOP padding bloat on `corrgdn2_v2_2048_l8` (`14.40 -> 29.24 GF`) and
    `5.85x` bloat on `corrdelta_v4_2048_l8_1to3` (`34.39 -> 201.16 GF`), plus doubling CUDAGraph
    replays (`2 -> 1`).
  - `UnifiedAuxConvNorMuonOptimizer` merges ALL `aux_conv` and `aux_corr` matrices into ONE single
    parameter group with `max_padded_buckets=4`, carrying per-matrix `lr_mult[k]` (folded directly
    into `scale_fac_dev[k]`) and `wd_mult[k]` (computing `wd_factor_k = 1.0 - wd_mult[k] * wd_eff`
    in `_sb_unpack_apply_permat_kernel`), matching multi-group AdamC (`wd_eff = wd * lr * (lr/peak_lr)`)
    and decoupled WD bit-for-bit across the entire LR schedule!
  - Also supports optional Pass-1 `clip_scale` pointer from `FusedGPUZClip` (Milestone 1).

Strictly read-only imports from `second_opt`; never modifies `b300_400m_scratch/`.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import torch

from second_opt.optimizers.common import (
    _CompositeAuxOptimizer,
    is_flat_contiguous,
    matrix_shape_2d,
    param_as_2d,
    same_flat_layout,
)
from second_opt.optimizers.muon import (
    NorMuonOptimizer,
    _GroupPlan,
    _PaddedSuperBucket,
    _cluster_padded_buckets,
    _sb_norm_pack_pad_kernel,
    _sb_normuon_vema_kernel,
    _sb_normuon_vmean_kernel,
    muon_scale_factor,
)

from gb300_speedup_lab.opt_ema.fused_zclip import _sb_mom_normsq_scaled_kernel

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _sb_unpack_apply_permat_kernel(
        P_ptrs_ptr,      # (K,) int64 pointers to flat-contiguous FP32 parameters
        U_canon_ptr,     # (K, R, C) contiguous BF16/FP32 NS output
        Scale_flat_ptr,  # (total_vlen,) FP32 NorMuon scale vector (used iff HAS_NORMUON)
        V_offs_ptr,      # (K,) int64 starting offset in Scale_flat_ptr
        Orig_m_ptr,      # (K,) int32 original m_k
        Orig_n_ptr,      # (K,) int32 original n_k
        Trans_ptr,       # (K,) int32 1 iff m_k > n_k
        Norm_row_ptr,    # (K,) int32 1 iff norm_row_wise
        ScaleFac_ptr,    # (K,) float32 muon_scale_factor(m_k, n_k) * lr_mult[k]
        WdMult_ptr,      # (K,) float32 wd_mult[k] (e.g. aux_corr_lr_scale for corr matrices, 1.0 base)
        Scalars_ptr,     # (3,) FP32 dynamic GPU scalars: [base_lr, base_wd_eff, inv_bc2]
        R,
        C,
        HAS_NORMUON: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Super-bucket Pass 3c with per-matrix `lr_mult` (in `ScaleFac`) & `wd_mult` (exact AdamC)."""
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_k = tl.program_id(2).to(tl.int64)

        m_k = tl.load(Orig_m_ptr + pid_k)
        n_k = tl.load(Orig_n_ptr + pid_k)
        is_tr = tl.load(Trans_ptr + pid_k)
        r_k = tl.where(is_tr != 0, n_k, m_k)
        c_k = tl.where(is_tr != 0, m_k, n_k)

        if (pid_r * BLOCK >= r_k) | (pid_c * BLOCK >= c_k):
            return

        rr = pid_r * BLOCK + tl.arange(0, BLOCK)
        cc = pid_c * BLOCK + tl.arange(0, BLOCK)
        in_mask = (rr[:, None] < r_k) & (cc[None, :] < c_k)

        u_base = U_canon_ptr + pid_k * (tl.full((), R, tl.int64) * tl.full((), C, tl.int64))
        u_tile = tl.load(
            u_base + rr[:, None].to(tl.int64) * C + cc[None, :].to(tl.int64),
            mask=in_mask,
            other=0.0,
        ).to(tl.float32)

        if HAS_NORMUON:
            v_off = tl.load(V_offs_ptr + pid_k)
            norm_row = tl.load(Norm_row_ptr + pid_k)
            reduce_r = (is_tr != 0) | (norm_row == 0)
            if reduce_r:
                s_c = tl.load(Scale_flat_ptr + v_off + cc, mask=cc < c_k, other=1.0)
                u_tile = u_tile * s_c[None, :]
            else:
                s_r = tl.load(Scale_flat_ptr + v_off + rr, mask=rr < r_k, other=1.0)
                u_tile = u_tile * s_r[:, None]

        base_lr = tl.load(Scalars_ptr + 0)
        base_wd_eff = tl.load(Scalars_ptr + 1)
        scale_fac = tl.load(ScaleFac_ptr + pid_k)
        wd_mult = tl.load(WdMult_ptr + pid_k)
        wd_factor = 1.0 - wd_mult * base_wd_eff
        neg_eff_lr = -(base_lr * scale_fac)
        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))

        if is_tr != 0:
            u_orig = tl.trans(u_tile)
            p_mask = (cc[:, None] < m_k) & (rr[None, :] < n_k)
            p_ptrs = p_ptr + cc[:, None].to(tl.int64) * n_k + rr[None, :].to(tl.int64)
            pv = tl.load(p_ptrs, mask=p_mask, other=0.0)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_orig * pv) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            tl.store(p_ptrs, pv * eff_wd + neg_eff_lr * u_orig, mask=p_mask)
        else:
            p_ptrs = p_ptr + rr[:, None].to(tl.int64) * n_k + cc[None, :].to(tl.int64)
            pv = tl.load(p_ptrs, mask=in_mask, other=0.0)
            if CAUTIOUS_WD:
                eff_wd = tl.where((u_tile * pv) > 0.0, wd_factor, 1.0)
            else:
                eff_wd = wd_factor
            tl.store(p_ptrs, pv * eff_wd + neg_eff_lr * u_tile, mask=in_mask)


def compute_superbucket_ns_flops(
    params: Sequence[torch.nn.Parameter],
    max_padded_buckets: int,
    ns_steps: int = 6,
) -> tuple[int, int]:
    """Compute exact `(raw_ns_flops, padded_ns_flops)` per step for a param list.

    Each quintic NS step on canonical `(r, c)` (`r <= c`) performs 3 GEMMs:
      `A = X @ X^T` (`2 r^2 c`), `A @ A` (`2 r^3`), `B @ X` (`2 r^2 c`) = `2 r^2 (r + 2c)` FLOPs.
    """
    raw = 0
    for p in params:
        m, n = matrix_shape_2d(p, allow_conv2d=True, allow_conv3d=True)
        r, c = (n, m) if m > n else (m, n)
        raw += ns_steps * 2 * r * r * (r + 2 * c)

    if max_padded_buckets <= 0 or not params:
        return raw, raw

    clusters = _cluster_padded_buckets(list(params), max_padded_buckets)
    padded = 0
    for _dev, R, C, plist in clusters:
        padded += ns_steps * len(plist) * 2 * R * R * (R + 2 * C)
    return raw, padded


class UnifiedAuxConvNorMuonOptimizer(NorMuonOptimizer):
    """Single-group SuperBucket `NorMuonOptimizer` with per-matrix `lr_mult` & `wd_mult` tensors.

    Keeps all `aux_conv` and `aux_corr` tensors in ONE param group (`max_padded_buckets=4`),
    eliminating 2-group `eff_max_sb=2` padding bloat and halving CUDAGraph replays while matching
    separate multi-group AdamC (`wd_eff = wd * lr * (lr/peak_lr)`) bit-for-bit!
    """

    _supports_native_clip_scale: bool = True

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        *,
        param_lr_mults: dict[int, float] | None = None,
        param_wd_mults: dict[int, float] | None = None,
        clip_scale: torch.Tensor | None = None,
        momentum: float = 0.95,
        beta2: float = 0.95,
        nesterov: bool = True,
        nesterov_alpha: float = 1.0,
        weight_decay: float = 0.04,
        ns_steps: int = 6,
        ns_mode: str = "polar_express",
        ns_coefficients: tuple[float, float, float] | Sequence[tuple[float, float, float]] | None = None,
        ns_precond: str = "specnorm",
        spec_norm_init: bool = False,
        eps: float = 1e-7,
        normuon_eps: float = 1e-10,
        normuon_axis: str = "long",
        cautious: bool = False,
        cautious_wd: bool = True,
        adamc_wd: bool = True,
        safety_factor: float | None = None,
        scale_mode: str = "mup_okls",
        mup_gamma: float = 0.5,
        mup_d_ref: int = 2048,
        max_padded_buckets: int = 4,
        use_cudagraph: bool = True,
        use_bf16_ns: bool | None = None,
        use_triton: bool = True,
        profile_timings: bool = False,
    ) -> None:
        self._param_lr_mults: dict[int, float] = (
            {int(k): float(v) for k, v in param_lr_mults.items()} if param_lr_mults else {}
        )
        self._param_wd_mults: dict[int, float] = (
            {int(k): float(v) for k, v in param_wd_mults.items()} if param_wd_mults else {}
        )
        self._fused_clip_scale: torch.Tensor | None = clip_scale
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            nesterov=nesterov,
            nesterov_alpha=nesterov_alpha,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            ns_mode=ns_mode,
            ns_coefficients=ns_coefficients,
            ns_precond=ns_precond,
            spec_norm_init=spec_norm_init,
            eps=eps,
            normuon_eps=normuon_eps,
            normuon_axis=normuon_axis,
            cautious=cautious,
            cautious_wd=cautious_wd,
            adamc_wd=adamc_wd,
            safety_factor=safety_factor,
            scale_mode=scale_mode,
            mup_gamma=mup_gamma,
            mup_d_ref=mup_d_ref,
            max_padded_buckets=max_padded_buckets,
            use_cudagraph=use_cudagraph,
            use_bf16_ns=use_bf16_ns,
            use_triton=use_triton,
            profile_timings=profile_timings,
        )

    def _lr_mult_for(self, p: torch.nn.Parameter) -> float:
        return self._param_lr_mults.get(id(p), 1.0)

    def _wd_mult_for(self, p: torch.nn.Parameter) -> float:
        return self._param_wd_mults.get(id(p), self._lr_mult_for(p))

    def _build_padded_superbucket_plan(
        self,
        group_idx: int,
        params: list[torch.nn.Parameter],
        param_keys: tuple[tuple[int, torch.device, tuple[int, int]], ...],
        **kwargs: Any,
    ) -> _GroupPlan:
        plan = super()._build_padded_superbucket_plan(group_idx, params, param_keys, **kwargs)
        for sb in plan.super_buckets:
            lr_mults = [self._lr_mult_for(p) for p in sb.params]
            wd_mults = [self._wd_mult_for(p) for p in sb.params]
            # Fold per-matrix lr_mult directly into scale_factors & scale_fac_dev
            sb.scale_factors = [sf * lm for sf, lm in zip(sb.scale_factors, lr_mults)]
            sb.lr_mults = lr_mults  # type: ignore[attr-defined]
            sb.wd_mults = wd_mults  # type: ignore[attr-defined]
            if sb.device.type == "cuda":
                sb.scale_fac_dev = torch.tensor(
                    sb.scale_factors, device=sb.device, dtype=torch.float32
                )
                sb.wd_mult_dev = torch.tensor(  # type: ignore[attr-defined]
                    wd_mults, device=sb.device, dtype=torch.float32
                )
            else:
                sb.wd_mult_dev = None  # type: ignore[attr-defined]
        return plan

    def _launch_sb_stats(
        self,
        plan: _GroupPlan,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float = 1.0,
    ) -> None:
        cs = self._fused_clip_scale
        if cs is None:
            super()._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha=nesterov_alpha)
            return

        sf = self._pack_safety_factor
        eps = self.eps
        block = 1024
        for sb in plan.super_buckets:
            assert (
                sb.g_ptrs_dev is not None
                and sb.m_offs_dev is not None
                and sb.mn_dev is not None
                and sb.orig_m_dev is not None
                and sb.orig_n_dev is not None
                and sb.trans_dev is not None
            )
            sb.NormSq_buf.zero_()
            _sb_mom_normsq_scaled_kernel[(triton.cdiv(sb.max_mn, block), sb.count)](
                sb.g_ptrs_dev,
                sb.M_flat,
                sb.U_flat,
                sb.m_offs_dev,
                sb.mn_dev,
                sb.NormSq_buf,
                cs,
                momentum,
                nesterov_alpha,
                NESTEROV=nesterov,
                BLOCK=block,
                num_warps=8,
            )
            u_src = sb.U_flat if nesterov else sb.M_flat
            out_bf16 = sb.ns_dtype == torch.bfloat16
            _sb_norm_pack_pad_kernel[(triton.cdiv(sb.R, 64), triton.cdiv(sb.C, 64), sb.count)](
                u_src,
                sb.X0_buf,
                sb.m_offs_dev,
                sb.orig_m_dev,
                sb.orig_n_dev,
                sb.trans_dev,
                sb.NormSq_buf,
                sb.R,
                sb.C,
                sf,
                eps,
                OUT_BF16=out_bf16,
                BLOCK_R=64,
                BLOCK_C=64,
                num_warps=8,
            )

    def _launch_sb_apply(self, plan: _GroupPlan) -> None:
        assert plan.cg_scalars_dev is not None
        for sb in plan.super_buckets:
            assert (
                sb.p_ptrs_dev is not None
                and sb.orig_m_dev is not None
                and sb.orig_n_dev is not None
                and sb.trans_dev is not None
                and sb.norm_row_dev is not None
                and sb.scale_fac_dev is not None
                and sb.v_offs_dev is not None
                and sb.v_len_dev is not None
            )
            wd_mult_dev = getattr(sb, "wd_mult_dev", None)
            assert wd_mult_dev is not None
            scale_arg = sb.Scale_flat if (self.normuon and sb.Scale_flat is not None) else sb.M_flat
            if self.normuon:
                assert sb.V_flat is not None and sb.V_mean_flat is not None and sb.Scale_flat is not None
                _sb_normuon_vmean_kernel[(triton.cdiv(sb.max_vlen, 64), sb.count)](
                    sb.out_buf,
                    sb.V_mean_flat,
                    sb.v_offs_dev,
                    sb.v_len_dev,
                    sb.orig_m_dev,
                    sb.orig_n_dev,
                    sb.trans_dev,
                    sb.norm_row_dev,
                    sb.R,
                    sb.C,
                    BLOCK_V=64,
                    BLOCK_J=64,
                    num_warps=4,
                )
                _sb_normuon_vema_kernel[(sb.count,)](
                    sb.V_mean_flat,
                    sb.V_flat,
                    sb.Scale_flat,
                    sb.v_offs_dev,
                    sb.v_len_dev,
                    plan.cg_scalars_dev,
                    self.beta2,
                    self.normuon_eps,
                    BLOCK_V=1024,
                    num_warps=4,
                )

            _sb_unpack_apply_permat_kernel[(triton.cdiv(sb.R, 64), triton.cdiv(sb.C, 64), sb.count)](
                sb.p_ptrs_dev,
                sb.out_buf,
                scale_arg,
                sb.v_offs_dev,
                sb.orig_m_dev,
                sb.orig_n_dev,
                sb.trans_dev,
                sb.norm_row_dev,
                sb.scale_fac_dev,
                wd_mult_dev,
                plan.cg_scalars_dev,
                sb.R,
                sb.C,
                HAS_NORMUON=self.normuon,
                CAUTIOUS_WD=self.cautious_wd,
                BLOCK=64,
                num_warps=8,
            )

    def _step_superbucket_fallback(
        self,
        plan: _GroupPlan,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: Any,
        nesterov_alpha: float = 1.0,
        group_lr_wd: dict[int, tuple[float, float]] | None = None,
    ) -> None:
        """Exact PyTorch fallback honoring per-matrix `lr_mult` & `wd_mult` (wd_factor = 1 - wd_eff)."""
        sf = self._pack_safety_factor
        eps = self.eps
        beta2 = self.beta2
        eps_v = self.normuon_eps
        base_wd_eff = 1.0 - wd_factor
        cs = self._fused_clip_scale

        sb_active: list[list[bool]] = []
        with recorder.record("stats_ms"):
            for sb in plan.super_buckets:
                sb.X0_buf.zero_()
                act_list: list[bool] = []
                for idx_p, p in enumerate(sb.params):
                    g = p.grad
                    if g is None:
                        act_list.append(False)
                        continue
                    if g.is_sparse:
                        raise RuntimeError("UnifiedAuxConvNorMuonOptimizer does not support sparse grads")
                    act_list.append(True)
                    m_i, n_i = sb.orig_m[idx_p], sb.orig_n[idx_p]
                    off_m, mn_i = sb.m_offs[idx_p], sb.mn_list[idx_p]
                    g_f = param_as_2d(g.detach(), allow_conv2d=True, allow_conv3d=True, ref=p).to(
                        torch.float32
                    )
                    if cs is not None:
                        s = cs.to(device=g_f.device, dtype=torch.float32)
                        g_f = torch.where(s == 0.0, torch.zeros_like(g_f), g_f * s)
                    m_view = sb.M_flat[off_m : off_m + mn_i].view(m_i, n_i)
                    m_view.mul_(momentum).add_(g_f)
                    if nesterov:
                        u_i = (
                            g_f.add(m_view, alpha=momentum)
                            if nesterov_alpha == 1.0
                            else g_f.mul(nesterov_alpha).add_(m_view, alpha=momentum)
                        )
                    else:
                        u_i = m_view
                    norm_i = torch.linalg.vector_norm(u_i)
                    x_i = u_i / (norm_i * sf + eps)
                    if sb.transposed[idx_p]:
                        r_k, c_k = n_i, m_i
                        sb.X0_buf[idx_p, :r_k, :c_k].copy_(x_i.T)
                    else:
                        r_k, c_k = m_i, n_i
                        sb.X0_buf[idx_p, :r_k, :c_k].copy_(x_i)
                sb_active.append(act_list)

        with recorder.record("decomp_ms"):
            for sb, act_list in zip(plan.super_buckets, sb_active):
                if any(act_list):
                    self._run_ns_bucket(sb)  # type: ignore[arg-type]

        with recorder.record("apply_ms"):
            for sb, act_list in zip(plan.super_buckets, sb_active):
                if not any(act_list):
                    continue
                wd_mults = getattr(sb, "wd_mults", [1.0] * len(sb.params))
                for idx_p, (p, is_act) in enumerate(zip(sb.params, act_list)):
                    if not is_act:
                        continue
                    m_i, n_i = sb.orig_m[idx_p], sb.orig_n[idx_p]
                    tr_i = sb.transposed[idx_p]
                    r_k, c_k = (n_i, m_i) if tr_i else (m_i, n_i)
                    u_c = sb.out_buf[idx_p, :r_k, :c_k].to(torch.float32)
                    u_orig = u_c.T if tr_i else u_c

                    if self.normuon:
                        assert sb.V_flat is not None
                        sb.step_counts[idx_p] += 1
                        t_i = sb.step_counts[idx_p]
                        self.state[p]["step"] = t_i
                        nr_i = sb.norm_row_wise[idx_p]
                        off_v, vl_i = sb.v_offs[idx_p], sb.v_lens[idx_p]
                        v_buf_i = sb.V_flat[off_v : off_v + vl_i]
                        vm_i = u_orig.square().mean(dim=1 if nr_i else 0)
                        v_buf_i.lerp_(vm_i, 1.0 - beta2)
                        v_hat_i = v_buf_i / (1.0 - (beta2**t_i))
                        inv_rms_i = v_hat_i.clamp_min(eps_v).rsqrt()
                        orig_sq = vm_i.sum()
                        new_sq = (vm_i * (inv_rms_i * inv_rms_i)).sum()
                        ratio = torch.where(
                            orig_sq > 0.0,
                            torch.sqrt(orig_sq / new_sq.clamp_min(1e-30)),
                            torch.ones_like(orig_sq),
                        )
                        sc_i = inv_rms_i * ratio
                        u_orig = u_orig * (sc_i.unsqueeze(1) if nr_i else sc_i.unsqueeze(0))

                    eff_lr = lr * sb.scale_factors[idx_p]
                    wd_fac_k = 1.0 - wd_mults[idx_p] * base_wd_eff
                    p_2d = param_as_2d(p.data, allow_conv2d=True, allow_conv3d=True)
                    is_view = p_2d.data_ptr() == p.data.data_ptr()
                    if p.dtype == torch.float32 and is_view:
                        if wd_fac_k != 1.0:
                            if self.cautious_wd:
                                p_2d.mul_(torch.where((u_orig * p_2d) > 0.0, wd_fac_k, 1.0))
                            else:
                                p_2d.mul_(wd_fac_k)
                        p_2d.add_(u_orig, alpha=-eff_lr)
                    else:
                        p_f = p_2d.to(torch.float32)
                        if wd_fac_k != 1.0:
                            if self.cautious_wd:
                                p_f.mul_(torch.where((u_orig * p_f) > 0.0, wd_fac_k, 1.0))
                            else:
                                p_f.mul_(wd_fac_k)
                        p_f.add_(u_orig, alpha=-eff_lr)
                        if is_view:
                            p_2d.copy_(p_f)
                        else:
                            p.data.copy_(p_f.view_as(p.data))

    def _step_superbucket_group(
        self,
        plan: _GroupPlan,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: Any,
        nesterov_alpha: float = 1.0,
        group_lr_wd_eff: dict[int, tuple[float, float]] | None = None,
    ) -> None:
        """Override scalar packing so `cg_scalars_dev[1]` carries `base_wd_eff = 1.0 - wd_factor`."""
        all_grads = [p.grad for p in plan.all_params]
        if all(g is None for g in all_grads):
            return
        all_present = all(g is not None for g in all_grads)

        cs = self._fused_clip_scale
        cs_ok = (cs is None) or (
            plan.cg_scalars_dev is not None and cs.device == plan.cg_scalars_dev.device
        )
        has_scalar_src = (
            getattr(plan, "cg_scalar_ring", None) is not None or plan.cg_scalars_cpu is not None
        )
        can_triton = (
            all_present
            and self.use_triton
            and _HAS_TRITON
            and plan.is_single_cuda_device
            and not self.cautious
            and plan.cg_scalars_dev is not None
            and has_scalar_src
            and cs_ok
            and all(
                p.dtype == torch.float32
                and g is not None
                and g.dtype == torch.float32
                and not g.is_sparse
                and same_flat_layout(p, g)
                for p, g in zip(plan.all_params, all_grads)
            )
        )
        if not can_triton:
            self._step_superbucket_fallback(
                plan, lr, wd_factor, momentum, nesterov, recorder, nesterov_alpha=nesterov_alpha
            )
            return

        s0 = plan.super_buckets[0].step_counts[0]
        uniform_step = (not self.normuon) or all(
            s == s0 for sb in plan.super_buckets for s in sb.step_counts
        )
        if not uniform_step:
            self._step_superbucket_fallback(
                plan, lr, wd_factor, momentum, nesterov, recorder, nesterov_alpha=nesterov_alpha
            )
            return

        next_step = s0 + 1
        if self.normuon:
            for sb in plan.super_buckets:
                for idx_p, p in enumerate(sb.params):
                    sb.step_counts[idx_p] = next_step
                    self.state[p]["step"] = next_step
            inv_bc2 = 1.0 / (1.0 - (self.beta2**next_step))
        else:
            inv_bc2 = 1.0

        # Store [base_lr, base_wd_eff, inv_bc2] so kernel computes `1.0 - wd_mult_k * base_wd_eff`!
        base_wd_eff = 1.0 - wd_factor
        assert plan.cg_scalars_dev is not None
        scalar_ring = getattr(plan, "cg_scalar_ring", None)
        if scalar_ring is not None:
            scalar_ring.copy_to_device((float(lr), float(base_wd_eff), float(inv_bc2)), plan.cg_scalars_dev)
        else:
            assert plan.cg_scalars_cpu is not None
            r_idx = plan.cg_ring_slot & 63
            plan.cg_ring_slot += 1
            slot = plan.cg_scalars_cpu[r_idx]
            slot[0] = float(lr)
            slot[1] = float(base_wd_eff)
            slot[2] = float(inv_bc2)
            plan.cg_scalars_dev.copy_(slot, non_blocking=plan.cg_scalars_cpu.is_pinned())

        all_p_ptrs: list[int] = []
        all_g_ptrs: list[int] = []
        for sb in plan.super_buckets:
            assert sb.p_ptrs_dev is not None and sb.g_ptrs_dev is not None
            cur_p = tuple(p.data_ptr() for p in sb.params)
            cur_g = tuple(p.grad.data_ptr() for p in sb.params if p.grad is not None)
            p_ring = getattr(sb, "p_ptr_ring", None)
            if p_ring is not None:
                if cur_p != sb.cached_p_ptrs:
                    p_ring.copy_to_device(cur_p, sb.p_ptrs_dev)
                    sb.cached_p_ptrs = cur_p
            else:
                sb.cached_p_ptrs = self._refresh_ptr_table(
                    cur_p, sb.cached_p_ptrs, sb.p_ptrs_dev, sb.p_ptrs_cpu
                )
            g_ring = getattr(sb, "g_ptr_ring", None)
            if g_ring is not None:
                if cur_g != sb.cached_g_ptrs:
                    g_ring.copy_to_device(cur_g, sb.g_ptrs_dev)
                    sb.cached_g_ptrs = cur_g
            else:
                sb.cached_g_ptrs = self._refresh_ptr_table(
                    cur_g, sb.cached_g_ptrs, sb.g_ptrs_dev, sb.g_ptrs_cpu
                )
            all_p_ptrs.extend(cur_p)
            all_g_ptrs.extend(cur_g)

        cs_ptr = int(cs.data_ptr()) if cs is not None else 0
        dev = plan.cg_scalars_dev.device
        cur_stream = torch.cuda.current_stream(device=dev)
        cur_stream_id = int(cur_stream.cuda_stream)
        cap_stream = None if cur_stream == torch.cuda.default_stream(device=dev) else cur_stream
        cur_key: tuple[Any, ...] = (
            tuple(all_p_ptrs),
            tuple(all_g_ptrs),
            cs_ptr,
            cur_stream_id,
            momentum,
            nesterov,
            nesterov_alpha,
            self.ns_steps,
            self.ns_precond,
            self.cautious_wd,
            self.profile_timings,
            bool(getattr(self, "fast_ns", False)),
            bool(torch.backends.cuda.matmul.allow_tf32),
        )

        warmed_streams: set[int] = getattr(plan, "_sb_warmed_streams", set())
        if self.use_cudagraph and plan.cg_warmup_done and cur_stream_id in warmed_streams:
            if not self.profile_timings:
                if plan.cg_graph is not None and plan.cg_key == cur_key:
                    plan.cg_graph.replay()
                    return
                if plan.cg_last_key == cur_key and plan.cg_capture_count < 4:
                    g_all = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_all, stream=cap_stream):
                        self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
                        self._launch_sb_decomp(plan)
                        self._launch_sb_apply(plan)
                    plan.cg_graph = g_all
                    plan.cg_phase_graphs = None
                    plan.cg_key = cur_key
                    plan.cg_capture_count += 1
                    g_all.replay()
                    return
            else:
                if plan.cg_phase_graphs is not None and plan.cg_key == cur_key:
                    g_st, g_dc, g_ap = plan.cg_phase_graphs
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return
                if plan.cg_last_key == cur_key and plan.cg_capture_count < 4:
                    g_st = torch.cuda.CUDAGraph()
                    g_dc = torch.cuda.CUDAGraph()
                    g_ap = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_st, stream=cap_stream):
                        self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
                    with torch.cuda.graph(g_dc, stream=cap_stream):
                        self._launch_sb_decomp(plan)
                    with torch.cuda.graph(g_ap, stream=cap_stream):
                        self._launch_sb_apply(plan)
                    plan.cg_graph = None
                    plan.cg_phase_graphs = (g_st, g_dc, g_ap)
                    plan.cg_key = cur_key
                    plan.cg_capture_count += 1
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return

        plan.cg_warmup_done = True
        warmed = getattr(plan, "_sb_warmed_streams", None)
        if warmed is None:
            warmed = set()
            plan._sb_warmed_streams = warmed
        warmed.add(cur_stream_id)
        plan.cg_last_key = cur_key
        with recorder.record("stats_ms"):
            self._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
        with recorder.record("decomp_ms"):
            self._launch_sb_decomp(plan)
        with recorder.record("apply_ms"):
            self._launch_sb_apply(plan)

    def ns_flop_stats(self) -> tuple[int, int]:
        """Return `(raw_ns_flops, padded_ns_flops)` per step across all param groups."""
        all_p = [p for g in self.param_groups for p in g["params"]]
        return compute_superbucket_ns_flops(all_p, self.max_padded_buckets, self.ns_steps)


def unify_normuon_param_groups(
    aux_conv_opt: NorMuonOptimizer,
    *,
    max_padded_buckets: int = 4,
    use_cudagraph: bool | None = None,
    clip_scale: torch.Tensor | None = None,
) -> UnifiedAuxConvNorMuonOptimizer:
    """Convert a multi-group `NorMuonOptimizer` (`aux_conv` + `aux_corr`) into a unified 1-group instance.

    Automatically derives exact per-matrix `lr_mult = g['base_lr'] / base0_lr` and
    `wd_mult = (g['weight_decay'] / base0_wd) * lr_mult` and transfers any existing momentum /
    second-moment state cleanly.
    """
    non_empty = [g for g in aux_conv_opt.param_groups if g["params"]]
    if not non_empty:
        raise ValueError("aux_conv_opt has no parameters")

    g0 = non_empty[0]
    base_lr = float(g0.get("base_lr", g0["lr"]))
    cur_lr = float(g0["lr"])
    ref_wd = next((float(g["weight_decay"]) for g in non_empty if float(g["weight_decay"]) > 0.0), 0.0)

    all_params: list[torch.nn.Parameter] = []
    lr_mults: dict[int, float] = {}
    wd_mults: dict[int, float] = {}

    for g in non_empty:
        g_base_lr = float(g.get("base_lr", g["lr"]))
        g_wd = float(g["weight_decay"])
        l_mult = (g_base_lr / base_lr) if base_lr > 0.0 else 1.0
        w_mult = ((g_wd / ref_wd) * l_mult) if ref_wd > 0.0 else 0.0
        for p in g["params"]:
            all_params.append(p)
            lr_mults[id(p)] = l_mult
            wd_mults[id(p)] = w_mult

    unified_group: dict[str, Any] = {
        "params": all_params,
        "lr": cur_lr,
        "base_lr": base_lr,
        "weight_decay": ref_wd,
        "momentum": float(g0.get("momentum", aux_conv_opt.momentum)),
        "nesterov": bool(g0.get("nesterov", aux_conv_opt.nesterov)),
        "nesterov_alpha": float(g0.get("nesterov_alpha", aux_conv_opt.nesterov_alpha)),
        "group_name": "aux_conv_normuon_unified",
        "is_aux": True,
    }
    eff_cg = aux_conv_opt.use_cudagraph if use_cudagraph is None else bool(use_cudagraph)
    eff_cs = clip_scale if clip_scale is not None else getattr(aux_conv_opt, "_fused_clip_scale", None)

    unified = UnifiedAuxConvNorMuonOptimizer(
        [unified_group],
        lr=cur_lr,
        param_lr_mults=lr_mults,
        param_wd_mults=wd_mults,
        clip_scale=eff_cs,
        momentum=aux_conv_opt.momentum,
        beta2=aux_conv_opt.beta2,
        nesterov=aux_conv_opt.nesterov,
        nesterov_alpha=aux_conv_opt.nesterov_alpha,
        weight_decay=ref_wd,
        ns_steps=aux_conv_opt.ns_steps,
        ns_mode=aux_conv_opt.ns_mode,
        ns_precond=aux_conv_opt.ns_precond,
        eps=aux_conv_opt.eps,
        normuon_eps=aux_conv_opt.normuon_eps,
        normuon_axis=aux_conv_opt.normuon_axis,
        cautious=aux_conv_opt.cautious,
        cautious_wd=aux_conv_opt.cautious_wd,
        adamc_wd=aux_conv_opt.adamc_wd,
        safety_factor=aux_conv_opt.safety_factor,
        scale_mode=aux_conv_opt.scale_mode,
        mup_gamma=aux_conv_opt.mup_gamma,
        mup_d_ref=aux_conv_opt.mup_d_ref,
        max_padded_buckets=int(max_padded_buckets),
        use_cudagraph=eff_cg,
        use_bf16_ns=aux_conv_opt.use_bf16_ns,
        use_triton=aux_conv_opt.use_triton,
        profile_timings=aux_conv_opt.profile_timings,
    )

    # Preserve upstream flags/bindings (e.g., fast_ns, _aux_conv_sharding, fused sendbuf, clip_scale)
    if hasattr(aux_conv_opt, "fast_ns"):
        unified.fast_ns = bool(aux_conv_opt.fast_ns)
    if hasattr(aux_conv_opt, "_aux_conv_sharding"):
        unified._aux_conv_sharding = getattr(aux_conv_opt, "_aux_conv_sharding")
    old_sb_sharding = getattr(aux_conv_opt, "_sendbuf_sharding", None)
    if old_sb_sharding is not None:
        old_sb_phase = str(getattr(aux_conv_opt, "_sendbuf_phase", "aux_conv"))
        if callable(getattr(unified, "set_fused_sendbuf", None)):
            unified.set_fused_sendbuf(old_sb_sharding, phase=old_sb_phase)
        else:
            unified._sendbuf_sharding = old_sb_sharding
            unified._sendbuf_phase = old_sb_phase
    if eff_cs is not None and callable(getattr(unified, "set_fused_clip_scale", None)):
        unified.set_fused_clip_scale(eff_cs)

    # Preserve any existing state if called after warmup
    for p in all_params:
        old_st = aux_conv_opt.state.get(p)
        if old_st:
            unified.state[p] = {
                k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in old_st.items()
            }

    return unified


def patch_hybrid_optimizer_unified_aux_conv(
    optimizer: Any,
    *,
    max_padded_buckets: int = 4,
    use_cudagraph: bool | None = None,
    clip_scale: torch.Tensor | None = None,
) -> UnifiedAuxConvNorMuonOptimizer | None:
    """Drop-in patcher replacing a `HybridOptimizer`'s multi-group `aux_conv_opt` with unified 1-group.

    Compatible with `hyb_norokls_normuon_v3`, `hyb_norokls_v3_1s`, `normuon_v3`, and any optimizer
    built via `build_hybrid_matrix_optimizer`. Updates `aux_opt.aux_conv_opt` (required by
    `_CompositeAuxOptimizer.step_with_sync`), `aux_opt.param_groups`, and `optimizer.param_groups`
    in-place so dual-stream aux execution and WSD `set_lr_scale` schedules work seamlessly.
    """
    aux_opt = getattr(optimizer, "aux_opt", None)
    if aux_opt is None:
        return None

    unified_opt: UnifiedAuxConvNorMuonOptimizer | None = None
    if isinstance(aux_opt, _CompositeAuxOptimizer):
        for idx, sub in enumerate(aux_opt.sub_optimizers):
            if isinstance(sub, NorMuonOptimizer) and not isinstance(
                sub, UnifiedAuxConvNorMuonOptimizer
            ):
                unified_opt = unify_normuon_param_groups(
                    sub,
                    max_padded_buckets=max_padded_buckets,
                    use_cudagraph=use_cudagraph,
                    clip_scale=clip_scale,
                )
                aux_opt.sub_optimizers[idx] = unified_opt
                for conv_attr in ("aux_conv_opt", "pre_aux_conv_opt", "post_aux_conv_opt"):
                    if getattr(aux_opt, conv_attr, None) is sub:
                        setattr(aux_opt, conv_attr, unified_opt)
                if getattr(optimizer, "aux_conv_opt", None) is sub:
                    optimizer.aux_conv_opt = unified_opt
            elif isinstance(sub, UnifiedAuxConvNorMuonOptimizer):
                # Idempotency guard: keep `aux_conv_opt` / `{pre,post}_aux_conv_opt` synchronized if already unified
                for conv_attr in ("aux_conv_opt", "pre_aux_conv_opt", "post_aux_conv_opt"):
                    cur_conv = getattr(aux_opt, conv_attr, None)
                    if cur_conv is not None and cur_conv is not sub and cur_conv not in aux_opt.sub_optimizers:
                        setattr(aux_opt, conv_attr, sub)
                cur_opt_conv = getattr(optimizer, "aux_conv_opt", None)
                if cur_opt_conv is not None and cur_opt_conv is not sub and cur_opt_conv not in aux_opt.sub_optimizers:
                    optimizer.aux_conv_opt = sub
        if unified_opt is not None:
            # #1184/#1187 (upstream bb0530a compat): `_CompositeAuxOptimizer.param_groups` is now a
            # dynamic read-only `@property` returning live child groups; only assign on legacy instances!
            aux_pg_prop = getattr(type(aux_opt), "param_groups", None)
            if isinstance(aux_pg_prop, property) and aux_pg_prop.fset is None:
                refresh_fn = getattr(aux_opt, "_refresh_param_groups", None)
                if callable(refresh_fn):
                    refresh_fn()
                for g in aux_opt.param_groups:
                    g.setdefault("base_lr", float(g["lr"]))
            else:
                aux_opt.param_groups = []
                for sub in aux_opt.sub_optimizers:
                    for g in sub.param_groups:
                        g.setdefault("base_lr", float(g["lr"]))
                        aux_opt.param_groups.append(g)
    elif isinstance(aux_opt, NorMuonOptimizer) and not isinstance(
        aux_opt, UnifiedAuxConvNorMuonOptimizer
    ):
        old_aux = aux_opt
        unified_opt = unify_normuon_param_groups(
            old_aux,
            max_padded_buckets=max_padded_buckets,
            use_cudagraph=use_cudagraph,
            clip_scale=clip_scale,
        )
        optimizer.aux_opt = unified_opt
        if getattr(optimizer, "aux_conv_opt", None) is old_aux:
            optimizer.aux_conv_opt = unified_opt

    if unified_opt is not None and hasattr(optimizer, "param_groups"):
        # Rebuild or refresh HybridOptimizer.param_groups cleanly (compat with bb0530a read-only @property!)
        opt_pg_prop = getattr(type(optimizer), "param_groups", None)
        if isinstance(opt_pg_prop, property) and opt_pg_prop.fset is None:
            refresh_fn = getattr(optimizer, "_refresh_param_groups", None)
            if callable(refresh_fn):
                refresh_fn()
            for g in optimizer.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
        else:
            rebuilt: list[dict[str, Any]] = []
            mat_opt = getattr(optimizer, "matrix_opt", None)
            if mat_opt is not None:
                for g in mat_opt.param_groups:
                    g.setdefault("base_lr", float(g["lr"]))
                    rebuilt.append(g)
            cur_aux = getattr(optimizer, "aux_opt", None)
            if cur_aux is not None:
                for g in cur_aux.param_groups:
                    g.setdefault("base_lr", float(g["lr"]))
                    rebuilt.append(g)
            optimizer.param_groups = rebuilt

    return unified_opt


__all__ = [
    "UnifiedAuxConvNorMuonOptimizer",
    "compute_superbucket_ns_flops",
    "unify_normuon_param_groups",
    "patch_hybrid_optimizer_unified_aux_conv",
]
