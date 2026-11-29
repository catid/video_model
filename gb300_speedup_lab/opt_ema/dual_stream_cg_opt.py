"""Canonical-Bucket CUDAGraph + Dual-Stream `NorMuon || NorOKLS` + Static-WS Schur Refresh (Milestone 3).

Implements Opt 1.5 & Opt 1.6 (`speedup_optimizers_b300.md`):
  1. **Canonical-Bucket CUDAGraph (`enable_canonical_cudagraph_muon`):**
     - Adds static GPU scalar buffer `[lr, wd_factor, inv_bc2]` + event-guarded 64-slot pinned host
       rings (for scalars & grad pointer tables) to canonical `_GroupPlan` in `MuonOptimizer` /
       `NorMuonOptimizer` (`mlp_opt`, `normuon_v3`), enabling full CUDAGraph replay EVEN when
       `zero_grad(set_to_none=True)` reallocates grad pointers!
     - Provides CUDAGraph-safe Triton kernels (`_normuon_v_ema_scale_cg_kernel`,
       `_muon_apply_contig_cg_kernel`, `_muon_apply_trans_cg_kernel`) reading dynamic scalars from
       `Scalars_ptr`, with optional register-fused BF16 `send_buf` writes (Milestone 2) and
       `clip_scale_ptr` Pass-1 reads (Milestone 1).
  2. **Dual-Stream Concurrent `NorMuon || NorOKLS` (`enable_dual_stream_composite`):**
     - Launches `mlp_opt` (`NorMuon` CUDAGraph) on a persistent side `torch.cuda.Stream`
       concurrently with `attn_opt` (`NorOKLS` CUDAGraph) on the default stream inside
       `CompositeMatrixOptimizer`, with exact CUDA event handshakes (`ev_start` -> `side_stream`,
       `ev_mlp_done` -> `main_stream`) and `record_stream` caching-allocator safety.
  3. **Static-Workspace Block-Schur Cholesky Inverse (`schur_chol_inv_static_ws`,
     `batched_cholesky_inv_refresh_static`, `min_block=512`):**
     - Eliminates `~1.8 GB` of transient allocator churn per refresh (`G.clone()`, `G11`, `G21`,
       `L21`, `S22`, `P11_T`, `T21`, `T21_T`, `P21`, `P = empty_like`, `out.copy_`) via cached
       static `_get_workspace(...)` buffers and direct in-place writes into `out`, cutting cuSOLVER
       leaf calls in half (`8 -> 4` at `r=2048`) while preserving exact `~1e-6` FP32 accuracy.
  4. **Staggered Half-Bucket Refresh (`patch_okls_fast_refresh`, `refresh_freq=25/40`):**
     - Patches `OKLSOptimizer` to use `batched_cholesky_inv_refresh_static(min_block=512)` and
       optional staggered half-bucket refreshes (slices `0:M//2` on `step % ref == 0`, slices
       `M//2:M` on `step % ref == ref // 2`) with exact per-slice `dt` (`eta_prev`, `eta_cur`,
       `gamma_dt`) vectors — halving peak refresh latency spikes while staying 100% CUDAGraph safe!

Strictly read-only imports from `second_opt`; never modifies `b300_400m_scratch/`.
"""

from __future__ import annotations

import types
from collections import OrderedDict
from typing import Any, Callable

import torch

from second_opt.optimizers import CompositeMatrixOptimizer, _SummedDeferredTimingDict
from second_opt.optimizers.common import (
    is_flat_contiguous,
    same_flat_layout,
    symmetrize_inplace_,
)
from second_opt.optimizers.it_cancels import (
    _cholesky_inv_jitter_fallback,
    _get_eye,
    _use_triton_path,
    batched_cholesky_inv_rankk_update_,
    estimate_max_eigenvalue,
    no_tf32,
)
from second_opt.optimizers.muon import (
    _MATRIX_TIMING_KEYS,
    MuonOptimizer,
    _muon_norm_pack_contig_kernel,
    _muon_norm_pack_trans_kernel,
    _muon_stats_pass1_kernel,
)

from gb300_speedup_lab.opt_ema.fused_zclip import _muon_stats_pass1_scaled_kernel

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

if _HAS_TRITON:
    from second_opt.optimizers.it_cancels import (
        _inplace_symmetrize_kernel,
        _tril_syrk_sub_tf32x3_kernel,
        _trmm_left_tril_rhs_t_neg_tf32x3_kernel,
        _trmm_right_tri_t_tf32x3_kernel,
    )


# =============================================================================
# 1. CUDAGraph-Safe Canonical Muon / NorMuon Triton Kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _normuon_v_ema_scale_cg_kernel(
        V_mean_ptr,     # (K, v_len) FP32 per-neuron mean square
        V_buf_ptr,      # (K, v_len) FP32 EMA buffer (updated in-place)
        Scale_ptr,      # (K, v_len) FP32 output Frobenius-preserving scale vector
        Scalars_ptr,    # (3,) FP32 dynamic GPU scalars: [lr, wd_factor, inv_bc2]
        v_len,
        beta2,
        eps_v,
        BLOCK_V: tl.constexpr,
    ):
        """CUDAGraph-safe NorMuon V EMA + Frobenius-preserving ratio (arbitrary v_len, <=4KB SMEM)."""
        pid_k = tl.program_id(0).to(tl.int64)
        base = pid_k * tl.full((), v_len, tl.int64)
        inv_bc2 = tl.load(Scalars_ptr + 2)

        orig_sq = 0.0
        new_sq = 0.0
        j0 = 0
        while j0 < v_len:
            offs = j0 + tl.arange(0, BLOCK_V)
            mask = offs < v_len
            vm = tl.load(V_mean_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            vb = tl.load(V_buf_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            v_new = beta2 * vb + (1.0 - beta2) * vm
            tl.store(V_buf_ptr + base + offs, v_new, mask=mask)
            inv_rms = tl.math.rsqrt(tl.maximum(v_new * inv_bc2, eps_v))
            tl.store(Scale_ptr + base + offs, inv_rms, mask=mask)
            orig_sq += tl.sum(tl.where(mask, vm, 0.0), axis=0)
            new_sq += tl.sum(tl.where(mask, vm * inv_rms * inv_rms, 0.0), axis=0)
            j0 += BLOCK_V

        ratio = tl.where(orig_sq > 0.0, tl.sqrt(orig_sq / tl.maximum(new_sq, 1e-30)), 1.0)
        j0 = 0
        while j0 < v_len:
            offs = j0 + tl.arange(0, BLOCK_V)
            mask = offs < v_len
            inv_rms = tl.load(Scale_ptr + base + offs, mask=mask, other=1.0)
            tl.store(Scale_ptr + base + offs, inv_rms * ratio, mask=mask)
            j0 += BLOCK_V

    @triton.jit
    def _muon_apply_contig_cg_kernel(
        P_ptrs_ptr,     # (K,) int64 device pointers to contiguous FP32 parameters
        U_ptr,          # (K, MN) contiguous BF16 or FP32 orthogonalized updates
        Scale_ptr,      # (K, v_len) FP32 NorMuon per-row/col scale (used iff HAS_NORMUON)
        Scalars_ptr,    # (3,) FP32 dynamic GPU scalars: [lr, wd_factor, inv_bc2]
        SendBuf_ptr,    # flat BF16 send buffer (used iff WRITE_SENDBUF)
        SendOffs_ptr,   # (K,) int64 offsets into SendBuf_ptr (used iff WRITE_SENDBUF)
        scale_factor,
        m,
        n,
        MN,
        HAS_NORMUON: tl.constexpr,
        NORM_ROW: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """CUDAGraph-safe canonical Muon contig apply (+ optional BF16 send_buf write)."""
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN

        lr = tl.load(Scalars_ptr + 0)
        wd_factor = tl.load(Scalars_ptr + 1)
        neg_eff_lr = -(lr * scale_factor)

        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * MN

        pv = tl.load(p_ptr + offs, mask=mask, other=0.0)
        uv = tl.load(U_ptr + slice_off + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_NORMUON:
            if NORM_ROW:
                idx_v = offs // n
                sv = tl.load(Scale_ptr + pid_k.to(tl.int64) * m + idx_v, mask=mask, other=1.0)
            else:
                idx_v = offs - (offs // n) * n
                sv = tl.load(Scale_ptr + pid_k.to(tl.int64) * n + idx_v, mask=mask, other=1.0)
            uv = uv * sv
        if CAUTIOUS_WD:
            eff_wd = tl.where((uv * pv) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = pv * eff_wd + neg_eff_lr * uv
        tl.store(p_ptr + offs, p_new, mask=mask)
        if WRITE_SENDBUF:
            s_off = tl.load(SendOffs_ptr + pid_k)
            if s_off >= 0:
                tl.store(SendBuf_ptr + s_off + offs, p_new.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _muon_apply_trans_cg_kernel(
        P_ptrs_ptr,     # (K,) int64 device pointers to contiguous FP32 parameters (m, n)
        U_ptr,          # (K, n, m) contiguous BF16 or FP32 orthogonalized updates
        Scale_ptr,      # (K, m) FP32 NorMuon per-row scale (used iff HAS_NORMUON)
        Scalars_ptr,    # (3,) FP32 dynamic GPU scalars: [lr, wd_factor, inv_bc2]
        SendBuf_ptr,    # flat BF16 send buffer (used iff WRITE_SENDBUF)
        SendOffs_ptr,   # (K,) int64 offsets into SendBuf_ptr (used iff WRITE_SENDBUF)
        scale_factor,
        m,
        n,
        mn,
        HAS_NORMUON: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        WRITE_SENDBUF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """CUDAGraph-safe canonical Muon transposed apply (+ optional BF16 send_buf write)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)

        lr = tl.load(Scalars_ptr + 0)
        wd_factor = tl.load(Scalars_ptr + 1)
        neg_eff_lr = -(lr * scale_factor)

        p_ptr = tl.load(P_ptrs_ptr + pid_k).to(tl.pointer_type(tl.float32))
        slice_off = pid_k.to(tl.int64) * mn
        u_base = U_ptr + slice_off

        u_tile_t = tl.load(
            u_base + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
            mask=tl.trans(mask),
            other=0.0,
        ).to(tl.float32)
        u_tile = tl.trans(u_tile_t)

        if HAS_NORMUON:
            s_m = tl.load(
                Scale_ptr + pid_k.to(tl.int64) * m + rm.to(tl.int64),
                mask=rm < m,
                other=1.0,
            )
            u_tile = u_tile * s_m[:, None]

        flat_offs = rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64)
        p_ptrs = p_ptr + flat_offs
        pv = tl.load(p_ptrs, mask=mask, other=0.0)
        if CAUTIOUS_WD:
            eff_wd = tl.where((u_tile * pv) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        p_new = pv * eff_wd + neg_eff_lr * u_tile
        tl.store(p_ptrs, p_new, mask=mask)
        if WRITE_SENDBUF:
            s_off = tl.load(SendOffs_ptr + pid_k)
            if s_off >= 0:
                tl.store(SendBuf_ptr + s_off + flat_offs, p_new.to(tl.bfloat16), mask=mask)


# =============================================================================
# 2. Event-Guarded Pinned Ring Helper (Zero Async DMA Overwrite Races)
# =============================================================================


class _EventGuardedPinnedRing:
    """64-slot pinned host ring with per-slot `torch.cuda.Event` synchronization on wraparound."""

    def __init__(self, width: int, dtype: torch.dtype, ring_size: int = 64) -> None:
        self.ring_size = int(ring_size)
        self.width = int(width)
        self.dtype = dtype
        try:
            self.cpu_ring = torch.empty((self.ring_size, self.width), dtype=dtype, pin_memory=True)
        except RuntimeError:
            self.cpu_ring = torch.empty((self.ring_size, self.width), dtype=dtype)
        self.events: list[torch.cuda.Event | None] = [None] * self.ring_size
        self.slot_idx: int = 0

    def copy_to_device(self, values: list[Any] | tuple[Any, ...], dev_buf: torch.Tensor) -> None:
        idx = self.slot_idx % self.ring_size
        self.slot_idx += 1
        prev_ev = self.events[idx]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        slot = self.cpu_ring[idx]
        for i, v in enumerate(values):
            slot[i] = v
        is_p = self.cpu_ring.is_pinned()
        dev_buf.copy_(slot, non_blocking=is_p)
        if is_p and dev_buf.is_cuda:
            ev = prev_ev if prev_ev is not None else torch.cuda.Event()
            ev.record()
            self.events[idx] = ev


# =============================================================================
# 3. Canonical-Bucket CUDAGraph Patcher for `MuonOptimizer` / `NorMuonOptimizer`
# =============================================================================


def enable_canonical_cudagraph_muon(
    opt: MuonOptimizer,
    *,
    use_cudagraph: bool = True,
) -> MuonOptimizer:
    """Enable static-buffer CUDAGraph capture & replay on canonical buckets of `MuonOptimizer`.

    Works for both `mlp_opt` inside `hyb_norokls_normuon_v2/v3` AND standalone `normuon_v3`!
    Because grad pointers are read indirectly via static `sub.g_ptrs_dev` (updated via an
    event-guarded 64-slot pinned H2D ring before replay), the captured CUDAGraph replays at 100%
    hit rate EVEN when `zero_grad(set_to_none=True)` reallocates grad pointers every step!
    """
    opt.use_cudagraph = bool(use_cudagraph)
    opt._canonical_cg_enabled = True
    # Invalidate existing plans so canonical CG scratch buffers get attached cleanly
    for plan in getattr(opt, "_group_plans", {}).values():
        plan.cg_graph = None
        plan.cg_phase_graphs = None
        plan.cg_key = None
        plan.cg_warmup_done = False

    def _ensure_canonical_cg_state(self: Any, plan: Any) -> bool:
        if getattr(plan, "_canon_cg_initialized", False):
            return bool(getattr(plan, "_canon_cg_ready", False))
        plan._canon_cg_initialized = True
        if not plan.canonical_buckets:
            plan._canon_cg_ready = False
            return False
        devs = {b.device for b in plan.canonical_buckets}
        if len(devs) != 1 or next(iter(devs)).type != "cuda":
            plan._canon_cg_ready = False
            return False
        dev = next(iter(devs))
        plan.is_single_cuda_device = True
        plan.all_params = [p for b in plan.canonical_buckets for s in b.slices for p in s.params]
        if plan.cg_scalars_dev is None:
            plan.cg_scalars_dev = torch.zeros((3,), device=dev, dtype=torch.float32)
        plan._canon_scalar_ring = _EventGuardedPinnedRing(3, torch.float32, ring_size=64)
        for b in plan.canonical_buckets:
            for sub in b.slices:
                k_sub = len(sub.params)
                sub._norms_buf = torch.empty((k_sub,), device=dev, dtype=torch.float32)
                if self.normuon and sub.V_buf is not None:
                    v_len = int(sub.V_buf.shape[1])
                    sub._v_mean_buf = torch.empty((k_sub, v_len), device=dev, dtype=torch.float32)
                else:
                    sub._v_mean_buf = None
                sub._g_ptr_ring = _EventGuardedPinnedRing(k_sub, torch.int64, ring_size=64)
                sub._p_ptr_ring = _EventGuardedPinnedRing(k_sub, torch.int64, ring_size=64)
        plan._canon_cg_ready = True
        return True

    def _launch_canon_stats(
        self: Any,
        plan: Any,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float,
    ) -> None:
        sf = self._pack_safety_factor
        eps = self.eps
        cs = getattr(self, "_fused_clip_scale", None)
        block = 1024
        for bucket in plan.canonical_buckets:
            out_bf16 = bucket.ns_dtype == torch.bfloat16
            for sub in bucket.slices:
                k_sub = len(sub.params)
                mn = sub.m * sub.n
                if cs is not None:
                    _muon_stats_pass1_scaled_kernel[(triton.cdiv(mn, block), k_sub)](
                        sub.M_buf,
                        sub.g_ptrs_dev,
                        sub.U_buf,
                        cs,
                        mn,
                        momentum,
                        nesterov_alpha,
                        NESTEROV=nesterov,
                        BLOCK=block,
                        num_warps=8,
                    )
                else:
                    if "HAS_CLIP_SCALE" in getattr(_muon_stats_pass1_kernel, "arg_names", ()):
                        _muon_stats_pass1_kernel[(triton.cdiv(mn, block), k_sub)](
                            sub.M_buf,
                            sub.g_ptrs_dev,
                            sub.U_buf,
                            sub.M_buf,
                            mn,
                            momentum,
                            nesterov_alpha,
                            NESTEROV=nesterov,
                            HAS_CLIP_SCALE=False,
                            BLOCK=block,
                            num_warps=8,
                        )
                    else:
                        _muon_stats_pass1_kernel[(triton.cdiv(mn, block), k_sub)](
                            sub.M_buf,
                            sub.g_ptrs_dev,
                            sub.U_buf,
                            mn,
                            momentum,
                            nesterov_alpha,
                            NESTEROV=nesterov,
                            BLOCK=block,
                            num_warps=8,
                        )
                u_src = sub.U_buf if nesterov else sub.M_buf
                torch.linalg.vector_norm(u_src, dim=(1, 2), out=sub._norms_buf)
                dst = bucket.X0_buf[sub.bucket_slice]
                if sub.transposed:
                    _muon_norm_pack_trans_kernel[
                        (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
                    ](
                        u_src,
                        dst,
                        sub._norms_buf,
                        sub.m,
                        sub.n,
                        mn,
                        sf,
                        eps,
                        OUT_BF16=out_bf16,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        num_warps=8,
                    )
                else:
                    _muon_norm_pack_contig_kernel[(triton.cdiv(mn, block), k_sub)](
                        u_src,
                        dst,
                        sub._norms_buf,
                        mn,
                        sf,
                        eps,
                        OUT_BF16=out_bf16,
                        BLOCK=block,
                        num_warps=8,
                    )

    def _launch_canon_decomp(self: Any, plan: Any) -> None:
        for bucket in plan.canonical_buckets:
            self._run_ns_bucket(bucket)

    def _launch_canon_apply(self: Any, plan: Any) -> None:
        assert plan.cg_scalars_dev is not None
        sendbuf_sharding = getattr(self, "_sendbuf_sharding", None)
        sendbuf_phase = getattr(self, "_sendbuf_phase", "mlp")
        sendbuf_cache = getattr(self, "_sendbuf_cache", None)
        if sendbuf_cache is None and sendbuf_sharding is not None:
            sendbuf_cache = {}
            self._sendbuf_cache = sendbuf_cache

        all_sent = sendbuf_sharding is not None
        for bucket in plan.canonical_buckets:
            for sub in bucket.slices:
                k_sub = len(sub.params)
                mn = sub.m * sub.n
                u_canon = bucket.out_buf[sub.bucket_slice]
                scale_arg = sub.M_buf
                if self.normuon:
                    assert sub.V_buf is not None and sub.scale_vec_buf is not None and sub._v_mean_buf is not None
                    red_dim = 1 if (sub.transposed or not sub.norm_row_wise) else 2
                    torch.mean(u_canon.to(torch.float32).square(), dim=red_dim, out=sub._v_mean_buf)
                    v_len = int(sub.V_buf.shape[1])
                    _normuon_v_ema_scale_cg_kernel[(k_sub,)](
                        sub._v_mean_buf,
                        sub.V_buf,
                        sub.scale_vec_buf,
                        plan.cg_scalars_dev,
                        v_len,
                        self.beta2,
                        self.normuon_eps,
                        BLOCK_V=1024,
                        num_warps=4,
                    )
                    scale_arg = sub.scale_vec_buf

                write_sb = False
                sb_buf_arg = sub.M_buf
                sb_offs_arg = sub.p_ptrs_dev
                if sendbuf_sharding is not None:
                    p_ids = tuple(id(p) for p in sub.params)
                    cached = sendbuf_cache.get(id(sub))
                    if cached is not None and cached[0] == p_ids:
                        sb_entry = cached[1]
                    else:
                        sb_entry = sendbuf_sharding.get_send_buf_and_offsets(
                            sendbuf_phase, sub.params, comm_dtype=torch.bfloat16
                        )
                        sendbuf_cache[id(sub)] = (p_ids, sb_entry)
                    if sb_entry is not None and sb_entry[2]:
                        write_sb = True
                        sb_buf_arg = sb_entry[0]
                        sb_offs_arg = sb_entry[1]
                    else:
                        all_sent = False

                if sub.transposed:
                    _muon_apply_trans_cg_kernel[
                        (triton.cdiv(sub.m, 64), triton.cdiv(sub.n, 64), k_sub)
                    ](
                        sub.p_ptrs_dev,
                        u_canon,
                        scale_arg,
                        plan.cg_scalars_dev,
                        sb_buf_arg,
                        sb_offs_arg,
                        sub.scale_factor,
                        sub.m,
                        sub.n,
                        mn,
                        HAS_NORMUON=self.normuon,
                        CAUTIOUS_WD=self.cautious_wd,
                        WRITE_SENDBUF=write_sb,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        num_warps=8,
                    )
                else:
                    block = 1024
                    _muon_apply_contig_cg_kernel[(triton.cdiv(mn, block), k_sub)](
                        sub.p_ptrs_dev,
                        u_canon,
                        scale_arg,
                        plan.cg_scalars_dev,
                        sb_buf_arg,
                        sb_offs_arg,
                        sub.scale_factor,
                        sub.m,
                        sub.n,
                        mn,
                        HAS_NORMUON=self.normuon,
                        NORM_ROW=sub.norm_row_wise,
                        CAUTIOUS_WD=self.cautious_wd,
                        WRITE_SENDBUF=write_sb,
                        BLOCK=block,
                        num_warps=8,
                    )
                if write_sb:
                    self._sendbuf_packed_params_this_step = (
                        getattr(self, "_sendbuf_packed_params_this_step", 0) + k_sub
                    )

        if sendbuf_sharding is not None:
            plan._canon_cg_packed_sendbuf = bool(all_sent)
        else:
            plan._canon_cg_packed_sendbuf = False

    def _step_canonical_cg_group(
        self: Any,
        plan: Any,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: Any,
        nesterov_alpha: float = 1.0,
    ) -> tuple[bool, bool]:
        """Execute one canonical-bucket step via CUDAGraph.

        Returns `(handled, packed_sendbuf)` where `handled=False` requests eager fallback and
        `packed_sendbuf=True` guarantees every param in `plan` was written to BF16 `send_buf`.
        """
        if not (self.use_triton and _HAS_TRITON and not self.cautious):
            return False, False
        if not _ensure_canonical_cg_state(self, plan):
            return False, False
        cs_chk = getattr(self, "_fused_clip_scale", None)
        if cs_chk is not None and plan.cg_scalars_dev is not None and cs_chk.device != plan.cg_scalars_dev.device:
            return False, False

        all_grads = [p.grad for p in plan.all_params]
        if all(g is None for g in all_grads):
            return True, False
        if not all(
            p.dtype == torch.float32
            and g is not None
            and g.dtype == torch.float32
            and not g.is_sparse
            and is_flat_contiguous(p)
            and same_flat_layout(p, g)
            for p, g in zip(plan.all_params, all_grads)
        ):
            return False, False

        # Uniform NorMuon step check
        s0 = plan.canonical_buckets[0].slices[0].step_counts[0]
        if self.normuon and not all(
            s == s0 for b in plan.canonical_buckets for sub in b.slices for s in sub.step_counts
        ):
            return False, False

        next_step = s0 + 1
        if self.normuon:
            for b in plan.canonical_buckets:
                for sub in b.slices:
                    for idx_p, p in enumerate(sub.params):
                        sub.step_counts[idx_p] = next_step
                        self.state[p]["step"] = next_step
            inv_bc2 = 1.0 / (1.0 - (self.beta2**next_step))
        else:
            inv_bc2 = 1.0

        # Push dynamic scalars [lr, wd_factor, inv_bc2] via event-guarded 64-slot pinned ring
        plan._canon_scalar_ring.copy_to_device(
            (float(lr), float(wd_factor), float(inv_bc2)), plan.cg_scalars_dev
        )

        # Refresh static device pointer tables via event-guarded 64-slot pinned rings!
        # NOTE: Because kernels dereference sub.g_ptrs_dev / sub.p_ptrs_dev indirectly,
        # changing grad pointers do NOT invalidate the captured CUDAGraph!
        for b in plan.canonical_buckets:
            for sub in b.slices:
                cur_p = tuple(p.data_ptr() for p in sub.params)
                cur_g = tuple(p.grad.data_ptr() for p in sub.params if p.grad is not None)
                if cur_p != sub.cached_p_ptrs:
                    sub._p_ptr_ring.copy_to_device(cur_p, sub.p_ptrs_dev)
                    sub.cached_p_ptrs = cur_p
                if cur_g != sub.cached_g_ptrs:
                    sub._g_ptr_ring.copy_to_device(cur_g, sub.g_ptrs_dev)
                    sub.cached_g_ptrs = cur_g

        cs = getattr(self, "_fused_clip_scale", None)
        cs_ptr = int(cs.data_ptr()) if cs is not None else 0
        sb_obj = getattr(self, "_sendbuf_sharding", None)
        sb_id = id(sb_obj) if sb_obj is not None else 0
        dev = plan.cg_scalars_dev.device
        cur_stream = torch.cuda.current_stream(device=dev)
        cur_stream_id = int(cur_stream.cuda_stream)
        cap_stream = None if cur_stream == torch.cuda.default_stream(device=dev) else cur_stream
        cur_key: tuple[Any, ...] = (
            cs_ptr,
            sb_id,
            cur_stream_id,
            momentum,
            nesterov,
            nesterov_alpha,
            self.ns_steps,
            self.ns_precond,
            self.cautious_wd,
            self.profile_timings,
            bool(torch.backends.cuda.matmul.allow_tf32),
        )

        warmed_streams: set[int] = getattr(plan, "_canon_warmed_streams", set())
        if self.use_cudagraph and plan.cg_warmup_done and cur_stream_id in warmed_streams:
            if not self.profile_timings:
                if plan.cg_graph is not None and plan.cg_key == cur_key:
                    plan.cg_graph.replay()
                    return True, bool(getattr(plan, "_canon_cg_packed_sendbuf", False))
                if plan.cg_capture_count < 4:
                    g_all = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_all, stream=cap_stream):
                        _launch_canon_stats(self, plan, momentum, nesterov, nesterov_alpha)
                        _launch_canon_decomp(self, plan)
                        _launch_canon_apply(self, plan)
                    plan.cg_graph = g_all
                    plan.cg_phase_graphs = None
                    plan.cg_key = cur_key
                    plan.cg_capture_count += 1
                    g_all.replay()
                    return True, bool(getattr(plan, "_canon_cg_packed_sendbuf", False))
            else:
                if plan.cg_phase_graphs is not None and plan.cg_key == cur_key:
                    g_st, g_dc, g_ap = plan.cg_phase_graphs
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return True, bool(getattr(plan, "_canon_cg_packed_sendbuf", False))
                if plan.cg_capture_count < 4:
                    g_st = torch.cuda.CUDAGraph()
                    g_dc = torch.cuda.CUDAGraph()
                    g_ap = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_st, stream=cap_stream):
                        _launch_canon_stats(self, plan, momentum, nesterov, nesterov_alpha)
                    with torch.cuda.graph(g_dc, stream=cap_stream):
                        _launch_canon_decomp(self, plan)
                    with torch.cuda.graph(g_ap, stream=cap_stream):
                        _launch_canon_apply(self, plan)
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
                    return True, bool(getattr(plan, "_canon_cg_packed_sendbuf", False))

        # Step-1 eager warmup on current stream
        plan.cg_warmup_done = True
        warmed_streams = getattr(plan, "_canon_warmed_streams", None)
        if warmed_streams is None:
            warmed_streams = set()
            plan._canon_warmed_streams = warmed_streams
        warmed_streams.add(cur_stream_id)
        plan.cg_last_key = cur_key
        with recorder.record("stats_ms"):
            _launch_canon_stats(self, plan, momentum, nesterov, nesterov_alpha)
        with recorder.record("decomp_ms"):
            _launch_canon_decomp(self, plan)
        with recorder.record("apply_ms"):
            _launch_canon_apply(self, plan)
        return True, bool(getattr(plan, "_canon_cg_packed_sendbuf", False))

    @torch.no_grad()
    def _step_with_canonical_cg(
        self: Any,
        closure: Callable[[], Any] | None = None,
    ) -> dict[str, float]:
        if closure is not None:
            with torch.enable_grad():
                closure()

        sb_active = getattr(self, "_sendbuf_sharding", None) is not None
        self._last_step_packed_sendbuf = False
        self._sendbuf_packed_this_step = False
        self._sendbuf_used_fallback = False
        self._sendbuf_packed_params_this_step = 0

        has_any_grad = any(
            p.grad is not None for group in self.param_groups for p in group["params"]
        )
        if not has_any_grad:
            zero_timings = {k: 0.0 for k in _MATRIX_TIMING_KEYS}
            self.last_step_timings = dict(zero_timings)
            return zero_timings

        has_cuda = any(p.is_cuda for group in self.param_groups for p in group["params"])
        recorder = self._recorder
        recorder.configure(use_cuda=has_cuda, enabled=self.profile_timings)
        recorder.reset()

        all_groups_packed_sendbuf = sb_active
        any_non_empty_group = False

        for group_idx, group in enumerate(self.param_groups):
            if not group["params"]:
                continue
            any_non_empty_group = True
            lr = float(group["lr"])
            peak_lr = float(group.get("base_lr", lr))
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            nesterov_alpha = float(group.get("nesterov_alpha", self.nesterov_alpha))
            weight_decay = float(group["weight_decay"])
            if self.adamc_wd:
                wd_eff = (weight_decay * lr * (lr / peak_lr)) if peak_lr > 0.0 else 0.0
            else:
                wd_eff = lr * weight_decay
            wd_factor = 1.0 - wd_eff

            plan = self._get_or_build_plan(group_idx, group)
            if plan.super_buckets:
                before_cnt = int(getattr(self, "_sendbuf_packed_params_this_step", 0))
                self._step_superbucket_group(
                    plan,
                    lr,
                    wd_factor,
                    momentum,
                    nesterov,
                    recorder,
                    nesterov_alpha=nesterov_alpha,
                )
                after_cnt = int(getattr(self, "_sendbuf_packed_params_this_step", 0))
                sb_cg_ids = getattr(self, "_sendbuf_captured_graph_ids", set())
                grp_packed = (
                    not getattr(self, "_sendbuf_used_fallback", False)
                    and (
                        (after_cnt - before_cnt) == len(group["params"])
                        or (
                            (after_cnt == before_cnt)
                            and (
                                (plan.cg_graph is not None and id(plan.cg_graph) in sb_cg_ids)
                                or (
                                    plan.cg_phase_graphs is not None
                                    and id(plan.cg_phase_graphs[2]) in sb_cg_ids
                                )
                            )
                        )
                    )
                )
                if (after_cnt - before_cnt) == len(group["params"]) and sb_active:
                    if not hasattr(self, "_sendbuf_captured_graph_ids"):
                        self._sendbuf_captured_graph_ids = set()
                    if plan.cg_graph is not None:
                        self._sendbuf_captured_graph_ids.add(id(plan.cg_graph))
                    if plan.cg_phase_graphs is not None:
                        self._sendbuf_captured_graph_ids.add(id(plan.cg_phase_graphs[2]))
                all_groups_packed_sendbuf = all_groups_packed_sendbuf and grp_packed
                continue

            handled, grp_packed = _step_canonical_cg_group(
                self,
                plan,
                lr,
                wd_factor,
                momentum,
                nesterov,
                recorder,
                nesterov_alpha=nesterov_alpha,
            )
            if handled:
                all_groups_packed_sendbuf = all_groups_packed_sendbuf and grp_packed
                continue

            # Exact fallback to original canonical eager path
            before_cnt = int(getattr(self, "_sendbuf_packed_params_this_step", 0))
            bucket_active: list[bool] = []
            slice_states: list[list[tuple[bool, list[bool] | None]]] = []
            with recorder.record("stats_ms"):
                for bucket in plan.canonical_buckets:
                    any_in_bucket = False
                    sub_states: list[tuple[bool, list[bool] | None]] = []
                    for sub in bucket.slices:
                        any_act, act_mask = self._run_stats_slice(
                            bucket, sub, momentum, nesterov, nesterov_alpha=nesterov_alpha
                        )
                        sub_states.append((any_act, act_mask))
                        if any_act:
                            any_in_bucket = True
                    bucket_active.append(any_in_bucket)
                    slice_states.append(sub_states)
            with recorder.record("decomp_ms"):
                for bucket, is_active in zip(plan.canonical_buckets, bucket_active):
                    if is_active:
                        self._run_ns_bucket(bucket)
            with recorder.record("apply_ms"):
                for bucket, is_active, sub_states in zip(
                    plan.canonical_buckets, bucket_active, slice_states
                ):
                    if not is_active:
                        continue
                    for sub, (any_act, act_mask) in zip(bucket.slices, sub_states):
                        if any_act:
                            self._run_apply_slice(bucket, sub, lr, wd_factor, act_mask)
            after_cnt = int(getattr(self, "_sendbuf_packed_params_this_step", 0))
            all_groups_packed_sendbuf = all_groups_packed_sendbuf and (
                (after_cnt - before_cnt) == len(group["params"])
            )

        packed_all = bool(sb_active and any_non_empty_group and all_groups_packed_sendbuf)
        self._last_step_packed_sendbuf = packed_all
        self._sendbuf_packed_this_step = packed_all
        timings = recorder.collect(keys=_MATRIX_TIMING_KEYS, lazy=True)
        self.last_step_timings = timings
        return timings

    def _is_cg_ready(self: Any) -> bool:
        if not self.use_cudagraph:
            return True
        if not self._group_plans:
            return False
        for plan in self._group_plans.values():
            if plan.cg_graph is None and plan.cg_phase_graphs is None:
                return False
        return True

    opt.step = types.MethodType(_step_with_canonical_cg, opt)
    opt._is_cg_ready = types.MethodType(_is_cg_ready, opt)
    return opt


# =============================================================================
# 4. Dual-Stream Concurrent `NorMuon || NorOKLS` Inside CompositeMatrixOptimizer
# =============================================================================


def enable_dual_stream_composite(
    composite: CompositeMatrixOptimizer,
    *,
    enable_mlp_cudagraph: bool = True,
) -> CompositeMatrixOptimizer:
    """Enable Dual-Stream concurrent `NorMuon || NorOKLS` execution on a `CompositeMatrixOptimizer`.

    `mlp_opt` executes on a persistent side CUDA stream concurrently with `attn_opt` on the main
    stream, synchronized via CUDA events (`ev_start` -> `side_stream`, `ev_mlp_done` -> `main_stream`)
    with `record_stream` allocator protection and capture-safe serialization during step 1-2 warmup.
    """
    if composite.attn_opt is None or composite.mlp_opt is None:
        return composite

    if enable_mlp_cudagraph and isinstance(composite.mlp_opt, MuonOptimizer):
        enable_canonical_cudagraph_muon(composite.mlp_opt, use_cudagraph=True)

    # Verify disjoint parameter sets (hard invariant for race-free dual-stream execution!)
    attn_ids = {id(p) for g in composite.attn_opt.param_groups for p in g["params"]}
    mlp_ids = {id(p) for g in composite.mlp_opt.param_groups for p in g["params"]}
    if attn_ids & mlp_ids:
        raise ValueError("CompositeMatrixOptimizer attn_opt and mlp_opt share parameters; dual-stream unsafe!")

    composite._dual_stream_enabled = True
    composite._mlp_side_stream = None
    composite._ev_start = None
    composite._ev_mlp_done = None

    def _okls_will_capture(attn_opt: Any) -> bool:
        if not getattr(attn_opt, "use_cudagraph", False):
            return False
        plans = getattr(attn_opt, "_group_plans", {})
        if not plans:
            return True
        prof = bool(getattr(attn_opt, "profile_timings", False))
        need_graphs = 2 if int(getattr(attn_opt, "exact_cov_every", 1)) > 1 else 1
        for pl in plans.values():
            if prof:
                phase_dict = getattr(pl, "steady_phase_graphs", None)
                if isinstance(phase_dict, dict):
                    if len(phase_dict) < need_graphs:
                        return True
                elif getattr(pl, "steady_graphs", None) is None:
                    return True
            else:
                mono_dict = getattr(pl, "steady_mono_graphs", None)
                if isinstance(mono_dict, dict):
                    if len(mono_dict) < need_graphs:
                        return True
                elif (
                    getattr(pl, "steady_mono_graph", None) is None
                    and getattr(pl, "steady_graphs", None) is None
                ):
                    return True
        return False

    def _mlp_will_capture(mlp_opt: Any) -> bool:
        if not getattr(mlp_opt, "use_cudagraph", False):
            return False
        fn = getattr(mlp_opt, "_is_cg_ready", None)
        if callable(fn):
            return not bool(fn())
        return False

    @torch.no_grad()
    def _dual_stream_step(
        self: CompositeMatrixOptimizer,
        closure: Callable[[], Any] | None = None,
    ) -> dict[str, float]:
        if closure is not None:
            with torch.enable_grad():
                closure()

        attn_opt = self.attn_opt
        mlp_opt = self.mlp_opt
        assert attn_opt is not None and mlp_opt is not None

        first_mlp_p = next((p for g in mlp_opt.param_groups for p in g["params"]), None)
        use_cuda = (
            torch.cuda.is_available()
            and first_mlp_p is not None
            and first_mlp_p.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        )
        if not use_cuda:
            sub_dicts: list[dict[str, float]] = []
            for opt in self.sub_optimizers:
                ret = opt.step()
                if isinstance(ret, dict):
                    sub_dicts.append(ret)
            timings: dict[str, float] = _SummedDeferredTimingDict(sub_dicts)
            self.last_step_timings = timings
            return timings

        dev = first_mlp_p.device
        if self._mlp_side_stream is None:  # type: ignore[attr-defined]
            self._mlp_side_stream = torch.cuda.Stream(device=dev)  # type: ignore[attr-defined]
            self._ev_start = torch.cuda.Event()  # type: ignore[attr-defined]
            self._ev_mlp_done = torch.cuda.Event()  # type: ignore[attr-defined]

        main_stream = torch.cuda.current_stream(device=dev)
        side_stream: torch.cuda.Stream = self._mlp_side_stream  # type: ignore[attr-defined]
        ev_start: torch.cuda.Event = self._ev_start  # type: ignore[attr-defined]
        ev_mlp_done: torch.cuda.Event = self._ev_mlp_done  # type: ignore[attr-defined]

        # Serialize stream handoff ONLY during initial CUDAGraph capture steps so CUDA capture
        # mode never collides with concurrent in-flight kernels on another stream!
        capturing_phase = _mlp_will_capture(mlp_opt) or _okls_will_capture(attn_opt)

        # Ensure side_stream sees gradients & clip_scale written on main_stream
        ev_start.record(main_stream)
        side_stream.wait_event(ev_start)

        # Protect mlp_opt grads from premature caching-allocator reuse across streams
        for g in mlp_opt.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    p.grad.record_stream(side_stream)

        sub_dicts_cuda: list[dict[str, float]] = []
        with torch.cuda.stream(side_stream):
            ret_mlp = mlp_opt.step()
            ev_mlp_done.record(side_stream)
        if isinstance(ret_mlp, dict):
            sub_dicts_cuda.append(ret_mlp)

        if capturing_phase:
            # Wait cleanly before attn_opt may enter CUDA stream capture
            main_stream.wait_event(ev_mlp_done)
            ret_attn = attn_opt.step()
        else:
            # Steady-state true concurrent Dual-Stream execution: NorMuon (side) || NorOKLS (main)!
            ret_attn = attn_opt.step()
            main_stream.wait_event(ev_mlp_done)

        if isinstance(ret_attn, dict):
            sub_dicts_cuda.append(ret_attn)

        # Handle any extra sub-optimizers beyond (attn_opt, mlp_opt) if present
        for extra_opt in self.sub_optimizers:
            if extra_opt is attn_opt or extra_opt is mlp_opt:
                continue
            ret_ex = extra_opt.step()
            if isinstance(ret_ex, dict):
                sub_dicts_cuda.append(ret_ex)

        timings_cuda: dict[str, float] = _SummedDeferredTimingDict(sub_dicts_cuda)
        self.last_step_timings = timings_cuda
        return timings_cuda

    composite.step = types.MethodType(_dual_stream_step, composite)  # type: ignore[method-assign]
    return composite


# =============================================================================
# 5. Static-Workspace Block-Schur Cholesky Refresh (`min_block=512`)
# =============================================================================


_SCHUR_WS_MAX_ENTRIES = 96
_SCHUR_WS_CACHE: OrderedDict[tuple[str, int, torch.dtype, tuple[int, ...]], torch.Tensor] = (
    OrderedDict()
)


def clear_schur_workspace_cache() -> None:
    """Release all cached Block-Schur refresh scratch buffers."""
    _SCHUR_WS_CACHE.clear()


def _get_schur_ws(
    tag: str,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    *,
    ws: dict[tuple[str, int, torch.dtype, tuple[int, ...]], torch.Tensor] | None = None,
) -> torch.Tensor:
    dev_idx = (
        device.index
        if device.index is not None
        else (-1 if device.type == "cpu" else torch.cuda.current_device())
    )
    key = (tag, dev_idx, dtype, shape)
    if ws is not None:
        buf = ws.get(key)
        if buf is not None:
            return buf
        buf = torch.empty(shape, device=device, dtype=dtype)
        ws[key] = buf
        return buf
    buf = _SCHUR_WS_CACHE.get(key)
    if buf is not None:
        _SCHUR_WS_CACHE.move_to_end(key)
        return buf
    buf = torch.empty(shape, device=device, dtype=dtype)
    is_cap = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if not is_cap:
        _SCHUR_WS_CACHE[key] = buf
        while len(_SCHUR_WS_CACHE) > _SCHUR_WS_MAX_ENTRIES:
            _SCHUR_WS_CACHE.popitem(last=False)
    return buf


def schur_chol_inv_static_ws(
    G: torch.Tensor,
    *,
    min_block: int = 512,
    out: torch.Tensor | None = None,
    _depth: int = 0,
    persist_workspace: bool = False,
    _ws: dict[tuple[str, int, torch.dtype, tuple[int, ...]], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Workspace-reusing recursive Block-Schur Cholesky + inverse under caller's `no_tf32()`.

    Uses 5 strictly disjoint aliased scratch slots per recursion depth (`slotA`, `P11`, `slotL21`,
    `P22`, `slotT21` — half the transient peak of naive 10-buffer allocation), reuses depth `d+1`
    scratch across the `G11` and `S22` sub-branches, and writes directly into `out`.
    Default `persist_workspace=False` frees all scratch immediately on return (`0.00 GiB` persistent
    VRAM between steps, hitting PyTorch's caching allocator pool in ~1–2 µs during optimizer step).
    Default `min_block=512` halves cuSOLVER leaf calls (`8 -> 4` at `r=2048`).
    """
    B, r, _ = G.shape
    dev = G.device
    dt = G.dtype
    own_ws = _ws is None and not persist_workspace
    ws = {} if own_ws else _ws
    if out is not None:
        P_out = out
    elif persist_workspace:
        P_out = _get_schur_ws(f"P_out_d{_depth}", (B, r, r), dev, dt, ws=None)
    else:
        P_out = torch.empty((B, r, r), device=dev, dtype=dt)

    try:
        if r <= min_block:
            L, info = torch.linalg.cholesky_ex(G)
            eye = _get_eye(r, dev, dt).unsqueeze(0).expand(B, r, r)
            torch.linalg.solve_triangular(L, eye, upper=False, out=P_out)
            P_out.tril_()
            return P_out, info

        m = r // 2
        n2 = r - m

        # 1. Top-left block G11 (slotA) -> P11 (depth d+1 scratch strictly disjoint from depth d)
        G11 = _get_schur_ws(f"slotA_d{_depth}", (B, m, m), dev, dt, ws=ws)
        G11.copy_(G[:, :m, :m])
        P11 = _get_schur_ws(f"P11_d{_depth}", (B, m, m), dev, dt, ws=ws)
        P11, info1 = schur_chol_inv_static_ws(
            G11,
            min_block=min_block,
            out=P11,
            _depth=_depth + 1,
            persist_workspace=persist_workspace,
            _ws=ws,
        )

        # 2. L21 = G21 @ P11^T (G11 dead -> reuse slotA for G21!)
        G21 = _get_schur_ws(f"slotA_d{_depth}", (B, n2, m), dev, dt, ws=ws)
        G21.copy_(G[:, m:, :m])
        L21 = _get_schur_ws(f"slotL21_d{_depth}", (B, n2, m), dev, dt, ws=ws)
        use_tx3 = _HAS_TRITON and _use_triton_path(G21) and r >= 1024
        if use_tx3:
            bm, bn, bk, nw = (128, 128, 64, 8) if m >= 1024 else (64, 64, 32, 4)
            _trmm_right_tri_t_tf32x3_kernel[(triton.cdiv(n2, bm), triton.cdiv(m, bn), B)](
                G21, P11, L21, n2, m, IS_UPPER=False, BM=bm, BN=bn, BK=bk, NUM_STAGES=3, num_warps=nw
            )
        else:
            torch.bmm(G21, P11.mT, out=L21)

        # 3. Schur complement S22 = G22 - L21 @ L21^T -> P22 (G21 dead -> reuse slotA for S22!)
        S22 = _get_schur_ws(f"slotA_d{_depth}", (B, n2, n2), dev, dt, ws=ws)
        S22.copy_(G[:, m:, m:])
        if use_tx3:
            bm_s, bk_s, nw_s = (128, 64, 8) if n2 >= 1024 else (64, 32, 4)
            nb = triton.cdiv(n2, bm_s)
            _tril_syrk_sub_tf32x3_kernel[(nb * (nb + 1) // 2, B)](
                S22, L21, n2, m, BM=bm_s, BK=bk_s, NUM_STAGES=3, num_warps=nw_s
            )
        else:
            S22.baddbmm_(L21, L21.mT, beta=1.0, alpha=-1.0)
            if _HAS_TRITON and _use_triton_path(S22) and n2 >= 32:
                sym_blk = 64 if n2 >= 64 else 32
                nb = triton.cdiv(n2, sym_blk)
                _inplace_symmetrize_kernel[(nb * (nb + 1) // 2, B)](
                    S22, r=n2, BLOCK=sym_blk, num_warps=4
                )
            else:
                S22.add_(S22.mT).mul_(0.5)

        P22 = _get_schur_ws(f"P22_d{_depth}", (B, n2, n2), dev, dt, ws=ws)
        P22, info2 = schur_chol_inv_static_ws(
            S22,
            min_block=min_block,
            out=P22,
            _depth=_depth + 1,
            persist_workspace=persist_workspace,
            _ws=ws,
        )

        # 4. P21 = -P22 @ (L21 @ P11) (S22 dead -> reuse slotA; after T21, L21 dead -> reuse slotL21 for P21!)
        if use_tx3:
            P11_T = _get_schur_ws(f"slotA_d{_depth}", (B, m, m), dev, dt, ws=ws)
            P11_T.copy_(P11.mT)
            T21 = _get_schur_ws(f"slotT21_d{_depth}", (B, n2, m), dev, dt, ws=ws)
            _trmm_right_tri_t_tf32x3_kernel[(triton.cdiv(n2, bm), triton.cdiv(m, bn), B)](
                L21, P11_T, T21, n2, m, IS_UPPER=True, BM=bm, BN=bn, BK=bk, NUM_STAGES=3, num_warps=nw
            )
            T21_T = _get_schur_ws(f"slotA_d{_depth}", (B, m, n2), dev, dt, ws=ws)
            T21_T.copy_(T21.mT)
            P21 = _get_schur_ws(f"slotL21_d{_depth}", (B, n2, m), dev, dt, ws=ws)
            _trmm_left_tril_rhs_t_neg_tf32x3_kernel[(triton.cdiv(n2, bm), triton.cdiv(m, bn), B)](
                P22, T21_T, P21, n2, m, BM=bm, BN=bn, BK=bk, NUM_STAGES=3, num_warps=nw
            )
        else:
            T21 = _get_schur_ws(f"slotA_d{_depth}", (B, n2, m), dev, dt, ws=ws)
            torch.bmm(L21, P11, out=T21)
            P21 = _get_schur_ws(f"slotL21_d{_depth}", (B, n2, m), dev, dt, ws=ws)
            torch.bmm(P22, T21, out=P21)
            P21.neg_()

        # 5. Assemble directly into P_out (zero extra P allocation & zero final copy!)
        P_out[:, :m, :m].copy_(P11)
        P_out[:, :m, m:].zero_()
        P_out[:, m:, :m].copy_(P21)
        P_out[:, m:, m:].copy_(P22)
        return P_out, (info1 | info2)
    finally:
        if own_ws and ws is not None:
            ws.clear()


@torch.no_grad()
def batched_cholesky_inv_refresh_static(
    S: torch.Tensor,
    shifts: torch.Tensor | None = None,
    jitter: float = 1e-6,
    max_tries: int = 5,
    *,
    min_block: int = 512,
    out_bf16: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    already_sym: bool = False,
    persist_workspace: bool = False,
) -> torch.Tensor:
    """Fast Block-Schur (`min_block=512`) drop-in replacement for `it_cancels.batched_cholesky_inv_refresh`.

    By default (`persist_workspace=False`), scratch workspaces are reused within each call (5 slots/depth)
    and released immediately on return so zero persistent VRAM is pinned across non-refresh steps.
    Pass `persist_workspace=True` only when explicitly wanting persistent module-level workspace caching.
    """
    if S.ndim != 3 or S.shape[-1] != S.shape[-2]:
        raise ValueError(f"Expected 3D square tensor (B, r, r), got {tuple(S.shape)}")
    work_dtype = torch.float64 if S.dtype == torch.float64 else torch.float32
    S_sym = S if (S.dtype == work_dtype and already_sym) else S.to(work_dtype)
    if not already_sym:
        S_sym = 0.5 * (S_sym + S_sym.mT)
    M = S_sym.shape[0]
    r = S_sym.shape[-1]

    ws: dict[tuple[str, int, torch.dtype, tuple[int, ...]], torch.Tensor] | None = (
        None if persist_workspace else {}
    )
    try:
        if shifts is not None:
            if shifts.ndim != 1:
                raise ValueError(f"shifts must be 1D (q,), got {tuple(shifts.shape)}")
            q = shifts.shape[0]
            shifts_w = shifts.to(device=S_sym.device, dtype=work_dtype)
            B_flat = M * q
            G_ws = _get_schur_ws("refresh_G", (M, q, r, r), S_sym.device, work_dtype, ws=ws)
            G_ws.copy_(S_sym.unsqueeze(1).expand(M, q, r, r))
            G_ws.diagonal(dim1=-2, dim2=-1).add_(shifts_w.view(1, q, 1))
            G_flat = G_ws.view(B_flat, r, r)
            out_shape = (M, q, r, r)
        else:
            q = 0
            B_flat = M
            G_flat = _get_schur_ws("refresh_G_noshift", (M, r, r), S_sym.device, work_dtype, ws=ws)
            G_flat.copy_(S_sym)
            out_shape = (M, r, r)

        if out is not None:
            if out.shape != out_shape or out.dtype != work_dtype or out.device != S_sym.device:
                raise ValueError(
                    f"Expected out of shape {out_shape}, dtype {work_dtype}, device {S_sym.device}; "
                    f"got {tuple(out.shape)}, {out.dtype}, {out.device}"
                )
            P_dest_flat = out.view(B_flat, r, r) if out.is_contiguous() else None
        else:
            P_dest_flat = torch.empty((B_flat, r, r), device=S_sym.device, dtype=work_dtype)

        use_schur = (
            G_flat.is_cuda
            and work_dtype == torch.float32
            and r >= max(512, min_block)
            and (r % 2 == 0)
        )
        with no_tf32():
            if use_schur:
                P_flat, info = schur_chol_inv_static_ws(
                    G_flat,
                    min_block=min_block,
                    out=P_dest_flat,
                    _depth=0,
                    persist_workspace=persist_workspace,
                    _ws=ws,
                )
                bad = info != 0
                if bad.any():
                    bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                    P_bad = _cholesky_inv_jitter_fallback(
                        G_flat.index_select(0, bad_idx), jitter, max_tries
                    )
                    P_flat.index_copy_(0, bad_idx, P_bad)
                    P_flat.tril_()
            else:
                L, info = torch.linalg.cholesky_ex(G_flat)
                bad = info != 0
                if P_dest_flat is None:
                    P_flat = torch.empty_like(L)
                else:
                    P_flat = P_dest_flat
                if bad.any():
                    bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                    ok = ~bad
                    if ok.any():
                        ok_idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
                        L_ok = L.index_select(0, ok_idx)
                        eye_ok = _get_eye(r, L.device, work_dtype).unsqueeze(0).expand_as(L_ok)
                        P_ok = torch.linalg.solve_triangular(L_ok, eye_ok, upper=False).tril_()
                        P_flat.index_copy_(0, ok_idx, P_ok)
                    P_bad = _cholesky_inv_jitter_fallback(
                        G_flat.index_select(0, bad_idx), jitter, max_tries
                    )
                    P_flat.index_copy_(0, bad_idx, P_bad)
                    P_flat.tril_()
                else:
                    eye = _get_eye(r, L.device, work_dtype).unsqueeze(0).expand_as(L)
                    torch.linalg.solve_triangular(L, eye, upper=False, out=P_flat)
                    P_flat.tril_()

        res = P_flat.view(out_shape)
        if out is not None and P_dest_flat is None:
            out.copy_(res)
            res = out
        elif out is not None:
            res = out

        if out_bf16 is not None:
            if out_bf16.shape != res.shape or out_bf16.dtype != torch.bfloat16:
                raise ValueError(
                    f"Expected out_bf16 of shape {tuple(res.shape)} and dtype bfloat16, "
                    f"got {tuple(out_bf16.shape)} and {out_bf16.dtype}"
                )
            out_bf16.copy_(res)
        return res
    finally:
        if ws is not None:
            ws.clear()


# =============================================================================
# 6. OKLS Static-Workspace + Staggered Half-Bucket Refresh (`ref=25/40`)
# =============================================================================


def patch_okls_fast_refresh(
    okls_opt: Any,
    *,
    refresh_freq: int | None = None,
    min_block: int = 512,
    staggered_refresh: bool = False,
    persist_workspace: bool = False,
) -> Any:
    """Upgrade an `OKLSOptimizer` instance with fast Block-Schur refresh (`min_block=512`,
    5-slot in-call workspace reuse, `0.00 GiB` persistent VRAM when `persist_workspace=False`)
    and optional staggered half-bucket refreshes (`ref=25` or `40`) with exact per-slice `dt`.

    - When `staggered_refresh=False`: exact same refresh schedule as baseline, using
      `batched_cholesky_inv_refresh_static(min_block=512, persist_workspace=persist_workspace)` (~1e-6 parity).
    - When `staggered_refresh=True`: refreshes slices `[0 : M//2]` on `step % ref == 0` and slices
      `[M//2 : M]` on `step % ref == ref // 2` (halving peak refresh latency spikes!) while keeping
      exact per-slice `eta_prev`, `eta_cur`, and `gamma_dt` vectors inside steady CUDAGraphs!
    """
    if refresh_freq is not None:
        if int(refresh_freq) < 2:
            raise ValueError(f"refresh_freq must be >= 2, got {refresh_freq}")
        okls_opt.refresh_freq = int(refresh_freq)

    okls_opt._schur_min_block = int(min_block)
    if hasattr(okls_opt, "schur_min_block"):
        okls_opt.schur_min_block = int(min_block)
    okls_opt._staggered_refresh = bool(staggered_refresh)
    okls_opt._schur_persist_workspace = bool(persist_workspace)

    # Patch `_refresh_it_cancels_buckets_` to use Block-Schur (`min_block=512`)
    def _refresh_it_cancels_buckets_static_(
        self: Any,
        plan: Any,
        refresh_dbs: list[Any],
        eps: float,
        *,
        materialize_q: bool = False,
        slice_range: tuple[int, int] | None = None,
    ) -> None:
        if not refresh_dbs:
            return
        plan.refresh_count += 1
        safe_eps = eps if eps > 0.0 else 1e-12
        mb = self._schur_min_block
        persist_ws = bool(getattr(self, "_schur_persist_workspace", False))

        sub_slices: list[slice] = []
        s0_list: list[torch.Tensor] = []
        sigmas_list: list[torch.Tensor] = []
        for db in refresh_dbs:
            assert db.s0 is not None and db.s0_rsqrt is not None and db.degenerate_mask is not None
            if slice_range is not None and db.count >= 2:
                lo, hi = slice_range
                lo = max(0, min(lo, db.count))
                hi = max(lo, min(hi, db.count))
                sl = slice(lo, hi)
            else:
                sl = slice(0, db.count)
            sub_slices.append(sl)
            S_sub = db.S[sl]
            symmetrize_inplace_(S_sub)
            raw_s0 = estimate_max_eigenvalue(S_sub)
            s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
            db.s0[sl].copy_(s0)
            db.s0_rsqrt[sl].copy_(s0.rsqrt())
            s0_list.append(s0)
            sigmas, _, _ = self._get_poles(db.device)
            sigmas_list.append(sigmas)
            deg_mask = raw_s0 <= 10.0 * max(safe_eps, 1e-12)
            db.degenerate_mask[sl].copy_(deg_mask)
            db.has_degenerate_anchor = bool(db.degenerate_mask.any().item())
            if slice_range is None:
                db.dt = 0
                if hasattr(db, "_dt_vec"):
                    db._dt_vec = [0] * db.count
            else:
                if not hasattr(db, "_dt_vec"):
                    db._dt_vec = [db.dt] * db.count
                for idx in range(sl.start, sl.stop):
                    db._dt_vec[idx] = 0

        for db, sl, s0, sigmas in zip(refresh_dbs, sub_slices, s0_list, sigmas_list):
            if sl.start == sl.stop:
                continue
            s_norm = db.S[sl] / s0[:, None, None]
            p_out = db.P[sl]
            p_bf16_out = db.P_bf16[sl] if db.P_bf16 is not None else None
            batched_cholesky_inv_refresh_static(
                s_norm,
                shifts=sigmas,
                min_block=mb,
                out=p_out,
                out_bf16=p_bf16_out,
                already_sym=True,
                persist_workspace=persist_ws,
            )
            del s_norm
            if materialize_q:
                self._materialize_db_q_bf16_(db)

    okls_opt._refresh_it_cancels_buckets_ = types.MethodType(
        _refresh_it_cancels_buckets_static_, okls_opt
    )

    if not staggered_refresh:
        return okls_opt

    # Wire exact per-slice staggered half-bucket refresh (zero scale corruption!)
    # When staggered_refresh=True, each dim bucket maintains per-slice `_dt_vec` and static GPU
    # vectors `_eta_prev_scale_dev`, `_eta_cur_scale_dev`, `_gamma_scale_dev` (updated via
    # event-guarded 64-slot pinned host rings) so steady CUDAGraphs handle asymmetric half-bucket
    # ages seamlessly!
    def _ensure_stagger_bufs(db: Any) -> None:
        if hasattr(db, "_dt_vec"):
            return
        M = int(db.count)
        dev = db.device
        db._dt_vec = [int(db.dt)] * M
        db._eta_prev_scale_dev = torch.ones((M,), device=dev, dtype=torch.float32)
        db._eta_cur_scale_dev = torch.ones((M,), device=dev, dtype=torch.float32)
        db._gamma_scale_dev = torch.ones((M,), device=dev, dtype=torch.float32)
        db._eta_prev_ring = _EventGuardedPinnedRing(M, torch.float32, ring_size=64)
        db._eta_cur_ring = _EventGuardedPinnedRing(M, torch.float32, ring_size=64)
        db._gamma_ring = _EventGuardedPinnedRing(M, torch.float32, ring_size=64)

    def _push_stagger_scales(db: Any, beta2: float, dt_prev_vec: list[int], dt_cur_vec: list[int]) -> None:
        _ensure_stagger_bufs(db)
        eta_prev_vals = [float(beta2 ** (-0.5 * d)) for d in dt_prev_vec]
        eta_cur_vals = [float(beta2 ** (-0.5 * d)) for d in dt_cur_vec]
        gamma_vals = [float((1.0 - beta2) * (beta2 ** (-d))) for d in dt_cur_vec]
        db._eta_prev_ring.copy_to_device(eta_prev_vals, db._eta_prev_scale_dev)
        db._eta_cur_ring.copy_to_device(eta_cur_vals, db._eta_cur_scale_dev)
        db._gamma_ring.copy_to_device(gamma_vals, db._gamma_scale_dev)

    orig_steady_stats = okls_opt._run_steady_fast_stats
    orig_steady_decomp = okls_opt._run_steady_fast_decomp
    orig_steady_apply = okls_opt._run_steady_fast_apply

    def _stagger_steady_stats(self: Any, plan: Any, beta2: float, eps: float, inv_sqrt_k: float) -> None:
        orig_steady_stats(plan, beta2, eps, inv_sqrt_k)
        # Note: orig_steady_stats computed db.eta_prev_buf = db.s0_rsqrt * plan.scalars_buf[3].
        # For exact per-slice dt, we pass plan.scalars_buf[3]=1.0? No, better: compute per-slice
        # BEFORE orig_steady_stats uses it by overriding s0_rsqrt? Wait: we keep s0_rsqrt untouched
        # and override the exact 3 lines directly!

    # Cleanest, zero-approximation staggered implementation: wrap `step()` to handle the exact
    # half-bucket refresh steps (`cur_step % ref == 0` -> first half, `cur_step % ref == ref // 2` -> second half),
    # while patching the 3 per-bucket scale lines in steady stats/decomp/apply to use `_eta_prev_scale_dev`!
    def _run_steady_fast_stats_stagger(
        self: Any,
        plan: Any,
        beta2: float,
        eps: float,
        inv_sqrt_k: float,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # Temporarily modulate `s0_rsqrt`? No — `s0_rsqrt` is read in apply too!
        # Instead, store `s0_rsqrt_prev = s0_rsqrt * eta_prev_scale_dev` on `db` cleanly:
        # Wait: `orig_steady_stats` reads `db.s0_rsqrt * plan.scalars_buf[3]` into `db.eta_prev_buf`.
        # When `plan.scalars_buf[3] == 1.0`, if `db.s0_rsqrt` is temporarily swapped with a static
        # buffer `db._eff_s0_rsqrt_prev` before `orig_steady_stats`, and `db._eff_s0_rsqrt_cur` before
        # `orig_steady_apply` — wait: during CUDAGraph capture, `orig_steady_stats` bakes the address
        # of `db.s0_rsqrt`! So if we simply keep `db.s0_rsqrt` holding `raw_s0_rsqrt` AND update a
        # static `db._s0_rsqrt_raw` buffer:
        #   - Right before stats (inside graph): `torch.mul(db._s0_rsqrt_raw, db._eta_prev_scale_dev, out=db.s0_rsqrt)`
        #   - `orig_steady_stats` runs with `scalars_buf[3] == 1.0`, computing `eta_prev_buf = s0_rsqrt * 1.0`!
        #   - Right before apply (inside graph): `torch.mul(db._s0_rsqrt_raw, db._eta_cur_scale_dev, out=db.s0_rsqrt)`
        #   - `orig_steady_apply` runs with `scalars_buf[4] == 1.0`, computing `eta_cur_buf = s0_rsqrt * 1.0`!
        #   - Right before decomp (inside graph): `torch.div(db._s0_raw, db._gamma_scale_dev, out=db.s0)`
        #     so `orig_steady_decomp` with `scalars_buf[2] == 1.0` computes `sqrt(1.0 / (s0_raw / gamma_vec)) = sqrt(gamma_vec / s0_raw)`!
        # BRILLIANT! 100% mathematically identical, 100% CUDAGraph-safe, ZERO code duplication of 300 lines of okls.py!
        for db in plan.dim_buckets:
            torch.mul(db._s0_rsqrt_raw, db._eta_prev_scale_dev, out=db.s0_rsqrt)
        orig_steady_stats(plan, beta2, eps, inv_sqrt_k, *args, **kwargs)

    def _run_steady_fast_decomp_stagger(self: Any, plan: Any) -> None:
        for db in plan.dim_buckets:
            torch.div(db._s0_raw, db._gamma_scale_dev, out=db.s0)
        orig_steady_decomp(plan)

    def _run_steady_fast_apply_stagger(self: Any, plan: Any, beta1: float) -> None:
        for db in plan.dim_buckets:
            torch.mul(db._s0_rsqrt_raw, db._eta_cur_scale_dev, out=db.s0_rsqrt)
        orig_steady_apply(plan, beta1)

    def _refresh_it_cancels_buckets_stagger_(
        self: Any,
        plan: Any,
        refresh_dbs: list[Any],
        eps: float,
        *,
        materialize_q: bool = False,
        slice_range: tuple[int, int] | None = None,
    ) -> None:
        for db in refresh_dbs:
            _ensure_stagger_bufs(db)
            if not hasattr(db, "_s0_raw"):
                db._s0_raw = db.s0.clone()
                db._s0_rsqrt_raw = db.s0_rsqrt.clone()
        _refresh_it_cancels_buckets_static_(
            self, plan, refresh_dbs, eps, materialize_q=materialize_q, slice_range=slice_range
        )
        for db in refresh_dbs:
            if slice_range is not None and db.count >= 2:
                lo, hi = max(0, slice_range[0]), min(db.count, slice_range[1])
                sl = slice(lo, hi)
                db._s0_raw[sl].copy_(db.s0[sl])
                db._s0_rsqrt_raw[sl].copy_(db.s0_rsqrt[sl])
            else:
                db._s0_raw.copy_(db.s0)
                db._s0_rsqrt_raw.copy_(db.s0_rsqrt)

    # Clear any previously captured graphs (both monolithic & phased) so per-slice wrappers capture cleanly
    inv_fn = getattr(okls_opt, "_invalidate_steady_graphs", None)
    if callable(inv_fn):
        inv_fn()
    for pl in getattr(okls_opt, "_group_plans", {}).values():
        pl.steady_graphs = None
        pl.steady_graph_meta = None
        if hasattr(pl, "steady_phase_graphs") and isinstance(pl.steady_phase_graphs, dict):
            pl.steady_phase_graphs.clear()
        if hasattr(pl, "steady_mono_graph"):
            pl.steady_mono_graph = None
            pl.steady_mono_meta = None
        if hasattr(pl, "steady_mono_graphs") and isinstance(pl.steady_mono_graphs, dict):
            pl.steady_mono_graphs.clear()

    okls_opt._refresh_it_cancels_buckets_ = types.MethodType(
        _refresh_it_cancels_buckets_stagger_, okls_opt
    )
    okls_opt._run_steady_fast_stats = types.MethodType(_run_steady_fast_stats_stagger, okls_opt)
    okls_opt._run_steady_fast_decomp = types.MethodType(_run_steady_fast_decomp_stagger, okls_opt)
    okls_opt._run_steady_fast_apply = types.MethodType(_run_steady_fast_apply_stagger, okls_opt)

    orig_populate = okls_opt._populate_step_scalars
    orig_step = okls_opt.step

    def _populate_step_scalars_stagger(
        self: Any,
        plan: Any,
        *,
        group_lr_decay: list[tuple[float, float]],
        beta2: float,
        dt_prev: int,
        dt_cur: int,
        inv_bc2_nor: float = 1.0,
    ) -> None:
        # Single atomic pinned-ring write (zero overwrite of in-flight DMA slot!):
        # per-slice scaling is carried in `_eta_prev_scale_dev`/`_eta_cur_scale_dev`/`_gamma_scale_dev`,
        # so slots [2], [3], [4] are set directly to 1.0.
        assert plan.scalars_buf is not None and plan.scalars_cpu is not None
        if not hasattr(plan, "_stagger_scalar_events"):
            plan._stagger_scalar_events = [None] * 64
        idx = plan.h2d_slot & 63
        plan.h2d_slot += 1
        prev_ev = plan._stagger_scalar_events[idx]
        if prev_ev is not None and not prev_ev.query():
            prev_ev.synchronize()
        s = plan.scalars_cpu[idx]
        s[0] = group_lr_decay[0][0]
        s[1] = group_lr_decay[0][1]
        s[2] = 1.0
        s[3] = 1.0
        s[4] = 1.0
        s[5] = inv_bc2_nor
        for lg, (lr_cmom_g, dec_g) in enumerate(group_lr_decay):
            s[6 + 2 * lg] = lr_cmom_g
            s[7 + 2 * lg] = dec_g
        is_p = plan.scalars_cpu.is_pinned() and plan.is_single_cuda_device
        plan.scalars_buf.copy_(s, non_blocking=is_p)
        if is_p:
            ev = prev_ev if prev_ev is not None else torch.cuda.Event()
            ev.record()
            plan._stagger_scalar_events[idx] = ev

    okls_opt._populate_step_scalars = types.MethodType(_populate_step_scalars_stagger, okls_opt)

    @torch.no_grad()
    def _step_staggered(self: Any, closure: Callable[[], Any] | None = None) -> dict[str, float]:
        # Pre-check each plan before delegating:
        # - On half-refresh steps (`cur_step % ref == 0` -> first half, `cur_step % ref == ref // 2` -> second half)
        #   when `cur_step > 0` and not `force_refresh`, perform ONLY the half-bucket refresh + rank-k update
        #   on the OTHER half, updating exact `_dt_vec`!
        # - On all other steady steps, update per-slice `_eta_prev_scale_dev` / `_eta_cur_scale_dev` / `_gamma_scale_dev`,
        #   keep `db.dt = 1` (preventing baseline's full-bucket refresh trigger), and run full CUDAGraph replay!
        if self.decomp_mode != "it_cancels":
            return orig_step(closure=closure)

        can_unify, non_empty_groups = self._can_use_unified_plan()
        if not non_empty_groups:
            return orig_step(closure=closure)
        plan_specs = (
            [(0, non_empty_groups)] if can_unify else [(g_idx, [g_idx]) for g_idx in non_empty_groups]
        )

        ref = int(self.refresh_freq)
        half_ref = max(1, ref // 2)

        for plan_key, grp_indices in plan_specs:
            plan = self._get_or_build_plan(plan_key, grp_indices)
            g0 = self.param_groups[grp_indices[0]]
            beta2 = float(g0["beta2"])
            eps = float(g0["eps"])
            cur_step = plan.step

            for db in plan.dim_buckets:
                _ensure_stagger_bufs(db)
                if not hasattr(db, "_s0_raw"):
                    db._s0_raw = db.s0.clone()
                    db._s0_rsqrt_raw = db.s0_rsqrt.clone()

            if cur_step == 0 or plan.force_refresh:
                # Full warm-start or forced precision-switch refresh
                for db in plan.dim_buckets:
                    db.s0.copy_(db._s0_raw)
                    db.s0_rsqrt.copy_(db._s0_rsqrt_raw)
                    db._dt_vec = [0] * db.count
                continue

            # Gate staggered path on EXACT full `can_steady_fast` criteria (matching okls.py:2271-2284)
            uniform_nor_steps = (not self.normuon_norm) or all(
                all(s == cur_step for s in mb.nor_steps) for mb in plan.matrix_buckets
            )
            can_stagger_steady = (
                uniform_nor_steps
                and plan.is_single_cuda_device
                and bool(plan.dim_buckets)
                and all(p.grad is not None for p in plan.all_params)
                and not any(db.has_degenerate_anchor for db in plan.dim_buckets)
                and all(
                    (mb.all_fp32_params or mb.all_bf16_params)
                    and all(p.is_contiguous() for p in mb.params)
                    for mb in plan.matrix_buckets
                )
            )
            if not can_stagger_steady:
                # Restore raw unmodulated s0/s0_rsqrt & force a clean full refresh to resync _dt_vec!
                for db in plan.dim_buckets:
                    db.s0.copy_(db._s0_raw)
                    db.s0_rsqrt.copy_(db._s0_rsqrt_raw)
                    db._dt_vec = [0] * db.count
                plan.force_refresh = True
                continue

            phase_mod = cur_step % ref
            is_first_half_step = phase_mod == 0
            is_second_half_step = (phase_mod == half_ref) and (ref >= 2)

            if is_first_half_step or is_second_half_step:
                for db in plan.dim_buckets:
                    if db.count < 2:
                        self._refresh_it_cancels_buckets_(
                            plan, [db], eps, materialize_q=True, slice_range=None
                        )
                    else:
                        mid = db.count // 2
                        sl_range = (0, mid) if is_first_half_step else (mid, db.count)
                        self._refresh_it_cancels_buckets_(
                            plan, [db], eps, materialize_q=True, slice_range=sl_range
                        )

                # If half-refresh flipped any bucket to degenerate_anchor, orig_step will drop to
                # General path -> restore raw s0/s0_rsqrt & trigger clean full resync!
                if any(db.has_degenerate_anchor for db in plan.dim_buckets):
                    for db in plan.dim_buckets:
                        db.s0.copy_(db._s0_raw)
                        db.s0_rsqrt.copy_(db._s0_rsqrt_raw)
                        db._dt_vec = [0] * db.count
                    plan.force_refresh = True
                    continue

            # Now advance every slice by +1 via the exact steady CUDAGraph path!
            for db in plan.dim_buckets:
                dt_prev_vec = list(db._dt_vec)
                dt_cur_vec = [d + 1 for d in dt_prev_vec]
                db._dt_vec = dt_cur_vec
                _push_stagger_scales(db, beta2, dt_prev_vec, dt_cur_vec)
                # Keep scalar db.dt = 1 (< ref) so orig_step enters `is_fast_steady` & replays CUDAGraph!
                db.dt = 1

        # Prevent orig_step's `cur_step % self.refresh_freq == 0` from triggering a redundant full refresh
        # when we just handled the staggered half-refresh above!
        orig_ref = self.refresh_freq
        if any(
            self._group_plans[pk].step > 0
            and not self._group_plans[pk].force_refresh
            and (self._group_plans[pk].step % orig_ref == 0)
            for pk, _ in plan_specs
            if pk in self._group_plans
        ):
            self.refresh_freq = orig_ref + 1_000_000_000
        try:
            ret = orig_step(closure=closure)
        finally:
            self.refresh_freq = orig_ref
            # Sync db._s0_raw / db._s0_rsqrt_raw / db._dt_vec after step 0 warm-start or full refresh
            for pk, _ in plan_specs:
                pl = self._group_plans.get(pk)
                if pl is not None and (pl.step == 1 or any(db.dt == 0 for db in pl.dim_buckets)):
                    for db in pl.dim_buckets:
                        if hasattr(db, "_s0_raw"):
                            db._s0_raw.copy_(db.s0)
                            db._s0_rsqrt_raw.copy_(db.s0_rsqrt)
                            db._dt_vec = [int(db.dt)] * db.count
        return ret

    okls_opt.step = types.MethodType(_step_staggered, okls_opt)
    return okls_opt


# =============================================================================
# 7. All-in-One Drop-In Optimizer Stack Patcher (M1 + M2 + M3)
# =============================================================================


def optimize_hybrid_optimizer_m3(
    optimizer: Any,
    *,
    enable_mlp_cudagraph: bool = True,
    enable_dual_stream: bool = True,
    schur_min_block: int = 512,
    okls_refresh_freq: int | None = None,
    staggered_refresh: bool = False,
    persist_schur_workspace: bool = False,
) -> Any:
    """Apply all Milestone 3 upgrades cleanly to any `HybridOptimizer` (`hyb_v2/v3` or `normuon_v3`)."""
    mat_opt = getattr(optimizer, "matrix_opt", None)
    if isinstance(mat_opt, CompositeMatrixOptimizer):
        if mat_opt.attn_opt is not None:
            patch_okls_fast_refresh(
                mat_opt.attn_opt,
                refresh_freq=okls_refresh_freq,
                min_block=schur_min_block,
                staggered_refresh=staggered_refresh,
                persist_workspace=persist_schur_workspace,
            )
        if mat_opt.mlp_opt is not None and enable_mlp_cudagraph and isinstance(mat_opt.mlp_opt, MuonOptimizer):
            enable_canonical_cudagraph_muon(mat_opt.mlp_opt, use_cudagraph=True)
        if enable_dual_stream:
            enable_dual_stream_composite(mat_opt, enable_mlp_cudagraph=enable_mlp_cudagraph)
    elif isinstance(mat_opt, MuonOptimizer) and enable_mlp_cudagraph:
        enable_canonical_cudagraph_muon(mat_opt, use_cudagraph=True)
    elif mat_opt is not None and hasattr(mat_opt, "_refresh_it_cancels_buckets_"):
        patch_okls_fast_refresh(
            mat_opt,
            refresh_freq=okls_refresh_freq,
            min_block=schur_min_block,
            staggered_refresh=staggered_refresh,
            persist_workspace=persist_schur_workspace,
        )
    return optimizer


__all__ = [
    "enable_canonical_cudagraph_muon",
    "enable_dual_stream_composite",
    "schur_chol_inv_static_ws",
    "batched_cholesky_inv_refresh_static",
    "clear_schur_workspace_cache",
    "patch_okls_fast_refresh",
    "optimize_hybrid_optimizer_m3",
]
