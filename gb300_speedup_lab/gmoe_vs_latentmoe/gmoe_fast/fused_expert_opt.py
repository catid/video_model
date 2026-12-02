"""Blackwell sm_103 fused single-launch expert optimizer, zero-sync grad clipper, & multi-layer bias updater.

Attacks the 9.73 ms/step optimizer + clip + bias bottleneck on T128 (1.445B params) AND the 1.02B
Stage-2 Video CorrGDN2-128M optimizer bottleneck on 1x GB300 & 8x B300:

1. **``FusedClipNorm`` (2-kernel persistent 128-bit vectorized norm-sq -> device scalar ``clip_coef``):**
   - ZERO separate gradient-scaling HBM write pass (-11.56 GB HBM traffic on 1.445B params!).
   - ZERO host syncs (100% ``torch.cuda.CUDAGraph`` capturable under ``set_sync_debug_mode("error")``).
   - Fixed-order deterministic CTA-partial reduction -> exact ``clip_coef = min(1, max_norm / (norm + 1e-6))``,
     plus unconditional non-finite (``NaN``/``Inf``) step skip even when ``max_grad_norm <= 0``.
2. **``FusedExpertAdamW`` & ``FusedShardedExpertAdamW`` (single persistent vectorized 128-bit Triton launch):**
   - Processes ALL contiguous stacked ``[E, ...]`` expert tensors AND dense params in ONE persistent kernel launch
     via a flat static chunk descriptor table (``0 B`` spills on ``sm_103a``!).
   - **Mode A (Exact FP32 live params):** exact parity with ``torch.optim.AdamW(fused=True)`` + per-parameter
     step clocks + fused in-register ``clip_coef`` (eliminates the separate clip scale write pass!).
   - **Mode B (BF16 live params + FP32 master weights):** live model params & grads stay in BF16 (eliminating
     per-step FP32<->BF16 weight/grad casts AND halving ``wgrad`` & norm HBM traffic!), while updating exact FP32
     ``(master_p, m, v)`` + writing updated BF16 ``live_p`` in ONE single fused pass!
   - **Mode C (ZeRO-1 Sharded Experts for 8x B300):** allocates ``(master_p, m, v)`` ONLY for rank ``r``'s
     contiguous expert slice ``[e_start:e_end]`` (supporting both even and uneven ``E``), cutting optimizer
     state & step time by ``world_size`` (8x) while keeping replicated 3D ``router_w`` unsharded!
   - **CUDAGraph-Safe Step & LR Buffers:** per-param device ``_param_steps_buf`` + event-fenced pinned ``lr_buf``
     staging update cleanly without re-capturing the CUDA graph. Optional ``zero_grad_in_step`` zeros full grads!
3. **``FusedBiasUpdate`` (1-launch multi-layer loss-free bias updater):**
   - Updates ALL ``L`` MoE layers' FP32 ``route_bias`` (both ``sign`` DeepSeek-V3 and ``prop`` LongCat-Flash modes,
     optional ``bias_clip``) in ONE single Triton launch (~6 us vs 0.14 ms eager!), dynamically re-checking
     layer metadata and delegating non-FP32 / ``GMoE-FS`` / zero-expert layers cleanly to ``m.update_bias()``.
4. **``create_fast_video_optimizer``:**
   - Clean read-only integration hook composing ``gb300_frontier_archs.moe_video.expert_normuon`` parameter
     partitioning (or ``BatchedExpertNorMuon``) with ``FastVideoGroupedMoE`` layers.
"""
from __future__ import annotations

import contextlib
import gc
import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn


def _has_valid_cuda_ordinal(dev: torch.device | None) -> bool:
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = 0 if dev.index is None else int(dev.index)
    return 0 <= idx < int(torch.cuda.device_count())


def _cuda_device_ctx(dev: torch.device | None):
    if _has_valid_cuda_ordinal(dev):
        return torch.cuda.device(dev)
    return contextlib.nullcontext()

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_OPT_COMPILED_AUDIT: dict[Any, Any] = {}
CHUNK_ELEMS = 65_536
NORM_BLOCK = 4096
ADAMW_BLOCK = 1024
MAX_PERSISTENT_CTAS = 1024
MAX_ADAMW_CTAS = 4096


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _is_custom_pg(pg: Any) -> bool:
    """Return True iff ``pg`` is a Python simulator/mock PG rather than a C++ ``dist.ProcessGroup``."""
    if pg is None:
        return False
    if dist.is_available() and isinstance(pg, dist.ProcessGroup):
        return False
    return True


def _pg_world_size(pg: Any, fallback_ws: int = 1) -> int:
    """Infer effective multi-rank world size when an explicit ``process_group`` is supplied."""
    ws = max(1, int(fallback_ws))
    if pg is None:
        return ws
    if _is_custom_pg(pg):
        w_attr = getattr(pg, "world_size", None)
        if isinstance(w_attr, int) and w_attr > 0:
            return max(ws, int(w_attr))
        sz_fn = getattr(pg, "size", None)
        if callable(sz_fn):
            try:
                return max(ws, int(sz_fn()))
            except Exception:
                return ws
        return ws
    if dist.is_available() and dist.is_initialized():
        try:
            return max(ws, int(dist.get_world_size(pg)))
        except Exception:
            return ws
    return ws


def _is_pure_nccl_pg(pg: Any) -> bool:
    """Return True iff ``pg`` (or the default initialized PG when ``pg is None``) uses pure NCCL."""
    if _is_custom_pg(pg):
        be = str(getattr(pg, "backend", "") or "").lower()
        return ("nccl" in be) and ("cpu:" not in be) and ("gloo" not in be)
    if dist.is_available() and dist.is_initialized():
        try:
            be = str(dist.get_backend(pg)).lower()
            return ("nccl" in be) and ("cpu:" not in be) and ("gloo" not in be)
        except Exception:
            return False
    return False


def _is_reusable_bf16_shadow(p: nn.Parameter, sh: Any) -> bool:
    """Return True iff ``sh`` is a writable, non-inference, non-negated, non-aliasing BF16 shadow for ``p``."""
    if (
        not isinstance(sh, torch.Tensor)
        or sh.is_inference()
        or sh.requires_grad
        or sh.device != p.device
        or sh.dtype != torch.bfloat16
        or tuple(sh.shape) != tuple(p.shape)
        or not sh.is_contiguous()
        or sh.is_neg()
        or sh.is_conj()
    ):
        return False
    if p.numel() == 0:
        return sh is not p
    if _is_fake_tensor(p) or _is_fake_tensor(sh):
        return sh is not p
    return (
        sh.untyped_storage().data_ptr() != p.untyped_storage().data_ptr()
        and sh.untyped_storage()._cdata != p.untyped_storage()._cdata
    )


def _sync_elementwise_bf16_to_master_(master: torch.Tensor, cur_owned_bf16: torch.Tensor) -> None:
    """Overwrite ``master`` ONLY at elements whose live BF16 value diverged from ``master.to(bfloat16)``,
    preserving exact sub-BF16 FP32 precision on untouched elements/experts with 0 host syncs (#1901 P1-4a)."""
    if master.numel() == 0:
        return
    cur_c = cur_owned_bf16.detach()
    if cur_c.is_neg() or cur_c.is_conj():
        cur_c = cur_c.resolve_neg().resolve_conj()
    master_bf = master.to(torch.bfloat16)
    master.copy_(torch.where(cur_c == master_bf, master, cur_c.to(torch.float32)))


def _scale_grads_dedup_inplace(grads: Sequence[torch.Tensor], scale: float) -> None:
    """Scale ``grads`` in-place by ``scale`` while deduplicating shared/overlapping ``UntypedStorage`` (#1901 P1-4d)."""
    by_storage: dict[int, list[torch.Tensor]] = {}
    for gr in grads:
        if not isinstance(gr, torch.Tensor) or gr.numel() == 0:
            continue
        if _is_fake_tensor(gr):
            by_storage.setdefault(id(gr), []).append(gr)
            continue
        st = gr.untyped_storage()
        st_id = int(getattr(st, "_cdata", 0) or st.data_ptr() or id(st))
        by_storage.setdefault(st_id, []).append(gr)

    for grp in by_storage.values():
        if len(grp) == 1:
            grp[0].mul_(scale)
            continue
        by_dt: dict[tuple[torch.dtype, torch.device], list[torch.Tensor]] = {}
        for gr in grp:
            by_dt.setdefault((gr.dtype, gr.device), []).append(gr)
        for (dt, dev), sub in by_dt.items():
            if len(sub) == 1 or _is_fake_tensor(sub[0]):
                sub[0].mul_(scale)
                continue
            st = sub[0].untyped_storage()
            el_sz = sub[0].element_size()
            tot_elems = int(st.nbytes() // el_sz)
            if tot_elems <= 0:
                continue
            flat_st = torch.empty(0, dtype=dt, device=dev).set_(st, 0, (tot_elems,), (1,))
            all_contig = True
            intervals: list[tuple[int, int]] = []
            for gr in sub:
                if gr.is_contiguous():
                    s0 = int(gr.storage_offset())
                    intervals.append((s0, s0 + int(gr.numel())))
                else:
                    all_contig = False
                    break
            if all_contig:
                intervals.sort()
                merged: list[list[int]] = []
                for s0, s1 in intervals:
                    if not merged or s0 > merged[-1][1]:
                        merged.append([s0, s1])
                    elif s1 > merged[-1][1]:
                        merged[-1][1] = s1
                for ms, me in merged:
                    if me > ms:
                        flat_st[ms:me].mul_(scale)
            else:
                mask = torch.zeros(tot_elems, dtype=torch.bool, device=dev)
                for gr in sub:
                    mask.as_strided(tuple(gr.shape), tuple(gr.stride()), int(gr.storage_offset())).fill_(True)
                flat_st.masked_scatter_(mask, flat_st.masked_select(mask) * scale)


def _wait_work_handle(w: Any) -> None:
    """Wait on any ``Work`` handle or ``(work, ...)`` tuple returned by a custom/async collective."""
    if w is None:
        return
    wait_fn = getattr(w, "wait", None)
    if callable(wait_fn):
        wait_fn()
        return
    if isinstance(w, (tuple, list)):
        for item in w:
            item_wait = getattr(item, "wait", None)
            if callable(item_wait):
                item_wait()


def _sync_amp_grad_scaler_state(
    opt: Any,
    any_bad: torch.Tensor | bool,
    fallback_dev: torch.device | None,
    explicit_scaler: Any = None,
) -> None:
    """Propagate global multi-rank ``found_inf`` (and populate gradless ranks) into ``GradScaler`` state."""
    sc = explicit_scaler
    if sc is None:
        frame = inspect.currentframe()
        try:
            cur = frame.f_back if frame is not None else None
            depth = 0
            while cur is not None and depth < 6:
                cand = cur.f_locals.get("self")
                per_opt = getattr(cand, "_per_optimizer_states", None)
                if isinstance(per_opt, dict) and id(opt) in per_opt:
                    sc = cand
                    break
                cur = cur.f_back
                depth += 1
        finally:
            del frame
    if sc is None:
        return
    is_en = getattr(sc, "is_enabled", None)
    if callable(is_en) and not is_en():
        return
    per_opt = getattr(sc, "_per_optimizer_states", None)
    if not isinstance(per_opt, dict):
        return
    opt_st = per_opt.get(id(opt))
    if not isinstance(opt_st, dict):
        return
    fipd = opt_st.get("found_inf_per_device")
    if not isinstance(fipd, dict):
        return

    get_sc = getattr(sc, "_get_scale_async", None)
    sc_scale = get_sc() if callable(get_sc) else getattr(sc, "_scale", None)
    sc_dev = (
        sc_scale.device
        if isinstance(sc_scale, torch.Tensor)
        else (fallback_dev if fallback_dev is not None else torch.device("cpu"))
    )

    if isinstance(any_bad, torch.Tensor):
        bad_bool = any_bad.reshape(()).to(dtype=torch.bool)
        bad_0d = (
            bad_bool.to(dtype=torch.float32)
            if bad_bool.device == sc_dev
            else bad_bool.to(device=sc_dev, dtype=torch.float32, non_blocking=True)
        )
    else:
        bad_0d = torch.full((), 1.0 if bool(any_bad) else 0.0, device=sc_dev, dtype=torch.float32)

    if len(fipd) == 0:
        fipd[sc_dev] = bad_0d
    else:
        for d_k, t_fi in list(fipd.items()):
            if isinstance(t_fi, torch.Tensor):
                b_k = bad_0d if d_k == bad_0d.device else bad_0d.to(device=d_k, non_blocking=True)
                t_fi.copy_(torch.maximum(t_fi, b_k.reshape_as(t_fi)))


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, torch.Tensor) and val.dtype == torch.bool:
        return True
    dt = getattr(val, "dtype", None)
    return bool(dt is not None and getattr(dt, "kind", None) == "b")


class _PinnedSlotPool:
    """Event-fenced pinned-memory staging pool: NEVER mutates or frees an in-flight H2D buffer
    and NEVER triggers ``torch.cuda.set_sync_debug_mode("error")`` on back-to-back async updates."""

    def __init__(self, max_cached: int = 8) -> None:
        self._slots: list[tuple[Any, torch.cuda.Event]] = []
        self._inflight_overflow: list[tuple[Any, torch.cuda.Event]] = []
        self._max_cached = max_cached

    def acquire(self, factory: Callable[[], Any]) -> tuple[Any, torch.cuda.Event]:
        if self._inflight_overflow:
            self._inflight_overflow = [(b, e) for (b, e) in self._inflight_overflow if not e.query()]
        for buf, ev in self._slots:
            if ev.query():
                return buf, ev
        if len(self._slots) >= self._max_cached and torch.cuda.get_sync_debug_mode() == 0:
            buf, ev = self._slots.pop(0)
            ev.synchronize()
            self._slots.append((buf, ev))
            return buf, ev
        buf = factory()
        ev = torch.cuda.Event(enable_timing=False)
        if len(self._slots) < self._max_cached:
            self._slots.append((buf, ev))
        else:
            self._inflight_overflow.append((buf, ev))
        return buf, ev

    def clear(self) -> None:
        for buf, ev in self._slots:
            if not ev.query():
                self._inflight_overflow.append((buf, ev))
        self._slots.clear()


def _record_compiled(key: Any, ck: Any) -> None:
    if ck is not None and (not torch.cuda.is_available() or not torch.cuda.is_current_stream_capturing()):
        _OPT_COMPILED_AUDIT[key] = ck


def get_opt_compiled_kernels() -> dict[Any, Any]:
    return dict(_OPT_COMPILED_AUDIT)


def clear_opt_caches() -> None:
    _OPT_COMPILED_AUDIT.clear()


def expert_shard_range(num_experts: int, rank: int, world_size: int) -> tuple[int, int]:
    """Exact balanced contiguous expert slice ``[e_start, e_end)`` for ZeRO-1 sharding."""
    if world_size <= 0 or not (0 <= rank < world_size):
        raise ValueError(f"invalid rank={rank}, world_size={world_size}")
    e0 = (num_experts * rank) // world_size
    e1 = (num_experts * (rank + 1)) // world_size
    return e0, e1


# =============================================================================
# 1. Persistent Blackwell Triton Kernels (0 B spills, SMEM <= 99 KiB)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _grad_norm_chunk_sq_kernel(
        grad_ptrs_ptr,
        chunk_lens_ptr,
        is_bf16_ptr,
        is_sharded_ptr,
        rep_partials_ptr,
        exp_partials_ptr,
        n_chunks,
        inv_scale_addr,
        BLOCK: tl.constexpr,
    ):
        """Persistent vectorized 128-bit grad L2 norm^2 splitting replicated vs ZeRO-1 sharded chunks."""
        cta = tl.program_id(0)
        n_ctas = tl.num_programs(0)
        inv_s = 1.0
        inv_s_addr_64 = inv_scale_addr.to(tl.int64)
        if inv_s_addr_64 != 0:
            inv_s = tl.load(inv_s_addr_64.to(tl.pointer_type(tl.float32))).to(tl.float32)
        acc_rep = tl.zeros([1], dtype=tl.float32)
        acc_exp = tl.zeros([1], dtype=tl.float32)
        c = cta
        while c < n_chunks:
            g_addr = tl.load(grad_ptrs_ptr + c)
            clen = tl.load(chunk_lens_ptr + c)
            is_bf16 = tl.load(is_bf16_ptr + c)
            is_sh = tl.load(is_sharded_ptr + c)
            if g_addr != 0:
                chunk_sq = tl.zeros([1], dtype=tl.float32)
                if is_bf16 != 0:
                    g_bf_ptr = g_addr.to(tl.pointer_type(tl.bfloat16))
                    off = 0
                    while off < clen:
                        idx = off + tl.arange(0, BLOCK)
                        m = idx < clen
                        v = tl.load(g_bf_ptr + idx, mask=m, other=0.0).to(tl.float32) * inv_s
                        chunk_sq += tl.sum(v * v, axis=0)
                        off += BLOCK
                else:
                    g_fp_ptr = g_addr.to(tl.pointer_type(tl.float32))
                    off = 0
                    while off < clen:
                        idx = off + tl.arange(0, BLOCK)
                        m = idx < clen
                        v = tl.load(g_fp_ptr + idx, mask=m, other=0.0) * inv_s
                        chunk_sq += tl.sum(v * v, axis=0)
                        off += BLOCK
                if is_sh != 0:
                    acc_exp += chunk_sq
                else:
                    acc_rep += chunk_sq
            c += n_ctas
        tl.store(rep_partials_ptr + cta, tl.sum(acc_rep, axis=0))
        tl.store(exp_partials_ptr + cta, tl.sum(acc_exp, axis=0))

    @triton.jit
    def _reduce_sq_partials_kernel(
        rep_partials_ptr,
        exp_partials_ptr,
        rep_sq_out_ptr,
        exp_sq_out_ptr,
        n_partials,
        BLOCK_P: tl.constexpr,
    ):
        """Single-CTA deterministic reduction of replicated & sharded grad norm^2 partials."""
        offs = tl.arange(0, BLOCK_P)
        m = offs < n_partials
        r_vals = tl.load(rep_partials_ptr + offs, mask=m, other=0.0).to(tl.float32)
        e_vals = tl.load(exp_partials_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(rep_sq_out_ptr, tl.sum(r_vals, axis=0))
        tl.store(exp_sq_out_ptr, tl.sum(e_vals, axis=0))

    @triton.jit
    def _finalize_clip_coef_kernel(
        rep_sq_ptr,
        exp_sq_ptr,
        total_norm_ptr,
        clip_coef_ptr,
        step_ptr,
        max_norm,
        eps,
    ):
        """Combine (rep_sq + exp_sq) -> (total_norm, clip_coef), advancing step_buf ONLY if finite (#1223 P0 #4)."""
        sq = tl.load(rep_sq_ptr).to(tl.float32) + tl.load(exp_sq_ptr).to(tl.float32)
        norm = tl.sqrt(sq)
        tl.store(total_norm_ptr, norm)
        is_bad = (sq != sq) | (sq == float("inf")) | (norm != norm) | (norm == float("inf"))
        if max_norm > 0.0:
            raw = max_norm / (norm + eps)
            coef = tl.where(is_bad, 0.0, tl.minimum(raw, 1.0))
        else:
            coef = tl.where(is_bad, 0.0, 1.0)
        tl.store(clip_coef_ptr, coef)
        s = tl.load(step_ptr)
        tl.store(step_ptr, tl.where(coef > 0.0, s + 1, s))

    @triton.jit
    def _sanitize_clip_coef_kernel(ext_coef_ptr, out_coef_ptr, step_ptr):
        """Sanitize external_clip_coef (NaN / +-Inf / <= 0 -> 0.0) and advance global step_buf only if > 0."""
        c = tl.load(ext_coef_ptr).to(tl.float32)
        bad = (c != c) | (c == float("inf")) | (c == -float("inf")) | (c <= 0.0)
        coef = tl.where(bad, 0.0, c)
        tl.store(out_coef_ptr, coef)
        s = tl.load(step_ptr)
        tl.store(step_ptr, tl.where(coef > 0.0, s + 1, s))

    @triton.jit
    def _sanitize_ext_with_norm_kernel(
        ext_coef_ptr,
        rep_sq_ptr,
        exp_sq_ptr,
        out_coef_ptr,
        step_ptr,
    ):
        """Combine external_clip_coef with grad norm^2 finiteness check; advance step_buf only if both valid."""
        c = tl.load(ext_coef_ptr).to(tl.float32)
        sq = tl.load(rep_sq_ptr).to(tl.float32) + tl.load(exp_sq_ptr).to(tl.float32)
        bad_c = (c != c) | (c == float("inf")) | (c == -float("inf")) | (c <= 0.0)
        bad_sq = (sq != sq) | (sq == float("inf")) | (sq == -float("inf"))
        coef = tl.where(bad_c | bad_sq, 0.0, c)
        tl.store(out_coef_ptr, coef)
        s = tl.load(step_ptr)
        tl.store(step_ptr, tl.where(coef > 0.0, s + 1, s))

    @triton.jit
    def _advance_param_steps_kernel(
        param_steps_ptr,
        param_has_grad_ptr,
        chunk_pidx_ptr,
        chunk_steps_ptr,
        clip_coef_ptr,
        n_params,
        n_chunks,
        BLOCK: tl.constexpr,
    ):
        """1-CTA per-parameter Adam step clock: advances ONLY params with grad != None and clip_coef > 0.0."""
        coef = tl.load(clip_coef_ptr).to(tl.float32)
        do_step = (coef == coef) & (coef > 0.0) & (coef != float("inf"))
        # Phase 1: read-only on param_steps_ptr -> write per-chunk step counts
        c_off = 0
        while c_off < n_chunks:
            idx = c_off + tl.arange(0, BLOCK)
            m = idx < n_chunks
            pi = tl.load(chunk_pidx_ptr + idx, mask=m, other=0)
            s_old = tl.load(param_steps_ptr + pi, mask=m, other=0)
            hg = tl.load(param_has_grad_ptr + pi, mask=m, other=0)
            s_new = tl.where(do_step & (hg != 0), s_old + 1, s_old)
            tl.store(chunk_steps_ptr + idx, s_new, mask=m)
            c_off += BLOCK
        tl.debug_barrier()
        # Phase 2: update per-parameter step buffer in-place after all Phase 1 reads complete
        p_off = 0
        while p_off < n_params:
            idx = p_off + tl.arange(0, BLOCK)
            m = idx < n_params
            s_old = tl.load(param_steps_ptr + idx, mask=m, other=0)
            hg = tl.load(param_has_grad_ptr + idx, mask=m, other=0)
            s_new = tl.where(do_step & (hg != 0), s_old + 1, s_old)
            tl.store(param_steps_ptr + idx, s_new, mask=m)
            p_off += BLOCK

    @triton.jit
    def _step_inc_kernel(step_ptr, clip_coef_ptr, HAS_CLIP: tl.constexpr):
        s = tl.load(step_ptr)
        if HAS_CLIP:
            c = tl.load(clip_coef_ptr).to(tl.float32)
            valid = (c == c) & (c > 0.0) & (c != float("inf"))
            tl.store(step_ptr, tl.where(valid, s + 1, s))
        else:
            tl.store(step_ptr, s + 1)

    @triton.jit
    def _fused_adamw_chunk_kernel(
        master_ptrs_ptr,
        live_ptrs_ptr,
        grad_ptrs_ptr,
        m_ptrs_ptr,
        v_ptrs_ptr,
        chunk_lens_ptr,
        group_ids_ptr,
        flags_ptr,          # bit 0: grad is bf16, bit 1: live_p is bf16 param/shadow, bit 2: live_p is BF16 Parameter
        lr_buf_ptr,
        wd_buf_ptr,
        b1_buf_ptr,
        b2_buf_ptr,
        eps_buf_ptr,
        clip_coef_ptr,
        step_ptr,           # per-chunk int32 step buffer [n_chunks]
        n_chunks,
        sync_live_bf16,     # 1 during CUDAGraph capture to elementwise-sync live BF16 edits -> FP32 master, 0 eager
        HAS_CLIP: tl.constexpr,
        ZERO_GRAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-launch persistent Blackwell AdamW with per-param step, per-group HPs, & non-finite early skip."""
        cta = tl.program_id(0)
        n_ctas = tl.num_programs(0)
        if HAS_CLIP:
            clip_coef = tl.load(clip_coef_ptr).to(tl.float32)
        else:
            clip_coef = 1.0

        # #1223 P0 #4 / #1545 / #1901 P1-4e: On non-finite or <= 0 clip_coef, skip WD/momentum/weight update completely!
        if HAS_CLIP:
            bad_clip = (clip_coef != clip_coef) | (clip_coef == float("inf")) | (clip_coef <= 0.0)
            if bad_clip:
                if ZERO_GRAD or (sync_live_bf16 != 0):
                    c = cta
                    while c < n_chunks:
                        fl = tl.load(flags_ptr + c)
                        clen = tl.load(chunk_lens_ptr + c)
                        if (sync_live_bf16 != 0) & ((fl & 4) != 0):
                            p_addr_s = tl.load(master_ptrs_ptr + c)
                            lp_addr_s = tl.load(live_ptrs_ptr + c)
                            if (p_addr_s != 0) & (lp_addr_s != 0):
                                p_ptr_s = p_addr_s.to(tl.pointer_type(tl.float32))
                                lp_ptr_s = lp_addr_s.to(tl.pointer_type(tl.bfloat16))
                                off_s = 0
                                while off_s < clen:
                                    idx_s = off_s + tl.arange(0, BLOCK)
                                    m_s = idx_s < clen
                                    p_s = tl.load(p_ptr_s + idx_s, mask=m_s, other=0.0)
                                    pl_s = tl.load(lp_ptr_s + idx_s, mask=m_s, other=0.0).to(tl.float32)
                                    pmb_s = p_s.to(tl.bfloat16).to(tl.float32)
                                    tl.store(p_ptr_s + idx_s, tl.where(pl_s == pmb_s, p_s, pl_s), mask=m_s)
                                    off_s += BLOCK
                        if ZERO_GRAD:
                            g_addr = tl.load(grad_ptrs_ptr + c)
                            if g_addr != 0:
                                grad_bf16 = (fl & 1) != 0
                                off = 0
                                while off < clen:
                                    idx = off + tl.arange(0, BLOCK)
                                    mask = idx < clen
                                    if grad_bf16:
                                        gp_bf = g_addr.to(tl.pointer_type(tl.bfloat16))
                                        tl.store(gp_bf + idx, tl.zeros([BLOCK], dtype=tl.bfloat16), mask=mask)
                                    else:
                                        gp_fp = g_addr.to(tl.pointer_type(tl.float32))
                                        tl.store(gp_fp + idx, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)
                                    off += BLOCK
                        c += n_ctas
                return

        c = cta
        while c < n_chunks:
            g_addr = tl.load(grad_ptrs_ptr + c)
            if g_addr != 0:
                p_addr = tl.load(master_ptrs_ptr + c)
                lp_addr = tl.load(live_ptrs_ptr + c)
                m_addr = tl.load(m_ptrs_ptr + c)
                v_addr = tl.load(v_ptrs_ptr + c)
                clen = tl.load(chunk_lens_ptr + c)
                gid = tl.load(group_ids_ptr + c)
                fl = tl.load(flags_ptr + c)
                step_i = tl.load(step_ptr + c).to(tl.float32)
                grad_bf16 = (fl & 1) != 0
                live_bf16 = (fl & 2) != 0
                do_sync_live = (sync_live_bf16 != 0) & ((fl & 4) != 0)

                lr = tl.load(lr_buf_ptr + gid).to(tl.float32)
                wd = tl.load(wd_buf_ptr + gid).to(tl.float32)
                beta1 = tl.load(b1_buf_ptr + gid).to(tl.float32)
                beta2 = tl.load(b2_buf_ptr + gid).to(tl.float32)
                eps = tl.load(eps_buf_ptr + gid).to(tl.float32)

                bc1 = 1.0 - tl.exp(step_i * tl.log(beta1))
                bc2 = 1.0 - tl.exp(step_i * tl.log(beta2))
                wd_decay = 1.0 - lr * wd
                step_size = lr / bc1
                inv_sqrt_bc2 = tl.rsqrt(bc2)
                one_minus_b1 = 1.0 - beta1
                one_minus_b2 = 1.0 - beta2

                p_ptr = p_addr.to(tl.pointer_type(tl.float32))
                m_ptr = m_addr.to(tl.pointer_type(tl.float32))
                v_ptr = v_addr.to(tl.pointer_type(tl.float32))

                off = 0
                while off < clen:
                    idx = off + tl.arange(0, BLOCK)
                    mask = idx < clen
                    if grad_bf16:
                        gp_bf = g_addr.to(tl.pointer_type(tl.bfloat16))
                        g = tl.load(gp_bf + idx, mask=mask, other=0.0).to(tl.float32)
                        if ZERO_GRAD:
                            tl.store(gp_bf + idx, tl.zeros([BLOCK], dtype=tl.bfloat16), mask=mask)
                    else:
                        gp_fp = g_addr.to(tl.pointer_type(tl.float32))
                        g = tl.load(gp_fp + idx, mask=mask, other=0.0)
                        if ZERO_GRAD:
                            tl.store(gp_fp + idx, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)
                    g = g * clip_coef

                    p = tl.load(p_ptr + idx, mask=mask, other=0.0)
                    if do_sync_live:
                        lp_in = lp_addr.to(tl.pointer_type(tl.bfloat16))
                        pf_live = tl.load(lp_in + idx, mask=mask, other=0.0).to(tl.float32)
                        pf_mb = p.to(tl.bfloat16).to(tl.float32)
                        p = tl.where(pf_live == pf_mb, p, pf_live)
                    mv = tl.load(m_ptr + idx, mask=mask, other=0.0)
                    vv = tl.load(v_ptr + idx, mask=mask, other=0.0)

                    p = p * wd_decay
                    mv = beta1 * mv + one_minus_b1 * g
                    vv = beta2 * vv + one_minus_b2 * g * g
                    denom = tl.sqrt(vv) * inv_sqrt_bc2 + eps
                    p = p - step_size * (mv / denom)

                    tl.store(p_ptr + idx, p, mask=mask)
                    tl.store(m_ptr + idx, mv, mask=mask)
                    tl.store(v_ptr + idx, vv, mask=mask)
                    if live_bf16:
                        lp = lp_addr.to(tl.pointer_type(tl.bfloat16))
                        tl.store(lp + idx, p.to(tl.bfloat16), mask=mask)
                    off += BLOCK
            elif sync_live_bf16 != 0:
                fl_z = tl.load(flags_ptr + c)
                if (fl_z & 4) != 0:
                    p_addr_z = tl.load(master_ptrs_ptr + c)
                    lp_addr_z = tl.load(live_ptrs_ptr + c)
                    clen_z = tl.load(chunk_lens_ptr + c)
                    if (p_addr_z != 0) & (lp_addr_z != 0):
                        p_ptr_z = p_addr_z.to(tl.pointer_type(tl.float32))
                        lp_ptr_z = lp_addr_z.to(tl.pointer_type(tl.bfloat16))
                        off_z = 0
                        while off_z < clen_z:
                            idx_z = off_z + tl.arange(0, BLOCK)
                            m_z = idx_z < clen_z
                            p_z = tl.load(p_ptr_z + idx_z, mask=m_z, other=0.0)
                            pl_z = tl.load(lp_ptr_z + idx_z, mask=m_z, other=0.0).to(tl.float32)
                            pmb_z = p_z.to(tl.bfloat16).to(tl.float32)
                            tl.store(p_ptr_z + idx_z, tl.where(pl_z == pmb_z, p_z, pl_z), mask=m_z)
                            off_z += BLOCK
            c += n_ctas

    @triton.jit
    def _fused_multilayer_bias_update_kernel(
        bias_ptrs_ptr,
        count_ptrs_ptr,
        rates_ptr,
        clips_ptr,
        G,
        N,
        IS_PROP: tl.constexpr,
        N_PAD: tl.constexpr,
    ):
        """1-launch multi-layer loss-free bias updater across all L layers and G groups (0 host syncs)."""
        layer = tl.program_id(0)
        g = tl.program_id(1)
        b_addr = tl.load(bias_ptrs_ptr + layer)
        c_addr = tl.load(count_ptrs_ptr + layer)
        if b_addr == 0 or c_addr == 0:
            return
        rate = tl.load(rates_ptr + layer).to(tl.float32)
        if rate <= 0.0:
            return
        bclip = tl.load(clips_ptr + layer).to(tl.float32)

        b_ptr = b_addr.to(tl.pointer_type(tl.float32))
        c_ptr = c_addr.to(tl.pointer_type(tl.int64))
        n = tl.arange(0, N_PAD)
        nm = n < N
        off = g * N + n
        c = tl.load(c_ptr + off, mask=nm, other=0).to(tl.float32)
        tot = tl.sum(tl.where(nm, c, 0.0), axis=0)
        active = tot > 0.0
        b = tl.load(b_ptr + off, mask=nm, other=0.0)
        if IS_PROP:
            frac = c / tl.maximum(tot, 1.0)
            mean_f = tl.sum(tl.where(nm, frac, 0.0), axis=0) / N
            delta = rate * (mean_f - frac)
        else:
            mean_c = tot / N
            diff = mean_c - c
            sgn = tl.where(diff > 0.0, 1.0, tl.where(diff < 0.0, -1.0, 0.0))
            delta = rate * sgn
        b_new = tl.where(active, b + delta, b)
        if bclip > 0.0:
            b_new = tl.minimum(tl.maximum(b_new, -bclip), bclip)
        tl.store(b_ptr + off, b_new, mask=nm)


# =============================================================================
# 2. FusedClipNorm + FusedExpertAdamW / FusedShardedExpertAdamW
# =============================================================================


@dataclass
class _ChunkRecord:
    param: nn.Parameter
    master: torch.Tensor
    m: torch.Tensor
    v: torch.Tensor
    group_id: int
    elem_offset: int
    elem_len: int
    live_bf16: bool
    is_sharded: bool


def _validate_group_hyperparams(group: dict[str, Any]) -> None:
    if bool(group.get("amsgrad", False)):
        raise ValueError("FusedExpertAdamW does not support amsgrad=True")
    if bool(group.get("maximize", False)):
        raise ValueError("FusedExpertAdamW does not support maximize=True")
    if "lr" in group:
        if _is_bool_like(group["lr"]) or not math.isfinite(float(group["lr"])) or float(group["lr"]) < 0.0:
            raise ValueError(f"Invalid learning rate: {group['lr']}")
    if "betas" in group:
        betas_val = group["betas"]
        if not isinstance(betas_val, (tuple, list)) or len(betas_val) != 2:
            raise ValueError(f"Invalid betas: {betas_val}")
        b1, b2 = betas_val
        if (
            _is_bool_like(b1)
            or _is_bool_like(b2)
            or not (math.isfinite(float(b1)) and math.isfinite(float(b2)))
            or not (0.0 <= float(b1) < 1.0 and 0.0 <= float(b2) < 1.0)
        ):
            raise ValueError(f"Invalid betas: {group['betas']}")
    if "eps" in group:
        if _is_bool_like(group["eps"]) or not math.isfinite(float(group["eps"])) or float(group["eps"]) < 0.0:
            raise ValueError(f"Invalid eps: {group['eps']}")
    if "weight_decay" in group:
        if (
            _is_bool_like(group["weight_decay"])
            or not math.isfinite(float(group["weight_decay"]))
            or float(group["weight_decay"]) < 0.0
        ):
            raise ValueError(f"Invalid weight_decay: {group['weight_decay']}")


def _modules_owning_dict(d: dict[Any, Any], dict_attr: str) -> list[nn.Module]:
    """Return all ``nn.Module`` instances whose ``getattr(m, dict_attr)`` is ``d``."""
    mods: list[nn.Module] = []
    seen: set[int] = set()
    for r in gc.get_referrers(d):
        if isinstance(r, nn.Module) and getattr(r, dict_attr, None) is d:
            if id(r) not in seen:
                seen.add(id(r))
                mods.append(r)
        elif isinstance(r, dict) and r.get(dict_attr) is d:
            for r2 in gc.get_referrers(r):
                if (
                    isinstance(r2, nn.Module)
                    and getattr(r2, "__dict__", None) is r
                    and getattr(r2, dict_attr, None) is d
                    and id(r2) not in seen
                ):
                    seen.add(id(r2))
                    mods.append(r2)
    return mods


def _classify_3d_param_sharding_via_modules(p: nn.Parameter) -> bool:
    """Classify whether 3D ``p`` is a ZeRO-1 shardable expert weight ONLY via ``nn.Module`` registrations (#1901 P1-4c).

    - Standalone ``nn.Parameter``s not registered on any ``nn.Module`` default to ``True`` (shardable).
    - Module-owned 3D parameters NEVER shard if owned by ``_ConvNd``, ``m.router`` / ``m.router_w`` /
      ``shared_gate``, or any ancestor module/attribute path containing ``"router"``; and ONLY shard when
      owned as routed expert weights (``w1``/``w2``/``w3``/``gate_up_proj``/``down_proj`` or ``"expert"``
      in param/module/ancestor names). Never inspects arbitrary user Python dicts.
    """
    conv_cls = nn.modules.conv._ConvNd
    owners: list[tuple[nn.Module, str]] = []
    seen_op: set[tuple[int, str]] = set()
    for ref in gc.get_referrers(p):
        if isinstance(ref, nn.Module):
            pd = getattr(ref, "_parameters", None)
            if isinstance(pd, dict):
                for k, v in pd.items():
                    if v is p and isinstance(k, str) and (id(ref), k) not in seen_op:
                        seen_op.add((id(ref), k))
                        owners.append((ref, k))
        elif isinstance(ref, dict):
            matched_keys = [k for k, v in ref.items() if v is p and isinstance(k, str)]
            if not matched_keys:
                continue
            for m in _modules_owning_dict(ref, "_parameters"):
                for k in matched_keys:
                    if (id(m), k) not in seen_op:
                        seen_op.add((id(m), k))
                        owners.append((m, k))

    if not owners:
        return True

    owner_mods: list[nn.Module] = []
    seen_mods: set[int] = set()
    for ow, _ in owners:
        if id(ow) not in seen_mods:
            seen_mods.add(id(ow))
            owner_mods.append(ow)

    # Walk upward through parent nn.Module._modules (including ModuleList / ModuleDict)
    all_mods: list[nn.Module] = list(owner_mods)
    child_keys: list[str] = []
    frontier = list(owner_mods)
    depth = 0
    while frontier and depth < 16:
        nxt_frontier: list[nn.Module] = []
        for cur_m in frontier:
            for mref in gc.get_referrers(cur_m):
                if isinstance(mref, dict):
                    c_keys = [ck for ck, cv in mref.items() if cv is cur_m and isinstance(ck, str)]
                    if not c_keys:
                        continue
                    for parent_m in _modules_owning_dict(mref, "_modules"):
                        child_keys.extend(c_keys)
                        if id(parent_m) not in seen_mods:
                            seen_mods.add(id(parent_m))
                            all_mods.append(parent_m)
                            nxt_frontier.append(parent_m)
        frontier = nxt_frontier
        depth += 1

    owner_id_set = {id(ow) for ow in owner_mods}
    for m in all_mods:
        if isinstance(m, conv_cls):
            return False
        m_cls_low = type(m).__name__.lower()
        if "router" in m_cls_low:
            return False
        for r_attr in ("router", "router_w", "router_weight", "shared_gate"):
            rv = getattr(m, r_attr, None)
            if rv is p or (isinstance(rv, nn.Module) and id(rv) in owner_id_set):
                return False

    for _, pk in owners:
        pk_low = pk.lower()
        if pk_low in ("router", "router_w", "router_weight", "shared_gate") or "router" in pk_low or "shared_gate" in pk_low:
            return False

    for ck in child_keys:
        ck_low = ck.lower()
        if ck_low in ("router", "router_w", "router_proj", "shared_gate") or "router" in ck_low or "shared_gate" in ck_low:
            return False

    for ow, pk in owners:
        pk_low = pk.lower()
        ow_cls_low = type(ow).__name__.lower()
        if pk_low in ("w1", "w2", "w3", "gate_up_proj", "down_proj") or "expert" in pk_low or "expert" in ow_cls_low:
            return True
    if any("expert" in ck.lower() for ck in child_keys):
        return True
    return False


class FusedExpertAdamW(torch.optim.Optimizer):
    """Single-launch Blackwell persistent AdamW with fused clip-norm, BF16-live+FP32-master, and ZeRO-1 sharding.

    Drop-in ``torch.optim.Optimizer`` subclass supporting:
      - Exact FP32 mode (bit-close to ``torch.optim.AdamW(fused=True)``) with per-parameter step clocks
      - Per-group ``lr``, ``weight_decay``, ``betas``, ``eps`` synced via event-fenced pinned staging (0 syncs!)
      - Mixed-precision BF16-live + FP32-master mode OR FP32 + fused in-kernel BF16 shadows
      - ZeRO-1 expert-dimension sharding (even & uneven ``E``) with cross-rank ``exp_sq`` ``all_reduce``
      - Unconditional non-finite grad early-skip (never mutates step/WD/momentum/weights on NaN/Inf!)
      - Full ``torch.cuda.CUDAGraph`` capture with device ``_param_steps_buf`` + ``lr_buf`` (ZERO host syncs!)
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        *,
        amsgrad: bool = False,
        maximize: bool = False,
        max_grad_norm: float = 0.0,
        shard_rank: int = 0,
        shard_world_size: int = 1,
        shard_3d_experts: bool = False,
        process_group: Any = None,
        sync_params_after_step: bool = False,
        zero_grad_in_step: bool = False,
        bf16_weight_shadows: bool = False,
        fp32_master_for_bf16: bool = True,
    ):
        if bool(amsgrad):
            raise ValueError("FusedExpertAdamW does not support amsgrad=True")
        if bool(maximize):
            raise ValueError("FusedExpertAdamW does not support maximize=True")
        if _is_bool_like(lr) or not math.isfinite(float(lr)) or lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise ValueError(f"Invalid betas: {betas}")
        if (
            _is_bool_like(betas[0])
            or _is_bool_like(betas[1])
            or not (math.isfinite(float(betas[0])) and math.isfinite(float(betas[1])))
            or not (0.0 <= float(betas[0]) < 1.0 and 0.0 <= float(betas[1]) < 1.0)
        ):
            raise ValueError(f"Invalid betas: {betas}")
        if _is_bool_like(eps) or not math.isfinite(float(eps)) or eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if _is_bool_like(weight_decay) or not math.isfinite(float(weight_decay)) or weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if shard_world_size <= 0 or not (0 <= shard_rank < shard_world_size):
            raise ValueError(f"Invalid shard_rank={shard_rank}, shard_world_size={shard_world_size}")

        # Initialize attributes BEFORE super().__init__ because super().__init__ calls self.add_param_group()!
        self._plan_built = False
        self._last_plan_sig: tuple[Any, ...] | None = None
        self._chunks: list[_ChunkRecord] = []
        self._device: torch.device | None = None
        self._master_ptrs: torch.Tensor | None = None
        self._live_ptrs: torch.Tensor | None = None
        self._grad_ptrs: torch.Tensor | None = None
        self._m_ptrs: torch.Tensor | None = None
        self._v_ptrs: torch.Tensor | None = None
        self._chunk_lens: torch.Tensor | None = None
        self._group_ids: torch.Tensor | None = None
        self._flags: torch.Tensor | None = None
        self._is_bf16_grad: torch.Tensor | None = None
        self._is_sharded_buf: torch.Tensor | None = None
        self._lr_buf: torch.Tensor | None = None
        self._wd_buf: torch.Tensor | None = None
        self._b1_buf: torch.Tensor | None = None
        self._b2_buf: torch.Tensor | None = None
        self._eps_buf: torch.Tensor | None = None
        self._step_buf: torch.Tensor | None = None
        self._param_steps_buf: torch.Tensor | None = None
        self._param_has_grad_dev: torch.Tensor | None = None
        self._chunk_pidx_dev: torch.Tensor | None = None
        self._chunk_steps_buf: torch.Tensor | None = None
        self._rep_partials: torch.Tensor | None = None
        self._exp_partials: torch.Tensor | None = None
        self._rep_sq_buf: torch.Tensor | None = None
        self._exp_sq_buf: torch.Tensor | None = None
        self._total_norm_buf: torch.Tensor | None = None
        self._clip_coef_buf: torch.Tensor | None = None
        self._last_norm_valid: bool = False
        self._hp_pool = _PinnedSlotPool()
        self._grad_pool = _PinnedSlotPool()
        self._plan_ready_event: torch.cuda.Event | None = None
        self._plan_stream_id: int | None = None
        self._hp_ready_event: torch.cuda.Event | None = None
        self._hp_stream_id: int | None = None
        self._grad_ready_event: torch.cuda.Event | None = None
        self._grad_stream_id: int | None = None
        self._last_grad_sig: tuple[Any, ...] | None = None
        self._last_hp_sig: tuple[tuple[float, float, float, float, float], ...] | None = None
        self._has_shared_grad_storage: bool = False
        self._has_neg_grad: bool = False
        self._neg_grad_staging: dict[int, torch.Tensor] = {}
        self._unique_params: list[nn.Parameter] = []
        self._sharded_params: list[nn.Parameter] = []
        self._cpu_step = 0

        # Set sharding/shadow flags BEFORE super().__init__ so _is_param_sharded works anywhere
        self.max_grad_norm = float(max_grad_norm)
        self.shard_rank = int(shard_rank)
        self.shard_world_size = int(shard_world_size)
        self.shard_3d_experts = bool(shard_3d_experts)
        self.process_group = process_group
        self.sync_params_after_step = bool(sync_params_after_step)
        self.zero_grad_in_step = bool(zero_grad_in_step)
        # #1199 item 1: Fuse FP32->BF16 expert weight cast directly into the optimizer update!
        self.bf16_weight_shadows = bool(bf16_weight_shadows)
        self.fp32_master_for_bf16 = bool(fp32_master_for_bf16)

        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            amsgrad=False,
            maximize=False,
        )
        super().__init__(params, defaults)
        # Advertise native AMP GradScaler support so scaler.step(opt) invokes opt.step() on ALL ranks
        # (never skipping collectives on rank-local overflow!) and forwards grad_scale / found_inf cleanly.
        self._step_supports_amp_scaling = True
        self._eager_init_shadows()

    @torch.inference_mode(False)
    def _eager_init_shadows(self) -> None:
        """Bind ``bf16_shadow`` onto ``self.state[p]`` & ``p._gmoe_bf16_shadow`` immediately so any
        ``AsyncExpertCommOverlap`` constructed after ``opt`` aliases the exact same shadow tensor (#1636 #1c)."""
        if not self.bf16_weight_shadows:
            return
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    if (
                        not p.requires_grad
                        or p.dtype != torch.float32
                        or p.ndim != 3
                        or not p.is_contiguous()
                        or p.is_neg()
                        or p.is_conj()
                    ):
                        continue
                    st = self.state[p]
                    existing_sh = getattr(p, "_gmoe_bf16_shadow", None)
                    if _is_reusable_bf16_shadow(p, existing_sh):
                        sh = existing_sh
                    else:
                        sh = p.detach().to(torch.bfloat16).contiguous().clone()
                        if not p.is_inference():
                            p._gmoe_bf16_shadow = sh  # type: ignore[attr-defined]
                            p._gmoe_bf16_shadow_ver = p._version  # type: ignore[attr-defined]
                    if not sh.is_inference():
                        sh._gmoe_from_opt_shadow = True  # type: ignore[attr-defined]
                    st["bf16_shadow"] = sh

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        _validate_group_hyperparams(param_group)
        super().add_param_group(param_group)
        self._eager_init_shadows()
        self._plan_built = False
        self._last_plan_sig = None
        self._last_grad_sig = None
        self._last_hp_sig = None

    def _is_capturing(self) -> bool:
        dev = self._device
        if dev is None:
            for g in self.param_groups:
                for p in g.get("params", ()):
                    if isinstance(p, torch.Tensor):
                        dev = p.device
                        break
                if dev is not None:
                    break
        if not _has_valid_cuda_ordinal(dev):
            return False
        with torch.cuda.device(dev):
            return bool(torch.cuda.is_current_stream_capturing())

    def _compute_plan_sig(self) -> tuple[Any, ...]:
        return (
            bool(self.bf16_weight_shadows),
            bool(self.shard_3d_experts),
            int(self.shard_rank),
            int(self.shard_world_size),
            tuple(
                (
                    gid,
                    bool(group.get("shard_experts", True)),
                    id(p),
                    bool(p.requires_grad),
                    p.dtype,
                    p.device,
                    0 if _is_fake_tensor(p) else p.data_ptr(),
                    tuple(p.shape),
                    p.stride(),
                    bool(p.is_neg()),
                    bool(p.is_conj()),
                    bool(getattr(p, "_gmoe_replicated", False)),
                    getattr(p, "_gmoe_is_expert", None),
                    self._is_param_sharded(p, group),
                    (
                        (
                            0 if _is_fake_tensor(sh) else sh.data_ptr(),
                            bool(sh.is_inference()),
                            bool(sh.is_neg()),
                            bool(sh.is_conj()),
                        )
                        if isinstance((sh := getattr(p, "_gmoe_bf16_shadow", None)), torch.Tensor)
                        else None
                    ),
                )
                for gid, group in enumerate(self.param_groups)
                for p in group["params"]
            ),
        )

    def _sync_steps_from_device_if_needed(self) -> None:
        if self._param_steps_buf is not None and self._unique_params and not self._is_capturing():
            steps_cpu = self._param_steps_buf.detach().cpu().tolist()
            for pi, prev_p in enumerate(self._unique_params):
                if pi < len(steps_cpu) and prev_p in self.state:
                    s_val = max(int(self.state[prev_p].get("step", 0)), int(steps_cpu[pi]))
                    self.state[prev_p]["step"] = s_val
                    if s_val > self._cpu_step:
                        self._cpu_step = s_val
        elif self._step_buf is not None and not self._is_capturing():
            self._cpu_step = max(self._cpu_step, int(self._step_buf.item()))

    def state_dict(self) -> dict[str, Any]:
        # Sync exact per-parameter step counters & any external BF16-live mutations before serializing
        self._sync_steps_from_device_if_needed()
        if not self._is_capturing():
            self._sync_external_live_bf16_to_master()
        for group in self.param_groups:
            for p in group["params"]:
                if p in self.state and "step" in self.state[p]:
                    self._cpu_step = max(self._cpu_step, int(self.state[p]["step"]))
        sd = super().state_dict()
        # NEVER mutate self.state[p] in place (super().state_dict() aliases per-param state dicts!)
        raw_sd_state = sd.get("state")
        if isinstance(raw_sd_state, dict):
            sd["state"] = {
                pid: (
                    {
                        sk: sv
                        for sk, sv in pst.items()
                        if sk not in ("_last_live_ver", "_last_owned_live_snap")
                    }
                    if isinstance(pst, dict)
                    else pst
                )
                for pid, pst in raw_sd_state.items()
            }
        return sd

    @torch.inference_mode(False)
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # #1545 P0 #1 + #1635 P1 #4 + #1637 P1 #4 + #1901 P1-4b:
        # 100% atomic transactional validation & writable shadow preparation BEFORE calling
        # super().load_state_dict or mutating self.state / self.param_groups / live parameters!
        if not isinstance(state_dict, dict):
            raise ValueError(f"state_dict must be a dict, got {type(state_dict).__name__}")
        if "param_groups" not in state_dict or "state" not in state_dict:
            raise ValueError("Optimizer state_dict must contain 'param_groups' and 'state'")
        raw_saved_state = state_dict["state"]
        saved_groups = state_dict["param_groups"]
        if not isinstance(raw_saved_state, dict) or not isinstance(saved_groups, Sequence):
            raise ValueError("Invalid 'state' or 'param_groups' container types in state_dict")
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"loaded state dict has a different number of parameter groups: "
                f"expected {len(self.param_groups)}, got {len(saved_groups)}"
            )

        # Phase 1: Pure validation across ALL groups & parameters (zero mutations on error!)
        validated_specs: list[
            tuple[nn.Parameter, dict[str, Any] | None, bool, int, int, int, int, int, tuple[int, ...]]
        ] = []
        for cur_group, sg in zip(self.param_groups, saved_groups):
            if not isinstance(sg, dict) or "params" not in sg:
                raise ValueError("Each saved param_group must be a dict containing 'params'")
            saved_pids = list(sg["params"])
            if len(saved_pids) != len(cur_group["params"]):
                raise ValueError(
                    f"loaded state dict contains a parameter group that doesn't match the size of "
                    f"optimizer's group: expected {len(cur_group['params'])}, got {len(saved_pids)}"
                )
            _validate_group_hyperparams(sg)
            eff_group = {**cur_group, **{k: v for k, v in sg.items() if k != "params"}}

            for p, pid in zip(cur_group["params"], saved_pids):
                raw_st = raw_saved_state.get(pid)
                if raw_st is None and str(pid) in raw_saved_state:
                    raw_st = raw_saved_state[str(pid)]
                if raw_st is not None and not isinstance(raw_st, dict):
                    raise ValueError(f"Invalid parameter state entry for pid={pid!r}: expected dict")

                is_sharded = self._is_param_sharded(p, eff_group)
                dim_s0, dim_s1 = self._param_dim0_slice(p, eff_group)
                start, end = self._param_slice(p, eff_group)
                owned_len = end - start
                if is_sharded:
                    expected_nd_shape: tuple[int, ...] = (dim_s1 - dim_s0, *p.shape[1:])
                else:
                    expected_nd_shape = tuple(p.shape)

                if not raw_st:
                    if p.requires_grad:
                        if p.dtype not in (torch.float32, torch.bfloat16):
                            raise ValueError(f"FusedExpertAdamW supports float32 or bfloat16 parameters, got {p.dtype}")
                        if not p.is_contiguous() or p.is_neg() or p.is_conj():
                            raise ValueError("FusedExpertAdamW requires contiguous non-negated parameters")
                    validated_specs.append(
                        (p, None, is_sharded, dim_s0, dim_s1, start, end, owned_len, expected_nd_shape)
                    )
                    continue

                if p.dtype not in (torch.float32, torch.bfloat16):
                    raise ValueError(f"FusedExpertAdamW supports float32 or bfloat16 parameters, got {p.dtype}")
                if not p.is_contiguous() or p.is_neg() or p.is_conj():
                    raise ValueError("FusedExpertAdamW requires contiguous non-negated parameters")
                if "max_exp_avg_sq" in raw_st:
                    raise ValueError("FusedExpertAdamW does not support amsgrad state ('max_exp_avg_sq')")

                if "slice_start" in raw_st or "slice_end" in raw_st:
                    if "slice_start" not in raw_st or "slice_end" not in raw_st:
                        raise ValueError(
                            "Optimizer state_dict must contain both 'slice_start' and 'slice_end' when either is present"
                        )
                    rs0 = raw_st["slice_start"]
                    rs1 = raw_st["slice_end"]
                    s0_val = int(rs0.item()) if isinstance(rs0, torch.Tensor) else int(rs0)
                    s1_val = int(rs1.item()) if isinstance(rs1, torch.Tensor) else int(rs1)
                    allowed_ranges = (
                        {(dim_s0, dim_s1)}
                        if (is_sharded and self.shard_world_size > 1)
                        else {(dim_s0, dim_s1), (start, end)}
                    )
                    if (s0_val, s1_val) not in allowed_ranges:
                        raise ValueError(
                            f"Optimizer state shard range mismatch for param shape {tuple(p.shape)}: "
                            f"expected [{dim_s0}, {dim_s1}), got [{s0_val}, {s1_val})"
                        )

                valid_shapes = {(owned_len,), expected_nd_shape}
                has_m = "exp_avg" in raw_st
                has_v = "exp_avg_sq" in raw_st
                if has_m != has_v:
                    raise ValueError("Optimizer state_dict must contain both 'exp_avg' and 'exp_avg_sq'")
                if has_m:
                    raw_m = raw_st["exp_avg"]
                    raw_v = raw_st["exp_avg_sq"]
                    if (
                        not isinstance(raw_m, torch.Tensor)
                        or not isinstance(raw_v, torch.Tensor)
                        or not raw_m.is_floating_point()
                        or not raw_v.is_floating_point()
                    ):
                        raise ValueError("'exp_avg' and 'exp_avg_sq' must be floating-point Tensors")
                    if tuple(raw_m.shape) not in valid_shapes or tuple(raw_v.shape) not in valid_shapes:
                        raise ValueError(
                            f"Optimizer state shape mismatch for param shape {tuple(p.shape)}: "
                            f"expected {sorted(valid_shapes)}, got exp_avg={tuple(raw_m.shape)}, "
                            f"exp_avg_sq={tuple(raw_v.shape)}"
                        )

                if "master_param" in raw_st:
                    raw_mp = raw_st["master_param"]
                    if not isinstance(raw_mp, torch.Tensor) or not raw_mp.is_floating_point():
                        raise ValueError("'master_param' must be a floating-point Tensor")
                    if tuple(raw_mp.shape) not in valid_shapes:
                        raise ValueError(
                            f"master_param shape mismatch for param shape {tuple(p.shape)}: "
                            f"expected {sorted(valid_shapes)}, got {tuple(raw_mp.shape)}"
                        )

                if "step" in raw_st:
                    rs_step = raw_st["step"]
                    if isinstance(rs_step, torch.Tensor):
                        if rs_step.numel() != 1 or _is_bool_like(rs_step):
                            raise ValueError(f"Invalid step tensor in state_dict: {rs_step!r}")
                        st_f = float(rs_step.item())
                    else:
                        if _is_bool_like(rs_step):
                            raise ValueError(f"Invalid step value in state_dict: {rs_step!r}")
                        st_f = float(rs_step)
                    if not math.isfinite(st_f) or st_f < 0.0:
                        raise ValueError(f"Invalid step value in state_dict: {rs_step!r}")

                validated_specs.append(
                    (p, raw_st, is_sharded, dim_s0, dim_s1, start, end, owned_len, expected_nd_shape)
                )

        # Phase 2: Materialize ALL new state & fresh writable shadow tensors BEFORE mutating self.state / param_groups!
        restored_step = 0
        prepared_commits: list[
            tuple[
                nn.Parameter,
                dict[str, Any] | None,
                bool,
                int,
                int,
                int,
                torch.Tensor | None,
                torch.Tensor | None,
            ]
        ] = []
        with torch.no_grad():
            for p, raw_st, is_sharded, dim_s0, dim_s1, start, end, owned_len, _exp_nd_shape in validated_specs:
                if raw_st is None:
                    prepared_commits.append((p, None, is_sharded, start, end, owned_len, None, None))
                    continue

                st: dict[str, Any] = {}
                if "exp_avg" in raw_st:
                    st["exp_avg"] = (
                        raw_st["exp_avg"]
                        .detach()
                        .resolve_neg()
                        .resolve_conj()
                        .to(device=p.device, dtype=torch.float32)
                        .reshape(owned_len)
                        .contiguous()
                        .clone()
                    )
                    st["exp_avg_sq"] = (
                        raw_st["exp_avg_sq"]
                        .detach()
                        .resolve_neg()
                        .resolve_conj()
                        .to(device=p.device, dtype=torch.float32)
                        .reshape(owned_len)
                        .contiguous()
                        .clone()
                    )
                else:
                    st["exp_avg"] = torch.zeros(owned_len, device=p.device, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros(owned_len, device=p.device, dtype=torch.float32)

                saved_master_flat: torch.Tensor | None = None
                if "master_param" in raw_st:
                    saved_master_flat = (
                        raw_st["master_param"]
                        .detach()
                        .resolve_neg()
                        .resolve_conj()
                        .to(device=p.device, dtype=torch.float32)
                        .reshape(owned_len)
                        .contiguous()
                        .clone()
                    )

                raw_step = raw_st.get("step", 0)
                step_val = int(raw_step.item()) if isinstance(raw_step, torch.Tensor) else int(raw_step)
                st["step"] = step_val
                st["slice_start"] = dim_s0
                st["slice_end"] = dim_s1
                restored_step = max(restored_step, step_val)

                # Copy extra keys EXCEPT master_param, bf16_shadow, _last_live_ver, & _last_owned_live_snap
                for extra_k, extra_v in raw_st.items():
                    if extra_k not in st and extra_k not in (
                        "master_param",
                        "bf16_shadow",
                        "_last_live_ver",
                        "_last_owned_live_snap",
                    ):
                        st[extra_k] = (
                            extra_v.detach().resolve_neg().resolve_conj().to(device=p.device).clone()
                            if isinstance(extra_v, torch.Tensor)
                            else extra_v
                        )

                # Pre-allocate writable non-inference bf16_shadow if existing_sh cannot be safely written in-place!
                use_shadow_p = (p.dtype == torch.float32) and self.bf16_weight_shadows and p.ndim == 3
                fresh_sh_alloc: torch.Tensor | None = None
                if use_shadow_p and not _is_reusable_bf16_shadow(p, getattr(p, "_gmoe_bf16_shadow", None)):
                    fresh_sh_alloc = p.detach().to(device=p.device, dtype=torch.bfloat16).contiguous().clone()

                prepared_commits.append((p, st, is_sharded, start, end, owned_len, saved_master_flat, fresh_sh_alloc))

            # Phase 3: Transactional commit with full rollback guard if any unexpected error occurs!
            prev_state_backup = {
                pk: ({sk: sv for sk, sv in pv.items()} if isinstance(pv, dict) else pv)
                for pk, pv in self.state.items()
            }
            prev_groups_backup = [dict(g) for g in self.param_groups]
            prev_cpu_step = self._cpu_step
            try:
                super().load_state_dict({"state": {}, "param_groups": saved_groups})

                for p, st, is_sharded, start, end, owned_len, saved_master_flat, fresh_sh_alloc in prepared_commits:
                    use_shadow = (p.dtype == torch.float32) and self.bf16_weight_shadows and p.ndim == 3
                    sharded_multi = bool(is_sharded and self.shard_world_size > 1)

                    if st is None:
                        if not use_shadow:
                            if hasattr(p, "_gmoe_bf16_shadow"):
                                delattr(p, "_gmoe_bf16_shadow")
                            if hasattr(p, "_gmoe_bf16_shadow_ver"):
                                delattr(p, "_gmoe_bf16_shadow_ver")
                            if hasattr(p, "_gmoe_shadow_from_ag"):
                                delattr(p, "_gmoe_shadow_from_ag")
                        continue

                    if p.dtype == torch.bfloat16:
                        if saved_master_flat is not None:
                            st["master_param"] = saved_master_flat
                            if owned_len > 0 and not p.is_inference():
                                # #1716 #4: On ZeRO-1 sharded 3D expert params, ONLY overwrite owned slice [start:end]!
                                p.detach().view(-1)[start:end].copy_(saved_master_flat.to(torch.bfloat16))
                        else:
                            st["master_param"] = p.detach().view(-1)[start:end].to(dtype=torch.float32).contiguous().clone()
                        st["_last_live_ver"] = 0 if p.is_inference() else int(p._version)
                        st.pop("_last_owned_live_snap", None)
                    else:
                        # BF16-live -> FP32 resume (#1635 #4a): restore exact FP32 master precision iff live `p`
                        # holds a BF16-rounded snapshot matching `saved_master` (preserving distinct EMA/new FP32 weights #1637 #4b!)
                        if saved_master_flat is not None and owned_len > 0 and not p.is_inference():
                            p_dst_flat = p.detach().view(-1)[start:end]
                            if (
                                p_dst_flat.shape == saved_master_flat.shape
                                and torch.equal(p_dst_flat, p_dst_flat.to(torch.bfloat16).to(torch.float32))
                                and torch.equal(saved_master_flat.to(torch.bfloat16), p_dst_flat.to(torch.bfloat16))
                            ):
                                p_dst_flat.copy_(saved_master_flat)
                        # Rebind FP32 master view directly to owned live parameter slice!
                        st["master_param"] = p.detach().view(-1)[start:end]
                        st.pop("_last_owned_live_snap", None)

                    # NEVER restore stale bf16_shadow from raw_st (#1635 #4b + #1637 #4a-b + #1716 #4 :1006 + #1901 P1-4b)!
                    if use_shadow:
                        existing_sh = getattr(p, "_gmoe_bf16_shadow", None)
                        if fresh_sh_alloc is None and _is_reusable_bf16_shadow(p, existing_sh):
                            assert isinstance(existing_sh, torch.Tensor)
                            if sharded_multi:
                                if owned_len > 0:
                                    existing_sh.view(-1)[start:end].copy_(
                                        p.detach().view(-1)[start:end].to(torch.bfloat16)
                                    )
                            else:
                                existing_sh.copy_(p.detach().to(torch.bfloat16))
                            sh = existing_sh
                        else:
                            sh = (
                                fresh_sh_alloc
                                if fresh_sh_alloc is not None
                                else p.detach().to(device=p.device, dtype=torch.bfloat16).contiguous().clone()
                            )
                            if owned_len > 0:
                                sh.view(-1)[start:end].copy_(p.detach().view(-1)[start:end].to(torch.bfloat16))
                        sh._gmoe_from_opt_shadow = True  # type: ignore[attr-defined]
                        st["bf16_shadow"] = sh
                        if not p.is_inference():
                            p._gmoe_bf16_shadow = sh  # type: ignore[attr-defined]
                            p._gmoe_bf16_shadow_ver = -1 if sharded_multi else p._version  # type: ignore[attr-defined]
                            if sharded_multi:
                                p._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
                    else:
                        st.pop("bf16_shadow", None)
                        if hasattr(p, "_gmoe_bf16_shadow"):
                            delattr(p, "_gmoe_bf16_shadow")
                        if hasattr(p, "_gmoe_bf16_shadow_ver"):
                            delattr(p, "_gmoe_bf16_shadow_ver")
                        if hasattr(p, "_gmoe_shadow_from_ag"):
                            delattr(p, "_gmoe_shadow_from_ag")

                    self.state[p] = st
            except BaseException:
                self.param_groups[:] = prev_groups_backup
                self.state.clear()
                self.state.update(prev_state_backup)
                self._cpu_step = prev_cpu_step
                raise

        self._cpu_step = restored_step
        self._param_steps_buf = None
        self._step_buf = None
        self._plan_built = False
        self._last_plan_sig = None
        self._last_grad_sig = None
        self._last_hp_sig = None

    def _is_param_sharded(self, p: nn.Parameter, group: dict[str, Any] | None = None) -> bool:
        if not self.shard_3d_experts or p.ndim != 3 or int(p.shape[0]) <= 0:
            return False
        if group is not None and not bool(group.get("shard_experts", True)):
            return False
        if bool(getattr(p, "_gmoe_replicated", False)):
            return False
        exp_flag = getattr(p, "_gmoe_is_expert", None)
        if exp_flag is not None:
            return bool(exp_flag)
        return _classify_3d_param_sharding_via_modules(p)

    def _param_dim0_slice(self, p: nn.Parameter, group: dict[str, Any] | None = None) -> tuple[int, int]:
        """Return contiguous dim-0 slice ``[s0, s1)`` (e.g. ``[e0, e1)`` on 3D sharded experts)."""
        if self._is_param_sharded(p, group):
            return expert_shard_range(int(p.shape[0]), self.shard_rank, self.shard_world_size)
        return (0, int(p.shape[0])) if p.ndim >= 1 else (0, int(p.numel()))

    def _param_slice(self, p: nn.Parameter, group: dict[str, Any] | None = None) -> tuple[int, int]:
        """Return contiguous flat element range ``[start, end)`` owned by this rank."""
        if self._is_param_sharded(p, group):
            e0, e1 = expert_shard_range(int(p.shape[0]), self.shard_rank, self.shard_world_size)
            per_e = int(p[0].numel())
            return e0 * per_e, e1 * per_e
        return 0, int(p.numel())

    @staticmethod
    def _flat_slice_from_state(p: nn.Parameter, st_p: dict[str, Any], is_sharded: bool) -> tuple[int, int]:
        if is_sharded and p.ndim >= 1 and int(p.shape[0]) > 0:
            per_e = int(p[0].numel())
            return int(st_p["slice_start"]) * per_e, int(st_p["slice_end"]) * per_e
        return 0, int(p.numel())

    @torch.inference_mode(False)
    def _init_state_and_plan(self) -> None:
        if self._plan_built:
            return
        # Preserve any live GPU step counts before rebuilding _unique_params / _param_steps_buf!
        self._sync_steps_from_device_if_needed()

        chunks: list[_ChunkRecord] = []
        dev: torch.device | None = None
        sharded_params: list[nn.Parameter] = []
        seen_sharded: set[int] = set()
        seen_params_global: set[int] = set()

        for gid, group in enumerate(self.param_groups):
            for p in group["params"]:
                pid = id(p)
                if pid in seen_params_global:
                    continue
                if p.dtype in (torch.float32, torch.bfloat16):
                    if dev is None:
                        dev = p.device
                    elif p.device != dev and p.requires_grad:
                        raise ValueError(f"FusedExpertAdamW expects all params on one device, got {dev} and {p.device}")
                is_sh = self._is_param_sharded(p, group)
                # #1901 P1-4e: Track ALL sharded 3D expert params even if locally frozen (requires_grad=False)
                # so all_gather_expert_params() participates on every rank without deadlocking!
                if is_sh and pid not in seen_sharded and p.dtype in (torch.float32, torch.bfloat16) and p.is_contiguous() and not p.is_neg() and not p.is_conj():
                    seen_sharded.add(pid)
                    sharded_params.append(p)
                if not p.requires_grad:
                    continue
                seen_params_global.add(pid)
                if p.dtype not in (torch.float32, torch.bfloat16):
                    raise ValueError(f"FusedExpertAdamW supports float32 or bfloat16 parameters, got {p.dtype}")
                if dev is None:
                    dev = p.device
                elif p.device != dev:
                    raise ValueError(f"FusedExpertAdamW expects all params on one device, got {dev} and {p.device}")
                if not p.is_contiguous() or p.is_neg() or p.is_conj():
                    raise ValueError("FusedExpertAdamW requires contiguous non-negated parameters")

                if is_sh and pid not in seen_sharded:
                    seen_sharded.add(pid)
                    sharded_params.append(p)

                dim_s0, dim_s1 = self._param_dim0_slice(p, group)
                start, end = self._param_slice(p, group)
                owned_len = end - start
                st = self.state[p]
                live_bf16 = p.dtype == torch.bfloat16
                use_shadow = (not live_bf16) and self.bf16_weight_shadows and p.ndim == 3
                sharded_multi = bool(is_sh and self.shard_world_size > 1)
                sharded_unsynced = bool(sharded_multi and not self.sync_params_after_step)

                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros(owned_len, device=p.device, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros(owned_len, device=p.device, dtype=torch.float32)
                    if live_bf16:
                        st["master_param"] = p.detach().view(-1)[start:end].float().contiguous()
                        st["_last_live_ver"] = 0 if p.is_inference() else int(p._version)
                        st.pop("_last_owned_live_snap", None)
                    else:
                        st["master_param"] = p.detach().view(-1)[start:end]
                        st.pop("_last_owned_live_snap", None)
                    if use_shadow:
                        existing_sh = getattr(p, "_gmoe_bf16_shadow", None)
                        if _is_reusable_bf16_shadow(p, existing_sh):
                            assert isinstance(existing_sh, torch.Tensor)
                            shadow = existing_sh
                            p_ver_chk = -1 if p.is_inference() else p._version
                            if getattr(p, "_gmoe_bf16_shadow_ver", -1) != p_ver_chk:
                                if sharded_multi:
                                    if owned_len > 0:
                                        shadow[dim_s0:dim_s1].copy_(
                                            p.detach()[dim_s0:dim_s1].to(torch.bfloat16)
                                        )
                                    if not p.is_inference():
                                        p._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
                                else:
                                    shadow.copy_(p.detach().to(torch.bfloat16))
                                    if not p.is_inference():
                                        p._gmoe_bf16_shadow_ver = p._version  # type: ignore[attr-defined]
                        else:
                            shadow = p.detach().to(torch.bfloat16).contiguous().clone()
                            if not p.is_inference():
                                p._gmoe_bf16_shadow = shadow  # type: ignore[attr-defined]
                                p._gmoe_bf16_shadow_ver = (  # type: ignore[attr-defined]
                                    -1 if sharded_multi else p._version
                                )
                        if not shadow.is_inference():
                            shadow._gmoe_from_opt_shadow = True  # type: ignore[attr-defined]
                        st["bf16_shadow"] = shadow
                    else:
                        st.pop("bf16_shadow", None)
                    st["slice_start"] = dim_s0
                    st["slice_end"] = dim_s1
                    st["step"] = 0
                else:
                    # Strict defense-in-depth validation before building 4-byte *fp32 pointer tables (#1545 P0 #1)
                    mv_chk = st["exp_avg"]
                    vv_chk = st["exp_avg_sq"]
                    if int(mv_chk.numel()) != owned_len or int(vv_chk.numel()) != owned_len:
                        raise ValueError(
                            f"State tensor length mismatch for {tuple(p.shape)}: expected {owned_len}, "
                            f"got exp_avg={mv_chk.numel()}, exp_avg_sq={vv_chk.numel()}"
                        )
                    if mv_chk.dtype != torch.float32 or mv_chk.device != p.device or not mv_chk.is_contiguous():
                        st["exp_avg"] = mv_chk.detach().to(device=p.device, dtype=torch.float32).contiguous()
                    if vv_chk.dtype != torch.float32 or vv_chk.device != p.device or not vv_chk.is_contiguous():
                        st["exp_avg_sq"] = vv_chk.detach().to(device=p.device, dtype=torch.float32).contiguous()
                    if live_bf16:
                        mp_chk = st.get("master_param")
                        if mp_chk is None:
                            st["master_param"] = p.detach().view(-1)[start:end].float().contiguous()
                            st["_last_live_ver"] = 0 if p.is_inference() else int(p._version)
                            st.pop("_last_owned_live_snap", None)
                        else:
                            if int(mp_chk.numel()) != owned_len:
                                raise ValueError(
                                    f"master_param length mismatch for {tuple(p.shape)}: "
                                    f"expected {owned_len}, got {mp_chk.numel()}"
                                )
                            if mp_chk.dtype != torch.float32 or mp_chk.device != p.device or not mp_chk.is_contiguous():
                                st["master_param"] = mp_chk.detach().to(device=p.device, dtype=torch.float32).contiguous()
                            cur_ver = 0 if p.is_inference() else int(p._version)
                            if not p.is_inference() and "_last_live_ver" in st and int(st["_last_live_ver"]) != cur_ver:
                                if owned_len > 0:
                                    _sync_elementwise_bf16_to_master_(
                                        st["master_param"], p.detach().view(-1)[start:end]
                                    )
                            st["_last_live_ver"] = cur_ver
                            st.pop("_last_owned_live_snap", None)
                    else:
                        st["master_param"] = p.detach().view(-1)[start:end]
                        st.pop("_last_owned_live_snap", None)
                    if use_shadow:
                        existing_p_sh = getattr(p, "_gmoe_bf16_shadow", None)
                        sh_chk = st.get("bf16_shadow")
                        if _is_reusable_bf16_shadow(p, existing_p_sh):
                            st["bf16_shadow"] = existing_p_sh
                        elif not _is_reusable_bf16_shadow(p, sh_chk):
                            sh_chk = p.detach().to(device=p.device, dtype=torch.bfloat16).contiguous().clone()
                            st["bf16_shadow"] = sh_chk
                            if not p.is_inference():
                                p._gmoe_bf16_shadow = sh_chk  # type: ignore[attr-defined]
                                p._gmoe_bf16_shadow_ver = (  # type: ignore[attr-defined]
                                    -1 if (sharded_unsynced and int(st.get("step", 0)) > 0) else p._version
                                )
                        elif not hasattr(p, "_gmoe_bf16_shadow") and not p.is_inference():
                            p._gmoe_bf16_shadow = sh_chk  # type: ignore[attr-defined]
                            p._gmoe_bf16_shadow_ver = (  # type: ignore[attr-defined]
                                -1 if (sharded_unsynced and int(st.get("step", 0)) > 0) else p._version
                            )
                        if isinstance(st.get("bf16_shadow"), torch.Tensor) and not st["bf16_shadow"].is_inference():
                            st["bf16_shadow"]._gmoe_from_opt_shadow = True  # type: ignore[attr-defined]
                    else:
                        st.pop("bf16_shadow", None)
                    st["slice_start"] = dim_s0
                    st["slice_end"] = dim_s1
                    st.setdefault("step", 0)

                if owned_len <= 0:
                    continue

                master = st["master_param"]
                mv = st["exp_avg"]
                vv = st["exp_avg_sq"]
                off = 0
                while off < owned_len:
                    clen = min(CHUNK_ELEMS, owned_len - off)
                    chunks.append(
                        _ChunkRecord(
                            param=p,
                            master=master,
                            m=mv,
                            v=vv,
                            group_id=gid,
                            elem_offset=off,
                            elem_len=clen,
                            live_bf16=(live_bf16 or use_shadow),
                            is_sharded=is_sh,
                        )
                    )
                    off += clen

        self._chunks = chunks
        self._device = dev
        self._sharded_params = sharded_params
        n_groups = max(1, len(self.param_groups))
        seen_p: dict[int, int] = {}
        uniq_p: list[nn.Parameter] = []
        for ch in chunks:
            pid = id(ch.param)
            if pid not in seen_p:
                seen_p[pid] = len(uniq_p)
                uniq_p.append(ch.param)
        self._unique_params = uniq_p
        self._hp_pool.clear()
        self._grad_pool.clear()
        self._last_grad_sig = None
        self._last_hp_sig = None
        self._has_shared_grad_storage = False
        self._has_neg_grad = False
        self._neg_grad_staging = {}

        any_fake = any(_is_fake_tensor(p) for p in uniq_p)
        # #1901 P1-4e: Only allocate Triton GPU step/descriptor buffers when _HAS_TRITON is True so
        # CUDA-without-Triton never leaves stale 0 step buffers that rewind state_dict()!
        if _HAS_TRITON and dev is not None and dev.type == "cuda" and torch.cuda.is_available() and not any_fake:
            with _cuda_device_ctx(dev):
                self._rep_sq_buf = torch.zeros(1, device=dev, dtype=torch.float32)
                self._exp_sq_buf = torch.zeros(1, device=dev, dtype=torch.float32)
                self._total_norm_buf = torch.zeros(1, device=dev, dtype=torch.float32)
                self._clip_coef_buf = torch.ones(1, device=dev, dtype=torch.float32)
                self._step_buf = torch.tensor([self._cpu_step], device=dev, dtype=torch.int32)
                self._lr_buf = torch.zeros(n_groups, device=dev, dtype=torch.float32)
                self._wd_buf = torch.zeros(n_groups, device=dev, dtype=torch.float32)
                self._b1_buf = torch.zeros(n_groups, device=dev, dtype=torch.float32)
                self._b2_buf = torch.zeros(n_groups, device=dev, dtype=torch.float32)
                self._eps_buf = torch.zeros(n_groups, device=dev, dtype=torch.float32)
                if len(chunks) > 0:
                    n_c = len(chunks)
                    n_u = len(uniq_p)
                    m_ptrs = np.empty(n_c, dtype=np.int64)
                    l_ptrs = np.empty(n_c, dtype=np.int64)
                    mv_ptrs = np.empty(n_c, dtype=np.int64)
                    vv_ptrs = np.empty(n_c, dtype=np.int64)
                    lens = np.empty(n_c, dtype=np.int32)
                    gids = np.empty(n_c, dtype=np.int32)
                    ish = np.empty(n_c, dtype=np.int32)
                    pidx = np.empty(n_c, dtype=np.int32)
                    foff = np.empty(n_c, dtype=np.int64)
                    lflg = np.empty(n_c, dtype=np.int32)
                    mflg = np.empty(n_c, dtype=np.int32)
                    for i, ch in enumerate(chunks):
                        st_p = self.state[ch.param]
                        flat_s0, _ = self._flat_slice_from_state(ch.param, st_p, ch.is_sharded)
                        full_off = flat_s0 + ch.elem_offset
                        m_ptrs[i] = ch.master.data_ptr() + ch.elem_offset * 4
                        use_sh_p = (ch.param.dtype != torch.bfloat16) and self.bf16_weight_shadows and ("bf16_shadow" in st_p)
                        live_t = st_p["bf16_shadow"] if use_sh_p else ch.param
                        l_ptrs[i] = live_t.data_ptr() + full_off * live_t.element_size()
                        mv_ptrs[i] = ch.m.data_ptr() + ch.elem_offset * 4
                        vv_ptrs[i] = ch.v.data_ptr() + ch.elem_offset * 4
                        lens[i] = ch.elem_len
                        gids[i] = ch.group_id
                        ish[i] = 1 if ch.is_sharded else 0
                        pidx[i] = seen_p[id(ch.param)]
                        foff[i] = full_off
                        is_bf16_param = ch.param.dtype == torch.bfloat16
                        mflg[i] = 4 if is_bf16_param else 0
                        lflg[i] = (2 if ch.live_bf16 else 0) | mflg[i]
                    self._chunk_pidx = pidx
                    self._chunk_full_off = foff
                    self._chunk_live_flag = lflg
                    self._chunk_live_master_flag = mflg

                    p_steps_np = np.array([int(self.state[p].get("step", 0)) for p in uniq_p], dtype=np.int32)
                    self._master_ptrs = torch.from_numpy(m_ptrs).to(dev)
                    self._live_ptrs = torch.from_numpy(l_ptrs).to(dev)
                    self._m_ptrs = torch.from_numpy(mv_ptrs).to(dev)
                    self._v_ptrs = torch.from_numpy(vv_ptrs).to(dev)
                    self._chunk_lens = torch.from_numpy(lens).to(dev)
                    self._group_ids = torch.from_numpy(gids).to(dev)
                    self._is_sharded_buf = torch.from_numpy(ish).to(dev)
                    self._chunk_pidx_dev = torch.from_numpy(pidx).to(dev)
                    self._param_steps_buf = torch.from_numpy(p_steps_np).to(dev)
                    self._param_has_grad_dev = torch.zeros(n_u, device=dev, dtype=torch.int32)
                    self._chunk_steps_buf = torch.from_numpy(p_steps_np[pidx]).to(dev)
                    self._grad_ptrs = torch.zeros(n_c, device=dev, dtype=torch.int64)
                    self._flags = torch.zeros(n_c, device=dev, dtype=torch.int32)
                    self._is_bf16_grad = torch.zeros(n_c, device=dev, dtype=torch.int32)
                    self._rep_partials = torch.zeros(MAX_PERSISTENT_CTAS, device=dev, dtype=torch.float32)
                    self._exp_partials = torch.zeros(MAX_PERSISTENT_CTAS, device=dev, dtype=torch.float32)
                else:
                    self._param_steps_buf = None
                    self._param_has_grad_dev = None
                    self._chunk_pidx_dev = None
                    self._chunk_steps_buf = None
                cur_s = torch.cuda.current_stream(dev)
                if self._plan_ready_event is None:
                    self._plan_ready_event = torch.cuda.Event(enable_timing=False)
                self._plan_ready_event.record(cur_s)
                self._plan_stream_id = int(cur_s.cuda_stream)
                self._sync_hp_to_device_unlocked()
        else:
            self._param_steps_buf = None
            self._step_buf = None
            self._param_has_grad_dev = None
            self._chunk_pidx_dev = None
            self._chunk_steps_buf = None
            self._lr_buf = None
            self._wd_buf = None
            self._b1_buf = None
            self._b2_buf = None
            self._eps_buf = None
            self._plan_ready_event = None
            self._plan_stream_id = None
            self._hp_ready_event = None
            self._hp_stream_id = None
            self._grad_ready_event = None
            self._grad_stream_id = None

        self._last_plan_sig = self._compute_plan_sig()
        self._plan_built = True

    def _sync_hp_to_device_unlocked(self) -> None:
        if (
            self._lr_buf is None
            or self._wd_buf is None
            or self._b1_buf is None
            or self._b2_buf is None
            or self._eps_buf is None
        ):
            return
        sig = tuple(
            (
                float(g["lr"]),
                float(g["weight_decay"]),
                float(g["betas"][0]),
                float(g["betas"][1]),
                float(g["eps"]),
            )
            for g in self.param_groups
        )
        dev = self._lr_buf.device
        if sig == self._last_hp_sig:
            if not self._is_capturing() and self._hp_ready_event is not None and self._hp_stream_id is not None:
                with torch.cuda.device(dev):
                    cur_s = torch.cuda.current_stream(dev)
                    if int(cur_s.cuda_stream) != self._hp_stream_id:
                        cur_s.wait_event(self._hp_ready_event)
                        self._hp_stream_id = int(cur_s.cuda_stream)
            return
        n_g = len(sig)
        with torch.cuda.device(dev):
            if self._lr_buf.numel() != n_g:
                self._lr_buf = torch.zeros(n_g, device=dev, dtype=torch.float32)
                self._wd_buf = torch.zeros(n_g, device=dev, dtype=torch.float32)
                self._b1_buf = torch.zeros(n_g, device=dev, dtype=torch.float32)
                self._b2_buf = torch.zeros(n_g, device=dev, dtype=torch.float32)
                self._eps_buf = torch.zeros(n_g, device=dev, dtype=torch.float32)
                self._hp_pool.clear()

            if not self._is_capturing():
                cur_s = torch.cuda.current_stream(dev)
                host_hp, ev = self._hp_pool.acquire(
                    lambda: torch.empty((5, n_g), dtype=torch.float32, pin_memory=True)
                )
                for i, (lr, wd, b1, b2, ep) in enumerate(sig):
                    host_hp[0, i] = lr
                    host_hp[1, i] = wd
                    host_hp[2, i] = b1
                    host_hp[3, i] = b2
                    host_hp[4, i] = ep
                self._lr_buf.copy_(host_hp[0], non_blocking=True)
                self._wd_buf.copy_(host_hp[1], non_blocking=True)
                self._b1_buf.copy_(host_hp[2], non_blocking=True)
                self._b2_buf.copy_(host_hp[3], non_blocking=True)
                self._eps_buf.copy_(host_hp[4], non_blocking=True)
                ev.record(cur_s)
                if self._hp_ready_event is None:
                    self._hp_ready_event = torch.cuda.Event(enable_timing=False)
                self._hp_ready_event.record(cur_s)
                self._hp_stream_id = int(cur_s.cuda_stream)
                self._last_hp_sig = sig

    def sync_lrs_to_device(self) -> None:
        """Update static device hyperparam buffers (lr/wd/betas/eps) via event-fenced pinned staging (0 syncs!)."""
        if not self._is_capturing() and self._plan_built and self._compute_plan_sig() != self._last_plan_sig:
            self._plan_built = False
        self._init_state_and_plan()
        self._sync_hp_to_device_unlocked()

    def _refresh_grad_ptrs(self) -> None:
        if not self._chunks:
            return
        assert (
            self._grad_ptrs is not None
            and self._flags is not None
            and self._is_bf16_grad is not None
            and self._param_has_grad_dev is not None
        )
        sig = tuple(
            0
            if p.grad is None
            else (
                p.grad.data_ptr(),
                int(getattr(p.grad.untyped_storage(), "_cdata", 0) or p.grad.untyped_storage().data_ptr()),
                int(p.grad.storage_offset()),
                tuple(p.grad.shape),
                tuple(p.grad.stride()),
                p.grad.dtype,
                p.grad.is_contiguous(),
                p.grad.is_neg(),
                p.grad.is_conj(),
            )
            for p in self._unique_params
        )
        if self._is_capturing():
            if sig != self._last_grad_sig:
                raise RuntimeError(
                    "FusedExpertAdamW detected unrefreshed or changing param.grad pointers during CUDA graph capture; "
                    "warm up with persistent param.grad buffers (zero_grad_in_step=True or zero_grad(set_to_none=False)) "
                    "before capturing."
                )
            return
        dev = self._grad_ptrs.device
        # Also detect shared grad storage across ALL tracked param_groups (including empty-shard / frozen params)
        all_st_ids: set[int] = set()
        shared_any = False
        seen_all_p: set[int] = set()
        for g in self.param_groups:
            for p_chk in g["params"]:
                if id(p_chk) in seen_all_p or p_chk.grad is None or int(p_chk.grad.numel()) <= 0:
                    continue
                seen_all_p.add(id(p_chk))
                st_c = int(getattr(p_chk.grad.untyped_storage(), "_cdata", 0) or p_chk.grad.untyped_storage().data_ptr())
                if st_c in all_st_ids:
                    shared_any = True
                else:
                    all_st_ids.add(st_c)
        if sig == self._last_grad_sig and shared_any == self._has_shared_grad_storage:
            if self._grad_ready_event is not None and self._grad_stream_id is not None:
                with torch.cuda.device(dev):
                    cur_s = torch.cuda.current_stream(dev)
                    if int(cur_s.cuda_stream) != self._grad_stream_id:
                        cur_s.wait_event(self._grad_ready_event)
                        self._grad_stream_id = int(cur_s.cuda_stream)
            return
        np_u = len(self._unique_params)
        n_c = len(self._chunks)
        base_ptr = np.zeros(np_u, dtype=np.int64)
        el_sz = np.zeros(np_u, dtype=np.int64)
        is_bf = np.zeros(np_u, dtype=np.int32)
        has_g = np.zeros(np_u, dtype=bool)
        seen_grad_storages: set[int] = set()
        shared_grad = shared_any
        has_neg = False
        new_neg_staging: dict[int, torch.Tensor] = {}
        for pi, p in enumerate(self._unique_params):
            gr = p.grad
            if gr is None:
                continue
            if not gr.is_contiguous():
                raise ValueError("FusedExpertAdamW requires contiguous gradients")
            if gr.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"Unsupported grad dtype {gr.dtype}")
            if int(gr.numel()) > 0:
                st_ptr = int(getattr(gr.untyped_storage(), "_cdata", 0) or gr.untyped_storage().data_ptr())
                if st_ptr in seen_grad_storages:
                    shared_grad = True
                else:
                    seen_grad_storages.add(st_ptr)
            if gr.is_neg() or gr.is_conj():
                has_neg = True
                prev_stg = self._neg_grad_staging.get(pi)
                if (
                    isinstance(prev_stg, torch.Tensor)
                    and prev_stg.device == gr.device
                    and prev_stg.dtype == gr.dtype
                    and tuple(prev_stg.shape) == tuple(gr.shape)
                    and prev_stg.is_contiguous()
                ):
                    stg = prev_stg
                else:
                    stg = torch.empty(gr.shape, device=gr.device, dtype=gr.dtype)
                new_neg_staging[pi] = stg
                base_ptr[pi] = stg.data_ptr()
            else:
                base_ptr[pi] = gr.data_ptr()
            el_sz[pi] = gr.element_size()
            is_bf[pi] = 1 if gr.dtype == torch.bfloat16 else 0
            has_g[pi] = True

        self._has_shared_grad_storage = shared_grad
        self._has_neg_grad = has_neg
        self._neg_grad_staging = new_neg_staging

        pidx = self._chunk_pidx
        active = has_g[pidx]
        g_ptrs = np.where(active, base_ptr[pidx] + self._chunk_full_off * el_sz[pidx], 0).astype(np.int64, copy=False)
        bf = np.where(active, is_bf[pidx], 0).astype(np.int32, copy=False)
        fl = np.where(active, bf | self._chunk_live_flag, self._chunk_live_master_flag).astype(np.int32, copy=False)
        hg_i32 = has_g.astype(np.int32, copy=False)

        with torch.cuda.device(dev):
            cur_s = torch.cuda.current_stream(dev)
            (h_gptrs, h_fl, h_bf, h_hg), ev = self._grad_pool.acquire(
                lambda: (
                    torch.empty(n_c, dtype=torch.int64, pin_memory=True),
                    torch.empty(n_c, dtype=torch.int32, pin_memory=True),
                    torch.empty(n_c, dtype=torch.int32, pin_memory=True),
                    torch.empty(np_u, dtype=torch.int32, pin_memory=True),
                )
            )
            h_gptrs.copy_(torch.from_numpy(g_ptrs))
            h_fl.copy_(torch.from_numpy(fl))
            h_bf.copy_(torch.from_numpy(bf))
            h_hg.copy_(torch.from_numpy(hg_i32))
            self._grad_ptrs.copy_(h_gptrs, non_blocking=True)
            self._flags.copy_(h_fl, non_blocking=True)
            self._is_bf16_grad.copy_(h_bf, non_blocking=True)
            self._param_has_grad_dev.copy_(h_hg, non_blocking=True)
            ev.record(cur_s)
            if self._grad_ready_event is None:
                self._grad_ready_event = torch.cuda.Event(enable_timing=False)
            self._grad_ready_event.record(cur_s)
            self._grad_stream_id = int(cur_s.cuda_stream)
            self._last_grad_sig = sig

    def _materialize_neg_grads_if_needed(self) -> None:
        if not self._has_neg_grad:
            return
        for pi, stg in self._neg_grad_staging.items():
            if pi < len(self._unique_params):
                gr = self._unique_params[pi].grad
                if gr is not None:
                    stg.copy_(gr.resolve_neg().resolve_conj())

    def _infer_collective_device(self, *extra_vals: Any) -> torch.device:
        pure_nccl = _is_pure_nccl_pg(self.process_group)
        if self._device is not None and (not pure_nccl or self._device.type == "cuda"):
            return self._device
        if self._sharded_params and (not pure_nccl or self._sharded_params[0].device.type == "cuda"):
            return self._sharded_params[0].device
        first_any_dev: torch.device | None = None
        for g in self.param_groups:
            for p in g["params"]:
                if isinstance(p, torch.Tensor):
                    if p.device.type == "cuda":
                        return p.device
                    if first_any_dev is None:
                        first_any_dev = p.device
        for v in extra_vals:
            if isinstance(v, torch.Tensor):
                if v.device.type == "cuda":
                    return v.device
                if first_any_dev is None:
                    first_any_dev = v.device
        if pure_nccl and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if first_any_dev is not None:
            return first_any_dev
        return torch.device("cpu")

    def _comm_world_size(self) -> int:
        return _pg_world_size(self.process_group, self.shard_world_size)

    def _has_collective(self) -> bool:
        if _is_custom_pg(self.process_group):
            return bool(
                hasattr(self.process_group, "all_reduce")
                or hasattr(self.process_group, "all_gather_into_tensor")
            )
        return bool(dist.is_available() and dist.is_initialized())

    def _has_all_reduce_collective(self) -> bool:
        return self._has_collective()

    def _require_collective(self, reason: str) -> None:
        if not self._has_collective():
            raise RuntimeError(
                f"FusedShardedExpertAdamW with world_size={self.shard_world_size} > 1 requires an initialized "
                f"torch.distributed process group or explicit process_group for {reason}."
            )

    def _all_reduce_sum_(self, t: torch.Tensor, *, comm_ws: int | None = None) -> None:
        w_sz = self._comm_world_size() if comm_ws is None else int(comm_ws)
        if w_sz <= 1:
            return
        if not self._has_all_reduce_collective():
            raise RuntimeError(
                f"FusedExpertAdamW with world_size={w_sz} > 1 requires an initialized "
                f"torch.distributed process group or explicit process_group for multi-rank all_reduce."
            )
        if _is_custom_pg(self.process_group):
            if hasattr(self.process_group, "all_reduce"):
                w = self.process_group.all_reduce(t)
                _wait_work_handle(w)
                return
            if hasattr(self.process_group, "all_gather_into_tensor"):
                gathered = torch.empty((w_sz, *t.shape), device=t.device, dtype=t.dtype)
                w = self.process_group.all_gather_into_tensor(gathered.view(-1), t.contiguous().view(-1))
                _wait_work_handle(w)
                t.copy_(gathered.sum(dim=0))
                return
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=self.process_group)

    @torch.no_grad()
    def all_gather_expert_params(self) -> None:
        """Synchronize ZeRO-1 sharded 3D expert parameters across all ranks (even or uneven ``E``)."""
        if not self.shard_3d_experts or self.shard_world_size <= 1:
            return
        # #1716 #4 (:1481): Ensure plan & _sharded_params are initialized even right after __init__ / load_state_dict!
        if not self._is_capturing() and self._plan_built and self._compute_plan_sig() != self._last_plan_sig:
            self._plan_built = False
        self._init_state_and_plan()
        if not self._sharded_params:
            return
        self._require_collective("all_gather_expert_params")
        if not self._is_capturing():
            self._sync_external_live_bf16_to_master(self._sharded_params)
        use_custom = _is_custom_pg(self.process_group) and hasattr(self.process_group, "all_gather_into_tensor")
        w_sz = self.shard_world_size
        for p in self._sharded_params:
            e_tot = int(p.shape[0])
            e0, e1 = expert_shard_range(e_tot, self.shard_rank, w_sz)
            if e_tot % w_sz == 0:
                local_slice = p.detach()[e0:e1].contiguous().clone()
                if use_custom:
                    w_ag = self.process_group.all_gather_into_tensor(p.detach(), local_slice)
                    _wait_work_handle(w_ag)
                else:
                    dist.all_gather_into_tensor(p.detach(), local_slice, group=self.process_group)
            else:
                max_e = _cdiv(e_tot, w_sz)
                local_pad = torch.zeros((max_e, *p.shape[1:]), device=p.device, dtype=p.dtype)
                if e1 > e0:
                    local_pad[: (e1 - e0)].copy_(p.detach()[e0:e1])
                full_pad = torch.empty((w_sz * max_e, *p.shape[1:]), device=p.device, dtype=p.dtype)
                if use_custom:
                    w_ag = self.process_group.all_gather_into_tensor(full_pad, local_pad)
                    _wait_work_handle(w_ag)
                else:
                    dist.all_gather_into_tensor(full_pad, local_pad, group=self.process_group)
                p_det = p.detach()
                for r in range(w_sz):
                    er0, er1 = expert_shard_range(e_tot, r, w_sz)
                    if er1 > er0:
                        p_det[er0:er1].copy_(full_pad[r * max_e : r * max_e + (er1 - er0)])
            if p.dtype == torch.bfloat16 and p in self.state and "master_param" in self.state[p]:
                st_p = self.state[p]
                st_p["_last_live_ver"] = 0 if p.is_inference() else int(p._version)
                st_p.pop("_last_owned_live_snap", None)
            sh = getattr(p, "_gmoe_bf16_shadow", None)
            if isinstance(sh, torch.Tensor) and not sh.is_inference():
                sh.copy_(p.detach().to(sh.dtype))
                if not p.is_inference():
                    p._gmoe_bf16_shadow_ver = p._version  # type: ignore[attr-defined]
                    p._gmoe_shadow_from_ag = True  # type: ignore[attr-defined]

    @property
    def last_total_norm(self) -> torch.Tensor | None:
        if not self._last_norm_valid:
            return None
        return self._total_norm_buf

    def _update_owned_live_snap_after_step(self, p: nn.Parameter, st_p: dict[str, Any], is_sh: bool) -> None:
        st_p["_last_live_ver"] = 0 if p.is_inference() else int(p._version)
        st_p.pop("_last_owned_live_snap", None)

    def _sync_external_live_bf16_to_master(
        self,
        params: Sequence[nn.Parameter] | None = None,
        *,
        allow_host_sync: bool = True,
    ) -> None:
        """If a BF16 live parameter was mutated externally (e.g. ``p[0].fill_(2.0)`` or ``model.load_state_dict``),
        elementwise-sync ONLY diverged elements into ``state[p]['master_param']`` (#1901 P1-4a)."""
        if params is None:
            params = [
                p
                for g in self.param_groups
                for p in g["params"]
                if p.dtype == torch.bfloat16 and p in self.state
            ]
        sharded_ids = {id(sp) for sp in self._sharded_params}
        seen: set[int] = set()
        for p in params:
            pid = id(p)
            if pid in seen or p.dtype != torch.bfloat16 or p.is_inference():
                continue
            seen.add(pid)
            st_p = self.state.get(p)
            if st_p is None or "master_param" not in st_p:
                continue
            cur_ver = int(p._version)
            if cur_ver != int(st_p.get("_last_live_ver", -1)):
                is_sh = (pid in sharded_ids) or self._is_param_sharded(p)
                s0, s1 = self._flat_slice_from_state(p, st_p, is_sh)
                if s1 > s0:
                    _sync_elementwise_bf16_to_master_(
                        st_p["master_param"], p.detach().view(-1)[s0:s1]
                    )
                st_p["_last_live_ver"] = cur_ver
                st_p.pop("_last_owned_live_snap", None)

    def _ensure_stale_shadows_synced_before_step(self, updated: Sequence[nn.Parameter] | None = None) -> None:
        """If a parameter was mutated externally before step(), sync its BF16 master or BF16 shadow from live storage
        BEFORE the kernel so even a skipped/0-LR step NEVER clobbers live edits or stamps a stale shadow fresh."""
        self._sync_external_live_bf16_to_master(updated, allow_host_sync=not self._is_capturing())
        if not self.bf16_weight_shadows:
            return
        if updated is None:
            updated = self._unique_params
        sharded_ids = {id(sp) for sp in self._sharded_params}
        for p in updated:
            if p.is_inference():
                continue
            sh = getattr(p, "_gmoe_bf16_shadow", None)
            if isinstance(sh, torch.Tensor) and getattr(p, "_gmoe_bf16_shadow_ver", -1) != p._version:
                if (id(p) in sharded_ids) and self.shard_world_size > 1 and not self.sync_params_after_step:
                    # NEVER overwrite prefetched non-owned slices on ZeRO-1 sharded params (#1636 P1 #1)!
                    st_p = self.state.get(p)
                    if st_p is not None and "slice_start" in st_p and "slice_end" in st_p:
                        s0 = int(st_p["slice_start"])
                        s1 = int(st_p["slice_end"])
                        if s1 > s0:
                            sh[s0:s1].copy_(p.detach()[s0:s1].to(torch.bfloat16))
                    p._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
                    p._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
                else:
                    sh.copy_(p.detach().to(torch.bfloat16))
                    p._gmoe_bf16_shadow_ver = p._version  # type: ignore[attr-defined]

    def bump_versions_after_graph_replay(self) -> None:
        """Increment parameter version counters & BF16 shadow stamps after CUDAGraph replay (0 syncs! #1359/#1392/#1813)."""
        if not self._unique_params:
            return
        updated = [p for p in self._unique_params if p.grad is not None and not p.is_inference()]
        if updated:
            # NOTE (#1813 #4a): External edits MUST be synced BEFORE graph.replay() (via _ensure_stale_shadows_synced_before_step);
            # NEVER sync live BF16 -> FP32 master AFTER graph.replay(), which would clobber FP32 master precision!
            torch.autograd.graph.increment_version(updated)
            sharded_ids = {id(sp) for sp in self._sharded_params}
            for p in updated:
                is_sh = id(p) in sharded_ids
                if p.dtype == torch.bfloat16 and p in self.state and "master_param" in self.state[p]:
                    self._update_owned_live_snap_after_step(p, self.state[p], is_sh)
                if is_sh and self.shard_world_size > 1 and not self.sync_params_after_step:
                    p._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
                    if hasattr(p, "_gmoe_bf16_shadow"):
                        p._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
                elif hasattr(p, "_gmoe_bf16_shadow") and self.bf16_weight_shadows:
                    p._gmoe_bf16_shadow_ver = p._version  # type: ignore[attr-defined]

    def step_with_grad_scaler(self, scaler: Any, *args: Any, **kwargs: Any):
        """Convenience wrapper invoking ``scaler.step(self, *args, **kwargs)`` with cross-rank overflow safety."""
        self._active_scaler_hint = scaler
        try:
            return scaler.step(self, *args, **kwargs)
        finally:
            self._active_scaler_hint = None

    def _zero_all_tracked_grads(self) -> None:
        seen_z: set[int] = set()
        for p in self._unique_params:
            seen_z.add(id(p))
            if p.grad is not None:
                p.grad.zero_()
        for sp in self._sharded_params:
            seen_z.add(id(sp))
            if sp.grad is not None:
                sp.grad.zero_()
        for g in self.param_groups:
            for p in g["params"]:
                if id(p) not in seen_z and p.grad is not None:
                    seen_z.add(id(p))
                    p.grad.zero_()

    @staticmethod
    def _parse_scalar_or_1elem(
        val: Any,
        name: str,
        dev: torch.device | None,
    ) -> tuple[torch.Tensor | None, float | None]:
        """Validate scalar / 1-element tensor without host sync when ``dev`` & ``val`` are on CUDA."""
        if val is None:
            return None, None
        if isinstance(val, torch.Tensor):
            if val.numel() != 1:
                raise ValueError(f"{name} must be scalar/1-elem, got shape {tuple(val.shape)}")
            if dev is not None and dev.type == "cuda" and val.is_cuda:
                t_dev = (
                    val.reshape(1)
                    if (val.device == dev and val.dtype == torch.float32)
                    else val.reshape(1).to(device=dev, dtype=torch.float32)
                )
                return t_dev, None
            fv = float(val.item())
            t_dev = (
                torch.full((1,), fv, device=dev, dtype=torch.float32)
                if (dev is not None and dev.type == "cuda")
                else None
            )
            return t_dev, fv
        fv = float(val)
        t_dev = (
            torch.full((1,), fv, device=dev, dtype=torch.float32)
            if (dev is not None and dev.type == "cuda")
            else None
        )
        return t_dev, fv

    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        external_clip_coef: torch.Tensor | float | None = None,
        grad_scale: torch.Tensor | float | None = None,
        found_inf: torch.Tensor | float | int | None = None,
    ):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        capturing = self._is_capturing()
        if not capturing and self._plan_built and self._compute_plan_sig() != self._last_plan_sig:
            self._plan_built = False
        self._init_state_and_plan()
        capturing = self._is_capturing()

        # #1813 #4a (:1730): Sync external BF16-live edits BEFORE kernel even when capturing!
        self._sync_external_live_bf16_to_master(self._unique_params, allow_host_sync=not capturing)

        eff_grad_scale = grad_scale if grad_scale is not None else getattr(self, "grad_scale", None)
        eff_found_inf = found_inf if found_inf is not None else getattr(self, "found_inf", None)
        scaler_hint = getattr(self, "_active_scaler_hint", None)
        need_scaler_sync = bool(
            scaler_hint is not None or eff_found_inf is not None or eff_grad_scale is not None
        )

        # #1716 #4 + #1813 #4b + #1901 P1-4e: Whenever comm_world_size > 1 has a collective (including
        # gather-only custom PGs, shard_world_size == 1 with explicit multi-rank process_group, gradless ranks,
        # heterogeneous ranks, or empty chunks!), ALL ranks execute ONE matching 3-float
        # [clean_rep, clean_exp, local_bad] reduction so norms, overflow skips, & GradScaler scales never diverge!
        comm_w = self._comm_world_size()
        has_sharded_multi = bool(
            self.shard_3d_experts
            and self.shard_world_size > 1
            and len(self._sharded_params) > 0
        )
        if has_sharded_multi:
            if self.max_grad_norm > 0.0 and external_clip_coef is None:
                self._require_collective("max_grad_norm > 0 with sharded 3D experts")
            if self.sync_params_after_step:
                self._require_collective("sync_params_after_step with sharded 3D experts")
        need_multi_rank_collective = bool(
            comm_w > 1
            and (
                self._has_all_reduce_collective()
                or (has_sharded_multi and self.max_grad_norm > 0.0 and external_clip_coef is None)
            )
        )

        # Rank owning 0 chunks (e.g. E=1, world_size=2 on rank 0 or frozen params) MUST still participate in collectives!
        if not self._chunks:
            c_dev = self._infer_collective_device(eff_grad_scale, eff_found_inf, external_clip_coef)
            ext_t0, ext_f0 = self._parse_scalar_or_1elem(external_clip_coef, "external_clip_coef", c_dev)
            gs_t0, gs_f0 = self._parse_scalar_or_1elem(eff_grad_scale, "grad_scale", c_dev)
            fi_t0, fi_f0 = self._parse_scalar_or_1elem(eff_found_inf, "found_inf", c_dev)
            if c_dev.type == "cuda":
                with _cuda_device_ctx(c_dev):
                    bad_0 = torch.zeros(1, device=c_dev, dtype=torch.bool)
                    if ext_t0 is not None:
                        bad_0 = bad_0 | (~torch.isfinite(ext_t0)) | (ext_t0 <= 0.0)
                    if gs_t0 is not None:
                        bad_0 = bad_0 | (~torch.isfinite(gs_t0)) | (gs_t0 <= 0.0)
                    if fi_t0 is not None:
                        bad_0 = bad_0 | (~torch.isfinite(fi_t0)) | (fi_t0 != 0.0)
                    if need_multi_rank_collective:
                        z2 = torch.zeros(2, device=c_dev, dtype=torch.float32)
                        sync_v0 = torch.cat([z2, bad_0.to(torch.float32)], dim=0)
                        self._all_reduce_sum_(sync_v0, comm_ws=comm_w)
                        tot_sq0 = (sync_v0[0:1] / float(comm_w)) + sync_v0[1:2]
                        any_bad0 = (
                            bad_0
                            | (sync_v0[2:3] > 0.0)
                            | (~torch.isfinite(sync_v0[2:3]))
                            | (~torch.isfinite(tot_sq0))
                        )
                        if external_clip_coef is None:
                            norm0 = torch.where(
                                any_bad0,
                                torch.full_like(tot_sq0, float("nan")),
                                tot_sq0.clamp_min(0.0).sqrt(),
                            )
                            if self._total_norm_buf is not None:
                                self._total_norm_buf.copy_(norm0)
                            else:
                                self._total_norm_buf = norm0
                            self._last_norm_valid = True
                        else:
                            self._last_norm_valid = False
                    else:
                        any_bad0 = bad_0
                        self._last_norm_valid = False
                    if need_scaler_sync:
                        _sync_amp_grad_scaler_state(self, any_bad0, c_dev, explicit_scaler=scaler_hint)
            else:
                bad_b0 = False
                if ext_f0 is not None and ((not math.isfinite(ext_f0)) or ext_f0 <= 0.0):
                    bad_b0 = True
                if gs_f0 is not None and ((not math.isfinite(gs_f0)) or gs_f0 <= 0.0):
                    bad_b0 = True
                if fi_f0 is not None and ((not math.isfinite(fi_f0)) or fi_f0 != 0.0):
                    bad_b0 = True
                if need_multi_rank_collective:
                    sync_v0 = torch.tensor([0.0, 0.0, 1.0 if bad_b0 else 0.0], device=c_dev, dtype=torch.float32)
                    self._all_reduce_sum_(sync_v0, comm_ws=comm_w)
                    tot_sq_f0 = (float(sync_v0[0].item()) / float(comm_w)) + float(sync_v0[1].item())
                    any_b0 = (
                        bad_b0
                        or (float(sync_v0[2].item()) > 0.0)
                        or (not math.isfinite(float(sync_v0[2].item())))
                        or (not math.isfinite(tot_sq_f0))
                    )
                    if external_clip_coef is None:
                        norm_v0 = float("nan") if any_b0 else math.sqrt(max(0.0, tot_sq_f0))
                        self._total_norm_buf = torch.tensor([norm_v0], dtype=torch.float32)
                        self._last_norm_valid = True
                    else:
                        self._last_norm_valid = False
                else:
                    any_b0 = bad_b0
                    self._last_norm_valid = False
                if need_scaler_sync:
                    _sync_amp_grad_scaler_state(self, any_b0, c_dev, explicit_scaler=scaler_hint)
            if self.zero_grad_in_step:
                self._zero_all_tracked_grads()
            if self.sync_params_after_step and self.shard_3d_experts:
                self.all_gather_expert_params()
            return loss

        if (
            _HAS_TRITON
            and self._device is not None
            and self._device.type == "cuda"
            and torch.cuda.is_available()
            and not any(_is_fake_tensor(p) for p in self._unique_params)
        ):
            dev = self._device
            with _cuda_device_ctx(dev):
                cur_s = torch.cuda.current_stream(dev)
                if not capturing and self._plan_ready_event is not None and self._plan_stream_id is not None:
                    if int(cur_s.cuda_stream) != self._plan_stream_id:
                        cur_s.wait_event(self._plan_ready_event)
                        self._plan_stream_id = int(cur_s.cuda_stream)
                self._refresh_grad_ptrs()
                self._materialize_neg_grads_if_needed()
                if not capturing:
                    self._sync_hp_to_device_unlocked()
                n_chunks = len(self._chunks)
                n_params = len(self._unique_params)
                n_norm_ctas = min(MAX_PERSISTENT_CTAS, n_chunks)
                n_adamw_ctas = min(MAX_ADAMW_CTAS, n_chunks)

                assert (
                    self._step_buf is not None
                    and self._clip_coef_buf is not None
                    and self._param_steps_buf is not None
                    and self._param_has_grad_dev is not None
                    and self._chunk_pidx_dev is not None
                    and self._chunk_steps_buf is not None
                )

                ext_dev, ext_f = self._parse_scalar_or_1elem(external_clip_coef, "external_clip_coef", dev)
                gs_dev, gs_f = self._parse_scalar_or_1elem(eff_grad_scale, "grad_scale", dev)
                fi_dev, fi_f = self._parse_scalar_or_1elem(eff_found_inf, "found_inf", dev)

                cpu_known_skip = False
                if ext_f is not None and ((not math.isfinite(ext_f)) or ext_f <= 0.0):
                    cpu_known_skip = True
                if gs_f is not None and ((not math.isfinite(gs_f)) or gs_f <= 0.0):
                    cpu_known_skip = True
                if fi_f is not None and ((not math.isfinite(fi_f)) or fi_f != 0.0):
                    cpu_known_skip = True

                updated = (
                    [p for p in self._unique_params if p.grad is not None and not p.is_inference()]
                    if not capturing
                    else []
                )
                if updated and not cpu_known_skip:
                    self._ensure_stale_shadows_synced_before_step(updated)

                # #1813 #4b (:186, 1863): Compute inv_s BEFORE norm^2 kernel so g * inv_s never overflows g^2 in FP32!
                if gs_dev is not None:
                    bad_gs = (~torch.isfinite(gs_dev)) | (gs_dev <= 0.0)
                    inv_s = torch.where(bad_gs, torch.zeros_like(gs_dev), gs_dev.double().reciprocal().float())
                    inv_s_addr = int(inv_s.data_ptr())
                else:
                    bad_gs = None
                    inv_s = None
                    inv_s_addr = 0

                # ALWAYS run norm^2 + finiteness check over active chunks even when external_clip_coef is given (#1635 #5d)!
                assert (
                    self._rep_partials is not None
                    and self._exp_partials is not None
                    and self._rep_sq_buf is not None
                    and self._exp_sq_buf is not None
                    and self._total_norm_buf is not None
                    and self._is_sharded_buf is not None
                )
                ck_n = _grad_norm_chunk_sq_kernel[(n_norm_ctas,)](
                    self._grad_ptrs, self._chunk_lens, self._is_bf16_grad, self._is_sharded_buf,
                    self._rep_partials, self._exp_partials, n_chunks, inv_s_addr, BLOCK=NORM_BLOCK, num_warps=8,
                )
                _record_compiled(("grad_norm_chunk_sq", NORM_BLOCK), ck_n)
                ck_r = _reduce_sq_partials_kernel[(1,)](
                    self._rep_partials, self._exp_partials, self._rep_sq_buf, self._exp_sq_buf,
                    n_norm_ctas, BLOCK_P=MAX_PERSISTENT_CTAS, num_warps=4,
                )
                _record_compiled(("reduce_sq_partials", MAX_PERSISTENT_CTAS), ck_r)

                if gs_dev is None and fi_dev is None and not need_multi_rank_collective and not need_scaler_sync:
                    # Fast single-GPU / CUDAGraph hot path: 1-CTA fused finalize/sanitize kernel (0 extra launches!)
                    if ext_dev is not None:
                        self._last_norm_valid = False
                        ck_san = _sanitize_ext_with_norm_kernel[(1,)](
                            ext_dev, self._rep_sq_buf, self._exp_sq_buf, self._clip_coef_buf, self._step_buf, num_warps=1,
                        )
                        _record_compiled(("sanitize_clip_coef",), ck_san)
                        clip_buf = self._clip_coef_buf
                    else:
                        self._last_norm_valid = not (self.shard_3d_experts and self.shard_world_size > 1 and len(self._sharded_params) > 0)
                        ck_f = _finalize_clip_coef_kernel[(1,)](
                            self._rep_sq_buf, self._exp_sq_buf, self._total_norm_buf, self._clip_coef_buf,
                            self._step_buf, self.max_grad_norm, 1e-6, num_warps=1,
                        )
                        _record_compiled(("finalize_clip_coef",), ck_f)
                        clip_buf = self._clip_coef_buf
                else:
                    # AMP GradScaler / found_inf / multi-rank path (0 host syncs on GPU!):
                    if bad_gs is None or inv_s is None:
                        bad_gs = torch.zeros(1, device=dev, dtype=torch.bool)
                        inv_s = torch.ones(1, device=dev, dtype=torch.float32)
                    rep_sq_u = self._rep_sq_buf
                    exp_sq_u = self._exp_sq_buf

                    bad_fi = (
                        ((~torch.isfinite(fi_dev)) | (fi_dev != 0.0))
                        if fi_dev is not None
                        else torch.zeros(1, device=dev, dtype=torch.bool)
                    )
                    bad_ext = (
                        ((~torch.isfinite(ext_dev)) | (ext_dev <= 0.0))
                        if ext_dev is not None
                        else torch.zeros(1, device=dev, dtype=torch.bool)
                    )
                    local_bad = bad_gs | bad_fi | bad_ext | (~torch.isfinite(rep_sq_u)) | (~torch.isfinite(exp_sq_u))

                    if need_multi_rank_collective:
                        clean_rep_raw = torch.where(torch.isfinite(rep_sq_u), rep_sq_u, torch.zeros_like(rep_sq_u))
                        clean_exp_raw = torch.where(torch.isfinite(exp_sq_u), exp_sq_u, torch.zeros_like(exp_sq_u))
                        if self.shard_world_size > 1:
                            send_rep = clean_rep_raw
                            send_exp = clean_exp_raw
                        else:
                            send_rep = clean_rep_raw + clean_exp_raw
                            send_exp = torch.zeros_like(clean_exp_raw)
                        sync_vec = torch.cat([send_rep, send_exp, local_bad.to(torch.float32)], dim=0)
                        self._all_reduce_sum_(sync_vec, comm_ws=comm_w)
                        rep_sq_global = sync_vec[0:1] / float(comm_w)
                        exp_sq_global = sync_vec[1:2]
                        any_bad = (
                            local_bad
                            | (sync_vec[2:3] > 0.0)
                            | (~torch.isfinite(sync_vec[2:3]))
                            | (~torch.isfinite(rep_sq_global))
                            | (~torch.isfinite(exp_sq_global))
                        )
                    else:
                        rep_sq_global = rep_sq_u
                        exp_sq_global = exp_sq_u
                        any_bad = local_bad

                    if ext_dev is not None:
                        self._last_norm_valid = False
                        coef = torch.where(any_bad, torch.zeros_like(ext_dev), ext_dev * inv_s)
                    else:
                        self._last_norm_valid = need_multi_rank_collective or not (
                            self.shard_3d_experts and self.shard_world_size > 1 and len(self._sharded_params) > 0
                        )
                        tot_sq = rep_sq_global + exp_sq_global
                        norm_t = torch.where(
                            any_bad,
                            torch.full_like(tot_sq, float("nan")),
                            torch.sqrt(tot_sq.clamp_min(0.0)),
                        )
                        self._total_norm_buf.copy_(norm_t)
                        any_bad = any_bad | (~torch.isfinite(norm_t))
                        raw_c = (
                            torch.clamp(self.max_grad_norm / (norm_t + 1e-6), max=1.0)
                            if self.max_grad_norm > 0.0
                            else torch.ones_like(norm_t)
                        )
                        coef = torch.where(any_bad, torch.zeros_like(raw_c), raw_c * inv_s)

                    if need_scaler_sync:
                        _sync_amp_grad_scaler_state(self, any_bad, dev, explicit_scaler=scaler_hint)

                    self._clip_coef_buf.copy_(coef)
                    self._step_buf.add_(
                        torch.where(coef > 0.0, torch.ones_like(self._step_buf), torch.zeros_like(self._step_buf))
                    )
                    clip_buf = self._clip_coef_buf

                ck_ps = _advance_param_steps_kernel[(1,)](
                    self._param_steps_buf, self._param_has_grad_dev, self._chunk_pidx_dev, self._chunk_steps_buf,
                    clip_buf, n_params, n_chunks, BLOCK=ADAMW_BLOCK, num_warps=4,
                )
                _record_compiled(("advance_param_steps", ADAMW_BLOCK), ck_ps)

                in_kernel_zero_grad = bool(
                    self.zero_grad_in_step and not self._has_shared_grad_storage and not self._has_neg_grad
                )
                ck_a = _fused_adamw_chunk_kernel[(n_adamw_ctas,)](
                    self._master_ptrs, self._live_ptrs, self._grad_ptrs, self._m_ptrs, self._v_ptrs,
                    self._chunk_lens, self._group_ids, self._flags,
                    self._lr_buf, self._wd_buf, self._b1_buf, self._b2_buf, self._eps_buf,
                    clip_buf, self._chunk_steps_buf, n_chunks,
                    1 if capturing else 0,
                    HAS_CLIP=True, ZERO_GRAD=in_kernel_zero_grad,
                    BLOCK=ADAMW_BLOCK, num_warps=4,
                )
                _record_compiled(("fused_adamw_chunk", True, in_kernel_zero_grad, ADAMW_BLOCK), ck_a)

                # #1545 (:937) + #1716 #4 + #1813 #4c: Zero full p.grad on sharded / shared-storage / _neg_view grads!
                if self.zero_grad_in_step:
                    if self._has_shared_grad_storage or self._has_neg_grad:
                        self._zero_all_tracked_grads()
                    elif self._sharded_params:
                        for sp in self._sharded_params:
                            if sp.grad is not None:
                                sp.grad.zero_()

                if updated and not cpu_known_skip:
                    torch.autograd.graph.increment_version(updated)
                    sharded_ids = {id(sp) for sp in self._sharded_params}
                    for p in updated:
                        is_sh = id(p) in sharded_ids
                        if p.dtype == torch.bfloat16 and p in self.state and "master_param" in self.state[p]:
                            self._update_owned_live_snap_after_step(p, self.state[p], is_sh)
                        if is_sh and self.shard_world_size > 1 and not self.sync_params_after_step:
                            p._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
                            if hasattr(p, "_gmoe_bf16_shadow"):
                                p._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
                        elif hasattr(p, "_gmoe_bf16_shadow") and self.bf16_weight_shadows:
                            p._gmoe_bf16_shadow_ver = p._version  # type: ignore[attr-defined]
                if self.sync_params_after_step and self.shard_3d_experts:
                    self.all_gather_expert_params()
                return loss

        # =========================================================================
        # Exact CPU / Reference Fallback (per-param step, unconditional NaN/Inf skip)
        # =========================================================================
        _, ext_cpu = self._parse_scalar_or_1elem(external_clip_coef, "external_clip_coef", None)
        _, gs_cpu = self._parse_scalar_or_1elem(eff_grad_scale, "grad_scale", None)
        _, fi_cpu = self._parse_scalar_or_1elem(eff_found_inf, "found_inf", None)

        bad_gs_cpu = gs_cpu is not None and ((not math.isfinite(gs_cpu)) or gs_cpu <= 0.0)
        inv_scale_cpu = 1.0 if gs_cpu is None else (0.0 if bad_gs_cpu else (1.0 / gs_cpu))
        bad_fi_cpu = fi_cpu is not None and ((not math.isfinite(fi_cpu)) or fi_cpu != 0.0)
        bad_ext_cpu = ext_cpu is not None and ((not math.isfinite(ext_cpu)) or ext_cpu <= 0.0)

        # Sync any stale BF16 shadows from externally mutated FP32 params before stepping
        cpu_updated = [p for p in self._unique_params if p.grad is not None and not p.is_inference()]
        if cpu_updated and not (bad_gs_cpu or bad_fi_cpu or bad_ext_cpu):
            self._ensure_stale_shadows_synced_before_step(cpu_updated)

        if any(_is_fake_tensor(p) or _is_fake_tensor(p.grad) for p in self._unique_params):
            seen_fk: set[int] = set()
            for ch in self._chunks:
                pid = id(ch.param)
                if pid in seen_fk or ch.param.grad is None:
                    continue
                seen_fk.add(pid)
                st_p = self.state[ch.param]
                step_i = int(st_p.get("step", 0)) + 1
                st_p["step"] = step_i
                if step_i > self._cpu_step:
                    self._cpu_step = step_i
                group = self.param_groups[ch.group_id]
                lr_f = float(group["lr"])
                wd_f = float(group["weight_decay"])
                b1_f, b2_f = float(group["betas"][0]), float(group["betas"][1])
                eps_f = float(group["eps"])
                bc1_f = 1.0 - (b1_f ** step_i)
                bc2_f = 1.0 - (b2_f ** step_i)
                s0, s1 = self._flat_slice_from_state(ch.param, st_p, ch.is_sharded)
                g_fk = ch.param.grad.resolve_neg().resolve_conj().view(-1)[s0:s1].float() * inv_scale_cpu
                ch.master.mul_(1.0 - lr_f * wd_f)
                ch.m.mul_(b1_f).add_(g_fk, alpha=1.0 - b1_f)
                ch.v.mul_(b2_f).addcmul_(g_fk, g_fk, value=1.0 - b2_f)
                denom_fk = (ch.v.sqrt() / math.sqrt(bc2_f)).add_(eps_f)
                ch.master.addcdiv_(ch.m, denom_fk, value=-(lr_f / bc1_f))
                if ch.live_bf16:
                    target_fk = st_p["bf16_shadow"] if "bf16_shadow" in st_p else ch.param
                    target_fk.view(-1)[s0:s1].copy_(ch.master.to(torch.bfloat16))
            if self.zero_grad_in_step:
                self._zero_all_tracked_grads()
            return loss

        rep_sq = 0.0
        exp_sq = 0.0
        any_nonfinite_grad = False
        seen_norm: set[int] = set()
        for ch in self._chunks:
            pid = id(ch.param)
            if pid in seen_norm or ch.param.grad is None:
                continue
            seen_norm.add(pid)
            gr_raw = ch.param.grad
            gr = gr_raw.resolve_neg().resolve_conj() if (gr_raw.is_neg() or gr_raw.is_conj()) else gr_raw
            if not gr.is_contiguous():
                raise ValueError("FusedExpertAdamW requires contiguous gradients")
            if gr.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"Unsupported grad dtype {gr.dtype}")
            s0, s1 = self._flat_slice_from_state(ch.param, self.state[ch.param], ch.is_sharded)
            gv = gr.view(-1)[s0:s1].float()
            if not bool(torch.isfinite(gv).all().item()):
                any_nonfinite_grad = True
            else:
                if inv_scale_cpu != 1.0:
                    gv = gv * inv_scale_cpu
                if not bool(torch.isfinite(gv).all().item()):
                    any_nonfinite_grad = True
            sq_p = float("nan") if any_nonfinite_grad else float(gv.pow(2).sum().item())
            if ch.is_sharded:
                exp_sq += sq_p
            else:
                rep_sq += sq_p

        local_bad_cpu = (
            any_nonfinite_grad
            or bad_gs_cpu
            or bad_fi_cpu
            or bad_ext_cpu
            or (not math.isfinite(rep_sq))
            or (not math.isfinite(exp_sq))
        )
        c_dev_cpu = self._infer_collective_device(eff_grad_scale, eff_found_inf, external_clip_coef)
        if need_multi_rank_collective:
            c_rep = 0.0 if not math.isfinite(rep_sq) else rep_sq
            c_exp = 0.0 if not math.isfinite(exp_sq) else exp_sq
            if self.shard_world_size > 1:
                s_rep_cpu, s_exp_cpu = c_rep, c_exp
            else:
                s_rep_cpu, s_exp_cpu = (c_rep + c_exp), 0.0
            sync_t = torch.tensor(
                [s_rep_cpu, s_exp_cpu, 1.0 if local_bad_cpu else 0.0],
                device=c_dev_cpu,
                dtype=torch.float32,
            )
            self._all_reduce_sum_(sync_t, comm_ws=comm_w)
            rep_sq = float(sync_t[0].item()) / float(comm_w)
            exp_sq = float(sync_t[1].item())
            any_bad_cpu = (
                local_bad_cpu
                or (float(sync_t[2].item()) > 0.0)
                or (not math.isfinite(float(sync_t[2].item())))
                or (not math.isfinite(rep_sq))
                or (not math.isfinite(exp_sq))
            )
        else:
            any_bad_cpu = local_bad_cpu

        if ext_cpu is not None:
            unscaled_clip = 0.0 if any_bad_cpu else ext_cpu
            self._last_norm_valid = False
        else:
            self._last_norm_valid = need_multi_rank_collective or not (
                self.shard_3d_experts and self.shard_world_size > 1 and len(self._sharded_params) > 0
            )
            tot_sq = rep_sq + exp_sq
            norm = math.sqrt(tot_sq) if (not any_bad_cpu and not math.isnan(tot_sq) and tot_sq >= 0.0) else float("nan")
            self._total_norm_buf = torch.tensor([norm], dtype=torch.float32)
            is_bad = any_bad_cpu or math.isnan(norm) or math.isinf(norm)
            if is_bad:
                unscaled_clip = 0.0
            elif self.max_grad_norm > 0.0:
                unscaled_clip = min(1.0, self.max_grad_norm / (norm + 1e-6))
            else:
                unscaled_clip = 1.0

        clip_coef = unscaled_clip * inv_scale_cpu
        step_bad_cpu = bool(any_bad_cpu or clip_coef <= 0.0 or not math.isfinite(clip_coef))
        if need_scaler_sync:
            _sync_amp_grad_scaler_state(self, bool(any_bad_cpu), c_dev_cpu, explicit_scaler=scaler_hint)

        # #1223 P0 #4 / #1545 / #1716 #4: Unconditional skip on non-finite grad, found_inf, or clip_coef <= 0!
        if step_bad_cpu:
            if self.zero_grad_in_step:
                self._zero_all_tracked_grads()
            if self.sync_params_after_step and self.shard_3d_experts:
                self.all_gather_expert_params()
            return loss

        seen: set[int] = set()
        for ch in self._chunks:
            pid = id(ch.param)
            if pid in seen or ch.param.grad is None:
                continue
            seen.add(pid)
            st_p = self.state[ch.param]
            step_i = int(st_p.get("step", 0)) + 1
            st_p["step"] = step_i
            if step_i > self._cpu_step:
                self._cpu_step = step_i

            group = self.param_groups[ch.group_id]
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            b1, b2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            bc1 = 1.0 - (b1 ** step_i)
            bc2 = 1.0 - (b2 ** step_i)
            s0, s1 = self._flat_slice_from_state(ch.param, st_p, ch.is_sharded)
            gr_u = ch.param.grad
            if gr_u.is_neg() or gr_u.is_conj():
                gr_u = gr_u.resolve_neg().resolve_conj()
            g = gr_u.view(-1)[s0:s1].float() * clip_coef
            p_m = ch.master
            mv = ch.m
            vv = ch.v
            # Record _version BEFORE p_m.mul_ + p_m.addcdiv_ (which bumps p._version by +2 when p_m views FP32 p! #1636 P1 #1)
            ver_before = -1 if ch.param.is_inference() else ch.param._version
            p_m.mul_(1.0 - lr * wd)
            mv.mul_(b1).add_(g, alpha=1.0 - b1)
            vv.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            denom = (vv.sqrt() / math.sqrt(bc2)).add_(eps)
            p_m.addcdiv_(mv, denom, value=-(lr / bc1))
            sharded_unsynced = bool(ch.is_sharded and self.shard_world_size > 1 and not self.sync_params_after_step)
            if ch.live_bf16:
                if "bf16_shadow" in st_p:
                    sh = st_p["bf16_shadow"]
                    if sharded_unsynced:
                        sh.view(-1)[s0:s1].copy_(p_m.to(torch.bfloat16))
                        if not ch.param.is_inference():
                            ch.param._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
                            ch.param._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
                    else:
                        if getattr(ch.param, "_gmoe_bf16_shadow_ver", -1) != ver_before:
                            sh.copy_(ch.param.detach().to(torch.bfloat16))
                        else:
                            sh.view(-1)[s0:s1].copy_(p_m.to(torch.bfloat16))
                        if not ch.param.is_inference():
                            ch.param._gmoe_bf16_shadow_ver = ch.param._version  # type: ignore[attr-defined]
                else:
                    ch.param.view(-1)[s0:s1].copy_(p_m.to(torch.bfloat16))
                    self._update_owned_live_snap_after_step(ch.param, st_p, ch.is_sharded)
                    if sharded_unsynced and not ch.param.is_inference():
                        ch.param._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
                        if hasattr(ch.param, "_gmoe_bf16_shadow"):
                            ch.param._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
            elif sharded_unsynced and not ch.param.is_inference():
                ch.param._gmoe_shadow_from_ag = False  # type: ignore[attr-defined]
                if hasattr(ch.param, "_gmoe_bf16_shadow"):
                    ch.param._gmoe_bf16_shadow_ver = -1  # type: ignore[attr-defined]
            # NOTE (#1813 #4c :2184): NEVER zero ch.param.grad inside the chunk loop, because two params
            # sharing grad storage would zero param 2's grad before param 2 steps! Zero once below instead.

        if self.zero_grad_in_step:
            self._zero_all_tracked_grads()
        if self.sync_params_after_step and self.shard_3d_experts:
            self.all_gather_expert_params()
        return loss


class FusedShardedExpertAdamW(FusedExpertAdamW):
    """ZeRO-1 expert-sharded single-launch Blackwell AdamW (8x lower state & optimizer time on 8x B300)."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        rank: int,
        world_size: int,
        process_group: Any = None,
        sync_params_after_step: bool = False,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        amsgrad: bool = False,
        maximize: bool = False,
        max_grad_norm: float = 0.0,
        zero_grad_in_step: bool = False,
        bf16_weight_shadows: bool = False,
        fp32_master_for_bf16: bool = True,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            maximize=maximize,
            max_grad_norm=max_grad_norm,
            shard_rank=rank,
            shard_world_size=world_size,
            shard_3d_experts=True,
            process_group=process_group,
            sync_params_after_step=sync_params_after_step,
            zero_grad_in_step=zero_grad_in_step,
            bf16_weight_shadows=bf16_weight_shadows,
            fp32_master_for_bf16=fp32_master_for_bf16,
        )


# =============================================================================
# 3. Single-Launch Multi-Layer Loss-Free Bias Updater (CUDAGraph-Safe!)
# =============================================================================


def _is_fake_tensor(t: Any) -> bool:
    if not isinstance(t, torch.Tensor):
        return False
    try:
        return bool(torch._subclasses.fake_tensor.is_fake(t))
    except Exception:
        return False


class FusedBiasUpdate:
    """Single-launch multi-layer loss-free routing bias updater across all L MoE layers (0 host syncs).

    Automatically delegates to each module's native ``update_bias()`` for non-FP32 / non-contiguous ``route_bias``,
    Stage-2 ``GMoE-FS`` (``frame_subset_m``), ``A2`` zero-experts (``n_zero > 0``), or reserved FG slots so
    eligibility, frame biases, and BF16/FP64 modules stay 100% memory-safe and exact (#1223 P0 #3 / #1545 P0 #3).
    """

    def __init__(self, moe_layers: Sequence[nn.Module]):
        self.moe_layers = list(moe_layers)
        self._bias_ptrs: torch.Tensor | None = None
        self._count_ptrs: torch.Tensor | None = None
        self._rates: torch.Tensor | None = None
        self._clips: torch.Tensor | None = None
        self._device: torch.device | None = None
        self._g = 0
        self._n = 0
        self._shp: tuple[int, ...] = ()
        self._is_prop = False
        self._can_fuse = False
        self._meta_pool = _PinnedSlotPool()
        self._count_pool = _PinnedSlotPool()
        self._meta_ready_event: torch.cuda.Event | None = None
        self._meta_stream_id: int | None = None
        self._count_ready_event: torch.cuda.Event | None = None
        self._count_stream_id: int | None = None
        self._kernel_done_event: torch.cuda.Event | None = None
        self._kernel_stream_id: int | None = None
        self._captured_pinned_bufs: list[torch.Tensor] = []
        self._captured_graph_states: list[Any] = []
        self._prepared_cap_bufs: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[Any, ...], tuple[int, ...]] | None
        ) = None
        self._layer_count_staging: list[torch.Tensor | None] = [None] * len(self.moe_layers)
        self._last_meta_sig: tuple[Any, ...] | None = None
        self._last_count_sig: tuple[int, ...] | None = None
        self._init_meta()

    def _is_capturing(self) -> bool:
        dev: torch.device | None = None
        for m in self.moe_layers:
            rb = getattr(m, "route_bias", None)
            if isinstance(rb, torch.Tensor) and rb.device.type == "cuda":
                dev = rb.device
                break
        if dev is None:
            dev = self._device
        if not _has_valid_cuda_ordinal(dev):
            return False
        with torch.cuda.device(dev):
            return bool(torch.cuda.is_current_stream_capturing())

    def _inspect_fusable_meta(self) -> tuple[bool, torch.device | None, int, int, tuple[int, ...], bool, tuple[Any, ...]]:
        if not _HAS_TRITON or not self.moe_layers:
            return False, None, 0, 0, (), False, ()
        shapes: set[tuple[int, ...]] = set()
        modes: set[str] = set()
        dev: torch.device | None = None
        b_ptrs: list[int] = []
        rates: list[float] = []
        clips: list[float] = []
        seen_rb_storages: set[int] = set()
        for m in self.moe_layers:
            # Never bypass eligibility/frame/zero-expert bias logic on Stage-2 A1/A2/A1_fg (#1223 P0 #3)!
            if (
                getattr(m, "frame_subset_m", None) is not None
                or (getattr(m, "n_zero", 0) or 0) > 0
                or (getattr(m, "fg_slots", 0) or 0) > 0
                or (getattr(m, "fs_fg_slots", 0) or 0) > 0
                or (
                    getattr(m, "frame_route_bias", None) is not None
                    and float(getattr(m, "frame_bias_rate", 0.0) or 0.0) > 0.0
                )
            ):
                return False, None, 0, 0, (), False, ()
            rb = getattr(m, "route_bias", None)
            # #1545 P0 #3 + #1813 #4c (:2334): Kernel dereferences b_addr as *fp32 -> require contiguous non-negated float32 CUDA tensor!
            if (
                not isinstance(rb, torch.Tensor)
                or rb.device.type != "cuda"
                or rb.dtype != torch.float32
                or not rb.is_contiguous()
                or rb.is_neg()
                or rb.is_conj()
            ):
                return False, None, 0, 0, (), False, ()
            if not _is_fake_tensor(rb) and rb.numel() > 0:
                rb_st_id = int(getattr(rb.untyped_storage(), "_cdata", 0) or rb.untyped_storage().data_ptr())
                if rb_st_id in seen_rb_storages:
                    # Two layers sharing route_bias storage would race across CTAs -> delegate sequentially!
                    return False, None, 0, 0, (), False, ()
                seen_rb_storages.add(rb_st_id)
            if dev is None:
                dev = rb.device
            elif rb.device != dev:
                return False, None, 0, 0, (), False, ()
            mode = str(getattr(m, "bias_mode", "sign"))
            if mode not in ("sign", "prop"):
                return False, None, 0, 0, (), False, ()
            shapes.add(tuple(int(d) for d in rb.shape))
            modes.add(mode)
            b_ptrs.append(0 if _is_fake_tensor(rb) else int(rb.data_ptr()))
            rates.append(float(getattr(m, "bias_rate", 0.0) or 0.0))
            clips.append(float(getattr(m, "bias_clip", 0.0) or 0.0))

        if len(shapes) != 1 or len(modes) != 1 or dev is None:
            return False, None, 0, 0, (), False, ()
        shp = next(iter(shapes))
        if len(shp) == 1:
            g_cnt, n_cnt = 1, int(shp[0])
        elif len(shp) == 2:
            g_cnt, n_cnt = int(shp[0]), int(shp[1])
        else:
            return False, None, 0, 0, (), False, ()
        if g_cnt <= 0 or n_cnt <= 0 or n_cnt > 2048:
            return False, None, 0, 0, (), False, ()
        is_prop = next(iter(modes)) == "prop"
        meta_sig = (dev, g_cnt, n_cnt, is_prop, tuple(b_ptrs), tuple(rates), tuple(clips))
        return True, dev, g_cnt, n_cnt, shp, is_prop, meta_sig

    def _ensure_eager_device_buffers(self, dev: torch.device, meta_sig: tuple[Any, ...]) -> None:
        l_cnt = len(self.moe_layers)
        if self._meta_pool is None:
            self._meta_pool = _PinnedSlotPool()
        if self._count_pool is None:
            self._count_pool = _PinnedSlotPool()
        with _cuda_device_ctx(dev):
            if (
                self._bias_ptrs is None
                or self._count_ptrs is None
                or self._rates is None
                or self._clips is None
                or self._device != dev
                or self._bias_ptrs.numel() != l_cnt
            ):
                self._device = dev
                self._bias_ptrs = torch.zeros(l_cnt, device=dev, dtype=torch.int64)
                self._count_ptrs = torch.zeros(l_cnt, device=dev, dtype=torch.int64)
                self._rates = torch.zeros(l_cnt, device=dev, dtype=torch.float32)
                self._clips = torch.zeros(l_cnt, device=dev, dtype=torch.float32)
                self._meta_pool.clear()
                self._count_pool.clear()
                self._meta_ready_event = None
                self._meta_stream_id = None
                self._count_ready_event = None
                self._count_stream_id = None
                self._kernel_done_event = None
                self._kernel_stream_id = None
                self._last_meta_sig = None
                self._last_count_sig = None

            if meta_sig != self._last_meta_sig:
                _, g_cnt, n_cnt, is_prop, b_ptrs, rates, clips = meta_sig
                self._g = g_cnt
                self._n = n_cnt
                self._is_prop = is_prop
                if torch.cuda.is_available() and not _is_fake_tensor(self._bias_ptrs):
                    cur_s = torch.cuda.current_stream(dev)
                    if self._kernel_done_event is not None and self._kernel_stream_id is not None:
                        if int(cur_s.cuda_stream) != self._kernel_stream_id:
                            cur_s.wait_event(self._kernel_done_event)
                    (h_bp, h_rt, h_cl), ev = self._meta_pool.acquire(
                        lambda: (
                            torch.empty(l_cnt, dtype=torch.int64, pin_memory=True),
                            torch.empty(l_cnt, dtype=torch.float32, pin_memory=True),
                            torch.empty(l_cnt, dtype=torch.float32, pin_memory=True),
                        )
                    )
                    for i in range(l_cnt):
                        h_bp[i] = b_ptrs[i]
                        h_rt[i] = rates[i]
                        h_cl[i] = clips[i]
                    self._bias_ptrs.copy_(h_bp, non_blocking=True)
                    self._rates.copy_(h_rt, non_blocking=True)
                    self._clips.copy_(h_cl, non_blocking=True)
                    ev.record(cur_s)
                    if self._meta_ready_event is None:
                        self._meta_ready_event = torch.cuda.Event(enable_timing=False)
                    self._meta_ready_event.record(cur_s)
                    self._meta_stream_id = int(cur_s.cuda_stream)
                    self._last_meta_sig = meta_sig
            elif torch.cuda.is_available() and not _is_fake_tensor(self._bias_ptrs):
                if self._meta_ready_event is not None and self._meta_stream_id is not None:
                    cur_s = torch.cuda.current_stream(dev)
                    if int(cur_s.cuda_stream) != self._meta_stream_id:
                        cur_s.wait_event(self._meta_ready_event)
                        self._meta_stream_id = int(cur_s.cuda_stream)

    def _init_meta(self) -> None:
        ok, dev, g_cnt, n_cnt, shp, is_prop, meta_sig = self._inspect_fusable_meta()
        self._can_fuse = ok
        if not ok or dev is None or not torch.cuda.is_available():
            return
        if any(_is_fake_tensor(getattr(m, "route_bias", None)) for m in self.moe_layers):
            return
        self._shp = shp
        self._g = g_cnt
        self._n = n_cnt
        self._is_prop = is_prop
        self._ensure_eager_device_buffers(dev, meta_sig)
        # Pre-populate eager _count_ptrs ONLY for modules without _pending_counts (#1637 P1 #3)
        init_ptrs: list[int] = []
        for m in self.moe_layers:
            if "_pending_counts" in m.__dict__:
                init_ptrs.append(0)
                continue
            c = getattr(m, "last_counts", None)
            if (
                isinstance(c, torch.Tensor)
                and not _is_fake_tensor(c)
                and c.device == dev
                and c.dtype == torch.int64
                and c.is_contiguous()
                and not c.is_neg()
                and not c.is_conj()
                and tuple(c.shape) == shp
            ):
                init_ptrs.append(int(c.data_ptr()))
            else:
                init_ptrs.append(0)
        if any(p != 0 for p in init_ptrs):
            assert self._count_ptrs is not None
            with torch.cuda.device(dev):
                cur_s = torch.cuda.current_stream(dev)
                h_cp, ev = self._count_pool.acquire(
                    lambda: torch.empty(len(self.moe_layers), dtype=torch.int64, pin_memory=True)
                )
                for i, ptr in enumerate(init_ptrs):
                    h_cp[i] = ptr
                self._count_ptrs.copy_(h_cp, non_blocking=True)
                ev.record(cur_s)
                if self._count_ready_event is None:
                    self._count_ready_event = torch.cuda.Event(enable_timing=False)
                self._count_ready_event.record(cur_s)
                self._count_stream_id = int(cur_s.cuda_stream)
                self._last_count_sig = tuple(init_ptrs)

    @torch.no_grad()
    def prepare_for_cudagraph_capture(self) -> None:
        """Bind static ``_gmoe_counts_buf`` & allocate dedicated isolated device descriptor buffers BEFORE capture."""
        ok, dev, g_cnt, n_cnt, shp, is_prop, meta_sig = self._inspect_fusable_meta()
        self._can_fuse = ok
        if not ok or dev is None or not torch.cuda.is_available():
            self._prepared_cap_bufs = None
            return
        if any(_is_fake_tensor(getattr(m, "route_bias", None)) for m in self.moe_layers):
            self._prepared_cap_bufs = None
            return
        self._device = dev
        self._shp = shp
        self._g = g_cnt
        self._n = n_cnt
        self._is_prop = is_prop
        if self._meta_pool is None:
            self._meta_pool = _PinnedSlotPool()
        if self._count_pool is None:
            self._count_pool = _PinnedSlotPool()

        l_cnt = len(self.moe_layers)
        _, _, _, _, b_ptrs, rates, clips = meta_sig
        ptrs: list[int] = []
        cbuf_refs: list[torch.Tensor] = []
        rb_refs: list[torch.Tensor] = []
        with torch.cuda.device(dev):
            for m in self.moe_layers:
                rb = getattr(m, "route_bias", None)
                if isinstance(rb, torch.Tensor):
                    rb_refs.append(rb)
                cbuf = getattr(m, "_gmoe_counts_buf", None)
                if (
                    not isinstance(cbuf, torch.Tensor)
                    or cbuf.device != dev
                    or cbuf.dtype != torch.int64
                    or not cbuf.is_contiguous()
                    or cbuf.is_neg()
                    or cbuf.is_conj()
                    or tuple(cbuf.shape) != shp
                ):
                    lc = getattr(m, "last_counts", None)
                    if isinstance(lc, torch.Tensor) and lc.device == dev and tuple(lc.shape) == shp:
                        cbuf = lc.detach().resolve_neg().resolve_conj().to(dtype=torch.int64).contiguous().clone()
                    else:
                        cbuf = torch.zeros(shp, device=dev, dtype=torch.int64)
                    m._gmoe_counts_buf = cbuf  # type: ignore[attr-defined]
                m.last_counts = cbuf  # type: ignore[attr-defined]
                if callable(getattr(m, "clear_pending_bias_counts", None)):
                    m.clear_pending_bias_counts()  # type: ignore[attr-defined]
                elif hasattr(m, "_pending_counts"):
                    m._pending_counts = None  # type: ignore[attr-defined]
                ptrs.append(int(cbuf.data_ptr()))
                cbuf_refs.append(cbuf)

            # #1635 P1 #5d: Allocate FRESH dedicated device descriptor buffers for this graph (disjoint from eager!)
            cap_bp = torch.empty(l_cnt, device=dev, dtype=torch.int64)
            cap_cp = torch.empty(l_cnt, device=dev, dtype=torch.int64)
            cap_rt = torch.empty(l_cnt, device=dev, dtype=torch.float32)
            cap_cl = torch.empty(l_cnt, device=dev, dtype=torch.float32)

            (h_bp, h_rt, h_cl), ev_m = self._meta_pool.acquire(
                lambda: (
                    torch.empty(l_cnt, dtype=torch.int64, pin_memory=True),
                    torch.empty(l_cnt, dtype=torch.float32, pin_memory=True),
                    torch.empty(l_cnt, dtype=torch.float32, pin_memory=True),
                )
            )
            h_cp, ev_c = self._count_pool.acquire(
                lambda: torch.empty(l_cnt, dtype=torch.int64, pin_memory=True)
            )
            for i in range(l_cnt):
                h_bp[i] = b_ptrs[i]
                h_rt[i] = rates[i]
                h_cl[i] = clips[i]
                h_cp[i] = ptrs[i]
            cap_bp.copy_(h_bp, non_blocking=True)
            cap_rt.copy_(h_rt, non_blocking=True)
            cap_cl.copy_(h_cl, non_blocking=True)
            cap_cp.copy_(h_cp, non_blocking=True)
            cur_s = torch.cuda.current_stream(dev)
            ev_m.record(cur_s)
            ev_c.record(cur_s)

        if not hasattr(self, "_captured_graph_states") or self._captured_graph_states is None:
            self._captured_graph_states = []
        # #1813 #4c (:2523): Retain strong references to BOTH route_bias AND count tensors for captured graphs!
        self._captured_graph_states.append((cap_bp, cap_cp, cap_rt, cap_cl, tuple(cbuf_refs), tuple(rb_refs)))
        self._prepared_cap_bufs = (cap_bp, cap_cp, cap_rt, cap_cl, meta_sig, tuple(ptrs))
        # Reset eager descriptor pointers so eager step() always allocates its own disjoint buffers!
        self._bias_ptrs = None
        self._count_ptrs = None
        self._rates = None
        self._clips = None
        self._meta_ready_event = None
        self._meta_stream_id = None
        self._count_ready_event = None
        self._count_stream_id = None
        self._kernel_done_event = None
        self._kernel_stream_id = None
        self._last_meta_sig = None
        self._last_count_sig = None

    @staticmethod
    def _clear_layer_pending_counts(m: nn.Module) -> None:
        if callable(getattr(m, "clear_pending_bias_counts", None)):
            m.clear_pending_bias_counts()  # type: ignore[attr-defined]
        elif "_pending_counts" in m.__dict__:
            m._pending_counts = None  # type: ignore[attr-defined]

    def bump_versions_after_graph_replay(self) -> None:
        """Increment ``_version`` on routing bias buffers mutated inside a replayed CUDA graph (#1716 #4)."""
        updated_biases: list[torch.Tensor] = []
        seen: set[int] = set()
        for m in self.moe_layers:
            if float(getattr(m, "bias_rate", 0.0) or 0.0) > 0.0:
                rb = getattr(m, "route_bias", None)
                if isinstance(rb, torch.Tensor) and not rb.is_inference() and id(rb) not in seen:
                    seen.add(id(rb))
                    updated_biases.append(rb)
            if float(getattr(m, "frame_bias_rate", 0.0) or 0.0) > 0.0:
                for fattr in ("frame_route_bias", "fg_frame_route_bias"):
                    fb = getattr(m, fattr, None)
                    if isinstance(fb, torch.Tensor) and not fb.is_inference() and id(fb) not in seen:
                        seen.add(id(fb))
                        updated_biases.append(fb)
        if updated_biases:
            torch.autograd.graph.increment_version(updated_biases)

    @torch.no_grad()
    def step(self) -> None:
        if not self.moe_layers:
            return
        capturing = self._is_capturing()
        ok, dev, g_cnt, n_cnt, shp, is_prop, meta_sig = self._inspect_fusable_meta()
        self._can_fuse = ok
        if not ok or dev is None:
            for m in self.moe_layers:
                m.update_bias()
            return

        # Delegate cleanly under FakeTensorMode / CPU-only offline runs BEFORE touching _pending_counts!
        if not torch.cuda.is_available() or any(
            _is_fake_tensor(getattr(m, "route_bias", None)) for m in self.moe_layers
        ):
            for m in self.moe_layers:
                m.update_bias()
            return

        self._shp = shp
        self._g = g_cnt
        self._n = n_cnt
        self._is_prop = is_prop

        with torch.cuda.device(dev):
            updated_biases_eager: list[torch.Tensor] = []
            if not capturing:
                # Pass 1 (#1636 P2 #4a + #1637 P1 #3): Validate ALL layers FIRST before clearing ANY _pending_counts!
                raw_counts: list[tuple[bool, torch.Tensor | None]] = []
                for m in self.moe_layers:
                    uses_pending = "_pending_counts" in m.__dict__
                    c_raw = m.__dict__["_pending_counts"] if uses_pending else getattr(m, "last_counts", None)
                    if c_raw is not None:
                        if (
                            not isinstance(c_raw, torch.Tensor)
                            or _is_fake_tensor(c_raw)
                            or c_raw.device != dev
                            or tuple(c_raw.shape) != shp
                            or c_raw.is_complex()
                            or c_raw.dtype == torch.bool
                        ):
                            for mod in self.moe_layers:
                                mod.update_bias()
                            return
                    raw_counts.append((uses_pending, c_raw))

                # Fast clean no-op when every layer has c_raw is None (e.g. VideoGroupedMoE eval() or 2nd step()!)
                if all(c_raw is None for _, c_raw in raw_counts):
                    return

                self._ensure_eager_device_buffers(dev, meta_sig)
                assert (
                    self._bias_ptrs is not None
                    and self._count_ptrs is not None
                    and self._rates is not None
                    and self._clips is not None
                )
                cur_s = torch.cuda.current_stream(dev)
                if self._kernel_done_event is not None and self._kernel_stream_id is not None:
                    if int(cur_s.cuda_stream) != self._kernel_stream_id:
                        cur_s.wait_event(self._kernel_done_event)
                if len(self._layer_count_staging) != len(self.moe_layers):
                    self._layer_count_staging = [None] * len(self.moe_layers)

                # Pass 2: Commit count pointers & clear _pending_counts now that 100% of layers passed validation!
                ptrs: list[int] = []
                seen_rb: set[int] = set()
                for i, (m, (uses_pending, c_raw)) in enumerate(zip(self.moe_layers, raw_counts)):
                    if uses_pending and c_raw is not None:
                        self._clear_layer_pending_counts(m)
                    if c_raw is None:
                        ptrs.append(0)
                        continue
                    if (
                        uses_pending
                        or c_raw.dtype != torch.int64
                        or not c_raw.is_contiguous()
                        or c_raw.is_neg()
                        or c_raw.is_conj()
                    ):
                        stg = self._layer_count_staging[i]
                        if stg is None or stg.device != dev or tuple(stg.shape) != shp or stg.dtype != torch.int64:
                            stg = torch.empty(shp, device=dev, dtype=torch.int64)
                            self._layer_count_staging[i] = stg
                        stg.copy_(c_raw.resolve_neg().resolve_conj().to(dtype=torch.int64))
                        c_use = stg
                    else:
                        c_use = c_raw
                    ptrs.append(int(c_use.data_ptr()))
                    if float(getattr(m, "bias_rate", 0.0) or 0.0) > 0.0:
                        rb = getattr(m, "route_bias", None)
                        if isinstance(rb, torch.Tensor) and not rb.is_inference() and id(rb) not in seen_rb:
                            seen_rb.add(id(rb))
                            updated_biases_eager.append(rb)

                sig = tuple(ptrs)
                if sig != self._last_count_sig:
                    h_cp, ev = self._count_pool.acquire(
                        lambda: torch.empty(len(self.moe_layers), dtype=torch.int64, pin_memory=True)
                    )
                    for i, ptr in enumerate(ptrs):
                        h_cp[i] = ptr
                    self._count_ptrs.copy_(h_cp, non_blocking=True)
                    ev.record(cur_s)
                    if self._count_ready_event is None:
                        self._count_ready_event = torch.cuda.Event(enable_timing=False)
                    self._count_ready_event.record(cur_s)
                    self._count_stream_id = int(cur_s.cuda_stream)
                    self._last_count_sig = sig
                elif self._count_ready_event is not None and self._count_stream_id is not None:
                    if int(cur_s.cuda_stream) != self._count_stream_id:
                        cur_s.wait_event(self._count_ready_event)
                        self._count_stream_id = int(cur_s.cuda_stream)

                use_bp, use_cp, use_rt, use_cl = self._bias_ptrs, self._count_ptrs, self._rates, self._clips
            else:
                # Inside CUDAGraph capture (#1635 P1 #5d + #1636 P2 #4a + #1637 P1 #3):
                # 1. Validate ALL layers' count buffers BEFORE clearing ANY _pending_counts!
                cap_raw_list: list[tuple[bool, torch.Tensor | None]] = []
                for m in self.moe_layers:
                    uses_pending = "_pending_counts" in m.__dict__
                    if uses_pending:
                        if m.__dict__["_pending_counts"] is not None:
                            c_cap = m.__dict__["_pending_counts"]
                        elif (
                            m.training
                            and isinstance(getattr(m, "_gmoe_counts_buf", None), torch.Tensor)
                            and getattr(m, "last_counts", None) is getattr(m, "_gmoe_counts_buf", None)
                        ):
                            c_cap = m._gmoe_counts_buf  # type: ignore[attr-defined]
                        else:
                            c_cap = None
                    else:
                        c_cap = getattr(m, "last_counts", None)

                    if c_cap is not None and (
                        not isinstance(c_cap, torch.Tensor)
                        or _is_fake_tensor(c_cap)
                        or c_cap.device != dev
                        or tuple(c_cap.shape) != shp
                        or c_cap.dtype != torch.int64
                        or not c_cap.is_contiguous()
                        or c_cap.is_neg()
                        or c_cap.is_conj()
                    ):
                        for mod in self.moe_layers:
                            mod.update_bias()
                        return
                    cap_raw_list.append((uses_pending, c_cap))

                cap_ptrs: list[int] = []
                cap_refs: list[torch.Tensor] = []
                rb_cap_refs: list[torch.Tensor] = []
                for m, (uses_pending, c_cap) in zip(self.moe_layers, cap_raw_list):
                    rb = getattr(m, "route_bias", None)
                    if isinstance(rb, torch.Tensor):
                        rb_cap_refs.append(rb)
                    if uses_pending:
                        self._clear_layer_pending_counts(m)
                    if c_cap is None:
                        cap_ptrs.append(0)
                    else:
                        cap_ptrs.append(int(c_cap.data_ptr()))
                        cap_refs.append(c_cap)

                cap_sig = tuple(cap_ptrs)
                prep = getattr(self, "_prepared_cap_bufs", None)
                self._prepared_cap_bufs = None
                if prep is not None and prep[4] == meta_sig and prep[5] == cap_sig:
                    use_bp, use_cp, use_rt, use_cl = prep[0], prep[1], prep[2], prep[3]
                else:
                    # Allocate fresh dedicated device descriptor tensors strictly owned by this captured graph!
                    l_cnt = len(self.moe_layers)
                    _, _, _, _, b_ptrs, rates, clips = meta_sig
                    use_bp = torch.empty(l_cnt, device=dev, dtype=torch.int64)
                    use_cp = torch.empty(l_cnt, device=dev, dtype=torch.int64)
                    use_rt = torch.empty(l_cnt, device=dev, dtype=torch.float32)
                    use_cl = torch.empty(l_cnt, device=dev, dtype=torch.float32)
                    p_bp = torch.tensor(b_ptrs, dtype=torch.int64, pin_memory=True)
                    p_cp = torch.tensor(cap_ptrs, dtype=torch.int64, pin_memory=True)
                    p_rt = torch.tensor(rates, dtype=torch.float32, pin_memory=True)
                    p_cl = torch.tensor(clips, dtype=torch.float32, pin_memory=True)
                    if not hasattr(self, "_captured_pinned_bufs") or self._captured_pinned_bufs is None:
                        self._captured_pinned_bufs = []
                    self._captured_pinned_bufs.extend((p_bp, p_cp, p_rt, p_cl))
                    use_bp.copy_(p_bp, non_blocking=True)
                    use_cp.copy_(p_cp, non_blocking=True)
                    use_rt.copy_(p_rt, non_blocking=True)
                    use_cl.copy_(p_cl, non_blocking=True)
                    if not hasattr(self, "_captured_graph_states") or self._captured_graph_states is None:
                        self._captured_graph_states = []
                    # #1813 #4c (:2727): Retain strong references to BOTH route_bias AND count tensors!
                    self._captured_graph_states.append(
                        (use_bp, use_cp, use_rt, use_cl, tuple(cap_refs), tuple(rb_cap_refs))
                    )

            n_pad = max(16, 1 << (self._n - 1).bit_length())
            ck = _fused_multilayer_bias_update_kernel[(len(self.moe_layers), self._g)](
                use_bp, use_cp, use_rt, use_cl,
                self._g, self._n, IS_PROP=self._is_prop, N_PAD=n_pad, num_warps=4,
            )
            _record_compiled(("fused_multilayer_bias", self._is_prop, n_pad), ck)
            # #1716 #4 (:2387): Bump _version after raw pointer mutation so autograd never reads stale saved bias!
            if not capturing:
                cur_s_done = torch.cuda.current_stream(dev)
                if self._kernel_done_event is None:
                    self._kernel_done_event = torch.cuda.Event(enable_timing=False)
                self._kernel_done_event.record(cur_s_done)
                self._kernel_stream_id = int(cur_s_done.cuda_stream)
                if updated_biases_eager:
                    torch.autograd.graph.increment_version(updated_biases_eager)


# =============================================================================
# 4. Stage-2 Video BatchedExpertNorMuon Integration Hook (Read-Only Import)
# =============================================================================


def _is_generic_no_decay_param(clean_name: str, param: nn.Parameter, owner: nn.Module | None) -> bool:
    """Fallback no-decay classifier matching CorrGDN2 / VOS / Transformer invariants (#1555 item 3)."""
    if bool(getattr(param, "_no_weight_decay", False)):
        return True
    low = clean_name.lower()
    segs = low.split(".")
    leaf = segs[-1]
    if leaf == "bias" or low.endswith(".bias") or param.ndim <= 1:
        return True
    norm_emb_types: tuple[type[nn.Module], ...] = (
        nn.LayerNorm,
        nn.GroupNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.Embedding,
    )
    if hasattr(nn, "RMSNorm"):
        norm_emb_types = norm_emb_types + (nn.RMSNorm,)
    if owner is not None and isinstance(owner, norm_emb_types):
        return True
    if any(
        tok in low
        for tok in (
            "emb",
            "pos_embed",
            "register_token",
            "cls_token",
            "mask_token",
            "ptr_dist",
            "omega_0",
            "std_param",
            "dt_bias",
        )
    ):
        return True
    if "siren" in low and "out_linear" not in low:
        return True
    if any(s in ("a_log", "d", "d_param", "short_conv", "shortcut", "queries", "query", "norm") for s in segs):
        return True
    return False


def _is_routed_expert_owner(owner: nn.Module | None, segs: Sequence[str], leaf: str, p: nn.Parameter) -> bool:
    if p.ndim != 3 or isinstance(owner, nn.modules.conv._ConvNd):
        return False
    if bool(getattr(p, "_gmoe_replicated", False)):
        return False
    if getattr(p, "_gmoe_is_expert", None) is True:
        return True
    if getattr(p, "_gmoe_is_expert", None) is False:
        return False
    if owner is not None:
        cls_name = type(owner).__name__
        if cls_name in ("RoutedExperts", "ReLU2RoutedExperts") or "RoutedExperts" in cls_name:
            return True
    return bool(
        owner is not None
        and not isinstance(owner, nn.modules.conv._ConvNd)
        and "experts" in segs
        and leaf in ("w1", "w2", "w3", "gate_up_proj", "down_proj")
    )


def _walk_named_modules_id(root: nn.Module) -> list[tuple[str, nn.Module]]:
    """``id()``-visited ``named_modules`` traversal safe when ``__hash__ = None``."""
    out: list[tuple[str, nn.Module]] = []
    seen: set[int] = set()

    def _rec(m: Any, prefix: str) -> None:
        if not isinstance(m, nn.Module) or id(m) in seen:
            return
        seen.add(id(m))
        out.append((prefix, m))
        mods = getattr(m, "_modules", None)
        if isinstance(mods, dict):
            for name, child in mods.items():
                if child is not None:
                    sub_prefix = f"{prefix}.{name}" if prefix else name
                    _rec(child, sub_prefix)

    _rec(root, "")
    return out


def _partition_params_for_fast_adamw(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Partition ``model`` into ``(decay, no_decay, router_params)`` delegating to ``partition_moe_vos_model``
    on ``BaseVOSModel`` and applying exact ``CorrGDN2`` no-decay rules on standalone modules (#1555 item 3 / #1635 #5b)."""
    owner_map: dict[int, nn.Module] = {}
    named_mods = _walk_named_modules_id(model)
    for _mn, sub in named_mods:
        orig_sub = getattr(sub, "_orig_mod", sub)
        params_d = getattr(orig_sub, "_parameters", None)
        if isinstance(params_d, dict):
            for p in params_d.values():
                if isinstance(p, nn.Parameter) and id(p) not in owner_map:
                    owner_map[id(p)] = orig_sub

    try:
        from gb300_frontier_archs.moe_video.expert_normuon import partition_moe_vos_model

        moe_part = partition_moe_vos_model(model)
        seen: set[int] = set()
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        router_params: list[nn.Parameter] = []

        for _nm, p in moe_part.moe_router_params:
            if id(p) not in seen:
                seen.add(id(p))
                if not p.is_inference():
                    p._gmoe_replicated = True  # type: ignore[attr-defined]
                    p._gmoe_is_expert = False  # type: ignore[attr-defined]
                router_params.append(p)
        expert_specs = getattr(moe_part, "routed_expert_params", None)
        if expert_specs is None:
            expert_specs = moe_part.expert_bank_params
        for spec in expert_specs:
            p = spec.param if hasattr(spec, "param") else spec[1]
            if id(p) not in seen:
                seen.add(id(p))
                owner = owner_map.get(id(p))
                if not p.is_inference():
                    if isinstance(owner, nn.modules.conv._ConvNd):
                        p._gmoe_replicated = True  # type: ignore[attr-defined]
                        p._gmoe_is_expert = False  # type: ignore[attr-defined]
                    else:
                        p._gmoe_is_expert = True  # type: ignore[attr-defined]
                decay.append(p)
        for mspec in moe_part.matrix_params:
            p = mspec.param
            if id(p) not in seen:
                seen.add(id(p))
                if p.ndim == 3 and not p.is_inference():
                    p._gmoe_replicated = True  # type: ignore[attr-defined]
                    p._gmoe_is_expert = False  # type: ignore[attr-defined]
                decay.append(p)
        for _nm, p in moe_part.embedding_params:
            if id(p) not in seen:
                seen.add(id(p))
                if p.ndim == 3 and not p.is_inference():
                    p._gmoe_replicated = True  # type: ignore[attr-defined]
                    p._gmoe_is_expert = False  # type: ignore[attr-defined]
                if bool(getattr(p, "_no_weight_decay", False)):
                    no_decay.append(p)
                else:
                    decay.append(p)
        for _nm, p in moe_part.norm_params:
            if id(p) not in seen:
                seen.add(id(p))
                if p.ndim == 3 and not p.is_inference():
                    p._gmoe_replicated = True  # type: ignore[attr-defined]
                    p._gmoe_is_expert = False  # type: ignore[attr-defined]
                no_decay.append(p)
        return decay, no_decay, router_params
    except Exception:
        pass

    decay = []
    no_decay = []
    router_params = []
    seen_fallback: set[int] = set()
    named_params_id: list[tuple[str, nn.Parameter]] = []
    for mn_p, sub_p in named_mods:
        params_d = getattr(sub_p, "_parameters", None)
        if isinstance(params_d, dict):
            for ln_p, p in params_d.items():
                if isinstance(p, nn.Parameter):
                    named_params_id.append((f"{mn_p}.{ln_p}" if mn_p else ln_p, p))
    for raw_n, p in named_params_id:
        if id(p) in seen_fallback:
            continue
        seen_fallback.add(id(p))
        clean_n = ".".join(seg for seg in raw_n.split(".") if seg != "_orig_mod")
        low = clean_n.lower()
        segs = low.split(".")
        leaf = segs[-1]
        owner = owner_map.get(id(p))
        is_router = not isinstance(owner, nn.modules.conv._ConvNd) and (
            leaf in ("router_w", "router_weight", "router")
            or any(s in ("router", "router_w", "shared_gate") for s in segs)
        )
        if is_router:
            if leaf == "bias" or low.endswith(".bias") or p.ndim <= 1:
                no_decay.append(p)
            else:
                if not p.is_inference():
                    p._gmoe_replicated = True  # type: ignore[attr-defined]
                    p._gmoe_is_expert = False  # type: ignore[attr-defined]
                router_params.append(p)
        elif _is_routed_expert_owner(owner, segs, leaf, p):
            if not p.is_inference():
                p._gmoe_is_expert = True  # type: ignore[attr-defined]
            decay.append(p)
        else:
            if p.ndim == 3 and not p.is_inference():
                p._gmoe_replicated = True  # type: ignore[attr-defined]
                p._gmoe_is_expert = False  # type: ignore[attr-defined]
            if _is_generic_no_decay_param(clean_n, p, owner):
                no_decay.append(p)
            else:
                decay.append(p)
    return decay, no_decay, router_params


def _attach_normuon_clip_and_guard(
    hyb_opt: Any,
    *,
    max_grad_norm: float,
    rank: int,
    world_size: int,
    process_group: Any,
    default_expert_ag_op: Any = None,
) -> Any:
    """Attach ``max_grad_norm`` clipping, multi-rank ``GradScaler`` safety, & ``process_group`` expert sync (#1716 #4 / #1813 #4b)."""
    hyb_opt.max_grad_norm = float(max_grad_norm)
    hyb_opt._step_supports_amp_scaling = True
    if default_expert_ag_op is not None:
        hyb_opt._expert_all_gather_op = default_expert_ag_op
    orig_step = hyb_opt.step
    orig_step_async = getattr(hyb_opt, "step_async", None)
    orig_gather_fp = getattr(hyb_opt, "gather_full_precision_experts", None)
    orig_upd_counts = getattr(hyb_opt, "update_expert_load_counts", None)

    def _has_cfg_ag_op() -> bool:
        return (
            process_group is not None
            or default_expert_ag_op is not None
            or getattr(hyb_opt, "_expert_all_gather_op", None) is not None
        )

    def _infer_hyb_device(*extra: Any) -> torch.device:
        fallback_dev: torch.device | None = None
        for g in hyb_opt.param_groups:
            for p in g.get("params", ()):
                if isinstance(p, torch.Tensor):
                    if p.is_cuda:
                        return p.device
                    if fallback_dev is None:
                        fallback_dev = p.device
        for v in extra:
            if isinstance(v, torch.Tensor) and v.is_cuda:
                return v.device
        if _is_pure_nccl_pg(process_group) and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if fallback_dev is not None:
            return fallback_dev
        for v in extra:
            if isinstance(v, torch.Tensor):
                return v.device
        return torch.device("cpu")

    def _wrap_user_ag_op(user_op: Any):
        def _run_ag(recv: torch.Tensor, send: torch.Tensor) -> Any:
            accepts_group = False
            try:
                ps = inspect.signature(user_op).parameters
                accepts_group = "group" in ps or any(
                    v.kind == inspect.Parameter.VAR_KEYWORD for v in ps.values()
                )
            except (TypeError, ValueError):
                accepts_group = False
            if accepts_group:
                w = user_op(recv.view(-1), send.view(-1), group=process_group)
            else:
                w = user_op(recv, send)
            _wait_work_handle(w)
            return None

        return _run_ag

    def _default_ag_op(recv: torch.Tensor, send: torch.Tensor) -> Any:
        cfg_ag = (
            default_expert_ag_op
            if default_expert_ag_op is not None
            else getattr(hyb_opt, "_expert_all_gather_op", None)
        )
        if cfg_ag is not None:
            return _wrap_user_ag_op(cfg_ag)(recv, send)
        if _is_custom_pg(process_group):
            if hasattr(process_group, "all_gather_into_tensor"):
                w = process_group.all_gather_into_tensor(recv.view(-1), send.view(-1))
                _wait_work_handle(w)
                return None
            raise RuntimeError("Custom process_group does not implement all_gather_into_tensor")
        if dist.is_available() and dist.is_initialized():
            dist.all_gather_into_tensor(recv.view(-1), send.view(-1), group=process_group)
            return None
        raise RuntimeError("NorMuon sharded expert sync requires initialized torch.distributed or process_group")

    def _default_ar_op(vec: torch.Tensor) -> Any:
        if _is_custom_pg(process_group):
            if hasattr(process_group, "all_reduce"):
                w = process_group.all_reduce(vec)
                _wait_work_handle(w)
                return None
            if hasattr(process_group, "all_gather_into_tensor"):
                ws_ag = _pg_world_size(process_group, max(int(world_size), 1))
                if ws_ag > 1:
                    flat = vec.reshape(-1).contiguous()
                    gathered = torch.empty((ws_ag, flat.numel()), device=vec.device, dtype=vec.dtype)
                    w = process_group.all_gather_into_tensor(gathered.view(-1), flat)
                    _wait_work_handle(w)
                    vec.copy_(gathered.sum(dim=0).view_as(vec))
                return None
            raise RuntimeError("Custom process_group does not implement all_reduce or all_gather_into_tensor")
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(vec, op=dist.ReduceOp.SUM, group=process_group)
            return None
        raise RuntimeError("NorMuon multi-rank reduction requires initialized torch.distributed or process_group")

    def _clip_or_skip(
        *,
        grad_scale_ov: Any = None,
        found_inf_ov: Any = None,
    ) -> bool:
        eff_mgn = float(getattr(hyb_opt, "max_grad_norm", 0.0) or 0.0)
        exp_opt = getattr(hyb_opt, "expert_opt", None)
        sh_w = int(getattr(exp_opt, "shard_world_size", world_size)) if exp_opt is not None else int(world_size)
        sh_r = int(getattr(exp_opt, "shard_rank", rank)) if exp_opt is not None else int(rank)
        comm_w = max(sh_w, int(world_size), _pg_world_size(process_group, 1))
        exp_ids: set[int] = (
            {id(ep) for g in exp_opt.param_groups for ep in g["params"]}
            if (exp_opt is not None and sh_w > 1)
            else set()
        )

        eff_gs = grad_scale_ov if grad_scale_ov is not None else getattr(hyb_opt, "grad_scale", None)
        eff_fi = found_inf_ov if found_inf_ov is not None else getattr(hyb_opt, "found_inf", None)
        scaler_hint = getattr(hyb_opt, "_active_scaler_hint", None)
        need_scaler_sync = bool(scaler_hint is not None or eff_fi is not None or eff_gs is not None)

        _, gs_f = FusedExpertAdamW._parse_scalar_or_1elem(eff_gs, "grad_scale", None)
        _, fi_f = FusedExpertAdamW._parse_scalar_or_1elem(eff_fi, "found_inf", None)
        bad_gs = gs_f is not None and ((not math.isfinite(gs_f)) or gs_f <= 0.0)
        inv_scale = 1.0 if gs_f is None else (0.0 if bad_gs else (1.0 / gs_f))
        bad_fi = fi_f is not None and ((not math.isfinite(fi_f)) or fi_f != 0.0)

        uniq_grads: list[tuple[nn.Parameter, torch.Tensor, bool]] = []
        seen_p: set[int] = set()
        for g in hyb_opt.param_groups:
            for p in g["params"]:
                if id(p) not in seen_p and p.grad is not None:
                    seen_p.add(id(p))
                    if p.grad.is_neg() or p.grad.is_conj():
                        p.grad = p.grad.resolve_neg().resolve_conj().clone()
                    uniq_grads.append((p, p.grad, id(p) in exp_ids))

        local_bad = bool(bad_gs or bad_fi)
        if not local_bad:
            for _p, gr, _is_sh in uniq_grads:
                if gr.numel() > 0 and not bool(torch.isfinite(gr).all().item()):
                    local_bad = True
                    break

        # Unscale finite gradients BEFORE squaring, deduplicating shared/overlapping storage (#1901 [P1-4d])!
        if not local_bad and gs_f is not None and inv_scale != 1.0:
            with torch.no_grad():
                _scale_grads_dedup_inplace([gr for _p, gr, _is_sh in uniq_grads], inv_scale)

        rep_sq = 0.0
        exp_sq = 0.0
        if not local_bad:
            for p, gr, is_sh_exp in uniq_grads:
                if is_sh_exp and p.ndim >= 1:
                    e0, e1 = expert_shard_range(int(p.shape[0]), sh_r, sh_w)
                    gv = gr[e0:e1].detach().float()
                else:
                    gv = gr.detach().float()
                if gv.numel() == 0:
                    continue
                if not bool(torch.isfinite(gv).all().item()):
                    local_bad = True
                    break
                sq = float(gv.pow(2).sum().item())
                if not math.isfinite(sq):
                    local_bad = True
                    break
                if is_sh_exp:
                    exp_sq += sq
                else:
                    rep_sq += sq

        has_ar = (
            (hasattr(process_group, "all_reduce") or hasattr(process_group, "all_gather_into_tensor"))
            if _is_custom_pg(process_group)
            else bool(dist.is_available() and dist.is_initialized())
        )
        dev_ar = next((p.device for p, _, _ in uniq_grads if p.is_cuda), None)
        if dev_ar is None:
            dev_ar = _infer_hyb_device(eff_gs, eff_fi)

        if sh_w > 1 and not has_ar:
            raise RuntimeError(
                f"NorMuon optimizer with world_size={sh_w} > 1 requires an initialized "
                "torch.distributed process group or explicit process_group supporting all_reduce/all_gather_into_tensor."
            )
        if comm_w > 1 and has_ar:
            if sh_w > 1:
                s_rep = 0.0 if local_bad else rep_sq
                s_exp = 0.0 if local_bad else exp_sq
            else:
                s_rep = 0.0 if local_bad else (rep_sq + exp_sq)
                s_exp = 0.0
            sync_v = torch.tensor(
                [s_rep, s_exp, 1.0 if local_bad else 0.0],
                device=dev_ar,
                dtype=torch.float32,
            )
            _default_ar_op(sync_v)
            rep_sq = float(sync_v[0].item()) / float(comm_w)
            exp_sq = float(sync_v[1].item())
            if (
                float(sync_v[2].item()) > 0.0
                or not math.isfinite(float(sync_v[2].item()))
                or not math.isfinite(rep_sq)
                or not math.isfinite(exp_sq)
            ):
                local_bad = True

        tot_norm = math.sqrt(max(0.0, rep_sq + exp_sq)) if not local_bad else float("nan")
        if not math.isfinite(tot_norm):
            local_bad = True

        if need_scaler_sync:
            _sync_amp_grad_scaler_state(hyb_opt, local_bad, dev_ar, explicit_scaler=scaler_hint)

        if local_bad:
            return False
        if eff_mgn > 0.0 and uniq_grads:
            coef = min(1.0, eff_mgn / (tot_norm + 1e-6))
            if coef < 1.0:
                with torch.no_grad():
                    _scale_grads_dedup_inplace([gr for _p, gr, _ish in uniq_grads], coef)
        return True

    def _wrapped_step(*a: Any, **kw: Any):
        gs_ov = kw.pop("grad_scale", None)
        fi_ov = kw.pop("found_inf", None)
        if not _clip_or_skip(grad_scale_ov=gs_ov, found_inf_ov=fi_ov):
            return {}
        user_ag = kw.get("expert_all_gather_op", None)
        if user_ag is not None:
            kw["expert_all_gather_op"] = _wrap_user_ag_op(user_ag)
        elif _has_cfg_ag_op():
            kw["expert_all_gather_op"] = _default_ag_op
        return orig_step(*a, **kw)

    hyb_opt.step = _wrapped_step
    if callable(orig_step_async):
        def _wrapped_step_async(*a: Any, **kw: Any):
            gs_ov = kw.pop("grad_scale", None)
            fi_ov = kw.pop("found_inf", None)
            if not _clip_or_skip(grad_scale_ov=gs_ov, found_inf_ov=fi_ov):
                return lambda: {}
            user_ag = kw.get("expert_all_gather_op", None)
            if user_ag is not None:
                kw["expert_all_gather_op"] = _wrap_user_ag_op(user_ag)
            elif _has_cfg_ag_op():
                kw["expert_all_gather_op"] = _default_ag_op
            return orig_step_async(*a, **kw)

        hyb_opt.step_async = _wrapped_step_async

    if callable(orig_gather_fp):
        def _wrapped_gather_fp(*a: Any, **kw: Any):
            user_ag = kw.get("all_gather_op", None)
            if user_ag is not None:
                kw["all_gather_op"] = _wrap_user_ag_op(user_ag)
            elif _has_cfg_ag_op():
                kw["all_gather_op"] = _default_ag_op
            return orig_gather_fp(*a, **kw)

        hyb_opt.gather_full_precision_experts = _wrapped_gather_fp

    if process_group is not None and callable(orig_upd_counts):
        def _wrapped_upd_counts(*a: Any, **kw: Any):
            if bool(kw.get("ddp_all_reduce", False)):
                if kw.get("all_reduce_fn", None) is None:
                    kw["all_reduce_fn"] = _default_ar_op
            return orig_upd_counts(*a, **kw)

        hyb_opt.update_expert_load_counts = _wrapped_upd_counts

    def _step_with_grad_scaler(scaler: Any, *a: Any, **kw: Any):
        hyb_opt._active_scaler_hint = scaler
        try:
            return scaler.step(hyb_opt, *a, **kw)
        finally:
            hyb_opt._active_scaler_hint = None

    hyb_opt.step_with_grad_scaler = _step_with_grad_scaler
    return hyb_opt


def create_fast_video_optimizer(
    model: nn.Module,
    *,
    expert_opt_kind: str = "fused_adamw",
    lr: float = 1e-3,
    router_lr: float | None = None,
    router_eps: float = 1e-16,
    weight_decay: float = 0.05,
    max_grad_norm: float = 1.0,
    rank: int = 0,
    world_size: int = 1,
    process_group: Any = None,
    **kwargs: Any,
):
    """Create either ``FusedExpertAdamW`` (fast HBM-bound AdamW, router wd=0 + eps=1e-16 per #968/#1223)
    or peer ``BatchedExpertNorMuon`` via ``create_moe_vos_optimizer`` (#1555 item 3 / #1716 #4)."""
    if _is_bool_like(lr) or not (math.isfinite(float(lr)) and float(lr) >= 0.0):
        raise ValueError(f"lr must be a finite float >= 0, got {lr!r}")
    if _is_bool_like(weight_decay) or not (math.isfinite(float(weight_decay)) and float(weight_decay) >= 0.0):
        raise ValueError(f"weight_decay must be a finite float >= 0, got {weight_decay!r}")
    if _is_bool_like(max_grad_norm) or not (math.isfinite(float(max_grad_norm)) and float(max_grad_norm) >= 0.0):
        raise ValueError(f"max_grad_norm must be a finite float >= 0, got {max_grad_norm!r}")
    if router_lr is not None:
        if _is_bool_like(router_lr) or not (math.isfinite(float(router_lr)) and float(router_lr) >= 0.0):
            raise ValueError(f"router_lr must be a finite float >= 0, got {router_lr!r}")
    if _is_bool_like(router_eps) or not (math.isfinite(float(router_eps)) and float(router_eps) > 0.0):
        raise ValueError(f"router_eps must be a positive finite float, got {router_eps!r}")

    if expert_opt_kind == "fused_adamw":
        decay, no_decay, router_params = _partition_params_for_fast_adamw(model)
        groups: list[dict[str, Any]] = [
            {"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0, "shard_experts": False},
        ]
        if router_params:
            groups.append({
                "params": router_params,
                "lr": float(lr if router_lr is None else router_lr),
                "weight_decay": 0.0,
                "eps": float(router_eps),
                "shard_experts": False,
            })
        opt_kwargs = dict(kwargs)
        betas = opt_kwargs.pop("betas", (0.9, 0.95))
        eps = opt_kwargs.pop("eps", 1e-8)
        sync_params_after_step = opt_kwargs.pop("sync_params_after_step", False)
        zero_grad_in_step = opt_kwargs.pop("zero_grad_in_step", False)
        bf16_weight_shadows = opt_kwargs.pop("bf16_weight_shadows", False)
        eff_rank = int(opt_kwargs.pop("shard_rank", rank))
        eff_world_size = int(opt_kwargs.pop("shard_world_size", world_size))
        shard_3d_experts = bool(opt_kwargs.pop("shard_3d_experts", eff_world_size > 1))
        if eff_world_size > 1 and shard_3d_experts:
            return FusedShardedExpertAdamW(
                groups,
                rank=eff_rank,
                world_size=eff_world_size,
                process_group=process_group,
                sync_params_after_step=sync_params_after_step,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                max_grad_norm=max_grad_norm,
                zero_grad_in_step=zero_grad_in_step,
                bf16_weight_shadows=bf16_weight_shadows,
                **opt_kwargs,
            )
        return FusedExpertAdamW(
            groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            shard_rank=eff_rank,
            shard_world_size=eff_world_size,
            shard_3d_experts=shard_3d_experts,
            process_group=process_group,
            sync_params_after_step=sync_params_after_step,
            zero_grad_in_step=zero_grad_in_step,
            bf16_weight_shadows=bf16_weight_shadows,
            **opt_kwargs,
        )

    if expert_opt_kind == "normuon":
        from gb300_frontier_archs.moe_video.expert_normuon import create_moe_vos_optimizer

        sig = inspect.signature(create_moe_vos_optimizer)
        nm_kwargs = dict(kwargs)
        default_expert_ag_op = nm_kwargs.pop("expert_all_gather_op", None)
        eff_nm_rank = int(nm_kwargs.pop("shard_rank", rank))
        eff_nm_world = int(nm_kwargs.pop("shard_world_size", world_size))
        eff_lr = float(nm_kwargs.get("lr", lr))
        nm_kwargs["lr"] = eff_lr
        # #1716 #4 (:2657): Scale mlp_lr / aux_lr / aux_conv_lr proportionally when not explicitly overridden
        # so lr=0.0 yields exact 0.0 updates across ALL parameter groups (trunk, MLP, experts, routers, convs)!
        def_lr_param = sig.parameters.get("lr")
        def_lr = float(def_lr_param.default) if (def_lr_param is not None and isinstance(def_lr_param.default, (int, float))) else 0.030
        lr_scale = (eff_lr / def_lr) if def_lr > 0.0 else 0.0
        for sub_lr_key in ("mlp_lr", "aux_lr", "aux_conv_lr"):
            if sub_lr_key in sig.parameters and sub_lr_key not in nm_kwargs:
                sub_def = sig.parameters[sub_lr_key].default
                if isinstance(sub_def, (int, float)):
                    nm_kwargs[sub_lr_key] = float(sub_def) * lr_scale

        eff_wd = float(nm_kwargs.get("mlp_wd", weight_decay))
        nm_kwargs["mlp_wd"] = eff_wd
        if eff_wd == 0.0:
            for sub_wd_key in ("attn_wd", "embed_weight_decay", "aux_conv_wd"):
                if sub_wd_key in sig.parameters and sub_wd_key not in nm_kwargs:
                    nm_kwargs[sub_wd_key] = 0.0

        if router_lr is not None:
            nm_kwargs.setdefault("router_lr", float(router_lr))
        nm_kwargs.setdefault("router_eps", float(router_eps))
        if eff_nm_world > 1:
            nm_kwargs.setdefault("shard_optimizer", True)
            nm_kwargs["shard_rank"] = eff_nm_rank
            nm_kwargs["shard_world_size"] = eff_nm_world
        hyb_opt = create_moe_vos_optimizer(model, **nm_kwargs)
        return _attach_normuon_clip_and_guard(
            hyb_opt,
            max_grad_norm=float(max_grad_norm),
            rank=eff_nm_rank,
            world_size=eff_nm_world,
            process_group=process_group,
            default_expert_ag_op=default_expert_ag_op,
        )

    raise ValueError(f"expert_opt_kind must be 'fused_adamw' or 'normuon', got {expert_opt_kind!r}")


__all__ = [
    "FusedBiasUpdate",
    "FusedExpertAdamW",
    "FusedShardedExpertAdamW",
    "clear_opt_caches",
    "create_fast_video_optimizer",
    "expert_shard_range",
    "get_opt_compiled_kernels",
]
