"""Native Zero-Subclass Blackwell `NVFP4[0..6]` MLPs (`float4_e2m1fn_x2` + `BlockWise1x16`) with
Wave-6A Single-Load `128x128` Dual-Axis Quantizer, `uint32` `SWIZZLE_32_4_4` Scale Packing,
Zero-`amax` 4-Step Sliding-Window GPU `amax_ring`, `16x16` Tensor-Core RHT, & Per-Rank Unbiased SR.

Zero-dependency PyTorch 2.15 + Triton 3.9 implementation of NVIDIA's NVFP4 training recipe
(`arXiv:2509.25149`) + Quartet (`arXiv:2505.14669`) + Gen-8A Wave-6A single-load delayed-amax
architecture integrated natively into `VOSHybridBlock._apply_norm2_mlp` and `VOSMLP.forward`
with ZERO class mutation / subclassing:
  1. **2-Level Microscaling (`[BlockWise1x16, TensorWise]`):** `float8_e4m3fn` per-16 scales in
     `SWIZZLE_32_4_4` layout packed via coalesced `uint32` vector stores (`_pack128x4_fp8_to_u32`)
     + scalar FP32 global scale.
  2. **Wave-6A Single-Load `128x128` Dual-Axis Quantizer (`_nvfp4_single_load_128x128_kernel`):**
     Reads `[128, 128]` (`2x 128x64` slabs) from HBM ONCE, computes `ReLU^2` / `d(ReLU^2)` ONCE,
     applies `tcgen05` `Q64` RHT on both Row and Col axes via in-register transpose, and records
     exact post-RHT block amaxes into a 4-step sliding-window GPU `amax_ring` (`[8, 6]` `int32`
     non-persistent buffer, `192 B/block`) via zero-contention check-before-atomic!
  3. **2-Stage Coalesced `(Add+)RMSNorm + NVFP4` (`_add_rmsnorm_stats_kernel` +
     `_rmsnorm_nvfp4_single_load_128x128_kernel`):** Exact zero-pass global scale theorem
     (`s_glob_row = sqrt(D)*max|w|/2688`, `s_glob_col = 4*sqrt(D)*max|w|/2688` if RHT else 1x)
     eliminates both the `amax` pass and the `134 MB` BF16 `h2` HBM write (`-0.94 GiB` across
     `blocks[0..6]`).
  4. **16x16 Orthogonal RHT + Unified Per-Rank Unbiased Backward SR (`seed_nvfp4_sr_rank`):**
     Single `_SR_STEP_COUNTER` shared across all NVFP4 paths so `--seed` + `ctx.rank` cleanly
     diverge backward SR streams across 8 DDP ranks (`8x` lower averaged SR variance at `0.00 ms`).
  5. **Exact FP32 `dw1`/`dw2` Accumulation (`#697` §3.1) & `T=16 -> T=8` Headroom (`2.50x`):**
     Direct `output_dtype=w.dtype` on Blackwell `F.scaled_mm`, `2.50x` headroom on `SITE_DY`/`SITE_DH`
     for `50/50` `T=16 -> T=8` interleave without scale clipping, and checkpoint-recompute-guarded
     single rotation (`grad_checkpoint=True` rotates `amax_ring` once per step, `no_grad`/eval never
     mutates `amax_ring`).
  6. **Surgical Scope & Automatic Cooldown (`min_m=10000`, `skip_last_n_blocks=1`):**
     Stage-1 `256^2` (`M < 10k`) stays fused MXFP8; `384^2`, `512^2 T=8`, and `512^2 T=16` run
     NVFP4 on `blocks[0..6]` while `block 7` stays MXFP8; `set_fp8_enabled(model, False)`,
     `set_nvfp4_enabled(model, False)`, and `model.eval()` fall back cleanly to pure BF16 with
     zero Dynamo recompiles, and `set_nvfp4_enabled(model, True)` automatically resets rings.
"""

from __future__ import annotations

import math
import os
import sys
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.fp8_fused import (
    _resolve_cuda_compute_dtype,
    _rmsnorm_bwd_multi_v1,
    has_module_hooks,
)
from second_opt.vos.fp8_linear import FP8Linear, _ceil_div, _pad_up

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


NVFP4_E2M1_MAX: float = 6.0
NVFP4_SCALE_E4M3_MAX: float = 448.0
NVFP4_MAX_PRODUCT: float = NVFP4_E2M1_MAX * NVFP4_SCALE_E4M3_MAX  # 2688.0

# 4-Step Sliding-Window GPU `amax_ring` Constants
NVFP4_RING_NUM_SITES: int = 8  # Power-of-2 for 1-CTA vectorized rotate (8x6 int32 = 192 B/blk)
NVFP4_RING_SLOTS: int = 6      # [0..3]=4-step history, 4=active max(h0..h3), 5=next_accum

SITE_W1: int = 0
SITE_W2: int = 1
SITE_A: int = 2
SITE_DY: int = 3
SITE_DH: int = 4
SITE_X: int = 5

# Post-RHT sliding-window safety headrooms (applied directly to exact post-RHT amax, NO 2.5x pre-RHT fudge!).
# P1-1: SITE_DY / SITE_DH raised to 2.50x so 50/50 T=16 -> T=8 interleave (~2.0x per-token dy jump) never clips!
DEFAULT_SITE_HEADROOMS: tuple[float, ...] = (
    1.25,  # SITE_W1: weights change slowly step-to-step
    1.25,  # SITE_W2: weights change slowly step-to-step
    1.50,  # SITE_A:  forward ReLU^2 activation
    2.50,  # SITE_DY: backward output gradient (T=16 -> T=8 interleave safe)
    2.50,  # SITE_DH: backward d(ReLU^2) gradient (T=16 -> T=8 interleave safe)
    1.50,  # SITE_X:  standalone MLP input x
    1.50,  # reserved
    1.50,  # reserved
)

_RHT16_SIGNS_PY: tuple[float, ...] = (
    1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
)
_RHT16_MAT_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_RHT64_BF16_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_BLACKWELL_PTX_CACHE: dict[int | None, bool] = {}

# Unified single per-rank backward SR PRNG state (P0-3: zero duplicate counters!)
_SR_STEP_COUNTER: int = 1337
_SR_RANK_SEEDED: bool = False
# [CARBON-GB-P1-2 / GB-P2-8] Per-device 1-element int32 GPU SR seed buffer advanced inside
# `_rotate_amax_ring_kernel` (0 extra launches!) or `_advance_gpu_sr_seed_kernel` during CUDA-Graph
# capture, so CroissAttn SR_COL/USE_SR masks never freeze across CUDA-Graph replays!
_GPU_SR_SEED_BUFS: dict[int, torch.Tensor] = {}

# GC-safe per-ring-storage bitmask tracking which sites have completed Step-0 exact seeding.
# Keyed by `(device.type, device.index, data_ptr)` with `weakref.finalize` attached to the owning
# ring tensor (never transient AOTAutograd views), so:
#   - 0 GPU->CPU syncs, 0 Dynamo guards/recompiles (lives inside opaque custom_op),
#   - 100% consistent across eager, CUDAGraph, AND AOTAutograd/torch.compile views,
#   - 0 `data_ptr` reuse collisions (cleared immediately when the owning tensor is GC'd)!
_RingKey = tuple[str, int | None, int]
_RING_SEEDED_MASK: dict[_RingKey, int] = {}
_RING_FINALIZERS: dict[_RingKey, weakref.finalize] = {}
_RING_TOKENS: dict[_RingKey, object] = {}
# [GB-P1-4] Per-(ring, site) checkpoint pass-1 replay metadata `(was_exact, seed_used)` so
# `grad_checkpoint(use_reentrant=False)` recompute uses identical mode/scales/SR-seed without mutating ring.
_RING_CKPT_REPLAY: dict[tuple[_RingKey, int], tuple[bool, int]] = {}
_RMSNORM_CKPT_SEED_REPLAY: dict[int, int] = {}
# Per-checkpoint-invocation replay store keyed weakly by PyTorch's `_CheckpointFrame` object so nested,
# repeated, CPU, and CUDA `checkpoint(..., use_reentrant=False)` invocations replay exact mode/scale/SR-seed
# bit-for-bit without leaking memory or mutating `amax_ring` / `_GPU_SR_SEED`.
_CKPT_REPLAY_STORE: weakref.WeakKeyDictionary[Any, dict[str, list[Any]]] = weakref.WeakKeyDictionary()
_CKPT_REPLAY_CURSOR: weakref.WeakKeyDictionary[Any, dict[str, int]] = weakref.WeakKeyDictionary()


def _ring_key(amax_ring: torch.Tensor) -> _RingKey:
    return (amax_ring.device.type, amax_ring.device.index, int(amax_ring.data_ptr()))


def _cleanup_ring_key(key: _RingKey, token: object) -> None:
    if _RING_TOKENS.get(key) is token:
        _RING_TOKENS.pop(key, None)
        _RING_SEEDED_MASK.pop(key, None)
        _RING_FINALIZERS.pop(key, None)
        for rk in [k for k in _RING_CKPT_REPLAY if k[0] == key]:
            _RING_CKPT_REPLAY.pop(rk, None)


def _attach_ring_finalizer(amax_ring: torch.Tensor, key: _RingKey) -> None:
    if key not in _RING_FINALIZERS:
        owner = amax_ring._base if amax_ring._base is not None else amax_ring
        token = object()
        _RING_TOKENS[key] = token
        _RING_FINALIZERS[key] = weakref.finalize(owner, _cleanup_ring_key, key, token)


def _is_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> bool:
    s_idx = int(site_idx)
    if bool(_RING_SEEDED_MASK.get(_ring_key(amax_ring), 0) & (1 << s_idx)):
        return True
    if (
        amax_ring.ndim == 2
        and s_idx < int(amax_ring.shape[0])
        and int(amax_ring.shape[1]) > 4
        and amax_ring.device.type in ("cpu", "cuda")
        and (not torch.compiler.is_compiling())
        and (not torch._subclasses.fake_tensor.is_fake(amax_ring))
        and ((not amax_ring.is_cuda) or (not torch.cuda.is_current_stream_capturing()))
    ):
        if int(amax_ring[s_idx, 4].item()) > 0:
            _mark_ring_site_seeded(amax_ring, s_idx)
            return True
    return False


def _mark_ring_site_seeded(amax_ring: torch.Tensor, site_idx: int) -> None:
    key = _ring_key(amax_ring)
    _attach_ring_finalizer(amax_ring, key)
    _RING_SEEDED_MASK[key] = _RING_SEEDED_MASK.get(key, 0) | (1 << int(site_idx))


def mark_nvfp4_amax_ring_seeded(amax_ring: torch.Tensor, site_mask: int = 0xFF) -> None:
    """Explicitly mark bitmask of sites on `amax_ring` as already seeded (e.g. after manual init)."""
    key = _ring_key(amax_ring)
    _attach_ring_finalizer(amax_ring, key)
    _RING_SEEDED_MASK[key] = int(site_mask)


def create_nvfp4_amax_ring(device: torch.device | str) -> torch.Tensor:
    """Allocate a fresh zeroed `[8, 6]` `int32` GPU `amax_ring` buffer (`192` bytes) with GC-safe tracking."""
    with torch.inference_mode(False):  # G18-C: never cache an inference tensor
        ring = torch.zeros((NVFP4_RING_NUM_SITES, NVFP4_RING_SLOTS), device=device, dtype=torch.int32)
    key = _ring_key(ring)
    old_fin = _RING_FINALIZERS.pop(key, None)
    if old_fin is not None:
        old_fin.detach()
    _RING_SEEDED_MASK.pop(key, None)
    token = object()
    _RING_TOKENS[key] = token
    _RING_FINALIZERS[key] = weakref.finalize(ring, _cleanup_ring_key, key, token)
    return ring


def reset_nvfp4_amax_ring(amax_ring: torch.Tensor) -> None:
    """Zero a single `amax_ring` buffer and clear its seeded bitmask so next call re-seeds exact."""
    amax_ring.zero_()
    rk = _ring_key(amax_ring)
    _RING_SEEDED_MASK.pop(rk, None)
    for k in [k for k in _RING_CKPT_REPLAY if k[0] == rk]:
        _RING_CKPT_REPLAY.pop(k, None)


def reset_nvfp4_amax_rings(model: nn.Module) -> int:
    """Reset all NVFP4 `amax_ring` buffers (both MLP `_nvfp4_amax_ring` and QKV+O `_nvfp4_qkv_amax_ring`) across `model`."""
    count = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        for attr in ("_nvfp4_amax_ring", "_nvfp4_qkv_amax_ring"):
            ring = getattr(orig, attr, None)
            if isinstance(ring, torch.Tensor) and id(ring) not in seen:
                seen.add(id(ring))
                reset_nvfp4_amax_ring(ring)
                count += 1
    return count


def _get_gpu_sr_seed_buf(device: torch.device) -> torch.Tensor:
    """Return persistent per-device 1-element `int32` GPU SR seed tensor (zero-allocation in hot path)."""
    if device.type == "cuda":
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
        canon_dev = torch.device("cuda", dev_idx)
    else:
        dev_idx = -1
        canon_dev = device
    buf = _GPU_SR_SEED_BUFS.get(dev_idx)
    if buf is None or buf.device != canon_dev:
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
            buf = torch.zeros((1,), device=canon_dev, dtype=torch.int32)
        _GPU_SR_SEED_BUFS[dev_idx] = buf
    return buf


def _advance_gpu_sr_seed(device: torch.device) -> torch.Tensor:
    """Advance per-device GPU SR seed buffer in-place via 1-CTA custom-op Triton kernel (CUDA-Graph & compile safe)."""
    buf = _get_gpu_sr_seed_buf(device)
    if _HAS_TRITON and device.type == "cuda":
        _nvfp4_advance_gpu_sr_seed_v1(buf)
    return buf


def seed_nvfp4_sr_rank(rank: int, base_seed: int = 42) -> int:
    """Seed backward SR PRNG independently per DDP rank (`8x` lower averaged SR variance across 8 GPUs!)."""
    global _SR_STEP_COUNTER, _SR_RANK_SEEDED
    h = (
        1337
        ^ ((int(base_seed) * 2654435761) & 0x7FFFFFFF)
        ^ (((int(rank) + 1) * 0x9E3779B9) & 0x7FFFFFFF)
    ) & 0x7FFFFFFF
    _SR_STEP_COUNTER = h if h != 0 else 1337
    _SR_RANK_SEEDED = True
    if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        for buf in _GPU_SR_SEED_BUFS.values():
            buf.zero_()
    return _SR_STEP_COUNTER


def _next_sr_seed() -> int:
    global _SR_STEP_COUNTER, _SR_RANK_SEEDED
    if not _SR_RANK_SEEDED:
        _SR_RANK_SEEDED = True
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            try:
                seed_nvfp4_sr_rank(torch.distributed.get_rank(), 42)
            except Exception:
                pass
    _SR_STEP_COUNTER = (_SR_STEP_COUNTER * 1664525 + 1013904223) & 0x7FFFFFFF
    return _SR_STEP_COUNTER


# CroissAttn Gap #1: forward-saved col operands (consumed only by the backward dW/dX GEMMs) use SR with a fresh seed
# whenever `use_bwd_sr`; row operands (forward GEMMs) stay RTN. Kill switch for A/B: `SECOND_OPT_NVFP4_FWD_COL_SR=0`
# or `set_nvfp4_fwd_col_sr(False)` restores the pre-CroissAttn RTN col operands (bias ~4x higher, variance lower).
_NVFP4_FWD_COL_SR = os.environ.get("SECOND_OPT_NVFP4_FWD_COL_SR", "1") != "0"


def set_nvfp4_fwd_col_sr(enabled: bool) -> bool:
    """Enable/disable SR on forward-saved NVFP4 col operands; returns the previous setting."""
    global _NVFP4_FWD_COL_SR
    prev = _NVFP4_FWD_COL_SR
    _NVFP4_FWD_COL_SR = bool(enabled)
    return prev


def _fwd_col_sr(use_bwd_sr: bool) -> bool:
    return bool(use_bwd_sr) and _NVFP4_FWD_COL_SR


_REENTRANT_CKPT_CLS = getattr(torch.utils.checkpoint, "CheckpointFunction", None)
_REENTRANT_CKPT_FWD_CODE = _REENTRANT_CKPT_CLS.forward.__code__ if _REENTRANT_CKPT_CLS is not None else None
_REENTRANT_CKPT_BWD_CODE = _REENTRANT_CKPT_CLS.backward.__code__ if _REENTRANT_CKPT_CLS is not None else None
_CHECKPOINT_IMPL_FN = getattr(torch.utils.checkpoint, "_checkpoint_impl", None)
_CHECKPOINT_IMPL_CODE = _CHECKPOINT_IMPL_FN.__code__ if _CHECKPOINT_IMPL_FN is not None else None


class _CkptFrameKey:
    """Weak-referenceable key attached to reentrant `CheckpointFunction` `ctx` objects."""

    __slots__ = ("__weakref__",)


def _ckpt_key_for_reentrant_ctx(ctx: Any) -> Any:
    key = getattr(ctx, "_second_opt_ckpt_key", None)
    if key is None:
        key = _CkptFrameKey()
        ctx._second_opt_ckpt_key = key
    return key


def _find_non_reentrant_frame(hook_fn: Any, depth: int = 0) -> Any | None:
    if depth > 4 or hook_fn is None:
        return None
    if isinstance(hook_fn, weakref.ReferenceType):
        hook_fn = hook_fn()
        if hook_fn is None:
            return None
    if type(hook_fn).__name__ == "_CheckpointFrame":
        return hook_fn
    cl = getattr(hook_fn, "__closure__", None)
    if cl:
        for cell in cl:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            res = _find_non_reentrant_frame(val, depth + 1)
            if res is not None:
                return res
    return None


def _extract_recompute_gid(hook_fn: Any) -> Any:
    co = getattr(hook_fn, "__code__", None)
    cl = getattr(hook_fn, "__closure__", None)
    if co is not None and cl is not None:
        for name, cell in zip(getattr(co, "co_freevars", ()), cl):
            if name == "gid":
                try:
                    return cell.cell_contents
                except ValueError:
                    return None
    return None


def _get_checkpoint_scopes() -> tuple[int, Any | None, Any | None, tuple[Any, ...]]:
    """Return `(mode, frame_key, exec_token, pass1_frames)` across arbitrary nested reentrant & non-reentrant checkpoints.

    Walks from innermost frame outward so:
      - `rec_frame` / `rec_token` identify the INNERMOST checkpoint currently recomputing (`mode == 2`), if any.
      - `pass1_frames` collects EVERY active pass-1 checkpoint scope ABOVE `rec_frame` (innermost -> outermost),
        including an inner checkpoint starting pass-1 inside an outer checkpoint's recomputation!
      - Outside any checkpoint (`not is_nr_hook and grad_on and tid < 0`), returns immediately without stack walk.
    """
    if torch.compiler.is_compiling():
        return 0, None, None, ()
    get_tid = getattr(torch._C, "_current_graph_task_id", None)
    tid = int(get_tid()) if callable(get_tid) else -1
    grad_on = torch.is_grad_enabled()

    top_hooks_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    hooks = top_hooks_fn(False) if callable(top_hooks_fn) else None
    is_nr_hook = bool(hooks is not None and getattr(hooks[0], "_checkpoint_internal", False))

    # Zero-overhead fast path outside any checkpoint or backward graph task
    if (not is_nr_hook) and grad_on and (tid < 0):
        return 0, None, None, ()

    pass1_frames: list[Any] = []
    pass1_seen: set[int] = set()
    rec_frame: Any | None = None
    rec_token: Any | None = None

    try:
        f = sys._getframe(2)
    except ValueError:
        f = None

    while f is not None:
        co = f.f_code
        if co is _REENTRANT_CKPT_BWD_CODE:
            # Recomputing iff `"outputs"` not yet assigned; once `"outputs"` exists, we are inside nested
            # `torch.autograd.backward(outputs, ...)` so skip this outer frame and keep scanning if needed.
            if tid >= 0 and ("outputs" not in f.f_locals) and (rec_frame is None):
                ctx = f.f_locals.get("ctx")
                if ctx is not None:
                    rec_frame = _ckpt_key_for_reentrant_ctx(ctx)
                    rec_token = (tid, id(f))
        elif co is _REENTRANT_CKPT_FWD_CODE:
            if (not grad_on) and (rec_frame is None):
                ctx = f.f_locals.get("ctx")
                if ctx is not None and bool(getattr(ctx, "next_functions", ())):
                    key = _ckpt_key_for_reentrant_ctx(ctx)
                    kid = id(key)
                    if kid not in pass1_seen:
                        pass1_seen.add(kid)
                        pass1_frames.append(key)
        elif co.co_name == "unpack_hook" and ("frame" in f.f_locals):
            nf = f.f_locals.get("frame")
            if nf is not None and type(nf).__name__ == "_CheckpointFrame" and (rec_frame is None):
                rec_frame = nf
                rec_token = (tid, f.f_locals.get("gid"), id(f))
        elif is_nr_hook and (co is _CHECKPOINT_IMPL_CODE) and ("gen" in f.f_locals) and (rec_frame is None):
            gf = getattr(f.f_locals.get("gen"), "gi_frame", None)
            nf = gf.f_locals.get("new_frame") if gf is not None else None
            if (
                nf is not None
                and type(nf).__name__ == "_CheckpointFrame"
                and (not bool(getattr(nf, "forward_completed", False)))
            ):
                nid = id(nf)
                if nid not in pass1_seen:
                    pass1_seen.add(nid)
                    pass1_frames.append(nf)
        f = f.f_back

    # Fallback when custom saved-tensor hooks are active without `_checkpoint_impl` / `unpack_hook` on stack
    if is_nr_hook and (rec_frame is None) and (not pass1_frames):
        assert hooks is not None
        nr_frame = _find_non_reentrant_frame(hooks[0])
        if nr_frame is not None:
            gid = _extract_recompute_gid(hooks[0])
            if bool(getattr(nr_frame, "forward_completed", False)) or (gid is not None):
                rec_frame = nr_frame
                rec_token = (tid, gid, id(hooks[0]))
            else:
                pass1_frames.append(nr_frame)

    if rec_frame is not None:
        return 2, rec_frame, rec_token, tuple(pass1_frames)
    if pass1_frames:
        return 1, pass1_frames[0], None, tuple(pass1_frames)

    fn = getattr(torch.utils.checkpoint, "_is_recomputing", None)
    if callable(fn) and bool(fn()):
        return 2, None, (tid, None, None), ()
    return 0, None, None, ()


def _get_checkpoint_state() -> tuple[int, Any | None, Any | None]:
    """Return `(mode, frame_key, exec_token)` for BOTH `use_reentrant=False` and `use_reentrant=True` checkpoints:
      - `mode == 0`: outside checkpointing
      - `mode == 1`: initial forward pass (pass 1)
      - `mode == 2`: backward recomputation pass (pass 2+), with `exec_token` unique per recomputation execution.
    """
    mode, frame, exec_token, _ = _get_checkpoint_scopes()
    return mode, frame, exec_token


def _get_checkpoint_mode_and_frame() -> tuple[int, Any | None]:
    """Return `(mode, frame_key)` for BOTH `use_reentrant=False` and `use_reentrant=True` checkpoints."""
    mode, frame, _ = _get_checkpoint_state()
    return mode, frame


def _is_checkpoint_recomputing() -> bool:
    """Return True iff inside activation-checkpoint backward recomputation (BOTH `use_reentrant=False` and `True`)."""
    mode, _, _ = _get_checkpoint_state()
    return mode == 2


def _is_checkpoint_first_pass() -> bool:
    """Return True iff inside the initial forward pass of `checkpoint(..., use_reentrant=False|True)`."""
    mode, _, _ = _get_checkpoint_state()
    return mode == 1


def _is_effective_grad_enabled() -> bool:
    """True when autograd is enabled OR inside a grad-building reentrant checkpoint forward pass."""
    if torch.is_grad_enabled():
        return True
    _, _, _, pass1_frames = _get_checkpoint_scopes()
    return bool(pass1_frames)


def _get_checkpoint_frame() -> Any | None:
    """Return the active checkpoint frame/context key for both pass 1 and recompute, or None."""
    mode, frame, _ = _get_checkpoint_state()
    return frame if mode != 0 else None


def _ckpt_record(bucket: str, payload: Any) -> None:
    """Record per-checkpoint-invocation metadata across all active pass-1 checkpoint scopes."""
    _, _, _, pass1_frames = _get_checkpoint_scopes()
    if not pass1_frames:
        return
    for pf in pass1_frames:
        store = _CKPT_REPLAY_STORE.get(pf)
        if store is None:
            store = {}
            _CKPT_REPLAY_STORE[pf] = store
        store.setdefault(bucket, []).append(payload)


def _ckpt_pop(bucket: str) -> Any | None:
    """Pop matching pass-1 metadata during recomputation and propagate to any nested inner pass-1 scopes."""
    mode, frame, exec_token, pass1_frames = _get_checkpoint_scopes()
    if mode != 2 or frame is None:
        return None
    store = _CKPT_REPLAY_STORE.get(frame)
    if not store:
        return None
    entries = store.get(bucket)
    if not entries:
        return None
    rec = _CKPT_REPLAY_CURSOR.get(frame)
    if rec is None or rec[0] != exec_token:
        cursors: dict[str, int] = {}
        _CKPT_REPLAY_CURSOR[frame] = (exec_token, cursors)
    else:
        cursors = rec[1]
    idx = cursors.get(bucket, 0)
    cursors[bucket] = idx + 1
    payload = entries[idx % len(entries)]
    # Propagate replayed payload into any inner checkpoint starting pass-1 inside this outer recomputation!
    for pf in pass1_frames:
        if pf is not frame:
            pstore = _CKPT_REPLAY_STORE.get(pf)
            if pstore is None:
                pstore = {}
                _CKPT_REPLAY_STORE[pf] = pstore
            pstore.setdefault(bucket, []).append(payload)
    return payload


def _is_blackwell_cuda(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index
    val = _BLACKWELL_PTX_CACHE.get(idx)
    if val is None:
        val = bool(torch.cuda.get_device_capability(device)[0] >= 10)
        _BLACKWELL_PTX_CACHE[idx] = val
    return val


def is_nvfp4_available(device: torch.device | None = None) -> bool:
    """Return True if native Blackwell (`sm_100+`) `NVFP4` `F.scaled_mm` is available."""
    if not torch.cuda.is_available() or not _HAS_TRITON:
        return False
    dev = torch.device("cuda") if device is None else device
    return _is_blackwell_cuda(dev) and hasattr(torch, "float4_e2m1fn_x2")


_ENABLE_FAST_TRITON_LAUNCH: bool = True
_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}


def _has_triton_hooks() -> bool:
    """True iff Triton runtime debug/interpret mode or any launch enter/exit hook is installed."""
    if not _HAS_TRITON or triton is None:
        return True
    knobs = getattr(triton, "knobs", None)
    rt = getattr(knobs, "runtime", None) if knobs is not None else None
    if rt is None:
        return True
    if getattr(rt, "debug", False) or getattr(rt, "interpret", False):
        return True
    eh = getattr(rt, "launch_enter_hook", None)
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = getattr(rt, "launch_exit_hook", None)
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _int_spec_tag(v: int) -> int:
    """Exact match to Triton 3.9 `native_specialize_impl`: `1` -> constexpr, `% 16 == 0` -> `'D'`, else `''`."""
    return 1 if v == 1 else (2 if (v % 16 == 0) else 0)


def _ptr_align_mask(*tensors: torch.Tensor) -> int:
    """Bitmask of 16-byte pointer alignments matching Triton 3.9 tensor divisibility specialization."""
    mask = 0
    for i, t in enumerate(tensors):
        if (t.data_ptr() & 15) == 0:
            mask |= 1 << i
    return mask


def _fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-binder Triton C-launcher fast path with automatic standard Triton launch fallback."""
    if _ENABLE_FAST_TRITON_LAUNCH and (not torch.compiler.is_compiling()) and (not _has_triton_hooks()):
        entry = _TRITON_CK_CACHE.get(cache_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            g0 = grid[0]
            g1 = grid[1] if len(grid) > 1 else 1
            g2 = grid[2] if len(grid) > 2 else 1
            run_fn(
                g0,
                g1,
                g2,
                torch.cuda.current_stream(device).cuda_stream,
                fn_handle,
                packed_meta,
                None,
                None,
                None,
                *runtime_args,
            )
            return
        ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
        if (
            ck is not None
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            _TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)
        return
    jit_fn[grid](*runtime_args, **constexpr_kwargs)


def get_rht16_matrix(device: torch.device) -> torch.Tensor:
    """Return cached exact orthogonal `16x16` RHT matrix `Q = diag(s) @ H_16` (`Q @ Q^T == I_16`)."""
    key = (device.type, device.index)
    mat = _RHT16_MAT_CACHE.get(key)
    if mat is None:
        with torch.inference_mode(False), torch.no_grad():
            h = torch.tensor([[1.0]], dtype=torch.float32)
            for _ in range(4):
                h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
            h = h * 0.25
            signs = torch.tensor(_RHT16_SIGNS_PY, dtype=torch.float32)
            mat = (signs[:, None] * h).to(device=device).contiguous()
        _RHT16_MAT_CACHE[key] = mat
    return mat


def get_rht64_block_diag_bf16(device: torch.device) -> torch.Tensor:
    """Return cached exact `64x64` BF16 `block_diag(Q16, Q16, Q16, Q16)` (`+-0.25` is bit-exact in BF16)."""
    key = (device.type, device.index)
    mat = _RHT64_BF16_CACHE.get(key)
    if mat is None:
        with torch.inference_mode(False), torch.no_grad():
            q16 = get_rht16_matrix(device).to(dtype=torch.bfloat16)
            mat = torch.block_diag(q16, q16, q16, q16).contiguous()
        _RHT64_BF16_CACHE[key] = mat
    return mat


# =============================================================================
# 1. Pure PyTorch Reference NVFP4 Quantizer & Unpacker (CPU + Unit Tests)
# =============================================================================


def _to_blocked_e4m3_reference(scales_fp8: torch.Tensor) -> torch.Tensor:
    """Reference SWIZZLE_32_4_4 blocking for `[R, C]` `float8_e4m3fn` scales."""
    R, C = scales_fp8.shape
    num_r_tiles = _ceil_div(R, 128)
    num_c_tiles = _ceil_div(C, 4)
    R_pad = num_r_tiles * 128
    C_pad = num_c_tiles * 4
    padded = torch.zeros((R_pad, C_pad), device=scales_fp8.device, dtype=torch.uint8)
    padded[:R, :C] = scales_fp8.view(torch.uint8)
    blocked = (
        padded.view(num_r_tiles, 4, 32, num_c_tiles, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(R_pad, C_pad)
    )
    return blocked.view(torch.float8_e4m3fn)


def _ceil_e4m3_torch(t: torch.Tensor) -> torch.Tensor:
    """Bit-exact upward E4M3 ceiling of FP32 `t` in `[0, 448]` (CroissAttn `_ceil_e4m3` for positive inputs).

    `.to(float8_e4m3fn)` is round-to-nearest, which rounds block scales DOWN up to 6.25% of the time and pushes
    the block max above `FP4_MAX = 6.0`, where `satfinite` clips it and breaks SR unbiasedness. Bumping the RN
    code by one ULP whenever it landed below the target gives the smallest E4M3 value `>= t` (monotone across the
    subnormal/normal boundary; `0x7E = 448` is the max finite code). Zero targets keep scale 0 (payload is 0).
    """
    rn = t.to(torch.float8_e4m3fn)
    u8 = rn.view(torch.uint8)
    up = (rn.float() < t) & (u8 < 0x7E)
    return torch.where(up, u8 + 1, u8).to(torch.uint8).view(torch.float8_e4m3fn)


def _quantize_e2m1_rtn_pytorch(u: torch.Tensor) -> torch.Tensor:
    """Exact IEEE RTN-even quantization of FP32 tensor `u` to 4-bit E2M1 codes (`uint8` in 0..15)."""
    sign = (u < 0).to(torch.uint8) << 3
    a = u.abs()
    code = torch.where(a > 0.25, 1, 0)
    code = torch.where(a >= 0.75, 2, code)
    code = torch.where(a > 1.25, 3, code)
    code = torch.where(a >= 1.75, 4, code)
    code = torch.where(a > 2.50, 5, code)
    code = torch.where(a >= 3.50, 6, code)
    code = torch.where(a > 5.00, 7, code)
    return sign | code.to(torch.uint8)


def _quantize_e2m1_sr_pytorch(u: torch.Tensor, rand_u01: torch.Tensor) -> torch.Tensor:
    """Exact unbiased stochastic rounding to 4-bit E2M1 codes (`uint8` in 0..15)."""
    sign = (u < 0).to(torch.uint8) << 3
    a = u.abs().clamp(max=NVFP4_E2M1_MAX)
    c_lo = torch.zeros_like(a, dtype=torch.int32)
    lo = torch.zeros_like(a)
    inv_span = torch.full_like(a, 2.0)

    for thresh, idx, span_inv in (
        (0.5, 1, 2.0),
        (1.0, 2, 2.0),
        (1.5, 3, 2.0),
        (2.0, 4, 1.0),
        (3.0, 5, 1.0),
        (4.0, 6, 0.5),
    ):
        m = a >= thresh
        c_lo = torch.where(m, idx, c_lo)
        lo = torch.where(m, thresh, lo)
        inv_span = torch.where(m, span_inv, inv_span)

    prob = ((a - lo) * inv_span).clamp(0.0, 1.0)
    code = (c_lo + (rand_u01 < prob).to(torch.int32)).clamp(max=7).to(torch.uint8)
    return sign | code


def dequantize_nvfp4_reference(
    q_packed: torch.Tensor,         # [R, C // 2] float4_e2m1fn_x2
    s_blk_swiz: torch.Tensor,       # [pad128(R), pad4(C // 16)] float8_e4m3fn
    s_global: torch.Tensor,         # [1] float32
    *,
    use_rht: bool = False,
) -> torch.Tensor:
    """Reference dequantizer inverting `SWIZZLE_32_4_4` + E2M1 unpack (+ optional inverse RHT)."""
    R, C_half = q_packed.shape
    C = C_half * 2
    u8 = q_packed.view(torch.uint8)
    lo_nib = (u8 & 0x0F).to(torch.long)
    hi_nib = ((u8 >> 4) & 0x0F).to(torch.long)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=q_packed.device,
        dtype=torch.float32,
    )
    vals = torch.stack([lut[lo_nib], lut[hi_nib]], dim=-1).reshape(R, C)

    num_r_tiles = _ceil_div(R, 128)
    num_c_tiles = _ceil_div(C // 16, 4)
    su8 = s_blk_swiz.view(torch.uint8).view(num_r_tiles, num_c_tiles, 32, 4, 4)
    unswiz = su8.permute(0, 3, 2, 1, 4).contiguous().view(num_r_tiles * 128, num_c_tiles * 4)
    s_blk = unswiz[:R, : C // 16].view(torch.float8_e4m3fn).float()

    x_rot = (vals.view(R, C // 16, 16) * s_blk.unsqueeze(-1) * s_global.float()).reshape(R, C)
    if use_rht:
        q_mat = get_rht16_matrix(q_packed.device)
        return (x_rot.view(R, C // 16, 16) @ q_mat.t()).reshape(R, C)
    return x_rot


def _float_to_pos_i32(val: float) -> int:
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        return 0
    t = torch.tensor(min(f, 3.4028234e38), dtype=torch.float32)
    return int(t.view(torch.int32).item())


def _safe_finite_max_scalar(t: torch.Tensor) -> float:
    if t.numel() == 0:
        return 0.0
    fin = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
    return float(fin.max().item())


def _nvfp4_single_load_pytorch_impl(
    xc: torch.Tensor,
    dac: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    *,
    s_global_override: torch.Tensor | None = None,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Pure PyTorch reference returning `(q_row, s_row, q_col, s_col, s_global, post_rht_amax)`."""
    R, C = xc.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)

    # [A01 / GB-P2-1] Round FP32 weights (ZeRO-1 owner master weights) to BF16 before amax/quant so owner & 7 peers
    # (BF16 all-gather) match bit-for-bit across Triton & PyTorch paths, while preserving FP32 activations/grads!
    xf = xc.to(torch.bfloat16).float() if (is_weight and fuse_mode == 0 and xc.dtype == torch.float32) else xc.float()
    if fuse_mode == 1:
        xf = F.relu(xf).square()
    elif fuse_mode == 2:
        xf = torch.where(xf > 0.0, dac.float() * (2.0 * xf), torch.zeros_like(xf))

    if s_global_override is not None:
        s_global = s_global_override.reshape(1).to(device=xc.device, dtype=torch.float32)
    else:
        if xf.numel() > 0:
            xf_abs = xf.abs()
            pre_amax = torch.where(torch.isfinite(xf_abs), xf_abs, torch.zeros_like(xf_abs)).max()
        else:
            pre_amax = torch.zeros((), device=xc.device, dtype=torch.float32)
        scale_mult = (4.0 / NVFP4_MAX_PRODUCT) if use_rht else (1.0 / NVFP4_MAX_PRODUCT)
        s_global = torch.clamp(pre_amax * scale_mult, min=1e-12).reshape(1).to(dtype=torch.float32)

    x_pad = F.pad(xf, (0, 0, 0, R_pad - R)) if R_pad != R else xf
    post_rht_max = 0.0

    if need_row:
        x_blk = x_pad.view(R_pad, C // 16, 16)
        if use_rht:
            x_blk = x_blk @ get_rht16_matrix(xc.device)
        xb_abs = x_blk.abs()
        blk_amax = torch.where(torch.isfinite(xb_abs), xb_abs, torch.zeros_like(xb_abs)).max(dim=-1).values
        post_rht_max = max(post_rht_max, _safe_finite_max_scalar(blk_amax))
        s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0))
        s_eff = s_blk_fp8.float() * s_global
        inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
        u = x_blk * inv_eff.unsqueeze(-1)
        if use_sr:
            gen = torch.Generator(device=xc.device).manual_seed(int(sr_seed) & 0x7FFFFFFF)
            nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen))
        else:
            nib = _quantize_e2m1_rtn_pytorch(u)
        nib_2 = nib.view(R_pad, C // 2, 2)
        q_row = ((nib_2[..., 0] & 0x0F) | ((nib_2[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_row = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_row = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_row = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    if need_col:
        xt_blk = x_pad.t().contiguous().view(C, R_pad // 16, 16)
        xt_blk = torch.where(torch.isfinite(xt_blk), xt_blk, torch.zeros_like(xt_blk))
        if use_rht:
            xt_blk = xt_blk @ get_rht16_matrix(xc.device)
        xt_abs = xt_blk.abs()
        blk_amax = torch.where(torch.isfinite(xt_abs), xt_abs, torch.zeros_like(xt_abs)).max(dim=-1).values
        post_rht_max = max(post_rht_max, _safe_finite_max_scalar(blk_amax))
        s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0))
        s_eff = s_blk_fp8.float() * s_global
        inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
        u = xt_blk * inv_eff.unsqueeze(-1)
        if use_sr or use_sr_col:
            gen = torch.Generator(device=xc.device).manual_seed((int(sr_seed) ^ 0x5A5A5A5A) & 0x7FFFFFFF)
            nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen))
        else:
            nib = _quantize_e2m1_rtn_pytorch(u)
        nib_2 = nib.view(C, R_pad // 2, 2)
        q_col = ((nib_2[..., 0] & 0x0F) | ((nib_2[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_col = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    return q_row, s_row, q_col, s_col, s_global, post_rht_max


# =============================================================================
# 2. Triton 3.9 Wave-6A Single-Load 128x128 Dual-Axis NVFP4 + RMSNorm + Ring
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _e4m3_ceil(t):
        """Bit-exact upward E4M3 ceiling of FP32 `t` in `[0, 448]` -> `float8e4nv` (see `_ceil_e4m3_torch`)."""
        sb_rn = t.to(tl.float8e4nv)
        sb_u8 = tl.cast(sb_rn, tl.uint8, bitcast=True)
        up = (sb_rn.to(tl.float32) < t) & (sb_u8 < 0x7E)
        return tl.cast(tl.where(up, sb_u8 + 1, sb_u8).to(tl.uint8), tl.float8e4nv, bitcast=True)

    @triton.jit
    def _quant_e2m1_pack64_u16(u, sr_seed_u32, offs_u32, USE_SR: tl.constexpr, USE_PTX: tl.constexpr):
        """Quantize `[128, 64]` FP32 `u` to E2M1x2 packed `[128, 16]` `uint16`."""
        if USE_PTX:
            ev, od = tl.split(tl.reshape(u, (128, 32, 2)))
            a0, a2 = tl.split(tl.reshape(ev, (128, 16, 2)))
            a1, a3 = tl.split(tl.reshape(od, (128, 16, 2)))
            if USE_SR:
                h = (offs_u32 ^ sr_seed_u32) * 0x27D4EB2D
                h = (h ^ (h >> 15)) * 0x85EBCA6B
                h = h ^ (h >> 13)
                return tl.inline_asm_elementwise(
                    asm="cvt.rs.satfinite.e2m1x4.f32 $0, {$4, $3, $2, $1}, $5;",
                    constraints="=h,f,f,f,f,r",
                    args=[a0, a1, a2, a3, h],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )
            else:
                return tl.inline_asm_elementwise(
                    asm="{ .reg .b8 b0, b1; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; mov.b16 $0, {b0, b1}; }",
                    constraints="=h,f,f,f,f",
                    args=[a0, a1, a2, a3],
                    dtype=tl.uint16,
                    is_pure=True,
                    pack=1,
                )

        sign = tl.where(u < 0.0, 8, 0).to(tl.uint8)
        a = tl.abs(u)
        if USE_SR:
            ac = tl.minimum(a, 6.0)
            s = tl.where(ac < 2.0, 2.0 * ac, tl.where(ac < 4.0, ac + 2.0, 0.5 * ac + 4.0))
            fl = tl.floor(s)
            prob = s - fl
            idx64 = tl.arange(0, 64).to(tl.uint32)
            base_h = tl.reshape(tl.broadcast_to(offs_u32[:, :, None], (128, 16, 4)), (128, 64))
            h = ((base_h * 4 + (idx64[None, :] & 3)) ^ sr_seed_u32) * 0x27D4EB2D
            h = (h ^ (h >> 15)) * 0x85EBCA6B
            h = h ^ (h >> 13)
            rand_u = (h & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
            mag = tl.minimum(fl.to(tl.int32) + tl.where(rand_u < prob, 1, 0), 7).to(tl.uint8)
        else:
            mag = tl.where(a > 0.25, 1, 0)
            mag = tl.where(a >= 0.75, 2, mag)
            mag = tl.where(a > 1.25, 3, mag)
            mag = tl.where(a >= 1.75, 4, mag)
            mag = tl.where(a > 2.50, 5, mag)
            mag = tl.where(a >= 3.50, 6, mag)
            mag = tl.where(a > 5.00, 7, mag).to(tl.uint8)
        nib = sign | mag
        ev, od = tl.split(tl.reshape(nib, (128, 32, 2)))
        b = ((ev & 0x0F) | ((od & 0x0F) << 4)).to(tl.uint16)
        b_lo, b_hi = tl.split(tl.reshape(b, (128, 16, 2)))
        return b_lo | (b_hi << 8)

    @triton.jit
    def _pack_e2m1_rtn_u16_64(u, USE_PTX: tl.constexpr):
        """Pack `[64, 64]` FP32 `u` -> `[64, 16]` `uint16` via RTN-even."""
        if USE_PTX:
            ev, od = tl.split(tl.reshape(u, (64, 32, 2)))
            a0, a2 = tl.split(tl.reshape(ev, (64, 16, 2)))
            a1, a3 = tl.split(tl.reshape(od, (64, 16, 2)))
            return tl.inline_asm_elementwise(
                asm="{ .reg .b8 b0, b1; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; mov.b16 $0, {b0, b1}; }",
                constraints="=h,f,f,f,f",
                args=[a0, a1, a2, a3],
                dtype=tl.uint16,
                is_pure=True,
                pack=1,
            )
        sign = tl.where(u < 0.0, 8, 0).to(tl.uint8)
        a = tl.abs(u)
        mag = tl.where(a > 0.25, 1, 0)
        mag = tl.where(a >= 0.75, 2, mag)
        mag = tl.where(a > 1.25, 3, mag)
        mag = tl.where(a >= 1.75, 4, mag)
        mag = tl.where(a > 2.50, 5, mag)
        mag = tl.where(a >= 3.50, 6, mag)
        mag = tl.where(a > 5.00, 7, mag).to(tl.uint8)
        ev, od = tl.split(tl.reshape(sign | mag, (64, 32, 2)))
        b = ((ev & 0x0F) | ((od & 0x0F) << 4)).to(tl.uint16)
        b_lo, b_hi = tl.split(tl.reshape(b, (64, 16, 2)))
        return b_lo | (b_hi << 8)

    @triton.jit
    def _pack128x4_fp8_to_u32(s_blk_fp8):
        """Pack `[128, 4]` `float8_e4m3fn` scales into `[128]` `uint32` for coalesced `SWIZZLE_32_4_4` store."""
        su = tl.cast(s_blk_fp8, tl.uint8, bitcast=True).to(tl.uint32)
        ev, od = tl.split(tl.reshape(su, (128, 2, 2)))
        b0, b2 = tl.split(ev)
        b1, b3 = tl.split(od)
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    @triton.jit
    def _finite_abs(x):
        a = tl.abs(x)
        return tl.where(a <= 3.4028234663852886e38, a, 0.0)

    @triton.jit
    def _nvfp4_fused_amax_kernel(
        x_ptr,
        da_ptr,
        amax_i32_ptr,
        N,
        FUSE_MODE: tl.constexpr,   # 0=plain, 1=relu2_fwd, 2=relu2_bwd
        BLOCK: tl.constexpr,
        IS_WEIGHT: tl.constexpr = False,
    ):
        """Zero-allocation persistent global amax via float-ordered int32 atomic_max."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        B64 = tl.full((), BLOCK, tl.int64)
        stride = n_progs * B64

        base = pid * B64
        local_max = tl.full((), 0.0, dtype=tl.float32)

        while base < N64:
            offs = base + tl.arange(0, BLOCK).to(tl.int64)
            m = offs < N64
            v = tl.load(x_ptr + offs, mask=m, other=0.0)
            if FUSE_MODE == 0:
                # [A01 / GB-P2-1] Round FP32 weights (ZeRO-1 owner master weights) to BF16 in-register so owner &
                # 7 peers (BF16 all-gather) emit bit-identical amax & s_global; keep FP32 activations/grads intact!
                v_eff = v.to(tl.bfloat16) if (IS_WEIGHT and v.dtype == tl.float32) else v
                a = tl.abs(v_eff).to(tl.float32)
            elif FUSE_MODE == 1:
                a = tl.maximum(v, 0.0).to(tl.float32)
            else:
                vf = v.to(tl.float32)
                dv = tl.load(da_ptr + offs, mask=m, other=0.0).to(tl.float32)
                a = tl.where(vf > 0.0, tl.abs(dv) * (2.0 * vf), 0.0)
            a_fin = tl.where((tl.cast(a, tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000, a, 0.0)
            if FUSE_MODE == 1:
                a_sq = a_fin * a_fin
                a_fin = tl.where((tl.cast(a_sq, tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000, a_sq, 0.0)
            local_max = tl.maximum(local_max, tl.max(a_fin, axis=0))
            base += stride

        is_fin = (tl.cast(local_max, tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000
        safe_max = tl.where(is_fin, local_max, 0.0)
        tl.atomic_max(amax_i32_ptr, tl.cast(safe_max, tl.int32, bitcast=True))

    @triton.jit(do_not_specialize=("sr_seed", "scale_mult"))
    def _nvfp4_single_load_128x128_kernel(
        x_ptr,                  # [R, C] bf16/fp32 contiguous
        da_ptr,                 # [R, C] bf16/fp32 contiguous (only used when FUSE_MODE == 2)
        q64_ptr,                # [64, 64] bf16 block_diag(Q16, Q16, Q16, Q16) (unused if not USE_RHT)
        amax_i32_ptr,           # [1] int32 bitcast of positive fp32 amax
        next_amax_i32_ptr,      # [1] int32 accumulator for next step's post-RHT amax (unused if not TRACK_NEXT_AMAX)
        s_global_ptr,           # [1] fp32 output global decoding scale
        q_row_u16_ptr,          # [R_pad, C // 4] uint16 (unused if not NEED_ROW)
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_atoms*4] uint8 (unused if not NEED_ROW)
        q_col_u16_ptr,          # [C, R_pad // 4] uint16 (unused if not NEED_COL)
        s_col_u32_ptr,          # flat uint32 view of [num_c_tiles*128, num_r_atoms*4] uint8 (unused if not NEED_COL)
        sr_seed_ptr,            # [1] int32 GPU SR seed buffer (read when USE_GPU_SEED=True)
        R, R_pad, C,
        nc_atoms,               # ceil(C / 64)
        nr_atoms,               # R_pad // 64 (when NEED_COL)
        sr_seed,
        scale_mult,             # float: (2.5/2688 or 1/2688) for pre-RHT exact, (headroom/2688) for post-RHT delayed
        FUSE_MODE: tl.constexpr,        # 0=plain, 1=relu2_fwd, 2=relu2_bwd
        USE_RHT: tl.constexpr,
        USE_SR: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        TRACK_NEXT_AMAX: tl.constexpr,
        IS_DELAYED: tl.constexpr = False,
        SR_COL: tl.constexpr = False,   # CroissAttn Gap #1: SR on col (backward-consumed) operand even when row is RTN
        IS_WEIGHT: tl.constexpr = False,
        USE_GPU_SEED: tl.constexpr = False,
    ):
        """Single-load `128x128` Dual-Axis NVFP4 quantizer (`sm_103` `tcgen05` Q64 RHT + `uint32` scale stores).

        Reads `[128, 128]` from HBM **EXACTLY ONCE**, computes `ReLU^2` / `d(ReLU^2)` **ONCE**,
        quantizes both Row-axis (`[128, 64]` x2) and Col-axis (`[128, 64]` x2 via in-register transpose),
        writes `SWIZZLE_32_4_4` scales via 1-instruction `uint32` coalesced stores, and optionally updates
        `next_amax_i32_ptr` via 1 final block reduction + zero-contention predicated check-before-atomic!
        """
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nc64 = tl.full((), nc_atoms, tl.int64)
        nr64 = tl.full((), nr_atoms, tl.int64)
        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        if IS_DELAYED:
            # Cold-recovery guard: if a delayed ring slot is 0 (e.g. Step-0 was all-zero or
            # reset_nvfp4_amax_rings() ran before CUDAGraph replay), use s_glob = 1/6 (inv_6_sglob = 1.0)
            # so E4M3 block scales span [~2e-3, 448.0] cleanly while slot 5 captures the true post-RHT amax!
            s_glob = tl.where(amax_raw > 0.0, tl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        else:
            s_glob = tl.maximum(amax_raw * scale_mult, 1e-12)
        if tile_r == 0 and tile_c == 0:
            tl.store(s_global_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        idx64 = tl.arange(0, 64)
        if USE_RHT:
            idx16 = tl.arange(0, 16)
            Q16 = tl.load(q64_ptr + idx16[:, None] * 64 + idx16[None, :]).to(tl.bfloat16)

        outer128_i32 = tl.arange(0, 128)
        swiz_u32 = (outer128_i32 % 32) * 4 + (outer128_i32 // 32)

        r128 = tile_r * 128 + outer128_i32.to(tl.int64)
        r_mask = r128 < R64

        ca0 = tile_c * 2
        ca1 = tile_c * 2 + 1
        c64_0 = ca0 * 64 + idx64
        c64_1 = ca1 * 64 + idx64
        m0 = r_mask[:, None] & (c64_0[None, :] < C64)
        m1 = r_mask[:, None] & (c64_1[None, :] < C64)
        off0 = r128[:, None] * C64 + c64_0[None, :]
        off1 = r128[:, None] * C64 + c64_1[None, :]

        # --- SINGLE HBM LOAD of [128, 128] (`2x 128x64` coalesced slabs) ---
        val0 = tl.load(x_ptr + off0, mask=m0, other=0.0)
        val1 = tl.load(x_ptr + off1, mask=m1, other=0.0)
        if FUSE_MODE == 1:
            r0 = tl.maximum(val0.to(tl.float32), 0.0)
            r1 = tl.maximum(val1.to(tl.float32), 0.0)
            v0_f = r0 * r0
            v1_f = r1 * r1
            v0_src = v0_f.to(tl.bfloat16) if USE_RHT else v0_f
            v1_src = v1_f.to(tl.bfloat16) if USE_RHT else v1_f
        elif FUSE_MODE == 2:
            f0 = val0.to(tl.float32)
            f1 = val1.to(tl.float32)
            d0 = tl.load(da_ptr + off0, mask=m0, other=0.0).to(tl.float32)
            d1 = tl.load(da_ptr + off1, mask=m1, other=0.0).to(tl.float32)
            v0_f = tl.where(f0 > 0.0, d0 * (2.0 * f0), 0.0)
            v1_f = tl.where(f1 > 0.0, d1 * (2.0 * f1), 0.0)
            v0_src = v0_f.to(tl.bfloat16) if USE_RHT else v0_f
            v1_src = v1_f.to(tl.bfloat16) if USE_RHT else v1_f
        else:
            # [A01 / GB-P2-1] Round FP32 weights (ZeRO-1 owner master weights) to BF16 in-register even when
            # USE_RHT=False so owner & 7 peers (BF16 all-gather) produce bit-identical scales/codes/amax, while
            # keeping FP32 activations and grads unrounded when IS_WEIGHT=False!
            v0_src = val0.to(tl.bfloat16) if (USE_RHT or (IS_WEIGHT and val0.dtype == tl.float32)) else val0
            v1_src = val1.to(tl.bfloat16) if (USE_RHT or (IS_WEIGHT and val1.dtype == tl.float32)) else val1

        bm_acc = tl.zeros((128, 4), dtype=tl.float32)

        # --- Row-axis 1x16 NVFP4 (two 128x64 atoms) ---
        if NEED_ROW:
            c_u16_stride = C64 // 4
            r_out_mask = r128 < R_pad64
            sr_u32 = tl.full((), sr_seed, tl.uint32)
            if USE_GPU_SEED and USE_SR:
                sr_u32 = sr_u32 ^ tl.load(sr_seed_ptr).to(tl.uint32)
            vr0 = tl.reshape(tl.dot(tl.reshape(v0_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v0_src.to(tl.float32)
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(_finite_abs(v3d0), axis=2)
            if TRACK_NEXT_AMAX:
                bm_acc = tl.maximum(bm_acc, bm0)
            sb0 = _e4m3_ceil(tl.clamp(bm0 * inv_6_sglob, 0.0, 448.0))
            se0 = sb0.to(tl.float32) * s_glob
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            c16_0 = ca0 * 16 + tl.arange(0, 16)
            offs_r0 = r128.to(tl.uint32)[:, None] * c_u16_stride.to(tl.uint32) + c16_0.to(tl.uint32)[None, :]
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(
                    tl.reshape(v3d0 * ie0[:, :, None], (128, 64)),
                    sr_u32, offs_r0, USE_SR=USE_SR, USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.reshape(tl.dot(tl.reshape(v1_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v1_src.to(tl.float32)
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(_finite_abs(v3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bm1)
                sb1 = _e4m3_ceil(tl.clamp(bm1 * inv_6_sglob, 0.0, 448.0))
                se1 = sb1.to(tl.float32) * s_glob
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                c16_1 = ca1 * 16 + tl.arange(0, 16)
                offs_r1 = r128.to(tl.uint32)[:, None] * c_u16_stride.to(tl.uint32) + c16_1.to(tl.uint32)[None, :]
                tl.store(
                    q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(v3d1 * ie1[:, :, None], (128, 64)),
                        sr_u32, offs_r1, USE_SR=USE_SR, USE_PTX=USE_PTX,
                    ),
                    mask=r_out_mask[:, None] & (c16_1[None, :] < c_u16_stride),
                )
                tl.store(s_row_u32_ptr + (tile_r * nc64 + ca1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb1))

        # --- Col-axis 16x1 NVFP4 via in-register transpose (ZERO second HBM read!) ---
        if NEED_COL:
            r_u16_stride = R_pad64 // 4
            c128 = tile_c * 128 + outer128_i32.to(tl.int64)
            c_mask = c128 < C64
            sr_col_base = tl.full((), sr_seed, tl.uint32)
            if USE_GPU_SEED and (USE_SR or SR_COL):
                sr_col_base = sr_col_base ^ tl.load(sr_seed_ptr).to(tl.uint32)
            sr_col_u32 = sr_col_base ^ tl.full((), 0x5A5A5A5A, tl.uint32)
            v0_top, v0_bot = tl.split(tl.permute(tl.reshape(v0_src, (2, 64, 64)), (1, 2, 0)))
            v1_top, v1_bot = tl.split(tl.permute(tl.reshape(v1_src, (2, 64, 64)), (1, 2, 0)))

            ra0 = tile_r * 2
            if ra0 < nr64:
                vt_top = tl.reshape(tl.permute(tl.join(tl.trans(v0_top), tl.trans(v1_top)), (2, 0, 1)), (128, 64))
                vt_top_f = vt_top.to(tl.float32)
                vt_top_clean = tl.where(tl.abs(vt_top_f) <= 3.4028234663852886e38, vt_top_f, 0.0)
                vc0 = (
                    tl.reshape(tl.dot(tl.reshape(vt_top_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_top_clean
                )
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(_finite_abs(c3d0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bmc0)
                sbc0 = _e4m3_ceil(tl.clamp(bmc0 * inv_6_sglob, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * s_glob
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16)
                offs_c0 = c128.to(tl.uint32)[:, None] * r_u16_stride.to(tl.uint32) + r16_0.to(tl.uint32)[None, :]
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32, offs_c0, USE_SR=(USE_SR or SR_COL), USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vt_bot = tl.reshape(tl.permute(tl.join(tl.trans(v0_bot), tl.trans(v1_bot)), (2, 0, 1)), (128, 64))
                vt_bot_f = vt_bot.to(tl.float32)
                vt_bot_clean = tl.where(tl.abs(vt_bot_f) <= 3.4028234663852886e38, vt_bot_f, 0.0)
                vc1 = (
                    tl.reshape(tl.dot(tl.reshape(vt_bot_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_bot_clean
                )
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(_finite_abs(c3d1), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bmc1)
                sbc1 = _e4m3_ceil(tl.clamp(bmc1 * inv_6_sglob, 0.0, 448.0))
                sec1 = sbc1.to(tl.float32) * s_glob
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16)
                offs_c1 = c128.to(tl.uint32)[:, None] * r_u16_stride.to(tl.uint32) + r16_1.to(tl.uint32)[None, :]
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32, offs_c1, USE_SR=(USE_SR or SR_COL), USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

        # --- Single final post-RHT amax reduction + zero-contention predicated atomic_max ---
        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where(tmax <= 3.4028234663852886e38, tmax, 0.0)
            max_i32 = tl.cast(safe_max, tl.int32, bitcast=True)
            cur_i32 = tl.load(next_amax_i32_ptr)
            tl.atomic_max(next_amax_i32_ptr, max_i32, mask=max_i32 > cur_i32)

    @triton.jit
    def _advance_gpu_sr_seed_kernel(sr_seed_ptr):
        """1-CTA CUDA-Graph-safe LCG advance of per-device GPU SR seed (`~1 us`)."""
        s_u32 = tl.load(sr_seed_ptr).to(tl.uint32)
        s_nxt = ((s_u32 * tl.full((), 1664525, tl.uint32)) + tl.full((), 1013904223, tl.uint32)) & tl.full(
            (), 0x7FFFFFFF, tl.uint32
        )
        tl.store(sr_seed_ptr, s_nxt.to(tl.int32))

    @triton.jit
    def _rotate_amax_ring_kernel(
        ring_ptr,
        sr_seed_ptr,
        N_SITES: tl.constexpr,
        ADVANCE_SR_SEED: tl.constexpr = False,
    ):
        """1-CTA CUDAGraph-safe 4-step sliding-window GPU `amax_ring` rotator (`~2 us`).

        Layout of `ring_ptr` `[N_SITES, 6]` `int32`:
          - `slots 0..3`: 4-step history of positive FP32 post-RHT amaxes (IEEE-754 order-preserving `int32`)
          - `slot 4`: active sliding max `max(h0, h1, h2, h3)`
          - `slot 5`: next-step accumulator (reset to `0` after rotation)
        Sites with `nxt == 0` cleanly retain their previous valid `h0..h3` history!
        Also advances `sr_seed_ptr` in-kernel when `ADVANCE_SR_SEED=True` (0 extra launches, CUDA-Graph safe).
        """
        s = tl.arange(0, N_SITES)
        base = s * 6
        h0 = tl.load(ring_ptr + base + 0)
        h1 = tl.load(ring_ptr + base + 1)
        h2 = tl.load(ring_ptr + base + 2)
        h3 = tl.load(ring_ptr + base + 3)
        nxt = tl.load(ring_ptr + base + 5)

        has_nxt = nxt > 0
        is_init = h0 == 0
        nh0 = tl.where(has_nxt, nxt, h0)
        nh1 = tl.where(has_nxt, tl.where(is_init, nxt, h0), h1)
        nh2 = tl.where(has_nxt, tl.where(is_init, nxt, h1), h2)
        nh3 = tl.where(has_nxt, tl.where(is_init, nxt, h2), h3)
        cur = tl.maximum(tl.maximum(nh0, nh1), tl.maximum(nh2, nh3))

        tl.store(ring_ptr + base + 0, nh0)
        tl.store(ring_ptr + base + 1, nh1)
        tl.store(ring_ptr + base + 2, nh2)
        tl.store(ring_ptr + base + 3, nh3)
        tl.store(ring_ptr + base + 4, cur)
        tl.store(ring_ptr + base + 5, tl.zeros([N_SITES], dtype=tl.int32))
        if ADVANCE_SR_SEED:
            sr_u32 = tl.load(sr_seed_ptr).to(tl.uint32)
            sr_nxt = ((sr_u32 * tl.full((), 1664525, tl.uint32)) + tl.full((), 1013904223, tl.uint32)) & tl.full(
                (), 0x7FFFFFFF, tl.uint32
            )
            tl.store(sr_seed_ptr, sr_nxt.to(tl.int32))

    @triton.jit
    def _add_rmsnorm_stats_kernel(
        x_ptr,                  # [R, D] bf16/fp32 contiguous
        res_ptr,                # [R, D] (unused if not HAS_RESIDUAL)
        w_ptr,                  # [D] fp32/bf16 RMSNorm weight
        x_sum_out_ptr,          # [R, D] bf16/fp32
        rstd_out_ptr,           # [R] fp32
        s_global_row_ptr,       # [1] fp32
        s_global_col_ptr,       # [1] fp32
        R,
        eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        USE_RHT: tl.constexpr,
    ):
        """Stage 1 of Wave 6A Fused `(Add+)RMSNorm + NVFP4`: 100%-coalesced `x_sum` + `rstd` + zero-pass `s_global`."""
        pid = tl.program_id(0).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        D64 = tl.full((), D, tl.int64)
        r_offs = pid * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        r_mask = r_offs < R64
        d_mask = d_offs < D64
        m = r_mask[:, None] & d_mask[None, :]
        offs = r_offs[:, None] * D64 + d_offs[None, :]

        xv = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            xv = xv + tl.load(res_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(x_sum_out_ptr + offs, xv, mask=m)
        sum_sq = tl.sum(xv * xv, axis=1)
        rstd = tl.where(r_mask, tl.math.rsqrt(sum_sq * (1.0 / D) + eps), 0.0)
        tl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)

        if pid == 0:
            wv = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w_amax = tl.max(_finite_abs(wv), axis=0)
            s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
            s_glob_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)

    @triton.jit(do_not_specialize=("sr_seed",))
    def _rmsnorm_nvfp4_single_load_128x128_kernel(
        x_sum_ptr,              # [R, D] bf16/fp32 contiguous (L2-hot from Stage 1!)
        rstd_ptr,               # [R] fp32
        w_ptr,                  # [D] fp32/bf16
        q64_ptr,                # [64, 64] bf16 block_diag(Q16 x4)
        s_global_row_ptr,       # [1] fp32
        s_global_col_ptr,       # [1] fp32
        q_row_u16_ptr,          # [R_pad, D // 4] uint16
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_atoms*4] uint8
        q_col_u16_ptr,          # [D, R_pad // 4] uint16
        s_col_u32_ptr,          # flat uint32 view of [num_c_tiles*128, num_r_atoms*4] uint8
        sr_seed_ptr,            # [1] int32 GPU SR seed buffer (read when USE_GPU_SEED=True)
        R, R_pad, D,
        nc_atoms,               # D // 64
        nr_atoms,               # R_pad // 64
        sr_seed,                # int32 SR seed for the col (backward-consumed) operand (CroissAttn Gap #1)
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        SR_COL: tl.constexpr = False,
        USE_GPU_SEED: tl.constexpr = False,
    ):
        """Stage 2 of Wave 6A Fused `(Add+)RMSNorm + NVFP4`: `128x128` single-load `tcgen05` `Q64` + `uint32` scale stores!"""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        D64 = tl.full((), D, tl.int64)
        nc64 = tl.full((), nc_atoms, tl.int64)
        nr64 = tl.full((), nr_atoms, tl.int64)

        idx64 = tl.arange(0, 64).to(tl.int64)
        if USE_RHT:
            idx16 = tl.arange(0, 16).to(tl.int64)
            Q16 = tl.load(q64_ptr + idx16[:, None] * 64 + idx16[None, :]).to(tl.bfloat16)

        outer128 = tl.arange(0, 128).to(tl.int64)
        swiz_u32 = (outer128 % 32) * 4 + (outer128 // 32)

        r128 = tile_r * 128 + outer128
        r_mask = r128 < R64

        ca0 = tile_c * 2
        ca1 = tile_c * 2 + 1
        c64_0 = ca0 * 64 + idx64
        c64_1 = ca1 * 64 + idx64
        m0 = r_mask[:, None] & (c64_0[None, :] < D64)
        m1 = r_mask[:, None] & (c64_1[None, :] < D64)

        rstd128 = tl.load(rstd_ptr + r128, mask=r_mask, other=0.0)
        w0 = tl.load(w_ptr + c64_0, mask=c64_0 < D64, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + c64_1, mask=c64_1 < D64, other=0.0).to(tl.float32)

        val0 = tl.load(x_sum_ptr + r128[:, None] * D64 + c64_0[None, :], mask=m0, other=0.0).to(tl.float32)
        val1 = tl.load(x_sum_ptr + r128[:, None] * D64 + c64_1[None, :], mask=m1, other=0.0).to(tl.float32)
        y0_f = (val0 * rstd128[:, None]) * w0[None, :]
        y1_f = (val1 * rstd128[:, None]) * w1[None, :]
        v0_src = y0_f.to(tl.bfloat16) if USE_RHT else y0_f
        v1_src = y1_f.to(tl.bfloat16) if USE_RHT else y1_f
        z_u32 = tl.full((), 0, tl.uint32)

        if NEED_ROW:
            s_glob_row = tl.load(s_global_row_ptr)
            inv_6s_row = 1.0 / (6.0 * s_glob_row)
            c_u16_stride = D64 // 4
            r_out_mask = r128 < R_pad64
            vr0 = tl.reshape(tl.dot(tl.reshape(v0_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v0_src
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            bm0 = tl.max(_finite_abs(v3d0), axis=2)
            sb0 = _e4m3_ceil(tl.clamp(bm0 * inv_6s_row, 0.0, 448.0))
            se0 = sb0.to(tl.float32) * s_glob_row
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            c16_0 = ca0 * 16 + tl.arange(0, 16).to(tl.int64)
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(
                    tl.reshape(v3d0 * ie0[:, :, None], (128, 64)),
                    z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.reshape(tl.dot(tl.reshape(v1_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v1_src
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                bm1 = tl.max(_finite_abs(v3d1), axis=2)
                sb1 = _e4m3_ceil(tl.clamp(bm1 * inv_6s_row, 0.0, 448.0))
                se1 = sb1.to(tl.float32) * s_glob_row
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                c16_1 = ca1 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(v3d1 * ie1[:, :, None], (128, 64)),
                        z_u32, z_u32, USE_SR=False, USE_PTX=USE_PTX,
                    ),
                    mask=r_out_mask[:, None] & (c16_1[None, :] < c_u16_stride),
                )
                tl.store(s_row_u32_ptr + (tile_r * nc64 + ca1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb1))

        if NEED_COL:
            s_glob_col = tl.load(s_global_col_ptr)
            inv_6s_col = 1.0 / (6.0 * s_glob_col)
            r_u16_stride = R_pad64 // 4
            c128 = tile_c * 128 + outer128
            c_mask = c128 < D64
            if SR_COL:
                eff_sr_u32 = tl.full((), sr_seed, tl.uint32)
                if USE_GPU_SEED:
                    eff_sr_u32 = eff_sr_u32 ^ tl.load(sr_seed_ptr).to(tl.uint32)
                sr_col_u32 = eff_sr_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)
            else:
                sr_col_u32 = z_u32
            v0_top, v0_bot = tl.split(tl.permute(tl.reshape(v0_src, (2, 64, 64)), (1, 2, 0)))
            v1_top, v1_bot = tl.split(tl.permute(tl.reshape(v1_src, (2, 64, 64)), (1, 2, 0)))
            vt_top = tl.reshape(tl.permute(tl.join(tl.trans(v0_top), tl.trans(v1_top)), (2, 0, 1)), (128, 64))
            vt_bot = tl.reshape(tl.permute(tl.join(tl.trans(v0_bot), tl.trans(v1_bot)), (2, 0, 1)), (128, 64))

            ra0 = tile_r * 2
            if ra0 < nr64:
                vt_top_f = vt_top.to(tl.float32)
                vt_top_clean = tl.where(tl.abs(vt_top_f) <= 3.4028234663852886e38, vt_top_f, 0.0)
                vc0 = (
                    tl.reshape(tl.dot(tl.reshape(vt_top_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_top_clean
                )
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                bmc0 = tl.max(_finite_abs(c3d0), axis=2)
                sbc0 = _e4m3_ceil(tl.clamp(bmc0 * inv_6s_col, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * s_glob_col
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c0 = (c128[:, None] * r_u16_stride + r16_0[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32, offs_c0, USE_SR=SR_COL, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vt_bot_f = vt_bot.to(tl.float32)
                vt_bot_clean = tl.where(tl.abs(vt_bot_f) <= 3.4028234663852886e38, vt_bot_f, 0.0)
                vc1 = (
                    tl.reshape(tl.dot(tl.reshape(vt_bot_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_bot_clean
                )
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                bmc1 = tl.max(_finite_abs(c3d1), axis=2)
                sbc1 = _e4m3_ceil(tl.clamp(bmc1 * inv_6s_col, 0.0, 448.0))
                sec1 = sbc1.to(tl.float32) * s_glob_col
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c1 = (c128[:, None] * r_u16_stride + r16_1[None, :]).to(tl.uint32)
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32, offs_c1, USE_SR=SR_COL, USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

    # Legacy D>4096 fallback (unused at D=2048): ceil E4M3 scales (Gap #2) but col stays RTN (no Gap #1 col-SR).
    @triton.jit
    def _fused_rmsnorm_nvfp4_dual_kernel(
        x_ptr,                  # [R, D] bf16/fp32 contiguous
        res_ptr,                # [R, D]
        w_ptr,                  # [D] fp32/bf16 RMSNorm weight
        q64_ptr,                # [64, 64] bf16 block_diag(Q16 x 4)
        x_sum_out_ptr,          # [R, D]
        rstd_out_ptr,           # [R] fp32
        s_global_row_ptr,       # [1] fp32 row-axis global scale (1x sqrt(D)*max|w|/2688)
        s_global_col_ptr,       # [1] fp32 col-axis global scale (4x sqrt(D)*max|w|/2688 if RHT else 1x)
        q_row_ptr,              # [R_pad, D // 2] uint8
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_atoms*4]
        q_col_t_ptr,            # [D, R_pad // 2] uint8
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_atoms*4]
        R, R_pad,
        num_c_atoms,
        num_r_atoms,
        eps: tl.constexpr,
        D: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        STORE_X_SUM: tl.constexpr,
        STORE_RSTD: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
    ):
        """Legacy 64-row streaming CTA `(Add+)RMSNorm + NVFP4` (retained for `fused_rmsnorm_nvfp4_quant_v1`)."""
        pid_r64 = tl.program_id(0).to(tl.int64)
        tile_r = pid_r64 // 2
        half_r = pid_r64 % 2

        R64 = tl.full((), R, tl.int64)
        Rp64 = tl.full((), R_pad, tl.int64)
        Rh64 = Rp64 // 2
        D64 = tl.full((), D, tl.int64)
        Dh64 = D64 // 2
        nc_atoms64 = tl.full((), num_c_atoms, tl.int64)
        nr_atoms64 = tl.full((), num_r_atoms, tl.int64)

        r_loc = tl.arange(0, 64).to(tl.int64)
        outer_r = half_r * 64 + r_loc
        swiz_r64 = ((outer_r % 32) * 16 + (outer_r // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]

        r_start = pid_r64 * 64
        if r_start >= Rp64:
            if NEED_ROW:
                z64x4 = tl.zeros((64, 4), dtype=tl.uint8)
                for c_atom in range(0, D // 64):
                    c_a64 = tl.full((), 1, tl.int64) * c_atom
                    tl.store(s_row_u8_ptr + (tile_r * nc_atoms64 + c_a64) * 512 + swiz_r64, z64x4)
            return

        r_offs = r_start + r_loc
        r_mask = r_offs < R64
        r_out_mask = r_offs < Rp64

        sum_sq = tl.zeros((64,), dtype=tl.float32)
        w_amax = tl.full((), 0.0, dtype=tl.float32)

        for c_atom in range(0, D // 64):
            c_a64 = tl.full((), 1, tl.int64) * c_atom
            c64 = c_a64 * 64 + tl.arange(0, 64).to(tl.int64)
            off = r_offs[:, None] * D64 + c64[None, :]
            xv = tl.load(x_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                rv = tl.load(res_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
                xv = xv + rv
            if STORE_X_SUM:
                tl.store(x_sum_out_ptr + off, xv, mask=r_mask[:, None])
            sum_sq += tl.sum(xv * xv, axis=1)
            wv = tl.load(w_ptr + c64).to(tl.float32)
            w_amax = tl.maximum(w_amax, tl.max(_finite_abs(wv), axis=0))

        rstd = tl.where(r_mask, tl.math.rsqrt(sum_sq * (1.0 / D) + eps), 0.0)
        if STORE_RSTD:
            tl.store(rstd_out_ptr + r_offs, rstd, mask=r_mask)

        s_glob_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
        s_glob_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
        if pid_r64 == 0:
            tl.store(s_global_row_ptr, s_glob_row)
            tl.store(s_global_col_ptr, s_glob_col)
        inv_6s_row = 1.0 / (6.0 * s_glob_row)
        inv_6s_col = 1.0 / (6.0 * s_glob_col)

        if USE_RHT:
            idx16 = tl.arange(0, 16).to(tl.int64)
            Q16 = tl.load(q64_ptr + idx16[:, None] * 64 + idx16[None, :]).to(tl.bfloat16)

        q_row_u16 = q_row_ptr.to(tl.pointer_type(tl.uint16))
        q_col_u16 = q_col_t_ptr.to(tl.pointer_type(tl.uint16))
        d_u16_stride = Dh64 // 2
        r_u16_stride = Rh64 // 2
        r16_col = pid_r64 * 16 + tl.arange(0, 16).to(tl.int64)
        c_loc = tl.arange(0, 64).to(tl.int64)

        for c_atom in range(0, D // 64):
            c_a64 = tl.full((), 1, tl.int64) * c_atom
            c64 = c_a64 * 64 + c_loc
            off = r_offs[:, None] * D64 + c64[None, :]
            if STORE_X_SUM:
                xv = tl.load(x_sum_out_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
            else:
                xv = tl.load(x_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    xv = xv + tl.load(res_ptr + off, mask=r_mask[:, None], other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + c64).to(tl.float32)
            y_f32 = (xv * rstd[:, None]) * wv[None, :]

            if NEED_ROW:
                v_rot = tl.reshape(tl.dot(tl.reshape(y_f32.to(tl.bfloat16), (256, 16)), Q16, out_dtype=tl.float32), (64, 64)) if USE_RHT else y_f32
                v_3d = tl.reshape(v_rot, (64, 4, 16))
                blk_amax = tl.max(_finite_abs(v_3d), axis=2)
                s_blk_fp8 = _e4m3_ceil(tl.clamp(blk_amax * inv_6s_row, 0.0, 448.0))
                s_eff = s_blk_fp8.to(tl.float32) * s_glob_row
                inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                u = tl.reshape(v_3d * inv_eff[:, :, None], (64, 64))
                packed16 = _pack_e2m1_rtn_u16_64(u, USE_PTX=USE_PTX)
                c16 = c_a64 * 16 + tl.arange(0, 16).to(tl.int64)
                tl.store(
                    q_row_u16 + r_offs[:, None] * d_u16_stride + c16[None, :],
                    packed16,
                    mask=r_out_mask[:, None],
                )
                tl.store(
                    s_row_u8_ptr + (tile_r * nc_atoms64 + c_a64) * 512 + swiz_r64,
                    tl.cast(s_blk_fp8, tl.uint8, bitcast=True),
                )

            if NEED_COL:
                yt_f32 = tl.trans(y_f32)
                yt_clean = tl.where(tl.abs(yt_f32) <= 3.4028234663852886e38, yt_f32, 0.0)
                vt_rot = (
                    tl.reshape(tl.dot(tl.reshape(yt_clean.to(tl.bfloat16), (256, 16)), Q16, out_dtype=tl.float32), (64, 64))
                    if USE_RHT
                    else yt_clean
                )
                v_3d = tl.reshape(vt_rot, (64, 4, 16))
                blk_amax = tl.max(_finite_abs(v_3d), axis=2)
                s_blk_fp8 = _e4m3_ceil(tl.clamp(blk_amax * inv_6s_col, 0.0, 448.0))
                s_eff = s_blk_fp8.to(tl.float32) * s_glob_col
                inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                u = tl.reshape(v_3d * inv_eff[:, :, None], (64, 64))
                packed16 = _pack_e2m1_rtn_u16_64(u, USE_PTX=USE_PTX)
                tl.store(
                    q_col_u16 + c64[:, None] * r_u16_stride + r16_col[None, :],
                    packed16,
                )
                tile_c = c_a64 // 2
                half_c = c_a64 % 2
                outer_c = half_c * 64 + c_loc
                swiz_c64 = ((outer_c % 32) * 16 + (outer_c // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]
                tl.store(
                    s_col_u8_ptr + (tile_c * nr_atoms64 + pid_r64) * 512 + swiz_c64,
                    tl.cast(s_blk_fp8, tl.uint8, bitcast=True),
                )

        if NEED_COL and ((D // 64) % 2 == 1):
            last_tile_c = tl.full((), (D // 64) // 2, tl.int64)
            outer_pad = 64 + c_loc
            swiz_pad = ((outer_pad % 32) * 16 + (outer_pad // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]
            tl.store(
                s_col_u8_ptr + (last_tile_c * nr_atoms64 + pid_r64) * 512 + swiz_pad,
                tl.zeros((64, 4), dtype=tl.uint8),
            )
else:  # pragma: no cover
    _e4m3_ceil = None  # type: ignore[assignment]
    _quant_e2m1_pack64_u16 = None  # type: ignore[assignment]
    _pack_e2m1_rtn_u16_64 = None  # type: ignore[assignment]
    _pack128x4_fp8_to_u32 = None  # type: ignore[assignment]
    _nvfp4_fused_amax_kernel = None  # type: ignore[assignment]
    _nvfp4_single_load_128x128_kernel = None  # type: ignore[assignment]
    _advance_gpu_sr_seed_kernel = None  # type: ignore[assignment]
    _rotate_amax_ring_kernel = None  # type: ignore[assignment]
    _add_rmsnorm_stats_kernel = None  # type: ignore[assignment]
    _rmsnorm_nvfp4_single_load_128x128_kernel = None  # type: ignore[assignment]
    _fused_rmsnorm_nvfp4_dual_kernel = None  # type: ignore[assignment]


def _rtn_occupancy_kw(num_warps: int, any_sr: bool) -> dict[str, Any]:
    """Return optional register-cap kwargs for 4-warp RTN 128x128 NVFP4 quant kernels.

    With 16-channel block-isolated RHT (`[512, 16] @ Q16`), forcing `maxnreg=168` causes
    `sm_103a` register spills on RTN `single_load`, `rmsnorm`, and `batched3` specializations;
    leaving register allocation uncapped achieves `0/0/0 B` spills across every specialization
    while keeping `bhld` naturally within `<=168` registers.
    """
    del num_warps, any_sr
    return {}


def _launch_single_load_cuda(
    xc: torch.Tensor,
    dac: torch.Tensor,
    amax_i32_ptr: torch.Tensor,
    next_amax_i32_ptr: torch.Tensor,
    scale_mult: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    track_next_amax: bool,
    is_delayed: bool = False,
    use_sr_col: bool = False,
    is_weight: bool = False,
    use_gpu_seed: bool = False,
    sr_seed_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    R, C = xc.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1

    s_global = torch.empty((1,), device=xc.device, dtype=torch.float32)
    if need_row:
        q_row_u8 = torch.empty((R_pad, C // 2), device=xc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=xc.device, dtype=torch.uint8)
    else:
        q_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

    if need_col:
        q_col_u8 = torch.empty((C, R_pad // 2), device=xc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=xc.device, dtype=torch.uint8)
    else:
        q_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

    q64_mat = get_rht64_block_diag_bf16(xc.device) if use_rht else xc
    use_ptx = _is_blackwell_cuda(xc.device)
    # Asymmetric warp count on sm_103: nw=4 for plain/relu2_fwd (0 spills), nw=8 for relu2_bwd (0 spills).
    # Non-RHT keeps the whole [128,128] tile live without the Q64 dot (255 regs at nw=4) -> nw=8 for 0 spills.
    nw = 8 if (int(fuse_mode) == 2 or not use_rht) else 4

    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u8.view(torch.uint16)
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u8.view(-1).view(torch.uint32)
    gpu_sr_on = bool(use_gpu_seed and (use_sr or use_sr_col))
    if gpu_sr_on:
        sr_seed_buf = sr_seed_override if sr_seed_override is not None else _get_gpu_sr_seed_buf(xc.device)
    else:
        sr_seed_buf = amax_i32_ptr

    sl_args = (
        xc,
        dac,
        q64_mat,
        amax_i32_ptr,
        next_amax_i32_ptr,
        s_global,
        q_row_u16,
        s_row_u32,
        q_col_u16,
        s_col_u32,
        sr_seed_buf,
        R,
        R_pad,
        C,
        num_c_atoms,
        num_r_atoms,
        int(sr_seed) & 0x7FFFFFFF,
        float(scale_mult),
    )
    sl_kw = {
        "FUSE_MODE": int(fuse_mode),
        "USE_RHT": bool(use_rht),
        "USE_SR": bool(use_sr),
        "USE_PTX": use_ptx,
        "NEED_ROW": bool(need_row),
        "NEED_COL": bool(need_col),
        "TRACK_NEXT_AMAX": bool(track_next_amax),
        "IS_DELAYED": bool(is_delayed),
        "SR_COL": bool(use_sr_col),
        "IS_WEIGHT": bool(is_weight),
        "USE_GPU_SEED": gpu_sr_on,
        "num_warps": nw,
        **_rtn_occupancy_kw(nw, bool(use_sr) or bool(use_sr_col)),
    }
    sl_key = (
        "mlp_sl",
        xc.device.index,
        xc.dtype,
        dac.dtype,
        q64_mat.dtype,
        _ptr_align_mask(
            xc, dac, q64_mat, amax_i32_ptr, next_amax_i32_ptr, s_global, q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf
        ),
        _int_spec_tag(R),
        _int_spec_tag(R_pad),
        _int_spec_tag(C),
        _int_spec_tag(num_c_atoms),
        _int_spec_tag(num_r_atoms),
        int(fuse_mode),
        bool(use_rht),
        bool(use_sr),
        use_ptx,
        bool(need_row),
        bool(need_col),
        bool(track_next_amax),
        bool(is_delayed),
        bool(use_sr_col),
        bool(is_weight),
        gpu_sr_on,
        nw,
    )
    _fast_triton_launch(
        _nvfp4_single_load_128x128_kernel,
        sl_key,
        (num_r_tiles, num_c_tiles),
        sl_args,
        sl_kw,
        xc.device,
    )
    return (
        q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
        s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
        q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
        s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
        s_global,
    )


# =============================================================================
# 3. torch.library.custom_op Registrations (second_opt:: + AutocastCUDA + FakeTensor)
# =============================================================================


def _nvfp4_quant_dual_impl(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    *,
    use_gpu_seed: bool = False,
    sr_seed_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact-amax single-load `128x128` Dual-Axis NVFP4 quantizer returning `(q_row, s_row, q_col_t, s_col, s_global)`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    dac = (
        (da.to(dtype=target_dtype) if (int(fuse_mode) == 2 and da.dtype != target_dtype) else da).contiguous()
        if int(fuse_mode) == 2
        else xc
    )
    R, C = xc.shape
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.full((1,), 1e-12, device=xc.device, dtype=torch.float32),
        )

    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0:
        N = R * C
        amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
        n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
        _fast_triton_launch(
            _nvfp4_fused_amax_kernel,
            ("mlp_amax", xc.device.index, xc.dtype, dac.dtype, _ptr_align_mask(xc, dac, amax_i32), _int_spec_tag(N), int(fuse_mode), bool(is_weight)),
            (n_amax_progs,),
            (xc, dac, amax_i32, N),
            {"FUSE_MODE": int(fuse_mode), "BLOCK": 8192, "IS_WEIGHT": bool(is_weight), "num_warps": 8},
            xc.device,
        )
        scale_mult = (4.0 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
        return _launch_single_load_cuda(
            xc, dac, amax_i32, amax_i32, scale_mult,
            int(fuse_mode), bool(use_rht), bool(use_sr), int(sr_seed),
            bool(need_row), bool(need_col), False, is_delayed=False, use_sr_col=bool(use_sr_col),
            is_weight=bool(is_weight), use_gpu_seed=bool(use_gpu_seed),
            sr_seed_override=sr_seed_override,
        )

    q_row, s_row, q_col, s_col, s_global, _ = _nvfp4_single_load_pytorch_impl(
        xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), int(sr_seed), bool(need_row), bool(need_col),
        use_sr_col=bool(use_sr_col), is_weight=bool(is_weight),
    )
    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op("second_opt::nvfp4_quant_dual_v1", mutates_args=())
def _nvfp4_quant_dual_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact-amax single-load `128x128` Dual-Axis NVFP4 quantizer (preserves explicit user/test `sr_seed`)."""
    return _nvfp4_quant_dual_impl(
        x, da, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col, use_sr_col, is_weight,
        use_gpu_seed=False,
    )


@_nvfp4_quant_dual_v1.register_fake
def _(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    R, C = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global = torch.empty((1,), device=x.device, dtype=torch.float32)
    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op("second_opt::nvfp4_quant_dual_auto_sr_v1", mutates_args=())
def _nvfp4_quant_dual_auto_sr_v1(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque custom_op wrapper with unconditional GPU SR seed advance + exact checkpoint recompute replay."""
    any_sr = bool(use_sr or use_sr_col)
    sr_seed_override: torch.Tensor | None = None
    if any_sr:
        replay = _ckpt_pop("exact_sr")
        if replay is not None:
            seed, sr_seed_override = replay
        else:
            seed = _next_sr_seed()
            if x.is_cuda and (not _is_checkpoint_recomputing()):
                _advance_gpu_sr_seed(x.device)
            if _is_checkpoint_first_pass():
                gpu_snap = _get_gpu_sr_seed_buf(x.device).clone() if x.is_cuda else None
                _ckpt_record("exact_sr", (seed, gpu_snap))
    else:
        seed = 0
    return _nvfp4_quant_dual_impl(
        x, aux, act_mode, use_rht, use_sr, seed, need_row, need_col, use_sr_col, is_weight,
        use_gpu_seed=any_sr, sr_seed_override=sr_seed_override,
    )


@_nvfp4_quant_dual_auto_sr_v1.register_fake
def _(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    return _nvfp4_quant_dual_v1(x, aux, act_mode, use_rht, use_sr, 0, need_row, need_col, use_sr_col, is_weight)


@torch.library.custom_op("second_opt::nvfp4_rotate_amax_ring_v1", mutates_args=("amax_ring",))
def _nvfp4_rotate_amax_ring_v1(amax_ring: torch.Tensor) -> None:
    """In-place 1-CTA rotation of `[N_SITES, 6]` `int32` 4-step sliding-window GPU `amax_ring`."""
    if amax_ring.ndim != 2 or amax_ring.shape[1] != NVFP4_RING_SLOTS or amax_ring.dtype != torch.int32:
        raise ValueError(
            f"Expected amax_ring [N_SITES, {NVFP4_RING_SLOTS}] int32, got {tuple(amax_ring.shape)} {amax_ring.dtype}"
        )
    if not amax_ring.is_contiguous():
        raise ValueError("amax_ring must be contiguous")
    n_sites = int(amax_ring.shape[0])
    if _HAS_TRITON and amax_ring.is_cuda and (n_sites & (n_sites - 1) == 0) and n_sites > 0:
        sr_buf = _get_gpu_sr_seed_buf(amax_ring.device)
        _fast_triton_launch(
            _rotate_amax_ring_kernel,
            ("mlp_rot", amax_ring.device.index, _ptr_align_mask(amax_ring, sr_buf), n_sites, True),
            (1,),
            (amax_ring, sr_buf),
            {"N_SITES": n_sites, "ADVANCE_SR_SEED": True, "num_warps": 1},
            amax_ring.device,
        )
        return

    # Pure PyTorch fallback (CPU or non-power-of-2 N_SITES)
    nxt = amax_ring[:, 5].clone()
    has_nxt = nxt > 0
    h0 = amax_ring[:, 0].clone()
    h1 = amax_ring[:, 1].clone()
    h2 = amax_ring[:, 2].clone()
    h3 = amax_ring[:, 3].clone()
    is_init = h0 == 0
    nh0 = torch.where(has_nxt, nxt, h0)
    nh1 = torch.where(has_nxt, torch.where(is_init, nxt, h0), h1)
    nh2 = torch.where(has_nxt, torch.where(is_init, nxt, h1), h2)
    nh3 = torch.where(has_nxt, torch.where(is_init, nxt, h2), h3)
    cur = torch.maximum(torch.maximum(nh0, nh1), torch.maximum(nh2, nh3))
    amax_ring[:, 0] = nh0
    amax_ring[:, 1] = nh1
    amax_ring[:, 2] = nh2
    amax_ring[:, 3] = nh3
    amax_ring[:, 4] = cur
    amax_ring[:, 5].zero_()


@_nvfp4_rotate_amax_ring_v1.register_fake
def _(amax_ring: torch.Tensor) -> None:
    return None


@torch.library.custom_op("second_opt::nvfp4_single_load_delayed_v1", mutates_args=("amax_ring",))
def _nvfp4_single_load_delayed_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    advance_sr_seed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass zero-`amax` single-load `128x128` Dual-Axis NVFP4 quantizer backed by 4-step GPU `amax_ring`.

    - First call for `(amax_ring, site_idx)` (or `force_exact_amax=True`) runs exact 2-pass seeding
      and broadcasts the exact post-RHT amax into `amax_ring[site_idx, :5]` on GPU (0 CPU-GPU syncs).
    - Subsequent calls run in 1 single HBM pass reading `amax_ring[site_idx, 4]` with `IS_DELAYED=True`
      (`1/6` cold-ring fallback) and updating `amax_ring[site_idx, 5]` via predicated check-before-atomic.
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    if amax_ring.ndim != 2 or amax_ring.shape[1] != NVFP4_RING_SLOTS or amax_ring.dtype != torch.int32:
        raise ValueError(
            f"Expected amax_ring [N_SITES, {NVFP4_RING_SLOTS}] int32, got {tuple(amax_ring.shape)} {amax_ring.dtype}"
        )
    s_idx = int(site_idx)
    if s_idx < 0 or s_idx >= int(amax_ring.shape[0]):
        raise ValueError(f"site_idx={s_idx} out of range for amax_ring.shape[0]={amax_ring.shape[0]}")

    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    dac = (
        (da.to(dtype=target_dtype) if da.dtype != target_dtype else da).contiguous()
        if int(fuse_mode) == 2
        else xc
    )
    R, C = xc.shape
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    if not need_row and not need_col:
        return (
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            torch.full((1,), 1e-12, device=xc.device, dtype=torch.float32),
        )

    # [GB-P1-4 / Stage-0 P1#11] Replay forward's exact vs delayed mode, chosen scale, and full host+GPU SR seed
    # per checkpoint invocation while suppressing `amax_ring` and `_GPU_SR_SEED` mutation during recomputation.
    recomputing = _is_checkpoint_recomputing()
    ckpt_pass1 = _is_checkpoint_first_pass()
    use_gpu_seed = bool(auto_sr and (use_sr or use_sr_col))
    replay = _ckpt_pop("delayed") if recomputing else None
    sr_seed_override: torch.Tensor | None = None
    amax_override: torch.Tensor | None = None
    if replay is not None:
        use_exact_path, eff_seed, sr_seed_override, amax_override = replay
        suppress_ring_update = True
    else:
        if use_gpu_seed and advance_sr_seed and (not recomputing) and xc.is_cuda:
            _advance_gpu_sr_seed(xc.device)
        eff_seed = _next_sr_seed() if ((use_sr or use_sr_col) and auto_sr) else int(sr_seed)
        seeded = _is_ring_site_seeded(amax_ring, s_idx)
        use_exact_path = bool(force_exact_amax) or (not seeded)
        suppress_ring_update = bool(recomputing)
        if ckpt_pass1:
            gpu_snap = _get_gpu_sr_seed_buf(xc.device).clone() if (use_gpu_seed and xc.is_cuda) else None
            amax_snap = amax_ring[s_idx, 4:5].clone() if (not use_exact_path) else None
            _ckpt_record("delayed", (use_exact_path, eff_seed, gpu_snap, amax_snap))

    if _HAS_TRITON and xc.is_cuda and R > 0 and C > 0:
        if use_exact_path:
            N = R * C
            amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
            n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
            _fast_triton_launch(
                _nvfp4_fused_amax_kernel,
                ("mlp_amax", xc.device.index, xc.dtype, dac.dtype, _ptr_align_mask(xc, dac, amax_i32), _int_spec_tag(N), int(fuse_mode), bool(is_weight)),
                (n_amax_progs,),
                (xc, dac, amax_i32, N),
                {"FUSE_MODE": int(fuse_mode), "BLOCK": 8192, "IS_WEIGHT": bool(is_weight), "num_warps": 8},
                xc.device,
            )
            scale_mult = (4.0 if use_rht else 1.0) / NVFP4_MAX_PRODUCT
            capturing_wr = bool(xc.is_cuda and torch.cuda.is_current_stream_capturing())
            track_next = (not bool(force_exact_amax)) and (not suppress_ring_update)
            init_history = track_next and (not capturing_wr)
            if init_history:
                amax_ring[s_idx, 5:6].zero_()
            res = _launch_single_load_cuda(
                xc, dac, amax_i32, amax_ring[s_idx, 5:6], scale_mult,
                int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed,
                bool(need_row), bool(need_col), track_next,
                is_delayed=False, use_sr_col=bool(use_sr_col),
                is_weight=bool(is_weight), use_gpu_seed=use_gpu_seed,
                sr_seed_override=sr_seed_override,
            )
            if init_history:
                amax_ring[s_idx, :5].copy_(amax_ring[s_idx, 5:6].expand(5))
                amax_ring[s_idx, 5:6].zero_()
                _mark_ring_site_seeded(amax_ring, s_idx)
            return res

        # 1-PASS ZERO-`amax` FAST PATH (with IS_DELAYED=True cold-ring 1/6 guard)
        scale_mult = float(headroom) / NVFP4_MAX_PRODUCT
        amax_in_buf = amax_override if amax_override is not None else amax_ring[s_idx, 4:5]
        return _launch_single_load_cuda(
            xc, dac, amax_in_buf, amax_ring[s_idx, 5:6], scale_mult,
            int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed,
            bool(need_row), bool(need_col), not suppress_ring_update,
            is_delayed=True, use_sr_col=bool(use_sr_col),
            is_weight=bool(is_weight), use_gpu_seed=use_gpu_seed,
            sr_seed_override=sr_seed_override,
        )

    # Pure PyTorch reference fallback (CPU or R == 0)
    if use_exact_path:
        q_row, s_row, q_col, s_col, s_global, post_max = _nvfp4_single_load_pytorch_impl(
            xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed, bool(need_row), bool(need_col),
            s_global_override=None, use_sr_col=bool(use_sr_col), is_weight=bool(is_weight),
        )
        if (not force_exact_amax) and (not suppress_ring_update):
            amax_ring[s_idx, :5] = _float_to_pos_i32(post_max)
            amax_ring[s_idx, 5] = 0
            if post_max > 0.0:
                _mark_ring_site_seeded(amax_ring, s_idx)
        return q_row, s_row, q_col, s_col, s_global

    amax_in_cpu = amax_override if amax_override is not None else amax_ring[s_idx, 4:5]
    active_f32 = amax_in_cpu.view(torch.float32).to(device=xc.device)
    s_glob_override = torch.where(
        active_f32 > 0.0,
        torch.clamp(active_f32 * (float(headroom) / NVFP4_MAX_PRODUCT), min=1e-12),
        torch.full_like(active_f32, 1.0 / 6.0),
    )
    q_row, s_row, q_col, s_col, s_global, post_max = _nvfp4_single_load_pytorch_impl(
        xc, dac, int(fuse_mode), bool(use_rht), bool(use_sr), eff_seed, bool(need_row), bool(need_col),
        s_global_override=s_glob_override, use_sr_col=bool(use_sr_col), is_weight=bool(is_weight),
    )
    if not suppress_ring_update:
        post_i32 = _float_to_pos_i32(post_max)
        cur_nxt = int(amax_ring[s_idx, 5].item())
        if post_i32 > cur_nxt:
            amax_ring[s_idx, 5] = post_i32
    return q_row, s_row, q_col, s_col, s_global


@_nvfp4_single_load_delayed_v1.register_fake
def _(
    x: torch.Tensor,
    da: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    advance_sr_seed: bool = True,
):
    R, C = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global = torch.empty((1,), device=x.device, dtype=torch.float32)
    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op("second_opt::fused_rmsnorm_nvfp4_quant_v1", mutates_args=())
def _fused_rmsnorm_nvfp4_quant_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(x_sum, rstd, q_row, s_row, q_col_t, s_col, s_global_row, s_global_col)`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    rc = (
        (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
        if has_residual
        else xc
    )
    wc = weight.contiguous()
    R, D = xc.shape
    if D % 64 != 0:
        raise ValueError(f"Fused RMSNorm+NVFP4 requires D % 64 == 0, got D={D}")

    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1

    if _HAS_TRITON and xc.is_cuda and D <= 4096 and R > 0 and (need_row or need_col):
        if use_sr_col and need_col:
            return _fused_rmsnorm_nvfp4_w6_v1(
                xc, rc, wc, float(eps),
                bool(has_residual), bool(store_x_sum), bool(store_rstd),
                bool(use_rht), bool(need_row), bool(need_col), True,
            )
        x_sum_out = torch.empty((R, D), device=xc.device, dtype=target_dtype) if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype)
        rstd_out = torch.empty((R,), device=xc.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32)
        s_global_row = torch.empty((1,), device=xc.device, dtype=torch.float32)
        s_global_col = torch.empty((1,), device=xc.device, dtype=torch.float32)

        if need_row:
            q_row_u8 = torch.empty((R_pad, D // 2), device=xc.device, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
            s_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        if need_col:
            q_col_u8 = torch.empty((D, R_pad // 2), device=xc.device, dtype=torch.uint8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        q64_mat = get_rht64_block_diag_bf16(xc.device) if use_rht else xc
        use_ptx = _is_blackwell_cuda(xc.device)
        grid = (num_r_tiles * 2,)
        x_sum_arg = x_sum_out if store_x_sum else xc
        rstd_arg = rstd_out if store_rstd else s_global_row
        q_row_arg = q_row_u8 if need_row else q_col_u8
        s_row_arg = s_row_u8.view(-1) if need_row else s_col_u8.view(-1)
        q_col_arg = q_col_u8 if need_col else q_row_u8
        s_col_arg = s_col_u8.view(-1) if need_col else s_row_u8.view(-1)
        rn_args = (
            xc, rc, wc, q64_mat,
            x_sum_arg,
            rstd_arg,
            s_global_row,
            s_global_col,
            q_row_arg,
            s_row_arg,
            q_col_arg,
            s_col_arg,
            R, R_pad, num_c_atoms, num_r_atoms,
        )
        rn_kw = {
            "eps": float(eps),
            "D": D,
            "SQRT_D_OVER_MAX": math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
            "HAS_RESIDUAL": bool(has_residual),
            "STORE_X_SUM": bool(store_x_sum),
            "STORE_RSTD": bool(store_rstd),
            "USE_RHT": bool(use_rht),
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "num_warps": 8,
        }
        rn_key = (
            "mlp_rn_dual",
            xc.device.index,
            xc.dtype,
            rc.dtype,
            wc.dtype,
            q64_mat.dtype,
            x_sum_arg.dtype,
            rstd_arg.dtype,
            _ptr_align_mask(
                xc, rc, wc, q64_mat, x_sum_arg, rstd_arg, s_global_row, s_global_col, q_row_arg, s_row_arg, q_col_arg, s_col_arg
            ),
            _int_spec_tag(R),
            _int_spec_tag(R_pad),
            _int_spec_tag(num_c_atoms),
            _int_spec_tag(num_r_atoms),
            float(eps),
            D,
            bool(has_residual),
            bool(store_x_sum),
            bool(store_rstd),
            bool(use_rht),
            use_ptx,
            bool(need_row),
            bool(need_col),
        )
        _fast_triton_launch(_fused_rmsnorm_nvfp4_dual_kernel, rn_key, grid, rn_args, rn_kw, xc.device)
        return (
            x_sum_out,
            rstd_out,
            q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
            s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
            s_global_row,
            s_global_col,
        )

    # Pure PyTorch reference fallback (CPU or D > 4096 such as D=4160)
    xf = xc.float() + rc.float() if has_residual else xc.float()
    x_sum_out = xf.to(dtype=target_dtype) if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype)
    rstd = torch.rsqrt(xf.square().mean(dim=-1) + float(eps))
    rstd_out = rstd if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32)
    wf = wc.float()
    yf = xf * rstd.unsqueeze(-1) * wf
    w_amax = torch.where(torch.isfinite(wf), wf.abs(), torch.zeros_like(wf)).max() if D > 0 else torch.zeros((), device=xc.device, dtype=torch.float32)
    sqrt_d_over_max = math.sqrt(float(D)) / NVFP4_MAX_PRODUCT
    s_global_row = torch.clamp(w_amax * sqrt_d_over_max, min=1e-12).reshape(1).to(dtype=torch.float32)
    s_global_col = torch.clamp(
        w_amax * ((4.0 * sqrt_d_over_max) if use_rht else sqrt_d_over_max), min=1e-12
    ).reshape(1).to(dtype=torch.float32)
    y_pad = F.pad(yf, (0, 0, 0, R_pad - R)) if R_pad != R else yf

    if need_row:
        y_blk = y_pad.view(R_pad, D // 16, 16)
        if use_rht:
            y_blk = y_blk @ get_rht16_matrix(xc.device)
        blk_amax = torch.where(torch.isfinite(y_blk), y_blk.abs(), torch.zeros_like(y_blk)).max(dim=-1).values
        s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global_row), 0.0, 448.0))
        s_eff = s_blk_fp8.float() * s_global_row
        u = y_blk * torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff)).unsqueeze(-1)
        nib = _quantize_e2m1_rtn_pytorch(u).view(R_pad, D // 2, 2)
        q_row = ((nib[..., 0] & 0x0F) | ((nib[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_row = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_row = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_row = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    if need_col:
        yt_blk = y_pad.t().contiguous().view(D, R_pad // 16, 16)
        yt_blk = torch.where(torch.isfinite(yt_blk), yt_blk, torch.zeros_like(yt_blk))
        if use_rht:
            yt_blk = yt_blk @ get_rht16_matrix(xc.device)
        blk_amax = torch.where(torch.isfinite(yt_blk), yt_blk.abs(), torch.zeros_like(yt_blk)).max(dim=-1).values
        s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global_col), 0.0, 448.0))
        s_eff = s_blk_fp8.float() * s_global_col
        u = yt_blk * torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff)).unsqueeze(-1)
        if use_sr_col:
            replay_rn = _ckpt_pop("rmsnorm_mlp_fb")
            sr_seed_override: torch.Tensor | None = None
            if replay_rn is not None:
                col_seed, sr_seed_override = replay_rn
            else:
                col_seed = _next_sr_seed() & 0x7FFFFFFF
                if xc.is_cuda and (not _is_checkpoint_recomputing()):
                    _advance_gpu_sr_seed(xc.device)
                if _is_checkpoint_first_pass():
                    gpu_snap = _get_gpu_sr_seed_buf(xc.device).clone() if xc.is_cuda else None
                    _ckpt_record("rmsnorm_mlp_fb", (col_seed, gpu_snap))
            if xc.is_cuda:
                sr_buf = sr_seed_override if sr_seed_override is not None else _get_gpu_sr_seed_buf(xc.device)
                seed_i32 = sr_buf.to(torch.int32).reshape(()) ^ ((int(col_seed) ^ 0x5A5A5A5A) & 0x7FFFFFFF)
                idx_i32 = torch.arange(u.numel(), device=xc.device, dtype=torch.int32).view(u.shape)
                h = (idx_i32 ^ seed_i32) * 0x045D9F3B
                h = (h ^ ((h >> 16) & 0xFFFF)) * 0x045D9F3B
                h = h ^ ((h >> 16) & 0xFFFF)
                rand_u01 = ((h & 0x00FFFFFF).to(torch.float32) + 0.5) * (1.0 / 16777216.0)
                nib = _quantize_e2m1_sr_pytorch(u, rand_u01).view(D, R_pad // 2, 2)
            else:
                gen_c = torch.Generator(device=xc.device).manual_seed((int(col_seed) ^ 0x5A5A5A5A) & 0x7FFFFFFF)
                nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen_c)).view(D, R_pad // 2, 2)
        else:
            nib = _quantize_e2m1_rtn_pytorch(u).view(D, R_pad // 2, 2)
        q_col = ((nib[..., 0] & 0x0F) | ((nib[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
        s_col = _to_blocked_e4m3_reference(s_blk_fp8)
    else:
        q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    return x_sum_out, rstd_out, q_row, s_row, q_col, s_col, s_global_row, s_global_col


@_fused_rmsnorm_nvfp4_quant_v1.register_fake
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
):
    R, D = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    out_dt = _resolve_cuda_compute_dtype(x)
    x_sum = torch.empty((R, D), device=x.device, dtype=out_dt) if store_x_sum else torch.empty((0,), device=x.device, dtype=out_dt)
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((D, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global_row = torch.empty((1,), device=x.device, dtype=torch.float32)
    s_global_col = torch.empty((1,), device=x.device, dtype=torch.float32)
    return x_sum, rstd, q_row, s_row, q_col, s_col, s_global_row, s_global_col


@torch.library.custom_op("second_opt::fused_rmsnorm_nvfp4_w6_v1", mutates_args=())
def _fused_rmsnorm_nvfp4_w6_v1(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    advance_sr_seed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 6A 2-stage coalesced `128x128` `tcgen05` + `uint32` `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4`."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, D] tensor, got {tuple(x.shape)}")
    target_dtype = _resolve_cuda_compute_dtype(x)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    rc = (
        (residual.to(dtype=target_dtype) if residual.dtype != target_dtype else residual).contiguous()
        if has_residual
        else xc
    )
    wc = weight.contiguous()
    R, D = xc.shape
    if D % 64 != 0:
        raise ValueError(f"Wave 6A Fused RMSNorm+NVFP4 requires D % 64 == 0, got D={D}")

    if not (_HAS_TRITON and xc.is_cuda and D <= 4096 and R > 0 and (need_row or need_col)):
        return _fused_rmsnorm_nvfp4_quant_v1(
            xc, rc, wc, float(eps),
            bool(has_residual), bool(store_x_sum), bool(store_rstd),
            bool(use_rht), bool(need_row), bool(need_col), bool(use_sr_col),
        )

    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1

    # Stage 1: 100%-coalesced Add+RMSNorm stats -> x_sum, rstd, s_global_row, s_global_col (ZERO atomics!)
    x_sum_buf = torch.empty((R, D), device=xc.device, dtype=target_dtype)
    rstd_buf = torch.empty((R,), device=xc.device, dtype=torch.float32)
    s_global_row = torch.empty((1,), device=xc.device, dtype=torch.float32)
    s_global_col = torch.empty((1,), device=xc.device, dtype=torch.float32)

    block_d = triton.next_power_of_2(D)
    block_r = 2 if block_d >= 4096 else 4
    nw_s1 = 8 if block_d >= 2048 else 4
    s1_args = (xc, rc, wc, x_sum_buf, rstd_buf, s_global_row, s_global_col, R)
    s1_kw = {
        "eps": float(eps),
        "D": D,
        "BLOCK_R": block_r,
        "BLOCK_D": block_d,
        "SQRT_D_OVER_MAX": math.sqrt(float(D)) / NVFP4_MAX_PRODUCT,
        "HAS_RESIDUAL": bool(has_residual),
        "USE_RHT": bool(use_rht),
        "num_warps": nw_s1,
    }
    s1_key = (
        "mlp_rn_s1",
        xc.device.index,
        xc.dtype,
        rc.dtype,
        wc.dtype,
        _ptr_align_mask(xc, rc, wc, x_sum_buf, rstd_buf, s_global_row, s_global_col),
        _int_spec_tag(R),
        float(eps),
        D,
        block_r,
        block_d,
        bool(has_residual),
        bool(use_rht),
        nw_s1,
    )
    _fast_triton_launch(_add_rmsnorm_stats_kernel, s1_key, (_ceil_div(R, block_r),), s1_args, s1_kw, xc.device)

    # Stage 2: L2-hot 128x128 single-load tcgen05 Q64 RHT + coalesced uint32 SWIZZLE_32_4_4 scale stores!
    if need_row:
        q_row_u8 = torch.empty((R_pad, D // 2), device=xc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=xc.device, dtype=torch.uint8)
    else:
        q_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        s_row_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

    if need_col:
        q_col_u8 = torch.empty((D, R_pad // 2), device=xc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=xc.device, dtype=torch.uint8)
    else:
        q_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)
        s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

    q64_mat = get_rht64_block_diag_bf16(xc.device) if use_rht else xc
    use_ptx = _is_blackwell_cuda(xc.device)
    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u8.view(torch.uint16)
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u8.view(-1).view(torch.uint32)

    sr_col_on = bool(use_sr_col and need_col)
    sr_seed_buf = _get_gpu_sr_seed_buf(xc.device)
    if sr_col_on:
        replay_rn = _ckpt_pop("rmsnorm_mlp")
        if replay_rn is not None:
            col_seed, sr_snap = replay_rn
            if sr_snap is not None:
                sr_seed_buf = sr_snap
        else:
            if advance_sr_seed and xc.is_cuda and (not _is_checkpoint_recomputing()):
                _advance_gpu_sr_seed(xc.device)
            col_seed = _next_sr_seed() & 0x7FFFFFFF
            if _is_checkpoint_first_pass():
                _ckpt_record("rmsnorm_mlp", (col_seed, sr_seed_buf.clone()))
    else:
        col_seed = 0
    s2_args = (
        x_sum_buf, rstd_buf, wc, q64_mat, s_global_row, s_global_col,
        q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
        R, R_pad, D, num_c_atoms, num_r_atoms, col_seed,
    )
    s2_nw = 8 if not use_rht else 4
    s2_kw = {
        "USE_RHT": bool(use_rht),
        "USE_PTX": use_ptx,
        "NEED_ROW": bool(need_row),
        "NEED_COL": bool(need_col),
        "SR_COL": sr_col_on,
        "USE_GPU_SEED": sr_col_on,
        "num_warps": s2_nw,
    }
    s2_key = (
        "mlp_rn_s2",
        xc.device.index,
        x_sum_buf.dtype,
        wc.dtype,
        q64_mat.dtype,
        _ptr_align_mask(x_sum_buf, rstd_buf, wc, q64_mat, s_global_row, s_global_col, q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf),
        _int_spec_tag(R),
        _int_spec_tag(R_pad),
        _int_spec_tag(D),
        _int_spec_tag(num_c_atoms),
        _int_spec_tag(num_r_atoms),
        bool(use_rht),
        use_ptx,
        bool(need_row),
        bool(need_col),
        sr_col_on,
        s2_nw,
    )
    _fast_triton_launch(
        _rmsnorm_nvfp4_single_load_128x128_kernel, s2_key, (num_r_tiles, num_c_tiles), s2_args, s2_kw, xc.device
    )
    return (
        x_sum_buf if store_x_sum else torch.empty((0,), device=xc.device, dtype=target_dtype),
        rstd_buf if store_rstd else torch.empty((0,), device=xc.device, dtype=torch.float32),
        q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
        s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
        q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
        s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
        s_global_row,
        s_global_col,
    )


@_fused_rmsnorm_nvfp4_w6_v1.register_fake
def _(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    advance_sr_seed: bool = True,
):
    R, D = x.shape
    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(D, 128)
    num_c_atoms = D // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    out_dt = _resolve_cuda_compute_dtype(x)
    x_sum = torch.empty((R, D), device=x.device, dtype=out_dt) if store_x_sum else torch.empty((0,), device=x.device, dtype=out_dt)
    rstd = torch.empty((R,), device=x.device, dtype=torch.float32) if store_rstd else torch.empty((0,), device=x.device, dtype=torch.float32)
    q_row = torch.empty((R_pad, D // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((D, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global_row = torch.empty((1,), device=x.device, dtype=torch.float32)
    s_global_col = torch.empty((1,), device=x.device, dtype=torch.float32)
    return x_sum, rstd, q_row, s_row, q_col, s_col, s_global_row, s_global_col


# Public AutocastCUDA registrations (P0-1: strictly via torch.library.Library + torch.amp.autocast)
_SECOND_OPT_NVFP4_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")


def _nvfp4_quant_dual_autocast_cuda(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
    da_c = da.to(dtype=dt) if (int(fuse_mode) == 2 and da.is_cuda and da.dtype == torch.float32) else da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_quant_dual_v1(x_c, da_c, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col, use_sr_col, is_weight)


def _nvfp4_quant_dual_auto_sr_autocast_cuda(
    x: torch.Tensor,
    aux: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
    a_c = aux.to(dtype=dt) if (aux.numel() > 0 and aux.is_cuda and aux.dtype == torch.float32) else aux
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_quant_dual_auto_sr_v1(x_c, a_c, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight)


def _nvfp4_rotate_amax_ring_autocast_cuda(amax_ring: torch.Tensor) -> None:
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_rotate_amax_ring_v1(amax_ring)


def _nvfp4_single_load_delayed_autocast_cuda(
    x: torch.Tensor,
    da: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    headroom: float,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    auto_sr: bool,
    sr_seed: int,
    need_row: bool,
    need_col: bool,
    force_exact_amax: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
    advance_sr_seed: bool = True,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
    da_c = da.to(dtype=dt) if (int(fuse_mode) == 2 and da.is_cuda and da.dtype == torch.float32) else da
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_single_load_delayed_v1(
            x_c, da_c, amax_ring, site_idx, headroom, fuse_mode,
            use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, is_weight,
            advance_sr_seed,
        )


def _fused_rmsnorm_nvfp4_autocast_cuda(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
    r_c = residual.to(dtype=dt) if (has_residual and residual.is_cuda and residual.dtype == torch.float32) else residual
    # Keep `weight` strictly FP32 (exact RMSNorm autocast contract)
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_rmsnorm_nvfp4_quant_v1(
            x_c, r_c, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col
        )


def _fused_rmsnorm_nvfp4_w6_autocast_cuda(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    has_residual: bool,
    store_x_sum: bool,
    store_rstd: bool,
    use_rht: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    advance_sr_seed: bool = True,
):
    dt = torch.get_autocast_dtype("cuda")
    x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype == torch.float32) else x
    r_c = residual.to(dtype=dt) if (has_residual and residual.is_cuda and residual.dtype == torch.float32) else residual
    # Keep `weight` strictly FP32 (exact RMSNorm autocast contract)
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_rmsnorm_nvfp4_w6_v1(
            x_c, r_c, weight, eps, has_residual, store_x_sum, store_rstd, use_rht, need_row, need_col, use_sr_col, advance_sr_seed
        )


@torch.library.custom_op("second_opt::nvfp4_advance_gpu_sr_seed_v1", mutates_args=("seed_buf",))
def _nvfp4_advance_gpu_sr_seed_v1(seed_buf: torch.Tensor) -> None:
    if _HAS_TRITON and seed_buf.is_cuda:
        _fast_triton_launch(
            _advance_gpu_sr_seed_kernel,
            ("mlp_sr_adv", seed_buf.device.index, (seed_buf.data_ptr() & 15) == 0),
            (1,),
            (seed_buf,),
            {"num_warps": 1},
            seed_buf.device,
        )


@_nvfp4_advance_gpu_sr_seed_v1.register_fake
def _(seed_buf: torch.Tensor) -> None:
    return None


def _nvfp4_advance_gpu_sr_seed_autocast_cuda(seed_buf: torch.Tensor) -> None:
    with torch.amp.autocast("cuda", enabled=False):
        return _nvfp4_advance_gpu_sr_seed_v1(seed_buf)


_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("nvfp4_advance_gpu_sr_seed_v1", _nvfp4_advance_gpu_sr_seed_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("nvfp4_quant_dual_v1", _nvfp4_quant_dual_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("nvfp4_quant_dual_auto_sr_v1", _nvfp4_quant_dual_auto_sr_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("nvfp4_rotate_amax_ring_v1", _nvfp4_rotate_amax_ring_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("nvfp4_single_load_delayed_v1", _nvfp4_single_load_delayed_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("fused_rmsnorm_nvfp4_quant_v1", _fused_rmsnorm_nvfp4_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_NVFP4_AUTOCAST_LIB.impl("fused_rmsnorm_nvfp4_w6_v1", _fused_rmsnorm_nvfp4_w6_autocast_cuda, "AutocastCUDA")

# Prevent AOTAutograd/Inductor CSE from merging independent automatic-SR or stateful ring quantizer calls!
for _nv4_eff_op in (
    _nvfp4_advance_gpu_sr_seed_v1,
    _nvfp4_quant_dual_auto_sr_v1,
    _nvfp4_rotate_amax_ring_v1,
    _nvfp4_single_load_delayed_v1,
    _fused_rmsnorm_nvfp4_quant_v1,
    _fused_rmsnorm_nvfp4_w6_v1,
):
    _nv4_eff_op.register_effect(torch.library.EffectType.ORDERED)


_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")
try:
    _NVFP4_RECIPE_INTS: list[int] = [F.ScalingType.BlockWise1x16.value, F.ScalingType.TensorWise.value]
    _NVFP4_SWIZ_INTS: list[int] = [F.SwizzleType.SWIZZLE_32_4_4.value, F.SwizzleType.NO_SWIZZLE.value]
except Exception:  # pragma: no cover
    _HAS_SCALED_MM_V2 = False
    _NVFP4_RECIPE_INTS = []
    _NVFP4_SWIZ_INTS = []


def _nvfp4_scaled_mm_fast(
    a_fp4: torch.Tensor,
    sa_blk: torch.Tensor,
    sa_glob: torch.Tensor,
    b_fp4_t: torch.Tensor,
    sb_blk: torch.Tensor,
    sb_glob: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast NVFP4 scaled_mm dispatching `torch._scaled_mm_v2` with pre-allocated recipe/swizzle int lists."""
    if _HAS_SCALED_MM_V2 and not torch.compiler.is_compiling():
        return torch._scaled_mm_v2(
            a_fp4,
            b_fp4_t,
            [sa_blk, sa_glob],
            _NVFP4_RECIPE_INTS,
            _NVFP4_SWIZ_INTS,
            [sb_blk, sb_glob],
            _NVFP4_RECIPE_INTS,
            _NVFP4_SWIZ_INTS,
            None,
            output_dtype,
            (),
            False,
        )
    return F.scaled_mm(
        a_fp4,
        b_fp4_t,
        [sa_blk, sa_glob],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        [sb_blk, sb_glob],
        [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
        swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
        output_dtype=output_dtype,
        use_fast_accum=False,
    )


def _nvfp4_scaled_mm(
    a_fp4: torch.Tensor,
    sa_blk: torch.Tensor,
    sa_glob: torch.Tensor,
    b_fp4_t: torch.Tensor,
    sb_blk: torch.Tensor,
    sb_glob: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return _nvfp4_scaled_mm_fast(
        a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, output_dtype=output_dtype
    )


def nvfp4_single_load_quant_delayed(
    x: torch.Tensor,
    amax_ring: torch.Tensor,
    site_idx: int,
    *,
    da: torch.Tensor | None = None,
    headroom: float = 1.5,
    fuse_mode: int = 0,
    use_rht: bool = True,
    use_sr: bool = False,
    auto_sr: bool = False,
    sr_seed: int = 0,
    need_row: bool = True,
    need_col: bool = True,
    force_exact_amax: bool = False,
    use_sr_col: bool = False,
    is_weight: bool = False,
    advance_sr_seed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public 1-pass zero-`amax` single-load `128x128` Dual-Axis NVFP4 quantizer backed by GPU `amax_ring`."""
    da_arg = da if (da is not None and int(fuse_mode) == 2) else x.new_empty((0,))
    return _nvfp4_single_load_delayed_v1(
        x, da_arg, amax_ring, int(site_idx), float(headroom), int(fuse_mode),
        bool(use_rht), bool(use_sr), bool(auto_sr), int(sr_seed),
        bool(need_row), bool(need_col), bool(force_exact_amax), bool(use_sr_col), bool(is_weight),
        bool(advance_sr_seed),
    )


def fused_add_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    store_x_sum: bool = True,
    store_rstd: bool = True,
    use_rht: bool = True,
    need_row: bool = True,
    need_col: bool = True,
    use_sr_col: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public entrypoint for Wave-6A 2-stage coalesced `(Add+)RMSNorm + Q64 RHT + Dual-Axis NVFP4` quantization."""
    has_res = residual is not None
    res_arg = residual if has_res else x.new_empty((0,))
    return _fused_rmsnorm_nvfp4_w6_v1(
        x, res_arg, weight, float(eps), has_res,
        bool(store_x_sum), bool(store_rstd), bool(use_rht), bool(need_row), bool(need_col),
        bool(use_sr_col),
    )


# =============================================================================
# 4. Autograd Functions: Standalone & Fused (Add+RMSNorm) NVFP4 ReLU^2 MLP
# =============================================================================


_NVFP4_GLUON_SM103_MOD: Any = False


def _gluon_sr_col_kw(gluon_mod: Any, use_sr_col: bool) -> dict[str, Any]:
    """`{"use_sr_col": ...}` iff the Gluon fwd exposes the CroissAttn Gap #1 col-SR kwarg (signature cached)."""
    fn = getattr(gluon_mod, "nvfp4_gluon_w1_relu2_quant_fwd", None)
    if fn is None:
        return {}
    ok = _GLUON_SR_COL_SUPPORTED.get(id(fn))
    if ok is None:
        import inspect

        try:
            ok = "use_sr_col" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            ok = False
        _GLUON_SR_COL_SUPPORTED[id(fn)] = ok
    return {"use_sr_col": bool(use_sr_col)} if ok else {}


_GLUON_SR_COL_SUPPORTED: dict[int, bool] = {}


def _get_nvfp4_gluon_sm103() -> Any:
    global _NVFP4_GLUON_SM103_MOD
    if _NVFP4_GLUON_SM103_MOD is False:
        try:
            from second_opt.vos import nvfp4_mlp_gluon_sm103 as _ngm

            _NVFP4_GLUON_SM103_MOD = _ngm if _ngm.is_nvfp4_gluon_sm103_available() else None
        except Exception:
            _NVFP4_GLUON_SM103_MOD = None
    return _NVFP4_GLUON_SM103_MOD


class _NVFP4ReLU2MLPFn(torch.autograd.Function):
    """Native Blackwell `NVFP4` `w2(relu^2(w1(x)))` with Wave-6A single-load `128x128`,
    optional 4-step GPU `amax_ring` delayed scaling, RHT, per-rank SR, & FP32 `dw`."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        use_rht: bool,
        use_bwd_sr: bool,
        use_gluon_fwd: bool,
        use_gluon_bwd: bool,
        save_hpre_fp8: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        need_dh = bool(need_dx or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))
        # P0-4: never mutate `amax_ring` in no_grad/eval (`need_bwd=False`), and rotate at most once
        # per training step even under `grad_checkpoint=True`!
        delayed = bool(amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if amax_ring is not None and need_bwd and (not _is_checkpoint_recomputing()):
                _nvfp4_rotate_amax_ring_v1(amax_ring)
            elif (not delayed) and _fwd_col_sr(use_bwd_sr) and x_2d.is_cuda and (not _is_checkpoint_recomputing()):
                _advance_gpu_sr_seed(x_2d.device)

            if delayed:
                assert amax_ring is not None
                x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_single_load_delayed_v1(
                    x_2d, empty, amax_ring, SITE_X, float(headrooms[SITE_X]), 0,
                    bool(use_rht), False, True, 0, True, bool(need_dw1), False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=False, advance_sr_seed=False,
                )
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_delayed_v1(
                    w1, empty, amax_ring, SITE_W1, float(headrooms[SITE_W1]), 0,
                    bool(use_rht), False, True, 0, True, bool(need_dx), False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True, advance_sr_seed=False,
                )
            else:
                x_row, sx_row, x_col_t, sx_col, sx_g = _nvfp4_quant_dual_auto_sr_v1(
                    x_2d, empty, 0, bool(use_rht), False, True, bool(need_dw1),
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=False,
                )
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_quant_dual_auto_sr_v1(
                    w1, empty, 0, bool(use_rht), False, True, bool(need_dx),
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                )

            _gluon_nv4 = _get_nvfp4_gluon_sm103() if (delayed and use_gluon_fwd) else None
            M_pad_x = int(x_row.shape[0])
            K_x = int(x_row.shape[1]) * 2
            N_ff_w1 = int(w1.shape[0])
            recomputing_g = _is_checkpoint_recomputing()
            ckpt_p1_g = _is_checkpoint_first_pass()
            col_sr_a = _fwd_col_sr(use_bwd_sr) and bool(need_dw2)
            gluon_replay = _ckpt_pop("gluon_w1") if (recomputing_g and amax_ring is not None) else None
            sr_ov_a: torch.Tensor | None = None
            amax_ov_a: torch.Tensor | None = None
            eff_seed_a: int | None = None
            if gluon_replay is not None:
                use_gluon_a, eff_seed_a, sr_ov_a, amax_ov_a = gluon_replay
                track_amax_a = False
            else:
                use_gluon_a = bool(
                    _gluon_nv4 is not None
                    and amax_ring is not None
                    and _gluon_nv4._can_use_gluon_nvfp4_mlp(M_pad_x, K_x, N_ff_w1, amax_ring, SITE_A)
                )
                track_amax_a = not recomputing_g
                if use_gluon_a:
                    eff_seed_a = _next_sr_seed() if col_sr_a else 0
                    if col_sr_a and x_row.is_cuda and (not recomputing_g):
                        _advance_gpu_sr_seed(x_row.device)
                if ckpt_p1_g and amax_ring is not None:
                    gpu_snap_a = _get_gpu_sr_seed_buf(x_row.device).clone() if (use_gluon_a and col_sr_a and x_row.is_cuda) else None
                    amax_snap_a = amax_ring[SITE_A, 4:5].clone() if use_gluon_a else None
                    _ckpt_record("gluon_w1", (use_gluon_a, eff_seed_a, gpu_snap_a, amax_snap_a))
            if use_gluon_a and _gluon_nv4 is not None and amax_ring is not None:
                h_pre_pad, a_row, sa_row, a_col_t, sa_col, sa_g = _gluon_nv4.nvfp4_gluon_w1_relu2_quant_fwd(
                    x_row, sx_row, sx_g, w1_row, sw1_row, sw1_g, amax_ring,
                    M=M, headroom=float(headrooms[SITE_A]), use_rht=bool(use_rht),
                    need_row=True, need_col=bool(need_dw2), save_hpre=need_dh,
                    save_hpre_fp8=bool(save_hpre_fp8), return_padded_hpre=True, track_next_amax=track_amax_a,
                    sr_seed=eff_seed_a, amax_override=amax_ov_a, sr_seed_override=sr_ov_a,
                    use_gpu_seed=col_sr_a, advance_gpu_seed=False, _caller_managed_ckpt=True,
                    **_gluon_sr_col_kw(_gluon_nv4, _fwd_col_sr(use_bwd_sr)),
                )
                del x_row, sx_row, w1_row, sw1_row
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                    w2, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True, advance_sr_seed=False,
                )
            else:
                h_pre_pad = _nvfp4_scaled_mm(x_row, sx_row, sx_g, w1_row.t(), sw1_row, sw1_g)
                del x_row, sx_row, w1_row, sw1_row
                h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

                if delayed:
                    assert amax_ring is not None
                    a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_delayed_v1(
                        h_pre, empty, amax_ring, SITE_A, float(headrooms[SITE_A]), 1,
                        bool(use_rht), False, True, 0, True, bool(need_dw2), False,
                        use_sr_col=_fwd_col_sr(use_bwd_sr), advance_sr_seed=False,
                    )
                    w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                        w2, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True, advance_sr_seed=False,
                    )
                else:
                    a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_quant_dual_auto_sr_v1(
                        h_pre, empty, 1, bool(use_rht), False, True, bool(need_dw2),
                        use_sr_col=_fwd_col_sr(use_bwd_sr),
                    )
                    w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_quant_dual_auto_sr_v1(
                        w2, empty, 0, bool(use_rht), False, True, need_dh,
                        use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                    )
            y = _nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(
                h_pre_pad if need_dh else empty,
                x_col_t, sx_col, sx_g,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            # Keep non-differentiable mutated `amax_ring` off `save_for_backward` (avoids version counter errors!)
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M, bool(use_rht), bool(use_bwd_sr), bool(use_gluon_bwd), delayed, headrooms,
                x_2d.dtype, w1.dtype, w2.dtype,
            )
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw1 = bool(ctx.needs_input_grad[1])
        need_dw2 = bool(ctx.needs_input_grad[2])
        need_dh = need_dx or need_dw1
        if grad_out is None or not (need_dh or need_dw2):
            return (None,) * 13

        (
            h_pre_pad,
            x_col_t, sx_col, sx_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        M, use_rht, use_bwd_sr, use_gluon_bwd, delayed, headrooms, x_dtype, w1_dtype, w2_dtype = ctx.meta
        dy = grad_out.contiguous()
        empty = dy.new_empty((0,))

        dx = None
        dw1 = None
        dw2 = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_delayed_v1(
                    dy, empty, amax_ring, SITE_DY, float(headrooms[SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False,
                    advance_sr_seed=False,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_quant_dual_auto_sr_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_dw2
                )
            if need_dw2:
                # `#697` §3.1 FP32 dw fix: keep TC FP32 accumulators intact when w2 is FP32 master!
                dw2_dt = w2_dtype if w2_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                dw2_raw = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_dt)
                dw2 = dw2_raw.to(dtype=w2_dtype) if dw2_raw.dtype != w2_dtype else dw2_raw
            del dy_col_t, sdy_col

            if need_dh:
                _gluon_nv4 = _get_nvfp4_gluon_sm103() if (delayed and use_gluon_bwd) else None
                M_pad_dy = int(dy_row.shape[0])
                K_dy = int(dy_row.shape[1]) * 2
                N_ff_w2 = int(w2_col_t.shape[0])
                if (
                    _gluon_nv4 is not None
                    and amax_ring is not None
                    and _gluon_nv4._can_use_gluon_nvfp4_mlp(M_pad_dy, K_dy, N_ff_w2, amax_ring, SITE_DH)
                ):
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _gluon_nv4.nvfp4_gluon_da_drelu2_quant_bwd(
                        dy_row, sdy_row, sdy_g, w2_col_t, sw2_col, sw2_g, h_pre_pad, amax_ring,
                        M=M, headroom=float(headrooms[SITE_DH]),
                        use_rht=use_rht, use_sr=use_bwd_sr,
                        need_row=need_dx, need_col=need_dw1, track_next_amax=True,
                    )
                    del dy_row, sdy_row
                else:
                    da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                    del dy_row, sdy_row
                    da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad
                    h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad
                    if h_pre.dtype == torch.float8_e4m3fn:
                        h_pre = h_pre.to(dtype=da.dtype)

                    if delayed:
                        assert amax_ring is not None
                        dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_delayed_v1(
                            h_pre, da, amax_ring, SITE_DH, float(headrooms[SITE_DH]), 2,
                            use_rht, use_bwd_sr, True, 0, need_dx, need_dw1, False,
                            advance_sr_seed=False,
                        )
                    else:
                        dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_quant_dual_auto_sr_v1(
                            h_pre, da, 2, use_rht, use_bwd_sr, need_dx, need_dw1
                        )
                    del da, da_pad
                if need_dx:
                    dx_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    dx = dx_pad.narrow(0, 0, M) if dx_pad.shape[0] != M else dx_pad
                    if dx.dtype != x_dtype:
                        dx = dx.to(dtype=x_dtype)
                del dh_row, sdh_row

                if need_dw1:
                    dw1_dt = w1_dtype if w1_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                    dw1_raw = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_g, output_dtype=dw1_dt)
                    dw1 = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw

        return (dx, dw1, dw2) + (None,) * 10


class _FusedAddRMSNormNVFP4ReLU2MLPFn(torch.autograd.Function):
    """Fuses `x_sum, h2 = norm2.add_norm(x, res); mlp_out = NVFP4_MLP(h2)` with Wave-6A 2-stage
    coalesced `128x128` RMSNorm+NVFP4, optional 4-step GPU `amax_ring`, & ZERO BF16 `h2` HBM write."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        res_2d: torch.Tensor,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        amax_ring: torch.Tensor | None,
        eps: float,
        use_rht: bool,
        use_bwd_sr: bool,
        use_gluon_fwd: bool,
        use_gluon_bwd: bool,
        save_hpre_fp8: bool,
        headrooms: tuple[float, ...],
        need_dx: bool,
        need_dres: bool,
        need_dnw: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        need_norm_bwd = bool(need_dx or need_dres or need_dnw)
        need_dh = bool(need_norm_bwd or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))
        # P0-4: never mutate `amax_ring` in no_grad/eval (`need_bwd=False`), and rotate at most once
        # per training step even under `grad_checkpoint=True`!
        delayed = bool(amax_ring is not None and need_bwd)

        with torch.amp.autocast("cuda", enabled=False):
            if amax_ring is not None and need_bwd and (not _is_checkpoint_recomputing()):
                _nvfp4_rotate_amax_ring_v1(amax_ring)
            elif (not delayed) and _fwd_col_sr(use_bwd_sr) and x_2d.is_cuda and (not _is_checkpoint_recomputing()):
                _advance_gpu_sr_seed(x_2d.device)

            x_sum, rstd, h2_row, sh2_row, h2_col_t, sh2_col, sh2_g_row, sh2_g_col = _fused_rmsnorm_nvfp4_w6_v1(
                x_2d, res_2d, nw, float(eps),
                True, True, need_norm_bwd, bool(use_rht), True, bool(need_dw1),
                use_sr_col=_fwd_col_sr(use_bwd_sr),
                advance_sr_seed=False,
            )
            if delayed:
                assert amax_ring is not None
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_single_load_delayed_v1(
                    w1, empty, amax_ring, SITE_W1, float(headrooms[SITE_W1]), 0,
                    bool(use_rht), False, True, 0, True, need_norm_bwd, False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True, advance_sr_seed=False,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _nvfp4_quant_dual_auto_sr_v1(
                    w1, empty, 0, bool(use_rht), False, True, need_norm_bwd,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                )

            _gluon_nv4 = _get_nvfp4_gluon_sm103() if (delayed and use_gluon_fwd) else None
            M_pad_h2 = int(h2_row.shape[0])
            K_h2 = int(h2_row.shape[1]) * 2
            N_ff_w1 = int(w1.shape[0])
            recomputing_g = _is_checkpoint_recomputing()
            ckpt_p1_g = _is_checkpoint_first_pass()
            col_sr_a = _fwd_col_sr(use_bwd_sr) and bool(need_dw2)
            gluon_replay = _ckpt_pop("gluon_w1") if (recomputing_g and amax_ring is not None) else None
            sr_ov_a: torch.Tensor | None = None
            amax_ov_a: torch.Tensor | None = None
            eff_seed_a: int | None = None
            if gluon_replay is not None:
                use_gluon_a, eff_seed_a, sr_ov_a, amax_ov_a = gluon_replay
                track_amax_a = False
            else:
                use_gluon_a = bool(
                    _gluon_nv4 is not None
                    and amax_ring is not None
                    and _gluon_nv4._can_use_gluon_nvfp4_mlp(M_pad_h2, K_h2, N_ff_w1, amax_ring, SITE_A)
                )
                track_amax_a = not recomputing_g
                if use_gluon_a:
                    eff_seed_a = _next_sr_seed() if col_sr_a else 0
                    if col_sr_a and h2_row.is_cuda and (not recomputing_g):
                        _advance_gpu_sr_seed(h2_row.device)
                if ckpt_p1_g and amax_ring is not None:
                    gpu_snap_a = _get_gpu_sr_seed_buf(h2_row.device).clone() if (use_gluon_a and col_sr_a and h2_row.is_cuda) else None
                    amax_snap_a = amax_ring[SITE_A, 4:5].clone() if use_gluon_a else None
                    _ckpt_record("gluon_w1", (use_gluon_a, eff_seed_a, gpu_snap_a, amax_snap_a))
            if use_gluon_a and _gluon_nv4 is not None and amax_ring is not None:
                h_pre_pad, a_row, sa_row, a_col_t, sa_col, sa_g = _gluon_nv4.nvfp4_gluon_w1_relu2_quant_fwd(
                    h2_row, sh2_row, sh2_g_row, w1_row, sw1_row, sw1_g, amax_ring,
                    M=M, headroom=float(headrooms[SITE_A]), use_rht=bool(use_rht),
                    need_row=True, need_col=bool(need_dw2), save_hpre=need_dh,
                    save_hpre_fp8=bool(save_hpre_fp8), return_padded_hpre=True, track_next_amax=track_amax_a,
                    sr_seed=eff_seed_a, amax_override=amax_ov_a, sr_seed_override=sr_ov_a,
                    use_gpu_seed=col_sr_a, advance_gpu_seed=False, _caller_managed_ckpt=True,
                    **_gluon_sr_col_kw(_gluon_nv4, _fwd_col_sr(use_bwd_sr)),
                )
                del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                    w2, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True, advance_sr_seed=False,
                )
            else:
                h_pre_pad = _nvfp4_scaled_mm(h2_row, sh2_row, sh2_g_row, w1_row.t(), sw1_row, sw1_g)
                del h2_row, sh2_row, sh2_g_row, w1_row, sw1_row
                h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad

                if delayed:
                    assert amax_ring is not None
                    a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_single_load_delayed_v1(
                        h_pre, empty, amax_ring, SITE_A, float(headrooms[SITE_A]), 1,
                        bool(use_rht), False, True, 0, True, bool(need_dw2), False,
                        use_sr_col=_fwd_col_sr(use_bwd_sr), advance_sr_seed=False,
                    )
                    w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_single_load_delayed_v1(
                        w2, empty, amax_ring, SITE_W2, float(headrooms[SITE_W2]), 0,
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True, advance_sr_seed=False,
                    )
                else:
                    a_row, sa_row, a_col_t, sa_col, sa_g = _nvfp4_quant_dual_auto_sr_v1(
                        h_pre, empty, 1, bool(use_rht), False, True, bool(need_dw2),
                        use_sr_col=_fwd_col_sr(use_bwd_sr),
                    )
                    w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _nvfp4_quant_dual_auto_sr_v1(
                        w2, empty, 0, bool(use_rht), False, True, need_dh,
                        use_sr_col=_fwd_col_sr(use_bwd_sr), is_weight=True,
                    )
            mlp_out = _nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            if mlp_out.shape[0] != M:
                mlp_out = mlp_out.narrow(0, 0, M)

        if need_bwd:
            ctx.save_for_backward(
                x_sum if need_norm_bwd else empty,
                rstd if need_norm_bwd else empty,
                nw if need_norm_bwd else empty,
                h_pre_pad if need_dh else empty,
                h2_col_t, sh2_col, sh2_g_col,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            # Keep non-differentiable mutated `amax_ring` off `save_for_backward` (avoids version counter errors!)
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M, bool(use_rht), bool(use_bwd_sr), bool(use_gluon_bwd), delayed, headrooms,
                x_2d.dtype, res_2d.dtype, nw.dtype, w1.dtype, w2.dtype,
            )
        return x_sum, mlp_out

    @staticmethod
    def backward(ctx: Any, grad_x_sum: torch.Tensor | None, grad_mlp_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dnw = bool(ctx.needs_input_grad[2])
        need_dw1 = bool(ctx.needs_input_grad[3])
        need_dw2 = bool(ctx.needs_input_grad[4])
        need_norm_bwd = need_dx or need_dres or need_dnw
        need_dh = need_norm_bwd or need_dw1
        if not (need_dh or need_dw2):
            return (None,) * 18

        (
            x_sum, rstd, nw, h_pre_pad,
            h2_col_t, sh2_col, sh2_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        M, use_rht, use_bwd_sr, use_gluon_bwd, delayed, headrooms, x_dtype, res_dtype, nw_dtype, w1_dtype, w2_dtype = ctx.meta

        if grad_mlp_out is None:
            dx_in = grad_x_sum.to(dtype=x_dtype) if (need_dx and grad_x_sum is not None) else None
            dr_in = grad_x_sum.to(dtype=res_dtype) if (need_dres and grad_x_sum is not None) else None
            dnw = torch.zeros_like(nw, dtype=nw_dtype) if need_dnw else None
            return (dx_in, dr_in, dnw, None, None) + (None,) * 13

        dy = grad_mlp_out.contiguous()
        empty = dy.new_empty((0,))

        dx_out = None
        dres_out = None
        dnw_out = None
        dw1_out = None
        dw2_out = None

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_single_load_delayed_v1(
                    dy, empty, amax_ring, SITE_DY, float(headrooms[SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_dw2, False,
                    advance_sr_seed=False,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _nvfp4_quant_dual_auto_sr_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_dw2
                )
            if need_dw2:
                # `#697` §3.1 FP32 dw fix
                dw2_dt = w2_dtype if w2_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                dw2_raw = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_dt)
                dw2_out = dw2_raw.to(dtype=w2_dtype) if dw2_raw.dtype != w2_dtype else dw2_raw
            del dy_col_t, sdy_col

            if need_dh:
                _gluon_nv4 = _get_nvfp4_gluon_sm103() if (delayed and use_gluon_bwd) else None
                M_pad_dy = int(dy_row.shape[0])
                K_dy = int(dy_row.shape[1]) * 2
                N_ff_w2 = int(w2_col_t.shape[0])
                if (
                    _gluon_nv4 is not None
                    and amax_ring is not None
                    and _gluon_nv4._can_use_gluon_nvfp4_mlp(M_pad_dy, K_dy, N_ff_w2, amax_ring, SITE_DH)
                ):
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _gluon_nv4.nvfp4_gluon_da_drelu2_quant_bwd(
                        dy_row, sdy_row, sdy_g, w2_col_t, sw2_col, sw2_g, h_pre_pad, amax_ring,
                        M=M, headroom=float(headrooms[SITE_DH]),
                        use_rht=use_rht, use_sr=use_bwd_sr,
                        need_row=need_norm_bwd, need_col=need_dw1, track_next_amax=True,
                    )
                    del dy_row, sdy_row
                else:
                    da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                    del dy_row, sdy_row
                    da = da_pad.narrow(0, 0, M) if da_pad.shape[0] != M else da_pad
                    h_pre = h_pre_pad.narrow(0, 0, M) if h_pre_pad.shape[0] != M else h_pre_pad
                    if h_pre.dtype == torch.float8_e4m3fn:
                        h_pre = h_pre.to(dtype=da.dtype)

                    if delayed:
                        assert amax_ring is not None
                        dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_single_load_delayed_v1(
                            h_pre, da, amax_ring, SITE_DH, float(headrooms[SITE_DH]), 2,
                            use_rht, use_bwd_sr, True, 0, need_norm_bwd, need_dw1, False,
                            advance_sr_seed=False,
                        )
                    else:
                        dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _nvfp4_quant_dual_auto_sr_v1(
                            h_pre, da, 2, use_rht, use_bwd_sr, need_norm_bwd, need_dw1
                        )
                    del da, da_pad
                if need_dw1:
                    dw1_dt = w1_dtype if w1_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                    dw1_raw = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g, output_dtype=dw1_dt)
                    dw1_out = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw
                del dh_col_t, sdh_col

                if need_norm_bwd:
                    dh2_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    dh2 = dh2_pad.narrow(0, 0, M) if dh2_pad.shape[0] != M else dh2_pad
                    has_gx = grad_x_sum is not None
                    gx_arg = (
                        (grad_x_sum.to(dtype=dh2.dtype) if grad_x_sum.dtype != dh2.dtype else grad_x_sum).contiguous()
                        if has_gx
                        else dh2
                    )
                    dx_sum, dnw_raw = _rmsnorm_bwd_multi_v1(
                        x_sum, nw, dh2, dh2, dh2, dh2, gx_arg, rstd,
                        False, False, False, has_gx,
                    )
                    del dh2, dh2_pad
                    if need_dx:
                        dx_out = dx_sum.to(dtype=x_dtype) if dx_sum.dtype != x_dtype else dx_sum
                    if need_dres:
                        dres_out = dx_sum.to(dtype=res_dtype) if dx_sum.dtype != res_dtype else dx_sum
                    if need_dnw:
                        dnw_out = dnw_raw.to(dtype=nw_dtype) if dnw_raw.dtype != nw_dtype else dnw_raw

        return (dx_out, dres_out, dnw_out, dw1_out, dw2_out) + (None,) * 13


def nvfp4_relu2_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_gluon_fwd: bool = False,
    use_gluon_bwd: bool = False,
    save_hpre_fp8: bool = False,
    amax_ring: torch.Tensor | None = None,
    headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS,
) -> torch.Tensor:
    """Functional Blackwell `NVFP4` `w2(relu^2(w1(x)))` supporting arbitrary leading dims & optional `amax_ring`."""
    if len(headrooms) < NVFP4_RING_NUM_SITES:
        raise ValueError(f"Expected at least {NVFP4_RING_NUM_SITES} headrooms, got {len(headrooms)}")
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.numel() // K
    # Capture `requires_grad` BEFORE `.to()` / `.contiguous()` (under reentrant checkpoint pass-1 `no_grad`,
    # `.contiguous()` on a noncontiguous trainable tensor creates a fresh tensor with `requires_grad=False`!).
    grad_en = _is_effective_grad_enabled()
    need_dx = bool(grad_en and x.requires_grad)
    need_dw1 = bool(grad_en and w1.requires_grad)
    need_dw2 = bool(grad_en and w2.requires_grad)
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    x_2d = x_in.reshape(M, K).contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    y_2d = _NVFP4ReLU2MLPFn.apply(
        x_2d, w1c, w2c,
        amax_ring,
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_gluon_fwd),
        bool(use_gluon_bwd),
        bool(save_hpre_fp8),
        tuple(float(h) for h in headrooms),
        need_dx,
        need_dw1,
        need_dw2,
    )
    return y_2d.view(*orig_shape[:-1], w2c.shape[0])


def fused_add_rmsnorm_nvfp4_relu2_mlp(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    eps: float = 1e-6,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_gluon_fwd: bool = False,
    use_gluon_bwd: bool = True,
    save_hpre_fp8: bool = False,
    amax_ring: torch.Tensor | None = None,
    headrooms: tuple[float, ...] = DEFAULT_SITE_HEADROOMS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional fused `(Add+RMSNorm) + NVFP4 ReLU^2 MLP` returning `(x_sum, mlp_out)`."""
    if len(headrooms) < NVFP4_RING_NUM_SITES:
        raise ValueError(f"Expected at least {NVFP4_RING_NUM_SITES} headrooms, got {len(headrooms)}")
    orig_shape = x.shape
    D = orig_shape[-1]
    M = x.numel() // D
    grad_en = _is_effective_grad_enabled()
    need_dx = bool(grad_en and x.requires_grad)
    need_dres = bool(grad_en and residual.requires_grad)
    need_dnw = bool(grad_en and norm_weight.requires_grad)
    need_dw1 = bool(grad_en and w1.requires_grad)
    need_dw2 = bool(grad_en and w2.requires_grad)
    target_dtype = _resolve_cuda_compute_dtype(x)
    x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
    r_in = residual.to(dtype=x_in.dtype) if residual.dtype != x_in.dtype else residual
    x_2d = x_in.reshape(M, D).contiguous()
    r_2d = r_in.reshape(M, D).contiguous()
    nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    w1c = w1 if w1.is_contiguous() else w1.contiguous()
    w2c = w2 if w2.is_contiguous() else w2.contiguous()
    x_sum_2d, mlp_2d = _FusedAddRMSNormNVFP4ReLU2MLPFn.apply(
        x_2d, r_2d, nwc, w1c, w2c,
        amax_ring,
        float(eps),
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_gluon_fwd),
        bool(use_gluon_bwd),
        bool(save_hpre_fp8),
        tuple(float(h) for h in headrooms),
        need_dx,
        need_dres,
        need_dnw,
        need_dw1,
        need_dw2,
    )
    return x_sum_2d.view(orig_shape), mlp_2d.view(*orig_shape[:-1], w2c.shape[0])


# =============================================================================
# 5. Zero-Subclass Eligibility Guards & Runtime Configuration API
# =============================================================================


def _nvfp4_mlp_common_eligible(mlp: nn.Module, x: torch.Tensor, M: int | None = None) -> bool:
    if (
        not _HAS_TRITON
        or not getattr(mlp, "_nvfp4_enabled", False)
        or not getattr(mlp, "_nvfp4_active", False)
        or not mlp.training
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float32)
        or not _is_blackwell_cuda(x.device)
        or getattr(mlp, "w3", None) is not None
    ):
        return False
    w1 = getattr(mlp, "w1", None)
    w2 = getattr(mlp, "w2", None)
    if not isinstance(w1, FP8Linear) or not isinstance(w2, FP8Linear):
        return False
    if not (w1.fp8_enabled and w2.fp8_enabled):
        return False
    if w1.bias is not None or w2.bias is not None:
        return False
    K = int(w1.in_features)
    H = int(w1.out_features)
    if K % 64 != 0 or H % 64 != 0 or int(w2.out_features) != K or int(w2.in_features) != H:
        return False
    min_dim = int(getattr(mlp, "_nvfp4_min_dim", 512))
    if min(K, H) < min_dim:
        return False
    if has_module_hooks(mlp) or has_module_hooks(w1) or has_module_hooks(w2):
        return False
    m_rows = int(x.numel() // max(int(x.shape[-1]), 1)) if M is None else int(M)
    min_m = max(int(getattr(mlp, "_nvfp4_min_m", 10000)), int(w1.fp8_cfg.min_m))
    return m_rows >= min_m


def can_use_nvfp4_relu2_mlp(mlp: nn.Module, x: torch.Tensor, M: int | None = None) -> bool:
    """Single-source-of-truth eligibility check for standalone `nvfp4_relu2_mlp`."""
    return _nvfp4_mlp_common_eligible(mlp, x, M=M)


def can_use_fused_add_rmsnorm_nvfp4_mlp(
    norm2: nn.Module,
    mlp: nn.Module,
    x: torch.Tensor,
    M: int | None = None,
) -> bool:
    """Single-source-of-truth eligibility check for fused `(Add+RMSNorm) + NVFP4 ReLU^2 MLP`."""
    if not _nvfp4_mlp_common_eligible(mlp, x, M=M):
        return False
    if has_module_hooks(norm2) or not hasattr(norm2, "weight") or norm2.weight is None:
        return False
    D = int(x.shape[-1])
    if D > 4096 or D % 64 != 0:
        return False
    return True


def can_use_nvfp4_swiglu_mlp(shared_mlp: nn.Module, x: torch.Tensor, M: int | None = None) -> bool:
    """Single-source-of-truth eligibility check for NVFP4 `VideoGroupedMoE.shared` (`SwiGLUMLP`)."""
    if (
        not _HAS_TRITON
        or not getattr(shared_mlp, "_nvfp4_enabled", False)
        or not getattr(shared_mlp, "_nvfp4_active", False)
        or not shared_mlp.training
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float32)
        or not _is_blackwell_cuda(x.device)
    ):
        return False
    fc1 = getattr(shared_mlp, "fc1", None)
    fc2 = getattr(shared_mlp, "fc2", None)
    if not isinstance(fc1, FP8Linear) or not isinstance(fc2, FP8Linear):
        return False
    if not (fc1.fp8_enabled and fc2.fp8_enabled):
        return False
    if fc1.bias is not None or fc2.bias is not None:
        return False
    K = int(fc1.in_features)
    two_f = int(fc1.out_features)
    F_dim = int(fc2.in_features)
    if two_f != 2 * F_dim or int(fc2.out_features) != K:
        return False
    if K % 64 != 0 or F_dim % 64 != 0 or two_f % 64 != 0:
        return False
    min_dim = int(getattr(shared_mlp, "_nvfp4_min_dim", 512))
    if min(K, F_dim) < min_dim:
        return False
    if has_module_hooks(shared_mlp) or has_module_hooks(fc1) or has_module_hooks(fc2):
        return False
    m_rows = int(x.numel() // max(int(x.shape[-1]), 1)) if M is None else int(M)
    min_m = max(int(getattr(shared_mlp, "_nvfp4_min_m", 10000)), int(fc1.fp8_cfg.min_m))
    return m_rows >= min_m


def can_use_nvfp4_gmoe_proj_merge(gmoe_mod: nn.Module, x: torch.Tensor, M: int | None = None) -> bool:
    """Single-source-of-truth eligibility check for opt-in NVFP4 `VideoGroupedMoE.{proj, merge}`."""
    if (
        not _HAS_TRITON
        or not getattr(gmoe_mod, "_nvfp4_enabled", False)
        or not getattr(gmoe_mod, "_nvfp4_active", False)
        or not gmoe_mod.training
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float32)
        or not _is_blackwell_cuda(x.device)
    ):
        return False
    proj = getattr(gmoe_mod, "proj", None)
    merge = getattr(gmoe_mod, "merge", None)
    if not isinstance(proj, FP8Linear) or not isinstance(merge, FP8Linear):
        return False
    if not (proj.fp8_enabled and merge.fp8_enabled):
        return False
    if proj.bias is not None or merge.bias is not None:
        return False
    D = int(proj.in_features)
    if (
        int(proj.out_features) != D
        or int(merge.in_features) != D
        or int(merge.out_features) != D
        or D % 64 != 0
    ):
        return False
    min_dim = int(getattr(gmoe_mod, "_nvfp4_min_dim", 512))
    if D < min_dim:
        return False
    if has_module_hooks(gmoe_mod) or has_module_hooks(proj) or has_module_hooks(merge):
        return False
    m_rows = int(x.numel() // max(int(x.shape[-1]), 1)) if M is None else int(M)
    min_m = max(int(getattr(gmoe_mod, "_nvfp4_min_m", 10000)), int(proj.fp8_cfg.min_m))
    return m_rows >= min_m


def enable_nvfp4_mlp(
    model: nn.Module,
    *,
    skip_last_n_blocks: int = 1,
    min_m: int = 10000,
    min_dim: int = 512,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_gluon_fwd: bool | None = None,
    use_gluon_bwd: bool = True,
    save_hpre_fp8: bool | None = None,
    include_gmoe_shared: bool = True,
    include_gmoe_proj_merge: bool = False,
) -> dict[str, Any]:
    """Enable native zero-subclass Blackwell `NVFP4` MLPs on `blocks[0 .. n_layers - skip_last_n_blocks - 1]`.

    Keeps `block[n_layers - 1]` (last block), all mixers (`wq/wk/wv/wo`), and `M < min_m` (`256^2`)
    in MXFP8, preserves 100% of `nn.Parameter` IDs / `FP8Linear` classes / `state_dict` keys
    (attaching `_nvfp4_amax_ring` as a non-persistent `[8, 6]` `int32` buffer), and pre-warms
    constant 2-entry RHT caches on the model device so eval has zero dynamic cache growth.

    On hybrid GMoE models (e.g. H2-K4 `[5,7]` or H4-K4 `[4,5,6,7]`), also enables NVFP4 on
    `VideoGroupedMoE.shared` (`SwiGLUMLP`, 42.7% of MoE FLOPs!) on `idx < cutoff` when
    `include_gmoe_shared=True` (and optionally `proj`/`merge` when `include_gmoe_proj_merge=True`).
    """
    raw = getattr(model, "_orig_mod", model)
    if hasattr(raw, "module") and isinstance(raw.module, nn.Module):
        raw = getattr(raw.module, "_orig_mod", raw.module)
    raw_cfg = getattr(raw, "config", None)
    eff_gluon_fwd = (
        bool(getattr(raw_cfg, "use_gluon_nvfp4_fwd", False)) if use_gluon_fwd is None else bool(use_gluon_fwd)
    )
    eff_save_hpre_fp8 = (
        bool(getattr(raw_cfg, "nvfp4_save_hpre_fp8", False)) if save_hpre_fp8 is None else bool(save_hpre_fp8)
    )

    blocks = getattr(raw, "blocks", None)
    enabled_indices: list[int] = []
    enabled_gmoe_shared_indices: list[int] = []
    enabled_gmoe_proj_merge_indices: list[int] = []
    skipped_indices: list[int] = []
    dev: torch.device | None = None

    if blocks is not None and isinstance(blocks, nn.ModuleList):
        n_blocks = len(blocks)
        cutoff = max(0, n_blocks - max(0, int(skip_last_n_blocks)))
        for idx, blk in enumerate(blocks):
            orig_blk = getattr(blk, "_orig_mod", blk)
            mlp = getattr(orig_blk, "mlp", None)
            if mlp is None:
                skipped_indices.append(idx)
                continue
            # Handle VideoGroupedMoE blocks (shared SwiGLUMLP + optional proj/merge)
            is_gmoe = type(mlp).__name__ == "VideoGroupedMoE" or (
                hasattr(mlp, "shared") and hasattr(mlp, "experts") and hasattr(mlp, "proj")
            )
            if is_gmoe:
                shared = getattr(mlp, "shared", None)
                fc1 = getattr(shared, "fc1", None) if shared is not None else None
                fc2 = getattr(shared, "fc2", None) if shared is not None else None
                if dev is None and isinstance(fc1, nn.Linear) and hasattr(fc1, "weight"):
                    dev = fc1.weight.device
                any_enabled = False
                if (
                    include_gmoe_shared
                    and idx < cutoff
                    and shared is not None
                    and isinstance(fc1, FP8Linear)
                    and isinstance(fc2, FP8Linear)
                ):
                    sh_dev = fc1.weight.device
                    shared._nvfp4_enabled = True
                    shared._nvfp4_active = True
                    shared._nvfp4_min_m = int(min_m)
                    shared._nvfp4_min_dim = int(min_dim)
                    shared._nvfp4_use_rht = bool(use_rht)
                    shared._nvfp4_use_bwd_sr = bool(use_bwd_sr)
                    shared.register_buffer("_nvfp4_amax_ring", create_nvfp4_amax_ring(sh_dev), persistent=False)
                    enabled_gmoe_shared_indices.append(idx)
                    any_enabled = True
                elif shared is not None:
                    shared._nvfp4_enabled = False
                    shared._nvfp4_active = False

                proj = getattr(mlp, "proj", None)
                merge = getattr(mlp, "merge", None)
                if (
                    include_gmoe_proj_merge
                    and idx < cutoff
                    and isinstance(proj, FP8Linear)
                    and isinstance(merge, FP8Linear)
                ):
                    pm_dev = proj.weight.device
                    mlp._nvfp4_enabled = True
                    mlp._nvfp4_active = True
                    mlp._nvfp4_min_m = int(min_m)
                    mlp._nvfp4_min_dim = int(min_dim)
                    mlp._nvfp4_use_rht = bool(use_rht)
                    mlp._nvfp4_use_bwd_sr = bool(use_bwd_sr)
                    mlp.register_buffer("_nvfp4_amax_ring", create_nvfp4_amax_ring(pm_dev), persistent=False)
                    enabled_gmoe_proj_merge_indices.append(idx)
                    any_enabled = True
                else:
                    mlp._nvfp4_enabled = False
                    mlp._nvfp4_active = False

                if any_enabled:
                    enabled_indices.append(idx)
                else:
                    skipped_indices.append(idx)
                continue

            if getattr(mlp, "w3", None) is not None:
                skipped_indices.append(idx)
                continue
            w1 = getattr(mlp, "w1", None)
            w2 = getattr(mlp, "w2", None)
            if dev is None and w1 is not None and hasattr(w1, "weight"):
                dev = w1.weight.device
            if idx < cutoff and isinstance(w1, FP8Linear) and isinstance(w2, FP8Linear):
                mlp_dev = w1.weight.device
                blk_gfwd = bool(getattr(mlp, "_nvfp4_use_gluon_fwd", eff_gluon_fwd)) if use_gluon_fwd is None else bool(use_gluon_fwd)
                blk_hfp8 = bool(getattr(mlp, "_nvfp4_save_hpre_fp8", eff_save_hpre_fp8)) if save_hpre_fp8 is None else bool(save_hpre_fp8)
                mlp._nvfp4_enabled = True
                mlp._nvfp4_active = True
                mlp._nvfp4_min_m = int(min_m)
                mlp._nvfp4_min_dim = int(min_dim)
                mlp._nvfp4_use_rht = bool(use_rht)
                mlp._nvfp4_use_bwd_sr = bool(use_bwd_sr)
                mlp._nvfp4_use_gluon_fwd = blk_gfwd
                mlp._nvfp4_use_gluon_bwd = bool(use_gluon_bwd)
                mlp._nvfp4_save_hpre_fp8 = blk_hfp8
                eff_gluon_fwd = eff_gluon_fwd or blk_gfwd
                eff_save_hpre_fp8 = eff_save_hpre_fp8 or blk_hfp8
                mlp.register_buffer("_nvfp4_amax_ring", create_nvfp4_amax_ring(mlp_dev), persistent=False)
                enabled_indices.append(idx)
            else:
                mlp._nvfp4_enabled = False
                mlp._nvfp4_active = False
                skipped_indices.append(idx)
    else:
        seen: set[int] = set()
        for mod in raw.modules():
            orig = getattr(mod, "_orig_mod", mod)
            if id(orig) in seen:
                continue
            if hasattr(orig, "w1") and hasattr(orig, "w2") and getattr(orig, "w3", None) is None:
                if isinstance(orig.w1, FP8Linear) and isinstance(orig.w2, FP8Linear):
                    seen.add(id(orig))
                    mlp_dev = orig.w1.weight.device
                    if dev is None:
                        dev = mlp_dev
                    blk_gfwd = bool(getattr(orig, "_nvfp4_use_gluon_fwd", eff_gluon_fwd)) if use_gluon_fwd is None else bool(use_gluon_fwd)
                    blk_hfp8 = bool(getattr(orig, "_nvfp4_save_hpre_fp8", eff_save_hpre_fp8)) if save_hpre_fp8 is None else bool(save_hpre_fp8)
                    orig._nvfp4_enabled = True
                    orig._nvfp4_active = True
                    orig._nvfp4_min_m = int(min_m)
                    orig._nvfp4_min_dim = int(min_dim)
                    orig._nvfp4_use_rht = bool(use_rht)
                    orig._nvfp4_use_bwd_sr = bool(use_bwd_sr)
                    orig._nvfp4_use_gluon_fwd = blk_gfwd
                    orig._nvfp4_use_gluon_bwd = bool(use_gluon_bwd)
                    orig._nvfp4_save_hpre_fp8 = blk_hfp8
                    eff_gluon_fwd = eff_gluon_fwd or blk_gfwd
                    eff_save_hpre_fp8 = eff_save_hpre_fp8 or blk_hfp8
                    orig.register_buffer("_nvfp4_amax_ring", create_nvfp4_amax_ring(mlp_dev), persistent=False)
                    enabled_indices.append(len(enabled_indices))

    if dev is not None and dev.type == "cuda" and use_rht:
        get_rht16_matrix(dev)
        get_rht64_block_diag_bf16(dev)

    return {
        "enabled": len(enabled_indices),
        "enabled_blocks": enabled_indices,
        "enabled_gmoe_shared_blocks": enabled_gmoe_shared_indices,
        "enabled_gmoe_proj_merge_blocks": enabled_gmoe_proj_merge_indices,
        "skipped_blocks": skipped_indices,
        "min_m": int(min_m),
        "use_rht": bool(use_rht),
        "use_bwd_sr": bool(use_bwd_sr),
        "use_gluon_fwd": bool(eff_gluon_fwd),
        "use_gluon_bwd": bool(use_gluon_bwd),
        "save_hpre_fp8": bool(eff_save_hpre_fp8),
    }


def set_nvfp4_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle `_nvfp4_active` (MLPs) and `_nvfp4_qkv_active` (QKV+O blocks) across `model` (`0` class mutations, `0` recompiles).

    When re-enabling (`enabled=True`), automatically resets BOTH `_nvfp4_amax_ring` (MLP) and
    `_nvfp4_qkv_amax_ring` (QKV+O) buffers so the next training step re-seeds exact post-RHT amaxes cleanly.
    """
    flag = bool(enabled)
    count = 0
    seen_mlp: set[int] = set()
    seen_qkv: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        oid = id(orig)
        if getattr(orig, "_nvfp4_enabled", False) and oid not in seen_mlp:
            seen_mlp.add(oid)
            orig._nvfp4_active = flag
            count += 1
        if getattr(orig, "_nvfp4_qkv_enabled", False) and oid not in seen_qkv:
            seen_qkv.add(oid)
            orig._nvfp4_qkv_active = flag
            count += 1
    if flag:
        reset_nvfp4_amax_rings(model)
    return count


__all__ = [
    "DEFAULT_SITE_HEADROOMS",
    "NVFP4_E2M1_MAX",
    "NVFP4_MAX_PRODUCT",
    "NVFP4_RING_NUM_SITES",
    "NVFP4_RING_SLOTS",
    "NVFP4_SCALE_E4M3_MAX",
    "SITE_A",
    "SITE_DH",
    "SITE_DY",
    "SITE_W1",
    "SITE_W2",
    "SITE_X",
    "_HAS_TRITON",
    "_fused_rmsnorm_nvfp4_quant_v1",
    "_fused_rmsnorm_nvfp4_w6_v1",
    "_nvfp4_quant_dual_auto_sr_v1",
    "_nvfp4_quant_dual_v1",
    "_nvfp4_rotate_amax_ring_v1",
    "_nvfp4_scaled_mm_fast",
    "_nvfp4_single_load_delayed_v1",
    "can_use_fused_add_rmsnorm_nvfp4_mlp",
    "can_use_nvfp4_gmoe_proj_merge",
    "can_use_nvfp4_relu2_mlp",
    "can_use_nvfp4_swiglu_mlp",
    "create_nvfp4_amax_ring",
    "dequantize_nvfp4_reference",
    "enable_nvfp4_mlp",
    "fused_add_rmsnorm_nvfp4_quant",
    "fused_add_rmsnorm_nvfp4_relu2_mlp",
    "get_rht16_matrix",
    "get_rht64_block_diag_bf16",
    "is_nvfp4_available",
    "mark_nvfp4_amax_ring_seeded",
    "nvfp4_relu2_mlp",
    "nvfp4_single_load_quant_delayed",
    "reset_nvfp4_amax_ring",
    "reset_nvfp4_amax_rings",
    "seed_nvfp4_sr_rank",
    "set_nvfp4_enabled",
]
