"""W1 (M3 / Item #5): Selective Native Blackwell `NVFP4` (`torch.float4_e2m1fn_x2` + `BlockWise1x16`)
MLPs for `blocks[0..6]` (`w1`, `w2`) with 16x16 Hadamard RHT & Backward Stochastic Rounding.

Implements NVIDIA's lossless NVFP4 training recipe (`arXiv:2509.25149`) + Quartet (`arXiv:2505.14669`)
using 100% zero-dependency native PyTorch 2.15 + Triton 3.9:
  1. **2-Level Microscaling (`[BlockWise1x16, TensorWise]`):** `float8_e4m3fn` per-16 block scales
     in hardware `SWIZZLE_32_4_4` layout + scalar FP32 global scale `amax / (6.0 * 448.0)` providing
     full FP32 dynamic range with zero scale overflow.
  2. **16x16 Orthogonal Random Hadamard Transform (`RHT`):** 4-stage in-register Walsh-Hadamard
     butterfly + deterministic Rademacher sign pattern applied along the contraction axis of BOTH
     operands (`(A Q)(B Q)^T == A B^T` identically!), spreading heavy-tailed `ReLU^2` outliers
     across all 16 elements of each E2M1 group (+4 to +8 dB quantization SNR!).
  3. **Unbiased Backward Stochastic Rounding (`SR`):** Philox PRNG (`tl.rand`) stochastic rounding
     strictly on backward gradients (`dY`, `da`, `dh_pre`), guaranteeing `E[Q_SR(g)] == g` unbiased
     gradient expectation while keeping forward activations & weights deterministic RTN-even!
  4. **Surgical Scope & BF16 Cooldown:** Patches strictly `blocks[0 .. n_layers-2]` (`blocks[0..6]`
     on 8-layer `corrgdn2_v2_2048_l8`), keeping `block 7`, all `wq/wk/wv/wo` mixers, stems, corr,
     and decoder in MXFP8/BF16, and cleanly falling back to BF16 during the final 10% cooldown via
     `set_fp8_enabled(model, False)` or `set_nvfp4_enabled(model, False)` (`nvfp4_active=False`).

Blackwell (`sm_103`) guardrails enforced:
  - Fixed `128x64` tiling (live FP32 working set <= 32 KB, SMEM << 99 KB).
  - Selective `AutocastCUDA` dispatch + exact non-aliasing `register_fake` on every `custom_op`.
  - Preserves `w1`/`w2` as `FP8Linear(nn.Linear)` (`state_dict`, `partition_vos_model`, `NorMuon`,
    `PowerModelEMA` 100% intact, zero stale weight caching).
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import ctypes
import dis
import inspect
import opcode
import sys
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils import _python_dispatch as _torch_py_disp
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

from second_opt.model import _relu2
from second_opt.vos.fp8_linear import FP8Linear, _ceil_div, _pad_up
from second_opt.vos.models import VOSMLP

from .fused_relu2_mxfp8 import FusedReLU2MXFP8MLP, _has_module_hooks, fused_relu2_mxfp8_mlp
from .fused_rmsnorm_qkv_mxfp8 import (
    _finalize_oob_fake_out_m1,
    _find_oob_initialized_cuda_fake_m1,
    _has_oob_initialized_cuda_fake_m1,
    _make_oob_fake_out_m1,
    _prep_fake_grad_arg_m1,
    _split_autograd_proxy_m1,
)


def _resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """LowerPrecisionFp autocast guard: cast {fp16, bf16, fp32} to CUDA autocast dtype while preserving float64 (#1704-2)."""
    if x.is_cuda and torch.is_autocast_enabled("cuda") and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


@contextlib.contextmanager
def _no_autocast():
    """Disable both CUDA and CPU AMP autocast so BF16 `65536.0` weights and FP32 master ops never narrow to FP16 (#1672-5c)."""
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        yield


def _has_any_hooks(mod: nn.Module) -> bool:
    """Detect both module-local and global forward/backward hooks (#1672-6c)."""
    mod_ns = nn.modules.module
    return bool(
        _has_module_hooks(mod)
        or getattr(mod, "_full_backward_hooks", None)
        or getattr(mod, "_full_backward_pre_hooks", None)
        or getattr(mod_ns, "_global_forward_hooks", None)
        or getattr(mod_ns, "_global_forward_pre_hooks", None)
        or getattr(mod_ns, "_global_backward_hooks", None)
        or getattr(mod_ns, "_global_backward_pre_hooks", None)
    )


def _has_custom_linear(mod: nn.Module) -> bool:
    """Detect hooks or custom subclass/instance `forward` overrides on `w1`/`w2` (#1672-6c, #1733-6, #1790-5c)."""
    expected_fwd = FP8Linear.forward if isinstance(mod, FP8Linear) else (nn.Linear.forward if isinstance(mod, nn.Linear) else None)
    return bool(
        _has_any_hooks(mod)
        or ("forward" in mod.__dict__)
        or (expected_fwd is None)
        or (type(mod).forward is not expected_fwd)
    )


def _unwrap_known_wrapper(mod: nn.Module) -> nn.Module:
    """Unwrap recognized DDP/DataParallel/FSDP/`torch.compile` wrappers without touching user `.module`/`._orig_mod` children (#1672-6b)."""
    cur: nn.Module = mod
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        cls_mod = getattr(type(cur), "__module__", "")
        if type(cur).__name__ == "OptimizedModule" or "torch._dynamo" in cls_mod:
            orig = getattr(cur, "_orig_mod", None)
            if isinstance(orig, nn.Module) and orig is not cur:
                cur = orig
                continue
        if isinstance(cur, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
            cur = cur.module
            continue
        if "fully_shard" in cls_mod or type(cur).__name__ == "FullyShardedDataParallel":
            inner = getattr(cur, "_fsdp_wrapped_module", getattr(cur, "module", None))
            if isinstance(inner, nn.Module) and inner is not cur:
                cur = inner
                continue
        break
    return cur


def _iter_unique_unwrapped_modules(root: nn.Module):
    """Yield deduplicated unwrapped modules under `root` by `id()` without hashing `nn.Module` (#1672-6a, 6b)."""
    seen_raw: set[int] = set()
    seen_out: set[int] = set()
    queue = [_unwrap_known_wrapper(root)]
    while queue:
        raw = queue.pop(0)
        rid = id(raw)
        if rid in seen_raw:
            continue
        seen_raw.add(rid)
        u = _unwrap_known_wrapper(raw)
        uid = id(u)
        if uid not in seen_out:
            seen_out.add(uid)
            yield u
        for child in u._modules.values():
            if child is not None:
                queue.append(child)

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

# -----------------------------------------------------------------------------
# Walnut Guardrail #2 (bb0530a mirror): NVFP4 block scales use upstream's exact upward E4M3 ceiling
# (`second_opt.vos.nvfp4_mlp._e4m3_ceil` / `_ceil_e4m3_torch`), never an RTN `.to(float8_e4m3fn)` cast. RTN rounds
# the block scale DOWN up to 6.25% of the time so the block max lands above E2M1 6.0 and is clipped (biasing SR).
# Re-exported from upstream when present so the lab can never drift; identical local copies are the fallback.
# -----------------------------------------------------------------------------
try:
    from second_opt.vos.nvfp4_mlp import _ceil_e4m3_torch as _ceil_e4m3_torch  # noqa: PLC0414
except Exception:  # pragma: no cover - pre-bb0530a upstream

    def _ceil_e4m3_torch(t: torch.Tensor) -> torch.Tensor:
        """Bit-exact upward E4M3 ceiling of FP32 `t` in `[0, 448]` (mirror of upstream bb0530a)."""
        rn = t.to(torch.float8_e4m3fn)
        u8 = rn.view(torch.uint8)
        up = (rn.float() < t) & (u8 < 0x7E)
        return torch.where(up, u8 + 1, u8).to(torch.uint8).view(torch.float8_e4m3fn)


if _HAS_TRITON:
    try:
        from second_opt.vos.nvfp4_mlp import _e4m3_ceil as _e4m3_ceil  # noqa: PLC0414
    except Exception:  # pragma: no cover - pre-bb0530a upstream

        @triton.jit
        def _e4m3_ceil(t):
            """Bit-exact upward E4M3 ceiling of FP32 `t` in `[0, 448]` -> `float8e4nv` (mirror of upstream)."""
            sb_rn = t.to(tl.float8e4nv)
            sb_u8 = tl.cast(sb_rn, tl.uint8, bitcast=True)
            up = (sb_rn.to(tl.float32) < t) & (sb_u8 < 0x7E)
            return tl.cast(tl.where(up, sb_u8 + 1, sb_u8).to(tl.uint8), tl.float8e4nv, bitcast=True)

# -----------------------------------------------------------------------------
# Walnut Guardrail #2 (bb0530a mirror, CroissAttn Gap #1): forward-saved COL operands (consumed only by the backward
# dW/dX GEMMs) use SR with a fresh seed whenever `use_bwd_sr`; ROW operands (forward GEMMs) stay RTN. The gate is
# upstream's own `_fwd_col_sr` so `second_opt.vos.nvfp4_mlp.set_nvfp4_fwd_col_sr(False)` and
# `SECOND_OPT_NVFP4_FWD_COL_SR=0` are a single kill switch for upstream natives AND these lab paths.
# -----------------------------------------------------------------------------
try:
    import second_opt.vos.nvfp4_mlp as _up_nv4m
except Exception:  # pragma: no cover - upstream unavailable
    _up_nv4m = None  # type: ignore[assignment]

if _up_nv4m is not None and callable(getattr(_up_nv4m, "_fwd_col_sr", None)):
    from second_opt.vos.nvfp4_mlp import _fwd_col_sr as _fwd_col_sr  # noqa: PLC0414
    from second_opt.vos.nvfp4_mlp import set_nvfp4_fwd_col_sr as set_nvfp4_fwd_col_sr  # noqa: PLC0414
else:  # pragma: no cover - pre-bb0530a upstream
    import os as _os

    _NVFP4_FWD_COL_SR = _os.environ.get("SECOND_OPT_NVFP4_FWD_COL_SR", "1") != "0"

    def set_nvfp4_fwd_col_sr(enabled: bool) -> bool:
        """Enable/disable SR on forward-saved NVFP4 col operands; returns the previous setting."""
        global _NVFP4_FWD_COL_SR
        prev = _NVFP4_FWD_COL_SR
        _NVFP4_FWD_COL_SR = bool(enabled)
        return prev

    def _fwd_col_sr(use_bwd_sr: bool) -> bool:
        return bool(use_bwd_sr) and _NVFP4_FWD_COL_SR


_RE_CKPT_CLS: Any = getattr(torch.utils.checkpoint, "CheckpointFunction", None)
_RE_CKPT_FWD_CODE: Any = getattr(getattr(_RE_CKPT_CLS, "forward", None), "__code__", None)
_RE_CKPT_BWD_CODE: Any = getattr(getattr(_RE_CKPT_CLS, "backward", None), "__code__", None)


def _reentrant_bwd_frame_is_recomputing(f: Any) -> bool:
    """True only while `CheckpointFunction.backward` is still inside `ctx.run_function(...)` Pass-2 recompute,
    and False once `outputs` is bound and `torch.autograd.backward(...)` begins (#1736-3)."""
    loc = f.f_locals
    return ("outputs" not in loc) and ("outputs_with_grad" not in loc)


def _in_reentrant_ckpt_pass1_lab() -> bool:
    """True when inside `CheckpointFunction.forward` (`use_reentrant=True`) whose inputs require backward (#1680-2)."""
    if torch.compiler.is_compiling() or _RE_CKPT_FWD_CODE is None:
        return False
    f = sys._getframe(1)
    while f is not None:
        co = f.f_code
        if co is _RE_CKPT_BWD_CODE and _reentrant_bwd_frame_is_recomputing(f):
            return False
        if co is _RE_CKPT_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())):
                return True
        f = f.f_back
    return False


def _is_checkpoint_recomputing_lab() -> bool:
    if torch.compiler.is_compiling():
        return False
    if _RE_CKPT_BWD_CODE is not None:
        f = sys._getframe(1)
        while f is not None:
            if f.f_code is _RE_CKPT_BWD_CODE and _reentrant_bwd_frame_is_recomputing(f):
                return True
            f = f.f_back
    fn = getattr(_up_nv4m, "_is_checkpoint_recomputing", None)
    if callable(fn):
        return bool(fn())
    fn = getattr(getattr(torch.utils, "checkpoint", None), "_is_recomputing", None)
    if callable(fn):
        return bool(fn())
    get_tid = getattr(torch._C, "_current_graph_task_id", None)
    if not callable(get_tid) or int(get_tid()) < 0:
        return False
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    if callable(top_fn):
        hooks = top_fn(False)
        if hooks is not None and getattr(hooks[0], "_checkpoint_internal", False):
            return True
    return False


# Per-`_CheckpointFrame` / `CheckpointFunctionBackward` FIFO replay of forward SR seeds (and captured GPU seed snapshots)
# so `torch.utils.checkpoint.checkpoint(..., use_reentrant=False | True)` (flat or arbitrarily nested) never redraws
# seeds or collides on shared weights (#1680-2).
_LAB_CKPT_SR_REPLAY: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
_CKPT_IMPL_CODE: Any = getattr(getattr(torch.utils.checkpoint, "_checkpoint_impl", None), "__code__", None)
_CKPT_MOD_FILE: str = getattr(_CKPT_IMPL_CODE, "co_filename", "")
_SAC_CACHING_CLS: Any = getattr(torch.utils.checkpoint, "_CachingTorchDispatchMode", None)
_SAC_CACHED_CLS: Any = getattr(torch.utils.checkpoint, "_CachedTorchDispatchMode", None)
_SAC_CACHING_CODE: Any = (
    getattr(inspect.unwrap(_SAC_CACHING_CLS.__torch_dispatch__), "__code__", None)
    if _SAC_CACHING_CLS is not None and hasattr(_SAC_CACHING_CLS, "__torch_dispatch__")
    else None
)
_SAC_CACHED_CODE: Any = (
    getattr(inspect.unwrap(_SAC_CACHED_CLS.__torch_dispatch__), "__code__", None)
    if _SAC_CACHED_CLS is not None and hasattr(_SAC_CACHED_CLS, "__torch_dispatch__")
    else None
)
_SAC_STORAGE_KEY_FN: Any = getattr(torch.utils.checkpoint, "_sac_storage_key", None)
_GET_DISP_MODE_STACK_LAB: Any = getattr(_torch_py_disp, "_get_current_dispatch_mode_stack", None)
_SAC_RECOMPUTE_LAB: Any = getattr(torch.utils.checkpoint, "_RECOMPUTE", None)
_SAC_CONSUMED_LAB: Any = getattr(torch.utils.checkpoint, "_CONSUMED", None)
_OP_BEFORE_WITH_LAB: int = opcode.opmap.get("BEFORE_WITH", -1)
_SacGuardTupleLab = tuple[tuple[Any, Any, int], ...]


def _all_sac_guards_recompute_lab(guards: _SacGuardTupleLab) -> bool:
    if not guards or _SAC_RECOMPUTE_LAB is None:
        return True
    for st_j, sk_j, idx_j in guards:
        fs = st_j.get(sk_j) if isinstance(st_j, dict) else None
        if fs is not None and idx_j in fs:
            ent = fs[idx_j]
            if _SAC_CONSUMED_LAB is not None:
                if ent is _SAC_CONSUMED_LAB:
                    return False
            elif ent is not _SAC_RECOMPUTE_LAB:
                return False
    return True


def _extract_sac_mode_sids_lab(
    obj: Any,
    out_sids: set[int],
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> None:
    if (
        obj is None
        or _depth > 4
        or isinstance(obj, weakref.ProxyTypes)
        or inspect.ismodule(obj)
        or inspect.isroutine(obj)
        or isinstance(obj, (torch.Tensor, type, int, float, str, bytes, bool))
    ):
        return
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return
    _seen.add(oid)
    if (_SAC_CACHING_CLS is not None and isinstance(obj, _SAC_CACHING_CLS)) or (
        _SAC_CACHED_CLS is not None and isinstance(obj, _SAC_CACHED_CLS)
    ):
        st = inspect.getattr_static(obj, "storage", None)
        if st is not None:
            out_sids.add(id(st))
        return
    if isinstance(obj, (tuple, list, set, frozenset)):
        for it in obj:
            _extract_sac_mode_sids_lab(it, out_sids, _seen, _depth + 1)
        return
    if isinstance(obj, dict):
        for it in obj.values():
            _extract_sac_mode_sids_lab(it, out_sids, _seen, _depth + 1)
        return
    if isinstance(obj, contextlib.ExitStack):
        cbs = getattr(obj, "_exit_callbacks", None)
        if cbs is not None:
            for entry in list(cbs):
                cb = entry[1] if (isinstance(entry, tuple) and len(entry) >= 2) else entry
                _extract_sac_mode_sids_lab(getattr(cb, "__self__", cb), out_sids, _seen, _depth + 1)
        return
    gen = inspect.getattr_static(obj, "gen", None)
    gf = gen.gi_frame if inspect.isgenerator(gen) else None
    if gf is not None:
        for lv in gf.f_locals.values():
            _extract_sac_mode_sids_lab(lv, out_sids, _seen, _depth + 1)
        return
    cls_o = type(obj)
    if (
        not issubclass(cls_o, nn.Module)
        and inspect.getattr_static(cls_o, "__enter__", None) is not None
        and inspect.getattr_static(cls_o, "__exit__", None) is not None
    ):
        try:
            d = object.__getattribute__(obj, "__dict__")
        except Exception:
            d = None
        if isinstance(d, dict):
            for lv in d.values():
                _extract_sac_mode_sids_lab(lv, out_sids, _seen, _depth + 1)
        for base_c in cls_o.__mro__:
            sl = getattr(base_c, "__slots__", ())
            if isinstance(sl, str):
                sl = (sl,)
            for s_nm in sl:
                if s_nm not in ("__dict__", "__weakref__"):
                    try:
                        sv = object.__getattribute__(obj, s_nm)
                    except Exception:
                        continue
                    _extract_sac_mode_sids_lab(sv, out_sids, _seen, _depth + 1)


def _is_internal_sac_stack_frame_lab(f: Any) -> bool:
    co = f.f_code
    if co.co_name == "__torch_dispatch__":
        return True
    f_glob = f.f_globals
    if isinstance(f_glob, dict) and f_glob.get("__package__") == "gb300_speedup_lab.fp8_trunk":
        return True
    fn_norm = co.co_filename.replace("\\", "/")
    return (
        "/site-packages/torch/" in fn_norm
        or "/torch/_" in fn_norm
        or "/torch/utils/" in fn_norm
        or "/torch/autograd/" in fn_norm
        or "/torch/nn/modules/" in fn_norm
        or fn_norm.endswith("/contextlib.py")
    )


def _scan_roots_for_sac_sids_lab(roots: list[Any], names: tuple[str, ...], target_sids: set[int]) -> set[int]:
    found: set[int] = set()
    seen: set[int] = set()
    for r in roots:
        if r is None or isinstance(r, weakref.ProxyTypes) or inspect.ismodule(r):
            continue
        _extract_sac_mode_sids_lab(r, found, seen, 0)
        if not inspect.isroutine(r) and not isinstance(r, (torch.Tensor, type, int, float, str, bytes, bool)):
            for nm in names:
                av = inspect.getattr_static(r, nm, None)
                if av is not None:
                    _extract_sac_mode_sids_lab(av, found, seen, 1)
    return found & target_sids


_OP_WITH_EXCEPT_START_LAB: int = opcode.opmap.get("WITH_EXCEPT_START", -1)
_WITH_RANGES_CACHE_LAB: weakref.WeakKeyDictionary[Any, tuple[tuple[int, int], ...]] = weakref.WeakKeyDictionary()


def _frame_in_active_with_lab(f: Any) -> bool:
    co = f.f_code
    parse_et = getattr(dis, "_parse_exception_table", None)
    if callable(parse_et) and _OP_WITH_EXCEPT_START_LAB >= 0:
        ranges = _WITH_RANGES_CACHE_LAB.get(co)
        if ranges is None:
            r_list: list[tuple[int, int]] = []
            for ent in parse_et(co):
                if _OP_WITH_EXCEPT_START_LAB in co.co_code[ent.target : ent.target + 16 : 2]:
                    r_list.append((int(ent.start), int(ent.end)))
            ranges = tuple(r_list)
            try:
                _WITH_RANGES_CACHE_LAB[co] = ranges
            except TypeError:
                pass
        lasti = int(f.f_lasti)
        return any(s <= lasti < e for s, e in ranges)
    return bool(_OP_BEFORE_WITH_LAB >= 0 and _OP_BEFORE_WITH_LAB in co.co_code[0::2])


def _scan_user_frame_locals_for_sac_sids_lab(f: Any, target_sids: set[int]) -> set[int]:
    if f.f_locals is f.f_globals:
        return set()
    return _scan_roots_for_sac_sids_lab(list(f.f_locals.values()), f.f_code.co_names, target_sids)


def _scan_user_frame_globals_for_sac_sids_lab(f: Any, target_sids: set[int]) -> set[int]:
    f_glob = f.f_globals
    if not isinstance(f_glob, dict):
        return set()
    names = f.f_code.co_names
    roots = [f_glob[nm] for nm in names if nm in f_glob]
    return _scan_roots_for_sac_sids_lab(roots, names, target_sids)


def _frame_refs_sac_factory_lab(f: Any) -> bool:
    names = f.f_code.co_names
    if "create_selective_checkpoint_contexts" in names:
        return True
    f_loc = f.f_locals
    f_glob = f.f_globals if isinstance(f.f_globals, dict) else {}
    for nm in names:
        val = f_loc.get(nm, f_glob.get(nm))
        if val is None or isinstance(val, weakref.ProxyTypes) or inspect.ismodule(val):
            continue
        w = inspect.getattr_static(val, "__wrapped__", None)
        if callable(w):
            w_names = getattr(getattr(w, "__code__", None), "co_names", ())
            if "create_selective_checkpoint_contexts" in w_names or "ExitStack" in w_names:
                return True
    return False


def _map_sac_sids_to_ckpt_idx_lab(stack_frames: list[Any], target_sids: set[int]) -> dict[int, int]:
    """Map each active SAC `storage` ID to its immediately enclosing checkpoint frame index `m_idx`
    (`-1` if entered outside `stack_frames[0]`, `0 .. len(stack_frames)-1` otherwise; `#1904-3`, `#1905-1`, `#1926-1`)."""
    if not target_sids:
        return {}
    if not stack_frames:
        return {s: -1 for s in target_sids}
    frame_id_to_idx: dict[int, int] = {id(fr): idx for idx, fr in enumerate(stack_frames)}
    auth_sid_to_idx: dict[int, int] = {}
    with_frames: list[tuple[Any, int]] = []
    other_frames: list[tuple[Any, int]] = []
    cur_ckpt_idx = len(stack_frames) - 1
    pending_recomp_ctx: Any = None
    f = sys._getframe(2)
    while f is not None:
        co = f.f_code
        if _CKPT_IMPL_CODE is not None and co is _CKPT_IMPL_CODE:
            gen = f.f_locals.get("gen")
            gf = getattr(gen, "gi_frame", None)
            nf = gf.f_locals.get("new_frame") if gf is not None else None
            if nf is not None and id(nf) in frame_id_to_idx:
                f_idx = frame_id_to_idx[id(nf)]
                c_sids: set[int] = set()
                if gf is not None:
                    _extract_sac_mode_sids_lab(gf.f_locals.get("forward_context"), c_sids)
                    _extract_sac_mode_sids_lab(gf.f_locals.get("recompute_context"), c_sids)
                for s in c_sids & target_sids:
                    auth_sid_to_idx[s] = f_idx
                cur_ckpt_idx = f_idx - 1
        elif co.co_name == "recompute_fn" and "checkpoint.py" in co.co_filename:
            pending_recomp_ctx = f.f_locals.get("recompute_context")
        elif co.co_name == "unpack_hook" and "checkpoint.py" in co.co_filename:
            fr = f.f_locals.get("frame")
            if fr is not None and id(fr) in frame_id_to_idx:
                f_idx = frame_id_to_idx[id(fr)]
                if pending_recomp_ctx is not None:
                    r_sids: set[int] = set()
                    _extract_sac_mode_sids_lab(pending_recomp_ctx, r_sids)
                    for s in r_sids & target_sids:
                        auth_sid_to_idx[s] = f_idx
                    pending_recomp_ctx = None
                cur_ckpt_idx = f_idx - 1
        elif _RE_CKPT_FWD_CODE is not None and co is _RE_CKPT_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) in frame_id_to_idx:
                cur_ckpt_idx = frame_id_to_idx[id(ctx)] - 1
        elif _RE_CKPT_BWD_CODE is not None and co is _RE_CKPT_BWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) in frame_id_to_idx:
                cur_ckpt_idx = frame_id_to_idx[id(ctx)] - 1
        elif not _is_internal_sac_stack_frame_lab(f):
            if _frame_in_active_with_lab(f):
                with_frames.append((f, cur_ckpt_idx))
            else:
                other_frames.append((f, cur_ckpt_idx))
        f = f.f_back

    sid_to_idx: dict[int, int] = dict(auth_sid_to_idx)
    if len(sid_to_idx) < len(target_sids):
        for uf, u_idx in with_frames:
            for s in _scan_user_frame_locals_for_sac_sids_lab(uf, target_sids):
                sid_to_idx.setdefault(s, u_idx)
            if len(sid_to_idx) >= len(target_sids):
                break
    if len(sid_to_idx) < len(target_sids):
        for uf, u_idx in reversed(with_frames):
            for s in _scan_user_frame_globals_for_sac_sids_lab(uf, target_sids):
                sid_to_idx.setdefault(s, u_idx)
            if len(sid_to_idx) >= len(target_sids):
                break
    if len(sid_to_idx) < len(target_sids):
        for uf, u_idx in other_frames:
            for s in _scan_user_frame_locals_for_sac_sids_lab(uf, target_sids):
                sid_to_idx.setdefault(s, u_idx)
            if len(sid_to_idx) >= len(target_sids):
                break
    if len(sid_to_idx) < len(target_sids):
        for uf, u_idx in reversed(other_frames):
            for s in _scan_user_frame_globals_for_sac_sids_lab(uf, target_sids):
                sid_to_idx.setdefault(s, u_idx)
            if len(sid_to_idx) >= len(target_sids):
                break
    if len(sid_to_idx) < len(target_sids):
        fac_frames = [u_idx for (uf, u_idx) in with_frames if _frame_refs_sac_factory_lab(uf)]
        default_idx = fac_frames[0] if fac_frames else (with_frames[0][1] if with_frames else (len(stack_frames) - 1))
        for s in target_sids:
            sid_to_idx.setdefault(s, default_idx)
    return sid_to_idx


def _resolve_sac_p1_idx_lab(rec: dict[str, Any], sid: int, sac_k: Any, p2_idx: int) -> int:
    cg_all = rec.get("sac_call_guards")
    if not cg_all:
        return int(p2_idx)
    cg = cg_all.get((sid, sac_k))
    if not cg:
        return int(p2_idx)
    short_circuited = sorted(k for k, g in cg.items() if not _all_sac_guards_recompute_lab(g))
    eff = int(p2_idx)
    for k_saved in short_circuited:
        if k_saved <= eff:
            eff += 1
        else:
            break
    return eff


def _sac_stack_keys_lab(stack: list[tuple[Any, bool, Any]]) -> tuple[
    list[list[tuple[int, Any, Any, int, bool]]],
    list[tuple[int, Any, int]],
    list[int],
    list[int],
    dict[int, int],
]:
    """Inspect active SAC dispatch modes on the Python call stack & mode stack (#1790-2b, #1860-2a, #1860-2b, #1872-1b, #1872-1c, #1884-3b, #1886-1, #1904-3, #1905-1)."""
    if torch.compiler.is_compiling() or (_SAC_CACHING_CODE is None and _SAC_CACHED_CODE is None):
        return [], [], [], [], {}
    chains: list[list[tuple[int, Any, Any, int, bool]]] = [[]]
    cached_chains: list[list[tuple[int, Any, int]]] = [[]]
    seen_storages: set[int] = set()
    f = sys._getframe(1)
    while f is not None:
        co = f.f_code
        if co.co_name == "backend_impl":
            if chains[-1]:
                chains.append([])
            if cached_chains[-1]:
                cached_chains.append([])
        elif _SAC_CACHED_CODE is not None and co is _SAC_CACHED_CODE:
            mode = f.f_locals.get("self")
            storage = getattr(mode, "storage", None)
            if storage is not None and "key" in f.f_locals and "idx" in f.f_locals and id(storage) not in seen_storages:
                seen_storages.add(id(storage))
                cached_chains[-1].append((id(storage), f.f_locals["key"], int(f.f_locals["idx"])))
        elif _SAC_CACHING_CODE is not None and co is _SAC_CACHING_CODE:
            mode = f.f_locals.get("self")
            storage = getattr(mode, "storage", None)
            fc = getattr(mode, "func_counter", None)
            if storage is not None and fc is not None and "func" in f.f_locals:
                func = f.f_locals["func"]
                args = f.f_locals.get("args", ())
                sk = _SAC_STORAGE_KEY_FN(func, args) if callable(_SAC_STORAGE_KEY_FN) else func
                i0 = int(fc.get(sk, 0))
                is_first_sid = id(storage) not in seen_storages
                if is_first_sid:
                    seen_storages.add(id(storage))
                chains[-1].append((id(storage), storage, sk, i0, is_first_sid))
        f = f.f_back
    if not chains[-1]:
        chains.pop()
    if not cached_chains[-1]:
        cached_chains.pop()
    cached_candidates: list[tuple[int, Any, int]] = [
        ck for ch_c in cached_chains for ck in reversed(ch_c)
    ]
    py_caching_sids: list[int] = []
    py_cached_sids: list[int] = []
    if callable(_GET_DISP_MODE_STACK_LAB):
        for m in reversed(_GET_DISP_MODE_STACK_LAB()):
            if _SAC_CACHING_CLS is not None and isinstance(m, _SAC_CACHING_CLS):
                st = getattr(m, "storage", None)
                if st is not None and id(st) not in seen_storages:
                    seen_storages.add(id(st))
                    py_caching_sids.append(id(st))
            elif _SAC_CACHED_CLS is not None and isinstance(m, _SAC_CACHED_CLS):
                st = getattr(m, "storage", None)
                if st is not None and id(st) not in seen_storages:
                    seen_storages.add(id(st))
                    py_cached_sids.append(id(st))
    py_caching_sids.reverse()
    sid_to_idx = _map_sac_sids_to_ckpt_idx_lab([fr for fr, _, _ in stack], seen_storages)
    return chains, cached_candidates, py_caching_sids, py_cached_sids, sid_to_idx


def _filter_sac_for_ckpt_depth_lab(
    chains: list[list[tuple[int, Any, Any, int, bool]]],
    py_caching_sids: list[int],
    sid_to_idx: dict[int, int],
    target_idx: int,
) -> tuple[
    list[tuple[int, Any, int, _SacGuardTupleLab]],
    list[int],
    list[tuple[int, Any, int, _SacGuardTupleLab]],
    _SacGuardTupleLab,
]:
    if not chains and not py_caching_sids:
        return [], [], [], ()
    plain_list: list[tuple[Any, Any, int]] = [
        (st_j, sk_j, i_j)
        for ch in chains
        for (sid_j, st_j, sk_j, i_j, _) in ch
        if sid_to_idx.get(sid_j, -1) == target_idx
    ]
    plain_guards: _SacGuardTupleLab = tuple(plain_list) if plain_list else ()
    caching_keys: list[tuple[int, Any, int, _SacGuardTupleLab]] = []
    call_guards: list[tuple[int, Any, int, _SacGuardTupleLab]] = []
    for c_idx, ch in enumerate(chains):
        callee_g: list[tuple[Any, Any, int]] = [
            (st_j, sk_j, i_j)
            for prev_ch in chains[:c_idx]
            for (sid_j, st_j, sk_j, i_j, _) in prev_ch
            if sid_to_idx.get(sid_j, -1) == target_idx
        ]
        caller_g: list[tuple[Any, Any, int]] = [
            (st_j, sk_j, i_j)
            for next_ch in chains[c_idx + 1 :]
            for (sid_j, st_j, sk_j, i_j, _) in next_ch
            if sid_to_idx.get(sid_j, -1) == target_idx
        ]
        for p_in_ch, (sid0, _st0, sk0, i0, is_first_sid) in enumerate(ch):
            if is_first_sid and sid_to_idx.get(sid0, -1) == target_idx:
                sub_g: _SacGuardTupleLab = tuple(callee_g) if callee_g else ()
                caching_keys.append((sid0, sk0, i0, sub_g))
                same_chain_inner = [
                    (st_j, sk_j, i_j)
                    for (sid_j, st_j, sk_j, i_j, _) in ch[p_in_ch + 1 :]
                    if sid_to_idx.get(sid_j, -1) == target_idx
                ]
                cg_list = same_chain_inner + caller_g
                if cg_list:
                    call_guards.append((sid0, sk0, i0, tuple(cg_list)))
    py_sids_j = [sid for sid in py_caching_sids if sid_to_idx.get(sid, -1) == target_idx]
    return caching_keys, py_sids_j, call_guards, plain_guards


def _ckpt_frame_stack_lab() -> list[tuple[Any, bool, Any]]:
    """Return active checkpoint frames (`_CheckpointFrame` & reentrant `CheckpointFunctionBackward`) ordered
    outer -> inner as `(frame, is_recomputing, gid)` (#1680-2)."""
    if torch.compiler.is_compiling():
        return []
    top_fn = getattr(getattr(torch._C, "_autograd", None), "_top_saved_tensors_default_hooks", None)
    has_nr_hooks = callable(top_fn) and (top_fn(True) is not None)
    entries: list[tuple[Any, bool, Any]] = []
    seen_ids: set[int] = set()
    get_tid = getattr(torch._C, "_current_graph_task_id", None)
    f = sys._getframe(1)
    while f is not None:
        code = f.f_code
        if has_nr_hooks and _CKPT_IMPL_CODE is not None and code is _CKPT_IMPL_CODE:
            gen = f.f_locals.get("gen")
            gf = getattr(gen, "gi_frame", None)
            nf = gf.f_locals.get("new_frame") if gf is not None else None
            if nf is not None and type(nf).__name__ == "_CheckpointFrame" and id(nf) not in seen_ids:
                seen_ids.add(id(nf))
                entries.append((nf, False, 0))
        elif has_nr_hooks and _CKPT_MOD_FILE and code.co_filename == _CKPT_MOD_FILE and code.co_name == "unpack_hook":
            uf = f.f_locals.get("frame")
            if uf is not None and type(uf).__name__ == "_CheckpointFrame" and id(uf) not in seen_ids:
                seen_ids.add(id(uf))
                entries.append((uf, True, f.f_locals.get("gid", 0)))
        elif _RE_CKPT_FWD_CODE is not None and code is _RE_CKPT_FWD_CODE:
            ctx = f.f_locals.get("ctx")
            if ctx is not None and bool(getattr(ctx, "next_functions", ())) and id(ctx) not in seen_ids:
                seen_ids.add(id(ctx))
                entries.append((ctx, False, 0))
        elif _RE_CKPT_BWD_CODE is not None and code is _RE_CKPT_BWD_CODE and _reentrant_bwd_frame_is_recomputing(f):
            ctx = f.f_locals.get("ctx")
            if ctx is not None and id(ctx) not in seen_ids:
                seen_ids.add(id(ctx))
                gid = int(get_tid()) if callable(get_tid) else 0
                entries.append((ctx, True, gid))
        f = f.f_back
    if not entries and has_nr_hooks and callable(top_fn):
        # Fallback if checkpoint was entered via standalone `checkpoint_without_reentrant_generator` without `_checkpoint_impl`
        hooks = top_fn(True)
        if hooks is not None and getattr(hooks[0], "_checkpoint_internal", False):
            pack = getattr(hooks[0], "__wrapped__", hooks[0])
            for cell in getattr(pack, "__closure__", None) or ():
                try:
                    obj = cell.cell_contents
                except ValueError:
                    continue
                cand = obj() if isinstance(obj, weakref.ReferenceType) else obj
                if cand is not None and type(cand).__name__ == "_CheckpointFrame":
                    recomp = _is_checkpoint_recomputing_lab()
                    gid = int(get_tid()) if (recomp and callable(get_tid)) else 0
                    entries.append((cand, recomp, gid))
                    break
    entries.reverse()
    return entries


def _active_ckpt_frame_lab() -> Any | None:
    stack = _ckpt_frame_stack_lab()
    return stack[-1][0] if stack else None


def _new_ckpt_sr_record() -> dict[str, Any]:
    return {
        "items": [],
        "cursors": OrderedDict(),
        "sac_sids": set(),
        "sac_map": {},
        "sac_call_guards": {},
        "sac_p1_indices": {},
        "sac_lag": OrderedDict(),
        "sac_p1_sub": {},
        "sac_p2_sub": OrderedDict(),
        "sac_py_queues": {},
        "sac_py_cursors": OrderedDict(),
    }


def _record_ckpt_sr_pass1(
    prec: dict[str, Any],
    seed: int,
    snap: torch.Tensor | None,
    caching_keys: list[tuple[int, Any, int, _SacGuardTupleLab]],
    py_caching_sids: list[int],
    call_guards: list[tuple[int, Any, int, _SacGuardTupleLab]],
    plain_guards: _SacGuardTupleLab,
) -> None:
    item_idx = len(prec["items"])
    prec["items"].append((seed, snap, plain_guards))
    sids: set[int] = prec["sac_sids"]
    if caching_keys:
        sac_map = prec["sac_map"]
        p1_sub = prec["sac_p1_sub"]
        p1_idxs = prec["sac_p1_indices"]
        for sid, sac_k, sac_i, sub_g in caching_keys:
            ck = (sid, sac_k, sac_i)
            sids.add(sid)
            idx_list = p1_idxs.setdefault((sid, sac_k), [])
            if not idx_list or idx_list[-1] != int(sac_i):
                if int(sac_i) not in idx_list:
                    idx_list.append(int(sac_i))
                    idx_list.sort()
            sub = int(p1_sub.get(ck, 0))
            p1_sub[ck] = sub + 1
            sac_map[(*ck, sub)] = (item_idx, seed, snap, sub_g)
    if call_guards:
        cg_all = prec["sac_call_guards"]
        for sid, sac_k, sac_i, guards in call_guards:
            cg_all.setdefault((sid, sac_k), {})[sac_i] = guards
    if py_caching_sids:
        py_q = prec["sac_py_queues"]
        for sid in py_caching_sids:
            sids.add(sid)
            py_q.setdefault(sid, []).append((item_idx, seed, snap))


def _note_sac_noop_if_ckpt_lab() -> None:
    stack = _ckpt_frame_stack_lab()
    if not stack:
        return
    chains, _, py_caching_sids, _, sid_to_idx = _sac_stack_keys_lab(stack)
    if not chains:
        return
    recomp_idx = -1
    for i, (_fr, is_rec, _gid) in enumerate(stack):
        if is_rec:
            recomp_idx = i
    start = (recomp_idx + 1) if recomp_idx >= 0 else 0
    for j in range(start, len(stack)):
        p_fr, is_rec, _ = stack[j]
        if not is_rec:
            _, _, cg_j, _ = _filter_sac_for_ckpt_depth_lab(chains, py_caching_sids, sid_to_idx, j)
            if cg_j:
                prec = _LAB_CKPT_SR_REPLAY.get(p_fr)
                if prec is None:
                    prec = _new_ckpt_sr_record()
                    _LAB_CKPT_SR_REPLAY[p_fr] = prec
                cg_all = prec["sac_call_guards"]
                for sid, sac_k, sac_i, guards in cg_j:
                    cg_all.setdefault((sid, sac_k), {})[sac_i] = guards


def _ckpt_draw_or_replay_sr(
    draw: bool,
    device: torch.device | str,
    gpu_seed_on: bool,
    seed_fn: Any = None,
    *,
    gpu_seed_buf: torch.Tensor | None = None,
) -> tuple[int, torch.Tensor | None]:
    """Draw a fresh SR seed (and snapshot GPU seed if capturing) on pass 1; replay FIFO or SAC-indexed on ckpt recompute
    (including SAC mixed MUST_SAVE/MUST_RECOMPUTE #1790-2b, un-enclosed SAC Python calls #1860-2a, and nested SAC/op #1860-2b, #1872-1a..c, #1884-3b, #1904-3, #1905-1)."""
    if not draw:
        _note_sac_noop_if_ckpt_lab()
        return 0, None
    sfn = _next_sr_seed if seed_fn is None else seed_fn
    stack = _ckpt_frame_stack_lab()
    if not stack:
        seed = int(sfn()) & 0x7FFFFFFF
        return seed, None
    chains, cached_candidates, py_caching_sids, py_cached_sids, sid_to_idx = _sac_stack_keys_lab(stack)
    recomp_idx = -1
    for i, (_fr, is_rec, _gid) in enumerate(stack):
        if is_rec:
            recomp_idx = i
    if recomp_idx >= 0:
        r_frame, _, r_gid = stack[recomp_idx]
        rec = _LAB_CKPT_SR_REPLAY.get(r_frame)
        if rec is not None:
            cursors: OrderedDict[Any, int] = rec["cursors"]
            cur = int(cursors.get(r_gid, 0))
            replayed: tuple[int, torch.Tensor | None] | None = None
            sac_sids: set[int] = rec.get("sac_sids", set())
            cached_key = next((ck for ck in cached_candidates if ck[0] in sac_sids), None)
            py_cached_sid = next((ps for ps in py_cached_sids if ps in sac_sids), None)
            has_own_cached = cached_key is not None
            has_own_py = py_cached_sid is not None
            if has_own_cached and rec.get("sac_map"):
                sid, sac_k, sac_i = cached_key  # type: ignore[misc]
                lag_map: OrderedDict[Any, int] = rec["sac_lag"]
                lag_key = (r_gid, sid, sac_k)
                lag = int(lag_map.get(lag_key, 0))
                eff_sac_i = _resolve_sac_p1_idx_lab(rec, sid, sac_k, int(sac_i) + lag)
                p1_idxs = rec.get("sac_p1_indices", {}).get((sid, sac_k))
                if p1_idxs:
                    max_p1_i = p1_idxs[-1]
                    while eff_sac_i not in p1_idxs and eff_sac_i < max_p1_i:
                        lag += 1
                        eff_sac_i = _resolve_sac_p1_idx_lab(rec, sid, sac_k, int(sac_i) + lag)
                    lag_map[lag_key] = lag
                    lag_map.move_to_end(lag_key)
                    while len(lag_map) > 256:
                        lag_map.popitem(last=False)
                eff_ck = (sid, sac_k, eff_sac_i)
                p2_sub: OrderedDict[Any, int] = rec["sac_p2_sub"]
                p2_k = (r_gid, *eff_ck)
                sub = int(p2_sub.get(p2_k, 0))
                smap = rec["sac_map"]
                while (*eff_ck, sub) in smap:
                    hit = smap[(*eff_ck, sub)]
                    sub += 1
                    if len(hit) == 4 and not _all_sac_guards_recompute_lab(hit[3]):
                        continue
                    p2_sub[p2_k] = sub
                    p2_sub.move_to_end(p2_k)
                    while len(p2_sub) > 512:
                        p2_sub.popitem(last=False)
                    item_idx, seed, snap = hit[0], hit[1], hit[2]
                    cursors[r_gid] = max(cur, int(item_idx) + 1)
                    cursors.move_to_end(r_gid)
                    while len(cursors) > 64:
                        cursors.popitem(last=False)
                    replayed = (seed, snap)
                    break
            elif has_own_py and rec.get("sac_py_queues"):
                py_items = rec["sac_py_queues"].get(py_cached_sid)
                if py_items:
                    py_c: OrderedDict[Any, int] = rec["sac_py_cursors"]
                    py_ck = (r_gid, py_cached_sid)
                    py_idx = int(py_c.get(py_ck, 0))
                    if py_idx < len(py_items):
                        py_c[py_ck] = py_idx + 1
                        py_c.move_to_end(py_ck)
                        while len(py_c) > 256:
                            py_c.popitem(last=False)
                        item_idx, seed, snap = py_items[py_idx]
                        cursors[r_gid] = max(cur, int(item_idx) + 1)
                        cursors.move_to_end(r_gid)
                        while len(cursors) > 64:
                            cursors.popitem(last=False)
                        replayed = (seed, snap)
            if replayed is None and (not has_own_cached) and (not has_own_py):
                items_list = rec["items"]
                while cur < len(items_list):
                    ent = items_list[cur]
                    cur += 1
                    if len(ent) == 3 and not _all_sac_guards_recompute_lab(ent[2]):
                        continue
                    replayed = (ent[0], ent[1])
                    break
                cursors[r_gid] = cur
                cursors.move_to_end(r_gid)
                while len(cursors) > 64:
                    cursors.popitem(last=False)
            if replayed is not None:
                seed, snap = replayed
                for j in range(recomp_idx + 1, len(stack)):
                    p_fr, is_rec, _ = stack[j]
                    if not is_rec:
                        ck_j, pys_j, cg_j, pg_j = _filter_sac_for_ckpt_depth_lab(chains, py_caching_sids, sid_to_idx, j)
                        prec = _LAB_CKPT_SR_REPLAY.get(p_fr)
                        if prec is None:
                            prec = _new_ckpt_sr_record()
                            _LAB_CKPT_SR_REPLAY[p_fr] = prec
                        _record_ckpt_sr_pass1(prec, seed, snap, ck_j, pys_j, cg_j, pg_j)
                return seed, snap
    seed = int(sfn()) & 0x7FFFFFFF
    if gpu_seed_on:
        src = (
            gpu_seed_buf.as_strided((1,), (1,), int(gpu_seed_buf.storage_offset()))
            if gpu_seed_buf is not None
            else _lab_gpu_sr_seed_buf(device)
        )
        snap = src.clone()
    else:
        snap = None
    for j, (p_fr, is_rec, _) in enumerate(stack):
        if not is_rec:
            ck_j, pys_j, cg_j, pg_j = _filter_sac_for_ckpt_depth_lab(chains, py_caching_sids, sid_to_idx, j)
            prec = _LAB_CKPT_SR_REPLAY.get(p_fr)
            if prec is None:
                prec = _new_ckpt_sr_record()
                _LAB_CKPT_SR_REPLAY[p_fr] = prec
            _record_ckpt_sr_pass1(prec, seed, snap, ck_j, pys_j, cg_j, pg_j)
    return seed, snap


# -----------------------------------------------------------------------------
# GPU int32 CUDA-graph-safe SR seed (b6a1e0c mirror, feature-detected). Effective kernel seed is
# `host_seed ^ load(sr_seed_ptr)`; the buffer is upstream's `_get_gpu_sr_seed_buf(device)` when present (b6a1e0c, so
# upstream's in-ring `ADVANCE_SR_SEED` also refreshes lab SR), else a lab-local per-device zero-initialised buffer.
# With the buffer at 0 (never advanced), every kernel is bit-identical to the host-seed-only path.
# -----------------------------------------------------------------------------
_LAB_GPU_SR_SEED_BUFS: dict[int, torch.Tensor] = {}
with torch.inference_mode(False):
    _LAB_CPU_SR_SEED_BUF: torch.Tensor = torch.zeros((1,), device="cpu", dtype=torch.int32)


def _is_fake_or_abstract_tensor(t: torch.Tensor | None = None) -> bool:
    """True when `t` is a FakeTensor / functorch wrapper or `FakeTensorMode` is active (#1790-6a)."""
    if torch.compiler.is_compiling():
        return True
    if t is not None:
        if torch._subclasses.fake_tensor.is_fake(t):
            return True
        if torch._C._functorch.is_functorch_wrapped_tensor(t):
            return True
    if torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None:
        return True
    return False


def _norm_cuda_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = torch.cuda.current_device() if (torch.cuda.is_available() and not _is_fake_or_abstract_tensor()) else 0
        dev = torch.device("cuda", idx)
    return dev


_CUDART_EXCHANGE_CAPTURE_FN: Any = None


@contextlib.contextmanager
def _relaxed_cuda_capture_mode():
    """Temporarily switch thread stream-capture mode to `cudaStreamCaptureModeRelaxed` (`2`) so cold-start persistent
    seed-buffer initialization on a non-capturing side stream never invalidates `capture_error_mode='global'`."""
    global _CUDART_EXCHANGE_CAPTURE_FN
    if _CUDART_EXCHANGE_CAPTURE_FN is None:
        fn = False
        for soname in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
            try:
                fn = ctypes.CDLL(soname).cudaThreadExchangeStreamCaptureMode
                break
            except OSError:
                continue
        _CUDART_EXCHANGE_CAPTURE_FN = fn
    fn = _CUDART_EXCHANGE_CAPTURE_FN
    if not fn:
        yield
        return
    mode = ctypes.c_int(2)  # cudaStreamCaptureModeRelaxed
    rc = int(fn(ctypes.byref(mode)))
    try:
        yield
    finally:
        if rc == 0:
            fn(ctypes.byref(mode))


def _init_or_sanitize_sr_seed_buf_eager(dev: torch.device) -> torch.Tensor:
    """Initialize or sanitize (`inference_mode` -> normal Tensor) the persistent per-device SR seed buffer (#1672-2b, #1675)."""
    global _LAB_CPU_SR_SEED_BUF
    if dev.type == "cpu":
        if _LAB_CPU_SR_SEED_BUF is None or _LAB_CPU_SR_SEED_BUF.is_inference():
            with torch.inference_mode(False):
                prev = int(_LAB_CPU_SR_SEED_BUF.item()) if _LAB_CPU_SR_SEED_BUF is not None else 0
                _LAB_CPU_SR_SEED_BUF = torch.full((1,), prev, device="cpu", dtype=torch.int32)
        return _LAB_CPU_SR_SEED_BUF
    if dev.type != "cuda" or _is_fake_or_abstract_tensor() or not torch.cuda.is_available():
        with torch.inference_mode(False):
            return torch.zeros((1,), device=dev, dtype=torch.int32)
    dev_idx = 0 if dev.index is None else int(dev.index)
    up_fn = getattr(_up_nv4m, "_get_gpu_sr_seed_buf", None)
    up_dict = getattr(_up_nv4m, "_GPU_SR_SEED_BUFS", None)
    with torch.inference_mode(False), torch.cuda.device(dev):
        capturing = bool(torch.cuda.is_current_stream_capturing())
        if callable(up_fn):
            if isinstance(up_dict, dict):
                cur_up = up_dict.get(dev_idx)
                if cur_up is not None and cur_up.device == dev and not cur_up.is_inference():
                    return cur_up
                if capturing:
                    with _relaxed_cuda_capture_mode():
                        s_init = torch.cuda.Stream(device=dev)
                        with torch.cuda.stream(s_init):
                            if cur_up is not None and cur_up.is_inference():
                                clean_up = cur_up.clone()
                                up_dict[dev_idx] = clean_up
                            else:
                                up_dict.pop(dev_idx, None)
                                clean_up = up_fn(dev)
                        s_init.synchronize()
                    return clean_up
                if cur_up is not None and cur_up.is_inference():
                    clean_up = cur_up.clone()
                    up_dict[dev_idx] = clean_up
                    return clean_up
                up_dict.pop(dev_idx, None)
            return up_fn(dev)
        cur_lab = _LAB_GPU_SR_SEED_BUFS.get(dev_idx)
        if cur_lab is not None and cur_lab.device == dev and not cur_lab.is_inference():
            return cur_lab
        if capturing:
            with _relaxed_cuda_capture_mode():
                s_init = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(s_init):
                    buf = cur_lab.clone() if (cur_lab is not None and cur_lab.device == dev) else torch.zeros((1,), device=dev, dtype=torch.int32)
                s_init.synchronize()
        else:
            buf = cur_lab.clone() if (cur_lab is not None and cur_lab.device == dev) else torch.zeros((1,), device=dev, dtype=torch.int32)
        _LAB_GPU_SR_SEED_BUFS[dev_idx] = buf
        return buf


def _alloc_zero_sr_seed_buf(dev: torch.device) -> torch.Tensor:
    """Allocate a zeroed `int32[1]` SR seed buffer outside `inference_mode` and off any capturing CUDA stream."""
    if torch.compiler.is_compiling():
        return torch.zeros((1,), device=dev, dtype=torch.int32)
    with torch.inference_mode(False):
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                if torch.cuda.is_current_stream_capturing():
                    with _relaxed_cuda_capture_mode():
                        s_init = torch.cuda.Stream(device=dev)
                        with torch.cuda.stream(s_init):
                            buf = torch.zeros((1,), device=dev, dtype=torch.int32)
                        s_init.synchronize()
                    return buf
                return torch.zeros((1,), device=dev, dtype=torch.int32)
        return torch.zeros((1,), device=dev, dtype=torch.int32)


def _lab_cpu_sr_seed_buf() -> torch.Tensor:
    global _LAB_CPU_SR_SEED_BUF
    if _LAB_CPU_SR_SEED_BUF is not None and not _LAB_CPU_SR_SEED_BUF.is_inference():
        return _LAB_CPU_SR_SEED_BUF
    return _init_or_sanitize_sr_seed_buf_eager(torch.device("cpu"))


def _lab_gpu_sr_seed_buf(device: torch.device | str) -> torch.Tensor:
    """Return the persistent per-device `int32[1]` GPU SR seed buffer (upstream's when available, #1672-2b, #1675)."""
    dev = _norm_cuda_device(device)
    if dev.type == "cpu":
        return _lab_cpu_sr_seed_buf()
    if dev.type != "cuda":
        return _alloc_zero_sr_seed_buf(dev)
    dev_idx = 0 if dev.index is None else int(dev.index)
    up_fn = getattr(_up_nv4m, "_get_gpu_sr_seed_buf", None)
    if callable(up_fn):
        up_dict = getattr(_up_nv4m, "_GPU_SR_SEED_BUFS", None)
        if isinstance(up_dict, dict):
            cur_up = up_dict.get(dev_idx)
            if cur_up is not None and cur_up.device == dev and not cur_up.is_inference():
                return cur_up
        return _init_or_sanitize_sr_seed_buf_eager(dev)
    buf = _LAB_GPU_SR_SEED_BUFS.get(dev_idx)
    if buf is not None and buf.device == dev and not buf.is_inference():
        return buf
    return _init_or_sanitize_sr_seed_buf_eager(dev)


def _lab_sr_seed_buf_for_tensor(t: torch.Tensor) -> torch.Tensor:
    """Return persistent `int32[1]` SR seed buffer matching `t.device` in eager, or a 0-byte `int32[0]` device token
    during `torch.compiler.is_compiling()` / FakeTensorMode so tracing/FakeCUDA never touches the CUDA driver (#1672-2b, #1790-6a)."""
    if torch.compiler.is_compiling() or _is_fake_or_abstract_tensor(t):
        return t.new_empty((0,), dtype=torch.int32)
    if type(t) is not torch.Tensor and type(t) is not nn.Parameter:
        return torch.zeros((1,), device=t.device, dtype=torch.int32)
    if t.is_cuda and not torch.cuda.is_available():
        return t.new_empty((0,), dtype=torch.int32)
    return _lab_gpu_sr_seed_buf(t.device)


def reset_lab_gpu_sr_seed_bufs() -> int:
    """Zero lab-local GPU SR seed buffers (no-op on capturing devices); returns #buffers zeroed."""
    zeroed = 0
    for buf in _LAB_GPU_SR_SEED_BUFS.values():
        if not _lab_is_capturing(buf.device):
            with torch.cuda.device(buf.device):
                buf.zero_()
            zeroed += 1
    return zeroed


if _HAS_TRITON:

    @triton.jit
    def _lab_advance_gpu_sr_seed_kernel(sr_seed_ptr):
        """1-CTA CUDA-graph-safe LCG advance of the GPU SR seed (same LCG as upstream b6a1e0c)."""
        s_u32 = tl.load(sr_seed_ptr).to(tl.uint32)
        s_nxt = ((s_u32 * tl.full((), 1664525, tl.uint32)) + tl.full((), 1013904223, tl.uint32)) & tl.full(
            (), 0x7FFFFFFF, tl.uint32
        )
        tl.store(sr_seed_ptr, s_nxt.to(tl.int32))

else:  # pragma: no cover
    _lab_advance_gpu_sr_seed_kernel = None  # type: ignore[assignment]


def _lab_advance_gpu_sr_seed(device: torch.device | str) -> torch.Tensor:
    """Advance the per-device GPU SR seed in place (stream-ordered, CUDA-graph capturable); returns the buffer."""
    buf = _lab_gpu_sr_seed_buf(device)
    if _HAS_TRITON and buf.is_cuda:
        with torch.cuda.device(buf.device):
            _lab_advance_gpu_sr_seed_kernel[(1,)](buf, num_warps=1)
    else:
        buf.copy_((buf.to(torch.int64) * 1664525 + 1013904223) & 0x7FFFFFFF)
    return buf


def _lab_is_capturing(device: torch.device | str, tensor: torch.Tensor | None = None) -> bool:
    """CUDA-graph capture probe on the OPERAND's device (never touches or initializes the CUDA runtime on CPU/meta/FakeCUDA, #1790-6a)."""
    if torch.compiler.is_compiling() or _is_fake_or_abstract_tensor(tensor):
        return False
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return False
    dev_idx = 0 if dev.index is None else int(dev.index)
    if dev_idx < 0 or dev_idx >= torch.cuda.device_count():
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_current_stream_capturing())


@torch.library.custom_op(
    "gb300_lab::lab_advance_gpu_sr_seed_if_capturing",
    mutates_args=(),
    tags=(torch.Tag.nondeterministic_seeded,),
)
def _lab_advance_gpu_sr_seed_if_capturing(buf: torch.Tensor) -> torch.Tensor:
    """Runtime-gated LCG advance of the GPU SR seed buffer: only while the buffer's device stream is being CUDA-graph
    captured (and not during activation-checkpoint recompute). Registered as `_EffectType.ORDERED` with `mutates_args=()`
    returning a 0-byte Tensor so `sbuf._version` NEVER increments across multi-MLP steps or 2-layer compiled checkpoints
    while `with_effects` strictly orders it before `draw_eff_sr_seed_v1` (#1672-2a, 2b)."""
    if buf.dtype != torch.int32:
        raise ValueError(f"Expected int32 GPU SR seed buffer, got {buf.dtype} {tuple(buf.shape)}")
    eff_buf = (
        _lab_gpu_sr_seed_buf(buf.device)
        if (buf.numel() == 0 or buf.is_inference())
        else buf
    )
    if eff_buf.is_cuda and _lab_is_capturing(eff_buf.device) and not _is_checkpoint_recomputing_lab():
        with torch.cuda.device(eff_buf.device):
            if _HAS_TRITON:
                _lab_advance_gpu_sr_seed_kernel[(1,)](eff_buf, num_warps=1)
            else:  # pragma: no cover
                eff_buf.copy_((eff_buf.to(torch.int64) * 1664525 + 1013904223) & 0x7FFFFFFF)
    with torch.inference_mode(False):
        return torch.empty((0,), device=buf.device, dtype=torch.int32)


@_lab_advance_gpu_sr_seed_if_capturing.register_fake
def _(buf: torch.Tensor) -> torch.Tensor:
    if buf.dtype != torch.int32:
        raise ValueError(f"Expected int32 GPU SR seed buffer, got {buf.dtype} {tuple(buf.shape)}")
    return torch.empty((0,), device=buf.device, dtype=torch.int32)


_register_effectful_op(torch.ops.gb300_lab.lab_advance_gpu_sr_seed_if_capturing.default, _EffectType.ORDERED)


@torch.library.custom_op(
    "gb300_lab::draw_eff_sr_seed_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,)
)
def _draw_eff_sr_seed_v1(
    gpu_seed_buf: torch.Tensor,
    draw: bool,
    use_gpu_seed_eager: bool = False,
) -> torch.Tensor:
    """Draw/replay an `int32[1]` effective SR seed tensor (`host_seed` in eager, `host_seed ^ gpu_seed_buf` under
    capture or `use_gpu_seed_eager=True`). Registered as `_EffectType.ORDERED` so `TagActivationCheckpoint` marks ONLY
    this 4-byte `int32[1]` tensor `CheckpointPolicy.MUST_SAVE` across compiled `checkpoint(use_reentrant=False)` and
    preserves ordering after `lab_advance_gpu_sr_seed_if_capturing(gpu_seed_buf)`."""
    if gpu_seed_buf.dtype != torch.int32:
        raise ValueError(f"Expected int32 gpu_seed_buf, got {gpu_seed_buf.dtype} {tuple(gpu_seed_buf.shape)}")
    dev = gpu_seed_buf.device
    eff_buf = (
        _lab_gpu_sr_seed_buf(dev)
        if (gpu_seed_buf.numel() == 0 or gpu_seed_buf.is_inference())
        else gpu_seed_buf
    )
    with torch.inference_mode(False):
        if not draw:
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    return torch.bitwise_and(eff_buf.reshape(-1)[:1], 0)
            return torch.zeros((1,), device=dev, dtype=torch.int32)
        use_gpu = bool(use_gpu_seed_eager or (dev.type == "cuda" and _lab_is_capturing(dev)))
        seed, snap = _ckpt_draw_or_replay_sr(True, dev, use_gpu, gpu_seed_buf=eff_buf)
        src = snap if snap is not None else (eff_buf.reshape(-1)[:1] if use_gpu else None)
        if src is not None:
            if dev.type == "cuda":
                with torch.cuda.device(dev):
                    return torch.bitwise_and(torch.bitwise_xor(src, int(seed)), 0x7FFFFFFF)
            return torch.bitwise_and(torch.bitwise_xor(src, int(seed)), 0x7FFFFFFF)
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                return torch.full((1,), int(seed) & 0x7FFFFFFF, device=dev, dtype=torch.int32)
        return torch.full((1,), int(seed) & 0x7FFFFFFF, device=dev, dtype=torch.int32)


@_draw_eff_sr_seed_v1.register_fake
def _(
    gpu_seed_buf: torch.Tensor,
    draw: bool,
    use_gpu_seed_eager: bool = False,
) -> torch.Tensor:
    if gpu_seed_buf.dtype != torch.int32:
        raise ValueError(f"Expected int32 gpu_seed_buf, got {gpu_seed_buf.dtype} {tuple(gpu_seed_buf.shape)}")
    return torch.empty((1,), device=gpu_seed_buf.device, dtype=torch.int32)


_register_effectful_op(torch.ops.gb300_lab.draw_eff_sr_seed_v1.default, _EffectType.ORDERED)


def _maybe_advance_gpu_sr_seed_in_capture(x: torch.Tensor, any_sr: bool) -> None:
    """b6a1e0c mirror: under CUDA-graph capture (host seeds frozen into the graph), advance the GPU SR seed once per
    lab MLP forward (whenever ANY SR is on, incl. bwd-only SR) so every replay draws fresh SR noise. Pre-initializes
    persistent seed storage BEFORE checking capture so cold capture never records `torch.zeros`."""
    if not (any_sr and x.is_cuda):
        return
    buf = _lab_sr_seed_buf_for_tensor(x)
    if not torch.compiler.is_compiling() and not _lab_is_capturing(x.device, x):
        return
    _lab_advance_gpu_sr_seed_if_capturing(buf)


# Deterministic Rademacher sign pattern for 16x16 RHT (Q = diag(s) @ H_16 satisfies Q @ Q^T == I_16)
_RHT16_SIGNS_PY: tuple[float, ...] = (
    1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
)
_RHT16_MAT_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_RHT64_BF16_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_BLACKWELL_PTX_CACHE: dict[int | None, bool] = {}


def _is_blackwell_cuda(device: torch.device) -> bool:
    dev = _norm_cuda_device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = dev.index
    if idx is not None and idx >= torch.cuda.device_count():
        return False
    val = _BLACKWELL_PTX_CACHE.get(idx)
    if val is None:
        val = bool(torch.cuda.get_device_capability(dev)[0] >= 10)
        _BLACKWELL_PTX_CACHE[idx] = val
    return val


def _init_rht16_eager(dev: torch.device) -> torch.Tensor:
    key = (dev.type, dev.index)
    mat = _RHT16_MAT_CACHE.get(key)
    if mat is None or mat.is_inference():
        with torch.inference_mode(False):
            h = torch.tensor([[1.0]], dtype=torch.float32)
            for _ in range(4):
                h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
            h = h * 0.25
            signs = torch.tensor(_RHT16_SIGNS_PY, dtype=torch.float32)
            mat = (signs[:, None] * h).to(device=dev).contiguous()
        _RHT16_MAT_CACHE[key] = mat
    return mat


def _init_rht64_eager(dev: torch.device) -> torch.Tensor:
    key = (dev.type, dev.index)
    mat = _RHT64_BF16_CACHE.get(key)
    if mat is None or mat.is_inference():
        with torch.inference_mode(False):
            q16 = _init_rht16_eager(dev).to(dtype=torch.bfloat16)
            mat = torch.block_diag(q16, q16, q16, q16).contiguous()
        _RHT64_BF16_CACHE[key] = mat
    return mat


def get_rht16_matrix(device: torch.device) -> torch.Tensor:
    """Return cached exact orthogonal `16x16` RHT matrix `Q = diag(s) @ H_16` (`Q @ Q^T == I_16`)."""
    dev = _norm_cuda_device(device)
    key = (dev.type, dev.index)
    mat = _RHT16_MAT_CACHE.get(key)
    if mat is not None and not mat.is_inference():
        return mat
    return _init_rht16_eager(dev)


def get_rht64_block_diag_bf16(device: torch.device) -> torch.Tensor:
    """Return cached exact `64x64` BF16 `block_diag(Q16, Q16, Q16, Q16)` (`±0.25` is bit-exact in BF16)."""
    dev = _norm_cuda_device(device)
    key = (dev.type, dev.index)
    mat = _RHT64_BF16_CACHE.get(key)
    if mat is not None and not mat.is_inference():
        return mat
    return _init_rht64_eager(dev)


# =============================================================================
# 1. Pure PyTorch Bit-Exact Reference NVFP4 Quantizer & Unpacker (CPU + Unit Tests)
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
    # Piecewise linear intervals [lo, hi] among {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    c_lo = torch.zeros_like(a, dtype=torch.int32)
    lo = torch.zeros_like(a)
    inv_span = torch.full_like(a, 2.0)

    m1 = a >= 0.5
    c_lo = torch.where(m1, 1, c_lo)
    lo = torch.where(m1, 0.5, lo)

    m2 = a >= 1.0
    c_lo = torch.where(m2, 2, c_lo)
    lo = torch.where(m2, 1.0, lo)

    m3 = a >= 1.5
    c_lo = torch.where(m3, 3, c_lo)
    lo = torch.where(m3, 1.5, lo)

    m4 = a >= 2.0
    c_lo = torch.where(m4, 4, c_lo)
    lo = torch.where(m4, 2.0, lo)
    inv_span = torch.where(m4, 1.0, inv_span)

    m5 = a >= 3.0
    c_lo = torch.where(m5, 5, c_lo)
    lo = torch.where(m5, 3.0, lo)

    m6 = a >= 4.0
    c_lo = torch.where(m6, 6, c_lo)
    lo = torch.where(m6, 4.0, lo)
    inv_span = torch.where(m6, 0.5, inv_span)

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

    # Unswizzle SWIZZLE_32_4_4 back to [R, C // 16]
    num_r_tiles = _ceil_div(R, 128)
    num_c_tiles = _ceil_div(C // 16, 4)
    su8 = s_blk_swiz.view(torch.uint8).view(num_r_tiles, num_c_tiles, 32, 4, 4)
    unswiz = su8.permute(0, 3, 2, 1, 4).contiguous().view(num_r_tiles * 128, num_c_tiles * 4)
    s_blk = unswiz[:R, : C // 16].view(torch.float8_e4m3fn).float()

    x_rot = (vals.view(R, C // 16, 16) * s_blk.unsqueeze(-1) * s_global.float()).reshape(R, C)
    if use_rht:
        q_mat = get_rht16_matrix(q_packed.device)
        # Forward multiplied by Q on right -> inverse multiplies by Q^T on right!
        return (x_rot.view(R, C // 16, 16) @ q_mat.t()).reshape(R, C)
    return x_rot


# =============================================================================
# 2. Triton 3.9 Fused NVFP4 Quantization Kernels (16x16 RHT + RTN / SR + SWIZZLE_32_4_4)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _apply_rht16_butterfly(x):
        """Apply exact orthogonal 16x16 RHT `x @ (diag(s) @ H_16)` in registers on `[..., 16]` FP32.

        Input shape: `[M, 16]` (2D power-of-two `M`). Zero SMEM, zero global loads!
        """
        M: tl.constexpr = x.shape[0]
        # Deterministic Rademacher signs matching _RHT16_SIGNS_PY:
        # [1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1]
        idx = tl.arange(0, 16)
        neg_mask = (
            (idx == 1) | (idx == 4) | (idx == 6) | (idx == 7)
            | (idx == 10) | (idx == 12) | (idx == 13) | (idx == 14)
        )
        signs = tl.where(neg_mask, -1.0, 1.0)
        y = x * signs[None, :]

        # Stage 1: stride 1  -> pairs (2k, 2k+1)
        a1, b1 = tl.split(tl.reshape(y, (M, 8, 2)))
        y = tl.reshape(tl.join(a1 + b1, a1 - b1), (M, 16))

        # Stage 2: stride 2  -> pairs (4k+r, 4k+2+r)
        t2 = tl.permute(tl.reshape(y, (M, 4, 2, 2)), (0, 1, 3, 2))  # [M, 4, 2, 2] last dim is pair
        a2, b2 = tl.split(t2)
        y = tl.reshape(tl.permute(tl.join(a2 + b2, a2 - b2), (0, 1, 3, 2)), (M, 16))

        # Stage 3: stride 4  -> pairs (8k+r, 8k+4+r)
        t3 = tl.permute(tl.reshape(y, (M, 2, 2, 4)), (0, 1, 3, 2))  # [M, 2, 4, 2]
        a3, b3 = tl.split(t3)
        y = tl.reshape(tl.permute(tl.join(a3 + b3, a3 - b3), (0, 1, 3, 2)), (M, 16))

        # Stage 4: stride 8  -> pairs (r, 8+r)
        t4 = tl.permute(tl.reshape(y, (M, 2, 8)), (0, 2, 1))  # [M, 8, 2]
        a4, b4 = tl.split(t4)
        y = tl.reshape(tl.permute(tl.join(a4 + b4, a4 - b4), (0, 2, 1)), (M, 16))

        return y * 0.25

    @triton.jit
    def _quant_e2m1_pack64_u16(u, sr_seed_u32, offs_u32, USE_SR: tl.constexpr, USE_PTX: tl.constexpr):
        """Quantize `[128, 64]` FP32 `u` to E2M1x2 packed `[128, 16]` `uint16` (= 32 bytes/row!).

        On Blackwell (`sm_100+`, `USE_PTX=True`):
          - Forward (`USE_SR=False`): native hardware `cvt.rn.satfinite.e2m1x2.f32`!
          - Backward (`USE_SR=True`): native hardware 4-way SR `cvt.rs.satfinite.e2m1x4.f32` + 3-inst Murmur3 mix!
        On pre-Blackwell (`USE_PTX=False`): exact portable pure-Triton RTN-even / 3-region unbiased SR.
        """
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

        # Portable pure-Triton fallback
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
    def _nvfp4_fused_amax_kernel(
        x_ptr,
        da_ptr,
        amax_i32_ptr,
        N,
        FUSE_MODE: tl.constexpr,   # 0=plain, 1=relu2_fwd, 2=relu2_bwd
        BLOCK: tl.constexpr,
        IS_WEIGHT: tl.constexpr = False,
    ):
        """Zero-allocation scalar-loop persistent global amax via float-ordered int32 atomic_max."""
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
                # Walnut Guardrail #1 (b6a1e0c mirror): FP32 weights round to BF16 in-register (owner == BF16 peers).
                v_eff = v.to(tl.bfloat16) if (IS_WEIGHT and v.dtype == tl.float32) else v
                a = tl.abs(v_eff).to(tl.float32)
            elif FUSE_MODE == 1:
                # max(relu(v)^2) == max(relu(v))^2 -> compute max in native dtype, square ONCE at end!
                a = tl.maximum(v, 0.0).to(tl.float32)
            else:
                vf = v.to(tl.float32)
                dv = tl.load(da_ptr + offs, mask=m, other=0.0).to(tl.float32)
                a = tl.where(vf > 0.0, tl.abs(dv) * (2.0 * vf), 0.0)
            local_max = tl.maximum(local_max, tl.max(a, axis=0))
            base += stride

        if FUSE_MODE == 1:
            local_max = local_max * local_max

        safe_max = tl.where(local_max == local_max, tl.minimum(local_max, 3.4e38), 0.0)
        tl.atomic_max(amax_i32_ptr, tl.cast(safe_max, tl.int32, bitcast=True))

    @triton.jit(do_not_specialize=("sr_seed",))
    def _nvfp4_quant_dual_kernel(
        x_ptr,                  # [R, C] bf16/fp32 contiguous
        da_ptr,                 # [R, C] (only used when FUSE_MODE == 2)
        q64_ptr,                # [64, 64] bf16 block_diag(Q16, Q16, Q16, Q16) (unused if not USE_RHT)
        amax_i32_ptr,           # [1] int32 bitcast of positive fp32 global amax
        s_global_ptr,           # [1] fp32 output global decoding scale
        q_row_ptr,              # [R_pad, C // 2] uint8 (unused if not NEED_ROW)
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_atoms*4] (unused if not NEED_ROW)
        q_col_t_ptr,            # [C, R_pad // 2] uint8 (unused if not NEED_COL)
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_atoms*4] (unused if not NEED_COL)
        sr_seed_ptr,            # [1] int32 GPU SR seed buffer (read only when USE_GPU_SEED)
        R, R_pad, C,
        num_c_atoms,            # ceil(C / 64)
        num_r_atoms,            # R_pad // 64 (when NEED_COL)
        sr_seed,
        FUSE_MODE: tl.constexpr,   # 0=plain, 1=relu2_fwd, 2=relu2_bwd
        USE_RHT: tl.constexpr,
        USE_SR: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        SR_COL: tl.constexpr = False,        # CroissAttn Gap #1: SR on the col (backward-consumed) operand, row stays RTN
        IS_WEIGHT: tl.constexpr = False,     # Guardrail #1: FP32 weights round to BF16 before amax/quant
        USE_GPU_SEED: tl.constexpr = False,  # effective seed = sr_seed ^ load(sr_seed_ptr) (CUDA-graph-safe)
    ):
        """Coalesced 128x64 Dual-Axis NVFP4 quantizer: Tensor-Core Q64 RHT + sm_103 PTX e2m1x4 SR!"""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        R_half64 = R_pad64 // 2
        C64 = tl.full((), C, tl.int64)
        C_half64 = C64 // 2
        nc_atoms64 = tl.full((), num_c_atoms, tl.int64)
        nr_atoms64 = tl.full((), num_r_atoms, tl.int64)
        sr_seed_u32 = tl.full((), sr_seed, tl.uint32)
        if USE_GPU_SEED:
            sr_seed_u32 = sr_seed_u32 ^ tl.load(sr_seed_ptr).to(tl.uint32)

        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        rht_mult = 2.5 if USE_RHT else 1.0
        s_glob = tl.maximum(amax_raw * (rht_mult / 2688.0), 1e-12)
        if tile_r == 0 and tile_c == 0:
            tl.store(s_global_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        if USE_RHT:
            idx64 = tl.arange(0, 64).to(tl.int64)
            Q64 = tl.load(q64_ptr + idx64[:, None] * 64 + idx64[None, :]).to(tl.bfloat16)

        outer = tl.arange(0, 128).to(tl.int64)
        swiz_2d = ((outer % 32) * 16 + (outer // 32) * 4)[:, None] + tl.arange(0, 4).to(tl.int64)[None, :]

        # --- Pass 1: Row-axis 1x16 NVFP4 (two 100%-coalesced 128x64 atoms per 128x128 CTA) ---
        if NEED_ROW:
            r_offs = tile_r * 128 + tl.arange(0, 128).to(tl.int64)
            r_mask = r_offs < R64
            r_out_mask = r_offs < R_pad64
            q_row_u16 = q_row_ptr.to(tl.pointer_type(tl.uint16))
            c_u16_stride = C_half64 // 2
            for half_c in tl.static_range(2):
                c_atom = tile_c * 2 + half_c
                if c_atom < nc_atoms64:
                    c64 = c_atom * 64 + tl.arange(0, 64).to(tl.int64)
                    m_in = r_mask[:, None] & (c64[None, :] < C64)
                    off_in = r_offs[:, None] * C64 + c64[None, :]
                    val = tl.load(x_ptr + off_in, mask=m_in, other=0.0)

                    if FUSE_MODE == 1:
                        vf = val.to(tl.float32)
                        rv = tl.maximum(vf, 0.0)
                        v_f32 = rv * rv
                        v_bf16 = v_f32.to(tl.bfloat16)
                    elif FUSE_MODE == 2:
                        vf = val.to(tl.float32)
                        dv = tl.load(da_ptr + off_in, mask=m_in, other=0.0).to(tl.float32)
                        v_f32 = tl.where(vf > 0.0, dv * (2.0 * vf), 0.0)
                        v_bf16 = v_f32.to(tl.bfloat16)
                    else:
                        v_bf16 = val.to(tl.bfloat16)
                        v_f32 = v_bf16.to(tl.float32) if (IS_WEIGHT and val.dtype == tl.float32) else val.to(tl.float32)

                    v_rot = tl.dot(v_bf16, Q64, out_dtype=tl.float32) if USE_RHT else v_f32
                    v_3d = tl.reshape(v_rot, (128, 4, 16))
                    blk_amax = tl.max(tl.abs(v_3d), axis=2)  # [128, 4]
                    s_blk_fp8 = _e4m3_ceil(tl.clamp(blk_amax * inv_6_sglob, 0.0, 448.0))
                    s_eff = s_blk_fp8.to(tl.float32) * s_glob
                    inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                    u = tl.reshape(v_3d * inv_eff[:, :, None], (128, 64))

                    c16 = c_atom * 16 + tl.arange(0, 16).to(tl.int64)
                    offs_u32 = (r_offs[:, None] * c_u16_stride + c16[None, :]).to(tl.uint32)
                    packed16 = _quant_e2m1_pack64_u16(u, sr_seed_u32, offs_u32, USE_SR=USE_SR, USE_PTX=USE_PTX)
                    tl.store(
                        q_row_u16 + r_offs[:, None] * c_u16_stride + c16[None, :],
                        packed16,
                        mask=r_out_mask[:, None] & (c16[None, :] < c_u16_stride),
                    )
                    row_atom_base = (tile_r * nc_atoms64 + c_atom) * 512
                    tl.store(s_row_u8_ptr + row_atom_base + swiz_2d, tl.cast(s_blk_fp8, tl.uint8, bitcast=True))

        # --- Pass 2: Col-axis 16x1 NVFP4 + transpose (two L1-hot 64x128 atoms per 128x128 CTA) ---
        if NEED_COL:
            c_offs = tile_c * 128 + tl.arange(0, 128).to(tl.int64)
            c_mask = c_offs < C64
            sr_seed_col_u32 = sr_seed_u32 ^ tl.full((), 0x5A5A5A5A, tl.uint32)
            q_col_u16 = q_col_t_ptr.to(tl.pointer_type(tl.uint16))
            r_u16_stride = R_half64 // 2
            for half_r in tl.static_range(2):
                r_atom = tile_r * 2 + half_r
                if r_atom < nr_atoms64:
                    r64 = r_atom * 64 + tl.arange(0, 64).to(tl.int64)
                    m_in = (r64[:, None] < R64) & c_mask[None, :]
                    off_in = r64[:, None] * C64 + c_offs[None, :]
                    val = tl.load(x_ptr + off_in, mask=m_in, other=0.0)

                    if FUSE_MODE == 1:
                        vf = val.to(tl.float32)
                        rv = tl.maximum(vf, 0.0)
                        vt_f32 = tl.trans(rv * rv)
                        vt_bf16 = vt_f32.to(tl.bfloat16)
                    elif FUSE_MODE == 2:
                        vf = val.to(tl.float32)
                        dv = tl.load(da_ptr + off_in, mask=m_in, other=0.0).to(tl.float32)
                        vt_f32 = tl.trans(tl.where(vf > 0.0, dv * (2.0 * vf), 0.0))
                        vt_bf16 = vt_f32.to(tl.bfloat16)
                    else:
                        vt_bf16 = tl.trans(val.to(tl.bfloat16))
                        vt_f32 = (
                            tl.trans(val.to(tl.bfloat16).to(tl.float32))
                            if (IS_WEIGHT and val.dtype == tl.float32)
                            else tl.trans(val.to(tl.float32))
                        )

                    vt_rot = tl.dot(vt_bf16, Q64, out_dtype=tl.float32) if USE_RHT else vt_f32
                    v_3d = tl.reshape(vt_rot, (128, 4, 16))
                    blk_amax = tl.max(tl.abs(v_3d), axis=2)
                    s_blk_fp8 = _e4m3_ceil(tl.clamp(blk_amax * inv_6_sglob, 0.0, 448.0))
                    s_eff = s_blk_fp8.to(tl.float32) * s_glob
                    inv_eff = tl.where(s_eff > 0.0, 1.0 / s_eff, 0.0)
                    u = tl.reshape(v_3d * inv_eff[:, :, None], (128, 64))

                    r16 = r_atom * 16 + tl.arange(0, 16).to(tl.int64)
                    offs_u32 = (c_offs[:, None] * r_u16_stride + r16[None, :]).to(tl.uint32)
                    packed16 = _quant_e2m1_pack64_u16(
                        u, sr_seed_col_u32, offs_u32, USE_SR=(USE_SR or SR_COL), USE_PTX=USE_PTX
                    )
                    tl.store(
                        q_col_u16 + c_offs[:, None] * r_u16_stride + r16[None, :],
                        packed16,
                        mask=c_mask[:, None] & (r16[None, :] < r_u16_stride),
                    )
                    col_atom_base = (tile_c * nr_atoms64 + r_atom) * 512
                    tl.store(s_col_u8_ptr + col_atom_base + swiz_2d, tl.cast(s_blk_fp8, tl.uint8, bitcast=True))


# =============================================================================
# 3. torch.library.custom_op Registrations (Selective AutocastCUDA + FakeTensor Safe)
# =============================================================================


def _compute_global_scale_nvfp4_pytorch(
    x: torch.Tensor,
    da: torch.Tensor | None,
    fuse_mode: int,
    use_rht: bool,
) -> torch.Tensor:
    """Pure PyTorch reference scalar FP32 global decoding scale `max(amax_upper / 2688, 1e-12)`."""
    if x.numel() == 0:
        return torch.full((1,), 1e-12, device=x.device, dtype=torch.float32)
    if fuse_mode == 1:
        amax = F.relu(x.float()).amax().square()
    elif fuse_mode == 2:
        assert da is not None
        amax = (F.relu(x.float()) * da.float().abs()).amax() * 2.0
    else:
        amax = x.float().abs().amax()
    if use_rht:
        amax = amax * 2.5
    return torch.clamp(amax / NVFP4_MAX_PRODUCT, min=1e-12).reshape(1).to(dtype=torch.float32)


def _contig_resolved(t: torch.Tensor) -> torch.Tensor:
    """Resolve lazy `.is_neg()` / `.is_conj()` views (`t.contiguous()` is a no-op on contiguous `_neg_view`!) and ensure contiguity (#1790-6c)."""
    return t.resolve_neg().resolve_conj().contiguous()


def _align16_cuda(t: torch.Tensor) -> torch.Tensor:
    """Contiguous + 16B-aligned + resolved neg/conj on CUDA so Triton always compiles the vectorized
    `tt.divisibility=16` path (0 spills, #1712-4)."""
    tc = _contig_resolved(t)
    if (
        tc.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(tc) is torch.Tensor or type(tc) is nn.Parameter)
        and (tc.data_ptr() & 15) != 0
    ):
        return tc.clone(memory_format=torch.contiguous_format)
    return tc


def _sym_pad_up(n: Any, mult: int) -> Any:
    return n + ((-n) % mult)


def _sym_ceil_div(n: Any, d: int) -> Any:
    return (n + (d - 1)) // d


def _narrow_rows_owned(t: torch.Tensor, m: Any) -> torch.Tensor:
    """Narrow leading row dimension to `m`; clone only when tracing so AOTAutograd `collect_metadata_analysis`
    (`o._base` `has_same_metadata`, pytorch#191449) never guards `m == R_pad` on multiple-of-64 trace inputs."""
    out = t.narrow(0, 0, m)
    return out.clone() if torch.compiler.is_compiling() else out


def _narrow_2d_owned(t: torch.Tensor, m: Any, n: Any) -> torch.Tensor:
    """Narrow 2D GEMM output to `[m, n]` (cropping padded `w2` width when `N % 64 != 0`, #1790-6a)."""
    out = t.narrow(0, 0, m).narrow(1, 0, n)
    if torch.compiler.is_compiling():
        return out.clone(memory_format=torch.contiguous_format)
    return out if out.is_contiguous() else out.contiguous()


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
    sr_seed_buf_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    fm = int(fuse_mode)
    if fm not in (0, 1, 2):
        raise ValueError(f"Expected fuse_mode in (0, 1, 2), got {fm}")
    if fm == 2 and (da.shape != x.shape or da.device != x.device):
        raise ValueError(f"fuse_mode=2 requires da matching x ({tuple(x.shape)}, {x.device}), got ({tuple(da.shape)}, {da.device})")
    is_w = bool(is_weight) and fm == 0
    if fm == 2:
        # Backward ReLU^2 (#1733-4): never downcast saved FP32 `h_pre` or incoming FP32 `da` under autocast!
        target_dtype = (
            torch.promote_types(x.dtype, da.dtype)
            if (x.is_floating_point() and da.is_floating_point())
            else x.dtype
        )
    else:
        target_dtype = x.dtype if is_w else _resolve_cuda_compute_dtype(x)
    xc = _align16_cuda(x.to(dtype=target_dtype) if x.dtype != target_dtype else x)
    dac = _align16_cuda(da.to(dtype=target_dtype) if (fm == 2 and da.dtype != target_dtype) else da) if fm == 2 else xc
    R, C = xc.shape
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")

    R_pad = _pad_up(R, 64) if need_col else _pad_up(R, 16)
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    num_c_atoms = _ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1

    sr_col_on = bool(use_sr_col) and bool(need_col)
    any_sr = bool(use_sr) or sr_col_on

    if (
        _HAS_TRITON
        and xc.is_cuda
        and R > 0
        and C > 0
        and xc.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        with torch.cuda.device(xc.device):
            N = R * C
            amax_i32 = torch.zeros((1,), device=xc.device, dtype=torch.int32)
            n_amax_progs = min(max(1, _ceil_div(N, 8192)), 592)
            _nvfp4_fused_amax_kernel[(n_amax_progs,)](
                xc, dac, amax_i32, N,
                FUSE_MODE=fm,
                BLOCK=8192,
                IS_WEIGHT=is_w,
                num_warps=8,
            )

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
            gpu_seed_on = bool(any_sr and (sr_seed_buf_override is not None or _lab_is_capturing(xc.device)))
            sr_seed_buf = (
                _align16_cuda(sr_seed_buf_override.reshape(-1)[:1])
                if sr_seed_buf_override is not None
                else (_lab_gpu_sr_seed_buf(xc.device) if gpu_seed_on else amax_i32)
            )
            _nvfp4_quant_dual_kernel[(num_r_tiles, num_c_tiles)](
                xc, dac, q64_mat, amax_i32, s_global,
                q_row_u8 if need_row else q_col_u8,
                s_row_u8.view(-1) if need_row else s_col_u8.view(-1),
                q_col_u8 if need_col else q_row_u8,
                s_col_u8.view(-1) if need_col else s_row_u8.view(-1),
                sr_seed_buf,
                R, R_pad, C, num_c_atoms, num_r_atoms, int(sr_seed) & 0x7FFFFFFF,
                FUSE_MODE=fm,
                USE_RHT=bool(use_rht),
                USE_SR=bool(use_sr),
                USE_PTX=use_ptx,
                NEED_ROW=bool(need_row),
                NEED_COL=bool(need_col),
                SR_COL=sr_col_on,
                IS_WEIGHT=is_w,
                USE_GPU_SEED=gpu_seed_on,
                num_warps=4 if use_rht else 8,  # non-RHT keeps FP32 [128,64] tile live -> 8 warps (0/0 B spills at L2)
            )
            return (
                q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
                s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
                q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2),
                s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn),
                s_global,
            )

    # Pure PyTorch reference fallback (#1672-5c: disable CPU/CUDA autocast; #1672-P2: 0 `.item()` sync on empty!)
    with _no_autocast():
        eff_py_seed = int(sr_seed) & 0x7FFFFFFF
        if sr_seed_buf_override is not None and any_sr and R > 0 and C > 0:
            eff_py_seed = (eff_py_seed ^ int(sr_seed_buf_override.reshape(-1)[0].item())) & 0x7FFFFFFF
        # Guardrail #1: FP32 weights round to BF16 before amax/quant (bit-matches the Triton IS_WEIGHT path).
        xin = xc.to(torch.bfloat16) if (is_w and xc.dtype == torch.float32) else xc
        s_global = _compute_global_scale_nvfp4_pytorch(xin, dac if fm == 2 else None, fm, use_rht)
        xf = xin.float()
        if fm == 1:
            xf = F.relu(xf).square()
        elif fm == 2:
            xf = torch.where(xf > 0.0, dac.float() * (2.0 * xf), torch.zeros_like(xf))
        x_pad = F.pad(xf, (0, 0, 0, R_pad - R)) if R_pad != R else xf

        if need_row:
            x_blk = x_pad.view(R_pad, C // 16, 16)
            if use_rht and x_blk.numel() > 0:
                x_blk = x_blk @ get_rht16_matrix(xc.device)
            blk_amax = x_blk.abs().amax(dim=-1)
            s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0))
            s_eff = s_blk_fp8.float() * s_global
            inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
            u = x_blk * inv_eff.unsqueeze(-1)
            if use_sr and u.numel() > 0:
                gen = torch.Generator(device=xc.device).manual_seed(eff_py_seed)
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
            if use_rht and xt_blk.numel() > 0:
                xt_blk = xt_blk @ get_rht16_matrix(xc.device)
            blk_amax = xt_blk.abs().amax(dim=-1)
            s_blk_fp8 = _ceil_e4m3_torch(torch.clamp(blk_amax / (6.0 * s_global), 0.0, 448.0))
            s_eff = s_blk_fp8.float() * s_global
            inv_eff = torch.where(s_eff > 0.0, 1.0 / s_eff, torch.zeros_like(s_eff))
            u = xt_blk * inv_eff.unsqueeze(-1)
            if (use_sr or sr_col_on) and u.numel() > 0:
                # CroissAttn Gap #1: col stream `sr_seed ^ 0x5A5A5A5A` (identical to upstream bb0530a fallback).
                gen = torch.Generator(device=xc.device).manual_seed((eff_py_seed ^ 0x5A5A5A5A) & 0x7FFFFFFF)
                nib = _quantize_e2m1_sr_pytorch(u, torch.rand(u.shape, device=xc.device, generator=gen))
            else:
                nib = _quantize_e2m1_rtn_pytorch(u)
            nib_2 = nib.view(C, R_pad // 2, 2)
            q_col = ((nib_2[..., 0] & 0x0F) | ((nib_2[..., 1] & 0x0F) << 4)).contiguous().view(torch.float4_e2m1fn_x2)
            s_col = _to_blocked_e4m3_reference(s_blk_fp8)
        else:
            q_col = torch.empty((0,), device=xc.device, dtype=torch.float4_e2m1fn_x2)
            s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e4m3fn)

    return q_row, s_row, q_col, s_col, s_global


@torch.library.custom_op("gb300_lab::nvfp4_quant_dual_v1", mutates_args=())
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
    """Single-pass Dual-Axis NVFP4 quantizer returning `(q_row, s_row, q_col_t, s_col, s_global)`."""
    return _nvfp4_quant_dual_impl(
        x, da, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col, use_sr_col, is_weight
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
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [R, C] tensor, got {tuple(x.shape)}")
    fm = int(fuse_mode)
    if fm not in (0, 1, 2):
        raise ValueError(f"Expected fuse_mode in (0, 1, 2), got {fm}")
    if fm == 2 and (da.shape != x.shape or da.device != x.device):
        raise ValueError(f"fuse_mode=2 requires da matching x ({tuple(x.shape)}, {x.device}), got ({tuple(da.shape)}, {da.device})")
    R, C = x.shape
    if need_row and (C % 64 != 0):
        raise ValueError(f"NVFP4 row quantization requires C % 64 == 0, got C={C}")
    if need_col and (C % 16 != 0):
        raise ValueError(f"NVFP4 col quantization requires C % 16 == 0, got C={C}")
    R_pad = _sym_pad_up(R, 64) if need_col else _sym_pad_up(R, 16)
    num_r_tiles = _sym_ceil_div(R_pad, 128)
    num_c_tiles = _sym_ceil_div(C, 128)
    num_c_atoms = _sym_ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1
    q_row = torch.empty((R_pad, C // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_row = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_row else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    q_col = torch.empty((C, R_pad // 2), device=x.device, dtype=torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=x.device, dtype=torch.float4_e2m1fn_x2)
    s_col = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x.device, dtype=torch.float8_e4m3fn) if need_col else torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn)
    s_global = torch.empty((1,), device=x.device, dtype=torch.float32)
    return q_row, s_row, q_col, s_col, s_global


def _nvfp4_quant_dual_autocast_cuda(
    _keyset,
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
    # Guardrail #1 (#1615-B1-4a) + #1733-4: exempt ALL weight operands (`is_weight`, fuse_mode 0) AND backward
    # `fuse_mode == 2` (`relu2_bwd`) so saved FP32 `h_pre` / FP32 `da` and BF16 `65536.0` weights never narrow!
    keep_native = (bool(is_weight) and int(fuse_mode) == 0) or int(fuse_mode) == 2
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and x.dtype != dt and not keep_native) else x
        da_c = da
        return _nvfp4_quant_dual_v1._opoverload(
            x_c, da_c, fuse_mode, use_rht, use_sr, sr_seed, need_row, need_col, use_sr_col, is_weight
        )


_nvfp4_quant_dual_v1._lib.impl(
    _nvfp4_quant_dual_v1._name,
    _nvfp4_quant_dual_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


def _nvfp4_quant_row_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_row, s_row, _qc, _sc, s_g = _nvfp4_quant_dual_v1(
        x, da, fuse_mode, use_rht, use_sr, sr_seed, True, False, False, bool(is_weight)
    )
    return q_row, s_row, s_g


def _nvfp4_quant_col_t_v1(
    x: torch.Tensor,
    da: torch.Tensor,
    fuse_mode: int,
    use_rht: bool,
    use_sr: bool,
    sr_seed: int,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _qr, _sr, q_col, s_col, s_g = _nvfp4_quant_dual_v1(
        x, da, fuse_mode, use_rht, use_sr, sr_seed, False, True, bool(use_sr_col), bool(is_weight)
    )
    return q_col, s_col, s_g


@torch.library.custom_op("gb300_lab::nvfp4_quant_dual_seeded_v1", mutates_args=())
def _nvfp4_quant_dual_seeded_v1(
    x: torch.Tensor,
    aux: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic Dual-Axis NVFP4 quantizer taking explicit `int32[1]` `eff_seed_buf` (`draw_eff_sr_seed_v1` output)
    so AOT activation checkpointing saves ONLY the 4-byte seed tensor and recomputes the quantized outputs cleanly."""
    if eff_seed_buf.dtype != torch.int32 or eff_seed_buf.numel() < 1 or eff_seed_buf.device != x.device:
        raise ValueError(
            f"Expected int32[>=1] eff_seed_buf on {x.device}, got {eff_seed_buf.dtype} {tuple(eff_seed_buf.shape)} on {eff_seed_buf.device}"
        )
    return _nvfp4_quant_dual_impl(
        x, aux, act_mode, use_rht, use_sr, 0, need_row, need_col, use_sr_col, is_weight,
        sr_seed_buf_override=eff_seed_buf,
    )


@_nvfp4_quant_dual_seeded_v1.register_fake
def _(
    x: torch.Tensor,
    aux: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    if eff_seed_buf.dtype != torch.int32 or eff_seed_buf.numel() < 1 or eff_seed_buf.device != x.device:
        raise ValueError(
            f"Expected int32[>=1] eff_seed_buf on {x.device}, got {eff_seed_buf.dtype} {tuple(eff_seed_buf.shape)} on {eff_seed_buf.device}"
        )
    return _nvfp4_quant_dual_v1(x, aux, act_mode, use_rht, use_sr, 0, need_row, need_col, use_sr_col, is_weight)


def _nvfp4_quant_dual_seeded_autocast_cuda(
    _keyset,
    x: torch.Tensor,
    aux: torch.Tensor,
    eff_seed_buf: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
):
    dt = torch.get_autocast_dtype("cuda")
    keep_native = (bool(is_weight) and int(act_mode) == 0) or int(act_mode) == 2
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and x.dtype != dt and not keep_native) else x
        return _nvfp4_quant_dual_seeded_v1._opoverload(
            x_c, aux, eff_seed_buf, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
        )


_nvfp4_quant_dual_seeded_v1._lib.impl(
    _nvfp4_quant_dual_seeded_v1._name,
    _nvfp4_quant_dual_seeded_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op(
    "gb300_lab::nvfp4_quant_dual_auto_sr_v1", mutates_args=(), tags=(torch.Tag.nondeterministic_seeded,)
)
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
    """Opaque custom_op wrapper drawing `_next_sr_seed()` at runtime -> 0 Dynamo recompiles & 0 HOP side-effect breaks!"""
    draw = bool(use_sr or (use_sr_col and need_col))
    gpu_seed_on = bool(draw and x.is_cuda and _lab_is_capturing(x.device))
    seed, snap = _ckpt_draw_or_replay_sr(draw, x.device, gpu_seed_on)
    if snap is not None:
        return _nvfp4_quant_dual_impl(
            x, aux, act_mode, use_rht, use_sr, seed, need_row, need_col, use_sr_col, is_weight,
            sr_seed_buf_override=snap,
        )
    return _nvfp4_quant_dual_v1(x, aux, act_mode, use_rht, use_sr, seed, need_row, need_col, use_sr_col, is_weight)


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


def _nvfp4_quant_dual_auto_sr_autocast_cuda(
    _keyset,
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
    keep_native = (bool(is_weight) and int(act_mode) == 0) or int(act_mode) == 2  # Guardrail #1 + #1733-4
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        x_c = x.to(dtype=dt) if (x.is_cuda and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and x.dtype != dt and not keep_native) else x
        return _nvfp4_quant_dual_auto_sr_v1._opoverload(
            x_c, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
        )


_nvfp4_quant_dual_auto_sr_v1._lib.impl(
    _nvfp4_quant_dual_auto_sr_v1._name,
    _nvfp4_quant_dual_auto_sr_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)
_register_effectful_op(torch.ops.gb300_lab.nvfp4_quant_dual_auto_sr_v1.default, _EffectType.ORDERED)
_ORIG_NVFP4_QUANT_DUAL_AUTO_SR_V1 = _nvfp4_quant_dual_auto_sr_v1


def _exec_nvfp4_quant_dual_auto_sr(
    x: torch.Tensor,
    aux: torch.Tensor,
    gpu_seed_buf: torch.Tensor,
    act_mode: int,
    use_rht: bool,
    use_sr: bool,
    need_row: bool,
    need_col: bool,
    use_sr_col: bool = False,
    is_weight: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decomposed `draw_eff_sr_seed_v1(gpu_seed_buf)` + `nvfp4_quant_dual_seeded_v1` path:
    1) Creates an explicit dataflow edge from `gpu_seed_buf` after `lab_advance_gpu_sr_seed_if_capturing` (#1615-B1-3b).
    2) Saves ONLY 4 bytes (`int32[1]` seed) across compiled `checkpoint(use_reentrant=False)` while recomputing the
       quantized tensors (#1615-B1-1).
    3) Preserves any external shim installed on `_nvfp4_quant_dual_auto_sr_v1` (e.g. `compile_stem`)."""
    if _nvfp4_quant_dual_auto_sr_v1 is not _ORIG_NVFP4_QUANT_DUAL_AUTO_SR_V1:
        return _nvfp4_quant_dual_auto_sr_v1(
            x, aux, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
        )
    draw = bool(use_sr or (use_sr_col and need_col))
    eff_seed = _draw_eff_sr_seed_v1(gpu_seed_buf, draw, False)
    return _nvfp4_quant_dual_seeded_v1(
        x, aux, eff_seed, act_mode, use_rht, use_sr, need_row, need_col, use_sr_col, is_weight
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


# =============================================================================
# 4. Autograd Function: Fused NVFP4 ReLU^2 MLP (RHT + Backward SR, Zero Stale Cache!)
# =============================================================================

_SR_STEP_COUNTER: int = 1337


def _next_sr_seed() -> int:
    """Next host SR seed. Delegates to upstream `second_opt.vos.nvfp4_mlp._next_sr_seed` when present so lab NVFP4
    SR shares upstream's single per-DDP-rank stream (`seed_nvfp4_sr_rank`); the local LCG is only the fallback."""
    up_fn = getattr(_up_nv4m, "_next_sr_seed", None)
    if callable(up_fn):
        return int(up_fn())
    global _SR_STEP_COUNTER
    _SR_STEP_COUNTER = (_SR_STEP_COUNTER * 1664525 + 1013904223) & 0x7FFFFFFF
    return _SR_STEP_COUNTER


def _fake_nvfp4_relu2_mlp_m3(
    x_2d: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    use_rht: bool,
    use_bwd_sr: bool,
    need_dx: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> torch.Tensor:
    M, N = int(x_2d.shape[0]), int(w2.shape[0])
    any_bwd = bool(need_dx or need_dw1 or need_dw2)
    oob = _find_oob_initialized_cuda_fake_m1(x_2d, w1, w2)
    if oob is not None:
        return _make_oob_fake_out_m1(oob, (M, N), torch.bfloat16, any_bwd)
    grad_ctx = contextlib.nullcontext() if any_bwd else torch.no_grad()
    with _no_autocast(), grad_ctx:
        xd = _prep_fake_grad_arg_m1(x_2d, bool(need_dx))
        w1d = _prep_fake_grad_arg_m1(w1, bool(need_dw1))
        w2d = _prep_fake_grad_arg_m1(w2, bool(need_dw2))
        acc_dt = torch.float64 if any(t.dtype == torch.float64 for t in (xd, w1d, w2d)) else torch.float32
        a = torch.relu(F.linear(xd.to(acc_dt), w1d.to(acc_dt))).square()
        return F.linear(a, w2d.to(acc_dt)).to(dtype=torch.bfloat16)


@_split_autograd_proxy_m1(_fake_nvfp4_relu2_mlp_m3)
class _NVFP4ReLU2MLPFn:
    """Native Blackwell `NVFP4` `w2(relu^2(w1(x)))` with 16x16 RHT & unbiased backward SR."""

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,      # [M, K] bf16/fp32
        w1: torch.Tensor,        # [H, K] fp32/bf16
        w2: torch.Tensor,        # [N, H] fp32/bf16 (N % 16 == 0)
        use_rht: bool,
        use_bwd_sr: bool,
        need_dx: bool,
        need_dw1: bool,
        need_dw2: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        M = x_2d.shape[0]
        N = w2.shape[0]
        need_dh = bool(need_dx or need_dw1)
        need_bwd = bool(need_dh or need_dw2)
        empty = x_2d.new_empty((0,))
        # CroissAttn Gap #1 (bb0530a): col operands (saved for dW/dX) SR'd with fresh seeds; row operands stay RTN.
        sr_col = _fwd_col_sr(use_bwd_sr)
        sbuf = _lab_sr_seed_buf_for_tensor(x_2d)

        with _no_autocast():
            if need_bwd and bool(use_bwd_sr) and x_2d.is_cuda:
                if torch.compiler.is_compiling() or _lab_is_capturing(x_2d.device, x_2d):
                    _ = _lab_advance_gpu_sr_seed_if_capturing(sbuf)
            # 1. Single-pass Dual-Axis NVFP4 quant for X & W1 (reads X and W1 ONCE!)
            x_row, sx_row, x_col_t, sx_col, sx_g = _exec_nvfp4_quant_dual_auto_sr(
                x_2d, empty, sbuf, 0, use_rht, False, True, need_dw1, sr_col, False
            )
            w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _exec_nvfp4_quant_dual_auto_sr(
                w1, empty, sbuf, 0, use_rht, False, True, need_dx, sr_col, True
            )
            h_pre_pad = _nvfp4_scaled_mm(x_row, sx_row, sx_g, w1_row.t(), sw1_row, sw1_g)
            h_pre = _narrow_rows_owned(h_pre_pad, M)

            # 2. Single-pass Fused ReLU^2 + Dual-Axis RHT NVFP4 quant for h_pre & W2 (ZERO BF16 `a` round-trip!)
            a_row, sa_row, a_col_t, sa_col, sa_g = _exec_nvfp4_quant_dual_auto_sr(
                h_pre, empty, sbuf, 1, use_rht, False, True, need_dw2, sr_col, False
            )
            w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _exec_nvfp4_quant_dual_auto_sr(
                w2, empty, sbuf, 0, use_rht, False, True, need_dh, sr_col, True
            )
            y = _narrow_2d_owned(_nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g), M, N)

        # #1672-2a & #1680-2: Do NOT save `sbuf` in `save_for_backward` (eliminating multi-MLP saved-tensor VC hazards),
        # and only save tensors when `ctx.needs_input_grad` is active (reentrant Pass 1 runs under `no_grad`).
        if need_bwd and any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(
                h_pre if need_dh else empty,
                x_col_t, sx_col, sx_g,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.meta = (M, N, bool(use_rht), bool(use_bwd_sr), x_2d.dtype, w1.dtype, w2.dtype)
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw1 = bool(ctx.needs_input_grad[1])
        need_dw2 = bool(ctx.needs_input_grad[2])
        need_dh = need_dx or need_dw1
        if grad_out is None or not (need_dh or need_dw2):
            return (None,) * 8

        (
            h_pre,
            x_col_t, sx_col, sx_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        M, N, use_rht, use_bwd_sr, x_dtype, w1_dtype, w2_dtype = ctx.meta
        dy = _contig_resolved(grad_out)
        sbuf = _lab_sr_seed_buf_for_tensor(dy)
        empty = dy.new_empty((0,))

        dx = None
        dw1 = None
        dw2 = None
        with _no_autocast():
            # #1790-6a: When `N % 64 != 0` (e.g. `w2=(16, 64)`), right-pad `dy` to `N_pad = pad64(N)` (`N % 16 == 0`
            # keeps `Q64 = block_diag(Q16x4)` orthogonal per 16-col block with zero cross-talk or amax shift!).
            N_pad = _sym_pad_up(N, 64)
            dy_in = F.pad(dy, (0, N_pad - N)) if N != N_pad else dy
            # Single-pass Dual-Axis SR NVFP4 quant for dY (reads dY ONCE!)
            dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _exec_nvfp4_quant_dual_auto_sr(
                dy_in, empty, sbuf, 0, use_rht, use_bwd_sr, need_dh, need_dw2
            )
            if need_dw2:
                dw2_mm_dt = torch.float32 if w2_dtype != torch.bfloat16 else torch.bfloat16
                dw2_raw = _nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_mm_dt)
                dw2_crop = _narrow_rows_owned(dw2_raw, N) if dw2_raw.shape[0] != N else dw2_raw
                dw2 = dw2_crop.to(dtype=w2_dtype) if dw2_crop.dtype != w2_dtype else dw2_crop

            if need_dh:
                da_pad = _nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                da = _narrow_rows_owned(da_pad, M)

                # Single-pass Fused ReLU^2 bwd + Dual-Axis SR NVFP4 quant (reads h_pre & da ONCE!)
                dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _exec_nvfp4_quant_dual_auto_sr(
                    h_pre, da, sbuf, 2, use_rht, use_bwd_sr, need_dx, need_dw1
                )
                if need_dx:
                    dx_pad = _nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    dx = _narrow_rows_owned(dx_pad, M)
                    if dx.dtype != x_dtype:
                        dx = dx.to(dtype=x_dtype)

                if need_dw1:
                    dw1_mm_dt = torch.float32 if w1_dtype != torch.bfloat16 else torch.bfloat16
                    dw1_raw = _nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, x_col_t.t(), sx_col, sx_g, output_dtype=dw1_mm_dt)
                    dw1 = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw

        return dx, dw1, dw2, None, None, None, None, None


def nvfp4_relu2_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
) -> torch.Tensor:
    """Functional Blackwell `NVFP4` `w2(relu^2(w1(x)))` supporting arbitrary leading dims."""
    if x.ndim < 1:
        raise ValueError(f"Expected x.ndim >= 1, got {tuple(x.shape)}")
    orig_shape = x.shape
    K = int(orig_shape[-1])
    if K <= 0 or (K % 64 != 0):
        raise ValueError(f"Expected K > 0 and K % 64 == 0, got K={K}")
    if (
        w1.ndim != 2
        or w2.ndim != 2
        or int(w1.shape[1]) != K
        or int(w2.shape[1]) != int(w1.shape[0])
        or (int(w1.shape[0]) % 64 != 0)
        or (int(w2.shape[0]) <= 0)
        or (int(w2.shape[0]) % 16 != 0)
        or w1.device != x.device
        or w2.device != x.device
    ):
        raise ValueError(
            f"Invalid NVFP4 MLP weights w1={tuple(w1.shape)}@{w1.device}, w2={tuple(w2.shape)}@{w2.device} for K={K}@{x.device}"
        )
    req_dx = bool(x.requires_grad)
    req_dw1 = bool(w1.requires_grad)
    req_dw2 = bool(w2.requires_grad)
    M = x.numel() // K
    grad_en = torch.is_grad_enabled() or _in_reentrant_ckpt_pass1_lab()
    oob_fake = _has_oob_initialized_cuda_fake_m1(x, w1, w2)
    with (torch.no_grad() if oob_fake else contextlib.nullcontext()):
        target_dtype = _resolve_cuda_compute_dtype(x)
        x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
        x_2d = _contig_resolved(x_in.reshape(M, K))
        w1c = _contig_resolved(w1)
        w2_src = w2.clone() if w2 is w1 else w2
        w2c = _contig_resolved(w2_src)
        y_2d = _NVFP4ReLU2MLPFn.apply(
            x_2d, w1c, w2c, bool(use_rht), bool(use_bwd_sr),
            bool(grad_en and req_dx),
            bool(grad_en and req_dw1),
            bool(grad_en and req_dw2),
        )
        y_out = y_2d.view(*orig_shape[:-1], w2c.shape[0])
    if oob_fake:
        y_out = _finalize_oob_fake_out_m1(y_out, bool(grad_en and (req_dx or req_dw1 or req_dw2)))
    return y_out


# =============================================================================
# 5. Drop-In Selective NVFP4 MLP Subclass & Patcher (`blocks[0..6]` Only!)
# =============================================================================


class NVFP4ReLU2MLP(VOSMLP):
    """Drop-in `VOSMLP` executing native Blackwell `NVFP4` (`BlockWise1x16` + RHT + bwd SR).

    - Preserves `self.w1` and `self.w2` as original `FP8Linear(nn.Linear)` modules (`NorMuon` /
      `PowerModelEMA` / `state_dict` 100% unchanged).
    - Cleanly falls back to BF16 during the final 10% cooldown via `set_fp8_enabled(model, False)`,
      `set_nvfp4_enabled(model, False)`, `mlp.nvfp4_active = False`, `mlp.fp8_active = False`,
      or `model.eval()`.
    """

    nvfp4_active: bool = True
    fp8_active: bool = True
    nvfp4_use_rht: bool = True
    nvfp4_use_bwd_sr: bool = True
    nvfp4_min_m: int = 4096
    nvfp4_min_dim: int = 512
    _skip_fused_norm2_mxfp8: bool = True  # Prevent P0-K3 norm2->MXFP8 from bypassing NVFP4!

    def _can_use_nvfp4(self, x: torch.Tensor, M: int) -> bool:
        if not getattr(self, "nvfp4_active", True) or not getattr(self, "fp8_active", True):
            return False
        if self.w3 is not None or not self.training:
            return False
        if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32):
            return False
        w1, w2 = self.w1, self.w2
        if w1.bias is not None or w2.bias is not None:
            return False
        if isinstance(w1, FP8Linear) and not w1.fp8_enabled:
            return False
        if isinstance(w2, FP8Linear) and not w2.fp8_enabled:
            return False
        if _has_custom_linear(w1) or _has_custom_linear(w2):
            return False
        K, H = w1.in_features, w1.out_features
        if w2.in_features != H or w2.out_features <= 0 or (w2.out_features % 16 != 0):
            return False
        min_m = max(int(self.nvfp4_min_m), w1.fp8_cfg.min_m) if isinstance(w1, FP8Linear) else int(self.nvfp4_min_m)
        min_d = max(int(self.nvfp4_min_dim), w1.fp8_cfg.effective_min_dim) if isinstance(w1, FP8Linear) else int(self.nvfp4_min_dim)
        if M < min_m or min(K, H) < min_d:
            return False
        if (K % 64 != 0) or (H % 64 != 0):
            return False
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w3 is not None:
            return super().forward(x)
        if not getattr(self, "nvfp4_active", True) or not getattr(self, "fp8_active", True):
            # #1672-6c & #1733-6 & #1790-5c: Preserve child `w1`/`w2` hooks, global hooks, and custom `forward` overrides during BF16 cooldown!
            if _has_custom_linear(self.w1) or _has_custom_linear(self.w2):
                w1_m, w2_m = self.w1, self.w2
                p1 = w1_m.fp8_enabled if isinstance(w1_m, FP8Linear) else None
                p2 = w2_m.fp8_enabled if isinstance(w2_m, FP8Linear) else None
                try:
                    if isinstance(w1_m, FP8Linear):
                        w1_m.fp8_enabled = False
                    if isinstance(w2_m, FP8Linear):
                        w2_m.fp8_enabled = False
                    return w2_m(_relu2(w1_m(x)))
                finally:
                    if isinstance(w1_m, FP8Linear) and p1 is not None:
                        w1_m.fp8_enabled = p1
                    if isinstance(w2_m, FP8Linear) and p2 is not None:
                        w2_m.fp8_enabled = p2
            # Explicit 10% BF16 cooldown toggle (#1790-3c: honor active CPU/CUDA autocast dtype; never narrow FP32/BF16 weights to FP16!)
            dev_type = x.device.type
            all_dts = [x.dtype, self.w1.weight.dtype, self.w2.weight.dtype]
            if self.w1.bias is not None:
                all_dts.append(self.w1.bias.dtype)
            if self.w2.bias is not None:
                all_dts.append(self.w2.bias.dtype)
            if torch.float64 in all_dts:
                dt = torch.float64
            elif dev_type in ("cuda", "cpu") and torch.is_autocast_enabled(dev_type):
                dt = torch.get_autocast_dtype(dev_type)
            elif x.dtype == torch.float16 and any(d in (torch.bfloat16, torch.float32) for d in all_dts):
                dt = torch.float32
            else:
                dt = x.dtype
            with _no_autocast():
                x_c = x.to(dtype=dt) if x.dtype != dt else x
                w1 = self.w1.weight.to(dtype=dt) if self.w1.weight.dtype != dt else self.w1.weight
                b1 = self.w1.bias.to(dtype=dt) if (self.w1.bias is not None and self.w1.bias.dtype != dt) else self.w1.bias
                w2 = self.w2.weight.to(dtype=dt) if self.w2.weight.dtype != dt else self.w2.weight
                b2 = self.w2.bias.to(dtype=dt) if (self.w2.bias is not None and self.w2.bias.dtype != dt) else self.w2.bias
                return F.linear(_relu2(F.linear(x_c, w1, b1)), w2, b2)
        K = x.shape[-1]
        M = x.numel() // K
        if not self._can_use_nvfp4(x, M):
            w1, w2 = self.w1, self.w2
            if (
                isinstance(w1, FP8Linear)
                and isinstance(w2, FP8Linear)
                and w1.fp8_cfg.recipe == "mxfp8"
                and w2.fp8_cfg.recipe == "mxfp8"
                and w1.bias is None
                and w2.bias is None
                and not _has_custom_linear(w1)
                and not _has_custom_linear(w2)
                and w1._can_use_fp8(x, M)
                and w2._can_use_fp8(x, M)
            ):
                target_dtype = _resolve_cuda_compute_dtype(x)
                x_in = x.to(dtype=target_dtype) if (x.is_cuda and x.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else x
                return fused_relu2_mxfp8_mlp(_contig_resolved(x_in), _contig_resolved(w1.weight), _contig_resolved(w2.weight))
            return super().forward(x)
        # Pass raw `x` directly into `nvfp4_relu2_mlp` so `x.requires_grad` is captured BEFORE any autocast `.to()` (#1790-2c)!
        return nvfp4_relu2_mlp(
            x,
            self.w1.weight,
            self.w2.weight,
            use_rht=bool(getattr(self, "nvfp4_use_rht", True)),
            use_bwd_sr=bool(getattr(self, "nvfp4_use_bwd_sr", True)),
        )


def patch_vos_mlp_nvfp4(
    model: nn.Module,
    *,
    skip_last_n_blocks: int = 1,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    min_m: int = 4096,
    min_dim: int = 512,
) -> dict[str, int]:
    """Surgically patch ONLY `blocks[0 .. n_layers - skip_last_n_blocks - 1]` ReLU^2 MLPs to NVFP4.

    On 8-layer `corrgdn2_v2_2048_l8` with `skip_last_n_blocks=1`, converts **strictly `blocks[0..6]`**
    MLPs (`w1`, `w2`) to native Blackwell `NVFP4`, keeping `block 7` and all mixers in MXFP8/BF16!
    """
    vos = _unwrap_known_wrapper(model)

    patched = 0
    skipped = 0
    _TOUCHED_ATTRS = (
        "nvfp4_active",
        "fp8_active",
        "nvfp4_use_rht",
        "nvfp4_use_bwd_sr",
        "nvfp4_min_m",
        "nvfp4_min_dim",
        "_skip_fused_norm2_mxfp8",
    )

    def _patch_one(mlp_raw: VOSMLP) -> None:
        nonlocal patched, skipped
        mlp = _unwrap_known_wrapper(mlp_raw)
        if not isinstance(mlp, VOSMLP):
            return
        if (
            ("forward" in mlp.__dict__)
            or (
                type(mlp) not in (VOSMLP, NVFP4ReLU2MLP, FusedReLU2MXFP8MLP)
                and type(mlp).forward is not VOSMLP.forward
            )
            or mlp.w3 is not None
            or (mlp.w1.in_features % 64 != 0)
            or (mlp.w1.out_features % 64 != 0)
            or (mlp.w2.in_features != mlp.w1.out_features)
            or (mlp.w2.out_features <= 0)
            or (mlp.w2.out_features % 16 != 0)
        ):
            skipped += 1
            return
        if mlp.w1.weight.is_cuda and not _is_fake_or_abstract_tensor(mlp.w1.weight) and torch.cuda.is_available():
            _init_or_sanitize_sr_seed_buf_eager(_norm_cuda_device(mlp.w1.weight.device))
        if type(mlp) is not NVFP4ReLU2MLP:
            mlp._orig_nvfp4_mlp_attrs = {  # type: ignore[attr-defined]
                k: (True, mlp.__dict__[k]) if k in mlp.__dict__ else (False, None) for k in _TOUCHED_ATTRS
            }
            mlp._orig_nvfp4_mlp_cls = mlp.__class__  # type: ignore[attr-defined]
            mlp._patched_by_vos_mlp_nvfp4 = True  # type: ignore[attr-defined]
            mlp.__class__ = NVFP4ReLU2MLP
        mlp.nvfp4_active = True
        mlp.fp8_active = True
        mlp.nvfp4_use_rht = bool(use_rht)
        mlp.nvfp4_use_bwd_sr = bool(use_bwd_sr)
        mlp.nvfp4_min_m = int(min_m)
        mlp.nvfp4_min_dim = int(min_dim)
        mlp._skip_fused_norm2_mxfp8 = True
        patched += 1

    if isinstance(vos, VOSMLP):
        _patch_one(vos)
        return {"patched": patched, "skipped": skipped}

    def _dedup_blocks(raw_blks: list[nn.Module]) -> list[nn.Module]:
        out: list[nn.Module] = []
        seen_b: set[int] = set()
        for b in raw_blks:
            ub = _unwrap_known_wrapper(b)
            if id(ub) not in seen_b:
                seen_b.add(id(ub))
                out.append(ub)
        return out

    if hasattr(vos, "iter_matrix_blocks"):
        blocks = _dedup_blocks([blk for _idx, _prefix, blk in vos.iter_matrix_blocks()])
        n_total = len(blocks)
        cutoff = max(0, n_total - int(skip_last_n_blocks))
        for idx, blk in enumerate(blocks):
            mlp = _unwrap_known_wrapper(getattr(blk, "mlp", blk)) if hasattr(blk, "mlp") else None
            if isinstance(mlp, VOSMLP):
                if idx < cutoff:
                    _patch_one(mlp)
                else:
                    skipped += 1
        return {"patched": patched, "skipped": skipped}

    if hasattr(vos, "blocks") and isinstance(vos.blocks, nn.ModuleList):
        blocks = _dedup_blocks(list(vos.blocks))
        n_total = len(blocks)
        cutoff = max(0, n_total - int(skip_last_n_blocks))
        for idx, blk in enumerate(blocks):
            mlp = _unwrap_known_wrapper(getattr(blk, "mlp", blk)) if hasattr(blk, "mlp") else None
            if isinstance(mlp, VOSMLP):
                if idx < cutoff:
                    _patch_one(mlp)
                else:
                    skipped += 1
        return {"patched": patched, "skipped": skipped}

    # Sub-containers holding `.blocks` / `iter_matrix_blocks` (e.g. wrapper with `self.module = nn.Identity()`, #1672-P2):
    sub_blocks: list[nn.Module] = []
    seen_sub: set[int] = set()
    for mod in _iter_unique_unwrapped_modules(vos):
        if mod is vos:
            continue
        if hasattr(mod, "iter_matrix_blocks"):
            for _idx, _prefix, b in mod.iter_matrix_blocks():
                ub = _unwrap_known_wrapper(b)
                if id(ub) not in seen_sub:
                    seen_sub.add(id(ub))
                    sub_blocks.append(ub)
        elif hasattr(mod, "blocks") and isinstance(mod.blocks, nn.ModuleList):
            for b in mod.blocks:
                ub = _unwrap_known_wrapper(b)
                if id(ub) not in seen_sub:
                    seen_sub.add(id(ub))
                    sub_blocks.append(ub)
    if sub_blocks:
        cutoff = max(0, len(sub_blocks) - int(skip_last_n_blocks))
        for idx, blk in enumerate(sub_blocks):
            mlp = _unwrap_known_wrapper(getattr(blk, "mlp", blk)) if hasattr(blk, "mlp") else None
            if isinstance(mlp, VOSMLP):
                if idx < cutoff:
                    _patch_one(mlp)
                else:
                    skipped += 1
        return {"patched": patched, "skipped": skipped}

    for mod in _iter_unique_unwrapped_modules(vos):
        if isinstance(mod, VOSMLP):
            _patch_one(mod)
    return {"patched": patched, "skipped": skipped}


def set_nvfp4_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle NVFP4 on/off dynamically (e.g. final 10% BF16 cooldown) with zero recompilation."""
    count = 0
    for mod in _iter_unique_unwrapped_modules(model):
        if isinstance(mod, NVFP4ReLU2MLP):
            mod.nvfp4_active = bool(enabled)
            count += 1
    return count


def unpatch_vos_mlp_nvfp4(model: nn.Module) -> int:
    """Restore ONLY `patch_vos_mlp_nvfp4`-upgraded `NVFP4ReLU2MLP` instances back to their original class and exact
    prior instance attributes (never clobbering `Wave6NVFP4ReLU2MLP` subclasses or standalone `NVFP4ReLU2MLP(...)`, #1672-P2, #1787-4)."""
    restored = 0
    for mod in _iter_unique_unwrapped_modules(model):
        if type(mod) is NVFP4ReLU2MLP and getattr(mod, "_patched_by_vos_mlp_nvfp4", False):
            orig_cls = getattr(mod, "_orig_nvfp4_mlp_cls", VOSMLP)
            orig_attrs: dict[str, tuple[bool, Any]] | None = getattr(mod, "_orig_nvfp4_mlp_attrs", None)
            mod.__class__ = orig_cls
            for attr in (
                "nvfp4_active",
                "fp8_active",
                "nvfp4_use_rht",
                "nvfp4_use_bwd_sr",
                "nvfp4_min_m",
                "nvfp4_min_dim",
                "_skip_fused_norm2_mxfp8",
            ):
                if orig_attrs is not None and attr in orig_attrs:
                    had_attr, prev_val = orig_attrs[attr]
                    if had_attr:
                        setattr(mod, attr, prev_val)
                    elif attr in mod.__dict__:
                        del mod.__dict__[attr]
                elif attr in mod.__dict__:
                    del mod.__dict__[attr]
            for meta_attr in ("_orig_nvfp4_mlp_cls", "_orig_nvfp4_mlp_attrs", "_patched_by_vos_mlp_nvfp4"):
                if meta_attr in mod.__dict__:
                    del mod.__dict__[meta_attr]
            restored += 1
    return restored


__all__ = [
    "NVFP4ReLU2MLP",
    "NVFP4_E2M1_MAX",
    "NVFP4_MAX_PRODUCT",
    "NVFP4_SCALE_E4M3_MAX",
    "dequantize_nvfp4_reference",
    "get_rht16_matrix",
    "nvfp4_relu2_mlp",
    "patch_vos_mlp_nvfp4",
    "reset_lab_gpu_sr_seed_bufs",
    "set_nvfp4_enabled",
    "set_nvfp4_fwd_col_sr",
    "unpatch_vos_mlp_nvfp4",
]
