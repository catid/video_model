"""Track 1 Wave 2 (W3-W2): Native Blackwell `sm_103` `cuDNN 9.26` FP8 FlashAttention (`fwd+bwd`).

Breaks the pure Triton 3.9 `sm_103` warp-specialization ceiling (`3.71/30.46 ms`) without any
external `flash-attn` pip install, CuTe-DSL JIT, or variable-aspect val hangs by directly driving
NVIDIA `cuDNN 9.26`'s native Blackwell FP8 SDPA runtime-compiled fusion engines (`libcudnn_graph.so.9`,
`CUDNN_SDPA_FORT_NATIVE_SDPA_10X_RUNTIME_FUSION_ENGINE`):

  - **Forward (`CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR`):**
    Native `sm_103` `tcgen05` FP8 FlashAttention with BF16 output (`0 B` workspace, `~2,800–2,880 TF`,
    **`1.45–1.53×` faster than PyTorch cuDNN BF16** on `384²`, `512² T=8`, and `512² T=16`!).
  - **Backward (20-node cuDNN v9 FP8 SDPA `OPERATIONGRAPH`):**
    Native `sm_103` FP8 backward producing BF16 `dQ, dK, dV` with scale-invariant dynamic `dS`
    scaling (safe across 30+ orders of magnitude of gradient norm `1e-12..1e+12`) and transient
    workspace allocation (**`0 B` persistent GPU VRAM!**).
  - **Fused Zero-Alloc Pure-Triton Per-Tensor FP8 Quantizer:**
    Computes IEEE-754 bit-ordered `atomic_max` + FP8 E4M3 cast in place while preserving both
    `BHLD` contiguous and `BLHD_transposed` (`FA3D`) layouts (zero `.float()` copy, zero transpose
    copy, ~`0.05 ms` total!).
  - **Activation VRAM Savings:**
    Autograd saves `(q_fp8, k_fp8, v_fp8)` in 1-byte FP8 instead of 2-byte BF16 -> **`-0.80 GiB`
    saved activation VRAM across 4 `FA3D` layers at `512²`!**
  - **Strict Static Training Shape Guard (`STATIC_TRAIN_LS`):**
    Runs native `cuDNN 9.26` FP8 ONLY on static training sequence lengths (covering `384²/512²`
    `T=8/T=16`, `SPRINT-VOS`, and `AsymKV`); immediately falls back to eager PyTorch cuDNN BF16
    SDPA on `eval()`, variable-aspect validation (`L=6152`, `5384`), BF16 cooldown
    (`set_fp8_enabled(model, False)`), GQA, causal/masked, or `D != 128`.
"""

from __future__ import annotations

import contextlib
import copy as _py_copy
import ctypes
import itertools
import math
import os
import sys
import threading
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear

from .fa3d_fused_prep import (
    FusedPrepFlashAttention3D,
    _iter_unique_raw_modules as _fa3d_iter_unique_raw_modules,
    patch_fa3d_fused_prep,  # noqa: F401 (re-export compat)
)

try:
    from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

    _HAS_ORDERED_EFFECTS = True
except Exception:  # pragma: no cover
    _EffectType = None  # type: ignore[assignment]
    _register_effectful_op = None  # type: ignore[assignment]
    _HAS_ORDERED_EFFECTS = False

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_LOWER_PRECISION_FP_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _is_cudnn_fake_tensor(t: Any) -> bool:
    return isinstance(t, torch._subclasses.FakeTensor)


def _cudnn_dev_ctx(t: torch.Tensor) -> Any:
    return torch.cuda.device(t.device) if (t.is_cuda and not _is_cudnn_fake_tensor(t)) else contextlib.nullcontext()


def _cudnn_resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Resolve CUDA compute dtype under autocast over `LowerPrecisionFp` only (preserving `float64`)."""
    if x.is_cuda and torch.is_autocast_enabled("cuda") and x.dtype in _LOWER_PRECISION_FP_DTYPES:
        return torch.get_autocast_dtype("cuda")
    return x.dtype


# =============================================================================
# 1. Static Shape Guards & cuDNN 9.26 Backend Constants
# =============================================================================

STATIC_TRAIN_LS: frozenset[int] = frozenset({
    4616,   # 384^2 T=8 (dense) & 512^2 T=8 (SPRINT)
    8200,   # 512^2 T=8 (dense)
    16392,  # 512^2 T=16 (dense)
    9224,   # 384^2 T=16 (dense)
    8712,   # 512^2 T=16 (SPRINT)
})

STATIC_ASYM_KV_LS: frozenset[int] = frozenset({
    4872,   # 512^2 T=16 AsymKV (beats cuDNN BF16; shorter Lkv<=2312 stay on BF16)
})

FP8_E4M3_MAX: float = 448.0

# cuDNN v9 backend enums (from cudnn_graph_v9.h)
_DT_FLOAT = 0
_DT_HALF = 1
_DT_BF16 = 9
_DT_FP8_E4M3 = 12

_T_HANDLE = 0
_T_DTYPE = 1
_T_BOOL = 2
_T_INT64 = 3
_T_VOID_P = 6
_T_HEUR = 8
_T_PW_MODE = 14
_T_DESC = 15
_T_RED_OP = 18

_D_PW = 0
_D_ENGCFG = 3
_D_HEUR = 4
_D_PLAN = 5
_D_OP_PW = 13
_D_GRAPH = 15
_D_VP = 16
_D_TENSOR = 17
_D_MM = 18
_D_OP_MM = 19
_D_RED = 21
_D_OP_RED = 22
_D_OP_RESHAPE = 31
_D_OP_SDPA_FWD = 41

_PW_MUL = 1
_PW_SUB = 9
_PW_EXP = 13
_RED_ADD = 0
_RED_AMAX = 4

_HEUR_MODE_A = 3


# =============================================================================
# 2. Lazy Thread-Safe cuDNN 9.26 Dynamic Loader & Plan Cache (0 B Persistent VRAM)
# =============================================================================

_INIT_LOCK = threading.Lock()
_PLAN_LOCK = threading.Lock()
_TLS = threading.local()

_CUDNN_LOADED = False
_CUDNN_AVAILABLE = False
_CUDNN_VERSION = 0
_LIB_BASE: Any = None
_LIB_GRAPH: Any = None

class _PlanEntry:
    """Ref-counted cached cuDNN execution plan + owned host descriptors.

    Prevents concurrent `clear_cudnn_fp8_sdpa_cache()` calls from destroying a cuDNN plan between
    cache lookup and `cudnnBackendExecute` without holding `_PLAN_LOCK` across GPU execution.
    """

    __slots__ = ("plan", "ws_bytes", "descs", "in_use", "retired", "destroyed")

    def __init__(self, plan: ctypes.c_void_p, ws_bytes: int, descs: list[Any], *, in_use: int = 0) -> None:
        self.plan = plan
        self.ws_bytes = int(ws_bytes)
        self.descs = descs
        self.in_use = int(in_use)
        self.retired = False
        self.destroyed = False

    def __iter__(self):
        yield self.plan
        yield self.ws_bytes
        yield self.descs

    def __getitem__(self, idx: int) -> Any:
        return (self.plan, self.ws_bytes, self.descs)[idx]


# Bounded caches storing ONLY host cuDNN descriptors (0 B GPU VRAM)
_FWD_PLAN_CACHE: dict[tuple[Any, ...], _PlanEntry] = {}
_BWD_PLAN_CACHE: dict[tuple[Any, ...], _PlanEntry] = {}
# Tiny 12-byte immutable scalar constant per device ([1/448, 448, 1.0]) to avoid per-call H2D copy
_CONST_SCALARS_CACHE: dict[int, torch.Tensor] = {}
_CONST_SCALARS_EVENTS: dict[int, Any] = {}
_DEV_CAP_CACHE: dict[int, bool] = {}


def _get_const_scalars(device: torch.device) -> torch.Tensor:
    dev_idx = (device.index if device.index is not None else torch.cuda.current_device()) if device.type == "cuda" else -1
    t = _CONST_SCALARS_CACHE.get(dev_idx)
    if t is not None:
        ev = _CONST_SCALARS_EVENTS.get(dev_idx)
        if ev is not None and device.type == "cuda":
            if ev.query():
                _CONST_SCALARS_EVENTS.pop(dev_idx, None)
            else:
                with torch.cuda.device(dev_idx):
                    if not torch.cuda.is_current_stream_capturing():
                        torch.cuda.current_stream(dev_idx).wait_event(ev)
        return t
    with _PLAN_LOCK:
        t = _CONST_SCALARS_CACHE.get(dev_idx)
        if t is not None:
            ev = _CONST_SCALARS_EVENTS.get(dev_idx)
            if ev is not None and device.type == "cuda" and not ev.query():
                with torch.cuda.device(dev_idx):
                    if not torch.cuda.is_current_stream_capturing():
                        torch.cuda.current_stream(dev_idx).wait_event(ev)
            return t
        dev_obj = torch.device("cuda", dev_idx) if device.type == "cuda" else device
        dev_ctx = torch.cuda.device(dev_idx) if device.type == "cuda" else contextlib.nullcontext()
        # #1694-3c: allocate under inference_mode(False) via empty + fill_ (0 pageable H2D cudaMemcpyAsync,
        # safe during cold CUDA-graph capture, and retained permanently across cache clears).
        with dev_ctx, torch.inference_mode(False), torch.no_grad():
            capturing = bool(device.type == "cuda" and torch.cuda.is_current_stream_capturing())
            t = torch.empty((3,), device=dev_obj, dtype=torch.float32)
            t[0:1].fill_(1.0 / FP8_E4M3_MAX)
            t[1:2].fill_(FP8_E4M3_MAX)
            t[2:3].fill_(1.0)
            if not capturing:
                if device.type == "cuda":
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(dev_idx))
                    _CONST_SCALARS_EVENTS[dev_idx] = ev
                _CONST_SCALARS_CACHE[dev_idx] = t
        return t


def _find_cudnn_lib_dir() -> str | None:
    try:
        import nvidia.cudnn as _nc  # type: ignore[import-not-found]

        roots: list[str] = []
        if getattr(_nc, "__file__", None):
            roots.append(os.path.dirname(_nc.__file__))
        if getattr(_nc, "__path__", None):
            roots.extend(list(_nc.__path__))
        for root in roots:
            cand = os.path.join(root, "lib")
            if os.path.isfile(os.path.join(cand, "libcudnn_graph.so.9")):
                return cand
    except Exception:
        pass
    for sp in sys.path:
        cand = os.path.join(sp, "nvidia", "cudnn", "lib")
        if os.path.isfile(os.path.join(cand, "libcudnn_graph.so.9")):
            return cand
    return None


def _ensure_cudnn_loaded() -> bool:
    global _CUDNN_LOADED, _CUDNN_AVAILABLE, _CUDNN_VERSION, _LIB_BASE, _LIB_GRAPH
    if _CUDNN_LOADED:
        return _CUDNN_AVAILABLE
    with _INIT_LOCK:
        if _CUDNN_LOADED:
            return _CUDNN_AVAILABLE
        try:
            lib_dir = _find_cudnn_lib_dir()
            base_path = os.path.join(lib_dir, "libcudnn.so.9") if lib_dir else "libcudnn.so.9"
            graph_path = os.path.join(lib_dir, "libcudnn_graph.so.9") if lib_dir else "libcudnn_graph.so.9"

            lb = ctypes.CDLL(base_path, mode=ctypes.RTLD_GLOBAL)
            lg = ctypes.CDLL(graph_path, mode=ctypes.RTLD_GLOBAL)

            c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
            lb.cudnnGetVersion.argtypes = []
            lb.cudnnGetVersion.restype = ctypes.c_size_t
            lb.cudnnCreate.argtypes = [ctypes.POINTER(c_vp)]
            lb.cudnnCreate.restype = c_i
            lb.cudnnDestroy.argtypes = [c_vp]
            lb.cudnnDestroy.restype = c_i
            lb.cudnnSetStream.argtypes = [c_vp, c_vp]
            lb.cudnnSetStream.restype = c_i
            lb.cudnnGetErrorString.argtypes = [c_i]
            lb.cudnnGetErrorString.restype = ctypes.c_char_p

            lg.cudnnBackendCreateDescriptor.argtypes = [c_i, ctypes.POINTER(c_vp)]
            lg.cudnnBackendCreateDescriptor.restype = c_i
            lg.cudnnBackendDestroyDescriptor.argtypes = [c_vp]
            lg.cudnnBackendDestroyDescriptor.restype = c_i
            lg.cudnnBackendSetAttribute.argtypes = [c_vp, c_i, c_i, c_i64, c_vp]
            lg.cudnnBackendSetAttribute.restype = c_i
            lg.cudnnBackendGetAttribute.argtypes = [c_vp, c_i, c_i, c_i64, ctypes.POINTER(c_i64), c_vp]
            lg.cudnnBackendGetAttribute.restype = c_i
            lg.cudnnBackendFinalize.argtypes = [c_vp]
            lg.cudnnBackendFinalize.restype = c_i
            lg.cudnnBackendExecute.argtypes = [c_vp, c_vp, c_vp]
            lg.cudnnBackendExecute.restype = c_i

            ver = int(lb.cudnnGetVersion())
            _CUDNN_VERSION = ver
            _LIB_BASE = lb
            _LIB_GRAPH = lg
            # FP8 SDPA FWD attrs (2822..2829) & native SM100/SM103 FP8 BWD require cuDNN >= 9.25.0
            _CUDNN_AVAILABLE = ver >= 92500
        except Exception:
            _CUDNN_AVAILABLE = False
        finally:
            # #1882-4d: publish `_CUDNN_LOADED = True` AFTER `_CUDNN_AVAILABLE` is finalized so concurrent
            # callers never observe `(True, False)` while `ctypes.CDLL` is still initializing.
            _CUDNN_LOADED = True
        return _CUDNN_AVAILABLE


def is_cudnn_fp8_sdpa_available(device: torch.device | int | None = None) -> bool:
    """Return True if cuDNN >= 9.25 (`libcudnn_graph.so.9`) and a Blackwell (`sm_100+`) GPU are available."""
    if not torch.cuda.is_available():
        return False
    if not _ensure_cudnn_loaded():
        return False
    try:
        if device is None:
            dev_idx = torch.cuda.current_device()
        elif isinstance(device, int):
            dev_idx = device
        else:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ok = _DEV_CAP_CACHE.get(dev_idx)
        if ok is None:
            major, _minor = torch.cuda.get_device_capability(dev_idx)
            ok = major >= 10
            _DEV_CAP_CACHE[dev_idx] = ok
        return ok
    except Exception:
        return False


def get_cudnn_version() -> int:
    _ensure_cudnn_loaded()
    return _CUDNN_VERSION


def _chk(status: int, msg: str = "") -> None:
    if status != 0:
        err = _LIB_BASE.cudnnGetErrorString(status).decode("utf-8", "replace")
        raise RuntimeError(f"cuDNN error {status} ({err}) at {msg}")


def _get_thread_handle(device: torch.device) -> ctypes.c_void_p:
    """Return thread-local `cudnnHandle_t` bound to `device` and the current PyTorch CUDA stream."""
    if device.type != "cuda":
        raise ValueError(f"cuDNN FP8 SDPA requires CUDA tensors, got device={device}")
    if not is_cudnn_fp8_sdpa_available(device):
        raise RuntimeError("Native cuDNN >= 9.25 Blackwell FP8 SDPA is not available on this device")
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    handles: dict[int, ctypes.c_void_p] | None = getattr(_TLS, "handles", None)
    if handles is None:
        handles = {}
        _TLS.handles = handles
    handle = handles.get(dev_idx)
    with torch.cuda.device(dev_idx):
        if handle is None:
            h = ctypes.c_void_p()
            _chk(_LIB_BASE.cudnnCreate(ctypes.byref(h)), "cudnnCreate")
            handles[dev_idx] = h
            handle = h
        stream_ptr = torch.cuda.current_stream(dev_idx).cuda_stream
        _chk(_LIB_BASE.cudnnSetStream(handle, ctypes.c_void_p(stream_ptr)), "cudnnSetStream")
    return handle


# Declared byte alignment of cuDNN tensor descriptors. Dense Q/K/V/O/dO/stats/dQ/dK/dV buffers are fresh
# PyTorch allocations (>= 256 B aligned) so they honestly satisfy 16 B. Scalar `(1,1,1,1)` FP32 descale /
# scale / amax operands are bound at 4 B granularity (`base + 0/4/8/12` inside packed `[3]`/`[4]` FP32
# vectors shared with `fa3d_fused_fp8_sdpa.py`) and as by-value host `ctypes.c_float`, so their
# descriptors declare their TRUE 4 B alignment (#935 P2: never promise 16 B for a pointer at offset 4/8/12).
_TENSOR_ALIGN: int = 16
_SCALAR_ALIGN: int = 4


def _destroy_descs(descs: list[Any]) -> None:
    """Best-effort reverse-order destruction of host cuDNN descriptors (never raises)."""
    if _LIB_GRAPH is None:
        return
    for d in reversed(descs):
        try:
            if d is not None and (d.value if isinstance(d, ctypes.c_void_p) else d):
                _LIB_GRAPH.cudnnBackendDestroyDescriptor(d)
        except Exception:  # pragma: no cover - cleanup must never mask the original error
            pass


def _new_desc(kind: int, tag: str) -> ctypes.c_void_p:
    """Create one backend descriptor; on a failed create nothing is owned."""
    d = ctypes.c_void_p()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(kind, ctypes.byref(d)), tag)
    return d


def _mk_tensor(
    uid: int,
    dtype: int,
    dims: tuple[int, ...] | list[int],
    strides: tuple[int, ...] | list[int],
    *,
    virtual: bool = False,
    by_val: bool = False,
    alignment: int = _TENSOR_ALIGN,
) -> ctypes.c_void_p:
    c_i, c_i64, c_b = ctypes.c_int, ctypes.c_int64, ctypes.c_bool
    d = _new_desc(_D_TENSOR, f"t{uid}")
    try:
        _u, _dt, _al = c_i64(uid), c_i(dtype), c_i64(int(alignment))
        _dm = (c_i64 * len(dims))(*dims)
        _st = (c_i64 * len(strides))(*strides)
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(d, 906, _T_INT64, 1, ctypes.byref(_u)), "uid")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(d, 901, _T_DTYPE, 1, ctypes.byref(_dt)), "dt")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(d, 900, _T_INT64, 1, ctypes.byref(_al)), "al")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(d, 902, _T_INT64, len(dims), _dm), "dm")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(d, 903, _T_INT64, len(strides), _st), "st")
        if virtual:
            _v = c_b(True)
            _chk(_LIB_GRAPH.cudnnBackendSetAttribute(d, 907, _T_BOOL, 1, ctypes.byref(_v)), "virt")
        if by_val:
            _v = c_b(True)
            _chk(_LIB_GRAPH.cudnnBackendSetAttribute(d, 908, _T_BOOL, 1, ctypes.byref(_v)), "bv")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(d), f"fin t{uid}")
    except BaseException:
        _destroy_descs([d])
        raise
    return d


def _mk_scalar(uid: int, *, by_val: bool = False) -> ctypes.c_void_p:
    """FP32 `(1,1,1,1)` scalar operand descriptor declaring its true 4 B alignment."""
    return _mk_tensor(uid, _DT_FLOAT, (1, 1, 1, 1), (1, 1, 1, 1), by_val=by_val, alignment=_SCALAR_ALIGN)


def _mk_mm(a: ctypes.c_void_p, b: ctypes.c_void_p, c: ctypes.c_void_p) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_i = ctypes.c_int
    made: list[ctypes.c_void_p] = []
    try:
        mm = _new_desc(_D_MM, "mm")
        made.append(mm)
        _dt = c_i(_DT_FLOAT)
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(mm, 1500, _T_DTYPE, 1, ctypes.byref(_dt)), "mm dt")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(mm), "mm fin")
        op = _new_desc(_D_OP_MM, "op_mm")
        made.append(op)
        for attr, desc in ((1520, a), (1521, b), (1522, c), (1523, mm)):
            _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _T_DESC, 1, ctypes.byref(desc)), f"mm {attr}")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "op_mm fin")
    except BaseException:
        _destroy_descs(made)
        raise
    return op, [mm, op]


def _mk_pw(
    mode: int,
    x: ctypes.c_void_p,
    y: ctypes.c_void_p,
    b: ctypes.c_void_p | None = None,
) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_i = ctypes.c_int
    made: list[ctypes.c_void_p] = []
    try:
        pw = _new_desc(_D_PW, "pw")
        made.append(pw)
        _m, _dt = c_i(mode), c_i(_DT_FLOAT)
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(pw, 0, _T_PW_MODE, 1, ctypes.byref(_m)), "pw m")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(pw, 1, _T_DTYPE, 1, ctypes.byref(_dt)), "pw dt")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(pw), "pw fin")
        op = _new_desc(_D_OP_PW, "op_pw")
        made.append(op)
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 750, _T_DESC, 1, ctypes.byref(pw)), "pw")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 751, _T_DESC, 1, ctypes.byref(x)), "x")
        if b is not None:
            _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 752, _T_DESC, 1, ctypes.byref(b)), "b")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 753, _T_DESC, 1, ctypes.byref(y)), "y")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "op_pw fin")
    except BaseException:
        _destroy_descs(made)
        raise
    return op, [pw, op]


def _mk_red(op_type: int, x: ctypes.c_void_p, y: ctypes.c_void_p) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_i = ctypes.c_int
    made: list[ctypes.c_void_p] = []
    try:
        rd = _new_desc(_D_RED, "red")
        made.append(rd)
        _o, _dt = c_i(op_type), c_i(_DT_FLOAT)
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(rd, 1600, _T_RED_OP, 1, ctypes.byref(_o)), "red op")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(rd, 1601, _T_DTYPE, 1, ctypes.byref(_dt)), "red dt")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(rd), "red fin")
        op = _new_desc(_D_OP_RED, "op_red")
        made.append(op)
        for attr, desc in ((1612, rd), (1610, x), (1611, y)):
            _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _T_DESC, 1, ctypes.byref(desc)), f"red {attr}")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "op_red fin")
    except BaseException:
        _destroy_descs(made)
        raise
    return op, [rd, op]


def _mk_reshape(x: ctypes.c_void_p, y: ctypes.c_void_p) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    op = _new_desc(_D_OP_RESHAPE, "op_rsh")
    try:
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 2200, _T_DESC, 1, ctypes.byref(x)), "rsh x")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 2201, _T_DESC, 1, ctypes.byref(y)), "rsh y")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "op_rsh fin")
    except BaseException:
        _destroy_descs([op])
        raise
    return op, [op]


def _compile_first_valid_plan(
    handle: ctypes.c_void_p, ops: list[ctypes.c_void_p]
) -> tuple[ctypes.c_void_p, int, list[Any]]:
    """Finalize graph + heuristic query and return the top-ranked valid execution plan + workspace size.

    Exception-safe: every descriptor created here is destroyed on ANY failure path; on success the
    graph/heuristic/engine-config descriptors are returned for the caller's cache to own.
    """
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    owned: list[ctypes.c_void_p] = []
    try:
        g = _new_desc(_D_GRAPH, "g")
        owned.append(g)
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(g, 800, _T_HANDLE, 1, ctypes.byref(handle)), "gh")
        op_arr = (c_vp * len(ops))(*ops)
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(g, 801, _T_DESC, len(ops), op_arr), "gops")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(g), "g fin")

        h = _new_desc(_D_HEUR, "h")
        owned.append(h)
        _hm = c_i(_HEUR_MODE_A)
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(h, 201, _T_DESC, 1, ctypes.byref(g)), "hg")
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(h, 200, _T_HEUR, 1, ctypes.byref(_hm)), "hm")
        _chk(_LIB_GRAPH.cudnnBackendFinalize(h), "h fin")

        cnt = c_i64(0)
        _chk(_LIB_GRAPH.cudnnBackendGetAttribute(h, 202, _T_DESC, 0, ctypes.byref(cnt), None), "hcnt")
        n = int(cnt.value)
        if n <= 0:
            raise RuntimeError("cuDNN returned 0 heuristic engines for FP8 SDPA graph")

        cfgs = (c_vp * n)()
        for i in range(n):
            ci = _new_desc(_D_ENGCFG, "ci")
            owned.append(ci)
            cfgs[i] = ci
        _chk(_LIB_GRAPH.cudnnBackendGetAttribute(h, 202, _T_DESC, n, ctypes.byref(cnt), cfgs), "hget")

        last_err = "unknown"
        for i in range(n):
            ci = c_vp(cfgs[i])
            p = _new_desc(_D_PLAN, "p")
            try:
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(p, 400, _T_HANDLE, 1, ctypes.byref(handle)), "ph")
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(p, 401, _T_DESC, 1, ctypes.byref(ci)), "pc")
                st = _LIB_GRAPH.cudnnBackendFinalize(p)
                if st == 0:
                    ws = c_i64(0)
                    ws_cnt = c_i64(0)
                    _chk(
                        _LIB_GRAPH.cudnnBackendGetAttribute(p, 402, _T_INT64, 1, ctypes.byref(ws_cnt), ctypes.byref(ws)),
                        "ws",
                    )
                    return p, int(ws.value), owned
                last_err = _LIB_BASE.cudnnGetErrorString(st).decode("utf-8", "replace")
            except BaseException:
                _destroy_descs([p])
                raise
            _destroy_descs([p])
        raise RuntimeError(f"All {n} cuDNN engine configs failed for FP8 SDPA: {last_err}")
    except BaseException:
        _destroy_descs(owned)
        raise


def _torch_to_cudnn_dtype(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return _DT_BF16
    if dtype == torch.float16:
        return _DT_HALF
    raise ValueError(f"Unsupported output dtype for cuDNN FP8 SDPA: {dtype}")


def _destroy_plan_entry_raw(item: Any) -> None:
    """Destroy a plan descriptor followed by its reverse-ordered graph/tensor descriptors."""
    if isinstance(item, _PlanEntry):
        plan, descs = item.plan, item.descs
    else:
        plan, _ws, descs = item
    if _LIB_GRAPH is not None:
        _LIB_GRAPH.cudnnBackendDestroyDescriptor(plan)
        for d in reversed(descs):
            _LIB_GRAPH.cudnnBackendDestroyDescriptor(d)


def _release_plan_entry(entry: _PlanEntry) -> None:
    """Decrement `entry.in_use` under `_PLAN_LOCK`; destroy descriptors if retired and last user."""
    to_destroy = False
    with _PLAN_LOCK:
        if entry.in_use <= 0:
            raise RuntimeError("cuDNN FP8 SDPA plan refcount underflow")
        entry.in_use -= 1
        if entry.in_use == 0 and entry.retired and not entry.destroyed:
            entry.destroyed = True
            to_destroy = True
    if to_destroy:
        _destroy_plan_entry_raw(entry)


def _get_or_build_fwd_plan(
    handle: ctypes.c_void_p,
    dev_idx: int,
    B: int,
    H: int,
    Lq: int,
    Lkv: int,
    D: int,
    q_strides: tuple[int, int, int, int],
    k_strides: tuple[int, int, int, int],
    o_dt: int,
    *,
    _acquire: bool = False,
) -> Any:
    key = (dev_idx, B, H, Lq, Lkv, D, q_strides, k_strides, o_dt)
    with _PLAN_LOCK:
        cached = _FWD_PLAN_CACHE.get(key)
        if cached is not None:
            if not isinstance(cached, _PlanEntry):
                cached = _PlanEntry(cached[0], cached[1], cached[2])
                _FWD_PLAN_CACHE[key] = cached
            if _acquire:
                cached.in_use += 1
                return cached
            return cached.plan, cached.ws_bytes
        # Exception-safe ownership (#935 P2): every descriptor is recorded in `owned` the moment it is
        # created and destroyed on ANY failure; ownership transfers to the cache only on success.
        owned: list[ctypes.c_void_p] = []
        built: list[tuple[ctypes.c_void_p, int, list[Any]]] = []

        def own(d: ctypes.c_void_p) -> ctypes.c_void_p:
            owned.append(d)
            return d

        try:
            with torch.cuda.device(dev_idx):
                s_stat = (H * Lq, Lq, 1, 1)
                q_d = own(_mk_tensor(1, _DT_FP8_E4M3, (B, H, Lq, D), q_strides))
                k_d = own(_mk_tensor(2, _DT_FP8_E4M3, (B, H, Lkv, D), k_strides))
                v_d = own(_mk_tensor(3, _DT_FP8_E4M3, (B, H, Lkv, D), k_strides))
                o_d = own(_mk_tensor(4, o_dt, (B, H, Lq, D), q_strides))
                st_d = own(_mk_tensor(5, _DT_FLOAT, (B, H, Lq, 1), s_stat))
                sc_d = own(_mk_scalar(6, by_val=True))
                scs = [own(_mk_scalar(10 + i)) for i in range(8)]

                op = own(_new_desc(_D_OP_SDPA_FWD, "op_sdpa_fwd"))
                for attr, desc in (
                    (2800, q_d), (2801, k_d), (2802, v_d), (2803, o_d), (2804, st_d), (2805, sc_d),
                    (2822, scs[0]), (2823, scs[1]), (2824, scs[2]), (2825, scs[3]),
                    (2826, scs[4]), (2827, scs[5]), (2828, scs[6]), (2829, scs[7]),
                ):
                    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _T_DESC, 1, ctypes.byref(desc)), f"fwd {attr}")
                _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "fin op_sdpa_fwd")

                built.append(_compile_first_valid_plan(handle, [op]))
            plan, ws_bytes, g_keep = built[0]
            entry = _PlanEntry(plan, ws_bytes, [*owned, *g_keep], in_use=1 if _acquire else 0)
            _FWD_PLAN_CACHE[key] = entry
        except BaseException:
            if built:  # plan compiled but context exit / cache insertion failed: plan first, then its graph descs
                _destroy_descs([*built[0][2], built[0][0]])
            _destroy_descs(owned)
            raise
        if _acquire:
            return entry
        return plan, ws_bytes


def _acquire_fwd_plan(
    handle: ctypes.c_void_p,
    dev_idx: int,
    B: int,
    H: int,
    Lq: int,
    Lkv: int,
    D: int,
    q_strides: tuple[int, int, int, int],
    k_strides: tuple[int, int, int, int],
    o_dt: int,
) -> _PlanEntry:
    return _get_or_build_fwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_strides, k_strides, o_dt, _acquire=True)


def _get_or_build_bwd_plan(
    handle: ctypes.c_void_p,
    dev_idx: int,
    B: int,
    H: int,
    Lq: int,
    Lkv: int,
    D: int,
    q_strides: tuple[int, int, int, int],
    k_strides: tuple[int, int, int, int],
    o_dt: int,
    *,
    _acquire: bool = False,
) -> Any:
    key = (dev_idx, B, H, Lq, Lkv, D, q_strides, k_strides, o_dt)
    with _PLAN_LOCK:
        cached = _BWD_PLAN_CACHE.get(key)
        if cached is not None:
            if not isinstance(cached, _PlanEntry):
                cached = _PlanEntry(cached[0], cached[1], cached[2])
                _BWD_PLAN_CACHE[key] = cached
            if _acquire:
                cached.in_use += 1
                return cached
            return cached.plan, cached.ws_bytes

        k_t_strides = (k_strides[0], k_strides[1], k_strides[3], k_strides[2])
        s_ll = (H * Lq * Lkv, Lq * Lkv, Lkv, 1)
        s_ll_t = (H * Lq * Lkv, Lq * Lkv, 1, Lkv)
        s_stat = (H * Lq, Lq, 1, 1)

        # Exception-safe ownership (#935 P2): `keep` records every descriptor at creation time and is
        # destroyed on ANY failure below; ownership transfers to `_BWD_PLAN_CACHE` only on success.
        keep: list[ctypes.c_void_p] = []
        ops: list[ctypes.c_void_p] = []
        built: list[tuple[ctypes.c_void_p, int, list[Any]]] = []
        uid_ctr = [100]

        def own(d: ctypes.c_void_p) -> ctypes.c_void_p:
            keep.append(d)
            return d

        def v_t(dt: int, dims: tuple[int, ...], strs: tuple[int, ...]) -> ctypes.c_void_p:
            uid_ctr[0] += 1
            return own(_mk_tensor(uid_ctr[0], dt, dims, strs, virtual=True))

        def add(pair: tuple[ctypes.c_void_p, list[ctypes.c_void_p]]) -> None:
            ops.append(pair[0])
            keep.extend(pair[1])

        try:
            Q = own(_mk_tensor(1, _DT_FP8_E4M3, (B, H, Lq, D), q_strides))
            K = own(_mk_tensor(2, _DT_FP8_E4M3, (B, H, Lkv, D), k_strides))
            KT = own(_mk_tensor(3, _DT_FP8_E4M3, (B, H, D, Lkv), k_t_strides))
            VT = own(_mk_tensor(4, _DT_FP8_E4M3, (B, H, D, Lkv), k_t_strides))
            O = own(_mk_tensor(5, o_dt, (B, H, Lq, D), q_strides))
            dO = own(_mk_tensor(6, _DT_FP8_E4M3, (B, H, Lq, D), q_strides))
            stats = own(_mk_tensor(7, _DT_FLOAT, (B, H, Lq, 1), s_stat))
            dQ = own(_mk_tensor(8, o_dt, (B, H, Lq, D), q_strides))
            dK = own(_mk_tensor(9, o_dt, (B, H, Lkv, D), k_strides))
            dV = own(_mk_tensor(10, o_dt, (B, H, Lkv, D), k_strides))

            attn_sc = own(_mk_scalar(20, by_val=True))
            ts = {u: own(_mk_scalar(u)) for u in (*range(21, 33), 40, 41, 42, 43)}

            # 1. Softmax sum D_sum = reduce_sum(dO * O) * descale_dO * descale_O
            p_od = v_t(_DT_FLOAT, (B, H, Lq, D), q_strides)
            add(_mk_pw(_PW_MUL, dO, p_od, O))
            D0 = v_t(_DT_FLOAT, (B, H, Lq, 1), s_stat)
            add(_mk_red(_RED_ADD, p_od, D0))
            D1 = v_t(_DT_FLOAT, (B, H, Lq, 1), s_stat)
            add(_mk_pw(_PW_MUL, D0, D1, ts[24]))   # descale_dO
            D_sum = v_t(_DT_FLOAT, (B, H, Lq, 1), s_stat)
            add(_mk_pw(_PW_MUL, D1, D_sum, ts[32]))  # descale_O (1.0 when O is BF16/FP16)

            # 2. Recompute P = exp(Q @ K^T * attn_scale * descale_Q * descale_K - stats)
            # CRITICAL (cuDNN 9.26 SM100/SM103 FP8 SDPA bwd pattern matcher): `attn_sc` MUST be the
            # FIRST pointwise multiply after `Q @ K^T`! Putting `descale_Q` (`ts[21]`) before `attn_sc`
            # causes cuDNN to bind `descale_Q` as `attn_scale` on `dS`, silently scaling `dQ` & `dK` by
            # `(s_q / sm_scale)` (`~0.13x`, dragging `x.grad cos_sim` from `0.998 -> 0.69`)!
            S0 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_mm(Q, KT, S0))
            S1 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, S0, S1, attn_sc))
            S2 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, S1, S2, ts[21]))
            S3 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, S2, S3, ts[22]))
            S4 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_SUB, S3, S4, stats))
            P = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_EXP, S4, P))

            # 3. dV = P_fp8^T @ dO * descale_S * descale_dO * scale_dV
            Pf = v_t(_DT_FP8_E4M3, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, P, Pf, ts[27]))
            PfT = v_t(_DT_FP8_E4M3, (B, H, Lkv, Lq), s_ll_t)
            add(_mk_reshape(Pf, PfT))
            dV0 = v_t(_DT_FLOAT, (B, H, Lkv, D), k_strides)
            add(_mk_mm(PfT, dO, dV0))
            dV1 = v_t(_DT_FLOAT, (B, H, Lkv, D), k_strides)
            add(_mk_pw(_PW_MUL, dV0, dV1, ts[25]))
            dV2 = v_t(_DT_FLOAT, (B, H, Lkv, D), k_strides)
            add(_mk_pw(_PW_MUL, dV1, dV2, ts[24]))
            add(_mk_red(_RED_AMAX, dV2, ts[43]))
            add(_mk_pw(_PW_MUL, dV2, dV, ts[31]))

            # 4. dS = (dO @ V^T * descale_dO * descale_V - D_sum) * P * attn_scale -> dS_fp8
            dP0 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_mm(dO, VT, dP0))
            dP1 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, dP0, dP1, ts[24]))
            dP2 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, dP1, dP2, ts[23]))
            dP3 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_SUB, dP2, dP3, D_sum))
            dSu = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, dP3, dSu, P))
            dS0 = v_t(_DT_FLOAT, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, dSu, dS0, attn_sc))
            add(_mk_red(_RED_AMAX, dS0, ts[40]))
            dSf = v_t(_DT_FP8_E4M3, (B, H, Lq, Lkv), s_ll)
            add(_mk_pw(_PW_MUL, dS0, dSf, ts[28]))

            # 5. dQ = dS_fp8 @ K * descale_dP * descale_K * scale_dQ
            dQ0 = v_t(_DT_FLOAT, (B, H, Lq, D), q_strides)
            add(_mk_mm(dSf, K, dQ0))
            dQ1 = v_t(_DT_FLOAT, (B, H, Lq, D), q_strides)
            add(_mk_pw(_PW_MUL, dQ0, dQ1, ts[26]))
            dQ2 = v_t(_DT_FLOAT, (B, H, Lq, D), q_strides)
            add(_mk_pw(_PW_MUL, dQ1, dQ2, ts[22]))
            add(_mk_red(_RED_AMAX, dQ2, ts[41]))
            add(_mk_pw(_PW_MUL, dQ2, dQ, ts[29]))

            # 6. dK = dS_fp8^T @ Q * descale_dP * descale_Q * scale_dK
            dSfT = v_t(_DT_FP8_E4M3, (B, H, Lkv, Lq), s_ll_t)
            add(_mk_reshape(dSf, dSfT))
            dK0 = v_t(_DT_FLOAT, (B, H, Lkv, D), k_strides)
            add(_mk_mm(dSfT, Q, dK0))
            dK1 = v_t(_DT_FLOAT, (B, H, Lkv, D), k_strides)
            add(_mk_pw(_PW_MUL, dK0, dK1, ts[26]))
            dK2 = v_t(_DT_FLOAT, (B, H, Lkv, D), k_strides)
            add(_mk_pw(_PW_MUL, dK1, dK2, ts[21]))
            add(_mk_red(_RED_AMAX, dK2, ts[42]))
            add(_mk_pw(_PW_MUL, dK2, dK, ts[30]))

            with torch.cuda.device(dev_idx):
                built.append(_compile_first_valid_plan(handle, ops))
            plan, ws_bytes, g_keep = built[0]
            entry = _PlanEntry(plan, ws_bytes, keep + g_keep, in_use=1 if _acquire else 0)
            _BWD_PLAN_CACHE[key] = entry
        except BaseException:
            if built:  # plan compiled but context exit / cache insertion failed
                _destroy_descs([*built[0][2], built[0][0]])
            _destroy_descs(keep)
            raise
        if _acquire:
            return entry
        return plan, ws_bytes


def _acquire_bwd_plan(
    handle: ctypes.c_void_p,
    dev_idx: int,
    B: int,
    H: int,
    Lq: int,
    Lkv: int,
    D: int,
    q_strides: tuple[int, int, int, int],
    k_strides: tuple[int, int, int, int],
    o_dt: int,
) -> _PlanEntry:
    return _get_or_build_bwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_strides, k_strides, o_dt, _acquire=True)


def clear_cudnn_fp8_sdpa_cache() -> int:
    """Destroy all cached cuDNN execution plans and descriptors (defers in-flight plans until release).

    Note (#1694-3c): `_CONST_SCALARS_CACHE` (12-byte immutable `[1/448, 448, 1.0]` per device) is intentionally
    retained so captured CUDA graphs and in-flight streams never observe freed scalar pointers.
    """
    evicted = 0
    ready_to_destroy: list[Any] = []
    with _PLAN_LOCK:
        for cache in (_FWD_PLAN_CACHE, _BWD_PLAN_CACHE):
            for entry in cache.values():
                evicted += 1
                if isinstance(entry, _PlanEntry):
                    entry.retired = True
                    if entry.in_use == 0 and not entry.destroyed:
                        entry.destroyed = True
                        ready_to_destroy.append(entry)
                else:
                    ready_to_destroy.append(entry)
            cache.clear()
    for item in ready_to_destroy:
        _destroy_plan_entry_raw(item)
    return evicted


# =============================================================================
# 3. Fused Pure-Triton Per-Tensor FP8 Quantizer (Zero .float() Copy, Layout-Preserving!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _fp8_qkv_absmax_u32_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        amax_i32_ptr,  # [3] int32 zero-initialized
        N_q,
        N_kv,
        BLOCK: tl.constexpr,
    ):
        """Fused 3-tensor persistent 1D absmax (`grid=(n_blocks, 3)`), 1 launch for Q+K+V!"""
        pid = tl.program_id(0).to(tl.int64)
        which = tl.program_id(1)
        n_progs = tl.num_programs(0).to(tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        N64 = tl.full((), N_q, tl.int64) if which == 0 else tl.full((), N_kv, tl.int64)
        local_max = tl.full((), 0.0, dtype=tl.float32)
        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            if which == 0:
                xv = tl.load(q_ptr + idx, mask=m, other=0.0).to(tl.float32)
            elif which == 1:
                xv = tl.load(k_ptr + idx, mask=m, other=0.0).to(tl.float32)
            else:
                xv = tl.load(v_ptr + idx, mask=m, other=0.0).to(tl.float32)
            ax = tl.abs(xv)
            # #1126-4: NaN / +-Inf elements are excluded (-> 0) so one non-finite value never wipes the
            # finite neighbours' scale (they still propagate through the cast itself).
            ax = tl.where((ax == ax) & (ax <= 3.4028234663852886e38), ax, 0.0)
            local_max = tl.maximum(local_max, tl.max(ax, axis=0))
            base += stride

        tl.atomic_max(amax_i32_ptr + which, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _fp8_qkv_scale_cast_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        amax_i32_ptr,   # [3] int32
        qf_ptr,
        kf_ptr,
        vf_ptr,
        scales_out_ptr, # [4] f32: [s_q, s_k, s_v, amax_v]
        N_q,
        N_kv,
        BLOCK: tl.constexpr,
    ):
        """Fused 3-tensor scale+cast BF16/FP16 -> FP8 E4M3 (`grid=(n_blocks, 3)`), 1 launch for Q+K+V!"""
        pid = tl.program_id(0).to(tl.int64)
        which = tl.program_id(1)
        n_progs = tl.num_programs(0).to(tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        amax_raw = tl.cast(tl.load(amax_i32_ptr + which), tl.float32, bitcast=True)
        amax = tl.maximum(amax_raw, 1e-12)
        descale = amax * (1.0 / 448.0)
        inv_scale = 448.0 / amax
        if pid == 0:
            tl.store(scales_out_ptr + which, descale)
            if which == 2:
                tl.store(scales_out_ptr + 3, amax)

        N64 = tl.full((), N_q, tl.int64) if which == 0 else tl.full((), N_kv, tl.int64)
        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            if which == 0:
                xv = tl.load(q_ptr + idx, mask=m, other=0.0).to(tl.float32)
                sv = xv * inv_scale
                tl.store(qf_ptr + idx, tl.where(sv != sv, sv, tl.clamp(sv, -448.0, 448.0)).to(tl.float8e4nv), mask=m)
            elif which == 1:
                xv = tl.load(k_ptr + idx, mask=m, other=0.0).to(tl.float32)
                sv = xv * inv_scale
                tl.store(kf_ptr + idx, tl.where(sv != sv, sv, tl.clamp(sv, -448.0, 448.0)).to(tl.float8e4nv), mask=m)
            else:
                xv = tl.load(v_ptr + idx, mask=m, other=0.0).to(tl.float32)
                sv = xv * inv_scale
                tl.store(vf_ptr + idx, tl.where(sv != sv, sv, tl.clamp(sv, -448.0, 448.0)).to(tl.float8e4nv), mask=m)
            base += stride

    @triton.jit
    def _fp8_absmax_u32_kernel(
        x_ptr,
        amax_i32_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        """Persistent 1D grid absmax using positive IEEE-754 float -> int32 `atomic_max`."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        local_max = tl.full((), 0.0, dtype=tl.float32)
        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            xv = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
            ax = tl.abs(xv)
            # #1126-4: NaN / +-Inf elements are excluded (-> 0) so one non-finite value never wipes the
            # finite neighbours' scale (they still propagate through the cast itself).
            ax = tl.where((ax == ax) & (ax <= 3.4028234663852886e38), ax, 0.0)
            local_max = tl.maximum(local_max, tl.max(ax, axis=0))
            base += stride

        tl.atomic_max(amax_i32_ptr, tl.cast(local_max, tl.int32, bitcast=True))

    @triton.jit
    def _fp8_do_scale_cast_kernel(
        do_ptr,
        amax_i32_ptr,
        amax_v_ptr,
        out_fp8_ptr,
        bwd_scales_ptr,  # [3] f32: [s_do, scale_dp, descale_dp]
        N,
        sm_ds_coef,
        BLOCK: tl.constexpr,
    ):
        """Fused `dO -> FP8` cast + scale-invariant `[s_do, scale_dp, descale_dp]` scalar write (0 extra ops!)."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        offs = tl.arange(0, BLOCK).to(tl.int64)

        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        amax_do = tl.maximum(amax_raw, 1e-12)
        s_do = amax_do * (1.0 / 448.0)
        inv_scale = 448.0 / amax_do
        if pid == 0:
            amax_v = tl.load(amax_v_ptr)
            est_ds = tl.clamp(amax_do * amax_v * sm_ds_coef, 1e-20, 1e20)
            tl.store(bwd_scales_ptr + 0, s_do)
            tl.store(bwd_scales_ptr + 1, 448.0 / est_ds)
            tl.store(bwd_scales_ptr + 2, est_ds * (1.0 / 448.0))

        base = pid * BLOCK
        stride = n_progs * BLOCK
        while base < N64:
            idx = base + offs
            m = idx < N64
            xv = tl.load(do_ptr + idx, mask=m, other=0.0).to(tl.float32)
            sv = xv * inv_scale
            qv = tl.where(sv != sv, sv, tl.clamp(sv, -448.0, 448.0)).to(tl.float8e4nv)
            tl.store(out_fp8_ptr + idx, qv, mask=m)
            base += stride

    @triton.jit
    def _fp8_ds_state_scale_kernel(
        state_ptr,        # [1] f32: last observed c = amax(dS) / (amax_dO * amax_V) (<= 0 / non-finite -> cold)
        qkv_scales_ptr,   # [4] f32: [s_q, s_k, s_v, amax_v]
        bwd_scales_ptr,   # [3] f32 in/out: [s_do, scale_dp, descale_dp]
        cold_coef,        # |sm_scale| * ds_scale_coef (stateless heuristic)
        lo_coef,
        hi_coef,
        headroom,
    ):
        """Delayed observed-`c` `dS` scale (`#935-1`): `est = amax_dO * amax_V * clamp(c * headroom, lo, hi)`."""
        c = tl.load(state_ptr)
        ok = (c == c) & (c > 0.0) & (c < 3.0e38)
        coef = tl.where(ok, tl.minimum(tl.maximum(c * headroom, lo_coef), hi_coef), cold_coef)
        ado = tl.load(bwd_scales_ptr + 0) * 448.0
        av = tl.load(qkv_scales_ptr + 3)
        est = tl.clamp(ado * av * coef, 1e-20, 1e20)
        tl.store(bwd_scales_ptr + 1, 448.0 / est)
        tl.store(bwd_scales_ptr + 2, est * (1.0 / 448.0))

    @triton.jit
    def _fp8_ds_state_update_kernel(
        state_ptr,        # [1] f32 out
        amax_ds_ptr,      # [1] f32: cuDNN UID 40 amax(dS) (pre-quantization -> unclipped)
        qkv_scales_ptr,
        bwd_scales_ptr,
    ):
        """Record `c = amax(dS) / (amax_dO * amax_V)`; non-finite / degenerate observations are rejected."""
        amax_ds = tl.load(amax_ds_ptr)
        denom = tl.load(bwd_scales_ptr + 0) * 448.0 * tl.load(qkv_scales_ptr + 3)
        # #1179: a zero / non-finite amax(dS) or a degenerate denominator is NOT an observation (keep warm state).
        denom_ok = (denom == denom) & (denom > 1e-30) & (denom < 3.0e38)
        a_ok = (amax_ds == amax_ds) & (amax_ds > 0.0) & (amax_ds < 3.0e38)
        obs = amax_ds / tl.where(denom_ok, denom, 1.0)
        ok = denom_ok & a_ok & (obs == obs) & (obs > 0.0) & (obs < 3.0e38)
        prev = tl.load(state_ptr)
        tl.store(state_ptr, tl.where(ok, obs, prev))


def _flat_and_fp8_out(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(src_flat_1d, dst_flat_1d, dst_4d_matching_strides)` preserving `BHLD` or `BLHD_transposed`."""
    x = _resolve_neg_preserving_blhd(x)
    is_blhd = (not x.is_contiguous()) and x.ndim == 4 and x.transpose(1, 2).is_contiguous()
    if is_blhd:
        src_flat = x.transpose(1, 2).reshape(-1)
        out_base = torch.empty(x.transpose(1, 2).shape, device=x.device, dtype=torch.float8_e4m3fn)
        return src_flat, out_base.reshape(-1), out_base.transpose(1, 2)
    xc = x if x.is_contiguous() else x.contiguous()
    # canonical contiguous strides (not `empty_like`, which copies arbitrary strides of empty / size-1 dims)
    # so the real output layout always equals the `register_fake` layout
    out_view = torch.empty(xc.shape, device=xc.device, dtype=torch.float8_e4m3fn)
    return xc.reshape(-1), out_view.reshape(-1), out_view


def _amax_floor_f32(x_flat: torch.Tensor) -> torch.Tensor:
    """0-dim FP32 `max(|finite x|, 1e-12)`; EMPTY -> `1e-12` floor (no `.max()` crash), NaN / +-Inf ignored."""
    if x_flat.numel() == 0:
        return torch.full((), 1e-12, device=x_flat.device, dtype=torch.float32)
    if x_flat.dtype == torch.float64:
        ax64 = x_flat.double().abs()
        ax64 = torch.where(torch.isfinite(ax64), ax64, torch.zeros_like(ax64))
        return ax64.max().clamp(1e-12, 3.4e38).to(dtype=torch.float32)
    ax = x_flat.float().abs()
    ax = torch.where(torch.isfinite(ax), ax, torch.zeros_like(ax))  # #1126-4: ignore NaN / +-Inf elements
    return ax.max().clamp_min(1e-12)


def _quantize_1d_fp8_ref(x_src: torch.Tensor, x_dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Precision-preserving PyTorch fallback (`float64`-safe for `|x| > 3.4e38`, #1882-4f)."""
    if x_src.numel() == 0:
        z = torch.full((), 1e-12, device=x_src.device, dtype=torch.float32)
        return z / FP8_E4M3_MAX, z
    acc_dt = torch.float64 if x_src.dtype == torch.float64 else torch.float32
    xf = x_src.to(dtype=acc_dt)
    ax = xf.abs()
    ax = torch.where(torch.isfinite(ax), ax, torch.zeros_like(ax))
    amax_acc = ax.max().clamp_min(1e-12)
    scaled = xf * (FP8_E4M3_MAX / amax_acc)
    x_dst.copy_(scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn))
    s_f32 = (amax_acc / FP8_E4M3_MAX).clamp(1e-38, 3.4e38).to(dtype=torch.float32)
    amax_f32 = amax_acc.clamp(1e-12, 3.4e38).to(dtype=torch.float32)
    return s_f32, amax_f32


def _quantize_qkv_fp8_fused(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 2-launch Q+K+V per-tensor FP8 quantizer preserving exact `BHLD` / `BLHD_transposed` layouts.

    Returns `(q_fp8, k_fp8, v_fp8, scales_f32 [4] = [s_q, s_k, s_v, amax_v])`.
    """
    q_src, q_dst, q_fp8 = _flat_and_fp8_out(q)
    k_src, k_dst, k_fp8 = _flat_and_fp8_out(k)
    v_src, v_dst, v_fp8 = _flat_and_fp8_out(v)
    N_q = int(q_src.numel())
    N_kv = int(k_src.numel())
    if (
        _HAS_TRITON
        and q.is_cuda
        and q.dtype in _LOWER_PRECISION_FP_DTYPES
        and k.dtype in _LOWER_PRECISION_FP_DTYPES
        and v.dtype in _LOWER_PRECISION_FP_DTYPES
        and N_q > 0
        and N_kv > 0
    ):
        amax_i32 = torch.zeros((3,), device=q.device, dtype=torch.int32)
        scales = torch.empty((4,), device=q.device, dtype=torch.float32)
        BLOCK = 8192
        n_blocks = min(triton.cdiv(max(N_q, N_kv), BLOCK), 256)
        with _cudnn_dev_ctx(q):
            _fp8_qkv_absmax_u32_kernel[(n_blocks, 3)](q_src, k_src, v_src, amax_i32, N_q, N_kv, BLOCK=BLOCK, num_warps=8)
            _fp8_qkv_scale_cast_kernel[(n_blocks, 3)](
                q_src, k_src, v_src, amax_i32, q_dst, k_dst, v_dst, scales, N_q, N_kv, BLOCK=BLOCK, num_warps=8
            )
        return q_fp8, k_fp8, v_fp8, scales

    sq, _ = _quantize_1d_fp8_ref(q_src, q_dst)
    sk, _ = _quantize_1d_fp8_ref(k_src, k_dst)
    sv, av = _quantize_1d_fp8_ref(v_src, v_dst)
    scales = torch.stack([sq, sk, sv, av]).to(dtype=torch.float32)
    return q_fp8, k_fp8, v_fp8, scales


def _quantize_do_fp8_fused(
    do: torch.Tensor, amax_v: torch.Tensor, sm_ds_coef: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 2-launch `dO -> FP8` + `[s_do, scale_dp, descale_dp]` computation (zero extra scalar ops!)."""
    src, dst, do_fp8 = _flat_and_fp8_out(do)
    N = int(src.numel())
    if _HAS_TRITON and do.is_cuda and do.dtype in _LOWER_PRECISION_FP_DTYPES and N > 0:
        amax_i32 = torch.zeros((1,), device=do.device, dtype=torch.int32)
        bwd_scales = torch.empty((3,), device=do.device, dtype=torch.float32)
        BLOCK = 8192
        n_blocks = min(triton.cdiv(N, BLOCK), 320)
        with _cudnn_dev_ctx(do):
            _fp8_absmax_u32_kernel[(n_blocks,)](src, amax_i32, N, BLOCK=BLOCK, num_warps=8)
            _fp8_do_scale_cast_kernel[(n_blocks,)](
                src, amax_i32, amax_v.view(-1), dst, bwd_scales, N, float(sm_ds_coef), BLOCK=BLOCK, num_warps=8
            )
        return do_fp8, bwd_scales

    s_do, ado = _quantize_1d_fp8_ref(src, dst)
    est_ds = (ado.double() * amax_v.view(()).double() * float(sm_ds_coef)).clamp(1e-20, 1e20).to(dtype=torch.float32)
    bwd_scales = torch.stack([s_do, FP8_E4M3_MAX / est_ds, est_ds / FP8_E4M3_MAX]).to(dtype=torch.float32)
    return do_fp8, bwd_scales


def _resolve_neg_preserving_blhd(x: torch.Tensor) -> torch.Tensor:
    """Materialize lazy `_neg_view` / conjugate bits while preserving `BLHD_transposed` vs `BHLD` layout."""
    if torch.compiler.is_compiling():
        return x.resolve_neg().resolve_conj()
    if x.is_neg():
        if (not x.is_contiguous()) and x.ndim == 4 and x.transpose(1, 2).is_contiguous():
            x = x.transpose(1, 2).resolve_neg().transpose(1, 2)
        else:
            x = x.resolve_neg()
    if x.is_conj():
        x = x.resolve_conj()
    return x


def _canonicalize_layout(x: torch.Tensor) -> torch.Tensor:
    """Keep `BHLD` contiguous or `BLHD_transposed` zero-copy; materialize any exotic strided view."""
    x = _resolve_neg_preserving_blhd(x)
    if x.is_contiguous() or (x.ndim == 4 and x.transpose(1, 2).is_contiguous()):
        return x
    return x.contiguous()


CUDNN_FP8_SDPA_HEAD_DIM: int = 128
_VALID_FLOAT_DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float64,
)


def _check_tensor_storage_bounds(
    t: torch.Tensor,
    name: str,
    *,
    forbid_zero_stride: bool = False,
) -> None:
    """Validate non-negative strides, optional non-broadcast dense span, and underlying storage byte bounds."""
    for s in t.stride():
        if not isinstance(s, torch.SymInt) and int(s) < 0:
            raise ValueError(f"{name} must have non-negative strides, got {tuple(t.stride())}")
    # Empty tensors (e.g. Lq=0 `.sum().backward()` producing zero-stride `(0,0,0,0)` grad_out) access 0 bytes.
    if any(not isinstance(d, torch.SymInt) and int(d) == 0 for d in t.shape):
        return
    if forbid_zero_stride:
        for d, s in zip(t.shape, t.stride()):
            if not isinstance(d, torch.SymInt) and not isinstance(s, torch.SymInt) and int(d) > 1 and int(s) == 0:
                raise ValueError(
                    f"{name} must not use zero-stride broadcast views on dims > 1 "
                    f"(got shape={tuple(t.shape)}, strides={tuple(t.stride())})"
                )
    if (
        isinstance(t, torch._subclasses.FakeTensor)
        or torch.compiler.is_compiling()
        or any(isinstance(x, torch.SymInt) for x in (*t.shape, *t.stride()))
    ):
        return
    numel = int(t.numel())
    if numel == 0:
        return
    off_raw = t.storage_offset()
    if isinstance(off_raw, torch.SymInt):
        return
    off = int(off_raw)
    if off < 0:
        raise ValueError(f"{name} has negative storage_offset {off}")
    strides = tuple(int(s) for s in t.stride())
    shape = tuple(int(d) for d in t.shape)
    max_idx = off + sum((d - 1) * s for d, s in zip(shape, strides))
    itemsize = int(t.element_size())
    need_bytes = (max_idx + 1) * itemsize
    nbytes = int(t.untyped_storage().nbytes())
    if nbytes < need_bytes or (forbid_zero_stride and nbytes < (off + numel) * itemsize):
        raise ValueError(
            f"{name} underlying storage ({nbytes} B) is too small for shape={shape} strides={strides} offset={off}"
        )


def _ensure_aligned_16b(t: torch.Tensor) -> torch.Tensor:
    """Ensure 16-byte pointer alignment promised by `_TENSOR_ALIGN` while preserving `BHLD` / `BLHD_transposed` layout."""
    if (
        isinstance(t, torch._subclasses.FakeTensor)
        or t.device.type == "meta"
        or int(t.numel()) == 0
        or ((t.data_ptr() & (_TENSOR_ALIGN - 1)) == 0)
    ):
        return t
    is_blhd = (not t.is_contiguous()) and t.ndim == 4 and t.transpose(1, 2).is_contiguous()
    if is_blhd:
        # #1694-3a: `t.transpose(1, 2)` is already contiguous, so `.contiguous()` is a no-op; clone when misaligned!
        t_blhd = t.transpose(1, 2)
        if not t_blhd.is_contiguous() or ((t_blhd.data_ptr() & (_TENSOR_ALIGN - 1)) != 0):
            t_blhd = t_blhd.clone(memory_format=torch.contiguous_format)
        return t_blhd.transpose(1, 2)
    if t.is_contiguous():
        return t.clone(memory_format=torch.contiguous_format)
    out = t.contiguous()
    if (out.data_ptr() & (_TENSOR_ALIGN - 1)) != 0:
        out = out.clone(memory_format=torch.contiguous_format)
    return out


def _check_cudnn_fp8_sdpa_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    expect_fp8: bool = False,
    forbid_zero_stride: bool = False,
) -> None:
    """Full operand contract BEFORE any quantization / descriptor build (#935 6b + #1524).

    The fwd/bwd graphs bind K and V with Q's head width `D` and Q's `(B, H)`, so a narrower K/V
    (e.g. `[.., 64]` vs Q `[.., 128]`) would make cuDNN read past the end of the K/V allocations.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] tensors, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"cuDNN FP8 SDPA requires Q/K/V on one device; got {q.device}, {k.device}, {v.device}")
    if expect_fp8:
        if (
            q.dtype != torch.float8_e4m3fn
            or k.dtype != torch.float8_e4m3fn
            or v.dtype != torch.float8_e4m3fn
        ):
            raise ValueError(
                f"cuDNN FP8 SDPA backward requires float8_e4m3fn Q/K/V, got {q.dtype}, {k.dtype}, {v.dtype}"
            )
    else:
        if (
            q.dtype not in _VALID_FLOAT_DTYPES
            or k.dtype not in _VALID_FLOAT_DTYPES
            or v.dtype not in _VALID_FLOAT_DTYPES
        ):
            raise ValueError(
                f"cuDNN FP8 SDPA forward requires floating-point Q/K/V, got {q.dtype}, {k.dtype}, {v.dtype}"
            )
    D = int(q.shape[3])
    if D != CUDNN_FP8_SDPA_HEAD_DIM or int(k.shape[3]) != D or int(v.shape[3]) != D:
        raise ValueError(
            f"cuDNN FP8 SDPA requires Q/K/V head width {CUDNN_FP8_SDPA_HEAD_DIM}; "
            f"got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if k.shape[0] != q.shape[0] or int(k.shape[1]) != int(q.shape[1]):
        raise ValueError(f"cuDNN FP8 SDPA requires matching B,H (no GQA); got Q={tuple(q.shape)}, K={tuple(k.shape)}")
    if tuple(v.shape) != tuple(k.shape):
        raise ValueError(f"cuDNN FP8 SDPA requires K.shape == V.shape; got K={tuple(k.shape)}, V={tuple(v.shape)}")
    _check_tensor_storage_bounds(q, "q", forbid_zero_stride=forbid_zero_stride)
    _check_tensor_storage_bounds(k, "k", forbid_zero_stride=forbid_zero_stride)
    _check_tensor_storage_bounds(v, "v", forbid_zero_stride=forbid_zero_stride)


def _check_cudnn_fp8_sdpa_bwd_operands(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    ds_coef_state: torch.Tensor | None,
) -> None:
    """Strictly validate shape, dtype, device, and storage/stride bounds of ALL backward operands (#1524)."""
    _check_cudnn_fp8_sdpa_qkv(q_fp8, k_fp8, v_fp8, expect_fp8=True, forbid_zero_stride=True)
    dev = q_fp8.device
    _check_ds_coef_state(ds_coef_state, dev)
    B, H, Lq, D = q_fp8.shape[0], int(q_fp8.shape[1]), q_fp8.shape[2], int(q_fp8.shape[3])
    expected_o = (B, H, Lq, D)
    expected_stats = (B, H, Lq, 1)

    if o.ndim != 4 or tuple(o.shape) != expected_o:
        raise ValueError(f"Expected O shape {expected_o}, got {tuple(o.shape)}")
    if o.device != dev:
        raise ValueError(f"O device {o.device} does not match Q device {dev}")
    if o.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Unsupported O dtype for cuDNN FP8 SDPA backward: {o.dtype}")
    _check_tensor_storage_bounds(o, "o", forbid_zero_stride=True)

    if do.ndim != 4 or tuple(do.shape) != expected_o:
        raise ValueError(f"Expected dO shape {expected_o}, got {tuple(do.shape)}")
    if do.device != dev:
        raise ValueError(f"dO device {do.device} does not match Q device {dev}")
    if do.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"Unsupported dO dtype for cuDNN FP8 SDPA backward: {do.dtype}")
    _check_tensor_storage_bounds(do, "do", forbid_zero_stride=True)

    if stats.ndim != 4 or tuple(stats.shape) != expected_stats:
        raise ValueError(f"Expected stats shape {expected_stats}, got {tuple(stats.shape)}")
    if stats.device != dev:
        raise ValueError(f"stats device {stats.device} does not match Q device {dev}")
    if stats.dtype != torch.float32:
        raise ValueError(f"stats must be float32, got {stats.dtype}")
    _check_tensor_storage_bounds(stats, "stats", forbid_zero_stride=True)

    if qkv_scales.ndim != 1 or tuple(qkv_scales.shape) != (4,):
        raise ValueError(f"Expected qkv_scales shape (4,), got {tuple(qkv_scales.shape)}")
    if qkv_scales.device != dev:
        raise ValueError(f"qkv_scales device {qkv_scales.device} does not match Q device {dev}")
    if qkv_scales.dtype != torch.float32:
        raise ValueError(f"qkv_scales must be float32, got {qkv_scales.dtype}")
    _check_tensor_storage_bounds(qkv_scales, "qkv_scales", forbid_zero_stride=True)


def _canonicalize_bwd_qkv_fp8(
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canonicalize FP8 Q/K/V to `BHLD_contiguous` or `BLHD_transposed` with matching K/V strides."""
    qc = _canonicalize_layout(q_fp8)
    kc = _canonicalize_layout(k_fp8)
    vc = _canonicalize_layout(v_fp8)
    if kc.stride() != vc.stride():
        kc = kc.contiguous()
        vc = vc.contiguous()
    return qc, kc, vc


def _prep_fwd_inputs(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype]:
    """Compute-dtype resolution + layout canonicalization shared by the real fwd op AND its fake (#1882-4f).

    Applies CUDA autocast when enabled, but NEVER pre-narrows `fp32`/`fp64` inputs to `fp16`/`bf16` before
    scale-invariant FP8 quantization (preventing `1e5 -> fp16 inf` / `1e100 -> fp32 inf` overflow).
    """
    q_ac = _cudnn_resolve_cuda_compute_dtype(q)
    k_ac = _cudnn_resolve_cuda_compute_dtype(k)
    v_ac = _cudnn_resolve_cuda_compute_dtype(v)
    target_dtype = q_ac if q_ac in (torch.bfloat16, torch.float16) else torch.bfloat16
    q_in = _canonicalize_layout(q.to(dtype=q_ac) if q.dtype != q_ac else q)
    k_in = _canonicalize_layout(k.to(dtype=k_ac) if k.dtype != k_ac else k)
    v_in = _canonicalize_layout(v.to(dtype=v_ac) if v.dtype != v_ac else v)
    if k_in.stride() != v_in.stride():
        k_in = k_in.contiguous()
        v_in = v_in.contiguous()
    return q_in, k_in, v_in, target_dtype


def _cast_preserving_blhd(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast `t` to `dtype` while preserving `BLHD_transposed` vs `BHLD_contiguous` strides."""
    t = _resolve_neg_preserving_blhd(t)
    if t.dtype == dtype:
        return t
    if (not t.is_contiguous()) and t.ndim == 4 and t.transpose(1, 2).is_contiguous():
        return t.transpose(1, 2).to(dtype=dtype).transpose(1, 2)
    return t.to(dtype=dtype)


def _empty_like_layout(ref_fp8_or_in: torch.Tensor, shape_bhld: tuple[int, int, int, int], dtype: torch.dtype) -> torch.Tensor:
    """Allocate `shape_bhld` in `BLHD_transposed` iff `ref` is `BLHD_transposed`, else contiguous `BHLD`."""
    B, H, L, D = shape_bhld
    is_blhd = (not ref_fp8_or_in.is_contiguous()) and ref_fp8_or_in.transpose(1, 2).is_contiguous()
    if is_blhd:
        return torch.empty((B, L, H, D), device=ref_fp8_or_in.device, dtype=dtype).transpose(1, 2)
    return torch.empty((B, H, L, D), device=ref_fp8_or_in.device, dtype=dtype)


def _cudnn_fp8_sdpa_fwd_empty(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, out_dtype: torch.dtype, need_bwd: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact SDPA semantics for empty attention: `Lq=0` -> empty `O`; `Lkv=0` -> zero `O`, `LSE=-inf`."""
    B, H, Lq, D = (int(s) for s in q_in.shape)
    q_fp8, k_fp8, v_fp8, qkv_scales = _quantize_qkv_fp8_fused(q_in, k_in, v_in)
    o = _empty_like_layout(q_fp8, (B, H, Lq, D), out_dtype).zero_()
    stats = torch.full((B, H, Lq, 1), float("-inf"), device=q_in.device, dtype=torch.float32)
    if not need_bwd:
        e8 = torch.empty((0,), device=q_in.device, dtype=torch.float8_e4m3fn)
        return o, stats, e8, e8.clone(), e8.clone(), torch.empty((0,), device=q_in.device, dtype=torch.float32)
    return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales


def _ds_quant_coef(sm_scale: float, ds_scale_coef: float) -> float:
    """`dS` magnitude scales with `|softmax_scale|` (a negative scale must not clamp the estimate to `1e-20`)."""
    return abs(float(sm_scale)) * float(ds_scale_coef)


# #935-1: the stateless cold heuristic `est_dS = amax_dO * amax_V * 0.25 * |sm|` omits the D-element reduction of
# dP = dO @ V^T (256x dQ clipping on the admitted two-key D=128 case), while a pure worst-case D-aware bound costs
# ~0.05-0.2 dQ cos on diffuse attention (measured on GB300, #1062). Optional per-caller `ds_coef_state` ([1] FP32)
# mirrors S15's observed scheme: cuDNN's UID-40 `amax_dP` output reports the UNCLIPPED amax(dS) (computed before
# FP8 scaling), so each backward records `c = amax(dS) / (amax_dO * amax_V)` and the next one uses
# `clamp(c * DS_STATE_HEADROOM, cold / 64, 0.5 * D * |sm|)` (0.5 * D * |sm| is the rigorous worst case). Device-side
# only (no host sync, CUDA-graph safe); a non-finite / degenerate observation never overwrites the state.
DS_STATE_HEADROOM: float = 2.0


def new_cudnn_fp8_ds_coef_state(device: torch.device | str | None = None) -> torch.Tensor:
    """Fresh (cold) `[1]` FP32 observed-`dS` coefficient state for `cudnn_fp8_sdpa(..., ds_coef_state=...)`."""
    with torch.inference_mode(False):
        return torch.zeros((1,), device=device, dtype=torch.float32)


_DS_STATE_LOCK = threading.Lock()
_DS_STATE_NEXT_HANDLE: int = 0
# Maps `handle_id -> (weakref.ref(UntypedStorage), view_key)` so handles survive `st.detach(); gc.collect()`
# AND deduplicate repeated registrations of the same `(storage, view_key)` (#1882-4a, #1883-1a).
_DS_STATE_HANDLES: dict[int, tuple[weakref.ref[Any], tuple[Any, ...]]] = {}
_DS_VIEW_TO_HANDLE: dict[tuple[int, tuple[Any, ...]], int] = {}
_DS_SNAP_TO_LIVE_STATE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Maps `UntypedStorage -> {byte_offset: (expected_version, handle_id)}` for 0-valued `_CuDNNHandleTensor` (#1883-1b, test_6).
_CUDNN_HANDLE_MAP: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

_CUDNN_PRESERVING_OPS: frozenset[str] = frozenset({
    "aten.clone.default",
    "aten.detach.default",
    "aten._to_copy.default",
    "aten.alias.default",
    "aten.view.default",
    "aten.view.dtype",
    "aten._unsafe_view.default",
    "aten.reshape.default",
    "aten.slice.Tensor",
    "aten.select.int",
    "aten.narrow.default",
    "aten.squeeze.default",
    "aten.squeeze.dim",
    "aten.squeeze.dims",
    "aten.unsqueeze.default",
    "aten.as_strided.default",
    "aten._pin_memory.default",
})


def _cudnn_state_view_key(state: torch.Tensor) -> tuple[Any, ...]:
    return (
        int(state.storage_offset()),
        tuple(int(d) for d in state.shape),
        tuple(int(s) for s in state.stride()),
        state.dtype,
        state.device,
    )


def _register_ds_state_handle(state: torch.Tensor | None) -> int:
    """Register or reuse a live `ds_coef_state` `(storage, view_key)` handle (`0` if `None`, `-1` under compile)."""
    global _DS_STATE_NEXT_HANDLE
    if state is None:
        return 0
    if torch.compiler.is_compiling() or _is_cudnn_fake_tensor(state):
        return -1
    ust = state.untyped_storage()
    vkey = _cudnn_state_view_key(state)
    lookup_key = (int(ust._cdata), vkey)
    with _DS_STATE_LOCK:
        existing = _DS_VIEW_TO_HANDLE.get(lookup_key)
        if existing is not None:
            ent = _DS_STATE_HANDLES.get(existing)
            if ent is not None and ent[0]() is ust:
                return existing
            _DS_VIEW_TO_HANDLE.pop(lookup_key, None)
            _DS_STATE_HANDLES.pop(existing, None)
        _DS_STATE_NEXT_HANDLE += 1
        h = _DS_STATE_NEXT_HANDLE

        def _cleanup(_r: Any, _h: int = h, _lk: tuple[int, tuple[Any, ...]] = lookup_key) -> None:
            with _DS_STATE_LOCK:
                _DS_STATE_HANDLES.pop(_h, None)
                if _DS_VIEW_TO_HANDLE.get(_lk) == _h:
                    _DS_VIEW_TO_HANDLE.pop(_lk, None)

        _DS_STATE_HANDLES[h] = (weakref.ref(ust, _cleanup), vkey)
        _DS_VIEW_TO_HANDLE[lookup_key] = h
        return h


def _reconstruct_ds_state_view(entry: tuple[weakref.ref[Any], tuple[Any, ...]] | None) -> torch.Tensor | None:
    if entry is None:
        return None
    ust_ref, (v_off, v_shape, v_stride, v_dtype, v_dev) = entry
    ust = ust_ref()
    if ust is None:
        return None
    dev_ctx = torch.cuda.device(v_dev) if (isinstance(v_dev, torch.device) and v_dev.type == "cuda") else contextlib.nullcontext()
    with dev_ctx, torch.no_grad(), torch.inference_mode(False):
        mut_st = torch.empty((0,), dtype=v_dtype, device=v_dev)
        mut_st.set_(ust, v_off, v_shape, v_stride)
        return mut_st


def _cudnn_extract_handle_id(t: torch.Tensor | None) -> int:
    if t is None or _is_cudnn_fake_tensor(t) or t.is_meta or t.is_neg() or t.is_conj():
        return 0
    with torch._C.DisableTorchFunctionSubclass():
        nbytes = int(t.numel()) * int(t.element_size())
        if nbytes == 8 and t.is_contiguous():
            bmap = _CUDNN_HANDLE_MAP.get(t.untyped_storage())
            if isinstance(bmap, dict):
                boff = int(t.storage_offset()) * int(t.element_size())
                rec = bmap.get(boff)
                if rec is not None and rec[0] <= int(t._version) <= rec[1]:
                    if t.device.type == "cpu":
                        plain_b = t.as_subclass(torch.Tensor) if isinstance(t, _CuDNNHandleTensor) else t
                        if int(plain_b.detach().view(torch.uint8).reshape(8).view(torch.int64)[0].item()) != 0:
                            return 0
                    return int(rec[2])
        if (
            t.dtype == torch.int64
            and int(t.numel()) == 1
            and (not isinstance(t, _CuDNNHandleTensor))
            and (t.untyped_storage() not in _CUDNN_HANDLE_MAP)
        ):
            raw_v = int(t.detach().cpu().reshape(-1)[0].item())
            if raw_v > 0:
                return raw_v
    return 0


_CUDNN_HANDLE_PRESERVING_FNAMES: frozenset[str] = frozenset(
    {
        "clone", "detach", "alias", "to", "_to_copy", "cpu", "cuda", "contiguous",
        "pin_memory", "_pin_memory",
        "view", "reshape", "_unsafe_view", "slice", "select",
        "squeeze", "unsqueeze", "as_strided", "narrow", "__getitem__",
    }
)
_CUDNN_HANDLE_INPLACE_SPECIAL: frozenset[str] = frozenset(
    {
        "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__",
        "__imod__", "__iand__", "__ior__", "__ixor__", "__ilshift__",
        "__irshift__", "__ipow__", "__setitem__", "set_",
    }
)


def _cudnn_invalidate_handle_range(t: torch.Tensor, pre_ver: int | None = None) -> None:
    if _is_cudnn_fake_tensor(t) or t.is_meta:
        return
    bmap = _CUDNN_HANDLE_MAP.get(t.untyped_storage())
    if not isinstance(bmap, dict):
        return
    if not t.is_contiguous():
        bmap.clear()
        return
    boff = int(t.storage_offset()) * int(t.element_size())
    bend = boff + int(t.numel()) * int(t.element_size())
    post_ver = int(t._version)
    for k in list(bmap.keys()):
        if not (k + 8 <= boff or k >= bend):
            bmap.pop(k, None)
        elif pre_ver is not None and bmap[k][0] <= pre_ver <= bmap[k][1]:
            bmap[k] = (post_ver, post_ver, bmap[k][2])


def _cudnn_wrap_handle_subclass(raw: torch.Tensor) -> "_CuDNNHandleTensor":
    with torch._C.DisableTorchFunctionSubclass():
        return raw if isinstance(raw, _CuDNNHandleTensor) else raw.as_subclass(_CuDNNHandleTensor)


class _CuDNNHandleTensor(torch.Tensor):
    """Deterministic `0`-valued CPU `int64[1]` handle carrier (`opcheck`-, `with_effects`-, & `saved_tensors_hooks`-safe, #1883-1b)."""

    __slots__ = ()

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> "_CuDNNHandleTensor":
        return torch.Tensor._make_subclass(cls, data, False)

    def __deepcopy__(self, memo: dict[int, Any]) -> torch.Tensor:
        if id(self) in memo:
            return memo[id(self)]
        hid = _cudnn_extract_handle_id(self)
        with torch._C.DisableTorchFunctionSubclass():
            raw_cp = self.as_subclass(torch.Tensor).clone()
            if hid > 0 and raw_cp.is_contiguous() and int(raw_cp.numel()) * int(raw_cp.element_size()) == 8:
                ht = raw_cp.as_subclass(_CuDNNHandleTensor)
                boff = int(ht.storage_offset()) * int(ht.element_size())
                v_cp = int(ht._version)
                _CUDNN_HANDLE_MAP.setdefault(ht.untyped_storage(), {})[boff] = (v_cp, v_cp, hid)
                memo[id(self)] = ht
                return ht
        memo[id(self)] = raw_cp
        return raw_cp

    def __reduce_ex__(self, proto: int) -> Any:
        with torch._C.DisableTorchFunctionSubclass():
            plain = self.as_subclass(torch.Tensor)
            return plain.__reduce_ex__(proto)

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        kw = {} if kwargs is None else kwargs
        fname = getattr(func, "__name__", "").split(".", 1)[0]
        with torch._C.DisableTorchFunctionSubclass():
            prop_nm = ""
            if fname == "__get__":
                prop_nm = getattr(getattr(func, "__self__", None), "__name__", "")
                if prop_nm != "data":
                    return func(*args, **kw)

            out_kw = kw.get("out")
            if out_kw is not None:
                raw_ret = func(*args, **kw)
                outs = out_kw if isinstance(out_kw, (tuple, list)) else (out_kw,)
                for ot in outs:
                    if isinstance(ot, torch.Tensor):
                        _cudnn_invalidate_handle_range(ot)
                        if isinstance(ot, _CuDNNHandleTensor):
                            ot.__class__ = torch.Tensor
                return raw_ret

            if fname == "copy_" and len(args) >= 1 and isinstance(args[0], torch.Tensor):
                dst = args[0]
                src = args[1] if len(args) >= 2 else kw.get("other", kw.get("src"))
                if not isinstance(src, torch.Tensor):
                    return func(*args, **kw)
                src_hid = _cudnn_extract_handle_id(src)
                pre_ver = int(dst._version) if not (_is_cudnn_fake_tensor(dst) or dst.is_meta) else None
                raw_ret = func(*args, **kw)
                if not (_is_cudnn_fake_tensor(dst) or dst.is_meta):
                    _cudnn_invalidate_handle_range(dst, pre_ver=pre_ver)
                    if (
                        src_hid > 0
                        and dst.is_contiguous()
                        and not dst.is_neg()
                        and not dst.is_conj()
                        and int(dst.numel()) * int(dst.element_size()) == 8
                    ):
                        boff = int(dst.storage_offset()) * int(dst.element_size())
                        vd = int(dst._version)
                        _CUDNN_HANDLE_MAP.setdefault(dst.untyped_storage(), {})[boff] = (vd, vd, src_hid)
                        if type(dst) is torch.Tensor and dst.dtype == torch.int64 and tuple(dst.shape) == (1,) and dst._base is None:
                            dst.__class__ = _CuDNNHandleTensor
                    elif isinstance(dst, _CuDNNHandleTensor):
                        dst.__class__ = torch.Tensor
                return raw_ret

            src0 = args[0] if (len(args) >= 1 and isinstance(args[0], torch.Tensor)) else kw.get("input", kw.get("self"))
            if (
                (fname in _CUDNN_HANDLE_PRESERVING_FNAMES or (fname == "__get__" and prop_nm == "data"))
                and isinstance(src0, torch.Tensor)
            ):
                src_hid = _cudnn_extract_handle_id(src0)
                with (torch.inference_mode(False) if (src_hid > 0 and fname == "clone") else contextlib.nullcontext()):
                    raw_ret = func(*args, **kw)
                if (
                    src_hid > 0
                    and isinstance(raw_ret, torch.Tensor)
                    and not (_is_cudnn_fake_tensor(raw_ret) or raw_ret.is_meta)
                    and raw_ret.is_contiguous()
                    and not raw_ret.is_neg()
                    and not raw_ret.is_conj()
                    and int(raw_ret.numel()) * int(raw_ret.element_size()) == 8
                ):
                    ht = raw_ret if isinstance(raw_ret, _CuDNNHandleTensor) else raw_ret.as_subclass(_CuDNNHandleTensor)
                    boff = int(ht.storage_offset()) * int(ht.element_size())
                    vh = int(ht._version)
                    _CUDNN_HANDLE_MAP.setdefault(ht.untyped_storage(), {})[boff] = (vh, vh, src_hid)
                    return ht
                return raw_ret

            is_mut = (
                (
                    not fname.startswith("_")
                    and not fname.endswith("__")
                    and fname.endswith("_")
                    and fname not in ("record_stream", "requires_grad_", "pin_memory_", "detach_")
                )
                or fname in _CUDNN_HANDLE_INPLACE_SPECIAL
                or bool(getattr(getattr(func, "_schema", None), "is_mutable", False))
            )
            if is_mut and len(args) >= 1 and isinstance(args[0], torch.Tensor):
                t0 = args[0]
                pre0 = int(t0._version) if not (_is_cudnn_fake_tensor(t0) or t0.is_meta) else None
                raw_ret = func(*args, **kw)
                _cudnn_invalidate_handle_range(t0, pre_ver=pre0)
                if isinstance(t0, _CuDNNHandleTensor):
                    t0.__class__ = torch.Tensor
                return raw_ret

            return func(*args, **kw)


def _cudnn_make_handle_tensor(handle_id: int) -> torch.Tensor:
    with torch.inference_mode(False):
        raw = torch.zeros((1,), dtype=torch.int64, device="cpu")
    if handle_id <= 0:
        return raw
    ht = _cudnn_wrap_handle_subclass(raw)
    with torch._C.DisableTorchFunctionSubclass():
        vh = int(ht._version)
        _CUDNN_HANDLE_MAP[ht.untyped_storage()] = {0: (vh, vh, int(handle_id))}
    return ht


def _check_ds_coef_state(state: torch.Tensor | None, device: torch.device) -> None:
    if state is None:
        return
    if state.dtype != torch.float32 or tuple(state.shape) != (1,) or state.device != device or not state.is_contiguous():
        raise ValueError(
            f"ds_coef_state must be a contiguous 1-element float32 tensor on {device}; "
            f"got {tuple(state.shape)} {state.dtype} on {state.device}"
        )


def _ds_state_bounds(sm_scale: float, ds_scale_coef: float, D: int) -> tuple[float, float, float]:
    cold = _ds_quant_coef(sm_scale, ds_scale_coef)
    hi = 0.5 * float(D) * abs(float(sm_scale))  # rigorous worst case |dS| <= 0.5 * D * |sm| * amax_dO * amax_V
    return cold, min(cold / 64.0, hi), hi


def _apply_ds_coef_state_(
    state: torch.Tensor, qkv_scales: torch.Tensor, bwd_scales: torch.Tensor, sm_scale: float, ds_scale_coef: float, D: int
) -> torch.Tensor:
    """In place `bwd_scales[1:3]` from the delayed observed coefficient (cold heuristic while the state is unset)."""
    cold, lo, hi = _ds_state_bounds(sm_scale, ds_scale_coef, D)
    if _HAS_TRITON and bwd_scales.is_cuda:
        with _cudnn_dev_ctx(bwd_scales):
            _fp8_ds_state_scale_kernel[(1,)](
                state, qkv_scales, bwd_scales, float(cold), float(lo), float(hi), float(DS_STATE_HEADROOM), num_warps=1
            )
        return bwd_scales
    c = state.reshape(()).float()
    ok = torch.isfinite(c) & (c > 0) & (c < 3.0e38)
    coef = torch.where(ok, (c * DS_STATE_HEADROOM).clamp(lo, hi), torch.full_like(c, cold))
    est = (bwd_scales[0] * FP8_E4M3_MAX * qkv_scales[3] * coef).clamp(1e-20, 1e20)
    bwd_scales[1] = FP8_E4M3_MAX / est
    bwd_scales[2] = est / FP8_E4M3_MAX
    return bwd_scales


def _update_ds_coef_state_(
    state: torch.Tensor, amax_ds: torch.Tensor, qkv_scales: torch.Tensor, bwd_scales: torch.Tensor
) -> torch.Tensor:
    """In place `state = amax(dS) / (amax_dO * amax_V)` iff amax(dS) > 0, the denominator is in (1e-30, 3e38) and the
    ratio is finite and positive; otherwise the previous (warm) value is kept."""
    if _HAS_TRITON and state.is_cuda:
        with _cudnn_dev_ctx(state):
            _fp8_ds_state_update_kernel[(1,)](state, amax_ds, qkv_scales, bwd_scales, num_warps=1)
        return state
    denom = (bwd_scales[0] * FP8_E4M3_MAX * qkv_scales[3]).float()
    a = amax_ds.reshape(()).float()
    denom_ok = torch.isfinite(denom) & (denom > 1e-30) & (denom < 3.0e38)
    a_ok = torch.isfinite(a) & (a > 0) & (a < 3.0e38)
    obs = a / torch.where(denom_ok, denom, torch.ones_like(denom))
    ok = denom_ok & a_ok & torch.isfinite(obs) & (obs > 0) & (obs < 3.0e38)
    state.copy_(torch.where(ok, obs, state.reshape(())).reshape(state.shape))
    return state


@torch.library.custom_op("gb300_lab::cudnn_fp8_capture_ds_handle_v1", mutates_args=())
def _cudnn_fp8_capture_ds_handle_v1(ds_coef_state: torch.Tensor) -> torch.Tensor:
    """Capture a `0`-valued CPU `int64[1]` handle carrier for `ds_coef_state` (`opcheck`- & offload-hook-safe)."""
    if _is_cudnn_fake_tensor(ds_coef_state):
        return torch.zeros((1,), dtype=torch.int64, device="cpu")
    hid = _register_ds_state_handle(ds_coef_state)
    return _cudnn_make_handle_tensor(hid)


@_cudnn_fp8_capture_ds_handle_v1.register_fake
def _(ds_coef_state: torch.Tensor) -> torch.Tensor:
    return torch.zeros((1,), dtype=torch.int64, device="cpu")


def _cudnn_fp8_capture_ds_handle_autocast_cuda(_keyset, ds_coef_state: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        return _cudnn_fp8_capture_ds_handle_v1._opoverload(ds_coef_state)


_cudnn_fp8_capture_ds_handle_v1._lib.impl(
    _cudnn_fp8_capture_ds_handle_v1._name,
    _cudnn_fp8_capture_ds_handle_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)
if _HAS_ORDERED_EFFECTS and callable(_register_effectful_op):
    _register_effectful_op(torch.ops.gb300_lab.cudnn_fp8_capture_ds_handle_v1.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_lab::cudnn_fp8_snap_ds_state_v1", mutates_args=())
def _cudnn_fp8_snap_ds_state_v1(ds_coef_state: torch.Tensor) -> torch.Tensor:
    """Effectful (`_EffectType.ORDERED` -> `MUST_SAVE`) immutable snapshot of `ds_coef_state` (#1694-2a)."""
    with torch.inference_mode(False):
        snap = ds_coef_state.detach().clone(memory_format=torch.contiguous_format)
    if not _is_cudnn_fake_tensor(ds_coef_state) and not _is_cudnn_fake_tensor(snap):
        _DS_SNAP_TO_LIVE_STATE[snap.untyped_storage()] = (
            weakref.ref(ds_coef_state.untyped_storage()),
            _cudnn_state_view_key(ds_coef_state),
        )
    return snap


@_cudnn_fp8_snap_ds_state_v1.register_fake
def _(ds_coef_state: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(ds_coef_state, memory_format=torch.contiguous_format)


def _cudnn_fp8_snap_ds_state_autocast_cuda(_keyset, ds_coef_state: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        return _cudnn_fp8_snap_ds_state_v1._opoverload(ds_coef_state)


_cudnn_fp8_snap_ds_state_v1._lib.impl(
    _cudnn_fp8_snap_ds_state_v1._name,
    _cudnn_fp8_snap_ds_state_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)
if _HAS_ORDERED_EFFECTS and callable(_register_effectful_op):
    _register_effectful_op(torch.ops.gb300_lab.cudnn_fp8_snap_ds_state_v1.default, _EffectType.ORDERED)


@torch.library.custom_op("gb300_lab::cudnn_fp8_commit_ds_state_v1", mutates_args=())
def _cudnn_fp8_commit_ds_state_v1(
    anchor_t: torch.Tensor,
    k_ref: torch.Tensor,
    ds_snap: torch.Tensor,
    ds_handle: int,
    ds_work: torch.Tensor,
    ds_h_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Publish observed `ds_work` back to live `ds_coef_state` without invalidating AOT `saved_tensors` (#1694-2a, #1882-4b, #1883-1b)."""
    if (
        not _is_cudnn_fake_tensor(ds_work)
        and int(anchor_t.numel()) > 0
        and int(k_ref.numel()) > 0
    ):
        entry: tuple[weakref.ref[Any], tuple[Any, ...]] | None = None
        if not _is_cudnn_fake_tensor(ds_snap):
            entry = _DS_SNAP_TO_LIVE_STATE.get(ds_snap.untyped_storage())
        if entry is None and ds_h_t is not None:
            hid_t = _cudnn_extract_handle_id(ds_h_t)
            if hid_t > 0:
                with _DS_STATE_LOCK:
                    entry = _DS_STATE_HANDLES.get(hid_t)
        if entry is None and int(ds_handle) > 0:
            with _DS_STATE_LOCK:
                entry = _DS_STATE_HANDLES.get(int(ds_handle))
        mut_st = _reconstruct_ds_state_view(entry)
        if mut_st is not None and not _is_cudnn_fake_tensor(mut_st):
            with _cudnn_dev_ctx(mut_st), torch.no_grad(), torch.inference_mode(False):
                # #1882-4b: never overwrite a warm live state with a stale cold/unchanged `ds_snap` from a zero-dO bwd.
                valid_new = torch.isfinite(ds_work) & (ds_work > 0) & (ds_work < 3.0e38) & (ds_work != ds_snap)
                mut_st.copy_(torch.where(valid_new, ds_work, mut_st))
    return torch.empty((0,), device=anchor_t.device, dtype=torch.float32)


@_cudnn_fp8_commit_ds_state_v1.register_fake
def _(
    anchor_t: torch.Tensor,
    k_ref: torch.Tensor,
    ds_snap: torch.Tensor,
    ds_handle: int,
    ds_work: torch.Tensor,
    ds_h_t: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((0,), device=anchor_t.device, dtype=torch.float32)


def _cudnn_fp8_commit_ds_state_autocast_cuda(
    _keyset,
    anchor_t: torch.Tensor,
    k_ref: torch.Tensor,
    ds_snap: torch.Tensor,
    ds_handle: int,
    ds_work: torch.Tensor,
    ds_h_t: torch.Tensor | None = None,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        return _cudnn_fp8_commit_ds_state_v1._opoverload(anchor_t, k_ref, ds_snap, ds_handle, ds_work, ds_h_t)


_cudnn_fp8_commit_ds_state_v1._lib.impl(
    _cudnn_fp8_commit_ds_state_v1._name,
    _cudnn_fp8_commit_ds_state_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)
if _HAS_ORDERED_EFFECTS and callable(_register_effectful_op):
    _register_effectful_op(torch.ops.gb300_lab.cudnn_fp8_commit_ds_state_v1.default, _EffectType.ORDERED)


# =============================================================================
# 4. torch.library.custom_op Registrations (Selective AutocastCUDA + FakeTensor Safe)
# =============================================================================


@torch.library.custom_op("gb300_lab::cudnn_fp8_sdpa_fwd_v1", mutates_args=())
def _cudnn_fp8_sdpa_fwd_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    need_bwd: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Native `cuDNN 9.26` Blackwell FP8 SDPA forward.

    Returns `(o, stats, q_fp8, k_fp8, v_fp8, qkv_scales [4] = [s_q, s_k, s_v, amax_v])`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] tensors, got {q.shape}, {k.shape}, {v.shape}")
    _check_cudnn_fp8_sdpa_qkv(q, k, v)
    q_in, k_in, v_in, target_dtype = _prep_fwd_inputs(q, k, v)

    B, H, Lq, D = q_in.shape
    Lkv = int(k_in.shape[2])
    if q_in.numel() == 0 or k_in.numel() == 0:
        # Empty attention (#935 P2): never build a cuDNN plan or reduce an empty tensor.
        return _cudnn_fp8_sdpa_fwd_empty(q_in, k_in, v_in, target_dtype, bool(need_bwd))
    if not is_cudnn_fp8_sdpa_available(q_in.device):
        raise RuntimeError("Native cuDNN >= 9.25 Blackwell FP8 SDPA is not available on this device")

    q_fp8, k_fp8, v_fp8, qkv_scales = _quantize_qkv_fp8_fused(q_in, k_in, v_in)

    # #1697-1: cuDNN 9.26 SM100/SM103 FP8 SDPA finalizes plans ONLY for BF16 output (`_DT_BF16`), not `_DT_HALF`.
    # Execute `O` in `torch.bfloat16` internally and convert back when `target_dtype == torch.float16`.
    exec_dtype = torch.bfloat16
    if (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous():
        o_exec = torch.empty((B, Lq, H, D), device=q_in.device, dtype=exec_dtype).transpose(1, 2)
    else:
        o_exec = torch.empty((B, H, Lq, D), device=q_in.device, dtype=exec_dtype)
    stats = torch.empty((B, H, Lq, 1), device=q_in.device, dtype=torch.float32)

    o_dt = _torch_to_cudnn_dtype(exec_dtype)
    dev_idx = (q_in.device.index if q_in.device.index is not None else torch.cuda.current_device()) if (q_in.is_cuda and not _is_cudnn_fake_tensor(q_in)) else -1
    with _cudnn_dev_ctx(q_in):
        handle = _get_thread_handle(q_in.device)
        q_s = tuple(int(s) for s in q_fp8.stride())
        k_s = tuple(int(s) for s in k_fp8.stride())
        entry = _acquire_fwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)
        try:
            plan, ws_bytes = entry.plan, entry.ws_bytes
            const_sc = _get_const_scalars(q_in.device)
            amax_sink = torch.empty((2,), device=q_in.device, dtype=torch.float32)
            ws = torch.empty(max(ws_bytes, 16), device=q_in.device, dtype=torch.uint8)
            sm_c = ctypes.c_float(float(sm_scale))

            c_vp, c_i64 = ctypes.c_void_p, ctypes.c_int64
            uids = (c_i64 * 14)(1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17)
            base_s = qkv_scales.data_ptr()
            base_c = const_sc.data_ptr()
            base_a = amax_sink.data_ptr()
            ptrs = (c_vp * 14)(
                q_fp8.data_ptr(),
                k_fp8.data_ptr(),
                v_fp8.data_ptr(),
                o_exec.data_ptr(),
                stats.data_ptr(),
                ctypes.addressof(sm_c),
                base_s + 0,     # descale_q
                base_s + 4,     # descale_k
                base_s + 8,     # descale_v
                base_c + 0,     # descale_s = 1/448
                base_c + 4,     # scale_s   = 448
                base_c + 8,     # scale_o   = 1.0 (BF16 out)
                base_a + 0,     # amax_s    (scratch)
                base_a + 4,     # amax_o    (scratch)
            )
            vp = c_vp()
            _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_VP, ctypes.byref(vp)), "fwd vp")
            try:
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1000, _T_INT64, 14, uids), "fwd vp u")
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1001, _T_VOID_P, 14, ptrs), "fwd vp p")
                ws_p = c_vp(ws.data_ptr())
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1003, _T_VOID_P, 1, ctypes.byref(ws_p)), "fwd vp ws")
                _chk(_LIB_GRAPH.cudnnBackendFinalize(vp), "fwd vp fin")
                _chk(_LIB_GRAPH.cudnnBackendExecute(handle, plan, vp), "fwd exec")
            finally:
                _LIB_GRAPH.cudnnBackendDestroyDescriptor(vp)
                del ws, amax_sink
        finally:
            _release_plan_entry(entry)

    o = _cast_preserving_blhd(o_exec, target_dtype)

    if not need_bwd:
        return (
            o,
            stats,
            torch.empty((0,), device=q_in.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q_in.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q_in.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q_in.device, dtype=torch.float32),
        )
    return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales


@_cudnn_fp8_sdpa_fwd_v1.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, need_bwd: bool):
    _check_cudnn_fp8_sdpa_qkv(q, k, v)
    q, k, v, out_dt = _prep_fwd_inputs(q, k, v)  # mirror the real op's post-cast layout decisions exactly
    B, H, Lq, D = q.shape
    Lkv = k.shape[2]
    q_blhd = (not q.is_contiguous()) and q.transpose(1, 2).is_contiguous()
    kv_blhd = (not k.is_contiguous()) and k.transpose(1, 2).is_contiguous() and (k.stride() == v.stride())
    o = (
        torch.empty((B, Lq, H, D), device=q.device, dtype=out_dt).transpose(1, 2)
        if q_blhd
        else torch.empty((B, H, Lq, D), device=q.device, dtype=out_dt)
    )
    stats = torch.empty((B, H, Lq, 1), device=q.device, dtype=torch.float32)
    if not need_bwd:
        return (
            o,
            stats,
            torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=q.device, dtype=torch.float32),
        )
    q_fp8 = (
        torch.empty((B, Lq, H, D), device=q.device, dtype=torch.float8_e4m3fn).transpose(1, 2)
        if q_blhd
        else torch.empty((B, H, Lq, D), device=q.device, dtype=torch.float8_e4m3fn)
    )
    k_fp8 = (
        torch.empty((B, Lkv, H, D), device=q.device, dtype=torch.float8_e4m3fn).transpose(1, 2)
        if kv_blhd
        else torch.empty((B, H, Lkv, D), device=q.device, dtype=torch.float8_e4m3fn)
    )
    v_fp8 = (
        torch.empty((B, Lkv, H, D), device=q.device, dtype=torch.float8_e4m3fn).transpose(1, 2)
        if kv_blhd
        else torch.empty((B, H, Lkv, D), device=q.device, dtype=torch.float8_e4m3fn)
    )
    qkv_scales = torch.empty((4,), device=q.device, dtype=torch.float32)
    return o, stats, q_fp8, k_fp8, v_fp8, qkv_scales


def _cudnn_fp8_sdpa_fwd_autocast_cuda(_keyset, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, need_bwd: bool):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        qc = q.to(dtype=dt) if (q.is_cuda and q.dtype in _LOWER_PRECISION_FP_DTYPES and q.dtype != dt) else q
        kc = k.to(dtype=dt) if (k.is_cuda and k.dtype in _LOWER_PRECISION_FP_DTYPES and k.dtype != dt) else k
        vc = v.to(dtype=dt) if (v.is_cuda and v.dtype in _LOWER_PRECISION_FP_DTYPES and v.dtype != dt) else v
        return _cudnn_fp8_sdpa_fwd_v1._opoverload(qc, kc, vc, sm_scale, need_bwd)


_cudnn_fp8_sdpa_fwd_v1._lib.impl(
    _cudnn_fp8_sdpa_fwd_v1._name,
    _cudnn_fp8_sdpa_fwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::cudnn_fp8_sdpa_bwd_v1", mutates_args=("ds_coef_state",))
def _cudnn_fp8_sdpa_bwd_v1(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
    ds_coef_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Native `cuDNN 9.26` Blackwell FP8 SDPA backward (`0 B` persistent workspace VRAM!).

    `ds_coef_state` (optional `[1]` FP32, mutated in place): delayed observed-`dS` coefficient (#935-1).
    """
    _check_cudnn_fp8_sdpa_bwd_operands(q_fp8, k_fp8, v_fp8, o, do, stats, qkv_scales, ds_coef_state)
    q_fp8, k_fp8, v_fp8 = _canonicalize_bwd_qkv_fp8(q_fp8, k_fp8, v_fp8)
    out_dtype = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    B, H, Lq, D = q_fp8.shape
    Lkv = int(k_fp8.shape[2])
    if q_fp8.numel() == 0 or k_fp8.numel() == 0:
        # Empty attention (#935 P2): O is constant (empty / zero) so dQ = 0, dK = dV = 0; no plan, no reduction.
        return (
            _empty_like_layout(q_fp8, (B, H, Lq, D), out_dtype).zero_(),
            _empty_like_layout(k_fp8, (B, H, Lkv, D), out_dtype).zero_(),
            _empty_like_layout(k_fp8, (B, H, Lkv, D), out_dtype).zero_(),
        )

    # #1697-1 & #1882-4f: cuDNN 9.26 SM100/SM103 FP8 SDPA finalizes plans ONLY for BF16 `O`/`dQ`/`dK`/`dV`.
    # Keep `do` in its native precision (`fp64`/`fp32`/`bf16`/`fp16`) for full scale-invariant quantization.
    exec_dtype = torch.bfloat16
    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o_c = _cast_preserving_blhd(o, exec_dtype)
    if o_c.stride() != q_fp8.stride():
        o_c = o_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else o_c.contiguous()
    do_c = _resolve_neg_preserving_blhd(do)
    if do_c.stride() != q_fp8.stride():
        do_c = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()

    qkv_scales = _resolve_neg_preserving_blhd(qkv_scales).contiguous()
    stats = _resolve_neg_preserving_blhd(stats).contiguous()

    q_fp8 = _ensure_aligned_16b(q_fp8)
    k_fp8 = _ensure_aligned_16b(k_fp8)
    v_fp8 = _ensure_aligned_16b(v_fp8)
    o_c = _ensure_aligned_16b(o_c)
    stats = _ensure_aligned_16b(stats)

    do_fp8, bwd_scales = _quantize_do_fp8_fused(do_c, qkv_scales.narrow(0, 3, 1), _ds_quant_coef(sm_scale, ds_scale_coef))
    if ds_coef_state is not None:
        _apply_ds_coef_state_(ds_coef_state, qkv_scales, bwd_scales, sm_scale, ds_scale_coef, int(D))

    if (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous():
        dq_exec = torch.empty((B, Lq, H, D), device=q_fp8.device, dtype=exec_dtype).transpose(1, 2)
    else:
        dq_exec = torch.empty((B, H, Lq, D), device=q_fp8.device, dtype=exec_dtype)
    if (not k_fp8.is_contiguous()) and k_fp8.transpose(1, 2).is_contiguous():
        dk_exec = torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=exec_dtype).transpose(1, 2)
        dv_exec = torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=exec_dtype).transpose(1, 2)
    else:
        dk_exec = torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=exec_dtype)
        dv_exec = torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=exec_dtype)

    o_dt = _torch_to_cudnn_dtype(exec_dtype)
    dev_idx = (q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()) if (q_fp8.is_cuda and not _is_cudnn_fake_tensor(q_fp8)) else -1
    with _cudnn_dev_ctx(q_fp8):
        handle = _get_thread_handle(q_fp8.device)
        q_s = tuple(int(s) for s in q_fp8.stride())
        k_s = tuple(int(s) for s in k_fp8.stride())
        entry = _acquire_bwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)
        try:
            plan, ws_bytes = entry.plan, entry.ws_bytes
            const_sc = _get_const_scalars(q_fp8.device)
            amax_sink = torch.empty((4,), device=q_fp8.device, dtype=torch.float32)
            ws = torch.empty(max(ws_bytes, 16), device=q_fp8.device, dtype=torch.uint8)
            sm_c = ctypes.c_float(float(sm_scale))

            c_vp, c_i64 = ctypes.c_void_p, ctypes.c_int64
            base_s = qkv_scales.data_ptr()
            base_b = bwd_scales.data_ptr()
            base_c = const_sc.data_ptr()
            base_a = amax_sink.data_ptr()
            uids = (c_i64 * 27)(
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
                40, 41, 42, 43,
            )
            ptrs = (c_vp * 27)(
                q_fp8.data_ptr(),
                k_fp8.data_ptr(),
                k_fp8.data_ptr(),
                v_fp8.data_ptr(),
                o_c.data_ptr(),
                do_fp8.data_ptr(),
                stats.data_ptr(),
                dq_exec.data_ptr(),
                dk_exec.data_ptr(),
                dv_exec.data_ptr(),
                ctypes.addressof(sm_c),
                base_s + 0,            # descale_q
                base_s + 4,            # descale_k
                base_s + 8,            # descale_v
                base_b + 0,            # descale_do
                base_c + 0,            # descale_s = 1/448
                base_b + 8,            # descale_dp
                base_c + 4,            # scale_s   = 448
                base_b + 4,            # scale_dp
                base_c + 8,            # scale_dq  = 1.0
                base_c + 8,            # scale_dk  = 1.0
                base_c + 8,            # scale_dv  = 1.0
                base_c + 8,            # descale_o = 1.0 (BF16 O)
                base_a + 0,            # amax_dp
                base_a + 4,            # amax_dq
                base_a + 8,            # amax_dk
                base_a + 12,           # amax_dv
            )
            vp = c_vp()
            _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_VP, ctypes.byref(vp)), "bwd vp")
            try:
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1000, _T_INT64, 27, uids), "bwd vp u")
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1001, _T_VOID_P, 27, ptrs), "bwd vp p")
                ws_p = c_vp(ws.data_ptr())
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(vp, 1003, _T_VOID_P, 1, ctypes.byref(ws_p)), "bwd vp ws")
                _chk(_LIB_GRAPH.cudnnBackendFinalize(vp), "bwd vp fin")
                _chk(_LIB_GRAPH.cudnnBackendExecute(handle, plan, vp), "bwd exec")
                if ds_coef_state is not None:
                    # UID 40 (`amax_dp`) = amax(|dS|) BEFORE FP8 scaling -> unclipped observation for the next step.
                    _update_ds_coef_state_(ds_coef_state, amax_sink.narrow(0, 0, 1), qkv_scales, bwd_scales)
            finally:
                _LIB_GRAPH.cudnnBackendDestroyDescriptor(vp)
                del ws, amax_sink, do_fp8, bwd_scales
        finally:
            _release_plan_entry(entry)

    dq = _cast_preserving_blhd(dq_exec, out_dtype)
    dk = _cast_preserving_blhd(dk_exec, out_dtype)
    dv = _cast_preserving_blhd(dv_exec, out_dtype)
    return dq, dk, dv


@_cudnn_fp8_sdpa_bwd_v1.register_fake
def _(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
    ds_coef_state: torch.Tensor | None = None,
):
    _check_cudnn_fp8_sdpa_bwd_operands(q_fp8, k_fp8, v_fp8, o, do, stats, qkv_scales, ds_coef_state)
    q_fp8, k_fp8, _v_fp8 = _canonicalize_bwd_qkv_fp8(q_fp8, k_fp8, v_fp8)
    B, H, Lq, D = q_fp8.shape
    Lkv = k_fp8.shape[2]
    out_dt = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    q_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    k_blhd = (not k_fp8.is_contiguous()) and k_fp8.transpose(1, 2).is_contiguous()
    dq = (
        torch.empty((B, Lq, H, D), device=q_fp8.device, dtype=out_dt).transpose(1, 2)
        if q_blhd
        else torch.empty((B, H, Lq, D), device=q_fp8.device, dtype=out_dt)
    )
    dk = (
        torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=out_dt).transpose(1, 2)
        if k_blhd
        else torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=out_dt)
    )
    dv = (
        torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=out_dt).transpose(1, 2)
        if k_blhd
        else torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=out_dt)
    )
    return dq, dk, dv


def _cudnn_fp8_sdpa_bwd_autocast_cuda(
    _keyset,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
    ds_coef_state: torch.Tensor | None = None,
):
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        return _cudnn_fp8_sdpa_bwd_v1._opoverload(
            q_fp8, k_fp8, v_fp8, o, do, stats, qkv_scales, sm_scale, ds_scale_coef, ds_coef_state
        )


_cudnn_fp8_sdpa_bwd_v1._lib.impl(
    _cudnn_fp8_sdpa_bwd_v1._name,
    _cudnn_fp8_sdpa_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


# =============================================================================
# 5. Autograd Function & Drop-In FA3D Patcher (Strict Static Shape Guard!)
# =============================================================================


from .fa3d_fused_prep import _unwrap_known_wrappers as _fa3d_unwrap_known_wrappers


def _cudnn_is_tracing_or_compiling() -> bool:
    if torch.compiler.is_compiling():
        return True
    pm = sys.modules.get("torch.fx.experimental.proxy_tensor")
    return pm is not None and pm.get_proxy_mode() is not None


def _cudnn_has_oob_initialized_cuda_fake(*tensors: Any) -> bool:
    if torch.compiler.is_compiling() or not torch.cuda.is_initialized():
        return False
    n_dev = int(torch.cuda.device_count())
    for t in tensors:
        if isinstance(t, torch.Tensor) and _is_cudnn_fake_tensor(t) and t.device.type == "cuda":
            idx = 0 if t.device.index is None else int(t.device.index)
            if idx < 0 or idx >= n_dev:
                return True
    return False


class _CuDNNFP8SDPAFnImpl(torch.autograd.Function):
    """Autograd wrapper saving compact 1-byte FP8 `q, k, v` (`-0.80 GiB` VRAM across 4A layers!)."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sm_scale: float,
        ds_scale_coef: float,
        need_bwd: bool,
        ds_coef_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        # #1694-2a & #1883-1b: save both `ds_snap` AND `0`-valued CPU `int64[1]` `ds_h_t` so compiled
        # `saved_tensors_hooks` (`clone`/`cpu`/slab) still commit back to live `ds_coef_state`.
        with torch.amp.autocast("cuda", enabled=False):
            o, stats, q_fp8, k_fp8, v_fp8, qkv_scales = _cudnn_fp8_sdpa_fwd_v1(
                q, k, v, float(sm_scale), bool(need_bwd)
            )
            if need_bwd:
                if ds_coef_state is not None:
                    ds_handle = _register_ds_state_handle(ds_coef_state)
                    ds_snap = _cudnn_fp8_snap_ds_state_v1(ds_coef_state)
                    ds_h_t = _cudnn_fp8_capture_ds_handle_v1(ds_coef_state)
                else:
                    ds_handle = 0
                    ds_snap = q.new_empty((0,), dtype=torch.float32)
                    ds_h_t = torch.empty((0,), dtype=torch.int64, device="cpu")
        if need_bwd:
            def _s(t: torch.Tensor) -> torch.Tensor:
                if (not torch.compiler.is_compiling()) and t.is_inference():
                    with torch.inference_mode(False):
                        return t.clone()
                return t

            ctx.save_for_backward(
                _s(q_fp8), _s(k_fp8), _s(v_fp8), _s(o), _s(stats), _s(qkv_scales), _s(ds_snap), _s(ds_h_t)
            )
            ctx.ds_handle = int(ds_handle)
            ctx.meta = (float(sm_scale), float(ds_scale_coef), q.dtype, k.dtype, v.dtype)
        return o

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None, None
        need_dq, need_dk, need_dv = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
        if not (need_dq or need_dk or need_dv):
            return None, None, None, None, None, None, None

        q_fp8, k_fp8, v_fp8, o, stats, qkv_scales, ds_snap, ds_h_t = ctx.saved_tensors
        sm_scale, ds_scale_coef, q_dt, k_dt, v_dt = ctx.meta
        ds_handle = int(ctx.ds_handle)
        has_ds = int(ds_snap.numel()) == 1 and (ds_handle != 0 or int(ds_h_t.numel()) == 1)
        ds_work: torch.Tensor | None = ds_snap.clone() if has_ds else None

        do_in = grad_out
        if not any(not isinstance(d, torch.SymInt) and int(d) == 0 for d in do_in.shape):
            has_bcast_stride = any(
                not isinstance(d, torch.SymInt) and not isinstance(s, torch.SymInt) and int(d) > 1 and int(s) == 0
                for d, s in zip(do_in.shape, do_in.stride())
            )
            if has_bcast_stride:
                q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
                do_in = (
                    do_in.transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2)
                    if q_is_blhd
                    else do_in.clone(memory_format=torch.contiguous_format)
                )
        with torch.amp.autocast("cuda", enabled=False):
            dq, dk, dv = _cudnn_fp8_sdpa_bwd_v1(
                q_fp8, k_fp8, v_fp8, o, do_in, stats, qkv_scales, sm_scale, ds_scale_coef, ds_work
            )
            if has_ds and ds_work is not None:
                _ = _cudnn_fp8_commit_ds_state_v1(dq, k_fp8, ds_snap, ds_handle, ds_work, ds_h_t)
        dq_out = (_cast_preserving_blhd(dq, q_dt) if dq.dtype != q_dt else dq) if need_dq else None
        dk_out = (_cast_preserving_blhd(dk, k_dt) if dk.dtype != k_dt else dk) if need_dk else None
        dv_out = (_cast_preserving_blhd(dv, v_dt) if dv.dtype != v_dt else dv) if need_dv else None
        return dq_out, dk_out, dv_out, None, None, None, None


_CuDNNFP8SDPAFnImpl.__name__ = "_CuDNNFP8SDPAFn"


class _CuDNNFP8SDPAFn:
    forward = staticmethod(_CuDNNFP8SDPAFnImpl.forward)
    backward = staticmethod(_CuDNNFP8SDPAFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if (not _cudnn_is_tracing_or_compiling()) and any(_is_cudnn_fake_tensor(a) for a in args if isinstance(a, torch.Tensor)):
            q_in, k_in, v_in, scale, *_rest = args
            return cudnn_fp8_sdpa(q_in, k_in, v_in, sm_scale=float(scale))
        with (torch.no_grad() if _cudnn_has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _CuDNNFP8SDPAFnImpl.apply(*args)


def cudnn_fp8_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: float | None = None,
    ds_scale_coef: float = 0.25,
    ds_coef_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Direct entrypoint for native Blackwell `cuDNN 9.26` FP8 FlashAttention (`fwd+bwd`, `D=128`).

    `ds_coef_state` (optional, `new_cudnn_fp8_ds_coef_state(device)`): enables the delayed observed-`dS`
    scale (#935-1). Without it the stateless cold heuristic `amax_dO * amax_V * |sm| * ds_scale_coef` is used.
    """
    _check_cudnn_fp8_sdpa_qkv(q, k, v)
    _check_ds_coef_state(ds_coef_state, q.device)
    D = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    fmode_ctx = (
        getattr(q, "fake_mode", None)
        if (_is_cudnn_fake_tensor(q) and torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None and getattr(q, "fake_mode", None) is not None)
        else contextlib.nullcontext()
    )
    if (not _cudnn_is_tracing_or_compiling()) and _cudnn_has_oob_initialized_cuda_fake(q, k, v, ds_coef_state):
        if torch.is_autocast_enabled("cuda"):
            ac_dt = torch.get_autocast_dtype("cuda")
            out_dt = ac_dt if (q.dtype in _LOWER_PRECISION_FP_DTYPES and q.dtype != ac_dt) else q.dtype
        else:
            out_dt = q.dtype
        if out_dt in (torch.float8_e4m3fn, torch.float8_e5m2):
            out_dt = torch.bfloat16
        want_g = bool(torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad))
        with torch.no_grad(), fmode_ctx:
            return q.new_empty(q.shape, dtype=out_dt, requires_grad=want_g)
    with (torch.no_grad() if _cudnn_has_oob_initialized_cuda_fake(q, k, v, ds_coef_state) else contextlib.nullcontext()), fmode_ctx:
        if torch.is_autocast_enabled("cuda"):
            ac_dt = torch.get_autocast_dtype("cuda")
            q_in = q.to(dtype=ac_dt) if (q.is_cuda and q.dtype in _LOWER_PRECISION_FP_DTYPES and q.dtype != ac_dt) else q
            k_in = k.to(dtype=ac_dt) if (k.is_cuda and k.dtype in _LOWER_PRECISION_FP_DTYPES and k.dtype != ac_dt) else k
            v_in = v.to(dtype=ac_dt) if (v.is_cuda and v.dtype in _LOWER_PRECISION_FP_DTYPES and v.dtype != ac_dt) else v
        else:
            q_in, k_in, v_in = q, k, v
        need_bwd = bool(torch.is_grad_enabled() and (q_in.requires_grad or k_in.requires_grad or v_in.requires_grad))
        if _is_cudnn_fake_tensor(q_in) and (not _cudnn_is_tracing_or_compiling()):
            # #1891 & #1992-P1-1/P1-2: standalone `FakeTensor` (`not is_compiling()` & `not make_fx`) uses pure ATen
            # `[B, H, L, D]` SDPA (supporting asymmetric `L_q != L_kv`!), whereas `torch.compile` and `make_fx` route
            # through `_CuDNNFP8SDPAFn.apply` so both forward and backward custom ops are traced.
            with torch.amp.autocast("cuda", enabled=False):
                qf = (q_in.clone() if q_in.is_inference() else q_in).float()
                kf = (k_in.clone() if k_in.is_inference() else k_in).float()
                vf = (v_in.clone() if v_in.is_inference() else v_in).float()
                if qf.shape[1] != kf.shape[1]:
                    rep = qf.shape[1] // max(1, kf.shape[1])
                    kf = kf.repeat_interleave(rep, dim=1)
                    vf = vf.repeat_interleave(rep, dim=1)
                out_dt = torch.bfloat16 if q_in.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else q_in.dtype
                return F.scaled_dot_product_attention(qf, kf, vf, scale=scale).to(dtype=out_dt).contiguous()
        return _CuDNNFP8SDPAFn.apply(q_in, k_in, v_in, scale, float(ds_scale_coef), need_bwd, ds_coef_state)


def _cudnn_fp8_module_ds_state(mod: nn.Module, device: torch.device) -> torch.Tensor | None:
    """Per-module observed-`dS` state (#935-1) when `patch_fa3d_cudnn_fp8(observed_ds_scale=True)`,
    isolated per `DataParallel` replica / `copy.copy` (#1825-4c, #1828-2b, #1869-2) and `inference_mode`-safe (#1828-5b)."""
    if not bool(getattr(mod, "_cudnn_fp8_observed_ds", False)):
        return None
    st = mod.__dict__.get("_cudnn_fp8_ds_coef_state", None)
    owner_mismatch = getattr(mod, "_cudnn_fp8_dp_state_owner_id", None) != id(mod)
    if (not isinstance(st, torch.Tensor)) or st.device != device or st.is_inference() or owner_mismatch:
        new_st = new_cudnn_fp8_ds_coef_state(device)
        if isinstance(st, torch.Tensor) and st.device == device and st.numel() == new_st.numel():
            with torch.inference_mode(False), torch.no_grad():
                new_st.copy_(st.detach())
        mod.__dict__["_cudnn_fp8_ds_coef_state"] = new_st
        mod.__dict__["_cudnn_fp8_dp_state_owner_id"] = id(mod)
        st = new_st
    return st


def _class_level_attr(mod: nn.Module, name: str) -> Any:
    """What `getattr(mod, name)` would resolve to WITHOUT an instance attribute (class / MRO descriptor lookup)."""
    for klass in type(mod).__mro__:
        if name in klass.__dict__:
            raw = klass.__dict__[name]
            return raw.__get__(mod, type(mod)) if hasattr(raw, "__get__") else raw
    return None


class _CuDNNFP8SDPAOverrideProxy(nn.Module):
    """Module-valued `_sdpa_override` wrapper preserving exact `state_dict()`, `parameters()`, and `buffers()`.

    Shares the wrapped module's `_parameters`, `_buffers`, `_non_persistent_buffers_set`, and `_modules`
    dictionaries in place so `_sdpa_override.<name>` keys and parameter/buffer identities remain identical
    before patch, during patch, and after `unpatch_fa3d_cudnn_fp8`.
    """

    def __init__(self, wrapped: nn.Module) -> None:
        super().__init__()
        object.__setattr__(self, "_cudnn_fp8_wrapped_override", wrapped)
        object.__setattr__(self, "_cudnn_fp8_disarmed", False)
        object.__setattr__(self, "_parameters", wrapped._parameters)
        object.__setattr__(self, "_buffers", wrapped._buffers)
        object.__setattr__(self, "_non_persistent_buffers_set", wrapped._non_persistent_buffers_set)
        object.__setattr__(self, "_modules", wrapped._modules)
        for hk in (
            "_state_dict_hooks",
            "_state_dict_pre_hooks",
            "_load_state_dict_pre_hooks",
            "_load_state_dict_post_hooks",
        ):
            if hasattr(wrapped, hk):
                object.__setattr__(self, hk, getattr(wrapped, hk))
        self.training = wrapped.training

    def train(self, mode: bool = True) -> "_CuDNNFP8SDPAOverrideProxy":
        super().train(mode)
        self._cudnn_fp8_wrapped_override.training = mode
        return self

    def forward(
        self,
        mod: FlashAttention3D,
        q_sdpa: torch.Tensor,
        k_sdpa: torch.Tensor,
        v_sdpa: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        if getattr(self, "_cudnn_fp8_disarmed", False):
            return self._cudnn_fp8_wrapped_override(
                mod,
                q_sdpa,
                k_sdpa,
                v_sdpa,
                attn_mask=attn_mask,
                is_causal=is_causal,
                enable_gqa=enable_gqa,
            )
        return _fa3d_cudnn_fp8_sdpa_dispatch(
            mod,
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )


def _cudnn_fp8_prev_sdpa_override(mod: nn.Module) -> Any:
    """The `_sdpa_override` in effect BEFORE `patch_fa3d_cudnn_fp8` (instance, child-module, or class-level), or None."""
    saved = getattr(mod, "_cudnn_fp8_saved_attrs", None)
    if isinstance(saved, dict):
        kind, prev = saved.get("_sdpa_override", (None, None))
    elif "_cudnn_fp8_disarmed_saved_ov" in mod.__dict__:
        kind, prev = mod.__dict__["_cudnn_fp8_disarmed_saved_ov"]
    else:
        return None
    if kind is None or kind is False:
        prev = _class_level_attr(mod, "_sdpa_override")
    if isinstance(prev, _CuDNNFP8SDPAOverrideProxy):
        prev = prev._cudnn_fp8_wrapped_override
    if prev is None or prev is _fa3d_cudnn_fp8_sdpa_dispatch:
        return None
    return prev


def _save_instance_attr(mod: nn.Module, name: str) -> tuple[str | None, Any]:
    """Return `(store_kind, value)` for `name` across `_modules`, `_parameters`, `_buffers`, and `__dict__`."""
    d_mod = mod.__dict__.get("_modules")
    if isinstance(d_mod, dict) and name in d_mod:
        return "_modules", d_mod[name]
    d_par = mod.__dict__.get("_parameters")
    if isinstance(d_par, dict) and name in d_par:
        return "_parameters", d_par[name]
    d_buf = mod.__dict__.get("_buffers")
    if isinstance(d_buf, dict) and name in d_buf:
        npb = mod.__dict__.get("_non_persistent_buffers_set")
        non_pers = isinstance(npb, set) and (name in npb)
        return ("_buffers_non_persistent" if non_pers else "_buffers_persistent"), d_buf[name]
    if name in mod.__dict__:
        return "__dict__", mod.__dict__[name]
    return None, None


def _get_instance_attr(mod: nn.Module, name: str) -> tuple[bool, Any]:
    """`(present, value)` of an instance-level attribute, including `nn.Module` children / params / buffers."""
    kind, val = _save_instance_attr(mod, name)
    return (kind is not None), val


def _clear_instance_attr_all_stores(mod: nn.Module, name: str) -> None:
    mod.__dict__.pop(name, None)
    for store in ("_modules", "_parameters", "_buffers"):
        d = mod.__dict__.get(store)
        if isinstance(d, dict):
            d.pop(name, None)
    npb = mod.__dict__.get("_non_persistent_buffers_set")
    if isinstance(npb, set):
        npb.discard(name)


def _set_instance_attr(mod: nn.Module, name: str, value: Any) -> None:
    """Assign an instance attribute, first clearing any same-named child / param / buffer / `__dict__` entry."""
    _clear_instance_attr_all_stores(mod, name)
    setattr(mod, name, value)


def _del_instance_attr(mod: nn.Module, name: str) -> None:
    _clear_instance_attr_all_stores(mod, name)


def _restore_instance_attr(mod: nn.Module, name: str, saved_entry: tuple[Any, Any]) -> None:
    """Restore `name` into its exact original `nn.Module` store (`_modules`, `_parameters`, `_buffers`, or `__dict__`)."""
    _clear_instance_attr_all_stores(mod, name)
    kind, val = saved_entry
    if kind is None or kind is False:
        return
    if kind == "_modules":
        mod.add_module(name, val)
    elif kind == "_parameters":
        mod.register_parameter(name, val)
    elif kind == "_buffers_persistent":
        mod.register_buffer(name, val, persistent=True)
    elif kind == "_buffers_non_persistent":
        mod.register_buffer(name, val, persistent=False)
    elif isinstance(val, nn.Module):
        mod.add_module(name, val)
    elif isinstance(val, nn.Parameter):
        mod.register_parameter(name, val)
    else:
        mod.__dict__[name] = val


def _fa3d_cudnn_fp8_sdpa_dispatch(
    mod: FlashAttention3D,
    q_sdpa: torch.Tensor,
    k_sdpa: torch.Tensor,
    v_sdpa: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Strict static-shape guarded dispatch: native `cuDNN 9.26` FP8 on static train shapes.

    Otherwise falls back to the `_sdpa_override` that was installed before patching (if any), else eager
    PyTorch SDPA, so a pre-existing override is composed rather than silently dropped.
    """
    static_ls: frozenset[int] = getattr(mod, "_cudnn_fp8_static_ls", STATIC_TRAIN_LS)
    static_kv_ls: frozenset[int] = getattr(mod, "_cudnn_fp8_static_kv_ls", STATIC_ASYM_KV_LS)
    fp8_active = bool(getattr(mod, "cudnn_fp8_attn_active", True)) and not bool(
        getattr(mod, "_cudnn_fp8_disarmed", False)
    )
    wo = getattr(mod, "wo", None)
    if isinstance(wo, FP8Linear) and not wo.fp8_enabled:
        fp8_active = False

    is_4d = q_sdpa.ndim == 4 and k_sdpa.ndim == 4 and v_sdpa.ndim == 4  # checked BEFORE any shape indexing
    Lq = int(q_sdpa.shape[2]) if is_4d else -1
    Lkv = int(k_sdpa.shape[2]) if is_4d else -1
    D = int(q_sdpa.shape[3]) if is_4d else -1
    # #1882-4e: verify all three `(q, k, v)` compute dtypes resolve to identical `bf16`/`fp16` precision.
    eff_q = _cudnn_resolve_cuda_compute_dtype(q_sdpa)
    eff_k = _cudnn_resolve_cuda_compute_dtype(k_sdpa)
    eff_v = _cudnn_resolve_cuda_compute_dtype(v_sdpa)
    can_fp8 = (
        fp8_active
        and is_4d
        and mod.training
        and q_sdpa.is_cuda
        and (q_sdpa.device == k_sdpa.device == v_sdpa.device)
        and (D == CUDNN_FP8_SDPA_HEAD_DIM)
        and (int(k_sdpa.shape[3]) == D)
        and (int(v_sdpa.shape[3]) == D)
        and (Lq in static_ls)
        and (Lkv == Lq or Lkv in static_kv_ls)
        and (attn_mask is None)
        and (not is_causal)
        and (not enable_gqa)
        and (q_sdpa.shape[0] == k_sdpa.shape[0] == v_sdpa.shape[0])
        and (q_sdpa.shape[1] == k_sdpa.shape[1] == v_sdpa.shape[1])
        and (k_sdpa.shape == v_sdpa.shape)
        and (eff_q in (torch.bfloat16, torch.float16))
        and (eff_k == eff_q)
        and (eff_v == eff_q)
        and is_cudnn_fp8_sdpa_available(q_sdpa.device)
    )
    if can_fp8:
        coef = float(getattr(mod, "_cudnn_fp8_ds_scale_coef", 0.25))
        state = _cudnn_fp8_module_ds_state(mod, q_sdpa.device)
        return cudnn_fp8_sdpa(q_sdpa, k_sdpa, v_sdpa, ds_scale_coef=coef, ds_coef_state=state)

    prev = _cudnn_fp8_prev_sdpa_override(mod)
    if prev is not None:
        return prev(
            mod,
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_mask,
            is_causal=is_causal,
            enable_gqa=enable_gqa,
        )
    return F.scaled_dot_product_attention(
        q_sdpa,
        k_sdpa,
        v_sdpa,
        attn_mask=attn_mask,
        is_causal=is_causal,
        enable_gqa=enable_gqa,
    )


# Instance attributes owned by `patch_fa3d_cudnn_fp8`; their exact prior state (present?, value) is saved
# once per module in `_cudnn_fp8_saved_attrs` and restored verbatim by `unpatch_fa3d_cudnn_fp8`.
_CUDNN_FP8_MANAGED_ATTRS: tuple[str, ...] = (
    "_sdpa_override",
    "_cudnn_fp8_static_ls",
    "_cudnn_fp8_static_kv_ls",
    "_cudnn_fp8_ds_scale_coef",
    "cudnn_fp8_attn_active",
    "_cudnn_fp8_observed_ds",
    "_cudnn_fp8_ds_coef_state",
)

_CUDNN_OWNER_SEQ = itertools.count(1)
_CUDNN_FP8_DP_REPLICAS: dict[int, dict[int, weakref.ref[Any]]] = {}


def _cudnn_reconstruct_owner_token(orig_order: int) -> "_CuDNNFP8OwnerToken":
    return _CuDNNFP8OwnerToken(_order_hint=orig_order, _alive=False)


class _CuDNNFP8OwnerToken:
    __slots__ = ("uid", "order", "alive")

    def __init__(self, *, _order_hint: int | None = None, _alive: bool = False) -> None:
        seq = next(_CUDNN_OWNER_SEQ)
        self.uid: int = seq
        self.order: tuple[int, int] = (int(_order_hint) if _order_hint is not None else seq, seq)
        self.alive: bool = bool(_alive)

    def __deepcopy__(self, memo: dict[int, Any]) -> "_CuDNNFP8OwnerToken":
        dup = _CuDNNFP8OwnerToken(_order_hint=self.order[0], _alive=False)
        memo[id(self)] = dup
        return dup

    def __reduce__(self) -> tuple[Any, ...]:
        return (_cudnn_reconstruct_owner_token, (self.order[0],))


class _CuDNNFP8RootAnchor:
    __slots__ = ("tok", "_owner_ref", "__weakref__")

    def __init__(self, tok: _CuDNNFP8OwnerToken, owner: Any = None) -> None:
        self.tok = tok
        self._owner_ref = weakref.ref(owner) if owner is not None else None
        tok.alive = True
        weakref.finalize(self, setattr, tok, "alive", False)

    def matches_root(self, root: Any) -> bool:
        return self._owner_ref is None or self._owner_ref() is root

    def __deepcopy__(self, memo: dict[int, Any]) -> "_CuDNNFP8RootAnchor":
        tok_cp = _py_copy.deepcopy(self.tok, memo)
        anc = _CuDNNFP8RootAnchor(tok_cp)
        memo[id(self)] = anc
        return anc

    def __reduce__(self) -> tuple[Any, ...]:
        return (_CuDNNFP8RootAnchor, (self.tok,))


def _cudnn_register_dp_replica(tok_uid: int, rep: Any) -> None:
    bucket = _CUDNN_FP8_DP_REPLICAS.get(tok_uid)
    if bucket is None:
        bucket = {}
        _CUDNN_FP8_DP_REPLICAS[tok_uid] = bucket
    rid = id(rep)

    def _cleanup(_ref: Any, _tuid: int = tok_uid, _rid: int = rid) -> None:
        b = _CUDNN_FP8_DP_REPLICAS.get(_tuid)
        if b is not None:
            b.pop(_rid, None)
            if not b:
                _CUDNN_FP8_DP_REPLICAS.pop(_tuid, None)

    bucket[rid] = weakref.ref(rep, _cleanup)


def _cudnn_prune_live_owners(owners: dict[_CuDNNFP8OwnerToken, tuple[Any, ...]]) -> dict[_CuDNNFP8OwnerToken, tuple[Any, ...]]:
    dead = [t for t in owners if not t.alive]
    for t in dead:
        owners.pop(t, None)
    return owners


def _cudnn_apply_effective_cfg(mod: nn.Module, owners: dict[_CuDNNFP8OwnerToken, tuple[Any, ...]]) -> None:
    best_tok = max(owners.keys(), key=lambda t: t.order)
    ls_f, kv_f, coef_f, obs_f = owners[best_tok]
    mod._cudnn_fp8_static_ls = ls_f  # type: ignore[attr-defined]
    mod._cudnn_fp8_static_kv_ls = kv_f  # type: ignore[attr-defined]
    mod._cudnn_fp8_ds_scale_coef = float(coef_f)  # type: ignore[attr-defined]
    mod._cudnn_fp8_observed_ds = bool(obs_f)  # type: ignore[attr-defined]


class _CuDNNFP8ReplicateMethod:
    """Picklable instance `_replicate_for_data_parallel` wrapper tracking DP descendants for `unpatch_fa3d_cudnn_fp8`."""

    __slots__ = ("__self__", "had_prev", "prev_fn", "disarmed")

    def __init__(self, owner: nn.Module, had_prev: bool, prev_fn: Any) -> None:
        self.__self__ = owner
        self.had_prev = bool(had_prev)
        self.prev_fn = prev_fn
        self.disarmed = False

    def rebind_for_replica(self, orig_obj: Any, replica: Any, memo: dict[int, Any] | None = None) -> "_CuDNNFP8ReplicateMethod":
        prev_reb = self.prev_fn
        if self.had_prev and prev_reb is not None:
            if hasattr(prev_reb, "rebind_for_replica"):
                try:
                    prev_reb = prev_reb.rebind_for_replica(orig_obj, replica, memo)
                except TypeError:
                    prev_reb = prev_reb.rebind_for_replica(replica)
            elif getattr(prev_reb, "__self__", None) is orig_obj and hasattr(prev_reb, "__func__"):
                prev_reb = prev_reb.__func__.__get__(replica, type(replica))
        dup = _CuDNNFP8ReplicateMethod(replica, self.had_prev, prev_reb)
        dup.disarmed = self.disarmed
        return dup

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        mod = self.__self__
        if self.had_prev and callable(self.prev_fn):
            rep = self.prev_fn(*args, **kwargs)
        else:
            rep = type(mod)._replicate_for_data_parallel(mod, *args, **kwargs)
        if isinstance(rep, nn.Module):
            if rep.__dict__.get("_replicate_for_data_parallel") is self:
                rep.__dict__["_replicate_for_data_parallel"] = self.rebind_for_replica(mod, rep)
            if not self.disarmed:
                rep.__dict__["_cudnn_fp8_is_dp_replica"] = True
                rep.__dict__.pop("_cudnn_fp8_root_anchor", None)
                rep.__dict__.pop("_cudnn_fp8_unpatched_self_root", None)
                owners = mod.__dict__.get("_cudnn_fp8_owners")
                if isinstance(owners, dict):
                    live_o = {t: v for t, v in owners.items() if t.alive}
                    rep.__dict__["_cudnn_fp8_owners"] = live_o
                    for tok in live_o:
                        _cudnn_register_dp_replica(tok.uid, rep)
        return rep


def _cudnn_restore_rep_dp_slot(mod: nn.Module) -> None:
    cur_rep = mod.__dict__.get("_replicate_for_data_parallel")
    had_prev, prev_fn = mod.__dict__.pop("_cudnn_fp8_saved_rep_dp", (False, None))
    if isinstance(cur_rep, _CuDNNFP8ReplicateMethod):
        if had_prev:
            mod.__dict__["_replicate_for_data_parallel"] = prev_fn
        else:
            mod.__dict__.pop("_replicate_for_data_parallel", None)
    else:
        # Foreign/sibling wrapper sits on top: disarm our link in place without clobbering the outer wrapper!
        walk = cur_rep
        seen: set[int] = set()
        while walk is not None and id(walk) not in seen:
            seen.add(id(walk))
            if isinstance(walk, _CuDNNFP8ReplicateMethod):
                walk.disarmed = True
                break
            walk = getattr(walk, "prev_fn", getattr(walk, "orig_fn", getattr(walk, "_orig_fn", None)))


def _cudnn_restore_single_mod(mod: nn.Module) -> bool:
    saved = getattr(mod, "_cudnn_fp8_saved_attrs", None)
    _cur_kind, cur_ov = _save_instance_attr(mod, "_sdpa_override")
    owns_slot = (
        cur_ov is None
        or cur_ov is _fa3d_cudnn_fp8_sdpa_dispatch
        or isinstance(cur_ov, _CuDNNFP8SDPAOverrideProxy)
    )
    is_orig_owner = (
        mod.__dict__.get("_cudnn_fp8_dp_state_owner_id", id(mod)) == id(mod)
        and not bool(mod.__dict__.get("_cudnn_fp8_is_dp_replica", False))
    )
    if not is_orig_owner:
        if isinstance(mod.__dict__.get("_modules"), dict):
            mod._modules = mod._modules.copy()
        if isinstance(mod.__dict__.get("_buffers"), dict):
            mod._buffers = mod._buffers.copy()
    if isinstance(saved, dict):
        _cudnn_restore_rep_dp_slot(mod)
        mod.__dict__.pop("_cudnn_fp8_owners", None)
        mod.__dict__.pop("_cudnn_fp8_unpatched_self_root", None)
        mod.__dict__.pop("_cudnn_fp8_is_dp_replica", None)
        if owns_slot:
            if is_orig_owner and isinstance(cur_ov, _CuDNNFP8SDPAOverrideProxy):
                object.__setattr__(cur_ov, "_cudnn_fp8_disarmed", True)
            for a in _CUDNN_FP8_MANAGED_ATTRS:
                _restore_instance_attr(mod, a, saved.get(a, (None, None)))
            delattr(mod, "_cudnn_fp8_saved_attrs")
            mod.__dict__.pop("_cudnn_fp8_disarmed", None)
            mod.__dict__.pop("_cudnn_fp8_disarmed_saved_ov", None)
            mod.__dict__.pop("_cudnn_fp8_dp_state_owner_id", None)
        else:
            for a in _CUDNN_FP8_MANAGED_ATTRS:
                if a != "_sdpa_override":
                    _restore_instance_attr(mod, a, saved.get(a, (None, None)))
            mod._cudnn_fp8_disarmed_saved_ov = saved.get("_sdpa_override", (None, None))  # type: ignore[attr-defined]
            mod._cudnn_fp8_disarmed = True  # type: ignore[attr-defined]
            delattr(mod, "_cudnn_fp8_saved_attrs")
            mod.__dict__.pop("_cudnn_fp8_dp_state_owner_id", None)
        return True
    if owns_slot and ("_cudnn_fp8_disarmed_saved_ov" in mod.__dict__):
        _cudnn_restore_rep_dp_slot(mod)
        mod.__dict__.pop("_cudnn_fp8_owners", None)
        mod.__dict__.pop("_cudnn_fp8_unpatched_self_root", None)
        mod.__dict__.pop("_cudnn_fp8_is_dp_replica", None)
        if is_orig_owner and isinstance(cur_ov, _CuDNNFP8SDPAOverrideProxy):
            object.__setattr__(cur_ov, "_cudnn_fp8_disarmed", True)
        _restore_instance_attr(mod, "_sdpa_override", mod.__dict__.pop("_cudnn_fp8_disarmed_saved_ov"))
        mod.__dict__.pop("_cudnn_fp8_disarmed", None)
        mod.__dict__.pop("_cudnn_fp8_dp_state_owner_id", None)
        return True
    if (
        cur_ov is _fa3d_cudnn_fp8_sdpa_dispatch
        or isinstance(cur_ov, _CuDNNFP8SDPAOverrideProxy)
    ):
        _cudnn_restore_rep_dp_slot(mod)
        mod.__dict__.pop("_cudnn_fp8_owners", None)
        mod.__dict__.pop("_cudnn_fp8_unpatched_self_root", None)
        mod.__dict__.pop("_cudnn_fp8_is_dp_replica", None)
        if isinstance(cur_ov, _CuDNNFP8SDPAOverrideProxy):
            object.__setattr__(cur_ov, "_cudnn_fp8_disarmed", True)
        for a in _CUDNN_FP8_MANAGED_ATTRS:
            if a == "_cudnn_fp8_ds_coef_state" and a in mod.__dict__.get("_buffers", {}):
                mod.__dict__.pop(a, None)
            else:
                _clear_instance_attr_all_stores(mod, a)
        if isinstance(cur_ov, _CuDNNFP8SDPAOverrideProxy):
            mod.add_module("_sdpa_override", cur_ov._cudnn_fp8_wrapped_override)
        mod.__dict__.pop("_cudnn_fp8_disarmed", None)
        return True
    return False


def _iter_unique_raw_modules(model: nn.Module):
    """Yield each distinct underlying module once, unwrapping only known wrappers (`DDP`/`DP`/`FSDP`/`OptimizedModule`)."""
    yield from _fa3d_iter_unique_raw_modules(model)


def _is_cudnn_fp8_patchable(mod: nn.Module) -> bool:
    """Modules whose SDPA routes through the `_sdpa_override` seam WITHOUT any class mutation.

    Native `FlashAttention3D` (dense, `asym_kv_pool=True`, `AsymKV-TopK` `salience_map`) consults
    `_sdpa_override` in `_run_sdpa`; lab `FusedPrepFlashAttention3D` subclasses (incl.
    `FusedAsymKVFlashAttention3D`) consult it in their own SDPA call. Other `FlashAttention3D`
    subclasses are left untouched (same coverage as before, minus the `__class__` swap).
    """
    return type(mod) is FlashAttention3D or isinstance(mod, FusedPrepFlashAttention3D)


def patch_fa3d_cudnn_fp8(
    model: nn.Module,
    *,
    static_train_ls: frozenset[int] | set[int] | tuple[int, ...] = STATIC_TRAIN_LS,
    static_kv_ls: frozenset[int] | set[int] | tuple[int, ...] = STATIC_ASYM_KV_LS,
    ds_scale_coef: float = 0.25,
    observed_ds_scale: bool = True,
) -> dict[str, int]:
    """Patch eligible `FlashAttention3D` modules to run native `cuDNN 9.26` FP8 SDPA on static train shapes.

    Preserves native `__class__` (#935-2), foreign outer `_sdpa_override` wrappers (#1882-4c), caller
    pre-existing `_cudnn_fp8_ds_coef_state` buffers (#1883-1c), multi-root ownership + DP replicas, and
    atomic rollback on error.
    """
    ls_frozen = frozenset(int(x) for x in static_train_ls)
    kv_frozen = frozenset(int(x) for x in static_kv_ls)
    coef_f = float(ds_scale_coef)
    obs_b = bool(observed_ds_scale)
    cfg_tuple = (ls_frozen, kv_frozen, coef_f, obs_b)

    root_ui = _fa3d_unwrap_known_wrappers(model)
    had_anchor = "_cudnn_fp8_root_anchor" in root_ui.__dict__
    old_anchor = root_ui.__dict__.get("_cudnn_fp8_root_anchor")
    had_unp_self = "_cudnn_fp8_unpatched_self_root" in root_ui.__dict__
    old_unp_self = root_ui.__dict__.get("_cudnn_fp8_unpatched_self_root")

    undo_ops: list[Any] = []
    try:
        mods = list(_iter_unique_raw_modules(model))
        if isinstance(old_anchor, _CuDNNFP8RootAnchor) and old_anchor.matches_root(root_ui):
            anchor = old_anchor
            anchor._owner_ref = weakref.ref(root_ui)
            root_tok = anchor.tok
            prev_order = root_tok.order
            seq_new = next(_CUDNN_OWNER_SEQ)
            root_tok.order = (seq_new, seq_new)
            undo_ops.append(lambda _rt=root_tok, _po=prev_order: setattr(_rt, "order", _po))
        else:
            root_tok = _CuDNNFP8OwnerToken(_alive=True)
            anchor = _CuDNNFP8RootAnchor(root_tok, root_ui)
            root_ui._cudnn_fp8_root_anchor = anchor  # type: ignore[attr-defined]

            def _undo_anchor() -> None:
                if had_anchor:
                    root_ui.__dict__["_cudnn_fp8_root_anchor"] = old_anchor
                else:
                    root_ui.__dict__.pop("_cudnn_fp8_root_anchor", None)
                root_tok.alive = False

            undo_ops.append(_undo_anchor)

        if had_unp_self:
            root_ui.__dict__.pop("_cudnn_fp8_unpatched_self_root", None)
            undo_ops.append(lambda: root_ui.__dict__.__setitem__("_cudnn_fp8_unpatched_self_root", old_unp_self))

        patched = 0
        for mod in mods:
            if not _is_cudnn_fp8_patchable(mod):
                continue

            pre_managed = {a: _save_instance_attr(mod, a) for a in _CUDNN_FP8_MANAGED_ATTRS}
            extra_keys = (
                "_cudnn_fp8_saved_attrs",
                "_cudnn_fp8_disarmed",
                "_cudnn_fp8_disarmed_saved_ov",
                "_cudnn_fp8_dp_state_owner_id",
                "_cudnn_fp8_is_dp_replica",
                "_cudnn_fp8_owners",
                "_cudnn_fp8_saved_rep_dp",
                "_replicate_for_data_parallel",
            )
            pre_extra = {
                k: (
                    True,
                    dict(mod.__dict__[k]) if (k in ("_cudnn_fp8_saved_attrs", "_cudnn_fp8_owners") and isinstance(mod.__dict__[k], dict)) else mod.__dict__[k],
                )
                if k in mod.__dict__
                else (False, None)
                for k in extra_keys
            }
            cur_proxy = mod.__dict__.get("_modules", {}).get("_sdpa_override")
            pre_proxy_disarmed = (
                getattr(cur_proxy, "_cudnn_fp8_disarmed", False)
                if isinstance(cur_proxy, _CuDNNFP8SDPAOverrideProxy)
                else None
            )

            def _undo_mod(
                _m: nn.Module = mod,
                _pm: dict[str, tuple[Any, Any]] = pre_managed,
                _pe: dict[str, tuple[bool, Any]] = pre_extra,
                _cp: Any = cur_proxy,
                _ppd: Any = pre_proxy_disarmed,
            ) -> None:
                for _a, _se in _pm.items():
                    _restore_instance_attr(_m, _a, _se)
                for _k, (_pres, _val) in _pe.items():
                    if _pres:
                        _m.__dict__[_k] = dict(_val) if (_k in ("_cudnn_fp8_saved_attrs", "_cudnn_fp8_owners") and isinstance(_val, dict)) else _val
                    else:
                        _m.__dict__.pop(_k, None)
                if isinstance(_cp, _CuDNNFP8SDPAOverrideProxy) and _ppd is not None:
                    object.__setattr__(_cp, "_cudnn_fp8_disarmed", _ppd)

            undo_ops.append(_undo_mod)

            first_patch = not isinstance(getattr(mod, "_cudnn_fp8_saved_attrs", None), dict)
            was_disarmed = bool(getattr(mod, "_cudnn_fp8_disarmed", False)) and ("_cudnn_fp8_disarmed_saved_ov" in mod.__dict__)
            if first_patch:
                saved_d = dict(pre_managed)
                if was_disarmed:
                    saved_d["_sdpa_override"] = mod.__dict__.pop("_cudnn_fp8_disarmed_saved_ov")
                mod._cudnn_fp8_saved_attrs = saved_d  # type: ignore[attr-defined]
            mod.__dict__.pop("_cudnn_fp8_disarmed", None)
            mod.__dict__.pop("_cudnn_fp8_is_dp_replica", None)
            _cur_kind, cur_slot_ov = _save_instance_attr(mod, "_sdpa_override")
            # #1882-4c: preserve any foreign outer `_sdpa_override` installed AFTER initial patch (whether disarmed or live!).
            foreign_outer_kept = (not first_patch or was_disarmed) and not (
                cur_slot_ov is None
                or cur_slot_ov is _fa3d_cudnn_fp8_sdpa_dispatch
                or isinstance(cur_slot_ov, _CuDNNFP8SDPAOverrideProxy)
            )
            if not foreign_outer_kept:
                _ov_kind, orig_ov = mod._cudnn_fp8_saved_attrs.get("_sdpa_override", (None, None))  # type: ignore[attr-defined]
                if isinstance(orig_ov, _CuDNNFP8SDPAOverrideProxy):
                    orig_ov = orig_ov._cudnn_fp8_wrapped_override
                if isinstance(orig_ov, nn.Module):
                    cur_ov = mod.__dict__.get("_modules", {}).get("_sdpa_override")
                    if isinstance(cur_ov, _CuDNNFP8SDPAOverrideProxy) and cur_ov._cudnn_fp8_wrapped_override is orig_ov:
                        object.__setattr__(cur_ov, "_cudnn_fp8_disarmed", False)
                    else:
                        _clear_instance_attr_all_stores(mod, "_sdpa_override")
                        mod.add_module("_sdpa_override", _CuDNNFP8SDPAOverrideProxy(orig_ov))
                else:
                    _set_instance_attr(mod, "_sdpa_override", _fa3d_cudnn_fp8_sdpa_dispatch)

            if "_cudnn_fp8_saved_rep_dp" not in mod.__dict__:
                had_rep = "_replicate_for_data_parallel" in mod.__dict__
                prev_rep = mod.__dict__.get("_replicate_for_data_parallel")
                mod.__dict__["_cudnn_fp8_saved_rep_dp"] = (had_rep, prev_rep)
                mod.__dict__["_replicate_for_data_parallel"] = _CuDNNFP8ReplicateMethod(mod, had_rep, prev_rep)
            else:
                cur_rep = mod.__dict__.get("_replicate_for_data_parallel")
                walk = cur_rep
                seen_r: set[int] = set()
                while walk is not None and id(walk) not in seen_r:
                    seen_r.add(id(walk))
                    if isinstance(walk, _CuDNNFP8ReplicateMethod):
                        walk.disarmed = False
                        break
                    walk = getattr(walk, "prev_fn", getattr(walk, "orig_fn", getattr(walk, "_orig_fn", None)))

            owners_raw = mod.__dict__.get("_cudnn_fp8_owners")
            owners = _cudnn_prune_live_owners(dict(owners_raw)) if isinstance(owners_raw, dict) else {}
            owners[root_tok] = cfg_tuple
            mod.__dict__["_cudnn_fp8_owners"] = owners
            _cudnn_apply_effective_cfg(mod, owners)
            mod.cudnn_fp8_attn_active = True  # type: ignore[attr-defined]

            if first_patch:
                # Keep any pre-existing `_buffers["_cudnn_fp8_ds_coef_state"]` intact in `_buffers` (preserving
                # `state_dict()`/`named_buffers()`), while popping `__dict__` so our state lives in `__dict__`.
                mod.__dict__.pop("_cudnn_fp8_ds_coef_state", None)
            p_dict = mod.__dict__.get("_parameters")
            b_dict = mod.__dict__.get("_buffers")
            cuda_t = next((p for p in (p_dict.values() if isinstance(p_dict, dict) else ()) if isinstance(p, torch.Tensor) and p.is_cuda), None)
            if cuda_t is None:
                cuda_t = next((b for b in (b_dict.values() if isinstance(b_dict, dict) else ()) if isinstance(b, torch.Tensor) and b.is_cuda), None)
            if cuda_t is not None:
                _get_const_scalars(cuda_t.device)
            if bool(getattr(mod, "_cudnn_fp8_observed_ds", False)):
                st = mod.__dict__.get("_cudnn_fp8_ds_coef_state", None)
                owner_mismatch = mod.__dict__.get("_cudnn_fp8_dp_state_owner_id", id(mod)) != id(mod)
                if cuda_t is not None and (
                    owner_mismatch
                    or not (isinstance(st, torch.Tensor) and st.device == cuda_t.device and (not st.is_inference()))
                ):
                    mod.__dict__["_cudnn_fp8_ds_coef_state"] = new_cudnn_fp8_ds_coef_state(cuda_t.device)
            mod.__dict__["_cudnn_fp8_dp_state_owner_id"] = id(mod)
            patched += 1
        return {"patched": patched}
    except BaseException:
        for undo_fn in reversed(undo_ops):
            undo_fn()
        raise


def set_cudnn_fp8_attn_enabled(model: nn.Module, enabled: bool) -> int:
    """Dynamically toggle native `cuDNN 9.26` FP8 attention on/off (e.g. BF16 cooldown)."""
    count = 0
    # #1883-1c (Test 1c): remap inference storages + views by `(storage._cdata, offset, shape, stride, dtype, device)`
    # so `st` and `st.detach()` (or shared co-owners) resolve to the exact same non-inference tensor!
    remapped_inf_ust: dict[tuple[int, int, torch.device], Any] = {}
    remapped_inf_view: dict[tuple[Any, ...], torch.Tensor] = {}
    for mod in _iter_unique_raw_modules(model):  # never writes onto `torch.compile` `OptimizedModule` wrappers
        if hasattr(mod, "cudnn_fp8_attn_active"):
            was_en = bool(getattr(mod, "cudnn_fp8_attn_active"))
            mod.cudnn_fp8_attn_active = bool(enabled)  # type: ignore[attr-defined]
            b_dict = mod.__dict__.get("_buffers")
            saved_m = getattr(mod, "_cudnn_fp8_saved_attrs", None)
            saved_ds_kind = saved_m.get("_cudnn_fp8_ds_coef_state", (None, None))[0] if isinstance(saved_m, dict) else None
            caller_owns_buf = saved_ds_kind in ("_buffers_persistent", "_buffers_non_persistent")
            in_bufs = (not caller_owns_buf) and isinstance(b_dict, dict) and ("_cudnn_fp8_ds_coef_state" in b_dict)
            st = b_dict.get("_cudnn_fp8_ds_coef_state") if in_bufs else mod.__dict__.get("_cudnn_fp8_ds_coef_state", None)
            if isinstance(st, torch.Tensor) and (not st.is_meta):
                do_reset = bool(enabled) and not was_en
                has_owner_tag = "_cudnn_fp8_dp_state_owner_id" in mod.__dict__
                owner_mismatch = has_owner_tag and (mod.__dict__.get("_cudnn_fp8_dp_state_owner_id") != id(mod))
                if owner_mismatch:
                    # #1883-1c (Test 1d): shallow copy / unisolated replica must NEVER mutate original `mod`'s state!
                    if in_bufs and isinstance(b_dict, dict):
                        b_dict = b_dict.copy()
                        mod._buffers = b_dict
                    with _cudnn_dev_ctx(st), torch.inference_mode(False), torch.no_grad():
                        new_st = torch.zeros_like(st.detach()) if do_reset else st.detach().clone()
                    if in_bufs and isinstance(b_dict, dict):
                        b_dict["_cudnn_fp8_ds_coef_state"] = new_st
                    else:
                        mod.__dict__["_cudnn_fp8_ds_coef_state"] = new_st
                    mod.__dict__["_cudnn_fp8_dp_state_owner_id"] = id(mod)
                elif st.is_inference():
                    ust = st.untyped_storage()
                    ust_key = (int(ust._cdata), int(ust.nbytes()), st.device)
                    vkey = (
                        int(ust._cdata),
                        int(st.storage_offset()),
                        tuple(int(d) for d in st.shape),
                        tuple(int(s) for s in st.stride()),
                        st.dtype,
                        st.device,
                        bool(st.is_neg()),
                    )
                    new_st = remapped_inf_view.get(vkey)
                    if new_st is None:
                        with _cudnn_dev_ctx(st), torch.inference_mode(False), torch.no_grad():
                            new_ust = remapped_inf_ust.get(ust_key)
                            if new_ust is None:
                                nbytes = int(ust.nbytes())
                                tmp_u8 = torch.empty((nbytes,), dtype=torch.uint8, device=st.device)
                                if nbytes > 0:
                                    src_u8 = torch.empty((0,), dtype=torch.uint8, device=st.device)
                                    src_u8.set_(ust, 0, (nbytes,), (1,))
                                    tmp_u8.copy_(src_u8)
                                new_ust = tmp_u8.untyped_storage()
                                remapped_inf_ust[ust_key] = new_ust
                            new_st = torch.empty((0,), dtype=st.dtype, device=st.device)
                            new_st.set_(
                                new_ust,
                                int(st.storage_offset()),
                                tuple(int(d) for d in st.shape),
                                tuple(int(s) for s in st.stride()),
                            )
                            if st.is_neg():
                                new_st = torch._neg_view(new_st)
                            if do_reset:
                                new_st.zero_()
                        remapped_inf_view[vkey] = new_st
                    elif do_reset:
                        with _cudnn_dev_ctx(new_st), torch.inference_mode(False), torch.no_grad():
                            new_st.zero_()
                    if in_bufs and isinstance(b_dict, dict):
                        b_dict["_cudnn_fp8_ds_coef_state"] = new_st
                    else:
                        mod.__dict__["_cudnn_fp8_ds_coef_state"] = new_st
                elif do_reset:
                    with _cudnn_dev_ctx(st), torch.inference_mode(False), torch.no_grad():
                        st.zero_()  # re-enable after BF16 cooldown starts from the cold heuristic again
            count += 1
    return count


def unpatch_fa3d_cudnn_fp8(model: nn.Module) -> int:
    """Undo `patch_fa3d_cudnn_fp8`: restore each managed attribute (incl. any prior `_sdpa_override` & buffer) verbatim.

    Respects multi-root ownership, disarms live `nn.parallel.replicate` DP descendants, and disarms our FP8
    dispatch (`_cudnn_fp8_disarmed = True`) when a foreign outer `_sdpa_override` sits on top (#1694-6, #1882-4c).
    """
    root_ui = _fa3d_unwrap_known_wrappers(model)
    anchor = root_ui.__dict__.pop("_cudnn_fp8_root_anchor", None)
    root_tok: _CuDNNFP8OwnerToken | None = (
        anchor.tok if (isinstance(anchor, _CuDNNFP8RootAnchor) and anchor.matches_root(root_ui)) else None
    )
    if root_tok is not None:
        root_tok.alive = False
        rep_bucket = _CUDNN_FP8_DP_REPLICAS.pop(root_tok.uid, None)
        if rep_bucket:
            for rref in list(rep_bucket.values()):
                rep = rref()
                if rep is None or not isinstance(rep, nn.Module):
                    continue
                rep_owners = rep.__dict__.get("_cudnn_fp8_owners")
                if isinstance(rep_owners, dict):
                    rep_owners.pop(root_tok, None)
                    _cudnn_prune_live_owners(rep_owners)
                    if rep_owners:
                        _cudnn_apply_effective_cfg(rep, rep_owners)
                        continue
                _cudnn_restore_single_mod(rep)

    restored = 0
    for mod in _iter_unique_raw_modules(model):
        owners_raw = mod.__dict__.get("_cudnn_fp8_owners")
        if isinstance(owners_raw, dict):
            if root_tok is not None:
                owners_raw.pop(root_tok, None)
                _cudnn_prune_live_owners(owners_raw)
                if owners_raw:
                    if mod is root_ui:
                        root_ui._cudnn_fp8_unpatched_self_root = True  # type: ignore[attr-defined]
                    _cudnn_apply_effective_cfg(mod, owners_raw)
                    continue
            else:
                _cudnn_prune_live_owners(owners_raw)
                if owners_raw and mod is root_ui and bool(mod.__dict__.get("_cudnn_fp8_unpatched_self_root", False)):
                    continue
                if owners_raw and mod is not root_ui:
                    continue
        if _cudnn_restore_single_mod(mod):
            restored += 1
    return restored


# =============================================================================
# 6. End-to-End Pilot Benchmark Probe (Including Triton Quantization & Autograd!)
# =============================================================================


def probe_cudnn_fp8_sdpa_benchmarks(
    shapes: tuple[tuple[str, int, int, int, int, int, bool], ...] = (
        ("384sq_T8_BHLD", 4, 16, 4616, 4616, 128, False),
        ("512sq_T8_BHLD", 4, 16, 8200, 8200, 128, False),
        ("512sq_T8_BLHD_T", 4, 16, 8200, 8200, 128, True),
        ("512sq_T8_AsymKV", 4, 16, 8200, 2056, 128, False),
        ("512sq_T16_BHLD", 2, 16, 16392, 16392, 128, False),
    ),
    *,
    iters: int = 10,
) -> dict[str, dict[str, float]]:
    """Measure end-to-end autograd `fwd+bwd` speed, VRAM delta, and cosine parity vs PyTorch cuDNN BF16."""
    if not is_cudnn_fp8_sdpa_available():
        return {"available": {"cudnn_version": float(get_cudnn_version())}}

    def _bench(fn, n_it: int) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n_it):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / n_it

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.detach().float().flatten().unsqueeze(0), b.detach().float().flatten().unsqueeze(0)))

    results: dict[str, dict[str, float]] = {}
    for name, B, H, Lq, Lkv, D, blhd in shapes:
        if blhd:
            q0 = torch.randn(B, Lq, H, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            k0 = torch.randn(B, Lkv, H, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            v0 = torch.randn(B, Lkv, H, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            do = torch.randn(B, Lq, H, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        else:
            q0 = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16)
            k0 = torch.randn(B, H, Lkv, D, device="cuda", dtype=torch.bfloat16)
            v0 = torch.randn(B, H, Lkv, D, device="cuda", dtype=torch.bfloat16)
            do = torch.randn(B, H, Lq, D, device="cuda", dtype=torch.bfloat16)

        q_r, k_r, v_r = q0.detach().clone().requires_grad_(True), k0.detach().clone().requires_grad_(True), v0.detach().clone().requires_grad_(True)
        o_ref = F.scaled_dot_product_attention(q_r, k_r, v_r)
        o_ref.backward(do)

        q_f, k_f, v_f = q0.detach().clone().requires_grad_(True), k0.detach().clone().requires_grad_(True), v0.detach().clone().requires_grad_(True)
        o_fp8 = cudnn_fp8_sdpa(q_f, k_f, v_f)
        o_fp8.backward(do)

        t_bf_fwd = _bench(lambda: F.scaled_dot_product_attention(q0, k0, v0), iters)
        t_bf_tot = _bench(lambda: torch.autograd.grad(F.scaled_dot_product_attention(q_r, k_r, v_r), (q_r, k_r, v_r), do), iters)
        t_fp_fwd = _bench(lambda: cudnn_fp8_sdpa(q0, k0, v0), iters)
        t_fp_tot = _bench(lambda: torch.autograd.grad(cudnn_fp8_sdpa(q_f, k_f, v_f), (q_f, k_f, v_f), do), iters)

        results[name] = {
            "bf16_fwd_ms": t_bf_fwd,
            "bf16_bwd_ms": t_bf_tot - t_bf_fwd,
            "bf16_total_ms": t_bf_tot,
            "fp8_fwd_ms": t_fp_fwd,
            "fp8_bwd_ms": t_fp_tot - t_fp_fwd,
            "fp8_total_ms": t_fp_tot,
            "speedup": t_bf_tot / max(t_fp_tot, 1e-6),
            "delta_4a_ms": (t_fp_tot - t_bf_tot) * 4.0,
            "o_cos": _cos(o_fp8, o_ref),
            "dq_cos": _cos(q_f.grad, q_r.grad),
            "dk_cos": _cos(k_f.grad, k_r.grad),
            "dv_cos": _cos(v_f.grad, v_r.grad),
        }
    return results


__all__ = [
    "STATIC_ASYM_KV_LS",
    "STATIC_TRAIN_LS",
    "clear_cudnn_fp8_sdpa_cache",
    "cudnn_fp8_sdpa",
    "get_cudnn_version",
    "is_cudnn_fp8_sdpa_available",
    "new_cudnn_fp8_ds_coef_state",
    "patch_fa3d_cudnn_fp8",
    "probe_cudnn_fp8_sdpa_benchmarks",
    "set_cudnn_fp8_attn_enabled",
    "unpatch_fa3d_cudnn_fp8",
]
