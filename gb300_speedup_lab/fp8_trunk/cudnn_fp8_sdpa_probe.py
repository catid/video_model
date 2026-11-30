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

import ctypes
import math
import os
import sys
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear

from .fa3d_fused_prep import FusedPrepFlashAttention3D, patch_fa3d_fused_prep  # noqa: F401 (re-export compat)
from .fused_relu2_mxfp8 import _resolve_cuda_compute_dtype

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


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

# Bounded caches storing ONLY host cuDNN descriptors (0 B GPU VRAM)
_FWD_PLAN_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, int, list[Any]]] = {}
_BWD_PLAN_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, int, list[Any]]] = {}
# Tiny 12-byte immutable scalar constant per device ([1/448, 448, 1.0]) to avoid per-call H2D copy
_CONST_SCALARS_CACHE: dict[int, torch.Tensor] = {}
_DEV_CAP_CACHE: dict[int, bool] = {}


def _get_const_scalars(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    t = _CONST_SCALARS_CACHE.get(dev_idx)
    if t is None:
        with _PLAN_LOCK:
            t = _CONST_SCALARS_CACHE.get(dev_idx)
            if t is None:
                t = torch.tensor([1.0 / FP8_E4M3_MAX, FP8_E4M3_MAX, 1.0], device=device, dtype=torch.float32)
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
        _CUDNN_LOADED = True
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
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    handles: dict[int, ctypes.c_void_p] | None = getattr(_TLS, "handles", None)
    if handles is None:
        handles = {}
        _TLS.handles = handles
    handle = handles.get(dev_idx)
    if handle is None:
        with torch.cuda.device(dev_idx):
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
) -> tuple[ctypes.c_void_p, int]:
    key = (dev_idx, B, H, Lq, Lkv, D, q_strides, k_strides, o_dt)
    cached = _FWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1]

    with _PLAN_LOCK:
        cached = _FWD_PLAN_CACHE.get(key)
        if cached is not None:
            return cached[0], cached[1]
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
            _FWD_PLAN_CACHE[key] = (plan, ws_bytes, [*owned, *g_keep])
        except BaseException:
            if built:  # plan compiled but context exit / cache insertion failed: plan first, then its graph descs
                _destroy_descs([*built[0][2], built[0][0]])
            _destroy_descs(owned)
            raise
        return plan, ws_bytes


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
) -> tuple[ctypes.c_void_p, int]:
    key = (dev_idx, B, H, Lq, Lkv, D, q_strides, k_strides, o_dt)
    cached = _BWD_PLAN_CACHE.get(key)
    if cached is not None:
        return cached[0], cached[1]

    with _PLAN_LOCK:
        cached = _BWD_PLAN_CACHE.get(key)
        if cached is not None:
            return cached[0], cached[1]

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
            _BWD_PLAN_CACHE[key] = (plan, ws_bytes, keep + g_keep)
        except BaseException:
            if built:  # plan compiled but context exit / cache insertion failed
                _destroy_descs([*built[0][2], built[0][0]])
            _destroy_descs(keep)
            raise
        return plan, ws_bytes


def clear_cudnn_fp8_sdpa_cache() -> int:
    """Destroy all cached cuDNN execution plans and descriptors (frees host descriptor memory)."""
    destroyed = 0
    with _PLAN_LOCK:
        for cache in (_FWD_PLAN_CACHE, _BWD_PLAN_CACHE):
            for plan, _ws, descs in cache.values():
                if _LIB_GRAPH is not None:
                    _LIB_GRAPH.cudnnBackendDestroyDescriptor(plan)
                    for d in reversed(descs):
                        _LIB_GRAPH.cudnnBackendDestroyDescriptor(d)
                destroyed += 1
            cache.clear()
        _CONST_SCALARS_CACHE.clear()
    return destroyed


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
                tl.store(qf_ptr + idx, tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv), mask=m)
            elif which == 1:
                xv = tl.load(k_ptr + idx, mask=m, other=0.0).to(tl.float32)
                tl.store(kf_ptr + idx, tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv), mask=m)
            else:
                xv = tl.load(v_ptr + idx, mask=m, other=0.0).to(tl.float32)
                tl.store(vf_ptr + idx, tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv), mask=m)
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
            qv = tl.clamp(xv * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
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
    ax = x_flat.float().abs()
    ax = torch.where(torch.isfinite(ax), ax, torch.zeros_like(ax))  # #1126-4: ignore NaN / +-Inf elements
    return ax.max().clamp_min(1e-12)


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
    if _HAS_TRITON and q.is_cuda and N_q > 0 and N_kv > 0:
        amax_i32 = torch.zeros((3,), device=q.device, dtype=torch.int32)
        scales = torch.empty((4,), device=q.device, dtype=torch.float32)
        BLOCK = 8192
        n_blocks = min(triton.cdiv(max(N_q, N_kv), BLOCK), 256)
        _fp8_qkv_absmax_u32_kernel[(n_blocks, 3)](q_src, k_src, v_src, amax_i32, N_q, N_kv, BLOCK=BLOCK, num_warps=8)
        _fp8_qkv_scale_cast_kernel[(n_blocks, 3)](
            q_src, k_src, v_src, amax_i32, q_dst, k_dst, v_dst, scales, N_q, N_kv, BLOCK=BLOCK, num_warps=8
        )
        return q_fp8, k_fp8, v_fp8, scales

    aq = _amax_floor_f32(q_src)
    ak = _amax_floor_f32(k_src)
    av = _amax_floor_f32(v_src)
    q_dst.copy_((q_src.float() * (FP8_E4M3_MAX / aq)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn))
    k_dst.copy_((k_src.float() * (FP8_E4M3_MAX / ak)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn))
    v_dst.copy_((v_src.float() * (FP8_E4M3_MAX / av)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn))
    scales = torch.stack([aq / FP8_E4M3_MAX, ak / FP8_E4M3_MAX, av / FP8_E4M3_MAX, av]).to(dtype=torch.float32)
    return q_fp8, k_fp8, v_fp8, scales


def _quantize_do_fp8_fused(
    do: torch.Tensor, amax_v: torch.Tensor, sm_ds_coef: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 2-launch `dO -> FP8` + `[s_do, scale_dp, descale_dp]` computation (zero extra scalar ops!)."""
    src, dst, do_fp8 = _flat_and_fp8_out(do)
    N = int(src.numel())
    if _HAS_TRITON and do.is_cuda and N > 0:
        amax_i32 = torch.zeros((1,), device=do.device, dtype=torch.int32)
        bwd_scales = torch.empty((3,), device=do.device, dtype=torch.float32)
        BLOCK = 8192
        n_blocks = min(triton.cdiv(N, BLOCK), 320)
        _fp8_absmax_u32_kernel[(n_blocks,)](src, amax_i32, N, BLOCK=BLOCK, num_warps=8)
        _fp8_do_scale_cast_kernel[(n_blocks,)](
            src, amax_i32, amax_v.view(-1), dst, bwd_scales, N, float(sm_ds_coef), BLOCK=BLOCK, num_warps=8
        )
        return do_fp8, bwd_scales

    ado = _amax_floor_f32(src)
    dst.copy_((src.float() * (FP8_E4M3_MAX / ado)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn))
    est_ds = (ado * amax_v.view(()) * float(sm_ds_coef)).clamp(1e-20, 1e20)
    bwd_scales = torch.stack([ado / FP8_E4M3_MAX, FP8_E4M3_MAX / est_ds, est_ds / FP8_E4M3_MAX]).to(dtype=torch.float32)
    return do_fp8, bwd_scales


def _canonicalize_layout(x: torch.Tensor) -> torch.Tensor:
    """Keep `BHLD` contiguous or `BLHD_transposed` zero-copy; materialize any exotic strided view."""
    if x.is_contiguous() or (x.ndim == 4 and x.transpose(1, 2).is_contiguous()):
        return x
    return x.contiguous()


CUDNN_FP8_SDPA_HEAD_DIM: int = 128


def _check_cudnn_fp8_sdpa_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    """Full operand contract BEFORE any quantization / descriptor build (#935 6b).

    The fwd/bwd graphs bind K and V with Q's head width `D` and Q's `(B, H)`, so a narrower K/V
    (e.g. `[.., 64]` vs Q `[.., 128]`) would make cuDNN read past the end of the K/V allocations.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] tensors, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"cuDNN FP8 SDPA requires Q/K/V on one device; got {q.device}, {k.device}, {v.device}")
    D = int(q.shape[3])
    if D != CUDNN_FP8_SDPA_HEAD_DIM or int(k.shape[3]) != D or int(v.shape[3]) != D:
        raise ValueError(
            f"cuDNN FP8 SDPA requires Q/K/V head width {CUDNN_FP8_SDPA_HEAD_DIM}; "
            f"got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if int(k.shape[0]) != int(q.shape[0]) or int(k.shape[1]) != int(q.shape[1]):
        raise ValueError(f"cuDNN FP8 SDPA requires matching B,H (no GQA); got Q={tuple(q.shape)}, K={tuple(k.shape)}")
    if tuple(v.shape) != tuple(k.shape):
        raise ValueError(f"cuDNN FP8 SDPA requires K.shape == V.shape; got K={tuple(k.shape)}, V={tuple(v.shape)}")


def _prep_fwd_inputs(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.dtype]:
    """Compute-dtype cast + layout canonicalization shared by the real fwd op AND its fake (identical strides)."""
    target_dtype = _resolve_cuda_compute_dtype(q)
    if target_dtype not in (torch.bfloat16, torch.float16):
        target_dtype = torch.bfloat16
    q_in = _canonicalize_layout(q.to(dtype=target_dtype) if q.dtype != target_dtype else q)
    k_in = _canonicalize_layout(k.to(dtype=target_dtype) if k.dtype != target_dtype else k)
    v_in = _canonicalize_layout(v.to(dtype=target_dtype) if v.dtype != target_dtype else v)
    if k_in.stride() != v_in.stride():
        k_in = k_in.contiguous()
        v_in = v_in.contiguous()
    return q_in, k_in, v_in, target_dtype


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
    return torch.zeros((1,), device=device, dtype=torch.float32)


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

    if (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous():
        o = torch.empty((B, Lq, H, D), device=q_in.device, dtype=target_dtype).transpose(1, 2)
    else:
        o = torch.empty((B, H, Lq, D), device=q_in.device, dtype=target_dtype)
    stats = torch.empty((B, H, Lq, 1), device=q_in.device, dtype=torch.float32)

    o_dt = _torch_to_cudnn_dtype(target_dtype)
    dev_idx = q_in.device.index if q_in.device.index is not None else torch.cuda.current_device()
    handle = _get_thread_handle(q_in.device)
    q_s = tuple(int(s) for s in q_fp8.stride())
    k_s = tuple(int(s) for s in k_fp8.stride())
    plan, ws_bytes = _get_or_build_fwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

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
        o.data_ptr(),
        stats.data_ptr(),
        ctypes.addressof(sm_c),
        base_s + 0,     # descale_q
        base_s + 4,     # descale_k
        base_s + 8,     # descale_v
        base_c + 0,     # descale_s = 1/448
        base_c + 4,     # scale_s   = 448
        base_c + 8,     # scale_o   = 1.0 (BF16/FP16 out)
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
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        qc = q.to(dtype=dt) if (q.is_cuda and q.dtype == torch.float32) else q
        kc = k.to(dtype=dt) if (k.is_cuda and k.dtype == torch.float32) else k
        vc = v.to(dtype=dt) if (v.is_cuda and v.dtype == torch.float32) else v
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
    _check_cudnn_fp8_sdpa_qkv(q_fp8, k_fp8, v_fp8)
    _check_ds_coef_state(ds_coef_state, q_fp8.device)
    out_dtype = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    q_is_blhd = (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous()
    o_c = o.to(dtype=out_dtype) if o.dtype != out_dtype else o
    if o_c.stride() != q_fp8.stride():
        o_c = o_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else o_c.contiguous()
    do_c = do.to(dtype=out_dtype) if do.dtype != out_dtype else do
    if do_c.stride() != q_fp8.stride():
        do_c = do_c.transpose(1, 2).contiguous().transpose(1, 2) if q_is_blhd else do_c.contiguous()

    qkv_scales = qkv_scales.contiguous()
    stats = stats.contiguous()
    B, H, Lq, D = q_fp8.shape
    Lkv = int(k_fp8.shape[2])
    if q_fp8.numel() == 0 or k_fp8.numel() == 0:
        # Empty attention (#935 P2): O is constant (empty / zero) so dQ = 0, dK = dV = 0; no plan, no reduction.
        return (
            _empty_like_layout(q_fp8, (B, H, Lq, D), out_dtype).zero_(),
            _empty_like_layout(k_fp8, (B, H, Lkv, D), out_dtype).zero_(),
            _empty_like_layout(k_fp8, (B, H, Lkv, D), out_dtype).zero_(),
        )
    do_fp8, bwd_scales = _quantize_do_fp8_fused(do_c, qkv_scales.narrow(0, 3, 1), _ds_quant_coef(sm_scale, ds_scale_coef))
    if ds_coef_state is not None:
        _apply_ds_coef_state_(ds_coef_state, qkv_scales, bwd_scales, sm_scale, ds_scale_coef, int(D))

    if (not q_fp8.is_contiguous()) and q_fp8.transpose(1, 2).is_contiguous():
        dq = torch.empty((B, Lq, H, D), device=q_fp8.device, dtype=out_dtype).transpose(1, 2)
    else:
        dq = torch.empty((B, H, Lq, D), device=q_fp8.device, dtype=out_dtype)
    if (not k_fp8.is_contiguous()) and k_fp8.transpose(1, 2).is_contiguous():
        dk = torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=out_dtype).transpose(1, 2)
        dv = torch.empty((B, Lkv, H, D), device=k_fp8.device, dtype=out_dtype).transpose(1, 2)
    else:
        dk = torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=out_dtype)
        dv = torch.empty((B, H, Lkv, D), device=k_fp8.device, dtype=out_dtype)

    o_dt = _torch_to_cudnn_dtype(out_dtype)
    dev_idx = q_fp8.device.index if q_fp8.device.index is not None else torch.cuda.current_device()
    handle = _get_thread_handle(q_fp8.device)
    q_s = tuple(int(s) for s in q_fp8.stride())
    k_s = tuple(int(s) for s in k_fp8.stride())
    plan, ws_bytes = _get_or_build_bwd_plan(handle, dev_idx, B, H, Lq, Lkv, D, q_s, k_s, o_dt)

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
        dq.data_ptr(),
        dk.data_ptr(),
        dv.data_ptr(),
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
        base_c + 8,            # descale_o = 1.0 (BF16/FP16 O)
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
    _check_cudnn_fp8_sdpa_qkv(q_fp8, k_fp8, v_fp8)
    _check_ds_coef_state(ds_coef_state, q_fp8.device)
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
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        oc = o.to(dtype=dt) if (o.is_cuda and o.dtype == torch.float32) else o
        doc = do.to(dtype=dt) if (do.is_cuda and do.dtype == torch.float32) else do
        return _cudnn_fp8_sdpa_bwd_v1._opoverload(
            q_fp8, k_fp8, v_fp8, oc, doc, stats, qkv_scales, sm_scale, ds_scale_coef, ds_coef_state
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


class _CuDNNFP8SDPAFn(torch.autograd.Function):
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
        ctx.ds_coef_state = ds_coef_state  # persistent caller state (not an activation; mutated by backward)
        with torch.amp.autocast("cuda", enabled=False):
            o, stats, q_fp8, k_fp8, v_fp8, qkv_scales = _cudnn_fp8_sdpa_fwd_v1(
                q, k, v, float(sm_scale), bool(need_bwd)
            )
        if need_bwd:
            ctx.save_for_backward(q_fp8, k_fp8, v_fp8, o, stats, qkv_scales)
            ctx.meta = (float(sm_scale), float(ds_scale_coef), q.dtype, k.dtype, v.dtype)
        return o

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None, None
        need_dq, need_dk, need_dv = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
        if not (need_dq or need_dk or need_dv):
            return None, None, None, None, None, None, None

        q_fp8, k_fp8, v_fp8, o, stats, qkv_scales = ctx.saved_tensors
        sm_scale, ds_scale_coef, q_dt, k_dt, v_dt = ctx.meta
        with torch.amp.autocast("cuda", enabled=False):
            dq, dk, dv = _cudnn_fp8_sdpa_bwd_v1(
                q_fp8, k_fp8, v_fp8, o, grad_out, stats, qkv_scales, sm_scale, ds_scale_coef, ctx.ds_coef_state
            )
        dq_out = (dq.to(dtype=q_dt) if dq.dtype != q_dt else dq) if need_dq else None
        dk_out = (dk.to(dtype=k_dt) if dk.dtype != k_dt else dk) if need_dk else None
        dv_out = (dv.to(dtype=v_dt) if dv.dtype != v_dt else dv) if need_dv else None
        return dq_out, dk_out, dv_out, None, None, None, None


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
    _check_ds_coef_state(ds_coef_state, q.device)
    D = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    target_dtype = _resolve_cuda_compute_dtype(q)
    q_in = q.to(dtype=target_dtype) if (q.is_cuda and q.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else q
    k_in = k.to(dtype=target_dtype) if (k.is_cuda and k.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else k
    v_in = v.to(dtype=target_dtype) if (v.is_cuda and v.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else v
    need_bwd = bool(torch.is_grad_enabled() and (q_in.requires_grad or k_in.requires_grad or v_in.requires_grad))
    return _CuDNNFP8SDPAFn.apply(q_in, k_in, v_in, scale, float(ds_scale_coef), need_bwd, ds_coef_state)


def _cudnn_fp8_module_ds_state(mod: nn.Module, device: torch.device) -> torch.Tensor | None:
    """Per-module observed-`dS` state (#935-1) when `patch_fa3d_cudnn_fp8(observed_ds_scale=True)`."""
    if not bool(getattr(mod, "_cudnn_fp8_observed_ds", False)):
        return None
    st = mod.__dict__.get("_cudnn_fp8_ds_coef_state", None)
    if not isinstance(st, torch.Tensor) or st.device != device:
        st = new_cudnn_fp8_ds_coef_state(device)
        mod.__dict__["_cudnn_fp8_ds_coef_state"] = st
    return st


def _class_level_attr(mod: nn.Module, name: str) -> Any:
    """What `getattr(mod, name)` would resolve to WITHOUT an instance attribute (class / MRO descriptor lookup)."""
    for klass in type(mod).__mro__:
        if name in klass.__dict__:
            raw = klass.__dict__[name]
            return raw.__get__(mod, type(mod)) if hasattr(raw, "__get__") else raw
    return None


def _cudnn_fp8_prev_sdpa_override(mod: nn.Module) -> Any:
    """The `_sdpa_override` in effect BEFORE `patch_fa3d_cudnn_fp8` (instance, child-module, or class-level), or None."""
    saved = getattr(mod, "_cudnn_fp8_saved_attrs", None)
    if not isinstance(saved, dict):
        return None
    present, prev = saved.get("_sdpa_override", (False, None))
    if not present:
        prev = _class_level_attr(mod, "_sdpa_override")
    if prev is None or prev is _fa3d_cudnn_fp8_sdpa_dispatch:
        return None
    return prev


def _get_instance_attr(mod: nn.Module, name: str) -> tuple[bool, Any]:
    """`(present, value)` of an instance-level attribute, including `nn.Module` children / params / buffers."""
    if name in mod.__dict__:
        return True, mod.__dict__[name]
    for store in ("_modules", "_parameters", "_buffers"):
        d = mod.__dict__.get(store)
        if isinstance(d, dict) and name in d:
            return True, d[name]
    return False, None


def _set_instance_attr(mod: nn.Module, name: str, value: Any) -> None:
    """Assign a plain instance attribute, first dropping any same-named child / param / buffer registration."""
    for store in ("_modules", "_parameters", "_buffers"):
        d = mod.__dict__.get(store)
        if isinstance(d, dict) and name in d:
            del d[name]
    setattr(mod, name, value)  # an `nn.Module`-valued (callable) override re-registers as a child, as before


def _del_instance_attr(mod: nn.Module, name: str) -> None:
    present, _ = _get_instance_attr(mod, name)
    if present:
        delattr(mod, name)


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
    fp8_active = bool(getattr(mod, "cudnn_fp8_attn_active", True))
    wo = getattr(mod, "wo", None)
    if isinstance(wo, FP8Linear) and not wo.fp8_enabled:
        fp8_active = False

    is_4d = q_sdpa.ndim == 4 and k_sdpa.ndim == 4 and v_sdpa.ndim == 4  # checked BEFORE any shape indexing
    Lq = int(q_sdpa.shape[2]) if is_4d else -1
    Lkv = int(k_sdpa.shape[2]) if is_4d else -1
    D = int(q_sdpa.shape[3]) if is_4d else -1
    eff_dt = _resolve_cuda_compute_dtype(q_sdpa)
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
        and (eff_dt in (torch.bfloat16, torch.float16))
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


def _iter_unique_raw_modules(model: nn.Module):
    """Yield each distinct underlying module once (unwrapping `torch.compile` `_orig_mod` chains)."""
    seen: set[int] = set()
    for mod in model.modules():
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        if id(orig) in seen:
            continue
        seen.add(id(orig))
        yield orig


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

    `observed_ds_scale=True` (#935-1) gives each module a `[1]` FP32 delayed observed-`dS` coefficient state
    (cuDNN's unclipped UID-40 amax(dS)); `False` keeps the stateless cold heuristic only.

    Installs `_fa3d_cudnn_fp8_sdpa_dispatch` on the native `_sdpa_override` seam and NEVER mutates
    `__class__` (#935-2): native `asym_kv_pool` / `AsymKV-TopK` (`salience_map`) keep working, an
    already-installed `_sdpa_override` is saved and used as the non-FP8 fallback, a second patch is
    idempotent (only refreshes settings; the originally saved state is kept), and
    `unpatch_fa3d_cudnn_fp8` restores every managed attribute exactly. Composes with M1
    (`patch_trunk_fused_rmsnorm_mxfp8`) and an optional, separately-applied M2a (`patch_fa3d_fused_prep`).
    Falls back to the prior override / eager PyTorch SDPA on variable-aspect val, `eval()`, and BF16
    cooldown (`set_fp8_enabled(model, False)` or `set_cudnn_fp8_attn_enabled(model, False)`).
    """
    ls_frozen = frozenset(int(x) for x in static_train_ls)
    kv_frozen = frozenset(int(x) for x in static_kv_ls)
    patched = 0
    for mod in _iter_unique_raw_modules(model):
        if not _is_cudnn_fp8_patchable(mod):
            continue
        first_patch = not isinstance(getattr(mod, "_cudnn_fp8_saved_attrs", None), dict)
        if first_patch:
            mod._cudnn_fp8_saved_attrs = {  # type: ignore[attr-defined]
                a: _get_instance_attr(mod, a) for a in _CUDNN_FP8_MANAGED_ATTRS
            }
        _set_instance_attr(mod, "_sdpa_override", _fa3d_cudnn_fp8_sdpa_dispatch)
        mod._cudnn_fp8_static_ls = ls_frozen  # type: ignore[attr-defined]
        mod._cudnn_fp8_static_kv_ls = kv_frozen  # type: ignore[attr-defined]
        mod._cudnn_fp8_ds_scale_coef = float(ds_scale_coef)  # type: ignore[attr-defined]
        mod.cudnn_fp8_attn_active = True  # type: ignore[attr-defined]
        mod._cudnn_fp8_observed_ds = bool(observed_ds_scale)  # type: ignore[attr-defined]
        if first_patch:
            # never mutate a pre-existing state object in place: unpatch must hand it back untouched
            mod.__dict__.pop("_cudnn_fp8_ds_coef_state", None)
        if observed_ds_scale:
            p0 = next(mod.parameters(), None)
            st = mod.__dict__.get("_cudnn_fp8_ds_coef_state", None)
            if p0 is not None and p0.is_cuda and not (isinstance(st, torch.Tensor) and st.device == p0.device):
                mod.__dict__["_cudnn_fp8_ds_coef_state"] = new_cudnn_fp8_ds_coef_state(p0.device)
        patched += 1
    return {"patched": patched}


def set_cudnn_fp8_attn_enabled(model: nn.Module, enabled: bool) -> int:
    """Dynamically toggle native `cuDNN 9.26` FP8 attention on/off (e.g. BF16 cooldown)."""
    count = 0
    for mod in _iter_unique_raw_modules(model):  # never writes onto `torch.compile` `OptimizedModule` wrappers
        if hasattr(mod, "cudnn_fp8_attn_active"):
            was_en = bool(getattr(mod, "cudnn_fp8_attn_active"))
            mod.cudnn_fp8_attn_active = bool(enabled)  # type: ignore[attr-defined]
            st = mod.__dict__.get("_cudnn_fp8_ds_coef_state", None)
            if bool(enabled) and not was_en and isinstance(st, torch.Tensor):
                st.zero_()  # re-enable after BF16 cooldown starts from the cold heuristic again
            count += 1
    return count


def unpatch_fa3d_cudnn_fp8(model: nn.Module) -> int:
    """Undo `patch_fa3d_cudnn_fp8`: restore each managed attribute (incl. any prior `_sdpa_override`) exactly."""
    restored = 0
    for mod in _iter_unique_raw_modules(model):
        saved = getattr(mod, "_cudnn_fp8_saved_attrs", None)
        if isinstance(saved, dict):
            for a in _CUDNN_FP8_MANAGED_ATTRS:
                present, val = saved.get(a, (False, None))
                _del_instance_attr(mod, a)
                if present:
                    _set_instance_attr(mod, a, val)
            delattr(mod, "_cudnn_fp8_saved_attrs")
            restored += 1
        elif mod.__dict__.get("_sdpa_override", None) is _fa3d_cudnn_fp8_sdpa_dispatch:
            # Legacy patch without saved state: drop our override + settings.
            for a in _CUDNN_FP8_MANAGED_ATTRS:
                if a in mod.__dict__:
                    delattr(mod, a)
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
