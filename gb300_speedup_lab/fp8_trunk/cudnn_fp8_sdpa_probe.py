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

from .fa3d_fused_prep import FusedPrepFlashAttention3D, patch_fa3d_fused_prep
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


def _mk_tensor(
    uid: int,
    dtype: int,
    dims: tuple[int, ...] | list[int],
    strides: tuple[int, ...] | list[int],
    *,
    virtual: bool = False,
    by_val: bool = False,
) -> ctypes.c_void_p:
    c_vp, c_i, c_i64, c_b = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_bool
    d = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_TENSOR, ctypes.byref(d)), f"t{uid}")
    _u, _dt, _al = c_i64(uid), c_i(dtype), c_i64(16)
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
    return d


def _mk_mm(a: ctypes.c_void_p, b: ctypes.c_void_p, c: ctypes.c_void_p) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_vp, c_i = ctypes.c_void_p, ctypes.c_int
    mm = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_MM, ctypes.byref(mm)), "mm")
    _dt = c_i(_DT_FLOAT)
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(mm, 1500, _T_DTYPE, 1, ctypes.byref(_dt)), "mm dt")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(mm), "mm fin")
    op = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_OP_MM, ctypes.byref(op)), "op_mm")
    for attr, desc in ((1520, a), (1521, b), (1522, c), (1523, mm)):
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _T_DESC, 1, ctypes.byref(desc)), f"mm {attr}")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "op_mm fin")
    return op, [mm, op]


def _mk_pw(
    mode: int,
    x: ctypes.c_void_p,
    y: ctypes.c_void_p,
    b: ctypes.c_void_p | None = None,
) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_vp, c_i = ctypes.c_void_p, ctypes.c_int
    pw = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_PW, ctypes.byref(pw)), "pw")
    _m, _dt = c_i(mode), c_i(_DT_FLOAT)
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(pw, 0, _T_PW_MODE, 1, ctypes.byref(_m)), "pw m")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(pw, 1, _T_DTYPE, 1, ctypes.byref(_dt)), "pw dt")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(pw), "pw fin")
    op = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_OP_PW, ctypes.byref(op)), "op_pw")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 750, _T_DESC, 1, ctypes.byref(pw)), "pw")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 751, _T_DESC, 1, ctypes.byref(x)), "x")
    if b is not None:
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 752, _T_DESC, 1, ctypes.byref(b)), "b")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 753, _T_DESC, 1, ctypes.byref(y)), "y")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "op_pw fin")
    return op, [pw, op]


def _mk_red(op_type: int, x: ctypes.c_void_p, y: ctypes.c_void_p) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    c_vp, c_i = ctypes.c_void_p, ctypes.c_int
    rd = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_RED, ctypes.byref(rd)), "red")
    _o, _dt = c_i(op_type), c_i(_DT_FLOAT)
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(rd, 1600, _T_RED_OP, 1, ctypes.byref(_o)), "red op")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(rd, 1601, _T_DTYPE, 1, ctypes.byref(_dt)), "red dt")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(rd), "red fin")
    op = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_OP_RED, ctypes.byref(op)), "op_red")
    for attr, desc in ((1612, rd), (1610, x), (1611, y)):
        _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _T_DESC, 1, ctypes.byref(desc)), f"red {attr}")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "op_red fin")
    return op, [rd, op]


def _mk_reshape(x: ctypes.c_void_p, y: ctypes.c_void_p) -> tuple[ctypes.c_void_p, list[ctypes.c_void_p]]:
    op = ctypes.c_void_p()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_OP_RESHAPE, ctypes.byref(op)), "op_rsh")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 2200, _T_DESC, 1, ctypes.byref(x)), "rsh x")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, 2201, _T_DESC, 1, ctypes.byref(y)), "rsh y")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "op_rsh fin")
    return op, [op]


def _compile_first_valid_plan(
    handle: ctypes.c_void_p, ops: list[ctypes.c_void_p]
) -> tuple[ctypes.c_void_p, int, list[Any]]:
    """Finalize graph + heuristic query and return the top-ranked valid execution plan + workspace size."""
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    g = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_GRAPH, ctypes.byref(g)), "g")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(g, 800, _T_HANDLE, 1, ctypes.byref(handle)), "gh")
    op_arr = (c_vp * len(ops))(*ops)
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(g, 801, _T_DESC, len(ops), op_arr), "gops")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(g), "g fin")

    h = c_vp()
    _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_HEUR, ctypes.byref(h)), "h")
    _hm = c_i(_HEUR_MODE_A)
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(h, 201, _T_DESC, 1, ctypes.byref(g)), "hg")
    _chk(_LIB_GRAPH.cudnnBackendSetAttribute(h, 200, _T_HEUR, 1, ctypes.byref(_hm)), "hm")
    _chk(_LIB_GRAPH.cudnnBackendFinalize(h), "h fin")

    cnt = c_i64(0)
    _chk(_LIB_GRAPH.cudnnBackendGetAttribute(h, 202, _T_DESC, 0, ctypes.byref(cnt), None), "hcnt")
    n = int(cnt.value)
    if n == 0:
        _LIB_GRAPH.cudnnBackendDestroyDescriptor(h)
        _LIB_GRAPH.cudnnBackendDestroyDescriptor(g)
        raise RuntimeError("cuDNN returned 0 heuristic engines for FP8 SDPA graph")

    cfgs = (c_vp * n)()
    cfg_list: list[ctypes.c_void_p] = []
    for i in range(n):
        ci = c_vp()
        _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_ENGCFG, ctypes.byref(ci)), "ci")
        cfgs[i] = ci
        cfg_list.append(ci)
    _chk(_LIB_GRAPH.cudnnBackendGetAttribute(h, 202, _T_DESC, n, ctypes.byref(cnt), cfgs), "hget")

    last_err = "unknown"
    for i in range(n):
        p = c_vp()
        ci = c_vp(cfgs[i])
        _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_PLAN, ctypes.byref(p)), "p")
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
            return p, int(ws.value), [g, h, *cfg_list]
        last_err = _LIB_BASE.cudnnGetErrorString(st).decode("utf-8", "replace")
        _LIB_GRAPH.cudnnBackendDestroyDescriptor(p)

    for ci in cfg_list:
        _LIB_GRAPH.cudnnBackendDestroyDescriptor(ci)
    _LIB_GRAPH.cudnnBackendDestroyDescriptor(h)
    _LIB_GRAPH.cudnnBackendDestroyDescriptor(g)
    raise RuntimeError(f"All {n} cuDNN engine configs failed for FP8 SDPA: {last_err}")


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
        with torch.cuda.device(dev_idx):
            s_stat = (H * Lq, Lq, 1, 1)
            s_1 = (1, 1, 1, 1)
            q_d = _mk_tensor(1, _DT_FP8_E4M3, (B, H, Lq, D), q_strides)
            k_d = _mk_tensor(2, _DT_FP8_E4M3, (B, H, Lkv, D), k_strides)
            v_d = _mk_tensor(3, _DT_FP8_E4M3, (B, H, Lkv, D), k_strides)
            o_d = _mk_tensor(4, o_dt, (B, H, Lq, D), q_strides)
            st_d = _mk_tensor(5, _DT_FLOAT, (B, H, Lq, 1), s_stat)
            sc_d = _mk_tensor(6, _DT_FLOAT, (1, 1, 1, 1), s_1, by_val=True)
            scs = [_mk_tensor(10 + i, _DT_FLOAT, (1, 1, 1, 1), s_1) for i in range(8)]

            op = ctypes.c_void_p()
            _chk(_LIB_GRAPH.cudnnBackendCreateDescriptor(_D_OP_SDPA_FWD, ctypes.byref(op)), "op_sdpa_fwd")
            for attr, desc in (
                (2800, q_d), (2801, k_d), (2802, v_d), (2803, o_d), (2804, st_d), (2805, sc_d),
                (2822, scs[0]), (2823, scs[1]), (2824, scs[2]), (2825, scs[3]),
                (2826, scs[4]), (2827, scs[5]), (2828, scs[6]), (2829, scs[7]),
            ):
                _chk(_LIB_GRAPH.cudnnBackendSetAttribute(op, attr, _T_DESC, 1, ctypes.byref(desc)), f"fwd {attr}")
            _chk(_LIB_GRAPH.cudnnBackendFinalize(op), "fin op_sdpa_fwd")

            plan, ws_bytes, g_keep = _compile_first_valid_plan(handle, [op])
            all_descs = [q_d, k_d, v_d, o_d, st_d, sc_d, *scs, op, *g_keep]
            _FWD_PLAN_CACHE[key] = (plan, ws_bytes, all_descs)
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
        s_1 = (1, 1, 1, 1)

        keep: list[ctypes.c_void_p] = []
        ops: list[ctypes.c_void_p] = []
        uid_ctr = [100]

        def v_t(dt: int, dims: tuple[int, ...], strs: tuple[int, ...]) -> ctypes.c_void_p:
            uid_ctr[0] += 1
            t = _mk_tensor(uid_ctr[0], dt, dims, strs, virtual=True)
            keep.append(t)
            return t

        def add(pair: tuple[ctypes.c_void_p, list[ctypes.c_void_p]]) -> None:
            ops.append(pair[0])
            keep.extend(pair[1])

        Q = _mk_tensor(1, _DT_FP8_E4M3, (B, H, Lq, D), q_strides)
        K = _mk_tensor(2, _DT_FP8_E4M3, (B, H, Lkv, D), k_strides)
        KT = _mk_tensor(3, _DT_FP8_E4M3, (B, H, D, Lkv), k_t_strides)
        VT = _mk_tensor(4, _DT_FP8_E4M3, (B, H, D, Lkv), k_t_strides)
        O = _mk_tensor(5, o_dt, (B, H, Lq, D), q_strides)
        dO = _mk_tensor(6, _DT_FP8_E4M3, (B, H, Lq, D), q_strides)
        stats = _mk_tensor(7, _DT_FLOAT, (B, H, Lq, 1), s_stat)
        dQ = _mk_tensor(8, o_dt, (B, H, Lq, D), q_strides)
        dK = _mk_tensor(9, o_dt, (B, H, Lkv, D), k_strides)
        dV = _mk_tensor(10, o_dt, (B, H, Lkv, D), k_strides)

        attn_sc = _mk_tensor(20, _DT_FLOAT, (1, 1, 1, 1), s_1, by_val=True)
        ts = {u: _mk_tensor(u, _DT_FLOAT, (1, 1, 1, 1), s_1) for u in (*range(21, 33), 40, 41, 42, 43)}
        keep.extend([Q, K, KT, VT, O, dO, stats, dQ, dK, dV, attn_sc, *ts.values()])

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
            plan, ws_bytes, g_keep = _compile_first_valid_plan(handle, ops)
        _BWD_PLAN_CACHE[key] = (plan, ws_bytes, keep + g_keep)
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
            ax = tl.where(ax == ax, tl.minimum(ax, 3.4e38), 3.4e38)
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
            ax = tl.where(ax == ax, tl.minimum(ax, 3.4e38), 3.4e38)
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


def _flat_and_fp8_out(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(src_flat_1d, dst_flat_1d, dst_4d_matching_strides)` preserving `BHLD` or `BLHD_transposed`."""
    is_blhd = (not x.is_contiguous()) and x.ndim == 4 and x.transpose(1, 2).is_contiguous()
    if is_blhd:
        src_flat = x.transpose(1, 2).reshape(-1)
        out_base = torch.empty(x.transpose(1, 2).shape, device=x.device, dtype=torch.float8_e4m3fn)
        return src_flat, out_base.reshape(-1), out_base.transpose(1, 2)
    xc = x if x.is_contiguous() else x.contiguous()
    out_view = torch.empty_like(xc, dtype=torch.float8_e4m3fn)
    return xc.reshape(-1), out_view.reshape(-1), out_view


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

    aq = q_src.float().abs().max().clamp_min(1e-12)
    ak = k_src.float().abs().max().clamp_min(1e-12)
    av = v_src.float().abs().max().clamp_min(1e-12)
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

    ado = src.float().abs().max().clamp_min(1e-12)
    dst.copy_((src.float() * (FP8_E4M3_MAX / ado)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn))
    est_ds = (ado * amax_v.view(()) * float(sm_ds_coef)).clamp(1e-20, 1e20)
    bwd_scales = torch.stack([ado / FP8_E4M3_MAX, FP8_E4M3_MAX / est_ds, est_ds / FP8_E4M3_MAX]).to(dtype=torch.float32)
    return do_fp8, bwd_scales


def _canonicalize_layout(x: torch.Tensor) -> torch.Tensor:
    """Keep `BHLD` contiguous or `BLHD_transposed` zero-copy; materialize any exotic strided view."""
    if x.is_contiguous() or (x.ndim == 4 and x.transpose(1, 2).is_contiguous()):
        return x
    return x.contiguous()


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
    target_dtype = _resolve_cuda_compute_dtype(q)
    if target_dtype not in (torch.bfloat16, torch.float16):
        target_dtype = torch.bfloat16

    q_in = _canonicalize_layout(q.to(dtype=target_dtype) if q.dtype != target_dtype else q)
    k_in = _canonicalize_layout(k.to(dtype=target_dtype) if k.dtype != target_dtype else k)
    v_in = _canonicalize_layout(v.to(dtype=target_dtype) if v.dtype != target_dtype else v)
    if k_in.stride() != v_in.stride():
        k_in = k_in.contiguous()
        v_in = v_in.contiguous()

    B, H, Lq, D = q_in.shape
    Lkv = int(k_in.shape[2])
    if D != 128 or k_in.shape[0] != B or k_in.shape[1] != H or v_in.shape != k_in.shape:
        raise ValueError(f"cuDNN FP8 SDPA requires D=128 and matching B,H,Lkv; got Q={q_in.shape}, K={k_in.shape}, V={v_in.shape}")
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
    B, H, Lq, D = q.shape
    Lkv = k.shape[2]
    out_dt = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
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


@torch.library.custom_op("gb300_lab::cudnn_fp8_sdpa_bwd_v1", mutates_args=())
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Native `cuDNN 9.26` Blackwell FP8 SDPA backward (`0 B` persistent workspace VRAM!)."""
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
    do_fp8, bwd_scales = _quantize_do_fp8_fused(do_c, qkv_scales.narrow(0, 3, 1), float(sm_scale) * float(ds_scale_coef))
    B, H, Lq, D = q_fp8.shape
    Lkv = int(k_fp8.shape[2])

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
):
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
):
    dt = torch.get_autocast_dtype("cuda")
    with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)):
        oc = o.to(dtype=dt) if (o.is_cuda and o.dtype == torch.float32) else o
        doc = do.to(dtype=dt) if (do.is_cuda and do.dtype == torch.float32) else do
        return _cudnn_fp8_sdpa_bwd_v1._opoverload(
            q_fp8, k_fp8, v_fp8, oc, doc, stats, qkv_scales, sm_scale, ds_scale_coef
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
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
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
            return None, None, None, None, None, None
        need_dq, need_dk, need_dv = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
        if not (need_dq or need_dk or need_dv):
            return None, None, None, None, None, None

        q_fp8, k_fp8, v_fp8, o, stats, qkv_scales = ctx.saved_tensors
        sm_scale, ds_scale_coef, q_dt, k_dt, v_dt = ctx.meta
        with torch.amp.autocast("cuda", enabled=False):
            dq, dk, dv = _cudnn_fp8_sdpa_bwd_v1(
                q_fp8, k_fp8, v_fp8, o, grad_out, stats, qkv_scales, sm_scale, ds_scale_coef
            )
        dq_out = (dq.to(dtype=q_dt) if dq.dtype != q_dt else dq) if need_dq else None
        dk_out = (dk.to(dtype=k_dt) if dk.dtype != k_dt else dk) if need_dk else None
        dv_out = (dv.to(dtype=v_dt) if dv.dtype != v_dt else dv) if need_dv else None
        return dq_out, dk_out, dv_out, None, None, None


def cudnn_fp8_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: float | None = None,
    ds_scale_coef: float = 0.25,
) -> torch.Tensor:
    """Direct entrypoint for native Blackwell `cuDNN 9.26` FP8 FlashAttention (`fwd+bwd`, `D=128`)."""
    D = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    target_dtype = _resolve_cuda_compute_dtype(q)
    q_in = q.to(dtype=target_dtype) if (q.is_cuda and q.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else q
    k_in = k.to(dtype=target_dtype) if (k.is_cuda and k.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else k
    v_in = v.to(dtype=target_dtype) if (v.is_cuda and v.dtype != target_dtype and torch.is_autocast_enabled("cuda")) else v
    need_bwd = bool(torch.is_grad_enabled() and (q_in.requires_grad or k_in.requires_grad or v_in.requires_grad))
    return _CuDNNFP8SDPAFn.apply(q_in, k_in, v_in, scale, float(ds_scale_coef), need_bwd)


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
    """Strict static-shape guarded dispatch: native `cuDNN 9.26` FP8 on static train shapes, eager BF16 otherwise."""
    static_ls: frozenset[int] = getattr(mod, "_cudnn_fp8_static_ls", STATIC_TRAIN_LS)
    static_kv_ls: frozenset[int] = getattr(mod, "_cudnn_fp8_static_kv_ls", STATIC_ASYM_KV_LS)
    fp8_active = bool(getattr(mod, "cudnn_fp8_attn_active", True))
    wo = getattr(mod, "wo", None)
    if isinstance(wo, FP8Linear) and not wo.fp8_enabled:
        fp8_active = False

    Lq = int(q_sdpa.shape[2])
    Lkv = int(k_sdpa.shape[2])
    D = int(q_sdpa.shape[3])
    eff_dt = _resolve_cuda_compute_dtype(q_sdpa)
    can_fp8 = (
        fp8_active
        and mod.training
        and q_sdpa.is_cuda
        and (D == 128)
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
        return cudnn_fp8_sdpa(q_sdpa, k_sdpa, v_sdpa, ds_scale_coef=coef)

    return F.scaled_dot_product_attention(
        q_sdpa,
        k_sdpa,
        v_sdpa,
        attn_mask=attn_mask,
        is_causal=is_causal,
        enable_gqa=enable_gqa,
    )


def patch_fa3d_cudnn_fp8(
    model: nn.Module,
    *,
    static_train_ls: frozenset[int] | set[int] | tuple[int, ...] = STATIC_TRAIN_LS,
    static_kv_ls: frozenset[int] | set[int] | tuple[int, ...] = STATIC_ASYM_KV_LS,
    ds_scale_coef: float = 0.25,
) -> dict[str, int]:
    """Patch eligible `FlashAttention3D` modules to run native `cuDNN 9.26` FP8 SDPA on static train shapes.

    Automatically ensures `FusedPrepFlashAttention3D` (`fa3d_fused_prep`) is installed first so
    `_sdpa_override` composes cleanly with M1 (`patch_trunk_fused_rmsnorm_mxfp8`) and M2a
    (`patch_fa3d_fused_prep`), and is ready for `AsymKV` / `SPRINT-VOS` whenever they invoke `_sdpa_override`.
    Falls back immediately to eager PyTorch cuDNN BF16 SDPA on variable-aspect val, `eval()`,
    and BF16 cooldown (`set_fp8_enabled(model, False)` or `set_cudnn_fp8_attn_enabled(model, False)`).
    """
    patch_fa3d_fused_prep(model, prefer_bhld=False)
    ls_frozen = frozenset(int(x) for x in static_train_ls)
    kv_frozen = frozenset(int(x) for x in static_kv_ls)
    patched = 0
    for mod in model.modules():
        if isinstance(mod, FusedPrepFlashAttention3D):
            mod._sdpa_override = _fa3d_cudnn_fp8_sdpa_dispatch  # type: ignore[attr-defined]
            mod._cudnn_fp8_static_ls = ls_frozen  # type: ignore[attr-defined]
            mod._cudnn_fp8_static_kv_ls = kv_frozen  # type: ignore[attr-defined]
            mod._cudnn_fp8_ds_scale_coef = float(ds_scale_coef)  # type: ignore[attr-defined]
            mod.cudnn_fp8_attn_active = True  # type: ignore[attr-defined]
            patched += 1
    return {"patched": patched}


def set_cudnn_fp8_attn_enabled(model: nn.Module, enabled: bool) -> int:
    """Dynamically toggle native `cuDNN 9.26` FP8 attention on/off (e.g. BF16 cooldown)."""
    count = 0
    for mod in model.modules():
        if hasattr(mod, "cudnn_fp8_attn_active"):
            mod.cudnn_fp8_attn_active = bool(enabled)  # type: ignore[attr-defined]
            count += 1
    return count


def unpatch_fa3d_cudnn_fp8(model: nn.Module) -> int:
    """Remove native `cuDNN 9.26` FP8 `_sdpa_override` from patched `FlashAttention3D` modules."""
    restored = 0
    for mod in model.modules():
        if getattr(mod, "_sdpa_override", None) is _fa3d_cudnn_fp8_sdpa_dispatch:
            delattr(mod, "_sdpa_override")
            for attr in (
                "_cudnn_fp8_static_ls",
                "_cudnn_fp8_static_kv_ls",
                "_cudnn_fp8_ds_scale_coef",
                "cudnn_fp8_attn_active",
            ):
                if hasattr(mod, attr):
                    delattr(mod, attr)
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
    "patch_fa3d_cudnn_fp8",
    "probe_cudnn_fp8_sdpa_benchmarks",
    "set_cudnn_fp8_attn_enabled",
    "unpatch_fa3d_cudnn_fp8",
]
