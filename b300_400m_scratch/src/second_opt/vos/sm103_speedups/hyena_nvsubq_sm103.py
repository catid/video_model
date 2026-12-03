"""Self-contained, owned Blackwell (sm_103 / B300 / GB300) speedups & numerical fixes for HyenaND3D.

Incorporates the Apache-2.0 algorithmic/numerical fixes from ``NVIDIA-BioNeMo/nvSubquadratic``
paired with our 100%-owned, zero-external-dependency kernels (ZERO ``subquadratic_ops_torch``,
ZERO ``apache-tvm-ffi`` / ``warp-lang`` / ``cudnn-frontend`` binaries; works identically on
both ``aarch64`` GB300 and ``x86_64`` B300):

1. **Inward-Recovery Boundary Clamp (``clamp_with_inward_grad``):**
   Pure-functional autograd clamp (zero ``.data`` mutation, ``torch.compile`` /
   DDP / CUDA-graph safe) that matches ``x.clamp(lo, hi)`` in forward, blocks
   outward boundary drift in backward, and passes inward recovery gradients so
   clamped ``omega_0_scale``, ``std_param``, and ``std_t`` channels are never
   permanently trapped at bounds.

2. **Owned Zero-Transpose ``BTCHW`` 2D Spatial Fused FFT-Conv (``hyena_fft2d_cuda.cu``):**
   - Self-contained clean-room CUDA extension JIT-compiled lazily once per GPU arch
     into a ``/home``-resident cache (gracefully falls back to Triton / Wave-10 if
     ``nvcc`` is unavailable or ``SECOND_HYENA_OWNED_CUDA_BUILD=0``).
   - Native ``C_k`` grouped filter support (``16x`` smaller L2/eval cache, zero ``C_k -> C``
     expansion), exact FP32 filter FFT + epilogue shortcut/``dsc``, constant-memory
     twiddles (zero ``__sincosf`` SFU stalls), FP16x2 SIMD 2-tiles-per-thread Radix-8x8 /
     4x8 / 8x4x4 kernels with ``0/0 B`` ``ptxas`` spills on ``sm_103a``.
   - Seam 1 (``hyena_q3_pre_fft_btchw``) emits ``z`` directly in ``[B, T, C, H, W]``;
     Seam 2 (``hyena_q3_post_fft_btchw`` & ``hyena_q3_post_fft_mxfp8_wo_btchw``) reads
     ``h_hw`` directly from ``[B, T, C, H, W]`` with ZERO layout transposes.
   - Eval-mode ``kf`` caching (``nvsubq_build_eval_kf`` + ``nvsubq_eval_fftconv2d_btchw``)
     runs a single kernel per layer (``1.22x–1.30x`` faster than closed-source cuFFTDx).

3. **Owned Pure-Triton Tiled Tensor-Core Long-Horizon 1D-T Conv (``T > 32``, ``nvsubq_conv1d_t_long``):**
   - For ``32 < T <= 256`` (bidir & causal, ``allow_reduced_precision=True/False``,
     ``Bk == 1`` & FiLM ``Bk > 1``): native ``C_k``-grouped tiled Toeplitz GEMM with
     lower-triangular causal block skipping and split-group deterministic backward
     (``1.36x–8.93x`` faster than closed-source ``explicit_conv1d`` / ``fft_causal_conv1d``,
     ``0/0 B`` spills, zero external dependencies).
   - For ``T > 256``: exact built-in ``torch.fft.rfft/irfft`` fallback.

Environment controls:
  - ``SECOND_HYENA_NVSUBQ=0`` disables owned 2D-FFT/BTCHW + long-T dispatch and restores
    the prior Triton/Wave-10/PyTorch dispatch verbatim (useful for A/B sweeps).
  - ``SECOND_HYENA_OWNED_CUDA_BUILD=0`` skips JIT compilation of ``hyena_fft2d_cuda.cu``.
"""

from __future__ import annotations

import functools
import glob
import hashlib
import importlib.util
import os
import platform
import shutil
import sys
import threading
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# Feature Toggle & Compiled Kernel Spill Registry
# =============================================================================

_NVSUBQ_ENABLED: bool = os.environ.get("SECOND_HYENA_NVSUBQ", "1") != "0"
_NVSUBQ_COMPILED_KERNELS: dict[str, Any] = {}


def is_nvsubq_enabled() -> bool:
    return _NVSUBQ_ENABLED


def set_nvsubq_enabled(enabled: bool) -> bool:
    """Programmatically toggle nvSubquadratic subq_ops dispatch (returns previous state)."""
    global _NVSUBQ_ENABLED
    prev = _NVSUBQ_ENABLED
    _NVSUBQ_ENABLED = bool(enabled)
    return prev


def _record_nvsubq_kernel(name: str, compiled: Any) -> None:
    if compiled is not None:
        _NVSUBQ_COMPILED_KERNELS[name] = compiled


# =============================================================================
# 1. Pure-Functional Inward-Recovery Boundary Clamp (Compile/DDP/CUDA-Graph Safe)
# =============================================================================


class _InwardClampFn(torch.autograd.Function):
    """Functional clamp with inward-recovery boundary gradients (zero .data mutation)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.lo = float(lo)
        ctx.hi = float(hi)
        return x.clamp(min=lo, max=hi)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        lo, hi = ctx.lo, ctx.hi
        if lo >= hi:
            return torch.zeros_like(grad_out), None, None
        # Gradient descent steps p <- p - lr * g:
        #   - interior (lo < x < hi): pass g verbatim
        #   - at/below lo: pass g only when g < 0 (pulls x upward into (lo, hi))
        #   - at/above hi: pass g only when g > 0 (pulls x downward into (lo, hi))
        allow = ((x > lo) & (x < hi)) | ((x <= lo) & (grad_out < 0)) | ((x >= hi) & (grad_out > 0))
        return torch.where(allow, grad_out, torch.zeros_like(grad_out)), None, None


def clamp_with_inward_grad(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Clamp ``x`` to ``[lo, hi]`` while allowing inward recovery gradients at bounds."""
    if torch.is_grad_enabled() and x.requires_grad:
        return _InwardClampFn.apply(x, float(lo), float(hi))
    return x.clamp(min=float(lo), max=float(hi))


# =============================================================================
# 2. Self-Contained Lazy JIT Loader for Owned CUDA 2D FFT Extension + Guards
# =============================================================================

FUSED_FFT_SIZE_128_MIN_ARCH: tuple[int, int] = (9, 0)
_FUSED_FFT_SIZES: tuple[int, ...] = (32, 64, 128)
_OWNED_CONV1D_T_TILED_MAX_T: int = 256

_SUBQ_PROBED: bool = False
_SUBQ_AVAILABLE: bool = False
_OWNED_FFT2D_EXT: Any = None
_OWNED_FFT2D_LOCK = threading.Lock()
_OWNED_FFT2D_CU_PATH: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hyena_fft2d_cuda.cu")


def _find_cuda_home_and_nvcc() -> tuple[str | None, str | None]:
    """Locate ``nvcc`` and its CUDA toolkit root without requiring manual PATH edits."""
    nvcc = shutil.which("nvcc")
    if nvcc:
        return os.path.dirname(os.path.dirname(os.path.realpath(nvcc))), nvcc

    candidates: list[str] = []
    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home:
        candidates.append(env_home)
    candidates.extend(["/usr/local/cuda", "/usr/local/cuda-13.2", "/usr/local/cuda-13"])
    candidates.extend(sorted(glob.glob("/usr/local/cuda-*"), reverse=True))
    for root in candidates:
        cand = os.path.join(root, "bin", "nvcc")
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return root, cand
    return None, None


def _resolve_owned_ext_build_dir(ext_name: str) -> str:
    """Resolve a ``/home``-safe JIT build directory (never ``/tmp`` per storage discipline)."""
    base = os.environ.get("TORCH_EXTENSIONS_DIR", "")
    if not base or base.startswith("/tmp") or base.startswith("/var/tmp") or base.startswith("/dev/shm"):
        base = os.path.join(os.path.expanduser("~"), ".cache", "second_opt_torch_ext")
    build_dir = os.path.join(base, ext_name)
    os.makedirs(build_dir, exist_ok=True)
    return build_dir


@torch._dynamo.assume_constant_result
def _device_capability(device_index: int) -> tuple[int, int]:
    if not torch.cuda.is_available():
        return (0, 0)
    ndev = torch.cuda.device_count()
    if ndev <= 0:
        return (0, 0)
    idx = int(device_index) if 0 <= int(device_index) < ndev else 0
    return tuple(int(v) for v in torch.cuda.get_device_capability(idx))


@torch._dynamo.assume_constant_result
def _device_optin_smem(device_index: int) -> int:
    if not torch.cuda.is_available():
        return 0
    ndev = torch.cuda.device_count()
    if ndev <= 0:
        return 0
    idx = int(device_index) if 0 <= int(device_index) < ndev else 0
    props = torch.cuda.get_device_properties(idx)
    return int(getattr(props, "shared_memory_per_block_optin", getattr(props, "max_shared_memory_per_block_optin", 0)))


def _cuda_arch_flag(major: int, minor: int) -> str:
    """Select optimal ``-arch=sm_XX[a]`` flag for the active CUDA GPU."""
    suffix = "a" if (major, minor) in ((9, 0), (10, 0), (10, 3), (12, 0)) else ""
    return f"sm_{major}{minor}{suffix}"


def _try_fast_load_owned_ext(ext_name: str, build_dir: str, expected_key: str) -> Any:
    """Fast-load a previously compiled ``hyena_fft2d_cuda`` `.so` via atomic `.ready` sentinel.

    Avoids `torch.utils.cpp_extension.load`'s ninja/nvcc re-invocation (~90 s on 8-rank `torchrun`),
    cutting warm-cache cold-process load to < 0.05 s with zero multi-rank lock contention.
    """
    ready_path = os.path.join(build_dir, f"{ext_name}.ready")
    if not os.path.isfile(ready_path):
        return None
    try:
        with open(ready_path, "r", encoding="utf-8") as rf:
            lines = [ln.strip() for ln in rf.read().splitlines() if ln.strip()]
        if len(lines) < 2 or lines[0] != expected_key:
            return None
        so_name = lines[1]
        if os.path.basename(so_name) != so_name or not so_name.endswith(".so"):
            return None
        so_path = os.path.join(build_dir, so_name)
        if not os.path.isfile(so_path):
            return None
        existing = sys.modules.get(ext_name)
        if existing is not None and os.path.realpath(getattr(existing, "__file__", "")) == os.path.realpath(so_path):
            return existing
        spec = importlib.util.spec_from_file_location(ext_name, so_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not (hasattr(mod, "fwd") and hasattr(mod, "bwd") and hasattr(mod, "build_kf") and hasattr(mod, "init_twiddles")):
            return None
        sys.modules[ext_name] = mod
        return mod
    except Exception:
        return None


def _write_ready_sentinel_atomic(ready_path: str, expected_key: str, so_name: str) -> None:
    """Atomically publish `<expected_key>\\n<so_name>\\n` so concurrent ranks never see partial writes."""
    tmp_path = f"{ready_path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as wf:
            wf.write(f"{expected_key}\n{so_name}\n")
            wf.flush()
            os.fsync(wf.fileno())
        os.replace(tmp_path, ready_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@torch._dynamo.assume_constant_result
def load_owned_fft2d_kernels() -> bool:
    """Lazily JIT-compile/load our owned ``hyena_fft2d_cuda.cu`` extension.

    Safe to call when CUDA or ``nvcc`` is unavailable (returns ``False`` and falls back
    gracefully to Triton / Wave-10). Compiled binaries are cached under ``/home`` keyed by
    source SHA-256 + GPU arch + CUDA version + Python/PyTorch ABI with an atomic ``.ready``
    sentinel + ``importlib`` fast-path so multi-rank ``torchrun`` loads in < 0.05 s without
    redundant ``nvcc`` rebuilds.
    """
    global _SUBQ_PROBED, _SUBQ_AVAILABLE, _OWNED_FFT2D_EXT

    if _SUBQ_PROBED:
        return _SUBQ_AVAILABLE
    with _OWNED_FFT2D_LOCK:
        if _SUBQ_PROBED:
            return _SUBQ_AVAILABLE
        _SUBQ_PROBED = True
        if os.environ.get("SECOND_HYENA_OWNED_CUDA_BUILD", "1") == "0":
            _SUBQ_AVAILABLE = False
            return False
        if not torch.cuda.is_available() or not os.path.isfile(_OWNED_FFT2D_CU_PATH):
            _SUBQ_AVAILABLE = False
            return False

        try:
            with open(_OWNED_FFT2D_CU_PATH, "rb") as f:
                src_hash = hashlib.sha256(f.read()).hexdigest()[:12]

            dev_idx = torch.cuda.current_device()
            major, minor = _device_capability(dev_idx)
            arch_flag = _cuda_arch_flag(major, minor)
            cuda_tag = (torch.version.cuda or "cu").replace(".", "")
            py_abi = (
                f"py{sys.version_info.major}{sys.version_info.minor}"
                f"{getattr(sys, 'abiflags', '')}_{sys.implementation.cache_tag or 'std'}"
            )
            cxx11_abi = int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))
            abi_sig = (
                f"v1|{platform.machine()}|abi{cxx11_abi}|{py_abi}|{torch.__version__}"
                f"|{cuda_tag}|{arch_flag}|{src_hash}|-O3|--use_fast_math"
            )
            abi_hash = hashlib.sha256(abi_sig.encode("utf-8")).hexdigest()[:10]
            ext_name = f"second_opt_hyena_fft2d_{arch_flag}_{cuda_tag}_{src_hash}"
            build_dir = _resolve_owned_ext_build_dir(f"{ext_name}_{abi_hash}")
            expected_key = f"{abi_sig}|{ext_name}"
            ready_path = os.path.join(build_dir, f"{ext_name}.ready")

            # 1. Lock-free fast-path: direct importlib load when `.ready` + `.so` match exact ABI/source hash.
            ext = _try_fast_load_owned_ext(ext_name, build_dir, expected_key)
            if ext is None:
                cuda_home, nvcc = _find_cuda_home_and_nvcc()
                if not nvcc or not cuda_home:
                    _SUBQ_AVAILABLE = False
                    return False

                nvcc_bin = os.path.dirname(nvcc)
                cur_path = os.environ.get("PATH", "")
                if nvcc_bin not in cur_path.split(os.pathsep):
                    os.environ["PATH"] = f"{nvcc_bin}{os.pathsep}{cur_path}" if cur_path else nvcc_bin
                if not os.environ.get("CUDA_HOME"):
                    os.environ["CUDA_HOME"] = cuda_home

                # 2. Cross-process build lock so 8-rank `torchrun` cold start compiles once and ranks 1..7 fast-load.
                lock_path = os.path.join(build_dir, f".{ext_name}.build.lock")
                with open(lock_path, "a+", encoding="utf-8") as lock_f:
                    if _fcntl is not None:
                        _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_EX)
                    try:
                        ext = _try_fast_load_owned_ext(ext_name, build_dir, expected_key)
                        if ext is None:
                            from torch.utils.cpp_extension import load as _load_cpp_ext

                            ext = _load_cpp_ext(
                                name=ext_name,
                                sources=[_OWNED_FFT2D_CU_PATH],
                                build_directory=build_dir,
                                extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch={arch_flag}"],
                                verbose=False,
                            )
                            built_so = getattr(ext, "__file__", "") or os.path.join(build_dir, f"{ext_name}.so")
                            if (
                                os.path.isfile(built_so)
                                and os.path.realpath(os.path.dirname(built_so)) == os.path.realpath(build_dir)
                            ):
                                _write_ready_sentinel_atomic(ready_path, expected_key, os.path.basename(built_so))
                    finally:
                        if _fcntl is not None:
                            _fcntl.flock(lock_f.fileno(), _fcntl.LOCK_UN)

            # Twiddles are compile-time static `__constant__` tables (init_twiddles is a no-op kept for ABI parity).
            ext.init_twiddles()
            _OWNED_FFT2D_EXT = ext
            _SUBQ_AVAILABLE = True
        except Exception:
            _OWNED_FFT2D_EXT = None
            _SUBQ_AVAILABLE = False
        return _SUBQ_AVAILABLE


def load_subq_ops_kernels() -> bool:
    """Backward-compatible alias for :func:`load_owned_fft2d_kernels`."""
    return load_owned_fft2d_kernels()


def has_owned_fft2d_ops() -> bool:
    """Return True iff our owned CUDA 2D FFT extension is available."""
    return load_owned_fft2d_kernels()


def has_subq_ops() -> bool:
    """Backward-compatible alias for :func:`has_owned_fft2d_ops`."""
    return has_owned_fft2d_ops()


def _next_pow2(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()


def resolve_fused_fft_size(h: int, w: int, kh: int, kw: int) -> int | None:
    """Return smallest admissible owned 2D FFT tile size in {32, 64, 128}, or None."""
    needed_half = max(int(h), int(w), -(-int(kh) // 2), -(-int(kw) // 2))
    tile = 2 * _next_pow2(needed_half)
    if tile > 128:
        return None
    return max(tile, 32)


def nvsubq_fft2d_eligible(
    h: int,
    w: int,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    batch_size: int,
    num_frames: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    channels: int = 0,
    bk: int = 1,
    allow_reduced_precision: bool = True,
    is_eval_cached: bool = False,
) -> int | None:
    """Return owned CUDA 2D FFT ``fft_size`` if it beats Triton/Wave-10, else ``None``.

    Empirical Blackwell (GB300 sm_103a) crossover policy:
      - ``tile in {32, 64}`` (``max(H, W) <= 32``):
        * Training / uncached: always wins (``1.90x–2.34x`` over Triton, ``1.29x`` over Gluon ``fft64``).
        * Eval cached: wins full-layer when ``B * T * C >= 32768`` (``400M W=16``);
          smaller eval volumes keep ultra-low-latency ``nyq64``.
      - ``tile == 128`` (``32 < max(H, W) <= 64``, requires ``SM >= 9.0``):
        * Wins for ``H >= 60 and W >= 60`` (``2.25x`` over Wave-10 / ``1.42x`` over cuFFTDx at ``64^2``).
        * ``40^2 / 48^2 / 52^2 / 56^2`` keep Wave-10 Toeplitz (avoids 128x128 tile padding tax).
      - FiLM per-sample kernels (``bk > 1``), FP32 inputs, or ``allow_reduced_precision=False``
        return ``None`` so our existing exact paths handle them.
    """
    if not (_NVSUBQ_ENABLED and allow_reduced_precision and bk == 1):
        return None
    if device.type != "cuda" or (not torch.cuda.is_available()) or dtype not in (torch.bfloat16, torch.float16):
        return None
    if not has_owned_fft2d_ops():
        return None

    tile = resolve_fused_fft_size(h, w, kh, kw)
    if tile is None:
        return None

    half = tile // 2
    hi, wi, khi, kwi, chi, cwi = int(h), int(w), int(kh), int(kw), int(crop_h), int(crop_w)
    if hi <= 0 or wi <= 0 or hi > half or wi > half:
        return None
    if not (0 <= chi < khi <= tile and 0 <= cwi < kwi <= tile):
        return None
    # Exact alias-free circular-shift bounds for k_circ[(u - crop) % tile] = k[u]
    if (hi + chi > tile) or (hi + khi - 1 - chi > tile) or (wi + cwi > tile) or (wi + kwi - 1 - cwi > tile):
        return None

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if tile == 128:
        if _device_capability(dev_idx) < FUSED_FFT_SIZE_128_MIN_ARCH:
            return None
        # N=128 backward requires ~150.06 KiB dynamic SMEM; guard against sm_120 (99 KiB opt-in SMEM)
        if _device_optin_smem(dev_idx) < 155648:
            return None
        if hi < 60 or wi < 60:
            return None
    else:
        if is_eval_cached:
            if int(channels) > 0:
                if (int(batch_size) * int(num_frames) * int(channels)) < 32768:
                    return None
            elif (int(batch_size) * int(num_frames)) < 4:
                return None
    return tile


def nvsubq_conv1d_t_eligible(
    num_frames: int,
    kernel_len: int,
    bk: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    causal: bool,
) -> bool:
    """Return True iff our owned Pure-Triton / torch.fft 1D-T long conv handles ``T > 32``."""
    if not (_NVSUBQ_ENABLED and bk == 1 and int(num_frames) > 32):
        return False
    if device.type != "cuda" or (not torch.cuda.is_available()) or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if not _HAS_TRITON:
        return False
    if causal:
        return int(kernel_len) == int(num_frames)
    if int(kernel_len) > 2 * int(num_frames):
        return False
    return int(num_frames) <= 8192


# =============================================================================
# 3. Zero-Spill Triton Kernels (Owned Long-T 1D-T + BTCHW Seam 1 & Seam 2)
# =============================================================================

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


if _HAS_TRITON:

    @triton.jit
    def _owned_conv1d_t_tiled_fwd_kernel(
        x_ptr,              # [B, T, C, S] if IS_BTCHW else [B, C, T, S]
        kt_ptr,             # [Bk, C_k, KT]
        st_ptr,             # [C]
        y_ptr,              # [B, C, T, S]
        B, C, C_k, T, S, KT, CROP_T,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        IS_BTCHW: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-spill tiled Tensor-Core 1D-T temporal conv (T > 32, lower-triangular for causal)."""
        pid_bc = tl.program_id(0).to(tl.int64)
        pid_ot = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        KT64 = tl.full((), KT, tl.int64)
        CS64 = C64 * S64
        TS64 = T64 * S64

        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        ot = pid_ot * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        ot_valid = ot < T64
        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        s_valid = s_offs < S64

        k_base = (bk * Ck64 + ck) * KT64
        s_c = tl.load(st_ptr + c).to(tl.float32)

        if IS_BTCHW:
            x_base = (b * T64 * C64 + c) * S64
            x_t_stride = CS64
        else:
            x_base = pid_bc * TS64
            x_t_stride = S64

        acc = tl.zeros((BLOCK_T, BLOCK_S), dtype=tl.float32)
        it_blks = (pid_ot + 1) if CAUSAL else tl.cdiv(T, BLOCK_T)

        for it_blk in range(0, it_blks):
            it = tl.full((), 1, tl.int64) * it_blk * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            it_valid = it < T64
            lag = CROP_T + ot[:, None] - it[None, :]
            m_valid = ot_valid[:, None] & it_valid[None, :] & (lag >= 0) & (lag < KT64)
            M = tl.load(kt_ptr + k_base + lag, mask=m_valid, other=0.0).to(tl.float32)
            if it_blk == pid_ot:
                diag = (ot[:, None] == it[None, :]) & ot_valid[:, None]
                M = tl.where(diag, M + s_c, M)

            xm = it_valid[:, None] & s_valid[None, :]
            x_tile = tl.load(x_ptr + x_base + it[:, None] * x_t_stride + s_offs[None, :], mask=xm, other=0.0)
            if USE_BF16_DOT:
                acc += tl.dot(M.to(x_tile.dtype), x_tile)
            else:
                acc += tl.dot(M, x_tile.to(tl.float32), input_precision=PREC)

        y_base = pid_bc * TS64
        ym = ot_valid[:, None] & s_valid[None, :]
        tl.store(y_ptr + y_base + ot[:, None] * S64 + s_offs[None, :], acc.to(y_ptr.dtype.element_ty), mask=ym)

    @triton.jit
    def _owned_conv1d_t_tiled_bwd_dx_ds_kernel(
        x_ptr, dy_ptr, kt_ptr, st_ptr, dx_ptr, ds_part_ptr,
        B, C, C_k, T, S, KT, CROP_T, n_s_blks,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        IS_BTCHW: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-spill tiled Tensor-Core 1D-T backward for dx + exact FP32 dst partials."""
        pid_bc = tl.program_id(0).to(tl.int64)
        pid_it = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        KT64 = tl.full((), KT, tl.int64)
        CS64 = C64 * S64
        TS64 = T64 * S64

        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        it = pid_it * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        it_valid = it < T64
        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        s_valid = s_offs < S64

        k_base = (bk * Ck64 + ck) * KT64
        s_c = tl.load(st_ptr + c).to(tl.float32)

        if IS_BTCHW:
            x_base = (b * T64 * C64 + c) * S64
            x_t_stride = CS64
        else:
            x_base = pid_bc * TS64
            x_t_stride = S64
        y_base = pid_bc * TS64

        acc = tl.zeros((BLOCK_T, BLOCK_S), dtype=tl.float32)
        n_t_blks = tl.cdiv(T, BLOCK_T)
        ot_start_blk = pid_it if CAUSAL else tl.full((), 0, tl.int64)
        ds_val = tl.full((), 0.0, tl.float32)

        for ot_blk in range(ot_start_blk, n_t_blks):
            ot = tl.full((), 1, tl.int64) * ot_blk * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            ot_valid = ot < T64
            lag = CROP_T + ot[None, :] - it[:, None]
            m_valid = it_valid[:, None] & ot_valid[None, :] & (lag >= 0) & (lag < KT64)
            M_T = tl.load(kt_ptr + k_base + lag, mask=m_valid, other=0.0).to(tl.float32)
            if ot_blk == pid_it:
                diag = (it[:, None] == ot[None, :]) & it_valid[:, None]
                M_T = tl.where(diag, M_T + s_c, M_T)

            ym = ot_valid[:, None] & s_valid[None, :]
            dy_tile = tl.load(dy_ptr + y_base + ot[:, None] * S64 + s_offs[None, :], mask=ym, other=0.0)
            if ot_blk == pid_it:
                x_tile = tl.load(x_ptr + x_base + it[:, None] * x_t_stride + s_offs[None, :], mask=ym, other=0.0)
                ds_val = tl.sum(dy_tile.to(tl.float32) * x_tile.to(tl.float32))

            if USE_BF16_DOT:
                acc += tl.dot(M_T.to(dy_tile.dtype), dy_tile)
            else:
                acc += tl.dot(M_T, dy_tile.to(tl.float32), input_precision=PREC)

        xm = it_valid[:, None] & s_valid[None, :]
        tl.store(dx_ptr + x_base + it[:, None] * x_t_stride + s_offs[None, :], acc.to(dx_ptr.dtype.element_ty), mask=xm)
        tl.store(ds_part_ptr + pid_bc * (tl.full((), n_t_blks, tl.int64) * n_s_blks) + pid_it * n_s_blks + pid_s, ds_val)

    @triton.jit
    def _owned_conv1d_t_tiled_bwd_dM_ck_kernel(
        x_ptr, dy_ptr, dM_part_ptr,
        B, C, C_k, T, S, n_g_splits,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        IS_BTCHW: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_S: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Split-group deterministic dM_part[g_split, bkck, ot, it] (zero atomics, 0 spills)."""
        pid_bkck = tl.program_id(0).to(tl.int64)
        pid_gs = tl.program_id(1).to(tl.int64)
        pid_pair = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        CS64 = C64 * S64
        TS64 = T64 * S64

        n_t = tl.cdiv(T, BLOCK_T)
        pid_ot = pid_pair // n_t
        pid_it = pid_pair % n_t
        if CAUSAL:
            if pid_it > pid_ot:
                return

        bk = (pid_bkck // Ck64) if FILM_BATCHED else tl.full((), 0, tl.int64)
        ck = (pid_bkck % Ck64) if FILM_BATCHED else pid_bkck
        b_start = bk if FILM_BATCHED else tl.full((), 0, tl.int64)
        b_end = (bk + 1) if FILM_BATCHED else tl.full((), B, tl.int64)

        g_chunk = tl.cdiv(GROUP_SIZE, n_g_splits)
        g_start = pid_gs * g_chunk
        g_end = tl.minimum(g_start + g_chunk, GROUP_SIZE)

        ot = pid_ot * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        it = pid_it * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        ot_valid = ot < T64
        it_valid = it < T64

        dM_acc = tl.zeros((BLOCK_T, BLOCK_T), dtype=tl.float32)

        for b in range(b_start, b_end):
            b64 = tl.full((), 1, tl.int64) * b
            for g in range(g_start, g_end):
                c64 = ck * GROUP_SIZE + g
                bc64 = b64 * C64 + c64
                if IS_BTCHW:
                    x_base = (b64 * T64 * C64 + c64) * S64
                    x_t_stride = CS64
                else:
                    x_base = bc64 * TS64
                    x_t_stride = S64
                y_base = bc64 * TS64

                for s0 in range(0, S, BLOCK_S):
                    s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
                    sm_o = ot_valid[:, None] & (s_offs[None, :] < S64)
                    sm_i = it_valid[:, None] & (s_offs[None, :] < S64)
                    dy_tile = tl.load(dy_ptr + y_base + ot[:, None] * S64 + s_offs[None, :], mask=sm_o, other=0.0)
                    x_tile = tl.load(x_ptr + x_base + it[:, None] * x_t_stride + s_offs[None, :], mask=sm_i, other=0.0)
                    if USE_BF16_DOT:
                        dM_acc += tl.dot(dy_tile, tl.trans(x_tile))
                    else:
                        dM_acc += tl.dot(dy_tile.to(tl.float32), tl.trans(x_tile.to(tl.float32)), input_precision=PREC)

        BkCk64 = tl.num_programs(0).to(tl.int64)
        dm_base = (pid_gs * BkCk64 + pid_bkck) * (T64 * T64)
        dm_mask = ot_valid[:, None] & it_valid[None, :]
        tl.store(dM_part_ptr + dm_base + ot[:, None] * T64 + it[None, :], dM_acc, mask=dm_mask)

    @triton.jit
    def _owned_dM_part_to_dkt_kernel(
        dM_part_ptr, dkt_ptr,
        BkCk, T, KT, CROP_T, n_g_splits,
        BLOCK_T: tl.constexpr,
    ):
        """Reduce split-group dM_part diagonals into dkt[BkCk, KT] (0 spills)."""
        pid_bkck = tl.program_id(0).to(tl.int64)
        pid_lag = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        KT64 = tl.full((), KT, tl.int64)
        BkCk64 = tl.full((), BkCk, tl.int64)
        diff = pid_lag - CROP_T

        acc = tl.full((), 0.0, tl.float32)
        for gs in range(0, n_g_splits):
            dm_base = (tl.full((), 1, tl.int64) * gs * BkCk64 + pid_bkck) * (T64 * T64)
            for it0 in range(0, T, BLOCK_T):
                it = tl.full((), 1, tl.int64) * it0 + tl.arange(0, BLOCK_T).to(tl.int64)
                ot = it + diff
                m = (it < T64) & (ot >= 0) & (ot < T64)
                acc += tl.sum(tl.load(dM_part_ptr + dm_base + ot * T64 + it, mask=m, other=0.0))

        tl.store(dkt_ptr + pid_bkck * KT64 + pid_lag, acc.to(dkt_ptr.dtype.element_ty))

    @triton.jit
    def _nvsubq_dw1d_qk_unnorm_btcs_fwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C]
        z_ptr,                          # [B*T, C, S] (BTCHW unnorm output!)
        ql2_part_ptr,                   # [B, T, S, n_c] FP32
        u2_part_ptr,                    # [B, T, S, n_c] FP32
        T, S, C, n_c,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused dwconv1d_t(Q, K) + q*silu(k) -> BTCHW [B*T, C, S] + partial norms."""
        pid_bt = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        b = pid_bt // T64
        t = pid_bt % T64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        sm = s_offs < S64
        cm = c_offs < C64
        m_sc = sm[:, None] & cm[None, :]
        m_cs = cm[:, None] & sm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        wtq0 = tl.load(wt_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq1 = tl.load(wt_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq2 = tl.load(wt_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk0 = tl.load(wt_ptr + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk1 = tl.load(wt_ptr + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk2 = tl.load(wt_ptr + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        t0 = t - T_SHIFT
        t1 = t + 1 - T_SHIFT
        t2 = t + 2 - T_SHIFT
        qv = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        kv = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        if (t0 >= 0) & (t0 < T64):
            off = (b * T64 + t0) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq0[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk0[None, :]
        if (t1 >= 0) & (t1 < T64):
            off = (b * T64 + t1) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq1[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk1[None, :]
        if (t2 >= 0) & (t2 < T64):
            off = (b * T64 + t2) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq2[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk2[None, :]

        uv = qv * (kv * tl.sigmoid(kv))
        z_off = (pid_bt * C64 + c_offs[:, None]) * S64 + s_offs[None, :]
        tl.store(z_ptr + z_off, tl.trans(uv), mask=m_cs)
        p_off = (pid_bt * S64 + s_offs) * n_c + pid_c
        tl.store(ql2_part_ptr + p_off, tl.sum(tl.where(m_sc, qv * qv, 0.0), axis=1), mask=sm)
        tl.store(u2_part_ptr + p_off, tl.sum(tl.where(m_sc, uv * uv, 0.0), axis=1), mask=sm)

    @triton.jit
    def _nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C]
        inw_ptr,                        # [C]
        dz_ptr,                         # [B, T, C, S] (BTCHW!)
        inv_ql2_ptr, rstd_ptr,          # [B, T*S] FP32
        crms_ptr, dotq_ptr,             # [B, T*S] FP32
        dqs_ptr, dks_ptr,               # [B, T, S, C]
        dwt_part_ptr,                   # [B * n_s, 2, 3, C] FP32
        dinw_part_ptr,                  # [B * n_s, C] FP32
        T, S, C, n_s,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass zero-spill QK inner_gate + dw1d_t bwd reading dz directly from BTCHW [B, T, C, S]."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        CS64 = C64 * S64
        TS64 = T64 * S64
        b_sc_base = pid_b * T64 * SC64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        sm = s_offs < S64
        cm = c_offs < C64
        m_sc = sm[:, None] & cm[None, :]
        m_cs = cm[:, None] & sm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        wtq0 = tl.load(wt_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq1 = tl.load(wt_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq2 = tl.load(wt_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk0 = tl.load(wt_ptr + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk1 = tl.load(wt_ptr + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk2 = tl.load(wt_ptr + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        inw = tl.load(inw_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)

        dz_b_base = pid_b * T64 * CS64 + c_offs[:, None] * S64 + s_offs[None, :]
        stat_b_base = pid_b * TS64 + s_offs

        dwq0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwq1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwq2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dinw = tl.zeros((BLOCK_C,), dtype=tl.float32)

        adqs_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adqs_cur = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adks_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adks_cur = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

        if T_SHIFT == 1:
            qs_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            qs_cur = tl.load(qs_ptr + b_sc_base + sc, mask=m_sc, other=0.0).to(tl.float32)
            ks_cur = tl.load(ks_ptr + b_sc_base + sc, mask=m_sc, other=0.0).to(tl.float32)

            for t in range(0, T):
                t64 = tl.full((), 1, tl.int64) * t
                if t + 1 < T:
                    nxt = b_sc_base + (t64 + 1) * SC64 + sc
                    qs_next = tl.load(qs_ptr + nxt, mask=m_sc, other=0.0).to(tl.float32)
                    ks_next = tl.load(ks_ptr + nxt, mask=m_sc, other=0.0).to(tl.float32)
                else:
                    qs_next = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
                    ks_next = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

                qv = qs_prev * wtq0[None, :] + qs_cur * wtq1[None, :] + qs_next * wtq2[None, :]
                kv = ks_prev * wtk0[None, :] + ks_cur * wtk1[None, :] + ks_next * wtk2[None, :]

                dz_sc = tl.trans(tl.load(dz_ptr + dz_b_base + t64 * CS64, mask=m_cs, other=0.0).to(tl.float32))
                so = stat_b_base + t64 * S64
                iq = tl.load(inv_ql2_ptr + so, mask=sm, other=0.0)
                rs = tl.load(rstd_ptr + so, mask=sm, other=0.0)
                cr = tl.load(crms_ptr + so, mask=sm, other=0.0)
                dq_s = tl.load(dotq_ptr + so, mask=sm, other=0.0)

                sig = tl.sigmoid(kv)
                sk = kv * sig
                qh = qv * iq[:, None]
                uh = qh * sk * rs[:, None]
                dinw += tl.sum(tl.where(m_sc, dz_sc * uh, 0.0), axis=0)
                du = (dz_sc * inw[None, :] - uh * cr[:, None]) * rs[:, None]
                dq_t = (du * sk - qh * dq_s[:, None]) * iq[:, None]
                dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))

                dwq0 += tl.sum(tl.where(m_sc, dq_t * qs_prev, 0.0), axis=0)
                dwq1 += tl.sum(tl.where(m_sc, dq_t * qs_cur, 0.0), axis=0)
                dwq2 += tl.sum(tl.where(m_sc, dq_t * qs_next, 0.0), axis=0)
                dwk0 += tl.sum(tl.where(m_sc, dk_t * ks_prev, 0.0), axis=0)
                dwk1 += tl.sum(tl.where(m_sc, dk_t * ks_cur, 0.0), axis=0)
                dwk2 += tl.sum(tl.where(m_sc, dk_t * ks_next, 0.0), axis=0)

                if t > 0:
                    em = b_sc_base + (t64 - 1) * SC64 + sc
                    tl.store(dqs_ptr + em, adqs_prev + dq_t * wtq0[None, :], mask=m_sc)
                    tl.store(dks_ptr + em, adks_prev + dk_t * wtk0[None, :], mask=m_sc)
                adqs_prev = adqs_cur + dq_t * wtq1[None, :]
                adqs_cur = dq_t * wtq2[None, :]
                adks_prev = adks_cur + dk_t * wtk1[None, :]
                adks_cur = dk_t * wtk2[None, :]

                qs_prev, qs_cur = qs_cur, qs_next
                ks_prev, ks_cur = ks_cur, ks_next

            em = b_sc_base + (T64 - 1) * SC64 + sc
            tl.store(dqs_ptr + em, adqs_prev, mask=m_sc)
            tl.store(dks_ptr + em, adks_prev, mask=m_sc)
        else:
            qs_m2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            qs_m1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_m2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_m1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

            for t in range(0, T):
                t64 = tl.full((), 1, tl.int64) * t
                cur = b_sc_base + t64 * SC64 + sc
                qs_cur = tl.load(qs_ptr + cur, mask=m_sc, other=0.0).to(tl.float32)
                ks_cur = tl.load(ks_ptr + cur, mask=m_sc, other=0.0).to(tl.float32)

                qv = qs_m2 * wtq0[None, :] + qs_m1 * wtq1[None, :] + qs_cur * wtq2[None, :]
                kv = ks_m2 * wtk0[None, :] + ks_m1 * wtk1[None, :] + ks_cur * wtk2[None, :]

                dz_sc = tl.trans(tl.load(dz_ptr + dz_b_base + t64 * CS64, mask=m_cs, other=0.0).to(tl.float32))
                so = stat_b_base + t64 * S64
                iq = tl.load(inv_ql2_ptr + so, mask=sm, other=0.0)
                rs = tl.load(rstd_ptr + so, mask=sm, other=0.0)
                cr = tl.load(crms_ptr + so, mask=sm, other=0.0)
                dq_s = tl.load(dotq_ptr + so, mask=sm, other=0.0)

                sig = tl.sigmoid(kv)
                sk = kv * sig
                qh = qv * iq[:, None]
                uh = qh * sk * rs[:, None]
                dinw += tl.sum(tl.where(m_sc, dz_sc * uh, 0.0), axis=0)
                du = (dz_sc * inw[None, :] - uh * cr[:, None]) * rs[:, None]
                dq_t = (du * sk - qh * dq_s[:, None]) * iq[:, None]
                dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))

                dwq0 += tl.sum(tl.where(m_sc, dq_t * qs_m2, 0.0), axis=0)
                dwq1 += tl.sum(tl.where(m_sc, dq_t * qs_m1, 0.0), axis=0)
                dwq2 += tl.sum(tl.where(m_sc, dq_t * qs_cur, 0.0), axis=0)
                dwk0 += tl.sum(tl.where(m_sc, dk_t * ks_m2, 0.0), axis=0)
                dwk1 += tl.sum(tl.where(m_sc, dk_t * ks_m1, 0.0), axis=0)
                dwk2 += tl.sum(tl.where(m_sc, dk_t * ks_cur, 0.0), axis=0)

                if t >= 2:
                    em = b_sc_base + (t64 - 2) * SC64 + sc
                    tl.store(dqs_ptr + em, adqs_prev + dq_t * wtq0[None, :], mask=m_sc)
                    tl.store(dks_ptr + em, adks_prev + dk_t * wtk0[None, :], mask=m_sc)
                adqs_prev = adqs_cur + dq_t * wtq1[None, :]
                adqs_cur = dq_t * wtq2[None, :]
                adks_prev = adks_cur + dk_t * wtk1[None, :]
                adks_cur = dk_t * wtk2[None, :]

                qs_m2, qs_m1 = qs_m1, qs_cur
                ks_m2, ks_m1 = ks_m1, ks_cur

            if T >= 2:
                em2 = b_sc_base + (T64 - 2) * SC64 + sc
                tl.store(dqs_ptr + em2, adqs_prev, mask=m_sc)
                tl.store(dks_ptr + em2, adks_prev, mask=m_sc)
            em1 = b_sc_base + (T64 - 1) * SC64 + sc
            tl.store(dqs_ptr + em1, adqs_cur, mask=m_sc)
            tl.store(dks_ptr + em1, adks_cur, mask=m_sc)

        prog_id = pid_b * tl.full((), n_s, tl.int64) + pid_s
        tl.store(dinw_part_ptr + prog_id * C64 + c_offs, dinw, mask=cm)
        dwt_base = prog_id * (6 * C64)
        tl.store(dwt_part_ptr + dwt_base + 0 * C64 + c_offs, dwq0, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 1 * C64 + c_offs, dwq1, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 2 * C64 + c_offs, dwq2, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 3 * C64 + c_offs, dwk0, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 4 * C64 + c_offs, dwk1, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 5 * C64 + c_offs, dwk2, mask=cm)

    @triton.jit
    def _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel(
        x_ptr,                          # [B, T, C, S] (BTCHW!)
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        y_ptr,                          # [B, C, T, S] (BHL for outer gate!)
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-transpose 1D-T temporal conv reading BTCHW [B, T, C, S] -> emitting BCTS [B, C, T, S]."""
        pid_bc = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        T64 = tl.full((), T, tl.int64)
        CS64 = C64 * S64
        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        ot = tl.arange(0, T_PAD)
        it = tl.arange(0, T_PAD)
        lag = CROP_T + ot[:, None] - it[None, :]
        valid = (ot[:, None] < T) & (it[None, :] < T) & (lag >= 0) & (lag < KT)
        k_base = (bk * Ck64 + ck) * KT
        M = tl.load(kt_ptr + k_base + lag.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        s_c = tl.load(st_ptr + c).to(tl.float32)
        diag = (ot[:, None] == it[None, :]) & (ot[:, None] < T)
        M = tl.where(diag, M + s_c, M)

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        sm = (it[:, None] < T) & (s_offs[None, :] < S64)
        x_base = (b * T64 * C64 + c) * S64
        y_base = pid_bc * T64 * S64
        x_tile = tl.load(x_ptr + x_base + it[:, None].to(tl.int64) * CS64 + s_offs[None, :], mask=sm, other=0.0).to(tl.float32)
        y_tile = tl.dot(M, x_tile, input_precision=PREC)
        tl.store(y_ptr + y_base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :], y_tile, mask=sm)

    @triton.jit
    def _nvsubq_conv1d_t_btcs_bwd_nosp_kernel(
        x_ptr,                          # [B, T, C, S] (BTCHW!)
        dy_ptr,                         # [B, C, T, S] (BCTS from outer gate bwd!)
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        dx_ptr,                         # [B, T, C, S] (BTCHW!)
        dM_out_ptr,                     # [B * C, T, T] FP32
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Single-split conv1d_t bwd reading x(BTCHW) + dy(BCTS) -> emitting dx(BTCHW) + exact dM."""
        pid_bc = tl.program_id(0).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        T64 = tl.full((), T, tl.int64)
        CS64 = C64 * S64
        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        ot = tl.arange(0, T_PAD)
        it = tl.arange(0, T_PAD)
        lag = CROP_T + ot[:, None] - it[None, :]
        valid = (ot[:, None] < T) & (it[None, :] < T) & (lag >= 0) & (lag < KT)
        k_base = (bk * Ck64 + ck) * KT
        M = tl.load(kt_ptr + k_base + lag.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        s_c = tl.load(st_ptr + c).to(tl.float32)
        diag = (ot[:, None] == it[None, :]) & (ot[:, None] < T)
        M = tl.where(diag, M + s_c, M)
        M_T = tl.trans(M)

        x_base = (b * T64 * C64 + c) * S64
        y_base = pid_bc * T64 * S64
        ot64 = ot[:, None].to(tl.int64)
        x_row_ptrs = x_ptr + x_base + ot64 * CS64
        dx_row_ptrs = dx_ptr + x_base + ot64 * CS64
        y_row_ptrs = dy_ptr + y_base + ot64 * S64
        t_valid = ot[:, None] < T
        dM_acc = tl.zeros((T_PAD, T_PAD), dtype=tl.float32)
        for s0 in range(0, S, BLOCK_S):
            s_offs = (tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64))[None, :]
            sm = t_valid & (s_offs < S64)
            x_tile = tl.load(x_row_ptrs + s_offs, mask=sm, other=0.0).to(tl.float32)
            dy_tile = tl.load(y_row_ptrs + s_offs, mask=sm, other=0.0).to(tl.float32)
            dx_tile = tl.dot(M_T, dy_tile, input_precision=PREC)
            tl.store(dx_row_ptrs + s_offs, dx_tile, mask=sm)
            dM_acc += tl.dot(dy_tile, tl.trans(x_tile), input_precision=PREC)

        dm_base = pid_bc * (T64 * T64)
        dm_mask = t_valid & (it[None, :] < T)
        tl.store(dM_out_ptr + dm_base + ot64 * T64 + it[None, :].to(tl.int64), dM_acc, mask=dm_mask)


# =============================================================================
# 4. Owned CUDA 2D Fused FFT-Conv Custom Ops (Train, Eval, Compile & CPU-Safe)
# =============================================================================

_NVSUBQ_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")


def _owned_fft2d_ref_fwd(
    x: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    fft_size: int,
    is_btchw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 torch.fft reference used as CPU/fallback inside owned custom ops."""
    if is_btchw:
        B, T, C, H, W = x.shape
    else:
        B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = kern_hw.shape
    if x.numel() == 0:
        kf_empty = torch.zeros((Bk * C_k, int(fft_size) // 2 + 2, int(fft_size), 2), device=x.device, dtype=torch.float32)
        return torch.empty_like(x), kf_empty
    gs = C // C_k
    xf = x.float()
    k_circ = torch.zeros((Bk, C_k, fft_size, fft_size), device=x.device, dtype=torch.float32)
    uh = (torch.arange(KH, device=x.device) - int(crop_h)) % int(fft_size)
    uw = (torch.arange(KW, device=x.device) - int(crop_w)) % int(fft_size)
    k_circ[:, :, uh[:, None], uw[None, :]] = kern_hw.float()
    Kf_c = torch.fft.rfft2(k_circ, s=(int(fft_size), int(fft_size)), dim=(-2, -1))  # [Bk, C_k, N, N/2+1]
    Kf_exp = Kf_c if gs == 1 else Kf_c.repeat_interleave(gs, dim=1)
    Xf = torch.fft.rfft2(xf, s=(int(fft_size), int(fft_size)), dim=(-2, -1))
    if is_btchw:
        Yf = Xf * Kf_exp.unsqueeze(1)
        sc_view = shortcut.float().view(1, 1, C, 1, 1) if shortcut.numel() > 0 else None
    else:
        Yf = Xf * Kf_exp.unsqueeze(2)
        sc_view = shortcut.float().view(1, C, 1, 1, 1) if shortcut.numel() > 0 else None
    y = torch.fft.irfft2(Yf, s=(int(fft_size), int(fft_size)), dim=(-2, -1))[..., :H, :W]
    if sc_view is not None:
        y = y + xf * sc_view
    # Pack Kf in [Bk*C_k, N/2+2, N, 2] float32 layout matching CUDA build_kf (last slot reserved for inv_sk)
    kf_packed = torch.zeros((Bk * C_k, int(fft_size) // 2 + 2, int(fft_size), 2), device=x.device, dtype=torch.float32)
    kf_packed[:, : int(fft_size) // 2 + 1] = torch.view_as_real(
        Kf_c.reshape(Bk * C_k, int(fft_size), int(fft_size) // 2 + 1).transpose(1, 2).contiguous()
    )
    return y.to(dtype=x.dtype).contiguous(), kf_packed


def _owned_fft2d_ref_bwd(
    x: torch.Tensor,
    dy: torch.Tensor,
    kf_packed: torch.Tensor,
    shortcut: torch.Tensor,
    fft_size: int,
    bk: int,
    c_k: int,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    is_btchw: bool,
    k_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_btchw:
        B, T, C, H, W = x.shape
    else:
        B, C, T, H, W = x.shape
    add_sc = shortcut.numel() > 0
    if x.numel() == 0:
        dx = torch.empty_like(x)
        dk = torch.zeros((int(bk), int(c_k), int(kh), int(kw)), device=x.device, dtype=k_dtype)
        dsc = torch.zeros_like(shortcut) if add_sc else torch.empty((0,), device=shortcut.device, dtype=shortcut.dtype)
        return dx, dk, dsc
    gs = C // c_k
    xf = x.float()
    dyf = dy.float()
    Kf_c = torch.view_as_complex(kf_packed[:, : int(fft_size) // 2 + 1].contiguous()).transpose(1, 2).reshape(bk, c_k, int(fft_size), int(fft_size) // 2 + 1)
    Kf_exp = Kf_c if gs == 1 else Kf_c.repeat_interleave(gs, dim=1)
    Xf = torch.fft.rfft2(xf, s=(int(fft_size), int(fft_size)), dim=(-2, -1))
    Gf = torch.fft.rfft2(dyf, s=(int(fft_size), int(fft_size)), dim=(-2, -1))
    if is_btchw:
        dXf = Gf * Kf_exp.conj().unsqueeze(1)
        sc_view = shortcut.float().view(1, 1, C, 1, 1) if add_sc else None
        dsc = (dyf * xf).sum(dim=(0, 1, 3, 4)).to(dtype=shortcut.dtype).contiguous() if add_sc else torch.empty((0,), device=shortcut.device, dtype=shortcut.dtype)
        prod = Gf * Xf.conj()  # [B, T, C, N, N/2+1]
        if bk == 1:
            dKf = prod.reshape(B, T, c_k, gs, int(fft_size), int(fft_size) // 2 + 1).sum(dim=(0, 1, 3)).unsqueeze(0)
        else:
            dKf = prod.reshape(B, T, c_k, gs, int(fft_size), int(fft_size) // 2 + 1).sum(dim=(1, 3))
    else:
        dXf = Gf * Kf_exp.conj().unsqueeze(2)
        sc_view = shortcut.float().view(1, C, 1, 1, 1) if add_sc else None
        dsc = (dyf * xf).sum(dim=(0, 2, 3, 4)).to(dtype=shortcut.dtype).contiguous() if add_sc else torch.empty((0,), device=shortcut.device, dtype=shortcut.dtype)
        prod = Gf * Xf.conj()  # [B, C, T, N, N/2+1]
        if bk == 1:
            dKf = prod.reshape(B, c_k, gs, T, int(fft_size), int(fft_size) // 2 + 1).sum(dim=(0, 2, 3)).unsqueeze(0)
        else:
            dKf = prod.reshape(B, c_k, gs, T, int(fft_size), int(fft_size) // 2 + 1).sum(dim=(2, 3))
    dx = torch.fft.irfft2(dXf, s=(int(fft_size), int(fft_size)), dim=(-2, -1))[..., :H, :W]
    if sc_view is not None:
        dx = dx + dyf * sc_view
    dk_circ = torch.fft.irfft2(dKf, s=(int(fft_size), int(fft_size)), dim=(-2, -1))
    uh = (torch.arange(int(kh), device=x.device) - int(crop_h)) % int(fft_size)
    uw = (torch.arange(int(kw), device=x.device) - int(crop_w)) % int(fft_size)
    dk = dk_circ[:, :, uh[:, None], uw[None, :]].to(dtype=k_dtype).contiguous()
    return dx.to(dtype=x.dtype).contiguous(), dk, dsc


@torch.library.custom_op("second_opt::hyena_owned_fft2d_train_fwd_v2", mutates_args=())
def _hyena_owned_fft2d_train_fwd_op(
    x: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    fft_size: int,
    is_btchw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.is_cuda and has_owned_fft2d_ops() and _OWNED_FFT2D_EXT is not None:
        Bk, C_k = int(kern_hw.shape[0]), int(kern_hw.shape[1])
        kf = _OWNED_FFT2D_EXT.build_kf(kern_hw, int(crop_h), int(crop_w), int(fft_size))
        y = _OWNED_FFT2D_EXT.fwd(x.contiguous(), kf, shortcut, int(fft_size), Bk, C_k, bool(is_btchw))
        return y, kf
    return _owned_fft2d_ref_fwd(x, kern_hw, shortcut, int(crop_h), int(crop_w), int(fft_size), bool(is_btchw))


@_hyena_owned_fft2d_train_fwd_op.register_fake
def _hyena_owned_fft2d_train_fwd_fake(
    x: torch.Tensor,
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    fft_size: int,
    is_btchw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    Bk, C_k = int(kern_hw.shape[0]), int(kern_hw.shape[1])
    kf = torch.empty((Bk * C_k, int(fft_size) // 2 + 2, int(fft_size), 2), device=x.device, dtype=torch.float32)
    return torch.empty_like(x), kf


@torch.library.custom_op("second_opt::hyena_owned_fft2d_bwd_v2", mutates_args=())
def _hyena_owned_fft2d_bwd_op(
    x: torch.Tensor,
    dy: torch.Tensor,
    kf: torch.Tensor,
    shortcut: torch.Tensor,
    fft_size: int,
    bk: int,
    c_k: int,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    is_btchw: bool,
    k_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k_dtype = _CODE_TO_DTYPE[int(k_dtype_code)]
    if x.is_cuda and has_owned_fft2d_ops() and _OWNED_FFT2D_EXT is not None:
        dx, dk, dsc = _OWNED_FFT2D_EXT.bwd(
            x.contiguous(), dy.contiguous(), kf.contiguous(), shortcut,
            int(fft_size), int(bk), int(c_k), int(kh), int(kw), int(crop_h), int(crop_w), bool(is_btchw),
        )
        if dk.dtype != k_dtype:
            dk = dk.to(dtype=k_dtype)
        return dx, dk, dsc
    return _owned_fft2d_ref_bwd(
        x, dy, kf, shortcut, int(fft_size), int(bk), int(c_k), int(kh), int(kw),
        int(crop_h), int(crop_w), bool(is_btchw), k_dtype,
    )


@_hyena_owned_fft2d_bwd_op.register_fake
def _hyena_owned_fft2d_bwd_fake(
    x: torch.Tensor,
    dy: torch.Tensor,
    kf: torch.Tensor,
    shortcut: torch.Tensor,
    fft_size: int,
    bk: int,
    c_k: int,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    is_btchw: bool,
    k_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k_dtype = _CODE_TO_DTYPE[int(k_dtype_code)]
    dx = torch.empty_like(x)
    dk = torch.empty((int(bk), int(c_k), int(kh), int(kw)), device=x.device, dtype=k_dtype)
    dsc = torch.empty_like(shortcut)
    return dx, dk, dsc


def _owned_fft2d_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]) -> None:
    x, kern_hw, shortcut, crop_h, crop_w, fft_size, is_btchw = inputs
    _y, kf = output
    ctx.save_for_backward(x, kf, shortcut)
    ctx.meta = (
        int(fft_size),
        int(kern_hw.shape[0]),
        int(kern_hw.shape[1]),
        int(kern_hw.shape[2]),
        int(kern_hw.shape[3]),
        int(crop_h),
        int(crop_w),
        bool(is_btchw),
        _DTYPE_TO_CODE[kern_hw.dtype],
    )


def _owned_fft2d_bwd_dispatch(ctx: Any, dy: torch.Tensor | None, _dkf: torch.Tensor | None):
    if dy is None:
        return (None,) * 7
    x, kf, shortcut = ctx.saved_tensors
    fft_size, bk, c_k, kh, kw, crop_h, crop_w, is_btchw, k_dtype_code = ctx.meta
    dx, dk, dsc = _hyena_owned_fft2d_bwd_op(
        x, dy, kf, shortcut, fft_size, bk, c_k, kh, kw, crop_h, crop_w, is_btchw, k_dtype_code,
    )
    return (
        dx if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        dsc if ctx.needs_input_grad[2] else None,
        None,
        None,
        None,
        None,
    )


_hyena_owned_fft2d_train_fwd_op.register_autograd(_owned_fft2d_bwd_dispatch, setup_context=_owned_fft2d_setup_ctx)


@torch.library.custom_op("second_opt::hyena_owned_fft2d_eval_fwd_v2", mutates_args=())
def _hyena_owned_fft2d_eval_fwd_op(
    x: torch.Tensor,
    kf: torch.Tensor,
    shortcut: torch.Tensor,
    fft_size: int,
    bk: int,
    c_k: int,
    is_btchw: bool,
) -> torch.Tensor:
    if x.is_cuda and has_owned_fft2d_ops() and _OWNED_FFT2D_EXT is not None:
        return _OWNED_FFT2D_EXT.fwd(
            x.contiguous(), kf.contiguous(), shortcut, int(fft_size), int(bk), int(c_k), bool(is_btchw)
        )
    if x.numel() == 0:
        return torch.empty_like(x)
    if is_btchw:
        B, T, C, H, W = x.shape
    else:
        B, C, T, H, W = x.shape
    gs = C // int(c_k)
    xf = x.float()
    Kf_c = torch.view_as_complex(kf[:, : int(fft_size) // 2 + 1].contiguous()).transpose(1, 2).reshape(int(bk), int(c_k), int(fft_size), int(fft_size) // 2 + 1)
    Kf_exp = Kf_c if gs == 1 else Kf_c.repeat_interleave(gs, dim=1)
    Xf = torch.fft.rfft2(xf, s=(int(fft_size), int(fft_size)), dim=(-2, -1))
    Yf = Xf * (Kf_exp.unsqueeze(1) if is_btchw else Kf_exp.unsqueeze(2))
    y = torch.fft.irfft2(Yf, s=(int(fft_size), int(fft_size)), dim=(-2, -1))[..., :H, :W]
    if shortcut.numel() > 0:
        sc_view = shortcut.float().view(1, 1, C, 1, 1) if is_btchw else shortcut.float().view(1, C, 1, 1, 1)
        y = y + xf * sc_view
    return y.to(dtype=x.dtype).contiguous()


@_hyena_owned_fft2d_eval_fwd_op.register_fake
def _hyena_owned_fft2d_eval_fwd_fake(
    x: torch.Tensor,
    kf: torch.Tensor,
    shortcut: torch.Tensor,
    fft_size: int,
    bk: int,
    c_k: int,
    is_btchw: bool,
) -> torch.Tensor:
    return torch.empty_like(x)


def _owned_fft2d_train_fwd_ac(x, kern_hw, shortcut, crop_h, crop_w, fft_size, is_btchw):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_owned_fft2d_train_fwd_op(cast(x, dt), kern_hw, shortcut, crop_h, crop_w, fft_size, is_btchw)


def _owned_fft2d_bwd_ac(x, dy, kf, shortcut, fft_size, bk, c_k, kh, kw, crop_h, crop_w, is_btchw, k_dtype_code):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_owned_fft2d_bwd_op(
            x, dy, kf, shortcut, fft_size, bk, c_k, kh, kw, crop_h, crop_w, is_btchw, k_dtype_code
        )


def _owned_fft2d_eval_fwd_ac(x, kf, shortcut, fft_size, bk, c_k, is_btchw):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_owned_fft2d_eval_fwd_op(cast(x, dt), kf, shortcut, fft_size, bk, c_k, is_btchw)


_NVSUBQ_AUTOCAST_LIB.impl("hyena_owned_fft2d_train_fwd_v2", _owned_fft2d_train_fwd_ac, "AutocastCUDA")
_NVSUBQ_AUTOCAST_LIB.impl("hyena_owned_fft2d_bwd_v2", _owned_fft2d_bwd_ac, "AutocastCUDA")
_NVSUBQ_AUTOCAST_LIB.impl("hyena_owned_fft2d_eval_fwd_v2", _owned_fft2d_eval_fwd_ac, "AutocastCUDA")


def nvsubq_fused_fftconv2d_btchw(
    z_btchw: torch.Tensor,          # [B, T, C, H, W] (BF16/FP16)
    kern_hw: torch.Tensor,          # [Bk, C_k, KH, KW]
    shortcut: torch.Tensor,         # [C]
    crop_h: int,
    crop_w: int,
    fft_size: int,
) -> torch.Tensor:
    """Owned zero-transpose CUDA 2D spatial FFT-conv + FP32 shortcut on ``[B, T, C, H, W]``."""
    y, _kf = _hyena_owned_fft2d_train_fwd_op(
        z_btchw, kern_hw, shortcut, int(crop_h), int(crop_w), int(fft_size), True
    )
    return y


def nvsubq_build_eval_kf(
    kern_hw: torch.Tensor,          # [Bk, C_k, KH, KW]
    shortcut: torch.Tensor,         # [C]
    crop_h: int,
    crop_w: int,
    fft_size: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """Precompute compact grouped frequency-domain filter bundle for 1-launch eval caching."""
    del out_dtype  # Kf is stored in exact packed FP16x2/FP32 format independent of input BF16/FP16
    Bk, C_k, KH, KW = int(kern_hw.shape[0]), int(kern_hw.shape[1]), int(kern_hw.shape[2]), int(kern_hw.shape[3])
    sc_f32 = shortcut.float().contiguous()
    if kern_hw.is_cuda and has_owned_fft2d_ops() and _OWNED_FFT2D_EXT is not None:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            kf = _OWNED_FFT2D_EXT.build_kf(kern_hw, int(crop_h), int(crop_w), int(fft_size)).contiguous()
            return (kf, sc_f32, int(fft_size), Bk, C_k)
    with torch.no_grad():
        k_circ = torch.zeros((Bk, C_k, int(fft_size), int(fft_size)), device=kern_hw.device, dtype=torch.float32)
        uh = (torch.arange(KH, device=kern_hw.device) - int(crop_h)) % int(fft_size)
        uw = (torch.arange(KW, device=kern_hw.device) - int(crop_w)) % int(fft_size)
        k_circ[:, :, uh[:, None], uw[None, :]] = kern_hw.float()
        Kf_c = torch.fft.rfft2(k_circ, s=(int(fft_size), int(fft_size)), dim=(-2, -1))
        kf = torch.zeros((Bk * C_k, int(fft_size) // 2 + 2, int(fft_size), 2), device=kern_hw.device, dtype=torch.float32)
        kf[:, : int(fft_size) // 2 + 1] = torch.view_as_real(
            Kf_c.reshape(Bk * C_k, int(fft_size), int(fft_size) // 2 + 1).transpose(1, 2).contiguous()
        )
        return (kf, sc_f32, int(fft_size), Bk, C_k)


def nvsubq_eval_fftconv2d_btchw(
    z_btchw: torch.Tensor,
    kf_cached: tuple[torch.Tensor, torch.Tensor, int, int, int],
) -> torch.Tensor:
    """Execute single-launch cached owned CUDA 2D spatial FFT-conv on ``[B, T, C, H, W]``."""
    kf, sc_f32, fft_size, bk, c_k = kf_cached
    return _hyena_owned_fft2d_eval_fwd_op(z_btchw, kf, sc_f32, int(fft_size), int(bk), int(c_k), True)


# =============================================================================
# 5. Owned Pure-Triton Long-Horizon 1D-T Temporal Conv (T > 32, Bidir & Causal)
# =============================================================================


def _conv1d_t_torch_fft_ref(
    x: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    *,
    causal: bool,
    is_btchw: bool,
) -> torch.Tensor:
    """Exact FP32 built-in torch.fft 1D-T fallback (for T > 256 or CPU)."""
    x_bct = x.transpose(1, 2).contiguous() if is_btchw else x.contiguous()
    B, C, T, H, W = x_bct.shape
    if x_bct.numel() == 0:
        return torch.empty((B, C, T, H, W), device=x.device, dtype=x.dtype)
    Bk, C_k, KT = kern_t.shape
    gs = C // C_k
    xf = x_bct.float()
    kf = kern_t.float()
    if gs > 1:
        kf = kf.repeat_interleave(gs, dim=1)
    ft = _next_pow2(T + KT - 1)
    Xf = torch.fft.rfft(xf, n=ft, dim=2)
    Kf = torch.fft.rfft(kf, n=ft, dim=2)
    y_full = torch.fft.irfft(Xf * Kf.unsqueeze(-1).unsqueeze(-1), n=ft, dim=2)
    crop = 0 if causal else (T - 1)
    y = y_full[:, :, crop : crop + T] + xf * shortcut_t.float().view(1, C, 1, 1, 1)
    return y.to(dtype=x.dtype).contiguous()


def _conv1d_t_torch_fft_bwd_ref(
    x: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    dy: torch.Tensor,
    *,
    causal: bool,
    is_btchw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytical FP32 built-in torch.fft 1D-T backward (zero nested autograd inside custom_op)."""
    x_bct = x.transpose(1, 2).contiguous() if is_btchw else x.contiguous()
    B, C, T, H, W = x_bct.shape
    if x_bct.numel() == 0:
        return torch.empty_like(x), torch.zeros_like(kern_t), torch.zeros_like(shortcut_t)
    Bk, C_k, KT = kern_t.shape
    gs = C // C_k
    xf = x_bct.float()
    dyf = dy.float()
    kf = kern_t.float()
    kf_exp = kf if gs == 1 else kf.repeat_interleave(gs, dim=1)
    crop = 0 if causal else (T - 1)
    ft = _next_pow2(T + KT - 1)

    # Pad dy into full-conv coordinates [crop : crop + T]
    dy_pad = torch.zeros((B, C, ft, H, W), device=x.device, dtype=torch.float32)
    dy_pad[:, :, crop : crop + T] = dyf
    DYf = torch.fft.rfft(dy_pad, n=ft, dim=2)
    Xf = torch.fft.rfft(xf, n=ft, dim=2)
    Kf = torch.fft.rfft(kf_exp, n=ft, dim=2)

    dx_bct = torch.fft.irfft(DYf * Kf.conj().unsqueeze(-1).unsqueeze(-1), n=ft, dim=2)[:, :, :T]
    dx_bct = dx_bct + dyf * shortcut_t.float().view(1, C, 1, 1, 1)
    dx = (dx_bct.transpose(1, 2) if is_btchw else dx_bct).to(dtype=x.dtype).contiguous()

    dKf_full = (DYf * Xf.conj()).sum(dim=(-2, -1))  # [B, C, ft//2+1]
    if Bk == 1:
        dKf_grp = dKf_full.reshape(B, C_k, gs, -1).sum(dim=(0, 2)).unsqueeze(0)
    else:
        dKf_grp = dKf_full.reshape(B, C_k, gs, -1).sum(dim=2)
    dkt = torch.fft.irfft(dKf_grp, n=ft, dim=-1)[:, :, :KT].to(dtype=kern_t.dtype).contiguous()
    dst = (dyf * xf).sum(dim=(0, 2, 3, 4)).to(dtype=shortcut_t.dtype).contiguous()
    return dx, dkt, dst


@torch.library.custom_op("second_opt::hyena_owned_conv1d_t_long_fwd_v1", mutates_args=())
def _hyena_owned_conv1d_t_long_fwd_op(
    x: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    causal: bool,
    allow_reduced_precision: bool,
    is_btchw: bool,
) -> torch.Tensor:
    if is_btchw:
        B, T, C, H, W = x.shape
    else:
        B, C, T, H, W = x.shape
    if not (_HAS_TRITON and x.is_cuda and T <= _OWNED_CONV1D_T_TILED_MAX_T):
        return _conv1d_t_torch_fft_ref(x, kern_t, shortcut_t, causal=bool(causal), is_btchw=bool(is_btchw))
    S = H * W
    Bk, C_k, KT = kern_t.shape
    gs = C // C_k
    crop_t = 0 if causal else (T - 1)
    film_batched = Bk > 1
    use_bf16 = bool(allow_reduced_precision) and x.dtype in (torch.bfloat16, torch.float16)
    prec = "ieee" if ((not allow_reduced_precision) or x.dtype == torch.float32) else "tf32"

    if use_bf16:
        BLOCK_T = 64
        BLOCK_S = 128 if (S >= 128 and S % 16 == 0) else (64 if S >= 64 else 32)
    else:
        BLOCK_T = 32
        BLOCK_S = 32
    y = torch.empty((B, C, T, H, W), device=x.device, dtype=x.dtype)
    if x.numel() == 0:
        return y
    grid = (B * C, triton.cdiv(T, BLOCK_T), triton.cdiv(S, BLOCK_S))
    fwd_kwargs = {"num_warps": 4}
    if use_bf16 and (S % 16 != 0):
        fwd_kwargs["num_stages"] = 1
    ck = _owned_conv1d_t_tiled_fwd_kernel[grid](
        x.contiguous(), kern_t.contiguous(), shortcut_t.contiguous(), y,
        B, C, C_k, T, S, KT, crop_t,
        GROUP_SIZE=gs, FILM_BATCHED=film_batched, IS_BTCHW=bool(is_btchw),
        CAUSAL=bool(causal), BLOCK_T=BLOCK_T, BLOCK_S=BLOCK_S,
        USE_BF16_DOT=use_bf16, PREC=prec, **fwd_kwargs,
    )
    _record_nvsubq_kernel("owned_conv1d_t_tiled_fwd", ck)
    return y


@_hyena_owned_conv1d_t_long_fwd_op.register_fake
def _hyena_owned_conv1d_t_long_fwd_fake(
    x: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    causal: bool,
    allow_reduced_precision: bool,
    is_btchw: bool,
) -> torch.Tensor:
    if is_btchw:
        B, T, C, H, W = x.shape
    else:
        B, C, T, H, W = x.shape
    return torch.empty((B, C, T, H, W), device=x.device, dtype=x.dtype)


@torch.library.custom_op("second_opt::hyena_owned_conv1d_t_long_bwd_v1", mutates_args=())
def _hyena_owned_conv1d_t_long_bwd_op(
    x: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    dy: torch.Tensor,
    causal: bool,
    allow_reduced_precision: bool,
    is_btchw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_btchw:
        B, T, C, H, W = x.shape
    else:
        B, C, T, H, W = x.shape
    if not (_HAS_TRITON and x.is_cuda and T <= _OWNED_CONV1D_T_TILED_MAX_T):
        return _conv1d_t_torch_fft_bwd_ref(
            x, kern_t, shortcut_t, dy, causal=bool(causal), is_btchw=bool(is_btchw)
        )
    S = H * W
    Bk, C_k, KT = kern_t.shape
    BkCk = Bk * C_k
    gs = C // C_k
    crop_t = 0 if causal else (T - 1)
    film_batched = Bk > 1
    use_bf16 = bool(allow_reduced_precision) and x.dtype in (torch.bfloat16, torch.float16)
    prec = "ieee" if ((not allow_reduced_precision) or x.dtype == torch.float32) else "tf32"

    if x.numel() == 0:
        return torch.empty_like(x), torch.zeros_like(kern_t), torch.zeros_like(shortcut_t)

    if use_bf16:
        BLOCK_T = 64
        BLOCK_S = 128 if (S >= 128 and S % 16 == 0) else (64 if S >= 64 else 32)
    else:
        BLOCK_T = 32
        BLOCK_S = 32
    n_t = triton.cdiv(T, BLOCK_T)
    n_s = triton.cdiv(S, BLOCK_S)

    xc = x.contiguous()
    dyc = dy.to(dtype=xc.dtype).contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()

    nw_bwd = 4 if use_bf16 else 8
    dx = torch.empty_like(xc)
    ds_part = torch.empty((B, C, n_t * n_s), device=x.device, dtype=torch.float32)
    dx_ds_extra = {"num_stages": 1} if (use_bf16 and S % 16 != 0) else {}
    ck1 = _owned_conv1d_t_tiled_bwd_dx_ds_kernel[(B * C, n_t, n_s)](
        xc, dyc, ktc, stc, dx, ds_part,
        B, C, C_k, T, S, KT, crop_t, n_s,
        GROUP_SIZE=gs, FILM_BATCHED=film_batched, IS_BTCHW=bool(is_btchw),
        CAUSAL=bool(causal), BLOCK_T=BLOCK_T, BLOCK_S=BLOCK_S,
        USE_BF16_DOT=use_bf16, PREC=prec, num_warps=8, **dx_ds_extra,
    )
    _record_nvsubq_kernel("owned_conv1d_t_tiled_bwd_dx_ds", ck1)
    dst = ds_part.sum(dim=(0, 2)).to(dtype=shortcut_t.dtype).contiguous()

    n_g_splits = max(1, min(gs, 4 if (n_t * n_t * BkCk) < 2048 else 2))
    dM_part = torch.zeros((n_g_splits, BkCk, T, T), device=x.device, dtype=torch.float32)
    dm_extra = {"maxnreg": 128} if not use_bf16 else {}
    ck2 = _owned_conv1d_t_tiled_bwd_dM_ck_kernel[(BkCk, n_g_splits, n_t * n_t)](
        xc, dyc, dM_part,
        B, C, C_k, T, S, n_g_splits,
        GROUP_SIZE=gs, FILM_BATCHED=film_batched, IS_BTCHW=bool(is_btchw),
        CAUSAL=bool(causal), BLOCK_T=BLOCK_T, BLOCK_S=BLOCK_S,
        USE_BF16_DOT=use_bf16, PREC=prec, num_warps=nw_bwd, **dm_extra,
    )
    _record_nvsubq_kernel("owned_conv1d_t_tiled_bwd_dM_ck", ck2)

    dkt = torch.empty((Bk, C_k, KT), device=x.device, dtype=kern_t.dtype)
    ck3 = _owned_dM_part_to_dkt_kernel[(BkCk, KT)](
        dM_part, dkt, BkCk, T, KT, crop_t, n_g_splits, BLOCK_T=64, num_warps=2,
    )
    _record_nvsubq_kernel("owned_dM_part_to_dkt", ck3)
    return dx, dkt, dst


@_hyena_owned_conv1d_t_long_bwd_op.register_fake
def _hyena_owned_conv1d_t_long_bwd_fake(
    x: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    dy: torch.Tensor,
    causal: bool,
    allow_reduced_precision: bool,
    is_btchw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(kern_t), torch.empty_like(shortcut_t)


def _owned_conv1d_t_long_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    x, kern_t, shortcut_t, causal, allow_reduced_precision, is_btchw = inputs
    ctx.save_for_backward(x, kern_t, shortcut_t)
    ctx.meta = (bool(causal), bool(allow_reduced_precision), bool(is_btchw))


def _owned_conv1d_t_long_bwd_dispatch(ctx: Any, dy: torch.Tensor | None):
    if dy is None:
        return (None,) * 6
    x, kern_t, shortcut_t = ctx.saved_tensors
    causal, allow_reduced_precision, is_btchw = ctx.meta
    dx, dkt, dst = _hyena_owned_conv1d_t_long_bwd_op(
        x, kern_t, shortcut_t, dy, causal, allow_reduced_precision, is_btchw
    )
    return (
        dx if ctx.needs_input_grad[0] else None,
        dkt if ctx.needs_input_grad[1] else None,
        dst if ctx.needs_input_grad[2] else None,
        None,
        None,
        None,
    )


_hyena_owned_conv1d_t_long_fwd_op.register_autograd(
    _owned_conv1d_t_long_bwd_dispatch, setup_context=_owned_conv1d_t_long_setup_ctx
)


def _owned_conv1d_t_long_fwd_ac(x, kern_t, shortcut_t, causal, allow_reduced_precision, is_btchw):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_owned_conv1d_t_long_fwd_op(
            cast(x, dt), kern_t, shortcut_t, causal, allow_reduced_precision, is_btchw
        )


def _owned_conv1d_t_long_bwd_ac(x, kern_t, shortcut_t, dy, causal, allow_reduced_precision, is_btchw):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_owned_conv1d_t_long_bwd_op(
            x, kern_t, shortcut_t, dy, causal, allow_reduced_precision, is_btchw
        )


_NVSUBQ_AUTOCAST_LIB.impl("hyena_owned_conv1d_t_long_fwd_v1", _owned_conv1d_t_long_fwd_ac, "AutocastCUDA")
_NVSUBQ_AUTOCAST_LIB.impl("hyena_owned_conv1d_t_long_bwd_v1", _owned_conv1d_t_long_bwd_ac, "AutocastCUDA")


def nvsubq_conv1d_t_long(
    x: torch.Tensor,                # [B, C, T, H, W] if not is_btchw else [B, T, C, H, W]
    kern_t: torch.Tensor,           # [Bk, C_k, KT]
    shortcut_t: torch.Tensor,       # [C]
    *,
    causal: bool,
    allow_reduced_precision: bool = True,
    is_btchw: bool = False,
) -> torch.Tensor:
    """Owned Pure-Triton tiled Tensor-Core 1D-T conv + shortcut for ``T > 32`` returning ``[B, C, T, H, W]``.

    - ``32 < T <= 256`` (CUDA + Triton): runs native ``C_k``-grouped tiled Toeplitz GEMM with
      lower-triangular causal skipping and deterministic split-group backward (``1.36x–8.93x``
      faster than closed-source ``subquadratic_ops_torch``; respects ``allow_reduced_precision=False``
      via IEEE FP32 accumulation).
    - ``T > 256`` (or CPU): runs exact built-in ``torch.fft.rfft/irfft`` (zero external deps).
    """
    return _hyena_owned_conv1d_t_long_fwd_op(
        x, kern_t, shortcut_t, bool(causal), bool(allow_reduced_precision), bool(is_btchw)
    )


# =============================================================================
# 6. Zero-Transpose BTCHW Seam 1 & Seam 2 Launchers, Custom Ops & Wrappers
# =============================================================================

_Q3_CACHE: dict[str, Any] | None = None


def _get_q3_shared() -> dict[str, Any]:
    """Lazily fetch shared Q3 kernels/helpers from ``hyena_nd`` (avoids circular import)."""
    global _Q3_CACHE
    if _Q3_CACHE is None:
        from second_opt.vos import hyena_nd as hnd

        _Q3_CACHE = {
            "record": hnd._q3_record_kernel,
            "dot_prec": hnd._q3_dot_prec_for_dtype,
            "cast_ac": hnd._q3_cast_cuda_ac,
            "pre_ref_fwd": hnd._q3_pre_fft_ref_fwd,
            "pre_ref_bwd": hnd._q3_pre_fft_ref_bwd,
            "post_ref_fwd": hnd._q3_post_fft_ref_fwd,
            "post_ref_bwd": hnd._q3_post_fft_ref_bwd,
            "dw2d_3stream": getattr(hnd, "_q3_dw2d_qkv_3stream_conv_kernel", None),
            "dw2d_dw": getattr(hnd, "_q3_dw2d_qkv_dw_nobarrier_kernel", None),
            "dw1d_v_fwd": getattr(hnd, "_q3_dw1d_v_fwd_kernel", None),
            "dw1d_v_bwd": getattr(hnd, "_q3_dw1d_v_bwd_fused_kernel", None),
            "in_norm_bhl": getattr(hnd, "_q3_in_norm_bhl_inplace_kernel", None),
            "crms_bhl": getattr(hnd, "_q3_crms_bhl_kernel", None),
            "outer_gate_fwd": getattr(hnd, "_q3_outer_gate_1pass_fwd_kernel", None),
            "outer_gate_bwd": getattr(hnd, "_q3_outer_gate_1pass_bwd_kernel", None),
            "rms_scale_blh": getattr(hnd, "_q3_rms_scale_blh_inplace_kernel", None),
            "crms_blh": getattr(hnd, "_q3_crms_blh_kernel", None),
            "dM_to_dst": getattr(hnd, "_q3_dM_to_dst_kernel", None),
            "dM_to_dkt": getattr(hnd, "_q3_dM_to_dkt_kernel", None),
            "rms_mxfp8": getattr(hnd, "_q3_rms_scale_mxfp8_quant_128x128_kernel", None),
            "quant_mxfp8": hnd.quantize_mxfp8_swizzled,
            "mxfp8_mm_v2": hnd._hyena_mxfp8_mm_v2,
            "pad_up": hnd._pad_up,
            "ceil_div": hnd._ceil_div,
            "fp8_max": hnd.FP8_E4M3_MAX,
        }
    return _Q3_CACHE


def _q3_pre_fft_btchw_fwd_impl(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q3 = _get_q3_shared()
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        z_bhl, v_blh, inv_ql2, rstd = q3["pre_ref_fwd"](
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal
        )
        return z_bhl.transpose(1, 2).contiguous(), v_blh, inv_ql2, rstd

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    out_dtype = q_proj.dtype
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()

    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)

    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs,
        BT, H, W, C, nw_2d, SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )

    z_btchw = torch.empty((B, T, C, H, W), device=qc.device, dtype=out_dtype)
    v_blh = torch.empty((B, T, H, W, C), device=qc.device, dtype=out_dtype)
    inv_ql2 = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    rstd = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)

    BS_QK, BC_QK = 32, 64
    n_c_qk = triton.cdiv(C, BC_QK)
    nc_pad = max(16, triton.next_power_of_2(n_c_qk))
    ql2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)
    u2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)

    nw_qkf = 2 if (S % 16 == 0 and C % 16 == 0 and qc.dtype in (torch.bfloat16, torch.float16)) else 4
    c_qk = _nvsubq_dw1d_qk_unnorm_btcs_fwd_kernel[(BT, n_c_qk, triton.cdiv(S, BS_QK))](
        qs.view(B, T, S, C), ks.view(B, T, S, C), wt_3_3_c,
        z_btchw.view(BT, C, S), ql2_part, u2_part,
        T, S, C, n_c_qk, T_SHIFT=t_shift, BLOCK_S=BS_QK, BLOCK_C=BC_QK, num_warps=nw_qkf,
    )
    _record_nvsubq_kernel("nvsubq_s1_dw1d_qk_btcs_fwd", c_qk)
    q3["record"]("nvsubq_s1_dw1d_qk_btcs_fwd", c_qk)
    del qs, ks

    BS_V, BC_V = 32, 128 if C >= 128 else 64
    q3["dw1d_v_fwd"][(triton.cdiv(S, BS_V), triton.cdiv(C, BC_V), BT)](
        vs.view(B, T, S, C), wt_3_3_c[2], v_blh.view(B, T, S, C),
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BS_V, BLOCK_C=BC_V, num_warps=2,
    )
    del vs

    # Reuse _q3_in_norm_bhl_inplace_kernel directly with B'=BT, N'=S (exact [BT, C, S] match!)
    q3["in_norm_bhl"][(triton.cdiv(S, 32), BT)](
        z_btchw.view(BT, C, S), ql2_part.view(BT, S, n_c_qk), u2_part.view(BT, S, n_c_qk),
        inwc, inv_ql2.view(BT, S), rstd.view(BT, S),
        C, S, n_c_qk, NC_PAD=nc_pad, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2,
    )
    return z_btchw, v_blh, inv_ql2, rstd


def _q3_pre_fft_btchw_bwd_impl(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_btchw: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_btchw: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q3 = _get_q3_shared()
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return q3["pre_ref_bwd"](
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w,
            dz_btchw.transpose(1, 2).contiguous(), dv_blh, eps, causal_temporal,
        )

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    zc = z_btchw.contiguous()
    dzc = dz_btchw.contiguous()
    dvc = dv_blh.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()
    iqc = inv_ql2.contiguous()
    rsc = rstd.contiguous()

    # Step 1: exact c_rms & dot_q via existing _q3_crms_bhl_kernel with B'=BT, N'=S!
    crms = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    dotq = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    q3["crms_bhl"][(triton.cdiv(S, 32), BT)](
        zc.view(BT, C, S), dzc.view(BT, C, S),
        iqc.view(BT, S), rsc.view(BT, S),
        crms.view(BT, S), dotq.view(BT, S), C, S, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2,
    )

    # Step 2: transient recompute of (qs, ks, vs)
    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)
    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs,
        BT, H, W, C, nw_2d, SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )

    # Step 3: 1-pass QK inner_gate + dw1d_t bwd reading dz directly from [B, T, C, S]
    dqs = torch.empty_like(qc)
    dks = torch.empty_like(kc)
    dvs = torch.empty_like(vc)

    BS_QK_B, BC_QK_B = 16, 32
    n_s_b = triton.cdiv(S, BS_QK_B)
    n_c_b = triton.cdiv(C, BC_QK_B)
    dwt_qk_part = torch.empty((B * n_s_b, 2, 3, C), device=qc.device, dtype=torch.float32)
    dinw_part = torch.empty((B * n_s_b, C), device=qc.device, dtype=torch.float32)
    nw_qkb = 2 if (S % 16 == 0 and C % 16 == 0 and qc.dtype in (torch.bfloat16, torch.float16)) else 4
    c_qkb = _nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel[(n_s_b, n_c_b, B)](
        qs.view(B, T, S, C), ks.view(B, T, S, C), wt_3_3_c, inwc,
        dzc.view(B, T, C, S), iqc.view(B, N_per_b), rsc.view(B, N_per_b),
        crms.view(B, N_per_b), dotq.view(B, N_per_b),
        dqs.view(B, T, S, C), dks.view(B, T, S, C), dwt_qk_part, dinw_part,
        T, S, C, n_s_b, T_SHIFT=t_shift, BLOCK_S=BS_QK_B, BLOCK_C=BC_QK_B, num_warps=nw_qkb,
    )
    _record_nvsubq_kernel("nvsubq_s1_dw1d_qk_gate_btcs_bwd", c_qkb)
    q3["record"]("nvsubq_s1_dw1d_qk_gate_btcs_bwd", c_qkb)
    del qs, ks, crms, dotq

    # Step 4: V dw1d_t fused bwd
    BS_VB, BC_VB = 32, 64
    dwt_v_part = torch.empty((BT, 3, C), device=qc.device, dtype=torch.float32)
    q3["dw1d_v_bwd"][(triton.cdiv(C, BC_VB), BT)](
        vs.view(B, T, S, C), dvc.view(B, T, S, C), wt_3_3_c[2],
        dvs.view(B, T, S, C), dwt_v_part,
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BS_VB, BLOCK_C=BC_VB, num_warps=2,
    )
    del vs

    # Step 5: 3-stream dw2d dx + dw_2d
    dq_proj = torch.empty_like(qc)
    dk_proj = torch.empty_like(kc)
    dv_proj = torch.empty_like(vc)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        dqs, dks, dvs, w2d_3_9_c, dq_proj, dk_proj, dv_proj,
        BT, H, W, C, nw_2d, SIGN=-1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )

    BW_DW, BC_DW = 16, 64
    dw2_part = torch.empty((3, BT, 9, C), device=qc.device, dtype=torch.float32)
    q3["dw2d_dw"][(triton.cdiv(C, BC_DW), 3, 3 * BT)](
        qc, kc, vc, dqs, dks, dvs, dw2_part,
        BT, H, W, C, BLOCK_W=BW_DW, BLOCK_C=BC_DW, NS=3, num_warps=2,
    )
    del dqs, dks, dvs

    dw_2d = dw2_part.sum(dim=1).transpose(1, 2).contiguous().view_as(w_2d).to(dtype=w_2d.dtype)
    dw_t_3_3_c = torch.cat((dwt_qk_part.sum(dim=0), dwt_v_part.sum(dim=0, keepdim=True)), dim=0)
    dw_t = dw_t_3_3_c.transpose(1, 2).contiguous().view_as(w_t).to(dtype=w_t.dtype)
    d_inw = dinw_part.sum(dim=0).to(dtype=in_norm_w.dtype)
    return dq_proj, dk_proj, dv_proj, dw_2d, dw_t, d_inw


def _q3_post_fft_btchw_fwd_impl(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    q3 = _get_q3_shared()
    B, T, C, H, W = h_hw_btchw.shape
    if not (
        _HAS_TRITON
        and h_hw_btchw.is_cuda
        and T <= 32
        and h_hw_btchw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return q3["post_ref_fwd"](
            h_hw_btchw.transpose(1, 2).contiguous(), kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal
        )

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw_btchw.dtype
    C_k = kern_t.shape[1]
    G = C // C_k
    KT = kern_t.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = kern_t.shape[0] > 1
    prec = q3["dot_prec"](out_dtype)

    hc = h_hw_btchw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()

    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    bs_cap = 64 if T_PAD > 16 else 128
    BS_CT = bs_cap if S >= bs_cap else max(16, triton.next_power_of_2(max(S, 1)))
    nw_c1df = 4 if T_PAD > 16 else 2
    c_c1d = _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel[(B * C, triton.cdiv(S, BS_CT))](
        hc.view(B, T, C, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=nw_c1df,
    )
    _record_nvsubq_kernel("nvsubq_s2_conv1d_t_btcs_fwd", c_c1d)
    q3["record"]("nvsubq_s2_conv1d_t_btcs_fwd", c_c1d)

    y_blh = torch.empty((B, T, H, W, C), device=hc.device, dtype=out_dtype)
    rstd_out = torch.empty((B, T, S), device=hc.device, dtype=torch.float32)

    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    nc_pad = max(16, triton.next_power_of_2(n_c))
    ms_part = torch.empty((N_tot, n_c), device=hc.device, dtype=torch.float32)

    q3["outer_gate_fwd"][(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C),
        y_blh.view(B, N_per_b, C), ms_part,
        C, N_per_b, n_c, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=2,
    )
    del h_tot

    BC_SC = 128 if C >= 128 else 64
    q3["rms_scale_blh"][(triton.cdiv(N_tot, 16),)](
        y_blh.view(N_tot, C), ms_part, owc, rstd_out.view(N_tot),
        N_tot, C, n_c, NC_PAD=nc_pad, eps=float(eps), BLOCK_N=16, BLOCK_C=BC_SC, num_warps=2,
    )
    return y_blh, rstd_out


def _q3_post_fft_btchw_bwd_impl(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_blh: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q3 = _get_q3_shared()
    B, T, C, H, W = h_hw_btchw.shape
    if not (
        _HAS_TRITON
        and h_hw_btchw.is_cuda
        and T <= 32
        and h_hw_btchw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        dh_bhl, dkt, dst, dv, dow = q3["post_ref_bwd"](
            h_hw_btchw.transpose(1, 2).contiguous(), kern_t, shortcut_t, v_blh, out_norm_w, dy_blh, eps, causal_temporal
        )
        return dh_bhl.transpose(1, 2).contiguous(), dkt, dst, dv, dow

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw_btchw.dtype
    C_k = kern_t.shape[1]
    G = C // C_k
    KT = kern_t.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    Bk = kern_t.shape[0]
    film_batched = Bk > 1
    prec = q3["dot_prec"](out_dtype)

    hc = h_hw_btchw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()
    yc = y_blh.contiguous()
    rsc = rstd_out.contiguous()
    dyc = dy_blh.contiguous()

    # Step 1: exact c_rms directly from saved y_blh
    crms = torch.empty((N_tot,), device=hc.device, dtype=torch.float32)
    is_lowp = out_dtype in (torch.bfloat16, torch.float16)
    BC_CR = (128 if C >= 128 else 64) if is_lowp else 64
    q3["crms_blh"][(triton.cdiv(N_tot, 16),)](
        yc.view(N_tot, C), dyc.view(N_tot, C), crms,
        N_tot, C, BLOCK_N=16, BLOCK_C=BC_CR, num_warps=2,
    )

    # Step 2: recompute transient h_tot [B, C, T, S] directly from hc [B, T, C, S]
    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    bs_cap = 64 if T_PAD > 16 else 128
    BS_CT = bs_cap if S >= bs_cap else max(16, triton.next_power_of_2(max(S, 1)))
    nw_c1df = 4 if T_PAD > 16 else 2
    _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel[(B * C, triton.cdiv(S, BS_CT))](
        hc.view(B, T, C, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=nw_c1df,
    )

    # Step 3: 1-pass outer_gate bwd -> (dh_tot [B, C, T, S], dv_blh, dow_part)
    dh_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    dv_blh = torch.empty_like(vc)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    dow_part = torch.empty((B * n_n, C), device=hc.device, dtype=torch.float32)
    q3["outer_gate_bwd"][(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C), owc,
        dyc.view(B, N_per_b, C), rsc.view(B, N_per_b), crms.view(B, N_per_b),
        dh_tot.view(B, C, N_per_b), dv_blh.view(B, N_per_b, C), dow_part,
        C, N_per_b, n_n, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=4,
    )
    del h_tot, crms

    # Step 4: single-split conv1d_t bwd -> (dh_hw [B, T, C, S], dM [B*C, T, T])
    dh_hw = torch.empty_like(hc)
    dM = torch.empty((B * C, T, T), device=hc.device, dtype=torch.float32)
    BS_CT_BWD = BS_CT if is_lowp else min(BS_CT, 32 if T_PAD > 16 else 64)
    nw_c1db = 2 if (is_lowp and T_PAD <= 16) else 4
    c_c1db = _nvsubq_conv1d_t_btcs_bwd_nosp_kernel[(B * C,)](
        hc.view(B, T, C, S), dh_tot, ktc, stc, dh_hw.view(B, T, C, S), dM,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT_BWD, PREC=prec, num_warps=nw_c1db,
    )
    _record_nvsubq_kernel("nvsubq_s2_conv1d_t_btcs_bwd", c_c1db)
    q3["record"]("nvsubq_s2_conv1d_t_btcs_bwd", c_c1db)
    del dh_tot

    # Step 5: zero-atomic dM -> (dkt, dst)
    dst = torch.empty_like(stc)
    q3["dM_to_dst"][(triton.cdiv(C, 64),)](dM, dst, B, C, T=T, BLOCK_C=64, num_warps=2)

    dkt = torch.empty_like(ktc)
    g_pad = max(16, triton.next_power_of_2(G))
    q3["dM_to_dkt"][(KT, C_k, Bk)](
        dM, dkt, B, C, C_k, T=T, KT=KT, CROP_T=crop_t,
        GROUP_SIZE=G, G_PAD=g_pad, FILM_BATCHED=film_batched, num_warps=2,
    )
    del dM

    dow = dow_part.sum(dim=0).to(dtype=out_norm_w.dtype)
    return dh_hw, dkt, dst, dv_blh, dow


# ---- Custom Ops: BTCHW Seam 1 ----


@torch.library.custom_op("second_opt::hyena_q3_pre_fft_btchw_fwd_v1", mutates_args=())
def _hyena_q3_pre_fft_btchw_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _q3_pre_fft_btchw_fwd_impl(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal)


@_hyena_q3_pre_fft_btchw_fwd_op.register_fake
def _hyena_q3_pre_fft_btchw_fwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, W, C = q_proj.shape
    return (
        torch.empty((B, T, C, H, W), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H, W, C), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::hyena_q3_pre_fft_btchw_bwd_v1", mutates_args=())
def _hyena_q3_pre_fft_btchw_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_btchw: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_btchw: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _q3_pre_fft_btchw_bwd_impl(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal
    )


@_hyena_q3_pre_fft_btchw_bwd_op.register_fake
def _hyena_q3_pre_fft_btchw_bwd_fake(
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal
):
    return (
        torch.empty(q_proj.shape, device=q_proj.device, dtype=q_proj.dtype),
        torch.empty(k_proj.shape, device=k_proj.device, dtype=k_proj.dtype),
        torch.empty(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype),
        torch.empty(w_2d.shape, device=w_2d.device, dtype=w_2d.dtype),
        torch.empty(w_t.shape, device=w_t.device, dtype=w_t.dtype),
        torch.empty(in_norm_w.shape, device=in_norm_w.device, dtype=in_norm_w.dtype),
    )


def _q3_pre_fft_btchw_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal = inputs
    z_btchw, _v_blh, inv_ql2, rstd = output
    ctx.save_for_backward(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd)
    ctx.meta = (float(eps), bool(causal_temporal))


def _q3_pre_fft_btchw_bwd_dispatch(ctx: Any, dz_btchw, dv_blh, _dinv, _drstd):
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dz_arg = dz_btchw if dz_btchw is not None else torch.zeros_like(z_btchw)
    dv_arg = dv_blh if dv_blh is not None else torch.zeros(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype)
    # Run PyTorch autograd reference BEFORE entering custom_op (which strips DispatchKey.Autograd in C++)
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        q3 = _get_q3_shared()
        dq, dk, dv, dw2, dwt, dinw = q3["pre_ref_bwd"](
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w,
            dz_arg.transpose(1, 2).contiguous(), dv_arg, eps, causal_temporal,
        )
        return dq, dk, dv, dw2, dwt, dinw, None, None
    dq, dk, dv, dw2, dwt, dinw = _hyena_q3_pre_fft_btchw_bwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_arg, dv_arg, eps, causal_temporal
    )
    return dq, dk, dv, dw2, dwt, dinw, None, None


_hyena_q3_pre_fft_btchw_fwd_op.register_autograd(
    _q3_pre_fft_btchw_bwd_dispatch, setup_context=_q3_pre_fft_btchw_setup_ctx
)


def _q3_pre_btchw_fwd_ac(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_pre_fft_btchw_fwd_op(
            cast(q_proj, dt), cast(k_proj, dt), cast(v_proj, dt), w_2d, w_t, in_norm_w, eps, causal_temporal
        )


def _q3_pre_btchw_bwd_ac(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_pre_fft_btchw_bwd_op(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal
        )


_NVSUBQ_AUTOCAST_LIB.impl("hyena_q3_pre_fft_btchw_fwd_v1", _q3_pre_btchw_fwd_ac, "AutocastCUDA")
_NVSUBQ_AUTOCAST_LIB.impl("hyena_q3_pre_fft_btchw_bwd_v1", _q3_pre_btchw_bwd_ac, "AutocastCUDA")


def hyena_q3_pre_fft_btchw(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-transpose Seam 1 emitting ``z_btchw [B, T, C, H, W]`` and ``v_blh [B, T, H, W, C]``."""
    z_btchw, v_blh, _, _ = _hyena_q3_pre_fft_btchw_fwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal)
    )
    return z_btchw, v_blh


# ---- Custom Ops: BTCHW Seam 2 (Standard & Fused MXFP8 wo) ----


@torch.library.custom_op("second_opt::hyena_q3_post_fft_btchw_fwd_v1", mutates_args=())
def _hyena_q3_post_fft_btchw_fwd_op(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _q3_post_fft_btchw_fwd_impl(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal)


@_hyena_q3_post_fft_btchw_fwd_op.register_fake
def _hyena_q3_post_fft_btchw_fwd_fake(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal):
    B, T, C, H, W = h_hw_btchw.shape
    return (
        torch.empty((B, T, H, W, C), device=h_hw_btchw.device, dtype=h_hw_btchw.dtype),
        torch.empty((B, T, H * W), device=h_hw_btchw.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::hyena_q3_post_fft_btchw_bwd_v1", mutates_args=())
def _hyena_q3_post_fft_btchw_bwd_op(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_blh: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _q3_post_fft_btchw_bwd_impl(
        h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
    )


@_hyena_q3_post_fft_btchw_bwd_op.register_fake
def _hyena_q3_post_fft_btchw_bwd_fake(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal):
    return (
        torch.empty(h_hw_btchw.shape, device=h_hw_btchw.device, dtype=h_hw_btchw.dtype),
        torch.empty(kern_t.shape, device=kern_t.device, dtype=kern_t.dtype),
        torch.empty(shortcut_t.shape, device=shortcut_t.device, dtype=shortcut_t.dtype),
        torch.empty(v_blh.shape, device=v_blh.device, dtype=v_blh.dtype),
        torch.empty(out_norm_w.shape, device=out_norm_w.device, dtype=out_norm_w.dtype),
    )


def _q3_post_fft_btchw_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal = inputs
    y_blh, rstd_out = output
    ctx.save_for_backward(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out)
    ctx.meta = (float(eps), bool(causal_temporal))


def _q3_post_fft_btchw_bwd_dispatch(ctx: Any, dy_blh, _drstd):
    h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dy_arg = dy_blh if dy_blh is not None else torch.zeros_like(y_blh)
    # Run PyTorch autograd reference BEFORE entering custom_op (which strips DispatchKey.Autograd in C++)
    if not (
        _HAS_TRITON
        and h_hw_btchw.is_cuda
        and h_hw_btchw.shape[1] <= 32
        and h_hw_btchw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        q3 = _get_q3_shared()
        dh_bhl, dkt, dst, dv, dow = q3["post_ref_bwd"](
            h_hw_btchw.transpose(1, 2).contiguous(), kern_t, shortcut_t, v_blh, out_norm_w, dy_arg, eps, causal_temporal
        )
        return dh_bhl.transpose(1, 2).contiguous(), dkt, dst, dv, dow, None, None
    dh, dkt, dst, dv, dow = _hyena_q3_post_fft_btchw_bwd_op(
        h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_arg, eps, causal_temporal
    )
    return dh, dkt, dst, dv, dow, None, None


_hyena_q3_post_fft_btchw_fwd_op.register_autograd(
    _q3_post_fft_btchw_bwd_dispatch, setup_context=_q3_post_fft_btchw_setup_ctx
)


def _q3_post_btchw_fwd_ac(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_btchw_fwd_op(
            cast(h_hw_btchw, dt), cast(kern_t, dt), shortcut_t, cast(v_blh, dt), out_norm_w, eps, causal_temporal
        )


def _q3_post_btchw_bwd_ac(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_btchw_bwd_op(
            h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
        )


_NVSUBQ_AUTOCAST_LIB.impl("hyena_q3_post_fft_btchw_fwd_v1", _q3_post_btchw_fwd_ac, "AutocastCUDA")
_NVSUBQ_AUTOCAST_LIB.impl("hyena_q3_post_fft_btchw_bwd_v1", _q3_post_btchw_bwd_ac, "AutocastCUDA")


def hyena_q3_post_fft_btchw(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> torch.Tensor:
    """Zero-transpose Seam 2 reading ``h_hw_btchw [B, T, C, H, W]`` -> ``y_blh [B, T, H, W, C]``."""
    y_blh, _ = _hyena_q3_post_fft_btchw_fwd_op(
        h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, float(eps), bool(causal_temporal)
    )
    return y_blh


@torch.library.custom_op("second_opt::hyena_q3_post_fft_btchw_mxfp8_quant_v1", mutates_args=())
def _hyena_q3_post_fft_btchw_mxfp8_quant_op(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    save_y_bf16: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused BTCHW Seam 2 ``conv1d_t + outer_gate + RMSNorm -> MXFP8 SWIZZLE_32_4_4``."""
    q3 = _get_q3_shared()
    B, T, C, H, W = h_hw_btchw.shape
    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    N_pad = q3["pad_up"](N_tot, 32)
    out_dtype = h_hw_btchw.dtype
    C_k = kern_t.shape[1]
    G = C // C_k
    KT = kern_t.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = kern_t.shape[0] > 1
    prec = q3["dot_prec"](out_dtype)

    hc = h_hw_btchw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()

    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    bs_cap = 64 if T_PAD > 16 else 128
    BS_CT = bs_cap if S >= bs_cap else max(16, triton.next_power_of_2(max(S, 1)))
    nw_c1df = 4 if T_PAD > 16 else 2
    c_c1d = _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel[(B * C, triton.cdiv(S, BS_CT))](
        hc.view(B, T, C, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=nw_c1df,
    )
    _record_nvsubq_kernel("nvsubq_s2_conv1d_t_btcs_fwd", c_c1d)

    y_pre = torch.empty((N_tot, C), device=hc.device, dtype=out_dtype)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    nc_pad = max(16, triton.next_power_of_2(n_c))
    ms_part = torch.empty((N_tot, n_c), device=hc.device, dtype=torch.float32)

    q3["outer_gate_fwd"][(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C),
        y_pre.view(B, N_per_b, C), ms_part,
        C, N_per_b, n_c, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=2,
    )
    del h_tot

    num_r_tiles = q3["ceil_div"](N_pad, 128)
    num_c_tiles = q3["ceil_div"](C, 128)
    y_out = (
        torch.empty((B, T, H, W, C), device=hc.device, dtype=out_dtype)
        if save_y_bf16
        else torch.empty((0,), device=hc.device, dtype=out_dtype)
    )
    rstd_out = torch.empty((B, T, S), device=hc.device, dtype=torch.float32)
    q_row = torch.empty((N_pad, C), device=hc.device, dtype=torch.float8_e4m3fn)
    s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=hc.device, dtype=torch.uint8)
    if dual_axis:
        q_col_t = torch.empty((C, N_pad), device=hc.device, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=hc.device, dtype=torch.uint8)
    else:
        q_col_t = torch.empty((0,), device=hc.device, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((0,), device=hc.device, dtype=torch.uint8)

    q3["rms_mxfp8"][(num_r_tiles, num_c_tiles)](
        y_pre, ms_part, owc,
        y_out.view(N_tot, C) if save_y_bf16 else y_pre,
        rstd_out.view(N_tot),
        q_row, s_row_u8.view(-1),
        q_col_t if dual_axis else q_row,
        s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
        N_tot, N_pad, C, n_c, num_r_tiles, num_c_tiles,
        NC_PAD=nc_pad, eps=float(eps), FP8_MAX=q3["fp8_max"],
        SAVE_Y_BF16=bool(save_y_bf16), DUAL_AXIS=bool(dual_axis),
        num_warps=4,
    )
    del y_pre, ms_part
    return y_out, rstd_out, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)


@_hyena_q3_post_fft_btchw_mxfp8_quant_op.register_fake
def _(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal, save_y_bf16, dual_axis):
    B, T, C, H, W = h_hw_btchw.shape
    N_tot = B * T * H * W
    N_pad = ((N_tot + 31) // 32) * 32
    num_r_tiles = (N_pad + 127) // 128
    num_c_tiles = (C + 127) // 128
    y_out = (
        torch.empty((B, T, H, W, C), device=h_hw_btchw.device, dtype=h_hw_btchw.dtype)
        if save_y_bf16
        else torch.empty((0,), device=h_hw_btchw.device, dtype=h_hw_btchw.dtype)
    )
    rstd_out = torch.empty((B, T, H * W), device=h_hw_btchw.device, dtype=torch.float32)
    q_row = torch.empty((N_pad, C), device=h_hw_btchw.device, dtype=torch.float8_e4m3fn)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=h_hw_btchw.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((C, N_pad), device=h_hw_btchw.device, dtype=torch.float8_e4m3fn)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=h_hw_btchw.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=h_hw_btchw.device, dtype=torch.float8_e4m3fn)
        s_col = torch.empty((0,), device=h_hw_btchw.device, dtype=torch.float8_e8m0fnu)
    return y_out, rstd_out, q_row, s_row, q_col_t, s_col


def _q3_post_btchw_mxfp8_quant_ac(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal, save_y_bf16, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_btchw_mxfp8_quant_op(
            cast(h_hw_btchw, dt), cast(kern_t, dt), shortcut_t, cast(v_blh, dt),
            out_norm_w, eps, causal_temporal, save_y_bf16, dual_axis,
        )


_NVSUBQ_AUTOCAST_LIB.impl(
    "hyena_q3_post_fft_btchw_mxfp8_quant_v1", _q3_post_btchw_mxfp8_quant_ac, "AutocastCUDA"
)


class _HyenaQ3PostFFTBtchwMXFP8WoFn(torch.autograd.Function):
    """Fused BTCHW Seam 2 ``conv1d_t + outer_gate + RMSNorm -> MXFP8 wo``."""

    @staticmethod
    def forward(
        ctx: Any,
        h_hw_btchw: torch.Tensor,
        kern_t: torch.Tensor,
        shortcut_t: torch.Tensor,
        v_blh: torch.Tensor,
        out_norm_w: torch.Tensor,
        wo: torch.Tensor,
        eps: float,
        causal_temporal: bool,
        need_in_grads: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        q3 = _get_q3_shared()
        B, T, C, H, W = h_hw_btchw.shape
        N_tot = B * T * H * W
        need_bwd = bool(need_in_grads or need_dw)
        with torch.amp.autocast("cuda", enabled=False):
            y_blh, rstd_out, a_row, sa_row, a_col_t, sa_col = _hyena_q3_post_fft_btchw_mxfp8_quant_op(
                h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w,
                float(eps), bool(causal_temporal), bool(need_in_grads), bool(need_dw),
            )
            w_row, sw_row, w_col_t, sw_col = q3["quant_mxfp8"](wo, False, bool(need_in_grads))
            out_2d = q3["mxfp8_mm_v2"](a_row, w_row.t(), sa_row, sw_row, torch.bfloat16)
            if out_2d.shape[0] != N_tot:
                out_2d = out_2d.narrow(0, 0, N_tot)
            out_5d = out_2d.view(B, T, H, W, wo.shape[0])

        if need_bwd:
            empty = h_hw_btchw.new_empty((0,))
            ctx.save_for_backward(
                h_hw_btchw if need_in_grads else empty,
                kern_t if need_in_grads else empty,
                shortcut_t if need_in_grads else empty,
                v_blh if need_in_grads else empty,
                out_norm_w if need_in_grads else empty,
                y_blh if need_in_grads else empty,
                rstd_out if need_in_grads else empty,
                a_col_t if need_dw else empty,
                sa_col if need_dw else empty,
                w_col_t if need_in_grads else empty,
                sw_col if need_in_grads else empty,
            )
            ctx.meta = (B, T, H, W, C, float(eps), bool(causal_temporal), h_hw_btchw.dtype, wo.dtype)
        return out_5d

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 10
        need_in_grads = any(ctx.needs_input_grad[i] for i in range(5))
        need_dw = bool(ctx.needs_input_grad[5])
        if not (need_in_grads or need_dw):
            return (None,) * 10

        q3 = _get_q3_shared()
        (
            h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out,
            a_col_t, sa_col, w_col_t, sw_col,
        ) = ctx.saved_tensors
        B, T, H, W, C, eps, causal_temporal, x_dtype, w_dtype = ctx.meta
        N_tot = B * T * H * W
        dy_out_2d = grad_out.reshape(N_tot, grad_out.shape[-1]).contiguous()

        dh = dkt = dst = dv = dow = dwo = None
        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = q3["quant_mxfp8"](dy_out_2d, False, need_dw)
            if need_dw:
                out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
                dwo = q3["mxfp8_mm_v2"](dy_col_t, a_col_t.t(), sdy_col, sa_col, out_dt)
                if dwo.dtype != w_dtype:
                    dwo = dwo.to(dtype=w_dtype)
            if need_in_grads:
                dy_blh_2d = q3["mxfp8_mm_v2"](dy_row, w_col_t.t(), sdy_row, sw_col, torch.bfloat16)
                if dy_blh_2d.shape[0] != N_tot:
                    dy_blh_2d = dy_blh_2d.narrow(0, 0, N_tot)
                if dy_blh_2d.dtype != x_dtype:
                    dy_blh_2d = dy_blh_2d.to(dtype=x_dtype)
                dy_blh = dy_blh_2d.view(B, T, H, W, C)
                dh, dkt, dst, dv, dow = _hyena_q3_post_fft_btchw_bwd_op(
                    h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
                )

        return (
            dh if ctx.needs_input_grad[0] else None,
            dkt if ctx.needs_input_grad[1] else None,
            dst if ctx.needs_input_grad[2] else None,
            dv if ctx.needs_input_grad[3] else None,
            dow if ctx.needs_input_grad[4] else None,
            dwo if need_dw else None,
            None, None, None, None,
        )


def hyena_q3_post_fft_mxfp8_wo_btchw(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    wo: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> torch.Tensor:
    """Fused BTCHW Seam 2 ``conv1d_t + outer_gate + RMSNorm -> MXFP8 wo``."""
    q3 = _get_q3_shared()
    if h_hw_btchw.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        cast = q3["cast_ac"]
        h_in = cast(h_hw_btchw, dt)
        kt_in = cast(kern_t, dt)
        v_in = cast(v_blh, dt)
    else:
        h_in, kt_in, v_in = h_hw_btchw, kern_t, v_blh
    woc = wo if wo.is_contiguous() else wo.contiguous()
    grad_en = torch.is_grad_enabled()
    need_in = bool(grad_en and any(t.requires_grad for t in (h_in, kt_in, shortcut_t, v_in, out_norm_w)))
    need_dw = bool(grad_en and woc.requires_grad)
    return _HyenaQ3PostFFTBtchwMXFP8WoFn.apply(
        h_in, kt_in, shortcut_t, v_in, out_norm_w, woc,
        float(eps), bool(causal_temporal), need_in, need_dw,
    )


__all__ = [
    "FUSED_FFT_SIZE_128_MIN_ARCH",
    "_NVSUBQ_COMPILED_KERNELS",
    "clamp_with_inward_grad",
    "has_owned_fft2d_ops",
    "has_subq_ops",
    "hyena_q3_post_fft_btchw",
    "hyena_q3_post_fft_mxfp8_wo_btchw",
    "hyena_q3_pre_fft_btchw",
    "is_nvsubq_enabled",
    "load_owned_fft2d_kernels",
    "load_subq_ops_kernels",
    "nvsubq_build_eval_kf",
    "nvsubq_conv1d_t_eligible",
    "nvsubq_conv1d_t_long",
    "nvsubq_eval_fftconv2d_btchw",
    "nvsubq_fft2d_eligible",
    "nvsubq_fused_fftconv2d_btchw",
    "resolve_fused_fft_size",
    "set_nvsubq_enabled",
]
