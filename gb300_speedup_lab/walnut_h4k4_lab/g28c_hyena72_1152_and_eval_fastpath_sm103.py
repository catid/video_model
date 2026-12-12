#!/usr/bin/env python3
"""Wave G28-C2: native sm_103a 72^2 (1152^2) Hyena spatial conv + 0.0-ULP `eval_vos_streaming.py` Stage A/B/C fastpath.

Section 1 -- 72^2 Hyena 2D long conv ("Toeplitz-H x DFT-W", cleanroom Triton, Tensor Cores):
    At 1152^2 the H4-K4 Hyena mixers run on a 72 x 72 token grid with a KH x KW = 143 x 143 grouped real filter and
    crop = 71.  Upstream (`hyena_nd._hyena640_fftconv2d_fwd_op`) only has Tensor-Core paths for H, W <= 64 and
    otherwise falls back to FP32 cuFFT rfft2/irfft2 on [B, C, T, 144, 73] spectra (~3 full-size FP32 complex copies of
    the activation = GiB-scale transients at B * T * C = 32768 planes).  This section computes the exact same linear
    operator
        y[h, w] = sum_{u, v} K[crop_h + h - u, crop_w + w - v] * x[u, v]  (+ shortcut[c] * x[h, w])
    as three channel-chunked Triton kernels with bounded (default <= 96 MiB) spectral scratch:
        K1  X^[u, f]  = sum_v x[u, v] e^{-2 pi i v f / N}                 (real DFT along W as a TC GEMM, N = 144)
        K2  Y^[h, f]  = sum_u K^[crop_h + h - u, f] X^[u, f]              (exact height-axis Toeplitz complex GEMM,
                                                                          Toeplitz tiles gathered on the fly from the
                                                                          per-lag spectrum K^ [C_k, F, KH]; 0 aliasing)
        K3  y[h, w]   = (1/N) sum_f c_f Re(Y^[h, f] e^{2 pi i f (crop_w + w) / N})  (+ fused shortcut, fused cast)
    N is the smallest alias-free length (`alias_free_fft_len`, 144 for 72 / 143 / 71), F = N / 2 + 1 = 73 bins.
    Native grouped filters (C_k = C / 8, C / 16, any divisor), per-sample FiLM filters (Bk = B), eval-mode cached
    K^ spectra (weakref + version keyed: 0 stale reuse), optional exact center-tap shortcut absorption (only when the
    shortcut is uniform inside every filter group), `allow_reduced_precision=False` strict FP32 mode (`ieee` dots),
    TF32 Tensor Cores otherwise.  Autograd: dx is the same operator with the flipped filter, dK an FP32 chunked FFT
    correlation, dshortcut an FP32 reduction; ZeroTensor / neg-view / conj-view inputs are resolved explicitly.

Sections 2-4 (Stage A / B / C evaluator fastpaths) follow below.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import hashlib
import importlib.util
import itertools
import math
import os
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))
if importlib.util.find_spec("second_opt") is None:
    _b300_src = str(_REPO / "b300_400m_scratch" / "src")
    if _b300_src not in sys.path:
        sys.path.append(_b300_src)

OWN_FILES = (
    "g28c_hyena72_1152_and_eval_fastpath_sm103.py",
    "tests/test_g28c_hyena72_1152_and_eval_fastpath_sm103.py",
)
BENCH_JSON = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g28c2_hyena72_eval_fastpath_gb300_bench.json")
LIVE_EVAL_PATHS = (
    Path("/home/catid/gb300_runs/alf_128m/cache/walnut_seq36_ref/results_vos/eval_vos_streaming.py"),
    Path("/home/catid/gb300_runs/alf_128m/cache/walnut_fv3_src/results_vos/eval_vos_streaming.py"),
)


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in OWN_FILES if (_HERE / f).exists()}


# =============================================================================
# 1. 72^2 Hyena 2D long conv: Toeplitz-H x DFT-W (Triton, sm_103a)
# =============================================================================

STATS: dict[str, int] = {
    "hy72_fwd_triton": 0,
    "hy72_fwd_cached_khat": 0,
    "hy72_fwd_torch_cpu": 0,
    "hy72_bwd": 0,
    "hy72_khat_cache_hit": 0,
    "hy72_khat_cache_miss": 0,
    "hy72_router_fallthrough": 0,
    "hy72_router_taken": 0,
}
_STATS_LOCK = threading.Lock()


def _bump(name: str, n: int = 1) -> None:
    if torch.compiler.is_compiling():
        return
    with _STATS_LOCK:
        STATS[name] = STATS.get(name, 0) + n


def reset_stats() -> None:
    with _STATS_LOCK:
        for k in STATS:
            STATS[k] = 0


BF_TILE = 16                      # frequency tile of K1 / K3
DEFAULT_SPEC_BUDGET_BYTES = 96 * 1024 * 1024
MAX_HW = 128                      # W_PAD <= 128 (one register tile along W), H handled by K2 tiles
# Tuned on GB300 (`tune_hy72.py`, [1|2, 2048, 16|1, 72, 72] bf16/fp32, C_k = 256) and offline-verified 100% 0/0/0 B
# spills (-O3 & RA2) and <= 512 TMEM columns across tf32 / tf32x3 / ieee on sm_103a.
CFG_TF32 = {"BP1": 64, "BP2": 32, "BH": 128, "BU": 32, "NW1": 8, "NW2": 4, "BP3": 64, "NW3": 8}
CFG_TF32_SMALL_P = {"BP1": 16, "BP2": 32, "BH": 128, "BU": 32, "NW1": 4, "NW2": 4, "BP3": 64, "NW3": 8}
CFG_TF32X3 = {"BP1": 64, "BP2": 32, "BH": 64, "BU": 32, "NW1": 8, "NW2": 8, "BP3": 16, "NW3": 8}
CFG_IEEE = {"BP1": 32, "BP2": 16, "BH": 64, "BU": 16, "NW1": 8, "NW2": 8, "BP3": 16, "NW3": 8}
CFG_REDUCED = CFG_TF32
CFG_REDUCED_SMALL_P = CFG_TF32_SMALL_P
CFG_STRICT = CFG_IEEE
CFG_STRICT_SMALL_P = CFG_IEEE
SMALL_P = 32


def default_cfg(P: int, prec_or_strict: str | bool) -> dict[str, int]:
    prec = ("ieee" if prec_or_strict else "tf32") if isinstance(prec_or_strict, bool) else str(prec_or_strict)
    if prec == "tf32":
        return dict(CFG_TF32_SMALL_P if int(P) <= SMALL_P else CFG_TF32)
    if prec == "tf32x3":
        return dict(CFG_TF32X3)
    return dict(CFG_IEEE)


def next_pow2_min16(n: int) -> int:
    p = 16
    while p < int(n):
        p *= 2
    return p


def alias_free_fft_len(L: int, K: int, crop: int) -> int:
    """Smallest even FFT length with zero circular aliasing for the forward AND the flipped-filter (dx) operator."""
    need = max(2 * int(L), int(K), int(crop) + int(L), int(L) + int(K) - 1 - int(crop))
    need = max(need, 2)
    return need + (need % 2)


def dot_precision(dtype: torch.dtype, strict: bool) -> str:
    if strict:
        return "ieee"
    return "tf32" if dtype in (torch.bfloat16, torch.float16) else "tf32x3"


_TABLE_CACHE: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
_TABLE_LOCK = threading.Lock()


def _dft_tables(W: int, N: int, crop_w: int, device: torch.device, *,
                x: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """FP64-built, FP32-stored DFT tables (zero padded to the Triton tile shapes; crop folded into the inverse)."""
    key = (int(W), int(N), int(crop_w), device.type, device.index)
    cacheable = torch._guards.detect_fake_mode() is None and (x is None or not _is_fake_tensor(x))
    if cacheable:
        with _TABLE_LOCK:
            hit = _TABLE_CACHE.get(key)
        if hit is not None:
            return hit
    F_bins = N // 2 + 1
    W_PAD = next_pow2_min16(W)
    F_PAD = ((F_bins + BF_TILE - 1) // BF_TILE) * BF_TILE
    w = torch.arange(W, dtype=torch.float64)
    f = torch.arange(F_bins, dtype=torch.float64)
    ang_f = 2.0 * math.pi * torch.outer(w, f) / float(N)                       # [W, F]
    er = torch.zeros((W_PAD, F_PAD), dtype=torch.float64)
    ei = torch.zeros((W_PAD, F_PAD), dtype=torch.float64)
    er[:W, :F_bins] = torch.cos(ang_f)
    ei[:W, :F_bins] = -torch.sin(ang_f)
    c_f = torch.full((F_bins,), 2.0, dtype=torch.float64)
    c_f[0] = 1.0
    if N % 2 == 0:
        c_f[-1] = 1.0
    ang_i = 2.0 * math.pi * torch.outer(f, w + float(crop_w)) / float(N)       # [F, W]
    ar = torch.zeros((F_PAD, W_PAD), dtype=torch.float64)
    ai = torch.zeros((F_PAD, W_PAD), dtype=torch.float64)
    ar[:F_bins, :W] = c_f[:, None] * torch.cos(ang_i) / float(N)
    ai[:F_bins, :W] = -c_f[:, None] * torch.sin(ang_i) / float(N)
    tab = {
        "er": er.to(device=device, dtype=torch.float32).contiguous(),
        "ei": ei.to(device=device, dtype=torch.float32).contiguous(),
        "ar": ar.to(device=device, dtype=torch.float32).contiguous(),
        "ai": ai.to(device=device, dtype=torch.float32).contiguous(),
        "er64": er.to(device=device),
        "ei64": ei.to(device=device),
        "ar64": ar.to(device=device),
        "ai64": ai.to(device=device),
    }
    # The destination can be meta even when the source tables were built on CPU.
    if not cacheable or _is_fake_tensor(ar) or ar.is_meta or tab["ar"].is_meta:
        return tab
    with _TABLE_LOCK:
        _TABLE_CACHE[key] = tab
    return tab


dft_tables = _dft_tables


def _is_fake_tensor(t: torch.Tensor) -> bool:
    try:
        from torch._subclasses.fake_tensor import is_fake

        if is_fake(t):
            return True
    except Exception:
        pass
    return type(t).__name__ == "FakeTensor"


def _check_storage_bounds(t: torch.Tensor, name: str) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t)!r}")
    if t.is_complex() or not t.is_floating_point():
        raise TypeError(f"{name} must have a real floating-point dtype, got {t.dtype}")
    if t.numel() == 0 or t._is_zerotensor() or _is_fake_tensor(t) or t.is_meta:
        return
    min_off = int(t.storage_offset())
    max_off = min_off
    for sz, st in zip(t.shape, t.stride()):
        sz_i, st_i = int(sz), int(st)
        if sz_i > 1:
            d = (sz_i - 1) * st_i
            if d < 0:
                min_off += d
            else:
                max_off += d
    if min_off < 0:
        raise ValueError(f"{name} has negative minimum storage offset {min_off}")
    need_b = (max_off + 1) * int(t.element_size())
    st_u = t.untyped_storage()
    if int(st_u.nbytes()) < need_b or int(st_u.data_ptr()) == 0:
        raise ValueError(f"{name} backing storage ({int(st_u.nbytes())} B) < required {need_b} B")


@contextlib.contextmanager
def _no_autocast(dev: torch.device):
    dt = "cuda" if dev.type == "cuda" else "cpu"
    if torch.is_autocast_enabled(dt):
        with torch.amp.autocast(device_type=dt, enabled=False):
            yield
    else:
        yield


def _resolve(t: torch.Tensor) -> torch.Tensor:
    """Materialise ZeroTensor / neg-view / conj-view inputs so raw-pointer kernels never read lazily-negated data."""
    if t._is_zerotensor():
        return torch.zeros(t.shape, dtype=t.dtype, device=t.device)
    if t.is_neg():
        t = t.resolve_neg()
    if t.is_conj():
        t = t.resolve_conj()
    return t


def compute_khat(
    k: torch.Tensor,
    N: int,
    *,
    shortcut: torch.Tensor | None = None,
    crop_h: int = 0,
    crop_w: int = 0,
    absorb_shortcut: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-lag W-spectrum K^[n_k, f, l] = rfft_N(K[n_k, l, :])[f] (FP64 math, FP32/FP64 storage), layout [N_k, F, KH].

    With `absorb_shortcut=True` (caller guarantees the shortcut is uniform inside each filter group and Bk == 1) the
    center tap K[crop_h, crop_w] += s_group is folded in exactly: K^[:, f, crop_h] += s * e^{-2 pi i crop_w f / N}.
    """
    _check_storage_bounds(k, "k")
    if shortcut is not None:
        _check_storage_bounds(shortcut, "shortcut")
    with _no_autocast(k.device):
        k = _resolve(k)
        Bk, C_k, KH, KW = (int(s) for s in k.shape)
        if KW > N:
            raise ValueError(f"filter width KW={KW} exceeds FFT length N={N}")
        kd = k.detach().to(torch.float64).reshape(Bk * C_k, KH, KW)
        if absorb_shortcut:
            if shortcut is None or Bk != 1:
                raise ValueError("absorb_shortcut requires a shortcut and Bk == 1")
            sc = _resolve(shortcut).detach().to(torch.float64).reshape(C_k, -1)[:, 0]
            kd = kd.clone()
            if 0 <= crop_h < KH and 0 <= crop_w < KW:
                kd[:, crop_h, crop_w] += sc
            else:  # pragma: no cover - exotic crops: fold through the spectrum instead
                raise ValueError("center tap outside filter support")
        spec = torch.fft.rfft(kd, n=int(N), dim=-1)                                # [N_k, KH, F]
        spec = spec.transpose(1, 2).contiguous()                                    # [N_k, F, KH]
        return spec.real.to(out_dtype).contiguous(), spec.imag.to(out_dtype).contiguous()


def toeplitz_conv_torch(
    x: torch.Tensor,
    kr: torch.Tensor,
    ki: torch.Tensor,
    shortcut: torch.Tensor | None,
    crop_h: int,
    crop_w: int,
    N: int,
    *,
    film: bool = False,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Pure-torch emulation of K1/K2/K3 (CPU reference of the exact algorithm; also the CPU execution path)."""
    # A fake input can outlive its mode's context. Factories for tables and lag indices need that mode too.
    mode = torch._guards.detect_fake_mode([t for t in (x, kr, ki, shortcut) if t is not None])
    with (mode if mode is not None else contextlib.nullcontext()), _no_autocast(x.device):
        B, C, T, H, W = (int(s) for s in x.shape)
        N_k, F_bins, KH = (int(s) for s in kr.shape)
        C_k = N_k // B if film else N_k
        g = C // C_k
        tab = dft_tables(W, N, crop_w, x.device, x=x)
        er = tab["er64"][:W, :F_bins].to(compute_dtype)
        ei = tab["ei64"][:W, :F_bins].to(compute_dtype)
        ar = tab["ar64"][:F_bins, :W].to(compute_dtype)
        ai = tab["ai64"][:F_bins, :W].to(compute_dtype)
        xc = _resolve(x).to(compute_dtype)
        kr_r = _resolve(kr).to(compute_dtype)
        ki_r = _resolve(ki).to(compute_dtype)
        xr = xc @ er                                                                  # [B, C, T, H, F]
        xi = xc @ ei
        h = torch.arange(H, device=x.device)
        lag = crop_h + h[:, None] - h[None, :]
        valid = (lag >= 0) & (lag < KH)
        lag_c = lag.clamp(0, KH - 1)
        Kc = torch.complex(kr_r, ki_r)                                                # [N_k, F, KH]
        Tm = torch.where(valid, Kc[:, :, lag_c], torch.zeros((), dtype=Kc.dtype, device=x.device))  # [N_k, F, H, H]
        X = torch.complex(xr, xi)
        if film:
            Xg = X.view(B, C_k, g, T, H, F_bins).permute(0, 1, 5, 4, 2, 3).reshape(B * C_k, F_bins, H, g * T)
            Y = torch.matmul(Tm, Xg).view(B, C_k, F_bins, H, g, T).permute(0, 1, 4, 5, 3, 2).reshape(B, C, T, H, F_bins)
        else:
            Xg = X.view(B, C_k, g, T, H, F_bins).permute(1, 5, 4, 0, 2, 3).reshape(C_k, F_bins, H, B * g * T)
            Y = torch.matmul(Tm, Xg).view(C_k, F_bins, H, B, g, T).permute(3, 0, 4, 5, 2, 1).reshape(B, C, T, H, F_bins)
        y = Y.real @ ar + Y.imag @ ai
        if shortcut is not None:
            y = y + _resolve(shortcut).to(compute_dtype).view(1, C, 1, 1, 1) * xc
        return y


def fftconv2d_reference(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor | None, crop_h: int, crop_w: int
) -> torch.Tensor:
    """Independent FP64 reference (full linear 2D convolution via zero-padded FFT, then crop) -> FP64 result."""
    B, C, T, H, W = (int(s) for s in x.shape)
    Bk, C_k, KH, KW = (int(s) for s in k.shape)
    g = C // C_k
    FH = H + KH - 1
    FW = W + KW - 1
    xd = _resolve(x).double()
    kd = _resolve(k).double()
    k_exp = kd.repeat_interleave(g, dim=1)                                         # [Bk, C, KH, KW]
    fx = torch.fft.rfft2(xd, s=(FH, FW), dim=(3, 4))
    fk = torch.fft.rfft2(k_exp, s=(FH, FW), dim=(2, 3)).unsqueeze(2)
    full = torch.fft.irfft2(fx * fk, s=(FH, FW), dim=(3, 4))
    y = full[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W]
    if shortcut is not None:
        y = y + _resolve(shortcut).double().view(1, C, 1, 1, 1) * xd
    return y


if _HAS_TRITON:

    @triton.jit
    def _g28c2_rdft_w_kernel(
        x_ptr, er_ptr, ei_ptr, xr_ptr, xi_ptr,
        C, C_k, T, k_start, P,
        H: tl.constexpr, W: tl.constexpr, W_PAD: tl.constexpr,
        F: tl.constexpr, F_PAD: tl.constexpr, BF: tl.constexpr,
        GROUP: tl.constexpr, FILM: tl.constexpr, BP: tl.constexpr, PREC: tl.constexpr,
    ):
        """K1: real DFT along W of BP planes x one row u, frequency tile BF -> X^[k_local, f, u, p] (p contiguous)."""
        pid_p = tl.program_id(0)
        pid_ku = tl.program_id(1)
        pid_f = tl.program_id(2)
        k_local = pid_ku // H
        u = pid_ku % H
        k_idx = k_start + k_local
        p = pid_p * BP + tl.arange(0, BP)
        pm = p < P
        if FILM:
            b = k_idx // C_k
            ck = k_idx % C_k
            g = p // T
            t = p % T
        else:
            ck = k_idx
            b = p // (GROUP * T)
            rem = p % (GROUP * T)
            g = rem // T
            t = rem % T
        c = ck * GROUP + g
        plane = ((b.to(tl.int64) * C + c) * T + t).to(tl.int64)
        w = tl.arange(0, W_PAD)
        xm = pm[:, None] & (w[None, :] < W)
        x = tl.load(x_ptr + plane[:, None] * (H * W) + u * W + w[None, :], mask=xm, other=0.0).to(tl.float32)
        f = pid_f * BF + tl.arange(0, BF)
        er = tl.load(er_ptr + w[:, None] * F_PAD + f[None, :])
        ei = tl.load(ei_ptr + w[:, None] * F_PAD + f[None, :])
        xr = tl.dot(x, er, input_precision=PREC)
        xi = tl.dot(x, ei, input_precision=PREC)
        P64 = P + tl.zeros((), dtype=tl.int64)
        out = ((k_local * F + f[None, :]).to(tl.int64) * H + u) * P64 + p[:, None].to(tl.int64)
        om = pm[:, None] & (f[None, :] < F)
        tl.store(xr_ptr + out, xr, mask=om)
        tl.store(xi_ptr + out, xi, mask=om)

    @triton.jit
    def _g28c2_toeplitz_h_kernel(
        kr_ptr, ki_ptr, xr_ptr, xi_ptr, yr_ptr, yi_ptr,
        P, k_start,
        H: tl.constexpr, KH: tl.constexpr, CROP_H: tl.constexpr, F: tl.constexpr,
        BH: tl.constexpr, BU: tl.constexpr, BP: tl.constexpr, PREC: tl.constexpr,
    ):
        """K2: Y^[h, p] = sum_u K^[CROP_H + h - u] X^[u, p] for one (filter, frequency); Toeplitz tile gathered on the fly."""
        pid_p = tl.program_id(0)
        pid_kf = tl.program_id(1)
        pid_h = tl.program_id(2)
        k_local = pid_kf // F
        f = pid_kf % F
        k_idx = k_start + k_local
        h = pid_h * BH + tl.arange(0, BH)
        p = pid_p * BP + tl.arange(0, BP)
        pm = p < P
        hm = h < H
        P64 = P + tl.zeros((), dtype=tl.int64)
        HP64 = H * P64
        kbase = (k_idx.to(tl.int64) * F + f) * KH
        sbase = (k_local.to(tl.int64) * F + f) * HP64
        acc_r = tl.zeros((BH, BP), dtype=tl.float32)
        acc_i = tl.zeros((BH, BP), dtype=tl.float32)
        for u0 in tl.static_range(0, H, BU):
            u = u0 + tl.arange(0, BU)
            um = u < H
            lag = CROP_H + h[:, None] - u[None, :]
            tm = hm[:, None] & um[None, :] & (lag >= 0) & (lag < KH)
            tr = tl.load(kr_ptr + kbase + lag, mask=tm, other=0.0)
            ti = tl.load(ki_ptr + kbase + lag, mask=tm, other=0.0)
            xm = um[:, None] & pm[None, :]
            xo = sbase + u[:, None].to(tl.int64) * P64 + p[None, :].to(tl.int64)
            xr = tl.load(xr_ptr + xo, mask=xm, other=0.0)
            xi = tl.load(xi_ptr + xo, mask=xm, other=0.0)
            acc_r = tl.dot(tr, xr, acc_r, input_precision=PREC)
            acc_r = tl.dot(-ti, xi, acc_r, input_precision=PREC)
            acc_i = tl.dot(tr, xi, acc_i, input_precision=PREC)
            acc_i = tl.dot(ti, xr, acc_i, input_precision=PREC)
        yo = sbase + h[:, None].to(tl.int64) * P64 + p[None, :].to(tl.int64)
        ym = hm[:, None] & pm[None, :]
        tl.store(yr_ptr + yo, acc_r, mask=ym)
        tl.store(yi_ptr + yo, acc_i, mask=ym)

    @triton.jit
    def _g28c2_irdft_w_kernel(
        yr_ptr, yi_ptr, x_ptr, sc_ptr, ar_ptr, ai_ptr, out_ptr,
        C, C_k, T, k_start, P,
        H: tl.constexpr, W: tl.constexpr, W_PAD: tl.constexpr,
        F: tl.constexpr, F_PAD: tl.constexpr, BF: tl.constexpr,
        GROUP: tl.constexpr, FILM: tl.constexpr, BP: tl.constexpr, PREC: tl.constexpr,
        HAS_SC: tl.constexpr,
    ):
        """K3: inverse real DFT along W (crop folded into the table) + fused `shortcut[c] * x` + output cast."""
        pid_p = tl.program_id(0)
        pid_kh = tl.program_id(1)
        k_local = pid_kh // H
        h = pid_kh % H
        k_idx = k_start + k_local
        p = pid_p * BP + tl.arange(0, BP)
        pm = p < P
        if FILM:
            b = k_idx // C_k
            ck = k_idx % C_k
            g = p // T
            t = p % T
        else:
            ck = k_idx
            b = p // (GROUP * T)
            rem = p % (GROUP * T)
            g = rem // T
            t = rem % T
        c = ck * GROUP + g
        plane = ((b.to(tl.int64) * C + c) * T + t).to(tl.int64)
        w = tl.arange(0, W_PAD)
        acc = tl.zeros((BP, W_PAD), dtype=tl.float32)
        P64 = P + tl.zeros((), dtype=tl.int64)
        HP64 = H * P64
        ybase = k_local.to(tl.int64) * F * HP64 + h * P64
        for f0 in tl.static_range(0, F_PAD, BF):
            f = f0 + tl.arange(0, BF)
            fm = f < F
            yo = ybase + f[None, :].to(tl.int64) * HP64 + p[:, None].to(tl.int64)
            ymk = pm[:, None] & fm[None, :]
            yr = tl.load(yr_ptr + yo, mask=ymk, other=0.0)
            yi = tl.load(yi_ptr + yo, mask=ymk, other=0.0)
            ar = tl.load(ar_ptr + f[:, None] * W_PAD + w[None, :])
            ai = tl.load(ai_ptr + f[:, None] * W_PAD + w[None, :])
            acc = tl.dot(yr, ar, acc, input_precision=PREC)
            acc = tl.dot(yi, ai, acc, input_precision=PREC)
        om = pm[:, None] & (w[None, :] < W)
        xo = plane[:, None] * (H * W) + h * W + w[None, :]
        if HAS_SC:
            xv = tl.load(x_ptr + xo, mask=om, other=0.0).to(tl.float32)
            sv = tl.load(sc_ptr + c, mask=pm, other=0.0).to(tl.float32)
            acc = acc + sv[:, None] * xv
        tl.store(out_ptr + xo, acc.to(out_ptr.dtype.element_ty), mask=om)


_RUNTIME_KERNELS: dict[str, Any] = {}


def _launch(kernel: Any, name: str, grid: tuple[int, ...], args: tuple[Any, ...], kw: dict[str, Any]) -> None:
    ck = kernel[grid](*args, **kw)
    if ck is not None:
        spec = tuple(
            (a.dtype, a.data_ptr() % 16 == 0)
            if isinstance(a, torch.Tensor)
            else ((a % 16 == 0, a == 1) if isinstance(a, int) else None)
            for a in args
        )
        key = f"{name}:" + ",".join(f"{k}={v}" for k, v in sorted(kw.items())) + f":{spec}"
        if key not in _RUNTIME_KERNELS:
            _RUNTIME_KERNELS[key] = ck


def _hw_eligible(H: int, W: int, KH: int, KW: int, crop_h: int, crop_w: int) -> int:
    """Return the alias-free W length N if the Triton path supports this geometry, else 0."""
    if min(H, W, KH, KW) <= 0 or crop_h < 0 or crop_w < 0:
        return 0
    if H > MAX_HW or W > MAX_HW:
        return 0
    N = alias_free_fft_len(W, KW, crop_w)
    if KW > N or (N // 2 + 1) > 128:
        return 0
    return N


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """16-byte aligned contiguous tensor (copies only misaligned views, ensuring verified aligned PTX launches)."""
    t = t.contiguous()
    if t.numel() == 0 or (not t.is_cuda) or (t.data_ptr() % 16 == 0):
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _triton_toeplitz_fwd(
    x: torch.Tensor,
    kr: torch.Tensor,
    ki: torch.Tensor,
    shortcut: torch.Tensor | None,
    crop_h: int,
    crop_w: int,
    N: int,
    *,
    film: bool,
    strict: bool,
    out_dtype: torch.dtype | None = None,
    spec_budget_bytes: int = DEFAULT_SPEC_BUDGET_BYTES,
    cfg: dict[str, int] | None = None,
) -> torch.Tensor:
    B, C, T, H, W = (int(s) for s in x.shape)
    N_k, F_bins, KH = (int(s) for s in kr.shape)
    C_k = N_k // B if film else N_k
    g = C // C_k
    P = (g * T) if film else (B * g * T)
    dev = x.device
    with torch.cuda.device(dev):
        out = torch.empty((B, C, T, H, W), device=dev, dtype=out_dtype or x.dtype)
        if out.numel() == 0:
            return out
        tab = dft_tables(W, N, crop_w, dev, x=x)
        W_PAD = int(tab["er"].shape[0])
        F_PAD = int(tab["er"].shape[1])
        prec = dot_precision(x.dtype, strict)
        c = dict(cfg or default_cfg(P, prec))
        BP1 = c["BP1"]
        BP2 = c["BP2"] if cfg is not None else (16 if (prec == "tf32x3" and F_bins > 80) else c["BP2"])
        BP3 = c["BP3"] if cfg is not None else (16 if (prec != "tf32" or F_PAD > 80) else c["BP3"])
        BH = min(c["BH"], max(64, next_pow2_min16(H)))
        BU = c["BU"]
        per_k = 4 * F_bins * H * P * 4
        max_kc_grid = max(1, 65535 // max(1, H, F_bins))
        k_chunk = int(max(1, min(N_k, max_kc_grid, spec_budget_bytes // max(1, per_k))))
        xr = torch.empty((k_chunk, F_bins, H, P), device=dev, dtype=torch.float32)
        xi = torch.empty_like(xr)
        yr = torch.empty_like(xr)
        yi = torch.empty_like(xr)
        has_sc = shortcut is not None
        sc = _aligned(shortcut.to(dtype=torch.float32)) if has_sc else tab["er"]
        for k0 in range(0, N_k, k_chunk):
            kc = min(k_chunk, N_k - k0)
            _launch(
                _g28c2_rdft_w_kernel, "g28c2_rdft_w",
                (triton.cdiv(P, BP1), kc * H, F_PAD // BF_TILE),
                (x, tab["er"], tab["ei"], xr, xi, C, C_k, T, k0, P),
                dict(H=H, W=W, W_PAD=W_PAD, F=F_bins, F_PAD=F_PAD, BF=BF_TILE, GROUP=g, FILM=film, BP=BP1,
                     PREC=prec, num_warps=c["NW1"], num_stages=1),
            )
            _launch(
                _g28c2_toeplitz_h_kernel, "g28c2_toeplitz_h",
                (triton.cdiv(P, BP2), kc * F_bins, triton.cdiv(H, BH)),
                (kr, ki, xr, xi, yr, yi, P, k0),
                dict(H=H, KH=KH, CROP_H=int(crop_h), F=F_bins, BH=BH, BU=BU, BP=BP2, PREC=prec,
                     num_warps=c["NW2"], num_stages=1),
            )
            _launch(
                _g28c2_irdft_w_kernel, "g28c2_irdft_w",
                (triton.cdiv(P, BP3), kc * H),
                (yr, yi, x, sc, tab["ar"], tab["ai"], out, C, C_k, T, k0, P),
                dict(H=H, W=W, W_PAD=W_PAD, F=F_bins, F_PAD=F_PAD, BF=BF_TILE, GROUP=g, FILM=film, BP=BP3,
                     PREC=prec, HAS_SC=has_sc, num_warps=c["NW3"], num_stages=1),
            )
        return out


def _check_shapes(
    x: torch.Tensor,
    kr: torch.Tensor,
    film: bool,
    sc: torch.Tensor | None = None,
    ki: torch.Tensor | None = None,
    *,
    N: int | None = None,
) -> None:
    _check_storage_bounds(x, "x")
    _check_storage_bounds(kr, "kr")
    if ki is not None:
        _check_storage_bounds(ki, "ki")
    if sc is not None:
        _check_storage_bounds(sc, "shortcut")
    if x.ndim != 5:
        raise ValueError(f"expected x [B, C, T, H, W], got {tuple(x.shape)}")
    if kr.ndim != 3:
        raise ValueError(f"expected kr [N_k, F, KH], got {tuple(kr.shape)}")
    if ki is not None and (ki.ndim != 3 or tuple(ki.shape) != tuple(kr.shape)):
        raise ValueError(f"expected ki shape == kr shape {tuple(kr.shape)}, got {tuple(ki.shape)}")
    if N is not None and (int(N) < 2 or int(kr.shape[1]) != int(N) // 2 + 1 or int(kr.shape[2]) < 1):
        raise ValueError(f"expected kr shape [N_k, {int(N) // 2 + 1}, KH>=1] for N={N}, got {tuple(kr.shape)}")
    if kr.device != x.device or (ki is not None and ki.device != x.device):
        raise ValueError(f"spectrum device ({kr.device}) != input device ({x.device})")
    if sc is not None and sc.device != x.device:
        raise ValueError(f"shortcut device ({sc.device}) != input device ({x.device})")
    B, C = int(x.shape[0]), int(x.shape[1])
    N_k = int(kr.shape[0])
    C_k = (0 if B == 0 else N_k // B) if film else N_k
    if (B == 0 and N_k == 0) and C > 0:
        pass
    elif C_k <= 0 or C % C_k != 0 or (film and N_k != B * C_k):
        raise ValueError(f"invalid grouping: C={C}, N_k={N_k}, film={film}")
    if sc is not None and int(sc.numel()) != C:
        raise ValueError(f"expected shortcut with {C} elements, got shape {tuple(sc.shape)}")


def hyena72_conv_khat(
    x: torch.Tensor,
    kr: torch.Tensor,
    ki: torch.Tensor,
    shortcut: torch.Tensor | None,
    crop_h: int,
    crop_w: int,
    N: int,
    *,
    film: bool = False,
    strict: bool = False,
    spec_budget_bytes: int = DEFAULT_SPEC_BUDGET_BYTES,
    cfg: dict[str, int] | None = None,
) -> torch.Tensor:
    """Forward from a precomputed K^ spectrum (no autograd). Output dtype == x dtype."""
    _check_shapes(x, kr, film, shortcut, ki, N=int(N))
    x = _resolve(x).contiguous()
    kr = _resolve(kr).contiguous()
    ki = _resolve(ki).contiguous()
    sc = None if shortcut is None else _resolve(shortcut).contiguous()
    if x.numel() == 0:
        return torch.empty_like(x, memory_format=torch.contiguous_format)
    H, W = int(x.shape[3]), int(x.shape[4])
    triton_geom_ok = (
        0 < H <= MAX_HW and 0 < W <= MAX_HW and int(crop_h) >= 0 and int(crop_w) >= 0 and (int(N) // 2 + 1) <= 128
    )
    if (
        x.is_cuda and _HAS_TRITON and triton_geom_ok
        and torch._guards.detect_fake_mode() is None
        and not any(_is_fake_tensor(t) or t.is_meta for t in (x, kr, ki, sc) if t is not None)
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and kr.dtype == torch.float32 and ki.dtype == torch.float32
    ):
        _bump("hy72_fwd_triton")
        return _triton_toeplitz_fwd(
            _aligned(x), _aligned(kr), _aligned(ki), None if sc is None else _aligned(sc.reshape(-1)),
            crop_h, crop_w, N, film=film, strict=strict, spec_budget_bytes=spec_budget_bytes, cfg=cfg,
        )
    _bump("hy72_fwd_torch_cpu")
    y = toeplitz_conv_torch(x, kr, ki, sc, crop_h, crop_w, N, film=film,
                            compute_dtype=torch.float64 if x.dtype == torch.float64 else torch.float32)
    return y.to(x.dtype)


# ---- autograd-capable custom op ---------------------------------------------------------------------------------


def _validate_hyena72_op_inputs(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor | None, crop_h: int, crop_w: int
) -> tuple[int, int, int, int, int]:
    _check_storage_bounds(x, "x")
    _check_storage_bounds(k, "k")
    if shortcut is not None:
        _check_storage_bounds(shortcut, "shortcut")
    if x.ndim != 5:
        raise ValueError(f"expected x [B, C, T, H, W], got {tuple(x.shape)}")
    if k.ndim != 4:
        raise ValueError(f"expected k [Bk, C_k, KH, KW], got {tuple(k.shape)}")
    if k.device != x.device or (shortcut is not None and shortcut.device != x.device):
        raise ValueError(f"x ({x.device}), k ({k.device}), and shortcut must share one device")
    B, C, _T, H, W = (int(s) for s in x.shape)
    Bk, C_k, KH, KW = (int(s) for s in k.shape)
    if C <= 0 or C_k <= 0 or C % C_k != 0:
        raise ValueError(f"invalid channel grouping C={C}, C_k={C_k}")
    if KH <= 0 or KW <= 0 or H <= 0 or W <= 0 or int(crop_h) < 0 or int(crop_w) < 0 or int(crop_h) >= KH or int(crop_w) >= KW:
        raise ValueError(f"invalid spatial/crop dims H={H}, W={W}, KH={KH}, KW={KW}, crop=({crop_h}, {crop_w})")
    if Bk not in (1, B):
        raise ValueError(f"FiLM filter batch Bk={Bk} must be 1 or equal B={B}")
    if shortcut is not None and int(shortcut.numel()) != C:
        raise ValueError(f"expected shortcut with {C} elements, got shape {tuple(shortcut.shape)}")
    return B, Bk, C_k, KH, KW


@torch.library.custom_op("g28c2::hyena72_fftconv2d", mutates_args=())
def hyena72_fftconv2d_op(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int, strict: bool
) -> torch.Tensor:
    _B, Bk, _C_k, _KH, KW = _validate_hyena72_op_inputs(x, k, shortcut, crop_h, crop_w)
    if x.numel() == 0:
        return torch.empty_like(x, memory_format=torch.contiguous_format)
    N = alias_free_fft_len(int(x.shape[-1]), KW, crop_w)
    khat_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    kr, ki = compute_khat(k, N, out_dtype=khat_dt)
    return hyena72_conv_khat(x, kr, ki, shortcut, crop_h, crop_w, N, film=(Bk > 1), strict=strict)


@hyena72_fftconv2d_op.register_fake
def _hyena72_fftconv2d_fake(x, k, shortcut, crop_h, crop_w, strict):  # noqa: ANN001
    _validate_hyena72_op_inputs(x, k, shortcut, crop_h, crop_w)
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _dk_fft_correlation(x: torch.Tensor, dy: torch.Tensor, Bk: int, C_k: int, KH: int, KW: int,
                        crop_h: int, crop_w: int, chunk_bytes: int = 256 * 1024 * 1024) -> torch.Tensor:
    """dK[bk, ck, a, b] = sum_{planes of group ck} sum_{u,v} dy[a - crop_h + u, b - crop_w + v] x[u, v]  (FP32/FP64)."""
    with _no_autocast(x.device):
        B, C, T, H, W = (int(s) for s in x.shape)
        g = C // C_k
        MH = 2 * H
        MW = 2 * W
        work_dt = torch.float64 if (x.dtype == torch.float64 or dy.dtype == torch.float64) else torch.float32
        dk = torch.zeros((Bk, C_k, KH, KW), device=x.device, dtype=work_dt)
        a = torch.arange(KH, device=x.device) - crop_h
        bb = torch.arange(KW, device=x.device) - crop_w
        va = (a.abs() <= H - 1)
        vb = (bb.abs() <= W - 1)
        ia = torch.remainder(a, MH)
        ib = torch.remainder(bb, MW)
        cpx_bytes = 16 if work_dt == torch.float64 else 8
        per_ck = B * g * T * MH * (MW // 2 + 1) * cpx_bytes * 3
        step = int(max(1, min(C_k, chunk_bytes // max(1, per_ck))))
        for c0 in range(0, C_k, step):
            c1 = min(C_k, c0 + step)
            xs = x[:, c0 * g : c1 * g].to(work_dt)
            ds = dy[:, c0 * g : c1 * g].to(work_dt)
            fx = torch.fft.rfft2(xs, s=(MH, MW), dim=(3, 4))
            fd = torch.fft.rfft2(ds, s=(MH, MW), dim=(3, 4))
            cor = torch.fft.irfft2(fd * fx.conj(), s=(MH, MW), dim=(3, 4))            # [B, cg, T, MH, MW]
            cor = cor.view(B, c1 - c0, g, T, MH, MW).sum(dim=(2, 3))                   # [B, cc, MH, MW]
            if Bk == 1:
                cor = cor.sum(dim=0, keepdim=True)
            blk = cor[:, :, ia][:, :, :, ib]                                           # [Bk, cc, KH, KW]
            blk = blk * (va[:, None] & vb[None, :]).to(blk.dtype)
            dk[:, c0:c1] = blk
        return dk


def _hyena72_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, k, shortcut, crop_h, crop_w, strict = inputs
    ctx.save_for_backward(x, k, shortcut)
    ctx.crop_h = int(crop_h)
    ctx.crop_w = int(crop_w)
    ctx.strict = bool(strict)


def _hyena72_backward(ctx: Any, dy: torch.Tensor | None):
    x, k, shortcut = ctx.saved_tensors
    if dy is None:
        return (None, None, None, None, None, None)
    if dy._is_zerotensor():
        dx = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        dk = torch.zeros_like(k) if ctx.needs_input_grad[1] else None
        dsc = torch.zeros_like(shortcut) if ctx.needs_input_grad[2] else None
        return (dx, dk, dsc, None, None, None)
    _bump("hy72_bwd")
    dy = _resolve(dy).contiguous()
    x = _resolve(x)
    B, C, T, H, W = (int(s) for s in x.shape)
    Bk, C_k, KH, KW = (int(s) for s in k.shape)
    dx = dk = dsc = None
    if ctx.needs_input_grad[0]:
        k_flip = _resolve(k).flip(-1, -2)
        dx = hyena72_fftconv2d_op(dy, k_flip, shortcut, KH - 1 - ctx.crop_h, KW - 1 - ctx.crop_w, ctx.strict).to(x.dtype)
    if ctx.needs_input_grad[1]:
        dk = _dk_fft_correlation(x, dy, Bk, C_k, KH, KW, ctx.crop_h, ctx.crop_w).to(k.dtype)
    if ctx.needs_input_grad[2]:
        acc_dt = (
            torch.float64
            if (x.dtype == torch.float64 or dy.dtype == torch.float64 or shortcut.dtype == torch.float64)
            else torch.float32
        )
        dsc = (dy.to(acc_dt) * x.to(acc_dt)).sum(dim=(0, 2, 3, 4)).to(shortcut.dtype).view_as(shortcut)
    return (dx, dk, dsc, None, None, None)


hyena72_fftconv2d_op.register_autograd(_hyena72_backward, setup_context=_hyena72_setup_ctx)

_G28C2_AUTOCAST_LIB = torch.library.Library("g28c2", "IMPL")


def _hyena72_fftconv2d_autocast_cuda(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    strict: bool,
) -> torch.Tensor:
    if x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = x.to(torch.get_autocast_dtype("cuda"))
    with torch.amp.autocast("cuda", enabled=False):
        return hyena72_fftconv2d_op(x, k, shortcut, crop_h, crop_w, strict)


_G28C2_AUTOCAST_LIB.impl("hyena72_fftconv2d", _hyena72_fftconv2d_autocast_cuda, "AutocastCUDA")


# ---- eval-mode K^ cache ------------------------------------------------------------------------------------------


def _safe_version(t: torch.Tensor) -> int | None:
    if t.is_inference():
        return None
    try:
        return int(t._version)
    except Exception:  # inference tensors carry no version counter -> never cache
        return None


def _tensor_token(t: torch.Tensor) -> tuple[Any, ...] | None:
    """Identity-mutation token: changes on in-place ops (`_version`), `.data = ...` / `.set_(...)`, and view flags."""
    if _is_fake_tensor(t) or t.is_meta:
        return None
    v = _safe_version(t)
    if v is None:
        return None
    is_zt = bool(t._is_zerotensor())
    ptr = 0 if (is_zt or t.numel() == 0) else int(t.data_ptr())
    return (
        v, ptr, t.dtype, tuple(int(s) for s in t.shape), tuple(int(s) for s in t.stride()),
        t.device, bool(t.is_neg()), bool(t.is_conj()), is_zt,
    )


@dataclasses.dataclass
class _KhatEntry:
    k_ref: Any
    k_tok: tuple[Any, ...]
    sc_ref: Any
    sc_tok: tuple[Any, ...] | None
    # Keep the original allocations alive across .data rebinds without retaining autograd graphs.
    k_storage: torch.Tensor
    sc_storage: torch.Tensor | None
    N: int
    crop_h: int
    crop_w: int
    absorbed: bool
    kr: torch.Tensor
    ki: torch.Tensor
    stream_id: int | None = None


def _is_capturing(dev: torch.device) -> bool:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_current_stream_capturing())


def _touch_cuda_stream(t: torch.Tensor | None, created_sid: int | None) -> None:
    if t is not None and t.is_cuda:
        with torch.cuda.device(t.device):
            if not torch.cuda.is_current_stream_capturing():
                cs = torch.cuda.current_stream(t.device)
                if created_sid != cs.cuda_stream:
                    t.record_stream(cs)
                    if created_sid is not None:
                        torch.cuda.synchronize(t.device)


class KhatCache:
    """Bounded identity-keyed cache of K^ spectra. A hit requires the SAME live filter tensor object at the SAME
    `_tensor_token` (weakref + version + ptr/shape/stride/dtype/device/view-flags), so recycled allocations or `.data`
    rebinds (including `_neg_view` / `ZeroTensor`) can never alias."""

    def __init__(self, capacity: int = 32) -> None:
        self.capacity = int(capacity)
        self._entries: list[_KhatEntry] = []
        self._captured_pins: collections.OrderedDict[int, torch.Tensor] = collections.OrderedDict()
        self._lock = threading.Lock()

    def _pin_captured_khat(self, kr: torch.Tensor, ki: torch.Tensor) -> None:
        for t in (kr, ki):
            self._captured_pins[id(t)] = t

    def _release_captured_khat_pins(self) -> None:
        if not self._captured_pins:
            return
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            devs = {t.device for t in self._captured_pins.values() if t.is_cuda}
            if any(_is_capturing(d) for d in devs):
                return
            for d in devs:
                try:
                    torch.cuda.synchronize(d)
                except Exception:
                    pass
        self._captured_pins.clear()

    def clear(self, *, release_captured_pins: bool = False) -> None:
        with self._lock:
            self._entries.clear()
            if release_captured_pins:
                self._release_captured_khat_pins()

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, k: torch.Tensor, sc: torch.Tensor | None, N: int, crop_h: int, crop_w: int,
               allow_absorb: bool, *, expected_c: int | None = None) -> tuple[torch.Tensor, torch.Tensor, bool] | None:
        _check_storage_bounds(k, "k")
        if sc is not None:
            _check_storage_bounds(sc, "shortcut")
            C_k = int(k.shape[1])
            if C_k <= 0 or int(sc.numel()) % C_k != 0 or (expected_c is not None and int(sc.numel()) != int(expected_c)):
                raise ValueError(f"invalid shortcut shape {tuple(sc.shape)} for C_k={C_k}, expected_c={expected_c}")
        if torch._guards.detect_fake_mode() is not None or (sc is not None and (_is_fake_tensor(sc) or sc.is_meta)):
            return None
        kt = _tensor_token(k)
        if kt is None or (k.requires_grad and torch.is_grad_enabled()):
            return None
        st = _tensor_token(sc) if sc is not None else None
        ch, cw = int(crop_h), int(crop_w)
        capturing = _is_capturing(k.device)
        with self._lock:
            for e in self._entries:
                if e.k_ref() is k and e.k_tok == kt and e.N == N:
                    if e.absorbed:
                        if (not allow_absorb or sc is None or st is None or e.sc_ref() is not sc or e.sc_tok != st
                                or e.crop_h != ch or e.crop_w != cw):
                            continue
                    if capturing:
                        self._pin_captured_khat(e.kr, e.ki)
                    else:
                        _touch_cuda_stream(e.kr, e.stream_id)
                        _touch_cuda_stream(e.ki, e.stream_id)
                    _bump("hy72_khat_cache_hit")
                    return e.kr, e.ki, e.absorbed
        _bump("hy72_khat_cache_miss")
        absorbed = False
        if (allow_absorb and sc is not None and st is not None and int(k.shape[0]) == 1 and not capturing
                and 0 <= ch < int(k.shape[2]) and 0 <= cw < int(k.shape[3])):
            C_k = int(k.shape[1])
            s2 = _resolve(sc).detach().reshape(C_k, -1)
            absorbed = bool((s2 == s2[:, :1]).all().item())
        with torch.inference_mode(False), torch.no_grad():
            kr, ki = compute_khat(k, N, shortcut=sc, crop_h=ch, crop_w=cw, absorb_shortcut=absorbed)
        with self._lock:
            if capturing:
                self._pin_captured_khat(kr, ki)
            if capturing or self.capacity <= 0:
                return kr, ki, absorbed
            sid = torch.cuda.current_stream(k.device).cuda_stream if k.is_cuda else None
            entry = _KhatEntry(
                weakref.ref(k), kt, weakref.ref(sc) if sc is not None else None, st,
                k.detach(), sc.detach() if sc is not None else None, N, ch, cw, absorbed, kr, ki, sid,
            )
            self._entries.append(entry)
            self._entries = [e for e in self._entries if e.k_ref() is not None][-self.capacity :]
        return kr, ki, absorbed


KHAT_CACHE = KhatCache()
_CAPTURED_KHAT_PINS = KHAT_CACHE._captured_pins
_pin_captured_khat = KHAT_CACHE._pin_captured_khat
_release_captured_khat_pins = KHAT_CACHE._release_captured_khat_pins


def _hyena72_needs_dispatch(x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor | None) -> bool:
    return (
        torch.compiler.is_compiling() or torch._guards.detect_fake_mode() is not None
        or _is_fake_tensor(x) or x.is_meta or _is_fake_tensor(k) or k.is_meta
        or (shortcut is not None and (_is_fake_tensor(shortcut) or shortcut.is_meta))
    )


def _hyena72_shortcut(x: torch.Tensor, shortcut: torch.Tensor | None) -> torch.Tensor:
    if shortcut is not None:
        return shortcut
    # Leave malformed ranks to _validate_hyena72_op_inputs in the custom op.
    channels = int(x.shape[1]) if x.ndim >= 2 else 0
    return x.new_zeros((channels,), dtype=torch.float64 if x.dtype == torch.float64 else torch.float32)


def hyena72_fftconv2d(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor | None,
    crop_h: int,
    crop_w: int,
    *,
    allow_reduced_precision: bool = True,
    use_cache: bool = True,
    absorb_shortcut: bool = True,
) -> torch.Tensor:
    """Public entry: autograd op when gradients are needed, cached-K^ eval path otherwise."""
    if x.is_cuda and torch.is_autocast_enabled("cuda") and x.dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = x.to(torch.get_autocast_dtype("cuda"))
    if _hyena72_needs_dispatch(x, k, shortcut):
        sc = _hyena72_shortcut(x, shortcut)
        return hyena72_fftconv2d_op(x, k, sc, int(crop_h), int(crop_w), not bool(allow_reduced_precision))
    B, Bk, _C_k, _KH, KW = _validate_hyena72_op_inputs(x, k, shortcut, crop_h, crop_w)
    strict = not bool(allow_reduced_precision)
    N = alias_free_fft_len(int(x.shape[-1]), KW, crop_w)
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or k.requires_grad or (shortcut is not None and shortcut.requires_grad)
    )
    film = Bk > 1
    if needs_grad:
        sc = _hyena72_shortcut(x, shortcut)
        return hyena72_fftconv2d_op(x, k, sc, int(crop_h), int(crop_w), strict)
    hit = (
        KHAT_CACHE.lookup(k, shortcut, N, crop_h, crop_w, absorb_shortcut and not film, expected_c=int(x.shape[1]))
        if (use_cache and x.dtype != torch.float64)
        else None
    )
    if hit is not None:
        kr, ki, absorbed = hit
        _bump("hy72_fwd_cached_khat")
        return hyena72_conv_khat(x, kr, ki, None if absorbed else shortcut, crop_h, crop_w, N,
                                 film=film, strict=strict)
    kr, ki = compute_khat(k, N, out_dtype=torch.float64 if x.dtype == torch.float64 else torch.float32)
    return hyena72_conv_khat(x, kr, ki, shortcut, crop_h, crop_w, N, film=film, strict=strict)


# ---- reversible router installation -------------------------------------------------------------------------------


def router_eligible(
    x: torch.Tensor, k: torch.Tensor, crop_h: int, crop_w: int, *, min_hw: int = 65, min_t: int = 1
) -> bool:
    """True for CUDA geometries where upstream would hit the FP32 cuFFT fallback (H or W > 64) and we are exact."""
    if not (_HAS_TRITON and x.is_cuda and x.ndim == 5 and k.ndim == 4):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    B, C, T, H, W = (int(s) for s in x.shape)
    Bk, C_k, KH, KW = (int(s) for s in k.shape)
    if max(H, W) < int(min_hw) or T < int(min_t):
        return False
    if C_k <= 0 or C % C_k != 0 or Bk not in (1, B):
        return False
    return _hw_eligible(H, W, KH, KW, int(crop_h), int(crop_w)) > 0


_TLS_ARP = threading.local()


@contextlib.contextmanager
def _mixer_arp_scope(arp: bool):
    prev = getattr(_TLS_ARP, "arp", None)
    _TLS_ARP.arp = bool(arp)
    try:
        yield
    finally:
        _TLS_ARP.arp = prev


def _resolve_arp(handle_arp: bool | None) -> bool:
    if handle_arp is not None:
        return bool(handle_arp)
    v = getattr(_TLS_ARP, "arp", None)
    return True if v is None else bool(v)


_HY72_LOCK = threading.RLock()
_HY72_GEN_COUNTER = itertools.count(1)
_HY72_STACK: list[tuple[list[bool], bool | None, int, int, int]] = []
_HY72_PATCHES: dict[tuple[int, str], tuple[Any, str, Any, Any]] = {}


def _hy72_active_top() -> tuple[bool | None, int, int, int] | None:
    for i in range(len(_HY72_STACK) - 1, -1, -1):
        tok, arp, mhw, mt, gid = _HY72_STACK[i]
        if tok[0]:
            return arp, mhw, mt, gid
    return None


def _hy72_drop_tok(tok: list[bool]) -> None:
    # Immediate lock-free deactivation + non-blocking unpatch cleanup when `_HY72_LOCK` is not held by another thread.
    tok[0] = False
    if _HY72_LOCK.acquire(blocking=False):
        try:
            _hy72_maybe_unpatch()
        finally:
            _HY72_LOCK.release()


def _hy72_patch_target(obj: Any, attr: str, build_fn: Callable[[Any], Any]) -> None:
    key = (id(obj), attr)
    cur = obj.__dict__[attr] if isinstance(obj, type) else getattr(obj, attr)
    if key in _HY72_PATCHES:
        _o, _a, _orig, our_w = _HY72_PATCHES[key]
        if cur is not our_w and cur is _orig:
            setattr(obj, attr, our_w)
        return
    our_w = build_fn(cur)
    _HY72_PATCHES[key] = (obj, attr, cur, our_w)
    setattr(obj, attr, our_w)


def _hy72_maybe_unpatch() -> None:
    _HY72_STACK[:] = [it for it in _HY72_STACK if it[0][0]]
    if _HY72_STACK:
        return
    for key in list(_HY72_PATCHES.keys()):
        obj, attr, orig, our_w = _HY72_PATCHES[key]
        cur = obj.__dict__.get(attr) if isinstance(obj, type) else getattr(obj, attr, None)
        if cur is our_w:
            setattr(obj, attr, orig)
            del _HY72_PATCHES[key]
    KHAT_CACHE.clear(release_captured_pins=False)


class Hyena72Handle:
    """Refcounted, buried-wrapper-safe, copy-safe reversible install of the 72^2 conv into `hyena_nd` and `G28-B1`."""

    def __init__(self, allow_reduced_precision: bool | None = None, min_hw: int = 65, min_t: int = 1) -> None:
        self.allow_reduced_precision = allow_reduced_precision
        self.min_hw = int(min_hw)
        self.min_t = max(1, int(min_t))
        self._tok: list[bool] = [False]
        self._fin: weakref.finalize | None = None

    @property
    def installed(self) -> bool:
        return bool(self._tok[0])

    def __copy__(self) -> "Hyena72Handle":
        return Hyena72Handle(self.allow_reduced_precision, self.min_hw, self.min_t)

    def __deepcopy__(self, memo: Any) -> "Hyena72Handle":
        return Hyena72Handle(self.allow_reduced_precision, self.min_hw, self.min_t)

    def _effective_arp(self) -> bool:
        return _resolve_arp(self.allow_reduced_precision)

    @staticmethod
    def _make_router(original: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        @functools.wraps(original)
        def _g28c2_hyena72_router(x, k, shortcut, crop_h, crop_w):  # noqa: ANN001
            top = _hy72_active_top()
            if top is None:
                return original(x, k, shortcut, crop_h, crop_w)
            arp_cfg, min_hw, min_t, _gid = top
            if router_eligible(x, k, crop_h, crop_w, min_hw=min_hw, min_t=min_t):
                arp = _resolve_arp(arp_cfg)
                if _hyena72_needs_dispatch(x, k, shortcut):
                    sc = _hyena72_shortcut(x, shortcut)
                    return hyena72_fftconv2d_op(x, k, sc, int(crop_h), int(crop_w), not arp)
                _bump("hy72_router_taken")
                return hyena72_fftconv2d(x, k, shortcut, int(crop_h), int(crop_w), allow_reduced_precision=arp)
            _bump("hy72_router_fallthrough")
            return original(x, k, shortcut, crop_h, crop_w)

        _g28c2_hyena72_router._g28c2_original = original  # type: ignore[attr-defined]
        return _g28c2_hyena72_router

    def install(self) -> "Hyena72Handle":
        with _HY72_LOCK:
            if self._tok[0]:
                return self
            _HY72_STACK[:] = [it for it in _HY72_STACK if it[0][0]]
            from second_opt.vos import hyena_nd as hn

            _hy72_patch_target(hn, "_hyena640_fftconv2d_fwd_op", self._make_router)
            if hasattr(hn, "HyenaND3D") and hasattr(hn.HyenaND3D, "_forward_from_qkv"):
                def _build_ff(orig_ff):  # noqa: ANN001, ANN202
                    @functools.wraps(orig_ff)
                    def _forward_from_qkv(self_hy, *a, **kw):  # noqa: ANN001
                        if _hy72_active_top() is None:
                            return orig_ff(self_hy, *a, **kw)
                        prev_arp = getattr(_TLS_ARP, "arp", None)
                        _TLS_ARP.arp = bool(getattr(self_hy, "allow_reduced_precision", True))
                        try:
                            return orig_ff(self_hy, *a, **kw)
                        finally:
                            _TLS_ARP.arp = prev_arp
                    return _forward_from_qkv

                _hy72_patch_target(hn.HyenaND3D, "_forward_from_qkv", _build_ff)
            try:
                from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28
            except Exception:  # pragma: no cover
                g28 = None
            if g28 is not None:
                _hy72_patch_target(g28, "_hyena640_fftconv2d_fwd_op", self._make_router)
                eng = g28.FlagshipV3StreamEngine

                def _build_pop(orig_pop):  # noqa: ANN001, ANN202
                    @functools.wraps(orig_pop)
                    def _populate_hyena_derived(self_eng, mixer, B, Hp, Wp, device, dtype):  # noqa: ANN001
                        d = orig_pop(self_eng, mixer, B, Hp, Wp, device, dtype)
                        top = _hy72_active_top()
                        if (
                            top is not None
                            and top[2] <= 1
                            and d.get("ks_ri_cufft") is not None
                            and max(int(Hp), int(Wp)) >= top[1]
                            and d.get("kf_nvsubq") is None
                            and torch.device(device).type == "cuda"
                        ):
                            kh = d["kern_hw"]
                            if _hw_eligible(int(Hp), int(Wp), int(kh.shape[-2]), int(kh.shape[-1]), int(Hp) - 1, int(Wp) - 1):
                                d["ks_ri_cufft"] = None
                                d["cufft_hw"] = None
                                N_w = alias_free_fft_len(int(Wp), int(kh.shape[-1]), int(Wp) - 1)
                                hit = KHAT_CACHE.lookup(kh, d["shortcut"], N_w, int(Hp) - 1, int(Wp) - 1,
                                                        allow_absorb=(int(kh.shape[0]) == 1))
                                if hit is not None:
                                    self_eng._g28c2_derived_khat_pins = [hit[0], hit[1]]
                                    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                                        cg_pins = getattr(self_eng, "_g28c2_cg_khat_pins", None)
                                        if cg_pins is None:
                                            cg_pins = []
                                            self_eng._g28c2_cg_khat_pins = cg_pins
                                        cg_pins.extend((hit[0], hit[1]))
                        return d
                    return _populate_hyena_derived

                def _build_step(orig_step):  # noqa: ANN001, ANN202
                    @functools.wraps(orig_step)
                    def _hyena_step(self_eng, idx, mixer, h_in, step_t):  # noqa: ANN001
                        if _hy72_active_top() is None:
                            return orig_step(self_eng, idx, mixer, h_in, step_t)
                        prev_arp = getattr(_TLS_ARP, "arp", None)
                        _TLS_ARP.arp = bool(getattr(mixer, "allow_reduced_precision", True))
                        try:
                            return orig_step(self_eng, idx, mixer, h_in, step_t)
                        finally:
                            _TLS_ARP.arp = prev_arp
                    return _hyena_step

                def _build_cg_key(orig_ck):  # noqa: ANN001, ANN202
                    @functools.wraps(orig_ck)
                    def _make_cg_key(self_eng, *a, **kw):  # noqa: ANN001
                        k0 = orig_ck(self_eng, *a, **kw)
                        top = _hy72_active_top()
                        return k0 if top is None else (*k0, ("hy72", top))
                    return _make_cg_key

                def _build_wsig(orig_ws):  # noqa: ANN001, ANN202
                    @functools.wraps(orig_ws)
                    def _hyena_weight_sig(self_eng, *a, **kw):  # noqa: ANN001
                        s0 = orig_ws(self_eng, *a, **kw)
                        top = _hy72_active_top()
                        return s0 if top is None else (*s0, ("hy72", top))
                    return _hyena_weight_sig

                _hy72_patch_target(eng, "_populate_hyena_derived", _build_pop)
                _hy72_patch_target(eng, "_hyena_step", _build_step)
                _hy72_patch_target(eng, "_make_cg_key", _build_cg_key)
                _hy72_patch_target(eng, "_hyena_weight_sig", _build_wsig)

            self._tok = [True]
            _HY72_STACK.append((self._tok, self.allow_reduced_precision, self.min_hw, self.min_t, next(_HY72_GEN_COUNTER)))
            self._fin = weakref.finalize(self, _hy72_drop_tok, self._tok)
            return self

    def uninstall(self) -> None:
        with _HY72_LOCK:
            self._tok[0] = False
            if self._fin is not None:
                self._fin.detach()
                self._fin = None
            _hy72_maybe_unpatch()

    def __enter__(self) -> "Hyena72Handle":
        return self.install()

    def __exit__(self, *exc: Any) -> None:
        self.uninstall()


def install_hyena72(allow_reduced_precision: bool | None = None, min_hw: int = 65, min_t: int = 1) -> Hyena72Handle:
    return Hyena72Handle(allow_reduced_precision, min_hw, min_t).install()


# =============================================================================
# 2. Stage A: 0.0-ULP evaluator hygiene for the LIVE Walnut `eval_vos_streaming.py` (read-only, class-level drop-in)
# =============================================================================
#
# A1  slice `[:, -n_new:]` right after every `_run_model_batch` -> `_align_ml` upsampling, hflip un-flipping, conf-clamped
#     / mean / FP64 Hellinger fusion and the `(1 - w) * base + w * ms` blend run on n_new frames instead of T' (all of
#     them are per-frame / per-pixel ops, so the kept frames are bit-identical);
# A2  identity-keyed GPU uint8 frame ring (weakref + version: 0 stale / cross-video reuse) + one stacked gather, so
#     each RGB frame crosses PCIe once instead of once per window it appears in; per-adapter device prompt cache;
# A3  batched quality stats: ONE D2H for (area, occ, pred_iou) of every frame of every object in a batched group, plus
#     one batched masked-select + one D2H for the `prob[fg].mean()` confidences (reduced on fresh contiguous segments,
#     i.e. the exact upstream reduction) -> <= 3 syncs per group instead of ~5 per frame per object;
# A4  `compute_causal_pair_corr` memoised on (prev, cur) frame identity -> computed once per video frame, not per object.

import importlib.util
import types


def load_live_eval_module(path: str | Path | None = None, name: str = "g28c2_live_eval_vos_streaming") -> types.ModuleType:
    """Import Walnut's live evaluator read-only (local `second_opt` pre-imported so its sys.path insert cannot shadow it)."""
    import second_opt.vos.data  # noqa: F401
    import second_opt.vos.metrics  # noqa: F401
    import second_opt.vos.model_soup  # noqa: F401
    import second_opt.vos.regional_compile  # noqa: F401

    cand = [Path(path)] if path is not None else list(LIVE_EVAL_PATHS)
    src = next((p for p in cand if p.exists()), None)
    if src is None:
        raise FileNotFoundError(f"live eval_vos_streaming.py not found in {cand}")
    if name in sys.modules and getattr(sys.modules[name], "__file__", None) == str(src):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(src))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.path[:] = saved
    return mod


class _CachedFrame:
    """Keep the original allocation across .data rebinds without keeping the frame object alive."""

    def __init__(self, frame: torch.Tensor, tok: tuple[Any, ...]) -> None:
        self.ref = weakref.ref(frame)
        self.tok = tok
        self.storage = frame.detach()

    def matches(self, frame: torch.Tensor, tok: tuple[Any, ...] | None) -> bool:
        return self.ref() is frame and self.tok == tok


@dataclasses.dataclass
class _RingEntry:
    frame: _CachedFrame
    slot: int
    tick: int


class GpuFrameRing:
    """Bounded device cache of uint8 RGB frames keyed by CPU tensor identity (weakref) + version counter.

    A hit requires the very same live CPU tensor object with an unchanged version, so a recycled `id()` / data_ptr or a
    frame of another video can never alias; dead weakrefs and ephemeral unversioned (`is_inference()`) frames release
    their slots cleanly. Gather is one `torch.stack` of slot views (no host->device index copy), or a direct stack+upload
    whenever any frame in the window is an unversioned inference tensor."""

    def __init__(self, device: torch.device, capacity: int = 64) -> None:
        self.device = torch.device(device)
        self.capacity = max(1, int(capacity))
        self.buf: torch.Tensor | None = None
        self._by_id: dict[int, _RingEntry] = {}
        self._free: list[int] = []
        self._ephemeral: collections.deque[int] = collections.deque()
        self._tick = 0
        self.uploads = 0
        self.hits = 0

    def clear(self) -> None:
        self._by_id.clear()
        self._ephemeral.clear()
        self._free = list(range(self.capacity))
        self.buf = None

    def _ensure(self, t: torch.Tensor) -> None:
        shape = tuple(int(s) for s in t.shape)
        if self.buf is None or tuple(self.buf.shape[1:]) != shape:
            with torch.inference_mode(False):
                self.buf = torch.empty((self.capacity, *shape), device=self.device, dtype=torch.uint8)
            self._by_id.clear()
            self._ephemeral.clear()
            self._free = list(range(self.capacity))

    def slot_of(self, t: torch.Tensor) -> int:
        if t.dtype != torch.uint8:
            raise TypeError(f"GpuFrameRing expects uint8 frames, got {t.dtype}")
        self._ensure(t)
        assert self.buf is not None
        self._tick += 1
        key = id(t)
        e = self._by_id.get(key)
        tok = _tensor_token(t)
        if e is not None and e.frame.matches(t, tok):
            e.tick = self._tick
            self.hits += 1
            return e.slot
        if e is not None:  # stale (dead or mutated) entry under a recycled id
            self._free.append(e.slot)
            del self._by_id[key]
        if not self._free and self._ephemeral:
            self._free.append(self._ephemeral.popleft())
        if not self._free:
            dead = [k for k, v in self._by_id.items() if v.frame.ref() is None]
            for k in dead:
                self._free.append(self._by_id.pop(k).slot)
        if not self._free:
            if not self._by_id:
                raise ValueError("GpuFrameRing has no free or evictable slots")
            k_lru = min(self._by_id, key=lambda k: self._by_id[k].tick)
            self._free.append(self._by_id.pop(k_lru).slot)
        slot = self._free.pop()
        self.buf[slot].copy_(t, non_blocking=False)
        self.uploads += 1
        if tok is not None:
            self._by_id[key] = _RingEntry(_CachedFrame(t, tok), slot, self._tick)
        else:
            self._ephemeral.append(slot)
        return slot

    def gather(self, windows: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
        """[B][T'] CPU uint8 (3, H, W) -> device uint8 [B, T', 3, H, W]."""
        for w in windows:
            for t in w:
                if t.dtype != torch.uint8:
                    raise TypeError(f"GpuFrameRing expects uint8 frames, got {t.dtype}")
        if self.device.type != "cuda" or any(_tensor_token(t) is None for w in windows for t in w):
            n_tot_direct = sum(len(w) for w in windows)
            if self.device.type == "cuda":
                self.uploads += n_tot_direct
            return torch.stack([torch.stack(list(w), dim=0) for w in windows], dim=0).to(
                device=self.device, dtype=torch.uint8
            )
        n_tot = sum(len(w) for w in windows)
        if n_tot > self.capacity:
            raise ValueError(f"GpuFrameRing capacity {self.capacity} < frames in one batched window ({n_tot})")
        # Pin every frame of this window before gathering: slot_of() never evicts a frame touched in this call.
        pinned: list[list[int]] = []
        guard = self._tick + 1
        for w in windows:
            pinned.append([self._slot_of_guarded(t, guard) for t in w])
        assert self.buf is not None
        return torch.stack([torch.stack([self.buf[s] for s in row], dim=0) for row in pinned], dim=0)

    def _slot_of_guarded(self, t: torch.Tensor, guard_tick: int) -> int:
        # LRU eviction picks the minimum tick; entries touched in this gather have tick >= guard_tick, and capacity >=
        # frames-per-call guarantees an untouched (older) victim always exists.
        return self.slot_of(t)


_PAIR_CORR_MEMO_CAP = 16


def _make_memo_corr(orig: Callable[[torch.Tensor, torch.Tensor], float]) -> Callable[[torch.Tensor, torch.Tensor], float]:
    """Memoize `compute_causal_pair_corr` on `(weakref, _tensor_token)` of `(prev_frame_u8, cur_frame_u8)`.

    Note: out-of-band raw buffer mutations via `.numpy()[:]` bypass PyTorch's `_version` counter and are unsupported."""
    memo: list[tuple[_CachedFrame, _CachedFrame, float]] = []
    lock = threading.Lock()

    def compute_causal_pair_corr(prev_frame_u8: torch.Tensor, cur_frame_u8: torch.Tensor) -> float:
        tp, tc = _tensor_token(prev_frame_u8), _tensor_token(cur_frame_u8)
        if tp is not None and tc is not None:
            with lock:
                for prev, cur, val in memo:
                    if prev.matches(prev_frame_u8, tp) and cur.matches(cur_frame_u8, tc):
                        _bump("stage_a_corr_memo_hit")
                        return val
        val = orig(prev_frame_u8, cur_frame_u8)
        _bump("stage_a_corr_computed")
        if tp is not None and tc is not None:
            with lock:
                memo.append((_CachedFrame(prev_frame_u8, tp), _CachedFrame(cur_frame_u8, tc), val))
                del memo[:-_PAIR_CORR_MEMO_CAP]
        return val

    compute_causal_pair_corr._g28c2_memo = memo  # type: ignore[attr-defined]
    return compute_causal_pair_corr


def frame_quality_from_stats(
    occ_logit: float,
    area: int,
    conf_mean: float | None,
    prompt_area_in: int,
    *,
    pred_iou: float | None,
    quality_source: str,
) -> tuple[float, float, int]:
    """Host replica of `compute_frame_quality` given pre-reduced (area, prob[fg].mean()) stats (bit-exact)."""
    occ_prob = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(occ_logit))))))
    if area < 4:
        return 0.0, occ_prob, area
    if prompt_area_in > 0:
        if area < 0.25 * prompt_area_in or area > 4.0 * prompt_area_in:
            return 0.0, occ_prob, area
    if quality_source == "pred_iou" and pred_iou is not None and math.isfinite(pred_iou):
        conf = max(0.0, min(1.0, float(pred_iou)))
    else:
        assert conf_mean is not None
        conf = conf_mean
    return float(occ_prob * conf), occ_prob, area


def _needs_conf(area: int, prompt_area_in: int, pred_iou: float | None, quality_source: str) -> bool:
    if area < 4:
        return False
    if prompt_area_in > 0 and (area < 0.25 * prompt_area_in or area > 4.0 * prompt_area_in):
        return False
    if quality_source == "pred_iou" and pred_iou is not None and math.isfinite(pred_iou):
        return False
    return True


def batched_quality_stats(
    items: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, str]],
) -> list[list[tuple[float, float, int, float, float | None]]]:
    """items: (ml_new [n, H, W], ol_new [n], piou_new [n] | None, eff_prompt_area, quality_source) per adapter.

    Returns per item, per frame: (q_score, occ_prob, area, occ_logit, pred_iou) bit-identical to upstream."""
    if not items:
        return []
    dev = items[0][0].device
    probs: list[torch.Tensor] = []
    fgs: list[torch.Tensor] = []
    stat_parts: list[torch.Tensor] = []
    for ml, ol, pi, _pa, _qs in items:
        prob = torch.sigmoid(ml.float())
        fg = prob >= 0.5
        probs.append(prob)
        fgs.append(fg)
        n = int(ml.shape[0])
        area = fg.reshape(n, -1).sum(dim=-1)
        pi_col = pi.detach().double().reshape(n) if pi is not None else torch.full((n,), float("nan"), dtype=torch.float64, device=dev)
        stat_parts.append(torch.stack([area.double(), ol.detach().double().reshape(n).to(dev), pi_col.to(dev)], dim=1))
    stats = torch.cat(stat_parts, dim=0).cpu()                                          # sync 1
    _bump("stage_a_d2h_syncs")
    rows = stats.tolist()
    need: list[tuple[int, int, int]] = []   # (item, frame, global row)
    r = 0
    per_item_rows: list[list[tuple[int, float, float | None]]] = []
    for ii, (ml, _ol, pi, pa, qs) in enumerate(items):
        lst = []
        for k in range(int(ml.shape[0])):
            area_f, occ_f, pi_f = rows[r]
            area = int(area_f)
            p_iou = float(pi_f) if pi is not None else None
            lst.append((area, float(occ_f), p_iou))
            if _needs_conf(area, pa, p_iou, qs):
                need.append((ii, k, r))
            r += 1
        per_item_rows.append(lst)
    conf_by_row: dict[int, float] = {}
    if need:
        sel_p = torch.cat([probs[ii][k].reshape(-1) for ii, k, _ in need], dim=0)
        sel_f = torch.cat([fgs[ii][k].reshape(-1) for ii, k, _ in need], dim=0)
        vals = sel_p[sel_f]                                                              # sync 2 (nonzero)
        sizes = [per_item_rows[ii][k][0] for ii, k, _ in need]
        segs = torch.split(vals, sizes)
        means = torch.stack([s.clone().mean() for s in segs]).cpu().tolist()            # sync 3
        _bump("stage_a_d2h_syncs", 2)
        for (ii, k, rr), mval in zip(need, means):
            conf_by_row[rr] = float(mval)
    out: list[list[tuple[float, float, int, float, float | None]]] = []
    r = 0
    for ii, (ml, _ol, _pi, pa, qs) in enumerate(items):
        lst2 = []
        for k in range(int(ml.shape[0])):
            area, occ_l, p_iou = per_item_rows[ii][k]
            q_s, occ_p, area_in = frame_quality_from_stats(
                occ_l, area, conf_by_row.get(r), pa, pred_iou=p_iou, quality_source=qs
            )
            lst2.append((q_s, occ_p, area_in, occ_l, p_iou))
            r += 1
        out.append(lst2)
    return out


def _eff_prompt_area(evs: types.ModuleType, ad: Any, ml_new: torch.Tensor) -> int:
    ml_h, ml_w = int(ml_new.shape[-2]), int(ml_new.shape[-1])
    h_in = int(ad.cfg.img_size)
    sz_ms = evs.resolve_ms_img_size(h_in, ad.cfg.ms_img_size)
    if ml_h == h_in and ml_w == h_in:
        return int(ad._prompt_area_in)
    if ml_h == sz_ms and ml_w == sz_ms and ad._prompt_area_640 > 0:
        return int(ad._prompt_area_640)
    return int(round(float(ad._prompt_area_in) * float(ml_h * ml_w) / float(max(1, h_in * h_in))))


_STAGE_A_LOCK = threading.RLock()
_STAGE_A_STACKS: dict[int, list[tuple[list[bool], Any]]] = {}
_STAGE_A_PATCHES: dict[tuple[int, str], tuple[Any, str, Any, Any]] = {}


def _stage_a_top(evs_id: int) -> "StageAHandle | None":
    stk = _STAGE_A_STACKS.get(evs_id, ())
    for i in range(len(stk) - 1, -1, -1):
        tok, h_ref = stk[i]
        if tok[0]:
            h = h_ref()
            if h is not None:
                return h
    return None


def _stage_a_patch(obj: Any, attr: str, build_fn: Callable[[Any], Any]) -> None:
    key = (id(obj), attr)
    cur = obj.__dict__[attr] if isinstance(obj, type) else getattr(obj, attr)
    if key in _STAGE_A_PATCHES:
        _o, _a, orig, our_w = _STAGE_A_PATCHES[key]
        if cur is not our_w and cur is orig:
            setattr(obj, attr, our_w)
        return
    our_w = build_fn(cur)
    _STAGE_A_PATCHES[key] = (obj, attr, cur, our_w)
    setattr(obj, attr, our_w)


def _stage_a_maybe_unpatch(evs_id: int, evs: Any, cls: Any) -> None:
    stk = [it for it in _STAGE_A_STACKS.get(evs_id, ()) if it[0][0] and it[1]() is not None]
    if stk:
        _STAGE_A_STACKS[evs_id] = stk
        return
    _STAGE_A_STACKS.pop(evs_id, None)
    for obj, attr in (
        (cls, "_forward_windows_tta_batch"),
        (cls, "reset"),
        (cls, "step_chunk"),
        (cls, "step_chunk_group"),
        (evs, "compute_causal_pair_corr"),
    ):
        key = (id(obj), attr)
        if key in _STAGE_A_PATCHES:
            _o, _a, orig, our_w = _STAGE_A_PATCHES[key]
            cur = obj.__dict__.get(attr) if isinstance(obj, type) else getattr(obj, attr, None)
            if cur is our_w:
                setattr(obj, attr, orig)
                del _STAGE_A_PATCHES[key]


def _stage_a_drop_tok(tok: list[bool], evs_id: int, evs_ref: Any) -> None:
    tok[0] = False
    if _STAGE_A_LOCK.acquire(blocking=False):
        try:
            evs = evs_ref()
            if evs is not None:
                _stage_a_maybe_unpatch(evs_id, evs, evs.SlidingWindowStreamingAdapter)
        finally:
            _STAGE_A_LOCK.release()


class StageAHandle:
    """Refcounted, buried-wrapper-safe, copy-safe class-level Stage A drop-in on a live `eval_vos_streaming` module."""

    def __init__(self, evs: types.ModuleType, *, ring_capacity: int = 64, slice_before_fusion: bool = True,
                 frame_ring: bool = True, batched_stats: bool = True, memo_corr: bool = True) -> None:
        self.evs = evs
        self.ring_capacity = int(ring_capacity)
        self.slice_before_fusion = bool(slice_before_fusion)
        self.frame_ring = bool(frame_ring)
        self.batched_stats = bool(batched_stats)
        self.memo_corr = bool(memo_corr)
        self._tok: list[bool] = [False]
        self._fin: weakref.finalize | None = None

    @property
    def installed(self) -> bool:
        return bool(self._tok[0])

    def __copy__(self) -> "StageAHandle":
        return StageAHandle(self.evs, ring_capacity=self.ring_capacity, slice_before_fusion=self.slice_before_fusion,
                            frame_ring=self.frame_ring, batched_stats=self.batched_stats, memo_corr=self.memo_corr)

    def __deepcopy__(self, memo: Any) -> "StageAHandle":
        return self.__copy__()

    # ---- helpers bound onto adapters ----
    def _ring(self, ad: Any, shape: tuple[int, ...] = ()) -> GpuFrameRing:
        rings = ad.__dict__.setdefault("_g28c2_rings", {})
        ring = rings.get(shape)
        if ring is None or ring.device != ad.device:
            cap = max(self.ring_capacity, 4 * int(ad.cfg.window_size))
            ring = GpuFrameRing(ad.device, cap)
            rings[shape] = ring
        return ring

    def _frames_dev(self, ad: Any, windows_u8: Sequence[Sequence[torch.Tensor]]) -> torch.Tensor:
        if (
            self.frame_ring
            and ad.device.type == "cuda"
            and not any(_tensor_token(t) is None for w in windows_u8 for t in w)
        ):
            n_tot = sum(len(w) for w in windows_u8)
            shape = tuple(int(s) for s in windows_u8[0][0].shape)
            ring = self._ring(ad, shape)
            if n_tot > ring.capacity:
                ring = GpuFrameRing(ad.device, 2 * n_tot)
                ad.__dict__["_g28c2_rings"][shape] = ring
            u8 = ring.gather(windows_u8)
            return u8.to(dtype=torch.float32).mul_(1.0 / 255.0)
        return (
            torch.stack([torch.stack(list(w), dim=0) for w in windows_u8], dim=0)
            .to(device=ad.device, dtype=torch.float32, non_blocking=ad.device.type == "cuda")
            .mul_(1.0 / 255.0)
        )

    def _prompts_dev(self, ad: Any, prompts: Sequence[torch.Tensor], tag: str) -> torch.Tensor:
        if self.frame_ring and ad.device.type == "cuda":
            cache = ad.__dict__.setdefault("_g28c2_prompt_cache", {})
            outs = []
            for p in prompts:
                key = (tag, id(p))
                e = cache.get(key)
                tok = _tensor_token(p)
                if e is None or not e[0].matches(p, tok):
                    dev_t = p.to(device=ad.device, dtype=torch.float32)
                    if tok is not None:
                        cache[key] = (_CachedFrame(p, tok), dev_t)
                        while len(cache) > 64:
                            cache.pop(next(iter(cache)))  # FIFO, including live prompts
                else:
                    dev_t = e[1]
                outs.append(dev_t)
            return torch.stack(outs, dim=0)
        return torch.stack(list(prompts), dim=0).to(
            device=ad.device, dtype=torch.float32, non_blocking=ad.device.type == "cuda"
        )

    def _fwd_tta(self, ad: Any, windows_u8, prompts_f32, *, adapters=None, n_new: int = 1,
                 windows_640_u8=None, prompts_640_f32=None):  # noqa: ANN001
        """`_forward_windows_tta_batch` with A1 (slice before align/fusion) + A2 (device ring) -- bit-exact outputs
        for the kept `n_new` frames (returns [B, n_new, ...])."""
        evs = self.evs
        cfg = ad.cfg
        h_in = int(cfg.img_size)
        bsz = len(windows_u8)
        # Keep a version counter on the source of derived views, even during inference.
        with torch.inference_mode(False):
            frames = self._frames_dev(ad, windows_u8)
        if ad._rgb_norm_mode != "none":
            frames.sub_(ad._im_mean).mul_(ad._im_inv_std)
        prompt = self._prompts_dev(ad, prompts_f32, "p")
        nn_ = int(n_new)
        sl = self.slice_before_fusion

        def _cut(res):  # noqa: ANN001
            ml, ol, pi = res
            if not sl:
                return ml, ol, pi
            return ml[:, -nn_:], ol[:, -nn_:], (pi[:, -nn_:] if pi is not None else None)

        tag0 = f"{ad._rgb_norm_mode}:{h_in}:{ad._amp_dtype}:{ad._use_amp}"
        native_objs = windows_640_u8 if (bool(cfg.stream_native_640) and windows_640_u8 is not None
                                         and prompts_640_f32 is not None) else None

        def _objs_tag(key: str):  # noqa: ANN202
            if key.startswith("640"):
                if native_objs is not None:
                    return native_objs, f"{tag0}:{key}:native{evs.resolve_ms_img_size(h_in, cfg.ms_img_size)}"
                return windows_u8, f"{tag0}:{key}:interp{evs.resolve_ms_img_size(h_in, cfg.ms_img_size)}"
            return windows_u8, f"{tag0}:{key}"

        uncached_views: set[str] = set()

        def _rmb(fr, pm, key):  # noqa: ANN001, ANN202
            objs, tag = _objs_tag(key)
            if key in uncached_views:
                objs = None
            with stage_b_window(nn_ if sl else None, objs, tag, expected_frames=fr) as window:
                result = ad._run_model_batch(fr, pm, view_key=key, adapters=adapters, n_new=n_new)
                # Flips and interpolation consume the post-hook pixels, which may
                # no longer correspond to the original CPU frame identities.
                if key in ("512", "640") and not window.frames_match():
                    uncached_views.add(key + "_hflip")
                    if key == "512" and native_objs is None:
                        uncached_views.update(("640", "640_hflip"))
                return result

        ml_512, ol_512, piou_512 = _cut(_rmb(frames, prompt, "512"))
        use_conf = cfg.tta_fusion == "conf_clamped"
        w_ms = max(0.0, min(1.0, float(cfg.ms640_weight)))
        use_native_640 = bool(cfg.stream_native_640)
        sz_ms = evs.resolve_ms_img_size(h_in, cfg.ms_img_size)
        t_len = int(frames.shape[1])
        t_out = nn_ if sl else t_len

        def _align_ml(ml_v: torch.Tensor, target_hw: int) -> torch.Tensor:
            if int(ml_v.shape[-2]) == target_hw and int(ml_v.shape[-1]) == target_hw:
                return ml_v
            return F.interpolate(
                ml_v.reshape(bsz * t_out, 1, int(ml_v.shape[-2]), int(ml_v.shape[-1])),
                size=(target_hw, target_hw), mode="bilinear", align_corners=False,
            ).reshape(bsz, t_out, target_hw, target_hw)

        @torch.inference_mode(False)
        @torch.no_grad()
        def _build_fr_pm_640() -> tuple[torch.Tensor, torch.Tensor]:
            if use_native_640 and windows_640_u8 is not None and prompts_640_f32 is not None:
                fr640 = self._frames_dev(ad, windows_640_u8)
                if ad._rgb_norm_mode != "none":
                    fr640.sub_(ad._im_mean).mul_(ad._im_inv_std)
                if int(fr640.shape[-2]) != sz_ms or int(fr640.shape[-1]) != sz_ms:
                    fr640 = F.interpolate(
                        fr640.reshape(bsz * t_len, 3, int(fr640.shape[-2]), int(fr640.shape[-1])),
                        size=(sz_ms, sz_ms), mode="bilinear", align_corners=False,
                    ).reshape(bsz, t_len, 3, sz_ms, sz_ms)
                pm640 = self._prompts_dev(ad, prompts_640_f32, "p640")
                if int(pm640.shape[-2]) != sz_ms or int(pm640.shape[-1]) != sz_ms:
                    pm640 = (F.interpolate(pm640, size=(sz_ms, sz_ms), mode="nearest") > 0.5).to(dtype=torch.float32)
                return fr640, pm640
            fr640 = F.interpolate(
                frames.reshape(bsz * t_len, 3, h_in, h_in), size=(sz_ms, sz_ms), mode="bilinear", align_corners=False,
            ).reshape(bsz, t_len, 3, sz_ms, sz_ms)
            pm640 = (F.interpolate(prompt, size=(sz_ms, sz_ms), mode="nearest") > 0.5).to(dtype=torch.float32)
            return fr640, pm640

        def _run(fr, pm, key):  # noqa: ANN001
            return _cut(_rmb(fr, pm, key))

        def _run_flip(fr, pm, key):  # noqa: ANN001
            with torch.inference_mode(False):
                flipped = fr.flip(-1)
            return _run(flipped, pm.flip(-1), key + "_hflip")

        if cfg.tta_fusion == "hellinger":
            if cfg.tta == "none":
                return ml_512, ol_512, piou_512
            has_hflip = cfg.tta in ("hflip", "hflip_ms640")
            has_ms640 = cfg.tta in ("ms640", "hflip_ms640")
            w_512_tot = (1.0 - w_ms) if has_ms640 else 1.0
            w_640_tot = w_ms if has_ms640 else 0.0
            w_512_each = 0.5 * w_512_tot if has_hflip else w_512_tot
            w_640_each = 0.5 * w_640_tot if has_hflip else w_640_tot
            fuse_hw = max(h_in, sz_ms) if (has_ms640 and use_native_640) else h_in
            ml_views = [_align_ml(ml_512, fuse_hw)]
            ol_views = [ol_512]
            view_weights = [w_512_each]
            piou_items: list[tuple[torch.Tensor, float]] = []
            if piou_512 is not None and w_512_each > 0.0:
                piou_items.append((piou_512, w_512_each))
            if has_hflip:
                ml_f, ol_f, piou_f = _run_flip(frames, prompt, "512")
                ml_views.append(_align_ml(ml_f.flip(-1), fuse_hw))
                ol_views.append(ol_f)
                view_weights.append(w_512_each)
                if piou_f is not None and w_512_each > 0.0:
                    piou_items.append((piou_f, w_512_each))
            if has_ms640:
                fr_640, pm_640 = _build_fr_pm_640()
                ml_640, ol_640, piou_640 = _run(fr_640, pm_640, "640")
                ml_views.append(_align_ml(ml_640, fuse_hw))
                ol_views.append(ol_640)
                view_weights.append(w_640_each)
                if piou_640 is not None and w_640_each > 0.0:
                    piou_items.append((piou_640, w_640_each))
                if cfg.tta == "hflip_ms640":
                    ml_640f, ol_640f, piou_640f = _run_flip(fr_640, pm_640, "640")
                    ml_views.append(_align_ml(ml_640f.flip(-1), fuse_hw))
                    ol_views.append(ol_640f)
                    view_weights.append(w_640_each)
                    if piou_640f is not None and w_640_each > 0.0:
                        piou_items.append((piou_640f, w_640_each))
            ml_hell = evs._fuse_logits_hellinger_fp64(ml_views, view_weights)
            ol_hell = evs._fuse_logits_hellinger_fp64(ol_views, view_weights)
            if piou_items:
                pw_sum = sum(w for _, w in piou_items)
                piou_acc = (piou_items[0][1] / pw_sum) * piou_items[0][0]
                for p_v, w_v in piou_items[1:]:
                    piou_acc = piou_acc + (w_v / pw_sum) * p_v
                piou_avg = piou_acc
            else:
                piou_avg = None
            return ml_hell, ol_hell, piou_avg

        if cfg.tta_fusion == "mean" and abs(w_ms - 0.5) < 1e-12:
            ml_acc, ol_acc, piou_acc = ml_512, ol_512, piou_512
            n_views = 1
            n_piou = 1 if piou_acc is not None else 0
            if cfg.tta in ("hflip", "hflip_ms640"):
                ml_f, ol_f, piou_f = _run_flip(frames, prompt, "512")
                ml_acc = ml_acc + ml_f.flip(-1)
                ol_acc = ol_acc + ol_f
                n_views += 1
                if piou_f is not None:
                    piou_acc = piou_f if piou_acc is None else (piou_acc + piou_f)
                    n_piou += 1
            if cfg.tta in ("ms640", "hflip_ms640"):
                fuse_hw = max(h_in, sz_ms) if use_native_640 else h_in
                fr_640, pm_640 = _build_fr_pm_640()
                ml_640, ol_640, piou_640 = _run(fr_640, pm_640, "640")
                ml_acc = _align_ml(ml_acc, fuse_hw) + _align_ml(ml_640, fuse_hw)
                ol_acc = ol_acc + ol_640
                n_views += 1
                if piou_640 is not None:
                    piou_acc = piou_640 if piou_acc is None else (piou_acc + piou_640)
                    n_piou += 1
                if cfg.tta == "hflip_ms640":
                    ml_640f, ol_640f, piou_640f = _run_flip(fr_640, pm_640, "640")
                    ml_acc = ml_acc + _align_ml(ml_640f.flip(-1), fuse_hw)
                    ol_acc = ol_acc + ol_640f
                    n_views += 1
                    if piou_640f is not None:
                        piou_acc = piou_640f if piou_acc is None else (piou_acc + piou_640f)
                        n_piou += 1
            ml_avg = ml_acc * (1.0 / float(n_views))
            ol_avg = ol_acc * (1.0 / float(n_views))
            piou_avg = (piou_acc * (1.0 / float(n_piou))) if (piou_acc is not None and n_piou > 0) else None
            return ml_avg, ol_avg, piou_avg

        if cfg.tta in ("hflip", "hflip_ms640"):
            ml_f, ol_f, piou_f = _run_flip(frames, prompt, "512")
            ml_512 = evs._fuse_hflip_conf_clamped(ml_512, ml_f.flip(-1)) if use_conf else 0.5 * (ml_512 + ml_f.flip(-1))
            ol_512 = 0.5 * (ol_512 + ol_f)
            if piou_512 is not None and piou_f is not None:
                piou_512 = 0.5 * (piou_512 + piou_f)
            elif piou_f is not None:
                piou_512 = piou_f
        if cfg.tta in ("ms640", "hflip_ms640"):
            fuse_hw = max(h_in, sz_ms) if use_native_640 else h_in
            fr_640, pm_640 = _build_fr_pm_640()
            ml_640, ol_640, piou_640 = _run(fr_640, pm_640, "640")
            if cfg.tta == "hflip_ms640":
                ml_640f, ol_640f, piou_640f = _run_flip(fr_640, pm_640, "640")
                ml_640 = (
                    evs._fuse_hflip_conf_clamped(ml_640, ml_640f.flip(-1)) if use_conf else 0.5 * (ml_640 + ml_640f.flip(-1))
                )
                ol_640 = 0.5 * (ol_640 + ol_640f)
                if piou_640 is not None and piou_640f is not None:
                    piou_640 = 0.5 * (piou_640 + piou_640f)
                elif piou_640f is not None:
                    piou_640 = piou_640f
            ml_512 = (1.0 - w_ms) * _align_ml(ml_512, fuse_hw) + w_ms * _align_ml(ml_640, fuse_hw)
            ol_512 = (1.0 - w_ms) * ol_512 + w_ms * ol_640
            if piou_512 is not None and piou_640 is not None:
                piou_512 = (1.0 - w_ms) * piou_512 + w_ms * piou_640
            elif piou_640 is not None:
                piou_512 = piou_640
        return ml_512, ol_512, piou_512

    def _commit_with_stats(self, ad: Any, cpu_chunk, frame_indices, mem_frame_ids, window_len, stats_rows,
                           cpu_chunk_640=None):  # noqa: ANN001
        evs = self.evs
        infos: list[dict[str, Any]] = []
        for k in range(len(cpu_chunk)):
            ad._fed_counter += 1
            f_idx = int(frame_indices[k])
            q_s, occ_p, area_in, _occ_l, p_iou = stats_rows[k]
            ad._history.append(
                evs.PastFrameRecord(
                    frame_idx=f_idx,
                    fed_pos=ad._fed_counter,
                    frame_u8=cpu_chunk[k],
                    q_score=q_s,
                    occ_prob=occ_p,
                    pred_area_in=area_in,
                    frame_640_u8=(cpu_chunk_640[k] if cpu_chunk_640 is not None else None),
                )
            )
            infos.append(
                {
                    "q_score": q_s,
                    "occ_prob": occ_p,
                    "pred_iou": p_iou,
                    "pred_area_in": area_in,
                    "window_len": int(window_len),
                    "mem_indices": list(mem_frame_ids),
                }
            )
        return infos

    def install(self) -> "StageAHandle":
        with _STAGE_A_LOCK:
            if self._tok[0]:
                return self
            evs = self.evs
            evs_id = id(evs)
            cls = evs.SlidingWindowStreamingAdapter

            def _build_fwd(orig_fwd):  # noqa: ANN001, ANN202
                @functools.wraps(orig_fwd)
                def _forward_windows_tta_batch(self_ad, windows_u8, prompts_f32, *, adapters=None, n_new=1,
                                               windows_640_u8=None, prompts_640_f32=None):  # noqa: ANN001
                    h = _stage_a_top(evs_id)
                    if h is None:
                        return orig_fwd(self_ad, windows_u8, prompts_f32, adapters=adapters, n_new=n_new,
                                        windows_640_u8=windows_640_u8, prompts_640_f32=prompts_640_f32)
                    return h._fwd_tta(self_ad, windows_u8, prompts_f32, adapters=adapters, n_new=n_new,
                                      windows_640_u8=windows_640_u8, prompts_640_f32=prompts_640_f32)
                return _forward_windows_tta_batch

            def _build_reset(orig_reset):  # noqa: ANN001, ANN202
                @functools.wraps(orig_reset)
                def reset(self_ad, *a, **kw):  # noqa: ANN001
                    orig_reset(self_ad, *a, **kw)
                    for ring in self_ad.__dict__.get("_g28c2_rings", {}).values():
                        ring.clear()
                    self_ad.__dict__.pop("_g28c2_prompt_cache", None)
                return reset

            def _build_step_chunk(orig_sc):  # noqa: ANN001, ANN202
                @functools.wraps(orig_sc)
                def step_chunk(self_ad, frames_chunk_u8, frame_indices, *, frames_chunk_640_u8=None):  # noqa: ANN001
                    h = _stage_a_top(evs_id)
                    if h is None:
                        return orig_sc(self_ad, frames_chunk_u8, frame_indices, frames_chunk_640_u8=frames_chunk_640_u8)
                    assert self_ad._prompt_mask_f32 is not None
                    window_frames, cpu_chunk, mem_frame_ids, window_frames_640, cpu_chunk_640 = self_ad._prepare_window(
                        frames_chunk_u8, frame_indices, frames_chunk_640_u8=frames_chunk_640_u8
                    )
                    n_new = len(cpu_chunk)
                    has_640 = window_frames_640 is not None and self_ad._prompt_mask_640_f32 is not None
                    ml_all, ol_all, piou_all = self_ad._forward_windows_tta_batch(
                        [window_frames], [self_ad._prompt_mask_f32], adapters=[self_ad], n_new=n_new,
                        windows_640_u8=[window_frames_640] if has_640 else None,
                        prompts_640_f32=[self_ad._prompt_mask_640_f32] if has_640 else None,
                    )
                    ml_new = ml_all[0, -n_new:].detach()
                    ol_new = ol_all[0, -n_new:].detach()
                    piou_new = piou_all[0, -n_new:].detach() if piou_all is not None else None
                    if h.batched_stats:
                        rows = batched_quality_stats([(ml_new, ol_new, piou_new, _eff_prompt_area(evs, self_ad, ml_new),
                                                       self_ad.cfg.quality_source)])[0]
                        infos = h._commit_with_stats(self_ad, cpu_chunk, frame_indices, mem_frame_ids,
                                                     len(window_frames), rows, cpu_chunk_640=cpu_chunk_640)
                    else:
                        infos = self_ad._commit_chunk_outputs(cpu_chunk, frame_indices, mem_frame_ids, len(window_frames),
                                                              ml_new, ol_new, piou_new, cpu_chunk_640=cpu_chunk_640)
                    return ml_new.cpu(), ol_new.cpu(), infos
                return step_chunk

            def _build_scg(orig_scg):  # noqa: ANN001, ANN202
                orig_fn = orig_scg.__func__ if isinstance(orig_scg, staticmethod) else orig_scg

                @functools.wraps(orig_fn)
                def step_chunk_group(items):  # noqa: ANN001
                    h = _stage_a_top(evs_id)
                    if h is None:
                        return orig_fn(items)
                    if not items:
                        return []
                    unpacked = [(it[0], it[1], it[2], it[3] if len(it) == 4 else None) for it in items]
                    prepared = [ad._prepare_window(fr, fi, frames_chunk_640_u8=fr640) for ad, fr, fi, fr640 in unpacked]
                    windows = [p[0] for p in prepared]
                    prompts = [ad._prompt_mask_f32 for ad, _, _, _ in unpacked]
                    assert all(p is not None for p in prompts)
                    has_all_640 = all(
                        p[3] is not None and ad._prompt_mask_640_f32 is not None
                        for (ad, _, _, _), p in zip(unpacked, prepared)
                    )
                    windows_640 = [p[3] for p in prepared] if has_all_640 else None
                    prompts_640 = [ad._prompt_mask_640_f32 for ad, _, _, _ in unpacked] if has_all_640 else None
                    lead = unpacked[0][0]
                    adapters = [ad for ad, _, _, _ in unpacked]
                    n_new_values = [len(p[1]) for p in prepared]
                    if len(set(n_new_values)) != 1:
                        raise ValueError(f"step_chunk_group requires identical n_new across all items, got {n_new_values}")
                    n_new_grp = n_new_values[0]
                    ml_b, ol_b, piou_b = lead._forward_windows_tta_batch(
                        windows, prompts, adapters=adapters, n_new=n_new_grp,
                        windows_640_u8=windows_640, prompts_640_f32=prompts_640,
                    )
                    news = []
                    for bi, ((ad, _fr, fi, _fr640), (win, cpu_ch, mem_ids, _w640, cpu_ch_640)) in enumerate(
                        zip(unpacked, prepared)
                    ):
                        n_new = len(cpu_ch)
                        ml_new = ml_b[bi, -n_new:].detach()
                        ol_new = ol_b[bi, -n_new:].detach()
                        piou_new = piou_b[bi, -n_new:].detach() if piou_b is not None else None
                        news.append((ml_new, ol_new, piou_new))
                    if h.batched_stats:
                        all_rows = batched_quality_stats(
                            [(mn, on, pn, _eff_prompt_area(evs, ad, mn), ad.cfg.quality_source)
                             for (mn, on, pn), (ad, _, _, _) in zip(news, unpacked)]
                        )
                    results = []
                    for bi, ((ad, _fr, fi, _fr640), (win, cpu_ch, mem_ids, _w640, cpu_ch_640)) in enumerate(
                        zip(unpacked, prepared)
                    ):
                        ml_new, ol_new, piou_new = news[bi]
                        if h.batched_stats:
                            infos = h._commit_with_stats(ad, cpu_ch, fi, mem_ids, len(win), all_rows[bi],
                                                         cpu_chunk_640=cpu_ch_640)
                        else:
                            infos = ad._commit_chunk_outputs(cpu_ch, fi, mem_ids, len(win), ml_new, ol_new, piou_new,
                                                             cpu_chunk_640=cpu_ch_640)
                        results.append((ml_new, ol_new.cpu(), infos))
                    return results

                return staticmethod(step_chunk_group)

            def _build_corr(orig_corr):  # noqa: ANN001, ANN202
                memo_fn = _make_memo_corr(orig_corr)

                @functools.wraps(orig_corr)
                def compute_causal_pair_corr(prev_frame_u8: torch.Tensor, cur_frame_u8: torch.Tensor) -> float:
                    h = _stage_a_top(evs_id)
                    if h is None or not h.memo_corr:
                        return orig_corr(prev_frame_u8, cur_frame_u8)
                    return memo_fn(prev_frame_u8, cur_frame_u8)

                return compute_causal_pair_corr

            _stage_a_patch(cls, "_forward_windows_tta_batch", _build_fwd)
            _stage_a_patch(cls, "reset", _build_reset)
            _stage_a_patch(cls, "step_chunk", _build_step_chunk)
            _stage_a_patch(cls, "step_chunk_group", _build_scg)
            _stage_a_patch(evs, "compute_causal_pair_corr", _build_corr)
            self._tok = [True]
            stk = [it for it in _STAGE_A_STACKS.get(evs_id, ()) if it[0][0] and it[1]() is not None]
            stk.append((self._tok, weakref.ref(self)))
            _STAGE_A_STACKS[evs_id] = stk
            self._fin = weakref.finalize(self, _stage_a_drop_tok, self._tok, evs_id, weakref.ref(evs))
            return self

    def uninstall(self) -> None:
        with _STAGE_A_LOCK:
            self._tok[0] = False
            if self._fin is not None:
                self._fin.detach()
                self._fin = None
            _stage_a_maybe_unpatch(id(self.evs), self.evs, self.evs.SlidingWindowStreamingAdapter)

    def __enter__(self) -> "StageAHandle":
        return self.install()

    def __exit__(self, *exc: Any) -> None:
        self.uninstall()


def install_stage_a(evs: types.ModuleType | None = None, **kw: Any) -> StageAHandle:
    return StageAHandle(evs if evs is not None else load_live_eval_module(), **kw).install()


# =============================================================================
# 4. Stage C: 3-phase POST-fusion 4-view Hellinger streaming TTA (fixes G28-B1 [P0] pre-fusion KV commit)
# =============================================================================
#
#   phase 1  forward & stage: both `FlagshipV3StreamEngine`s (1024^2 [orig, hflip] B=2 and 1152^2 B=2) run their tick
#            body with the KV-bank commit DEFERRED (current K/V stays staged in each bank's staging slot);
#   phase 2  Hellinger q=0.50 fusion of the 4 views (G28-B1 fused kernel) + fused occ / pre-occ / pred_iou and ONE
#            canonical pre-HMM quality from the FUSED canonical-resolution output (eval `compute_frame_quality` rule);
#   phase 3  ONE logical eviction plan (from the primary engine's first bank) broadcast to every attention layer of
#            all 4 views (each view keeps its own K/V values) -> views can never retain different frames.
# The whole steady-state tick (native-frame pyramid prep + 2 x B=2 forwards + fusion + shared commit) is captured as
# ONE unified CUDA graph with static device weights / Hellinger weight tensors (0 pageable H2D per tick); the host
# only bumps `step_t` (`fill_`) and copies the frame before `replay()`.


def _g28_mod() -> types.ModuleType:
    from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as g28

    return g28


_SCALAR_POLICY_ATTRS = (
    "eps",
    "rms_norm_eps",
    "affine",
    "num_groups",
    "scale_norm",
    "allow_reduced_precision",
    "_channels_last_input",
    "_use_fused_gn_gelu",
    "_pure_bf16_interp",
    "occ_detach_trunk",
    "inward_logit_scale",
    "scale_norm_dustbin",
    "eval_occ_thresh",
    "eval_unc_thresh",
    "n_pts_eval",
    "_fov_norm_rope",
    "_rope_ref_hw",
    "padding",
    "padding_mode",
    "stride",
    "dilation",
    "groups",
    "approximate",
    "fp8_enabled",
    "align_corners",
    "mode",
)


def _norm_scalar_val(v: Any) -> Any:
    if isinstance(v, float) and math.isnan(v):
        return ("nan",)
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, (tuple, list)):
        return tuple(_norm_scalar_val(x) for x in v)
    return None


def _module_scalar_policy_sig(mod: torch.nn.Module) -> tuple[Any, ...]:
    out: list[Any] = []
    for sub in mod.modules():
        vals = tuple((nm, _norm_scalar_val(getattr(sub, nm))) for nm in _SCALAR_POLICY_ATTRS if hasattr(sub, nm))
        if vals:
            out.append((type(sub).__name__, vals))
    return tuple(out)


class _DeferBanks(dict):
    """`kv_banks` dict whose truthiness is False while `defer` is set, so `_run_tick_body` skips its own commit."""

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.defer = False

    def __bool__(self) -> bool:
        return (not self.defer) and len(self) > 0


_WIDE_STEP = (1 << 31) - 1024


@functools.cache
def _stage_c_engine_type() -> type:
    class StreamEngine(_g28_mod().FlagshipV3StreamEngine):
        """Keep the engine's ring index separate from absolute time on long clips."""

        def _get_step_rope(self, mixer, Hp, Wp, step_t, pool_kv, device):
            return super()._get_step_rope(mixer, Hp, Wp, self._g28c2_step64_t, pool_kv, device)

        def _mid_trunk_step(self, x_t, prompt_mask, occ_stats_in, step_t, is_step0):
            if self.step_idx < _WIDE_STEP:
                return super()._mid_trunk_step(x_t, prompt_mask, occ_stats_in, step_t, is_step0)

            # G28-B1 casts new MF timestamps to int32 and uses INT_MAX as its
            # non-candidate sentinel. Translate the entire bank and current time
            # together for this eager tick. A negative local step retains the ring
            # position, keeps recent lags small in fp32, and never aliases t=0.
            st = self.mf_state
            local = self.step_idx % st.dyn_cap - st.dyn_cap
            offset = self.step_idx - local
            absolute = st.step_bank.to(torch.int64)
            # The prompt's extra 0.10 penalty equals 1000 ticks at the mature
            # 1e-4 lag rate. Encode it before translation and undo it on return.
            st.step_bank = torch.where(absolute == 0, -1000, absolute) - offset
            try:
                return super()._mid_trunk_step(x_t, prompt_mask, occ_stats_in, self._g28c2_step64_t - offset, is_step0)
            finally:
                st.step_bank = torch.where(st.valid_bank, (st.step_bank + offset).clamp_min_(0), -10000)

    return StreamEngine


class PostFusionHellingerStreamTTA:
    """Drop-in replacement for `G28-B1 MultiScaleHellingerStreamTTA` with 3-phase post-fusion shared KV commit,
    direct native / dual-scale input (eliminating `1024 -> 1152` cascaded resize blur), static device weights
    (`0` pageable H2D syncs), and persistent unified 4-view CUDAGraph across `reset(keep_graph=True)`."""

    _TOP_TENSOR_ATTRS = (
        "step_t",
        "_g28c2_step64_t",
        "_prompt_area_in",
        "phi0_in",
        "m0_2ch_in",
        "phi_prev_in",
        "phi0_mid",
        "m0_2ch_mid",
        "phi_prev_mid",
        "m0_area",
        "m0_max",
    )
    _MF_TENSOR_ATTRS = (
        "k_bank",
        "m_bank",
        "conf_bank",
        "step_bank",
        "valid_bank",
        "best_score",
        "ones_slot_long",
        "P_fg",
        "C_fg",
        "v_fg",
        "P_neg",
        "C_neg",
        "v_neg",
        "vis_pre_protos",
        "vis_pre_area_feat",
        "vis_pre_ok0",
    )
    _MOT_TENSOR_ATTRS = ("has_t0", "c_vis", "c_vis_prev2", "var_vis", "gap", "v_prev", "c_prev_step", "var_prev_step")
    _KV_MUT_ATTRS = ("buf_k", "buf_v", "phys", "step", "valid", "qual", "prompt_step")

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        res_primary: int = 1024,
        res_aux: int = 1152,
        cfg: Any = None,
        w_primary: float = 0.25,
        w_aux: float = 0.25,
        keep_input_hw: bool = False,
        unified_graph: bool = True,
        weights_static: bool = False,
        clone_outputs: bool = True,
    ) -> None:
        if int(res_primary) < 16 or int(res_aux) < 16:
            raise ValueError(f"res_primary and res_aux must be >= 16, got ({res_primary}, {res_aux})")
        g28 = _g28_mod()
        if cfg is None:
            cfg = g28.G28B1StreamConfig()
        cfg = dataclasses.replace(cfg, use_cudagraph=False)   # per-engine graphs would capture the deferred commit
        self.g28 = g28
        self.res_primary = int(res_primary)
        self.res_aux = int(res_aux)
        self.w_primary = float(w_primary)
        self.w_aux = float(w_aux)
        self.keep_input_hw = bool(keep_input_hw)
        self.nw4 = g28._validate_hellinger_weights((w_primary, w_primary, w_aux, w_aux))
        self.unified_graph = bool(unified_graph)
        self.weights_static = bool(weights_static)
        self.clone_outputs = bool(clone_outputs)
        self._poisoned = False
        self._closed = False
        self._own_khat_pin_ids: set[int] = set()
        self._graph_pins: list[torch.Tensor] = []
        engine_type = _stage_c_engine_type()
        self.stream_primary = engine_type(model, cfg)
        self.stream_aux = engine_type(model, cfg)
        self.stream_primary._g28c2_step64_t = None
        self.stream_aux._g28c2_step64_t = None
        self._w4: dict[Any, torch.Tensor] = {}
        self._lock = threading.RLock()
        self.n_replays = 0
        self.n_eager = 0
        self.n_captures = 0
        self.n_persistent_rebinds = 0
        self._reset_graph()
        self._wrap_banks()

    # ---- lifecycle & persistent graph anchors ----
    def __copy__(self) -> "PostFusionHellingerStreamTTA":
        raise TypeError("PostFusionHellingerStreamTTA holds live streaming/CUDAGraph state and cannot be copied")

    def __deepcopy__(self, memo: Any) -> "PostFusionHellingerStreamTTA":
        raise TypeError("PostFusionHellingerStreamTTA holds live streaming/CUDAGraph state and cannot be deep-copied")

    def __enter__(self) -> "PostFusionHellingerStreamTTA":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _reset_graph(self) -> None:
        had_graph = getattr(self, "_graph", None) is not None
        if had_graph and torch.cuda.is_available():
            for eng in (self.stream_primary, self.stream_aux):
                ev = getattr(eng, "_last_done_event", None)
                if ev is not None:
                    try:
                        ev.synchronize()
                    except Exception:
                        pass
        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_key: tuple[Any, ...] | None = None
        self._g_in: torch.Tensor | None = None
        self._g_in_aux: torch.Tensor | None = None
        self._g_out: dict[str, torch.Tensor] | None = None
        self._graph_anchors: tuple[dict[str, Any], dict[str, Any]] | None = None
        self._graph_model_sig: Any = None
        self._graph_bound = False
        self._model_sig: Any = None
        own_ids = getattr(self, "_own_khat_pin_ids", None)
        if own_ids:
            for tid in list(own_ids):
                _CAPTURED_KHAT_PINS.pop(tid, None)
            own_ids.clear()
        if hasattr(self, "_graph_pins"):
            self._graph_pins.clear()

    def _wrap_banks(self) -> None:
        for eng in (self.stream_primary, self.stream_aux):
            if not isinstance(eng.kv_banks, _DeferBanks):
                eng.kv_banks = _DeferBanks(eng.kv_banks)

    @staticmethod
    def _soft_reset_engine(eng: Any) -> None:
        """Reset per-video mutable streaming state while preserving static derived-weight caches across videos."""
        if getattr(eng, "_last_done_event", None) is not None and torch.cuda.is_available():
            try:
                ev_dev = getattr(eng, "_last_event_device", None)
                if ev_dev is not None and ev_dev.type == "cuda":
                    torch.cuda.current_stream(ev_dev).wait_event(eng._last_done_event)
                eng._last_done_event.synchronize()
            except Exception:
                pass
        eng._poisoned = False
        eng.step_idx = 0
        eng.step_t = None
        eng._g28c2_step64_t = None
        eng._session_input_sig = None
        for a in ("_prompt_area_in", "phi0_in", "m0_2ch_in", "phi_prev_in", "phi0_mid", "m0_2ch_mid",
                  "phi_prev_mid", "m0_area", "m0_max", "mf_state", "motion_state"):
            setattr(eng, a, None)
        eng.hyena_states = {}
        eng.gdn2_states = {}
        eng.kv_banks = _DeferBanks()
        eng.dec_state = type(eng.dec_state)()
        eng._last_done_event = None
        eng._last_event_device = None
        eng._last_stream_id = None
        eng.__dict__.pop("_g28c2_derived_khat_pins", None)
        eng.__dict__.pop("_g28c2_cg_khat_pins", None)

    def reset(self, *, keep_graph: bool = True) -> None:
        """Reset streaming state for a new video. With `keep_graph=True` (default), a captured unified 4-view
        CUDAGraph and static derived weights persist across videos with zero recapture and zero cross-video leakage."""
        with self._lock:
            self._poisoned = False
            self._closed = False
            if keep_graph and self._graph is not None and self._graph_anchors is not None:
                self._soft_reset_engine(self.stream_primary)
                self._soft_reset_engine(self.stream_aux)
                self._graph_bound = False
                self._model_sig = None   # re-verify model signature once on next video's step 0 even if weights_static=True
                self._wrap_banks()
            else:
                self._reset_graph()
                self.stream_primary.reset()
                self.stream_aux.reset()
                self.stream_primary._g28c2_step64_t = None
                self.stream_aux._g28c2_step64_t = None
                self.stream_primary.__dict__.pop("_g28c2_derived_khat_pins", None)
                self.stream_primary.__dict__.pop("_g28c2_cg_khat_pins", None)
                self.stream_aux.__dict__.pop("_g28c2_derived_khat_pins", None)
                self.stream_aux.__dict__.pop("_g28c2_cg_khat_pins", None)
                self._wrap_banks()

    def close(self) -> None:
        """Synchronize streams and release all unified CUDAGraph buffers, pinned K^ spectra, and engine state."""
        with self._lock:
            self._reset_graph()
            self.stream_primary.reset()
            self.stream_aux.reset()
            self.stream_primary._g28c2_step64_t = None
            self.stream_aux._g28c2_step64_t = None
            self.stream_primary.__dict__.pop("_g28c2_derived_khat_pins", None)
            self.stream_primary.__dict__.pop("_g28c2_cg_khat_pins", None)
            self.stream_aux.__dict__.pop("_g28c2_derived_khat_pins", None)
            self.stream_aux.__dict__.pop("_g28c2_cg_khat_pins", None)
            self._w4.clear()
            self._wrap_banks()
            self._poisoned = False
            self._closed = True

    def invalidate_weights(self) -> None:
        with self._lock:
            for eng in (self.stream_primary, self.stream_aux):
                eng._invalidate_weight_caches()
            self._reset_graph()

    @property
    def step_idx(self) -> int:
        return int(self.stream_primary.step_idx)

    def _current_nw4(self) -> tuple[float, float, float, float]:
        nw4 = self.g28._validate_hellinger_weights((self.w_primary, self.w_primary, self.w_aux, self.w_aux))
        self.nw4 = nw4
        return tuple(float(x) for x in nw4)

    def _w4_dev(self, dev: torch.device) -> torch.Tensor:
        nw4 = self._current_nw4()
        key = (dev.type, dev.index, nw4)
        t = self._w4.get(key)
        if t is None:
            if len(self._w4) >= 16:
                self._w4.clear()
            with torch.inference_mode(False):
                t = torch.tensor(list(nw4), device=dev, dtype=torch.float64)
            self._w4[key] = t
        return t

    def _capture_anchors(self, eng: Any) -> dict[str, Any]:
        khat_pins: list[torch.Tensor] = []
        for hst in eng.hyena_states.values():
            kh = hst.kern_hw
            N_w = alias_free_fft_len(int(hst.hist_ring.shape[3]), int(kh.shape[-1]), int(hst.hist_ring.shape[3]) - 1)
            hit = KHAT_CACHE.lookup(kh, hst.shortcut, N_w, int(hst.hist_ring.shape[2]) - 1,
                                    int(hst.hist_ring.shape[3]) - 1, allow_absorb=(int(kh.shape[0]) == 1))
            if hit is not None:
                khat_pins.extend((hit[0], hit[1]))
        return {
            "top": {a: getattr(eng, a) for a in self._TOP_TENSOR_ATTRS},
            "hyena": {
                k: {"obj": v, "hist_ring": v.hist_ring, "h_ring_blc": v.h_ring_blc}
                for k, v in eng.hyena_states.items()
            },
            "gdn2": dict(eng.gdn2_states),
            "kv": {
                k: ({nm: getattr(b, nm) for nm in self._KV_MUT_ATTRS} | {"v_scratch": b.v_scratch,
                                                                          "meta": (b.cap_dyn, b.L0, b.L, b.n_valid)})
                for k, b in eng.kv_banks.items()
            },
            "mf": (
                None if eng.mf_state is None
                else {"obj": eng.mf_state,
                      "tensors": {nm: getattr(eng.mf_state, nm) for nm in self._MF_TENSOR_ATTRS}}
            ),
            "mot": (
                None if eng.motion_state is None
                else {"obj": eng.motion_state,
                      "tensors": {nm: getattr(eng.motion_state, nm) for nm in self._MOT_TENSOR_ATTRS}}
            ),
            "dec": {f.name: getattr(eng.dec_state, f.name) for f in dataclasses.fields(eng.dec_state)},
            "gdn2_w": dict(eng._gdn2_w_qkv),
            "fa3d_w": dict(eng._fa3d_w_kv),
            "q_bufs": dict(eng.q_bhld_bufs),
            "rope_q": dict(eng.rope_q_table),
            "rope_k": dict(eng.rope_k_table),
            "khat_pins": khat_pins,
        }

    @staticmethod
    def _same_meta(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
        if (a is None) != (b is None):
            return False
        if a is None or b is None:
            return True
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device

    @staticmethod
    def _copy_if_diff(dst: torch.Tensor | None, src: torch.Tensor | None) -> None:
        if dst is not None and src is not None and dst is not src and dst.data_ptr() != src.data_ptr():
            dst.copy_(src)

    def _can_rebind_anchors(self, eng: Any, anc: dict[str, Any]) -> bool:
        for a, at in anc["top"].items():
            if not self._same_meta(at, getattr(eng, a)):
                return False
        if set(anc["hyena"]) != set(eng.hyena_states) or set(anc["gdn2"]) != set(eng.gdn2_states):
            return False
        for k, ah in anc["hyena"].items():
            lh = eng.hyena_states[k]
            if not (self._same_meta(ah["hist_ring"], lh.hist_ring) and self._same_meta(ah["h_ring_blc"], lh.h_ring_blc)):
                return False
        for k, ag in anc["gdn2"].items():
            if not self._same_meta(ag, eng.gdn2_states[k]):
                return False
        if set(anc["kv"]) != set(eng.kv_banks):
            return False
        for k, ak in anc["kv"].items():
            lb = eng.kv_banks[k]
            if ak["meta"] != (lb.cap_dyn, lb.L0, lb.L, lb.n_valid):
                return False
            if not all(self._same_meta(ak[nm], getattr(lb, nm)) for nm in self._KV_MUT_ATTRS):
                return False
        if (anc["mf"] is None) != (eng.mf_state is None) or (anc["mot"] is None) != (eng.motion_state is None):
            return False
        if anc["mf"] is not None:
            if not all(self._same_meta(anc["mf"]["tensors"][nm], getattr(eng.mf_state, nm)) for nm in self._MF_TENSOR_ATTRS):
                return False
        if anc["mot"] is not None:
            if not all(
                self._same_meta(anc["mot"]["tensors"][nm], getattr(eng.motion_state, nm)) for nm in self._MOT_TENSOR_ATTRS
            ):
                return False
        for nm, ad in anc["dec"].items():
            if not self._same_meta(ad, getattr(eng.dec_state, nm)):
                return False
        return True

    def _apply_rebind_anchors(self, eng: Any, anc: dict[str, Any]) -> None:
        cp = self._copy_if_diff
        with torch.no_grad():
            for a, at in anc["top"].items():
                cp(at, getattr(eng, a))
                setattr(eng, a, at)
            for k, ah in anc["hyena"].items():
                lh = eng.hyena_states[k]
                ah_obj = ah["obj"]
                cp(ah["hist_ring"], lh.hist_ring)
                cp(ah["h_ring_blc"], lh.h_ring_blc)
                ah_obj.hist_ring = ah["hist_ring"]
                ah_obj.h_ring_blc = ah["h_ring_blc"]
                eng.hyena_states[k] = ah_obj
            for k, ag in anc["gdn2"].items():
                cp(ag, eng.gdn2_states[k])
                eng.gdn2_states[k] = ag
            for k, ak in anc["kv"].items():
                lb = eng.kv_banks[k]
                for nm in self._KV_MUT_ATTRS:
                    cp(ak[nm], getattr(lb, nm))
                    setattr(lb, nm, ak[nm])
                lb.v_scratch = ak["v_scratch"]
            if anc["mf"] is not None:
                mf_obj = anc["mf"]["obj"]
                for nm, at in anc["mf"]["tensors"].items():
                    cp(at, getattr(eng.mf_state, nm))
                    setattr(mf_obj, nm, at)
                eng.mf_state = mf_obj
            if anc["mot"] is not None:
                mot_obj = anc["mot"]["obj"]
                for nm, at in anc["mot"]["tensors"].items():
                    cp(at, getattr(eng.motion_state, nm))
                    setattr(mot_obj, nm, at)
                eng.motion_state = mot_obj
            for nm, ad in anc["dec"].items():
                cp(ad, getattr(eng.dec_state, nm))
                setattr(eng.dec_state, nm, ad)
            eng._gdn2_w_qkv = dict(anc["gdn2_w"])
            eng._fa3d_w_kv = dict(anc["fa3d_w"])
            eng.q_bhld_bufs = dict(anc["q_bufs"])
            eng.rope_q_table = dict(anc["rope_q"])
            eng.rope_k_table = dict(anc["rope_k"])

    # ---- phases ----
    def _prep(self, f: torch.Tensor, f_aux: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        r0, r1 = self.res_primary, self.res_aux
        H_in, W_in = int(f.shape[-2]), int(f.shape[-1])
        f0 = f if (H_in == r0 and W_in == r0) else F.interpolate(
            f.unsqueeze(0), size=(r0, r0), mode="bilinear", align_corners=False).squeeze(0)
        src1 = f if f_aux is None else f_aux
        H1, W1 = int(src1.shape[-2]), int(src1.shape[-1])
        f1 = src1 if (H1 == r1 and W1 == r1) else F.interpolate(
            src1.unsqueeze(0), size=(r1, r1), mode="bilinear", align_corners=False).squeeze(0)
        f0_pair = torch.stack([f0, torch.flip(f0, dims=[-1])], dim=0).unsqueeze(1)
        f1_pair = torch.stack([f1, torch.flip(f1, dims=[-1])], dim=0).unsqueeze(1)
        return f0_pair, f1_pair

    def _clean_single_prompt(self, pm_in: torch.Tensor, dev: torch.device, name: str) -> torch.Tensor:
        g28 = self.g28
        if not isinstance(pm_in, torch.Tensor):
            raise TypeError(f"Expected Tensor {name}, got {type(pm_in)!r}")
        if pm_in.is_complex():
            raise TypeError(f"Complex {name} is not supported")
        g28._check_tensor_storage_bounds(pm_in, name)
        if pm_in.device != dev:
            raise ValueError(f"{name} device {pm_in.device} != frame device {dev}")
        p_raw = g28._materialize_clean(pm_in)
        if p_raw.ndim == 4:
            if int(p_raw.shape[0]) != 1 or int(p_raw.shape[1]) != 1:
                raise ValueError(f"Expected single-object {name} [H,W]/[1,H,W]/[1,1,H,W], got {tuple(p_raw.shape)}")
            pm2 = p_raw[0, 0]
        elif p_raw.ndim == 3:
            if int(p_raw.shape[0]) != 1:
                raise ValueError(f"Expected single-object {name} [H,W]/[1,H,W], got {tuple(p_raw.shape)}")
            pm2 = p_raw[0]
        elif p_raw.ndim == 2:
            pm2 = p_raw
        else:
            raise ValueError(f"Expected 2D/3D/4D single-object {name}, got {tuple(p_raw.shape)}")
        if int(pm2.shape[-2]) < 1 or int(pm2.shape[-1]) < 1:
            raise ValueError(f"Expected non-empty {name}, got {tuple(pm_in.shape)}")
        return pm2.view(1, 1, int(pm2.shape[-2]), int(pm2.shape[-1])).float()

    def _prep_prompt(self, prompt_mask: torch.Tensor, dt: torch.dtype, dev: torch.device,
                     prompt_mask_aux: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        r0, r1 = self.res_primary, self.res_aux
        pm = self._clean_single_prompt(prompt_mask, dev, "prompt_mask")
        pm_a = pm if prompt_mask_aux is None else self._clean_single_prompt(prompt_mask_aux, dev, "prompt_mask_aux")
        pm0 = pm.squeeze(0).squeeze(0) if pm.shape[-2:] == (r0, r0) else F.interpolate(
            pm, size=(r0, r0), mode="nearest").squeeze(0).squeeze(0)
        pm1 = pm_a.squeeze(0).squeeze(0) if pm_a.shape[-2:] == (r1, r1) else F.interpolate(
            pm_a, size=(r1, r1), mode="nearest").squeeze(0).squeeze(0)
        pm0_pair = torch.stack([pm0, torch.flip(pm0, dims=[-1])], dim=0).unsqueeze(1).to(dtype=dt)
        pm1_pair = torch.stack([pm1, torch.flip(pm1, dims=[-1])], dim=0).unsqueeze(1).to(dtype=dt)
        return pm0_pair, pm1_pair

    @staticmethod
    def _step32_val(idx: int, k_mem: int = 16) -> int:
        """Physical ring position only. Never use a reduced index as a timestamp."""
        i = int(idx)
        if i < (1 << 31):
            return i
        km = max(1, int(k_mem))
        cycle = math.lcm(km, 16, max(8, km - 1))
        base = km * 64
        wrapped = base + ((i - base) % cycle)
        if wrapped >= (1 << 31):
            raise OverflowError(f"step {i} has no int32 position after warmup for k_mem={km}")
        return wrapped

    @staticmethod
    def _promote_bank_steps_int64(eng: Any) -> None:
        for b in eng.kv_banks.values():
            if b.step is not None and b.step.dtype != torch.int64:
                b.step = b.step.to(dtype=torch.int64)
            if b.prompt_step is not None and b.prompt_step.dtype != torch.int64:
                b.prompt_step = b.prompt_step.to(dtype=torch.int64)

    def _phase1(self, eng: Any, frame_5d: torch.Tensor, pm_4d: torch.Tensor | None, is_step0: bool,
                *, fill_step: bool = True) -> dict[str, torch.Tensor]:
        dev = frame_5d.device
        if eng.step_t is None or eng.step_t.device != dev:
            with torch.inference_mode(False):
                eng.step_t = torch.tensor([self._step32_val(eng.step_idx, int(eng.cfg.k_mem))],
                                          device=dev, dtype=torch.int32)
        if getattr(eng, "_g28c2_step64_t", None) is None or eng._g28c2_step64_t.device != dev:
            with torch.inference_mode(False):
                eng._g28c2_step64_t = torch.tensor([int(eng.step_idx)], device=dev, dtype=torch.int64)
        if is_step0:
            B, _one, C_rgb, H, W = (int(d) for d in frame_5d.shape)
            eng._session_input_sig = (B, C_rgb, H, W, dev, frame_5d.dtype)
            assert pm_4d is not None
            pm_clean = torch.nan_to_num(pm_4d.float(), nan=0.0, posinf=1.0, neginf=0.0)
            eng._prompt_area_in = (pm_clean >= 0.5).flatten(1).sum(dim=-1).float().detach()
        if fill_step:
            eng.step_t.fill_(self._step32_val(eng.step_idx, int(eng.cfg.k_mem)))
            eng._g28c2_step64_t.fill_(int(eng.step_idx))
        banks = eng.kv_banks
        assert isinstance(banks, _DeferBanks)
        banks.defer = True
        try:
            if frame_5d.is_cuda and frame_5d.dtype == torch.bfloat16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = eng._run_tick_body(frame_5d, pm_4d, is_step0)
            else:
                out = eng._run_tick_body(frame_5d, pm_4d, is_step0)
            self._promote_bank_steps_int64(eng)
            return out
        finally:
            banks.defer = False

    def _fuse_occ(self, occ4: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Log-space FP64 Hellinger q=0.50 occupancy fusion ignoring zero-weight views (even if NaN)."""
        z = occ4.double().reshape(-1)
        pos = w > 0.0
        any_nan = (pos & torch.isnan(z)).any()
        z_safe = torch.where(pos & (~torch.isnan(z)), z, torch.zeros_like(z))
        neg_inf = torch.full_like(w, float("-inf"))
        log_w = torch.where(pos, torch.log(w.clamp_min(1e-300)), neg_inf)
        l_pos = torch.logsumexp(log_w + 0.5 * F.logsigmoid(z_safe), dim=0)
        l_neg = torch.logsumexp(log_w + 0.5 * F.logsigmoid(-z_safe), dim=0)
        hel = (2.0 * (l_pos - l_neg)).float()
        hel = torch.where(any_nan, torch.full_like(hel, float("nan")), hel)
        return hel.view(1, 1, 1)

    def _phase2(self, out0: dict[str, torch.Tensor], out1: dict[str, torch.Tensor], dev: torch.device) -> dict[str, torch.Tensor]:
        g28 = self.g28
        r0 = self.res_primary
        w4 = self._w4_dev(dev)
        m0 = out0["mask_logits"] if self.w_primary > 0.0 else torch.zeros_like(out0["mask_logits"])
        m1 = out1["mask_logits"] if self.w_aux > 0.0 else torch.zeros_like(out1["mask_logits"])
        z_hel, p_hel = g28.fused_hellinger_q05_4view_tta(m0, m1, w_s0=self.w_primary, w_s1=self.w_aux)
        occ4 = torch.cat([out0["occ_logits"].float().view(2), out1["occ_logits"].float().view(2)], dim=0)
        res_d: dict[str, torch.Tensor] = {
            "mask_logits": z_hel.view(1, 1, 1, r0, r0),
            "mask_probs": p_hel.view(1, 1, 1, r0, r0),
            "occ_logits": self._fuse_occ(occ4, w4),
        }
        if "pred_iou" in out0 and "pred_iou" in out1:
            pi4 = torch.cat([out0["pred_iou"].double().view(2), out1["pred_iou"].double().view(2)], dim=0)
            pi4_safe = torch.where(w4 > 0.0, pi4, torch.zeros_like(pi4))
            res_d["pred_iou"] = (w4 * pi4_safe).sum().float().view(1, 1, 1)
        if "pre_occ_logits" in out0 and "pre_occ_logits" in out1:
            po4 = torch.cat([out0["pre_occ_logits"].float().view(2), out1["pre_occ_logits"].float().view(2)], dim=0)
            res_d["pre_occ_logits"] = self._fuse_occ(po4, w4)
        return res_d

    def canonical_quality(self, res_d: dict[str, torch.Tensor]) -> torch.Tensor:
        """ONE pre-HMM quality from the fused canonical output (same rule as `_compute_eviction_quality`), shape [1]."""
        eng = self.stream_primary
        with torch.amp.autocast(device_type=res_d["occ_logits"].device.type, enabled=False):
            occ_raw = res_d["occ_logits"].float().reshape(1)
            occ_l = torch.where(torch.isnan(occ_raw), torch.full_like(occ_raw, 40.0), occ_raw.clamp(-40.0, 40.0))
            occ_prob = torch.sigmoid(occ_l)
            policy = eng.cfg.kv_quality_policy
            if policy == "occ_prob":
                return occ_prob
            prob = torch.sigmoid(res_d["mask_logits"].float().reshape(1, -1))
            fg = prob >= 0.5
            area = fg.sum(dim=-1).float()
            valid = area >= 4.0
            if eng._prompt_area_in is not None:
                pa = eng._prompt_area_in.reshape(-1)[:1].to(device=area.device, dtype=torch.float32)
                valid = valid & ((pa <= 0.0) | ((area >= 0.25 * pa) & (area <= 4.0 * pa)))
            fg_conf = torch.where(fg, prob, torch.zeros_like(prob)).sum(dim=-1) / area.clamp_min(1.0)
            if policy == "eval_pred_iou" and "pred_iou" in res_d:
                pi = res_d["pred_iou"].float().reshape(1)
                conf = torch.where(torch.isfinite(pi), pi.clamp(0.0, 1.0), fg_conf)
            else:
                conf = fg_conf
            return torch.where(valid, occ_prob * conf, torch.zeros_like(occ_prob))

    @staticmethod
    def _plan_commit_int64(bnk: Any, q_new: torch.Tensor, cur_step64_t: torch.Tensor,
                           *, min_gap: int = 2, num_key: int = 4) -> dict[str, Any]:
        """64-bit exact `two_timescale` KV eviction plan (`0` `int32` overflow past `step_idx >= 2**31`)."""
        assert bnk.phys is not None and bnk.step is not None and bnk.valid is not None and bnk.qual is not None
        assert bnk.prompt_step is not None
        M = int(bnk.cap_dyn)
        B = int(bnk.phys.shape[0])
        dev = bnk.phys.device
        if M == 0:
            return {"noop": True}
        f_step = bnk.step.to(dtype=torch.int64).unsqueeze(1)          # [B, 1, M]
        p_step = bnk.prompt_step.to(dtype=torch.int64)                # [B, 1]
        f_valid = bnk.valid.unsqueeze(1)                              # [B, 1, M]
        q_slot = bnk.qual.detach().to(dtype=torch.float64).clamp(0.0, 1.0).unsqueeze(1)
        if M > 1:
            recency = (torch.arange(M, device=dev, dtype=torch.float64) * (1e-9 / float(M))).view(1, 1, M)
            m_key = min(max(int(num_key), 1), M - 1)
            eff_gap = max(int(min_gap), 1)
            pin_steps = f_step[:, :, :m_key]
            pin_quals = q_slot[:, :, :m_key]
            cand_step = f_step[:, :, m_key]
            cand_qual = q_slot[:, :, m_key]
            gaps = (cand_step.unsqueeze(2) - pin_steps).clamp_min(0)
            min_gap_found, closest_idx = gaps.min(dim=2)
            is_crowded = min_gap_found < eff_gap
            closest_qual = pin_quals.gather(2, closest_idx.unsqueeze(2)).squeeze(2)
            prom_crowded = cand_qual > closest_qual + 1e-12
            age_pin = gaps.to(dtype=torch.float64)
            eff_pin_qual = pin_quals - 0.05 * (1.0 - torch.exp(-age_pin / 32.0))
            worst_idx = (eff_pin_qual + recency[:, :, :m_key]).argmin(dim=2)
            worst_eff_qual = eff_pin_qual.gather(2, worst_idx.unsqueeze(2)).squeeze(2)
            prom_spaced = cand_qual > worst_eff_qual + 1e-12
            cand_idx_t = torch.full((B, 1), m_key, device=dev, dtype=torch.long)
            target_pin = torch.where(is_crowded, closest_idx, worst_idx)
            do_promote = torch.where(is_crowded, prom_crowded, prom_spaced)
            chosen = torch.where(do_promote, target_pin, cand_idx_t)
            valid_score = torch.ones((B, 1, M), device=dev, dtype=torch.float64) + recency
            valid_score = valid_score.scatter(2, chosen.unsqueeze(2),
                                              torch.zeros((B, 1, 1), device=dev, dtype=torch.float64))
            is_stale = f_valid & (f_step <= p_step.unsqueeze(2))
            slot_scores = torch.where(f_valid, torch.where(is_stale, -1e6 + recency, valid_score), -1e9 + recency)
            evict = slot_scores.argmin(dim=2)[:, 0]
        else:
            evict = torch.zeros((B,), device=dev, dtype=torch.long)
        p = bnk.phys.gather(1, evict.unsqueeze(1))
        r = torch.arange(M - 1, device=dev, dtype=torch.long).view(1, M - 1)
        keep = r + (r >= evict.unsqueeze(1)).to(dtype=torch.long)
        cur_col = cur_step64_t.reshape(1, 1).to(dtype=torch.int64).expand(B, 1)
        q_clean = torch.nan_to_num(q_new.detach().float().view(B, 1), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        return {
            "p": p.squeeze(1).contiguous(),
            "phys": torch.cat([bnk.phys.gather(1, keep), p], dim=1),
            "step": torch.cat([bnk.step.to(dtype=torch.int64).gather(1, keep), cur_col], dim=1),
            "valid": torch.cat([bnk.valid.gather(1, keep), torch.ones((B, 1), device=dev, dtype=torch.bool)], dim=1),
            "qual": torch.cat([bnk.qual.gather(1, keep), q_clean], dim=1),
        }

    def _phase3(self, q1: torch.Tensor, is_step0: bool) -> None:
        if is_step0:
            return
        e0, e1 = self.stream_primary, self.stream_aux
        if not len(e0.kv_banks):
            return
        self._promote_bank_steps_int64(e0)
        self._promote_bank_steps_int64(e1)
        first = next(iter(e0.kv_banks.values()))
        B = int(first.phys.shape[0]) if first.phys is not None else 2
        qB = q1.reshape(1).expand(B).contiguous()
        step64_t = getattr(e0, "_g28c2_step64_t", None)
        assert step64_t is not None
        plan = self._plan_commit_int64(first, qB, step64_t, min_gap=e0.cfg.kv_min_gap, num_key=e0.cfg.kv_num_key)
        for eng in (e0, e1):
            for bnk in eng.kv_banks.values():
                bnk.apply_commit(plan)

    def _tick_body(self, f: torch.Tensor, f_aux: torch.Tensor | None,
                   pm_pairs: tuple[torch.Tensor, torch.Tensor] | None, is_step0: bool,
                   *, fill_step: bool) -> dict[str, torch.Tensor]:
        H_in, W_in = int(f.shape[-2]), int(f.shape[-1])
        r0 = self.res_primary
        f0_pair, f1_pair = self._prep(f, f_aux)
        pm0, pm1 = pm_pairs if pm_pairs is not None else (None, None)
        out0 = self._phase1(self.stream_primary, f0_pair, pm0, is_step0, fill_step=fill_step)
        out1 = self._phase1(self.stream_aux, f1_pair, pm1, is_step0, fill_step=fill_step)
        res_d = self._phase2(out0, out1, f.device)
        q1 = self.canonical_quality(res_d)
        self._phase3(q1, is_step0)
        if self.keep_input_hw and (H_in != r0 or W_in != r0):
            z_up = F.interpolate(res_d["mask_logits"].view(1, 1, r0, r0), size=(H_in, W_in),
                                 mode="bilinear", align_corners=False)
            res_d["mask_logits"] = z_up.view(1, 1, 1, H_in, W_in)
            res_d["mask_probs"] = torch.sigmoid(z_up).view(1, 1, 1, H_in, W_in)
        res_d["canonical_quality"] = q1.view(1, 1, 1)
        return res_d

    # ---- unified graph & persistent reset ----
    def _steady(self) -> bool:
        g28 = self.g28
        for eng in (self.stream_primary, self.stream_aux):
            if not 0 < eng.step_idx < _WIDE_STEP or not len(eng.kv_banks):
                return False
            if not all(b.buf_k is not None and b.n_valid == b.cap_dyn for b in eng.kv_banks.values()):
                return False
        m = self.stream_primary.model
        return not (g28._module_has_inference_tensors(m) or g28._model_has_any_hooks(m))

    @staticmethod
    def _cfg_policy_sig(c: Any) -> tuple[Any, ...]:
        return (
            int(getattr(c, "k_mem", 0)),
            str(getattr(c, "kv_quality_policy", "")),
            int(getattr(c, "kv_num_key", 0)),
            int(getattr(c, "kv_min_gap", 0)),
            bool(getattr(c, "hyena_ring_fp32", False)),
            bool(getattr(c, "hyena_bf16_ring", False)),
            bool(getattr(c, "enable_static_mxfp8", False)),
            int(getattr(c, "mxfp8_min_m", 0)),
        )

    def _full_model_sig(self, m: torch.nn.Module) -> tuple[Any, ...]:
        return (self.g28._compute_model_signature(m), _module_scalar_policy_sig(m))

    def _make_graph_key(self, f: torch.Tensor, f_aux: torch.Tensor | None) -> tuple[Any, ...]:
        aux_sig = None if f_aux is None else (tuple(f_aux.shape), f_aux.dtype)
        is_cuda = f.is_cuda
        ac_en = bool(torch.is_autocast_enabled("cuda")) if is_cuda else False
        ac_dt = torch.get_autocast_dtype("cuda") if is_cuda else None
        mm_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        cd_tf32 = bool(torch.backends.cudnn.allow_tf32)
        return (
            tuple(f.shape),
            f.dtype,
            f.device,
            aux_sig,
            bool(self.keep_input_hw),
            int(self.res_primary),
            int(self.res_aux),
            self._current_nw4(),
            self._cfg_policy_sig(self.stream_primary.cfg),
            self._cfg_policy_sig(self.stream_aux.cfg),
            _hy72_active_top(),
            mm_tf32,
            cd_tf32,
            ac_en,
            ac_dt,
        )

    @staticmethod
    def _snap_ext(eng: Any) -> dict[str, Any]:
        s64 = getattr(eng, "_g28c2_step64_t", None)
        mx = getattr(eng, "_mxfp8", None)
        return {
            "step64": (s64, s64.clone()) if isinstance(s64, torch.Tensor) else None,
            "hy_objs": dict(eng.hyena_states),
            "mf_obj": eng.mf_state,
            "mot_obj": eng.motion_state,
            "gdn2_w": dict(eng._gdn2_w_qkv),
            "fa3d_w": dict(eng._fa3d_w_kv),
            "q_bufs": dict(eng.q_bhld_bufs),
            "rope_q": dict(eng.rope_q_table),
            "rope_k": dict(eng.rope_k_table),
            "mxfp8": dict(mx._cache) if mx is not None else None,
        }

    @staticmethod
    def _restore_containers_pre(eng: Any, ext: dict[str, Any]) -> None:
        # Restore pre-rebind state dataclass objects BEFORE `_restore_engine_state` so `_restore_engine_state` never
        # overwrites CUDAGraph anchor pointers on `self._graph_anchors` with temporary clones!
        eng.hyena_states = dict(ext["hy_objs"])
        eng.mf_state = ext["mf_obj"]
        eng.motion_state = ext["mot_obj"]

    @staticmethod
    def _restore_ext(eng: Any, ext: dict[str, Any]) -> None:
        s64_s = ext["step64"]
        if s64_s is None:
            eng._g28c2_step64_t = None
        else:
            s_o, s_c = s64_s
            cur = getattr(eng, "_g28c2_step64_t", None)
            if cur is s_o:
                cur.copy_(s_c)
            else:
                eng._g28c2_step64_t = s_c.clone()
        eng._gdn2_w_qkv = dict(ext["gdn2_w"])
        eng._fa3d_w_kv = dict(ext["fa3d_w"])
        eng.q_bhld_bufs = dict(ext["q_bufs"])
        eng.rope_q_table = dict(ext["rope_q"])
        eng.rope_k_table = dict(ext["rope_k"])
        mx = getattr(eng, "_mxfp8", None)
        if mx is not None and ext["mxfp8"] is not None:
            mx._cache = dict(ext["mxfp8"])

    def _capture(self, f: torch.Tensor, f_aux: torch.Tensor | None, sig: Any) -> None:
        dev = f.device
        e0, e1 = self.stream_primary, self.stream_aux
        self._w4_dev(dev)
        snap0 = e0._snapshot_engine_state()
        snap1 = e1._snapshot_engine_state()
        ext0 = self._snap_ext(e0)
        ext1 = self._snap_ext(e1)
        pins_before = set(_CAPTURED_KHAT_PINS.keys())
        cur = torch.cuda.current_stream(dev)
        s_cap = torch.cuda.Stream(device=dev)
        g = torch.cuda.CUDAGraph()
        static_in = f.clone()
        static_aux = f_aux.clone() if f_aux is not None else None
        ok = False
        try:
            e0.step_t.fill_(self._step32_val(e0.step_idx, int(e0.cfg.k_mem)))
            e1.step_t.fill_(self._step32_val(e1.step_idx, int(e1.cfg.k_mem)))
            e0._g28c2_step64_t.fill_(int(e0.step_idx))
            e1._g28c2_step64_t.fill_(int(e1.step_idx))
            s_cap.wait_stream(cur)
            with torch.cuda.stream(s_cap):
                for _ in range(2):
                    self._tick_body(static_in, static_aux, None, False, fill_step=False)
            torch.cuda.synchronize(dev)
            with torch.cuda.graph(g, stream=s_cap):
                g_out = self._tick_body(static_in, static_aux, None, False, fill_step=False)
            torch.cuda.synchronize(dev)
            ok = True
        finally:
            cur.wait_stream(s_cap)
            self._restore_containers_pre(e0, ext0)
            self._restore_containers_pre(e1, ext1)
            e0._restore_engine_state(snap0)
            e1._restore_engine_state(snap1)
            self._restore_ext(e0, ext0)
            self._restore_ext(e1, ext1)
            self._wrap_banks()
        assert ok
        for tid in list(self._own_khat_pin_ids):
            _CAPTURED_KHAT_PINS.pop(tid, None)
        self._own_khat_pin_ids = set(_CAPTURED_KHAT_PINS.keys()) - pins_before
        anchors0, anchors1 = self._capture_anchors(e0), self._capture_anchors(e1)
        self._graph_pins = [self._w4_dev(dev), *anchors0["khat_pins"], *anchors1["khat_pins"]]
        self._graph = g
        self._g_in = static_in
        self._g_in_aux = static_aux
        self._g_out = g_out
        self._graph_key = self._make_graph_key(f, f_aux)
        self._graph_anchors = (anchors0, anchors1)
        self._graph_model_sig = sig
        self._graph_bound = True
        self.n_captures += 1

    def _validate_frame(self, frame: torch.Tensor, name: str) -> torch.Tensor:
        g28 = self.g28
        if not isinstance(frame, torch.Tensor) or frame.is_complex() or not frame.is_floating_point():
            raise TypeError(f"{name} must be a real floating tensor [3,H,W] or [1,3,H,W]")
        g28._check_tensor_storage_bounds(frame, name)
        f = g28._materialize_clean(frame)
        if f.ndim == 4:
            if int(f.shape[0]) != 1:
                raise ValueError(f"{name} expects a single frame, got {tuple(frame.shape)}")
            f = f.squeeze(0)
        if f.ndim != 3 or int(f.shape[0]) != 3 or int(f.shape[1]) < 1 or int(f.shape[2]) < 1:
            raise ValueError(f"expected [3,H,W] {name} with H,W>=1, got {tuple(frame.shape)}")
        return f

    @torch.inference_mode()
    def step(
        self,
        frame: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
        *,
        frame_aux: torch.Tensor | None = None,
        prompt_mask_aux: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        g28 = self.g28
        with self._lock:
            if self._closed:
                raise RuntimeError("PostFusionHellingerStreamTTA is closed; call reset() to reopen")
            e0, e1 = self.stream_primary, self.stream_aux
            if self._poisoned or e0._poisoned or e1._poisoned or e0.step_idx != e1.step_idx:
                self._poisoned = True
                raise RuntimeError("PostFusionHellingerStreamTTA state is poisoned or desynchronized; call reset()")
            if e0.model.training or e1.model.training:
                raise RuntimeError("PostFusionHellingerStreamTTA.step requires model.eval()")
            g28._validate_supported_streaming_model(e0.model)
            f = self._validate_frame(frame, "frame")
            f_aux = None if frame_aux is None else self._validate_frame(frame_aux, "frame_aux")
            if f_aux is not None and (f_aux.device != f.device or f_aux.dtype != f.dtype):
                raise ValueError("frame_aux must match frame device and dtype")
            is_step0 = e0.step_idx == 0
            if is_step0 and prompt_mask is None:
                raise ValueError("prompt_mask is required on step 0")
            if (not is_step0) and (prompt_mask is not None or prompt_mask_aux is not None):
                raise ValueError("mid-clip prompt_mask / prompt_mask_aux on step > 0 is unsupported; call reset() first")
            if is_step0 and prompt_mask is None and prompt_mask_aux is not None:
                raise ValueError("prompt_mask_aux requires prompt_mask on step 0")
            if not is_step0:
                sig0 = e0._session_input_sig
                if sig0 is not None and (sig0[4] != f.device or sig0[5] != f.dtype):
                    raise ValueError("frame (device, dtype) changed mid-clip; call reset()")
            self._current_nw4()

            cur_s0 = e0._sync_stream_before_access(f.device)
            cur_s1 = e1._sync_stream_before_access(f.device)
            transactional = bool(e0.cfg.transactional_step or e1.cfg.transactional_step)
            snap0 = e0._snapshot_engine_state() if transactional else None
            snap1 = e1._snapshot_engine_state() if transactional else None
            ext0 = self._snap_ext(e0) if transactional else None
            ext1 = self._snap_ext(e1) if transactional else None
            prev_model_sig = self._model_sig
            step_before = e0.step_idx
            mutating = False
            try:
                has_inf_w = bool(g28._module_has_inference_tensors(e0.model))
                if has_inf_w or (not self.weights_static) or self._model_sig is None:
                    sig = self._full_model_sig(e0.model)
                    if has_inf_w:
                        for eng in (e0, e1):
                            eng._invalidate_weight_caches()
                        if self._graph is not None:
                            self._reset_graph()
                    elif (self._model_sig is not None and sig != self._model_sig) or (
                        self._graph_model_sig is not None and sig != self._graph_model_sig
                    ):
                        for eng in (e0, e1):
                            eng._invalidate_weight_caches()
                        self._reset_graph()
                    self._model_sig = sig
                else:
                    sig = self._model_sig

                with (torch.cuda.device(f.device) if f.is_cuda else contextlib.nullcontext()):
                    pm_pairs = (
                        self._prep_prompt(prompt_mask, f.dtype, f.device, prompt_mask_aux=prompt_mask_aux)
                        if prompt_mask is not None else None
                    )
                    use_graph = (
                        self.unified_graph and f.is_cuda and pm_pairs is None and (not is_step0)
                        and (not torch.cuda.is_current_stream_capturing()) and self._steady()
                    )
                    mutating = True
                    if use_graph:
                        key = self._make_graph_key(f, f_aux)
                        if self._graph is not None and self._graph_key == key and self._graph_model_sig == sig:
                            if not self._graph_bound:
                                assert self._graph_anchors is not None
                                a0, a1 = self._graph_anchors
                                if self._can_rebind_anchors(e0, a0) and self._can_rebind_anchors(e1, a1):
                                    self._apply_rebind_anchors(e0, a0)
                                    self._apply_rebind_anchors(e1, a1)
                                    self._wrap_banks()
                                    self._graph_bound = True
                                    self.n_persistent_rebinds += 1
                                else:
                                    self._capture(f, f_aux, sig)
                        else:
                            self._capture(f, f_aux, sig)
                        assert self._graph is not None and self._g_in is not None and self._g_out is not None
                        e0.step_t.fill_(self._step32_val(e0.step_idx, int(e0.cfg.k_mem)))
                        e1.step_t.fill_(self._step32_val(e1.step_idx, int(e1.cfg.k_mem)))
                        e0._g28c2_step64_t.fill_(int(e0.step_idx))
                        e1._g28c2_step64_t.fill_(int(e1.step_idx))
                        self._g_in.copy_(f)
                        if f_aux is not None and self._g_in_aux is not None:
                            self._g_in_aux.copy_(f_aux)
                        self._graph.replay()
                        out_ret = (
                            {k: v.clone() for k, v in self._g_out.items()} if self.clone_outputs else dict(self._g_out)
                        )
                        e0.step_idx += 1
                        e1.step_idx += 1
                        self.n_replays += 1
                        e0._record_stream_after_access(cur_s0, f.device)
                        e1._record_stream_after_access(cur_s1, f.device)
                        return out_ret

                    out = self._tick_body(f, f_aux, pm_pairs, is_step0, fill_step=True)
                e0.step_idx += 1
                e1.step_idx += 1
                self.n_eager += 1
                e0._record_stream_after_access(cur_s0, f.device)
                e1._record_stream_after_access(cur_s1, f.device)
                return out
            except BaseException:
                if snap0 is not None and snap1 is not None and ext0 is not None and ext1 is not None:
                    self._restore_containers_pre(e0, ext0)
                    self._restore_containers_pre(e1, ext1)
                    e0._restore_engine_state(snap0)
                    e1._restore_engine_state(snap1)
                    self._restore_ext(e0, ext0)
                    self._restore_ext(e1, ext1)
                    self._model_sig = prev_model_sig
                    self._graph_bound = False
                    self._wrap_banks()
                    e0._poisoned = False
                    e1._poisoned = False
                    self._poisoned = False
                elif mutating or e0._poisoned or e1._poisoned or e0.step_idx != step_before or e1.step_idx != step_before:
                    self._poisoned = True
                    e0._poisoned = True
                    e1._poisoned = True
                e0._record_stream_after_access(cur_s0, f.device)
                e1._record_stream_after_access(cur_s1, f.device)
                raise

    def bank_metadata(self) -> list[dict[str, torch.Tensor]]:
        """(phys, step, valid, qual) of every KV bank of both engines (for shared-plan verification)."""
        with self._lock:
            rows = []
            for eng in (self.stream_primary, self.stream_aux):
                for _k, b in sorted(eng.kv_banks.items()):
                    if b.phys is not None:
                        cur_s = None
                        if b.phys.is_cuda:
                            cur_s = eng._sync_stream_before_access(b.phys.device)
                        rows.append({"phys": b.phys.clone(), "step": b.step.clone(), "valid": b.valid.clone(),
                                     "qual": b.qual.clone()})
                        if b.phys.is_cuda and cur_s is not None:
                            eng._record_stream_after_access(cur_s, b.phys.device)
            return rows


# =============================================================================
# 3. Stage B: suffix-only high-res decoder + bounded per-video pure-2D RGB stem / corr_enc cache (calibrated 0.0 ULP)
# =============================================================================
#
# Per-frame results of GroupNorm-bearing 2D stacks are only batch-invariant above a small batch threshold (GB300,
# 1152^2: N >= 6 is bit-identical to N = 16, N <= 4 is not -- see bench JSON `stage_b_batch_invariance`).  Stage B
# therefore always runs its reduced work in batches of >= `n_pad` frames and only for configurations whose result was
# VERIFIED bit-identical to the stock path once (shape-keyed calibration: stock + fast on the first window of every
# (shape, batch) configuration. A mismatch uses the stock path until the calibration entry expires). So every
# output Stage B ever returns is the stock output bit-for-bit, by construction.
#
#   B1  suffix-only decoder: everything up to and including `DecoderIterCorr2Pass` (causal prototypes need all
#       frames) runs on all T frames; the high-res s=4 -> s=2 -> s=1 path (`fuse_s2` + Sobel convex upsample) runs
#       only on the last P = max(n_keep, ceil(n_pad / B)) frames and only the last `n_keep` mask logits are returned.
#   B2  RGB stem cache: `HighResBoundaryStem` pure-RGB part (s2_in, s2_blk, s4_in, s4_blk -- BEFORE the t=0 prompt
#       add) and `corr_enc` of non-prompt frames are cached per (CPU frame identity, view) with weakref + version
#       keys in a bounded LRU per handle; the contextual trunk L0-L3 is never cached.

import collections

_TLS_B = threading.local()


def _models_mod() -> types.ModuleType:
    from second_opt.vos import models as vm

    return vm


def _window_frame_token(frames: torch.Tensor) -> tuple[Any, ...]:
    tok = _tensor_token(frames)
    if tok is not None:
        return tok
    # Inference tensors have no version counter. A window still holds the
    # original tensor, so identity is stable for the duration of this call.
    ptr = 0 if _is_fake_tensor(frames) or frames.is_meta else frames.data_ptr()
    return (
        "id", id(frames), ptr, tuple(frames.shape), tuple(frames.stride()),
        frames.dtype, frames.device, bool(frames.is_neg()), bool(frames.is_conj()), bool(frames._is_zerotensor()),
    )


@dataclasses.dataclass
class _StageBWindow:
    n_keep: int | None
    frame_objs: Sequence[Sequence[torch.Tensor]] | None
    view_tag: str
    expected_frames: torch.Tensor | None = None
    expected_frames_tok: tuple[Any, ...] | None = None
    frames_changed: bool = False
    pixels: torch.Tensor | None = None

    def track_frames(self, frames: torch.Tensor) -> None:
        self.expected_frames = frames
        self.expected_frames_tok = _window_frame_token(frames)
        if not frames.is_inference():
            return
        # An outer module unknown to this handle can mutate pixels without changing
        # any metadata. Stage A supplies versioned tensors, so only direct callers
        # need a snapshot. Avoid device synchronization on unversioned CUDA inputs.
        if frames.device.type != "cpu" or _is_fake_tensor(frames):
            self.frames_changed = True
            return
        self.pixels = frames.detach().clone()

    def frames_match(self, frames: torch.Tensor | None = None) -> bool:
        # corr_enc only sees features. Remember replacements seen by the RGB paths
        # and check for any further in-place mutation of the original frames.
        if self.expected_frames is None and frames is not None and frames.is_inference():
            self.track_frames(frames)
        if self.expected_frames_tok is not None and not self.frames_changed:
            if frames is None:
                frames = self.expected_frames
            self.frames_changed = (
                frames is None or _window_frame_token(frames) != self.expected_frames_tok
                or (self.pixels is not None and not torch.equal(frames, self.pixels))
            )
        return not self.frames_changed


@contextlib.contextmanager
def stage_b_window(n_keep: int | None, frame_objs: Sequence[Sequence[torch.Tensor]] | None, view_tag: str,
                   expected_frames: torch.Tensor | None = None):
    """Set by Stage A around one `_run_model_batch` call: which frames the model sees (CPU u8 identities) + view."""
    prev = getattr(_TLS_B, "ctx", None)
    window = _StageBWindow(n_keep, frame_objs, view_tag)
    if expected_frames is not None:
        window.track_frames(expected_frames)
    _TLS_B.ctx = window
    try:
        yield window
    finally:
        _TLS_B.ctx = prev


def _ctx() -> _StageBWindow | None:
    return getattr(_TLS_B, "ctx", None)


@dataclasses.dataclass(frozen=True)
class _WeightSignature:
    tokens: tuple[Any, ...]
    policy: tuple[Any, ...]
    # Keep each allocation alive exactly as long as a key (including calibration)
    # can still match its data_ptr. Tensor values must never participate in equality.
    pins: tuple[torch.Tensor, ...] = dataclasses.field(compare=False, repr=False)


@dataclasses.dataclass
class _StemEntry:
    frame: _CachedFrame
    f2: torch.Tensor
    f4: torch.Tensor
    sid: int | None = None
    phi: torch.Tensor | None = None
    phi_sig: Any = None
    phi_sid: int | None = None


@dataclasses.dataclass
class _RGBEntry:
    frame: _CachedFrame
    features: torch.Tensor
    sid: int | None


import copy

_STAGE_B_LOCK = threading.RLock()
_STAGE_B_MODEL_HANDLES: dict[int, list[weakref.ReferenceType[StageBHandle]]] = {}
_STAGE_B_MOD_STACKS: dict[int, list[tuple[list[bool], Any, str, Any]]] = {}
_STAGE_B_CLS_PATCHES: dict[type, tuple[Any, Any]] = {}


def _identity_passthrough(x: Any) -> Any:
    return x


def _unwrap_vos_model_chain(model: torch.nn.Module) -> list[torch.nn.Module]:
    chain: list[torch.nn.Module] = []
    cur = model
    seen: set[int] = set()
    while isinstance(cur, torch.nn.Module) and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        mods = getattr(cur, "_modules", None)
        if isinstance(mods, dict) and isinstance(mods.get("decoder"), torch.nn.Module) and isinstance(
            mods.get("stem"), torch.nn.Module
        ) and not hasattr(cur, "_orig_mod"):
            break
        nxt = None
        for attr in ("_orig_mod", "module", "model"):
            cand = (mods.get(attr) if isinstance(mods, dict) and attr in mods else None) or getattr(cur, attr, None)
            if isinstance(cand, torch.nn.Module) and cand is not cur:
                nxt = cand
                break
        if nxt is None:
            break
        cur = nxt
    return chain


def _unwrap_vos_model(model: torch.nn.Module) -> torch.nn.Module:
    return _unwrap_vos_model_chain(model)[-1]


def _submod(m: torch.nn.Module, name: str) -> torch.nn.Module | None:
    mods = getattr(m, "_modules", None)
    if isinstance(mods, dict):
        sm = mods.get(name)
        if isinstance(sm, torch.nn.Module):
            return sm
    sm2 = getattr(m, name, None)
    return sm2 if isinstance(sm2, torch.nn.Module) else None


def _has_any_hooks(mod: torch.nn.Module) -> bool:
    g_mod = torch.nn.modules.module
    if bool(getattr(g_mod, "_global_forward_hooks", None) or getattr(g_mod, "_global_forward_pre_hooks", None)):
        return True
    for sub in mod.modules():
        if bool(sub._forward_hooks or sub._forward_pre_hooks):
            return True
    return False


def _stage_b_top_for_mod(mod_id: int) -> tuple["StageBHandle", str] | None:
    stk = _STAGE_B_MOD_STACKS.get(mod_id)
    if not stk:
        return None
    for i in range(len(stk) - 1, -1, -1):
        tok, h_ref, kind, m_ref = stk[i]
        if tok[0] and m_ref() is not None:
            h = h_ref()
            if h is not None:
                return h, kind
    return None


def _stage_b_orig_bound(mod: torch.nn.Module) -> Callable[..., Any]:
    inst_fwd = mod.__dict__.get("forward")
    if isinstance(inst_fwd, _StageBInstMux):
        return inst_fwd.orig_fn
    if inst_fwd is not None:
        return inst_fwd
    cls = type(mod)
    if cls in _STAGE_B_CLS_PATCHES:
        cls_orig, _ = _STAGE_B_CLS_PATCHES[cls]
        return lambda *a, **kw: cls_orig(mod, *a, **kw)
    cls_fn = cls.forward
    return lambda *a, **kw: cls_fn(mod, *a, **kw)


class _StageBInstMux:
    """Picklable, deepcopy-safe instance-level `forward` multiplexer preserving a pre-existing custom `mod.forward`."""

    def __init__(self, mod: torch.nn.Module, orig_fn: Any) -> None:
        self._mod_ref = weakref.ref(mod)
        self._mod_id = id(mod)
        self.orig_fn = orig_fn

    def __call__(self, *a: Any, **kw: Any) -> Any:
        if torch.compiler.is_compiling():
            return self.orig_fn(*a, **kw)
        mod = self._mod_ref()
        if mod is None:
            return self.orig_fn(*a, **kw)
        hit = _stage_b_top_for_mod(self._mod_id)
        if hit is None:
            return self.orig_fn(*a, **kw)
        h, kind = hit
        return h._dispatch(kind, mod, self.orig_fn, *a, **kw)

    def __copy__(self) -> Any:
        return copy.copy(self.orig_fn)

    def __deepcopy__(self, memo: Any) -> Any:
        return copy.deepcopy(self.orig_fn, memo)

    def __reduce__(self) -> Any:
        return (_identity_passthrough, (self.orig_fn,))


def _stage_b_patch_cls(cls: type) -> None:
    cur = cls.__dict__.get("forward")
    if cls in _STAGE_B_CLS_PATCHES:
        orig_fn, our_fn = _STAGE_B_CLS_PATCHES[cls]
        if cur is orig_fn:
            cls.forward = our_fn  # type: ignore[attr-defined]
        return
    orig_fn = cls.forward  # type: ignore[attr-defined]

    @functools.wraps(orig_fn)
    def _g28c2_stage_b_cls_fwd(self_mod: torch.nn.Module, *a: Any, **kw: Any) -> Any:
        if torch.compiler.is_compiling():
            return orig_fn(self_mod, *a, **kw)
        hit = _stage_b_top_for_mod(id(self_mod))
        if hit is None:
            return orig_fn(self_mod, *a, **kw)
        h, kind = hit
        return h._dispatch(kind, self_mod, lambda *aa, **kk: orig_fn(self_mod, *aa, **kk), *a, **kw)

    _STAGE_B_CLS_PATCHES[cls] = (orig_fn, _g28c2_stage_b_cls_fwd)
    cls.forward = _g28c2_stage_b_cls_fwd  # type: ignore[attr-defined]


def _stage_b_register_mod(mod: torch.nn.Module, tok: list[bool], h_ref: Any, kind: str) -> None:
    mid = id(mod)
    inst_fwd = mod.__dict__.get("forward")
    if inst_fwd is None:
        _stage_b_patch_cls(type(mod))
    elif not isinstance(inst_fwd, _StageBInstMux):
        mod.forward = _StageBInstMux(mod, inst_fwd)  # type: ignore[method-assign]
    stk = [it for it in _STAGE_B_MOD_STACKS.get(mid, ()) if it[0][0] and it[1]() is not None and it[3]() is not None]
    stk.append((tok, h_ref, kind, weakref.ref(mod)))
    _STAGE_B_MOD_STACKS[mid] = stk


def _stage_b_cleanup() -> None:
    for mid, refs in list(_STAGE_B_MODEL_HANDLES.items()):
        active = [ref for ref in refs if (handle := ref()) is not None and handle.installed]
        if active:
            _STAGE_B_MODEL_HANDLES[mid] = active
        else:
            _STAGE_B_MODEL_HANDLES.pop(mid, None)
    live_classes: set[type] = set()
    for mid in list(_STAGE_B_MOD_STACKS.keys()):
        old_stk = _STAGE_B_MOD_STACKS[mid]
        new_stk = [it for it in old_stk if it[0][0] and it[1]() is not None and it[3]() is not None]
        if new_stk:
            _STAGE_B_MOD_STACKS[mid] = new_stk
            for _t, _hr, _k, mr in new_stk:
                m_obj = mr()
                if m_obj is not None and "forward" not in m_obj.__dict__:
                    live_classes.add(type(m_obj))
        else:
            _STAGE_B_MOD_STACKS.pop(mid, None)
            for _t, _hr, _k, mr in old_stk:
                m_obj = mr()
                if m_obj is not None:
                    cur_f = m_obj.__dict__.get("forward")
                    if isinstance(cur_f, _StageBInstMux):
                        m_obj.forward = cur_f.orig_fn  # type: ignore[method-assign]
                    break
    for cls in list(_STAGE_B_CLS_PATCHES.keys()):
        if cls not in live_classes:
            orig_fn, our_fn = _STAGE_B_CLS_PATCHES[cls]
            if cls.__dict__.get("forward") is our_fn:
                cls.forward = orig_fn  # type: ignore[attr-defined]
                del _STAGE_B_CLS_PATCHES[cls]


def _stage_b_drop_tok(tok: list[bool]) -> None:
    tok[0] = False
    if _STAGE_B_LOCK.acquire(blocking=False):
        try:
            _stage_b_cleanup()
        finally:
            _STAGE_B_LOCK.release()


class StageBHandle:
    """Reversible, buried-wrapper-safe, pickle/deepcopy-safe per-model-instance Stage B install (`decoder` /
    `pointrend_head` / `stem` / `patch_embed` / `corr_enc`; unwraps ALF/QM wrappers; NEVER caches contextual `L0-L3`!)."""

    def __init__(self, model: torch.nn.Module, *, n_pad: int = 6, stem_cache_frames: int = 128,
                 enable_suffix: bool = True, enable_stem_cache: bool = True) -> None:
        self.raw_model = model
        self._wrapper_chain = _unwrap_vos_model_chain(model)
        self.model = self._wrapper_chain[-1]
        self.n_pad = int(n_pad)
        self.cap = int(stem_cache_frames)
        self.enable_suffix = bool(enable_suffix)
        self.enable_stem_cache = bool(enable_stem_cache)
        self._cache_lock = threading.RLock()
        self.calib: dict[tuple[Any, ...], Any] = {}
        # Share pins across frame and calibration keys without extending their lifetime.
        self._weight_sigs: weakref.WeakValueDictionary[int, _WeightSignature] = weakref.WeakValueDictionary()
        self._inference_pixels: torch.Tensor | None = None
        self._inference_key = object()
        self.cache: "collections.OrderedDict[tuple[Any, ...], _StemEntry]" = collections.OrderedDict()
        self.rgb_cache: "collections.OrderedDict[tuple[Any, ...], _RGBEntry]" = collections.OrderedDict()
        self.counters = collections.Counter()
        self._cl2 = False
        self._cl4 = False
        self._clphi = False
        self._tok: list[bool] = [False]
        self._fin: weakref.finalize | None = None

    @property
    def installed(self) -> bool:
        return bool(self._tok[0])

    def __copy__(self) -> "StageBHandle":
        return StageBHandle(self.raw_model, n_pad=self.n_pad, stem_cache_frames=self.cap,
                            enable_suffix=self.enable_suffix, enable_stem_cache=self.enable_stem_cache)

    def __deepcopy__(self, memo: Any) -> "StageBHandle":
        return self.__copy__()

    def __getstate__(self) -> dict[str, Any]:
        return {
            "raw_model": self.raw_model,
            "n_pad": self.n_pad,
            "cap": self.cap,
            "enable_suffix": self.enable_suffix,
            "enable_stem_cache": self.enable_stem_cache,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(
            state["raw_model"],
            n_pad=state["n_pad"],
            stem_cache_frames=state["cap"],
            enable_suffix=state["enable_suffix"],
            enable_stem_cache=state["enable_stem_cache"],
        )

    def _wrapper_modules(self) -> tuple[torch.nn.Module, ...]:
        # A suffix-only sibling can own an outer wrapper without patching the stem.
        modules = {id(m): m for m in self._wrapper_chain}
        for ref in _STAGE_B_MODEL_HANDLES.get(id(self.model), ()):
            handle = ref()
            if handle is not None and handle is not self and handle.installed:
                modules.update((id(m), m) for m in handle._wrapper_chain)
        # A shared stem can also be called through a different root model.
        stem = getattr(self.model, "stem", None)
        for tok, ref, _, _ in _STAGE_B_MOD_STACKS.get(id(stem), ()):
            handle = ref()
            if tok[0] and handle is not None and handle.model is not self.model:
                modules.update((id(m), m) for m in handle._wrapper_chain)
        return tuple(modules.values())

    def _has_wrapper_pre_hooks(self) -> bool:
        if getattr(torch.nn.modules.module, "_global_forward_pre_hooks", None):
            return True
        return any(m._forward_pre_hooks for m in self._wrapper_modules())

    def _root_hook_sig(self) -> tuple[Any, ...]:
        g_mod = torch.nn.modules.module
        gh = tuple(sorted(getattr(g_mod, "_global_forward_hooks", {}) or {}))
        gp = tuple(sorted(getattr(g_mod, "_global_forward_pre_hooks", {}) or {}))
        return (
            gh,
            gp,
            tuple(
                (id(m), tuple(sorted(m._forward_hooks.keys())), tuple(sorted(m._forward_pre_hooks.keys())))
                for m in self._wrapper_modules()
            ),
        )

    # ---------------- eligibility ----------------
    def _suffix_supported(self) -> bool:
        m = self.model
        d = _submod(m, "decoder")
        vm = _models_mod()
        pr = _submod(m, "pointrend_head")
        pr_ok = pr is None or (hasattr(vm, "PointRendHead") and isinstance(pr, vm.PointRendHead))
        return bool(
            d is not None
            and pr_ok
            and _submod(m, "roi_refiner") is None
            and _submod(m, "recycle_conv") is None
            and isinstance(d, vm.SimpleFPNSkipDecoder)
            and d.pixelshuffle_4x is None
            and d.convex_up is None
            and d.use_fast_2tap_v2
            and d.fuse_s2 is not None
            and not d.use_multi_obj_idbank
        )

    def _stem_supported(self) -> bool:
        vm = _models_mod()
        return isinstance(_submod(self.model, "stem"), vm.HighResBoundaryStem) and _submod(self.model, "id_bank") is None

    # ---------------- stem & rgb_proj cache ----------------
    def _frame_keys(self, c: _StageBWindow, objs: list[torch.Tensor], sig: _WeightSignature,
                    ac_sig: Any, hook_sig: Any) -> list[tuple[Any, ...]]:
        if c.pixels is None:
            return [(id(o), c.view_tag, sig, ac_sig, hook_sig) for o in objs]
        # Keep only the last verified inference batch. Include the position
        # because a hook may change just one occurrence of a repeated frame.
        prev = self._inference_pixels
        if prev is None or prev.dtype != c.pixels.dtype or (prev is not c.pixels and not torch.equal(prev, c.pixels)):
            self._inference_pixels = c.pixels
            self._inference_key = object()
        return [(id(o), c.view_tag, sig, ac_sig, hook_sig, self._inference_key, i) for i, o in enumerate(objs)]

    def _calibrate(self, key: tuple[Any, ...], value: Any) -> None:
        self.calib[key] = value
        if len(self.calib) > 64:
            self.calib.pop(next(iter(self.calib)))

    def _wsig(self, mod: torch.nn.Module | None) -> _WeightSignature | None:
        if mod is None:
            return None
        toks: list[Any] = []
        weights = tuple(itertools.chain(mod.parameters(), mod.buffers()))
        for t in weights:
            tok = _tensor_token(t)
            if tok is None:
                return None
            toks.append((id(t), tok))
        tokens, policy = tuple(toks), _module_scalar_policy_sig(mod)
        sig = self._weight_sigs.get(id(mod))
        if sig is None or sig.tokens != tokens or sig.policy != policy:
            sig = _WeightSignature(tokens, policy, tuple(t.detach() for t in weights))
            self._weight_sigs[id(mod)] = sig
        return sig

    def _stem_pure(self, st: torch.nn.Module, frames_bt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = frames_bt
        if st._channels_last_input:
            x = x.to(memory_format=torch.channels_last)
        f2 = st.s2_blk(st.s2_in(x))
        f4 = st.s4_blk(st.s4_in(f2))
        return f2, f4

    def _chunks(self, need: list[int], N: int) -> list[list[int]]:
        """Split `need` into batches of EXACTLY n_pad frames (last one padded with other window frames), so every
        cached entry is computed at the single calibrated batch size."""
        need = list(dict.fromkeys(need))
        out = []
        for s in range(0, len(need), self.n_pad):
            ch = need[s : s + self.n_pad]
            for i in range(N - 1, -1, -1):
                if len(ch) >= self.n_pad:
                    break
                if i not in ch:
                    ch.append(i)
            out.append(ch)
        return out

    def _gather_pure(self, st: torch.nn.Module, frames: torch.Tensor, objs: list[torch.Tensor],
                     keys: list[tuple[Any, ...]], force: bool = False) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Assemble pure-RGB (f2, f4) for the B*T frames from the cache, computing misses in n_pad batches."""
        N = len(objs)
        toks = [_tensor_token(o) for o in objs]
        if N < self.n_pad or any(t is None for t in toks):
            return None
        miss: list[int] = []
        seen_miss: set[Any] = set()
        for i, (o, k, tok) in enumerate(zip(objs, keys, toks)):
            e = self.cache.get(k)
            if force or e is None or not e.frame.matches(o, tok):
                if force or k not in seen_miss:
                    seen_miss.add(k)
                    miss.append(i)
            else:
                self.cache.move_to_end(k)
        miss_set = set(miss)
        n_comp = 0
        sid = torch.cuda.current_stream(frames.device).cuda_stream if frames.is_cuda else None
        for comp in self._chunks(miss, N):
            idx = torch.tensor(comp, device=frames.device)
            f2c, f4c = self._stem_pure(st, frames.index_select(0, idx))
            self._cl2 = bool(f2c.is_contiguous(memory_format=torch.channels_last) and not f2c.is_contiguous())
            self._cl4 = bool(f4c.is_contiguous(memory_format=torch.channels_last) and not f4c.is_contiguous())
            for j, i in enumerate(comp):
                if i in miss_set:    # never clobber an already-cached padding frame's `phi`!
                    o = objs[i]
                    assert toks[i] is not None
                    self.cache[keys[i]] = _StemEntry(_CachedFrame(o, toks[i]), f2c[j], f4c[j], sid=sid)
                if keys[i] in self.cache:
                    self.cache.move_to_end(keys[i])
            n_comp += len(comp)
        self.counters["stem_frames_computed"] += n_comp
        self.counters["stem_frames_reused"] += N - len(miss)
        ents = [self.cache[k] for k in keys]
        for e in ents:
            _touch_cuda_stream(e.f2, e.sid)
            _touch_cuda_stream(e.f4, e.sid)
        while len(self.cache) > max(self.cap, N + self.n_pad):
            self.cache.popitem(last=False)
        f2 = torch.stack([e.f2 for e in ents], 0)
        f4 = torch.stack([e.f4 for e in ents], 0)
        if bool(getattr(st, "_channels_last_input", False)):
            f2 = f2.contiguous(memory_format=torch.channels_last)
            f4 = f4.contiguous(memory_format=torch.channels_last)
        return f2, f4

    def _stem_forward(self, st: torch.nn.Module, orig_fn: Callable[..., Any], frames: torch.Tensor,
                      prompt_mask: torch.Tensor, *, id_emb_s4=None, valid_objects=None, id_gamma_s4=None):  # noqa: ANN001
        c = _ctx()
        if (torch.compiler.is_compiling() or (c is not None and not c.frames_match(frames))
                or _has_any_hooks(st) or self._has_wrapper_pre_hooks()):
            if id_emb_s4 is None and valid_objects is None and id_gamma_s4 is None:
                return orig_fn(frames, prompt_mask)
            return orig_fn(frames, prompt_mask, id_emb_s4=id_emb_s4, valid_objects=valid_objects, id_gamma_s4=id_gamma_s4)
        B, T, C, H, W = frames.shape
        if (
            self.model.training or st.training or torch.is_grad_enabled() or c is None or c.frame_objs is None
            or not self.enable_stem_cache or id_emb_s4 is not None or valid_objects is not None
            or int(prompt_mask.shape[1]) != 1 or B * T < self.n_pad
        ):
            if id_emb_s4 is None and valid_objects is None and id_gamma_s4 is None:
                return orig_fn(frames, prompt_mask)
            return orig_fn(frames, prompt_mask, id_emb_s4=id_emb_s4, valid_objects=valid_objects, id_gamma_s4=id_gamma_s4)
        objs = [o for row in c.frame_objs for o in row]
        if len(objs) != B * T:
            return orig_fn(frames, prompt_mask)
        dev_t = "cuda" if frames.is_cuda else "cpu"
        ac_sig = (bool(torch.is_autocast_enabled(dev_t)), torch.get_autocast_dtype(dev_t) if torch.is_autocast_enabled(dev_t) else None)
        hook_sig = self._root_hook_sig()
        with self._cache_lock:
            st_sig = self._wsig(st)
            if st_sig is None:
                return orig_fn(frames, prompt_mask)
            ckey = ("stem", B * T, H, W, frames.dtype, ac_sig, st._channels_last_input, st_sig, hook_sig)
            ok = self.calib.get(ckey)
            if ok is False:
                return orig_fn(frames, prompt_mask)
            keys = self._frame_keys(c, objs, st_sig, ac_sig, hook_sig)
            got = self._gather_pure(st, frames.reshape(B * T, C, H, W), objs, keys, force=ok is None)
            if got is None:
                return orig_fn(frames, prompt_mask)
            f2, f4 = got
            out = self._stem_prompt_add(st, f2, f4, prompt_mask, B, T)
            if ok is None:
                ref = orig_fn(frames, prompt_mask)
                same = (torch.equal(ref[0], out[0]) and torch.equal(ref[1], out[1]) and ref[0].stride() == out[0].stride()
                        and ref[1].stride() == out[1].stride())
                self._calibrate(ckey, bool(same))
                self.counters["calib_stem_" + ("ok" if same else "fail")] += 1
                if not same:
                    self.cache.clear()
                    return ref
            return out

    def _stem_prompt_add(self, st: torch.nn.Module, f2: torch.Tensor, f4: torch.Tensor,
                         prompt_mask: torch.Tensor, B: int, T: int):
        """Exact copy of `HighResBoundaryStem.forward` after the pure-RGB convs (K = 1, no id embeddings)."""
        vm = _models_mod()
        c4, h4, w4 = f4.shape[1], f4.shape[2], f4.shape[3]
        pm_in = prompt_mask.to(dtype=vm._autocast_compute_dtype(f4))
        if st._channels_last_input:
            pm_in = pm_in.to(memory_format=torch.channels_last)
        p4 = st.prompt_s4(pm_in).to(dtype=f4.dtype)
        if f4.is_contiguous(memory_format=torch.channels_last):
            f4_nhwc = f4.permute(0, 2, 3, 1).view(B, T, h4, w4, c4)
            p4_nhwc = p4.permute(0, 2, 3, 1).unsqueeze(1)
            f4_t0 = f4_nhwc[:, :1] + p4_nhwc
            f4_cat = torch.cat([f4_t0, f4_nhwc[:, 1:]], dim=1) if T > 1 else f4_t0
            f4o = f4_cat.reshape(B * T, h4, w4, c4).permute(0, 3, 1, 2)
        else:
            f4_5d = f4.view(B, T, c4, h4, w4)
            f4_t0 = f4_5d[:, :1] + p4.unsqueeze(1)
            f4o = torch.cat([f4_t0, f4_5d[:, 1:]], dim=1).reshape(B * T, c4, h4, w4) if T > 1 else f4_t0.reshape(B * T, c4, h4, w4)
        return f2, f4o

    def _patch_embed_forward(self, pe: torch.nn.Module, orig_fn: Callable[..., Any], frames: torch.Tensor,
                             prompt_mask: torch.Tensor, *, id_emb_s16=None, id_emb_s16_max=None, valid_objects=None,
                             id_gamma_s16=None):  # noqa: ANN001
        """Pure-2D `PromptPatchEmbed.rgb_proj` per-frame cache + exact `t=0` prompt/frame embedding tail."""
        c = _ctx()
        if (torch.compiler.is_compiling() or (c is not None and not c.frames_match(frames))
                or _has_any_hooks(pe) or self._has_wrapper_pre_hooks()):
            return orig_fn(frames, prompt_mask, id_emb_s16=id_emb_s16, id_emb_s16_max=id_emb_s16_max,
                           valid_objects=valid_objects, id_gamma_s16=id_gamma_s16)
        B, T, C, H, W = frames.shape
        p = int(pe.patch_size)
        if (
            self.model.training or pe.training or torch.is_grad_enabled() or c is None or c.frame_objs is None
            or not self.enable_stem_cache or id_emb_s16 is not None or id_emb_s16_max is not None
            or valid_objects is not None or int(prompt_mask.shape[1]) != 1
            or not pe._can_use_patch_linear(pe.rgb_proj, p, H, W)
        ):
            return orig_fn(frames, prompt_mask, id_emb_s16=id_emb_s16, id_emb_s16_max=id_emb_s16_max,
                           valid_objects=valid_objects, id_gamma_s16=id_gamma_s16)
        objs = [o for row in c.frame_objs for o in row]
        N = B * T
        toks = [_tensor_token(o) for o in objs]
        if len(objs) != N or N < self.n_pad or any(t is None for t in toks):
            return orig_fn(frames, prompt_mask)
        with self._cache_lock:
            pe_full_sig = self._wsig(pe)
            pe_sig = self._wsig(pe.rgb_proj)
            if pe_full_sig is None or pe_sig is None:
                return orig_fn(frames, prompt_mask)
            dev_t = "cuda" if frames.is_cuda else "cpu"
            ac_sig = (bool(torch.is_autocast_enabled(dev_t)), torch.get_autocast_dtype(dev_t) if torch.is_autocast_enabled(dev_t) else None)
            hook_sig = self._root_hook_sig()
            ckey = ("rgb_proj", N, H, W, frames.dtype, ac_sig, pe_full_sig, hook_sig)
            ok = self.calib.get(ckey)
            if ok is False:
                return orig_fn(frames, prompt_mask)
            rkeys = self._frame_keys(c, objs, pe_sig, ac_sig, hook_sig)
            miss: list[int] = []
            seen_rk: set[Any] = set()
            for i, (o, rk, tok) in enumerate(zip(objs, rkeys, toks)):
                entry = self.rgb_cache.get(rk)
                if ok is None or entry is None or not entry.frame.matches(o, tok):
                    if ok is None or rk not in seen_rk:
                        seen_rk.add(rk)
                        miss.append(i)
            miss_set = set(miss)
            Hp, Wp = H // p, W // p
            D = int(pe.rgb_proj.out_channels)
            frames_bt = frames.reshape(N, C, H, W)
            sid = torch.cuda.current_stream(frames.device).cuda_stream if frames.is_cuda else None
            n_comp = 0
            for comp in self._chunks(miss, N):
                idx = torch.tensor(comp, device=frames.device)
                xc = pe._patch_conv2d_linear(pe.rgb_proj, frames_bt.index_select(0, idx), p).view(len(comp), Hp, Wp, D)
                for j, i in enumerate(comp):
                    if i in miss_set:
                        assert toks[i] is not None
                        self.rgb_cache[rkeys[i]] = _RGBEntry(_CachedFrame(objs[i], toks[i]), xc[j], sid)
                        self.rgb_cache.move_to_end(rkeys[i])
                n_comp += len(comp)
            self.counters["rgb_proj_frames_computed"] += n_comp
            for i, rk in enumerate(rkeys):
                if i not in miss_set:
                    self.rgb_cache.move_to_end(rk)
                    entry = self.rgb_cache[rk]
                    _touch_cuda_stream(entry.features, entry.sid)
            self.counters["rgb_proj_frames_reused"] += N - len(miss)
            while len(self.rgb_cache) > max(self.cap, N + self.n_pad):
                self.rgb_cache.popitem(last=False)
            x = torch.stack([self.rgb_cache[rk].features for rk in rkeys], 0).view(B, T, Hp, Wp, D)
            pm_in = prompt_mask.to(dtype=x.dtype)
            pm_h, pm_w = int(pm_in.shape[-2]), int(pm_in.shape[-1])
            if pe._can_use_patch_linear(pe.prompt_proj, p, pm_h, pm_w) and (pm_h // p == Hp) and (pm_w // p == Wp):
                pm = pe._patch_conv2d_linear(pe.prompt_proj, pm_in, p)
                if pe.prompt_max_proj is not None:
                    if pm_h % Hp == 0 and pm_w % Wp == 0:
                        pm_max = F.max_pool2d(pm_in.float(), kernel_size=(pm_h // Hp, pm_w // Wp), stride=(pm_h // Hp, pm_w // Wp))
                    else:
                        pm_max = F.adaptive_max_pool2d(pm_in.float(), (Hp, Wp))
                    pm = pm + pe.prompt_max_proj(pm_max.to(dtype=x.dtype)).permute(0, 2, 3, 1)
            else:
                pm_map = pe.prompt_proj(pm_in)
                if pm_map.shape[-2:] != (Hp, Wp):
                    pm_map = F.interpolate(pm_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
                if pe.prompt_max_proj is not None:
                    if H % Hp == 0 and W % Wp == 0:
                        pm_max = F.max_pool2d(pm_in.float(), kernel_size=(H // Hp, W // Wp), stride=(H // Hp, W // Wp))
                    else:
                        pm_max = F.adaptive_max_pool2d(pm_in.float(), (Hp, Wp))
                    pm_map = pm_map + pe.prompt_max_proj(pm_max.to(dtype=x.dtype))
                pm = pm_map.permute(0, 2, 3, 1).contiguous()
            t0 = x[:, :1] + pm.unsqueeze(1) + pe.prompt_frame_emb.to(dtype=x.dtype)
            out = torch.cat([t0, x[:, 1:] + pe.prop_frame_emb.to(dtype=x.dtype)], dim=1) if T > 1 else t0
            if ok is None:
                ref = orig_fn(frames, prompt_mask)
                same = torch.equal(ref, out) and ref.stride() == out.stride()
                self._calibrate(ckey, bool(same))
                self.counters["calib_rgb_proj_" + ("ok" if same else "fail")] += 1
                if not same:
                    self.rgb_cache.clear()
                    return ref
            return out

    def _corr_enc_forward(self, ce: torch.nn.Module, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any):
        if len(args) == 1 and not kwargs:
            f_s4 = args[0]
        elif not args and set(kwargs.keys()) == {"input"}:
            f_s4 = kwargs["input"]
        else:
            return orig_fn(*args, **kwargs)
        st_mod = _submod(self.model, "stem")
        if torch.compiler.is_compiling() or _has_any_hooks(ce) or self._has_wrapper_pre_hooks() or (st_mod is not None and _has_any_hooks(st_mod)):
            return orig_fn(*args, **kwargs)
        c = _ctx()
        if (
            self.model.training or ce.training or torch.is_grad_enabled() or c is None or c.frame_objs is None
            or not c.frames_match() or not self.enable_stem_cache or not isinstance(f_s4, torch.Tensor)
        ):
            return orig_fn(*args, **kwargs)
        objs = [o for row in c.frame_objs for o in row]
        N = int(f_s4.shape[0])
        toks = [_tensor_token(o) for o in objs]
        if len(objs) != N or N < self.n_pad or any(t is None for t in toks):
            return orig_fn(*args, **kwargs)
        with self._cache_lock:
            stem_sig = self._wsig(st_mod)
            ce_sig = self._wsig(ce)
            if stem_sig is None or ce_sig is None:
                return orig_fn(*args, **kwargs)
            Bv = len(c.frame_objs)
            T = N // max(1, Bv)
            dev_t = "cuda" if f_s4.is_cuda else "cpu"
            ac_sig = (bool(torch.is_autocast_enabled(dev_t)), torch.get_autocast_dtype(dev_t) if torch.is_autocast_enabled(dev_t) else None)
            hook_sig = self._root_hook_sig()
            ckey = ("corr_enc", N, tuple(f_s4.shape[1:]), f_s4.dtype,
                    f_s4.is_contiguous(memory_format=torch.channels_last), ac_sig, ce_sig, hook_sig)
            ok = self.calib.get(ckey)
            if ok is False:
                return orig_fn(*args, **kwargs)
            sig = (stem_sig, ce_sig, ac_sig, hook_sig)
            skeys = self._frame_keys(c, objs, stem_sig, ac_sig, hook_sig)
            need: list[int] = []
            seen_sk: set[Any] = set()
            for i, (o, sk, tok) in enumerate(zip(objs, skeys, toks)):
                if i % T == 0 or ok is None:       # prompt frame (t = 0) carries the prompt add -> always recomputed
                    need.append(i)
                    continue
                e = self.cache.get(sk)
                if e is None or not e.frame.matches(o, tok) or e.phi is None or e.phi_sig != sig:
                    if sk not in seen_sk:
                        seen_sk.add(sk)
                        need.append(i)
            need_set = set(need)
            rows: list[torch.Tensor | None] = [None] * N
            computed_by_sk: dict[Any, torch.Tensor] = {}
            n_comp = 0
            phi_c = None
            sid = torch.cuda.current_stream(f_s4.device).cuda_stream if f_s4.is_cuda else None
            for comp in self._chunks(need, N):
                idx = torch.tensor(comp, device=f_s4.device)
                phi_c = orig_fn(f_s4.index_select(0, idx))
                n_comp += len(comp)
                for j, i in enumerate(comp):
                    if i in need_set:
                        rows[i] = phi_c[j]
                        if i % T != 0:
                            computed_by_sk[skeys[i]] = phi_c[j]
                            if ok is True:
                                e = self.cache.get(skeys[i])
                                if e is not None and e.frame.matches(objs[i], toks[i]):
                                    e.phi = phi_c[j]
                                    e.phi_sig = sig
                                    e.phi_sid = sid
            for i in range(N):
                if rows[i] is None:
                    got_phi = computed_by_sk.get(skeys[i])
                    if got_phi is not None:
                        rows[i] = got_phi
                    else:
                        ec = self.cache[skeys[i]]
                        _touch_cuda_stream(ec.phi, ec.phi_sid)
                        rows[i] = ec.phi
            out = torch.stack(rows, 0)  # type: ignore[arg-type]
            if phi_c is not None:
                self._clphi = bool(phi_c.is_contiguous(memory_format=torch.channels_last) and not phi_c.is_contiguous())
            if self._clphi:
                out = out.contiguous(memory_format=torch.channels_last)
            self.counters["corr_enc_frames_computed"] += n_comp
            self.counters["corr_enc_frames_reused"] += N - len(need)
            if ok is None:
                ref = orig_fn(*args, **kwargs)
                same = torch.equal(ref, out) and ref.stride() == out.stride()
                self._calibrate(ckey, bool(same))
                self.counters["calib_corr_" + ("ok" if same else "fail")] += 1
                if not same:
                    return ref
                for i in need_set:
                    if i % T != 0 and rows[i] is not None:
                        e = self.cache.get(skeys[i])
                        if e is not None and e.frame.matches(objs[i], toks[i]):
                            e.phi = rows[i]
                            e.phi_sig = sig
                            e.phi_sid = sid
            return out

    # ---------------- suffix decoder + S4OccIoUHead + PointRendHead ----------------
    @staticmethod
    def _cmp_suffix_dict(ref: dict[str, Any], out: dict[str, Any], B: int, T: int, n_keep: int) -> bool:
        for k, rv in ref.items():
            if not isinstance(rv, torch.Tensor):
                continue
            if k not in out:
                return False
            ov = out[k]
            if k in ("mask_logits", "occ_logits", "pred_iou"):
                rs = rv[:, -n_keep:]
                os_ = ov[:, -n_keep:]
                if not torch.equal(rs, os_):
                    return False
            elif k in ("_f2", "_f4", "_sobel_mag"):
                rs = rv.view(B, T, *rv.shape[1:])[:, -n_keep:].reshape(B * n_keep, *rv.shape[1:])
                if not torch.equal(rs, ov):
                    return False
            else:
                if not (torch.equal(rv, ov) and rv.stride() == ov.stride()):
                    return False
        return True

    def _decoder_forward(self, d: torch.nn.Module, orig_fn: Callable[..., Any], taps, f_s2, f_s4, out_hw, **kw):  # noqa: ANN001
        if (not f_s2.is_cuda) or torch.compiler.is_compiling() or _has_any_hooks(d):
            return orig_fn(taps, f_s2, f_s4, out_hw, **kw)
        c = _ctx()
        n_keep = c.n_keep if c is not None else None
        pm = kw.get("prompt_mask")
        K = int(pm.shape[1]) if (pm is not None and pm.ndim == 4) else 1
        B, T = int(taps[-1].shape[0]), int(taps[-1].shape[1])
        rf = bool(kw.get("return_feats", False))
        pr_mod = _submod(self.model, "pointrend_head")
        rf_ok = (not rf) or (pr_mod is not None and _submod(self.model, "roi_refiner") is None)
        if (
            self.model.training or d.training or torch.is_grad_enabled() or n_keep is None or not self.enable_suffix
            or (c.frame_objs is not None and len(c.frame_objs) != B)
            or (not rf_ok) or kw.get("return_aux") or K != 1 or int(n_keep) >= T
        ):
            return orig_fn(taps, f_s2, f_s4, out_hw, **kw)
        nk = int(n_keep)
        P0 = max(nk, -(-self.n_pad // max(1, B)))
        if P0 >= T:
            return orig_fn(taps, f_s2, f_s4, out_hw, **kw)
        with self._cache_lock:
            dec_sig = self._wsig(d)
            if dec_sig is None:
                return orig_fn(taps, f_s2, f_s4, out_hw, **kw)
            pr = pr_mod if rf else None
            pr_sig: Any = None
            if isinstance(pr, torch.nn.Module):
                if _has_any_hooks(pr):
                    return orig_fn(taps, f_s2, f_s4, out_hw, **kw)
                pr_wsig = self._wsig(pr)
                if pr_wsig is None:
                    return orig_fn(taps, f_s2, f_s4, out_hw, **kw)
                pr_sig = (float(pr.eval_occ_thresh), float(pr.eval_unc_thresh), int(pr.n_pts_eval), pr_wsig)
            ac_sig = (
                (bool(torch.is_autocast_enabled("cuda")),
                 torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None)
                if f_s2.is_cuda else (False, None)
            )
            ckey = ("suffix", B, T, nk, rf, tuple(out_hw), tuple(f_s2.shape[1:]), f_s2.dtype, ac_sig, dec_sig, pr_sig)
            st = self.calib.get(ckey)
            if st == 0:
                return orig_fn(taps, f_s2, f_s4, out_hw, **kw)
            if st is None:
                ref = orig_fn(taps, f_s2, f_s4, out_hw, **kw)
                ref_pr = None
                pr_orig: Callable[..., Any] | None = None
                if isinstance(pr, torch.nn.Module) and kw.get("frames_rgb") is not None:
                    pr_orig = _stage_b_orig_bound(pr)
                    ref_pr = pr_orig(
                        ref["mask_logits"], ref["_f2"], ref["_f4"], kw["frames_rgb"],
                        sobel_mag=ref.get("_sobel_mag"), occ_logits=ref["occ_logits"],
                    )["mask_logits"][:, -nk:]
                # Dense isolated-RNG probe on the entire `fuse_s2 + s2_convex_up + s4_occ_iou_head` suffix tail
                # (never touches global RNG!) matching the exact `channels_last` / `NCHW` memory format of `f_s4` / `f_s2`.
                g_p = torch.Generator(device=f_s2.device)
                c4_f = (int(d.fuse_s2[0].conv_up.in_channels) if hasattr(d.fuse_s2[0], "conv_up")
                        else int(d.fuse_s4[0].norm.num_channels))
                cl_f4 = f_s4.ndim == 4 and f_s4.is_contiguous(memory_format=torch.channels_last) and not f_s4.is_contiguous()
                cl_s2 = f_s2.ndim == 4 and f_s2.is_contiguous(memory_format=torch.channels_last) and not f_s2.is_contiguous()
                rgb_kw = kw.get("frames_rgb")
                s4_head_p = getattr(d, "s4_occ_iou_head", None)

                def _probe_tail(x4: torch.Tensor, n_sub: int) -> torch.Tensor:
                    cl = x4.ndim == 4 and x4.is_contiguous(memory_format=torch.channels_last) and not x4.is_contiguous()
                    sl = x4.view(B, T, *x4.shape[1:])[:, T - n_sub:]
                    if cl:
                        return sl.permute(0, 1, 3, 4, 2).reshape(
                            B * n_sub, x4.shape[2], x4.shape[3], x4.shape[1]
                        ).permute(0, 3, 1, 2)
                    return sl.reshape(B * n_sub, *x4.shape[1:])

                def _run_probe_s2(pf4: torch.Tensor, ps2: torch.Tensor, prgb: torch.Tensor | None,
                                  pocc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
                    pr2 = d.fuse_s2[0](pf4, ps2)
                    for i_f2 in range(1, len(d.fuse_s2)):
                        pr2 = d.fuse_s2[i_f2](pr2)
                    if isinstance(d.s2_convex_up, _models_mod().SobelBoundaryConvexUpsample2x):
                        prl = d.s2_convex_up(pr2, out_hw, frames_rgb=prgb, return_sobel_mag=False)
                    elif d.s2_convex_up is not None:
                        prl = d.s2_convex_up(pr2, out_hw)
                    else:
                        prl = F.interpolate(d.mask_head(pr2), size=out_hw, mode="bilinear", align_corners=False)
                    p_docc = p_piou = None
                    if s4_head_p is not None:
                        d_occ, p_iou = s4_head_p(pf4, prl, pocc, detach_f4=d.occ_detach_trunk)
                        n_t = int(pocc.shape[1])
                        p_docc = d_occ.view(B, n_t, 1)
                        p_piou = p_iou.view(B, n_t, 1)
                    return pr2, prl, p_docc, p_piou

                n_probes = (12 if max(int(out_hw[0]), int(out_hw[1])) <= 640 else 3) if f_s2.is_cuda else 6
                P = P0
                while P < T:
                    probe_ok = True
                    for i_pr in range(n_probes):
                        g_p.manual_seed(17 + i_pr)
                        pf4_i = torch.randn((B * T, c4_f, int(f_s4.shape[2]), int(f_s4.shape[3])),
                                            device=f_s2.device, dtype=f_s2.dtype, generator=g_p)
                        if cl_f4 or cl_s2:
                            pf4_i = pf4_i.contiguous(memory_format=torch.channels_last)
                        ps2_i = torch.randn(f_s2.shape, device=f_s2.device, dtype=f_s2.dtype, generator=g_p)
                        if cl_s2:
                            ps2_i = ps2_i.contiguous(memory_format=torch.channels_last)
                        prgb_i = (torch.randn((B, T, 3, int(out_hw[0]), int(out_hw[1])),
                                              device=f_s2.device, dtype=rgb_kw.dtype, generator=g_p)
                                  if isinstance(rgb_kw, torch.Tensor) else None)
                        pocc_i = torch.randn((B, T, 1), device=f_s2.device, dtype=torch.float32, generator=g_p)
                        pr2_i, prl_i, pdoc_i, ppio_i = _run_probe_s2(pf4_i, ps2_i, prgb_i, pocc_i)
                        po2_i, pol_i, odoc_i, opio_i = _run_probe_s2(
                            _probe_tail(pf4_i, P), _probe_tail(ps2_i, P),
                            prgb_i[:, T - P:] if prgb_i is not None else None,
                            pocc_i[:, T - P:].contiguous(),
                        )
                        s4_ok = (
                            (pdoc_i is None and odoc_i is None)
                            or (
                                pdoc_i is not None and odoc_i is not None and ppio_i is not None and opio_i is not None
                                and torch.equal(odoc_i, pdoc_i[:, T - P:]) and torch.equal(opio_i, ppio_i[:, T - P:])
                            )
                        )
                        if not (torch.equal(po2_i, _probe_tail(pr2_i, P)) and torch.equal(pol_i, _probe_tail(prl_i, P)) and s4_ok):
                            probe_ok = False
                            break
                    if not probe_ok:
                        self.counters["calib_suffix_retry"] += 1
                        P *= 2
                        continue
                    cands = (nk, P) if (ref_pr is not None and P != nk) else (nk,)
                    for pr_keep in cands:
                        out = self._suffix_impl(d, pr_keep, P, taps, f_s2, f_s4, out_hw, **kw)
                        if not self._cmp_suffix_dict(ref, out, B, T, pr_keep):
                            continue
                        if ref_pr is not None and isinstance(pr, torch.nn.Module) and pr_orig is not None:
                            got_pr = self._pointrend_forward(
                                pr, pr_orig, out["mask_logits"], out["_f2"], out["_f4"], kw["frames_rgb"],
                                sobel_mag=out.get("_sobel_mag"), occ_logits=out["occ_logits"], _count=False,
                            )["mask_logits"][:, -nk:]
                            if not torch.equal(ref_pr, got_pr):
                                continue
                        self._calibrate(ckey, (P, pr_keep))
                        self.counters["calib_suffix_ok"] += 1
                        return out
                    self.counters["calib_suffix_retry"] += 1
                    P *= 2
                self._calibrate(ckey, 0)
                self.counters["calib_suffix_fail"] += 1
                return ref
            P_cal, pr_keep_cal = st if isinstance(st, tuple) else (int(st), nk)
            out = self._suffix_impl(d, pr_keep_cal, P_cal, taps, f_s2, f_s4, out_hw, **kw)
            self.counters["suffix_calls"] += 1
            return out

    def _suffix_impl(self, d, n_keep, P, taps, f_s2, f_s4, out_hw, *, prompt_mask=None, return_aux=False,
                     frames_rgb=None, u_flow_s16=None, occ_stats=None, mid_dist_margin=None, slot_bias_s4=None,
                     slot_fn_s4=None, q8_state=None, q8_readout_fn=None, aux0_override=None, return_feats=False,
                     valid_objects=None, id_emb_dec=None, mid_readout_k=None, s8_write_scale=None, s8_qual_ok=None):  # noqa: ANN001
        """`SimpleFPNSkipDecoder.forward` (K = 1, fast-2tap-v2, s=2 fuse + Sobel convex up + optional `S4OccIoUHead`)
        with the high-res tail restricted to the last P frames and `return_feats` sliced to `n_keep` for PointRend."""
        vm = _models_mod()
        B, T, Hp, Wp, _ = taps[-1].shape
        K = 1
        BK = B
        proj_maps = [proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, d.dec_dim, Hp, Wp) for proj, t in zip(d.tap_projs, taps)]
        f16 = d.tap_fuse(torch.cat(proj_maps, dim=1))
        f8 = d.up16_8(f16)
        f_s4_eff = f_s4
        f_s2_eff = f_s2
        pm_bk = prompt_mask
        rgb_bk = frames_rgb
        f16_occ = f16.detach() if d.occ_detach_trunk else f16
        gap = f16_occ.mean(dim=(-2, -1))
        gmp = f16_occ.flatten(-2).max(dim=-1).values
        if d.occ_stats_dim > 0:
            if occ_stats is not None:
                os_flat = occ_stats.reshape(BK * T, d.occ_stats_dim).to(dtype=gap.dtype)
            else:
                os_flat = gap.new_zeros((BK * T, d.occ_stats_dim))
            occ_base_in = torch.cat([gap, gmp, os_flat], dim=-1)
        else:
            occ_base_in = torch.cat([gap, gmp], dim=-1)
        occ_logits = None
        if not d.use_occ_head_v2:
            occ_logits = d.occ_head(occ_base_in).view(BK, T, 1)
        if d.s8_anchor_corr is not None and pm_bk is not None:
            f8 = d.s8_anchor_corr(f8, f_s4_eff, pm_bk, u_flow_s16, BK, T)
        hr64_lda_stats = None
        if d.hr64_ridgelda is not None:
            f8, hr64_lda_stats = d.hr64_ridgelda(f8, f_s4_eff, pm_bk, BK, T)
        s8_coarse_max = None
        if d.s8_recmem is not None and prompt_mask is not None:
            H8, W8 = f8.shape[-2], f8.shape[-1]
            f8_6d = f8.view(B, K, T, d.dec_dim, H8, W8)
            f_s4_5d = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])
            uf_6d = None
            if u_flow_s16 is not None:
                if u_flow_s16.ndim == 5 and u_flow_s16.shape[-1] == 2:
                    uf_6d = u_flow_s16.permute(0, 1, 4, 2, 3).contiguous().view(B, K, T, 2, u_flow_s16.shape[2], u_flow_s16.shape[3])
                else:
                    uf_6d = u_flow_s16.view(B, K, T, 2, u_flow_s16.shape[-2], u_flow_s16.shape[-1])
            f8_out_6d, s8_cmax_4d = d.s8_recmem(f8_6d, f_s4_5d, prompt_mask, u_flow_s16_k=uf_6d, valid_objects=valid_objects,
                                                write_scale=s8_write_scale, qual_ok=s8_qual_ok)
            f8 = f8_out_6d.reshape(BK * T, d.dec_dim, H8, W8)
            s8_coarse_max = s8_cmax_4d.reshape(BK * T, 1)
        elif d.s8_win_fusion is not None:
            f8, s8_coarse_max = d.s8_win_fusion(f8, f_s4_eff, pm_bk, u_flow_s16, BK, T)
        if d.use_occ_head_v2:
            lda_flat = hr64_lda_stats.reshape(BK * T, 4).to(dtype=gap.dtype) if hr64_lda_stats is not None else gap.new_zeros((BK * T, 4))
            if mid_dist_margin is not None:
                md_flat = mid_dist_margin.detach().float().reshape(BK * T, -1).amax(dim=-1, keepdim=True).to(dtype=gap.dtype)
            else:
                md_flat = gap.new_zeros((BK * T, 1))
            if s8_coarse_max is not None:
                s8m_flat = s8_coarse_max.reshape(BK * T, 1).to(dtype=gap.dtype)
            elif aux0_override is not None:
                a0_det = aux0_override.detach().float()
                s8m_flat = a0_det.reshape(BK * T, -1).amax(dim=-1, keepdim=True).to(dtype=gap.dtype)
            else:
                s8m_flat = gap.new_zeros((BK * T, 1))
            occ_logits = d.occ_head(torch.cat([occ_base_in, lda_flat, md_flat, s8m_flat], dim=-1)).view(BK, T, 1)
        assert occ_logits is not None
        if d.s4_prompt_skip is not None and pm_bk is not None:
            f_s4_eff = d.s4_prompt_skip(f_s4_eff, pm_bk, BK, T)
        need_f4_up = d.devos_skip is not None and not getattr(d.devos_skip, "fast_v2", False)
        f4_up = None
        if need_f4_up:
            f4_up = (vm._bilinear_keep_dtype(f8, size=f_s4_eff.shape[-2:]) if d._pure_bf16_interp
                     else F.interpolate(f8, size=f_s4_eff.shape[-2:], mode="bilinear", align_corners=False))
        if d.devos_skip is not None:
            f_s4_eff = d.devos_skip(f8, f4_up, f_s4_eff)
        f4 = d.fuse_s4[1](d.fuse_s4[0](f8, f_s4_eff))
        pass1_mask_logits_s4 = None
        unc_logits = None
        if d.iter_corr is not None:
            f4, pass1_mask_logits_s4, unc_logits = d.iter_corr(f4, pm_bk, occ_logits, B=BK, T=T, ring_proto_fn=d.ring_proto_s4)
        elif d.ring_proto_s4 is not None:
            _, delta_ring = d.ring_proto_s4(f4, None)
            f4 = f4 + delta_ring.to(dtype=f4.dtype)
        q8_bias_s4 = None
        q8_bg_lse_s4 = None
        if q8_state is not None and q8_readout_fn is not None:
            q8_slot_bias, q8_bias_s4, q8_bg_lse_s4 = q8_readout_fn(f4, q8_state)
            slot_bias_s4 = q8_slot_bias if slot_bias_s4 is None else (slot_bias_s4 + q8_slot_bias)
        if slot_bias_s4 is None and slot_fn_s4 is not None:
            slot_bias_s4 = slot_fn_s4(f4)

        # ---- suffix: the high-res tail only for the last P frames of every window ----
        def _tail(t4: torch.Tensor | None, n_sub: int, n_tot: int) -> torch.Tensor | None:
            if t4 is None:
                return None
            cl = t4.ndim == 4 and t4.is_contiguous(memory_format=torch.channels_last) and not t4.is_contiguous()
            sl = t4.view(BK, n_tot, *t4.shape[1:])[:, n_tot - n_sub:]
            if cl:
                return sl.permute(0, 1, 3, 4, 2).reshape(BK * n_sub, t4.shape[2], t4.shape[3], t4.shape[1]).permute(0, 3, 1, 2)
            return sl.reshape(BK * n_sub, *t4.shape[1:])

        f4_s = _tail(f4, P, T)
        f_s2_s = _tail(f_s2_eff, P, T)
        sb_s = _tail(slot_bias_s4, P, T)
        rgb_s = rgb_bk[:, T - P:] if rgb_bk is not None else None
        f2 = d.fuse_s2[0](f4_s, f_s2_s)
        for i in range(1, len(d.fuse_s2)):
            f2 = d.fuse_s2[i](f2)
        logits_s2_bias = (
            (vm._bilinear_keep_dtype(sb_s.to(dtype=f2.dtype), size=f2.shape[-2:]) if d._pure_bf16_interp
             else F.interpolate(sb_s.to(dtype=f2.dtype), size=f2.shape[-2:], mode="bilinear", align_corners=False))
            if sb_s is not None else None
        )
        sobel_mag = None
        if isinstance(d.s2_convex_up, vm.SobelBoundaryConvexUpsample2x):
            res = d.s2_convex_up(f2, out_hw, frames_rgb=rgb_s, logits_s2_bias=logits_s2_bias,
                                 return_sobel_mag=return_feats, repeat_k=1, batch_size=None, num_frames=None)
            if return_feats:
                logits_full, sobel_mag = res
            else:
                logits_full = res
        elif d.s2_convex_up is not None:
            logits_full = d.s2_convex_up(f2, out_hw, logits_s2_bias=logits_s2_bias)
        else:
            logits_s2 = d.mask_head(f2)
            if logits_s2_bias is not None:
                logits_s2 = logits_s2 + logits_s2_bias
            logits_full = F.interpolate(logits_s2, size=out_hw, mode="bilinear", align_corners=False)

        s4_head = getattr(d, "s4_occ_iou_head", None)
        pred_iou_out: torch.Tensor | None = None
        if s4_head is not None:
            assert f4_s is not None
            occ_s = occ_logits[:, T - P:].contiguous()
            delta_occ_s4, pred_iou_s4 = s4_head(f4_s, logits_full, occ_s, detach_f4=d.occ_detach_trunk)
            occ_upd = occ_s + delta_occ_s4.view(BK, P, 1).to(dtype=occ_logits.dtype)
            occ_logits = torch.cat([occ_logits[:, : T - P], occ_upd], dim=1)
            pi_tail = pred_iou_s4.view(B, P, 1)
            pred_iou_out = torch.cat([pi_tail.new_zeros((B, T - P, 1)), pi_tail], dim=1)
            self.counters["s4_occ_iou_suffix_calls"] += 1

        obj_logits = logits_full.view(B, P, 1, out_hw[0], out_hw[1])[:, P - n_keep:]
        out: dict[str, Any] = {"mask_logits": obj_logits, "occ_logits": occ_logits.view(B, T, 1)}
        if pred_iou_out is not None:
            out["pred_iou"] = pred_iou_out
        if pass1_mask_logits_s4 is not None:
            out["pass1_mask_logits_s4"] = pass1_mask_logits_s4
        if unc_logits is not None:
            out["unc_logits"] = unc_logits
        if q8_bias_s4 is not None:
            out["q8_bias_s4"] = q8_bias_s4
        if q8_bg_lse_s4 is not None:
            out["q8_bg_lse_s4"] = q8_bg_lse_s4
        if return_feats:
            out["_f2"] = _tail(f2, n_keep, P)
            out["_f4"] = _tail(f4_s, n_keep, P)
            out["_sobel_mag"] = _tail(sobel_mag, n_keep, P)
        return out

    def _pointrend_forward(self, pr: torch.nn.Module, orig_fn: Callable[..., Any], coarse_logits: torch.Tensor,
                           f2: torch.Tensor, f4: torch.Tensor, frames_rgb: torch.Tensor, *,
                           sobel_mag: torch.Tensor | None = None, occ_logits: torch.Tensor | None = None,
                           _count: bool = True) -> dict[str, torch.Tensor]:
        """Suffix-aware `PointRendHead.forward`: when `T_sub = coarse_logits.shape[1] < frames_rgb.shape[1]` in eval
        mode (`t = 0` is NOT inside the suffix slice), runs `topk` + sampling strictly on the `T_sub` (`n_last = 1`)
        suffix frames WITHOUT falsely setting `vis_ok[:, 0] = True` on an occluded query frame!"""
        if torch.compiler.is_compiling() or _has_any_hooks(pr):
            return orig_fn(coarse_logits, f2, f4, frames_rgb, sobel_mag=sobel_mag, occ_logits=occ_logits)
        T_sub = int(coarse_logits.shape[1])
        T_full = int(frames_rgb.shape[1])
        if pr.training or torch.is_grad_enabled() or T_sub >= T_full or self._wsig(pr) is None:
            return orig_fn(coarse_logits, f2, f4, frames_rgb, sobel_mag=sobel_mag, occ_logits=occ_logits)
        B, _, _, H, W = coarse_logits.shape
        N_bt = B * T_sub
        device = coarse_logits.device
        coarse_bt = coarse_logits.reshape(N_bt, 1, H, W)
        rgb_sub = frames_rgb[:, T_full - T_sub:]
        rgb_bt = rgb_sub.reshape(N_bt, 3, rgb_sub.shape[-2], rgb_sub.shape[-1])
        if rgb_bt.shape[-2:] != (H, W):
            rgb_bt = F.interpolate(rgb_bt, size=(H, W), mode="bilinear", align_corners=False)
        K_pts = min(int(pr.n_pts_eval), H * W)
        flat_c = coarse_bt.reshape(N_bt, H * W)
        abs_c = flat_c.detach().abs()
        boundary_count = (abs_c < pr.eval_unc_thresh).sum(dim=1, keepdim=True)
        max_pts = (2 * boundary_count).clamp(min=64, max=K_pts)
        neg_top, unc_idx = (-abs_c).topk(k=K_pts, dim=1)
        top_abs = -neg_top
        rank = torch.arange(K_pts, device=device).unsqueeze(0)
        unc_ok = (top_abs < pr.eval_unc_thresh) & (rank < max_pts)
        iy = unc_idx // W
        ix = unc_idx % W
        gx = ((ix.float() + 0.5) / float(W)) * 2.0 - 1.0
        gy = ((iy.float() + 0.5) / float(H)) * 2.0 - 1.0
        pts_xy = torch.stack([gx, gy], dim=-1)
        feats, _ = pr._sample_at_coords(pts_xy, coarse_bt, f2, f4, rgb_bt, sobel_mag)
        raw_delta = pr.mlp(feats).float().squeeze(1)
        delta_pt = (3.0 * torch.tanh(raw_delta / 3.0)).to(dtype=coarse_logits.dtype)
        delta_pt = delta_pt * unc_ok.to(dtype=delta_pt.dtype)
        if occ_logits is not None:
            occ_sub = occ_logits[:, T_full - T_sub:] if int(occ_logits.shape[1]) == T_full else occ_logits
            vis_ok = torch.sigmoid(occ_sub.float()).reshape(B, T_sub) >= pr.eval_occ_thresh
            # NOTE: `t = 0` is strictly outside `[T_full - T_sub, T_full)` since `T_sub < T_full` (`T_full - T_sub >= 1`),
            # so `vis_ok[:, 0]` is NOT forced to True!
            delta_pt = delta_pt * vis_ok.reshape(N_bt, 1).to(dtype=delta_pt.dtype)
        refined_flat = flat_c.clone()
        refined_flat.scatter_add_(1, unc_idx, delta_pt)
        if _count:
            with self._cache_lock:
                self.counters["pointrend_suffix_calls"] += 1
        out_ml = refined_flat.view(B, T_sub, 1, H, W)
        c = _ctx()
        if _count and c is not None and c.n_keep is not None and int(c.n_keep) < T_sub:
            out_ml = out_ml[:, -int(c.n_keep):]
        return {"mask_logits": out_ml}

    # ---------------- lifecycle ----------------
    def _dispatch(self, kind: str, mod: torch.nn.Module, orig_fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
        if kind == "decoder":
            return self._decoder_forward(mod, orig_fn, *a, **kw)
        if kind == "pointrend":
            return self._pointrend_forward(mod, orig_fn, *a, **kw)
        if kind == "stem":
            return self._stem_forward(mod, orig_fn, *a, **kw)
        if kind == "patch_embed":
            return self._patch_embed_forward(mod, orig_fn, *a, **kw)
        if kind == "corr_enc":
            return self._corr_enc_forward(mod, orig_fn, *a, **kw)
        return orig_fn(*a, **kw)

    def install(self) -> "StageBHandle":
        with _STAGE_B_LOCK:
            if self._tok[0]:
                return self
            _stage_b_cleanup()
            m = self.model
            tok = [True]
            self._tok = tok
            h_ref = weakref.ref(self)
            _STAGE_B_MODEL_HANDLES.setdefault(id(m), []).append(h_ref)
            _stage_b_register_mod(m, tok, h_ref, "model")
            if self.enable_suffix and self._suffix_supported():
                dec = _submod(m, "decoder")
                assert dec is not None
                _stage_b_register_mod(dec, tok, h_ref, "decoder")
                pr = _submod(m, "pointrend_head")
                if isinstance(pr, torch.nn.Module):
                    _stage_b_register_mod(pr, tok, h_ref, "pointrend")
            else:
                self.enable_suffix = False
            if self.enable_stem_cache and self._stem_supported():
                st = _submod(m, "stem")
                assert st is not None
                _stage_b_register_mod(st, tok, h_ref, "stem")
                pe = _submod(m, "patch_embed")
                if isinstance(pe, torch.nn.Module) and hasattr(pe, "rgb_proj"):
                    _stage_b_register_mod(pe, tok, h_ref, "patch_embed")
                ce = _submod(m, "corr_enc")
                if isinstance(ce, torch.nn.Module):
                    _stage_b_register_mod(ce, tok, h_ref, "corr_enc")
            else:
                self.enable_stem_cache = False
            self._fin = weakref.finalize(self, _stage_b_drop_tok, self._tok)
            return self

    def reset_video(self) -> None:
        """Drop every cached frame (call between videos; entries are identity-keyed so stale reuse is impossible anyway)."""
        with self._cache_lock:
            self.cache.clear()
            self.rgb_cache.clear()
            self.calib.clear()
            self._weight_sigs.clear()
            self._inference_pixels = None

    def uninstall(self) -> None:
        with _STAGE_B_LOCK:
            self._tok[0] = False
            if self._fin is not None:
                self._fin.detach()
                self._fin = None
            _stage_b_cleanup()
        self.reset_video()

    def __enter__(self) -> "StageBHandle":
        return self.install()

    def __exit__(self, *exc: Any) -> None:
        self.uninstall()


# =============================================================================
# 5. sm_103a PTX audit (ptxas-blackwell -O3 & -O3 -lineinfo --regAllocOptLevel=2) of every Triton specialisation
# =============================================================================

AUDIT_GEOMS = (
    # (B, C, T, H, W, Bk, C_k, KH, KW, crop_h, crop_w)   production 1152^2 + T=8/16 + C//8 & C//16 + FiLM + F_PAD=96/128
    (1, 2048, 16, 72, 72, 1, 256, 143, 143, 71, 71),
    (2, 2048, 16, 72, 72, 1, 256, 143, 143, 71, 71),
    (1, 2048, 8, 72, 72, 1, 256, 143, 143, 71, 71),
    (1, 2048, 16, 72, 72, 1, 128, 143, 143, 71, 71),
    (2, 2048, 1, 72, 72, 1, 256, 143, 143, 71, 71),
    (1, 2048, 1, 72, 72, 1, 256, 143, 143, 71, 71),
    (1, 64, 2, 72, 72, 1, 8, 143, 143, 71, 71),
    (2, 32, 1, 72, 72, 1, 2, 143, 143, 71, 71),
    (2, 64, 2, 72, 72, 2, 8, 143, 143, 71, 71),
    (2, 16, 3, 72, 72, 2, 2, 143, 143, 71, 71),
    (1, 48, 2, 70, 75, 1, 3, 139, 149, 69, 74),
    (1, 16, 1, 65, 66, 1, 1, 129, 131, 64, 65),
    (1, 64, 1, 85, 85, 1, 8, 169, 169, 84, 84),
    (1, 27, 3, 85, 85, 1, 9, 169, 169, 84, 84),
    (1, 64, 1, 127, 127, 1, 8, 253, 253, 126, 126),
)


def _offline_sig_and_attrs(
    ptr_sig: dict[str, str], ints: Sequence[tuple[str, int]]
) -> tuple[dict[str, str], dict[str, int], dict[tuple[int], list[list[Any]]]]:
    sig = dict(ptr_sig)
    eq1: dict[str, int] = {}
    n_ptrs = len(ptr_sig)
    attrs: dict[tuple[int], list[list[Any]]] = {(i,): [["tt.divisibility", 16]] for i in range(n_ptrs)}
    arg_idx = n_ptrs
    for nm, val in ints:
        if int(val) == 1:
            sig[nm] = "constexpr"
            eq1[nm] = 1
        else:
            sig[nm] = "i32"
            if int(val) % 16 == 0:
                attrs[(arg_idx,)] = [["tt.divisibility", 16]]
            arg_idx += 1
    return sig, eq1, attrs


def compile_offline_sm103a_specializations(geoms: Sequence[tuple[int, ...]] = AUDIT_GEOMS) -> list[tuple[str, Any]]:
    """Offline `sm_103a` compilation with exact runtime `divisibility=16` / `equal_to_1` attrs (runs on pure CPU!)."""
    if not _HAS_TRITON:
        return []
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    tgt = GPUTarget("cuda", 103, 32)
    seen: set[Any] = set()
    out: list[tuple[str, Any]] = []
    for geom, (dt_str, is_half), strict, has_sc, k0 in itertools.product(
        geoms, (("*bf16", True), ("*fp16", True), ("*fp32", False)), (False, True), (True, False), (0, 9)
    ):
        B, C, T, H, W, Bk, Ck, KH, KW, ch, cw = (int(v) for v in geom)
        n_k = (Bk * Ck) if Bk > 1 else Ck
        if k0 >= n_k:
            continue
        g = C // Ck
        film = Bk > 1
        P = (g * T) if film else (B * g * T)
        N = alias_free_fft_len(W, KW, cw)
        F_bins = N // 2 + 1
        W_PAD = next_pow2_min16(W)
        F_PAD = ((F_bins + BF_TILE - 1) // BF_TILE) * BF_TILE
        prec = "ieee" if strict else ("tf32" if is_half else "tf32x3")
        c = default_cfg(P, prec)
        BP1 = c["BP1"]
        BP2 = 16 if (prec == "tf32x3" and F_bins > 80) else c["BP2"]
        BP3 = 16 if (prec != "tf32" or F_PAD > 80) else c["BP3"]
        BH = min(c["BH"], max(64, next_pow2_min16(H)))
        sig1, eq1, att1 = _offline_sig_and_attrs(
            {"x_ptr": dt_str, "er_ptr": "*fp32", "ei_ptr": "*fp32", "xr_ptr": "*fp32", "xi_ptr": "*fp32"},
            (("C", C), ("C_k", Ck), ("T", T), ("k_start", k0), ("P", P)),
        )
        sig2, eq2, att2 = _offline_sig_and_attrs(
            {"kr_ptr": "*fp32", "ki_ptr": "*fp32", "xr_ptr": "*fp32", "xi_ptr": "*fp32", "yr_ptr": "*fp32", "yi_ptr": "*fp32"},
            (("P", P), ("k_start", k0)),
        )
        sc_dts = ("*fp32", dt_str) if (has_sc and dt_str != "*fp32") else ("*fp32",)
        specs: list[tuple[str, Any, dict[str, str], dict[str, Any], dict[tuple[int], list[list[Any]]], int]] = [
            ("g28c2_rdft_w", _g28c2_rdft_w_kernel, sig1,
             {"H": H, "W": W, "W_PAD": W_PAD, "F": F_bins, "F_PAD": F_PAD, "BF": BF_TILE, "GROUP": g, "FILM": film,
              "BP": BP1, "PREC": prec, **eq1}, att1, c["NW1"]),
            ("g28c2_toeplitz_h", _g28c2_toeplitz_h_kernel, sig2,
             {"H": H, "KH": KH, "CROP_H": ch, "F": F_bins, "BH": BH, "BU": c["BU"], "BP": BP2, "PREC": prec, **eq2},
             att2, c["NW2"]),
        ]
        for sc_dt in sc_dts:
            sig3, eq3, att3 = _offline_sig_and_attrs(
                {"yr_ptr": "*fp32", "yi_ptr": "*fp32", "x_ptr": dt_str, "sc_ptr": sc_dt, "ar_ptr": "*fp32",
                 "ai_ptr": "*fp32", "out_ptr": dt_str},
                (("C", C), ("C_k", Ck), ("T", T), ("k_start", k0), ("P", P)),
            )
            specs.append((
                "g28c2_irdft_w", _g28c2_irdft_w_kernel, sig3,
                {"H": H, "W": W, "W_PAD": W_PAD, "F": F_bins, "F_PAD": F_PAD, "BF": BF_TILE, "GROUP": g, "FILM": film,
                 "BP": BP3, "PREC": prec, "HAS_SC": has_sc, **eq3}, att3, c["NW3"],
            ))
        for kname, fn, sig, cst, att, nw in specs:
            key = (kname, tuple(sig.items()), tuple(sorted(cst.items())),
                   tuple(sorted((k, str(v)) for k, v in att.items())), nw)
            if key in seen:
                continue
            seen.add(key)
            ck = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cst, attrs=att), target=tgt,
                                options={"num_warps": nw, "num_stages": 1})
            spec_str = (f"{kname}:" + ",".join(f"{k}={v}" for k, v in sorted(cst.items()))
                        + f",nw={nw},dt={dt_str},sc={sig.get('sc_ptr', '-')},k0={k0}")
            out.append((spec_str, ck))
    return out


def compile_all_specializations() -> list[tuple[str, Any]]:
    """Launch every (dtype x precision x shortcut x geometry) specialisation once on CUDA + offline sm_103a union."""
    if not _HAS_TRITON:
        return []
    if not torch.cuda.is_available():
        return compile_offline_sm103a_specializations()
    dev = torch.device("cuda")
    with torch.no_grad():
        for geom in AUDIT_GEOMS:
            B, C, T, H, W, Bk, Ck, KH, KW, ch, cw = geom
            k = torch.randn(Bk, Ck, KH, KW, device=dev) * 0.02
            s = torch.randn(C, device=dev)
            N = alias_free_fft_len(W, KW, cw)
            kr, ki = compute_khat(k, N)
            for dt, strict, with_sc in itertools.product((torch.bfloat16, torch.float16, torch.float32), (False, True),
                                                         (True, False)):
                x = torch.randn(B, C, T, H, W, device=dev).to(dt)
                hyena72_conv_khat(x, kr, ki, s if with_sc else None, ch, cw, N, film=Bk > 1, strict=strict)
        # Also exercise non-div16 k_start > 0 multi-chunk launches on CUDA
        x_mc = torch.randn(1, 36, 8, 72, 72, device=dev, dtype=torch.bfloat16)
        k_mc = torch.randn(1, 12, 143, 143, device=dev) * 0.02
        kr_mc, ki_mc = compute_khat(k_mc, 144)
        hyena72_conv_khat(x_mc, kr_mc, ki_mc, None, 71, 71, 144, strict=True, spec_budget_bytes=1)
    torch.cuda.synchronize()
    return list(_RUNTIME_KERNELS.items()) + compile_offline_sm103a_specializations()


def ptx_audit(save_dir: str | Path | None = None, *, offline: bool = False,
              geoms: Sequence[tuple[int, ...]] = AUDIT_GEOMS, max_workers: int = 16) -> dict[str, Any]:
    import concurrent.futures
    import os
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    items = compile_offline_sm103a_specializations(geoms) if offline else compile_all_specializations()
    out_dir: Path | None = None
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir, 0o755)
        for old in out_dir.glob("*.ptx"):
            old.unlink()
    uniq: list[tuple[str, Any, str, str]] = []
    seen: set[str] = set()
    for name, ck in items:
        ptx = (getattr(ck, "asm", {}) or {}).get("ptx", "")
        if not ptx:
            continue
        h = hashlib.sha256(ptx.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        uniq.append((name, ck, ptx, h))

    def _eval_one(item: tuple[str, Any, str, str]) -> tuple[dict[str, Any], str]:
        name, ck, ptx, h = item
        o3 = ptxas_stats(ptx, flag_sets=(("-O3",),), arch="sm_103a")
        ra2 = ptxas_stats(ptx, flag_sets=(("-O3", "-lineinfo", "--regAllocOptLevel=2"),), arch="sm_103a")
        md = getattr(ck, "metadata", None)
        tmem = int(getattr(md, "tmem_size", 0) or 0)
        return ({
            "kernel": name.split(":")[0],
            "spec": name,
            "ptx_sha256": h,
            "has_target_sm103a": ".target sm_103a" in ptx,
            "regs_O3": o3[0], "regs_RA2": ra2[0],
            "stack_B": max(o3[1], ra2[1]), "spill_st_B": max(o3[2], ra2[2]), "spill_ld_B": max(o3[3], ra2[3]),
            "smem_B": int(getattr(md, "shared", 0) or 0),
            "tmem_cols": tmem,
            "divergent_barriers": len(scan(ptx)),
            "atomics": ptx.count("atom."),
        }, ptx)

    rows = []
    n_w = max(1, min(int(max_workers), len(uniq) or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as ex:
        for row, ptx in ex.map(_eval_one, uniq):
            rows.append(row)
            if out_dir is not None:
                p_f = out_dir / f"{len(rows):03d}_{row['kernel']}.ptx"
                p_f.write_text(ptx)
                os.chmod(p_f, 0o644)
    unverified_rt: list[str] = []
    if not offline:
        for rt_name, rt_ck in list(_RUNTIME_KERNELS.items()):
            rt_ptx = (getattr(rt_ck, "asm", {}) or {}).get("ptx", "")
            if rt_ptx:
                rt_h = hashlib.sha256(rt_ptx.encode()).hexdigest()
                if rt_h not in seen:
                    unverified_rt.append(f"{rt_name}:{rt_h}")
    worst = max([max(r["stack_B"], r["spill_st_B"], r["spill_ld_B"]) for r in rows] or [0])
    max_tmem = max([r["tmem_cols"] for r in rows] or [0])
    return {
        "n_ptx": len(rows),
        "kernels": sorted({r["kernel"] for r in rows}),
        "worst_spill_or_stack_B": worst,
        "max_regs": max([max(r["regs_O3"], r["regs_RA2"]) for r in rows] or [0]),
        "max_smem_B": max([r["smem_B"] for r in rows] or [0]),
        "max_tmem_cols": max_tmem,
        "divergent_barriers": sum(r["divergent_barriers"] for r in rows),
        "atomics": sum(r["atomics"] for r in rows),
        "all_sm103a": all(r["has_target_sm103a"] for r in rows),
        "unverified_runtime_ptx": unverified_rt,
        "pass": (bool(rows) and worst == 0 and max_tmem <= 512 and all(r["has_target_sm103a"] for r in rows)
                 and sum(r["divergent_barriers"] for r in rows) == 0 and sum(r["atomics"] for r in rows) == 0
                 and not unverified_rt),
        "rows": rows,
    }
