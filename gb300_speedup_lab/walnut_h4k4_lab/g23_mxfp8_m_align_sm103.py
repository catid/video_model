#!/usr/bin/env python3
"""Task G23-A: unlock MXFP8 / NVFP4 linears at 1024^2 `mbs=2` (`M % 32 != 0`) with a zero-semantic-change padded-M path.

Diagnosis (code audit + `tests/test_g23_mxfp8_m_align_sm103.py` GPU parity, see `ALIGNMENT_TABLE`): every MXFP8 / NVFP4
GEMM path on the H4-K4 trunk already zero-pads the token-row dimension M IN-KERNEL (`R_pad = pad32(M)` MXFP8 linear /
QKV quantizers, `pad64(M)` NVFP4 MLP column quantization, `num_r_tiles * 128` tcgen05 scale tiles); feature dims K / N
must be `% 32` (MXFP8) / `% 64`-`% 128` (NVFP4, GMoE Gluon), which the 400M H4-K4 widths satisfy.  The ONLY thing that
blocks MXFP8 at `1024:16 mbs=2` (`M = 2 * (16*64*64 + 8) = 131,088`, `M % 32 == 16`) is the conservative upstream
geometry guard `synthetic_t16.validate_mxfp8_t16_geometry` (raises for `M % 32 != 0` whenever a ProgRes stage has
`T > clip_t`), which forces Walnut onto Pure-BF16 linears.

This module ships:
  * `geometry(...)` / `geometry_table()`: L, M, M % 32, M % 128 and the pad rows of every Walnut 1024^2 stage.
  * `validate_mxfp8_t16_geometry_padded(...)`: drop-in for the upstream validator -- same signature / keys, plus the
    padded-M report, and NO raise on `M % 32 != 0` (the kernels pad in-kernel; the explicit path below is the proof).
    `install_g23_geometry_relax()` swaps it into `second_opt.vos.synthetic_t16` (refcounted, reversible); the upstream
    `.patch` makes the same change at the source.
  Production composition: ONLY the validator relax (or the upstream `.patch`) is needed -- the stack's native in-kernel
  pad32 / pad64 paths then run as-is.  The explicit-pad patchers below are a proof reference / fallback, not for
  production: on wave-13 modules they fall back to the upstream kernel, and an NVFP4 align other than 64 moves the
  stochastic-rounding draw positions.
  * `pad_rows` / `patch_fp8linear_explicit_pad(model, align)`: an EXPLICIT host-side padded-M path
    (exact zero rows appended before quantization / GEMM, `y[:M]` sliced before anything row-coupled), reversible.  It is
    the independent reference against which the in-kernel padded path is proven bit-identical (y, dx, dw), and a
    guaranteed-aligned fallback for any future kernel that drops in-kernel padding.
  * `patch_vosmlp_explicit_pad(model, align)`: the same for the dense MLPs (NVFP4 / MXFP8 fused MLP paths are row-wise).
  * `mx_block_scale_invariance(...)`: the block-32 (E8M0, RCEIL) argument on the last partial M tile, executable.
  * `Trainer23A`: single-GPU Walnut A6_1024-style step (400M H4-K4 HHAAHHAA, `walnut_fast_stack_v1`, Patch-GMoE-StabV2
    router semantics, `VOSLossQ4Gen20D`, ga micro-steps) for the precision A/B: `bf16_fp8sdpa`, `mxfp8_fp8sdpa`,
    `mxfp8_nvfp4mlp_fp8sdpa`, `mxfp8_nvfp4mlpqkv_gmoesh_fp8sdpa` (+ NVFP4 QKV/O and MXFP8 GMoE shared MLP).

Why padded zero rows contribute exactly 0.0: MXFP8 quantizes rows (forward, K-blocks of 32) independently, so real rows
are untouched; along M (dw operand, 32-row blocks) a block's E8M0 scale is `RCEIL(amax / 448)` and appending zeros
cannot change `amax`, so every real element's scale and FP8 code are unchanged; the padded codes are 0 and every
product with them is (+/-)0, which cannot change an FP32 accumulator.  NVFP4 adds a per-tensor amax (unchanged by zeros)
and a 16-row Hadamard: all-zero 16-blocks stay 0 (H @ 0 = 0); when M % 16 != 0 (e.g. 1024:24 / 1024:32 mbs=1, M % 16 ==
8) the last block mixes real rows with zero rows, which is still exact because BOTH dw operands carry the same orthogonal
transform (H^T H = I) and the zero rows of dy cancel the mixed-in terms (pad64 parity is bitwise).  Row-coupled ops
(RMSNorm is per-row, router / aux-z / softcap / attention / loss) only ever see `[:M]`.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TOUCHED = ("g23_mxfp8_m_align_sm103.py", "g23_mxfp8_m_align_upstream.patch", "tests/test_g23_mxfp8_m_align_sm103.py")
PATCH_NAME = "g23_mxfp8_m_align_upstream.patch"
PATCH_STACK = ("g18_upstream_inference_mode_cache_fixes.patch", "g19_phase6_hygiene_and_manifest.patch",
               "g20_pre_mem_vis_head.patch", "g22_upstream_fork_parity.patch")
WALNUT_STAGES = ((1024, 16, 2), (1024, 8, 2), (1024, 24, 1), (1024, 24, 2), (1024, 32, 1), (1024, 32, 2),
                 (512, 16, 2), (512, 16, 4), (512, 8, 2))
ADVERSARIAL_M = (1, 17, 31, 33, 127, 129, 255)


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


# =============================================================================
# 1. Geometry + alignment diagnosis
# =============================================================================


def _pad_up(v: int, a: int) -> int:
    return (int(v) + int(a) - 1) // int(a) * int(a)


def geometry(micro_batch_size: int, img_size: int, t_len: int, *, patch_size: int = 16, n_prefix: int = 8) -> dict[str, int]:
    """Trunk token rows of one micro-batch: `L = T * (S / p)^2 + n_prefix`, `M = mbs * L` (+ the pad rows to 32 / 128)."""
    mbs, sz, t = int(micro_batch_size), int(img_size), int(t_len)
    if mbs < 1 or t < 1 or sz % int(patch_size):
        raise ValueError(f"bad geometry mbs={mbs} img={sz} T={t} patch={patch_size}")
    hp = sz // int(patch_size)
    l_tok = t * hp * hp + int(n_prefix)
    m = mbs * l_tok
    return {"mbs": mbs, "img_size": sz, "t_len": t, "L_tokens": l_tok, "M_total": m, "M_mod_32": m % 32,
            "M_mod_128": m % 128, "M_pad32": _pad_up(m, 32), "M_pad128": _pad_up(m, 128),
            "pad_rows_32": _pad_up(m, 32) - m, "pad_rows_128": _pad_up(m, 128) - m,
            "M_spatial_only": mbs * t * hp * hp}


def geometry_table() -> list[dict[str, int]]:
    return [geometry(mbs, s, t) for s, t, mbs in WALNUT_STAGES]


# (path, row-dim (M) handling, feature-dim constraint, source) -- verified by the GPU parity tests (in-kernel == explicit)
ALIGNMENT_TABLE: tuple[dict[str, str], ...] = (
    {"path": "synthetic_t16.validate_mxfp8_t16_geometry", "M": "RAISES if M % 32 != 0 (T > clip_t stages, fp8 on)",
     "K_N": "-", "src": "b300 synthetic_t16.py L2205-2226; called from train_vos.py L9321-9335", "blocker": "YES"},
    {"path": "fp8_linear.FP8Linear (mxfp8) / _MXFP8LinearFn", "M": "arbitrary: in-kernel R_pad = pad32(M), zero rows",
     "K_N": "K % 32 == 0 and N % 32 == 0 else BF16 fallback", "src": "fp8_linear.py L268 / L847 / L1006-1009",
     "blocker": "no"},
    {"path": "wave-13 TMA MXFP8 FP8Linear (gluon_mxfp8_s15c_sm103 `_W13MXFP8LinearFn`, the stack default)",
     "M": "arbitrary: TMA quant over R_pad rows, y / dx narrowed to M, dw reduced over the zero-padded R",
     "K_N": "K, N % 32 (else upstream path)", "src": "gluon_mxfp8_s15c_sm103.py L7370 (instance forward)",
     "blocker": "no"},
    {"path": "fp8_linear.FP8Linear (rowwise recipe)", "M": "M % 16 == 0 else BF16 fallback (not used by mxfp8 stack)",
     "K_N": "K, N % 16", "src": "fp8_linear.py L1010-1012", "blocker": "no (recipe unused)"},
    {"path": "fp8_fused (fused RMSNorm/ReLU^2 MXFP8 quant)", "M": "arbitrary: R_pad, tail scale rows zero-filled",
     "K_N": "C % 32 == 0", "src": "fp8_fused.py L79-L274 / L679 / L756", "blocker": "no"},
    {"path": "nvfp4_mlp (dense L0..L3 MLP, NVFP4 + RHT + SR)", "M": "arbitrary: R_pad = pad64(M) (col) / pad16 (row)",
     "K_N": "K, H % 64; C % 16 for col quant; min_m gate", "src": "nvfp4_mlp.py L573.. L3191-3224", "blocker": "no"},
    {"path": "nvfp4_mlp_gluon_sm103 (tcgen05 NVFP4 MLP)", "M": "callee asserts M_pad % 64 == 0; caller passes pad64 rows",
     "K_N": "N, K % 128", "src": "nvfp4_mlp_gluon_sm103.py L835 / L940; nvfp4_mlp.py L2682-2688", "blocker": "no"},
    {"path": "nvfp4_qkv (fused QKV/O quant + RoPE)", "M": "arbitrary: [M_pad, C] buffers, Q padding rows zero-filled",
     "K_N": "D % 32 (MXFP8 tail), C % 16", "src": "nvfp4_qkv.py L1069-1093 / L1390-1431 / L1718", "blocker": "no"},
    {"path": "attention_3d FA3D MXFP8 quantizers / FP8 SDPA", "M": "arbitrary: R_pad = pad32(R), num_r_tiles = cdiv(R_pad,128)",
     "K_N": "D, C % 32", "src": "attention_3d.py L768-853 / L1479-1500", "blocker": "no"},
    {"path": "hyena_nd FFT / Toeplitz kernels", "M": "not an M-tiled GEMM (spatial FFT); 16-B pointer / dim % 16 "
     "specialisation only (falls back, no raise)", "K_N": "-", "src": "hyena_nd.py L9933-10160", "blocker": "no"},
    {"path": "g13_gmoe_fc1_gluon_sm103 / g14_gmoe_bwd_sm103 (GMoE experts)", "M": "per-expert routed rows, grouped "
     "(no global M constraint); 16-B ptr / stride checks forward to the production kernel", "K_N": "D, F % 64",
     "src": "g13_gmoe_fc1_gluon_sm103.py L14 / L320; g14_gmoe_bwd_sm103.py L374", "blocker": "no"},
    {"path": "g13_walnut_fast_stack_v1", "M": "no M constraint (composes the above; g12 pad-K for misaligned K)",
     "K_N": "pad-K Linear", "src": "g13_walnut_fast_stack_v1.py L23 / L263", "blocker": "no"},
)


def validate_mxfp8_t16_geometry_padded(micro_batch_size: int, img_size: int, t_len: int, *, patch_size: int = 16,
                                       n_prefix: int = 8, fp8_enabled: bool = True,
                                       strict_m_align: bool = False) -> dict[str, int]:
    """Drop-in for `synthetic_t16.validate_mxfp8_t16_geometry` -- same signature as the G23-A-patched upstream
    (incl. `strict_m_align`), same keys `mbs/img_size/t_len/L_tokens/M_total` -- that REPORTS the padded-M geometry
    instead of raising on `M % 32 != 0`: every MXFP8 / NVFP4 path zero-pads M in-kernel (`ALIGNMENT_TABLE`, proven
    bit-identical to explicit zero padding by the G23-A tests).  `strict_m_align=True` restores the legacy raise."""
    g = geometry(micro_batch_size, img_size, t_len, patch_size=patch_size, n_prefix=n_prefix)
    if fp8_enabled and strict_m_align and g["M_mod_32"] != 0:
        raise ValueError(
            f"MXFP8 alignment violation at {g['img_size']}^2 T={g['t_len']} mbs={g['mbs']} n_prefix={n_prefix}: "
            f"M={g['M_total']} (M % 32 == {g['M_mod_32']} != 0). Use micro_batch_size=4 (or a multiple of 4)!")
    g["fp8_enabled"] = int(bool(fp8_enabled))
    g["padded_m_path"] = int(bool(fp8_enabled) and g["M_mod_32"] != 0)
    return g


_RELAX_LOCK = threading.RLock()
_RELAX_STATE: dict[str, Any] = {"refs": 0, "orig": None}


def install_g23_geometry_relax() -> Callable[[], None]:
    """Swap `second_opt.vos.synthetic_t16.validate_mxfp8_t16_geometry` for the padded-M validator (train_vos imports it
    at call time, so the swap takes effect for every later run).  Refcounted; returns the release function."""
    from second_opt.vos import synthetic_t16 as st

    with _RELAX_LOCK:
        if _RELAX_STATE["refs"] == 0:
            _RELAX_STATE["orig"] = st.validate_mxfp8_t16_geometry
            st.validate_mxfp8_t16_geometry = validate_mxfp8_t16_geometry_padded
        _RELAX_STATE["refs"] += 1
    done = [False]

    def release() -> None:
        with _RELAX_LOCK:
            if done[0]:
                return
            done[0] = True
            _RELAX_STATE["refs"] -= 1
            if _RELAX_STATE["refs"] == 0:
                st.validate_mxfp8_t16_geometry = _RELAX_STATE["orig"]
                _RELAX_STATE["orig"] = None

    return release


# =============================================================================
# 2. Explicit padded-M path (reference + guaranteed-aligned fallback)
# =============================================================================


def pad_rows(x2d: torch.Tensor, align: int) -> tuple[torch.Tensor, int]:
    """Append exact zero rows so `rows % align == 0` -> (padded, M).  No copy when already aligned."""
    M = int(x2d.shape[0])
    pad = _pad_up(M, align) - M
    if pad == 0:
        return x2d, M
    return F.pad(x2d, (0, 0, 0, pad)), M


def _explicit_pad_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    """FP8Linear forward with EXPLICIT zero-row padding: `y = F(pad(x))[:M]`, where `F` is the forward installed before
    the patch.  NOTE (bug-hunter #2844): the wave-13 instance forward (`_w13_fp8_linear_forward`) treats any foreign
    instance `forward` as a custom forward and falls back to the upstream `_MXFP8LinearFn`, so on wave-13 modules the
    explicit path runs the UPSTREAM kernel -- the parity rows there prove wave13(in-kernel pad) == upstream(explicit pad).  Autograd of
    `F.pad` / the slice gives exactly the padded backward: `dy` gets zero rows, `dx` is sliced to `[:M]`, `dw` sums over
    the padded rows.  The FP8 dispatch decision is taken on the REAL M (same gate as the unpatched module)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    M = x.numel() // K
    if not self._can_use_fp8(x, M) or self.fp8_cfg.recipe != "mxfp8":
        return self._g23_orig_forward(x)
    xp, _ = pad_rows(x.reshape(M, K), int(self._g23_align))
    y = self._g23_orig_forward(xp)
    self._g23_calls = getattr(self, "_g23_calls", 0) + 1
    return y[:M].reshape(*orig_shape[:-1], self.out_features)


_PATCH_LOCK = threading.RLock()


@dataclasses.dataclass
class G23Handle:
    model_ref: Any
    kind: str
    report: dict[str, Any]
    _undo: Callable[[], None]
    _live: bool = True

    def uninstall(self) -> None:
        if self._live:
            self._live = False
            self._undo()


def patch_fp8linear_explicit_pad(model: nn.Module, align: int = 32) -> G23Handle:
    """Every `FP8Linear` (mxfp8) of `model` runs through the explicit zero-row padded-M path, chained IN FRONT of the
    forward it already has (class forward, or an instance override such as the wave-13 TMA MXFP8 linear).  Transactional
    and reversible: a pre-existing instance forward is restored on uninstall; a double G23 install is rejected."""
    from second_opt.vos.fp8_linear import FP8Linear

    if align not in (16, 32, 64, 128):
        raise ValueError(f"align={align} must be one of 16/32/64/128")
    done: list[tuple[nn.Module, Any]] = []

    def restore(m: nn.Module, prev: Any) -> None:
        m.__dict__.pop("_g23_orig_forward", None)
        m.__dict__.pop("_g23_align", None)
        m.__dict__.pop("_g23_calls", None)
        if prev is not None:
            m.forward = prev
        else:
            m.__dict__.pop("forward", None)

    with _PATCH_LOCK:
        try:
            for m in model.modules():
                if isinstance(m, FP8Linear):
                    if "_g23_orig_forward" in m.__dict__:
                        raise RuntimeError("FP8Linear already carries the G23 explicit-pad forward (double patch)")
                    prev = m.__dict__.get("forward")
                    m._g23_orig_forward = m.forward
                    m._g23_align = int(align)
                    m.forward = _explicit_pad_forward.__get__(m, type(m))
                    done.append((m, prev))
        except BaseException:
            for m, prev in done:
                restore(m, prev)
            raise

    def undo() -> None:
        with _PATCH_LOCK:
            for m, prev in done:
                restore(m, prev)

    n_inst = sum(1 for _m, prev in done if prev is not None)
    return G23Handle(weakref.ref(model), "fp8linear_explicit_pad",
                     {"n_fp8linear": len(done), "n_chained_instance_forwards": n_inst, "align": int(align)}, undo)


def patch_vosmlp_explicit_pad(model: nn.Module, align: int = 64) -> G23Handle:
    """Dense token-wise MLP blocks (`VOSMLP`-like: `w1`/`w2` FP8Linear, no `w3`) see rows padded to `align` with exact
    zeros as a `(1, M_pad, C)` sequence and return `[:M]` -- valid because the MLP (incl. the NVFP4 / fused MXFP8
    paths) is strictly row-wise."""
    from second_opt.vos.fp8_linear import FP8Linear

    done: list[nn.Module] = []
    with _PATCH_LOCK:
        for m in model.modules():
            if isinstance(getattr(m, "w1", None), FP8Linear) and isinstance(getattr(m, "w2", None), FP8Linear) \
                    and getattr(m, "w3", None) is None and "forward" not in m.__dict__:
                orig = m.forward

                def fwd(x: torch.Tensor, *a: Any, _orig: Any = orig, _m: nn.Module = m, **k: Any) -> torch.Tensor:
                    C = x.shape[-1]
                    x2d = x.reshape(-1, C)
                    xp, M = pad_rows(x2d, align)
                    _m._g23_calls = getattr(_m, "_g23_calls", 0) + 1
                    return _orig(xp.unsqueeze(0), *a, **k).reshape(-1, C)[:M].reshape(x.shape)

                m.forward = fwd
                done.append(m)

    def undo() -> None:
        with _PATCH_LOCK:
            for m in done:
                m.__dict__.pop("forward", None)

    return G23Handle(weakref.ref(model), "vosmlp_explicit_pad", {"n_mlp": len(done), "align": int(align)}, undo)


# =============================================================================
# 3. Executable block-scale argument
# =============================================================================


def mx_block_scale_invariance(M: int, K: int = 64, *, seed: int = 0, garbage: float | None = None) -> dict[str, Any]:
    """MXFP8 quantization of the dw operand (`x^T`, 32-row blocks along M) with the last partial M tile padded by exact
    zeros vs padded to a larger multiple: identical E8M0 scales and FP8 codes for every real element (`garbage`: pad
    with a non-zero value instead -> the negative control must differ)."""
    from second_opt.vos.fp8_linear import _quantize_mxfp8_axis_pytorch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, K, generator=g) * torch.exp(torch.randn(M, 1, generator=g))
    outs = []
    for a in (32, 128):
        xp, _ = pad_rows(x, a)
        if garbage is not None and xp.shape[0] > M:
            xp = xp.clone()
            xp[M:] = garbage
        q, _s = _quantize_mxfp8_axis_pytorch(xp.t().contiguous())
        xf = xp.t().contiguous().view(K, -1, 32)
        amax = xf.abs().amax(-1)
        outs.append((q[:, :M].float(), amax[:, : (M + 31) // 32]))
    same_q = torch.equal(outs[0][0], outs[1][0])
    same_scale = torch.equal(outs[0][1], outs[1][1])
    ref_amax = torch.stack([x[i * 32:(i + 1) * 32].abs().amax(0) for i in range((M + 31) // 32)], 1)   # real rows only
    return {"M": M, "codes_equal": bool(same_q), "block_amax_equal": bool(same_scale),
            "amax_equals_real_rows_only": bool(torch.equal(outs[0][1], ref_amax))}


# =============================================================================
# 4. Trainer for the precision A/B (single GPU, Walnut A6_1024-style step)
# =============================================================================

PRECISIONS = ("bf16_fp8sdpa", "mxfp8_fp8sdpa", "mxfp8_nvfp4mlp_fp8sdpa", "mxfp8_nvfp4mlpqkv_gmoesh_fp8sdpa")


@dataclasses.dataclass
class Trainer23ACfg:
    img: int = 1024
    T: int = 16
    mbs: int = 2
    ga: int = 2
    precision: str = "mxfp8_fp8sdpa"
    compile_regions: bool = True
    fast_stack_rung: str = "g14"
    seed: int = 0
    ddp: bool = False                # ws=1 DDP; static_graph=True iff ga == 1 (train_vos: no_sync disables it)


def make_batch(B: int, T: int, S: int, dev: torch.device, seed: int) -> dict[str, torch.Tensor]:
    """Deterministic synthetic batch (same tensors for every precision arm)."""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    frames = torch.randn(B, T, 3, S, S, device=dev, generator=g).to(torch.bfloat16)
    yy = torch.linspace(-1, 1, S, device=dev).view(1, 1, S, 1)
    xx = torch.linspace(-1, 1, S, device=dev).view(1, 1, 1, S)
    c = torch.rand(B, T, 2, device=dev, generator=g) * 1.0 - 0.5
    r = 0.15 + 0.2 * torch.rand(B, 1, 1, 1, device=dev, generator=g)
    tg = (((yy - c[..., 0, None, None]) ** 2 + (xx - c[..., 1, None, None]) ** 2) < r ** 2).float()
    frames[:, :, 0] += (2.0 * tg).to(torch.bfloat16)                      # the object is visible in the frames
    return {"frames": frames, "prompt": tg[:, :1].contiguous(), "targets": tg[:, :, None].contiguous(),
            "valid_frame_mask": torch.ones(B, T, device=dev)}


class Trainer23A:
    """400M H4-K4 HHAAHHAA + dense-trunk stack at the requested precision + `walnut_fast_stack_v1` + regional compile;
    `hyb_norokls_normuon_v3` (H4-K4 hyper-parameters) + `FusedGPUZClip`; Patch-GMoE-StabV2 router semantics
    (per-group norm, logit softcap 3.5, BF16 router); `VOSLossQ4Gen20D`; ga micro-steps; single GPU (no DDP)."""

    def __init__(self, cfg: Trainer23ACfg, dev: torch.device) -> None:
        from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
        from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
        from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
            H4K4DenseTrunkStackConfig,
            WalnutH4K4Config,
            _build_h4k4_optimizer_and_loss,
            apply_walnut_h4k4_dense_trunk_stack,
            build_walnut_h4k4_model,
        )
        from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import VOSLossQ4Gen20D
        from second_opt.vos import ema_clip as ec
        from second_opt.vos.gmoe import alloc_gmoe_packed_counts, collect_gmoe_layers
        from second_opt.vos.gmoe import layers as _gl

        if cfg.precision not in PRECISIONS:
            raise ValueError(f"precision={cfg.precision!r} not in {PRECISIONS}")
        self.cfg, self.dev = cfg, dev
        T13._install_walnut_gmoe_semantics()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(cfg.seed)
        self.model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=cfg.img, t_len=cfg.T), device=dev,
                                             extra_kwargs={"layer_pattern": tuple("HHAAHHAA"), "fov_norm_rope": True})
        for m in self.model.modules():                       # Patch-GMoE-StabV2 router semantics (as G21 / G23-B)
            if isinstance(m, _gl.VideoGroupedMoE):
                m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = True, 1.0, 3.5, False
            if isinstance(m, _gl.RoutedExperts):
                m.use_gluon_fc2_combine_tma = True
        self.opt, crit_raw, _ = _build_h4k4_optimizer_and_loss(self.model, dev)
        mx = cfg.precision.startswith("mxfp8")
        nv = "nvfp4mlp" in cfg.precision
        nvq = "nvfp4mlpqkv" in cfg.precision          # + NVFP4 QKV/O (L1..L6) and MXFP8 GMoE shared MLP (carbon #2852)
        apply_walnut_h4k4_dense_trunk_stack(
            self.model, H4K4DenseTrunkStackConfig(enable_mxfp8_trunk=mx, enable_nvfp4_mlp_dense=nv, enable_nvfp4_qkv=nvq,
                                                  gmoe_shared_mxfp8=nvq, enable_fa3d_fp8_sdpa=True,
                                                  enable_wave13_tma_mxfp8=mx, enable_regional_compile=False),
            criterion=None, optimizer=self.opt, zclip=None)
        g1.patch_walnut_h4k4_g1_fusions(self.model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                        enable_seam2_nvfp4_rht=nv)
        self.crit = VOSLossQ4Gen20D(crit_raw, device="cuda", empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5,
                                    occ_mode="ia_bce", boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5,
                                    tversky_gamma=1.33, lovasz_error_ordered=False)
        self.gmoe = collect_gmoe_layers(self.model)
        self.stack = fs.apply_walnut_fast_stack_v1(self.model, self.opt,
                                                   config=fs.WalnutFastStackV1Config.up_to_rung(cfg.fast_stack_rung))
        if cfg.compile_regions:
            from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

            apply_regional_compile(self.model, None, mode="default", dynamic=False, fullgraph=True,
                                   compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        self.fwd = self.model
        if cfg.ddp:
            import os

            import torch.distributed as dist

            if not dist.is_initialized():
                os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
                os.environ.setdefault("MASTER_PORT", str(29500 + (os.getpid() % 2000)))
                dist.init_process_group("nccl", rank=0, world_size=1, device_id=dev)
            self.fwd = nn.parallel.DistributedDataParallel(self.model, device_ids=[dev.index], static_graph=int(cfg.ga) == 1,
                                                           broadcast_buffers=False)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.names = {id(p): n for n, p in self.model.named_parameters()}
        self.zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        if not ec.attach_clip_scale_to_optimizer(self.opt, self.zc):
            raise RuntimeError("attach_clip_scale_to_optimizer failed")
        tmpl = alloc_gmoe_packed_counts(self.gmoe, device=dev)
        self.gmoe_counts = torch.zeros(tuple(tmpl.shape), device=dev, dtype=torch.int64)
        self.gmoe_bias_rate = float(getattr(self.gmoe[0], "bias_rate", 0.01)) if self.gmoe else 0.0
        self.step_i = 0

    def precision_surface(self) -> dict[str, int]:
        from second_opt.vos.fp8_linear import FP8Linear

        n_fp8 = sum(1 for m in self.model.modules() if isinstance(m, FP8Linear) and m.fp8_enabled)
        n_nv = sum(1 for m in self.model.modules() if getattr(m, "_nvfp4_enabled", False))
        n_q = sum(1 for m in self.model.modules() if getattr(m, "_nvfp4_qkv_enabled", False))
        return {"fp8linear_enabled": n_fp8, "nvfp4_mlp_enabled": n_nv, "nvfp4_qkv_enabled": n_q}

    def step(self, seed: int, *, do_opt: bool = True) -> dict[str, Any]:
        from second_opt.vos.gmoe import update_route_biases, zero_gmoe_step_counts

        cfg = self.cfg
        batches = [make_batch(cfg.mbs, cfg.T, cfg.img, self.dev, seed * 97 + k) for k in range(cfg.ga)]
        torch.cuda.synchronize()
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2 * cfg.ga + 3)]
        ev[0].record()
        self.opt.zero_grad(set_to_none=True)
        zero_gmoe_step_counts(self.gmoe, self.gmoe_counts)
        fw = bw = 0.0
        losses = []
        marks = []
        for k, b in enumerate(batches):
            f0, f1, b1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            f0.record()
            from second_opt.vos.gmoe import accumulate_gmoe_packed_counts, gmoe_aux_z_loss_scope

            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                ctx = self.fwd.no_sync() if (self.fwd is not self.model and k < cfg.ga - 1) else contextlib.nullcontext()
                with ctx:
                    out = self.fwd(b["frames"], b["prompt"], return_aux=True)
                lv, _ = self.crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                                  valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                                  corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                                  unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25,
                                  return_metrics=False)
                loss = lv + aux_acc.value(device=self.dev) / float(max(1, aux_acc.count))
            accumulate_gmoe_packed_counts(self.gmoe, self.gmoe_counts)
            f1.record()
            (loss / float(cfg.ga)).backward()
            b1.record()
            marks.append((f0, f1, b1))
            losses.append(loss.detach())
            del out, lv, loss
        o0, o1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        o0.record()
        if do_opt:
            self.zc.clip(self.params)
            self.opt.step()
            update_route_biases(self.gmoe, self.gmoe_counts, bias_rate=self.gmoe_bias_rate, freeze=False)
        o1.record()
        torch.cuda.synchronize()
        for f0, f1, b1 in marks:
            fw += f0.elapsed_time(f1)
            bw += f1.elapsed_time(b1)
        self.step_i += 1
        return {"total_ms": ev[0].elapsed_time(o1), "fwd_ms": fw, "bwd_ms": bw, "opt_ms": o0.elapsed_time(o1),
                "loss": [float(x) for x in losses]}

    def grads_by_group(self) -> dict[str, torch.Tensor]:
        """Flattened FP32 grads grouped by top-level module (cosine vs the BF16 arm)."""
        groups: dict[str, list[torch.Tensor]] = {}
        for p in self.params:
            if p.grad is None:
                continue
            n = self.names[id(p)]
            parts = n.split(".")
            key = ".".join(parts[:2]) if parts[0] == "blocks" else parts[0]
            groups.setdefault(key, []).append(p.grad.detach().float().reshape(-1))
        return {k: torch.cat(v) for k, v in groups.items()}

    def close(self) -> None:
        if self.stack is not None:
            with contextlib.suppress(Exception):
                self.stack.uninstall()


def grad_cosines(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, float]:
    out = {}
    for k in sorted(set(a) & set(b)):
        x, y = a[k].double(), b[k].double()
        den = float(x.norm() * y.norm())
        out[k] = float((x @ y) / den) if den > 0 else float("nan")
    return out


__all__ = ["geometry", "geometry_table", "ALIGNMENT_TABLE", "validate_mxfp8_t16_geometry_padded",
           "install_g23_geometry_relax", "pad_rows", "patch_fp8linear_explicit_pad",
           "patch_vosmlp_explicit_pad", "mx_block_scale_invariance", "Trainer23A", "Trainer23ACfg", "PRECISIONS",
           "make_batch", "grad_cosines", "files_sha256", "WALNUT_STAGES", "ADVERSARIAL_M", "PATCH_NAME", "PATCH_STACK"]
