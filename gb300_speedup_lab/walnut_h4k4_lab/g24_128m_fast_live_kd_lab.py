"""G24-B: plug-and-play 512^2 / 1024^2 live-KD lab -- the G23-C fast frozen 400M `H4-K4` teacher feeding the G20-B1
128M `SPRINT-VOS v2 + QM-K2` online student.

Zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`. G23-C and G23-B are imported read-only. G20-B1 carries the
review fixes (carbon #2911 / bug-hunter #2912 / coordinator #2913; G25-C bug-hunter #2928): its teacher AND student
builders rebuild the trained construction geometry (`build_teacher_base_model`, `build_student_128m`), shared by
both bridges. No proprietary deps. Scratch lives under `/home/catid/gb300_runs/alf_128m/cache/tmp_g24b/`.

1. `G24FastTeacher` (a `G20InferenceTeacher`):
   * Built by `build_fast_teacher_400m`, which follows G20-B1's `build_teacher_400m`: G18-C guards before the first
     inference forward, Walnut GMoE semantics, router z-loss off, strict checkpoint load before patching. It then
     applies the G23-C fast ladder:
       - MXFP8 trunk with `fp8_eval=True`;
       - the lossless dense-trunk stack with every precision flag off, plus G1 fusions and (optionally) the fast
         stack up to rung g14;
       - regional `fullgraph=True` compile;
       - opt-in teacher FP8-SDPA with (L_q, L_kv) added for EVERY stage T.
   * Hardening (G23-C #2889 P3-1): the `FlashAttention3D` modules are re-flagged `training=True` before EVERY
     forward and after every `train()` / `eval()` call. A post-build `.eval()` can therefore never silently revert
     the teacher to BF16 SDPA.
   * Every forward runs inside G23-C `teacher_isolation`: process-global RNG / NVFP4 / S15 state is restored, the
     teacher's own ring keys are kept, and the GMoE aux TLS is cleared. The CUDA graph defaults to OFF at 1024^2:
     G23-C measured +29..37 GiB reserved for no speedup.
2. `G24LiveKDBridge` (a `G20LiveKDBridge`): G20-B1's student / optimizer / ZClip / DDP(static_graph) / masked KD,
   with the teacher swapped for `G24FastTeacher`. The swap is a scoped, restored rebinding of G20's
   `build_teacher_400m` during `__init__`. Adds:
   * `timed_step` (teacher / student fwd / bwd / opt ms);
   * `gt_only_step` (the student-alone baseline: GT loss, no teacher, no KD);
   * `stream_fps` (K_mem = 16 causal streaming, frames/s and allocator drift).
3. `masked_binary_kl` (G23-C #2894 P2-2): void elements are removed with `torch.where` BEFORE the BCE, so a NaN / Inf
   student or teacher logit on a masked (w = 0) frame or pixel contributes exactly 0.0 to the value and the gradient.
   G20-B1's `g20_kd_parts` already does the same; the GPU proof checks both.
4. U15 stride-16 grid helpers:
   * `stride16_grid_report` lists every module with an `AnchorCorrS16`-style `max_full_tokens` cap and its effective
     correspondence grid at `S^2`.
   * `ensure_stride16_full_grid` raises those caps to `(S/16)^2` (4096 at 1024^2, 8192 for 1080p-class); it is
     reversible.
   * `assert_exact_tap_grid` checks the student's trunk taps (`[B, T, H, W, D]`, the KD feature terms) are exactly
     the `(S/16) x (S/16)` grid: 64 x 64 at 1024^2. `assert_exact_token_grid` does the same for flat token counts.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
ALF = Path("/home/catid/gb300_runs/alf_128m")
CACHE = ALF / "cache" / "tmp_g24b"
RUNS = ALF / "walnut_h4k4_runs"
JSON_PATH = RUNS / "g24b_128m_fast_live_kd_gb300_bench.json"
OWNED = ("gb300_speedup_lab/walnut_h4k4_lab/g24_128m_fast_live_kd_lab.py",
         "gb300_speedup_lab/walnut_h4k4_lab/tests/test_g24_128m_fast_live_kd_lab.py",
         "gb300_speedup_lab/walnut_h4k4_lab/g20_phase9_live_kd_bridge.py")      # G24-B review fix lives here too
PATCH = 16
N_PREFIX = 8
SHAPES = {"512:8": (512, 8, 8), "512:16": (512, 16, 4), "1024:8": (1024, 8, 2), "1024:16": (1024, 16, 2)}


def _lab(name: str) -> Any:
    import importlib

    return importlib.import_module(f"gb300_speedup_lab.walnut_h4k4_lab.{name}")


# ==================================================================================================================
# 1. NaN-safe masked binary KL (G23-C #2894 P2-2 hardening)
# ==================================================================================================================
def masked_binary_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, *, tau: float = 1.0,
                     valid_frame_mask: torch.Tensor | None = None,
                     void_px: torch.Tensor | None = None, stats: dict[str, Any] | None = None) -> torch.Tensor:
    """Per-pixel Bernoulli KL(teacher || student) at temperature tau, tau^2 scaled, mean over VALID elements.
    `[B, T, (C,) H, W]` logits; `valid_frame_mask` `[B, T]` (finite and > 0.5 = valid); `void_px` `[B, T, H, W]`
    (truthy / non-finite = void). Every void element, including non-finite student / teacher logits, is replaced
    by `torch.where` BEFORE any arithmetic, so it adds exactly 0.0 to the numerator, the denominator and the
    gradient (no `0 * NaN`). A non-finite STUDENT logit on an otherwise valid element is dropped the same way (as in
    G20 `_kl_parts`); pass `stats={}` to get `n_student_nonfinite_valid` (one host sync) so divergence stays visible."""
    if teacher_logits.requires_grad:
        raise ValueError("teacher logits must be detached")
    if not (isinstance(tau, (int, float)) and math.isfinite(float(tau)) and float(tau) > 0.0):
        raise ValueError(f"tau must be a finite positive number, got {tau!r}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"shape mismatch {tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}")
    if student_logits.numel() == 0:
        return student_logits.float().sum() * 0.0
    B, T = int(student_logits.shape[0]), int(student_logits.shape[1])
    s = student_logits.float()
    with torch.inference_mode(False):
        t = teacher_logits.detach().to(device=s.device, dtype=torch.float32, copy=True)
        valid = torch.ones(s.shape, dtype=torch.bool, device=s.device)
        if valid_frame_mask is not None:
            vf = valid_frame_mask.detach().to(device=s.device, dtype=torch.float32, copy=True).reshape(B, T)
            fv = torch.isfinite(vf) & (vf > 0.5)
            valid = valid & fv.reshape(B, T, *([1] * (s.dim() - 2)))
        if void_px is not None:
            vp = void_px.detach().to(device=s.device, copy=True)
            vp = (~torch.isfinite(vp.float())) | (vp.float() != 0)
            vp = vp.reshape(B, T, *([1] * (s.dim() - 4)), int(vp.shape[-2]), int(vp.shape[-1]))
            valid = valid & ~vp
        valid = valid & torch.isfinite(t)
    s_fin = torch.isfinite(s.detach())
    if stats is not None:
        stats["n_student_nonfinite_valid"] = int((valid & ~s_fin).sum())
    valid = valid & s_fin
    zero = torch.zeros((), dtype=torch.float32, device=s.device)
    s_c = torch.where(valid, s, zero) / float(tau)          # sanitised BEFORE the BCE
    t_c = torch.where(valid, t, zero) / float(tau)
    p_t = torch.sigmoid(t_c)
    kl = F.binary_cross_entropy_with_logits(s_c, p_t, reduction="none") \
        - F.binary_cross_entropy_with_logits(t_c, p_t, reduction="none")
    kl = torch.where(valid, kl, zero)
    den = valid.sum().to(torch.float32).clamp_min(1.0)
    return kl.sum() / den * float(tau) ** 2


# ==================================================================================================================
# 2. U15 stride-16 grid helpers
# ==================================================================================================================
def _effective_hw(mod: nn.Module, h16: int, w16: int) -> tuple[int, int]:
    fn = getattr(mod, "_effective_hw", None)
    if callable(fn):
        return tuple(int(x) for x in fn(h16, w16))  # type: ignore[return-value]
    cap = int(getattr(mod, "max_full_tokens"))
    hc, wc = h16, w16
    while hc * wc > cap and (hc > 2 or wc > 2):
        hc, wc = max((hc + 1) // 2, 1), max((wc + 1) // 2, 1)
    return hc, wc


def _capped_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(getattr(m, "max_full_tokens", None), int)]


def stride16_grid_report(model: nn.Module, S: int, *, W: int | None = None) -> dict[str, Any]:
    """Every `max_full_tokens`-capped correspondence module and its effective grid at `S x W` (stride 16)."""
    h16, w16 = int(S) // PATCH, int(W if W is not None else S) // PATCH
    rows = []
    for n, m in _capped_modules(model):
        hc, wc = _effective_hw(m, h16, w16)
        rows.append({"module": n, "type": type(m).__name__, "max_full_tokens": int(m.max_full_tokens),
                     "effective_hw": [hc, wc], "exact": (hc, wc) == (h16, w16)})
    return {"S": int(S), "grid16": [h16, w16], "tokens16": h16 * w16, "n_capped": len(rows), "modules": rows,
            "all_exact": all(r["exact"] for r in rows)}


@dataclass
class GridCapHandle:
    changed: list[tuple[nn.Module, int]] = field(default_factory=list)

    def uninstall(self) -> int:
        n = 0
        for m, old in reversed(self.changed):
            m.max_full_tokens = old
            n += 1
        self.changed.clear()
        return n


def ensure_stride16_full_grid(model: nn.Module, S: int, *, W: int | None = None,
                              min_tokens: int | None = None) -> GridCapHandle:
    """Raise every `max_full_tokens` cap below `(S/16) * (W/16)` (or `min_tokens`) so the correspondence grid is the
    exact stride-16 grid (4096 at 1024^2; 8192 covers 1080p-class frames). Reversible via `GridCapHandle`.
    Only valid for modules that read `max_full_tokens` at forward time (Home `AnchorCorrS16._effective_hw` does); call
    it before any state is initialised, and do not use it on a module that sizes buffers from the cap at __init__."""
    need = (int(S) // PATCH) * (int(W if W is not None else S) // PATCH)
    need = max(need, int(min_tokens or 0))
    h = GridCapHandle()
    for _n, m in _capped_modules(model):
        if int(m.max_full_tokens) < need:
            h.changed.append((m, int(m.max_full_tokens)))
            m.max_full_tokens = need
    return h


def assert_exact_token_grid(n_tokens: int, S: int, T: int, *, prefix: Sequence[int] = (0, N_PREFIX)) -> dict[str, Any]:
    """The trunk token count must be exactly `T * (S/16)^2` plus one of the allowed register-prefix counts."""
    g = int(S) // PATCH
    base = int(T) * g * g
    ok = any(int(n_tokens) == base + int(p) for p in prefix)
    rep = {"S": int(S), "T": int(T), "grid": [g, g], "expected_base": base, "n_tokens": int(n_tokens),
           "prefix_allowed": list(prefix), "exact": bool(ok)}
    if not ok:
        raise AssertionError(f"student token grid is not the exact stride-16 grid: {rep}")
    return rep


def assert_exact_tap_grid(shape: Sequence[int], S: int, T: int) -> dict[str, Any]:
    """Trunk taps handed to the decoder are `[B, T, H, W, D]`: `H x W` must be exactly `(S/16) x (S/16)` (e.g. 64 x 64
    at 1024^2, not a stride-32 32 x 32) and the time axis exactly T."""
    g = int(S) // PATCH
    shp = [int(x) for x in shape]
    ok = len(shp) == 5 and shp[1] == int(T) and shp[2] == g and shp[3] == g
    rep = {"S": int(S), "T": int(T), "grid": [g, g], "tap_shape": shp, "exact": bool(ok)}
    if not ok:
        raise AssertionError(f"student trunk-tap grid is not the exact stride-16 grid: {rep}")
    return rep


# ==================================================================================================================
# 3. Fast teacher
# ==================================================================================================================
@dataclass(frozen=True)
class FastTeacherSpec:
    name: str
    mxfp8: bool = True
    fp8_sdpa_eval: bool = True
    fast_stack: bool = True
    compile: bool = True
    cuda_graph: bool | None = None      # None -> on below 1024^2, off at >= 1024^2 (G23-C VRAM finding)


FAST_TEACHERS = {
    "inf_mxfp8_fp8sdpa_compile": FastTeacherSpec("inf_mxfp8_fp8sdpa_compile"),
    "inf_bf16_fp8sdpa_compile": FastTeacherSpec("inf_bf16_fp8sdpa_compile", mxfp8=False),
    "g20_baseline": FastTeacherSpec("g20_baseline", mxfp8=False, fp8_sdpa_eval=False),
}


def resolve_teacher_cuda_graph(spec: FastTeacherSpec, img: int) -> bool:
    """The single source of the teacher CUDA-graph decision: the spec, else on below 1024^2 / off at >= 1024^2."""
    return bool(spec.cuda_graph) if spec.cuda_graph is not None else int(img) < 1024


def _fa3d_modules(model: nn.Module) -> list[nn.Module]:
    from second_opt.vos.attention_3d import FlashAttention3D

    out, seen = [], set()
    for m in model.modules():
        o = m
        while hasattr(o, "_orig_mod"):
            o = o._orig_mod
        if isinstance(o, FlashAttention3D) and id(o) not in seen:
            seen.add(id(o))
            out.append(o)
    return out


def enable_teacher_fp8_sdpa_eval_multi(model: nn.Module, S: int, Ts: Sequence[int]) -> dict[str, Any]:
    """G23-C teacher FP8-SDPA for several stage lengths at once: patch FA3D S15 with every (L_q, L_kv) added to BOTH
    static sets in ONE call (a second `patch_fa3d_fused_fp8_sdpa` call would overwrite the first one's sets)."""
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
        S15_STATIC_KV_LS,
        S15_STATIC_TRAIN_LS,
        patch_fa3d_fused_fp8_sdpa,
    )

    G = _lab("g23_self_kd_teacher_and_t24_t32_lab")
    mods = _fa3d_modules(model)
    lq = sorted({G.l_tokens(S, t) for t in Ts})
    lkv = sorted({G.asym_kv_len(S, t, int(getattr(o, "asym_kv_stride", 2) or 2)) for t in Ts for o in mods
                  if getattr(o, "asym_kv_pool", False)})
    rep = patch_fa3d_fused_fp8_sdpa(model, static_train_ls=frozenset(S15_STATIC_TRAIN_LS) | set(lq),
                                    static_kv_ls=frozenset(S15_STATIC_KV_LS) | set(lkv))
    for o in mods:
        o.training = True
    return {"patch": str(rep)[:200], "n_attention_modules": len(mods), "L_q": lq, "L_kv": lkv}


def _teacher_base_cls() -> type:
    return _lab("g20_phase9_live_kd_bridge").G20InferenceTeacher


class _G24FastTeacherMixin:
    """Behaviour added on top of `G20InferenceTeacher` (see module docstring, section 1)."""

    fp8_attn: list[nn.Module]
    isolate: bool
    last_isolation: dict[str, Any]
    fp8_reasserts: int

    def reassert_fp8_attention(self) -> int:
        n = 0
        for o in self.fp8_attn:
            if not o.training:
                o.training = True
                n += 1
        self.fp8_reasserts += n
        return n

    def train(self, mode: bool = True) -> Any:
        r = super().train(mode)  # type: ignore[misc]
        if getattr(self, "fp8_attn", None):
            self.reassert_fp8_attention()
        return r

    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor) -> dict[str, Any]:
        G = _lab("g23_self_kd_teacher_and_t24_t32_lab")
        self.reassert_fp8_attention()
        rep: dict[str, Any] = {}
        ctx = G.teacher_isolation(self.module, [frames.device], restore=True, report=rep) if self.isolate \
            else contextlib.nullcontext()
        with ctx:
            out = super().forward(frames, prompt_mask)  # type: ignore[misc]
        self.last_isolation = rep
        return out


def make_fast_teacher(model: nn.Module, *, cuda_graph: bool, fp8_attn: Sequence[nn.Module], isolate: bool = True
                      ) -> nn.Module:
    Base = _teacher_base_cls()
    cls = type("G24FastTeacher", (_G24FastTeacherMixin, Base), {})
    t = cls(model, cuda_graph=cuda_graph)
    t.fp8_attn = list(fp8_attn)
    t.isolate = bool(isolate)
    t.last_isolation = {}
    t.fp8_reasserts = 0
    t.reassert_fp8_attention()          # Base.__init__ called .eval()
    return t


def apply_rope_ref_hw(model: nn.Module, ref_hw: Sequence[int]) -> int:
    """G20-B1 `apply_rope_ref_hw` (shared helper)."""
    return _lab("g20_phase9_live_kd_bridge").apply_rope_ref_hw(model, ref_hw)


def teacher_geometry(model: nn.Module) -> dict[str, Any]:
    """G20-B1 `teacher_geometry` (shared helper)."""
    return _lab("g20_phase9_live_kd_bridge").teacher_geometry(model)


def build_teacher_base_model(dev: torch.device, *, img: int, Ts: Sequence[int], ckpt: str | None = None,
                             rope_ref_hw: Sequence[int] | None = None, hyena_backend: str = "auto",
                             load: bool = True) -> tuple[nn.Module, dict[str, Any]]:
    """G20-B1 `build_teacher_base_model` with `t_len = max(Ts)` when there is no checkpoint `model_config` (carbon #2911
    P1): the trained construction geometry, never a hardcoded `t_len=8`."""
    return _lab("g20_phase9_live_kd_bridge").build_teacher_base_model(
        dev, img=img, t_len=int(max(int(t) for t in Ts)), ckpt=ckpt, rope_ref_hw=rope_ref_hw,
        hyena_backend=hyena_backend, load=load)


def build_fast_teacher_400m(dev: torch.device, *, img: int = 512, Ts: Sequence[int] = (8, 16), ckpt: str | None = None,
                            spec: FastTeacherSpec = FAST_TEACHERS["inf_mxfp8_fp8sdpa_compile"],
                            isolate: bool = True, rope_ref_hw: Sequence[int] | None = None,
                            cuda_graph: bool | None = None) -> tuple[nn.Module, dict[str, Any]]:
    """G20-B1 teacher build order with the G23-C fast precision ladder (module docstring, section 1)."""
    T13 = _lab("test_g13_walnut_fast_stack_v1")
    g18c = _lab("g18_inference_mode_cache_fixes")
    from second_opt.vos.gmoe import layers as _gl

    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        apply_walnut_h4k4_dense_trunk_stack,
    )

    info: dict[str, Any] = {"spec": asdict(spec), "img": int(img), "Ts": [int(t) for t in Ts]}
    handles: dict[str, Any] = {"g18c": g18c.install_g18_inference_mode_cache_guards()}
    info["g18c_installed"] = bool(g18c.g18_guards_installed())
    T13._install_walnut_gmoe_semantics()
    model, info["base"] = build_teacher_base_model(dev, img=img, Ts=Ts, ckpt=ckpt, rope_ref_hw=rope_ref_hw)
    for m in model.modules():
        if isinstance(m, _gl.VideoGroupedMoE):
            m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = True, 1.0, 3.5, False
            m.router_z_loss_coef = 0.0
        if isinstance(m, _gl.RoutedExperts):
            m.use_gluon_fc2_combine_tma = True
    model.requires_grad_(False)
    model.eval()
    if spec.mxfp8:
        from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8

        info["mxfp8_eval"] = str(convert_vos_trunk_to_fp8(
            model, FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=256, grad_dtype="e4m3fn",
                             fp8_eval=True)))[:300]
    apply_walnut_h4k4_dense_trunk_stack(model, H4K4DenseTrunkStackConfig(
        enable_mxfp8_trunk=False, enable_nvfp4_mlp_dense=False, enable_nvfp4_qkv=False, enable_fa3d_fp8_sdpa=False,
        enable_regional_compile=False, enable_vos_loss_gen9_v2=False, enable_opt_wave6=False),
        criterion=None, optimizer=None, zclip=None)
    g1.patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                    enable_seam2_nvfp4_rht=False)
    if spec.fast_stack:
        fs = _lab("g13_walnut_fast_stack_v1")
        handles["fast_stack"] = fs.apply_walnut_fast_stack_v1(model, None,
                                                              config=fs.WalnutFastStackV1Config.up_to_rung("g14"))
    if spec.compile:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

        apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True,
                               patch_1x1_channels_last=False)
    fp8_attn: list[nn.Module] = []
    if spec.fp8_sdpa_eval:
        info["fp8_sdpa_eval"] = enable_teacher_fp8_sdpa_eval_multi(model, img, Ts)
        fp8_attn = _fa3d_modules(model)
    info["params"] = int(sum(p.numel() for p in model.parameters()))
    info["d_model"] = int(model.config.d_model)
    cg = resolve_teacher_cuda_graph(spec, img) if cuda_graph is None else bool(cuda_graph)
    info["cuda_graph"] = cg
    teacher = make_fast_teacher(model, cuda_graph=cg, fp8_attn=fp8_attn, isolate=isolate)
    teacher.handles = handles
    return teacher, info


# ==================================================================================================================
# 4. Bridge
# ==================================================================================================================
@contextlib.contextmanager
def _swap_attr(obj: Any, name: str, value: Any) -> Iterator[None]:
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _bridge_base_cls() -> type:
    return _lab("g20_phase9_live_kd_bridge").G20LiveKDBridge


def make_teacher_factory(spec: FastTeacherSpec, Ts: Sequence[int], built: dict[str, Any]) -> Callable[..., Any]:
    """Drop-in for G20's `build_teacher_400m` (same keyword interface; a CPU test pins the signature) that builds the
    G24 fast teacher. `t_len` must agree with `max(Ts)` (the base passes it); `rope_ref_hw` is forwarded."""

    def factory(dev_: torch.device, *, img: int = 512, ckpt: str | None = None, fast_stack: bool = True,
                compile_regions: bool = True, cuda_graph: bool = True, t_len: int | None = None,
                rope_ref_hw: Sequence[int] | None = None) -> tuple[nn.Module, dict[str, Any]]:
        if t_len is not None and int(t_len) != int(max(int(t) for t in Ts)):
            raise ValueError(f"teacher t_len {t_len} disagrees with max(Ts)={max(Ts)}")
        t, info = build_fast_teacher_400m(dev_, img=img, Ts=Ts, ckpt=ckpt, spec=spec, rope_ref_hw=rope_ref_hw,
                                          cuda_graph=cuda_graph)
        built["teacher"] = t
        return t, info

    return factory


def make_bridge(dev: torch.device, *, img: int, Ts: Sequence[int], teacher_spec: str = "inf_mxfp8_fp8sdpa_compile",
                student_stack: str = "nvfp4", compile_student: bool = True, teacher_ckpt: str | None = None,
                student_ckpt: str | None = None, student_g23b: bool = False, k_mem: int = 16,
                teacher_rope_ref_hw: Sequence[int] | None = None, student_rope_ref_hw: Sequence[int] | None = None,
                student_hyena_base_l_cache: Sequence[int] | None = None) -> Any:
    """`G20LiveKDBridge` with the fast teacher (module docstring, section 2)."""
    g20 = _lab("g20_phase9_live_kd_bridge")
    spec = FAST_TEACHERS[teacher_spec]
    cg = resolve_teacher_cuda_graph(spec, img)          # one source for the base record and the factory
    built: dict[str, Any] = {}
    factory = make_teacher_factory(spec, Ts, built)
    Base = _bridge_base_cls()
    with _swap_attr(g20, "build_teacher_400m", factory):
        br = Base(dev, img=img, teacher_ckpt=teacher_ckpt, student_ckpt=student_ckpt, compile_student=compile_student,
                  teacher_cuda_graph=cg, student_stack=student_stack, k_mem=k_mem,
                  teacher_t_len=int(max(int(t) for t in Ts)), teacher_rope_ref_hw=teacher_rope_ref_hw,
                  student_t_len=int(max(int(t) for t in Ts)), student_rope_ref_hw=student_rope_ref_hw,
                  student_hyena_base_l_cache=student_hyena_base_l_cache)
    if br.teacher is not built.get("teacher"):
        raise RuntimeError("fast-teacher factory was not used by G20LiveKDBridge")
    br.info["g24"] = {"teacher_spec": asdict(spec), "Ts": list(Ts)}
    br.info["u15_grid"] = stride16_grid_report(br.raw_student, img)
    br.grid_handle = ensure_stride16_full_grid(br.raw_student, img)
    br.info["u15_grid_after"] = stride16_grid_report(br.raw_student, img)
    if student_g23b:
        B = _lab("g23_1024_hotspot_fusions_sm103")
        br.info["student_g23b"] = json.loads(json.dumps(B.install_g23b(br.raw_student, img=img, T=list(Ts)),
                                                        default=str))
    return br


def _masks(bat: dict[str, Any]) -> dict[str, Any]:
    return {k: bat[k] for k in ("ignore_pixel_mask", "valid_frame_mask", "unknown_void_frames", "sample_weights")
            if k in bat}


def _E() -> torch.cuda.Event:
    return torch.cuda.Event(enable_timing=True)


def timed_step(br: Any, bat: dict[str, Any], *, use_teacher: bool = True) -> dict[str, float]:
    """One bridge step (G20 `forward_backward` + both optimizers) with CUDA events. `use_teacher=False` is the
    student-alone baseline: GT loss only (no teacher forward, no KD)."""
    g20 = _lab("g20_phase9_live_kd_bridge")
    frames, pm, targets = bat["frames"], bat["prompt_mask"], bat["targets"]
    e = [_E() for _ in range(5)]
    br.opt_main.zero_grad(set_to_none=True)
    br.opt_proj.zero_grad(set_to_none=True)
    br.hook_state.reset_step()
    e[0].record()
    vs = g20.build_void_spec(targets, **_masks(bat))
    crit_masks: dict[str, Any] = {"ignore_pixel_mask": vs.ignore_px} if vs.masked else {}
    if vs.masked and vs.frame_valid is not None:
        crit_masks["valid_frame_mask"] = vs.frame_valid
    if vs.masked and vs.lane_w is not None:
        crit_masks["sample_weights"] = vs.lane_w
    t_out = br.teacher(frames, pm) if use_teacher else None
    e[1].record()
    with torch.amp.autocast("cuda", dtype=br.cfg.amp_dtype):
        s_out = br.ddp(frames, pm, vs.ignore_px[:, 0].reshape(pm.shape)) if vs.masked else br.ddp(frames, pm)
        loss_gt, _ = br.crit(
            s_out["mask_logits"], vs.targets, occ_logits=s_out.get("occ_logits"),
            aux_mask_logits=s_out.get("aux_mask_logits"), corr_aux_dict=s_out.get("corr_aux"),
            pass1_mask_logits_s4=s_out.get("pass1_mask_logits_s4"), unc_logits=s_out.get("unc_logits"),
            **({k: s_out[k] for k in ("qm_coarse_logits", "qm_coarse_logits_iter1")
                if isinstance(s_out.get(k), torch.Tensor)} if br._crit_takes_qm else {}),
            return_metrics=False, **crit_masks)
        loss = float(br.cfg.w_gt) * loss_gt.float()
        if t_out is not None:
            kd_sum, _ = br.kd(s_out, t_out, vs)
            loss = loss + kd_sum
        else:   # keep the projection heads in the graph (DDP static_graph: same used-parameter set every step)
            loss = loss + 0.0 * (s_out["g20_feat_trunk"].float().sum() + s_out["g20_feat_dec"].float().sum())
    e[2].record()
    loss.backward()
    br.zclip.clip(br.params, hook_state=br.hook_state)
    e[3].record()
    br.opt_main.step()
    br.opt_proj.step()
    e[4].record()
    torch.cuda.synchronize()
    lv = float(loss.detach())
    return {"teacher_ms": e[0].elapsed_time(e[1]), "fwd_ms": e[1].elapsed_time(e[2]), "bwd_ms": e[2].elapsed_time(e[3]),
            "opt_ms": e[3].elapsed_time(e[4]), "total_ms": e[0].elapsed_time(e[4]), "loss": lv,
            "finite": math.isfinite(lv)}


def stream_fps(br: Any, S: int, T: int, dev: torch.device, *, reps: int = 3, ticks: int = 64) -> dict[str, Any]:
    """128M online streaming throughput at S^2, mbs 1, live student weights (eval, no_grad):
    * `eager`: G20-B1 `stream_student` (K_mem = 16 `Phase7OnlineStreamer`, no CUDA graph) over one T-frame clip;
    * `graph`: the same streamer with its per-tick CUDA graph, timed over `ticks` steady-state ticks after the
      `graph_warmup_ticks` eager ticks (the deployment path).
    Drift is the allocator delta between the end of the first and the last repetition (must be 0 B)."""
    g20 = _lab("g20_phase9_live_kd_bridge")
    p7 = _lab("phase7_128m_online_distill")
    bat = g20.make_batch(T, 1, S, dev, 4242)
    br.stream_student(bat["frames"], bat["prompt_mask"])          # warm
    torch.cuda.synchronize(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = br.stream_student(bat["frames"], bat["prompt_mask"])
        torch.cuda.synchronize(dev)
        ts.append(time.perf_counter() - t0)
        del out
    eager_med = sorted(ts)[len(ts) // 2]
    st = p7.Phase7OnlineStreamer(br.raw_student, p7.Phase7StreamConfig(
        k_mem=int(br.k_mem), kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True, cuda_graph=True))
    warm = int(st.graph_warmup_ticks)
    g = torch.Generator(device=dev).manual_seed(77)
    n = warm + ticks + 1
    frames = torch.rand(1, n, 3, S, S, device=dev, generator=g)
    br.raw_student.eval()
    fps_runs, mem_end, finite = [], [], True
    try:
        for _r in range(reps):
            with torch.amp.autocast("cuda", dtype=br.cfg.amp_dtype):
                o = st.reset(frames[:, 0], bat["prompt_mask"])
                for t_ in range(1, warm + 1):
                    o = st.step(frames[:, t_], frame_idx=t_)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for t_ in range(warm + 1, n):
                    o = st.step(frames[:, t_], frame_idx=t_)
                torch.cuda.synchronize(dev)
                fps_runs.append(ticks / (time.perf_counter() - t0))
            finite = finite and bool(torch.isfinite(o["mask_logits"]).all())
            del o
            torch.cuda.synchronize(dev)
            mem_end.append(torch.cuda.memory_allocated(dev))
        graph_active = bool(st.graph_active)
        st.clear()
    finally:
        br.raw_student.train(True)
    del frames
    return {"S": S, "T": T, "k_mem": int(br.k_mem), "eager_clip_fps": round(T / eager_med, 2),
            "graph_fps": round(sorted(fps_runs)[len(fps_runs) // 2], 2), "graph_fps_min": round(min(fps_runs), 2),
            "graph_active": graph_active, "graph_warmup_ticks": warm, "ticks_timed": ticks,
            "drift_bytes": int(mem_end[-1] - mem_end[0]), "finite": bool(finite)}


# ==================================================================================================================
# 5. GPU modes
# ==================================================================================================================
def files_sha256() -> dict[str, str]:
    out = {}
    for rel in OWNED:
        p = REPO / rel
        out[Path(rel).name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
    return out


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[g24b {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _med(xs: Sequence[float]) -> float:
    s = sorted(xs)
    return round(s[len(s) // 2], 3) if s else float("nan")


def _mem(dev: torch.device) -> dict[str, float]:
    return {"alloc_gib": round(torch.cuda.memory_allocated(dev) / 2 ** 30, 3),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 3)}


def merge_json(path: Path, key: str, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = value
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(d, indent=1, default=str))
    os.replace(tmp, path)


def _jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def run_bench(a: argparse.Namespace) -> dict[str, Any]:
    """Per shape: teacher ms, student-alone ms, KD step ms (+ overhead), peak reserved, 128M streaming FPS."""
    p7 = _lab("phase7_128m_online_distill")
    g20 = _lab("g20_phase9_live_kd_bridge")
    dev = torch.device("cuda", torch.cuda.current_device())
    S, T, mbs = SHAPES[a.shape]
    rec: dict[str, Any] = {"shape": a.shape, "S": S, "T": T, "mbs": mbs, "teacher_spec": a.teacher,
                           "files_sha256": files_sha256(), "time": _now(), "gpu": torch.cuda.get_device_name(dev)}
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    torch._dynamo.utils.counters.clear()
    try:
        with p7.tf32_enabled():
            t0 = time.time()
            br = make_bridge(dev, img=S, Ts=(T,), teacher_spec=a.teacher, student_g23b=a.student_g23b,
                             teacher_ckpt=a.teacher_ckpt, teacher_rope_ref_hw=a.teacher_rope_ref_hw,
                             student_ckpt=a.student_ckpt, student_rope_ref_hw=a.student_rope_ref_hw,
                             student_hyena_base_l_cache=a.student_hyena_base_l_cache)
            rec["build_s"] = round(time.time() - t0, 1)
            rec["info"] = _jsonable(br.info)
            bat = g20.make_batch(T, mbs, S, dev, 7)
            for _ in range(a.warmup):                          # compile / optimizer graph capture / teacher graph
                timed_step(br, bat)
            # student alone (GT only)
            for _ in range(2):
                timed_step(br, bat, use_teacher=False)
            torch.cuda.reset_peak_memory_stats(dev)
            rows = [timed_step(br, bat, use_teacher=False) for _ in range(a.steps)]
            stu = {k: _med([r[k] for r in rows]) for k in ("fwd_ms", "bwd_ms", "opt_ms", "total_ms")}
            stu.update(_mem(dev))
            stu["finite"] = all(r["finite"] for r in rows)
            rec["student_only"] = stu
            # teacher alone
            for _ in range(a.warmup):
                br.teacher(bat["frames"], bat["prompt_mask"])
            torch.cuda.synchronize(dev)
            tt = []
            for _ in range(a.steps):
                e0, e1 = _E(), _E()
                e0.record()
                o = br.teacher(bat["frames"], bat["prompt_mask"])
                e1.record()
                torch.cuda.synchronize(dev)
                tt.append(e0.elapsed_time(e1))
                del o
            rec["teacher_only"] = {"ms": _med(tt), "ms_min": round(min(tt), 3), "ms_max": round(max(tt), 3),
                                   "overhead_pct_vs_student": round(100 * _med(tt) / stu["total_ms"], 2),
                                   "fp8_reasserts": int(br.teacher.fp8_reasserts),
                                   "graph_captures": int(br.teacher.graph_captures)}
            # combined KD step
            for _ in range(2):
                timed_step(br, bat)
            torch.cuda.reset_peak_memory_stats(dev)
            rows = [timed_step(br, bat) for _ in range(a.steps)]
            kd = {k: _med([r[k] for r in rows]) for k in ("teacher_ms", "fwd_ms", "bwd_ms", "opt_ms", "total_ms")}
            kd.update(_mem(dev))
            kd["finite"] = all(r["finite"] for r in rows)
            kd["overhead_pct_vs_student"] = round(100 * (kd["total_ms"] - stu["total_ms"]) / stu["total_ms"], 2)
            kd["ms_per_frame"] = round(kd["total_ms"] / (mbs * T), 3)
            rec["kd_step"] = kd
            rec["stream"] = stream_fps(br, S, T, dev, reps=a.stream_reps)
            rec["graph_breaks"] = int(sum(torch._dynamo.utils.counters["graph_break"].values()))
            rec["status"] = "ok"
            _log(f"{a.shape} student {stu['total_ms']} ms | teacher {rec['teacher_only']['ms']} ms | KD step "
                 f"{kd['total_ms']} ms (+{kd['overhead_pct_vs_student']}%) | peak res {kd['peak_reserved_gib']} GiB | "
                 f"stream eager {rec['stream']['eager_clip_fps']} / graph {rec['stream']['graph_fps']} fps "
                 f"drift {rec['stream']['drift_bytes']} B")
    except torch.OutOfMemoryError as e:
        rec["status"] = "oom"
        rec["error"] = str(e)[:400]
        rec["oom_mem"] = _mem(dev)
    return rec


def _student_fwd_bwd(br: Any, bat: dict[str, Any], t_out: dict[str, Any]) -> dict[str, Any]:
    """G20 `forward_backward` with a GIVEN teacher output (no optimizer step); returns outputs, loss, grads."""
    g20 = _lab("g20_phase9_live_kd_bridge")
    br.opt_main.zero_grad(set_to_none=True)
    br.opt_proj.zero_grad(set_to_none=True)
    br.hook_state.reset_step()
    vs = g20.build_void_spec(bat["targets"], **_masks(bat))
    crit_masks: dict[str, Any] = {"ignore_pixel_mask": vs.ignore_px}
    if vs.frame_valid is not None:
        crit_masks["valid_frame_mask"] = vs.frame_valid
    if vs.lane_w is not None:
        crit_masks["sample_weights"] = vs.lane_w
    pm = bat["prompt_mask"]
    with torch.amp.autocast("cuda", dtype=br.cfg.amp_dtype):
        s_out = br.ddp(bat["frames"], pm, vs.ignore_px[:, 0].reshape(pm.shape))
        loss_gt, _ = br.crit(
            s_out["mask_logits"], vs.targets, occ_logits=s_out.get("occ_logits"),
            aux_mask_logits=s_out.get("aux_mask_logits"), corr_aux_dict=s_out.get("corr_aux"),
            pass1_mask_logits_s4=s_out.get("pass1_mask_logits_s4"), unc_logits=s_out.get("unc_logits"),
            **({k: s_out[k] for k in ("qm_coarse_logits", "qm_coarse_logits_iter1")
                if isinstance(s_out.get(k), torch.Tensor)} if br._crit_takes_qm else {}),
            return_metrics=False, **crit_masks)
        kd_sum, kd_terms = br.kd(s_out, t_out, vs)
        loss = float(br.cfg.w_gt) * loss_gt.float() + kd_sum
    loss.backward()
    torch.cuda.synchronize()
    outs = {k: v.detach().clone() for k, v in s_out.items() if isinstance(v, torch.Tensor)}
    grads = {n: p.grad.detach().clone() for n, p in br.unit.named_parameters() if p.grad is not None}
    return {"loss": float(loss.detach()), "kd": kd_terms.detach().clone(), "outs": outs, "grads_raw": grads,
            "tap_shapes": [list(s_out["g20_feat_trunk"].shape), list(s_out["g20_feat_dec"].shape)]}


def _student_ring_state(model: nn.Module) -> dict[str, Any]:
    """Student amax rings (S15 + NVFP4) with their global host-table entries."""
    G = _lab("g23_self_kd_teacher_and_t24_t32_lab")
    nv, a3d, _gl = G._mods()
    out: dict[str, Any] = {}
    seen: set[int] = set()
    for name, mod in model.named_modules():
        for attr in ("_s15_fp8_sdpa_amax_ring", "_nvfp4_amax_ring", "_nvfp4_qkv_amax_ring",
                     "_nvfp4_salience_wq_amax_ring"):
            r = getattr(mod, attr, None)
            if isinstance(r, torch.Tensor) and id(r) not in seen:
                seen.add(id(r))
                mask = None
                if attr == "_s15_fp8_sdpa_amax_ring" and a3d is not None:
                    mask = int(a3d._S15_RING_SEEDED_MASK.get(a3d._s15_ring_key(r), 0))
                elif nv is not None and hasattr(nv, "_ring_key"):
                    mask = int(getattr(nv, "_RING_SEEDED_MASK", {}).get(nv._ring_key(r), 0))
                out[f"{name}.{attr}"] = (r.detach().clone(), mask)
    return out


def _ring_cmp(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    names = sorted(set(a) | set(b))
    changed = [n for n in names if n not in a or n not in b or not torch.equal(a[n][0], b[n][0]) or a[n][1] != b[n][1]]
    active = [n for n in names if n in a and bool(a[n][0].ne(0).any())]
    return {"n_rings": len(names), "n_active_nonzero": len(active), "changed": changed,
            "kinds": sorted({n.rsplit(".", 1)[-1] for n in names})}


def run_iso(a: argparse.Namespace) -> dict[str, Any]:
    """Isolation + parity + leak proof for the fast teacher -> 128M student bridge (module docstring)."""
    p7 = _lab("phase7_128m_online_distill")
    g20 = _lab("g20_phase9_live_kd_bridge")
    G = _lab("g23_self_kd_teacher_and_t24_t32_lab")
    from gb300_speedup_lab.walnut_h4k4_lab.g22_upstream_fork_parity import StateSnapshot

    dev = torch.device("cuda", torch.cuda.current_device())
    S, T, mbs = SHAPES[a.shape]
    mbs = min(mbs, a.iso_mbs)
    rec: dict[str, Any] = {"shape": a.shape, "S": S, "T": T, "mbs": mbs, "files_sha256": files_sha256(),
                           "time": _now(), "teacher_spec": a.teacher}
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    torch._dynamo.utils.counters.clear()
    with p7.tf32_enabled():
        br = make_bridge(dev, img=S, Ts=(T,), teacher_spec=a.teacher, student_g23b=a.student_g23b)
        rec["info"] = _jsonable(br.info)
        bat = g20.make_batch(T, mbs, S, dev, 11)
        for _ in range(2):                                     # student rings seeded, compile warm
            timed_step(br, bat)
        # (0) student rings active + unchanged across teacher calls (and teacher .eval() re-flag)
        torch.cuda.synchronize(dev)
        rs0 = _student_ring_state(br.raw_student)
        rng0 = (torch.get_rng_state(), torch.cuda.get_rng_state(dev))
        br.teacher.module.eval()                               # hostile post-build .eval()
        flags_after_eval = [o.training for o in br.teacher.fp8_attn]
        for _ in range(4):
            t_tmp = br.teacher(bat["frames"], bat["prompt_mask"])
        del t_tmp
        torch.cuda.synchronize(dev)
        rec["student_rings_across_teacher"] = _ring_cmp(rs0, _student_ring_state(br.raw_student))
        rec["rng_unchanged_by_teacher_calls"] = bool(torch.equal(rng0[0], torch.get_rng_state())
                                                     and torch.equal(rng0[1], torch.cuda.get_rng_state(dev)))
        rec["fp8_attn"] = {"n": len(br.teacher.fp8_attn), "flags_after_hostile_eval": flags_after_eval,
                           "flags_now": [o.training for o in br.teacher.fp8_attn],
                           "reasserts": int(br.teacher.fp8_reasserts)}
        rec["fp8_sdpa_kernel"] = _teacher_sdpa_kernels(br, bat, dev)
        # (1) guarded side effects of one teacher call vs raw
        tk = G.owned_ring_keys(br.teacher.module)
        sk = G.owned_ring_keys(br.raw_student)
        br.teacher.isolate = False
        g0 = G.ProcessGlobals([dev])
        br.teacher(bat["frames"], bat["prompt_mask"])
        raw = g0.diff(G.ProcessGlobals([dev]))
        br.teacher.isolate = True
        g1 = G.ProcessGlobals([dev])
        br.teacher(bat["frames"], bat["prompt_mask"])
        guarded = g1.diff(G.ProcessGlobals([dev]))
        skeys = {str(x) for x in sk}
        rec["side_effects"] = {"raw_unguarded": raw, "guarded": guarded, "teacher_ring_keys": sorted(str(k) for k in tk),
                               "n_student_ring_keys": len(sk), "n_teacher_ring_keys": len(tk),
                               "ring_keys_disjoint": not (sk & tk),
                               "student_keys_touched_raw": [k for t_ in ("s15_mask", "s15_ds", "nv_mask", "nv_seeds")
                                                            for kk in ("changed", "removed")
                                                            for k in raw[t_][kk] if k in skeys]}
        # (2) A / A' / B(teacher right before) with the SAME teacher targets
        t_ref = br.teacher(bat["frames"], bat["prompt_mask"])
        snap = StateSnapshot([br.unit], criterion=br.crit)
        A = _student_fwd_bwd(br, bat, t_ref)
        snap.restore()
        A2 = _student_fwd_bwd(br, bat, t_ref)
        snap.restore()
        t_new = br.teacher(bat["frames"], bat["prompt_mask"])
        rec["teacher_repeat_bitwise"] = all(torch.equal(t_ref[k], t_new[k]) for k in t_ref
                                            if isinstance(t_ref[k], torch.Tensor))
        B = _student_fwd_bwd(br, bat, t_ref)
        snap.restore()
        rec["ab"] = {"noise_floor_A_vs_A2": G._cmp(A, A2), "A_vs_B_teacher_first": G._cmp(A, B)}
        rec["token_grid"] = _grid_check(A, S, T)
        rec["kd_backward"] = {"ok": True, "teacher_out_is_inference": any(v.is_inference() for v in t_ref.values()
                                                                          if isinstance(v, torch.Tensor)),
                              "teacher_params_with_grad": sum(1 for p in br.teacher.module.parameters()
                                                              if p.grad is not None)}
        # (3) void-255 / NaN parity: void content must not matter (fwd bitwise, grads within floor)
        bat0 = _void_zeroed(bat)
        Z = _student_fwd_bwd(br, bat0, t_ref)
        snap.restore()
        t_nan = _teacher_nan_on_void(t_ref, bat)
        N = _student_fwd_bwd(br, bat, t_nan)
        snap.restore()
        rec["void255_parity"] = {**G._cmp(A, Z), "kd_equal": bool(torch.equal(A["kd"], Z["kd"]))}
        rec["teacher_nan_void_parity"] = {**G._cmp(A, N), "kd_equal": bool(torch.equal(A["kd"], N["kd"])),
                                          "loss_finite": math.isfinite(N["loss"])}
        rec["masked_binary_kl_nan_parity"] = _mbkl_parity(A, t_ref, t_nan, bat)
        del A, A2, B, Z, N
        # (4) VRAM drift over teacher calls
        torch.cuda.synchronize(dev)
        mems = []
        for _ in range(a.leak_iters):
            o = br.teacher(bat["frames"], bat["prompt_mask"])
            del o
            torch.cuda.synchronize(dev)
            mems.append(torch.cuda.memory_allocated(dev))
        rec["vram"] = {"iters": a.leak_iters, "drift_bytes_after_warm": int(mems[-1] - mems[2]),
                       "max_minus_min_bytes": int(max(mems) - min(mems))}
        # (5) mixed train / eval / stream steps, then the G20 inference-tensor leak scan
        rows = []
        for s in range(a.mixed_steps):
            lg = timed_step(br, g20.make_batch(T, mbs, S, dev, 300 + s, pixel_weights=(s % 2 == 1)))
            rows.append(lg["finite"])
            if s % 2 == 1:
                br.eval_student(bat["frames"][:1], bat["prompt_mask"][:1])
                br.stream_student(bat["frames"][:1], bat["prompt_mask"][:1])
        torch.cuda.synchronize(dev)
        leaks = g20.scan_inference_tensors({"teacher": br.teacher, "student_unit": br.unit, "crit": br.crit,
                                            "opt_main": br.opt_main, "opt_proj": br.opt_proj, "zclip": br.zclip})
        rec["mixed_steps"] = {"n": len(rows), "all_finite": all(rows)}
        rec["inference_tensor_leaks"] = leaks[:20]
        rec["n_leaks"] = len(leaks)
        try:
            ver: Any = _jsonable(br.verify_ddp())
        except Exception as e:  # noqa: BLE001 - recorded
            ver = f"{type(e).__name__}: {str(e)[:200]}"
        rec["ddp_static_graph"] = {"static_graph": bool(getattr(br.ddp, "static_graph", False)), "verify": ver}
        rec["graph_breaks"] = int(sum(torch._dynamo.utils.counters["graph_break"].values()))
        rec["graph_break_reasons"] = {str(k): v for k, v in
                                      list(torch._dynamo.utils.counters["graph_break"].items())[:8]}
    rec["gate"] = g24_iso_gate(rec)
    return rec


def _teacher_sdpa_kernels(br: Any, bat: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        o = br.teacher(bat["frames"], bat["prompt_mask"])
        torch.cuda.synchronize(dev)
    del o
    names = sorted({ev.key for ev in prof.key_averages() if "sdpa" in ev.key.lower() or "fmha" in ev.key.lower()})
    return {"kernels": names, "fp8_fired": any("_f8_" in n.lower() for n in names),
            "bf16_fired": any("_f16_" in n.lower() for n in names)}


def _grid_check(A: dict[str, Any], S: int, T: int) -> dict[str, Any]:
    reps = []
    try:
        for shp in A["tap_shapes"]:
            reps.append(assert_exact_tap_grid(shp, S, T))
        return {"exact": True, "taps": reps}
    except AssertionError as e:
        return {"exact": False, "reason": str(e)[:300], "taps": reps}


def _void_zeroed(bat: dict[str, Any]) -> dict[str, Any]:
    """Same batch with every void LABEL value (255 / NaN / negative) replaced by 0 (still void via the masks)."""
    b = dict(bat)
    tg = bat["targets"].clone()
    void = (~torch.isfinite(tg)) | (tg > 1.5) | (tg < -0.5)
    ign = bat["ignore_pixel_mask"].clone()
    ign = torch.where(void[:, :, 0], torch.ones_like(ign), ign)       # keep them void explicitly
    b["targets"] = torch.where(void, torch.zeros_like(tg), tg)
    b["ignore_pixel_mask"] = ign
    return b


def _void_frames(bat: dict[str, Any]) -> torch.Tensor:
    g20 = _lab("g20_phase9_live_kd_bridge")
    B, T = int(bat["targets"].shape[0]), int(bat["targets"].shape[1])
    fv = g20.frame_valid_from_unknown_void(B, T, bat.get("unknown_void_frames"), bat.get("valid_frame_mask"),
                                           bat["targets"].device)
    return fv < 0.5


def _teacher_nan_on_void(t_out: dict[str, Any], bat: dict[str, Any]) -> dict[str, Any]:
    """Teacher outputs with NaN written into every VOID frame (frame-indexed tensors only)."""
    vf = _void_frames(bat)
    out = {}
    for k, v in t_out.items():
        if isinstance(v, torch.Tensor) and v.dim() >= 2 and tuple(v.shape[:2]) == tuple(vf.shape) \
                and v.is_floating_point():
            m = vf.reshape(*vf.shape, *([1] * (v.dim() - 2)))
            out[k] = torch.where(m, torch.full_like(v, float("nan")), v)
        elif isinstance(v, list):
            out[k] = [torch.where(vf.reshape(*vf.shape, *([1] * (x.dim() - 2))), torch.full_like(x, float("nan")), x)
                      if isinstance(x, torch.Tensor) and x.dim() >= 2 and tuple(x.shape[:2]) == tuple(vf.shape)
                      else x for x in v]
        else:
            out[k] = v
    return out


def _mbkl_parity(A: dict[str, Any], t_ref: dict[str, Any], t_nan: dict[str, Any], bat: dict[str, Any]
                 ) -> dict[str, Any]:
    s = A["outs"]["mask_logits"].float().detach().clone().requires_grad_(True)
    vfm = bat["valid_frame_mask"]
    k_ref = masked_binary_kl(s, t_ref["mask_logits"], tau=2.0, valid_frame_mask=vfm)
    g_ref, = torch.autograd.grad(k_ref, s)
    s2 = s.detach().clone()
    vf = _void_frames(bat) | ~(torch.isfinite(vfm) & (vfm > 0.5))
    vmask = (~vf).float()
    s2 = torch.where(vf.reshape(*vf.shape, *([1] * (s2.dim() - 2))), torch.full_like(s2, float("nan")), s2)
    s2.requires_grad_(True)
    k_nan = masked_binary_kl(s2, t_nan["mask_logits"], tau=2.0, valid_frame_mask=vmask)
    k_nan2 = masked_binary_kl(s.detach().clone().requires_grad_(True), t_ref["mask_logits"], tau=2.0,
                              valid_frame_mask=vmask)
    g_nan, = torch.autograd.grad(k_nan, s2)
    return {"value_finite": bool(torch.isfinite(k_nan)), "grad_finite": bool(torch.isfinite(g_nan).all()),
            "value_equal_to_clean": bool(torch.equal(k_nan, k_nan2)),
            "grad_zero_on_void": bool((g_nan[vf] == 0).all()) if vf.any() else True,
            "ref_value": float(k_ref), "g_ref_finite": bool(torch.isfinite(g_ref).all())}


def g24_iso_gate(rec: dict[str, Any]) -> dict[str, Any]:
    G = _lab("g23_self_kd_teacher_and_t24_t32_lab")
    se = rec.get("side_effects", {})
    g = se.get("guarded", {})
    ab = rec.get("ab", {})
    floor = ab.get("noise_floor_A_vs_A2", {})
    tkeys = set(se.get("teacher_ring_keys", []))
    rings = rec.get("student_rings_across_teacher", {})

    def empty(d: Any, keys: Sequence[str] = ("added", "removed", "changed")) -> bool:
        return isinstance(d, dict) and not any(d.get(k) for k in keys)

    checks = {
        "guarded_no_cpu_rng_change": g.get("cpu_rng_changed") is False,
        "guarded_no_cuda_rng_change": g.get("cuda_rng_changed") == [],
        "guarded_no_nvfp4_change": g.get("nv_ctr_changed") is False and g.get("nv_rank_seeded_changed") is False
        and empty(g.get("nv_mask")) and empty(g.get("nv_seeds")),
        "guarded_no_s15_student_change": se.get("student_keys_touched_raw") == []
        and empty(g.get("s15_mask"), ("removed",)) and empty(g.get("s15_ds"), ("removed",))
        and all(set(g.get(t, {}).get(k, [])) <= tkeys for t in ("s15_mask", "s15_ds") for k in ("added", "changed")),
        "ring_keys_disjoint": se.get("ring_keys_disjoint") is True,
        "student_rings_present_and_active": rings.get("n_rings", 0) > 0 and rings.get("n_active_nonzero", 0) > 0,
        "student_rings_unchanged_across_teacher": rings.get("changed", [1]) == [],
        "rng_unchanged_by_teacher_calls": rec.get("rng_unchanged_by_teacher_calls") is True,
        "aux_scope_untouched": g.get("aux_active_changed") is False,
        "fp8_attention_reasserted_after_hostile_eval": bool(rec.get("fp8_attn", {}).get("n"))
        and all(rec.get("fp8_attn", {}).get("flags_now", [False])) and rec.get("fp8_sdpa_kernel", {}).get(
            "fp8_fired") is True,
        "ab_teacher_first_within_floor": G._within_floor(ab.get("A_vs_B_teacher_first", {}), floor)
        and rec.get("teacher_repeat_bitwise") is True,
        "kd_backward_ok": rec.get("kd_backward", {}).get("teacher_out_is_inference") is False
        and rec.get("kd_backward", {}).get("teacher_params_with_grad") == 0,
        "void255_parity": G._within_floor(rec.get("void255_parity", {}), floor)
        and rec.get("void255_parity", {}).get("kd_equal") is True,
        "teacher_nan_on_void_parity": G._within_floor(rec.get("teacher_nan_void_parity", {}), floor)
        and rec.get("teacher_nan_void_parity", {}).get("kd_equal") is True
        and rec.get("teacher_nan_void_parity", {}).get("loss_finite") is True,
        "masked_binary_kl_nan_safe": all(rec.get("masked_binary_kl_nan_parity", {}).get(k) is True
                                         for k in ("value_finite", "grad_finite", "value_equal_to_clean",
                                                   "grad_zero_on_void")),
        "vram_no_drift": rec.get("vram", {}).get("drift_bytes_after_warm") == 0,
        "no_inference_tensor_leaks": rec.get("n_leaks") == 0 and rec.get("mixed_steps", {}).get("all_finite") is True,
        "exact_stride16_token_grid": rec.get("token_grid", {}).get("exact") is True
        and rec.get("info", {}).get("u15_grid_after", {}).get("all_exact") is True,
        "ddp_static_graph": rec.get("ddp_static_graph", {}).get("static_graph") is True,
        "zero_graph_breaks": rec.get("graph_breaks") == 0,
    }
    return {"checks": checks, "n_checks": len(checks), "n_pass": sum(bool(v) for v in checks.values()),
            "pass": all(checks.values())}


# ==================================================================================================================
# CLI
# ==================================================================================================================
def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=("bench", "iso"), required=True)
    p.add_argument("--shape", choices=tuple(SHAPES), default="512:8")
    p.add_argument("--teacher", choices=tuple(FAST_TEACHERS), default="inf_mxfp8_fp8sdpa_compile")
    p.add_argument("--student-g23b", action="store_true")
    p.add_argument("--teacher-ckpt", default=None)
    p.add_argument("--teacher-rope-ref-hw", type=int, nargs=2, default=None)
    p.add_argument("--student-ckpt", default=None)
    p.add_argument("--student-rope-ref-hw", type=int, nargs=2, default=None)
    p.add_argument("--student-hyena-base-l-cache", type=int, nargs=3, default=None)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--stream-reps", type=int, default=3)
    p.add_argument("--iso-mbs", type=int, default=2)
    p.add_argument("--leak-iters", type=int, default=8)
    p.add_argument("--mixed-steps", type=int, default=6)
    p.add_argument("--key", default=None)
    p.add_argument("--out", default=str(JSON_PATH))
    a = p.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    rec = run_bench(a) if a.mode == "bench" else run_iso(a)
    key = a.key or f"{a.mode}_{a.shape.replace(':', '_')}_{a.teacher}" + ("_g23b" if a.student_g23b else "")
    merge_json(Path(a.out), key, rec)
    _log(f"wrote {key}: status={rec.get('status')} gate={rec.get('gate', {}).get('pass')}")


if __name__ == "__main__":
    main()
