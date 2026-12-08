"""G23-C: fast frozen teacher for online Born-Again Self-KD, a selective-GC drop-in, and a 1024:24 / 1024:32 speed and
VRAM lab, all on the real 400M `H4-K4` (`HHAAHHAA`) model on GB300.

Zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`. No proprietary deps. All scratch lives under
`/home/catid/gb300_runs/alf_128m/cache/tmp_g23c/`.

1. `FrozenSelfKDTeacher` (Soup A5+A6 -> Flagship v3 born-again teacher)
   * Built from a frozen state dict (`build_frozen_teacher`). It is eval(), `requires_grad_(False)`, and lives in its
     own module tree, so its NVFP4 / S15 amax rings, GMoE `last_counts`, route biases and caches are its own tensors.
   * `teacher(frames, prompt)` runs BEFORE the student forward. It is strictly outside `gmoe_aux_z_loss_scope()`: the
     active accumulator TLS is set to None for the call, and an eval + no-grad GMoE never records train counts or aux
     losses anyway. It runs inside `teacher_isolation()`, which snapshots and restores every process-global the
     forward could touch:
       - CPU and CUDA default RNG;
       - NVFP4 `_RING_SEEDED_MASK`, `_GPU_SR_SEED_BUFS`, `_SR_STEP_COUNTER` and `_SR_RANK_SEEDED`;
       - S15 `_S15_RING_SEEDED_MASK` and `_S15_DS_RINGS` for keys the student owns. Teacher-owned keys stay, so the
         teacher keeps its own delayed scaling; G22-B2's lesson.
     `teacher.last_isolation["raw"]` reports what the forward changed before the restore. The GPU proof (`run_iso`):
       - the student's S15 rings are active (seeded, non-zero) and bit-identical across teacher calls;
       - student forward outputs and loss are bitwise identical with and without a preceding teacher call;
       - grads match within the measured fwd+bwd nondeterminism floor (the upstream backward is not bitwise
         deterministic run-to-run: A vs A' already differs).
   * Outputs are cloned OUTSIDE inference mode into normal, detached tensors, so a student KD loss can save them for
     backward ("Inference tensors cannot be saved for backward" cannot happen).
   * Speed ladder (`TEACHER_SPECS`):
       - `eager_bf16`: no_grad, no FP8, no compile. This is the reference.
       - `inf_bf16`: inference_mode. Both FP8-SDPA dispatches require `module.training` and a static training-L, so
         an eval() teacher uses BF16 cuDNN SDPA.
       - `+mxfp8`: MXFP8 trunk with `fp8_eval=True`. The forward kernels pad M in-kernel, so the M % 32 misalignment
         at 1024 mbs=2 does not apply to a forward-only teacher. Only the wgrad quantisation along M needs it.
       - `+compile`: the lossless stack + `apply_regional_compile(fullgraph=True)`.
       - `+cg`: one static-input CUDA graph per input shape over the whole teacher forward. If capture fails, the
         reason is recorded and the teacher runs eagerly.
       - `fp8sdpa_eval` (opt-in): see `TeacherSpec.fp8_sdpa_eval`.
       - `fuse_ga`: one teacher call over all `ga` micro-batches (mbs*ga clips).
   * `self_kd_binary_kl`: per-pixel binary KL(teacher || student) at temperature tau, computed as
     BCE(s, p_t) - BCE(t, p_t), valid-frame masked and tau^2-scaled. It is exactly 0 when the logits are equal.

2. `install_selective_gc(model, mode)`, a reversible drop-in, `mode in {none, stem_decoder, trunk, full}`:
   * `trunk`: sets upstream's own `config.grad_checkpoint`, i.e. CorrHyena4DV3 `_run_block` ->
     `_grad_ckpt_nvfp4_safe`. That is per-block non-reentrant checkpointing that already replays NVFP4 rings and SR
     state.
   * `stem_decoder`: checkpoints `stem`, `patch_embed` and `decoder` with
     `torch.utils.checkpoint.checkpoint(use_reentrant=False, preserve_rng_state=True)`. It is active only when
     `module.training and torch.is_grad_enabled()`; eval / teacher / no-grad call the original directly.
       - A region already compiled by regional compile (`mod.compile()`) is wrapped AROUND its compiled call
         (`_compiled_call_impl`), so the compiled graph is the gc=0 graph and forward outputs are bitwise equal.
       - An uncompiled region gets its instance `forward` wrapped.
       - State-dict keys are unchanged. Install after regional compile and before DDP.
   * `full` = both. `uninstall()` restores the exact original forwards (identity) and the config flag.

3. Bench (`--mode bench`): one (S, T, mbs, ga, gc, precision) config per process. Records fwd / bwd / opt / total
   ms (CUDA events, median), peak alloc and reserved, fit flags vs GB300 (measured device total) and B300 (275 GB),
   and the 6·N_active·tokens dense TF/s per GPU. OOM is caught and recorded.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
ALF = Path("/home/catid/gb300_runs/alf_128m")
CACHE = ALF / "cache" / "tmp_g23c"
RUNS = ALF / "walnut_h4k4_runs"
JSON_PATH = RUNS / "g23c_self_kd_teacher_t24_t32_gb300_bench.json"
OWNED = ("gb300_speedup_lab/walnut_h4k4_lab/g23_self_kd_teacher_and_t24_t32_lab.py",
         "gb300_speedup_lab/walnut_h4k4_lab/tests/test_g23_self_kd_teacher_and_t24_t32_lab.py")

H4K4_ACTIVE_PARAMS = 398.24e6
B300_USABLE_BYTES = 275e9
PATCH = 16
N_PREFIX = 8
GC_MODES = ("none", "stem_decoder", "trunk", "full")
STEM_REGIONS = ("stem", "patch_embed")
DECODER_REGIONS = ("decoder",)


# ==================================================================================================================
# Shapes
# ==================================================================================================================
def l_tokens(S: int, T: int, *, patch: int = PATCH, n_prefix: int = N_PREFIX) -> int:
    hp = int(S) // int(patch)
    return int(T) * hp * hp + int(n_prefix)


def m_tokens(S: int, T: int, mbs: int, **kw: Any) -> int:
    return int(mbs) * l_tokens(S, T, **kw)


def m_align_report(S: int, T: int, mbs: int) -> dict[str, int]:
    m = m_tokens(S, T, mbs)
    return {"S": int(S), "T": int(T), "mbs": int(mbs), "L": l_tokens(S, T), "M": m, "M_mod32": m % 32,
            "M_mod128": m % 128}


def dense_tflops_per_step(S: int, T: int, mbs: int, ga: int, active_params: float = H4K4_ACTIVE_PARAMS) -> float:
    """6 * N_active * tokens per optimizer step (dense-linear MFU convention; attention / FFT / conv excluded)."""
    return 6.0 * float(active_params) * float(m_tokens(S, T, mbs)) * int(ga) / 1e12


# ==================================================================================================================
# Selective gradient checkpointing (reversible drop-in)
# ==================================================================================================================
_GC_TAG = "_g23c_gc_orig_forward"


def _raw(model: nn.Module) -> nn.Module:
    m = model
    while True:
        if hasattr(m, "module") and isinstance(getattr(m, "module"), nn.Module):
            m = m.module
        elif hasattr(m, "_orig_mod") and isinstance(getattr(m, "_orig_mod"), nn.Module):
            m = m._orig_mod
        else:
            return m


def _gc_region_names(mode: str) -> tuple[tuple[str, ...], bool]:
    if mode not in GC_MODES:
        raise ValueError(f"unknown gc mode {mode!r}; expected one of {GC_MODES}")
    wrap = (STEM_REGIONS + DECODER_REGIONS) if mode in ("stem_decoder", "full") else ()
    return wrap, mode in ("trunk", "full")


def _make_ckpt_forward(mod: nn.Module, orig: Callable[..., Any]) -> Callable[..., Any]:
    from torch.utils.checkpoint import checkpoint

    def forward(*args: Any, **kwargs: Any) -> Any:
        if mod.training and torch.is_grad_enabled():
            return checkpoint(orig, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
        return orig(*args, **kwargs)

    forward.__dict__[_GC_TAG] = orig
    forward.__wrapped__ = orig  # type: ignore[attr-defined]
    return forward


@dataclass
class SelectiveGCHandle:
    model: nn.Module
    mode: str
    # (module, region name, patched attribute, had an instance attribute before, original callable)
    wrapped: list[tuple[nn.Module, str, str, bool, Any]] = field(default_factory=list)
    cfg_obj: Any = None
    cfg_prev: bool | None = None
    active: bool = True

    def report(self) -> dict[str, Any]:
        return {"mode": self.mode, "wrapped": [n for _, n, _, _, _ in self.wrapped],
                "wrapped_attr": {n: a for _, n, a, _, _ in self.wrapped},
                "trunk_flag": None if self.cfg_obj is None else bool(getattr(self.cfg_obj, "grad_checkpoint")),
                "active": self.active}

    def uninstall(self) -> dict[str, Any]:
        if not self.active:
            return {"uninstalled": False}
        for mod, n, attr, _had, _orig in self.wrapped:      # validate first: never half-uninstall
            cur = mod.__dict__.get(attr)
            if cur is None or getattr(cur, "__dict__", {}).get(_GC_TAG) is None:
                raise RuntimeError(f"selective-gc: {attr} of {n} was re-wrapped by someone else; refusing to clobber")
        for mod, _n, attr, had_inst, orig in reversed(self.wrapped):
            if had_inst:
                mod.__dict__[attr] = orig
            else:
                del mod.__dict__[attr]
        if self.cfg_obj is not None:
            object.__setattr__(self.cfg_obj, "grad_checkpoint", self.cfg_prev)
        raw = _raw(self.model)
        if raw.__dict__.get("_g23c_gc_handle") is self:
            del raw.__dict__["_g23c_gc_handle"]
        self.active = False
        rep = self.report()
        rep["uninstalled"] = True
        return rep


def install_selective_gc(model: nn.Module, mode: str) -> SelectiveGCHandle:
    """Install selective gradient checkpointing (see module docstring). A region already compiled with
    `mod.compile()` (regional compile) is checkpointed AROUND its compiled call (`_compiled_call_impl`), so the
    compiled graph is byte-identical to the gc=0 one (install after regional compile); an uncompiled region gets its
    instance `forward` wrapped. Double install raises; `mode='none'` installs nothing (inert handle)."""
    wrap, trunk = _gc_region_names(mode)
    raw = _raw(model)
    prev_h = raw.__dict__.get("_g23c_gc_handle")
    if prev_h is not None and prev_h.active:
        raise RuntimeError(f"selective-gc already installed (mode={prev_h.mode}); uninstall it first")
    h = SelectiveGCHandle(model=model, mode=mode)
    try:
        for name in wrap:
            mod = getattr(raw, name, None)
            if not isinstance(mod, nn.Module):
                continue
            attr = "_compiled_call_impl" if callable(mod.__dict__.get("_compiled_call_impl")) else "forward"
            cur = mod.__dict__.get(attr)
            if cur is not None and getattr(cur, "__dict__", {}).get(_GC_TAG) is not None:
                raise RuntimeError(f"selective-gc already installed on {name}")
            had_inst = cur is not None
            orig = cur if had_inst else mod.forward
            mod.__dict__[attr] = _make_ckpt_forward(mod, orig)
            h.wrapped.append((mod, name, attr, had_inst, orig))
        if trunk:
            cfg = getattr(raw, "config", None)
            if cfg is None or not hasattr(cfg, "grad_checkpoint"):
                raise RuntimeError("selective-gc trunk mode needs model.config.grad_checkpoint (CorrHyena4DV3)")
            h.cfg_obj, h.cfg_prev = cfg, bool(cfg.grad_checkpoint)
            object.__setattr__(cfg, "grad_checkpoint", True)
    except Exception:
        h.uninstall()
        raise
    if mode != "none":
        raw.__dict__["_g23c_gc_handle"] = h
    return h


# ==================================================================================================================
# Teacher isolation (process globals)
# ==================================================================================================================
def _mods() -> tuple[Any, Any, Any]:
    nv = a3d = gl = None
    try:
        from second_opt.vos import nvfp4_mlp as nv  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - optional
        nv = None
    try:
        from second_opt.vos import attention_3d as a3d  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        a3d = None
    try:
        from second_opt.vos.gmoe import layers as gl  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        gl = None
    return nv, a3d, gl


class ProcessGlobals:
    """Snapshot of every process-global a forward can touch (see module docstring). `restore(keep=...)` restores in
    place; S15 / NVFP4 entries whose key is in `keep` (teacher-owned rings) are left as the forward set them."""

    def __init__(self, devices: Sequence[torch.device] = ()) -> None:
        self.nv, self.a3d, self.gl = _mods()
        self.cpu_rng = torch.get_rng_state()
        self.devs = [d for d in devices if d.type == "cuda"]
        self.cuda_rng = {d.index: torch.cuda.get_rng_state(d) for d in self.devs}
        nv, a3d = self.nv, self.a3d
        self.nv_mask = dict(getattr(nv, "_RING_SEEDED_MASK", {}) or {}) if nv else {}
        self.nv_seeds = {k: v.clone() for k, v in (getattr(nv, "_GPU_SR_SEED_BUFS", {}) or {}).items()} if nv else {}
        self.nv_ctr = getattr(nv, "_SR_STEP_COUNTER", None) if nv else None
        self.nv_rank_seeded = copy.copy(getattr(nv, "_SR_RANK_SEEDED", None)) if nv else None
        self.s15_mask = dict(getattr(a3d, "_S15_RING_SEEDED_MASK", {}) or {}) if a3d else {}
        self.s15_ds = {k: v.clone() for k, v in (getattr(a3d, "_S15_DS_RINGS", {}) or {}).items()} if a3d else {}
        self.aux_active = getattr(getattr(self.gl, "_AUX_TLS", None), "active", None) if self.gl else None

    # -- diff -------------------------------------------------------------------------------------------------------
    def diff(self, other: "ProcessGlobals") -> dict[str, Any]:
        def dict_diff(a: dict, b: dict, tensors: bool) -> dict[str, list[str]]:
            added = [str(k) for k in b if k not in a]
            removed = [str(k) for k in a if k not in b]
            changed = []
            for k in a:
                if k in b:
                    same = torch.equal(a[k], b[k]) if tensors else a[k] == b[k]
                    if not same:
                        changed.append(str(k))
            return {"added": added, "removed": removed, "changed": changed}

        out = {
            "cpu_rng_changed": not torch.equal(self.cpu_rng, other.cpu_rng),
            "cuda_rng_changed": [i for i in self.cuda_rng if i in other.cuda_rng
                                 and not torch.equal(self.cuda_rng[i], other.cuda_rng[i])],
            "nv_mask": dict_diff(self.nv_mask, other.nv_mask, False),
            "nv_seeds": dict_diff(self.nv_seeds, other.nv_seeds, True),
            "nv_ctr_changed": self.nv_ctr != other.nv_ctr,
            "nv_rank_seeded_changed": self.nv_rank_seeded != other.nv_rank_seeded,
            "s15_mask": dict_diff(self.s15_mask, other.s15_mask, False),
            "s15_ds": dict_diff(self.s15_ds, other.s15_ds, True),
            "aux_active_changed": self.aux_active is not other.aux_active,
        }
        return out

    # -- restore ----------------------------------------------------------------------------------------------------
    def restore(self, *, keep: set[Any] = frozenset()) -> None:  # type: ignore[assignment]
        """Keys in `keep` (teacher-owned rings) are never touched. Every other key is restored to the snapshot
        (tensor identity kept: in-place copy, inside inference mode when the live tensor is an inference tensor);
        keys first created during the call are dropped (the next user re-creates a fresh one)."""
        torch.set_rng_state(self.cpu_rng)
        for i, st in self.cuda_rng.items():
            torch.cuda.set_rng_state(st, torch.device("cuda", i))
        nv, a3d = self.nv, self.a3d

        def restore_scalar_dict(m: Any, snap: dict) -> None:
            if not isinstance(m, dict):
                return
            for k in list(m.keys()):
                if k in keep:
                    continue
                if k in snap:
                    m[k] = snap[k]
                else:
                    m.pop(k, None)
            for k, v in snap.items():
                if k not in keep and k not in m:
                    m[k] = v

        def restore_tensor_dict(m: Any, snap: dict) -> None:
            if not isinstance(m, dict):
                return
            for k in list(m.keys()):
                if k in keep:
                    continue
                if k in snap:
                    _inplace_copy(m[k], snap[k])
                else:
                    m.pop(k, None)
            for k, v in snap.items():
                if k not in keep and k not in m:
                    m[k] = v.clone()

        if nv is not None:
            restore_scalar_dict(getattr(nv, "_RING_SEEDED_MASK", None), self.nv_mask)
            restore_tensor_dict(getattr(nv, "_GPU_SR_SEED_BUFS", None), self.nv_seeds)
            if self.nv_ctr is not None:
                nv._SR_STEP_COUNTER = self.nv_ctr
            if hasattr(nv, "_SR_RANK_SEEDED"):
                cur = getattr(nv, "_SR_RANK_SEEDED")
                if isinstance(cur, (dict, set)) and isinstance(self.nv_rank_seeded, type(cur)):
                    cur.clear()
                    cur.update(self.nv_rank_seeded)       # type: ignore[arg-type]
                else:
                    nv._SR_RANK_SEEDED = copy.copy(self.nv_rank_seeded)
        if a3d is not None:
            restore_scalar_dict(getattr(a3d, "_S15_RING_SEEDED_MASK", None), self.s15_mask)
            restore_tensor_dict(getattr(a3d, "_S15_DS_RINGS", None), self.s15_ds)
        if self.gl is not None and hasattr(self.gl, "_AUX_TLS"):
            self.gl._AUX_TLS.active = self.aux_active


def _inplace_copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    with torch.inference_mode(dst.is_inference()), torch.no_grad():
        dst.copy_(src)


def owned_ring_keys(model: nn.Module) -> set[Any]:
    """S15 / NVFP4 global-table keys of every amax ring held by `model` (teacher-owned: kept across the guard)."""
    nv, a3d, _gl = _mods()
    keys: set[Any] = set()
    for mod in model.modules():
        for attr in ("_s15_fp8_sdpa_amax_ring", "_nvfp4_amax_ring", "_nvfp4_qkv_amax_ring",
                     "_nvfp4_salience_wq_amax_ring"):
            r = getattr(mod, attr, None)
            if isinstance(r, torch.Tensor):
                if a3d is not None and hasattr(a3d, "_s15_ring_key"):
                    keys.add(a3d._s15_ring_key(r))
                if nv is not None and hasattr(nv, "_ring_key"):
                    with contextlib.suppress(Exception):
                        keys.add(nv._ring_key(r))
    return keys


@contextlib.contextmanager
def teacher_isolation(teacher: nn.Module, devices: Sequence[torch.device], *, restore: bool = True,
                      report: dict[str, Any] | None = None) -> Iterator[None]:
    """Run a teacher forward with zero process-global side effects (see module docstring)."""
    _nv, _a3d, gl = _mods()
    snap = ProcessGlobals(devices)
    prev_active = getattr(getattr(gl, "_AUX_TLS", None), "active", None) if gl is not None else None
    if gl is not None and hasattr(gl, "_AUX_TLS"):
        gl._AUX_TLS.active = None                      # strictly outside gmoe_aux_z_loss_scope()
    try:
        yield
    finally:
        if gl is not None and hasattr(gl, "_AUX_TLS"):
            gl._AUX_TLS.active = prev_active
        if report is not None:
            report["raw"] = snap.diff(ProcessGlobals(devices))
        if restore:
            snap.restore(keep=owned_ring_keys(teacher))


def student_s15_state(model: nn.Module) -> dict[str, Any]:
    """Every S15 amax ring the model holds: (ring clone, host seeded mask, dS side-table clone) by canonical name."""
    _nv, a3d, _gl = _mods()
    out: dict[str, Any] = {}
    if a3d is None:
        return out
    for name, mod in _raw(model).named_modules():
        r = getattr(mod, "_s15_fp8_sdpa_amax_ring", None)
        if isinstance(r, torch.Tensor):
            k = a3d._s15_ring_key(r)
            ds = a3d._S15_DS_RINGS.get(k)
            out[name] = (r.detach().clone(), int(a3d._S15_RING_SEEDED_MASK.get(k, 0)),
                         None if ds is None else ds.detach().clone())
    return out


def s15_state_compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    names = sorted(set(a) | set(b))
    changed = [n for n in names if n not in a or n not in b or not torch.equal(a[n][0], b[n][0])
               or a[n][1] != b[n][1] or (a[n][2] is None) != (b[n][2] is None)
               or (a[n][2] is not None and not torch.equal(a[n][2], b[n][2]))]
    active = [n for n in names if n in a and a[n][1] != 0 and bool(a[n][0].ne(0).any())]
    return {"n_rings": len(names), "n_active_seeded_nonzero": len(active), "changed": changed}


def s15_detail_compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Per-ring S15 comparison split by who writes it: the host seeded mask and the forward sites (rows Q, K, V of
    the `[4, 6]` ring: history + cur/next amax) are written by the forward, the dO row and the dS side table by the
    backward (whose amax inherits the backward's run-to-run nondeterminism). A double rotation / double update in a
    checkpoint recompute shifts the forward rows, so they must be bitwise equal."""
    names = sorted(set(a) | set(b))
    out = {"n_rings": len(names), "missing": [n for n in names if n not in a or n not in b],
           "mask_diff": [], "fwd_rows_diff": [], "bwd_row_diff": [], "ds_diff": []}
    for n in names:
        if n not in a or n not in b:
            continue
        (ra, ma, da), (rb, mb, db) = a[n], b[n]
        if ma != mb:
            out["mask_diff"].append(n)
        if not torch.equal(ra[:3], rb[:3]):
            out["fwd_rows_diff"].append(n)
        if not torch.equal(ra[3:], rb[3:]):
            out["bwd_row_diff"].append(n)
        if (da is None) != (db is None) or (da is not None and not torch.equal(da, db)):
            out["ds_diff"].append(n)
    return out


def fp8_sdpa_static_l_report(model: nn.Module, L: int) -> dict[str, Any]:
    """Whether the (training-only) FP8-SDPA dispatch can fire at token length L: static-L sets on the modules."""
    from second_opt.vos.attention_3d import STATIC_FP8_SDPA_TRAIN_LS

    n = hit = 0
    for mod in _raw(model).modules():
        ls = getattr(mod, "_s15_static_ls", None)
        if ls is None and hasattr(mod, "_s15_fp8_sdpa_amax_ring"):
            ls = STATIC_FP8_SDPA_TRAIN_LS
        if ls is not None:
            n += 1
            hit += int(int(L) in ls)
    return {"L": int(L), "n_s15_modules": n, "n_modules_L_in_static_set": hit,
            "upstream_static_ls_hit": int(L) in STATIC_FP8_SDPA_TRAIN_LS}


# ==================================================================================================================
# Frozen teacher
# ==================================================================================================================
@dataclass(frozen=True)
class TeacherSpec:
    name: str
    inference_mode: bool = True
    fp8_sdpa: bool = True
    mxfp8: bool = False
    lossless_stack: bool = False
    compile: bool = False
    cuda_graph: bool = False
    # opt-in: lab FA3D S15 FP8-SDPA in the eval() teacher. Only the `FlashAttention3D` modules are flagged
    # `training=True` (their sole `self.training` use is the S15 dispatch gate; children stay eval), and the teacher's
    # static-L set is extended by its own L. Under no_grad the S15 ring is read-only (exact amax every call), so no
    # ring state is ever written. Forward parity vs the eager BF16 teacher is measured in `run_teacher`.
    fp8_sdpa_eval: bool = False


TEACHER_SPECS: dict[str, TeacherSpec] = {
    # NOTE: no teacher spec patches FP8-SDPA. Both FP8-SDPA dispatches (attention_3d S15 / lab fa3d) are gated on
    # `module.training` and on a static training-L set (1024^2 L = 32776/65544/98312/131080 are not in it), so an
    # eval() teacher always runs BF16 cuDNN SDPA. The student's S15 rings are still proven untouched (`run_iso`).
    "eager_bf16": TeacherSpec("eager_bf16", inference_mode=False, fp8_sdpa=False),
    "inf_bf16": TeacherSpec("inf_bf16", fp8_sdpa=False),
    "inf_mxfp8": TeacherSpec("inf_mxfp8", fp8_sdpa=False, mxfp8=True),
    "inf_bf16_compile": TeacherSpec("inf_bf16_compile", fp8_sdpa=False, lossless_stack=True, compile=True),
    "inf_mxfp8_compile": TeacherSpec("inf_mxfp8_compile", fp8_sdpa=False, mxfp8=True, lossless_stack=True,
                                     compile=True),
    "inf_mxfp8_compile_cg": TeacherSpec("inf_mxfp8_compile_cg", fp8_sdpa=False, mxfp8=True, lossless_stack=True,
                                        compile=True, cuda_graph=True),
    "inf_bf16_fp8sdpa_eval_compile_cg": TeacherSpec("inf_bf16_fp8sdpa_eval_compile_cg", fp8_sdpa=False,
                                                    lossless_stack=True, compile=True, cuda_graph=True,
                                                    fp8_sdpa_eval=True),
    "inf_mxfp8_fp8sdpa_eval_compile_cg": TeacherSpec("inf_mxfp8_fp8sdpa_eval_compile_cg", fp8_sdpa=False, mxfp8=True,
                                                     lossless_stack=True, compile=True, cuda_graph=True,
                                                     fp8_sdpa_eval=True),
}

TEACHER_OUTPUT_KEYS = ("mask_logits", "occ_logits")


class FrozenSelfKDTeacher:
    """Frozen born-again teacher. `__call__(frames, prompt)` -> {key: normal detached tensor}."""

    def __init__(self, model: nn.Module, spec: TeacherSpec, *, device: torch.device,
                 output_keys: Sequence[str] = TEACHER_OUTPUT_KEYS, isolate: bool = True) -> None:
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.spec, self.dev, self.keys, self.isolate = spec, device, tuple(output_keys), isolate
        # one static-input CUDA graph per input shape: shape -> (graph, (frames, prompt), outputs)
        self.graphs: dict[tuple[tuple[int, ...], tuple[int, ...]],
                          tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, torch.Tensor], dict[str, torch.Tensor]]] = {}
        self.graph_error: str | None = None
        self.graph_pool: Any = None                      # ONE memory pool shared by every captured shape
        self.calls = 0
        self.graph_replays = 0
        self.last_isolation: dict[str, Any] = {}

    @property
    def graph(self) -> torch.cuda.CUDAGraph | None:
        return next(iter(self.graphs.values()))[0] if self.graphs else None

    # -- raw forward --------------------------------------------------------------------------------------------
    def _ctx(self) -> contextlib.ExitStack:
        st = contextlib.ExitStack()
        st.enter_context(torch.inference_mode() if self.spec.inference_mode else torch.no_grad())
        st.enter_context(torch.amp.autocast("cuda", dtype=torch.bfloat16))
        return st

    def _forward(self, frames: torch.Tensor, prompt: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.model(frames, prompt)
        if isinstance(out, torch.Tensor):
            out = {"mask_logits": out}
        return {k: out[k] for k in self.keys if isinstance(out.get(k), torch.Tensor)}

    def _capture(self, frames: torch.Tensor, prompt: torch.Tensor) -> None:
        sf, sp = frames.clone(), prompt.clone()
        s = torch.cuda.Stream(self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                with self._ctx():
                    self._forward(sf, sp)
        torch.cuda.current_stream(self.dev).wait_stream(s)
        torch.cuda.synchronize(self.dev)
        g = torch.cuda.CUDAGraph()
        if self.graph_pool is None:
            self.graph_pool = torch.cuda.graph_pool_handle()
        # sharing is safe: replays are sequential and each replay's outputs are cloned before the next call
        with self._ctx(), torch.cuda.graph(g, pool=self.graph_pool):
            so = self._forward(sf, sp)
        self.graphs[(tuple(frames.shape), tuple(prompt.shape))] = (g, (sf, sp), so)

    def __call__(self, frames: torch.Tensor, prompt: torch.Tensor) -> dict[str, torch.Tensor]:
        rep: dict[str, Any] = {}
        iso = teacher_isolation(self.model, [self.dev], restore=self.isolate, report=rep) if self.isolate \
            else contextlib.nullcontext()
        key = (tuple(frames.shape), tuple(prompt.shape))
        with iso:
            if self.spec.cuda_graph and key not in self.graphs and self.graph_error is None:
                try:
                    self._capture(frames, prompt)
                except Exception as e:  # noqa: BLE001 - recorded, eager fallback
                    self.graph_error = f"{type(e).__name__}: {str(e)[:300]}"
                    torch.cuda.synchronize(self.dev)
            entry = self.graphs.get(key)
            if entry is not None:
                g, (sf, sp), so = entry
                sf.copy_(frames)
                sp.copy_(prompt)
                g.replay()
                raw_out = so
                self.graph_replays += 1
            else:
                with self._ctx():
                    raw_out = self._forward(frames, prompt)
        self.last_isolation = rep
        self.calls += 1
        # clone OUTSIDE inference mode: normal tensors a student loss may save for backward
        with torch.inference_mode(False), torch.no_grad():
            return {k: v.detach().clone() for k, v in raw_out.items()}


def self_kd_binary_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, *, tau: float = 1.0,
                      valid_frame_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Per-pixel binary KL(teacher || student) at temperature tau, valid-frame masked mean, tau^2 scaled.
    KL = BCE(s/tau, p_t) - BCE(t/tau, p_t); exactly 0 when the logits are equal."""
    if teacher_logits.requires_grad:
        raise ValueError("teacher logits must be detached")
    if not (isinstance(tau, (int, float)) and math.isfinite(float(tau)) and float(tau) > 0.0):
        raise ValueError(f"tau must be a finite positive number, got {tau!r}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"shape mismatch {tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)}")
    if student_logits.numel() == 0:
        return student_logits.float().sum() * 0.0          # differentiable zero
    s = student_logits.float() / float(tau)
    # every teacher-derived tensor is materialised outside inference mode (normal tensors, savable for backward)
    with torch.inference_mode(False):
        t = teacher_logits.detach().to(device=s.device, dtype=torch.float32, copy=True) / float(tau)
        p_t = torch.sigmoid(t)
    kl = F.binary_cross_entropy_with_logits(s, p_t, reduction="none") \
        - F.binary_cross_entropy_with_logits(t, p_t, reduction="none")
    B, T = kl.shape[0], kl.shape[1]
    per_frame = kl.reshape(B, T, -1).mean(-1)
    if valid_frame_mask is not None:
        with torch.inference_mode(False):
            w = valid_frame_mask.detach().to(device=per_frame.device, dtype=per_frame.dtype, copy=True).reshape(B, T)
        val = (per_frame * w).sum() / w.sum().clamp_min(1.0)
    else:
        val = per_frame.mean()
    return val * float(tau) ** 2


# ==================================================================================================================
# Model / trainer builders (GPU)
# ==================================================================================================================
@dataclass(frozen=True)
class Precision:
    name: str
    mxfp8: bool = False
    nvfp4_mlp: bool = False
    nvfp4_qkv: bool = False
    fp8_sdpa: bool = True


PRECISIONS = {
    "bf16_fp8sdpa": Precision("bf16_fp8sdpa"),
    "mxfp8_fp8sdpa": Precision("mxfp8_fp8sdpa", mxfp8=True),
}


def _set_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def build_raw_h4k4(S: int, T: int, dev: torch.device, *, seed: int = 0) -> nn.Module:
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import WalnutH4K4Config, build_walnut_h4k4_model
    from second_opt.vos.gmoe import layers as _gl

    T13._install_walnut_gmoe_semantics()                  # Patch-GMoE-StabV2 emulation (as G21-B Trainer4)
    torch.manual_seed(seed)
    model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=int(S), t_len=int(T)), device=dev,
                                    extra_kwargs={"layer_pattern": tuple("HHAAHHAA"), "fov_norm_rope": True})
    for m in model.modules():
        if isinstance(m, _gl.VideoGroupedMoE):
            m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = \
                True, 1.0, 3.5, False
        if isinstance(m, _gl.RoutedExperts):
            m.use_gluon_fc2_combine_tma = True
    return model


def apply_precision_and_stack(model: nn.Module, prec: Precision, *, optimizer: Any = None, compile_regions: bool,
                              lossless_stack: bool = True, fp8_eval: bool = False, g1: bool = True) -> dict[str, Any]:
    """Pure-BF16 (+FP8-SDPA) or MXFP8 precision + the lossless dense-trunk stack + G1 fusions + regional compile."""
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1m
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        apply_walnut_h4k4_dense_trunk_stack,
    )

    rep: dict[str, Any] = {"precision": asdict(prec)}
    if prec.mxfp8 and fp8_eval:
        from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8

        rep["mxfp8_eval"] = str(convert_vos_trunk_to_fp8(
            model, FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=256, grad_dtype="e4m3fn",
                             fp8_eval=True)))[:300]
    if lossless_stack:
        cfg = H4K4DenseTrunkStackConfig(
            enable_mxfp8_trunk=bool(prec.mxfp8 and not fp8_eval), enable_nvfp4_mlp_dense=prec.nvfp4_mlp,
            enable_nvfp4_qkv=prec.nvfp4_qkv, enable_fa3d_fp8_sdpa=prec.fp8_sdpa, enable_regional_compile=False,
            enable_vos_loss_gen9_v2=False, enable_opt_wave6=optimizer is not None)
        rep["stack"] = str(apply_walnut_h4k4_dense_trunk_stack(model, cfg, criterion=None, optimizer=optimizer,
                                                               zclip=None))[:600]
        if g1:
            rep["g1"] = str(g1m.patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True,
                                                              save_qkv_spatial=True,
                                                              enable_seam2_nvfp4_rht=bool(prec.nvfp4_qkv)))[:300]
    elif prec.fp8_sdpa:
        from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa

        rep["fa3d_fp8_sdpa"] = str(patch_fa3d_fused_fp8_sdpa(model))[:300]
    if compile_regions:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

        apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True,
                               compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        rep["regional_compile"] = True
    return rep


def build_frozen_teacher(S: int, T: int, state_dict: dict[str, torch.Tensor], spec: TeacherSpec,
                         dev: torch.device, *, isolate: bool = True) -> tuple[FrozenSelfKDTeacher, dict[str, Any]]:
    """Build the frozen teacher. Construction runs under `torch.random.fork_rng` so the student's CPU / CUDA RNG
    streams are untouched (the builder seeds for its throwaway init; the weights then come from `state_dict`)."""
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        model = build_raw_h4k4(S, T, dev, seed=1234)
        load = model.load_state_dict(state_dict, strict=True)
        rep: dict[str, Any] = {"spec": asdict(spec), "load": str(load)[:120]}
        prec = Precision("teacher", mxfp8=spec.mxfp8, fp8_sdpa=spec.fp8_sdpa)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if spec.mxfp8 or spec.fp8_sdpa or spec.lossless_stack or spec.compile:
            rep["stack"] = apply_precision_and_stack(model, prec, optimizer=None, compile_regions=spec.compile,
                                                     lossless_stack=spec.lossless_stack, fp8_eval=True)
        teacher = FrozenSelfKDTeacher(model, spec, device=dev, isolate=isolate)
        if spec.fp8_sdpa_eval:
            rep["fp8_sdpa_eval"] = enable_teacher_fp8_sdpa_eval(model, S, T)
    return teacher, rep


def asym_kv_len(S: int, T: int, stride: int, *, patch: int = PATCH, n_prefix: int = N_PREFIX) -> int:
    """`FlashAttention3D(asym_kv_pool=True)` key length: prefix + full frame 0 + (T-1) stride-pooled frames."""
    hp = int(S) // int(patch)
    return int(n_prefix) + hp * hp + (int(T) - 1) * (hp // int(stride)) ** 2


def enable_teacher_fp8_sdpa_eval(model: nn.Module, S: int, T: int) -> dict[str, Any]:
    """See `TeacherSpec.fp8_sdpa_eval`. Patch FA3D S15 with the teacher's own (L_q, L_kv) added to BOTH static sets,
    then flag ONLY the `FlashAttention3D` modules `training=True` (non-recursive, each unwrapped module once)."""
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
        S15_STATIC_KV_LS,
        S15_STATIC_TRAIN_LS,
        patch_fa3d_fused_fp8_sdpa,
    )
    from second_opt.vos.attention_3d import FlashAttention3D

    L = l_tokens(S, T)
    mods: list[nn.Module] = []
    seen: set[int] = set()
    for m in _raw(model).modules():
        o = m
        while hasattr(o, "_orig_mod"):
            o = o._orig_mod
        if isinstance(o, FlashAttention3D) and id(o) not in seen:
            seen.add(id(o))
            mods.append(o)
    kv = sorted({asym_kv_len(S, T, int(getattr(o, "asym_kv_stride", 2) or 2)) for o in mods
                 if getattr(o, "asym_kv_pool", False)})
    rep = patch_fa3d_fused_fp8_sdpa(model, static_train_ls=frozenset(S15_STATIC_TRAIN_LS) | {int(L)},
                                    static_kv_ls=frozenset(S15_STATIC_KV_LS) | set(kv))
    for o in mods:
        o.training = True
    return {"patch": str(rep)[:200], "n_attention_modules_flagged": len(mods), "L_q": int(L), "L_kv": kv}


class Student:
    """Lean ws=1 student trainer (train_vos per-step order without DDP): model + `hyb_norokls_normuon_v3` + ZClip +
    VOSLossQ4Gen20D + GMoE packed counts / route-bias update."""

    def __init__(self, S: int, T: int, dev: torch.device, *, precision: Precision, compile_regions: bool = True,
                 gc_mode: str = "none", keep_init_state: bool = False) -> None:
        from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import (
            build_walnut_h4k4_g3_optimizer,
            build_walnut_h4k4_gen20d_criterion,
        )
        from second_opt.vos import ema_clip as ec
        from second_opt.vos.gmoe import alloc_gmoe_packed_counts, collect_gmoe_layers

        _set_tf32()
        self.S, self.T, self.dev = int(S), int(T), dev
        self.model = build_raw_h4k4(S, T, dev, seed=0)
        self.init_state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()} \
            if keep_init_state else None
        self.opt = build_walnut_h4k4_g3_optimizer(self.model, lr=0.025, aux_lr=0.0011, weight_decay=0.004,
                                                  mlp_lr=0.00105, mlp_wd=0.043, seed=42)
        self.crit = build_walnut_h4k4_gen20d_criterion(dev)
        self.zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        ec.attach_clip_scale_to_optimizer(self.opt, self.zc)
        self.report = apply_precision_and_stack(self.model, precision, optimizer=self.opt,
                                                compile_regions=compile_regions)
        self.gc = install_selective_gc(self.model, gc_mode)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.gmoe = collect_gmoe_layers(self.model)
        self.counts = alloc_gmoe_packed_counts(self.gmoe, device=dev)

    def micro(self, b: dict[str, Any], *, scale: float = 1.0, kd: dict[str, torch.Tensor] | None = None,
              kd_weight: float = 0.5, backward: bool = True,
              events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None,
              outputs: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        from second_opt.vos.gmoe import accumulate_gmoe_packed_counts, gmoe_aux_z_loss_scope

        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = self.model(b["frames"], b["prompt"], return_aux=True)
            lv, _ = self.crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                              valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                              corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                              unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25,
                              return_metrics=False)
            loss = lv + aux_acc.value(device=self.dev) / float(max(1, aux_acc.count))
            if kd is not None:
                loss = loss + kd_weight * self_kd_binary_kl(out["mask_logits"], kd["mask_logits"],
                                                            valid_frame_mask=b["valid_frame_mask"])
        if outputs is not None:
            for k, v in out.items():
                if isinstance(v, torch.Tensor):
                    outputs[k] = v.detach().clone()
        accumulate_gmoe_packed_counts(self.gmoe, self.counts)
        if events is not None:
            events[0].record()
        if backward:
            (loss * scale).backward()
        if events is not None:
            events[1].record()
        return loss.detach()

    def opt_step(self) -> None:
        from second_opt.vos.gmoe import update_route_biases

        self.zc.clip(self.params)
        self.opt.step()
        update_route_biases(self.gmoe, self.counts, bias_rate=float(getattr(self.gmoe[0], "bias_rate", 0.01))
                            if self.gmoe else 0.0, freeze=False)

    def step(self, batches: Sequence[dict[str, Any]], *, teacher: FrozenSelfKDTeacher | None = None,
             fuse_ga: bool = False) -> dict[str, float]:
        from second_opt.vos.gmoe import zero_gmoe_step_counts

        def E() -> torch.cuda.Event:
            return torch.cuda.Event(enable_timing=True)

        ga = len(batches)
        e_start, e_fused = E(), E()
        self.opt.zero_grad(set_to_none=True)
        zero_gmoe_step_counts(self.gmoe, self.counts)
        e_start.record()
        kds: list[dict[str, torch.Tensor] | None] = [None] * ga
        if teacher is not None and fuse_ga:            # one teacher call over all ga micro-batches
            fr = torch.cat([b["frames"] for b in batches], 0)
            pr = torch.cat([b["prompt"] for b in batches], 0)
            out = teacher(fr, pr)
            mbs = batches[0]["frames"].shape[0]
            kds = [{k: v[i * mbs:(i + 1) * mbs] for k, v in out.items()} for i in range(ga)]
        e_fused.record()
        micro_ev: list[tuple[torch.cuda.Event, ...]] = []
        for i, b in enumerate(batches):
            t0, t1, t2, t3 = E(), E(), E(), E()
            t0.record()
            if teacher is not None and not fuse_ga:
                kds[i] = teacher(b["frames"], b["prompt"])
            t1.record()
            self.micro(b, scale=1.0 / ga, kd=kds[i], events=(t2, t3))
            micro_ev.append((t0, t1, t2, t3))
        e_opt0, e_opt1 = E(), E()
        e_opt0.record()
        self.opt_step()
        e_opt1.record()
        torch.cuda.synchronize(self.dev)
        tch = e_start.elapsed_time(e_fused)
        fwd = bwd = 0.0
        for t0, t1, t2, t3 in micro_ev:
            tch += t0.elapsed_time(t1)
            fwd += t1.elapsed_time(t2)
            bwd += t2.elapsed_time(t3)
        return {"teacher_ms": tch, "fwd_ms": fwd, "bwd_ms": bwd, "opt_ms": e_opt0.elapsed_time(e_opt1),
                "total_ms": e_start.elapsed_time(e_opt1)}


def make_batches(S: int, T: int, mbs: int, ga: int, dev: torch.device, seed: int = 123) -> list[dict[str, Any]]:
    out = []
    for i in range(int(ga)):
        g = torch.Generator(device=dev).manual_seed(seed + 7919 * i)
        frames = torch.randn(mbs, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g)
        prompt = (torch.rand(mbs, 1, S, S, device=dev, generator=g) > 0.7).float()
        targets = (torch.rand(mbs, T, 1, S, S, device=dev, generator=g) > 0.7).float()
        out.append({"frames": frames, "prompt": prompt, "targets": targets,
                    "valid_frame_mask": torch.ones(mbs, T, device=dev)})
    return out


def _med(xs: Sequence[float]) -> float:
    s = sorted(xs)
    return round(s[len(s) // 2], 3) if s else float("nan")


def _mem(dev: torch.device) -> dict[str, float]:
    return {"alloc_gib": round(torch.cuda.memory_allocated(dev) / 2 ** 30, 3),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 3)}


def files_sha256() -> dict[str, str]:
    out = {}
    for rel in OWNED:
        p = REPO / rel
        out[Path(rel).name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
    return out


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[g23c {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def merge_json(path: Path, key: str, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = value
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(d, indent=1, default=str))
    os.replace(tmp, path)


# ==================================================================================================================
# GPU modes
# ==================================================================================================================
def run_bench(a: argparse.Namespace) -> dict[str, Any]:
    """One (S, T, mbs, ga, gc, precision) config: fwd/bwd/opt/total ms + peak VRAM; OOM recorded."""
    dev = torch.device("cuda")
    S, T, mbs, ga = a.S, a.T, a.mbs, a.ga
    rec: dict[str, Any] = {"S": S, "T": T, "mbs": mbs, "ga": ga, "gc": a.gc, "precision": a.precision,
                           "align": m_align_report(S, T, mbs), "files_sha256": files_sha256(), "time": _now(),
                           "gpu": torch.cuda.get_device_name(dev),
                           "device_total_gib": round(torch.cuda.get_device_properties(dev).total_memory / 2 ** 30, 3)}
    t_build = time.time()
    st = None
    try:
        st = Student(S, T, dev, precision=PRECISIONS[a.precision], compile_regions=not a.no_compile, gc_mode=a.gc)
        rec["gc_report"] = st.gc.report()
        rec["fp8_sdpa_static_l"] = fp8_sdpa_static_l_report(st.model, l_tokens(S, T))
        rec["build_s"] = round(time.time() - t_build, 1)
        batches = make_batches(S, T, mbs, ga, dev)
        torch.cuda.reset_peak_memory_stats(dev)
        rows, losses = [], []
        t0 = time.time()
        for i in range(a.warmup + a.steps):
            r = st.step(batches)
            if i >= a.warmup:
                rows.append(r)
            _log(f"{S}:{T} mbs{mbs} ga{ga} gc={a.gc} step {i} total {r['total_ms']:.1f} ms "
                 f"peak {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.1f} GiB")
        rec["run_s"] = round(time.time() - t0, 1)
        res = {k: _med([r[k] for r in rows]) for k in ("fwd_ms", "bwd_ms", "opt_ms", "total_ms")}
        res["total_min_ms"] = round(min(r["total_ms"] for r in rows), 3)
        res["total_max_ms"] = round(max(r["total_ms"] for r in rows), 3)
        res.update(_mem(dev))
        tf = dense_tflops_per_step(S, T, mbs, ga)
        res["dense_tflop_per_step"] = round(tf, 2)
        res["dense_tflops_per_gpu"] = round(tf / (res["total_ms"] / 1e3), 1)
        res["ms_per_frame"] = round(res["total_ms"] / (mbs * ga * T), 3)
        rec["result"] = res
        rec["status"] = "ok"
        del batches
    except torch.OutOfMemoryError as e:
        rec["status"] = "oom"
        rec["error"] = str(e)[:400]
        rec["oom_mem"] = _mem(dev)
    except Exception as e:  # noqa: BLE001 - recorded
        import traceback

        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        rec["traceback"] = traceback.format_exc()[-2000:]
        rec["err_mem"] = _mem(dev)
    pr = rec.get("result") or rec.get("oom_mem") or rec.get("err_mem") or {}
    peak_res = float(pr.get("peak_reserved_gib", 0.0))
    rec["fits_gb300"] = bool(rec["status"] == "ok" and peak_res <= rec["device_total_gib"] - 1.0)
    rec["fits_b300_275gb"] = bool(rec["status"] == "ok" and peak_res * 2 ** 30 <= B300_USABLE_BYTES)
    del st
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def _tensor_stats(ref: torch.Tensor, x: torch.Tensor) -> dict[str, float]:
    r, y = ref.float().reshape(-1), x.float().reshape(-1)
    cos = F.cosine_similarity(r.double(), y.double(), dim=0).item()
    return {"max_abs_logit": float((r - y).abs().max()), "cosine": cos,
            "max_abs_prob": float((torch.sigmoid(r) - torch.sigmoid(y)).abs().max()),
            "ref_std": float(r.std()), "finite": bool(torch.isfinite(y).all())}


def run_teacher(a: argparse.Namespace) -> dict[str, Any]:
    """Teacher speed ladder at (S, T, mbs, ga) + student step reference + integrated KD step."""
    dev = torch.device("cuda")
    S, T, mbs, ga = a.S, a.T, a.mbs, a.ga
    rec: dict[str, Any] = {"S": S, "T": T, "mbs": mbs, "ga": ga, "files_sha256": files_sha256(), "time": _now(),
                           "align": m_align_report(S, T, mbs), "align_fused_ga": m_align_report(S, T, mbs * ga)}
    st = Student(S, T, dev, precision=PRECISIONS["bf16_fp8sdpa"], compile_regions=not a.no_compile,
                 keep_init_state=True)
    sd = st.init_state
    assert sd is not None
    rec["fp8_sdpa_static_l"] = fp8_sdpa_static_l_report(st.model, l_tokens(S, T))
    batches = make_batches(S, T, mbs, ga, dev)
    for i in range(a.warmup):
        st.step(batches)
    rows = [st.step(batches) for _ in range(a.steps)]
    rec["student"] = {k: _med([r[k] for r in rows]) for k in ("fwd_ms", "bwd_ms", "opt_ms", "total_ms")}
    rec["student"].update(_mem(dev))
    student_ms = rec["student"]["total_ms"]
    base_alloc = torch.cuda.memory_allocated(dev)
    _log(f"student {S}:{T} step {student_ms} ms")
    fr_all = torch.cat([b["frames"] for b in batches], 0)
    pr_all = torch.cat([b["prompt"] for b in batches], 0)
    ref_out: dict[str, torch.Tensor] | None = None
    rec["teachers"] = {}
    for name in a.teachers.split(","):
        spec = TEACHER_SPECS[name]
        r: dict[str, Any] = {"spec": asdict(spec)}
        try:
            torch.cuda.synchronize(dev)
            a0 = torch.cuda.memory_allocated(dev)
            t_b = time.time()
            teacher, brep = build_frozen_teacher(S, T, sd, spec, dev)
            r["build_s"] = round(time.time() - t_b, 1)
            r["weights_gib"] = round((torch.cuda.memory_allocated(dev) - a0) / 2 ** 30, 3)
            for mode in ("per_micro", "fused_ga"):
                fr = [b["frames"] for b in batches] if mode == "per_micro" else [fr_all]
                pr = [b["prompt"] for b in batches] if mode == "per_micro" else [pr_all]
                for _ in range(a.warmup + 1):
                    for f_, p_ in zip(fr, pr):
                        teacher(f_, p_)
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                pre_alloc = torch.cuda.memory_allocated(dev)
                times = []
                outs = None
                for _ in range(a.steps):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    outs = [teacher(f_, p_) for f_, p_ in zip(fr, pr)]
                    e1.record()
                    torch.cuda.synchronize(dev)
                    times.append(e0.elapsed_time(e1))
                assert outs is not None
                drift = int(torch.cuda.memory_allocated(dev) - pre_alloc
                            - sum(v.numel() * v.element_size() for o in outs for v in o.values()))
                m = {"ms_per_student_step": _med(times), "overhead_pct": round(100.0 * _med(times) / student_ms, 2),
                     "ms_min": round(min(times), 3), "ms_max": round(max(times), 3),
                     "peak_transient_gib": round((torch.cuda.max_memory_allocated(dev) - pre_alloc) / 2 ** 30, 3),
                     "persistent_drift_bytes": drift, "calls_per_step": len(fr)}
                ml = torch.cat([o["mask_logits"] for o in outs], 0)
                if name == "eager_bf16" and mode == "per_micro":
                    ref_out = {"mask_logits": ml.detach().clone()}
                if ref_out is not None:
                    m["vs_eager_bf16"] = _tensor_stats(ref_out["mask_logits"], ml)
                r[mode] = m
                del outs, ml
                _log(f"teacher {name} {mode}: {m['ms_per_student_step']} ms ({m['overhead_pct']}%)")
            if name in a.profile.split(","):
                r["profile_fused_ga"] = profile_call(lambda: teacher(fr_all, pr_all), dev, top=60)
                names = [x["name"] for x in r["profile_fused_ga"]["top"]]
                r["sdpa_kernels"] = sorted({n for n in names if "sdpa" in n.lower()})
                r["fp8_sdpa_fired"] = any("sdpa" in n.lower() and "_f8_" in n.lower() for n in names)
                r["bf16_sdpa_fired"] = any("sdpa" in n.lower() and "_f16_" in n.lower() for n in names)
            r["cuda_graph_error"] = teacher.graph_error
            r["cuda_graph_captured_shapes"] = [list(k[0]) for k in teacher.graphs]
            r["cuda_graph_replays"] = teacher.graph_replays
            r["isolation_raw_last"] = teacher.last_isolation.get("raw")
            r["total_vram_delta_gib"] = round((torch.cuda.memory_allocated(dev) - base_alloc) / 2 ** 30, 3)
            r["build"] = json.loads(json.dumps(brep, default=str))
            if name in a.integrated.split(","):
                # fresh student-only baseline right before the integrated arms (same student state / allocator)
                base = [st.step(batches) for _ in range(a.steps)]
                local_ms = _med([x["total_ms"] for x in base])
                r["student_ms_local"] = local_ms
                for fuse in (False, True):
                    torch.cuda.reset_peak_memory_stats(dev)
                    st.step(batches, teacher=teacher, fuse_ga=fuse)
                    ir = [st.step(batches, teacher=teacher, fuse_ga=fuse) for _ in range(a.steps)]
                    ig = {k: _med([x[k] for x in ir]) for k in ("teacher_ms", "fwd_ms", "bwd_ms", "opt_ms",
                                                                 "total_ms")}
                    ig["overhead_pct_vs_student"] = round(100.0 * (ig["total_ms"] - local_ms) / local_ms, 2)
                    ig["overhead_pct_vs_initial_student"] = round(100.0 * (ig["total_ms"] - student_ms) / student_ms,
                                                                  2)
                    ig.update(_mem(dev))
                    r["integrated_fused_ga" if fuse else "integrated_per_micro"] = ig
                    _log(f"integrated {name} fuse={fuse}: {ig['total_ms']} ms ({ig['overhead_pct_vs_student']}%)")
            del teacher
        except torch.OutOfMemoryError as e:
            r["status"] = "oom"
            r["error"] = str(e)[:300]
        except Exception as e:  # noqa: BLE001
            import traceback

            r["status"] = "error"
            r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            r["traceback"] = traceback.format_exc()[-1500:]
        r.setdefault("status", "ok")
        rec["teachers"][name] = r
        gc.collect()
        torch.cuda.empty_cache()
    rec["student_after"] = _mem(dev)
    return rec


def profile_call(fn: Callable[[], Any], dev: torch.device, top: int = 30) -> dict[str, Any]:
    """torch.profiler over one call: top kernels by device self time (ms)."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize(dev)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize(dev)
    rows = []
    tot = 0.0
    for ev in prof.key_averages():
        t = float(getattr(ev, "self_device_time_total", 0.0) or getattr(ev, "self_cuda_time_total", 0.0)) / 1e3
        if t > 0:
            rows.append((t, ev.key, int(ev.count)))
            tot += t
    rows.sort(reverse=True)
    return {"device_ms_total": round(tot, 3),
            "top": [{"ms": round(t, 3), "pct": round(100 * t / max(tot, 1e-9), 1), "count": c, "name": k[:120]}
                    for t, k, c in rows[:top]]}


def _post_state(st: Student) -> dict[str, Any]:
    """Process / module state a fwd+bwd leaves behind (S15 rings, RNG, GMoE packed counts)."""
    torch.cuda.synchronize(st.dev)
    return {"s15": student_s15_state(st.model), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(st.dev), "counts": st.counts.detach().clone()}


def _post_cmp(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    s15 = s15_detail_compare(a["s15"], b["s15"])
    rng = bool(torch.equal(a["cpu_rng"], b["cpu_rng"])) and bool(torch.equal(a["cuda_rng"], b["cuda_rng"]))
    cnt = bool(torch.equal(a["counts"], b["counts"]))
    return {"s15": s15, "rng_equal": rng, "gmoe_counts_equal": cnt,
            # forward-written state must be bitwise; backward-written amax is judged against the floor in iso_gate
            "fwd_state_equal": rng and cnt and not s15["missing"] and not s15["mask_diff"]
            and not s15["fwd_rows_diff"],
            "bwd_amax_equal": not s15["bwd_row_diff"] and not s15["ds_diff"]}


def _student_fwd_bwd(st: Student, b: dict[str, Any], kd: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
    from second_opt.vos.gmoe import zero_gmoe_step_counts

    st.opt.zero_grad(set_to_none=True)
    zero_gmoe_step_counts(st.gmoe, st.counts)
    outs: dict[str, torch.Tensor] = {}
    loss = st.micro(b, kd=kd, outputs=outs)
    torch.cuda.synchronize(st.dev)
    grads = {n: p.grad.detach().clone() for n, p in st.model.named_parameters() if p.grad is not None}
    return {"loss": float(loss), "outs": outs, "grads_raw": grads}


def _cmp(a_: dict[str, Any], b_: dict[str, Any]) -> dict[str, Any]:
    """Forward outputs + loss bitwise; grads bitwise count + max per-tensor normwise relative difference."""
    oa, ob = a_["outs"], b_["outs"]
    okeys = sorted(set(oa) | set(ob))
    out_mism = [k for k in okeys if k not in oa or k not in ob or oa[k].shape != ob[k].shape
                or not torch.equal(oa[k], ob[k])]
    ga, gb = a_["grads_raw"], b_["grads_raw"]
    keys = sorted(set(ga) | set(gb))
    missing = [k for k in keys if k not in ga or k not in gb]
    mism = [k for k in keys if k not in missing and not torch.equal(ga[k], gb[k])]
    md = mr = 0.0
    worst = None
    d2 = n2 = 0.0
    for k in keys:
        if k in missing:
            continue
        n2 += float(ga[k].double().square().sum())
    for k in mism:
        d = (ga[k].double() - gb[k].double())
        d2 += float(d.square().sum())
        md = max(md, float(d.abs().max()))
        r = float(d.norm() / ga[k].double().norm().clamp_min(1e-30))
        if r > mr:
            mr, worst = r, k
    return {"loss_a": a_["loss"], "loss_b": b_["loss"], "loss_equal": a_["loss"] == b_["loss"],
            "n_outputs": len(okeys), "outputs_bitwise": not out_mism, "output_mismatch": out_mism[:8],
            "n_grads": len(keys), "grads_missing": missing[:8], "n_mismatch": len(mism),
            "mismatch_examples": mism[:8], "max_abs_diff": md, "max_rel_diff": mr, "worst_rel_tensor": worst,
            "global_rel_diff": math.sqrt(d2) / max(math.sqrt(n2), 1e-30)}


def _within_floor(x: dict[str, Any], floor: dict[str, Any]) -> bool:
    """Forward bitwise, same grad set, grad differences inside the measured fwd+bwd nondeterminism floor."""
    return bool(x.get("loss_equal")) and bool(x.get("outputs_bitwise")) and not x.get("grads_missing") and (
        x.get("n_mismatch", 1) == 0
        or x.get("global_rel_diff", 1.0) <= 3.0 * floor.get("global_rel_diff", 0.0) + 1e-6)


def run_iso(a: argparse.Namespace) -> dict[str, Any]:
    """Teacher zero-side-effect proof + selective-GC parity / DDP(static_graph) / compile checks (small shape)."""
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab.g22_upstream_fork_parity import StateSnapshot

    dev = torch.device("cuda")
    S, T, mbs = a.S, a.T, a.mbs
    rec: dict[str, Any] = {"S": S, "T": T, "mbs": mbs, "files_sha256": files_sha256(), "time": _now()}
    torch._dynamo.utils.counters.clear()
    st = Student(S, T, dev, precision=PRECISIONS["bf16_fp8sdpa"], compile_regions=not a.no_compile,
                 keep_init_state=True)
    b = make_batches(S, T, mbs, 1, dev)[0]
    for _ in range(2):                                     # S15 rings seeded, compile warm
        st.step([b])
    sd = st.init_state
    assert sd is not None
    # 0. the student's S15 rings are active (seeded, non-zero) and bit-identical across teacher BUILD + first calls
    torch.cuda.synchronize(dev)
    s15_before = student_s15_state(st.model)
    rng_before = (torch.get_rng_state(), torch.cuda.get_rng_state(dev))
    teacher, trep = build_frozen_teacher(S, T, sd, TEACHER_SPECS[a.iso_teacher], dev)
    rec["teacher_build"] = json.loads(json.dumps(trep, default=str))
    rec["rng_unchanged_by_teacher_build"] = bool(torch.equal(rng_before[0], torch.get_rng_state())
                                                 and torch.equal(rng_before[1], torch.cuda.get_rng_state(dev)))
    for _ in range(5):
        teacher(b["frames"], b["prompt"])
    torch.cuda.synchronize(dev)
    rec["student_s15_across_teacher"] = s15_state_compare(s15_before, student_s15_state(st.model))
    rec["rng_unchanged_by_teacher_calls"] = bool(torch.equal(rng_before[0], torch.get_rng_state())
                                                 and torch.equal(rng_before[1], torch.cuda.get_rng_state(dev)))
    rec["teacher_cuda_graph"] = {"error": teacher.graph_error, "shapes": [list(k[0]) for k in teacher.graphs]}
    rec["fp8_sdpa_static_l"] = fp8_sdpa_static_l_report(st.model, l_tokens(S, T))
    # 1. raw (unguarded) vs guarded global side effects of one teacher call
    s15_student = owned_ring_keys(st.model)
    s15_teacher = owned_ring_keys(teacher.model)
    teacher.isolate = False
    g0 = ProcessGlobals([dev])
    teacher(b["frames"], b["prompt"])
    raw = g0.diff(ProcessGlobals([dev]))
    teacher.isolate = True
    g1 = ProcessGlobals([dev])
    teacher(b["frames"], b["prompt"])
    guarded = g1.diff(ProcessGlobals([dev]))
    student_keys_touched_raw = [k for k in raw["s15_mask"]["changed"] + raw["s15_ds"]["changed"]
                                + raw["s15_mask"]["removed"] if k in {str(x) for x in s15_student}]
    rec["side_effects"] = {"raw_unguarded": raw, "guarded": guarded,
                           "teacher_ring_keys": sorted(str(k) for k in s15_teacher),
                           "n_student_ring_keys": len(s15_student), "n_teacher_ring_keys": len(s15_teacher),
                           "ring_keys_disjoint": not (s15_student & s15_teacher),
                           "student_keys_touched_raw": student_keys_touched_raw}
    # 2. student fwd+bwd A / A' / B(teacher first) bitwise, state restored between arms
    snap = StateSnapshot([st.model], criterion=st.crit)
    A = _student_fwd_bwd(st, b)
    snap.restore()
    A2 = _student_fwd_bwd(st, b)
    snap.restore()
    t_out = teacher(b["frames"], b["prompt"])
    B = _student_fwd_bwd(st, b)
    snap.restore()
    rec["ab"] = {"noise_floor_A_vs_A2": _cmp(A, A2), "A_vs_B_teacher_first": _cmp(A, B)}
    # 3. KD loss backward through teacher targets (no inference-tensor error, teacher gets no grad)
    kd_ok, kd_err = True, None
    try:
        C = _student_fwd_bwd(st, b, kd=t_out)
        snap.restore()
        rec["kd_backward"] = {"ok": True, "loss_with_kd": C["loss"], "loss_without": A["loss"],
                              "teacher_out_is_inference": any(v.is_inference() for v in t_out.values()),
                              "teacher_out_requires_grad": any(v.requires_grad for v in t_out.values()),
                              "teacher_params_with_grad": sum(1 for p in teacher.model.parameters()
                                                              if p.grad is not None)}
    except Exception as e:  # noqa: BLE001
        kd_ok, kd_err = False, f"{type(e).__name__}: {str(e)[:300]}"
        rec["kd_backward"] = {"ok": False, "error": kd_err}
    del A, A2, B
    # 4. VRAM drift over repeated teacher calls
    torch.cuda.synchronize(dev)
    mems = []
    for _ in range(a.leak_iters):
        o = teacher(b["frames"], b["prompt"])
        del o
        torch.cuda.synchronize(dev)
        mems.append(torch.cuda.memory_allocated(dev))
    rec["vram"] = {"iters": a.leak_iters, "drift_bytes_after_warm": int(mems[-1] - mems[2]) if len(mems) > 2 else None,
                   "max_minus_min_bytes": int(max(mems) - min(mems))}
    del teacher, t_out
    gc.collect()
    torch.cuda.empty_cache()
    # 5. selective-GC parity: every mode vs none, same instance, state restored between arms
    st.gc.uninstall()
    snap = StateSnapshot([st.model], criterion=st.crit)
    ref = _student_fwd_bwd(st, b)
    ref_post = _post_state(st)
    snap.restore()
    ref2 = _student_fwd_bwd(st, b)
    ref2_post = _post_state(st)
    snap.restore()
    gcp: dict[str, Any] = {"noise_floor": _cmp(ref, ref2), "post_state_floor": _post_cmp(ref_post, ref2_post)}
    for mode in GC_MODES[1:]:
        h = install_selective_gc(st.model, mode)
        torch.cuda.reset_peak_memory_stats(dev)
        x = _student_fwd_bwd(st, b)
        peak = torch.cuda.max_memory_allocated(dev)
        post = _post_state(st)                         # BEFORE restore: recompute must not double-update state
        snap.restore()
        gcp[mode] = {**_cmp(ref, x), "peak_alloc_gib": round(peak / 2 ** 30, 3), "handle": h.report(),
                     "post_state_vs_none": _post_cmp(ref_post, post)}
        u = h.uninstall()
        gcp[mode]["uninstall"] = u
        del x
    torch.cuda.reset_peak_memory_stats(dev)
    _student_fwd_bwd(st, b)
    gcp["none_peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 3)
    snap.restore()
    rec["gc_parity"] = gcp
    del ref, ref2
    # 6. DDP(static_graph=True) + full selective GC, 3 real steps (ws=1 NCCL), grads vs non-DDP
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 2000))
        dist.init_process_group("nccl", rank=0, world_size=1)
    h = install_selective_gc(st.model, "full")
    ddp = nn.parallel.DistributedDataParallel(st.model, device_ids=[dev.index], static_graph=True,
                                              broadcast_buffers=False)
    raw_model = st.model
    st.model = ddp  # type: ignore[assignment]
    ddp_rows = []
    try:
        from second_opt.vos.gmoe import zero_gmoe_step_counts

        for i in range(3):
            st.opt.zero_grad(set_to_none=True)
            zero_gmoe_step_counts(st.gmoe, st.counts)
            loss = st.micro(b)
            st.opt_step()
            torch.cuda.synchronize(dev)
            ddp_rows.append(float(loss))
        rec["ddp_static_graph_full_gc"] = {"ok": True, "losses": ddp_rows,
                                           "finite": all(math.isfinite(v) for v in ddp_rows)}
    except Exception as e:  # noqa: BLE001
        rec["ddp_static_graph_full_gc"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    finally:
        st.model = raw_model
        h.uninstall()
    rec["graph_breaks"] = int(sum(torch._dynamo.utils.counters["graph_break"].values()))
    rec["graph_break_reasons"] = dict(list(torch._dynamo.utils.counters["graph_break"].items())[:8])
    rec["gate"] = iso_gate(rec)
    return rec


def iso_gate(rec: dict[str, Any]) -> dict[str, Any]:
    se = rec.get("side_effects", {})
    g = se.get("guarded", {})
    ab = rec.get("ab", {})
    gcp = rec.get("gc_parity", {})
    s15x = rec.get("student_s15_across_teacher", {})
    teacher_keys = set(se.get("teacher_ring_keys", []))

    def empty(d: Any, keys: Sequence[str] = ("added", "removed", "changed")) -> bool:
        return isinstance(d, dict) and not any(d.get(k) for k in keys)

    floor_exact = ab.get("noise_floor_A_vs_A2", {}).get("n_mismatch", 1) == 0  # backward is nondeterministic
    checks = {
        "guarded_no_cpu_rng_change": g.get("cpu_rng_changed") is False,
        "guarded_no_cuda_rng_change": g.get("cuda_rng_changed") == [],
        "guarded_no_nvfp4_change": g.get("nv_ctr_changed") is False and g.get("nv_rank_seeded_changed") is False
        and empty(g.get("nv_mask")) and empty(g.get("nv_seeds")),
        "guarded_no_s15_student_change": se.get("student_keys_touched_raw") == []
        and empty(g.get("s15_mask"), ("removed",)) and empty(g.get("s15_ds"), ("removed",))
        and all(set(g.get(t, {}).get(k, [])) <= teacher_keys for t in ("s15_mask", "s15_ds")
                for k in ("added", "changed")),
        "ring_keys_disjoint": se.get("ring_keys_disjoint") is True,
        "student_s15_all_active": s15x.get("n_rings", 0) > 0
        and s15x.get("n_active_seeded_nonzero", -1) == s15x.get("n_rings"),
        "student_s15_unchanged_across_teacher_build_and_calls": s15x.get("changed", [1]) == [],
        "rng_unchanged_by_teacher_build_and_calls": rec.get("rng_unchanged_by_teacher_build") is True
        and rec.get("rng_unchanged_by_teacher_calls") is True,
        "aux_scope_untouched": g.get("aux_active_changed") is False,
        "ab_teacher_first_within_floor": _within_floor(ab.get("A_vs_B_teacher_first", {}),
                                                       ab.get("noise_floor_A_vs_A2", {})),
        "kd_backward_ok": rec.get("kd_backward", {}).get("ok") is True
        and rec.get("kd_backward", {}).get("teacher_out_is_inference") is False
        and rec.get("kd_backward", {}).get("teacher_params_with_grad") == 0,
        "vram_no_drift": rec.get("vram", {}).get("drift_bytes_after_warm") == 0,
        "gc_modes_match_none": all(_within_floor(gcp.get(m, {}), gcp.get("noise_floor", {})) for m in GC_MODES[1:]),
        # forward-written state (RNG, GMoE counts, S15 seeded masks + Q/K/V ring rows) bitwise vs gc=none; the
        # backward-written dO-row / dS amax may differ only if it also differs run-to-run without GC (floor)
        "gc_no_double_state_update": all(
            gcp.get(m, {}).get("post_state_vs_none", {}).get("fwd_state_equal") is True
            and (gcp.get(m, {}).get("post_state_vs_none", {}).get("bwd_amax_equal") is True
                 or gcp.get("post_state_floor", {}).get("bwd_amax_equal") is False)
            for m in GC_MODES[1:]) and gcp.get("post_state_floor", {}).get("fwd_state_equal") is True,
        "gc_uninstall_clean": all(gcp.get(m, {}).get("uninstall", {}).get("uninstalled") for m in GC_MODES[1:]),
        "ddp_static_graph_full_gc": rec.get("ddp_static_graph_full_gc", {}).get("ok") is True
        and rec.get("ddp_static_graph_full_gc", {}).get("finite") is True,
        "zero_graph_breaks": rec.get("graph_breaks") == 0,
    }
    return {"checks": checks, "noise_floor_exact": floor_exact, "pass": all(checks.values())}


# ==================================================================================================================
# CLI
# ==================================================================================================================
def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=("bench", "teacher", "iso", "align"), required=True)
    p.add_argument("--S", type=int, default=1024)
    p.add_argument("--T", type=int, default=16)
    p.add_argument("--mbs", type=int, default=2)
    p.add_argument("--ga", type=int, default=2)
    p.add_argument("--gc", choices=GC_MODES, default="none")
    p.add_argument("--precision", choices=tuple(PRECISIONS), default="bf16_fp8sdpa")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--teachers", default=",".join(TEACHER_SPECS))
    p.add_argument("--integrated", default="eager_bf16,inf_mxfp8_compile,inf_mxfp8_compile_cg")
    p.add_argument("--profile", default="")
    p.add_argument("--iso-teacher", default="inf_mxfp8_fp8sdpa_eval_compile_cg")
    p.add_argument("--leak-iters", type=int, default=12)
    p.add_argument("--key", default=None)
    p.add_argument("--out", default=str(JSON_PATH))
    a = p.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.mode == "align":
        rows = [m_align_report(S, T, m) for (S, T, m) in ((1024, 16, 2), (1024, 8, 2), (1024, 24, 1), (1024, 24, 2),
                                                           (1024, 32, 1), (1024, 32, 2), (512, 16, 2))]
        print(json.dumps(rows, indent=1))
        return
    fn = {"bench": run_bench, "teacher": run_teacher, "iso": run_iso}[a.mode]
    rec = fn(a)
    key = a.key or f"{a.mode}_{a.S}_{a.T}_mbs{a.mbs}_ga{a.ga}" + (f"_{a.gc}_{a.precision}" if a.mode == "bench" else "")
    merge_json(Path(a.out), key, rec)
    _log(f"wrote {key} -> {a.out}: status={rec.get('status')} gate={rec.get('gate', {}).get('pass')}")


if __name__ == "__main__":
    main()
