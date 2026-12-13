"""G49-PR2F-G25-G27-DecoderOpt-And-MasterStack-SM103 v2.

Install after Walnut's fast stack and before regional compilation. Keep the
returned handle alive through backward and optimizer.step(). Teardown restores
only slots still owned by this installation. See --help for the paired replay.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from types import MethodType
from unittest.mock import patch

_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2f_src/src"
_WORK = _ROOT / "cache/tmp_g49"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g49_pr2f_decoder_master_stack_gb300_bench.json"
_HARNESS = _ROOT / "cache/tmp_g31_tbank1/profile_pr2b.py"
_WAVE = "G49-PR2F-G25-G27-DecoderOpt-And-MasterStack-SM103"
_VERSION = "v2"
_COMMIT = "ddfe4aff9e6db1817536476f66bc74239d2b23d6"
_ARMS = ("b6_clean_v294", "a1b_pos_bank", "a1d_pos_drm_presence")
_SPECS = dict(zip(_ARMS, ["flagship_v3_p2f_b6_1024_clean_v294.json",
                          *(f"pr2_screen_v270_{a}.json" for a in _ARMS[1:])], strict=True))
_LEVERS = ("g25b1", "g27a", "g27c_conv", "g27c_opt")
_LOSSES = "warmup_and_measured_losses"
_LOSS_LIMIT = 1e-4


def _environment():
    _WORK.mkdir(exist_ok=True, parents=True)
    for key, sub in (("TMPDIR", ""), ("TMP", ""), ("TEMP", ""), ("TRITON_HOME", ""),
                     ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                     ("CUDA_CACHE_PATH", "cuda"), ("TORCH_EXTENSIONS_DIR", "extensions"),
                     ("XDG_CACHE_HOME", "xdg")):
        os.environ[key] = str(_WORK / sub)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


if __name__ == "__main__":
    _environment()
    sys.path[:0] = [str(_SRC), str(_REPO)]

import torch

from gb300_speedup_lab.walnut_h4k4_lab import g45_pr2e_acv_1024_nospill_sm103 as g45

g42 = g45.g42


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _spec(arm):
    path = _SRC.parent / "results_vos/specs" / _SPECS[arm]
    data = json.loads(path.read_text())
    run, = data["runs"]
    cfg = {**data["defaults"], **run}
    args = cfg["extra_args"]
    for i, key in enumerate(args):
        if key.startswith("--"):
            value = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else True
            cfg[key[2:].replace("-", "_")] = value
    if arm == _ARMS[0]:
        cfg.setdefault("objbank_mode", "none")
        cfg.setdefault("chunk_carry_len", 1)
        cfg.setdefault("objbank_writer_aux_weight", 0.)
    mode = "none" if arm == _ARMS[0] else arm.split("_", 1)[1]
    if (cfg["objbank_mode"] != mode or cfg["model_kwargs"].get("objbank_mode", "none") != mode
            or (cfg["micro_batch_size"], cfg["grad_accum"]) != (2, 2)
            or int(cfg["chunk_carry_len"]) != (1 if mode == "none" else 3)
            or not cfg["compile_conv_heads"] or not cfg["walnut_fast_stack_v1"]
            or cfg["fp8_linear"] or "1024:16:" not in cfg["prog_res_stages"]):
        raise RuntimeError(f"unexpected workload in {path}")
    return cfg


_LOCK = threading.RLock()
_MASTER = None
# No candidate passed both 12-step loss traces and the speed gate. The
# pilot code below remains available to reproduce each rejection.
_WINNERS = ()
_BANK_FREE_CHECKPOINTS = ("decoder.fuse_s2.0",)


def _reject_preinstalled_levers(model, optimizer):
    """Query the owners without importing optional providers or taking leases."""
    for prefix in (g45.__package__ + ".", ""):
        if model is not None:
            g25 = sys.modules.get(prefix + "g25_1024_decoder_stem_fusions_sm103")
            if g25 is not None and g25.g25b1_status(model)["installed"]:
                raise RuntimeError("rejected G25-B1 already installed on model")
            g27a = sys.modules.get(prefix + "g27_1024_mxfp8_dualquant_dswiglu_sm103")
            if g27a is not None and g27a.g27a_status(model)["installed"]:
                raise RuntimeError("rejected G27-A already installed on model")
        g27c = sys.modules.get(prefix + "g27_1024_conv_okls_sm103")
        if g27c is not None:
            for target, state in g27c.g27c_status(model=model, optimizer=optimizer).items():
                if state["installed"]:
                    raise RuntimeError(f"rejected G27-C already installed on {target}")


def _scope_ic2(stack):
    """Adapt G39's G29 causal class hook for old and future bridge leases.

    G29 caches shims between leases. Keep the cached slot and the class
    identical, sharing its live flag, original callable and refcount. Never
    suppress a suffix request on an unrelated instance.
    """
    from second_opt.vos.models import DecoderIterCorr2Pass as decoder
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal,
        g29_400m_sub900_hyena_conv_attn_sm103 as trunk,
    )

    key = "IC2.forward"
    ledger = causal._CAUSAL_SHIM_STATE["shims"]
    acquire = causal._acquire_causal_global_shims_locked
    release = causal._release_causal_global_shims_locked
    replacements = {}
    attention = []

    def track_attention():
        # Like G35, update G29's identity ledger for intentional nesting.
        # Accept only the exact live G29 student -> [G28] -> trunk chain.
        from second_opt.vos.attention_3d import FlashAttention3D
        keys = {"forward": "fwd_shims", "_forward_from_qkv": "fqkv_shims"}
        with trunk._LOCK:
            for i, entry in enumerate(trunk._slots):
                owner, name, original, installed = entry
                if owner is not FlashAttention3D or name not in keys:
                    continue
                top = getattr(owner, name)
                if top is not causal._MIXER_CLS_STATE[keys[name]].get(owner):
                    continue
                inner = top._g29_orig
                if inner is installed or getattr(inner, "_g28a_orig", None) is installed:
                    nested = (owner, name, original, top)
                    attention.append((i, entry, nested))
                    trunk._slots[i] = nested

    def untrack_attention():
        with trunk._LOCK:
            while attention:
                i, entry, nested = attention.pop()
                if i < len(trunk._slots) and trunk._slots[i] is nested:
                    trunk._slots[i] = entry

    def adapt():
        shim = ledger.get(key)
        if shim is None or shim in replacements or decoder.forward is not shim:
            return

        @wraps(shim)
        def scoped(self, *args, **kwargs):
            if getattr(self, "_g29_causal_ic2_owner_id", None) != id(self):
                return shim.orig(self, *args, **kwargs)
            # G34's pre-hook reserves the complete clip for live KD.
            if kwargs.pop("query_only_last_n", None) is not None:
                raise ValueError("live KD requires full chunks")
            return shim(self, *args, **kwargs)

        replacements[scoped] = shim
        ledger[key] = decoder.forward = scoped

    @wraps(acquire)
    def enter():
        acquire()
        adapt()
        track_attention()

    @wraps(release)
    def leave():
        release()
        if not causal._CAUSAL_SHIM_REFS[0]:
            untrack_attention()

    with causal._LOCK:
        causal._acquire_causal_global_shims_locked = enter
        causal._release_causal_global_shims_locked = leave

        @stack.callback
        def restore():
            with causal._LOCK:
                if causal._acquire_causal_global_shims_locked is enter:
                    causal._acquire_causal_global_shims_locked = acquire
                if causal._release_causal_global_shims_locked is leave:
                    causal._release_causal_global_shims_locked = release
                untrack_attention()
                for scoped, shim in replacements.items():
                    if decoder.forward is scoped:
                        decoder.forward = shim
                    if ledger.get(key) is scoped:
                        ledger[key] = shim

        adapt()
        if causal._CAUSAL_SHIM_REFS[0]:
            track_attention()


def _bank_free(stack, model):
    """Use G37's leaf and arithmetic providers without acquiring G35/G31."""
    from second_opt.vos import models
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    g35, g37, g36, _ = g45._providers()
    if g37.g37_status()["installed"]:
        # Check the actual replay sites before publishing the master handle.
        if not g37.g37_status()["active"] or getattr(g37, "_model") is not model:
            raise RuntimeError("incompatible preinstalled G37")
        waves = g37.g37_status()["stack"]
        if g36.g36_status()["active"]:
            waves = (*waves, g36._WAVE)
    else:
        if g35.g32.g32_status()["installed"]:
            if not g35.g32.g32_status()["active"]:
                raise RuntimeError("inactive G32")
            waves = g35.g32.g32_status()["stack"]
        else:
            waves = ()
        _swap(stack, models, "_drop_path", g37._drop_path(models._drop_path))
        _swap(stack, VideoGroupedMoE, "forward", g37._moe_forward(VideoGroupedMoE.forward))
        if model is not None:
            # B6's full decoder replay changes the compiled training trace.
            # S2 alone retains bitwise loss parity and saves another 2.25 GiB.
            for path, leaf in g37._regions(model, True):
                if path in _BANK_FREE_CHECKPOINTS:
                    method = MethodType(g37._checkpoint_method(leaf.forward.__func__), leaf)
                    _swap(stack, leaf, "forward", method)
        waves = (*waves, g37._WAVE)
    for status, install, uninstall in ((g42.g42_status, g42.install_g42, g42.uninstall_g42),
                                       (g45.g45_status, g45.install_g45, g45.uninstall_g45)):
        borrowed = status()["installed"]
        info = install(model)
        if not borrowed:
            stack.callback(uninstall)
        if not info["active"]:
            raise RuntimeError(f"inactive provider {install.__name__}")
    return [*waves, g42._WAVE, g45._WAVE]


class MasterHandle:
    """One reference to the process-wide installation."""

    def __init__(self, state):
        self._state = state
        self.report = state["report"]

    def __enter__(self):
        return self

    @property
    def active(self):
        with _LOCK:
            return self._state is not None and self._state is _MASTER and g49_status()["active"]

    def __exit__(self, *_):
        self.uninstall()

    def uninstall(self):
        global _MASTER
        with _LOCK:
            state, self._state = self._state, None
            if state is not None and state is _MASTER:
                state["refs"] -= 1
                if not state["refs"]:
                    _MASTER = None
                    state["stack"].close()
            return g49_status()

    close = uninstall


def g49_status():
    with _LOCK:
        if _MASTER is None:
            return dict(installed=False, active=False, refs=0)
        active = (g45.g45_status()["active"] and g42.g42_status()["active"]
                  and all(getattr(owner, name, None) is fn for owner, name, fn in _MASTER["slots"]))
        if _MASTER["report"]["enable_bank"]:
            _, g37, g36, _ = g45._providers()
            active = active and g37.g37_status()["active"] and g36.g36_status()["active"]
        return dict(installed=True, active=active, refs=_MASTER["refs"], **_MASTER["report"])


def install_pr2f_master_stack(model=None, optimizer=None, enable_bank=None, *,
                              enable_g46=False, g46_hook=None):
    """Borrow existing waves and return a reversible, refcounted handle.

    Supply the raw model before regional compilation. By default infer bank
    use from model.config.objbank_mode. Bank-free models allow only the G37
    S2 checkpoint. Release incompatible checkpoints and rejected G25/G27
    leases on the supplied model or optimizer before installing.
    Set enable_g46 to request the optional
    install_pr2f_trunk_stack provider. It can acquire its own dependencies.
    A custom g46_hook(model=..., optimizer=...) must return a context manager.
    Close nested stacks and bridges in reverse acquisition order.
    """
    global _MASTER
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("expected nn.Module or None")
    mode = getattr(getattr(model, "config", None), "objbank_mode", None)
    if enable_bank is None:
        enable_bank = mode not in (None, "none")
    if type(enable_bank) is not bool or type(enable_g46) is not bool:
        raise TypeError("enable_bank and enable_g46 require booleans")
    if enable_g46 and g46_hook is None:
        from gb300_speedup_lab.walnut_h4k4_lab.g46_pr2f_g24_g26_trunk_stack_sm103 import (
            install_pr2f_trunk_stack as g46_hook,
        )
    if not enable_bank and mode not in ("none", None):
        raise ValueError("banked model requires enable_bank=True")
    identity = (model, optimizer, enable_bank, g46_hook)
    with _LOCK:
        _reject_preinstalled_levers(model, optimizer)
        if _MASTER is not None:
            if not all(a is b for a, b in zip(identity, _MASTER["identity"], strict=True)):
                raise RuntimeError("close G49 before switching models, optimizers or options")
            if not g49_status()["active"]:
                raise RuntimeError("G49 provider changed while installed")
            _MASTER["refs"] += 1
            return MasterHandle(_MASTER)
        with ExitStack() as stack:
            # Account for an existing G39 bridge before G35 checks its
            # borrowed attention slots, including inside the G46 hook.
            _scope_ic2(stack)
            # G46 may itself acquire the five-wave stack. Borrow those
            # leases if present, including G37's model-local checkpoints.
            if g46_hook is not None:
                stack.enter_context(g46_hook(model=model, optimizer=optimizer))
                _reject_preinstalled_levers(model, optimizer)
            if enable_bank:
                g45._stack(stack, model, True)
                _, g37, g36, _ = g45._providers()
                waves = [*g37.g37_status()["stack"], g36._WAVE, g42._WAVE, g45._WAVE]
            else:
                waves = _bank_free(stack, model)
            levers = {}
            for name in _WINNERS:
                if (optimizer if name == "g27c_opt" else model) is not None:
                    levers[name] = _pilot_lever(stack, name, model, optimizer)
            if g46_hook is not None:
                waves.append("G46")
            report = dict(wave=_WAVE, version=_VERSION, enable_bank=enable_bank,
                          stack=waves, levers=levers, g39_compat=True, checkpoints=[])
            from second_opt.vos import models
            from second_opt.vos.gmoe.layers import VideoGroupedMoE
            slots = [(models, "_drop_path", models._drop_path),
                     (VideoGroupedMoE, "forward", VideoGroupedMoE.forward)]
            if model is not None:
                g37 = g45._providers()[1]
                # Walnut also binds ConvNeXt methods on individual modules.
                # Only G37's checkpoint closure marks an actual replay site.
                replay = g37._checkpoint_method(VideoGroupedMoE.forward).__code__
                for path, m in g37._regions(model, True):
                    if getattr(m.forward.__func__, "__code__", None) is replay:
                        slots.append((m, "forward", m.forward))
                        report["checkpoints"].append(path)
            if (not enable_bank or mode == "none") and (
                    set(report["checkpoints"]) - set(_BANK_FREE_CHECKPOINTS)):
                raise RuntimeError("Incompatible bank-free G37 checkpoints")
            _MASTER = dict(identity=identity, report=report, refs=1, slots=slots, stack=stack.pop_all())
            return MasterHandle(_MASTER)


def uninstall_pr2f_master_stack():
    """Release all master leases. Stale handles cannot close a new installation."""
    global _MASTER
    with _LOCK:
        state, _MASTER = _MASTER, None
        if state is not None:
            state["stack"].close()
        return g49_status()



def _harness(warmup, iters):
    # Use the unchanged G31 step, clips, optimizer and measurement protocol.
    # Restore sys.path immediately after its legacy PR-2B path insertion.
    if (_sha(_HARNESS) != "723c3b1932fd849d4b36fe48043794bc88cb8a729581c3ee39494e63c43b9004"
            or (_SRC.parent / ".mirrored_commit").read_text().strip() != _COMMIT
            or Path(g42.ck.__file__).resolve() != _SRC / "second_opt/vos/corr_kernels.py"):
        raise RuntimeError("expected the pinned harness and PR-2F mirror")
    spec = importlib.util.spec_from_file_location("g49_harness", _HARNESS)
    h = importlib.util.module_from_spec(spec)
    before = sys.path.copy()
    try:
        spec.loader.exec_module(h)
    finally:
        sys.path[:] = before
    h.ROOT, h.SRC, h.BANK = _SRC.parent, _SRC, _SRC / "second_opt/vos/object_bank_v1.py"
    h.WORK, h.PROFILE_ARM, h.WARMUP, h.ITERS, h.spec = _WORK, None, warmup, iters, _spec
    return h


def _swap(stack, owner, key, value):
    old = vars(owner).get(key)
    present = key in vars(owner)
    setattr(owner, key, value)

    @stack.callback
    def restore():
        if vars(owner).get(key) is value:
            if present:
                setattr(owner, key, old)
            else:
                delattr(owner, key)


def _pilot_lever(stack, lever, model, optimizer):
    if lever == "g25b1":
        from gb300_speedup_lab.walnut_h4k4_lab import (
            g25_1024_decoder_stem_fusions_sm103 as g25,
            g29_400m_sub900_hyena_conv_attn_sm103 as g29,
        )
        # G29 enumerates modules at install. G25 may have arrived later.
        if g25._cnx_wide_bwd_op is not g29._cnx_bwd:
            if getattr(g25._cnx_wide_bwd_op, "_qualname", None) != "g25_sm103::cnx_wide_pw_mlp_resid_bwd":
                raise RuntimeError("unexpected G25 backward provider")
            _swap(stack, g25, "_cnx_wide_bwd_op", g29._cnx_bwd)
        from second_opt.vos.models import ConvNeXtBlock2D, DecoderIterCorr2Pass
        _, g37, _, _ = g45._providers()
        # Move just the two intersecting G37 replay boundaries outside the
        # fusion. A G25 fallback must see the underlying method exactly once.
        checkpoints = []
        code = g37._checkpoint_method(ConvNeXtBlock2D.forward).__code__
        for path, leaf in g37._regions(model, True):
            fn = leaf.forward.__func__
            if isinstance(leaf, ConvNeXtBlock2D) and fn.__code__ is code:
                checkpoints.append((path, leaf, leaf.forward))
                _swap(stack, leaf, "forward", MethodType(fn.__wrapped__, leaf))
        prior = {m: g25._extract_unbound_prev(m)[2] for m in model.modules()
                 if isinstance(m, DecoderIterCorr2Pass)}
        handle = stack.enter_context(g25.install_g25b1(model))
        for path, leaf, old in checkpoints:
            fused = MethodType(g37._checkpoint_method(leaf.forward.__func__), leaf)
            _swap(stack, leaf, "forward", fused)
            for i, row in enumerate(g37._patches):
                if row[1] is leaf and row[3] is old:
                    replacement = (*row[:3], fused)
                    g37._patches[i] = replacement

                    @stack.callback
                    def restore(i=i, row=row, replacement=replacement):
                        if i < len(g37._patches) and g37._patches[i] is replacement:
                            g37._patches[i] = row
        for mod, original in prior.items():
            _adapt_g25(stack, mod, original)
        return dict(handle.report, backward=g25._cnx_wide_bwd_op._qualname,
                    checkpoints=[path for path, _, _ in checkpoints])
    if lever == "g27a":
        from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_mxfp8_dualquant_dswiglu_sm103 as a
        # G27-A has no standalone BF16 dSwiGLU kernel. Exercise the shared
        # path on the unconverted model, with both quantizer and W13 off.
        if any(isinstance(m, a.FP8Linear) and m.fp8_enabled for m in model.modules()):
            raise ValueError("G27-A pilot requires disabled FP8 linears")
        return stack.enter_context(a.install_g27a(
            model, enable_tma_dualquant=False, enable_hyena_norm1_w13=False,
            enable_shared_swiglu_mxfp8=True)).report
    from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_conv_okls_sm103 as c
    if lever == "g27c_conv":
        return stack.enter_context(c.install_g27c(model=model, enable_okls_opt_overhaul=False)).report
    if lever == "g27c_opt" and optimizer is not None:
        return stack.enter_context(c.install_g27c(optimizer=optimizer)).report
    raise ValueError(f"invalid lever or missing optimizer for {lever}")


def _adapt_g25(stack, mod, original):
    full = mod.forward.__func__

    def forward(self, *args, query_only_last_n=None, **kwargs):
        if query_only_last_n is not None:
            return original(self, *args, query_only_last_n=query_only_last_n, **kwargs)
        return full(self, *args, **kwargs)

    _swap(stack, mod, "forward", MethodType(forward, mod))


def _activity(variant):
    if variant == "g27a":
        from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_mxfp8_dualquant_dswiglu_sm103 as a
        return a.get_g27a_stats()
    if variant in ("g27c_conv", "g27c_opt"):
        from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_conv_okls_sm103 as c
        return c.get_g27c_stats()
    return {}


def _worker(arm, variant, warmup, iters):
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._dynamo.utils import counters, graph_break_reasons
    from torch._functorch import config

    gpu = g42._gpu()
    h = _harness(warmup, iters)
    apply = walnut.apply_walnut_fast_stack_v1
    build, create = h.build, h.optimizer
    state = {}

    def build_model(cfg, device):
        model, partition = build(cfg, device)
        state.update(cfg=cfg, partition=partition)
        return model, partition

    with ExitStack() as stack:
        def install(model, *args, **kw):
            handle = apply(model, *args, **kw)
            # Materialize the optimizer once, after Walnut and before
            # regional compile, at the same point in every run.
            opt = state["optimizer"] = create(state["cfg"], state["partition"])
            if variant == "master":
                lease = stack.enter_context(install_pr2f_master_stack(
                    model=model, optimizer=opt, enable_bank=arm != _ARMS[0]))
                state["providers"] = lease.report
            elif variant != "bare":
                g45._stack(stack, model, True)
                if variant in _LEVERS:
                    state["pilot"] = _pilot_lever(stack, variant, model, opt)
            return handle

        h.build = build_model
        h.optimizer = lambda cfg, partition: state["optimizer"]
        counters.clear()
        graph_break_reasons.clear()
        with patch.object(walnut, "apply_walnut_fast_stack_v1", install), config.patch(
                backward_pass_autocast="off"):
            result = h.run_arm(arm, False)
        graphs = counters["stats"]["unique_graphs"]
        breaks = max(len(graph_break_reasons), sum(counters["graph_break"].values()))
        hits = g45.g45_status()["kernel_hits"]
        mf = g42.g42_status()["hits"]
        if variant != "bare" and (mf != 2 * (warmup + iters)
                                  or set(hits.values()) != {4 * (warmup + iters)}):
            raise RuntimeError(f"unexpected launches {mf} {hits}")
        if variant == "master" and not g49_status()["active"]:
            raise RuntimeError("master provider lost during training")
        if variant not in ("master", "bare"):
            g35, g37, g36, _ = g45._providers()
            if not all(s()["active"] for s in (g35.g35_status, g37.g37_status, g36.g36_status)):
                raise RuntimeError("inactive pilot baseline")
            state["providers"] = [*g37.g37_status()["stack"], g36._WAVE, g42._WAVE, g45._WAVE]
        result.update(arm=arm, variant=variant, gpu=gpu, graph_breaks=breaks, graphs=graphs,
                      g42_hits=mf, g45_hits=hits, activity=_activity(variant),
                      providers=state.get("providers", []), lever=state.get("pilot"))
        return result


_TREES = {name: _ROOT / f"cache/walnut_{name}_src/src"
          for name in ("pr2f", "pr2e", "pr2d", "pr2c", "pr2b")}
_TREES.update(fv3=_ROOT / "cache/walnut_fv3_src", b300=_REPO / "b300_400m_scratch/src")
_REGRESSIONS = ("native", "baseline", *_LEVERS, "bank_free", "bridge_first", "master_first")


def _pytest(label, tree, *, regression=None, gpu=False):
    paths = (tree, tree.parent, _REPO, _TESTS.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), OMP_NUM_THREADS="2")
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [sys.executable, "-B"]
    if regression:
        script = f"import {_TESTS.stem} as t, sys; sys.exit(t._regression(sys.argv[1]))"
        cmd.extend(["-c", script, regression])
    else:
        cmd.extend(["-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=",
                    str(_TESTS)])
    log = _WORK / (label + ".log")
    with log.open("w") as stream:
        rc = subprocess.call(cmd, cwd=_WORK, env=env, stdout=stream, stderr=subprocess.STDOUT)
    out = log.read_text()
    match = re.search(r"^(\d+ passed(?:, \d+ (?:skipped|deselected))?)(?:, \d+ warnings?)? in ", out, re.M)
    if (rc or not match or (gpu and "skipped" in match[1])
            or (regression and match[1] != "230 passed, 1 deselected")):
        raise RuntimeError(f"pytest failed, see {log}\n{out[-2400:]}")
    print(label, match[1], flush=True)
    return match[1]


def _cpu_gates():
    from concurrent.futures import ThreadPoolExecutor

    def run(key):
        if key in _TREES:
            return _pytest("cpu_" + key, _TREES[key])
        return _pytest("reg_" + key, _SRC, regression=key)

    with ThreadPoolExecutor(max_workers=5) as pool:
        keys = [*_TREES, *_REGRESSIONS]
        results = dict(zip(keys, pool.map(run, keys), strict=True))
    return dict({f"pytest_cpu_{k}": results[k] for k in _TREES},
                regression={k: results[k] for k in _REGRESSIONS})


def _cpu_evidence(hashes, *, reuse=False):
    """Accept concurrent CPU tests only for these sources and this pilot."""
    path = _WORK / "cpu_gates.json"
    first = _WORK / f"pilot_{_ARMS[0]}_baseline.json"
    if reuse and path.is_file():
        saved = json.loads(path.read_text())
        if saved["pilot_start"] == first.stat().st_mtime_ns and saved["files_sha256"] == hashes:
            return saved["results"]
    start = first.stat().st_mtime_ns if first.exists() else None
    results = _cpu_gates()
    if _verify() != hashes:
        raise RuntimeError("sources changed during CPU tests")
    _save(path, dict(pilot_start=start, files_sha256=hashes, results=results))
    return results


def _lever_ptx():
    # Reassemble the exact specializations materialized by the pilot workers.
    # No new Triton source or launch schedule is introduced by the installer.
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats

    unique = {}
    for path in sorted((_WORK / "triton").glob("*/*.ptx")):
        name = path.stem
        if not name.startswith(("_g25_", "_g27_", "_g29_gelu_recompute_kernel")):
            continue
        sha = _sha(path)
        if sha in unique:
            continue
        if not re.search(r"\.target\s+sm_103a\b", path.read_text()):
            raise RuntimeError(f"wrong PTX target for {name}")
        modes = {}
        for mode, flags in g42._MODES.items():
            reg, frame, st, ld = ptxas_stats(str(path), (flags,), arch="sm_103a", tmp_dir=str(_WORK))
            if not reg or frame or st or ld:
                raise RuntimeError(f"{name} {mode} failed {reg, frame, st, ld}")
            modes[mode] = dict(registers=reg, stack=frame, spill_stores=st, spill_loads=ld)
        unique[sha] = dict(kernel=name, target="sm_103a", ptx_sha256=sha, by_mode=modes,
                           registers_by_mode={k: v["registers"] for k, v in modes.items()},
                           spill_bytes_by_mode={k: v["spill_stores"] + v["spill_loads"]
                                                for k, v in modes.items()},
                           stack=frame, spill_stores=st, spill_loads=ld)
    return list(unique.values())


def audit_sm103a():
    rows = []
    with patch.object(g45, "_WORK", _WORK):
        for provider in (*g45._providers(), g45):
            for row in provider.audit_sm103a():
                row["provider"] = provider._WAVE
                row.setdefault("target", "sm_103a")
                row.setdefault("spill_bytes_by_mode", dict.fromkeys(
                    row["registers_by_mode"], row["spill_stores"] + row["spill_loads"]))
                rows.append(row)
    return rows + _lever_ptx()


def files_sha256():
    vos = _SRC / "second_opt/vos"
    paths = dict(module=_MODULE, tests=_TESTS, harness=_HARNESS, models=vos / "models.py",
                 bank=vos / "object_bank_v1.py", attention_3d=vos / "attention_3d.py",
                 corr_kernels=vos / "corr_kernels.py", train_vos=vos / "train_vos.py",
                 acv_q2_sm103=vos / "sm103_speedups/acv_q2_sm103.py",
                 walnut=vos / "sm103_speedups/g13_walnut_fast_stack_v1.py",
                 train=vos.parent / "train.py", optimizers=vos.parent / "optimizers/common.py",
                 ptx_barrier_scan=_MODULE.with_name("ptx_barrier_scan.py"))
    for key, pattern in (("g25b1", "g25_1024_decoder_*"), ("g27a", "g27_1024_mxfp8_*"),
                         ("g27c", "g27_1024_conv_*"), ("g28c1", "g28c_flagship_*"),
                         ("g29_400m", "g29_400m_*"), ("g29_student", "g29_128m_*"),
                         *((f"g{n}", f"g{n}_*") for n in (30, 31, 32, 34, 35, 36, 37, 39, 42, 45))):
        paths[key], = _MODULE.parent.glob(pattern + ".py")
    paths.update({arm: _SRC.parent / "results_vos/specs" / spec for arm, spec in _SPECS.items()})
    paths.update({p.stem: p for p in (_SRC.parent / "tests").glob("test_pr2[bcdef]_*.py")})
    return {k: _sha(v) for k, v in paths.items()}



def _save(path, data):
    stage = _WORK / (path.name + ".stage")
    stage.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def _run(arm, variant, warmup, iters, label):
    name = f"{label}_{arm}_{variant}"
    print("Running", name, flush=True)
    cmd = [sys.executable, "-B", str(_MODULE), "--worker", arm, "--variant", variant,
           "--warmup", str(warmup), "--iters", str(iters)]
    log = _WORK / (name + ".log")
    with log.open("w") as stream:
        rc = subprocess.call(cmd, cwd=_WORK, stdout=stream, stderr=subprocess.STDOUT)
    rows = [json.loads(s.removeprefix("G49_RESULT ")) for s in log.read_text().splitlines()
            if s.startswith("G49_RESULT ")]
    if rc or len(rows) != 1:
        raise RuntimeError(f"worker failed, see {log}\n{log.read_text()[-2000:]}")
    row, = rows
    print(name, row["median_ms_per_step"], row["peak_alloc_GiB"], row["graph_breaks"], flush=True)
    _save(_WORK / (name + ".json"), row)
    return row


def _compare(arm, base, fast):
    keys = ("mode", "arm", "preset", "seed", "parameters", "graft_tensors", "optimizer",
            "model_ref_img_size", "chunk_carry_len", "writer_aux_weight", "fast_stack", "gpu")
    if any(base[k] != fast[k] for k in keys):
        raise ValueError("unpaired model, input stream, hardware or optimizer")
    cfg = _spec(arm)
    if (base["arm"] != arm or base["mode"] != cfg["objbank_mode"] or base["seed"] != cfg["seed"]
            or base["preset"] != cfg["model_preset"] or base["optimizer"] != cfg["optimizer"]
            or base["model_ref_img_size"] != int(cfg["model_ref_img_size"])
            or base["writer_aux_weight"] != float(cfg["objbank_writer_aux_weight"])
            or base["chunk_carry_len"] != int(cfg["chunk_carry_len"]) or not base["fast_stack"]):
        raise ValueError("wrong spec")
    for row in (base, fast):
        if (len(row[_LOSSES]) != 12 or len(row["step_ms"]) != 6
                or not all(math.isfinite(x) for x in row[_LOSSES])
                or not all(math.isfinite(x) and x > 0 for x in (*row["step_ms"], row["peak_alloc_GiB"]))
                or row["median_ms_per_step"] != statistics.median(row["step_ms"])
                or row["ms_per_step"] != statistics.mean(row["step_ms"])
                or row["graphs"] <= 0):
            raise ValueError("invalid timing or loss trace")
        bare = row["variant"] == "bare"
        if (row["g42_hits"] != (0 if bare else 24)
                or row["g45_hits"] != dict.fromkeys(g45._FAST, 0 if bare else 48)):
            raise ValueError("unexpected G42 or G45 launch count")
    b, f = base["median_ms_per_step"], fast["median_ms_per_step"]
    delta = max(abs(x - y) for x, y in zip(base[_LOSSES], fast[_LOSSES], strict=True))
    return dict(delta_ms_median=f - b, saved_ms_per_step=b - f, speedup=b / f,
                saved_GiB=base["peak_alloc_GiB"] - fast["peak_alloc_GiB"],
                max_abs_loss_delta=delta, graph_breaks=base["graph_breaks"] + fast["graph_breaks"])


def _decision(lever, pairs, regression):
    reasons = []
    if regression != "230 passed, 1 deselected":
        reasons.append("PR-2F regression gate")
    for arm in _ARMS[:2]:
        pair = pairs[arm]
        fast = pair[lever]
        stats = _compare(arm, pair["baseline"], fast)
        if fast["variant"] != lever or not fast["lever"]:
            raise ValueError("missing lever")
        if stats["graph_breaks"]:
            reasons.append(f"{arm} graph breaks")
        if stats["max_abs_loss_delta"] > _LOSS_LIMIT:
            reasons.append(f"{arm} loss delta exceeds 1e-4")
        if stats["saved_ms_per_step"] <= 0:
            reasons.append(f"{arm} no median speedup")
        activity = fast["activity"]
        if lever == "g27a":
            if any(n for key, n in activity.items() if "fallback" not in key):
                raise ValueError("unexpected MXFP8 activity in BF16 pilot")
            reasons.append(f"{arm} no standalone BF16 dSwiGLU dispatch")
        if lever.startswith("g27c") and not any(
                n for key, n in activity.items() if "fallback" not in key):
            reasons.append(f"{arm} no fast dispatch")
    return dict(keep=not reasons, rejected_for=reasons)


def _summarize(forward, reverse):
    result = {}
    for arm in _ARMS:
        pairs = forward[arm], reverse[arm]
        base = statistics.mean(p["baseline"]["median_ms_per_step"] for p in pairs)
        fast = statistics.mean(p["g49"]["median_ms_per_step"] for p in pairs)
        before = statistics.mean(p["baseline"]["peak_alloc_GiB"] for p in pairs)
        after = statistics.mean(p["g49"]["peak_alloc_GiB"] for p in pairs)
        result[arm] = dict(baseline_ms_per_step=base, g49_ms_per_step=fast,
                           saved_ms_per_step=base - fast, speedup=base / fast,
                           baseline_peak_GiB=before, g49_peak_GiB=after, saved_GiB=before - after,
                           max_abs_loss_delta=max(p["max_abs_loss_delta"] for p in pairs),
                           graph_breaks=sum(p["graph_breaks"] for p in pairs))
    return result



def _metadata(hashes):
    return dict(wave=_WAVE, version=_VERSION, files_sha256=hashes,
                source=str(_SRC), source_commit=_COMMIT[:7], source_revision=_COMMIT,
                baseline_commit="1210a62", baseline="G35 + G37 + G36 + G42 + G45",
                specs=dict(_SPECS), gpu_index=1, hw=1024, frames=16, mbs=2, ga=2,
                warmup=6, iters=6, max_abs_loss_delta_limit=_LOSS_LIMIT)


def _pilot_provenance(pairs, hashes):
    # Bind the complete set of raw worker results to one verified source tree.
    # Derived comparisons and decisions are recomputed separately.
    traces = {arm: {name: pairs[arm][name] for name in ("baseline", *_LEVERS)}
              for arm in _ARMS[:2]}
    raw = json.dumps(traces, sort_keys=True, allow_nan=False).encode()
    return dict(**_metadata(hashes), traces_sha256=hashlib.sha256(raw).hexdigest())


def _pilot(warmup, iters):
    hashes = _verify()
    pairs = {}
    for arm in _ARMS[:2]:
        pairs[arm] = {name: _run(arm, name, warmup, iters, "pilot") for name in ("baseline", *_LEVERS)}
    if _verify() != hashes:
        raise RuntimeError("sources changed during pilot")
    _save(_WORK / "pilot_provenance.json", _pilot_provenance(pairs, hashes))


def _check_pilot(pairs, provenance, hashes, gpu):
    if (set(pairs) != set(_ARMS[:2])
            or any(not {"baseline", *_LEVERS}.issubset(rows) for rows in pairs.values())
            or provenance != _pilot_provenance(pairs, hashes)):
        raise RuntimeError("stale G49 pilot provenance")
    g35, g37, g36, _ = g45._providers()
    waves = [g35._WAVE, g37._WAVE, g36._WAVE, g42._WAVE, g45._WAVE]
    for rows in pairs.values():
        base = rows["baseline"]
        if (base["variant"] != "baseline" or base["lever"] is not None or base["gpu"] != gpu
                or base["providers"][-5:] != waves
                or any(rows[name]["providers"] != base["providers"] for name in _LEVERS)):
            raise RuntimeError("incorrect five-wave pilot baseline")


def _pilot_evidence(regression, hashes, gpu):
    path = _WORK / "pilot_provenance.json"
    if not path.is_file():
        raise RuntimeError("missing G49 pilot provenance, run --pilot first")
    provenance = json.loads(path.read_text())
    pairs = {}
    for arm in _ARMS[:2]:
        pairs[arm] = {name: json.loads((_WORK / f"pilot_{arm}_{name}.json").read_text())
                      for name in ("baseline", *_LEVERS)}
    _check_pilot(pairs, provenance, hashes, gpu)
    for arm, rows in pairs.items():
        rows["comparisons"] = {name: _compare(arm, rows["baseline"], rows[name]) for name in _LEVERS}
    decisions = {name: _decision(name, pairs, regression[name]) for name in _LEVERS}
    return dict(arms=pairs, decisions=decisions, provenance=provenance,
                winners=[name for name, decision in decisions.items() if decision["keep"]])


def _pair(arm, rows):
    base, fast = rows["baseline"], rows["g49"]
    if base["variant"] != ("bare" if arm == _ARMS[0] else "baseline") or fast["variant"] != "master":
        raise RuntimeError("wrong paired variants")
    info = fast["providers"]
    if (info["wave"] != _WAVE or info["version"] != _VERSION
            or info["enable_bank"] != (arm != _ARMS[0]) or set(info["levers"]) != set(_WINNERS)
            or (arm == _ARMS[0] and info["checkpoints"] != list(_BANK_FREE_CHECKPOINTS))
            or (arm != _ARMS[0] and len(info["checkpoints"]) != 4)
            or (arm == _ARMS[0] and base["providers"])
            or (arm != _ARMS[0] and info["stack"] != base["providers"])):
        raise RuntimeError("incorrect provider set")
    stats = _compare(arm, base, fast)
    if stats["max_abs_loss_delta"] > _LOSS_LIMIT or stats["graph_breaks"]:
        raise RuntimeError(f"{arm} parity gate failed {stats}")
    return dict(order=list(rows), **rows, **stats)


def _verify():
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("module must predate tests")
    if (_SRC.parent / ".mirrored_commit").read_text().strip() != _COMMIT:
        raise RuntimeError("PR-2F source changed")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_REPO):
        raise RuntimeError("tracked changes present")
    return files_sha256()


def _validate(report):
    hashes = _verify()
    if (any(report.get(k) != v for k, v in _metadata(hashes).items())
            or report.get("stale_sections") != [] or "GB300" not in report.get("gpu", "")):
        raise RuntimeError("stale G49 report")
    for tree in _TREES:
        if not re.fullmatch(r"[1-9]\d* passed(?:, \d+ skipped)?", report["pytest_cpu_" + tree]):
            raise RuntimeError(f"incomplete CPU gate for {tree}")
    if (not re.fullmatch(r"[1-9]\d* passed", report["pytest_gpu1_pr2f"])
            or report["regression"] != dict.fromkeys(_REGRESSIONS, "230 passed, 1 deselected")):
        raise RuntimeError("incomplete tests")
    pilot = report["pilot"]
    _check_pilot(pilot["arms"], pilot.get("provenance"), hashes, report["gpu"])
    for arm in _ARMS[:2]:
        pairs = pilot["arms"][arm]
        if (set(pairs) != {"baseline", "comparisons", *_LEVERS}
                or pairs["comparisons"] != {k: _compare(arm, pairs["baseline"], pairs[k]) for k in _LEVERS}):
            raise RuntimeError("incorrect pilot comparison")
    decisions = {name: _decision(name, pilot["arms"], report["regression"][name]) for name in _LEVERS}
    winners = [k for k, v in decisions.items() if v["keep"]]
    if pilot["decisions"] != decisions or pilot["winners"] != winners or tuple(winners) != _WINNERS:
        raise RuntimeError("different lever selection")
    audits = report["audit_sm103a"]
    required = ("_g45_", "_g25_", "_g29_gelu_recompute_kernel", "_g27_stem_", "_g27_cadamw_")
    if not all(any(r["kernel"].startswith(prefix) for r in audits) for prefix in required):
        raise RuntimeError("missing PTX audit")
    for row in audits:
        if (row["target"] != "sm_103a" or row["spill_bytes_by_mode"] != dict.fromkeys(g42._MODES, 0)
                or any(row[k] for k in ("stack", "spill_stores", "spill_loads"))
                or any(row["registers_by_mode"][m] <= 0 for m in g42._MODES)):
            raise RuntimeError("PTX gate failed")
    for section, order in (("arms", ["baseline", "g49"]), ("reverse_order_checks", ["g49", "baseline"])):
        if set(report[section]) != set(_ARMS):
            raise RuntimeError("missing paired results")
        for arm, pair in report[section].items():
            if (pair["baseline"]["gpu"] != report["gpu"]
                    or pair != _pair(arm, {key: pair[key] for key in order})):
                raise RuntimeError("incorrect paired summary")
    summary = _summarize(report["arms"], report["reverse_order_checks"])
    if (report["summary"] != summary
            or report["max_abs_loss_delta"] != max(v["max_abs_loss_delta"] for v in summary.values())
            or report["graph_breaks"] != 0):
        raise RuntimeError("incorrect aggregate")


def _bench(args):
    import triton

    hashes = _verify()
    gpu = g42._gpu()
    if not args.reuse_pilot:
        _pilot(args.warmup, args.iters)
    gates = _cpu_evidence(hashes, reuse=args.reuse_pilot)
    pilot = _pilot_evidence(gates["regression"], hashes, gpu)
    _save(_WORK / "pilot_summary.json", pilot)
    if tuple(pilot["winners"]) != _WINNERS:
        raise RuntimeError(f"pilot differs from {_VERSION} selection {pilot['winners']}")
    report = dict(
        **_metadata(hashes), stale_sections=[], gpu=gpu,
        pilot=pilot, arms={}, reverse_order_checks={}, **gates,
        verification=dict(
            scratch=str(_WORK), python=sys.executable + " -B", torch=torch.__version__,
            triton=triton.__version__, ptxas=g42._MODES,
            gpu_guard=("flock -E 98 -w 3600 /tmp/gb300_gpu1.lock "
                       "/home/catid/hnet/video/safe_run_guarded.sh --mem-max 160G --mem-high 128G "
                       "--oom-adj 500 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "
                       "TRITON_DEFAULT_FP_FUSION=1 PYTHONDONTWRITEBYTECODE=1"),
            regression="PR-2B through PR-2F on ddfe4af, CPU with oneDNN disabled. test_v269_specs requires the absent external /home/catid/second launcher and donor files.",
            g39="Fast G39 v4 teacher and student held throughout the local suite, in both install orders.",
            bank_free="G37 arithmetic and S2 checkpoint, G42 and G45. On the B6 control, all four G37 regions gave a 0.006200671195983887 loss delta. Three decoder regions gave 0.0007429122924804688. S2 alone and arithmetic alone each gave 0.0. Only the S2 configuration is timed in the final pairs.",
            banked="All four G37 regions. No G25 or G27 candidate qualified. Any timing difference on A1b and A1d includes run-to-run variation.",
            g27a="G27-A dSwiGLU is coupled to MXFP8. Probe its shared wrapper with no FP8Linear conversion, TMA dualquant or Hyena W13. No BF16 fast path is available.",
            pilot="Each lever alone on the same five-wave baseline. Require active dispatch, lower median on both arms, <=1e-4 max loss difference, zero graph breaks and 230 local passes.",
            workload="Pinned G31 synthetic resident clips with fresh seeded weights, BF16 autocast, FP8 SDPA, fixed LR and regional fullgraph compilation. Single GPU, no donor, data pipeline, DDP or EMA. B6 uses one independent clip per microbatch. A1b and A1d carry across three consecutive clips.",
            paired="Fresh processes, six warmups then six CUDA-synchronized wall times per optimizer step. Compare all 12 losses, including warmup. Peak allocated GiB measured after warmup. Bare B6 includes the spec's native Walnut fast stack.",
            summary="Arithmetic mean of the two order-specific medians and of their peak allocations. Positive savings mean lower time or memory. Signed delta_ms_median is G49 minus baseline.",
            g46="Optional context manager hook disabled in the timed comparisons.",
            diagnostics="Some subprocesses print nanobind reference-count warnings during interpreter shutdown. Require zero exit status and a complete result.",
        ))
    report["pytest_gpu1_pr2f"] = _pytest("gpu1", _SRC, gpu=True)
    for key, order in (("arms", ("baseline", "g49")), ("reverse_order_checks", ("g49", "baseline"))):
        for arm in _ARMS:
            variants = dict(baseline="bare" if arm == _ARMS[0] else "baseline", g49="master")
            runs = {k: _run(arm, variants[k], args.warmup, args.iters, key) for k in order}
            pair = report[key][arm] = _pair(arm, runs)
            print(key, arm, pair["saved_ms_per_step"], pair["saved_GiB"], pair["max_abs_loss_delta"],
                  flush=True)
            _save(_WORK / "progress.json", report)
    report["summary"] = _summarize(report["arms"], report["reverse_order_checks"])
    report["max_abs_loss_delta"] = max(v["max_abs_loss_delta"] for v in report["summary"].values())
    report["graph_breaks"] = sum(v["graph_breaks"] for v in report["summary"].values())
    report["audit_sm103a"] = audit_sm103a()
    _validate(report)
    _save(_OUTPUT, report)
    if _OUTPUT.stat().st_mtime_ns <= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("benchmark must postdate tests")
    _validate(json.loads(_OUTPUT.read_text()))



def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--cpu-gates", action="store_true")
    p.add_argument("--reuse-pilot", action="store_true",
                   help="continue the current locked session from --pilot traces in scratch")
    p.add_argument("--variant", choices=("bare", "baseline", "master", *_LEVERS))
    p.add_argument("--warmup", type=int, default=6, choices=[6])
    p.add_argument("--iters", type=int, default=6, choices=[6])
    args = p.parse_args()
    if args.cpu_gates:
        _cpu_evidence(_verify())
    elif args.audit:
        print(json.dumps(audit_sm103a(), indent=2))
    elif args.worker:
        result = _worker(args.worker, args.variant, args.warmup, args.iters)
        print("G49_RESULT " + json.dumps(result, allow_nan=False), flush=True)
    elif args.pilot:
        _pilot(args.warmup, args.iters)
    else:
        _bench(args)


if __name__ == "__main__":
    main()
