"""Wave G55-Walnut-Native-Production-EntryPoint-SM103 v1.

Put the live Walnut src directory on PYTHONPATH. Acquire the training lease
after Walnut's base fast stack and before regional compile/DDP. Hold it through
backward and optimizer.step(). For distillation, pass a loaded teacher and a
causal student (optionally static DDP) and carry result.next_state explicitly.

    with install_walnut_production_stack(model, optimizer, mode="train_t16"):
        train(model, optimizer)

    with build_walnut_stage3_bridge(teacher, student) as kd:
        result = kd(frames, prompt)
        result.loss.backward()

The --bench replay uses the marker-free simulation in cache/tmp_g55. Run it
under the outer guarded GPU1 lock. --cpu and --validate need no visible GPU.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from functools import partial
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

_WAVE = "G55-Walnut-Native-Production-EntryPoint-SM103"
_VERSION = "v1"
_DEFAULT_PIN = "pr2g_v6_b79454a"
UPSTREAM_PINS = {
    "pr2g_v6_b79454a": {
        "second_opt.vos.attention_3d": "67896d20f6d7f2d1988af63d4d821dfb4b5f0d1564dbb25878b1ea2184bc0d6c",
        "second_opt.vos.object_bank_v1": "6d46be9d028132290155f6b2d4c3e47f4b47dd869bff005f1407fab8408c51f3",
        "second_opt.vos.models": "9288bedead631ba988ae1bd99af874a9be2b666cda945f5aaa4ccb3cdbded6e2",
        "second_opt.vos.corr_kernels": "9f4e383e29e54b2f1250b22f4c1c089fff1acbcc71380ae1447bcc44e28ad590",
        "second_opt.vos.sm103_speedups.hyena_a_to_h_and_seam_fusions":
            "ab0abbd22327ccd46541d32f1c2542692a50de9d7f794cd56efea83be73a1d1a",
        "second_opt.vos.hyena_nd": "c2b06c4207eedc6d6b6574ca2ca0654cda1af5334066c7b122b15ecb65f3be87",
    },
}
_REQUIRED = frozenset(UPSTREAM_PINS[_DEFAULT_PIN])
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_CACHE = _REPO.parent / "cache"
_WORK = _CACHE / "tmp_g55"
_SIM = _WORK / "sim_live_walnut"
_OUTPUT = _REPO.parent / "walnut_h4k4_runs/g55_walnut_native_production_entrypoint_gb300_bench.json"


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_digest(name, path, expected):
    try:
        actual = _sha(path)
    except OSError as exc:
        raise RuntimeError(f"{name} expected SHA-256 {expected}, actual unavailable at {path}") from exc
    if actual != expected:
        raise RuntimeError(f"{name} expected SHA-256 {expected}, actual SHA-256 {actual} at {path}")
    return actual


def _source():
    spec = importlib.util.find_spec("second_opt")
    if spec is None or not spec.origin:
        raise RuntimeError("put the live Walnut src directory on PYTHONPATH")
    return Path(spec.origin).resolve().parents[1]


def verify_walnut_upstream_hashes(pin=_DEFAULT_PIN, *, allow_live_repo=True):
    """Return fresh SHA-256 values keyed by fully qualified module name.

    A live checkout needs only the importable package. False also restricts
    its location to the local release cache. Neither option consults Git.
    """
    if type(allow_live_repo) is not bool:
        raise TypeError("allow_live_repo must be a bool")
    pins = UPSTREAM_PINS.get(pin)
    if not pins or not _REQUIRED.issubset(pins):
        raise ValueError(f"unknown or incomplete Walnut pin {pin!r}")
    root = _source()
    if not allow_live_repo and root != (_CACHE / "walnut_pr2g_src/src").resolve():
        raise RuntimeError(f"live Walnut source disabled for {root}")
    # Check in registry order regardless of which dependencies have already
    # loaded. Preflight the rest before executing any additional imports.
    paths = {name: root.joinpath(*name.split(".")).with_suffix(".py") for name in pins}
    actual = {}
    for name, path in paths.items():
        file = getattr(sys.modules[name], "__file__", None) if name in sys.modules else path
        if not file:
            raise RuntimeError(f"{name} expected SHA-256 {pins[name]}, actual unavailable")
        actual[name] = _check_digest(name, Path(file).resolve(), pins[name])
    for name, path in paths.items():
        mod = importlib.import_module(name)
        live = Path(mod.__file__).resolve()
        if (live != path or mod.__name__ != name or not getattr(mod.__spec__, "origin", None)
                or Path(mod.__spec__.origin).resolve() != live):
            raise RuntimeError(f"mixed Walnut source for {name}, expected {path}, actual {live}")
    for name, mod in tuple(sys.modules.items()):
        if name.startswith("second_opt.") and (file := getattr(mod, "__file__", None)):
            if not Path(file).resolve().is_relative_to(root / "second_opt"):
                raise RuntimeError(f"mixed Walnut source for {name} at {file}")
    return actual


def _providers():
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g51_pr2g_v11_bank_writer_and_master_stack_sm103 as g51,
        g52_pr2g_stage3_live_kd_sm103 as g52,
        g53_pr2g_t24_t32_and_g24a1_sm103 as g53,
    )
    g46 = g51.g46
    if ((g51._VERSION, g52._VERSION, g53._VERSION, g46._VERSION, g51.g49._VERSION)
            != ("v2", "v4", "v2", "v3", "v2")
            or g52.g51 is not g51 or g53.g46 is not g46 or g52.bank is not g51.bank
            or g53.ck is not g46.g45.ck or g46.g35.attention_3d is not g46.attn
            or g46.g26a.FlashAttention3D is not g46.attn.FlashAttention3D
            or g46.g26a.VOSHybridBlock is not g46.models.VOSHybridBlock
            or any(m is None or m is not sys.modules.get(m.__name__) for m in g46._UPSTREAM.values())):
        raise RuntimeError("incompatible or mixed Walnut providers, require G51 v2, G52 v4 and G53 v2")
    return g51, g52, g53


def strip_objbank_state_dict(state_dict):
    """Return an ordered, shallow copy suitable for strict mode='none' load.

    Only exact module path components match. Preserve tensor storage,
    wrapper prefixes and PyTorch module version metadata on retained keys.
    """
    def keep(path):
        return not {"objbank_mid", "objbank_dec"}.intersection(path.split("."))

    out = OrderedDict((k, v) for k, v in state_dict.items() if keep(k))
    if hasattr(state_dict, "_metadata"):
        out._metadata = OrderedDict((k, v) for k, v in state_dict._metadata.items() if keep(k))
    return out


_TRAINING = None


class _TrainingLease:
    def __init__(self, state):
        self._state = state
        self._lock = state["lock"]
        self.report = state["report"].copy()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def active(self):
        with self._lock:
            return self._state is not None and self._state is _TRAINING and self._state["active"]()

    def close(self):
        with self._lock:
            state, self._state = self._state, None
            if state is not None and state is _TRAINING:
                state["refs"] -= 1
                if state["refs"] == 0:
                    uninstall_walnut_production_stack()

    uninstall = close


def uninstall_walnut_production_stack():
    """Release all G55 training leases. Existing bridges retain their own scopes."""
    global _TRAINING
    state = _TRAINING
    if state is None:
        return
    with state["lock"]:
        if state is _TRAINING:
            _TRAINING = None
            state["stack"].close()


def walnut_production_status():
    state = _TRAINING
    if state is not None:
        with state["lock"]:
            if state is _TRAINING:
                return dict(state["report"], installed=True, refs=state["refs"], active=state["active"]())
    return dict(installed=False, active=False, refs=0)


def install_walnut_production_stack(model=None, optimizer=None, *, mode="train_t16", enable_bank=None,
                                    enable_g46=True, enable_g24a1=False, allow_live_repo=True,
                                    pin=_DEFAULT_PIN):
    """Acquire a refcounted G51 or G53 lease, immediately or as a context.

    The bank defaults to the model's config. Long-horizon G53 requires
    bank-free training and its G46 trunk. G24-A1 is always opt-in.
    """
    global _TRAINING
    if mode not in ("train_t16", "train_long_horizon"):
        raise ValueError(f"unknown training mode {mode!r}")
    banked = getattr(getattr(model, "config", None), "objbank_mode", None) not in (None, "none")
    if enable_bank is None:
        enable_bank = banked
    if any(type(flag) is not bool for flag in (enable_bank, enable_g46, enable_g24a1)):
        raise TypeError("enable_bank, enable_g46 and enable_g24a1 must be booleans")
    if banked and not enable_bank:
        raise ValueError("banked model requires enable_bank=True")
    if mode == "train_long_horizon" and (enable_bank or not enable_g46):
        raise ValueError("G53 requires bank-free training and enable_g46=True")
    if enable_g24a1 and not enable_g46:
        raise ValueError("G24-A1 requires enable_g46=True")
    verify = partial(verify_walnut_upstream_hashes, pin, allow_live_repo=allow_live_repo)
    verify()
    g51, _, g53 = _providers()
    g46 = g51.g46
    options = dict(mode=mode, enable_bank=enable_bank, enable_g46=enable_g46, enable_g24a1=enable_g24a1,
                   pin=pin, allow_live_repo=allow_live_repo, wave=_WAVE, version=_VERSION)
    # G51, G53, G49 and G46 serialize provider changes with this same RLock.
    # Replace only the release-specific checks, and only during acquisition.
    with g46._LOCK, ExitStack() as stack:
        if _TRAINING is not None:
            state = _TRAINING
            if (model is not state["model"] or optimizer is not state["optimizer"]
                    or options != state["report"] or not state["active"]()):
                raise RuntimeError("close the existing G55 training stack before changing providers")
            state["refs"] += 1
            return _TrainingLease(state)
        if mode == "train_long_horizon":
            with patch.object(g53, "_check_source", verify):
                owner = stack.enter_context(g53.install_g53(model, optimizer, enable_g24a1=enable_g24a1))

            def active():
                return g53._ACTIVE is owner and g53.g53_status()["active"]
        else:
            with patch.object(g51, "_verify", verify):
                master = stack.enter_context(g51.install_pr2g_master_stack(
                    model, optimizer, enable_bank, enable_g46=enable_g46 and not enable_g24a1))
            if enable_g24a1:
                # G51's standard lease insists on precisely the two G26 levers.
                # Use its trunk-free lease and the same G46 + BF16 correction.
                with patch.object(g46, "_verify", verify):
                    stack.enter_context(g46.install_pr2f_trunk_stack(model, optimizer, enable_g24a1=True))
                slot = "_g26_bf16_norm1_asymkv_qkv_bwd"
                backward = g51._qkv_backward(getattr(g46.g26a, slot))
                g51.g49._swap(stack, g46.g26a, slot, backward)
                trunk = g46._current

            def active():
                return master.active and (not enable_g24a1 or (
                    g46._current is trunk and g46.g46_status()["active"] and getattr(g46.g26a, slot) is backward))

        if not active():
            raise RuntimeError("inactive Walnut provider")
        _TRAINING = dict(model=model, optimizer=optimizer, report=options, refs=1,
                         active=active, stack=stack.pop_all(), lock=g46._LOCK)
        return _TrainingLease(_TRAINING)


_BRIDGES = {}


def _bridge_lease(owner, lock):
    # G52's forward state lives in the caller's explicit carry. Give each
    # caller its own closed flag and ExitStack but share the runner, G29
    # guards and execution lock. This also preserves the native compile API.
    lease = copy(owner)
    lease._stack = ExitStack()
    _BRIDGES[owner] += 1

    @lease._stack.callback
    def release():
        with lock:
            _BRIDGES[owner] -= 1
            if not _BRIDGES[owner]:
                del _BRIDGES[owner]
                owner.close()

    return lease


def build_walnut_stage3_bridge(teacher, student, *, fast=True, fused_writer=None,
                               allow_live_repo=True, pin=_DEFAULT_PIN):
    """Lease G52's callable Stage-3 bridge. Matching pairs share one runner."""
    if type(fast) is not bool or (fused_writer is not None and type(fused_writer) is not bool):
        raise TypeError("fast and fused_writer must be boolean flags")
    verify_walnut_upstream_hashes(pin, allow_live_repo=allow_live_repo)
    g51, g52, g53 = _providers()
    g46 = g51.g46
    with g46._LOCK, ExitStack() as stack:
        for owner in _BRIDGES:
            if owner.teacher is teacher and owner.student is student:
                if owner.fast != fast or owner.fused_writer != (fast if fused_writer is None else fused_writer):
                    raise RuntimeError("close the active Stage-3 bridge before changing options")
                return _bridge_lease(owner, g46._LOCK)
            if owner.teacher is teacher or owner.student is student:
                raise RuntimeError("model already belongs to a different Stage-3 pair")
        try:
            bridge = stack.enter_context(g52.Stage3LiveKDBridge(
                teacher, student, fast=fast, fused_writer=fused_writer))
        finally:
            # G29 may import lab G1 and re-register its torch op even on
            # failure. G52 overrides G39.__init__, bypassing G53's callback.
            trunk = g46._current
            lab = sys.modules.get(g46.__package__ + ".hyena_a_to_h_and_seam_fusions")
            if g53._ACTIVE is not None and g53._ACTIVE.owns_trunk():
                trunk.bind_lab_g1()
            elif (trunk is not None and lab is not None and "g26b" in trunk.levers
                  and not any(owner is lab for owner, _, _ in trunk.patches)):
                trunk.bind(lab, "_impl_pre_fft_btchw_saved_bwd", g46._prefft)
        _BRIDGES[bridge] = 0
        stack.callback(_BRIDGES.pop, bridge)
        lease = _bridge_lease(bridge, g46._LOCK)
        stack.pop_all()
        return lease


# Replay and evidence. No path or environment changes on library import.
_CASES = {
    "train_t16_a0": ("train_t16", "a0_control"),
    "train_t16_a1b": ("train_t16", "a1b_pos_bank"),
    "train_long_horizon": ("train_long_horizon", "a0_control"),
    "stage3_live_kd_soup5": ("stage3_live_kd", "soup5_bank_free"),
    "stage3_live_kd_a1b": ("stage3_live_kd", "a1b_v11_gates"),
}
_ORDERS = {"forward": ("baseline", "production"), "reverse": ("production", "baseline")}
_WARMUP = _ITERS = 4
_TREES = dict(pr2g=_SIM / "src",
              **{t: _CACHE / f"walnut_{t}_src/src" for t in ("pr2f", "pr2e", "pr2d", "pr2c", "pr2b")},
              fv3=_CACHE / "walnut_fv3_src", b300=_REPO / "b300_400m_scratch/src")
_GUARD = ("flock -E 98 -w 3600 /tmp/gb300_gpu1.lock /home/catid/hnet/video/safe_run_guarded.sh "
          "--mem-max 160G --mem-high 128G --oom-adj 500 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID "
          "CUDA_VISIBLE_DEVICES=1 TRITON_DEFAULT_FP_FUSION=1 PYTHONDONTWRITEBYTECODE=1")


def _environment():
    _WORK.mkdir(exist_ok=True, parents=True)
    for key, sub in (("TMPDIR", ""), ("TMP", ""), ("TEMP", ""), ("TRITON_HOME", ""),
                     ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                     ("TORCH_EXTENSIONS_DIR", "extensions"), ("XDG_CACHE_HOME", "xdg"),
                     ("CUDA_CACHE_PATH", "cuda")):
        os.environ[key] = str(_WORK / sub)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    paths = [str(_SIM / "src"), str(_SIM), str(_REPO), str(_TESTS.parent)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    sys.dont_write_bytecode = True


def _paths():
    g51, g52, g53 = _providers()
    src = _source()
    # Reuse G51's inventory with the actual release tree, including its
    # six regression files, v302 recipes and the pinned G31 replay.
    with g51._LOCK, patch.object(g51, "_SRC", src):
        paths = g51._paths()
    paths.update(module=_MODULE, tests=_TESTS, g51=g51._MODULE, g52=Path(g52.__file__), g53=g53._MODULE,
                 g34=Path(g52.g34.__file__), g39=Path(g52.g39.__file__), fork_fixture=g51._TESTS,
                 student=_MODULE.with_name("phase7_128m_online_distill.py"),
                 stream=_MODULE.with_name("g28_128m_o1_stream_sm103.py"),
                 soup5_bank_free=g52._spec_path("soup5_bank_free"),
                 launcher=src.parent / "scripts/run_vos_study.py",
                 evaluator=src.parent / "results_vos/eval_vos_streaming.py",
                 acv_q2_sm103=src / "second_opt/vos/sm103_speedups/acv_q2_sm103.py")
    for arm in ("a0_control", "a1b_pos_bank"):
        paths["v294_" + arm] = src.parent / "results_vos/specs" / f"pr2g_screen4k_v294_{arm}.json"
    return paths


def files_sha256():
    verify_walnut_upstream_hashes()
    return {name: _sha(path) for name, path in _paths().items()}


def _sources():
    if _source() != _SIM / "src" or (_SIM / ".mirrored_commit").exists():
        raise RuntimeError("expected marker-free sim_live_walnut")
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("tests must postdate the module")
    hashes = files_sha256()
    g51, _, _ = _providers()
    pins = dict(g51._PINS,
                g51="e232d035205a2fc2f0b40b61645fb30e9c38e17f137f35535eff3bd601c80f02",
                g52="9d7fafc4d87fba83143c54140f9166fbbc9eea4e06a35ec4e704af18355ac03d",
                g53="9975b4aadcd6921340371985dc376493d67608074b0eea0bcf33164f4858bffd")
    for name, digest in pins.items():
        if hashes[name] != digest:
            raise RuntimeError(f"{name} expected SHA-256 {digest}, actual SHA-256 {hashes[name]}")
    return hashes


def _training(mode, arm, fast):
    import torch
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._dynamo.utils import counters, graph_break_reasons
    from torch._functorch import config

    g51, _, g53 = _providers()
    banked = arm == "a1b_pos_bank"
    with (patch.object(g51, "_SRC", _source()), patch.object(g51, "_WORK", _WORK),
          patch.object(g51, "_verify", verify_walnut_upstream_hashes)):
        h = g51._harness(_WARMUP, _ITERS)
        cfg = g51._spec(arm)
    if mode == "train_long_horizon":
        h.T, h.MBS, h.GA = 24, 1, 4
    h.spec = lambda _: dict(cfg, micro_batch_size=h.MBS, grad_accum=h.GA)
    build, create, apply = h.build, h.optimizer, walnut.apply_walnut_fast_stack_v1
    models = g51.g46.models
    update = models._update_objbank_output
    probe = g51._WriterProbe()
    held = {}

    def observe(config, *args, **kwargs):
        if not banked or not config.objbank_v11_gates:
            raise RuntimeError("unexpected writer dispatch")
        if fast and g51.bank.update_object_bank_post_chunk is not g51.update_object_bank_post_chunk:
            raise RuntimeError("G51 writer lost")
        probe.calls += 1
        if probe.calls <= _WARMUP * h.GA:
            with probe:
                return update(config, *args, **kwargs)
        return update(config, *args, **kwargs)

    def build_model(cfg, device):
        model, partition = build(cfg, device)
        if bool(model.config.objbank_v11_gates) != banked:
            raise RuntimeError("wrong v1.1 configuration")
        held.update(cfg=cfg, partition=partition)
        return model, partition

    def after_walnut(model, *args, **kwargs):
        handle = apply(model, *args, **kwargs)
        opt = held["opt"] = create(held["cfg"], held["partition"])
        if fast:
            stack.enter_context(install_walnut_production_stack(model, opt, mode=mode, enable_bank=banked))
        return handle

    h.build = build_model
    h.optimizer = lambda *_: held["opt"]
    counters.clear()
    graph_break_reasons.clear()
    with (ExitStack() as stack, patch.object(walnut, "apply_walnut_fast_stack_v1", after_walnut),
          patch.object(models, "_update_objbank_output", observe), config.patch(backward_pass_autocast="off")):
        row = h.run_arm(arm, False)
        row.update(hw=h.HW, frames=h.T, mbs=h.MBS, ga=h.GA, objbank_v11_gates=banked,
                   graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
                   unique_graphs=counters["stats"]["unique_graphs"], bank_calls=probe.calls,
                   probed_bank_ops=probe.ops, bank_item_syncs=probe.scalars, bank_dynamic_reads=probe.dynamic,
                   g55=walnut_production_status(), g51=g51.g51_status(), g53=g53.g53_status(),
                   g46=g51.g46.g46_status(), g42_hits=g51.g42.g42_status()["hits"],
                   g45_hits=g51.g45.g45_status()["kernel_hits"])
    if any(fn()["installed"] for fn in (walnut_production_status, g51.g51_status, g53.g53_status,
                                         g51.g46.g46_status, g51.g49.g49_status)):
        raise RuntimeError("training provider leaked")
    return row


def _distillation(arm, fast):
    import torch
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    _, g52, _ = _providers()
    torch.manual_seed(5200)
    banked = arm == "a1b_v11_gates"
    teacher = g52.build_teacher(arm, "cuda")
    student = g52.build_student("cuda", size=1024).train()
    opt = torch.optim.SGD(student.parameters(), lr=1e-4, foreach=True)
    video = torch.empty(2, 24 if banked else 16, 3, 1024, 1024, device="cuda").uniform_(-1, 1)
    prompt = (video[:, 0, :1] > 0).float()
    windows = list(g52.sliding_windows(video)) if banked else [(video, None, 15)]
    audit, times, losses = {}, [], []
    if fast and banked:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            audit = g52._audit_writer(teacher, windows, prompt)
    with build_walnut_stage3_bridge(teacher, student, fast=fast) as bridge:
        for index in range(_WARMUP + _ITERS):
            state, clocks, values = None, [], []
            torch.cuda.synchronize()
            if index == _WARMUP:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for frames, supervision, n in windows:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = bridge(frames, prompt, state, supervise_frame_mask=supervision, objbank_update_last_n=n)
                state = result.next_state
                if banked:
                    clocks.append(state.global_frame_step)
                elif state is not None:
                    raise RuntimeError("bank-free teacher returned carry")
                values.append(result.loss.detach())
                result.loss.backward()
                if fast:
                    g29.finalize_g29_qm_grads(student)
                opt.step()
                del result
            torch.cuda.synchronize()
            if index >= _WARMUP:
                times.append(1000 * (time.perf_counter() - start))
            losses.append(torch.stack(values).tolist())
            if clocks:
                observed = torch.stack(clocks, dim=1).tolist()
                if any(row != [15, 19, 23] for row in observed):
                    raise RuntimeError(f"incorrect teacher clocks {observed}")
                audit["bank_clocks"] = observed[0]
        peak = torch.cuda.max_memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            leak = max(g52.g34._future_leak(student, x, prompt) for x, _, _ in windows)
    if not banked:
        audit["online_student_max_abs"] = g52._online_error(student, video, prompt)
    if not bridge._closed or g52._users:
        raise RuntimeError("Stage-3 bridge leaked")
    return dict(mode=bridge.mode, hw=1024, frames=16, mbs=2, seed=5200, objbank_v11_gates=banked,
                fast=bridge.fast, episode_ms=times, median_ms_per_episode=statistics.median(times),
                peak_alloc_GiB=peak / 2**30, warmup_and_measured_losses=losses, future_frame_max_abs=leak,
                objbank_update_last_n=list(g52.FRONTIERS) if banked else [], **audit)


def _worker(case, variant):
    hashes = _sources()
    g51, _, _ = _providers()
    gpu = g51.g42._gpu()
    mode, arm = _CASES[case]
    fast = variant == "production"
    row = _distillation(arm, fast) if mode == "stage3_live_kd" else _training(mode, arm, fast)
    if _sources() != hashes:
        raise RuntimeError("source change during replay")
    row.update(case=case, entrypoint=mode, arm=arm, variant=variant, gpu=gpu, source=str(_source()),
               warmup=_WARMUP, iters=_ITERS, source_digest=g51._digest(hashes))
    print("G55_RESULT", json.dumps(row, allow_nan=False), flush=True)


def _run(label, args, *, tree=None, gpu=False):
    tree = tree or _SIM / "src"
    paths = (tree, tree.parent, _REPO, _TESTS.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("G55_GPU_EVIDENCE", None)
    if label == "gpu1":
        env["G55_GPU_EVIDENCE"] = str(_WORK / "gpu_evidence.json")
    log = _WORK / f"{label}.log"
    with log.open("w") as stream:
        rc = subprocess.call([sys.executable, "-B", *args], cwd=_WORK, env=env, stdout=stream,
                             stderr=subprocess.STDOUT)
    out = log.read_text()
    if rc == 1 and label.startswith("unmodified_") and all(fragment in out for fragment in (
            "1 failed, 317 passed, 1 deselected", "::test_pr2g_matched_4k_v294_screen_specs_parity",
            "FileNotFoundError: Fork directory does not exist", "fork_step179817")):
        print(label, "317 passed, missing external fork_step179817", flush=True)
        return "1 failed, 317 passed, 1 deselected"
    if not rc:
        if "--worker" in args:
            line, = [s for s in out.splitlines() if s.startswith("G55_RESULT ")]
            return json.loads(line.removeprefix("G55_RESULT "))
        result = re.search(r"^(\d+ passed(?:, \d+ (?:skipped|deselected))?)(?:, \d+ warnings?)? in ", out, re.M)
        if result:
            print(label, result[1], flush=True)
            return result[1]
    raise RuntimeError(f"{label} failed, see {log}\n{out[-2800:]}")


def _pytest(label, tree=None, gpu=False):
    return _run(label, ["-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", str(_TESTS)],
                tree=tree, gpu=gpu)


def _regression(arm, fixture):
    script = (f"import {_TESTS.stem} as t; "
              f"raise SystemExit(t.run_upstream({arm!r}, fixture={fixture!r}))")
    return _run(("fixture_" if fixture else "unmodified_") + arm, ["-c", script])


def _save(path, obj):
    stage = _WORK / (path.name + ".stage")
    stage.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def _cpu():
    hashes = _sources()
    with ThreadPoolExecutor(max_workers=5) as pool:
        regress = {(a, f): pool.submit(_regression, a, f)
                   for a in ("a0_control", "a1b_pos_bank") for f in (False, True)}
        tests = {t: pool.submit(_pytest, "cpu_" + t, path) for t, path in _TREES.items()}
        report = {"pytest_cpu_" + t: f.result() for t, f in tests.items()}
        report["regression"] = {
            arm: dict(unmodified=regress[arm, False].result(), local_fork_fixture=regress[arm, True].result())
            for arm in ("a0_control", "a1b_pos_bank")}
    report.update(files_sha256=hashes,
                  regression_scope="PR-2B through PR-2G with G55 installed. test_v269_specs needs the external "
                                   "launcher and is deselected. The local v294 fixture supplies an eight-rank "
                                   "test fork for fork_step179817. It does not verify production donor weights.")
    if _sources() != hashes:
        raise RuntimeError("source change during CPU tests")
    _check_cpu(report)
    _save(_WORK / "cpu.json", report)
    return report


def _check_cpu(report):
    for tree in _TREES:
        if not re.fullmatch(r"[1-9]\d* passed(?:, \d+ skipped)?", report["pytest_cpu_" + tree]):
            raise ValueError(f"incomplete CPU tests for {tree}")
    for arm in ("a0_control", "a1b_pos_bank"):
        reg = report["regression"][arm]
        full = "318 passed, 1 deselected"
        if reg["unmodified"] not in (full, "1 failed, 317 passed, 1 deselected") or reg["local_fork_fixture"] != full:
            raise ValueError(f"incomplete regression for {arm}")


def _check_row(row, case, variant, digest):
    g51, g52, g53 = _providers()
    mode, arm = _CASES[case]
    kd = mode == "stage3_live_kd"
    long = mode == "train_long_horizon"
    fast = variant == "production"
    banked = "a1b" in arm
    expected = dict(case=case, entrypoint=mode, arm=arm, variant=variant, source_digest=digest,
                    source=str(_SIM / "src"), hw=1024, frames=24 if long else 16, mbs=1 if long else 2,
                    mode="pos_bank" if banked else "none", objbank_v11_gates=banked,
                    seed=5200 if kd else 1414, warmup=_WARMUP, iters=_ITERS)
    for k, v in expected.items():
        if row.get(k) != v or type(row[k]) is not type(v):
            raise ValueError(f"{case} {variant} unexpected {k} {row.get(k)}")
    unit = "episode" if kd else "step"
    samples = row[unit + "_ms"]
    losses = row["warmup_and_measured_losses"]
    if (len(samples) != _ITERS or len(losses) != _WARMUP + _ITERS or "GB300" not in row["gpu"]
            or any(not (math.isfinite(t) and t > 0) for t in [*samples, row["peak_alloc_GiB"]])
            or statistics.median(samples) != row["median_ms_per_" + unit]):
        raise ValueError("invalid timing or GPU")
    if kd:
        if (row["fast"] is not fast or row["future_frame_max_abs"] != 0
                or any(len(x) != (3 if banked else 1) or not all(map(math.isfinite, x)) for x in losses)
                or row["objbank_update_last_n"] != (list(g52.FRONTIERS) if banked else [])
                or (banked and row["bank_clocks"] != [15, 19, 23])
                or (fast and banked and (row["bank_item_syncs"] or not 0 <= row["native_state_max_abs"] <= 1e-6))
                or (not banked and not 0 <= row["online_student_max_abs"] < 1e-3)):
            raise ValueError("invalid Stage-3 evidence")
        return
    calls = (_WARMUP + _ITERS) * row["ga"]
    if (row["ga"] != (4 if long else 2) or not all(map(math.isfinite, losses))
            or row["graph_breaks"] or row["unique_graphs"] < 1 or not row["fast_stack"]
            or row["chunk_carry_len"] != 3 or bool(row["graft_tensors"]) != banked
            or row["writer_aux_weight"] != (0.1 if banked else 0.)
            or row["bank_calls"] != (calls if banked else 0) or bool(row["probed_bank_ops"]) != banked
            or (fast and (row["bank_item_syncs"] or row["bank_dynamic_reads"]))
            or (not fast and banked and not row["bank_item_syncs"])):
        raise ValueError("invalid training or writer evidence")
    trunk = row["g46"]
    hits = {k: 4*calls if fast and k != "tc_fft128" else 0 for k in g51.g46._counters()}
    if (trunk["kernel_hits"] != hits or trunk["active"] != fast
            or trunk["levers"] != (["g26a", "g26b"] if fast else [])
            or row["g55"]["active"] != fast or row["g55"]["refs"] != int(fast)
            or row["g51"]["active"] != (fast and not long) or row["g53"]["active"] != (fast and long)
            or row["g42_hits"] != (calls if fast and not long else 0)
            or row["g45_hits"] != dict.fromkeys(g51.g45._FAST, 2*calls if fast and not long else 0)):
        raise ValueError(f"incomplete provider coverage in {case} {variant}")
    if fast and long:
        expected_hits = {"mf_" + k: calls for k in g53._MF} | {"acv_" + k: 2*calls for k in g53._ACV}
        if row["g53"]["kernel_hits"] != expected_hits:
            raise ValueError("incomplete G53 correlation coverage")


def _compare(case, rows):
    base, prod = rows["baseline"], rows["production"]
    kd = _CASES[case][0] == "stage3_live_kd"
    unit = "episode" if kd else "step"
    key = "median_ms_per_" + unit
    b, p = base[key], prod[key]
    diff = []
    for x, y in zip(base["warmup_and_measured_losses"], prod["warmup_and_measured_losses"], strict=True):
        diff.append(max(abs(i-j) for i, j in zip(x, y, strict=True)) if kd else abs(x-y))
    if not kd and (diff[0] != 0 or any(base[k] != prod[k] for k in ("parameters", "fast_stack", "optimizer"))):
        raise ValueError(f"unpaired training in {case}")
    return dict(unit=unit, baseline_ms=b, production_ms=p, speedup=b/p, saved_ms=b-p,
                saved_GiB=base["peak_alloc_GiB"] - prod["peak_alloc_GiB"], loss_abs_deltas=diff)


def _summary(report):
    result = {}
    for case in _CASES:
        pairs = [report[order][case]["comparison"] for order in _ORDERS]
        avg = {key: statistics.mean(p[key] for p in pairs) for key in ("baseline_ms", "production_ms", "saved_GiB")}
        result[case] = dict(avg, unit=pairs[0]["unit"], speedup=avg["baseline_ms"] / avg["production_ms"],
                            step0_max_abs=max(p["loss_abs_deltas"][0] for p in pairs),
                            step1_max_abs=max(p["loss_abs_deltas"][1] for p in pairs))
    return result


def _validate(report):
    hashes = _sources()
    g51, _, _ = _providers()
    if (report["wave"] != _WAVE or report["version"] != _VERSION or report["stale_sections"] != []
            or report["source"] != str(_SIM / "src") or report["mirrored_commit_present"] is not False
            or report["upstream_pin"] != _DEFAULT_PIN or report["upstream_sha256"] != verify_walnut_upstream_hashes()
            or report["files_sha256"] != hashes or (report["warmup"], report["iters"]) != (_WARMUP, _ITERS)
            or report["gpu_guard"] != _GUARD or not re.fullmatch(r"[1-9]\d* passed", report["pytest_gpu1_pr2g"])):
        raise ValueError("invalid G55 report or stale sources")
    _check_cpu(report)
    parity = report["strip_objbank_state_dict"]
    if (parity["before"] != 386 or parity["after"] != 366 or parity["w_out_max_abs"] != 0
            or parity["max_abs_diff"] != 0 or parity["bitwise_equal"] is not True
            or not {"mask_logits", "occ_logits"}.issubset(parity["outputs"])):
        raise ValueError("missing Soup5 parity")
    for order, variants in _ORDERS.items():
        if list(report[order]) != (list(_CASES) if order == "forward" else list(reversed(_CASES))):
            raise ValueError("incorrect case order")
        for case, pair in report[order].items():
            if list(pair["rows"]) != list(variants):
                raise ValueError("incorrect variant order")
            for variant, row in pair["rows"].items():
                _check_row(row, case, variant, g51._digest(hashes))
                if row["gpu"] != report["gpu"]:
                    raise ValueError("different device")
            if pair["comparison"] != _compare(case, pair["rows"]):
                raise ValueError("incorrect comparison")
    if report["summary"] != _summary(report):
        raise ValueError("incorrect aggregate")


def _bench():
    import torch
    import triton

    hashes = _sources()
    g51, _, _ = _providers()
    gpu = g51.g42._gpu()
    cpu = _WORK / "cpu.json"
    report = json.loads(cpu.read_text()) if cpu.exists() else {}
    if report.get("files_sha256") != hashes:
        report = _cpu()
    tests = _pytest("gpu1", gpu=True)
    evidence = json.loads((_WORK / "gpu_evidence.json").read_text())
    if evidence["files_sha256"] != hashes or evidence["gpu"] != gpu:
        raise RuntimeError("stale GPU evidence")
    report.update(wave=_WAVE, version=_VERSION, stale_sections=[], source=str(_source()),
                  upstream_pin=_DEFAULT_PIN, upstream_sha256=verify_walnut_upstream_hashes(),
                  mirrored_commit_present=(_SIM / ".mirrored_commit").exists(), allow_live_repo=True,
                  gpu=gpu, gpu_index=1, gpu_guard=_GUARD, torch=torch.__version__, triton=triton.__version__,
                  warmup=_WARMUP, iters=_ITERS, pytest_gpu1_pr2g=tests,
                  strip_objbank_state_dict=evidence["parity"],
                  workload="Seeded fresh weights, synthetic resident clips, BF16 autocast, no donor checkpoint. "
                           "Training uses v302, regional fullgraph and the Walnut fast stack in both arms. "
                           "KD uses the Soup5 or A1b architecture, a causal 128M student and SGD per window.",
                  measurement="Fresh process per row. Synchronized wall time per optimizer step or KD episode. "
                              "Summary uses the mean of the two order medians. Peak allocation resets after warmup.")
    for order, variants in _ORDERS.items():
        report[order] = {}
        for case in (_CASES if order == "forward" else reversed(_CASES)):
            rows = {}
            for variant in variants:
                label = f"{order}_{case}_{variant}"
                print("Running", label, flush=True)
                row = rows[variant] = _run(label, [str(_MODULE), "--worker", case, "--variant", variant,
                                                   "--warmup", str(_WARMUP), "--iters", str(_ITERS)], gpu=True)
                _check_row(row, case, variant, g51._digest(hashes))
                print(label, row.get("median_ms_per_step", row.get("median_ms_per_episode")),
                      row["peak_alloc_GiB"], flush=True)
            report[order][case] = dict(rows=rows, comparison=_compare(case, rows))
            _save(_WORK / "progress.json", report)
    report["summary"] = _summary(report)
    _validate(report)
    _save(_OUTPUT, report)
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ("bench", "cpu", "validate"):
        group.add_argument("--" + name, action="store_true")
    group.add_argument("--worker", choices=_CASES, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=("baseline", "production"), default="production")
    parser.add_argument("--warmup", type=int, choices=[_WARMUP], default=_WARMUP)
    parser.add_argument("--iters", type=int, choices=[_ITERS], default=_ITERS)
    args = parser.parse_args()
    _environment()
    if args.worker:
        _worker(args.worker, args.variant)
    elif args.cpu:
        _cpu()
    else:
        if args.bench:
            _bench()
        _validate(json.loads(_OUTPUT.read_text()))
        if _OUTPUT.stat().st_mtime_ns <= _TESTS.stat().st_mtime_ns:
            raise ValueError("report predates tests")
        print("Verified", _OUTPUT)


if __name__ == "__main__":
    main()
