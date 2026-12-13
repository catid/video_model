"""Wave G57-PR2H-Walnut-Native-Production-Stack-SM103 v2.

Put Walnut's src and the lab package on PYTHONPATH. Install after the Walnut
fast stack, before regional compilation and DDP. Keep the lease through step().

    with install_pr2h_production_stack(model, optimizer) as lease:
        train(model, optimizer)

    with build_pr2h_stage3_bridge(teacher, student) as kd:
        opt = torch.optim.AdamW(kd.trainable.parameters())
        result = kd(frames, prompt, state, target_masks=labels)
        result.loss.backward()
        opt.step()
        state = result.next_state

The CLI uses the isolated sim_live_walnut_pr2h tree. Run --cpu first, then
--bench --warmup 4 --iters 4 under a single guarded GPU1 lock, then --validate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
from unittest.mock import patch

_WAVE = "G57-PR2H-Walnut-Native-Production-Stack-SM103"
_VERSION = "v2"
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_CACHE = _REPO.parent / "cache"
_WORK = _CACHE / "tmp_g57"
_SIM = _WORK / "sim_live_walnut_pr2h"
_OUTPUT = _REPO.parent / "walnut_h4k4_runs/g57_pr2h_walnut_native_master_stack_gb300_bench.json"
if __name__ == "__main__":
    sys.path.insert(0, str(_REPO))

from gb300_speedup_lab.walnut_h4k4_lab import g55_walnut_native_production_entrypoint_sm103 as g55

_source, _sha = g55._source, g55._sha
_DEFAULT_PIN = "pr2h_444dc2b"
_PR2G = "pr2g_v6_b79454a"
_BANK = "second_opt.vos.object_bank_v1"
UPSTREAM_PINS = {
    _PR2G: {
        **g55.UPSTREAM_PINS[_PR2G],
        "second_opt.vos.train_vos": "b070853764682b471fdd65a3ac45795ab0aca0a20eedd0d8801fb774e77f55b6",
        "second_opt.vos.ema_clip": "c1eea4cb346ba4ee0a8239a7d2186d2a7f9aa92bcb37dadaf63d41fc7c0f7f3c",
        "second_opt.vos.graft_harness": "bcd4cdae950ee3c9acaeffa0b001ce1fcda32b2bc10cbe1be82a70a077e6242c",
        "second_opt.train": "b83f6065a740300820242cfdc490fbec8db8b7ddc3727e6e10d47403703dde56",
    },
    _DEFAULT_PIN: {
        **g55.UPSTREAM_PINS[_PR2G],
        "second_opt.vos.attention_3d": "7df7d791b05200178ba222f78b298e587b65d9de119d8a047001edc8fb249c3c",
        _BANK: "847979b603d2d74b7750325119aa7585cd0be7fa91ce30c157fbe4999b79a7b7",
        "second_opt.vos.models": "4cb8753de02e11007229e4bbec4dd9dc26a91e500b93d41365c0c3632d38674d",
        "second_opt.vos.train_vos": "fdada268dceed4e6cc76b3ccf7b7a430db29a886abdd623aab6087168b2a16b1",
        "second_opt.vos.ema_clip": "8eada3ae65760d754542132b20baaafbf52e79b2bedb721c274c8660749c8b0d",
        "second_opt.vos.graft_harness": "32b6504ff6b5c012809223765811f4e1e03ca89c57432b655e43a26a29e3d4ea",
        "second_opt.train": "63169258f6b14540057ad31edb95c54c5e2c809b1e9fd811b2875d99dac11501",
    },
}
_REQUIRED = frozenset(UPSTREAM_PINS[_DEFAULT_PIN])
# All remaining Python and CUDA sources are identical in the two releases.
_COMMON_SHA = "efd571a307ebad35638f8f29bef54bbd6356ff015ddc030d14b72a8b8211563b"


def _pin(pin):
    if pin is None:
        # A damaged file should still be diagnosed against its own release.
        # Selection only determines which *complete* set must then match.
        for name in (_BANK, "second_opt.vos.attention_3d"):
            path = _source().joinpath(*name.split(".")).with_suffix(".py")
            if path.is_file():
                digest = _sha(path)
                for key in (_DEFAULT_PIN, _PR2G):
                    if digest == UPSTREAM_PINS[key][name]:
                        return key
        return _DEFAULT_PIN
    return {"444dc2b": _DEFAULT_PIN, "b79454a": _PR2G, "pr2g_b79454a": _PR2G}.get(pin, pin)


def _origins(root):
    for name, module in tuple(sys.modules.items()):
        if name != "second_opt" and not name.startswith("second_opt."):
            continue
        path = root.joinpath(*name.split("."))
        expected = path / "__init__.py" if hasattr(module, "__path__") else path.with_suffix(".py")
        file = getattr(module, "__file__", None)
        origin = getattr(getattr(module, "__spec__", None), "origin", None)
        if (not file or not origin or module.__name__ != name or Path(file).resolve() != expected
                or Path(origin).resolve() != expected or (hasattr(module, "__path__")
                and [Path(p).resolve() for p in module.__path__] != [path])):
            raise RuntimeError(f"mixed Walnut source for {name}, expected {expected}, actual {file}")


def verify_walnut_upstream_hashes(pin=None, *, allow_live_repo=True):
    """Rehash src on every acquisition, including reacquisition of a live lease.

    None recognizes either complete release. Pass a pin or short commit to
    require a particular one. False confines imports to that release's cache.
    """
    if type(allow_live_repo) is not bool:
        raise TypeError("allow_live_repo must be a bool")
    pin = _pin(pin)
    pins = UPSTREAM_PINS.get(pin)
    if not pins or pins.keys() != _REQUIRED:
        raise ValueError(f"unknown or incomplete Walnut pin {pin!r}")
    root = _source()
    if not allow_live_repo and root != (_CACHE / f"walnut_{pin[:4]}_src/src").resolve():
        raise RuntimeError(f"live Walnut source disabled for {root}")
    paths = {name: root.joinpath(*name.split(".")).with_suffix(".py") for name in pins}
    actual = {name: g55._check_digest(name, path, pins[name]) for name, path in paths.items()}
    digest = hashlib.sha256()
    excluded = set(paths.values())
    for path in sorted((root / "second_opt").rglob("*")):
        if path.suffix in (".py", ".cu") and path not in excluded:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + bytes.fromhex(_sha(path)))
    if digest.hexdigest() != _COMMON_SHA:
        raise RuntimeError(f"second_opt shared sources expected SHA-256 {_COMMON_SHA}, "
                           f"actual SHA-256 {digest.hexdigest()} at {root}")
    _origins(root)
    for name in pins:
        importlib.import_module(name)
    _origins(root)
    return actual


def _providers():
    g51, g52, g53 = g55._providers()
    from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54
    if (g54._VERSION != "v1" or g55._VERSION != "v1" or g54.g52 is not g52
            or g54.bank is not g51.bank or g51.bank is not sys.modules[_BANK]):
        raise RuntimeError("require matching G51 v2, G52 v4, G53 v2, G54 v1 and G55 v1")
    return g51, g52, g53, g54


def strip_objbank_state_dict(state_dict, *, pin=None, allow_live_repo=True):
    """Use PR-2H's checkpoint-aware export or the G55 raw-state export on PR-2G."""
    pin = _pin(pin)
    verify_walnut_upstream_hashes(pin, allow_live_repo=allow_live_repo)
    provider = sys.modules[_BANK] if pin == _DEFAULT_PIN else g55
    return provider.strip_objbank_state_dict(state_dict)


def _h_writer(original, bank):
    @wraps(original)
    def write(*, mode, objbank_v11_gates=False, max_anchor_sim_cap=.80,
              max_pos_sim_cap=.78, cancel_reacq_sim=.72, **kw):
        if bank.is_writer_aux_only_mode(mode):
            return None
        # G51 uses the third cap for both cancellations and the current
        # foreground collision. Its second cap also covers restored memory
        # and all candidate, blended and promoted negatives. Bind both to
        # PR-2H Item 4's exact scalar resolution before any device arithmetic.
        anchor, positive = bank.resolve_drm_similarity_caps(
            objbank_v11_gates=objbank_v11_gates, max_anchor_sim_cap=max_anchor_sim_cap,
            max_pos_sim_cap=max_pos_sim_cap, cancel_reacq_sim=cancel_reacq_sim)
        return original(mode=mode, objbank_v11_gates=objbank_v11_gates, max_anchor_sim_cap=anchor,
                        max_pos_sim_cap=positive, cancel_reacq_sim=positive, **kw)
    return write


def _native_forward(g51, cls):
    # G31 first patches presence and decoder, G32 first patches the mid branch.
    # G35/G36 also track active hooks, but their three-field rows have no original.
    g35 = g51.g35
    for ledger in (g35.g32.base._patches, g35.g32._patches, g35._patches, g51.g36._patches):
        for entry in ledger:
            if entry[0] is cls and entry[1] == "forward" and len(entry) == 4:
                return entry[2]
    return cls.forward


def _branch(native, fast):
    @wraps(native)
    def forward(self, *args, **kwargs):
        if self.zero_residual or getattr(self, "objbank_cosine_attn", False):
            return native(self, *args, **kwargs)
        return fast(self, *args, **kwargs)
    return forward


def install_pr2h_production_stack(model=None, optimizer=None, *, mode="train_t16", enable_bank=None,
                                  enable_g46=True, enable_g24a1=False, allow_live_repo=True, pin=None):
    """Lease G51 for T16 or the bank-free G53 trunk for T16, T24 and T32.

    A graft can be stateless. Its training providers still service the aux
    loss and checkpoint regions. Walnut alone decides whether to emit carry.
    """
    if mode not in ("train_t16", "train_long_horizon"):
        raise ValueError(f"unknown training mode {mode!r}")
    if ((enable_bank is not None and type(enable_bank) is not bool)
            or type(enable_g46) is not bool or type(enable_g24a1) is not bool):
        raise TypeError("enable flags must be booleans")
    if (mode == "train_long_horizon" and (enable_bank or not enable_g46)) or (enable_g24a1 and not enable_g46):
        raise ValueError("G53 requires bank-free training and both G53 and G24-A1 require G46")
    pin = _pin(pin)
    verify_walnut_upstream_hashes(pin, allow_live_repo=allow_live_repo)
    g51, _, _, _ = _providers()
    bank = g51.bank
    cfg = getattr(model, "config", None)
    branch = bank.normalize_objbank_mode(getattr(cfg, "objbank_mode", None))
    graft = branch != "none"
    if pin == _DEFAULT_PIN and graft and not bank.uses_persistent_objbank_state(
            branch, zero_residual=getattr(cfg, "objbank_zero_residual", False)):
        enable_bank = True
    if enable_bank is None:
        enable_bank = graft
    with g51._LOCK, ExitStack() as scope:
        current = g55._TRAINING
        if current is not None and not current.get("g57"):
            raise RuntimeError("close the existing G55 training stack before installing G57")
        adapt = current is None and pin == _DEFAULT_PIN and enable_bank
        if adapt:
            if g51._MASTER is not None or g51.g49._MASTER is not None:
                raise RuntimeError("close the existing bank provider before installing G57")
            branches = (bank.RevisedTBank1MidBranch, bank.DecoupledPresenceHead, bank.DecoderCompIC2Branch)
            natives = {cls: _native_forward(g51, cls) for cls in branches}
            slot = "_update_object_bank_post_chunk"
            writer = _h_writer(getattr(g51, slot), bank)
            g51.g49._swap(scope, g51, slot, writer)
        # All three release checks are scoped to acquisition by G55. The
        # actual provider installers, refcounts and rollback remain intact.
        with patch.object(g55, "verify_walnut_upstream_hashes", verify_walnut_upstream_hashes):
            handle = g55.install_walnut_production_stack(
                model, optimizer, pin=pin, mode=mode, enable_bank=enable_bank, enable_g46=enable_g46,
                enable_g24a1=enable_g24a1, allow_live_repo=allow_live_repo)
        try:
            state = g55._TRAINING
            if adapt:
                for cls, native in natives.items():
                    g51._override(scope, cls, "forward", _branch(native, cls.forward))
                active = state["active"]
                state["active"] = lambda: getattr(g51, slot) is writer and active()
                # Unwind overrides before G51 tears down its hook ledgers.
                state["stack"].enter_context(scope.pop_all())
            if not handle.active:
                raise RuntimeError("inactive G57 provider")
            state["g57"] = True
            handle.report.update(wave=_WAVE, version=_VERSION)
            return handle
        except BaseException:
            handle.close()
            raise


def uninstall_pr2h_production_stack():
    state = g55._TRAINING
    if state and state.get("g57"):
        with state["lock"]:
            if g55._TRAINING is state:
                g55.uninstall_walnut_production_stack()


def pr2h_production_status():
    state = g55._TRAINING
    if not state or not state.get("g57"):
        return dict(installed=False, active=False, refs=0)
    return dict(g55.walnut_production_status(), wave=_WAVE, version=_VERSION)


_BRIDGES = g55._BRIDGES
_PENDING = {}


_KV_LOCAL = threading.local()
_KV_LOCK = threading.RLock()
_KV_USERS = 0


def _cuda_fresh(attn, native):
    """Keep the 256-bit PR-2H comparison on the producing CUDA stream."""
    import torch

    @wraps(native)
    def check(t, *, enforce_compile_runtime=False):
        # Only fresh eager tags created for the ordinary Stage-3 forward
        # take this route. Preserve native compilation, inference, writeback
        # and transformed tensor handling, including every CPU exception.
        if (torch.compiler.is_compiling() or not getattr(_KV_LOCAL, "active", False)
                or not isinstance(t, attn._TaggedKVTensor) or not t.is_cuda
                or t._kv_inf_check is not None or t._kv_cpu_flag is not None
                or t._kv_valid_flag is not None or t._kv_writeback_sig is not None
                or t._kv_version is None or t._kv_data_ptr is None):
            return native(t, enforce_compile_runtime=enforce_compile_runtime)
        with torch._C.DisableTorchFunctionSubclass():
            if (t._kv_invalidated or t._kv_my_epoch < 0 or t._kv_epoch_box[0] != t._kv_my_epoch
                    or t._version != t._kv_version or t.data_ptr() != t._kv_data_ptr
                    or not attn._layout_sig_matches(t, t._kv_layout_sig, None)
                    or t._kv_digest is None or t._kv_digest.numel() != 4):
                return False
            # Same raw-byte digest and equality as _kv_provenance_fresh.
            # A mismatched digest fails the CUDA stream asynchronously.
            flag = torch.all(attn._kv_digest_for_check(t) == t._kv_digest.to(device=t.device))
            torch._assert_async(flag, "KV tensor provenance was invalidated by in-place mutation")
            return True
    return check


@contextmanager
def _kv_scope():
    global _KV_USERS, _KV_HOOK, _KV_NATIVE
    from second_opt.vos import attention_3d as attn
    with _KV_LOCK:
        if not _KV_USERS:
            _KV_NATIVE = attn._kv_provenance_fresh
            _KV_HOOK = _cuda_fresh(attn, _KV_NATIVE)
            attn._kv_provenance_fresh = _KV_HOOK
        _KV_USERS += 1
    previous = getattr(_KV_LOCAL, "active", False)
    _KV_LOCAL.active = True
    try:
        yield
    finally:
        _KV_LOCAL.active = previous
        with _KV_LOCK:
            _KV_USERS -= 1
            if not _KV_USERS and attn._kv_provenance_fresh is _KV_HOOK:
                attn._kv_provenance_fresh = _KV_NATIVE


class _Capture:
    # G55 gives each caller an independent shallow lease. G54's norm hook
    # stays bound to the owner. Share its transient capture under G52's lock.
    def __init__(self, *args, **kwargs):
        self._box = [None]
        super().__init__(*args, **kwargs)

    def __call__(self, frames, *args, **kwargs):
        import torch
        if torch.compiler.is_compiling() or not frames.is_cuda or not self._pr2h:
            return super().__call__(frames, *args, **kwargs)
        with _kv_scope():
            return super().__call__(frames, *args, **kwargs)

    def teacher_chunk(self, frames, *args, **kwargs):
        import torch
        if torch.compiler.is_compiling() or not frames.is_cuda or not self._pr2h:
            return super().teacher_chunk(frames, *args, **kwargs)
        with _kv_scope():
            return super().teacher_chunk(frames, *args, **kwargs)

    @property
    def _capture(self):
        return self._box[0]

    @_capture.setter
    def _capture(self, value):
        self._box[0] = value


def _disjoint(g52, left, right):
    if set(left.modules()).intersection(right.modules()):
        raise ValueError("Stage-3 model overlap, teacher and student must be disjoint")
    # Also reject different views or DLPack storages on the same allocation.
    g52.g34._validate_disjoint(left, right)


def _bind_trunk(g46, g53):
    # Importing G29 can register the lab G1 operator after trunk acquisition.
    trunk = g46._current
    lab = sys.modules.get(g46.__package__ + ".hyena_a_to_h_and_seam_fusions")
    if g53._ACTIVE is not None and g53._ACTIVE.owns_trunk():
        trunk.bind_lab_g1()
    elif (trunk is not None and lab is not None and "g26b" in trunk.levers
          and not any(owner is lab for owner, _, _ in trunk.patches)):
        trunk.bind(lab, "_impl_pre_fft_btchw_saved_bwd", g46._prefft)


def build_pr2h_stage3_bridge(teacher, student, *, writer_aux_weight=.10, fast=True,
                             fused_writer=None, allow_live_repo=True, pin=None):
    """Share one G54 head and one frozen G52 runner for identical pairs.

    A DDP teacher is read through its frozen module. The student's reducer
    stays in the forward path. Carry is always explicit. Use a weight of
    zero for the exact G52 ChunkResult and no auxiliary hook or parameters.
    """
    if type(fast) is not bool or (fused_writer is not None and type(fused_writer) is not bool):
        raise TypeError("fast and fused_writer must be boolean flags")
    weight = float(writer_aux_weight)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("writer_aux_weight must be finite and nonnegative")
    verify_walnut_upstream_hashes(pin, allow_live_repo=allow_live_repo)
    g51, g52, g53, g54 = _providers()
    from torch.nn.parallel import DistributedDataParallel as DDP

    teacher = teacher.module if isinstance(teacher, DDP) else teacher
    raw = student.module if isinstance(student, DDP) else student
    if fused_writer is None:
        fused_writer = fast
    lock = g51._LOCK
    token = object()
    with lock:
        _disjoint(g52, teacher, raw)
        for owner in _BRIDGES:
            if owner.teacher is teacher and owner.student is student:
                if (not isinstance(owner, _Capture) or owner.writer_aux_weight != weight
                        or (owner.fast, owner.fused_writer) != (fast, fused_writer)):
                    raise RuntimeError("close the active Stage-3 bridge before changing options")
                return g55._bridge_lease(owner, lock)
        pairs = [(b.teacher, getattr(b, "trainable", b.student)) for b in _BRIDGES]
        for pair in [*pairs, *_PENDING.values()]:
            for previous in pair:
                for candidate in (teacher, raw):
                    try:
                        _disjoint(g52, previous, candidate)
                    except ValueError as exc:
                        raise RuntimeError("model overlap with a different Stage-3 pair") from exc
        _PENDING[token] = (teacher, raw)

    # DDP head construction can block on collectives. Never hold the
    # process-wide provider lock while another rank is acquiring a bridge.
    class Bridge(_Capture, g54.Stage3WriterAuxLiveKDBridge):
        _pr2h = hasattr(g51.bank, "resolve_drm_similarity_caps")

        # G52 assigns the normalized mode before validating it and installing
        # its stateful teacher hook. Adapt that assignment on this bridge only.
        @property
        def mode(self):
            return self._mode

        @mode.setter
        def mode(self, norm):
            if self._pr2h:
                zero = getattr(teacher.config, "objbank_zero_residual", False)
                if not zero and norm not in ("none", "writer_aux_only", "pos_bank", *g52._DRM):
                    raise ValueError("expected a bank-free or positive-bank teacher")
                if not g51.bank.uses_persistent_objbank_state(norm, zero_residual=zero):
                    norm = "none"
            self._mode = norm

    try:
        with ExitStack() as stack:
            try:
                bridge = stack.enter_context(Bridge(teacher, student, writer_aux_weight=weight,
                                                    fast=fast, fused_writer=fused_writer))
            finally:
                with lock:
                    _bind_trunk(g51.g46, g53)
            with lock:
                _BRIDGES[bridge] = 0
                stack.callback(_BRIDGES.pop, bridge)
                lease = g55._bridge_lease(bridge, lock)
                stack.pop_all()
                return lease
    finally:
        with lock:
            del _PENDING[token]


# Benchmark-only paths and process setup. No cache or path changes on import.
_CASES = {
    "train_t16_a0": ("train_t16", "a0_control"),
    "train_t16_writer_aux_only": ("train_t16", "writer_aux_only"),
    "train_t16_a1b": ("train_t16", "a1b_pos_bank"),
    "train_t24_a0": ("train_long_horizon", "a0_control"),
    "stage3_soup5": ("stage3_live_kd", "soup5"),
    "stage3_soup7": ("stage3_live_kd", "soup7"),
}
_ORDERS = g55._ORDERS
_GUARD = g55._GUARD
_WARMUP = _ITERS = 4
_TREES = dict(pr2h=_CACHE / "walnut_pr2h_src/src", sim_live_walnut_pr2h=_SIM / "src",
              pr2g=_CACHE / "walnut_pr2g_src/src", **{k: v for k, v in g55._TREES.items() if k != "pr2g"})
_HARNESS = _CACHE / "tmp_g31_tbank1/profile_pr2b.py"
_LAB_SHA = dict(g51="e232d035205a2fc2f0b40b61645fb30e9c38e17f137f35535eff3bd601c80f02",
                g52="9d7fafc4d87fba83143c54140f9166fbbc9eea4e06a35ec4e704af18355ac03d",
                g53="9975b4aadcd6921340371985dc376493d67608074b0eea0bcf33164f4858bffd",
                g54="1868dc21578063b9cef114e5479e82adeca44b6e3c461ce465267f86abd4368b",
                g55="00bee2fcfdf6e73677480c8aca5f070c7030729c334d3c3f2592b6cd6a497334")


def _environment():
    _WORK.mkdir(exist_ok=True, parents=True)
    for key, sub in (("TMPDIR", ""), ("TMP", ""), ("TEMP", ""), ("TRITON_HOME", ""),
                     ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                     ("TORCH_EXTENSIONS_DIR", "extensions"), ("XDG_CACHE_HOME", "xdg"),
                     ("CUDA_CACHE_PATH", "cuda"), ("MPLCONFIGDIR", "mpl")):
        os.environ[key] = str(_WORK / sub)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    paths = [str(_SIM / "src"), str(_SIM), str(_REPO), str(_TESTS.parent)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    sys.dont_write_bytecode = True


def _paths():
    src = _source()
    _, _, _, g54 = _providers()
    paths = g55._paths()
    paths.update(module=_MODULE, tests=_TESTS, harness=_HARNESS, g54=Path(g54.__file__), g55=g55._MODULE,
                 ema_clip=src / "second_opt/vos/ema_clip.py")
    paths.update({x.stem: x for x in (src.parent / "tests").glob("test_pr2h_*.py")})
    for pattern in ("pr2_objbank_*.json", "pr2_screen_v269_*.json"):
        paths.update({x.stem: x for x in (src.parent / "results_vos/specs").glob(pattern)})
    return paths


def files_sha256():
    verify_walnut_upstream_hashes()
    return {name: _sha(path) for name, path in _paths().items()}


def _sources():
    if _source() != _SIM / "src" or _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("expected live PR-2H simulation and tests newer than module")
    hashes = files_sha256()
    g51, _, _, _ = _providers()
    pins = dict(g51._PINS, **_LAB_SHA)
    for key in ("attention_3d", "models", "bank"):
        pins[key] = UPSTREAM_PINS[_DEFAULT_PIN][_BANK if key == "bank" else "second_opt.vos." + key]
    for key, expected in pins.items():
        if hashes[key] != expected:
            raise RuntimeError(f"{key} expected SHA-256 {expected}, actual {hashes[key]}")
    # Bind all replay inputs from the simulation to the supplied release.
    for key, path in _paths().items():
        if path.is_relative_to(_SIM):
            g55._check_digest(key, _TREES["pr2h"].parent / path.relative_to(_SIM), hashes[key])
    return hashes


def _make_step(h, probe, model, opt, crit, cfg, device):
    """Pinned G31 loss and optimizer loop with native PR-2H stateless carry."""
    GA, MBS, T = h.GA, h.MBS, h.T
    import torch
    from second_opt.vos import gmoe
    from second_opt.vos.object_bank_v1 import compute_objbank_writer_aux_loss
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, _compute_k1_mem_quality_loss
    from second_opt.vos.pre_mem_vis import pre_vis_occ_loss
    from second_opt.vos.ws2_losses import compute_temp_consist_loss, compute_distractor_compete_loss
    chunks = int(cfg["chunk_carry_len"])
    streams = h.clips(device, chunks)
    states = [None] * GA
    bank = cfg["objbank_mode"] != "none"
    carry = cfg["objbank_mode"] == "pos_bank"
    layers = gmoe.collect_gmoe_layers(model)
    counts = gmoe.alloc_gmoe_packed_counts(layers, device)
    valid = torch.ones((MBS, T), device=device, dtype=torch.bool)
    writer_weight = float(cfg["objbank_writer_aux_weight"])

    def step(index):
        chunk = index % chunks
        opt.zero_grad(set_to_none=True)
        gmoe.zero_gmoe_step_counts(layers, counts)
        total = 0.
        for micro in range(GA):
            rgb, target, dist = streams[micro][chunk]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with gmoe.gmoe_aux_z_loss_scope() as aux:
                    out = model(rgb, target[:, 0], return_aux=True, update_objbank_state=bank,
                                objbank_state=states[micro] if chunk else None)
                gmoe.accumulate_gmoe_packed_counts(layers, counts)
                logits = out["mask_logits"]
                corr = out.get("corr_aux")
                loss, _ = crit(
                    logits, target, occ_logits=out.get("occ_logits"), valid_frame_mask=valid,
                    aux_mask_logits=out.get("aux_mask_logits"), distractor_mask=dist,
                    corr_aux_dict=_enrich_corr_aux_bwd_warp(corr, target) if corr else None,
                    corr_aux_weight=cfg["corr_aux_weight"], unc_logits=out.get("unc_logits"),
                    pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), return_metrics=False)
                if aux.total is not None:
                    loss = loss + aux.total / max(1, aux.count)
                if out.get("pre_occ_logits") is not None:
                    pre, _ = pre_vis_occ_loss(out["pre_occ_logits"], target, valid_frame_mask=valid,
                                              focal_gamma=cfg["vis_pre_focal_gamma"])
                    loss = loss + cfg["vis_pre_occ_weight"] * pre
                if out.get("pred_iou") is not None or out.get("pred_occ") is not None:
                    loss = loss + _compute_k1_mem_quality_loss(
                        logits, target, pred_iou=out.get("pred_iou"), pred_occ=out.get("pred_occ"),
                        valid_frame_mask=valid, iou_weight=float(cfg["pred_iou_loss_weight"]),
                        void_absent_guard=True)
                temporal, _ = compute_temp_consist_loss(logits, target, valid_frame_mask=valid,
                                                         sync_ddp_denoms=False)
                compete = compute_distractor_compete_loss(logits, target, dist, valid_frame_mask=valid,
                                                           sync_ddp_denoms=False)
                loss = (loss + float(cfg["temp_consist_weight"]) * temporal
                        + float(cfg["distractor_compete_weight"]) * compete)
                if bank:
                    states[micro] = out["objbank_next_state"]
                    if (states[micro] is not None) != carry or not out["objbank_aux"]:
                        raise RuntimeError("Missing object bank output")
                    writer, _ = probe(compute_objbank_writer_aux_loss,
                        out["objbank_aux"], mask_logits=logits, target_masks=target,
                        distractor_mask=dist, valid_frame_mask=valid)
                    loss = loss + writer_weight * writer
                loss = loss / GA
            loss.backward()
            total = total + loss.detach()
            del out, logits, loss, corr, aux
        opt.step()
        gmoe.update_route_biases(layers, counts, bias_rate=cfg["gmoe_bias_rate"])
        return total
    return step


def _training(mode, arm, fast):
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._functorch import config

    g51, _, g53, _ = _providers()
    carry = arm == "a1b_pos_bank"
    writer = arm == "writer_aux_only"
    with (patch.object(g51, "_SRC", _source()), patch.object(g51, "_WORK", _WORK),
          patch.object(g51, "_HARNESS", _HARNESS),
          patch.object(g51, "_verify", verify_walnut_upstream_hashes)):
        h = g51._harness(_WARMUP, _ITERS)
        cfg = g51._spec("a1b_pos_bank" if writer else arm)
    if mode == "train_long_horizon":
        h.T, h.MBS, h.GA = 24, 1, 4
    if writer:
        cfg["objbank_mode"] = cfg["model_kwargs"]["objbank_mode"] = arm
        cfg["objbank_v11_gates"] = cfg["model_kwargs"]["objbank_v11_gates"] = False
    h.spec = lambda _: dict(cfg, micro_batch_size=h.MBS, grad_accum=h.GA)
    build, create, apply = h.build, h.optimizer, walnut.apply_walnut_fast_stack_v1
    models = g51.g46.models
    update = models._update_objbank_output
    probe, loss_probe = g51._WriterProbe(), g51._WriterProbe()
    held = {}

    def measure(counter, fn, *args, **kwargs):
        counter.calls += 1
        if counter.calls <= _WARMUP * h.GA:
            with counter:
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    def observe(config, out, *args, **kwargs):
        if not (writer or carry) or bool(config.objbank_v11_gates) != carry:
            raise RuntimeError("unexpected writer dispatch")
        if fast and g51.bank.update_object_bank_post_chunk is not g51.update_object_bank_post_chunk:
            raise RuntimeError("G51 writer lost")
        measure(probe, update, config, out, *args, **kwargs)
        if (out["objbank_next_state"] is not None) != carry:
            raise RuntimeError("incorrect native carry")

    def build_model(cfg, device):
        model, partition = build(cfg, device)
        if model.config.objbank_mode != cfg["objbank_mode"] or bool(model.config.objbank_v11_gates) != carry:
            raise RuntimeError("wrong v1.1 configuration")
        mid = model.mid_corr_block.objbank_mid
        if writer and (not mid.writer_aux_only or not mid.zero_residual or getattr(mid, "w_out", None) is not None):
            raise RuntimeError("expected native PR-2H writer_aux_only")
        held.update(cfg=cfg, partition=partition, mid=mid)
        return model, partition

    def after_walnut(model, *args, **kwargs):
        handle = stack.enter_context(apply(model, *args, **kwargs))
        opt = held["opt"] = create(held["cfg"], held["partition"])
        if fast:
            stack.enter_context(install_pr2h_production_stack(model, opt, mode=mode))
        return handle

    h.build = build_model
    h.optimizer = lambda *_: held["opt"]
    h.make_step = lambda *a: _make_step(h, lambda *a, **kw: measure(loss_probe, *a, **kw), *a)
    with (ExitStack() as stack, patch.object(walnut, "apply_walnut_fast_stack_v1", after_walnut),
          patch.object(models, "_update_objbank_output", observe), config.patch(backward_pass_autocast="off")):
        row = h.run_arm(arm, False)
        row.update(hw=h.HW, frames=h.T, mbs=h.MBS, ga=h.GA, objbank_v11_gates=carry,
                   state_updates=probe.calls if carry else 0, writer_aux_calls=loss_probe.calls,
                   probed_bank_ops=probe.ops, bank_item_syncs=probe.scalars, bank_dynamic_reads=probe.dynamic,
                   probed_aux_ops=loss_probe.ops, aux_item_syncs=loss_probe.scalars, aux_dynamic_reads=loss_probe.dynamic,
                   g57=pr2h_production_status(), g51=g51.g51_status(), g53=g53.g53_status(),
                   g46=g51.g46.g46_status(), g42_hits=g51.g42.g42_status()["hits"],
                   g45_hits=g51.g45.g45_status()["kernel_hits"])
        if writer or carry:
            row["writer_grad_norm"] = held["mid"].writer_proj.weight.grad.norm().item()
    if any(fn()["installed"] for fn in (pr2h_production_status, g51.g51_status, g53.g53_status,
                                         g51.g46.g46_status, g51.g49.g49_status)):
        raise RuntimeError("training provider leaked")
    return row


def _distillation(arm, fast):
    from dataclasses import replace
    import torch
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    _, g52, _, g54 = _providers()
    torch.manual_seed(5200)
    teacher = g52.build_teacher("soup5_bank_free", "cuda")
    stripped = 0
    if arm == "soup7":
        # The release supplies the architecture but no trained soup. Exercise
        # real PR-2H export and strict reloading of a seeded writer teacher.
        source = type(teacher)(replace(teacher.config, objbank_mode="writer_aux_only"))
        state = source.state_dict()
        clean = strip_objbank_state_dict(state)
        teacher.load_state_dict(clean, strict=True)
        stripped = len(state) - len(clean)
        del state, clean, source
    student = g52.build_student("cuda", size=1024, t_len=16).train()
    frames = torch.empty(2, 16, 3, 1024, 1024, device="cuda").uniform_(-1., 1.)
    target = frames[:, :, :1] > 0
    prompt = target[:, 0].float()
    samples, losses = [], []
    with build_pr2h_stage3_bridge(teacher, student, fast=fast, writer_aux_weight=.10) as bridge:
        optimizer = torch.optim.SGD(bridge.trainable.parameters(), lr=1e-4, foreach=True)
        for i in range(_WARMUP + _ITERS):
            torch.cuda.synchronize()
            if i == _WARMUP:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = bridge(frames, prompt, target_masks=target)
            if out.next_state is not None:
                raise RuntimeError("bank-free Stage-3 teacher emitted carry")
            out.loss.backward()
            if fast:
                g29.finalize_g29_qm_grads(student)
            optimizer.step()
            torch.cuda.synchronize()
            if i >= _WARMUP:
                samples.append(1000 * (time.perf_counter() - start))
            losses.append(torch.stack([x.detach() for x in (out.loss, out.kd_loss, out.writer_aux_loss)]))
            del out
        peak = torch.cuda.max_memory_allocated()
        grad = bridge.writer_aux.writer_proj.weight.grad.norm().item()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            audit = g54._audit_causality(bridge, frames, prompt, target)
    if not bridge._closed or g52._users or _BRIDGES:
        raise RuntimeError("Stage-3 bridge leaked")
    exported = g54.export_clean_student(bridge)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        export = g54._check_export(student, exported, frames, prompt)
    total, kl, aux = torch.stack(losses).T.tolist()
    return dict(mode=bridge.mode, hw=1024, frames=16, mbs=2, seed=5200, objbank_v11_gates=False,
                fast=bridge.fast, episode_ms=samples, median_ms_per_episode=statistics.median(samples),
                peak_alloc_GiB=peak / 2**30, warmup_and_measured_losses=total, kd_losses=kl,
                writer_aux_losses=aux, writer_aux_weight=bridge.writer_aux_weight, writer_grad_norm=grad,
                teacher_stripped_tensors=stripped, g54_export=export, **audit)


def _worker(case, variant):
    hashes = _sources()
    g51 = _providers()[0]
    gpu = g51.g42._gpu()
    from torch._dynamo.utils import counters, graph_break_reasons
    counters.clear()
    graph_break_reasons.clear()
    mode, arm = _CASES[case]
    fast = variant == "production"
    row = _distillation(arm, fast) if mode == "stage3_live_kd" else _training(mode, arm, fast)
    row.update(case=case, entrypoint=mode, arm=arm, variant=variant, gpu=gpu, source=str(_source()),
               warmup=_WARMUP, iters=_ITERS, source_digest=g51._digest(hashes),
               graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
               unique_graphs=counters["stats"]["unique_graphs"])
    if _sources() != hashes:
        raise RuntimeError("source change during replay")
    print("G57_RESULT", json.dumps(row, allow_nan=False), flush=True)


def _run(label, args, *, tree=None, gpu=False):
    tree = tree or _SIM / "src"
    paths = (tree, tree.parent, _REPO, _TESTS.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    log = _WORK / f"{label}.log"
    with log.open("w") as stream:
        rc = subprocess.call([sys.executable, "-B", *args], cwd=_WORK, env=env, stdout=stream,
                             stderr=subprocess.STDOUT)
    out = log.read_text()
    if not rc and "--worker" in args:
        line, = [s for s in out.splitlines() if s.startswith("G57_RESULT ")]
        return json.loads(line.removeprefix("G57_RESULT "))
    match = re.search(r"^((?:\d+ failed, )?\d+ passed(?:, \d+ skipped)?)(?:, \d+ warnings?)? in ", out, re.M)
    if match and (not rc or (rc == 1 and _external_only(label, out, match[1]))):
        print(label, match[1], flush=True)
        return match[1]
    raise RuntimeError(f"{label} failed, see {log}\n{out[-3200:]}")


def _external_only(label, out, result):
    missing = set()
    if "FileNotFoundError" in out and "/second/scripts/run_vos_study.py" in out:
        missing.add("test_v269_specs")
    if "FileNotFoundError: Fork directory does not exist" in out and "fork_step179817" in out:
        missing.add("test_pr2g_matched_4k_v294_screen_specs_parity")
    failed = set(re.findall(r"^FAILED [^\n]*?::(\w+)", out, re.M))
    return (label.startswith(("unmodified_", "v294_")) and failed == missing
            and result == f"{len(failed)} failed, {350-len(failed)} passed")


def _pytest(label, tree=None, gpu=False):
    return _run(label, ["-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", str(_TESTS)],
                tree=tree, gpu=gpu)


def _regression(arm, fixture):
    script = (f"import {_TESTS.stem} as t; "
              f"raise SystemExit(t.run_upstream({arm!r}, fixture={fixture!r}))")
    return _run({False: "unmodified_", "v294": "v294_", True: "fixture_"}[fixture] + arm, ["-c", script])


def _save(path, obj):
    stage = _WORK / (path.name + ".stage")
    stage.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def _cpu():
    hashes = _sources()
    arms = ("a0_control", "a1b_pos_bank")
    with ThreadPoolExecutor(max_workers=6) as pool:
        regress = {(a, f): pool.submit(_regression, a, f) for a in arms for f in (False, "v294", True)}
        tests = {t: pool.submit(_pytest, "cpu_" + t, path) for t, path in _TREES.items()}
        report = {"pytest_cpu_" + t: f.result() for t, f in tests.items()}
        report["regression"] = {
            arm: dict(unmodified=regress[arm, False].result(), v294_fork_only=regress[arm, "v294"].result(),
                      local_fork_fixture=regress[arm, True].result()) for arm in arms}
    report.update(files_sha256=hashes,
                  regression_scope="All seven unedited PR-2B through PR-2H suites, no deselections. "
                  "The raw run needs the absolute v269 launcher and v294 donor. The G51 fixture supplies "
                  "the v294 eight-rank fork. The full fixture also maps the v269 launcher to the checked "
                  "source and supplies two test forks and synthetic manifest metadata. No donor weights verified.")
    if _sources() != hashes:
        raise RuntimeError("source change during CPU tests")
    _check_cpu(report)
    _save(_WORK / "cpu.json", report)
    return report


def _check_cpu(report):
    for tree in _TREES:
        pattern = r"[1-9]\d* passed" + ("" if tree in ("pr2h", _SIM.name) else r"(?:, \d+ skipped)?")
        if not re.fullmatch(pattern, report["pytest_cpu_" + tree]):
            raise ValueError(f"incomplete CPU tests for {tree}")
    for arm in ("a0_control", "a1b_pos_bank"):
        reg = report["regression"][arm]
        if (reg["unmodified"] not in ("350 passed", "1 failed, 349 passed", "2 failed, 348 passed")
                or reg["v294_fork_only"] not in ("350 passed", "1 failed, 349 passed")
                or reg["local_fork_fixture"] != "350 passed"):
            raise ValueError(f"incomplete regression for {arm}")


def _check_row(row, case, variant, digest):
    g51, _, g53, _ = _providers()
    mode, arm = _CASES[case]
    kd = mode == "stage3_live_kd"
    long = mode == "train_long_horizon"
    fast = variant == "production"
    carry = arm == "a1b_pos_bank"
    graft = carry or arm == "writer_aux_only"
    expected = dict(case=case, entrypoint=mode, arm=arm, variant=variant, source_digest=digest,
                    source=str(_SIM / "src"), hw=1024, frames=24 if long else 16, mbs=1 if long else 2,
                    mode="pos_bank" if carry else arm if graft else "none", objbank_v11_gates=carry,
                    seed=5200 if kd else 1414, warmup=_WARMUP, iters=_ITERS, graph_breaks=0,
                    writer_aux_weight=.1 if kd or graft else 0.)
    for k, v in expected.items():
        if row.get(k) != v or type(row[k]) is not type(v):
            raise ValueError(f"{case} {variant} unexpected {k} {row.get(k)}")
    unit = "episode" if kd else "step"
    samples = row[unit + "_ms"]
    losses = row["warmup_and_measured_losses"]
    if (len(samples) != _ITERS or len(losses) != _WARMUP + _ITERS or "GB300" not in row["gpu"]
            or any(not (math.isfinite(t) and t > 0) for t in [*samples, row["peak_alloc_GiB"]])
            or statistics.median(samples) != row["median_ms_per_" + unit] or not all(map(math.isfinite, losses))
            or ((kd or graft) and not 0 < row["writer_grad_norm"] < math.inf)):
        raise ValueError("invalid timing, gradients, loss or GPU")
    if kd:
        if (row["fast"] is not fast or row["future_frame_max_abs"] != 0 or row["future_frame_grad_max_abs"] != 0
                or not 0 < row["prefix_grad_max_abs"] < math.inf or row["writer_item_syncs"]
                or row["g54_export"] != dict(extra_tensors=0, bitwise_max_abs=0.)
                or (row["teacher_stripped_tensors"] > 0) != (arm == "soup7")
                or not all(0 < w < math.inf and math.isclose(total, kl + .1*w, abs_tol=1e-6)
                           for total, kl, w in zip(losses, row["kd_losses"], row["writer_aux_losses"], strict=True))):
            raise ValueError("invalid Stage-3 evidence")
        return
    calls = (_WARMUP + _ITERS) * row["ga"]
    if (row["ga"] != (4 if long else 2) or row["unique_graphs"] < 1 or not row["fast_stack"]
            or row["chunk_carry_len"] != 3 or bool(row["graft_tensors"]) != graft
            or row["state_updates"] != calls*carry or bool(row["probed_bank_ops"]) != carry
            or row["writer_aux_calls"] != calls*graft or bool(row["probed_aux_ops"]) != graft
            or row["aux_item_syncs"] or row["aux_dynamic_reads"]
            or (fast and (row["bank_item_syncs"] or row["bank_dynamic_reads"]))
            or (not fast and carry and not row["bank_item_syncs"])):
        raise ValueError("invalid training or writer evidence")
    trunk = row["g46"]
    hits = {k: 4*calls if fast and k != "tc_fft128" else 0 for k in g51.g46._counters()}
    if (trunk["kernel_hits"] != hits or trunk["active"] != fast
            or trunk["levers"] != (["g26a", "g26b"] if fast else [])
            or row["g57"]["active"] != fast or row["g57"]["refs"] != int(fast)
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
    diff = [abs(x-y) for x, y in zip(base["warmup_and_measured_losses"],
                                      prod["warmup_and_measured_losses"], strict=True)]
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
    digest = _providers()[0]._digest(hashes)
    if (report["wave"] != _WAVE or report["version"] != _VERSION or report["stale_sections"] != []
            or report["source"] != str(_SIM / "src") or report["allow_live_repo"] is not True
            or report["upstream_pin"] != _DEFAULT_PIN or report["upstream_sha256"] != verify_walnut_upstream_hashes()
            or report["files_sha256"] != hashes or (report["warmup"], report["iters"]) != (_WARMUP, _ITERS)
            or report["gpu_guard"] != _GUARD or report["gpu_index"] != 1 or report["source_commit"] != "444dc2b"
            or not re.fullmatch(r"[1-9]\d* passed", report["pytest_gpu1_pr2h"])):
        raise ValueError("invalid G57 report or stale sources")
    _check_cpu(report)
    for order, variants in _ORDERS.items():
        if list(report[order]) != (list(_CASES) if order == "forward" else list(reversed(_CASES))):
            raise ValueError("incorrect case order")
        for case, pair in report[order].items():
            if list(pair["rows"]) != list(variants):
                raise ValueError("incorrect variant order")
            for variant, row in pair["rows"].items():
                _check_row(row, case, variant, digest)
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
    g51 = _providers()[0]
    gpu = g51.g42._gpu()
    cpu = _WORK / "cpu.json"
    report = json.loads(cpu.read_text()) if cpu.exists() else {}
    if report.get("files_sha256") != hashes:
        report = _cpu()
    _check_cpu(report)
    tests = _pytest("gpu1", gpu=True)
    report.update(wave=_WAVE, version=_VERSION, stale_sections=[], source=str(_source()),
                  upstream_pin=_DEFAULT_PIN, upstream_sha256=verify_walnut_upstream_hashes(),
                  source_commit="444dc2b", allow_live_repo=True, gpu=gpu, gpu_index=1,
                  gpu_guard=_GUARD, torch=torch.__version__, triton=triton.__version__,
                  warmup=_WARMUP, iters=_ITERS, pytest_gpu1_pr2h=tests,
                  workload="Seeded fresh weights, synthetic resident clips, BF16 autocast, no donor weights. "
                  "Regional fullgraph and Walnut fast stack in both training arms. Native PR-2H writer-only "
                  "uses v302 with writer_aux_only and no carry. Stage 3 times eager G54 at weight 0.10 with "
                  "G52 fast off/on, SGD and a causal 128M student. Soup5 uses the B5 recipe. Soup7 uses a "
                  "seeded B5-shaped PR-2H writer-only teacher stripped and strict-loaded into the bare model.",
                  measurement="Fresh process per row. Synchronized wall time per optimizer step or KD episode. "
                  "Mean of the two order medians. Peak allocation resets after warmup. Writer dispatch probes "
                  "cover warmups. G54 scalar reads and future dependence are measured on a separate prefix probe.")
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
