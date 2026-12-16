"""Wave G62-PR2I-Stage3-RealSoup-RePin-SM103 v1.

Put PR-2J-v7 src on PYTHONPATH. For DDP, wrap the student with static_graph=True
first. Keep the bridge open through backward and optimizer.step().

    with build_pr2i_realsoup_stage3_bridge(checkpoint=path, student=student) as b:
        opt = torch.optim.SGD(b.trainable.parameters(), lr=1e-4)
        result = b(frames, prompt, target_masks=masks)
        result.loss.backward()
        opt.step()
    bare = b.export_clean_student()

Run this file with --bench --warmup 4 --iters 4 for paired 1024:16 mbs=2
timings. Use torchrun --standalone --nproc-per-node=2 with --smoke-50 for
the two-rank NCCL training check. Both commands update the same report.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
from types import FunctionType

import torch
import torch.distributed as dist

_WAVE = "G62-PR2I-Stage3-RealSoup-RePin-SM103"
_VERSION = "v1"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_PIN = _COMMIT[:7]
_MODULE = Path(__file__).resolve()
_ROOT = _MODULE.parents[3]
_SRC = _ROOT / "cache/walnut_pr2j_v7_src/src"
SOUP7 = _ROOT / "cache/soup7_b1_b5_a1b4k_b7a.pt"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g62_pr2i_stage3_realsoup_repin_gb300_bench.json"

if __name__ == "__main__":
    sys.path.insert(0, str(_MODULE.parents[2]))
    if importlib.util.find_spec("second_opt") is None:
        sys.path.insert(0, str(_SRC))

from gb300_speedup_lab.walnut_h4k4_lab import g59_stage3_realsoup_causal_endpoint_live_kd_sm103 as g59

g57 = g59.g57
RGB_NORM, ROUTER_REV = g59.RGB_NORM, g59.ROUTER_REV
PREFIXES, WRITER_WEIGHT = g59.PREFIXES, g59.WRITER_WEIGHT
OCC_WEIGHT, TEMPERATURE, MIN_IOU = g59.OCC_WEIGHT, g59.TEMPERATURE, g59.MIN_IOU
OCC_VIS_MIN, OCC_ABS_MAX, ABS_FG_AREA_MAX = g59.OCC_VIS_MIN, g59.OCC_ABS_MAX, g59.ABS_FG_AREA_MAX
endpoint_kd_loss = g59.endpoint_kd_loss
procedural_batch = g59.procedural_batch

# SHA256 over sorted src-relative paths, NUL separators and binary file
# digests. This covers unloaded kernels as well. Report individual hash
# failures for the Stage-3 modules before executing additional imports.
_TREE_SHA256 = "2dfa7c4d5254541ca633885d67c143ac11f7792c0b37a2d69cefd4358c19152a"
_STAGE3_PINS = {
    "second_opt.vos.attention_3d": "ab52ddeec721ff5f16e5fbca63c2e65f6f73a635ef4804ba5e5a26e23b8e88a2",
    "second_opt.vos.data": "09c0929fe3faaa12f58ab8a23e5ee7a97a3d25d4522d91fc9739c2841d943066",
    "second_opt.vos.ema_clip": "cf8b624899618bdac8d11febf18fcbd0c3b64115997abe8623f1871d576295e4",
    "second_opt.vos.self_kd": "8e1fc1654bee17feacf15d560e83774036bfab5df89a0c6d392d58f8ef298135",
    "second_opt.vos.train_vos": "b60e85cbace1ea5302b76b70db038c374dface3c97a243cc3ff59ebf0262d93f",
    "second_opt.vos.vos_aug_triton": "be8460654e1695f080bf994806c0078064084e05c98092a8cc66d9fd723c0d54",
    "second_opt.vos.models": "dadd25103a43e6209762b49352f698496186aa8c93deda62cc109f9db27094bc",
    "second_opt.vos.object_bank_v1": "fbbbebb2c6e0deb5ff9701ccd37e41ac06f92c7a3412443074ca3ebb2fa18cfc",
    "second_opt.vos.loss_kernels_q4": "42c08d3a78924283f2c6733a8f60080d629612b95bbefd30042d98f8332f5394",
    "second_opt.vos.metrics": "893647462c32b94a0fc8e55ba8d5dbb5d62fd49678229fc888fec94751d535c0",
}


def verify_pr2i_stage3_hashes(pin=None, *, allow_live_repo=True):
    """Check the patched sources on every acquisition, including shared leases."""
    if type(allow_live_repo) is not bool:
        raise TypeError("allow_live_repo must be a bool")
    if pin not in (None, _PIN, _COMMIT, "pr2i_" + _PIN):
        raise ValueError(f"unknown PR-2I pin {pin!r}")
    if (g59._VERSION, g57._VERSION) != ("v4", "v2"):
        raise RuntimeError("G62 requires G59 v4 and G57 v2")
    # The private release bindings below depend on these exact two providers.
    g57.g55._check_digest("G59 v4", Path(g59.__file__),
                          "bc7ed9cbe279ef0b977fec1bc3089ec3ddf903aa7268e294ac48d9e9efda8ec4")
    g57.g55._check_digest("G57 v2", Path(g57.__file__),
                          "913591bea927c25ec766c1eec5edb4f7b6b59f7db3feb0325dc54663273dfbea")
    root = g57._source()
    if not allow_live_repo and root != _SRC.resolve():
        raise RuntimeError(f"live Walnut source disabled for {root}")
    g57._origins(root)
    tree = hashlib.sha256()
    actual = {}
    for path in sorted((root / "second_opt").rglob("*")):
        if path.is_symlink() or path.suffix == ".so":
            raise RuntimeError(f"unexpected PR-2I source at {path}")
        if path.suffix not in (".py", ".cu"):
            continue
        rel = path.relative_to(root)
        name = ".".join(rel.with_suffix("").parts) if path.suffix == ".py" else rel.as_posix()
        digest = g57._sha(path)
        actual[name] = digest
        tree.update(rel.as_posix().encode() + b"\0" + bytes.fromhex(digest))
    for name, expected in _STAGE3_PINS.items():
        if actual.get(name) != expected:
            raise RuntimeError(f"{name} expected SHA-256 {expected}, got {actual.get(name)} at {root}")
    if tree.hexdigest() != _TREE_SHA256:
        raise RuntimeError(f"PR-2I source SHA-256 mismatch at {root}, got {tree.hexdigest()}")
    # Keep the Stage-3 imports unchanged. GPU augmentation is pinned but loaded on demand.
    for name in ("self_kd", "attention_3d", "models", "object_bank_v1", "loss_kernels_q4", "metrics"):
        importlib.import_module("second_opt.vos." + name)
    g57._origins(root)
    return actual


def load_pr2i_frozen_soup_teacher(checkpoint, device="cpu", *, allow_live_repo=True):
    """Apply PR-2I I-01 before opening the checkpoint and again to the entire lineage."""
    verify_pr2i_stage3_hashes(allow_live_repo=allow_live_repo)
    from second_opt.vos import models, self_kd

    self_kd.validate_cleanroom_teacher_source(checkpoint)
    path = Path(checkpoint).expanduser()
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(ckpt, Mapping):
        raise ValueError("expected a Soup7 checkpoint mapping")
    self_kd.validate_cleanroom_teacher_source(path, ckpt)
    for key, expected in (("rgb_norm", RGB_NORM), ("router_rev", ROUTER_REV)):
        if ckpt.get(key) != expected:
            raise ValueError(f"expected {key}={expected!r}, got {ckpt.get(key)!r}")
    state = self_kd._strip_state_dict_prefixes(g59._soup_state(ckpt))
    cfg = ckpt.get("model_config")
    if not isinstance(cfg, Mapping) or not ckpt.get("model_preset"):
        raise ValueError("Soup7 requires model_config and model_preset")
    if cfg.get("causal_temporal") or cfg.get("objbank_mode", "none") != "none":
        raise ValueError("expected a non-causal, bank-free Soup7")
    # Keep the checkpoint's Hyena reference grid for both prefix lengths.
    opts = {k: v for k, v in cfg.items()
            if k in models.VOSModelConfig.__dataclass_fields__ and k != "preset_name"}
    for key in ("layer_pattern", "gmoe_layer_indices"):
        if key in opts:
            opts[key] = tuple(opts[key])
    cuda = torch.device(device).type == "cuda"
    opts.update(hyena_backend="triton" if cuda else "pytorch", grad_checkpoint=False,
                use_fp8_sdpa=cuda and cfg.get("use_fp8_sdpa", False))
    with torch.random.fork_rng(devices=[]):
        teacher = models.build_vos_model(ckpt["model_preset"], **opts)
    if len(state) != 366 or state.keys() != teacher.state_dict().keys():
        raise ValueError("Soup7 must match all 366 PR-2I model keys exactly")
    teacher.load_state_dict(state, strict=True)
    return teacher.to(device).eval().requires_grad_(False)


def _bind(fn, **dependencies):
    """Give a provider function private release bindings without patching a shared module."""
    local = FunctionType(fn.__code__, dict(fn.__globals__, **dependencies), fn.__name__,
                         fn.__defaults__, fn.__closure__)
    local.__kwdefaults__ = fn.__kwdefaults__
    return local


class _NativeAttention:
    # G59 calls the old KV context directly around its student. PR-2I owns
    # digest selection, producer validation and pooled mask guards end to end.
    _kv_scope = nullcontext

    @staticmethod
    def build_pr2h_stage3_bridge(*args, **kwargs):
        acquire = _bind(g57.build_pr2h_stage3_bridge, verify_walnut_upstream_hashes=verify_pr2i_stage3_hashes)
        lease = acquire(*args, **kwargs)
        # G57 has normalized the bank mode. On the shallow lease this switch
        # only disables its old CUDA KV wrapper around teacher_chunk.
        lease._pr2h = False
        return lease


class CausalEndpointStage3Bridge(g59.CausalEndpointStage3Bridge):
    """Share G59's frozen-prefix op, lease IDs, loss and export with PR-2I attention."""

    __init__ = _bind(g59.CausalEndpointStage3Bridge.__init__, g57=_NativeAttention, _PIN=_COMMIT)
    __call__ = _bind(g59.CausalEndpointStage3Bridge.__call__, g57=_NativeAttention)


def build_pr2i_realsoup_stage3_bridge(teacher=None, student=None, *, checkpoint=None, device=None,
                                      size=512, fast=True, allow_live_repo=True):
    """Acquire a T=16 bridge using a frozen teacher or an explicit Soup7 checkpoint."""
    if teacher is None:
        if checkpoint is None:
            raise ValueError("provide a teacher or an explicit Soup7 checkpoint")
        if device is None:
            device = "cpu" if student is None else next(student.parameters()).device
        teacher = load_pr2i_frozen_soup_teacher(checkpoint, device, allow_live_repo=allow_live_repo)
    elif student is None:
        verify_pr2i_stage3_hashes(allow_live_repo=allow_live_repo)
    if student is None:
        from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54
        student = g54.build_student(next(teacher.parameters()).device, size=size, t_len=16).train()
    return CausalEndpointStage3Bridge(teacher, student, fast=fast, allow_live_repo=allow_live_repo)


def files_sha256(checkpoint):
    """Include the executed release, lab providers, tests and actual checkpoint in the report."""
    hashes = verify_pr2i_stage3_hashes()
    from second_opt.vos import self_kd
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
        g54_stage3_student_writer_aux_live_kd_sm103 as g54,
    )
    self_kd.validate_cleanroom_teacher_source(checkpoint)
    paths = dict(module=_MODULE, tests=_MODULE.parent / "tests" / ("test_" + _MODULE.name),
                 soup7=Path(checkpoint).expanduser(), g59=Path(g59.__file__), g57=Path(g57.__file__),
                 g55=Path(g57.g55.__file__), g54=Path(g54.__file__), g52=Path(g54.g52.__file__),
                 g39=Path(g54.g52.g39.__file__), g34=Path(g54.g52.g34.__file__), g29=Path(g29.__file__))
    hashes.update({name: g57._sha(path) for name, path in paths.items()})
    hashes.update(self_kd=hashes["second_opt.vos.self_kd"], q4=hashes["second_opt.vos.loss_kernels_q4"],
                  metrics=hashes["second_opt.vos.metrics"], attention_3d=hashes["second_opt.vos.attention_3d"])
    return hashes


_SMOKE_STEPS = 50
_LOG_STEPS = (1, 10, 20, 30, 40, _SMOKE_STEPS)


def _summarize_steps(values, ranks, logs):
    if len(ranks) == 1:
        return g59._summarize_steps(values, ranks, logs)
    if (len(ranks) != 2 or values.shape != (_SMOKE_STEPS, len(g59._METRICS))
            or any(len(rank["step_ms"]) != _SMOKE_STEPS for rank in ranks)
            or tuple(row["step"] for row in logs) != _LOG_STEPS):
        raise RuntimeError("incomplete two-rank 50-step smoke")
    if not values.isfinite().all():
        raise RuntimeError("non-finite loss or gradient in G62 training")
    series = dict(zip(g59._METRICS, values.T.tolist(), strict=True))
    rates = {key: statistics.fmean(series[key]) for key in g59._RATES}
    if not all(0. < rates[k] < 1. for k in ("gt_visible_t7", "gt_visible_t15")):
        raise RuntimeError("smoke requires visible and absent GT at both endpoints")
    times = [max(pair) for pair in zip(*(r["step_ms"] for r in ranks), strict=True)]
    for rank in ranks:
        if rank["g54_export"] != dict(extra_tensors=0, bitwise_max_abs=0.):
            raise RuntimeError(f"G54 export changed the student on rank {rank['rank']}")
        if rank["future_frame_max_abs"] != 0. or rank["future_frame_grad_max_abs"] != 0.:
            raise RuntimeError(f"causal leak on rank {rank['rank']}")
        if rank["graph_breaks"]:
            raise RuntimeError(f"graph break on rank {rank['rank']}")
    return dict(step_ms=times, median_ms=statistics.median(times), ms_per_step=statistics.fmean(times),
                peak_vram_gib_per_rank=[r["peak_vram_gib"] for r in ranks],
                graph_breaks=max(r["graph_breaks"] for r in ranks), ranks=ranks,
                g54_export=ranks[0]["g54_export"], gate_pass_rates=rates, logs=logs,
                first20_mean=statistics.fmean(series["loss"][:20]),
                last20_mean=statistics.fmean(series["loss"][-20:]),
                causal_leak=max(max(r["future_frame_max_abs"], r["future_frame_grad_max_abs"]) for r in ranks),
                **series)


# Reuse the actual G59 v4 training loop, including the two static-graph
# reducers, gradient finalization, suffix VJP and byte-for-byte G54 check.
_measure = _bind(g59._measure, load_frozen_soup_teacher=load_pr2i_frozen_soup_teacher,
                 build_realsoup_stage3_bridge=build_pr2i_realsoup_stage3_bridge,
                 _LOG_STEPS=_LOG_STEPS, _summarize_steps=_summarize_steps)


def _gb300():
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (10, 3):
        raise RuntimeError("G62 timing and smoke require a GB300 (SM103)")
    torch.cuda.set_device(device)
    return device, torch.cuda.get_device_name(device)


def _run(*, checkpoint, steps, warmup, size, batch_size, objects, smoke):
    if steps < 1 or warmup < 0 or size < 64 or size % 16 or batch_size < 1 or not 1 <= objects <= 4:
        raise ValueError("expected positive steps and batch, nonnegative warmup, 1-4 objects and size >=64 divisible by 16")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != (2 if smoke else 1):
        raise ValueError("use one rank for --bench and exactly two ranks for --smoke-50")
    device, name = _gb300()
    if smoke:
        dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank() if smoke else 0
        hashes = files_sha256(checkpoint) if rank == 0 else None
        opts = dict(steps=steps, warmup=warmup, size=size, batch_size=batch_size,
                    objects=objects, device=device, rank=rank, world=world)
        if smoke:
            result = dict(smoke_50=_measure(checkpoint, fast=True, **opts))
        else:
            # Each arm starts from the same seed with fresh models and optimizer.
            bench = dict(hw=size, frames=16, mbs=batch_size, warmup=warmup, iters=steps)
            for order, variants in (("forward", ("eager", "g62")), ("reverse", ("g62", "eager"))):
                bench[order] = {key: _measure(checkpoint, fast=key == "g62", **opts) for key in variants}
            medians = {key: statistics.fmean(bench[order][key]["median_ms"] for order in ("forward", "reverse"))
                       for key in ("eager", "g62")}
            bench["summary"] = dict(mean_median_ms=medians, speedup=medians["eager"] / medians["g62"])
            result = dict(bench=bench)
        if rank:
            return None
        if hashes != files_sha256(checkpoint):
            raise RuntimeError("G62 sources or teacher changed during the run")
        return dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=hashes,
                    commit=_COMMIT, pin=_PIN, g59_version=g59._VERSION, g57_version=g57._VERSION,
                    source=str(g57._source()), allow_live_repo=True,
                    rgb_norm=RGB_NORM, router_rev=ROUTER_REV, gpu=name, occ_vis_min=OCC_VIS_MIN,
                    occ_abs_max=OCC_ABS_MAX, abs_fg_area_max=ABS_FG_AREA_MAX,
                    checkpoint=str(checkpoint), teacher_prefixes=list(PREFIXES), kd_frames=[7, 15],
                    hard_frames=list(range(1, 16)), writer_aux_weight=WRITER_WEIGHT,
                    temperature=TEMPERATURE, min_iou=MIN_IOU, occ_kd_weight=OCC_WEIGHT, **result)
    finally:
        if smoke:
            dist.destroy_process_group()


def _save_report(path, report):
    """Merge only results for the same release, providers, tests and teacher."""
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text())
        keys = ("wave", "version", "commit", "files_sha256", "stale_sections")
        if all(previous.get(k) == report[k] for k in keys):
            for section in ("bench", "smoke_50"):
                if section in previous and section not in report:
                    report[section] = previous[section]
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    stage.write_text(payload)
    stage.replace(path)
    return report


def benchmark(path=BENCH_JSON, *, checkpoint=SOUP7, iterations=4, warmup=4,
              size=1024, batch_size=2, objects=2):
    report = _run(checkpoint=checkpoint, steps=iterations, warmup=warmup, size=size,
                  batch_size=batch_size, objects=objects, smoke=False)
    return _save_report(path, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--smoke-50", action="store_true")
    parser.add_argument("--soup7", type=Path, default=SOUP7)
    parser.add_argument("--output", type=Path, default=BENCH_JSON)
    parser.add_argument("--size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--objects", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--iters", "--iterations", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=4)
    args = parser.parse_args(argv)
    opts = dict(checkpoint=args.soup7, objects=args.objects)
    if args.size is not None:
        opts["size"] = args.size
    if args.batch_size is not None:
        opts["batch_size"] = args.batch_size
    if args.smoke_50:
        opts.setdefault("size", 512)
        opts.setdefault("batch_size", 1)
        report = _run(steps=_SMOKE_STEPS, warmup=0, smoke=True, **opts)
        if report is not None:
            _save_report(args.output, report)
    else:
        report = benchmark(args.output, iterations=args.iters, warmup=args.warmup, **opts)
    if report is not None:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
