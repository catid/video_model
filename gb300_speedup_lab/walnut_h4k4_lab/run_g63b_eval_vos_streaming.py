#!/usr/bin/env python3
r"""G68A v3. Run PR-2I b920b5e with one G63B v3 K=1 stream per shard geometry.

    python -B run_g63b_eval_vos_streaming.py --pr2i-root /path/to/second \
        --g63b-require-eligible --g63b-stats-json rank0.json -- \
        --ckpt student.pt --which ema --dataset davis --img-size 512 \
        --window 16 --mem-policy recent_fifo --stream-hmm-v4 --shard 0/8 --out results
    python -B run_g63b_eval_vos_streaming.py --merge-shards results
    python -B run_g63b_eval_vos_streaming.py --certify-out-json cert.json \
        --ckpt student.pt --which raw --data-root DATA --val-manifest VAL

PR-2I owns the checkpoint, split, prompts, fusion, metrics and output schemas.
In both strict and chunk4 the model steps causally, with a pinned prompt and
up to 14 history slots. G63B requires --window 16 --mem-policy recent_fifo.
Use off for vanilla, or eager for the same G63B transitions
without capture. Unsupported models and sliding-window-only features fall
back to PR-2I unless eligibility is required. Eager and cuda_graph shards
can merge together. Keep vanilla shards separate and use per-shard stats files.

Use --g63b-balance-shards on every rank and for merge to restore native LPT
output order. Use --max-videos 0 and a subset manifest for partial cohorts.
For rolling video batches, native fallback must be known at partition time.
Use --g63b-mode off if the model turns out to be ineligible.
--g63b-share-video-stem caches at most one block plus its preceding prompt.

Certification runs two official DAVIS shards per mode sequentially on one
B300, optionally restricted by --video-subset-manifest. Use a subset with
at least two videos. Temporary shard outputs are removed after comparison.
Balanced certification checks native and G63B parity separately. Each pair
must match on both DAVIS metrics and the raw per-frame JSONL digest.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import wraps
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from threading import Lock, get_ident
from types import SimpleNamespace
from unittest.mock import patch


_WAVE = "G68A-Run-G63B-Eval-VOS-Streaming-Runner"
_VERSION = "v3"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_EVAL_SHA256 = "5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c"
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_DEFAULT_ROOT = _REPO.parent / "cache/walnut_pr2k_src"
_CERT_ROOT = _REPO.parent / "cache"
_FIFO_REQUIRED = "G63B O(1) requires --window 16 --mem-policy recent_fifo"
_BLOCK = 16
_MAX_POLICY_INT = 1 << 24  # Match G63B before importing the selected checkout.


def _add_policy_args(parser, prefix=""):
    """Shared by the two standalone runners before selecting a PR-2K checkout."""
    def positive(value):
        number = int(value) if value.isascii() and value.isdecimal() else 0
        if not 1 <= number <= _MAX_POLICY_INT:
            raise argparse.ArgumentTypeError(f"expected a positive integer <= {_MAX_POLICY_INT}")
        return number

    def grid(value):
        dims = tuple(positive(part) for part in value.split(","))
        if len(dims) not in (1, 2):
            raise argparse.ArgumentTypeError("expected N or H,W")
        return dims * 2 if len(dims) == 1 else dims

    class SetOnce(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            previous = getattr(namespace, self.dest)
            if previous is not None and previous != values:
                parser.error(f"conflicting values for {option_string}")
            setattr(namespace, self.dest, values)

    parser.add_argument("--" + prefix + "u1-ref-hw", type=grid, action=SetOnce, metavar="H,W",
                        help="enable FOV-normalized RoPE with reference grid N or H,W")
    parser.add_argument("--" + prefix + "dustbin-ref-tokens", type=positive, action=SetOnce, metavar="N",
                        help="enable scale-normalized dustbin with N reference tokens")


def _parse_args(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    _add_policy_args(parser, "g63b-")
    parser.add_argument("--g63b-mode", choices=("cuda_graph", "eager", "off"), default="cuda_graph")
    parser.add_argument("--g63b-kv-policy", choices=("fifo", "spread", "transformed_age_qual"), default="fifo")
    parser.add_argument("--g63b-protect-recent", type=int, choices=range(14), default=0)
    parser.add_argument("--g63b-quality-mode", choices=("fg_conf", "occ_fg_conf"))
    parser.add_argument("--g63b-min-commit-qual", type=float, default=0.12)
    parser.add_argument("--g63b-qm-prompt-alpha", type=float, default=0.)
    parser.add_argument("--g63b-ic2-dyn-decay", type=float, default=1.)
    parser.add_argument("--g63b-anchor-warp-min-dice", type=float, default=0.)
    for flag in ("qm-vis-gate", "ic2-slot-aligned", "mf-delayed-rel", "pool-kv", "zero-copy-kv",
                 "balance-shards", "share-video-stem", "area-rescue"):
        parser.add_argument("--g63b-" + flag, action="store_true")
    parser.add_argument("--pr2i-root", type=Path)
    parser.add_argument("--g63b-stats-json", type=Path)
    parser.add_argument("--g63b-ckpt-list", type=Path)
    parser.add_argument("--g63b-frame-cache-gb", type=float, default=32.0)
    parser.add_argument("--g63b-require-eligible", action="store_true")
    parser.add_argument("--certify-out-json", type=Path)
    args = list(sys.argv[1:] if argv is None else argv)
    if "--" in args:
        args.remove("--")
    opts, rest = parser.parse_known_args(args)
    if not math.isfinite(opts.g63b_frame_cache_gb) or opts.g63b_frame_cache_gb < 0:
        parser.error("--g63b-frame-cache-gb must be finite and nonnegative")
    if opts.g63b_ckpt_list:
        conflicts = {"--ckpt", "--out", "--out-dir", "--merge-shards", "--merge-only", "--self-test"}
        if opts.certify_out_json or any(arg.partition("=")[0] in conflicts for arg in rest):
            parser.error("--g63b-ckpt-list conflicts with certification, merge, self-test and single paths. "
                         "Put ckpt and out inside --g63b-ckpt-list")
    for key in ("min_commit_qual", "qm_prompt_alpha", "ic2_dyn_decay", "anchor_warp_min_dice"):
        if not 0 <= getattr(opts, "g63b_" + key) <= 1:
            parser.error("--g63b-" + key.replace("_", "-") + " must be in [0,1]")
    if opts.g63b_quality_mode is None:
        opts.g63b_quality_mode = "occ_fg_conf" if opts.g63b_kv_policy == "transformed_age_qual" else "fg_conf"
    return opts, rest


def _controller(opts):
    return {key: getattr(opts, "g63b_" + key) for key in (
        "kv_policy", "protect_recent", "quality_mode", "min_commit_qual", "qm_prompt_alpha", "qm_vis_gate",
        "ic2_dyn_decay", "ic2_slot_aligned", "mf_delayed_rel", "pool_kv", "zero_copy_kv",
        "area_rescue", "anchor_warp_min_dice")}


def _provenance(policy, dustbin, u1_rope_policy):
    sources = dict(g63b=_MODULE.with_name("g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103.py"),
                   g28=_MODULE.with_name("g28_128m_o1_stream_sm103.py"), g68a=_MODULE)
    return dict(name="G63B", revision="v3", runner="G68A", runner_revision=_VERSION,
                source_sha256={k: _sha(v) for k, v in sources.items()}, dustbin=dustbin,
                dustbin_policy=dustbin, u1_rope_policy=u1_rope_policy,
                controller=dict(policy, k_mem=16, mf_num_mature=4 if policy["mf_delayed_rel"] else 0,
                                asym_kv_mode="pool_t_gt_0" if policy["pool_kv"] else "match_causal_full"))


def _discover_root(explicit):
    for entry in ([explicit] if explicit is not None else [*sys.path, _DEFAULT_ROOT]):
        path = Path(entry).expanduser().resolve()
        root = path.parent if (path / "second_opt/__init__.py").is_file() else path
        if ((root / "src/second_opt/__init__.py").is_file()
                and (root / "results_vos/eval_vos_streaming.py").is_file()):
            return root
    raise ValueError("Cannot locate PR-2I b920b5e. Set PYTHONPATH or pass --pr2i-root /path/to/second")


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _datasets(value):
    names = {"davis": "davis2017", "lvos": "lvos_v2"}
    return ",".join(names.get(s.strip(), s.strip()) for s in value.split(","))


@contextmanager
def _evaluator(root):
    path = root / "results_vos/eval_vos_streaming.py"
    if path.is_symlink() or _sha(path) != _EVAL_SHA256:
        raise RuntimeError(f"Expected PR-2I b920b5e evaluator at {path}")
    original = sys.path[:]
    try:
        sys.path[:0] = [str(root / "src"), str(root), str(_REPO)]
        spec = importlib.util.find_spec("second_opt")
        if not spec or not spec.origin or Path(spec.origin).resolve() != root / "src/second_opt/__init__.py":
            raise RuntimeError(f"second_opt from a different checkout than {root}")
        from results_vos import eval_vos_streaming as ev

        if Path(ev.__file__).resolve() != path:
            raise RuntimeError(f"Mixed streaming evaluators, expected {path}")
        build = ev.build_arg_parser

        def build_parser():
            parser = build()
            parser.add_argument("--out-dir", dest="out", type=Path, help="Alias for --out")
            parser.add_argument("--dataset", dest="datasets", type=_datasets,
                                help="Dataset name or list, including davis, lvos and sav")
            parser.add_argument("--eval-resolution", dest="img_size", type=int, choices=(512, 1024),
                                default=argparse.SUPPRESS, help="Walnut alias for --img-size")
            for action in parser._actions:
                if action.dest == "which":
                    # argparse applies type conversion before checking native choices.
                    action.type = lambda value: "raw" if value == "model" else value
                    action.help = "Checkpoint weights (--which model is an alias for --which raw)"
                # argparse treats the literal percent in b920b5e's help as a format directive.
                if action.help:
                    action.help = action.help.replace("0.000%", "0.000%%")
            parser.formatter_class = argparse.RawDescriptionHelpFormatter
            parser.epilog = f"""G63B streaming options
  --pr2i-root PATH, --g63b-mode {{cuda_graph,eager,off}} (default cuda_graph)
  --g63b-stats-json PATH, --g63b-require-eligible, --certify-out-json PATH
  --g63b-ckpt-list PATH sweeps JSON entries with ckpt and out, reusing graphs.
  --g63b-frame-cache-gb FLOAT sets the sweep RAM budget (default 32, 0 disables).
  --g63b-balance-shards balances whole videos. Pass it again for exact-order merge.
  --g63b-share-video-stem reuses RGB features across objects in one video.
  --g63b-u1-ref-hw N or H,W, --g63b-dustbin-ref-tokens N

{_FIFO_REQUIRED}. Controller options
  --g63b-kv-policy {{fifo,spread,transformed_age_qual}}
  --g63b-protect-recent INT (0..13, default 0)
  --g63b-quality-mode {{fg_conf,occ_fg_conf}}, --g63b-min-commit-qual 0.12
  --g63b-area-rescue enables two-frame area recovery in occ_fg_conf mode.
  --g63b-anchor-warp-min-dice FLOAT sets a commit threshold (0..1, 0 disables).
  --g63b-qm-prompt-alpha FLOAT, --g63b-qm-vis-gate
  --g63b-ic2-dyn-decay FLOAT, --g63b-ic2-slot-aligned
  --g63b-mf-delayed-rel, --g63b-pool-kv, --g63b-zero-copy-kv"""
            return parser

        with patch.object(ev, "build_arg_parser", build_parser):
            yield ev
    finally:
        sys.path[:] = original


def _provider():
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    if g._VERSION != "v3" or g._COMMIT != _COMMIT:
        raise RuntimeError("Expected G63B v3 for PR-2I b920b5e")
    return g


def _build_stream(ad, graph, controller=None):
    # G63B also checks the live source tree, parameter count, layer pattern,
    # device, precision, hooks, MF-bank and IC2 before allocating graph state.
    return _provider().build_pr2i_128m_o1_cudagraph_streamer(
        ad.model, k_mem=16, dtype=ad._amp_dtype, cuda_graph=graph, allow_live_repo=True, **(controller or {}))


class _TrackState:
    """Park one object between blocks without rebinding graph input addresses."""

    def __init__(self, stream):
        engine = stream._engine
        # Cold eager reset leaves prompt KV staged until the first query.
        # Allocate before recording either the snapshot or its pointer signature.
        engine._materialize_prompt_kv()
        # G28's snapshot covers step-mutated state, including KV, MF-bank,
        # Hyena, GDN2, QM, dynamic IC2 and rescue state. Also save reset-only anchors.
        self.pairs = engine._snapshot_mutable_state()
        seen = {id(t) for t, _ in self.pairs}
        for t in (engine._prompt_area_t, engine.phi0_in, engine.m0_2ch_in,
                  engine.phi0_mid, engine.m0_2ch_mid, *vars(engine.dec_state).values()):
            if t is not None and id(t) not in seen:
                self.pairs.append((t, t.clone()))
                seen.add(id(t))
        self.pointers = engine._anchor_ptr_sig()
        self._save_cursor(stream)

    def _save_cursor(self, stream):
        self.index = stream.step_idx
        self.lengths = {i: bank.n_valid for i, bank in stream._engine.kv_banks.items()}

    def save(self, stream):
        self._save_cursor(stream)
        for live, saved in self.pairs:
            saved.copy_(live)

    def restore(self, stream):
        engine = stream._engine
        if self.pointers != engine._anchor_ptr_sig():
            raise RuntimeError("G63B state storage changed between objects")
        stream.step_idx = self.index
        for i, length in self.lengths.items():
            engine.kv_banks[i].n_valid = length
        for live, saved in self.pairs:
            live.copy_(saved)


def _normalize(ad, frames):
    import torch

    # Same FP32 operation order and constants as _forward_windows_tta_batch.
    rgb = torch.stack(frames).to(device=ad.device, dtype=torch.float32,
                                 non_blocking=ad.device.type == "cuda").mul_(1.0 / 255.0)
    if ad._rgb_norm_mode != "none":
        rgb.sub_(ad._im_mean[0]).mul_(ad._im_inv_std[0])
    return rgb


def _extract(out):
    masks = out["mask_logits"]
    occ = out["occ_logits"]
    iou = out.get("pred_iou")
    if iou is None and isinstance(out.get("mem_quality"), Mapping):
        iou = out["mem_quality"].get("pred_iou")
    # G63B v3 returns a spatial auxiliary QM mask, never a scalar IoU
    # estimate. Preserve PR-2I's null pred_iou and fg_conf fallback.
    if masks.ndim != 5 or masks.shape[:3] != (1, 1, 1) or occ.numel() != 1:
        raise ValueError("Expected K=1 G63B mask and occupancy logits")
    return masks[0, 0, 0], occ.reshape(()), None if iou is None else iou.reshape(()), out.get("qm_coarse_logits")


class _Stream:
    def __init__(self, stream, graph, report):
        self.stream = stream
        self.graph = graph
        self.report = report
        self.graphs = None
        self.counts = dict.fromkeys(("replays", "gdn2_gluon_calls", "gdn2_wave6_calls"), 0)
        self.share_video_stem = report["share_video_stem"]
        if self.share_video_stem:
            self.counts.update(stem_cache_hits=0, stem_cache_misses=0, stem_replays=0)

    def reset(self, ad):
        frame = _normalize(ad, [ad._prompt_frame_u8])
        kwargs = dict(frame_idx=ad._prompt_frame_idx) if self.share_video_stem else {}
        self.stream.reset(frame, ad._prompt_mask_dev.unsqueeze(0), **kwargs)
        self.report["resets"] += 1
        if self.graph:
            graphs = tuple(self.stream._graphs)
            if not self.stream.graph_active or len(graphs) != 15:
                raise RuntimeError("G63B did not capture all 15 prefix graphs")
            if self.share_video_stem:
                if self.stream._stem_graph is None:
                    raise RuntimeError("G63B did not capture the RGB stem")
                graphs += (self.stream._stem_graph,)
            if self.graphs is None:
                self.report["captures"] += 1
                self.report["graphs"] += len(graphs)
                self.graphs = graphs
            elif any(a is not b for a, b in zip(graphs, self.graphs, strict=True)):
                raise RuntimeError("G63B recaptured graphs during reset")

    def predict(self, ev, ad, rgb, first=0):
        """Copy borrowed outputs into bounded staging buffers before the next replay."""
        torch = ev.torch
        n, _, h, w = rgb.shape
        masks = rgb.new_empty((n, h, w))
        occ = rgb.new_empty(n)
        iou = rgb.new_empty(n)
        has_iou = None
        history = torch.full((n, 14), -1, device=rgb.device, dtype=torch.int64)
        audit = self.graph and rgb.is_cuda
        if audit:
            before = torch.cuda.memory_stats(rgb.device)["allocation.all.allocated"]
        for i in range(n):
            if self.stream.step_idx > 1:
                history[i].copy_(self.stream.fifo_step[0])
            frame = rgb[i:i+1]
            out = self.stream.step(frame, frame_idx=first + i) if self.share_video_stem else self.stream.step(frame)
            mask, logit, score, _ = _extract(out)
            if mask.shape != (h, w):
                raise ValueError("Unexpected G63B mask geometry")
            self.report["steps"] += 1
            masks[i].copy_(mask)
            occ[i].copy_(logit)
            if has_iou is not None and has_iou != (score is not None):
                raise RuntimeError("Inconsistent pred_iou outputs")
            has_iou = score is not None
            if has_iou:
                iou[i].copy_(score)
        if audit:
            delta = torch.cuda.memory_stats(rgb.device)["allocation.all.allocated"] - before
            self.report["replay_allocations"] += delta
            if delta:
                raise RuntimeError(f"G63B replay made {delta} device allocations")
        if ad.cfg.occ_logit_offset:
            occ.add_(ad.cfg.occ_logit_offset)
        if history.is_cuda:
            # Queue IDs before the native blocking statistics transfer on the
            # same stream so logging introduces no extra synchronization.
            host = torch.empty_like(history, device="cpu", pin_memory=True)
            host.copy_(history, non_blocking=True)
            history = host
        stats = ev._compute_batched_frame_stats_device(
            masks[None], occ[None], iou[None] if has_iou else None)[0]
        return masks, torch.from_numpy(stats[:, 0].astype("float32")), stats, history.tolist()

    def collect(self):
        for key, previous in self.counts.items():
            current = getattr(self.stream, key)
            self.report[key] += current - previous
            self.counts[key] = current

    def close(self):
        self.graphs = None
        try:
            self.collect()
        finally:
            self.stream.close()


def _commit(ad, frames, indices, block):
    first, (masks, occ, stats, retained) = block
    infos = []
    for frame, t in zip(frames, indices, strict=True):
        j = t - first
        history = [ad._prompt_frame_idx + s for s in retained[j] if s > 0]
        infos.extend(ad._commit_chunk_outputs(
            [frame], [t], history, len(history) + 2, masks[j:j+1], None, None,
            precomputed_stats_np=stats[j:j+1]))
        # Only native sliding-window selection uses these cached RGB frames.
        ad._history.clear()
        ad._hist_idx_by_frame_idx.clear()
    sl = slice(indices[0] - first, indices[-1] - first + 1)
    return masks[sl], occ[sl], infos


def _infer_video(ev, video, factory, session, **kwargs):
    """Bound RGB and logits independently of T. Only PR-2I's compact results accumulate."""
    if session.report.get("share_video_stem") and len(video.objects) > 1:
        # A prompt at the block boundary is seeded on its first query in
        # the next block, after another object may have reached that block's end.
        with session.stream.video_stem_scope(_BLOCK + 1):
            return _run_video(ev, video, factory, session, **kwargs)
    return _run_video(ev, video, factory, session, **kwargs)


def _run_video(ev, video, factory, session, **kwargs):
    frames = {}
    workers = kwargs.get("io_workers", 8)
    runner = ev._StreamingVideoRunner(video, factory, preloaded_frames=(frames, None), **kwargs)
    states = {}
    try:
        for start in range(0, runner.n_frames, _BLOCK):
            end = min(start + _BLOCK, runner.n_frames)
            decoded = ev.preload_video_frames_u8(
                video.frame_paths[start:end], runner.img_size, max_workers=workers,
                use_inter_area=runner.stream_inter_area, resize_policy=runner.resize_policy)
            frames.update(enumerate(decoded, start))
            rgb = None
            predictions = {}
            while runner.t_cur < end:
                runner.chunk_n = min(4 if runner.mode == "chunk4" else 1, end - runner.t_cur)
                tasks = runner.prepare_next_step()
                outputs = []
                for oid, ad, raw, indices, _ in tasks:
                    if oid not in predictions:
                        first = indices[0]
                        if first == ad._prompt_frame_idx + 1:
                            session.reset(ad)
                        elif oid in states:
                            states[oid].restore(session.stream)
                        elif len(runner.obj_ids_sorted) > 1:
                            raise RuntimeError(f"Missing G63B state for object {oid}")
                        if rgb is None:
                            rgb = _normalize(ad, decoded)
                        predictions[oid] = first, session.predict(ev, ad, rgb[first-start:], first)
                        runner.n_forwards += end - first
                        if end < runner.n_frames and len(runner.obj_ids_sorted) > 1:
                            if oid in states:
                                states[oid].save(session.stream)
                            else:
                                states[oid] = _TrackState(session.stream)
                    outputs.append((oid, raw, indices, *_commit(ad, raw, indices, predictions[oid])))
                # A final-frame prompt has no first query but still starts an episode.
                if runner.t_cur == runner.n_frames - 1:
                    for oid in sorted(runner._cur_newly_started):
                        session.reset(runner.adapters[oid])
                runner.commit_step_outputs(outputs)
            frames.clear()
            runner._pair_corr_cache.clear()
        session.report["videos"] += 1
        return runner.finalize()
    finally:
        pool = getattr(runner, "_corr_pool", None)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
            runner._corr_pool = None
        frames.clear()
        getattr(runner, "_corr_frame_cache", {}).clear()
        getattr(runner, "_pair_corr_cache", {}).clear()


def _report(root, mode, controller=None, overrides=None, *, balance_shards=False, share_video_stem=False):
    return dict(wave=_WAVE, version=_VERSION, commit=_COMMIT, pr2i_root=str(root),
                allow_live_repo=True, mode=mode, models_loaded=0, streams=0, captures=0,
                controller=controller or _controller(_parse_args([])[0]), gdn2_gluon_calls=0, gdn2_wave6_calls=0,
                graphs=0, resets=0, steps=0, replays=0, replay_allocations=0, videos=0,
                balance_shards=balance_shards, share_video_stem=share_video_stem,
                stem_cache_hits=0, stem_cache_misses=0, stem_replays=0,
                policy_overrides=overrides or {}, eligible=False, success=False, fallback=None)


def _supports_memory(window, policy):
    return window == 16 and policy == "recent_fifo"


def _sliding_window_reason(options, *, replay_mem_map=None):
    """Use the same eligibility rules for CLI planning, native config and direct dispatch."""
    window = options.get("window_size", options.get("window"))
    if not _supports_memory(window, options["mem_policy"]):
        return _FIFO_REQUIRED
    if (options.get("tta", "none") != "none" or options.get("diag_occ_components")
            or options.get("replay_mem_jsonl") is not None or replay_mem_map is not None):
        return "TTA, occupancy diagnostics and memory replay require the sliding-window adapter"
    return None


def _checkpoint_fields(payload):
    """The pinned load_streaming_model metadata precedence, including legacy training stamps."""
    cfg = payload.get("model_config") or {}
    preset = payload.get("model_preset")
    if preset is None:
        preset = cfg.get("preset_name")
    if not preset:
        raise KeyError("missing 'model_preset' / 'model_config.preset_name'")

    def stamp(key, default="unstamped"):
        for source in (payload, payload.get("meta"), payload.get("training_config"), cfg):
            value = source.get(key) if isinstance(source, Mapping) else None
            if value is not None and str(value).strip():
                return str(value).strip()
        return default

    return dict(model_preset=str(preset), step=payload.get("step"), best_ema_decay=payload.get("best_ema_decay"),
                ckpt_rgb_norm=stamp("rgb_norm", "imagenet").lower(), ckpt_router_rev=stamp("router_rev"),
                ckpt_tf32_mode=stamp("tf32_mode").lower())


class _Sweep:
    """Own the current student's sessions across otherwise independent native main calls."""

    def __init__(self, ev, args, report, stack):
        self.read_arch = ev.apply_model_arch_overrides
        self.args = args
        self.report = report
        self.sessions = {}
        self.precision = stack.enter_context(ExitStack())
        self.cleanup = stack.enter_context(ExitStack())
        self.model = self.meta = self.signature = self.arch = None

    def compatibility(self, payload, state, dustbin, rope):
        g = _provider()
        fields = _checkpoint_fields(payload)
        cfg = dict(payload.get("model_config") or {})
        overrides = self.report["policy_overrides"]
        if "dustbin_ref_tokens" in overrides:
            dustbin = g._dustbin_settings(True, overrides["dustbin_ref_tokens"])
        if dustbin is None:
            dustbin = g._dustbin_settings(cfg.get("scale_norm_dustbin", False), cfg.get("dustbin_ref_tokens", 1024))
        cfg.update({key: dustbin[key] for key in ("scale_norm_dustbin", "dustbin_ref_tokens")})
        if "u1_ref_hw" in overrides:
            rope = g._u1_rope_settings(True, overrides["u1_ref_hw"])
        norm = self.args.rgb_norm if self.args.imagenet_norm else "none"
        if norm == "auto":
            norm = "minus1_1" if fields["ckpt_rgb_norm"] == "minus1_1" else "imagenet"
        ablations = {k: (state[k].shape, state[k].dtype) for k in g._ABLATION_KEYS if k in state}
        # Native loading also mounts default QM/ALF modules from unstamped weights.
        qm, alf = payload.get("g3_qm_cfg"), payload.get("g5_alf_slim_cfg")
        return dict(preset=fields["model_preset"], config=cfg, qm=qm, alf=alf,
                    has_qm=qm is not None or any(k.startswith("qm_refiner.") for k in state),
                    has_alf=alf is not None or any(k.startswith("alf.") for k in state),
                    ablations=ablations, dustbin=dustbin,
                    rope=rope, rgb_norm=norm, tf32=fields["ckpt_tf32_mode"])

    def observe(self, *args):
        # Retain metadata only, so an mmap and its raw/EMA tensors never span entries.
        self.signature = self.compatibility(*args)

    def try_swap(self, ev, path, which, report):
        g = _provider()
        path = Path(path).resolve()
        sha = ev._compute_file_sha256(path)
        payload = ev.torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state, siblings, dustbin, rope = g._select_native(ev, payload, which)
        if self.compatibility(payload, state, dustbin, rope) != self.signature:
            return None

        # Even a CLI override must not hide invalid serialized module paths.
        if dustbin and dustbin.get("overrides"):
            owners = {name for name, m in self.model.named_modules() if hasattr(m, "scale_norm_dustbin")}
            if dustbin["overrides"].keys() - owners:
                return None
        if rope:
            mixers = dict(g._rope_mixers(self.model))
            names = rope.get("overrides", {}).keys()
            if names - mixers.keys() or len(names) == len(mixers):
                return None
        if self.arch != self.architecture() or not self.matches_config():
            return None
        expected = self.model.state_dict()
        for key, sibling in siblings.items():
            g._validate_state_schema(sibling, expected, key)

        # Geometry, device, router patch count and effective TF32 are invariant for a compatible model.
        meta = dict(self.meta, **_checkpoint_fields(payload), ckpt_path=str(path), ckpt_sha256=sha, which=which)
        if not meta["g5_router_compat"]:
            rev = meta["ckpt_router_rev"]
            meta["router_rev"] = "g5_bitexact_v2" if rev == "unstamped" else rev
        for key, policy in (("g65_dustbin", dustbin), ("g65_u1_rope", rope)):
            if policy is None:
                meta.pop(key, None)
            else:
                meta[key] = policy

        streams = [session.stream for session in self.sessions.values()]
        start = time.perf_counter()
        if len(streams) == 1:
            streams[0].swap_weights_inplace(state)
        else:
            g.PR2ICUDAGraph128MStreamer._swap_shared_weights(state, streams)
        self.report["swap_wall_s"] += time.perf_counter() - start
        self.report["weight_swaps"] += 1
        report["swapped"] = True
        for session in self.sessions.values():
            session.report = report
        report["accelerator"] = _provenance(report["controller"], streams[0].dustbin, streams[0].u1_rope_policy)
        self.meta = meta
        return self.model, meta

    def architecture(self):
        # 'keep' only reads effective module flags. Check config owners and policy overrides as well.
        g = _provider()
        cfg = self.model.config
        return (self.read_arch(self.model),
                tuple(getattr(cfg, field, None) for field in
                      ("preset_name", "scale_norm_dustbin", "s4_occ_scale_norm", "mfbank_causal_best")),
                g._effective_dustbin_policy(self.model), g._effective_u1_rope_policy(self.model))

    def matches_config(self):
        cfg = self.signature["config"]
        if self.model.config.preset_name != self.signature["preset"]:
            return False
        for flag, field in (("arch1", "scale_norm_dustbin"), ("arch2", "s4_occ_scale_norm"),
                            ("causal_best", "mfbank_causal_best")):
            if getattr(self.args, "override_" + flag) != "keep" or field not in cfg:
                continue
            expected = cfg[field]
            if getattr(self.model.config, field, expected) != expected:
                return False
            # Per-module ARCH-1 exceptions are already part of the validated dustbin policy.
            if flag == "arch1" and "overrides" in self.signature["dustbin"]:
                continue
            if any(value != expected for value in self.arch[0]["effective_" + flag]):
                return False
        return True

    def load(self, ev, native, report, path, **kwargs):
        if self.sessions:
            result = self.try_swap(ev, path, kwargs["which"], report)
            if result is not None:
                return result
            self.cleanup.close()
            self.sessions.clear()
            self.report["stream_rebuilds"] += 1
            report["rebuilt"] = True
        self.model = self.meta = self.signature = self.arch = None
        # A stamped checkpoint may toggle global TF32 settings. Unstamped cold loads
        # must start with the process defaults, even after an incompatible checkpoint.
        self.precision.close()
        torch = ev.torch
        if torch.device(kwargs["device"]).type == "cuda":
            self.precision.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            self.precision.callback(setattr, torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
        self.model, self.meta = _provider()._load_native(
            ev, native, path, observe_checkpoint=self.observe, **kwargs)
        return self.model, self.meta


@contextmanager
def _hooks(ev, mode, required, report, sweep=None):
    native_load = ev.load_streaming_model
    native_iter = ev.iter_infer_videos_batched
    native_overrides = ev.apply_model_arch_overrides
    native_hash = ev.compute_config_hash
    sessions = {} if sweep is None else sweep.sessions
    loaded = None
    pending_config = None
    expected_dustbin = None
    graph = mode == "cuda_graph"

    def fallback(reason):
        if required or sessions:
            raise RuntimeError(f"G63B ineligible: {reason}")
        report["fallback"] = reason
        # A rolling batch can finish out of order. Changing its size or companions
        # after partitioning cannot reproduce the native per-frame file.
        if report.get("native_video_batch", 1) > 1 and report["balance_inactive"] is None:
            raise RuntimeError("late native fallback with --video-batch > 1 requires --g63b-mode off "
                               f"under --g63b-balance-shards ({reason})")
        print(f"G63B ineligible, using vanilla PR-2I ({reason})", file=sys.stderr)

    def config_hash(config):
        # b920b5e hashes the primary config before dispatch and the optional
        # internal config afterwards. Merge-only runs must hash shards verbatim.
        nonlocal pending_config
        if loaded is not None and "window_size" in config and "mem_policy" in config:
            if mode != "off" and not report["fallback"] and (reason := _sliding_window_reason(config)):
                # Reject before native main opens the per-frame file for writing.
                fallback(reason)
            config["streaming_engine"] = "g63b_o1_stateful" if sessions else "sliding_window"
            if report["policy_overrides"]:
                config.update(u1_rope_policy=report["u1_rope_policy"], dustbin_policy=report["dustbin_policy"])
            if sessions:
                config["accelerator"] = report["accelerator"]
            else:
                pending_config = config
        return native_hash(config)

    @wraps(native_load)
    def load(*args, **kwargs):
        nonlocal loaded, expected_dustbin
        if required and mode == "off":
            raise RuntimeError("--g63b-require-eligible conflicts with off mode")
        if sweep is not None:
            result = sweep.load(ev, native_load, report, *args, **kwargs)
        else:
            result = _provider()._load_native(ev, native_load, *args, **kwargs)
        if sweep is None and sessions and loaded is not result[0]:
            raise RuntimeError("Cannot replace the model of an active G63B shard")
        loaded, meta = result
        g = _provider()
        overrides = report["policy_overrides"]
        if not report.get("swapped"):
            g.apply_u1_rope_and_dustbin_policy(loaded, **overrides)
        report.update(u1_rope_policy=g._effective_u1_rope_policy(loaded),
                      dustbin_policy=g._effective_dustbin_policy(loaded))
        expected_dustbin = report["dustbin_policy"] if "dustbin_ref_tokens" in overrides else meta.get("g65_dustbin")
        report["models_loaded"] += int(not report.get("swapped"))
        report.update(ckpt_sha256=meta.get("ckpt_sha256"), which=meta.get("which"))
        if mode != "off":
            loaded.requires_grad_(False)
            cfg = getattr(loaded, "config", None)
            if (getattr(cfg, "preset_name", None) != _provider()._PRESET
                    or not getattr(cfg, "causal_temporal", False)
                    or getattr(getattr(loaded, "qm_refiner", None), "active_loop_k", None) != 2):
                fallback("expected a causal G62 128M SlimB+IC2 QM-K2 checkpoint")
        return result

    @wraps(native_overrides)
    def apply_overrides(model, **kwargs):
        result = native_overrides(model, **kwargs)
        if model is loaded:
            g = _provider()
            g._check_dustbin(model, expected_dustbin)
            g._check_u1_rope(model, report["u1_rope_policy"])
            report["dustbin_policy"] = g._effective_dustbin_policy(model)
            if sweep is not None and mode != "off" and not report["fallback"]:
                arch = sweep.architecture()
                if report["swapped"] and arch != sweep.arch:
                    raise RuntimeError("architecture changed after weight swap")
                sweep.arch = arch
        return result

    @wraps(native_iter)
    def infer(video_inputs, adapter_factory, **kwargs):
        nonlocal pending_config
        if loaded is None or mode == "off" or report["fallback"]:
            yield from native_iter(video_inputs, adapter_factory, **kwargs)
            return
        ad = adapter_factory()
        if ad.model is not loaded:
            raise RuntimeError("G63B adapter and checkpoint models differ")
        cfg = ad.cfg
        key = (cfg.img_size, ad._amp_dtype)
        if reason := _sliding_window_reason(vars(cfg), replay_mem_map=kwargs.get("replay_mem_map")):
            fallback(reason)
        elif key not in sessions:
            try:
                options = report["controller"]
                if report["share_video_stem"]:
                    options = dict(options, share_video_stem=True)
                stream = _build_stream(ad, graph, options)
            except ValueError as exc:
                fallback(str(exc))
            else:
                session = _Stream(stream, graph, report)
                (stack if sweep is None else sweep.cleanup).callback(session.close)
                sessions[key] = session
                report["accelerator"] = _provenance(report["controller"], stream.dustbin, stream.u1_rope_policy)
                if pending_config is not None:
                    # Bind only a successfully built stream, before PR-2I writes the shard.
                    del pending_config["config_hash"]
                    pending_config["config_hash"] = config_hash(pending_config)
                    pending_config = None
                report["streams"] += 1
        if report["fallback"]:
            yield from native_iter(video_inputs, adapter_factory, **kwargs)
            return
        report.update(img_size=cfg.img_size, dtype=str(ad._amp_dtype), rgb_norm=ad._rgb_norm_mode)
        for name in ("video_batch", "max_batch_objs", "async_preload"):
            kwargs.pop(name, None)
        kwargs.update(use_device_frame_ring=False, use_rgb_stem_cache=False)
        for idx, video in enumerate(video_inputs):
            with ev.torch.no_grad():
                result = _infer_video(ev, video, adapter_factory, sessions[key], **kwargs)
            yield idx, result

    with ExitStack() as stack:
        with (patch.object(ev, "load_streaming_model", load),
              patch.object(ev, "apply_model_arch_overrides", apply_overrides),
              patch.object(ev, "compute_config_hash", config_hash),
              patch.object(ev, "iter_infer_videos_batched", infer)):
            try:
                yield
            finally:
                if sweep is not None:
                    for session in sessions.values():
                        session.collect()
    if sessions and not report["fallback"]:
        if (report["share_video_stem"]
                and report["stem_cache_hits"] + report["stem_cache_misses"] != report["steps"] + report["resets"]):
            raise RuntimeError("G63B stem accounting does not cover every object tick")
        if graph and (report["replays"] != report["steps"] or
                      (report["resets"] and report["captures"] != report["streams"])):
            raise RuntimeError("G63B graph capture or replay count mismatch")
        report["eligible"] = True
    if required and loaded is not None and not report["eligible"]:
        raise RuntimeError("G63B ineligible: no streaming dispatch")


def _run(ev, argv, mode, required, report, sweep=None):
    start = time.perf_counter()
    try:
        args = ev.build_arg_parser().parse_args(argv) if report["balance_shards"] else None
        if args and args.merge_shards and not args.self_test:
            summary = _merge_balanced(ev, args.merge_shards, report)
            print(json.dumps(summary["macro"], indent=2))
            result = None
        else:
            with _partition_scope(ev, args, report, sweep), _hooks(ev, mode, required, report, sweep):
                result = ev.main(argv)
        report["success"] = True
        return result
    finally:
        report["wall_s"] = time.perf_counter() - start


def _native_outputs(ev, args):
    """Mirror the pinned evaluator's JSON and JSONL destinations before it opens them."""
    if args.self_test:
        return
    if args.merge_shards:
        yield args.merge_shards / "summary.json"
        yield args.merge_shards / "per_frame.jsonl"
        return
    rank, count = ev._parse_shard(args.shard)
    if args.out is None:
        return
    if count > 1:
        if args.protocol == "both":
            raise ValueError("--protocol both is only supported for single-shard runs")
        stem = f"shard_{rank}_of_{count}"
        yield args.out / f"{stem}.objects.json"
        yield args.out / f"per_frame.{stem}.jsonl"
    else:
        for folder in (("official", "internal") if args.protocol == "both" else ("",)):
            yield args.out / folder / "summary.json"
            yield args.out / folder / "per_frame.jsonl"


def _check_existing_json(path, suffix):
    if not path.is_file() or path.suffix.lower() != suffix:
        raise ValueError(f"Refusing to overwrite a non-JSON artifact: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            if suffix == ".jsonl":
                for line in handle:
                    json.loads(line)
            else:
                json.load(handle)
    except ValueError as exc:
        raise ValueError(f"Refusing to overwrite a non-JSON artifact: {path}") from exc


def _discovery_inputs(datasets, data_root, manifest, blocklist, subset):
    """Mirror verify_eval_firewall and the pinned evaluator's dataset controls."""
    root = Path(data_root)
    yield root / "sav/sav_test/sav_test.txt"
    for path in (blocklist, subset):
        if path is not None:
            yield Path(path)
    splits = {"davis2017": "davis2017/DAVIS/ImageSets/2017/val.txt",
              "lvos_v2": "lvos_v2/valid/valid/meta.json", "sav": "sav/sav_val/sav_val.txt"}
    for dataset in datasets:
        name = dataset.strip().lower()
        if name in splits:
            yield root / splits[name]
    if manifest is None:
        return
    yield Path(manifest)
    mpath = Path(manifest).resolve()
    if "test_videos" in mpath.name:
        raise RuntimeError(f"Refusing to evaluate on test manifest: {mpath}")
    # verify_manifest_sha256 checks both names, in this order.
    yield mpath.with_suffix(".sha256")
    yield Path(f"{mpath}.sha256")
    if mpath.is_file():
        data = json.loads(mpath.read_text())
        if isinstance(data, Mapping):
            # Keep symlink components until each signature check or preflight resolve.
            base = Path(data.get("cache_root", mpath.parent))
            for shard in data.get("shards", ()):
                yield base / shard["path"] / "meta.json"


def _validate_outputs(ev, root, args, opts, protected=None):
    balance = opts.g63b_balance_shards
    inputs = [args.ckpt, args.val_manifest, args.val_blocklist, args.video_subset_manifest,
              args.replay_mem_jsonl]
    if args.merge_shards:
        inputs.extend(args.merge_shards.glob("shard_*_of_*.objects.json"))
        inputs.extend(args.merge_shards.glob("per_frame.shard_*_of_*.jsonl"))
    sweep = protected is not None
    if sweep or (balance and not args.merge_shards and not args.self_test):
        inputs.extend(_discovery_inputs(args.datasets.split(","), args.data_root, args.val_manifest,
                                        args.val_blocklist, args.video_subset_manifest))
    if protected is None:
        protected = set()
    protected.update(p.resolve() for p in inputs if p is not None)

    def check(path, sidecar=False, tree=False):
        dest = path.resolve()
        if balance:
            _reject_link(path)
            if dest.is_relative_to(root) or (sidecar and ".g63b" in dest.parts):
                raise ValueError(f"Reserved balanced output path: {path}")
        if sweep and sidecar and path.suffix.lower() != ".json":
            raise ValueError(f"Sweep stats sidecar must have a .json suffix: {path}")
        if sidecar and (dest.is_relative_to(root) or any(
                p.name == "summary.json" or p.match("per_frame*.jsonl")
                or p.match("shard_*_of_*.objects.json") for p in (path, dest))):
            raise ValueError("Use a separate sidecar outside PR-2I and official output files")
        locations = {dest}
        if sweep or balance:
            # Atomic sidecar writes replace the directory entry itself, even for a symlink.
            if sidecar:
                locations.add(path.parent.resolve() / path.name)
            for location in locations:
                if (any(parent.is_file() or parent in protected for parent in location.parents)
                        or any(location in p.parents for p in protected)):
                    raise ValueError(f"Output conflicts with a parent or child path: {path}")
        exists = dest.exists()
        if locations & protected or (exists and any(p.exists() and dest.samefile(p) for p in protected)):
            raise ValueError(f"Use separate paths for inputs and outputs: {path}")
        if exists and tree:
            if not dest.is_dir():
                raise ValueError(f"Expected a PNG output directory: {path}")
        elif exists:
            _check_existing_json(dest, ".json" if sidecar else path.suffix)
        protected.update(locations)

    for path in (opts.g63b_stats_json, opts.certify_out_json):
        if path:
            check(path, sidecar=True)
    if not opts.certify_out_json:
        if balance and not args.self_test and not args.merge_shards and args.out is not None:
            rank, count = ev._parse_shard(args.shard)
            if count > 1:
                if args.max_videos != 0:
                    raise ValueError("balanced shards require --max-videos 0, use --video-subset-manifest for a slice")
                _reject_link(args.out)
                _reject_link(args.out / ".g63b")
                check(_plan_path(args.out, rank, count))
        for path in _native_outputs(ev, args):
            check(path)
        if sweep and args.save_png and args.out is not None:
            for folder in (("official", "internal") if args.protocol == "both" else ("",)):
                check(args.out / folder / "preds_png", tree=True)


def _prepare_ckpt_list(ev, root, opts, args, forwarded):
    if args.ckpt or args.out or args.self_test or args.merge_shards:
        raise ValueError("Put ckpt and out inside --g63b-ckpt-list and omit merge/self-test")
    spec = opts.g63b_ckpt_list
    entries = json.loads(spec.read_text(encoding="utf-8"))
    if isinstance(entries, dict) and entries.keys() == {"checkpoints"}:
        entries = entries["checkpoints"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("expected a nonempty list or an object containing only checkpoints")
    jobs = []
    directories = set()
    protected = {spec.resolve()}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.keys() - {"ckpt", "out", "out_dir", "which", "name", "stats_json"}:
            raise ValueError(f"invalid checkpoint entry or unknown keys at index {index}")
        out = entry.get("out", entry.get("out_dir"))
        if "out_dir" in entry and entry["out_dir"] != out:
            raise ValueError(f"conflicting out and out_dir at index {index}")
        if any(not isinstance(v, str) or not v.strip() for v in (entry.get("ckpt"), out, entry.get("stats_json", "-"))):
            raise ValueError(f"expected nonempty ckpt, out and optional stats_json paths at index {index}")
        ckpt = Path(entry["ckpt"])
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        protected.add(ckpt.resolve())
        directory = Path(out).resolve()
        if directory in directories:
            raise ValueError(f"duplicate out directory {directory}")
        directories.add(directory)
        name = entry.get("name", f"{index}-{ckpt.stem}")
        which = entry.get("which", args.which)
        if not isinstance(name, str) or which not in ("ema", "raw", "model"):
            raise ValueError(f"invalid name or which at index {index}")
        argv = [*forwarded, f"--ckpt={ckpt}", f"--out={out}", f"--which={which}"]
        parsed = ev.build_arg_parser().parse_args(argv)
        jobs.append((name, argv, parsed, Path(entry["stats_json"]) if "stats_json" in entry else None))

    # Protect all inputs, including later checkpoints, before enabling any failure sidecars.
    for _, _, parsed, stats in jobs:
        sidecars = argparse.Namespace(g63b_stats_json=stats, certify_out_json=None,
                                      g63b_balance_shards=opts.g63b_balance_shards)
        _validate_outputs(ev, root, parsed, sidecars, protected)
    if opts.g63b_stats_json:
        _validate_outputs(ev, root, args, opts, protected)
    return jobs


def _reject_link(path):
    if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
        raise ValueError(f"linked balanced output: {path}")


_BALANCE_VERSION = "g63b-o1-lpt-1"


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _video(t):
    return t.dataset, t.video_id


def _cost_vector(t):
    # Upper bound on ticks, actual query ticks plus seeds (late prompts),
    # decoded frames and per-object metric work. Never read inputs or GT here.
    f, o, queries, scored = t.n_frames, t.n_objects, t.estimated_work, t.expected_scored_object_frames
    if (any(type(x) is not int for x in (f, o, queries, scored, *t.object_ids))
            or min(f, o, queries) < 1 or scored < 0 or len(set(t.object_ids)) != o or len(t.object_ids) != o):
        raise ValueError(f"invalid video descriptor for {_video(t)}")
    return f * o, queries + o, f, scored


def _balance_tasks(tasks, num_shards, *, rounds=12):
    """Integer-only LPT followed by bounded, deterministic whole-video exchanges."""
    if type(num_shards) is not int or num_shards < 1:
        raise ValueError("invalid shard count")
    costs = {_video(t): _cost_vector(t) for t in tasks}
    if len(costs) != len(tasks) or len({t.recording_key for t in tasks}) != len(tasks):
        raise ValueError("duplicate video or recording key")
    bins = [[] for _ in range(num_shards)]
    loads = [(0,) * 4 for _ in bins]
    if num_shards == 1:
        return [list(tasks)]
    for t in sorted(tasks, key=lambda t: (-costs[_video(t)][0], -t.n_frames, -t.n_objects,
                                          t.dataset, t.video_id, t.recording_key)):
        rank = min(range(num_shards), key=lambda i: (loads[i][0], i))
        bins[rank].append(t)
        loads[rank] = tuple(map(sum, zip(loads[rank], costs[_video(t)])))

    totals = tuple(map(sum, zip(*loads)))
    # Refinement may trade a little streaming work for better decode or
    # scoring balance. Never take an already balanced LPT plan above 1.05x.
    max_ticks = max(max(load[0] for load in loads), 105 * totals[0] // (100 * num_shards))

    def score(load):
        return max(((1_000_000 * num_shards * x + d - 1) // d
                    for x, d in zip(load, totals) if d), default=0)

    for _ in range(min(12, rounds)):
        scores = list(map(score, loads))
        i = scores.index(max(scores))
        best = sorted(scores, reverse=True)
        swap = None
        for j, other in enumerate(bins):
            if j == i:
                continue
            for a, left in enumerate(bins[i]):
                for b, right in enumerate(other):
                    delta = tuple(y - x for x, y in zip(costs[_video(left)], costs[_video(right)]))
                    new_i = tuple(x + dx for x, dx in zip(loads[i], delta))
                    new_j = tuple(x - dx for x, dx in zip(loads[j], delta))
                    if max(new_i[0], new_j[0]) > max_ticks:
                        continue
                    trial = scores.copy()
                    trial[i], trial[j] = score(new_i), score(new_j)
                    trial.sort(reverse=True)
                    if trial < best:
                        best, swap = trial, (j, a, b, new_i, new_j)
        if swap is None:
            break
        j, a, b, loads[i], loads[j] = swap
        bins[i][a], bins[j][b] = bins[j][b], bins[i][a]
    return [sorted(bucket, key=_video) for bucket in bins]


def _plan_balanced_shards(ev, tasks, count, *, native=None, keep_native=False):
    native = native or ev.partition_tasks_lpt
    bins = _balance_tasks(tasks, count)
    legacy = [native(tasks, i, count) for i in range(count)]
    # G63B always streams one video at a time. A vanilla rolling batch
    # must keep its original companions, completion order and rounding.
    if keep_native:
        bins = legacy
    cohort = ev.compute_expected_cohort_meta(tasks)
    expected_objects = sorted((*_video(t), oid) for t in tasks for oid in t.object_ids)
    for partition in (legacy, bins):
        flat = [t for bucket in partition for t in bucket]
        if (sorted(map(_video, flat)) != sorted(map(_video, tasks))
                or sorted((*_video(t), oid) for t in flat for oid in t.object_ids) != expected_objects
                or ev.compute_expected_cohort_meta(flat) != cohort):
            raise RuntimeError("shard plan lost or duplicated cohort members")

    descriptors = [dict(dataset=t.dataset, video_id=t.video_id, recording_key=t.recording_key,
                        object_ids=sorted(t.object_ids), n_frames=t.n_frames, n_objects=t.n_objects,
                        n_eval_frames=t.n_eval_frames, estimated_work=t.estimated_work,
                        expected_scored_object_frames=t.expected_scored_object_frames)
                   for t in sorted(tasks, key=_video)]
    loads = [[sum(c) for c in zip(*(_cost_vector(t) for t in bucket))] or [0] * 4 for bucket in bins]
    total = sum(row[0] for row in loads)
    largest = max((_cost_vector(t)[0] for t in tasks), default=0)
    order = sorted(range(count), key=lambda i: f"shard_{i}_of_{count}.objects.json")
    plan = dict(version=_BALANCE_VERSION, count=count, keep_native=keep_native, tasks=descriptors, cohort=cohort,
                buckets=[[list(_video(t)) for t in bucket] for bucket in bins],
                record_order=[list(_video(t)) for i in order for t in legacy[i]],
                loads=loads, nonempty=sum(map(bool, bins)), lower_bound=count * largest / total if total else 0.)
    return bins, plan


def _plan_path(out, rank, count):
    return out / ".g63b" / f"plan_{rank}_of_{count}.json"


def _physical(out, rank, count):
    stem = f"shard_{rank}_of_{count}"
    return out / f"{stem}.objects.json", out / f"per_frame.{stem}.jsonl"


def _binding(out, plan, rank, schedules):
    obj, rows = _physical(out, rank, plan["count"])
    payload = json.loads(obj.read_bytes())
    required = {"shard_idx", "num_shards", "ckpt_sha256", "object_records", "config"}
    if not isinstance(payload, dict) or not required <= payload.keys() or not isinstance(payload["config"], dict):
        raise ValueError(f"invalid balanced shard payload for rank {rank}")
    cfg = payload["config"]
    if (payload["shard_idx"] != rank or payload["num_shards"] != plan["count"]
            or payload.get("expected_cohort") != plan["cohort"]
            or cfg.get("config_hash") != _digest({k: v for k, v in cfg.items() if k != "config_hash"})[:16]):
        raise ValueError("shard rank, cohort or config hash mismatch")
    return dict(rank=rank, plan=plan, plan_sha256=_digest(plan), schedules=schedules,
                ckpt_sha256=payload["ckpt_sha256"],
                config_hash=cfg["config_hash"], objects_sha256=_sha(obj), rows_sha256=_sha(rows))


@contextmanager
def _partition_scope(ev, args, report, sweep=None):
    if not report["balance_shards"] or args.self_test or args.merge_shards or args.out is None:
        yield
        return
    rank, count = ev._parse_shard(args.shard)
    native = ev.partition_tasks_lpt
    owner = get_ident()
    path = _plan_path(args.out, rank, count)
    plan = None
    schedules = {}

    def observe(task):
        # Record only the assigned videos, at the evaluator's own lazy read.
        # No second read of prompt masks or access to the GT loader.
        def build_inputs():
            video, gt = task.build_inputs()
            if _video(video) != _video(task) or video.recording_key != task.recording_key:
                raise ValueError("balanced recording key mismatch")
            schedules[task.recording_key] = dict(
                eval_frame_indices=list(video.eval_frame_indices),
                object_prompts={str(obj.object_id): obj.prompt_frame_idx for obj in video.objects})
            return video, gt

        return replace(task, build_inputs=build_inputs)

    @wraps(native)
    def partition(tasks, shard_idx, num_shards):
        nonlocal plan
        if get_ident() != owner:
            return native(tasks, shard_idx, num_shards)
        if (shard_idx, num_shards) != (rank, count) or plan is not None:
            raise RuntimeError("unexpected balanced partition request")
        if count == 1 and args.max_videos > 0:
            tasks = tasks[:args.max_videos]
        batch = args.video_batch
        if batch <= 0:
            cuda = ev.torch.cuda.is_available() if args.device == "auto" else args.device.startswith("cuda")
            batch = 4 if cuda else 1
        native_required = report["mode"] == "off" or _sliding_window_reason(vars(args)) is not None
        keep_native = native_required and batch > 1
        bins, plan = _plan_balanced_shards(ev, tasks, count, native=native, keep_native=keep_native)
        digest = _digest(plan)
        loads = [row[0] for row in plan["loads"]]
        stats = dict(plan_sha256=digest, shard_load=loads[rank],
                     shard_videos=plan["buckets"][rank], nonempty_ranks=plan["nonempty"],
                     shard_loads=loads, max_mean_imbalance=count * max(loads) / max(1, sum(loads)),
                     indivisible_lower_bound=plan["lower_bound"],
                     native_video_batch=batch, balance_inactive="native_video_batches" if keep_native else None)
        if sweep is not None:
            if sweep.report.get("plan_sha256", digest) != digest:
                raise RuntimeError("balanced cohort changed during checkpoint list")
            sweep.report.update(stats)
        report.update(stats)
        return [observe(task) for task in bins[rank]] if count > 1 else bins[rank]

    if count > 1:
        # Invalidate an earlier success before the evaluator opens its outputs.
        _write_json(path, {"pending": True})
    with patch.object(ev, "partition_tasks_lpt", partition):
        yield
    if count == 1:
        return
    if plan is None:
        raise RuntimeError("missing balanced partition")
    binding = _binding(args.out, plan, rank, schedules)
    videos = {(t["dataset"], t["video_id"]): t for t in plan["tasks"]}
    _attach_schedules(videos, plan["buckets"][rank], schedules)
    _validate_rank(args.out, rank, plan, videos)
    _write_json(path, dict(binding, binding_sha256=_digest(binding)))


def _record_key(row):
    if type(row["object_id"]) is not int:
        raise ValueError("invalid object ID in balanced output")
    return row["dataset"], row["video_id"], row["object_id"]


def _attach_schedules(videos, bucket, schedules):
    if not isinstance(schedules, dict) or set(schedules) != {videos[tuple(v)]["recording_key"] for v in bucket}:
        raise ValueError("missing or unexpected balanced recording schedules")
    for v in bucket:
        video = videos[tuple(v)]
        schedule = schedules[video["recording_key"]]
        indices, prompts = schedule["eval_frame_indices"], schedule["object_prompts"]
        if (len(indices) != video["n_eval_frames"]
                or any(type(i) is not int or not 0 <= i < video["n_frames"] for i in indices)
                or indices != sorted(set(indices))
                or set(prompts) != set(map(str, video["object_ids"]))
                or any(type(i) is not int or not 0 <= i < video["n_frames"] for i in prompts.values())):
            raise ValueError("invalid balanced evaluation schedule")
        videos[tuple(v)] = dict(video, eval_frame_indices=indices, object_prompts=prompts)


def _check_rows(path, records, videos):
    """Check the same strictly post-prompt evaluation indices as score_video."""
    remaining, prompts, expected = {}, {}, {}
    for record in records:
        key = _record_key(record)
        video = videos[key[:2]]
        if record.get("recording_key") != video["recording_key"]:
            raise ValueError("balanced recording key mismatch")
        prompt = record.get("prompt_frame_idx")
        if (type(prompt) is not int or not 0 <= prompt < video["n_frames"]
                or ("object_prompts" in video and prompt != video["object_prompts"][str(key[2])])):
            raise ValueError("invalid balanced prompt frame")
        prompts[key] = prompt
        count = remaining[key] = record["independent"]["n_scored"]
        if type(count) is not int or count < 0:
            raise ValueError("invalid scored frame count")
        indices = video.get("eval_frame_indices")
        if indices is None and video.get("n_eval_frames") == video["n_frames"]:
            indices = range(video["n_frames"])
        if indices is not None:
            expected[key] = [i for i in indices if i > prompt]
            if count != len(expected[key]):
                raise ValueError("object scored frame count mismatch")
    blocks = {}
    last_key = last_frame = None
    with path.open("rb") as stream:
        for raw in stream:
            row = json.loads(raw)
            key, frame = _record_key(row), row["frame_idx"]
            video = key[:2]
            if (not raw.endswith(b"\n") or remaining.get(key, 0) <= 0 or type(frame) is not int
                    or not prompts[key] < frame < videos[video]["n_frames"]
                    or row.get("recording_key", videos[video]["recording_key"]) != videos[video]["recording_key"]):
                raise ValueError("invalid or extra per-frame row")
            if last_key is None or last_key[:2] != video:
                if video in blocks:
                    raise ValueError("noncontiguous video rows")
                blocks[video] = [stream.tell() - len(raw), 0]
            elif key < last_key or (key == last_key and frame <= last_frame):
                raise ValueError("duplicate or out-of-order per-frame row")
            if key in expected and frame != expected[key][-remaining[key]]:
                raise ValueError("per-frame row outside expected scored schedule")
            remaining[key] -= 1
            last_key, last_frame = key, frame
            blocks[video][1] += len(raw)
    if any(remaining.values()):
        raise ValueError("missing per-frame rows")
    return blocks


def _validate_rank(out, rank, plan, videos):
    obj, rows = _physical(out, rank, plan["count"])
    records = json.loads(obj.read_bytes())["object_records"]
    expected = [(ds, name, oid) for ds, name in plan["buckets"][rank]
                for oid in videos[ds, name]["object_ids"]]
    if list(map(_record_key, records)) != expected:
        raise ValueError(f"shard {rank} membership mismatch")
    counts = {tuple(v): 0 for v in plan["buckets"][rank]}
    for r in records:
        counts[_record_key(r)[:2]] += r["independent"]["n_scored"]
    if any(n != videos[v]["expected_scored_object_frames"] for v, n in counts.items()):
        raise ValueError("video frame count mismatch")
    _check_rows(rows, records, videos)


def _merge_balanced(ev, out, report=None):
    """Run native validation/reduction in isolation, restoring its original summation order."""
    _reject_link(out)
    _reject_link(out / ".g63b")
    paths = sorted((out / ".g63b").glob("plan_*.json"))
    if not paths:
        raise ValueError("missing balanced plans")
    for p in paths:
        _reject_link(p)
    first = json.loads(paths[0].read_bytes())
    plan = first.get("plan", {})
    count = len(paths)
    if (plan.get("version") != _BALANCE_VERSION or plan.get("count") != count or count < 2
            or set(paths) != {_plan_path(out, i, count) for i in range(count)}):
        raise ValueError("missing or inconsistent balanced plans")
    expected = {p for i in range(count) for p in _physical(out, i, count)}
    if expected != set(out.glob("shard_*_of_*.objects.json")) | set(out.glob("per_frame.shard_*_of_*.jsonl")):
        raise ValueError("unexpected or missing physical shards")
    tasks = [SimpleNamespace(**t) for t in plan["tasks"]]
    _, regenerated = _plan_balanced_shards(ev, tasks, count, keep_native=plan["keep_native"])
    if _digest(regenerated) != _digest(plan):
        raise ValueError("stale balanced plan")
    if report is not None:
        report.update(plan_sha256=_digest(plan), shard_loads=[row[0] for row in plan["loads"]],
                      nonempty_ranks=plan["nonempty"])
    videos = {_video(t): vars(t) for t in tasks}
    order = [(ds, vid, oid) for ds, vid in plan["record_order"] for oid in videos[ds, vid]["object_ids"]]
    aggregate = ev.aggregate_streaming_metrics
    owner = get_ident()
    records = []

    @wraps(aggregate)
    def ordered(physical, *, config_meta):
        if get_ident() != owner:
            return aggregate(physical, config_meta=config_meta)
        by_key = {_record_key(r): r for r in physical}
        if len(by_key) != len(physical) or set(by_key) != set(order):
            raise ValueError("incomplete or overlapping object records")
        records.extend(by_key[key] for key in order)
        return aggregate(records, config_meta=config_meta)

    with tempfile.TemporaryDirectory(dir=out, prefix=".g63b-merge-") as tmp:
        work = Path(tmp)
        for i in range(count):
            for path in _physical(out, i, count):
                _reject_link(path)
                shutil.copyfile(path, work / path.name)
            saved = json.loads(_plan_path(out, i, count).read_bytes())
            schedules = saved.get("schedules")
            binding = _binding(work, plan, i, schedules)
            if _digest(saved) != _digest(dict(binding, binding_sha256=_digest(binding))):
                raise ValueError(f"stale or corrupt balanced binding for rank {i}")
            _attach_schedules(videos, plan["buckets"][i], schedules)
            _validate_rank(work, i, plan, videos)
        with patch.object(ev, "aggregate_streaming_metrics", ordered):
            summary = ev.merge_shard_outputs(work)
        combined = work / "per_frame.jsonl"
        blocks = _check_rows(combined, records, videos)
        ordered_rows = work / "ordered.jsonl"
        with combined.open("rb") as src, ordered_rows.open("wb") as dst:
            for video in (list(blocks) if plan["keep_native"] else plan["record_order"]):
                block = blocks.pop(tuple(video), None)
                if block is not None:
                    offset, size = block
                    src.seek(offset)
                    dst.write(src.read(size))
        if blocks or ordered_rows.stat().st_size != combined.stat().st_size:
            raise ValueError("incomplete legacy JSONL order")
        # Publish the native summary last. Roll back the first replacement
        # if the second fails, leaving no partially successful merge.
        target = out / "per_frame.jsonl"
        backup = work / "previous.jsonl"
        if target.exists():
            shutil.copyfile(target, backup)
        ordered_rows.replace(target)
        try:
            (work / "summary.json").replace(out / "summary.json")
        except BaseException:
            if backup.exists():
                backup.replace(target)
            else:
                target.unlink()
            raise
    return summary


def _file_identity(path):
    if path is None:
        return None
    resolved = os.path.realpath(path)
    try:
        stat = os.stat(resolved)
    except FileNotFoundError:
        # The evaluator treats a missing blocklist as empty.
        return resolved, None
    return resolved, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _discovery_media(tasks, root, protocol, sav_fps):
    # Track directory membership and hash the one mask/image read per video
    # during discovery. Other frames are decoded separately by the frame cache.
    for task in tasks:
        dataset = getattr(task, "dataset", None)
        if dataset == "davis2017":
            base = root / "davis2017/DAVIS"
            yield base / "JPEGImages/Full-Resolution" / task.video_id
            ann = base / "Annotations/Full-Resolution" / task.video_id
            if protocol == "internal":
                internal = base / "Annotations_unsupervised/Full-Resolution" / task.video_id
                yield internal
                if internal.is_dir():
                    ann = internal
            yield ann
            yield min(ann.glob("*.png"))
        elif dataset == "lvos_v2":
            base = root / "lvos_v2/valid/valid"
            images = base / "JPEGImages" / task.video_id
            yield images
            yield base / "Annotations" / task.video_id
            yield min(images.glob("*.jpg"))
        elif dataset == "sav":
            base = root / "sav/sav_val"
            images = base / "JPEGImages_24fps" / task.video_id
            ann = base / "Annotations_6fps" / task.video_id
            yield images
            yield ann
            objects = [d for d in ann.iterdir() if d.is_dir()]
            yield from objects
            if sav_fps == 6:
                stems = {p.stem for d in objects for p in d.glob("*.png")}
                yield min((p for p in images.glob("*.jpg") if p.stem in stems), key=lambda p: p.stem)
            else:
                yield min(images.glob("*.jpg"))


def _discovery_dep_signature(paths, previous=None):
    # Include absent optional files so creating a lockfile or split invalidates a hit.
    identities = tuple(map(_file_identity, paths))
    if previous is not None and identities != previous[0]:
        # Let native discovery validate a retargeted manifest before opening it.
        return None
    return identities, tuple(_sha(p) if p.is_file() else None for p in paths)


def _cache_discovery(stack, ev, subset_manifest=None):
    # Only cache task descriptors. VideoTask.build_inputs still constructs a fresh GT loader.
    discover, subset = ev.discover_val_videos, ev.apply_video_subset_manifest
    discovered, subsets = {}, {}

    def discover_once(datasets, **kwargs):
        datasets = tuple(datasets)
        key = (datasets, tuple(sorted(kwargs.items())))
        if key in discovered:
            tasks, firewall, paths, signature = discovered[key]
            if _discovery_dep_signature(paths, signature) == signature:
                return list(tasks), firewall
            del discovered[key]
            subsets.clear()
        tasks, firewall = discover(datasets, **kwargs)
        root = Path(kwargs.get("data_root", getattr(ev, "DEFAULT_DATA_ROOT", ".")))
        manifest = kwargs.get("val_manifest_path", getattr(ev, "DEFAULT_VAL_MANIFEST", None))
        blocklist = kwargs.get("val_blocklist_path", getattr(ev, "DEFAULT_VAL_BLOCKLIST", None))
        paths = tuple(_discovery_inputs(datasets, root, manifest, blocklist, subset_manifest))
        paths += tuple(_discovery_media(tasks, root, kwargs.get("protocol", "official"), kwargs.get("sav_fps", 6)))
        discovered[key] = tasks, firewall, paths, _discovery_dep_signature(paths)
        return list(tasks), firewall

    def subset_once(all_tasks, manifest_path, firewall):
        key = tuple(map(id, all_tasks)), _discovery_dep_signature((Path(manifest_path),)), id(firewall)
        if key not in subsets:
            subsets[key] = subset(all_tasks, manifest_path, firewall=firewall)
        tasks, meta = subsets[key]
        return list(tasks), dict(meta)

    stack.enter_context(patch.object(ev, "discover_val_videos", discover_once))
    stack.enter_context(patch.object(ev, "apply_video_subset_manifest", subset_once))


def _cache_frames(stack, ev, budget, stats):
    stats.update(budget_bytes=budget, hits=0, misses=0, evictions=0, peak_bytes=0)
    if not budget:
        return
    cache = OrderedDict()
    used = 0
    lock = Lock()
    decode = ev.preload_video_frames_u8

    @wraps(decode)
    def preload(frame_paths, img_size, *, max_workers=16, use_inter_area=False, resize_policy="legacy"):
        nonlocal used
        key = (tuple(map(_file_identity, frame_paths)), int(img_size), bool(use_inter_area), str(resize_policy))
        with lock:
            cached = cache.get(key)
            if cached is None:
                stats["misses"] += 1
            else:
                stats["hits"] += 1
                cache.move_to_end(key)
        if cached is not None:
            return [t.clone() for t in cached[0]]
        frames = decode(frame_paths, img_size, max_workers=max_workers, use_inter_area=use_inter_area,
                        resize_policy=resize_policy)
        size = sum(t.numel() * t.element_size() for t in frames)
        if not size or size > budget:
            return frames
        with lock:
            if key not in cache:
                while used + size > budget:
                    _, (evicted, removed) = cache.popitem(last=False)
                    used -= removed
                    del evicted
                    stats["evictions"] += 1
                cache[key] = ([t.clone() for t in frames], size)
                used += size
                stats["peak_bytes"] = max(stats["peak_bytes"], used)
        return frames

    stack.enter_context(patch.object(ev, "preload_video_frames_u8", preload))


def _run_ckpt_list(ev, root, jobs, opts, report):
    mode = opts.g63b_mode
    report.update(mode="ckpt_list", g63b_mode=mode, weight_swaps=0, stream_rebuilds=0,
                  swap_wall_s=0., frame_cache={}, entries=[])
    numerator, denominator = opts.g63b_frame_cache_gb.as_integer_ratio()
    with ExitStack() as stack:
        _cache_discovery(stack, ev, jobs[0][2].video_subset_manifest)
        _cache_frames(stack, ev, (numerator << 30) // denominator, report["frame_cache"])
        sweep = _Sweep(ev, jobs[0][2], report, stack)
        for name, argv, args, stats in jobs:
            entry = _report(root, mode, report["controller"], report["policy_overrides"],
                            balance_shards=report["balance_shards"], share_video_stem=report["share_video_stem"])
            entry.update(name=name, ckpt=str(args.ckpt), out=str(args.out), which=args.which,
                         ckpt_sha256=None, swapped=False, rebuilt=False)
            report["entries"].append(entry)
            try:
                _run(ev, argv, mode, opts.g63b_require_eligible, entry, sweep)
            finally:
                for key in ("captures", "graphs", "streams", "models_loaded", "steps", "resets", "replays",
                            "stem_cache_hits", "stem_cache_misses", "stem_replays",
                            "replay_allocations", "videos", "gdn2_gluon_calls", "gdn2_wave6_calls"):
                    report[key] += entry[key]
                for key in ("hits", "misses", "evictions", "peak_bytes"):
                    report["frame_cache_" + key] = report["frame_cache"][key]
                if stats:
                    _write_json(stats, entry)
    report.update(success=True, eligible=all(row["eligible"] for row in report["entries"]))


def _write_json(path, report):
    payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _causal_gate(ev, model, video, norm, controller=None):
    """Compare the selected controller with the vanilla strict adapter on the first window."""
    controller = controller or _controller(_parse_args([])[0])
    torch = ev.torch
    obj = video.objects[0]
    p = obj.prompt_frame_idx
    frames = ev.preload_video_frames_u8(video.frame_paths[p:p+16], 64)
    if len(frames) < 2:
        raise ValueError("Need a DAVIS prompt and at least one query")
    cfg = ev.SlidingWindowConfig(img_size=64, window_size=16, dtype="float32", rgb_norm=norm,
                                 use_rgb_stem_cache=False, use_query_only_last_n=False,
                                 use_device_frame_ring=False)
    ad = ev.SlidingWindowStreamingAdapter(model, cfg, device="cpu")
    ad.reset(frames[0], ev.resize_mask_bool_to_square(obj.prompt_mask, 64), prompt_frame_idx=p)
    errors = []
    with ev.eval_eager_guard(model), torch.no_grad(), _build_stream(ad, False, controller) as stream:
        rgb = _normalize(ad, frames)
        prompt = ad._prompt_mask_dev.unsqueeze(0)
        # Only the raw model exposes the spatial QM output. Use one causal
        # full-window reference for it and the official adapter for mask/occ.
        coarse = model(rgb[None], prompt, return_aux=False)["qm_coarse_logits"]
        stream.reset(rgb[:1], prompt)
        for i, frame in enumerate(frames[1:], 1):
            m, o, _, qm = _extract(stream.step(rgb[i:i+1]))
            native_m, native_o, _ = ad.step_strict(frame, p + i)
            errors.append(torch.stack(((m - native_m).abs().amax(), (o - native_o).abs(),
                                       (qm - coarse[:, i:i+1]).abs().amax())))
    diff = torch.stack(errors).amax(0)
    if not torch.isfinite(diff).all() or diff.max() > 1e-5:
        raise RuntimeError(f"Vanilla causal prefix parity failed for {controller}: {diff.tolist()}")
    return dict(passed=True, reference="PR-2I strict", controller=controller, device="cpu", dtype="float32",
                video=video.recording_key, object_id=obj.object_id, frames=len(frames),
                img_size=64, rgb_norm=norm, tolerance=1e-5,
                max_abs=dict(mask_logits=float(diff[0]), occ_logits=float(diff[1]),
                             qm_coarse_logits=float(diff[2])))


def _benchmark_arm(ev, root, argv, folder, mode, checkpoint_sha, controller=None, overrides=None, **features):
    ranks = []
    for rank in range(2):
        stats = _report(root, mode, controller, overrides, **features)
        _run(ev, [*argv, "--shard", f"{rank}/2", "--out", str(folder)],
             mode, mode != "off", stats)
        if stats["ckpt_sha256"] != checkpoint_sha:
            raise RuntimeError("Checkpoint changed during certification")
        if mode != "off" and (stats["streams"] != 1 or not stats["steps"]):
            raise RuntimeError("Need two nonempty DAVIS shards with one streamer per rank")
        if mode != "off":
            # HGAAHGAA runs two GDN2 layers per prompt or query. FP32 uses PyTorch.
            expected = 0 if stats.get("dtype") == "torch.float32" else 2 * (stats["resets"] + stats["steps"])
            if stats["gdn2_gluon_calls"] != expected or stats["gdn2_wave6_calls"] != 0:
                raise RuntimeError(f"GDN2 dispatch failure in {mode} rank {rank}: expected {expected} Gluon, "
                                   f"got {stats['gdn2_gluon_calls']} Gluon, {stats['gdn2_wave6_calls']} Wave6")
        ranks.append(stats)
    summary = _merge_balanced(ev, folder) if features.get("balance_shards") else ev.merge_shard_outputs(folder)
    cfg = summary["config"]
    cohort = cfg["expected_cohort"]
    if (not cfg["cohort_verified"] or cfg["merged_from_shards"] != 2
            or cfg["max_shard_wall_s"] <= 0 or not cohort["n_scored_frames"]):
        raise RuntimeError("Incomplete DAVIS benchmark")
    return dict(ranks=ranks, cohort=cohort, max_shard_wall_s=cfg["max_shard_wall_s"],
                total_shard_wall_s=cfg["total_shard_wall_s"], metrics=summary["datasets"]["davis2017"],
                per_frame_sha256=_sha(folder / "per_frame.jsonl"),
                summary_sha256=_sha(folder / "summary.json"))


def _arm_parity(candidate, reference):
    return dict(identical_metrics=candidate["metrics"] == reference["metrics"],
                identical_per_frame=candidate["per_frame_sha256"] == reference["per_frame_sha256"])


def _compare_arms(arms):
    graph, eager = arms["cuda_graph"], arms["eager"]
    if any(arm["cohort"] != graph["cohort"] for arm in arms.values()):
        raise RuntimeError("Unequal DAVIS cohorts")
    for key in ("metrics", "per_frame_sha256"):
        if graph[key] != eager[key]:
            raise RuntimeError(f"G63B graph/eager parity failed for {key}")
    # Replay the measured rank loads on two hypothetical concurrent GPUs.
    # Extrapolate aggregate GPU seconds assuming balanced, DAVIS-like videos.
    speedup = {k: arm["max_shard_wall_s"] / graph["max_shard_wall_s"]
               for k, arm in arms.items() if k != "cuda_graph"}
    projection = dict(gpus=8, videos=325, gpu="B300",
                      assumption="Balanced shards with observed mean DAVIS seconds per video",
                      wall_s={k: arm["total_shard_wall_s"] * 325 / (8 * arm["cohort"]["n_videos"])
                              for k, arm in arms.items()})
    return speedup, projection


def _cert_args(ev, argv):
    parser = ev.build_arg_parser()
    parser.set_defaults(window=16, mem_policy="recent_fifo")
    args = parser.parse_args(argv)
    if not args.ckpt or args.merge_shards or args.self_test:
        raise ValueError("Certification needs --ckpt and a DAVIS validation split")
    ev._parse_shard(args.shard)
    if not _supports_memory(args.window, args.mem_policy):
        raise ValueError(_FIFO_REQUIRED)
    return args


def _cert_student(ev, args, device, backend, overrides=None):
    g = _provider()
    model, meta = g._load_native(ev, ev.load_streaming_model, args.ckpt, which=args.which, device=device,
                                 hyena_backend=backend, g5_router_compat=bool(args.g5_router_compat))
    overrides = overrides or {}
    g.apply_u1_rope_and_dustbin_policy(model, **overrides)
    ev.apply_model_arch_overrides(model, override_arch1=args.override_arch1,
                                  override_arch2=args.override_arch2,
                                  override_causal_best=args.override_causal_best)
    if "dustbin_ref_tokens" in overrides:
        g._check_dustbin(model, g._dustbin_settings(True, overrides["dustbin_ref_tokens"]))
    else:
        g._check_dustbin(model, meta.get("g65_dustbin"))
    if "u1_ref_hw" not in overrides:
        g._check_u1_rope(model, meta.get("g65_u1_rope"))
    return model.requires_grad_(False), meta


def certify_runner(ev, root, argv, controller=None, overrides=None, **features):
    """Run fresh end-to-end gates, including native J/F and HMM scoring."""
    from gb300_speedup_lab.walnut_h4k4_lab import run_g63b_certify_128m_ckpt as cert

    args = _cert_args(ev, argv)
    device, environment = cert._environment()
    if args.device != "auto":
        device = ev.torch.device(args.device)
        if device.type != "cuda" or device.index not in (None, ev.torch.cuda.current_device()):
            raise ValueError("Select the current B300 for certification")
    tasks, firewall = ev.discover_val_videos(
        ["davis2017"], data_root=args.data_root, val_manifest_path=args.val_manifest,
        val_blocklist_path=args.val_blocklist)
    if args.video_subset_manifest:
        tasks, _ = ev.apply_video_subset_manifest(tasks, args.video_subset_manifest, firewall=firewall)
    if len(tasks) < 2:
        raise ValueError("Certification needs at least two DAVIS videos")
    g = _provider()

    def hashes():
        h = cert.files_sha256(g, root / "src", args.ckpt)
        h["g66b"], h["g66b_tests"] = h["module"], h["tests"]
        h.update(module=_sha(_MODULE), tests=_sha(_TESTS), val_manifest=_sha(args.val_manifest))
        if args.video_subset_manifest:
            h["video_subset_manifest"] = _sha(args.video_subset_manifest)
        return h

    files = hashes()
    with cert._cpu_threads():
        cpu, meta = _cert_student(ev, args, "cpu", "pytorch", overrides)
        norm = args.rgb_norm
        if norm == "auto":
            norm = "minus1_1" if meta["ckpt_rgb_norm"] == "minus1_1" else "imagenet"
        video, _ = tasks[0].build_inputs()
        gate_controller = controller
        if features.get("share_video_stem"):
            gate_controller = dict(controller or _controller(_parse_args([])[0]), share_video_stem=True)
        gate2 = _causal_gate(ev, cpu, video, norm if args.imagenet_norm else "none", gate_controller)
        del cpu
        student, _ = _cert_student(ev, args, device, "triton", overrides)
        # Reuse G66B's 64-query raw mask/occ/QM comparison and cross-video reset probe.
        parity = cert._stream_case(g, student, args.img_size, getattr(ev.torch, args.dtype), controller=gate_controller)
        del student
        common = [*argv, "--datasets", "davis2017", "--device", str(device),
                  "--mode", "strict", "--window", "16", "--mem-policy", "recent_fifo",
                  "--protocol", "official", "--max-videos", "0", "--stream-hmm-v4"]
        if any(features.values()):
            # Match the streamer's serial video order in the native reference.
            common.extend(["--video-batch", "1"])
        cache = _CERT_ROOT.resolve()
        if not cache.is_relative_to("/home"):
            raise ValueError("G68A certification scratch must be under /home")
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix="tmp_g68a_cert_") as scratch:
            # Keep eager G63B unshared and unbalanced as an independent baseline.
            arms = {mode: _benchmark_arm(ev, root, common, Path(scratch) / mode, mode, files["checkpoint"],
                                         controller, overrides, **(features if mode == "cuda_graph" else {}))
                    for mode in ("off", "eager", "cuda_graph")}
            if features.get("balance_shards"):
                arms["off_balanced"] = _benchmark_arm(
                    ev, root, common, Path(scratch) / "off_balanced", "off", files["checkpoint"],
                    controller, overrides, balance_shards=True)
    graph = _arm_parity(arms["cuda_graph"], arms["eager"])
    graph_passed = all(graph.values())
    comparisons = {}
    if any(features.values()):
        # G28 and sliding-window W=16 have different recurrences beyond the first window.
        comparisons["sliding_window_vs_o1"] = _arm_parity(arms["cuda_graph"], arms["off"])
    passed = graph_passed
    if features.get("balance_shards"):
        native = _arm_parity(arms["off_balanced"], arms["off"])
        comparisons["native_balanced_parity"] = native
        passed = passed and all(native.values())
    # Preserve the failed comparison in the certificate before main raises.
    # Only project speedups for runs that passed both required comparisons.
    speedup, projection = _compare_arms(arms) if passed else ({}, {})
    if files != hashes():
        raise RuntimeError("Certification inputs changed during the run")
    return dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=files,
                commit=_COMMIT, g63b_version=g._VERSION, allow_live_repo=True, pr2i_root=str(root),
                environment=environment, which=args.which, passed=passed, **comparisons,
                accelerator=arms["cuda_graph"]["ranks"][0]["accelerator"],
                parity_gate_1=dict(passed=graph_passed, cuda_graph_vs_eager=parity, **graph),
                parity_gate_2=gate2, davis_2_shard=arms, speedup_vs=speedup,
                timing="Sequential ranks, ratio of maximum PR-2I shard wall times",
                projection_8x_b300_325v=projection)


def main(argv=None):
    opts, forwarded = _parse_args(argv)
    root = _discover_root(opts.pr2i_root)
    stats, certificate = opts.g63b_stats_json, opts.certify_out_json
    overrides = {key: value for key in ("u1_ref_hw", "dustbin_ref_tokens")
                 if (value := getattr(opts, "g63b_" + key)) is not None}
    report = _report(root, opts.g63b_mode, _controller(opts), overrides,
                     balance_shards=opts.g63b_balance_shards, share_video_stem=opts.g63b_share_video_stem)
    start = time.perf_counter()
    with patch.object(sys, "dont_write_bytecode", True), _evaluator(root) as ev:
        # Parse the complete native CLI and validate all destinations before
        # enabling even failure reports. This also keeps --help side-effect free.
        args = _cert_args(ev, forwarded) if certificate else ev.build_arg_parser().parse_args(forwarded)
        if "dustbin_ref_tokens" in overrides and args.override_arch1 == "off":
            raise ValueError("--g63b-dustbin-ref-tokens conflicts with --override-arch1 off")
        if opts.g63b_ckpt_list:
            jobs = _prepare_ckpt_list(ev, root, opts, args, forwarded)
        else:
            _validate_outputs(ev, root, args, opts)
        try:
            if opts.g63b_ckpt_list:
                return _run_ckpt_list(ev, root, jobs, opts, report)
            if certificate:
                features = {k: True for k in ("balance_shards", "share_video_stem") if report[k]}
                result = certify_runner(ev, root, forwarded, report["controller"], overrides, **features)
                _write_json(certificate, result)
                report.update(success=result["passed"], mode="certify", certificate=str(certificate),
                              u1_rope_policy=result["accelerator"]["u1_rope_policy"],
                              dustbin_policy=result["accelerator"]["dustbin_policy"])
                if not result["passed"]:
                    if not result["parity_gate_1"]["passed"]:
                        raise RuntimeError("G63B graph/eager parity failed, see the certification report")
                    raise RuntimeError(f"Native balanced parity failed: {result['native_balanced_parity']}")
                return
            return _run(ev, forwarded, opts.g63b_mode, opts.g63b_require_eligible, report)
        except SystemExit:
            # Native main also checks required arguments after parse_args.
            stats = None
            raise
        finally:
            if stats:
                report["wall_s"] = time.perf_counter() - start
                try:
                    _write_json(stats, report)
                except OSError as exc:
                    if report["success"]:
                        raise
                    print(f"Could not write G63B stats to {stats}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
