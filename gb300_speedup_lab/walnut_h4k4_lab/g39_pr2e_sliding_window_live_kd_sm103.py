"""G39-PR2E-SlidingWindow-LiveKD v4.

Pin the prompt at index zero. Give both networks the full valid window.
For PR-2E semi-supervised training, put ground-truth label availability in
supervise_frame_mask. Only the loss consumes it. Reserve valid_frame_mask
for padded or missing frames, which cannot seed anchors or advance bank time.
Pass next_state explicitly to the next window of the same tracks, with
objbank_update_last_n set to its new suffix length. Use restore_bank once
for a deserialized snapshot.

Use LiveKDBridge as a context manager. Compile inside the context, keep
backward inside it, then use online_student on the trained student alone.
Compiling the bridge requires fused_writer=True. Use boolean masks for
validity and supervision. Omit validity masks for dense windows to write
the whole frontier in one pass. Student parity
requires resetting and replaying the overlap for every window.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn

_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2e_src/src"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g39_pr2e_sliding_window_live_kd_gb300_bench.json"
if __name__ == "__main__":
    sys.path[:0] = [str(_SRC), str(Path(__file__).resolve().parents[2])]

from gb300_speedup_lab.walnut_h4k4_lab import (
    g34_pr2c_teacher_to_128m_live_kd_sm103 as g34,
    g36_pr2d_fused_writer_and_aux_loss_sm103 as g36,
)

ARMS = g34.ARMS
Targets, ChunkResult = g34.Targets, g34.ChunkResult
build_student, build_teacher = g34.build_student, g34.build_teacher
FRONTIERS = (15, 4, 4)
# G31 keeps the original provider even when G36 was installed before import.
_NATIVE_WRITER = (g36.g32._upstream(g36.bank, "update_object_bank_post_chunk")
                  if g36.bank is not None else None)
# G36 wave v6 (002eb24) retained the v4 benchmark schema label.
_G36_V6_SHA256 = "67f090936ed4726c04ff88518de4a419cb71d252b85ed3b091705595e3fd9bec"


def online_student(student, *, capacity=16):
    """Return the G34 engine for reset-window inference after bridge teardown.

    For parity with each student forward, use capacity >= window length,
    reset(clip[:, 0], prompt), then step through every query in the clip,
    including overlap. Keep the last n predictions for the episode. Continuous
    stepping across windows retains different history and can change logits.
    """
    return g34.online_student(student, capacity=capacity)


def _count(t, n):
    if n is None:
        return t - 1
    if type(n) is not int or not 0 <= n < t:
        raise ValueError("objbank_update_last_n must be an integer in [0, T-1] excluding the prompt")
    return n


def _check_masks(valid_frame_mask, valid_objects, supervise_frame_mask=None):
    # G34 checks finiteness of floating masks with data-dependent Python control flow.
    if torch.compiler.is_compiling():
        for name, mask in (("valid_frame_mask", valid_frame_mask), ("valid_objects", valid_objects),
                           ("supervise_frame_mask", supervise_frame_mask)):
            if mask is not None and mask.dtype != torch.bool:
                raise TypeError(f"{name} must be a bool tensor for compiled calls")


def _prepare_chunk(frames, prompt, valid_frame_mask, valid_objects):
    frames, prompt, objects, context = g34._prepare_chunk(
        frames, prompt, valid_frame_mask, valid_objects)
    if context is not None:
        # G34 keeps a prompt if *any* frame is real. Slot zero alone supplies
        # the foreground mass for live prompt and part extraction at bank read.
        prompt = prompt.masked_fill(~context[:, 0, :, None, None], 0.)
    return frames, prompt, objects, context


def _supervision(context, supervise_frame_mask, shape, device):
    if supervise_frame_mask is None:
        return context
    if supervise_frame_mask.shape != shape[:2]:
        raise ValueError("supervise_frame_mask must be [B,T]")
    sup = g34._validity_mask(supervise_frame_mask, "supervise_frame_mask", device)
    rows = sup[:, :, None].expand(shape)
    return rows if context is None else rows & context


def _ddp_kd_loss(mask, occ, targets, selected, *, fused, group):
    """Scale the local G34 sum for DDP's gradient average, including empty ranks."""
    query = (torch.arange(mask.size(1), device=mask.device) != 0)[None, :, None]
    valid = query.expand_as(occ) if selected is None else selected & query
    count = valid.sum().detach()
    dist.all_reduce(count, group=group)
    args = (mask, occ, *(x.detach() for x in targets), valid)
    if fused:
        numerator = g34.transfer(*args)[0]
    else:
        g34._validate(*args)
        numerator = g34._reference(*args, slopes=False)
    return (numerator * dist.get_world_size(group) / count.clamp_min(1)).float()


def live_kd_loss(mask: Tensor, occ: Tensor, targets: Targets, *, valid_frame_mask=None,
                 supervise_frame_mask=None, valid_objects=None, fused=True) -> Tensor:
    """G34 query-normalized uncertainty-gated KL. Use bool masks for fullgraph."""
    _check_masks(valid_frame_mask, valid_objects, supervise_frame_mask)
    b, t, k = mask.shape[:3]
    context = None
    if valid_frame_mask is not None:
        if valid_frame_mask.shape != (b, t):
            raise ValueError("valid_frame_mask must be [B,T]")
        valid = g34._validity_mask(valid_frame_mask, "valid_frame_mask", mask.device)
        context = valid[:, :, None].expand(b, t, k)
    if valid_objects is not None:
        if valid_objects.shape != (b, k):
            raise ValueError("valid_objects must be [B,K]")
        objects = g34._validity_mask(valid_objects, "valid_objects", mask.device)
        rows = objects[:, None, :].expand(b, t, k)
        context = rows if context is None else rows & context
    selected = _supervision(context, supervise_frame_mask, (b, t, k), mask.device)
    return g34.live_kd_loss(mask, occ, targets, selected, fused=fused)


@torch.no_grad()
def restore_bank(state):
    """U-FV3-87 applies to restored snapshots. Live writes check only newly seeded anchors."""
    from second_opt.vos.graft_harness import clone_detached_tree

    restored = clone_detached_tree(state)
    if restored is not None and restored.mode in ("pos_bank", "pos_provisional_drm", "pos_drm_presence"):
        with torch.autocast(restored.prompt_proto.device.type, enabled=False):
            g36._purge_anchor_conflicts(restored, 0.80)
    return restored


@torch.compiler.assume_constant_result
def _guarded_replay():
    """Specialize on the replay bool and recheck it before every graph invocation."""
    from second_opt.vos import graft_harness
    from torch._dynamo.guards import GuardBuilder, install_guard
    from torch._dynamo.source import AttrSource, CallFunctionNoArgsSource, ImportSource

    # Like Dynamo's current-device guard, run the eager query outside the
    # graph. Constant folding alone would reuse the forward during backward.
    source = ImportSource("second_opt")
    for name in ("vos", "graft_harness", "is_checkpoint_or_aux_replay_active"):
        source = AttrSource(source, name)
    install_guard(CallFunctionNoArgsSource(source).make_guard(GuardBuilder.EQUALS_MATCH))
    return graft_harness.is_checkpoint_or_aux_replay_active()


@torch.no_grad()
def _write_bank(config, out, state, n, *, fused, valid=None, valid_objects=None):
    """Write valid queries in [T-n, T), keeping the full teacher output intact for KD."""
    from second_opt.vos import graft_harness

    replay = (_guarded_replay() if torch.compiler.is_compiling()
              else graft_harness.is_checkpoint_or_aux_replay_active())
    if replay:
        return graft_harness.clone_detached_tree(state)

    mask, occ = out["mask_logits"], out["occ_logits"]
    t = mask.size(1)
    # Never copy device masks to the host to decide how to group writes.
    # Eager CPU callers can still coalesce an explicitly dense window.
    dense = valid is None or (not torch.compiler.is_compiling() and valid.device.type == "cpu"
                              and torch.equal(valid, torch.ones_like(valid)))
    aux = out["objbank_aux"]
    mid = aux["mid"]
    if not dense:
        # A missing prompt can coexist with real queries. Never recover an
        # immutable anchor from the zero frame supplied by _prepare_chunk.
        prompt = valid[:, 0].reshape(-1, 1)
        mid = dict(mid, live_prompt_valid=mid["live_prompt_valid"] & prompt,
                   live_part_valid=mid["live_part_valid"] & prompt)
        occ = occ.masked_fill(~valid, torch.nan)
    if not g36._PR2D:
        # PR-2C lacks U-FV3-64. Check before sigmoid, without altering targets.
        occ = occ.masked_fill(~torch.isfinite(mask).all((-2, -1)), torch.nan)
    kwargs = dict(
        mode=config.objbank_mode, mid_out=mid, dec_out=aux.get("dec"),
        mask_logits=mask, occ_logits=occ, pred_iou=out.get("pred_iou"),
        d_bank=config.objbank_dim, num_parts=config.objbank_num_parts,
        recent_slots=config.objbank_recent_slots, long_slots=config.objbank_long_slots,
        prov_neg_slots=config.objbank_prov_neg_slots, drm_slots=config.objbank_drm_slots,
        part_ema_rate=config.objbank_part_ema_rate,
    )

    def write(incoming, count, stop=t):
        args = dict(incoming_state=incoming, objbank_update_last_n=count, **kwargs)
        if stop < t:
            # The writer selects the last count frames of this prefix.
            args["mid_out"] = mid.copy()
            for key in ("writer_tok", "admit_prob", "s_pos_map"):
                args["mid_out"][key] = mid[key][:, :stop]
            for key in ("mask_logits", "occ_logits", "pred_iou"):
                if args[key] is not None:
                    args[key] = args[key][:, :stop]
        if fused:
            # Native repeats the graph-task query and branches on scalar
            # observations. G36 accepts the replay decision guarded above.
            # Use the writer directly. Installing the global stack here would
            # also replace unrelated PR-2E attention and loss providers.
            return g36._update_object_bank_post_chunk(replay=False, **args)
        return _NATIVE_WRITER(**args)

    def commit(incoming, new, active):
        # Writers advance clocks and age DRM even for ineligible observations.
        # Restore padded rows before the next query sees their state.
        for name, value in vars(new).items():
            if isinstance(value, Tensor):
                if incoming is not None:
                    prior = getattr(incoming, name)
                elif name in ("recent_step", "long_step"):
                    prior = -1
                else:
                    # An integer zero would promote boolean validity to int64.
                    prior = False if value.dtype == torch.bool else 0
                keep = active.reshape(-1, *([1] * (value.ndim - 1)))
                setattr(new, name, torch.where(keep, value, prior))
        return new

    with torch.autocast(mask.device.type, enabled=False):
        backport = not g36._PR2D and state is not None and state.mode == ARMS["a1d"]
        if dense and not backport:
            new = write(state, n)
        else:
            # Seed even prompt-only rows and establish a baseline for cold rows.
            new = write(state, 0)
            if backport:
                # PR-2C needs U-FV3-59 before any admissions, even for n == 0.
                g34._purge_recovered_negatives(state, new)
            if dense and n:
                new = write(new, n)
            elif n:
                for i in range(t - n, t):
                    new = commit(new, write(new, 1, i + 1), valid[:, i])
        if valid_objects is not None and new is not None:
            return commit(state, new, valid_objects)
        return new


class LiveKDBridge(g34.LiveKDBridge):
    """G34 model lifetime and causal guards with independent loss and write selection.

    fast enables G29 and fused KD. fused_writer defaults to fast and can be
    set separately. Compiling the bridge requires fused_writer=True because
    the native writer requires Python scalar reads and an eager replay check.
    The fullgraph path traces the installed models directly, outside G29's
    Python cache manager. Compile the forward only and pass bool masks.
    DDP students reduce the supervised query count on their process group
    each forward. Averaging rank losses gives the global query mean.
    For DDP with fullgraph, keep the bridge and DDP wrapper eager and
    compile only the student in place after the bridge installs G29.

        ddp = nn.parallel.DistributedDataParallel(student, static_graph=True)
        with LiveKDBridge(teacher, ddp, fast=True) as bridge:
            ddp.module.compile(fullgraph=True, backend="eager")
            result = bridge(frames, prompt)
            result.loss.backward()

    Only the teacher bank carries across windows.
    The student starts from the pinned prompt on every call.
    """

    def __init__(self, teacher, student, *, fast=True, fused_writer=None):
        super().__init__(teacher, student, fast=fast)
        self.fused_writer = fast if fused_writer is None else fused_writer

    @torch.no_grad()
    def _read_write(self, frames, prompt, objects, context, state, n):
        if self._closed:
            raise RuntimeError("closed bridge")
        if torch.compiler.is_compiling() and not self.fused_writer:
            raise RuntimeError("compiled calls require fused_writer=True")
        if self._teacher_single_object and prompt.size(1) != 1:
            raise ValueError("teacher prompt anchors without a multi-object ID bank require K=1")
        kwargs = dict(objbank_state=state, update_objbank_state=False)
        if self.fast and not torch.compiler.is_compiling():
            out = self._call.run(self.runner, frames, prompt, objects, kwargs)
        else:
            out = self.teacher(frames, prompt, valid_objects=objects, return_aux=False, **kwargs)
        new = _write_bank(self.teacher.config, out, state, n, fused=self.fused_writer,
                          valid=context, valid_objects=objects)
        if new is None and state is None:
            # On first-window replay there is no carry to clone. G34's
            # extractor requires a populated bank even to return the targets.
            mask, occ = out["mask_logits"].detach(), out["occ_logits"].detach()
            b, t, k = mask.shape[:3]
            aux = out["objbank_aux"]
            margin = aux["mid"]["reid_margin_map"].detach().unflatten(0, (b, k)).transpose(1, 2)
            presence = occ
            if self.mode == ARMS["a1d"]:
                presence = aux["dec"]["aux_presence_logit"].detach().reshape(b, k, t).transpose(1, 2)
            return Targets(mask, occ, presence, margin), None
        return g34._extract(out, self.mode, new)

    @torch.no_grad()
    def teacher_chunk(self, frames, prompt, state=None, *, valid_objects=None,
                      valid_frame_mask=None, objbank_update_last_n=None):
        with nullcontext() if torch.compiler.is_compiling() else self._lock:
            _check_masks(valid_frame_mask, valid_objects)
            inputs = _prepare_chunk(frames, prompt, valid_frame_mask, valid_objects)
            n = _count(frames.size(1), objbank_update_last_n)
            return self._read_write(*inputs, state, n)

    def __call__(self, frames, prompt, state=None, *, valid_objects=None, valid_frame_mask=None,
                 supervise_frame_mask=None, objbank_update_last_n=None):
        with nullcontext() if torch.compiler.is_compiling() else self._lock:
            _check_masks(valid_frame_mask, valid_objects, supervise_frame_mask)
            frames, prompt, objects, context = _prepare_chunk(
                frames, prompt, valid_frame_mask, valid_objects)
            if self._single_object and prompt.size(1) != 1:
                raise ValueError("student prompt anchors without a multi-object ID bank require K=1")
            b, t = frames.shape[:2]
            n = _count(t, objbank_update_last_n)
            selected = _supervision(context, supervise_frame_mask, (b, t, prompt.size(1)), frames.device)
            targets, new = self._read_write(frames, prompt, objects, context, state, n)
            out = self.student(frames, prompt, valid_objects=objects, return_aux=False)
            mask, occ = out["mask_logits"], out["occ_logits"]
            if isinstance(self.student, nn.parallel.DistributedDataParallel):
                loss = _ddp_kd_loss(mask, occ, targets, selected, fused=self.fast,
                                    group=self.student.process_group)
                # Match G34's static-graph reducer hooks for detached IC2 heads.
                for key in ("pass1_mask_logits_s4", "unc_logits"):
                    if out.get(key) is not None:
                        loss = loss + out[key][:0].sum(dtype=torch.float32)
            else:
                loss = g34.live_kd_loss(mask, occ, targets, selected, fused=self.fast)
            return ChunkResult(loss, mask, occ, new)


def sliding_windows(video):
    """Yield (full clip, supervision, frontier count). Reset the student for each clip."""
    if video.ndim != 5 or video.size(1) != 1 + sum(FRONTIERS):
        raise ValueError("expected a prompt and 23 chronological query frames")
    stop = 1
    for n in FRONTIERS:
        stop += n
        clip = torch.cat((video[:, :1], video[:, stop - 15:stop]), dim=1)
        sup = torch.arange(16, device=video.device) >= 16 - n
        yield clip, sup.expand(video.size(0), -1), n


class _BankReadbacks:
    """Count host scalar reads, including inside opaque custom-op implementations."""

    def __init__(self):
        self.count = 0

    def __enter__(self):
        # Dispatch modes are popped while a custom op runs. CPU profiling
        # still sees the underlying ATen read, including for CUDA tensors.
        self.profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
        self.profile.__enter__()
        return self

    def __exit__(self, *exc):
        self.profile.__exit__(*exc)
        self.count += sum(event.name == "aten::_local_scalar_dense" for event in self.profile.events())


@torch.no_grad()
def _audit_writer(teacher, windows, prompt):
    """Compare both writers on identical observations, profiling only the G36 write."""
    atol = rtol = 1e-6
    states = dict(unmasked=None, all_valid=None, missing_prompt=None)
    reads = {case: 0 for case in states}
    differences = []
    for (frames, _, n), expected in zip(windows, (15, 19, 23), strict=True):
        valid = torch.ones(frames.shape[:2], device=frames.device, dtype=torch.bool)
        missing = valid.clone()
        missing[:, 0] = False
        for case, mask in (("unmasked", None), ("all_valid", valid), ("missing_prompt", missing)):
            state = states[case]
            x, p, _, context = _prepare_chunk(frames, prompt, mask, None)
            raw = teacher(x, p, objbank_state=state, update_objbank_state=False, return_aux=False)
            native = _write_bank(teacher.config, raw, state, n, fused=False, valid=context)
            with _BankReadbacks() as counter:
                fast = _write_bank(teacher.config, raw, state, n, fused=True, valid=context)
            reads[case] += counter.count
            if counter.count:
                raise RuntimeError(f"G36 writer performed {counter.count} scalar reads ({case})")
            states[case] = native
            if not (native.global_frame_step == expected).all():
                raise RuntimeError(f"native bank clock diverged ({case})")
            if vars(fast).keys() != vars(native).keys():
                raise AssertionError("ObjectBankState fields differ")
            for key, ref in vars(native).items():
                actual = getattr(fast, key)
                if isinstance(ref, Tensor):
                    floating = ref.is_floating_point()
                    torch.testing.assert_close(actual, ref, atol=atol if floating else 0,
                                               rtol=rtol if floating else 0, msg=lambda s: f"{case} {key}: {s}")
                    if floating and ref.numel():
                        differences.append((actual - ref).abs().amax())
                elif actual != ref:
                    raise AssertionError(f"{case} {key}: {actual!r} != {ref!r}")
            del raw
    max_abs = torch.stack(differences).amax().item()
    return dict(bank_item_syncs=sum(reads.values()), bank_item_syncs_by_case=reads,
                exact_native_state=max_abs == 0., native_state_max_abs=max_abs,
                native_state_atol=atol, native_state_rtol=rtol)


def _measure(arm, fast, iterations):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    torch.manual_seed(3900)
    teacher = build_teacher(arm, "cuda").eval()
    student = build_student("cuda", size=1024).train()
    optimizer = torch.optim.SGD(student.parameters(), lr=1e-4, foreach=True)
    video = torch.empty(2, 24, 3, 1024, 1024, device="cuda").uniform_(-1, 1)
    prompt = (video[:, 0, :1] > 0).float()
    windows = list(sliding_windows(video))
    times, losses = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        audit = _audit_writer(teacher, windows, prompt) if fast else {}
    with LiveKDBridge(teacher, student, fast=fast) as bridge:
        for step in range(iterations + 1):
            state = None
            clocks, values = [], []
            torch.cuda.synchronize()
            if step == 1:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for frames, sup, n in windows:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # All benchmark frames are real. Omit the padding mask to
                    # request a single dense writer call without a host check.
                    result = bridge(frames, prompt, state,
                                    supervise_frame_mask=sup, objbank_update_last_n=n)
                state = result.next_state
                clocks.append(state.global_frame_step)
                values.append(result.loss.detach())
                result.loss.backward()
                if fast:
                    g29.finalize_g29_qm_grads(student)
                optimizer.step()
                del result
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            observed = torch.stack(clocks, dim=1).tolist()
            if any(row != [15, 19, 23] for row in observed):
                raise RuntimeError(f"incorrect bank clocks {observed}")
            if step:
                times.append(elapsed)
                losses.append(torch.stack(values).tolist())
        peak = torch.cuda.max_memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            leaks = [g34._future_leak(student, x, prompt) for x, _, _ in windows]
    return dict(median_ms=statistics.median(times), episode_ms=times, losses=losses,
                peak_bytes=peak, bank_clocks=observed[0], future_frame_max_abs=max(leaks),
                future_frame_by_chunk=leaks, **audit)


def _digests():
    from second_opt.vos import attention_3d, graft_harness, models
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
        phase7_128m_online_distill as phase7,
    )

    module = Path(__file__).resolve()
    files = dict(module=module, tests=module.parent / "tests" / ("test_" + module.name),
                 phase7=phase7.__file__, g29=g29.__file__, g31=g36.g32.base.__file__,
                 g32=g36.g32.__file__, g34=g34.__file__, g35=g36.g35.__file__, g36=g36.__file__,
                 bank=g36.bank.__file__, models=models.__file__, attention_3d=attention_3d.__file__,
                 graft_harness=graft_harness.__file__)
    specs = Path(g36.bank.__file__).resolve().parents[3] / "results_vos" / "specs"
    for arm, mode in ARMS.items():
        files[f"{arm}_spec"] = specs / f"pr2_screen_v270_{arm}_{mode}.json"
    return {key: g36._sha(path) for key, path in files.items()}


def benchmark(path=BENCH_JSON, *, iterations=3):
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("--bench requires a GB300 (sm_103)")
    if not g36._PR2E:
        raise RuntimeError("--bench requires the PR-2E source tree")
    hashes = _digests()
    writer_sha = hashes["g36"]
    report = dict(wave="G39-PR2E-SlidingWindow-LiveKD", version="v4", stale_sections=[],
                  g39_sha256=hashes["module"], files_sha256=hashes,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  g36_version="v6" if writer_sha == _G36_V6_SHA256 else g36._VERSION,
                  g36_module_version=g36._VERSION, g36_sha256=writer_sha,
                  source=str(g36.bank.__file__), objbank_update_last_n=list(FRONTIERS),
                  workload="Dense unmasked BF16 AMP teacher, student, KD, backward and SGD per chunk",
                  warmup_episodes=1, iterations=iterations, comparisons={})
    for arm, mode in ARMS.items():
        row = dict(mode=mode, mbs=2)
        report["comparisons"][arm] = {"1024:16": row}
        row["eager"] = _measure(arm, False, iterations)
        row["g39"] = _measure(arm, True, iterations)
        row["speedup"] = row["eager"]["median_ms"] / row["g39"]["median_ms"]
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", required=True)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(benchmark(iterations=args.iterations), indent=2))
