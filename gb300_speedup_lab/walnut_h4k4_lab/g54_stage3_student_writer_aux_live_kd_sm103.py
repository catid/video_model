"""G54-Stage3-Student-WriterAux-LiveKD-SM103 v1.

Use Stage3WriterAuxLiveKDBridge as a context manager. Optimize
bridge.trainable.parameters() and checkpoint bridge.trainable.state_dict().
Pass target_masks [B,T,K,H,W] for labeled training. Otherwise use detached
teacher pseudo-labels. Only the loss sees labels or teacher outputs.
Use boolean validity and supervision masks for sync-free calls.

Pass a bare student or static-graph DDP student. In the latter case the
writer uses its own reducer so the student's parameter set never changes.
Compile the bridge (single process) or the two DDP modules in place inside
the context. Keep backward inside it. Export after leaving the context.

--bench compares the G52 and G54 training steps with identical seeded
inputs and B5 weights. Use --soup5 to supply a trained teacher checkpoint.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2g_src/src"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g54_stage3_student_writer_aux_live_kd_gb300_bench.json"
_WAVE = "G54-Stage3-Student-WriterAux-LiveKD-SM103"
_VERSION = "v1"
_G52_SHA256 = "9d7fafc4d87fba83143c54140f9166fbbc9eea4e06a35ec4e704af18355ac03d"
_ARM = "soup5_bank_free"

if __name__ == "__main__":
    sys.path[:0] = [str(_SRC), str(Path(__file__).resolve().parents[2])]

from gb300_speedup_lab.walnut_h4k4_lab import g52_pr2g_stage3_live_kd_sm103 as g52

bank = g52.bank
build_student = g52.build_student
# Resolve before any optional master stack replaces the public entry point.
if bank is not None:
    compute_objbank_writer_aux_loss = g52.g32._upstream(bank, "compute_objbank_writer_aux_loss")


class StudentWriterAuxHead(nn.Module):
    """Frame-local writer on [B,T,h,w,D] normalized midpoint tokens.

    The prompt and four appearance parts are the only cross-frame keys.
    Foreground weights for admission come from current token similarities.
    PR-2 pools the supervised visible/background prototypes separately.
    """

    num_parts = 4
    d_bank = 128

    def __init__(self, d_student: int):
        super().__init__()
        if bank is None:
            raise ValueError("writer supervision requires PR-2E or later")
        self.writer_proj = nn.Linear(d_student, self.d_bank, bias=False)
        self.part_seed_queries = nn.Parameter(torch.empty(self.num_parts, self.d_bank))
        nn.init.orthogonal_(self.part_seed_queries)
        self.part_assign_temp = nn.Parameter(torch.tensor(math.log(6.0)))
        self.admission = nn.Sequential(nn.Linear(self.d_bank + 2, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, features: Tensor, prompt: Tensor) -> dict[str, Tensor]:
        b, t, h, w, d = features.shape
        if prompt.ndim == 3:
            prompt = prompt[:, None]
        if prompt.ndim != 4 or prompt.size(0) != b or d != self.writer_proj.in_features:
            raise ValueError("expected normalized [B,T,h,w,D] and prompt [B,K,H,W]")
        k, n = prompt.size(1), h * w
        bk = b * k
        projected = self.writer_proj(bank._projection_input(features))
        with torch.autocast(features.device.type, enabled=False):
            # Project just once per RGB token, independent of the number of objects.
            tok = bank._safe_l2_norm_fp32(projected)
            flat = tok[:, None].expand(b, k, t, h, w, self.d_bank).reshape(bk, t, n, self.d_bank)
            m0 = bank._downsample_mask_area(prompt.reshape(bk, 1, *prompt.shape[-2:]), (h, w))
            anchor, valid, parts, part_valid = bank.RevisedTBank1MidBranch.extract_prompt_and_soft_parts(
                self, flat[:, 0], m0.reshape(bk, n))
            keys = torch.cat((anchor, parts), 1)
            keep = torch.cat((valid, part_valid), 1)
            sim, _, _ = bank._unit_margin(flat.flatten(1, 2), keys, keep, tau=1.)
            sim = sim.reshape(bk, t, n)
            prob = torch.sigmoid(6. * sim) * valid.unsqueeze(-1)
            pooled = torch.bmm(prob.reshape(bk * t, 1, n), flat.reshape(bk * t, n, self.d_bank))
            fg = bank._safe_l2_norm_fp32(pooled.reshape(bk, t, self.d_bank))
            cues = torch.stack((sim.amax(-1), prob.mean(-1)), -1)
            logit = self.admission(torch.cat((fg, cues), -1)).squeeze(-1)
            return dict(writer_tok=flat.reshape(bk, t, h, w, self.d_bank),
                        live_prompt_proto=anchor, live_prompt_valid=valid,
                        live_part_protos=parts, live_part_valid=part_valid,
                        writer_fg_frame=fg, admit_logit=logit, admit_prob=logit.sigmoid())


class WriterAuxResult(NamedTuple):
    loss: Tensor
    mask_logits: Tensor
    occ_logits: Tensor
    next_state: object
    kd_loss: Tensor
    writer_aux_loss: Tensor
    metrics: dict[str, Tensor]
    writer_aux: dict[str, Tensor]


class Stage3WriterAuxLiveKDBridge(g52.Stage3LiveKDBridge):
    """G52 v4 with an optional training-only tap. Zero weight returns its exact ChunkResult."""

    def __init__(self, teacher, student, *, writer_aux_weight=0.10, fast=True, fused_writer=None):
        weight = float(writer_aux_weight)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("writer_aux_weight must be finite and nonnegative")
        ddp = isinstance(student, DDP)
        raw = student.module if ddp else student
        super().__init__(teacher, student, fast=fast, fused_writer=fused_writer)
        self.writer_aux_weight = weight
        self.writer_aux = None
        self._capture = None
        self.trainable = nn.ModuleDict({"student": raw})
        if not weight:
            return
        try:
            # CorrHyena4DV3 normalizes the residual stream at this point, before
            # adding the mid-correlation delta. No replay or second normalization.
            mid = raw.mid_corr_block
            if mid is None or raw.mid_requery_idx != len(raw.blocks) // 2 - 1:
                raise ValueError("student must requery at the L // 2 midpoint")
            if ddp and dist.get_world_size(student.process_group) != dist.get_world_size():
                raise ValueError("PR-2 writer denominator reduction requires world-size DDP")
            head = StudentWriterAuxHead(raw.config.d_model).to(next(raw.parameters()).device)
            self.trainable["writer_aux"] = head
            self.writer_aux = DDP(head, process_group=student.process_group, static_graph=True) if ddp else head
            self._stack.enter_context(mid.mid_q_norm.register_forward_hook(self._tap))
        except BaseException:
            self.close()
            raise

    def _tap(self, module, args, output):
        if self._capture is not None:
            self._capture["features"] = output

    def _read_write(self, frames, prompt, objects, context, state, n):
        targets, new = super()._read_write(frames, prompt, objects, context, state, n)
        if self._capture is not None:
            # Reuse G52's padding-safe prompt and its one frozen teacher pass.
            self._capture["prompt"] = prompt
            self._capture["teacher"] = targets.mask
        return targets, new

    def __call__(self, frames, prompt, state=None, *, target_masks=None, valid_objects=None,
                 valid_frame_mask=None, supervise_frame_mask=None, objbank_update_last_n=None,
                 distractor_mask=None, ignore_pixel_mask=None, unknown_void_frames=None,
                 occ_void_absent_guard=False, sample_weights=None):
        opts = dict(valid_objects=valid_objects, valid_frame_mask=valid_frame_mask,
                    supervise_frame_mask=supervise_frame_mask, objbank_update_last_n=objbank_update_last_n)
        if self.writer_aux is None:
            return super().__call__(frames, prompt, state, **opts)
        # G52 validates floating masks with a Python truth test in eager mode.
        for name in ("valid_objects", "valid_frame_mask", "supervise_frame_mask"):
            if opts[name] is not None and opts[name].dtype != torch.bool:
                raise TypeError(f"{name} must be a bool tensor for sync-free writer training")
        with nullcontext() if torch.compiler.is_compiling() else self._lock:
            # Scope captures to a single forward, including exceptions. Neither
            # checkpoint recomputation nor bare student calls retain activations.
            capture = {}
            self._capture = capture
            try:
                kd = super().__call__(frames, prompt, state, **opts)
            finally:
                self._capture = None
            mid = self.writer_aux(capture["features"], capture["prompt"])
            if target_masks is None:
                target_masks = capture["teacher"] > 0
            aux, metrics = compute_objbank_writer_aux_loss(
                {"mid": mid}, mask_logits=kd.mask_logits, target_masks=target_masks.detach(),
                valid_objects=valid_objects, valid_frame_mask=valid_frame_mask,
                supervise_frame_mask=supervise_frame_mask, distractor_mask=distractor_mask,
                ignore_pixel_mask=ignore_pixel_mask, unknown_void_frames=unknown_void_frames,
                occ_void_absent_guard=occ_void_absent_guard, sample_weights=sample_weights,
                contrastive_weight=.40, margin_weight=.35, admission_weight=.25,
                sync_ddp_denoms=isinstance(self.student, DDP))
            return WriterAuxResult(kd.loss + self.writer_aux_weight * aux, kd.mask_logits,
                                   kd.occ_logits, kd.next_state, kd.loss, aux, metrics, mid)


def strip_writer_aux_state_dict(state_dict):
    """Map a G54 trainable, DDP, compiled, or bare state dict to strict student keys."""
    clean = {}
    for name, tensor in state_dict.items():
        while name.startswith(("module.", "_orig_mod.", "student.")):
            name = name.split(".", 1)[1]
        if name.startswith("writer_aux."):
            continue
        if name in clean:
            raise ValueError(f"duplicate student key {name}")
        clean[name] = tensor
    return clean


def export_clean_student(model, *, bare=None):
    """Strict-load a fresh Phase 7 student. Supply a bare instance for other presets."""
    if isinstance(model, Stage3WriterAuxLiveKDBridge):
        model = model.trainable
    raw = model.module if isinstance(model, DDP) else model
    if isinstance(raw, nn.ModuleDict):
        raw = raw["student"]
    if bare is None:
        bare = build_student(next(raw.parameters()).device, size=raw.config.img_size, t_len=raw.config.t_len)
    bare.load_state_dict(strip_writer_aux_state_dict(model.state_dict()), strict=True)
    return bare.eval()


def _audit_causality(bridge, frames, prompt, target_masks):
    """Perturb the suffix and differentiate a prefix-only, fixed-label writer loss.

    The bidirectional teacher can see the future, so probe the student and
    writer outputs directly, never the teacher-dependent KD objective.
    """
    cut = frames.size(1) // 2
    sup = (torch.arange(frames.size(1), device=frames.device) < cut).expand(frames.shape[:2])
    changed = frames.detach().clone()
    changed[:, cut:].neg_()
    x = frames.detach().requires_grad_()
    devices = [x.device] if x.is_cuda else []

    def run(video):
        with torch.random.fork_rng(devices=devices):
            out = bridge(video, prompt, target_masks=target_masks, supervise_frame_mask=sup)
        values = (out.mask_logits, out.occ_logits, out.writer_aux["writer_tok"],
                  out.writer_aux["writer_fg_frame"], out.writer_aux["admit_logit"])
        return [v[:, :cut].detach() for v in values], out.writer_aux_loss

    # Use identical grad-enabled dispatch on both replays. The CPU contract
    # profiles the writer separately from native CPU-only backward shortcuts.
    counter = g52.g39._BankReadbacks() if x.is_cuda else nullcontext()
    with counter:
        prefix, loss = run(x)
        grad, = torch.autograd.grad(loss, x)
    other, _ = run(changed.requires_grad_())
    with torch.no_grad():
        fwd = torch.stack([(a.float() - b.float()).abs().amax()
                           for a, b in zip(prefix, other, strict=True)]).amax()
        bwd = grad[:, cut:].abs().amax()
        forward, backward, signal = torch.stack((fwd, bwd, grad[:, :cut].abs().amax())).tolist()
    if forward != 0. or backward != 0. or not (0. < signal < math.inf):
        raise RuntimeError(f"causality check failed {forward=} {backward=} {signal=}")
    result = dict(future_frame_max_abs=forward, future_frame_grad_max_abs=backward,
                  prefix_grad_max_abs=signal)
    if x.is_cuda:
        if counter.count:
            raise RuntimeError(f"writer causality probe made {counter.count} scalar reads")
        result["writer_item_syncs"] = counter.count
    return result


@torch.no_grad()
def _check_export(student, exported, frames, prompt):
    student.eval()
    def topology(model):
        return [(name, type(m), len(m._forward_pre_hooks), len(m._forward_hooks))
                for name, m in model.named_modules()]

    if (topology(student) != topology(exported) or student.state_dict().keys() != exported.state_dict().keys()
            or any(isinstance(m, StudentWriterAuxHead) for m in exported.modules())
            or exported.mid_corr_block.mid_q_norm._forward_hooks):
        raise RuntimeError("export is not a bare student")
    ref = student(frames, prompt, return_aux=False)
    got = exported(frames, prompt, return_aux=False)
    diffs = []
    for key in ("mask_logits", "occ_logits"):
        a, b = ref[key], got[key]
        if a.dtype != b.dtype or not torch.equal(a.contiguous().view(torch.uint8),
                                                  b.contiguous().view(torch.uint8)):
            raise RuntimeError(f"export changed {key}")
        diffs.append((a.float() - b.float()).abs().amax())
    return dict(extra_tensors=len(exported.state_dict()) - len(student.state_dict()),
                bitwise_max_abs=float(torch.stack(diffs).amax()))


@torch.no_grad()
def _inference(student, exported, frames, prompt, iterations):
    audit = _check_export(student, exported, frames, prompt)
    models = (student, exported)
    times = ([], [])
    for i in range(iterations):
        for j in (i % 2, 1 - i % 2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            models[j](frames, prompt, return_aux=False)
            torch.cuda.synchronize()
            times[j].append(1000 * (time.perf_counter() - start))
    bare, clean = map(statistics.median, times)
    # The topology check proves there are no additional writer operations.
    # Independent wall-clock measurements still have a signed timing delta.
    return dict(**audit, bare_ms=bare, exported_ms=clean, delta_ms=clean - bare,
                extra_writer_ops_ms=0.0, bare_samples_ms=times[0], exported_samples_ms=times[1])


def _measure(weight, iterations, *, soup5):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    torch.manual_seed(5200)
    teacher = g52.build_teacher(_ARM, "cuda", checkpoint=soup5)
    student = build_student("cuda", size=1024, t_len=16).train()
    video = torch.empty(2, 16, 3, 1024, 1024, device="cuda").uniform_(-1., 1.)
    target = video[:, :, :1] > 0
    prompt = target[:, 0].float()
    context = (Stage3WriterAuxLiveKDBridge(teacher, student, writer_aux_weight=weight)
               if weight else g52.Stage3LiveKDBridge(teacher, student))
    times, losses, aux_losses = [], [], []
    with context as bridge:
        model = bridge.trainable if weight else student
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, foreach=True)
        kwargs = dict(target_masks=target) if weight else {}
        for i in range(iterations + 1):
            torch.cuda.synchronize()
            if i == 1:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = bridge(video, prompt, **kwargs)
            out.loss.backward()
            g29.finalize_g29_qm_grads(student)
            optimizer.step()
            torch.cuda.synchronize()
            if i:
                times.append(1000 * (time.perf_counter() - start))
                losses.append(out.loss.detach())
                if weight:
                    aux_losses.append(out.writer_aux_loss.detach())
            del out
        result = dict(writer_aux_weight=weight, median_ms=statistics.median(times), episode_ms=times,
                      peak_bytes=torch.cuda.max_memory_allocated(), losses=torch.stack(losses).tolist())
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if weight:
                result["writer_aux_losses"] = torch.stack(aux_losses).tolist()
                result.update(_audit_causality(bridge, video, prompt, target))
            else:
                result["future_frame_max_abs"] = g52.g34._future_leak(student, video, prompt)
    if weight:
        exported = export_clean_student(bridge)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result["inference"] = _inference(student, exported, video, prompt, iterations)
    return result


def files_sha256(*, soup5=None):
    hashes = g52.files_sha256(soup5=soup5)
    hashes["g52"] = hashes.pop("module")
    hashes["g52_tests"] = hashes.pop("tests")
    module = Path(__file__).resolve()
    hashes["module"] = hashlib.sha256(module.read_bytes()).hexdigest()
    hashes["tests"] = hashlib.sha256((module.parent / "tests" / ("test_" + module.name)).read_bytes()).hexdigest()
    return hashes


def benchmark(path=BENCH_JSON, *, iterations=3, soup5=None):
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if (not g52._V11 or Path(bank.__file__).resolve().parents[2] != _SRC
            or (_SRC.parent / ".mirrored_commit").read_text().strip() != g52._COMMIT):
        raise RuntimeError("--bench requires PR-2G b79454a")
    hashes = files_sha256(soup5=soup5)
    if hashes["g52"] != _G52_SHA256 or g52._VERSION != "v4":
        raise RuntimeError("--bench requires G52 v4 at 084c57e")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("--bench requires GB300 (sm_103)")
    row = dict(mbs=2, mode="none", g52=_measure(0., iterations, soup5=soup5),
               g54=_measure(.10, iterations, soup5=soup5))
    row["delta_ms"] = row["g54"]["median_ms"] - row["g52"]["median_ms"]
    report = dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=hashes,
                  source=str(_SRC), commit=g52._COMMIT, g52_commit="084c57e", g52_version=g52._VERSION,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, iterations=iterations,
                  warmup_episodes=1, workload="BF16 AMP teacher, student, loss, backward and SGD",
                  soup5_checkpoint=str(soup5) if soup5 is not None else None,
                  comparisons={_ARM: {"1024:16": row}})
    if files_sha256(soup5=soup5) != hashes:
        raise RuntimeError("sources changed during benchmark")
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", required=True)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--soup5", type=Path, help="optional Soup5 checkpoint, otherwise seeded B5 weights")
    args = parser.parse_args()
    print(json.dumps(benchmark(iterations=args.iterations, soup5=args.soup5), indent=2))
