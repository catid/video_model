"""Wave G65-PR2I-G62-Stage3-Train-Accel-SM103 v5.

Put PR-2J-v7 src on PYTHONPATH. For NCCL graph replay, create both reducers
on one non-default stream. The bridge retains that stream for train_step.

    with g65_ddp_stream(device):
        model = DDP(prepare_g65_student_for_ddp(student), device_ids=[device.index],
                    bucket_cap_mb=25, static_graph=True)
        bridge = install_g65_stage3_train_accel(teacher, model)

Use static_graph=False for accumulation. Keep the lease through backward
and the optimizer step.

    with build_g65_stage3_train_accel_bridge(checkpoint=path, device="cuda") as b:
        opt = b.make_optimizer(lr=1e-4)
        b.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = b(frames, prompt, target_masks=masks)
        result.loss.backward()
        norm = b.finish_step(opt)
    clean = b.export_clean_student()

For a dense update, replace zero_grad through finish_step with
    metrics = b.train_step(frames, prompt, target_masks=masks, optimizer=opt)

Static NCCL DDP records the student, writer and reductions together after
side-stream warmup. Use the same update schedule on all ranks. A change
of input shape restarts warmup. Accumulation runs eagerly. The default
checkpoint_large_blocks="auto" applies at 1024 pixels and four clips or
larger. True and False override the automatic policy.

Use context_frame_mask for decoded slots and label_valid_mask for annotations.
An internal missing annotation preserves all finite RGB. unlabeled_kd_gate
enables high-confidence teacher targets there. Explicit unknown_void_frames
and target_vanished veto both hard and teacher supervision. hard_gt_only selects Q4
alone. An optional zero-argument ema_callback runs after accepted updates.
train_step reports step_vetoed and cumulative vetoed_steps. finish_step
keeps its scalar norm return and publishes the decision on the bridge.

The student uses G28-A2 BF16 physical staircase attention by default.
use_fp8_staircase=True enables G29 FP8 and device-side repair counters.
Call bridge.staircase_stats() at a logging boundary to read these counters.

The frozen teacher must stay immutable during a lease. The graph owns only
one shape at a time. No video features survive as inputs to the next call.

The release CLI uses --ddp --rank 0 on gemini1 and --ddp --rank 1 on
gemini2, each with only GPU 1 visible. --bench runs the single-GPU arm.
Both use the clean S2 student by default. --student-ckpt overrides its path.
Use three warmups for one GPU and at least twelve for DDP, including
the first graph replay. Certification requires at least 100 timed steps per execution order.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from typing import NamedTuple
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch.nn.parallel import DistributedDataParallel as DDP

_WAVE = "G65-PR2I-G62-Stage3-Train-Accel-SM103"
_VERSION = "v5"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_ROOT = _MODULE.parents[3]
_WORK = _ROOT / "cache/tmp_g69_part_c"
_SIM = _WORK / "sim_live_walnut_pr2j_v7"
_SRC = _ROOT / "cache/walnut_pr2j_v7_src/src"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g65_pr2i_g62_stage3_train_accel_gb300_bench.json"
_MODES = ("bf16_exact", "fp8_fast")
_CASES = ((512, 4), (512, 8), (512, 12), (1024, 2), (1024, 4))
_SEED = 5900
_S2_STUDENT = _ROOT / "cache/g71_refs/s2_student_clean_final.pt"
_S2_STUDENT_SHA256 = "99045cd6f63303cec2a6916dc6a5b97b2a1d60f7f6e8d479039683ae3c84f1b7"
_MIN_ITERS = 100
_STEP_LIMIT_MS = {(512, 12): 1200., (1024, 4): 2600.}
_MIN_COSINE = .999
_DDP_TARGET = 1.25
# DDP samples CUDA timing events for its first ten iterations. Run one
# more eager step to consume those events before entering stream capture.
_DDP_WARMUP = 11
_SINGLE_WARMUP = 2
_HOSTS = (("gemini1", "192.168.200.1"), ("gemini2", "192.168.200.2"))
_REGIONS = ("stem", "patch_embed", "corr_enc", "mid_corr_block", "decoder", "writer_aux")
# Only these two regions reduced the steady-state time of NCCL replay.
_DDP_REGIONS = ("mid_corr_block", "decoder")
_LOGITS = ("teacher_mask_logits", "teacher_occ_logits")

if __name__ == "__main__":
    sys.path.insert(0, str(_MODULE.parents[2]))
    if importlib.util.find_spec("second_opt") is None:
        sys.path.insert(0, str(_SRC))

from gb300_speedup_lab.walnut_h4k4_lab import (
    g61_pr2i_walnut_native_master_stack_and_cosine_sm103 as g61,
    g62_pr2i_stage3_realsoup_repin_sm103 as g62,
    g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g63a,
    g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g63b,
)

SOUP7 = g62.SOUP7
g59 = g62.g59
_sha = g62.g57._sha


def _raw(module):
    return module.module if isinstance(module, DDP) else module


def _sm103(device):
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (10, 3)


def _verify(allow_live_repo=True):
    if ((g62._COMMIT, g62._VERSION, g61._VERSION) != (_COMMIT, "v1", "v2")
            or g63b._VERSION not in ("v2", "v3")
            or g63a._VERSION not in ("v4", "v5")):
        raise RuntimeError("incompatible Stage-3 release")
    g62.verify_pr2i_stage3_hashes(_COMMIT, allow_live_repo=allow_live_repo)
    g63a.verify_pr2i_hashes(_COMMIT, allow_live_repo=allow_live_repo)


class _Stage3:
    @staticmethod
    def build_pr2h_stage3_bridge(teacher, student, *, pin, **kwargs):
        if pin != _COMMIT:
            raise ValueError("expected PR-2J-v7")
        # G61 supplies G57's lease, G54 hook and native PR-2J-v7 attention.
        # Install the causal student separately so the full-clip-only G52
        # decoder hook is never installed on the suffix-decoding teacher.
        return g61.build_pr2i_stage3_bridge(teacher, student, **kwargs)


_init_bridge = g62._bind(g59.CausalEndpointStage3Bridge.__init__, g57=_Stage3, _PIN=_COMMIT)


# Each program owns one disjoint tile. A small deterministic reduction
# across tiles precedes gating so neither endpoint borrows the other's
# denominator. Backward recomputes the pixel gates instead of saving maps.
_PTX = {}


OCC_ABS_MAX = 0.12


@triton.jit
def _pixel_bands(S, T, Y, Ignore, idx, inside, missing):
    s = tl.load(S + idx, inside, 0.).to(tl.float32)
    t = tl.load(T + idx, inside, 0.).to(tl.float32)
    y = tl.load(Y + idx, inside, 0.).to(tl.float32)
    valid = inside & (missing | ((y >= -0.5) & (y <= 1.5)))
    if Ignore is not None:
        valid = valid & ~tl.load(Ignore + idx, inside, 0).to(tl.int1)
    gt = valid & ~missing & (y > 0.5)
    finite = tl.abs(t) < float("inf")
    p = tl.sigmoid(t)
    agree = tl.where(gt, p, 1. - p)
    keep = valid & finite & (tl.abs(s) < float("inf")) & (missing | (agree >= 0.25))
    # An opt-in unlabeled row has no GT bands. Use a single full-frame mean.
    roi = keep & ~missing & (gt | ((p > 0.15) & (p < 0.85)))
    return s, t, valid, gt, finite, p, roi, keep & ~roi


@triton.jit
def _g65_kl_fwd(S, T, Y, Ignore, Weights, Missing, Partial, N: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    j = tile * BLOCK + tl.arange(0, BLOCK)
    missing = tl.load(Missing + row).to(tl.int1)
    s, t, valid, gt, finite, p1, roi, bg = _pixel_bands(
        S, T, Y, Ignore, row * N + j, j < N, missing)
    s = s * 0.5
    z = t * 0.5
    # Remove the linear parts before subtracting, even at |z|=5e7.
    p = tl.sigmoid(z)
    cross = tl.where(s >= 0., 1. - p, -p) * s + tl.log(1. + tl.exp(-tl.abs(s)))
    entropy = tl.where(z >= 0., 1. - p, -p) * z + tl.log(1. + tl.exp(-tl.abs(z)))
    kl = cross - entropy
    scale = 4. * tl.load(Weights + row)
    out = Partial + (row * tl.num_programs(0) + tile) * 10
    tl.store(out, tl.sum(tl.where(roi, kl, 0.), 0) * scale)
    tl.store(out + 1, tl.sum(tl.where(bg, kl, 0.), 0) * scale)
    tl.store(out + 2, tl.sum(roi.to(tl.int32), 0))
    tl.store(out + 3, tl.sum(bg.to(tl.int32), 0))
    # Soft IoU uses all valid pixels, before the student or agreement gates.
    tl.store(out + 4, tl.sum(tl.where(gt & finite, p1, 0.).to(tl.float64), 0))
    tl.store(out + 5, tl.sum(tl.where(gt, 1., tl.where(valid & finite, p1, 0.)).to(tl.float64), 0))
    tl.store(out + 6, tl.sum(gt.to(tl.int32), 0))
    tl.store(out + 7, tl.sum((valid & (t > 0.)).to(tl.int32), 0))
    tl.store(out + 8, tl.sum(valid.to(tl.int32), 0))
    tl.store(out + 9, tl.sum((valid & ~finite).to(tl.int32), 0))


@triton.jit
def _g65_kl_bwd(S, T, Y, Ignore, Missing, Grad, DS, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = row * N + j
    missing = tl.load(Missing + row).to(tl.int1)
    s, t, _, _, _, _, roi, bg = _pixel_bands(S, T, Y, Ignore, idx, j < N, missing)
    weight = tl.where(roi, tl.load(Grad + 2 * row), tl.where(bg, tl.load(Grad + 2 * row + 1), 0.))
    delta = (tl.sigmoid(s * 0.5) - tl.sigmoid(t * 0.5)) * (2. * weight)
    tl.store(DS + idx, tl.where(weight != 0., delta, 0.), j < N)


def _remember(kernel):
    if kernel.name not in _PTX or kernel.hash not in _PTX[kernel.name]:
        _PTX.setdefault(kernel.name, {})[kernel.hash] = kernel


def _cpu_bands(s, t, y, ignore, missing):
    missing = missing[..., None, None]
    valid = g59._valid_pixels(y.masked_fill(missing, 0), ignore)
    gt = valid & ~missing & (y > .5)
    p = t.float().sigmoid()
    keep = valid & t.isfinite() & s.isfinite() & (missing | (torch.where(gt, p, 1 - p) >= .25))
    roi = keep & ~missing & (gt | ((p > .15) & (p < .85)))
    return valid, gt, roi, keep & ~roi


def _cpu_totals(s, t, y, ignore, weights, missing):
    valid, gt, roi, bg = _cpu_bands(s, t, y, ignore, missing)
    p = torch.where(valid & t.isfinite(), t.float().sigmoid(), 0.)
    z = t.float() * .5
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    kl = bce(s.float() * .5, z.sigmoid(), reduction="none") - bce(z, z.sigmoid(), reduction="none")

    def total(x):
        return x.sum((-2, -1), dtype=torch.float32)

    return torch.stack((total(torch.where(roi, kl, 0.)) * (4 * weights),
                        total(torch.where(bg, kl, 0.)) * (4 * weights), total(roi), total(bg),
                        (p * gt).sum((-2, -1), dtype=torch.float64),
                        torch.where(gt, 1., p).sum((-2, -1), dtype=torch.float64),
                        total(gt), total(valid & (t > 0)),
                        total(valid), total(valid & ~t.isfinite())), -1)


class _MaskKL(torch.autograd.Function):
    """Weighted T=2 KL per endpoint. Only two inverse band counts per row survive forward."""

    @staticmethod
    def forward(ctx, s, t, y, ignore=None, sample_weights=None, missing=None):
        if y.shape != s.shape or t.shape != s.shape or s.ndim != 5:
            raise ValueError("expected aligned [B,2,K,H,W] mask tensors")
        s, t, y = s.contiguous(), t.contiguous(), y.contiguous()
        shape = s.shape[:3]
        n = s.size(-1) * s.size(-2)
        if ignore is not None:
            if ignore.ndim == 4:
                ignore = ignore.unsqueeze(2)
            ignore = ignore.bool().expand_as(y).contiguous()
        if sample_weights is None:
            weights = s.new_ones(shape, dtype=torch.float32)
        else:
            weights = sample_weights.float().reshape(shape[0], 1, -1).expand(shape).contiguous()
        if missing is None:
            missing = s.new_zeros(shape, dtype=torch.bool)
        else:
            missing = missing.expand(shape).contiguous()
        if s.is_cuda:
            grid = (triton.cdiv(n, 256), s.numel() // n)
            # Preserve the FP64 soft-IoU sums across both reduction levels.
            partial = s.new_empty((grid[1], grid[0], 10), dtype=torch.float64)
            _remember(_g65_kl_fwd[grid](s, t, y, ignore, weights, missing, partial, n, 256, num_warps=1))
            ctx.grid, ctx.n = grid, n
            totals = partial.sum(1).view(*shape, 10)
        else:
            totals = _cpu_totals(s, t, y, ignore, weights, missing)
        counts = totals[..., 2:]
        bands = counts[..., :2].float()
        # With one nonempty band it gets full weight. Empty rows have no gradient.
        active = (bands > 0).float()
        inv = active / bands.clamp_min(1) / active.sum(-1, keepdim=True).clamp_min(1)
        ctx.save_for_backward(s, t, y, ignore, missing, inv * weights.unsqueeze(-1))
        ctx.mark_non_differentiable(counts)
        return (totals[..., :2].float() * inv).sum(-1), counts

    @staticmethod
    def backward(ctx, dkl, unused):
        s, t, y, ignore, missing, inv = ctx.saved_tensors
        grad = (inv * dkl.unsqueeze(-1)).contiguous()
        if s.is_cuda:
            ds = torch.empty_like(s)
            with torch.cuda.device(s.device):
                _remember(_g65_kl_bwd[ctx.grid](s, t, y, ignore, missing, grad, ds, ctx.n, 256, num_warps=1))
        else:
            _, _, roi, bg = _cpu_bands(s, t, y, ignore, missing)
            w = torch.where(roi, grad[..., 0, None, None], torch.where(bg, grad[..., 1, None, None], 0.))
            delta = ((s.float() * .5).sigmoid() - (t.float() * .5).sigmoid()) * (2 * w)
            ds = torch.where(w != 0, delta, 0.).to(s.dtype)
        return (ds, None, None, None, None, None)[:len(ctx.needs_input_grad)]


def _endpoint_kd(mask, occ, tm, to, truth, *, group=None, valid_objects=None,
                 valid_frame_mask=None, supervise_frame_mask=None, ignore_pixel_mask=None,
                 unknown_void_frames=None, target_vanished=None, sample_weights=None, context_frame_mask=None,
                 label_valid_mask=None, unlabeled_kd_gate=False, hard_gt_only=False):
    """Pool labeled and opt-in missing-label rows once, independently by head and endpoint."""
    if hard_gt_only:
        empty = torch.zeros_like(to, dtype=torch.bool)
        zero = mask.new_zeros(2, dtype=torch.float32)
        return g59.EndpointKD(zero, zero, empty.float(), empty, empty)
    if (mask.ndim != 5 or mask.shape[1] != 16 or truth.shape != mask.shape or occ.shape != mask.shape[:3]
            or tm.shape != mask[:, 7::8].shape or to.shape != occ[:, 7::8].shape
            or not (mask.device == tm.device == to.device == truth.device == occ.device)):
        raise ValueError("misaligned endpoint tensors")
    if label_valid_mask is None:
        label_valid_mask = valid_frame_mask
    if context_frame_mask is None:
        context_frame_mask = torch.ones_like(occ[..., 0], dtype=torch.bool)
    context = torch.cummin(context_frame_mask.to(torch.int8), dim=1).values.bool()
    labels = torch.ones_like(context) if label_valid_mask is None else label_valid_mask.bool()
    missing = ~labels[:, 7::8, None]
    supervised = context & labels
    if supervise_frame_mask is not None:
        supervised &= supervise_frame_mask.bool()

    with torch.autocast(mask.device.type, enabled=False), (
            torch.cuda.device(mask.device) if mask.is_cuda else nullcontext()):
        o = occ[:, 7::8].float()
        logits = to.detach().float()
        if sample_weights is None:
            sw = logits.new_ones((mask.size(0), 1, 1))
        else:
            sw = sample_weights.detach().float().reshape(mask.size(0), 1, -1)
            sw = torch.where(sw.isfinite() & (sw > 0), sw, 0.)
        ignore = None if ignore_pixel_mask is None else ignore_pixel_mask[:, 7::8]
        kl, counts = _MaskKL.apply(mask[:, 7::8], tm.detach(), truth[:, 7::8], ignore, sw, missing)
        nr, nb, inter, union, gt, pred, valid, bad = counts.unbind(-1)
        iou = inter.double() / union.double().clamp_min(1e-6)
        ramp = ((iou - .35) / .35).clamp(0., 1.).float()
        prob = logits.sigmoid()
        ok = context[:, 7::8, None] & (bad == 0) & logits.isfinite() & (sw > 0)
        if valid_objects is not None:
            ok &= valid_objects[:, None].bool()
        # Veto before the labeled and pseudo-label paths diverge.
        for flags in (unknown_void_frames, target_vanished):
            if flags is not None:
                ok &= ~flags[:, 7::8, None].bool()
        eligible = ok & supervised[:, 7::8, None]
        full = valid == mask.size(-1) * mask.size(-2)
        visible = eligible & (gt > 0) & (prob >= g62.OCC_VIS_MIN)
        absent = eligible & (gt == 0) & full & (prob <= OCC_ABS_MAX) & (
            pred < g62.ABS_FG_AREA_MAX * valid)
        mg = visible & (ramp > 0) & (nr + nb > 0)
        if unlabeled_kd_gate and label_valid_mask is not None:
            # A real ignore anywhere in a sparse frame vetoes pseudo-labels for all objects.
            extra = ok & missing & full.all(-1, keepdim=True)
            pseudo = extra & (prob >= .85) & (pred >= .001 * valid)
            absent |= extra & (prob <= .05) & (pred < .0005 * valid)
            visible |= pseudo
            mg |= pseudo & (nr + nb > 0)
            ramp = torch.where(pseudo, 1., ramp)
        og = (visible | (absent & (o.detach() > logits))) & o.isfinite()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.where(og, o, 0.), torch.where(og, prob, 0.), reduction="none")
        # KL already includes sample weight. Use the same effective weights in
        # the global denominator, including fractional weights below one.
        wm = torch.where(mg, ramp, 0.)
        wo = og.float() * sw
        sums = torch.stack((torch.where(mg, kl * wm, 0.), bce * wo)).sum((1, 3))
        den = torch.stack((wm * sw, wo)).sum((1, 3))
        if group is not None:
            packed = torch.cat((sums.detach(), den))
            dist.all_reduce(packed, group=group)
            sums = packed[:2] + (sums - sums.detach()) * dist.get_world_size(group)
            den = packed[2:]
        return g59.EndpointKD(*(sums / torch.where(den > 0, den, 1.)).unbind(), iou.float(), mg, og)


def _valid_kernel_set(names):
    required = {"_g65_kl_fwd", "_g65_kl_bwd"}
    return required <= names <= required | {"_g65_repair_counts"}


def audit_sm103a():
    """Assemble the actual G65 runtime specializations under all three policies."""
    audit = g62._bind(g63b._audit_ptx, _WORK=_WORK)
    if not _valid_kernel_set(set(_PTX)):
        raise RuntimeError("missing G65 kernel executions")
    rows = []
    for name, variants in sorted(_PTX.items()):
        for obj in variants.values():
            if obj.n_spills:
                raise RuntimeError(f"{name} runtime spills")
            rows.append(audit(name, obj.asm["ptx"]))
    return rows


class _TrainBatch(NamedTuple):
    """Tensor inputs are refreshed on every replay. Flags are part of the graph key."""
    frames: torch.Tensor
    prompt: torch.Tensor
    target_masks: torch.Tensor
    valid_objects: torch.Tensor | None = None
    valid_frame_mask: torch.Tensor | None = None
    supervise_frame_mask: torch.Tensor | None = None
    ignore_pixel_mask: torch.Tensor | None = None
    sample_weights: torch.Tensor | None = None
    distractor_mask: torch.Tensor | None = None
    context_frame_mask: torch.Tensor | None = None
    label_valid_mask: torch.Tensor | None = None
    hard_gt_only: bool = False
    unknown_void_frames: torch.Tensor | None = None
    target_vanished: torch.Tensor | None = None

    def options(self):
        return dict(zip(self._fields[3:], self[3:], strict=True))

    def hard_only(self, bridge):
        return bridge.hard_gt_only or self.hard_gt_only

    def prepare(self, bridge):
        return bridge._prepare_chunk(self.frames, self.prompt, self.valid_frame_mask, self.valid_objects,
                                     context_frame_mask=self.context_frame_mask,
                                     label_valid_mask=self.label_valid_mask,
                                     ignore_pixel_mask=self.ignore_pixel_mask)


def _prepare_chunk(frames, prompt, valid_frame_mask=None, valid_objects=None, *,
                   context_frame_mask=None, label_valid_mask=None, ignore_pixel_mask=None):
    """Decode failures end the causal prefix. Missing annotations do not."""
    if frames.ndim != 5 or frames.shape[1:3] != (16, 3):
        raise ValueError("expected frames [B,16,3,H,W]")
    b, t, _, h, w = frames.shape
    if prompt.ndim != 4 or prompt.shape != (b, prompt.size(1), h, w) or not prompt.size(1):
        raise ValueError("expected prompt [B,K,H,W]")
    for flag in (valid_frame_mask, context_frame_mask, label_valid_mask):
        if flag is not None and flag.shape != (b, t):
            raise ValueError("expected frame masks [B,T]")
    raw_ctx = frames.isfinite().flatten(2).all(-1)
    if context_frame_mask is not None:
        raw_ctx &= context_frame_mask.bool()
    context = torch.cummin(raw_ctx.to(torch.int8), dim=1).values.bool()
    frames = torch.nan_to_num(frames, nan=0., posinf=0., neginf=0.)
    ignored = None if ignore_pixel_mask is None else ignore_pixel_mask[:, 0]
    prompt = torch.where(g59._valid_pixels(prompt, ignored), prompt, 0.)
    objects = (prompt > .5).any((-2, -1)) & context[:, :1]
    if valid_objects is not None:
        if valid_objects.shape != objects.shape:
            raise ValueError("expected valid_objects [B,K]")
        objects &= valid_objects.bool()
    return frames, prompt.masked_fill(~objects[..., None, None], 0.), objects, context


def _supervision(context, labels, objects, original):
    # Object validity is passed separately to Q4, the writer and KD.
    supervise = context.clone()
    if labels is not None:
        supervise &= labels.bool()
    if original is not None:
        if original.shape != context.shape:
            raise ValueError("expected supervise_frame_mask [B,T]")
        supervise &= original.bool()
    supervise[:, 0] = False
    return supervise


class _Call:
    """Keep prepared endpoints local to this invocation of the G62 objective."""

    def __init__(self, bridge, targets=None):
        self.targets = targets
        self.bridge = bridge
        self._lease, self._group = bridge._lease, bridge._group
        self.student, self.writer_aux = bridge.student, bridge.writer_aux
        self.q4, self._writer_loss = bridge.q4, bridge._writer_loss

    def _prepare_chunk(self, frames, prompt, valid_frame_mask, valid_objects):
        # G59 has already checked and cleaned the prompt. RGB and objects
        # were prepared before deriving the frame-level supervision below.
        if self.targets is None:
            self.targets = self.bridge._targets(frames, prompt, valid_objects)
        return frames, prompt, valid_objects, valid_frame_mask

    def _prefix(self, frames, prompt, valid_objects):
        if not self.targets:
            # Preserve the Stage3Result layout without invoking the teacher.
            return prompt.new_zeros(prompt.shape), prompt.new_zeros(prompt.shape[:2])
        return self.targets[frames.shape[1] // 8 - 1]

    def _objective(self, frames, prompt, *, target_masks, **options):
        batch = _TrainBatch(frames, prompt, target_masks, **options)
        x, p, objects, context = batch.prepare(self.bridge)
        labels = batch.label_valid_mask if batch.label_valid_mask is not None else batch.valid_frame_mask
        supervise = _supervision(context, labels, objects, batch.supervise_frame_mask)
        for name in ("unknown_void_frames", "target_vanished"):
            flags = getattr(batch, name)
            if flags is not None:
                if flags.shape != context.shape:
                    raise ValueError(f"expected {name} [B,T]")
                supervise &= ~flags.bool()
        if labels is not None:
            # Do this before G59 computes its implicit pixel-void flags.
            target_masks = target_masks.masked_fill(~labels.bool()[..., None, None, None], 0)
        hard_only = batch.hard_only(self.bridge)
        if hard_only:
            self.targets = ()
        kd = partial(_endpoint_kd, context_frame_mask=context, label_valid_mask=labels,
                     target_vanished=batch.target_vanished,
                     unlabeled_kd_gate=self.bridge.unlabeled_kd_gate, hard_gt_only=hard_only)
        if batch.distractor_mask is not None:
            self._writer_loss = partial(self._writer_loss, distractor_mask=batch.distractor_mask)
        objective = g62._bind(g62.CausalEndpointStage3Bridge.__call__, endpoint_kd_loss=kd)
        result = objective(self, x, p, target_masks=target_masks, valid_objects=objects,
                           valid_frame_mask=context, supervise_frame_mask=supervise,
                           ignore_pixel_mask=batch.ignore_pixel_mask, sample_weights=batch.sample_weights,
                           unknown_void_frames=batch.unknown_void_frames)
        if hard_only:
            # Keep zero-gradient writer edges for both static and dynamic DDP.
            zero = result.writer_aux_loss.reshape(-1)[:0].sum()
            result = result._replace(loss=result.hard_loss + zero, writer_aux_loss=zero)
        return result

    def __call__(self, frames, prompt, **kwargs):
        # Decide from the original clip batch, before expansion over objects
        # or teacher chunking. This scope includes static step recording.
        with self._lease._lock, self.bridge._count_stairs(), ExitStack() as stack:
            if self.bridge.accelerated and _use_checkpoint(
                    self.bridge.checkpoint_large_blocks, frames.size(-1), frames.size(0)):
                _checkpoint_large_blocks(stack, _raw(self.student),
                                         force=self.bridge.checkpoint_large_blocks is True)
                self.bridge.stats["checkpoint_calls"] += 1
            return self._objective(frames, prompt, **kwargs)


def _expand(x, k):
    return x if k == 1 else x.repeat_interleave(k, 0)


def _teacher_cap(size, batch_size):
    # Two 1024 clips amortize the prefix launches at MBS 2. At MBS 4
    # the second clip's private graph pool crowds out student activations.
    if size == 512:
        return 4
    return 1 if batch_size >= 4 else 2


def _pair(model, frames, prompt, objects):
    """Only the frame-separable encoder sees the unsliced RGB tensor."""
    b, k, h, w = prompt.shape
    pm = prompt.reshape(b * k, 1, h, w)
    # The RGB stem is independent of object validity. Even an empty prompt
    # must see the real clip, including unlabeled frames inside a prefix.
    if objects is not None:
        pm = pm.masked_fill(~objects.reshape(b * k, 1, 1, 1), 0.)
    rgb = model.encode_rgb_stem_2d(frames)
    rows = []
    for n in (8, 16):
        clip = _expand(frames[:, :n], k)
        # f2 feeds only the last decoded frame. All correspondence, MoE,
        # SDPA and temporal filters are recomputed on the physical prefix.
        payload = {key: _expand(v[:, n-1:n] if key == "f2_rgb" else v[:, :n], k)
                   for key, v in rgb.items()}
        out = model(clip, pm, cached_rgb_stem=payload, query_only_last_n=1)
        if out["mask_logits"].shape[1] != 1:
            raise RuntimeError("Soup7 did not honor endpoint-only decoding")
        rows.append((out["mask_logits"][:, -1].reshape(b, k, h, w).float(),
                     out["occ_logits"][:, -1].reshape(b, k).float()))
    return tuple(rows)


@contextmanager
def _capture_graph(graph, **kwargs):
    # Cyclic collection can finalize an old Inductor Triton kernel, whose
    # CUDA module unload invalidates an in-progress stream capture.
    enabled = gc.isenabled()
    try:
        gc.disable()
        with torch.cuda.graph(graph, **kwargs):
            yield
    finally:
        if enabled:
            gc.enable()


class _Plan:
    """One ordered CUDA graph for the shared encoder and both prefix DAGs."""

    def __init__(self, model, inputs, mode):
        # Keep packed spatial weights alive for this graph only. The source
        # teacher retains its exact parameter storage and version signature.
        self.packed = model = g63b._pack_convolutions(model)
        self.inputs = tuple(x.contiguous().clone() if x is not None else None for x in inputs)
        self.graph = torch.cuda.CUDAGraph()
        self.pins = []
        counts = defaultdict(int)
        size = inputs[0].shape[-1]
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False), \
                g63a._engines(model, size, g63a._MODES[mode], self.pins, counts):
            _pair(model, *self.inputs)
            counts.clear()
            with _capture_graph(self.graph, stream=stream):
                self.outputs = _pair(model, *self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.calls = dict(counts)
        if counts["g26_qkv"] != 8 or (mode == "fp8_fast" and (
                counts["fp8_sdpa"] != 8 or (size == 1024 and counts["g29_fft"] != 8))):
            raise RuntimeError(f"incomplete teacher engines {self.calls}")

    def replay(self, inputs):
        for dst, src in zip(self.inputs, inputs, strict=True):
            if dst is not None:
                dst.copy_(src)
        self.graph.replay()
        return self.outputs


def prepare_g65_student_for_ddp(student):
    """Set PR-2J-v7 convolution strides before DDP snapshots the bucket layout.

    Use the native conversion to include the stem and preserve the upstream
    exception for the decoder's sliced convolution. Return the same module.
    """
    if isinstance(student, DDP):
        raise ValueError("prepare the bare student before constructing DDP")
    student.enable_channels_last_conv()
    return student


@contextmanager
def g65_ddp_stream(device):
    """Construct both DDP reducers on the stream that will record backward."""
    caller = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(caller)
    try:
        with torch.cuda.stream(stream):
            yield stream
    finally:
        caller.wait_stream(stream)


@contextmanager
def _channels_last(raw, ddp):
    # Changing parameter strides after DDP construction breaks its reducer
    # contract. For a prewrapped model change only the activation layout.
    flag = raw.stem._channels_last_input
    weights = [] if ddp else [(m.weight, m.weight.detach()) for m in raw.modules()
                              if isinstance(m, torch.nn.Conv2d)]
    try:
        if ddp:
            convs = [m for m in raw.stem.modules() if isinstance(m, torch.nn.Conv2d)]
            raw.stem._channels_last_input = bool(convs) and all(
                m.weight.is_contiguous(memory_format=torch.channels_last) for m in convs)
        else:
            raw.enable_channels_last_conv()
        yield
    finally:
        raw.stem._channels_last_input = flag
        with torch.no_grad():
            for param, old in weights:
                if param.data_ptr() != old.data_ptr() or param.stride() != old.stride():
                    old.copy_(param)
                    param.data = old


def _use_checkpoint(policy, img_size, batch_size):
    return policy is True or (policy == "auto" and img_size >= 1024 and batch_size >= 4)


def _checkpoint_large_blocks(stack, raw, *, force=False):
    """Recompute deterministic expansion layers for the current microbatch."""
    from torch.utils.checkpoint import checkpoint

    def wrap(fn):
        def forward(x):
            if (force or x.numel() >= 2**29) and torch.is_grad_enabled():
                return checkpoint(fn, x, use_reentrant=False, preserve_rng_state=False)
            return fn(x)
        return forward

    for path in ("stem.s2_blk", "stem.s4_blk", "decoder.fuse_s4.1", "decoder.iter_corr.iter_fb_s4.1"):
        try:
            mod = raw.get_submodule(path)
        except AttributeError:
            continue
        stack.enter_context(patch.object(mod, "forward", wrap(mod.forward)))


def _decoder_region(forward):
    def decode(*args, **kwargs):
        out = forward(*args, **kwargs)
        # The single-GPU G62 loss ignores these two diagnostic outputs.
        # Detach inside the region so AOTAutograd does not materialize zero
        # grads (and hence AdamW weight decay) for otherwise unused heads.
        for key in ("pass1_mask_logits_s4", "unc_logits"):
            if out.get(key) is not None:
                out[key] = out[key].detach()
        return out
    return decode


def _anchor_unused_aux(module, args, out):
    # return_aux=False never reads these heads. Keep the dynamic reducer
    # complete without depending on their values (even when non-finite).
    for p in module.decoder.aux_heads.parameters():
        # SliceBackward makes a contiguous zero. Slice in physical order
        # so the inverse permutation restores the exact bucket strides.
        physical = p.permute(0, 2, 3, 1) if p.ndim == 4 and p.stride(3) > 1 else p
        out["occ_logits"] = out["occ_logits"] + physical[:0].sum().to(out["occ_logits"].dtype)
    return out


_STAIR_STATS = ("stair_bf16_fwd", "stair_bf16_bwd", "stair_fallback")
_REPAIR_STATS = ("repair_total_heads", "repair_lse_heads", "repair_nonlse_heads", "repair_qk_pairs")


@triton.jit
def _g65_repair_counts(Flags, LSE, Counts, N, T, Lq, R, HW, First, Khw, BLOCK: tl.constexpr):
    # One warp owns the counters on the training stream. Scan flags in
    # tiles and visit LSE only for flagged prefixes. No scratch or atomics.
    total = tl.full((), 0, tl.int32)
    high = tl.full((), 0, tl.int32)
    pairs = tl.full((), 0, tl.int64)
    for base in range(0, N, BLOCK):
        indices = base + tl.arange(0, BLOCK)
        pending = tl.load(Flags + indices, indices < N, other=0) != 0
        index = tl.min(tl.where(pending, indices, N), 0)
        while index < N:
            bh, t = index // T, index % T
            # Only prefix zero includes registers.
            start = tl.where(t == 0, 0, R + t * HW)
            end = R + (t + 1) * HW
            threshold = tl.full((), 0, tl.int32)
            for i in range(start, end, BLOCK):
                rows = i + tl.arange(0, BLOCK)
                lse = tl.load(LSE + bh.to(tl.int64) * Lq + rows, rows < end, other=0.)
                threshold |= tl.max((tl.abs(lse) >= 75.).to(tl.int32), 0)
            total += 1
            high += threshold
            pairs += (end - start).to(tl.int64) * (First + t * Khw)
            pending = pending & (indices > index)
            index = tl.min(tl.where(pending, indices, N), 0)
    if total:
        tl.store(Counts, tl.load(Counts) + total)
        tl.store(Counts + 1, tl.load(Counts + 1) + high)
        tl.store(Counts + 2, tl.load(Counts + 2) + (total - high))
        tl.store(Counts + 3, tl.load(Counts + 3) + pairs)


class _RepairTelemetry:
    """Join G29's LSE and final flags to the matching dQ launch, even on concurrent streams."""

    def __init__(self, kernel, counters, *, producing=False):
        self.kernel, self.counters, self.producing = kernel, counters, producing

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def produce(lse, amax, scales, flags, *args, **kwargs):
            result = launch(lse, amax, scales, flags, *args, **kwargs)
            # Each backward owns its flags. Avoid global state and device reads.
            if flags.device == self.counters.device:
                flags._g65_lse = lse
            return result

        def run(flags, *args, **kwargs):
            if not kwargs["KV"] and flags.device == self.counters.device:
                lse = flags._g65_lse
                del flags._g65_lse
                lq, _, r, hw, first, khw = args[13:19]
                if flags.is_cuda:
                    _remember(_g65_repair_counts[(1,)](
                        flags, lse, self.counters, flags.numel(), flags.size(1),
                        lq, r, hw, first, khw, BLOCK=256, num_warps=1))
                else:
                    t = torch.arange(flags.size(1))
                    hits = lse.view(flags.size(0), lq).abs() >= 75.
                    threshold = hits[:, r:].reshape(*flags.shape, hw).any(-1)
                    threshold[:, 0] |= hits[:, :r].any(-1)
                    total = flags.sum()
                    high = (flags.bool() & threshold).sum()
                    pairs = (flags.long() * (hw + (t == 0) * r) * (first + t * khw)).sum()
                    self.counters.add_(torch.stack((total, high, total - high, pairs)))
            return launch(flags, *args, **kwargs)

        return produce if self.producing else run


def _install_student(stack, raw, allow_live_repo, *, use_fp8_staircase: bool = False, repair_counts=None):
    from second_opt.vos.attention_3d import FlashAttention3D
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
        g52_pr2g_stage3_live_kd_sm103 as g52,
    )
    master = stack.enter_context(g61.install_pr2i_production_stack(
        raw, enable_bank=False, enable_g46=True, allow_live_repo=allow_live_repo))
    stack.enter_context(g52._decoder_scope())
    from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as qm
    if (isinstance(getattr(raw, "qm_refiner", None), qm.G3QueryMaskRefinerLoop)
            and not any(getattr(m, "_g1_save_qkv_spatial_installed", False) for m in raw.modules())):
        stack.callback(qm._g1.unpatch_walnut_h4k4_g1_fusions, raw)
        qm.apply_g1_fusions_preserving_g3_order(raw)
    stack.enter_context(g29.install_g29_student(raw, use_fp8_staircase=use_fp8_staircase,
                                                 enable_strict_causal_guard=True))
    if use_fp8_staircase and repair_counts is not None:
        producer = _RepairTelemetry(g29._g29_stair_repair_flags_kernel, repair_counts, producing=True)
        stack.enter_context(patch.object(g29, "_g29_stair_repair_flags_kernel", producer))
        hook = _RepairTelemetry(g29._g29_stair_repair_kernel, repair_counts)
        stack.enter_context(patch.object(g29, "_g29_stair_repair_kernel", hook))
    for block in raw.blocks:
        if isinstance(block.mixer, FlashAttention3D):
            g52._adapt_student_attention(block.mixer, stack, g29)
    return master


class Stage3TrainAccelBridge(g62.CausalEndpointStage3Bridge):
    """Opt-in G62 objective with independent prefix graphs and a reversible student stack."""

    def __init__(self, teacher, student, *, teacher_mode="bf16_exact", cuda_graph=True,
                 compile_student=True, checkpoint_large_blocks="auto", allow_live_repo=True,
                 use_fp8_staircase: bool = False, unlabeled_kd_gate: bool = False,
                 hard_gt_only: bool = False, veto_norm_max: float = 1e4,
                 ema_callback=None):
        if type(use_fp8_staircase) is not bool:
            raise TypeError("use_fp8_staircase must be bool")
        self.use_fp8_staircase = use_fp8_staircase
        if type(unlabeled_kd_gate) is not bool or type(hard_gt_only) is not bool:
            raise TypeError("unlabeled_kd_gate and hard_gt_only must be bool")
        if not math.isfinite(veto_norm_max) or veto_norm_max <= 0:
            raise ValueError("veto_norm_max must be positive and finite")
        self.unlabeled_kd_gate = unlabeled_kd_gate
        self.hard_gt_only = hard_gt_only
        self.veto_norm_max = float(veto_norm_max)
        self.ema_callback = ema_callback
        self._reset_pending()
        self.step_vetoed = False
        if teacher_mode not in _MODES:
            raise ValueError(f"teacher_mode must be one of {_MODES}")
        if type(cuda_graph) is not bool or type(compile_student) is not bool:
            raise TypeError("cuda_graph and compile_student must be bool")
        if type(checkpoint_large_blocks) is not bool and checkpoint_large_blocks != "auto":
            raise ValueError("checkpoint_large_blocks must be 'auto', True or False")
        self.checkpoint_large_blocks = checkpoint_large_blocks
        _verify(allow_live_repo)
        raw, teacher = _raw(student), _raw(teacher)
        device = next(raw.parameters()).device
        if next(teacher.parameters()).device != device:
            raise ValueError("student and teacher must share a device")
        self.teacher_mode = teacher_mode
        self.accelerated = _sm103(device)
        self.cuda_graph = cuda_graph and self.accelerated
        self.stats = defaultdict(int, dict.fromkeys(_STAIR_STATS, 0))
        self._repair_counts = (torch.zeros(len(_REPAIR_STATS), device=device, dtype=torch.int64)
                               if use_fp8_staircase else None)
        # Keep FP8 counters device-resident even when clients inspect stats.
        if self._repair_counts is not None:
            self.stats.update(zip(_REPAIR_STATS, self._repair_counts.unbind(), strict=True))
        else:
            self.stats.update(dict.fromkeys(_REPAIR_STATS, 0))
        self._g29_stats = None
        self.compiled_regions = ()
        self._plan = self._signature = self._stack = self.master = None
        self._training_plan = self._training_key = None
        self._train_stream = None
        ddp = isinstance(student, DDP)
        if (self.cuda_graph and ddp and student.static_graph
                and torch.cuda.current_stream(device) != torch.cuda.default_stream(device)
                and dist.get_backend(student.process_group) == "nccl"):
            self._train_stream = torch.cuda.current_stream(device)
        self._warm = 0
        with ExitStack() as stack:
            # G59 accepts only static DDP and G54 unconditionally builds a
            # static writer reducer. Acquire the bare lease for accumulation
            # and give the writer its own matching reducer exactly once.
            dynamic = ddp and not student.static_graph
            _init_bridge(self, teacher, raw if dynamic else student, fast=False, allow_live_repo=allow_live_repo)
            # G59 installs G39's function as an instance attribute.
            self._prepare_chunk = _prepare_chunk
            stack.callback(super().close)
            if dynamic:
                self._group = student.process_group
                if dist.get_world_size(self._group) != dist.get_world_size():
                    raise ValueError("writer denominator reduction requires world-size DDP")
                self.student = student
                self.writer_aux = DDP(self.writer_aux, process_group=self._group, static_graph=False)
                if not student.find_unused_parameters and getattr(raw.decoder, "aux_heads", None) is not None:
                    stack.enter_context(raw.register_forward_hook(_anchor_unused_aux))
            if self.accelerated:
                self._window = g63a._RGBWindows(teacher, teacher_mode)
                self.master = _install_student(stack, raw, allow_live_repo,
                                               use_fp8_staircase=use_fp8_staircase,
                                               repair_counts=self._repair_counts)
                self._g29_stats = g63a._providers().g29.G29_STATS
                stack.enter_context(_channels_last(raw, ddp))
                if compile_student and (not ddp or self._train_stream is not None):
                    self.compiled_regions = _DDP_REGIONS if ddp else _REGIONS
                    for name in self.compiled_regions:
                        mod = _raw(self.writer_aux) if name == "writer_aux" else getattr(raw, name)
                        forward = mod.forward
                        if name == "decoder" and not ddp:
                            forward = _decoder_region(forward)
                        compiled = torch.compile(forward, backend="inductor", mode="default",
                                                 fullgraph=True, dynamic=False)
                        if ddp:
                            # The reducer is already part of the training graph.
                            # Avoid DDPOptimizer re-partitioning individual regions.
                            compiled = torch._dynamo.config.patch(optimize_ddp=False)(compiled)
                        stack.enter_context(patch.object(mod, "forward", compiled))
            self._stack = stack.pop_all()

    @property
    def active(self):
        return self._stack is not None

    def staircase_stats(self):
        """Logging only. The optional FP8 counters live on device across graph replays."""
        counts = [0] * len(_REPAIR_STATS) if self._repair_counts is None else self._repair_counts.tolist()
        return {**dict(zip(_REPAIR_STATS, counts, strict=True)), **{k: self.stats[k] for k in _STAIR_STATS}}

    def _stair_snapshot(self):
        if self._g29_stats is None:
            return {}
        return {k: (self.stats[k], self._g29_stats[k]) for k in _STAIR_STATS}

    def _record_stairs(self, before):
        # Count overlapping scopes (e.g. two losses in one backward) only once.
        for k, (local, total) in before.items():
            self.stats[k] = local + (self._g29_stats[k] - total)

    @contextmanager
    def _count_stairs(self):
        before = self._stair_snapshot()
        try:
            yield
        finally:
            self._record_stairs(before)

    def _drop_graph(self):
        if self._training_plan is None and self._plan is None and not self._warm:
            return
        if self._training_plan is not None or self._plan is not None:
            torch.cuda.synchronize(next(self.trainable.parameters()).device)
        self._training_plan = self._training_key = None
        self._warm = 0
        if self._plan is not None:
            self._plan = self._signature = None
            g29 = g63a._providers().g29
            with g29._LOCK:
                g29._drain_dead_eval_kf_locked()

    def close(self):
        with self._lease._lock:
            stack, self._stack = self._stack, None
            if stack is not None:
                try:
                    self._drop_graph()
                finally:
                    stack.close()

    restore = uninstall = close

    @torch.no_grad()
    def _targets(self, frames, prompt, objects):
        model = self.teacher
        if model.training:
            raise RuntimeError("frozen teacher must stay in eval mode")
        if not hasattr(model, "encode_rgb_stem_2d") or not self._lease._teacher_single_object:
            # The prompt is already masked. Passing invalid K=1 rows back
            # through G34 would erase their finite RGB a second time.
            return tuple(self._teacher_endpoint(frames[:, :n], prompt)
                         for n in g62.PREFIXES)
        inputs = frames.detach(), prompt.detach(), objects
        size = frames.shape[-1]
        eligible = (self.accelerated and size in (512, 1024) and frames.size(-2) == size
                 and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
                 and model.config.d_model == 2048)
        # Bound the persistent private graph pool independently of student
        # batch size. Each RGB frame is encoded once across prompts and both
        # prefixes. Split only independent clips, never tokens or timesteps.
        graph = eligible and self.cuda_graph
        cap = _teacher_cap(size, frames.size(0))
        if graph and frames.size(0) > cap:
            chunk = math.gcd(cap, frames.size(0))
            parts = [self._targets(frames[i:i+chunk], prompt[i:i+chunk],
                                   None if objects is None else objects[i:i+chunk])
                     for i in range(0, frames.size(0), chunk)]
            return tuple(tuple(torch.cat([part[i][j] for part in parts]) for j in (0, 1)) for i in (0, 1))
        if graph:
            with torch.cuda.device(frames.device), torch.inference_mode():
                signature = (tuple((x.shape, x.dtype, x.device) if x is not None else None for x in inputs),
                             g63a._RGBWindows._signature(self._window, frames.device))
                if signature[1] is None:
                    raise RuntimeError("Soup7 graph requires versioned tensors on one device")
                if signature != self._signature:
                    self._drop_graph()
                    self._plan = _Plan(model, inputs, self.teacher_mode)
                    self._signature = signature
                    self.stats["captures"] += 1
                outputs = self._plan.replay(inputs)
                self.stats["replays"] += 1
                for key, count in self._plan.calls.items():
                    self.stats[key] += count
        elif eligible:
            counts = defaultdict(int)
            with torch.cuda.device(frames.device), torch.inference_mode(), g63a._engines(
                    model, size, g63a._MODES[self.teacher_mode], [], counts):
                outputs = _pair(model, *inputs)
            for key, count in counts.items():
                self.stats[key] += count
        else:
            outputs = _pair(model, *inputs)
        self.stats["stem_calls"] += 1
        self.stats["prefix_calls"] += 2
        return tuple(tuple(t.clone(memory_format=torch.contiguous_format) for t in row) for row in outputs)

    def _forward(self, frames, prompt, *, target_masks, **kwargs):
        out = _Call(self)(frames, prompt, target_masks=target_masks, **kwargs)
        if torch.is_grad_enabled() and self.student.training:
            # A manual caller may issue several forwards before backward.
            # Fold in the previous metrics before replacing the snapshot.
            if self._pending_metrics is not None:
                self._record_veto(self._pending_metrics)
            self._pending_metrics = _loss_metrics(out)
            self._pending_hard_only &= self.hard_gt_only or kwargs.get("hard_gt_only", False)
        return out

    def forward(self, frames, prompt, *, target_masks, context_frame_mask=None, label_valid_mask=None, **kwargs):
        out = self._forward(frames, prompt, target_masks=target_masks, context_frame_mask=context_frame_mask,
                            label_valid_mask=label_valid_mask, **kwargs)
        if torch.is_grad_enabled() and self.student.training and out.loss.requires_grad:
            # Manual backward has no step_optimizer flag. Observe the accumulated
            # gradients before another backward can cancel a catastrophic norm.
            metrics = self._pending_metrics

            def on_backward(grad):
                before = self._stair_snapshot()
                torch.autograd.graph.queue_callback(partial(self._finish_manual_backward, metrics, before))

            out.loss.register_hook(on_backward)
        return out

    __call__ = forward

    def train_step(self, frames, prompt, *, target_masks, optimizer, zero_grad=True,
                   step_optimizer=True, loss_scale=1.0, context_frame_mask=None, label_valid_mask=None,
                   valid_objects=None, valid_frame_mask=None, supervise_frame_mask=None, ignore_pixel_mask=None,
                   sample_weights=None, unknown_void_frames=None, target_vanished=None,
                   distractor_mask=None, hard_gt_only=False):
        """Train on one microbatch and return unscaled losses and the gradient norm.

        For N equal-weight microbatches use loss_scale=1/N, zero_grad on
        the first and step_optimizer on the last. Enclose nonfinal calls
        in student.no_sync() with static_graph=False. The writer follows
        the student. Clipping and AdamW run only at the end of the update.
        """
        if not torch.is_grad_enabled():
            raise RuntimeError("train_step requires autograd")
        if type(zero_grad) is not bool or type(step_optimizer) is not bool:
            raise TypeError("zero_grad and step_optimizer must be bool")
        if not math.isfinite(loss_scale) or loss_scale <= 0:
            raise ValueError("loss_scale must be positive and finite")
        if ((target_masks.dtype != torch.bool and label_valid_mask is None and valid_frame_mask is None)
                or frames.requires_grad or prompt.requires_grad):
            raise ValueError("expected dense boolean labels and detached inputs")
        ddp = isinstance(self.student, DDP)
        batch = _TrainBatch(frames, prompt, target_masks, valid_objects, valid_frame_mask, supervise_frame_mask,
                            ignore_pixel_mask, sample_weights, distractor_mask, context_frame_mask,
                            label_valid_mask, hard_gt_only, unknown_void_frames, target_vanished)
        with self._lease._lock, torch.cuda.device(frames.device) if frames.is_cuda else nullcontext():
            if not self.active or not self.student.training or not self.writer_aux.training:
                raise RuntimeError("train_step requires an active training bridge")
            if self.teacher.training:
                raise RuntimeError("train_step requires a frozen Soup7 teacher")
            graph = self._can_capture(frames, zero_grad, step_optimizer, loss_scale)
            key = self._training_signature(batch) if graph else None
            if ddp and self._train_stream is not None and self.student.require_backward_grad_sync:
                # Even a rank-local change must retire both NCCL graphs.
                # 0 = eager only, 1 = restart warmup, 2 = keep current plan.
                status = 0 if not graph else 1 + int(key == self._training_key)
                vote = torch.full((), status, dtype=torch.int32, device=frames.device)
                dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self._group)
                status = vote.item()
                graph = status != 0
                if status == 1 and self._training_key is not None:
                    self._drop_graph()
            if graph:
                metrics, _ = self._update(optimizer, batch, key=key)
            else:
                unsynced = ddp and not self.student.require_backward_grad_sync
                if unsynced and (self.student.static_graph or step_optimizer):
                    raise ValueError("no_sync requires static_graph=False and step_optimizer=False")
                if self._training_key is not None:
                    self._drop_graph()
                with self.writer_aux.no_sync() if unsynced else nullcontext():
                    out, norm, _ = _train_step(self, optimizer, batch, zero_grad=zero_grad,
                                               step_optimizer=step_optimizer, loss_scale=loss_scale)
                metrics = _metrics(out, norm)
            return dict(zip(_FIELDS, metrics.unbind(), strict=True),
                        vetoed_steps=torch.full((), self.stats["vetoed_steps"], device=metrics.device),
                        step_vetoed=torch.full((), step_optimizer and self.step_vetoed, device=metrics.device))

    def _can_capture(self, frames, zero_grad, step_optimizer, loss_scale):
        if not (self.cuda_graph and zero_grad and step_optimizer and loss_scale == 1.
                and frames.ndim == 5 and frames.shape[-1] in (512, 1024)
                and frames.shape[-1] == frames.shape[-2] and self._lease._teacher_single_object
                and getattr(self.teacher.config, "d_model", None) == 2048):
            return False
        if not isinstance(self.student, DDP):
            return True
        # DDP pins AccumulateGrad to its construction stream. The default
        # stream cannot join capture. Keep such pre-wrapped models eager.
        return (self.student.static_graph and self.writer_aux.static_graph
                and self.student.require_backward_grad_sync and self.writer_aux.require_backward_grad_sync
                and self._train_stream is not None and self._train_stream != torch.cuda.default_stream(frames.device)
                and dist.get_backend(self._group) == "nccl")

    def _training_signature(self, batch):
        return (tuple((x.device, x.dtype, x.shape, x.stride()) if torch.is_tensor(x) else x for x in batch),
                self.hard_gt_only, self.unlabeled_kd_gate,
                torch.cuda.current_stream().cuda_stream, self.checkpoint_large_blocks,
                tuple((id(p), p.data_ptr(), p.requires_grad) for p in self.trainable.parameters()))

    def _update(self, opt, batch, reference=None, *, key=None):
        if not isinstance(batch, _TrainBatch):
            batch = _TrainBatch(*batch)
        if key is None:
            key = self._training_signature(batch)
        if key != self._training_key:
            self._drop_graph()
            self._training_key = key
        # Keep the teacher signature stable across warmup and replay. Both
        # reducers and the NCCL communicator warm up on the capture stream.
        if self._train_stream is None:
            self._train_stream = torch.cuda.Stream()
        caller = torch.cuda.current_stream()
        if caller == self._train_stream:
            return self._update_on_stream(opt, batch, reference)
        self._train_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self._train_stream):
                values, parity = self._update_on_stream(opt, batch, reference)
                values.record_stream(caller)
                return values, parity
        finally:
            caller.wait_stream(self._train_stream)

    def _update_on_stream(self, opt, batch, reference):
        warmup = _DDP_WARMUP if isinstance(self.student, DDP) else _SINGLE_WARMUP
        if self._warm < warmup:
            out, norm, parity = _train_step(self, opt, batch, reference=reference)
            if self._plan is None and not batch.hard_only(self):
                raise ValueError("train_step requires a supported Soup7 shape")
            self._warm += 1
            return _metrics(out, norm), parity
        self._training_plan, values = _static_update(self, opt, batch, self._training_plan)
        return values, None

    def trainable_parameters(self):
        """Yield each trainable student and writer parameter once."""
        return (p for p in self.trainable.parameters() if p.requires_grad)

    def state_dict_with_aux(self):
        """Return a standard shallow state dict independent of the DDP wrappers."""
        return self.trainable.state_dict()

    def load_state_dict_with_aux(self, state_dict, *, strict=True):
        """Copy both sets of weights in place, preserving optimizer and DDP references."""
        with self._lease._lock:
            self._drop_graph()
            return self.trainable.load_state_dict(state_dict, strict=strict)

    def make_optimizer(self, lr=1e-4, **kwargs):
        kwargs.setdefault("fused", next(self.trainable.parameters()).is_cuda)
        return torch.optim.AdamW(self.trainable_parameters(), lr=lr, **kwargs)

    def _reset_pending(self):
        self._pending_metrics = None
        self._pending_veto = None
        self._pending_hard_only = True

    def zero_grad(self):
        """Discard the entire pending update, including any writer gradients."""
        self.trainable.zero_grad(set_to_none=True)
        self._reset_pending()

    def _record_veto(self, metrics, norm=None):
        bad = ~torch.isfinite(metrics).all()
        if norm is not None:
            bad |= ~torch.isfinite(norm) | (norm > self.veto_norm_max)
        self._pending_veto = bad if self._pending_veto is None else self._pending_veto | bad

    def _finish_manual_backward(self, metrics, before):
        self._record_stairs(before)
        self._record_veto(metrics, _grad_norm(self))

    def _commit(self, optimizer, metrics, norm, *, hard_only=False):
        """Run after eager backward or replay, never inside a captured graph."""
        self._record_veto(metrics, norm)
        bad_flag = self._pending_veto.to(torch.int32)
        if self._group is not None:
            dist.all_reduce(bad_flag, op=dist.ReduceOp.MAX, group=self._group)
        self._reset_pending()
        self.step_vetoed = bad_flag.item() > 0
        if self.step_vetoed:
            # The optimizer may own only the student. Keep graph-owned buffers intact.
            self.trainable.zero_grad(set_to_none=True)
            self.stats["vetoed_steps"] += 1
            return
        if hard_only:
            # A zero gradient alone would still apply AdamW decay and momentum.
            self.writer_aux.zero_grad(set_to_none=True)
        optimizer.step()
        if self.ema_callback is not None:
            self.ema_callback()

    def finish_step(self, optimizer, max_norm=1.):
        """Return the pre-clip norm. Inspect step_vetoed before external EMA updates."""
        if self.accelerated:
            g63a._providers().g29.finalize_g29_qm_grads(_raw(self.student))
        norm = torch.nn.utils.clip_grad_norm_(self.trainable.parameters(), max_norm)
        self._commit(optimizer, norm if self._pending_metrics is None else self._pending_metrics, norm,
                     hard_only=self._pending_metrics is not None and self._pending_hard_only)
        return norm

    def export_clean_student(self, *, bare=None):
        raw = _raw(self.student)
        if bare is None:
            bare = g63b._student(next(raw.parameters()).device, raw.config.img_size)
        return super().export_clean_student(bare=bare)


def _student(device, size):
    # G54 initializes the backbone on CPU, then creates the refiner on
    # the target device. Keep both RNG streams aligned for paired updates.
    from second_opt.vos import models
    from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as qm

    raw = models.build_vos_model(
        g63b._PRESET, d_model=1024, d_ff=5120, kernel_groups=128, img_size=size, t_len=16,
        causal_temporal=True, spatial_temporal_mode="2d_plus_1d_causal", num_registers=0,
        delta_num_anchors=0, mfbank_causal_best=True, ic2_causal_proto=True,
        hyena_backend="triton" if device.type == "cuda" else "pytorch", grad_checkpoint=False).to(device)
    qm.patch_walnut_h4k4_query_mask_k2(raw, strict_pattern=False, iter1_aux=False)
    return raw.train()


def install_g65_stage3_train_accel(teacher, student, *, teacher_mode="bf16_exact",
                                  use_fp8_staircase: bool = False, **options):
    return Stage3TrainAccelBridge(teacher, student, teacher_mode=teacher_mode,
                                  use_fp8_staircase=use_fp8_staircase, **options)


def build_g65_stage3_train_accel_bridge(teacher=None, student=None, *, checkpoint=None, device=None,
                                       size=512, teacher_mode="bf16_exact", use_fp8_staircase: bool = False,
                                       allow_live_repo=True, **options):
    if (teacher is None) == (checkpoint is None):
        raise ValueError("provide exactly one teacher or checkpoint")
    if teacher is None:
        if device is None:
            device = "cpu" if student is None else next(student.parameters()).device
        teacher = g62.load_pr2i_frozen_soup_teacher(checkpoint, device, allow_live_repo=allow_live_repo)
    if student is None:
        _verify(allow_live_repo)
        student = _student(next(teacher.parameters()).device, size)
    return install_g65_stage3_train_accel(teacher, student, teacher_mode=teacher_mode,
                                          use_fp8_staircase=use_fp8_staircase, allow_live_repo=allow_live_repo, **options)


class _Profile:
    """Stream events and absolute allocator high-water marks per stage."""

    def __init__(self):
        self.events = []
        self.memory = {}

    def split(self, name):
        if self.events:
            last = self.events[-1][0]
            self.memory[last] = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((name, event))

    @contextmanager
    def instrument(self, bridge):
        prefix, q4 = bridge._prefix, bridge.q4

        def timed_prefix(x, *args):
            self.split(f"teacher_t{x.shape[1]}_fwd")
            return prefix(x, *args)

        def timed_q4(*args, **kwargs):
            self.split("q4_loss")
            return q4(*args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(bridge, "_prefix", timed_prefix))
            stack.enter_context(patch.object(bridge, "q4", timed_q4))
            stack.enter_context(bridge.student.register_forward_pre_hook(lambda *_: self.split("student_fwd")))
            stack.enter_context(bridge.student.register_forward_hook(lambda *_: self.split("loss_setup")))
            stack.enter_context(bridge.writer_aux.register_forward_pre_hook(lambda *_: self.split("g54_writer_aux")))
            writer_loss = bridge._writer_loss

            def timed_writer(*args, **kwargs):
                result = writer_loss(*args, **kwargs)
                self.split("self_kd")
                return result

            stack.enter_context(patch.object(bridge, "_writer_loss", timed_writer))
            yield

    def result(self):
        return {key: dict(ms=event.elapsed_time(stop), peak_vram_gib=self.memory[key] / 2**30)
                for (key, event), (_, stop) in zip(self.events, self.events[1:])}


def _loss_metrics(out):
    return torch.stack((out.loss, out.endpoints.mask_kl.mean(), out.endpoints.occ_bce.mean(),
                        out.hard_loss, out.writer_aux_loss)).detach().float()


def _metrics(out, norm):
    return torch.cat((_loss_metrics(out), norm.detach().float().reshape(1)))


def _training_values(row):
    return torch.stack([row[key] for key in _FIELDS])


_FIELDS = ("loss", "mask_kd", "occ_kd", "q4_loss", "writer_aux", "grad_norm")


def _values(tensor):
    values = tensor.tolist()
    if not all(map(math.isfinite, values)) or values[-1] <= 0:
        raise RuntimeError(f"invalid training metrics {values}")
    return dict(zip(_FIELDS, values, strict=True))


def _match_pointwise_grad_strides(raw):
    # cuDNN may return (C,1,C,C) for a vanilla (C,1,1,1) kernel.
    # Only the singleton axes differ. Keep the original weights, buckets
    # and gradient storage, and let DDP report any real layout mismatch.
    for p in raw.parameters():
        if p.requires_grad and p.ndim == 4 and p.shape[2:] == (1, 1):
            def match(grad, stride=p.stride()):
                if grad.stride() != stride and grad.stride()[:2] == stride[:2]:
                    return grad.as_strided(grad.shape, stride)
                return grad
            p.register_hook(match)


def _student_binding(path):
    if not isinstance(path, (str, Path)) or not str(path).strip() or not Path(path).is_file():
        raise RuntimeError("trained benchmark requires an existing student_ckpt")
    path = Path(path).resolve()
    digest = _sha(path)
    if path == _S2_STUDENT.resolve() and digest != _S2_STUDENT_SHA256:
        raise RuntimeError("unexpected S2 student_ckpt_sha256")
    return dict(student_ckpt=str(path), student_ckpt_sha256=digest)


def _check_student(row, binding=None, *, require_s2=False):
    # Hash once per validation, then require that exact file and digest on
    # every nested row. Never use another row's unverified SHA as the pin.
    if binding is None:
        binding = _student_binding(row.get("student_ckpt"))
    digest = row.get("student_ckpt_sha256")
    if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            or row.get("student_ckpt") != binding["student_ckpt"] or digest != binding["student_ckpt_sha256"]):
        raise RuntimeError("inconsistent student_ckpt or student_ckpt_sha256")
    # Custom runs may use other weights. Certification pins the contents at any path.
    if require_s2 and digest != _S2_STUDENT_SHA256:
        raise RuntimeError("unexpected S2 student_ckpt_sha256")
    return binding


def _load_student(raw, student_ckpt):
    if student_ckpt is not None:
        path = Path(student_ckpt)
        before = path.stat()
        binding = _student_binding(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        raw.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
        after = path.stat()
        if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
            raise RuntimeError("student_ckpt changed while loading")
        raw._g65_student_binding = binding
    return raw


def _loaded_student(bridge):
    return getattr(_raw(bridge.student), "_g65_student_binding",
                   dict(student_ckpt=None, student_ckpt_sha256=None))


def _make(teacher, size, mode, distributed, *, student_ckpt=None, **options):
    torch.manual_seed(_SEED)
    device = next(teacher.parameters()).device
    if mode == "g62":
        student = None
        if distributed or student_ckpt is not None:
            from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54
            raw = _load_student(g54.build_student(device, size=size, t_len=16).train(), student_ckpt)
            student = raw
            if distributed:
                student = DDP(raw, device_ids=[device.index], bucket_cap_mb=25, static_graph=True)
                _match_pointwise_grad_strides(raw)
        return g62.build_pr2i_realsoup_stage3_bridge(teacher, student, size=size, fast=True)
    with g65_ddp_stream(device) if distributed and device.type == "cuda" else nullcontext():
        student = None
        if distributed or student_ckpt is not None:
            student = _load_student(_student(device, size), student_ckpt)
        if distributed:
            raw = prepare_g65_student_for_ddp(student)
            student = DDP(raw, device_ids=[device.index], bucket_cap_mb=25, static_graph=True)
        return build_g65_stage3_train_accel_bridge(teacher, student, size=size, teacher_mode=mode, **options)


def _backward(bridge, out, loss_scale=1.):
    # Both eager training and static graph capture use this backward path.
    with bridge._count_stairs() if isinstance(bridge, Stage3TrainAccelBridge) else nullcontext():
        (out.loss if loss_scale == 1. else out.loss * loss_scale).backward()
        if out.loss.is_cuda:
            g63a._providers().g29.finalize_g29_qm_grads(_raw(bridge.student))


class _Offload:
    """Bounded saved-tensor copies for the separately labelled G62 OOM retry.

    No change to model math, batch, or loss normalizations. Avoid offloading
    views, parameters and small tensors. Pinned copies use the caller stream.
    """
    def __init__(self, gib):
        self.budget = gib * 2**30
        self.used = 0

    def pack(self, x):
        if (x.is_cuda and not x.is_leaf and x.nbytes >= 128 * 2**20 and x._base is None
                and x.nbytes <= self.budget - self.used and x.is_contiguous()):
            host = torch.empty_like(x, device="cpu", pin_memory=True)
            host.copy_(x.detach(), non_blocking=True)
            self.used += x.nbytes
            return x.device, host
        return x.detach()

    @staticmethod
    def unpack(item):
        if isinstance(item, tuple):
            device, host = item
            return host.to(device, non_blocking=True)
        return item


def _grad_norm(bridge):
    return torch.nn.utils.get_total_norm([p.grad for p in bridge.trainable.parameters() if p.grad is not None])


_benchmark_objective = g62._bind(g62.CausalEndpointStage3Bridge.__call__, endpoint_kd_loss=_endpoint_kd)


def _train_step(bridge, opt, batch, profile=None, reference=None, *, zero_grad=True,
                step_optimizer=True, loss_scale=1.):
    frames, prompt, truth = batch[:3]
    options = batch.options() if isinstance(batch, _TrainBatch) else {}
    if profile:
        profile.split("prepare")
    g65 = isinstance(bridge, Stage3TrainAccelBridge)
    if zero_grad:
        if g65:
            bridge.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)
    # Keep the benchmark's G62 model stack, but compare gradients under
    # the same v5 objective. The legacy full-frame KL has different gradients.
    forward = bridge._forward if g65 else partial(_benchmark_objective, bridge)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=frames.is_cuda):
        out = forward(frames, prompt, target_masks=truth, **options)
    if profile:
        profile.split("student_bwd")
    _backward(bridge, out, loss_scale)
    if reference is not None or not step_optimizer:
        norm = _grad_norm(bridge)
        if g65 and not step_optimizer:
            bridge._record_veto(bridge._pending_metrics, norm)
        if reference is not None:
            parity = _step1(bridge, out, norm, reference)
    if profile:
        profile.split("optimizer")
    if step_optimizer:
        norm = torch.nn.utils.clip_grad_norm_(bridge.trainable.parameters(), 1.)
        if g65:
            bridge._commit(opt, bridge._pending_metrics, norm, hard_only=bridge._pending_hard_only)
        else:
            opt.step()  # Frozen G62 benchmark arm.
    if profile:
        profile.split("end")
    return out, norm, parity if reference is not None else None


def _breaks():
    from torch._dynamo.utils import counters, graph_break_reasons
    return (len(graph_break_reasons), sum(counters["graph_break"].values()), counters["stats"]["unique_graphs"])


def _check_graphs(start):
    a, b, c = (v - old for v, old in zip(_breaks(), start))
    if a or b:
        raise RuntimeError(f"graph breaks detected {a}, {b}")
    return dict(graph_breaks=max(a, b), unique_graphs=c)


def _pgscand():
    fields = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    return int(fields["pgscan_kswapd"]) + int(fields["pgscan_direct"])


def _measure(teacher, size, mbs, mode, warmup, iters, profile=False, reference=None, offload=0,
             distributed=False, hard_gt_only=False, student_ckpt=None):
    """Startup includes lease setup and warmup up to the first synchronized timed step."""
    if profile and mode != "g62":
        raise ValueError("profile the vanilla arm only")
    startup = time.perf_counter()
    gc.collect()
    torch.cuda.empty_cache()
    times, samples, rows, peaks = [], [], [], []
    allocated, reserved = [], []
    before = _breaks()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    with _make(teacher, size, mode, distributed, student_ckpt=student_ckpt, hard_gt_only=hard_gt_only) as bridge:
        binding = _loaded_student(bridge)
        if mode == "g62":
            # The comparison bridge has no per-lease staircase telemetry.
            # Measure its dispatch counters over the entire run, including backward.
            counters = g63a._providers().g29.G29_STATS
            initial = {k: counters[k] for k in _STAIR_STATS}
            opt = torch.optim.AdamW(bridge.trainable.parameters(), lr=1e-4, foreach=True)
        else:
            opt = bridge.make_optimizer()
        for i in range(warmup + iters):
            batch = g62.procedural_batch(mbs, size, 2, seed=_SEED+i+1000*rank, device="cuda")
            timer = _Profile() if profile and i >= warmup else None
            copy = _Offload(offload)
            hooks = torch.autograd.graph.saved_tensors_hooks(copy.pack, copy.unpack) if offload else nullcontext()
            with (timer.instrument(bridge) if timer else nullcontext()), hooks:
                if distributed:
                    dist.barrier()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                if i == warmup:
                    startup_s = time.perf_counter() - startup
                    initial_scans = _pgscand()
                start = time.perf_counter()
                ref = reference if i == 0 else None
                if mode == "g62":
                    out, norm, check = _train_step(bridge, opt, batch, timer, ref)
                    metrics = _metrics(out, norm)
                    del out, norm
                elif ref is not None:
                    metrics, check = bridge._update(opt, batch, ref)
                else:
                    values = bridge.train_step(*batch[:2], target_masks=batch[2], optimizer=opt)
                    metrics, check = _training_values(values), None
                if i == 0:
                    parity = check
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                if i == warmup + iters - 1:
                    pgscand_delta = _pgscand() - initial_scans
            if i >= warmup:
                times.append(elapsed)
                if timer:
                    samples.append(timer.result())
                peaks.append(max(timer.memory.values()) / 2**30 if timer else torch.cuda.max_memory_allocated() / 2**30)
            allocated.append(torch.cuda.max_memory_allocated() / 2**30)
            reserved.append(torch.cuda.max_memory_reserved() / 2**30)
            rows.append(_values(metrics))
            del metrics, batch
        stats = dict(getattr(bridge, "stats", {}))
        if mode == "g62":
            stats.update({k: counters[k] - initial[k] for k in _STAIR_STATS})
        else:
            stats.update(bridge.staircase_stats())
        _check_staircase(stats)
        chunks = mbs // math.gcd(mbs, _teacher_cap(size, mbs))
        eager = _DDP_WARMUP if distributed else _SINGLE_WARMUP
        if mode != "g62" and (stats.get("replays", 0) != (0 if hard_gt_only else (warmup + iters) * chunks)
                              or stats.get("captures", 0) != int(not hard_gt_only)
                              or stats.get("train_captures") != 1
                              or stats.get("train_replays") != warmup + iters - eager):
            raise RuntimeError(f"unexpected CUDA graph replay counts {stats}")
        opt.zero_grad(set_to_none=True)
        sync = _sync_max_abs(bridge) if distributed else None
    ranks = None
    graphs = _check_graphs(before)
    if distributed:
        ranks = _gather(dict(**binding, startup_s=startup_s, pgscand_delta=pgscand_delta,
                             rank=rank, step_ms=times, sync_max_abs=sync, peak_vram_gib=max(allocated), engines=stats,
                             compiled_regions=list(getattr(bridge, "compiled_regions", ())),
                             accelerated=getattr(bridge, "accelerated", False), parity=parity, **graphs))
        for row in ranks:
            _check_student(row, binding)
        startup_s = max(r["startup_s"] for r in ranks)
        pgscand_delta = sum(r["pgscand_delta"] for r in ranks)
        times = [max(pair) for pair in zip(*(r["step_ms"] for r in ranks), strict=True)]
        allocated.extend(r["peak_vram_gib"] for r in ranks)
    median = statistics.median(times)
    result = dict(mode=mode, hw=size, mbs=mbs, frames=16, objects=2, warmup=warmup, iters=iters,
                  **binding, startup_s=startup_s, pgscand_delta=pgscand_delta,
                  world_size=world, ranks=ranks, step_ms=times, ms_per_step=median, clips_per_s=1000*world*mbs/median,
                  peak_vram_gib=max(peaks + allocated), peak_reserved_gib=max(reserved),
                  timed_allocated_gib=peaks, optimizer="AdamW", fused=opt.defaults["fused"] is True,
                  metrics=rows, engines=stats, parity=parity, offload_gib=copy.used/2**30, **graphs)
    if profile:
        result["samples"] = samples
        result["stages"] = {
            key: dict(ms=statistics.median(row[key]["ms"] for row in samples),
                      peak_vram_gib=max(row[key]["peak_vram_gib"] for row in samples))
            for key in samples[0]}
    if result["peak_vram_gib"] >= 256:
        raise RuntimeError("training peak exceeded 256 GiB")
    return result


def _step1(bridge, out, norm, reference):
    """Compare all unscaled student gradients by name, including absent grads."""
    params = dict(_raw(bridge.student).named_parameters())
    values = _values(_metrics(out, norm))
    sig = {k: tuple(p.shape) if p.grad is not None else None for k, p in params.items()}
    if not reference:
        reference.update({k: getattr(out, k).detach().cpu() for k in _LOGITS})
        reference.update(signature=sig, grads={k: p.grad.detach().cpu() for k, p in params.items()
                                              if p.grad is not None}, values=values)
        return dict(metrics=values, gradient_tensors=len(reference["grads"]))
    if sig != reference["signature"]:
        raise RuntimeError("step-1 student gradient coverage changed")
    terms = []
    for name, cpu in reference["grads"].items():
        grad = params[name].grad.detach().flatten().float()
        base = cpu.to(grad.device).flatten().float()
        terms.append(torch.stack((base @ grad, base @ base, grad @ grad)))
    dot, left, right = torch.stack(terms).double().sum(0).tolist()
    cosine = dot / math.sqrt(left * right)
    delta = {k: abs(v - reference["values"][k]) for k, v in values.items()}
    logits = {}
    for k in _LOGITS:
        x, y = getattr(out, k).detach(), reference[k]
        diff = x - y.to(x.device)
        logits[k] = dict(max_abs=diff.abs().amax().item(), mean_abs=diff.abs().mean().item(),
                         rmse=diff.square().mean().sqrt().item())
    return dict(metrics=values, abs_delta=delta, student_gradient_cosine=cosine, **logits,
                gradient_tensors=len(terms), student_grad_norm=math.sqrt(right),
                reference_student_grad_norm=math.sqrt(left))


def _causal(bridge, batch):
    """Embed the clip in a longer video. Perturb and differentiate its suffix.

    The bridge contract is T=16. The t=15 test exercises the input window
    boundary while t=7 also probes isolation *within* the training window.
    """
    frames, prompt, truth = batch[:3]
    options = batch.options() if isinstance(batch, _TrainBatch) else {}
    x = torch.cat((frames, frames[:, :8]), 1).requires_grad_()
    gt = torch.cat((truth, truth[:, :8]), 1)

    def run(video, labels, i):
        n = (i+1)*8
        with torch.random.fork_rng(devices=[frames.device]), torch.autocast("cuda", dtype=torch.bfloat16):
            out = bridge(video[:, :16].contiguous(), prompt, target_masks=labels[:, :16].contiguous(), **options)
        values = (out.mask_logits[:, n-1], out.occ_logits[:, n-1],
                  out.teacher_mask_logits[:, i], out.teacher_occ_logits[:, i],
                  out.endpoints.mask_kl[i], out.endpoints.occ_bce[i],
                  *(out.writer_aux[k][:, n-1] for k in ("admit_logit", "writer_fg_frame", "writer_tok")))
        signal = sum(values[j].float().sum() for j in (0, 1, 4, 5, 6))
        return [v.detach() for v in values], signal

    result = {}
    for i, n in enumerate((8, 16)):
        ref, signal = run(x, gt, i)
        with bridge._count_stairs():
            grad, = torch.autograd.grad(signal, x)
        changed, labels = x.detach().clone(), gt.clone()
        changed[:, n:].neg_()
        labels[:, n:] = ~labels[:, n:]
        got, _ = run(changed.requires_grad_(), labels, i)
        forward = torch.stack([(a.float()-b.float()).abs().amax() for a, b in zip(ref, got, strict=True)])
        diff, suffix, active = torch.stack((forward.max(), grad[:, n:].abs().max(),
                                            grad[:, n-1].abs().max())).tolist()
        if diff != 0 or suffix != 0 or not 0 < active < math.inf:
            raise RuntimeError(f"causality failed at t={n-1} {diff=} {suffix=} {active=}")
        result[f"t{n-1}"] = dict(future_frame_max_abs=diff, future_frame_grad_max_abs=suffix,
                                 endpoint_grad_max_abs=active, changed_frames=24-n)
        del got, grad, ref, signal, _
    return result


def _sync_max_abs(bridge):
    """Compare both parameter sets without assuming contiguous NCHW strides."""
    flat = torch.cat([p.detach().reshape(-1) for p in bridge.trainable.parameters()])
    expected = flat.clone()
    dist.broadcast(expected, src=0)
    delta = (expected - flat).abs().amax().item()
    if delta != 0.:
        raise RuntimeError(f"DDP replicas diverged by {delta}")
    return delta


def _gradients(bridge):
    return {n: p.grad.detach().clone() for n, p in bridge.trainable.named_parameters() if p.grad is not None}


def _gradient_cosines(bridge, reference):
    live = {n: p.grad.detach() for n, p in bridge.trainable.named_parameters() if p.grad is not None}
    if reference.keys() != live.keys():
        raise RuntimeError("gradient coverage changed")
    result = {}
    for component in ("student", "writer_aux"):
        terms = []
        for name, grad in live.items():
            if name.startswith(component + "."):
                x, y = reference[name].flatten().double(), grad.flatten().double()
                terms.append(torch.stack((x @ y, x @ x, y @ y)))
        dot, left, right = torch.stack(terms).double().sum(0).tolist()
        result[component + "_gradient_cosine"] = dot / math.sqrt(left * right)
    return result


def _accumulation_parity(bridge, opt, device, rank):
    # Interchange the two clips across ranks for the second microbatch.
    # This keeps every global gate denominator identical on both passes.
    micro = [g62.procedural_batch(1, 512, 2, seed=_SEED + (rank ^ i), device=device) for i in range(2)]
    full = [torch.cat(xs) for xs in zip(*micro, strict=True)]
    ref = bridge.train_step(*full[:2], target_masks=full[2], optimizer=opt, step_optimizer=False)
    grads = _gradients(bridge)
    with bridge.student.no_sync():
        a = bridge.train_step(*micro[0][:2], target_masks=micro[0][2], optimizer=opt,
                              step_optimizer=False, loss_scale=.5)
    b = bridge.train_step(*micro[1][:2], target_masks=micro[1][2], optimizer=opt,
                          zero_grad=False, loss_scale=.5)
    # The optimizer clips the accumulated gradients by one common factor.
    # Compare direction by component and total magnitude before clipping.
    result = dict(grad_accum=2, microbatch=1, reference_mbs=2,
                  loss_abs_delta=abs(((a["loss"] + b["loss"]) / 2 - ref["loss"]).item()),
                  grad_norm_relative_error=abs((b["grad_norm"] / ref["grad_norm"]).item() - 1.))
    result.update(_gradient_cosines(bridge, grads))
    _check_accumulation(result)
    return result


def _check_accumulation(result):
    if (result["reference_mbs"] != 2 or result["microbatch"] != 1 or result["grad_accum"] != 2
            or not 0 <= result["loss_abs_delta"] <= .02 or not 0 <= result["grad_norm_relative_error"] <= .02
            or not all(_MIN_COSINE <= result[k + "_gradient_cosine"] <= 1.00001 for k in ("student", "writer_aux"))):
        raise RuntimeError(f"accumulation mismatch {result}")


def _check_replay(result):
    if (not 0 <= result["loss_abs_delta"] <= .01
            or not all(_MIN_COSINE <= result[k + "_gradient_cosine"] <= 1.00001 for k in ("student", "writer_aux"))):
        raise RuntimeError(f"DDP replay mismatch {result}")


def _smoke(teacher, mode, *, steps=None, size=512, distributed=False, static_graph=True, student_ckpt=None):
    if steps is None:
        steps = _DDP_WARMUP + 3 if distributed and static_graph else 4
    torch._dynamo.reset()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    device = next(teacher.parameters()).device
    torch.manual_seed(_SEED)
    with g65_ddp_stream(device) if distributed and static_graph else nullcontext():
        raw = _load_student(_student(device, size), student_ckpt)
        student = (DDP(prepare_g65_student_for_ddp(raw), device_ids=[device.index],
                       bucket_cap_mb=25, static_graph=static_graph) if distributed else raw)
        lease = install_g65_stage3_train_accel(teacher, student, teacher_mode=mode)
    accum = 2 if distributed and not static_graph else 1
    rows = []
    before = _breaks()
    torch.cuda.reset_peak_memory_stats()
    with lease as bridge, torch.cuda.stream(lease._train_stream):
        if not bridge.accelerated:
            raise RuntimeError("expected SM103 acceleration")
        opt = bridge.make_optimizer()
        parity = _accumulation_parity(bridge, opt, device, rank) if accum > 1 else None
        replay = None
        fallback = False
        for i in range(steps):
            for j in range(accum):
                seed = _SEED + (i * accum + j) * world + rank
                change = distributed and static_graph and i == steps - 1 and i >= _DDP_WARMUP + 2
                batch = g62.procedural_batch(1 + rank if change else 1, size, 2,
                                              device=device, seed=seed, occlusions=True)
                if distributed:
                    last = j + 1 == accum
                    # Compare a real replay with an eager backward at the same
                    # weights on a fresh, rank-specific batch. Do not step twice.
                    check_replay = static_graph and i == steps - 2 and i > _DDP_WARMUP
                    if check_replay:
                        with torch.random.fork_rng(devices=[device]):
                            ref, _, _ = _train_step(bridge, opt, batch, step_optimizer=False)
                            ref_loss = ref.loss.detach()
                            del ref
                            grads = _gradients(bridge)
                        count = bridge.stats["train_replays"]
                    with nullcontext() if last else student.no_sync():
                        values = bridge.train_step(*batch[:2], target_masks=batch[2], optimizer=opt,
                                                   zero_grad=j == 0, step_optimizer=last, loss_scale=1. / accum)
                    metrics = _training_values(values)
                    if change:
                        fallback = bridge._training_plan is None and bridge._warm == 1
                        if not fallback:
                            raise RuntimeError("rank-local shape change did not restart DDP warmup")
                    if check_replay:
                        if bridge.stats["train_replays"] != count + 1:
                            raise RuntimeError("missing NCCL graph replay")
                        replay = dict(loss_abs_delta=(ref_loss - values["loss"]).abs().item(),
                                      **_gradient_cosines(bridge, grads))
                        _check_replay(replay)
                        del grads
                else:
                    out, norm, _ = _train_step(bridge, opt, batch)
                    metrics = _metrics(out, norm)
                    del out
                rows.append(_values(metrics))
        opt.zero_grad(set_to_none=True)
        _check_staircase(bridge.stats)
        result = dict(rank=rank, world_size=world, gpu=torch.cuda.get_device_name(device), hw=size,
                      compiled_regions=list(bridge.compiled_regions),
                      accelerated=bridge.accelerated, frames=16, grad_accum=accum, steps=steps,
                      **_loaded_student(bridge),
                      metrics=rows, engines=dict(bridge.stats), mode=mode, gpu_index=1,
                      peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
        if distributed:
            if student.static_graph != static_graph or bridge.writer_aux.static_graph != static_graph:
                raise RuntimeError("mismatched reducers")
            result.update(static_graph=static_graph, writer_static_graph=bridge.writer_aux.static_graph,
                          sync_max_abs=_sync_max_abs(bridge), accumulation_parity=parity, replay_parity=replay,
                          shape_change_fallback=fallback,
                          no_sync_steps=steps * (accum - 1), hostname=socket.gethostname(),
                          address=_HOSTS[rank][1], backend=dist.get_backend(), optimize_ddp=torch._dynamo.config.optimize_ddp)
        else:
            result["causality"] = _causal(bridge, batch)
            result["engines"].update(bridge.staircase_stats())
            _check_staircase(result["engines"])
        result.update(_check_graphs(before))
        if not distributed and result["unique_graphs"] < len(_REGIONS):
            raise RuntimeError("incomplete regional capture")
    if not distributed:
        clean = bridge.export_clean_student()
        certify = g62._bind(g63b._certify_export, _WORK=_WORK)
        result["export"] = certify(raw, clean, batch.frames, batch.prompt)
    return result


def _gpu1():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("G65 requires the guarded GPU1 environment")
    device, name = g62._gb300()
    if "GB300" not in name or torch.cuda.device_count() != 1:
        raise RuntimeError("expected one visible GB300")
    return device, name


@contextmanager
def _reducer_audit():
    """Count C++ reducer diagnostics on fd 2 and retain the complete stderr log."""
    counts = {}
    with tempfile.TemporaryFile(dir=_WORK) as log:
        sys.stderr.flush()
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            yield counts
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            log.seek(0)
            lines = log.read().decode(errors="replace")
            sys.stderr.write(lines)
            counts["reducer_warnings"] = sum("reducer.cpp:337" in line or "Grad strides do not match" in line
                                             for line in lines.splitlines())
    if counts["reducer_warnings"]:
        raise RuntimeError("DDP gradient stride mismatch")


def _gather(value):
    rows = [None, None]
    dist.all_gather_object(rows, value)
    return rows


def _ddp(rank, port, warmup, iters, *, hard_gt_only=False, student_ckpt=_S2_STUDENT):
    """Run one guarded NCCL worker on each member of the GB300 pair."""
    from datetime import timedelta
    warmup = max(warmup, _DDP_WARMUP + 1)
    device, _ = _gpu1()
    host, address = _HOSTS[rank]
    if socket.gethostname() != host:
        raise RuntimeError(f"rank {rank} requires {host}")
    with socket.socket() as check:
        check.bind((address, 0))
    hashes = files_sha256(student_ckpt)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=device,
                            init_method=f"tcp://{_HOSTS[0][1]}:{port}", timeout=timedelta(minutes=20))
    try:
        if any(h != hashes for h in _gather(hashes)):
            raise RuntimeError("DDP sources differ")
        teacher = g62.load_pr2i_frozen_soup_teacher(SOUP7, device)
        if hard_gt_only:
            return _hard_benchmark(teacher, warmup, iters, distributed=True, student_ckpt=student_ckpt)
        smoke = {}
        for static, key in ((True, "static"), (False, "accumulation")):
            with _reducer_audit() as audit:
                row = _smoke(teacher, "bf16_exact", distributed=True, static_graph=static, student_ckpt=student_ckpt)
            row.update(audit)
            smoke[key] = _gather(row)
            print(key, json.dumps(row, allow_nan=False), flush=True)
        cases = {}
        for size, mbs in _CASES:
            key = f"{size}:16_mbs{mbs}"
            with _reducer_audit() as audit:
                cases[key] = _bench_case(teacher, size, mbs, warmup, iters, distributed=True, student_ckpt=student_ckpt)
            cases[key]["reducer_warnings"] = sum(_gather(audit["reducer_warnings"]))
            (_WORK / f"ddp_progress_{rank}.json").write_text(json.dumps(cases, allow_nan=False))
        if any(h != hashes for h in _gather(files_sha256(student_ckpt))):
            raise RuntimeError("DDP sources changed")
        warnings = sum(r["reducer_warnings"] for ranks in smoke.values() for r in ranks)
        warnings += sum(case["reducer_warnings"] for case in cases.values())
        data = dict(student_ckpt=str(Path(student_ckpt).resolve()), student_ckpt_sha256=hashes["student_ckpt"],
                    backend=dist.get_backend(), world_size=2, hw=512, frames=16,
                    compiled_regions=list(_DDP_REGIONS), checkpoint_large_blocks="auto",
                    ranks=smoke["static"], accumulation_ranks=smoke["accumulation"], reducer_warnings=warnings,
                    warmup=warmup, iters=iters, cases=cases, max_mbs=_rollup(cases),
                    target_speedup=_DDP_TARGET, min_gradient_cosine=_MIN_COSINE,
                    min_speedup=min(c["summary"][m]["speedup"] for c in cases.values() for m in _MODES),
                    paired_statistic="Median of per-step max rank times, mean of both orders. MBS per rank.")
        if rank == 0:
            _validate_cases(data, 2, require_s2=False)
            _save_section("ddp", data, hashes)
    finally:
        dist.destroy_process_group()


def files_sha256(student_ckpt=_S2_STUDENT):
    _verify()
    hashes = g63b.files_sha256(SOUP7)
    hashes["student_ckpt"] = _student_binding(student_ckpt)["student_ckpt_sha256"]
    hashes["g63b"] = hashes.pop("module")
    hashes["g63b_tests"] = hashes.pop("tests")
    if hashes["soup7"] != g63a._SOUP:
        raise RuntimeError("unexpected Soup7 checkpoint digest")
    paths = dict(module=_MODULE, tests=_TESTS, g61=Path(g61.__file__), g63a=Path(g63a.__file__),
                 g58=Path(g61.g58.__file__), g60=Path(g61.g60.__file__),
                 **g63a._PROVIDERS)
    g51 = g62.g57._providers()[0]
    for key in ("g24", "g26a", "g26b", "g30", "g35", "g36", "g37", "g42", "g45"):
        paths[key] = Path(getattr(g51.g46, key).__file__)
    for key, pattern in (("g28a", "g28_flagship_v3_compat*"), ("g29_trunk", "g29_400m*"),
                         ("g25b", "g25_1024_anchorcv*"), ("g31", "g31_pr2b*"), ("g32", "g32_pr2b*")):
        paths[key], = _MODULE.parent.glob(pattern + ".py")
    paths["alf_module"] = _MODULE.parents[1] / "alf_128m/alf_module.py"
    hashes.update({key: _sha(path) for key, path in paths.items()})
    return hashes


def _save_section(name, result, hashes):
    path = result["student_ckpt"]
    if hashes != files_sha256(path) or g61._source() != _SIM / "src":
        raise RuntimeError("requires unchanged inputs in sim_live_walnut_pr2j_v7")
    binding = dict(student_ckpt=path, student_ckpt_sha256=hashes["student_ckpt"])
    _check_student(result, binding)
    report = dict(**binding, wave=_WAVE, version=_VERSION, stale_sections=[], commit=_COMMIT,
                  source=str(g61._source()), files_sha256=hashes, checkpoint=str(SOUP7),
                  torch=torch.__version__, triton=triton.__version__, seed=_SEED,
                  kd_frames=[7, 15], teacher_prefixes=[8, 16], hard_frames=list(range(1, 16)),
                  writer_aux_weight=g62.WRITER_WEIGHT, occ_kd_weight=g62.OCC_WEIGHT)
    if BENCH_JSON.exists():
        previous = json.loads(BENCH_JSON.read_text())
        if all(previous.get(k) == v for k, v in report.items()):
            report.update(previous)
    report[name] = result
    if "bench" in report and "ddp" in report:
        report["bench"]["speedups"] = _speedups(report)
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("tests must be newer than module")
    with tempfile.NamedTemporaryFile(dir=_WORK, mode="w", delete=False) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(BENCH_JSON)
    return report


def _summary(table):
    same = {}
    for mode in ("g62", *_MODES):
        pairs = [table[order][mode] for order in ("forward", "reverse")]
        ms = statistics.fmean(r["ms_per_step"] for r in pairs)
        same[mode] = dict(ms_per_step=ms, clips_per_s=1000 * pairs[0].get("world_size", 1) * pairs[0]["mbs"] / ms,
                          peak_vram_gib=max(r["peak_vram_gib"] for r in pairs))
        same[mode]["speedup"] = same["g62"]["ms_per_step"] / ms
    return same


def _rollup(tables):
    results = {}
    for size in (512, 1024):
        rows = [v for v in tables.values() if v["hw"] == size]
        if not rows:
            continue
        by_mode = {}
        for mode in ("g62", *_MODES):
            fits = [r for r in rows if mode != "g62" or not (r.get("vanilla_oom") or r.get("comparison_baseline") == "g62_saved_tensor_offload")]
            if not fits:
                continue
            largest = max(fits, key=lambda r: r["mbs"])
            best = max(fits, key=lambda r: r["summary"][mode]["clips_per_s"])
            by_mode[mode] = dict(mbs=largest["mbs"], **largest["summary"][mode],
                                 best_clips_per_s=best["summary"][mode]["clips_per_s"], best_mbs=best["mbs"])
            if "g62" in by_mode:
                ratio = by_mode[mode]["clips_per_s"] / by_mode["g62"]["clips_per_s"]
                by_mode[mode].update(speedup=ratio, native_speedup=ratio, baseline_mbs=by_mode["g62"]["mbs"])
                if mode != "g62":
                    by_mode[mode]["meets_native_1_4x"] = ratio >= 1.4
            else:
                by_mode[mode].update(speedup=None, native_speedup=None, meets_native_1_4x=None)
        results[str(size)] = by_mode
    return results


def _bench_case(teacher, size, mbs, warmup, iters, *, distributed=False, student_ckpt=_S2_STUDENT):
    measure = partial(_measure, teacher, size, mbs, student_ckpt=student_ckpt)
    result = dict(hw=size, frames=16, mbs=mbs, objects=2)
    # Avoid a rank-local allocation failure while its peer is in a collective.
    # Native G62 at 1024x4 exceeds one GB300. Only the single-GPU arm
    # attempts it and records the actual allocator failure before retrying.
    offload = 32 if distributed and (size, mbs) == (1024, 4) else 0
    if not distributed:
        try:
            result["profile"] = measure("g62", warmup, iters, profile=True)
        except torch.cuda.OutOfMemoryError as exc:
            result["vanilla_oom"] = dict(error=str(exc), peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
            offload = 32
        if offload:
            result["profile"] = measure("g62", warmup, iters, profile=True, offload=offload)
    result["comparison_baseline"] = "g62_saved_tensor_offload" if offload else "g62"
    modes = ("g62", *_MODES)
    for order, variants in (("forward", modes), ("reverse", modes[::-1])):
        arms = result[order] = {}
        reference = {} if order == "forward" else None
        for mode in variants:
            row = measure(mode, warmup, iters, reference=reference,
                          offload=offload if mode == "g62" else 0, distributed=distributed)
            arms[mode] = row
            print(size, mbs, order, mode, row["ms_per_step"], row["peak_vram_gib"], row["parity"], flush=True)
        for row in arms.values():
            row["speedup"] = arms["g62"]["ms_per_step"] / row["ms_per_step"]
    result["summary"] = _summary(result)
    for mode in _MODES:
        summary = result["summary"][mode]
        summary["native_speedup"] = None if offload else summary["speedup"]
        summary["meets_native_1_4x"] = None if offload else summary["speedup"] >= 1.4
    return result


def _gate_parity(row):
    if not _MIN_COSINE <= row["student_gradient_cosine"] <= 1.00001:
        raise RuntimeError(f"gradient mismatch {row}")
    for name, delta in row["abs_delta"].items():
        if (not 0 <= delta < math.inf or not math.isfinite(row["metrics"][name])
                or delta > .01 + .02 * abs(row["metrics"][name])):
            raise RuntimeError(f"step-1 {name} mismatch {row}")
    if set(row["abs_delta"]) != set(_FIELDS) or row["gradient_tensors"] <= 0:
        raise RuntimeError("incomplete step-1 metrics")
    for name in _LOGITS:
        diff = row[name]
        if (not 0 <= diff["mean_abs"] <= diff["rmse"] + 1e-6
                or not 0 <= diff["rmse"] <= min(.5, diff["max_abs"] + 1e-6)
                or not 0 <= diff["max_abs"] < math.inf):
            raise RuntimeError(f"step-1 {name} mismatch {diff}")


def _hard_benchmark(teacher, warmup, iters, *, distributed=False, student_ckpt=_S2_STUDENT):
    """Report the Q4-only arm separately from the frozen G62 KD parity tables."""
    for size, mbs in _CASES:
        row = _measure(teacher, size, mbs, "bf16_exact", warmup, iters,
                       distributed=distributed, hard_gt_only=True, student_ckpt=student_ckpt)
        print("hard_gt_only", json.dumps(row, allow_nan=False), flush=True)


def benchmark(*, warmup=3, iters=_MIN_ITERS, hard_gt_only=False, student_ckpt=_S2_STUDENT):
    if warmup < 3 or iters < 1:
        raise ValueError("three warmups include graph recording, followed by at least one timed step")
    device, name = _gpu1()
    hashes = files_sha256(student_ckpt)
    teacher = g62.load_pr2i_frozen_soup_teacher(SOUP7, device)
    binding = dict(student_ckpt=str(Path(student_ckpt).resolve()), student_ckpt_sha256=hashes["student_ckpt"])
    tables = {}
    smoke = {}
    with torch._dynamo.config.patch(recompile_limit=64, optimize_ddp=True):
        if hard_gt_only:
            return _hard_benchmark(teacher, warmup, iters, student_ckpt=student_ckpt)
        for mode in _MODES:
            smoke[mode] = _smoke(teacher, mode, student_ckpt=student_ckpt)
            print("smoke", mode, smoke[mode], flush=True)
        for size, mbs in _CASES:
            key = f"{size}:16_mbs{mbs}"
            row = tables[key] = _bench_case(teacher, size, mbs, warmup, iters, student_ckpt=student_ckpt)
            partial = dict(**binding, files_sha256=hashes, warmup=warmup, iters=iters, cases=tables,
                           smoke=smoke, audit_sm103a=audit_sm103a())
            (_WORK / "bench_progress.json").write_text(json.dumps(partial, allow_nan=False))
            for mode in _MODES:
                _gate_parity(row["forward"][mode]["parity"])
    data = dict(**binding, gpu=name, gpu_index=1, device_capacity_gib=torch.cuda.get_device_properties(device).total_memory/2**30,
                warmup=warmup, iters=iters, smoke=smoke, cases=tables, max_mbs=_rollup(tables),
                capability=list(torch.cuda.get_device_capability(device)), cuda=torch.version.cuda,
                compile_scope=dict(backend="inductor", mode="default", dynamic=False, fullgraph=True,
                                   optimize_ddp=True, regions=list(_REGIONS)),
                optimizer=dict(name="AdamW", lr=1e-4, max_grad_norm=1., g62="foreach", g65="fused"),
                native_target_met_on_all_cases=all(
                    row["summary"][mode]["meets_native_1_4x"] is True for row in tables.values() for mode in _MODES),
                audit_sm103a=audit_sm103a(), allocation_policy=os.environ.get("PYTORCH_ALLOC_CONF"),
                batch_source="G62 procedural two-object clips, seed 5900 + step, real frozen Soup7",
                objective="G65 v5 band-balanced endpoint KD on both G62 and G65 model stacks",
                paired_statistic="Arithmetic mean of forward and reverse medians, synchronized wall clock",
                profile_statistic="CUDA event median and maximum allocated GiB by stage, separate run",
                memory_statistic="Max allocated GiB including graph capture. Reserved GiB also provided.",
                target_speedup=1.4, parity_gate=dict(min_student_gradient_cosine=_MIN_COSINE, atol=.01,
                                                        rtol=.02, max_teacher_logit_rmse=.5))
    _validate_cases(data, 1, require_s2=False)
    return _save_section("bench", data, hashes)


class _CaptureDispatch(torch.utils._python_dispatch.TorchDispatchMode):
    """Keep ATen dispatch visible during recording and reject device scalar reads.

    PyTorch 2.15 otherwise takes a synchronizing autograd fast path on this
    graph. No Python dispatch runs in the replayed training step.
    """

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default and args[0].is_cuda:
            raise RuntimeError("synchronous scalar read inside G65 graph")
        return func(*args, **(kwargs or {}))


class _StaticTrainStep:
    """Fixed-shape dense-mask path. Replay student and loss backward together.

    Capture after eager warmup. Gradients have dedicated graph
    addresses. AdamW remains outside the graph and consumes them once, with
    no accumulation across replays. Use one stream for each such lease.
    """

    def __init__(self, bridge, batch, targets):
        self.graph = torch.cuda.CUDAGraph()
        self.inputs = _TrainBatch(*(x.clone() if torch.is_tensor(x) else x for x in batch))
        self.targets = tuple(tuple(t.clone() for t in pair) for pair in targets)
        self.stream = torch.cuda.current_stream()
        self.plan = bridge._plan
        self.parameters = list(bridge.trainable.parameters())
        pool = self.plan.graph.pool() if self.plan is not None else None
        before = {k: bridge.stats[k] for k in _STAIR_STATS}
        with g61._kv_scope(), _capture_graph(self.graph, stream=self.stream, pool=pool):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = _Call(bridge, self.targets)(*self.inputs[:2], target_masks=self.inputs[2],
                                                  **self.inputs.options())
            with _CaptureDispatch():
                _backward(bridge, out)
            self.norm = torch.nn.utils.clip_grad_norm_(self.parameters, 1.)
            self.metrics = _metrics(out, self.norm)
        # Capture runs the Python dispatch counters once, but executes no
        # device work. Attribute these calls to each actual replay instead.
        self.stairs = {k: bridge.stats[k] - before[k] for k in _STAIR_STATS}
        bridge.stats.update(before)
        self.grads = [p.grad for p in self.parameters]

    def step(self, bridge, opt, batch, targets):
        if self.stream != torch.cuda.current_stream() or self.plan is not bridge._plan:
            raise RuntimeError("changed training stream or frozen teacher graph")
        for dst, src in zip(self.inputs, batch, strict=True):
            if torch.is_tensor(dst):
                dst.copy_(src)
        for fixed, new in zip(self.targets, targets, strict=True):
            for dst, src in zip(fixed, new, strict=True):
                dst.copy_(src)
        self.graph.replay()
        for k, value in self.stairs.items():
            bridge.stats[k] += value
        for p, grad in zip(self.parameters, self.grads, strict=True):
            p.grad = grad
        bridge._commit(opt, self.metrics, self.norm, hard_only=batch.hard_only(bridge))
        bridge.stats["train_replays"] += 1
        return self.metrics.clone()


def _static_update(bridge, opt, batch, plan):
    bridge.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if batch.hard_only(bridge):
            targets = ()
        else:
            x, p, objects, _ = batch.prepare(bridge)
            targets = bridge._targets(x, p, objects)
    if plan is None:
        plan = _StaticTrainStep(bridge, batch, targets)
        bridge.stats["train_captures"] += 1
    return plan, plan.step(bridge, opt, batch, targets)


def _pytest(*, cpu=False, student_ckpt=_S2_STUDENT):
    import subprocess

    hashes = files_sha256(student_ckpt)
    gpu = not cpu and os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    if gpu:
        _gpu1()
    args = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(_TESTS)]
    args.extend(["-k", "not test_nccl_veto_rank_one_only"])  # Separate two-host launch.
    result = subprocess.run(args, stdout=subprocess.PIPE, text=True,
                            env=dict(os.environ, G65_TEST_DEVICE="cuda" if gpu else "cpu"))
    print(result.stdout, flush=True)
    result.check_returncode()
    summary = result.stdout.strip().splitlines()[-1]
    if "passed" not in summary or gpu and "skipped" in summary:
        raise RuntimeError(summary)
    _save_section("pytest_gpu1" if gpu else "pytest_cpu",
                  dict(passed=True, summary=summary, args=args, student_ckpt=str(Path(student_ckpt).resolve()),
                       student_ckpt_sha256=hashes["student_ckpt"]), hashes)


def _speedups(report):
    """Same-MBS G62 ratios. The two device counts have independent baselines."""
    return {key: {mode: {label: report[section]["cases"][key]["summary"][mode]["speedup"]
                         for label, section in (("ddp_graphed", "ddp"), ("single_gpu_graphed", "bench"))}
                  for mode in _MODES} for key in report["bench"]["cases"]}


def _check_ddp_speed(case):
    for mode in _MODES:
        paired = case["summary"][mode]["speedup"]
        worst = min(case[order][mode]["speedup"] for order in ("forward", "reverse"))
        if paired < _DDP_TARGET or worst < 1.:
            raise RuntimeError(f"DDP speed gate failed for {case['hw']} mbs={case['mbs']} {mode}, "
                               f"paired {paired:.4f}x, slower order {worst:.4f}x")


def _check_staircase(engines):
    fallback = engines.get("stair_fallback")
    if type(fallback) is not int or fallback != 0:
        raise RuntimeError("missing or unexpected staircase fallback counter")


def _check_benchmark_row(row, binding=None, *, require_s2=True):
    _check_student(row, binding, require_s2=require_s2)
    _check_staircase(row.get("engines", {}))


def _check_pressure_and_startup(row):
    startup, scans = row.get("startup_s"), row.get("pgscand_delta")
    if type(startup) not in (int, float) or not 0 <= startup < 15.:
        raise RuntimeError("startup_s must be below 15 seconds")
    if type(scans) is not int or scans != 0:
        raise RuntimeError("pgscand_delta must be zero")


def _validate_cases(section, world, binding=None, *, require_s2=True):
    binding = _check_student(section, binding, require_s2=require_s2)
    check_row = partial(_check_benchmark_row, binding=binding, require_s2=require_s2)
    for row in section.get("smoke", {}).values():
        check_row(row)
    for key in ("ranks", "accumulation_ranks"):
        for row in section.get(key, ()):
            check_row(row)
    cases = section["cases"]
    warmup, iters = section["warmup"], section["iters"]
    eager = _DDP_WARMUP if world == 2 else _SINGLE_WARMUP
    if type(iters) is not int or iters < _MIN_ITERS:
        raise RuntimeError("certification requires at least 100 post-warmup iters")
    if (warmup <= eager or set(cases) != {f"{s}:16_mbs{b}" for s, b in _CASES}
            or section["max_mbs"] != _rollup(cases)):
        raise RuntimeError("incomplete timing matrix or invalid rollup")
    for size, mbs in _CASES:
        case = cases[f"{size}:16_mbs{mbs}"]
        if (case["hw"], case["frames"], case["mbs"], case["objects"]) != (size, 16, mbs, 2):
            raise RuntimeError("invalid case dimensions")
        offload = case["comparison_baseline"] == "g62_saved_tensor_offload"
        if world == 2 and case["reducer_warnings"]:
            raise RuntimeError("DDP reducer warnings")
        if world == 1:
            stages = {"teacher_t8_fwd", "teacher_t16_fwd", "student_fwd", "student_bwd",
                      "q4_loss", "g54_writer_aux", "self_kd", "optimizer"}
            profile = case["profile"]
            check_row(profile)
            _check_pressure_and_startup(profile)
            if (profile["mode"] != "g62" or profile["world_size"] != 1 or profile.get("ranks") is not None
                    or profile["warmup"] != warmup or profile["iters"] != iters or len(profile["step_ms"]) != iters
                    or not stages.issubset(profile["stages"]) or bool(case.get("vanilla_oom")) != offload):
                raise RuntimeError("invalid baseline profile")
        if case["comparison_baseline"] not in ("g62", "g62_saved_tensor_offload"):
            raise RuntimeError("unknown baseline")
        if any(case["summary"][m][k] != v for m, r in _summary(case).items() for k, v in r.items()):
            raise RuntimeError("paired summary mismatch")
        if world == 2:
            _check_ddp_speed(case)
        for order in ("forward", "reverse"):
            arms = case[order]
            if set(arms) != {"g62", *_MODES}:
                raise RuntimeError("unexpected benchmark arms")
            for mode in ("g62", *_MODES):
                arm = arms[mode]
                check_row(arm)
                _check_pressure_and_startup(arm)
                times = arm["step_ms"]
                ms = arm["ms_per_step"]
                if ((arm["mode"], arm["hw"], arm["frames"], arm["mbs"], arm["world_size"])
                        != (mode, size, 16, mbs, world) or arm["graph_breaks"]
                        or (world == 1 and arm.get("ranks") is not None)
                        or arm["warmup"] != warmup or arm["iters"] != iters
                        or len(times) != iters or not all(0 < t < math.inf for t in times)
                        or ms != statistics.median(times) or arm["clips_per_s"] != 1000 * world * mbs / ms
                        or arm["speedup"] != arms["g62"]["ms_per_step"] / ms
                        or not 0 < arm["peak_vram_gib"] < 256 or len(arm["metrics"]) != warmup + iters
                        or (arm["offload_gib"] > 0) != (mode == "g62" and offload)):
                    raise RuntimeError(f"invalid training benchmark {size} {mbs} {order} {mode}")
                if any(set(values) != set(_FIELDS) or not all(map(math.isfinite, values.values()))
                       or values["grad_norm"] <= 0 for values in arm["metrics"]):
                    raise RuntimeError("invalid training metrics")
                if mode != "g62":
                    if ms > _STEP_LIMIT_MS.get((size, mbs), math.inf):
                        raise RuntimeError(f"ms_per_step exceeds ceiling for {size} mbs={mbs} {mode}")
                    engines = arm["engines"]
                    chunks = mbs // math.gcd(mbs, _teacher_cap(size, mbs))
                    if (engines["captures"] != 1 or engines["replays"] != chunks * (warmup + iters)
                            or engines.get("train_captures") != 1
                            or engines.get("checkpoint_calls", 0) != (eager + 1 if _use_checkpoint("auto", size, mbs) else 0)
                            or engines.get("train_replays", 0) != warmup + iters - eager):
                        raise RuntimeError("invalid replay counts")
                    if order == "forward":
                        _gate_parity(arm["parity"])
                if world == 2:
                    ranks = arm["ranks"]
                    if [r["rank"] for r in ranks] != [0, 1]:
                        raise RuntimeError("missing DDP timing rank")
                    for r in ranks:
                        check_row(r)
                        _check_pressure_and_startup(r)
                        if (len(r["step_ms"]) != iters or not all(0 < t < math.inf for t in r["step_ms"])
                                or r["graph_breaks"] or r["sync_max_abs"] or r["accelerated"] != (mode != "g62")
                                or r["engines"] != arm["engines"]
                                or r["compiled_regions"] != ([] if mode == "g62" else list(_DDP_REGIONS))):
                            raise RuntimeError("invalid DDP timing rank")
                        if mode != "g62" and order == "forward":
                            _gate_parity(r["parity"])
                    if (arm["startup_s"] != max(r["startup_s"] for r in ranks)
                            or times != [max(ts) for ts in zip(*(r["step_ms"] for r in ranks), strict=True)]):
                        raise RuntimeError("invalid DDP timing")


def _validate(report):
    binding = _check_student(report, require_s2=True)
    if (report["files_sha256"].get("student_ckpt") != binding["student_ckpt_sha256"]
            or report["files_sha256"] != files_sha256(binding["student_ckpt"]) or report["stale_sections"] != []
            or report["version"] != _VERSION or report["commit"] != _COMMIT or report["wave"] != _WAVE
            or report["source"] != str(_SIM / "src") or report["checkpoint"] != str(SOUP7)):
        raise RuntimeError("stale G65 report")
    for key in ("pytest_cpu", "pytest_gpu1"):
        gate = report[key]
        _check_student(gate, binding)
        if (gate["passed"] is not True or "passed" not in gate["summary"]
                or key == "pytest_gpu1" and "skipped" in gate["summary"]):
            raise RuntimeError("missing pytest gates")
    ddp = report["ddp"]
    if ddp["backend"] != "nccl" or ddp["world_size"] != 2 or ddp["reducer_warnings"]:
        raise RuntimeError("requires two NCCL ranks without reducer warnings")
    if (ddp["target_speedup"] != _DDP_TARGET or ddp["min_gradient_cosine"] != _MIN_COSINE
            or ddp["compiled_regions"] != list(_DDP_REGIONS) or ddp["checkpoint_large_blocks"] != "auto"
            or ddp["min_speedup"] != min(c["summary"][m]["speedup"] for c in ddp["cases"].values() for m in _MODES)):
        raise RuntimeError("incorrect DDP performance summary")
    for key, static in (("ranks", True), ("accumulation_ranks", False)):
        ranks = ddp[key]
        if len(ranks) != 2:
            raise RuntimeError("missing DDP rank")
        for i, row in enumerate(ranks):
            if ((row["rank"], row["world_size"], row["hw"], row["frames"], row["gpu_index"]) != (i, 2, 512, 16, 1)
                    or (row["hostname"], row["address"]) != _HOSTS[i] or "GB300" not in row["gpu"]
                    or row["backend"] != "nccl" or row["accelerated"] is not True or row["optimize_ddp"] is not False
                    or row["static_graph"] is not static or row["writer_static_graph"] is not static
                    or row["grad_accum"] != (1 if static else 2) or row["steps"] < (_DDP_WARMUP + 3 if static else 4)
                    or row["shape_change_fallback"] is not static
                    or row["compiled_regions"] != (list(_DDP_REGIONS) if static else [])
                    or (row["unique_graphs"] < len(_DDP_REGIONS) if static else row["unique_graphs"] != 0)
                    or row["no_sync_steps"] != (0 if static else row["steps"])
                    or row["sync_max_abs"] != 0. or row["graph_breaks"] or row["reducer_warnings"]
                    or row["engines"].get("train_captures", 0) != int(static)
                    or row["engines"].get("train_replays", 0) != (row["steps"] - _DDP_WARMUP - 1 if static else 0)
                    or len(row["metrics"]) != row["steps"] * row["grad_accum"]):
                raise RuntimeError("invalid DDP smoke")
            if static:
                _check_replay(row["replay_parity"])
            else:
                _check_accumulation(row["accumulation_parity"])
    bench = report["bench"]
    if (bench["gpu_index"] != 1 or bench["capability"] != [10, 3] or "GB300" not in bench["gpu"]
            or bench["compile_scope"] != dict(backend="inductor", mode="default", dynamic=False, fullgraph=True,
                                             optimize_ddp=True, regions=list(_REGIONS))):
        raise RuntimeError("wrong hardware or compiler configuration")
    for mode in _MODES:
        row = bench["smoke"][mode]
        cert = row["export"]
        if (row["graph_breaks"] or not row["accelerated"] or row["unique_graphs"] < len(_REGIONS)
                or row["steps"] < 2 or cert["extra_tensors"] or cert["bitwise_max_abs"]
                or not cert["build_vos_model_strict"] or not cert["eval_vos_streaming_strict"]):
            raise RuntimeError("training or strict export gate")
        for t in ("t7", "t15"):
            check = row["causality"][t]
            if (check["future_frame_max_abs"] or check["future_frame_grad_max_abs"]
                    or not 0 < check["endpoint_grad_max_abs"] < math.inf):
                raise RuntimeError("future leakage")
    _validate_cases(bench, 1, binding)
    _validate_cases(ddp, 2, binding)
    if bench["speedups"] != _speedups(report):
        raise RuntimeError("mismatched speedups")
    audit = bench["audit_sm103a"]
    if not _valid_kernel_set({r["kernel"] for r in audit}):
        raise RuntimeError("missing kernel audit")
    for row in audit:
        if row["atomics"] or row["div64"] or row["pred_barriers"] or row["target"] != "sm_103a":
            raise RuntimeError("PTX gate")
        for policy in ("O3", "RA2", "RUL2"):
            stats = row["by_mode"][policy]
            if stats["registers"] <= 0 or stats["stack_B"] or stats["spill_loads_B"] or stats["spill_stores_B"]:
                raise RuntimeError("ptxas gate")
    return report


def validate_report():
    if not (_MODULE.stat().st_mtime_ns < _TESTS.stat().st_mtime_ns < BENCH_JSON.stat().st_mtime_ns):
        raise RuntimeError("stale file timestamps")
    return _validate(json.loads(BENCH_JSON.read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    for name in ("bench", "ddp", "pytest", "validate"):
        command.add_argument("--" + name, action="store_true")
    parser.add_argument("--student-ckpt", type=Path, default=_S2_STUDENT,
                        help="strict student weights for all benchmark arms (default trained S2)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=_MIN_ITERS)
    parser.add_argument("--rank", type=int, choices=(0, 1))
    parser.add_argument("--port", type=int, default=29655)
    parser.add_argument("--cpu", action="store_true", help="run CPU pytest while retaining GPU visibility settings")
    parser.add_argument("--hard-gt-only", action="store_true", help="train on Q4 alone and print separate results")
    args = parser.parse_args()
    if args.hard_gt_only and not (args.bench or args.ddp):
        parser.error("--hard-gt-only requires --bench or --ddp")
    if args.cpu and not args.pytest:
        parser.error("--cpu requires --pytest")
    if args.bench:
        benchmark(warmup=args.warmup, iters=args.iters, hard_gt_only=args.hard_gt_only, student_ckpt=args.student_ckpt)
    elif args.pytest:
        _pytest(cpu=args.cpu, student_ckpt=args.student_ckpt)
    elif args.ddp:
        if args.rank is None or args.warmup < 3 or args.iters < 1:
            parser.error("--ddp needs --rank 0 or 1, at least three warmups and a timed step")
        with torch._dynamo.config.patch(recompile_limit=64, optimize_ddp=False):
            _ddp(args.rank, args.port, args.warmup, args.iters, hard_gt_only=args.hard_gt_only,
                 student_ckpt=args.student_ckpt)
    else:
        report = validate_report()
        print("Validated", BENCH_JSON, report["bench"]["max_mbs"])


if __name__ == "__main__":
    main()

