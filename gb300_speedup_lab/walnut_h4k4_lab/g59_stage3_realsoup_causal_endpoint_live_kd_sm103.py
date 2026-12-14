"""G59-Stage3-RealSoup-CausalEndpoint-LiveKD-SM103 v4.

Put PR-2H src on PYTHONPATH. Wrap the student in
static-graph DDP before acquisition. Optimize bridge.trainable.parameters()
and keep the lease through backward and step. In one process the whole
bridge can be compiled with fullgraph=True. With DDP compile the student
and writer modules in place inside the lease, leaving both reducers outside.

    with build_realsoup_stage3_bridge(teacher, student) as bridge:
        result = bridge(frames, prompt, target_masks=masks)
        result.loss.backward()
    bare = bridge.export_clean_student()

The CLI can also use the local PR-2H cache. Run --bench --warmup 4 --iters 4
for paired eager/G59 and G59/eager runs at 1024:16, mbs=2. Launch this file
with torchrun --standalone --nproc-per-node=2 and --smoke-200 for 200 updates.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import NamedTuple
from unittest.mock import patch
import weakref

import torch
from torch import Tensor, nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

_MODULE = Path(__file__).resolve()
_ROOT = _MODULE.parents[3]
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g59_stage3_realsoup_causal_endpoint_live_kd_gb300_bench.json"
_WAVE = "G59-Stage3-RealSoup-CausalEndpoint-LiveKD-SM103"
_VERSION = "v4"
_PIN = "444dc2b"
RGB_NORM = "minus1_1"
ROUTER_REV = "g5_bitexact_v2"
PREFIXES = (8, 16)
WRITER_WEIGHT = 0.10
OCC_WEIGHT = 0.10
TEMPERATURE = 2.0
MIN_IOU = 0.50
OCC_VIS_MIN = 0.50
OCC_ABS_MAX = 0.12
ABS_FG_AREA_MAX = 0.002

if __name__ == "__main__":
    sys.path.insert(0, str(_MODULE.parents[2]))
    if importlib.util.find_spec("second_opt") is None:
        sys.path.insert(0, str(_ROOT / "cache/walnut_pr2h_src/src"))

from gb300_speedup_lab.walnut_h4k4_lab import g57_pr2h_walnut_native_master_stack_sm103 as g57


if g57._VERSION != "v2":
    raise RuntimeError("G59 requires G57 v2")


def _soup_state(ckpt):
    for name in ("ema_state_dict", "model_state_dict", "model", "state_dict"):
        if name in ckpt:
            state = ckpt[name]
            if (not isinstance(state, Mapping) or len(state) != 366
                    or not all(isinstance(x, Tensor) for x in state.values())):
                raise ValueError(f"{name} must contain exactly 366 Soup7 tensors")
            return state
    raise ValueError("missing Soup7 state dict")


def load_frozen_soup_teacher(checkpoint, device="cpu", *, allow_live_repo=True):
    """Load the cleanroom Soup7 architecture and weights, preserving Hyena reference coordinates."""
    g57.verify_walnut_upstream_hashes(_PIN, allow_live_repo=allow_live_repo)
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
    state = _soup_state(ckpt)
    state = self_kd._strip_state_dict_prefixes(state)
    cfg = ckpt.get("model_config")
    if not isinstance(cfg, Mapping) or not ckpt.get("model_preset"):
        raise ValueError("Soup7 requires model_config and model_preset")
    if cfg.get("causal_temporal") or cfg.get("objbank_mode", "none") != "none":
        raise ValueError("expected a non-causal, bank-free Soup7")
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
    if state.keys() != teacher.state_dict().keys():
        raise ValueError("Soup7 must match all 366 PR-2H model keys exactly")
    teacher.load_state_dict(state, strict=True)
    return teacher.to(device).eval().requires_grad_(False)


class EndpointKD(NamedTuple):
    # Keep both endpoints separate until the last mean, including under DDP.
    mask_kl: Tensor
    occ_bce: Tensor
    iou: Tensor
    mask_gate: Tensor
    occ_gate: Tensor

    @property
    def loss(self):
        return (self.mask_kl + OCC_WEIGHT * self.occ_bce).mean()


def _valid_pixels(y, ignore_pixel_mask):
    pix_ok = y.isfinite() & (y >= -0.5) & (y <= 1.5)
    if ignore_pixel_mask is not None:
        if ignore_pixel_mask.ndim == y.ndim - 1:
            ignore_pixel_mask = ignore_pixel_mask.unsqueeze(-3)
        pix_ok &= ~ignore_pixel_mask.bool()
    return pix_ok


def endpoint_kd_loss(mask_logits, occ_logits, teacher_mask, teacher_occ, target_masks, *, group=None,
                     valid_objects=None, valid_frame_mask=None, supervise_frame_mask=None,
                     ignore_pixel_mask=None, unknown_void_frames=None, sample_weights=None):
    """Distill two [B,2,K,...] teacher rows into the full student clip.

    Empty agreement can only lower occupancy. Each loss and endpoint has
    its own denominator so neither head nor future gates can rescale t=7.
    """
    if (mask_logits.ndim != 5 or mask_logits.size(1) != 16 or target_masks.shape != mask_logits.shape
            or occ_logits.shape != mask_logits.shape[:3]
            or teacher_mask.shape != mask_logits[:, 7::8].shape
            or teacher_occ.shape != occ_logits[:, 7::8].shape):
        raise ValueError("expected 16 student frames and two aligned teacher endpoints")
    with torch.autocast(mask_logits.device.type, enabled=False):
        occ_s = occ_logits[:, 7::8].float()
        with torch.no_grad():
            y = target_masks[:, 7::8]
            pix_ok = _valid_pixels(y, None if ignore_pixel_mask is None else ignore_pixel_mask[:, 7::8])
            truth = pix_ok & (y > 0.5)
            gt_vis = truth.any((-2, -1))
            not_void_unknown = gt_vis | pix_ok.all((-2, -1))
            if unknown_void_frames is not None:
                not_void_unknown &= ~unknown_void_frames[:, 7::8, None].bool()

            frame_obj_ok = torch.ones_like(gt_vis)
            if valid_objects is not None:
                frame_obj_ok &= valid_objects[:, None, :].bool()
            if valid_frame_mask is not None:
                frame_obj_ok &= valid_frame_mask[:, 7::8, None].bool()
            if supervise_frame_mask is not None:
                frame_obj_ok &= supervise_frame_mask[:, 7::8, None].bool()
            if sample_weights is not None:
                sw = sample_weights.float().reshape(y.size(0), 1, -1)
                sw = torch.where(sw.isfinite() & (sw > 0), sw, 0.)
                frame_obj_ok &= sw > 0

            tm, to = teacher_mask.detach().float(), teacher_occ.detach().float()
            pred = pix_ok & (tm > 0)
            inter = (truth & pred).sum((-2, -1))
            union = (truth | pred).sum((-2, -1))
            iou = torch.where(union == 0, 1., inter / union.clamp_min(1))
            finite = (tm.isfinite() | ~pix_ok).all((-2, -1)) & to.isfinite()
            occ_prob = to.sigmoid()
            eligible = frame_obj_ok & not_void_unknown & finite
            mask_gate = eligible & gt_vis & (iou >= MIN_IOU) & (occ_prob >= OCC_VIS_MIN)
            empty_agreed = (eligible & ~gt_vis & (occ_prob <= OCC_ABS_MAX)
                            & (pred.float().mean((-2, -1)) < ABS_FG_AREA_MAX))
            # PR-2H excludes suppressed terms from the denominator as well.
            occ_gate = (mask_gate | empty_agreed) & occ_s.isfinite() & (gt_vis | (occ_s.detach() > to))
            keep = mask_gate[..., None, None] & pix_ok
            z = torch.where(keep, tm / TEMPERATURE, 0.)
            p = z.sigmoid()
            entropy = F.binary_cross_entropy_with_logits(z, p, reduction="none")
            occ_prob = torch.where(occ_gate, occ_prob, 0.)

        s = torch.where(keep, mask_logits[:, 7::8].float() / TEMPERATURE, 0.)
        o = torch.where(occ_gate, occ_s, 0.)
        cross = F.binary_cross_entropy_with_logits(s, p, reduction="none")
        kl = ((cross - entropy).masked_fill(~pix_ok, 0.).sum((-2, -1))
              / pix_ok.sum((-2, -1)).clamp_min(1) * TEMPERATURE**2)
        bce = F.binary_cross_entropy_with_logits(o, occ_prob, reduction="none")
        weights = torch.stack((mask_gate, occ_gate)).float()
        if sample_weights is not None:
            weights = weights * sw
        sums = (torch.stack((kl, bce)) * weights).sum((1, 3))
        counts = weights.sum((1, 3))
        if group is not None:
            # Always participate, including when no teacher rows passed locally.
            packed = torch.cat((sums.detach(), counts))
            dist.all_reduce(packed, group=group)
            sums = packed[:2] + (sums - sums.detach()) * dist.get_world_size(group)
            counts = packed[2:]
        mask_kl, occ_bce = (sums / torch.where(counts > 0, counts, 1.)).unbind()
        return EndpointKD(mask_kl, occ_bce, iou, mask_gate, occ_gate)


class Stage3Result(NamedTuple):
    loss: Tensor
    mask_logits: Tensor
    occ_logits: Tensor
    hard_loss: Tensor
    writer_aux_loss: Tensor
    kd_loss: Tensor
    endpoints: EndpointKD
    teacher_mask_logits: Tensor
    teacher_occ_logits: Tensor
    writer_aux: dict[str, Tensor]


# The G29 runner checks Python function origins and PR-2H's CPU MoE
# dispatch depends on the routed tokens. Represent one frozen prefix as a
# graph op. Its unique lease ID cannot alias a later teacher after teardown.
_ids = itertools.count(1)
_bridges = weakref.WeakValueDictionary()


@torch.library.custom_op("g59::frozen_prefix", mutates_args=())
def _frozen_prefix(prefix: Tensor, prompt: Tensor, valid_objects: Tensor | None,
                   lease_id: int) -> tuple[Tensor, Tensor]:
    bridge = _bridges.get(lease_id)
    if bridge is None:
        raise RuntimeError("closed teacher lease")
    return bridge._teacher_endpoint(prefix, prompt, valid_objects=valid_objects)


@_frozen_prefix.register_fake
def _fake_prefix(prefix, prompt, valid_objects, lease_id):
    return (prompt.new_empty(prompt.shape, dtype=torch.float32),
            prompt.new_empty(prompt.shape[:2], dtype=torch.float32))


class CausalEndpointStage3Bridge:
    """One G57 lease owns the G29 guards, G54 midpoint hook and optional writer reducer."""

    def __init__(self, teacher, student, *, fast=True, allow_live_repo=True):
        raw = student.module if isinstance(student, DDP) else student
        if isinstance(student, DDP) and not student.static_graph:
            raise ValueError("use DDP(static_graph=True)")
        if raw.config.t_len != 16:
            raise ValueError("G59 requires a T=16 causal student")
        if teacher.config.causal_temporal or teacher.config.objbank_mode != "none":
            raise ValueError("expected a non-causal, bank-free teacher")
        lease = g57.build_pr2h_stage3_bridge(
            teacher, student, fast=fast, writer_aux_weight=WRITER_WEIGHT,
            pin=_PIN, allow_live_repo=allow_live_repo)
        try:
            from second_opt.vos.loss_kernels_q4 import make_vos_multi_obj_loss_q4
            from second_opt.vos.metrics import VOSLoss
            from gb300_speedup_lab.walnut_h4k4_lab import g39_pr2e_sliding_window_live_kd_sm103 as g39
            from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54

            self._prepare_chunk = g39._prepare_chunk
            self.q4 = make_vos_multi_obj_loss_q4(
                VOSLoss(loss_version="v2", prompt_recon_weight=0., occ_weight=1.),
                mo_prompt_ce_scale=0., device=next(raw.parameters()).device, fixed_lovasz_seed=True)
            self._writer_loss = g54.compute_objbank_writer_aux_loss
            self._lease = lease
            self.teacher, self.student = lease.teacher, lease.student
            self.trainable, self.writer_aux = lease.trainable, lease.writer_aux
            self._group = student.process_group if isinstance(student, DDP) else None
            self._id = next(_ids)
            _bridges[self._id] = self
        except BaseException:
            lease.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        _bridges.pop(self._id, None)
        self._lease.close()

    def export_clean_student(self, *, bare=None):
        from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54
        return g54.export_clean_student(self.trainable, bare=bare)

    @torch.no_grad()
    def _teacher_endpoint(self, prefix, prompt, *, valid_objects=None):
        b, k, h, w = prompt.shape
        if self._lease._teacher_single_object and k > 1:
            # Soup7 has prompt anchors but no multi-object ID bank. Batch
            # prompts along B *after* slicing time, preserving two forwards.
            prefix = prefix.repeat_interleave(k, dim=0)
            prompt = prompt.reshape(b * k, 1, h, w)
            if valid_objects is not None:
                valid_objects = valid_objects.reshape(b * k, 1)
        scores, _ = self._lease.teacher_chunk(prefix, prompt, valid_objects=valid_objects)
        # Copy only the endpoint so the first clip can die before the second.
        mask = scores.mask[:, -1].reshape(b, k, h, w)
        occ = scores.occ[:, -1].reshape(b, k)
        return (mask.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format),
                occ.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format))

    def _prefix(self, frames, prompt, valid_objects):
        if torch.compiler.is_compiling():
            return _frozen_prefix(frames.detach(), prompt.detach(), valid_objects, self._id)
        return self._teacher_endpoint(frames, prompt, valid_objects=valid_objects)

    def __call__(self, frames, prompt, *, target_masks, valid_objects=None, valid_frame_mask=None,
                 supervise_frame_mask=None, ignore_pixel_mask=None, unknown_void_frames=None,
                 sample_weights=None):
        if frames.ndim != 5 or frames.shape[1:3] != (16, 3):
            raise ValueError("expected frames [B,16,3,H,W]")
        b, _, _, h, w = frames.shape
        if prompt.ndim != 4 or prompt.shape != (b, prompt.size(1), h, w) or prompt.size(1) < 1:
            raise ValueError("expected prompt [B,K,H,W]")
        if target_masks.shape != (b, 16, prompt.size(1), h, w):
            raise ValueError("expected target_masks [B,16,K,H,W]")
        lease = self._lease
        compiled = torch.compiler.is_compiling()
        with nullcontext() if compiled else lease._lock:
            if lease._closed:
                raise RuntimeError("closed bridge")
            prompt_ignore = None if ignore_pixel_mask is None else ignore_pixel_mask[:, 0]
            prompt_pix_ok = _valid_pixels(prompt, prompt_ignore)
            prompt = torch.where(prompt_pix_ok, prompt, 0.)
            frames, prompt, valid_objects, _ = self._prepare_chunk(frames, prompt, valid_frame_mask, valid_objects)
            m7, o7 = self._prefix(frames[:, :8], prompt, valid_objects)
            m15, o15 = self._prefix(frames[:, :16], prompt, valid_objects)
            tm, to = torch.stack((m7, m15), 1), torch.stack((o7, o15), 1)

            # Scope G54's shared hook to exactly one student forward. Calling
            # the old lease's full loss here would issue another teacher pass.
            capture = {}
            lease._capture = capture
            try:
                with g57._kv_scope() if not compiled and frames.is_cuda else nullcontext():
                    out = self.student(frames, prompt, valid_objects=valid_objects, return_aux=False)
            finally:
                lease._capture = None
            mask, occ = out["mask_logits"], out["occ_logits"]
            queries = (torch.arange(16, device=frames.device) > 0).expand(b, 16)
            if supervise_frame_mask is not None:
                queries = queries & supervise_frame_mask.bool()
            truth = target_masks.detach()
            eff_unknown_void_frames = unknown_void_frames
            if truth.dtype != torch.bool or ignore_pixel_mask is not None:
                pix_ok = _valid_pixels(truth, ignore_pixel_mask)
                ignore_pixel_mask = ~pix_ok
                truth = truth.masked_fill(ignore_pixel_mask, 0.)
                # Q4 and the writer share one frame flag across active objects.
                gt_vis = (truth > 0.5).any((-2, -1))
                partial_void_unknown = (~gt_vis) & (~pix_ok.all((-2, -1)))
                if valid_objects is not None:
                    partial_void_unknown &= valid_objects[:, None, :]
                eff_unknown_void_frames = partial_void_unknown.any(2)
                if unknown_void_frames is not None:
                    eff_unknown_void_frames = eff_unknown_void_frames | unknown_void_frames.bool()
            validity = dict(valid_objects=valid_objects, valid_frame_mask=valid_frame_mask,
                            supervise_frame_mask=queries, ignore_pixel_mask=ignore_pixel_mask,
                            sample_weights=sample_weights)

            # Q4 shares a single frame mask and pixel mask across active objects.
            hard_frames = queries
            if valid_frame_mask is not None:
                hard_frames = hard_frames & valid_frame_mask.bool()
            if eff_unknown_void_frames is not None:
                hard_frames = hard_frames & ~eff_unknown_void_frames.bool()
            hard_ignore = ignore_pixel_mask
            if hard_ignore is not None:
                if hard_ignore.ndim == 5 and hard_ignore.size(2) > 1:
                    if valid_objects is not None:
                        hard_ignore = hard_ignore & valid_objects[:, None, :, None, None]
                    hard_ignore = hard_ignore.any(2, keepdim=True)
                # Q4's occupancy term uses frame validity even on fully ignored frames.
                hard_frames = hard_frames & ~hard_ignore.flatten(2).all(-1)
            hard, _ = self.q4(mask, truth.float(), occ_logits=occ,
                              valid_objects=valid_objects, valid_frame_mask=hard_frames,
                              ignore_pixel_mask=hard_ignore, sample_weights=sample_weights,
                              return_metrics=False)
            if self._group is not None:
                # Retain reducer hooks on the detached IC2 heads as in G52.
                for key in ("pass1_mask_logits_s4", "unc_logits"):
                    if out.get(key) is not None:
                        hard = hard + out[key][:0].sum(dtype=torch.float32)
            mid = self.writer_aux(capture["features"], prompt)
            aux, _ = self._writer_loss({"mid": mid}, mask_logits=mask, target_masks=truth,
                                       unknown_void_frames=eff_unknown_void_frames,
                                       sync_ddp_denoms=self._group is not None, **validity)
            endpoints = endpoint_kd_loss(mask, occ, tm, to, truth, group=self._group,
                                         unknown_void_frames=unknown_void_frames, **validity)
            kd = endpoints.loss
            return Stage3Result(hard + WRITER_WEIGHT * aux + kd, mask, occ,
                                hard, aux, kd, endpoints, tm, to, mid)


def build_realsoup_stage3_bridge(teacher=None, student=None, *, checkpoint=None, device=None,
                                 size=512, fast=True, allow_live_repo=True):
    """Supply a teacher or an explicit Soup7 checkpoint, and optionally a student."""
    if teacher is None:
        if checkpoint is None:
            raise ValueError("provide a teacher or an explicit Soup7 checkpoint")
        if device is None:
            device = "cpu" if student is None else next(student.parameters()).device
        teacher = load_frozen_soup_teacher(checkpoint, device, allow_live_repo=allow_live_repo)
    if student is None:
        g57.verify_walnut_upstream_hashes(_PIN, allow_live_repo=allow_live_repo)
        from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54
        student = g54.build_student(next(teacher.parameters()).device, size=size, t_len=16).train()
    return CausalEndpointStage3Bridge(teacher, student, fast=fast, allow_live_repo=allow_live_repo)


class VideoBatch(NamedTuple):
    frames: Tensor
    prompt: Tensor
    target_masks: Tensor


def procedural_batch(batch_size=1, size=512, objects=2, *, seed=59, device="cpu", occlusions=False):
    """Generate moving opaque shapes with disjoint visible GT and minus1_1 RGB."""
    if batch_size < 1 or size < 16 or not 1 <= objects <= 4:
        raise ValueError("expected positive batch, size >= 16 and 1 to 4 objects")
    rng = torch.Generator(device=device).manual_seed(seed)

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=rng)

    frame = torch.arange(16, device=device).view(1, 16, 1, 1, 1)
    t = frame / 15
    k = torch.arange(objects, device=device).view(1, 1, objects, 1, 1)
    x = (torch.arange(size, device=device) + .5) / size
    y = x[:, None]
    shape = (batch_size, 1, objects, 1, 1)
    radius = (.30 + .12 * rand(*shape)) / max(2, objects)
    x0 = (k + .45 + .10 * rand(*shape)) / objects
    cx = x0 + (1 - 2 * x0) * t + .06 * torch.sin(t * 6.28)
    cy = .28 + .44 * rand(*shape) + (.5 - rand(*shape)) * .45 * t
    dx, dy = (x - cx).abs(), (y - cy).abs()
    inside = torch.where(k % 2 == 0, dx.square() + dy.square() < radius.square(),
                         torch.maximum(dx, dy) < radius)
    if occlusions:
        # Hide alternate objects around each endpoint before rendering both GT and RGB.
        sample = torch.arange(batch_size, device=device).view(-1, 1, 1, 1, 1)
        early = (sample + k + seed) % 2 == 0
        inside &= ~torch.where(early, (frame >= 6) & (frame <= 8), frame >= 13)
    # Later shapes occlude earlier ones. Background has ID zero.
    labels = (inside * (k + 1)).amax(2, keepdim=True)
    masks = labels == k + 1
    colors = .4 + .6 * rand(batch_size, objects, 3)
    colors = torch.where(torch.arange(3, device=device) == k.reshape(objects, 1) % 3,
                         colors, colors - 1.2)
    foreground = torch.einsum("btkhw,bkc->btchw", masks.float(), colors)
    background = -.85 + .2 * (x + y) + .1 * rand(batch_size, 1, 3, size, size)
    frames = torch.where(labels > 0, foreground, background)
    return VideoBatch(frames.contiguous(), masks[:, 0].float(), masks)


def files_sha256(checkpoint):
    """Fingerprint the executed lab providers, pinned upstream, objective and checkpoint."""
    hashes = g57.verify_walnut_upstream_hashes(_PIN, allow_live_repo=True)
    from second_opt.vos import loss_kernels_q4, metrics, self_kd
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
        g54_stage3_student_writer_aux_live_kd_sm103 as g54,
    )

    self_kd.validate_cleanroom_teacher_source(checkpoint)
    paths = dict(module=_MODULE, tests=_MODULE.parent / "tests" / ("test_" + _MODULE.name),
                 soup7=Path(checkpoint).expanduser(), g57=Path(g57.__file__),
                 g54=Path(g54.__file__), g52=Path(g54.g52.__file__), g29=Path(g29.__file__),
                 self_kd=Path(self_kd.__file__), q4=Path(loss_kernels_q4.__file__),
                 metrics=Path(metrics.__file__))
    for key, path in paths.items():
        with path.open("rb") as f:
            hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashes


_LOG_STEPS = (1, 50, 100, 150, 200)
_RATES = ("mask_gate_t7", "mask_gate_t15", "occ_gate_t7", "occ_gate_t15",
          "gt_visible_t7", "gt_visible_t15")
_METRICS = ("loss", "hard_loss", "writer_aux_loss", "kd_loss", "grad_norm", *_RATES)


def _audit_causality(bridge, frames, prompt, truth):
    """Replay a changed suffix and backpropagate only prefix outputs and t=7 KD."""
    def run(x, gt):
        with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
            out = bridge(x, prompt, target_masks=gt)
        prefix = (out.mask_logits[:, :8], out.occ_logits[:, :8],
                  *(out.writer_aux[k][:, :8] for k in ("writer_tok", "writer_fg_frame", "admit_logit")),
                  out.teacher_mask_logits[:, 0], out.teacher_occ_logits[:, 0],
                  out.endpoints.mask_kl[0], out.endpoints.occ_bce[0])
        signal = (out.mask_logits[:, :8].float().sum() + out.occ_logits[:, :8].float().sum()
                  + out.writer_aux["admit_logit"][:, :8].float().sum()
                  + out.endpoints.mask_kl[0] + OCC_WEIGHT * out.endpoints.occ_bce[0])
        return [v.detach() for v in prefix], signal

    with ExitStack() as stack:
        # This VJP is only with respect to the input. Leave parameter reducers idle.
        for module in (bridge.student, bridge.writer_aux):
            if isinstance(module, DDP):
                stack.enter_context(module.no_sync())
        x = frames.detach().requires_grad_()
        ref, signal = run(x, truth)
        grad, = torch.autograd.grad(signal, x)
        changed = frames.detach().clone()
        changed[:, 8:].neg_()
        changed_truth = truth.clone()
        changed_truth[:, 8:] = 0
        got, _ = run(changed.requires_grad_(), changed_truth)
    delta = torch.stack([(a.float() - b.float()).abs().amax() for a, b in zip(ref, got, strict=True)]).amax()
    forward, backward, active = torch.stack((delta, grad[:, 8:].abs().amax(), grad[:, :8].abs().amax())).tolist()
    if forward != 0. or backward != 0. or not 0. < active < math.inf:
        raise RuntimeError(f"G59 causal check failed {forward=} {backward=} {active=}")
    return dict(future_frame_max_abs=forward, future_frame_grad_max_abs=backward, prefix_grad_max_abs=active)


def _step_metrics(out, truth, norm):
    y = truth[:, 7::8]
    if y.dtype != torch.bool:
        y = _valid_pixels(y, None) & (y > 0.5)
    gates = (out.endpoints.mask_gate, out.endpoints.occ_gate, y.any((-2, -1)))
    rates = [v.float().mean((0, 2)) for v in gates]
    losses = torch.stack((out.loss, out.hard_loss, out.writer_aux_loss, out.kd_loss, norm)).detach()
    return torch.cat((losses, *rates))


def _smoke_log(step, samples):
    # Each rank contributes the same number of clips and objects.
    data = torch.stack(samples).cpu()
    metrics = dict(zip(_METRICS, data[:, :-2].mean(0).tolist(), strict=True))
    times = data[:, -2].tolist()
    return dict(step=step, ms=max(times), ms_per_rank=times,
                peak_vram_gib_per_rank=data[:, -1].tolist(), **metrics)


def _summarize_steps(values, ranks, logs):
    if not values.isfinite().all():
        raise RuntimeError("non-finite loss or gradient in G59 training")
    series = dict(zip(_METRICS, values.T.tolist(), strict=True))
    times = [max(pair) for pair in zip(*(r["step_ms"] for r in ranks), strict=True)]
    rates = {key: statistics.fmean(series[key]) for key in _RATES}
    export = {k: max(r["g54_export"][k] for r in ranks) for k in ("extra_tensors", "bitwise_max_abs")}
    if any(export.values()):
        raise RuntimeError(f"G54 export changed the student {export=}")
    result = dict(step_ms=times, median_ms=statistics.median(times), ms_per_step=statistics.fmean(times),
                  peak_vram_gib_per_rank=[r["peak_vram_gib"] for r in ranks],
                  graph_breaks=max(r["graph_breaks"] for r in ranks), ranks=ranks,
                  g54_export=export, gate_pass_rates=rates, **series)
    if len(ranks) == 2:
        if len(times) != 200 or tuple(row["step"] for row in logs) != _LOG_STEPS:
            raise RuntimeError("incomplete 200-step smoke")
        if not all(0. < rates[k] < 1. for k in ("gt_visible_t7", "gt_visible_t15")):
            raise RuntimeError("smoke requires visible and absent GT at both endpoints")
        result.update(first20_mean=statistics.fmean(series["loss"][:20]),
                      last20_mean=statistics.fmean(series["loss"][-20:]),
                      causal_leak=max(max(r["future_frame_max_abs"], r["future_frame_grad_max_abs"])
                                      for r in ranks),
                      logs=logs)
    return result


@contextmanager
def _smoke_graphs(bridge):
    # Keep the reducers outside Dynamo and restore both forwards before bare export.
    with ExitStack() as stack:
        stack.enter_context(torch._dynamo.config.patch(optimize_ddp=False))
        for module in (bridge.student.module, bridge.writer_aux.module):
            compiled = torch.compile(module.forward, fullgraph=True, backend="eager")
            stack.enter_context(patch.object(module, "forward", compiled))
        yield


def _measure(checkpoint, *, steps, warmup, size, batch_size, objects, device, rank, world, fast):
    from torch._dynamo.utils import counters, graph_break_reasons

    # Release model reference cycles from the preceding arm before measuring peak allocation.
    gc.collect()
    torch.manual_seed(5900)
    teacher = load_frozen_soup_teacher(checkpoint, device)
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
        g54_stage3_student_writer_aux_live_kd_sm103 as g54,
    )

    raw = g54.build_student(device, size=size, t_len=16).train()
    student = DDP(raw, device_ids=[device.index], static_graph=True) if world > 1 else raw
    times, rows, logs = [], [], []
    smoke = world == 2
    before = (len(graph_break_reasons), sum(counters["graph_break"].values()), counters["stats"]["unique_graphs"])
    with (build_realsoup_stage3_bridge(teacher, student, fast=fast) as bridge,
          _smoke_graphs(bridge) if smoke else nullcontext()):
        optimizer = torch.optim.SGD(bridge.trainable.parameters(), lr=1e-4, foreach=True)
        for i in range(warmup + steps):
            frames, prompt, truth = procedural_batch(batch_size, size, objects, device=device,
                                                      seed=5900 + i * world + rank, occlusions=smoke)
            torch.cuda.synchronize(device)
            if i == warmup:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = bridge(frames, prompt, target_masks=truth)
            out.loss.backward()
            if fast:
                g29.finalize_g29_qm_grads(raw)
            norm = nn.utils.clip_grad_norm_(bridge.trainable.parameters(), max_norm=1.)
            optimizer.step()
            torch.cuda.synchronize(device)
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
                rows.append(_step_metrics(out, truth, norm))
                if smoke and len(rows) in _LOG_STEPS:
                    peak_gib = torch.cuda.max_memory_allocated(device) / 2**30
                    sample = torch.cat((rows[-1], rows[-1].new_tensor([times[-1], peak_gib])))
                    samples = [torch.empty_like(sample) for _ in range(world)]
                    dist.all_gather(samples, sample)
                    logs.append(_smoke_log(len(rows), samples))
                    if rank == 0:
                        print(json.dumps(logs[-1], allow_nan=False), file=sys.stderr, flush=True)
            del out
        peak = torch.cuda.max_memory_allocated(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            audit = _audit_causality(bridge, frames, prompt, truth) if smoke else {}

    values = torch.stack(rows)
    if smoke:
        dist.all_reduce(values)
        values /= world
    exported = bridge.export_clean_student()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        export = g54._check_export(raw, exported, frames, prompt)
    breaks = max(len(graph_break_reasons) - before[0], sum(counters["graph_break"].values()) - before[1])
    graphs = counters["stats"]["unique_graphs"] - before[2]
    if smoke and (breaks or not graphs):
        raise RuntimeError(f"G59 smoke expected full graphs without breaks, got {graphs=} {breaks=}")
    local = dict(rank=rank, step_ms=times, ms_per_step=statistics.fmean(times), peak_vram_gib=peak / 2**30,
                 graph_breaks=breaks, unique_graphs=graphs, g54_export=export, **audit)
    ranks = [local]
    if smoke:
        ranks = [None] * world
        dist.all_gather_object(ranks, local)
    return dict(fast=fast, steps=steps, warmup=warmup, world_size=world, size=size, frames=16,
                batch_size_per_rank=batch_size, objects=objects, seed=5900,
                compile_backend="eager" if smoke else None, **_summarize_steps(values, ranks, logs))


def _gb300():
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (10, 3):
        raise RuntimeError("G59 timing and smoke require a GB300 (SM103)")
    torch.cuda.set_device(device)
    return device, torch.cuda.get_device_name(device)


def _run(*, checkpoint, steps, warmup, size, batch_size, objects, smoke):
    if steps < 1 or warmup < 0 or size < 64 or size % 16:
        raise ValueError("expected positive steps, nonnegative warmup and size >= 64 divisible by 16")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != (2 if smoke else 1):
        raise ValueError("use one rank for --bench and exactly two ranks for --smoke-200")
    device, name = _gb300()
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank() if world > 1 else 0
        hashes = files_sha256(checkpoint) if rank == 0 else None
        opts = dict(steps=steps, warmup=warmup, size=size, batch_size=batch_size,
                    objects=objects, device=device, rank=rank, world=world)
        if smoke:
            result = dict(smoke_200=_measure(checkpoint, fast=True, **opts))
        else:
            # _measure starts from fresh models and replays the same clips and RNG in each arm.
            bench = dict(hw=size, frames=16, mbs=batch_size, warmup=warmup, iters=steps)
            for order, variants in (("forward", ("eager", "g59")), ("reverse", ("g59", "eager"))):
                bench[order] = {key: _measure(checkpoint, fast=key == "g59", **opts) for key in variants}
            medians = {key: statistics.fmean(bench[order][key]["median_ms"] for order in ("forward", "reverse"))
                       for key in ("eager", "g59")}
            bench["summary"] = dict(mean_median_ms=medians, speedup=medians["eager"] / medians["g59"])
            result = dict(bench=bench)
        if rank:
            return None
        if hashes != files_sha256(checkpoint):
            raise RuntimeError("G59 sources or teacher changed during the run")
        return dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=hashes,
                    commit=_PIN, g57_version=g57._VERSION, rgb_norm=RGB_NORM, router_rev=ROUTER_REV,
                    gpu=name, occ_vis_min=OCC_VIS_MIN, occ_abs_max=OCC_ABS_MAX, abs_fg_area_max=ABS_FG_AREA_MAX,
                    checkpoint=str(checkpoint), teacher_prefixes=list(PREFIXES), kd_frames=[7, 15],
                    hard_frames=list(range(1, 16)), writer_aux_weight=WRITER_WEIGHT,
                    temperature=TEMPERATURE, min_iou=MIN_IOU, occ_kd_weight=OCC_WEIGHT, **result)
    finally:
        if world > 1:
            dist.destroy_process_group()


def _save_report(path, report):
    """Preserve the other measurement only for the same v4 sources and weights."""
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text())
        if all(previous.get(key) == report[key] for key in ("wave", "version", "files_sha256", "stale_sections")):
            for section in ("bench", "smoke_200"):
                if section in previous and section not in report:
                    report[section] = previous[section]
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    stage.write_text(payload)
    stage.replace(path)
    return report


def benchmark(path=BENCH_JSON, *, checkpoint, iterations=4, warmup=4,
              size=1024, batch_size=2, objects=2):
    report = _run(checkpoint=checkpoint, steps=iterations, warmup=warmup, size=size,
                  batch_size=batch_size, objects=objects, smoke=False)
    return _save_report(path, report)


def main(argv=None):
    SOUP7 = _ROOT / "cache/soup7_b1_b5_a1b4k_b7a.pt"
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--smoke-200", action="store_true")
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
    if args.smoke_200:
        opts.setdefault("size", 512)
        opts.setdefault("batch_size", 1)
        report = _run(steps=200, warmup=0, smoke=True, **opts)
        if report is not None:
            _save_report(args.output, report)
    else:
        report = benchmark(args.output, iterations=args.iters, warmup=args.warmup, **opts)
    if report is not None:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
