"""Wave G65-PR2I-G62-Stage3-Train-Accel-SM103 v6.

Put PR-2K src on PYTHONPATH. For NCCL graph replay, create both reducers
on one non-default stream. The bridge retains that stream for train_step.

    with g65_ddp_stream(device):
        model = DDP(prepare_g65_student_for_ddp(student), device_ids=[device.index],
                    bucket_cap_mb=25, static_graph=True)
        bridge = install_g65_stage3_train_accel(teacher, model)

Use static_graph=False for accumulation. Keep the lease through backward
and the optimizer step. For a prewrapped student, pass its current DDP
runtime logging sample rate as ddp_runtime_logging_sample_rate (default
100). PyTorch exposes no getter. The bridge tracks subsequent calls to
the wrapper setter and restores the latest rate after capture.

    with build_g65_stage3_train_accel_bridge(checkpoint=path, device="cuda") as b:
        opt = b.make_optimizer(lr=1e-4)
        b.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = b(frames, prompt, target_masks=masks)
        result.loss.backward()
        norm = b.finish_step(opt)
    clean = b.export_clean_student()

The bridge leaves existing RoPE and dustbin settings alone by default.
Pass u1_ref_hw=(64, 64) to enable FOV normalization. Passing
dustbin_ref_tokens=4096 enables dustbin scaling unless scale_norm_dustbin
is explicitly False. Overlapping bridges share compatible policies and
checkpoint hooks. The last close restores the overridden settings. Each
bridge retains its training policies for clean export.

For a dense update, replace zero_grad through finish_step with
    metrics = b.train_step(frames, prompt, target_masks=masks, optimizer=opt)

DDP reads one scalar from the layout vote on each update, including steady
rollout replay, to agree on invalid input and graph retirement across ranks.
Single-device steady replay needs no device-to-host synchronization.
Static NCCL DDP records the student, writer and reductions together after
side-stream warmup. Use the same update schedule on all ranks. Each cached
shape warms up once. Q4 with positive Lovász weight and a changing seed runs eagerly.
Before an asymmetric shape change, call
retire_ddp_graph on all ranks. Accumulation runs eagerly. The default
checkpoint_large_blocks="auto" applies at 1024 pixels and four clips or
larger. True and False override the automatic policy.

Use context_frame_mask for decoded slots and label_valid_mask for annotations.
An internal missing annotation preserves all finite RGB. unlabeled_kd_gate
enables high-confidence teacher targets there. Explicit unknown_void_frames
and target_vanished veto both hard and teacher supervision. hard_gt_only retains Q4
and optional distractor_compete_weight supervision (default zero).
absent_mask_kl_weight adds a separately normalized full-frame T=2
KL on labeled empty masks with a clean negative teacher. The default 0
keeps visible-only mask KD. None leaves each q4_* setting at its G59 value.
For fused AdamW and optimizers supporting device found_inf, an optional EMA object implements
step_if(accepted) with a device boolean. Legacy zero-argument callbacks
and non-fused optimizers use synchronous eager acceptance.
train_step reports step_vetoed and cumulative vetoed_steps. finish_step
keeps its scalar norm return and publishes the decision on the bridge.

For T=48 or T=64 use rollout_chunks=3 or 4, or "auto" to alternate both.
train_step backpropagates the mean loss one chunk at a time. The manual
forward retains every chunk graph for logit inspection. Both truncate
recurrence at 16 frames and start each draw with an empty stream. Use
teacher_window=16 (default) or 24 for prompt-pinned sliding endpoints.
The default bf16_exact uses the original per-window teacher computation.
Only fp8_fast under supported CUDA BF16 autocast shares RGB features across
windows. Both modes warm the teacher and student in the same scratch pool.
With both optional loss weights at zero, the objective is bit-exact with
cfc58a58 except at T=48/64 endpoints where implicit partial-void status
differs across active objects. An object with ignored pixels and no visible
foreground vetoes its own KD only. This includes a shared ignore_pixel_mask
when one object is empty and a sibling is visible. The sibling retains
endpoint KD in _chunk_loss, matching G59 at T=16.
Each Soup7 shape can capture the complete truncated forward and backward
on one device or static NCCL after warmup. Keep max_graph_shapes >= 2 when
alternating lengths. Presence and CompIC2 teachers run without carry. S2 batches objects on SM103
on the owner stream. Other CUDA devices can use side streams for eager
rollouts below 1024 pixels after warmup. CPU uses serial execution.
For DDP, enable each trainable ablation in both prepare_g65_student_for_ddp
and the bridge before training.

The single-chunk student uses G28-A2 BF16 physical staircase attention by default.
use_fp8_staircase=True enables G29 FP8 and device-side repair counters.
Call bridge.staircase_stats() at a logging boundary to read these counters.

The frozen teacher must stay immutable during a lease. The LRU retains up to
max_graph_shapes (default two) teacher/student graph pairs. No video
features survive as inputs to the next call.

The release CLI uses --ddp --rank 0 on gemini1 and --ddp --rank 1 on
gemini2, each with only GPU 1 visible. --bench runs the single-GPU arm.
Both use the clean S2 student by default. --student-ckpt overrides its path.
Use three warmups for one GPU. DDP needs at least eleven reducer cycles
before the first graph replay, with one cycle per chunk. Certification
requires at least 100 timed steps per execution order.
"""
from __future__ import annotations

import argparse
import array
import copy
from collections import OrderedDict, defaultdict, deque
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import Field, _FIELD, dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from numbers import Real
from functools import partial, wraps
from typing import NamedTuple
import gc
import inspect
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
import threading
import time
import types
import weakref
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.parallel import DistributedDataParallel as DDP

_WAVE = "G65-PR2I-G62-Stage3-Train-Accel-SM103"
_VERSION = "v6"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_ROOT = _MODULE.parents[3]
_WORK = _ROOT / "cache/tmp_g72b"
_SIM = _WORK / "sim_live_walnut_pr2k"
_SRC = _ROOT / "cache/walnut_pr2k_src/src"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g65_pr2i_g62_stage3_train_accel_gb300_bench.json"
_MODES = ("bf16_exact", "fp8_fast")
_CASES = ((512, 4), (512, 8), (512, 12), (1024, 2), (1024, 4))
_SEED = 5900
_S2_STUDENT = _ROOT / "cache/g71_refs/s2_student_clean_final.pt"
_S2_STUDENT_SHA256 = "99045cd6f63303cec2a6916dc6a5b97b2a1d60f7f6e8d479039683ae3c84f1b7"
_MIN_ITERS = 100
_MAX_GRAD_NORM = 1e4
_STEP_LIMIT_MS = {(512, 12): 1200., (1024, 4): 2600.}
_MIN_COSINE = .999
_DDP_TARGET = 1.25
SUPPORTS_MULTI_SHAPE_GRAPHS = True
# Preserve the original reducer warmup schedule for every new signature.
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
            raise ValueError("expected PR-2K")
        # G61 supplies G57's lease, G54 hook and native PR-2K attention.
        # Install the causal student separately so the full-clip-only G52
        # decoder hook is never installed on the suffix-decoding teacher.
        return g61.build_pr2i_stage3_bridge(teacher, student, **kwargs)


_init_bridge = g62._bind(g59.CausalEndpointStage3Bridge.__init__, g57=_Stage3, _PIN=_COMMIT)


_SUPPORTED_TEACHER_OBJBANK_MODES = ("none", "pos_drm_presence", "decoder_compic2")


def _teacher_mode(config):
    from second_opt.vos.object_bank_v1 import normalize_objbank_mode

    mode = normalize_objbank_mode(getattr(config, "objbank_mode", "none"))
    if config.causal_temporal or mode not in _SUPPORTED_TEACHER_OBJBANK_MODES:
        raise ValueError(f"expected a non-causal teacher with objbank_mode in {_SUPPORTED_TEACHER_OBJBANK_MODES}")
    return mode


class _EndpointCapture:
    """Expose a stateless G52 runner while the native teacher keeps its bank heads."""
    _pr2h = True
    _capture = g61._Capture._capture

    def __init__(self, *args, **kwargs):
        self._box = [None]
        super().__init__(*args, **kwargs)

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, norm):
        if norm not in _SUPPORTED_TEACHER_OBJBANK_MODES:
            raise ValueError(f"unsupported teacher objbank_mode={norm!r}")
        self._mode = "none"


def _endpoint_method(fn):
    # G61 binds its KV scope into G57 methods. Their zero-argument super()
    # also closes over G57's class, which is deliberately absent from our MRO.
    assert fn.__code__.co_freevars == ("__class__",)
    return types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__,
                              (types.CellType(_EndpointCapture),))


_EndpointCapture.__call__ = _endpoint_method(g61._Capture.__call__)
_EndpointCapture.teacher_chunk = _endpoint_method(g61._Capture.teacher_chunk)


def _banked_lease(teacher, student, allow_live_repo):
    # Same registry and pending-pair protocol as G61/G57. Only this owner
    # suppresses carry. A stateful owner must never be shared with G65.
    g61._verify(allow_live_repo)
    g61.verify_pr2i_upstream_hashes(g61._DEFAULT_PIN, allow_live_repo=allow_live_repo)
    g57 = g61.g57
    g51, g52, g53, g54 = g57._providers()
    lock, token, raw = g51._LOCK, object(), _raw(student)

    def acquire(owner):
        lease = g57.g55._bridge_lease(owner, lock)
        lease.uninstall = lease.restore = lease.close
        return lease

    with lock:
        g57._disjoint(g52, teacher, raw)
        for owner in g57._BRIDGES:
            if owner.teacher is teacher and owner.student is student:
                if (not isinstance(owner, _EndpointCapture) or owner.writer_aux_weight != g59.WRITER_WEIGHT
                        or owner.fast or owner.fused_writer):
                    raise RuntimeError("close the active Stage-3 bridge before changing options")
                return acquire(owner)
        pairs = [(b.teacher, getattr(b, "trainable", b.student)) for b in g57._BRIDGES]
        for pair in [*pairs, *g57._PENDING.values()]:
            for previous in pair:
                for candidate in (teacher, raw):
                    try:
                        g57._disjoint(g52, previous, candidate)
                    except ValueError as exc:
                        raise RuntimeError("model overlap with a different Stage-3 pair") from exc
        g57._PENDING[token] = (teacher, raw)

    try:
        class Bridge(_EndpointCapture, g54.Stage3WriterAuxLiveKDBridge):
            pass

        # Construct the DDP writer outside the provider lock.
        with ExitStack() as stack:
            try:
                owner = stack.enter_context(Bridge(teacher, student, writer_aux_weight=g59.WRITER_WEIGHT,
                                                   fast=False, fused_writer=False))
            finally:
                with lock:
                    g57._bind_trunk(g51.g46, g53)
            with lock:
                g57._BRIDGES[owner] = 0
                stack.callback(g57._BRIDGES.pop, owner)
                lease = acquire(owner)
                stack.pop_all()
                return lease
    finally:
        with lock:
            del g57._PENDING[token]


def _init_banked_bridge(bridge, teacher, student, allow_live_repo):
    from second_opt.vos.loss_kernels_q4 import make_vos_multi_obj_loss_q4
    from second_opt.vos.metrics import VOSLoss
    from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54

    if isinstance(student, DDP) and not student.static_graph:
        raise ValueError("use DDP(static_graph=True)")
    if _raw(student).config.t_len != 16:
        raise ValueError("G59 requires a T=16 causal student")
    lease = _banked_lease(teacher, student, allow_live_repo)
    try:
        bridge.q4 = make_vos_multi_obj_loss_q4(
            VOSLoss(loss_version="v2", prompt_recon_weight=0., occ_weight=1.),
            mo_prompt_ce_scale=0., device=next(student.parameters()).device, fixed_lovasz_seed=True)
        bridge._writer_loss = g54.compute_objbank_writer_aux_loss
        bridge._lease = lease
        bridge.teacher, bridge.student = lease.teacher, lease.student
        bridge.trainable, bridge.writer_aux = lease.trainable, lease.writer_aux
        bridge._group = student.process_group if isinstance(student, DDP) else None
        bridge._id = next(g59._ids)
        g59._bridges[bridge._id] = bridge
    except BaseException:
        lease.close()
        raise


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


@triton.jit
def _g65_hring_tuple_fwd_kernel(H, K, Sc, Out, C, HW, L: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = (pid % C).to(tl.int64)
    bc = pid.to(tl.int64)
    offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    idx = bc * tl.cast(HW, tl.int64) + offs
    acc = tl.zeros((BLOCK,), tl.float32)
    for lag in tl.static_range(L):
        weight = tl.load(K + c * L + lag)
        if lag == 0:
            weight += tl.load(Sc + c)
        acc += tl.load(H[lag] + idx, offs < HW, 0.).to(tl.float32) * weight
    tl.store(Out + idx, acc, offs < HW)


@triton.jit
def _g65_hring_tuple_bwd_dh_kernel(DY, K, Sc, DH, C, HW, L: tl.constexpr,
                                    REQ_MASK: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    c = (pid % C).to(tl.int64)
    bc = pid.to(tl.int64)
    offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    idx = bc * tl.cast(HW, tl.int64) + offs
    dy = tl.load(DY + idx, offs < HW, 0.).to(tl.float32)
    for lag in tl.static_range(L):
        if (REQ_MASK >> lag) & 1:
            weight = tl.load(K + c * L + lag)
            if lag == 0:
                weight += tl.load(Sc + c)
            tl.store(DH[lag] + idx, dy * weight, offs < HW)


@triton.jit
def _g65_hring_tuple_bwd_dk_kernel(DY, H, DK, B, C, HW, L: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(0).to(tl.int64)
    lag = tl.program_id(1)
    # Select one pointer outside the reduction. Each program owns a tap.
    src = H[0]
    for i in tl.static_range(1, L):
        src = tl.where(lag == i, H[i], src)
    acc = tl.zeros((BLOCK,), tl.float32)
    for b in range(B):
        for start in range(0, HW, BLOCK):
            offs = start.to(tl.int64) + tl.arange(0, BLOCK)
            idx = (b.to(tl.int64) * C + c) * tl.cast(HW, tl.int64) + offs
            dy = tl.load(DY + idx, offs < HW, 0.).to(tl.float32)
            acc += dy * tl.load(src + idx, offs < HW, 0.).to(tl.float32)
    tl.store(DK + c * L + lag, tl.sum(acc, 0))


class _G65HRingTupleTConv(torch.autograd.Function):
    """Causal per-channel taps, newest first. Detached history still contributes to dK."""

    @staticmethod
    def forward(ctx, k_t, shortcut_t, *slices):
        length = len(slices)
        if not length:
            raise ValueError("empty Hyena history")
        x = slices[0]
        b, c, h, w = x.shape
        if (k_t.shape != (1, c, length) or shortcut_t.numel() not in (1, c)
                or k_t.device != x.device or shortcut_t.device != x.device
                or any(t.shape != x.shape or t.device != x.device for t in slices)):
            raise ValueError("incompatible Hyena history and temporal taps")
        acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        k = k_t[0].to(acc_dtype).contiguous()
        sc = shortcut_t.reshape(-1).to(acc_dtype).expand(c).contiguous()
        ctx.types = k_t.dtype, shortcut_t.dtype, shortcut_t.shape
        ctx.grid = (b*c, triton.cdiv(h*w, 512))
        ctx.fast = (length <= 16 and x.dtype in (torch.bfloat16, torch.float32)
                    and 0 < ctx.grid[0] < 2**31 and 0 < ctx.grid[1] <= 65535
                    and _sm103(x.device) and all(t.dtype == x.dtype for t in slices))
        if ctx.fast:
            slices = tuple(t.contiguous() for t in slices)
            out = torch.empty_like(slices[0])
            with torch.cuda.device(x.device):
                _remember(_g65_hring_tuple_fwd_kernel[ctx.grid](slices, k, sc, out, c, h*w, length, 512))
        else:
            out = x.to(acc_dtype) * (k[:, 0] + sc)[None, :, None, None]
            for lag in range(1, length):
                out = out + slices[lag].to(acc_dtype) * k[None, :, lag, None, None]
        ctx.save_for_backward(k, sc, *slices)
        return out.to(x.dtype).unsqueeze(2)

    @staticmethod
    def backward(ctx, grad_out):
        k, sc, *history = ctx.saved_tensors
        need_k, need_sc, *reqs = ctx.needs_input_grad
        k_dtype, sc_dtype, sc_shape = ctx.types
        dy = grad_out.squeeze(2).contiguous()
        b, c, h, w = dy.shape
        length = len(history)
        dh = [None] * length
        dk = torch.empty_like(k) if need_k or need_sc else None
        if ctx.fast:
            with torch.cuda.device(dy.device):
                mask = sum(1 << lag for lag, req in enumerate(reqs) if req)
                if mask:
                    dh = [torch.empty_like(dy) if req else None for req in reqs]
                    # Masked pointers are never stored to, even for holes in the history.
                    ptrs = tuple(d if d is not None else dy for d in dh)
                    _remember(_g65_hring_tuple_bwd_dh_kernel[ctx.grid](
                        dy, k, sc, ptrs, c, h*w, length, mask, 512))
                if dk is not None:
                    _remember(_g65_hring_tuple_bwd_dk_kernel[(c, length)](
                        dy, tuple(history), dk, b, c, h*w, length, 512))
        else:
            dy = dy.to(k.dtype)
            for lag, t in enumerate(history):
                if reqs[lag]:
                    weight = k[:, 0] + sc if lag == 0 else k[:, lag]
                    dh[lag] = (dy * weight[None, :, None, None]).to(t.dtype)
                if dk is not None:
                    dk[:, lag] = (dy * t.to(k.dtype)).sum((0, 2, 3))
        # The shortcut and lag zero have the same derivative before broadcasting.
        dsc = None
        if need_sc:
            dsc = dk[:, 0] if sc_shape.numel() == c else dk[:, 0].sum()
            dsc = dsc.reshape(sc_shape).to(sc_dtype).clone()
        return (dk.unsqueeze(0).to(k_dtype) if need_k else None, dsc, *dh)


_ROLLOUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _g65_short3_fwd_kernel(X0, X1, X2, W, Bias, Y, C, HW, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    bc = tl.program_id(0)
    c = bc % C
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = bc.to(tl.int64) * HW + j
    y = tl.load(X0 + idx, j < HW, 0.).to(tl.float32) * tl.load(W + 3*c).to(tl.float32)
    y += tl.load(X1 + idx, j < HW, 0.).to(tl.float32) * tl.load(W + 3*c + 1).to(tl.float32)
    y += tl.load(X2 + idx, j < HW, 0.).to(tl.float32) * tl.load(W + 3*c + 2).to(tl.float32)
    if HAS_BIAS:
        y += tl.load(Bias + c).to(tl.float32)
    tl.store(Y + idx, y, j < HW)


@triton.jit
def _g65_short3_bwd_kernel(DY, W, X0, X1, X2, DX0, DX1, DX2, Partial, C, HW,
                           NEED: tl.constexpr, BLOCK: tl.constexpr):
    bc = tl.program_id(0)
    c = bc % C
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = bc.to(tl.int64) * HW + j
    dy = tl.load(DY + idx, j < HW, 0.).to(tl.float32)
    WIDTH: tl.constexpr = (3 if NEED & 8 else 0) + (1 if NEED & 16 else 0)
    p = (tl.program_id(1) * tl.num_programs(0) + bc) * WIDTH
    inputs = (X0, X1, X2)
    grads = (DX0, DX1, DX2)
    for k in tl.static_range(3):
        if NEED & (1 << k):
            tl.store(grads[k] + idx, dy * tl.load(W + 3*c + k).to(tl.float32), j < HW)
        if NEED & 8:
            x = tl.load(inputs[k] + idx, j < HW, 0.).to(tl.float32)
            tl.store(Partial + p + k, tl.sum(dy * x, 0))
    if NEED & 16:
        tl.store(Partial + p + WIDTH - 1, tl.sum(dy, 0))


def _short3_parameters(weight, bias, channels, device):
    return (weight is not None and weight.shape in ((channels, 1, 3), (channels, 1, 3, 1, 1))
            and (bias is None or bias.shape == (channels,))
            and all(t is None or (t.device == device and t.dtype in _ROLLOUT_DTYPES and t.is_contiguous())
                    for t in (weight, bias)))


class _G65ShortTConv3Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prev2, prev1, cur, weight, bias):
        b, c, h, w = cur.shape
        if (min(b, c, h, w) <= 0 or c % 3 or cur.dtype not in _ROLLOUT_DTYPES
                or not _short3_parameters(weight, bias, c, cur.device)
                or not all(t.shape == cur.shape and t.device == cur.device and t.dtype == cur.dtype
                           and t.is_contiguous() for t in (prev2, prev1, cur))):
            raise ValueError("invalid short3 geometry or layout")
        ctx.grid = (b*c, triton.cdiv(h*w, 512))
        ctx.weight = weight.shape, weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        taps = weight.to(cur.dtype)
        offset = bias.to(cur.dtype) if bias is not None else taps
        ctx.save_for_backward(taps, *((prev2, prev1, cur) if ctx.needs_input_grad[3] else ()))
        y = torch.empty_like(cur)
        with torch.cuda.device(cur.device):
            _remember(_g65_short3_fwd_kernel[ctx.grid](
                prev2, prev1, cur, taps, offset, y, c, h*w, bias is not None, 512, enable_fp_fusion=False))
        return y

    @staticmethod
    def backward(ctx, dy):
        taps, *xs = ctx.saved_tensors
        dy = dy.contiguous()
        b, c, h, w = dy.shape
        need = ctx.needs_input_grad
        mask = sum(1 << i for i, req in enumerate(need) if req)
        dx = [torch.empty_like(dy) if req else None for req in need[:3]]
        dest = [d if d is not None else dy for d in dx]
        width = 3*need[3] + need[4]
        partial = dy.new_empty((ctx.grid[1]*b, c, width), dtype=torch.float32) if width else None
        with torch.cuda.device(dy.device):
            _remember(_g65_short3_bwd_kernel[ctx.grid](
                dy, taps, *(xs or [dy]*3), *dest, partial if partial is not None else dy,
                c, h*w, mask, 512, enable_fp_fusion=False))
        dw = db = None
        if partial is not None:
            # Autograd reverses weight.to(activation_dtype).float() through
            # the activation dtype even when the parameter is FP32.
            total = partial.sum(0).to(dy.dtype)
            if need[3]:
                shape, dtype = ctx.weight
                dw = total[:, :3].contiguous().view(shape).to(dtype)
            if need[4]:
                db = total[:, -1].contiguous().to(ctx.bias_dtype)
        return *dx, dw, db


@triton.jit
def _g65_outer_fwd_kernel(V, Mixed, W, Y, Rstd, HW, VB, eps, C: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, C).to(tl.int64)
    j = c * HW + t % HW
    b = (t // HW).to(tl.int64)
    v = tl.load(V + b * VB + j).to(tl.float32)
    mixed = tl.load(Mixed + b * C * HW + j).to(tl.float32)
    g = tl.sigmoid(v) * mixed
    r = tl.rsqrt(tl.sum(g * g, 0) / C + eps)
    tl.store(Rstd + t, r)
    tl.store(Y + t.to(tl.int64) * C + c, g * r * tl.load(W + c).to(tl.float32))


@triton.jit
def _g65_outer_bwd_kernel(DY, V, Mixed, W, Rstd, DV, DM, HW, VB, C: tl.constexpr,
                          NEED_V: tl.constexpr, NEED_M: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, C).to(tl.int64)
    j = c * HW + t % HW
    b = (t // HW).to(tl.int64)
    idx = b * C * HW + j
    s = tl.sigmoid(tl.load(V + b * VB + j).to(tl.float32))
    mixed = tl.load(Mixed + idx).to(tl.float32)
    g = s * mixed
    r = tl.load(Rstd + t)
    d = tl.load(DY + t.to(tl.int64) * C + c).to(tl.float32) * tl.load(W + c).to(tl.float32)
    dr = tl.sum(d * g, 0)
    dg = d * r - (dr * (r * r * r) / C) * g
    if NEED_V:
        tl.store(DV + idx, (dg * mixed) * (1. - s) * s)
    if NEED_M:
        tl.store(DM + idx, dg * s)


@triton.jit
def _g65_outer_dw_kernel(DY, V, Mixed, Rstd, Partial, HW, VB, C: tl.constexpr,
                         TOKENS: tl.constexpr, CHANNELS: tl.constexpr):
    b = tl.program_id(2).to(tl.int64)
    p = tl.program_id(0).to(tl.int64) * TOKENS + tl.arange(0, TOKENS)
    c = tl.program_id(1).to(tl.int64) * CHANNELS + tl.arange(0, CHANNELS)
    j = c[:, None] * HW + p[None, :]
    v = tl.load(V + b * VB + j, p[None, :] < HW, 0.).to(tl.float32)
    mixed = tl.load(Mixed + b * C * HW + j, p[None, :] < HW, 0.).to(tl.float32)
    t = b * HW + p
    r = tl.load(Rstd + t, p < HW, 0.)
    dy = tl.load(DY + t[None, :] * C + c[:, None], p[None, :] < HW, 0.).to(tl.float32)
    total = tl.sum(dy * (tl.sigmoid(v) * mixed * r[None, :]), 1)
    tl.store(Partial + (b * tl.num_programs(0) + tl.program_id(0)) * C + c, total)


class _G65HyenaOuterGateNormFn(torch.autograd.Function):
    weight_dtype = None

    @classmethod
    def forward(cls, ctx, v, mixed, weight, eps):
        if v.ndim != 5 or v.shape != mixed.shape or not v.numel() or v.size(2) != 1:
            raise ValueError("expected matching nonempty outer gate inputs [B,C,1,H,W]")
        b, c, _, h, w = v.shape
        # The gate can be a QKV slice, so only the batch stride is variable.
        if (not 1 <= c <= 2048 or c & (c - 1) or weight.shape != (c,)
                or v.dtype not in _ROLLOUT_DTYPES or mixed.dtype != v.dtype
                or weight.dtype != (cls.weight_dtype or v.dtype)
                or mixed.device != v.device or weight.device != v.device
                or v.layout != torch.strided or not v[0].is_contiguous()
                or not mixed.is_contiguous() or not weight.is_contiguous()):
            raise ValueError("invalid outer gate channels, layout, device or dtype")
        y = v.new_empty((b, 1, h, w, c))
        r = v.new_empty(b*h*w, dtype=torch.float32)
        with torch.cuda.device(v.device):
            _remember(_g65_outer_fwd_kernel[(b*h*w,)](
                v, mixed, weight, y, r, h*w, v.stride(0), eps, c, num_warps=4, enable_fp_fusion=False))
        # Save the parameter by reference for dV/dMixed and version checking.
        ctx.save_for_backward(v, mixed, r, weight)
        return y

    @staticmethod
    def backward(ctx, dy):
        v, mixed, r, weight = ctx.saved_tensors
        b, c, _, h, w = v.shape
        dy = dy.contiguous()
        nv, nm, nw, _ = ctx.needs_input_grad
        dv = torch.empty_like(mixed) if nv else None
        dm = torch.empty_like(mixed) if nm else None
        dw = None
        with torch.cuda.device(v.device):
            if nv or nm:
                _remember(_g65_outer_bwd_kernel[(b*h*w,)](
                    dy, v, mixed, weight, r, dv if nv else dy, dm if nm else dy, h*w, v.stride(0),
                    c, nv, nm, num_warps=4, enable_fp_fusion=False))
            if nw:
                # Reduce over contiguous spatial tiles, avoiding a B*H*W*C scratch tensor.
                tiles, channels = triton.cdiv(h*w, 64), min(c, 32)
                partial = v.new_empty((b*tiles, c), dtype=torch.float32)
                _remember(_g65_outer_dw_kernel[(tiles, c//channels, b)](
                    dy, v, mixed, r, partial, h*w, v.stride(0), c, 64, channels, enable_fp_fusion=False))
                dw = partial.sum(0).to(weight.dtype)
        return dv, dm, dw, None


class _G65HyenaOuterGateFP32WeightFn(_G65HyenaOuterGateNormFn):
    # Autocast keeps the RMS weight in FP32. Never round it to the activation dtype.
    weight_dtype = torch.float32


def _cpu_bands(s, t, y, ignore, missing):
    missing = missing[..., None, None]
    valid = g59._valid_pixels(y.masked_fill(missing, 0), ignore)
    gt = valid & ~missing & (y > .5)
    p = t.float().sigmoid()
    keep = valid & t.isfinite() & s.isfinite() & (missing | (torch.where(gt, p, 1 - p) >= .25))
    roi = keep & ~missing & (gt | ((p > .15) & (p < .85)))
    return valid, gt, roi, keep & ~roi


def _cpu_totals(s, t, y, ignore, weights, missing, dtype=torch.float32):
    valid, gt, roi, bg = _cpu_bands(s, t, y, ignore, missing)
    p = torch.where(valid & t.isfinite(), t.float().sigmoid(), 0.)
    z = t.to(dtype) * .5
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    kl = bce(s.to(dtype) * .5, z.sigmoid(), reduction="none") - bce(z, z.sigmoid(), reduction="none")

    def total(x):
        return x.sum((-2, -1), dtype=dtype)

    return torch.stack((total(torch.where(roi, kl, 0.)) * (4 * weights),
                        total(torch.where(bg, kl, 0.)) * (4 * weights), total(roi), total(bg),
                        (p * gt).sum((-2, -1), dtype=torch.float64),
                        torch.where(gt, 1., p).sum((-2, -1), dtype=torch.float64),
                        total(gt), total(valid & (t > 0)),
                        total(valid), total(valid & ~t.isfinite())), -1)


class _MaskKL(torch.autograd.Function):
    """Weighted T=2 KL per endpoint. Only two inverse band counts per row survive forward."""

    @staticmethod
    def forward(ctx, s, t, y, ignore=None, sample_weights=None, missing=None, full_empty=False):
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
        dtype = torch.float64 if full_empty and not s.is_cuda and s.dtype == torch.float64 else torch.float32
        if s.is_cuda:
            grid = (triton.cdiv(n, 256), s.numel() // n)
            # Preserve the FP64 soft-IoU sums across both reduction levels.
            partial = s.new_empty((grid[1], grid[0], 10), dtype=torch.float64)
            _remember(_g65_kl_fwd[grid](s, t, y, ignore, weights, missing, partial, n, 256, num_warps=1))
            ctx.grid, ctx.n = grid, n
            totals = partial.sum(1).view(*shape, 10)
        else:
            totals = _cpu_totals(s, t, y, ignore, weights, missing, dtype)
        counts = totals[..., 2:]
        bands = counts[..., :2].to(dtype)
        # With one nonempty band it gets full weight. Empty rows have no gradient.
        active = (bands > 0).float()
        inv = active / bands.clamp_min(1) / active.sum(-1, keepdim=True).clamp_min(1)
        if full_empty:
            # On clean negatives ROI and background partition the whole frame.
            # Reuse both tile sums with the same divisor, including in backward.
            empty = (counts[..., 4] == 0) & ~missing
            inv = torch.where(empty.unsqueeze(-1), 1. / n, inv)
        ctx.save_for_backward(s, t, y, ignore, missing, inv * weights.unsqueeze(-1))
        ctx.mark_non_differentiable(counts)
        return (totals[..., :2].to(dtype) * inv).sum(-1), counts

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
            delta = ((s.to(w.dtype) * .5).sigmoid() - (t.to(w.dtype) * .5).sigmoid()) * (2 * w)
            ds = torch.where(w != 0, delta, 0.).to(s.dtype)
        return (ds,) + (None,) * (len(ctx.needs_input_grad) - 1)


def _endpoint_kd(mask, occ, tm, to, truth, *, group=None, valid_objects=None,
                 valid_frame_mask=None, supervise_frame_mask=None, ignore_pixel_mask=None,
                 unknown_void_frames=None, target_vanished=None, sample_weights=None, context_frame_mask=None,
                 label_valid_mask=None, unlabeled_kd_gate=False, hard_gt_only=False,
                 absent_mask_kl_weight: float = 0.0):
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
        use_absent = absent_mask_kl_weight > 0
        kl, counts = _MaskKL.apply(mask[:, 7::8], tm.detach(), truth[:, 7::8], ignore, sw, missing, use_absent)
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
                ok &= ~_walnut_flags(flags[:, 7::8, None], void=True)
        eligible = ok & supervised[:, 7::8, None]
        full = valid == mask.size(-1) * mask.size(-2)
        visible = eligible & (gt > 0) & (prob >= g62.OCC_VIS_MIN)
        absent = eligible & (gt == 0) & full & (prob <= OCC_ABS_MAX) & (
            pred < g62.ABS_FG_AREA_MAX * valid)
        mg = visible & (ramp > 0) & (nr + nb > 0)
        if use_absent:
            # Occupancy tolerates small islands. For negative pixel targets
            # require no teacher foreground and exclude missing-label rows.
            clean_empty = absent & (pred == 0) & (nr + nb == valid)
        if unlabeled_kd_gate and label_valid_mask is not None:
            # Any active sibling's ignore vetoes the sparse frame. Padding
            # may be entirely ignored and must not veto the real objects.
            complete = full if valid_objects is None else full | ~valid_objects[:, None].bool()
            extra = ok & missing & complete.all(-1, keepdim=True)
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
        if use_absent:
            # Normalize independently so the coefficient also scales batches
            # containing only absent examples. Share the same DDP collective.
            sums = torch.cat((sums, torch.where(clean_empty, kl, 0.).sum((0, 2))[None]))
            den = torch.cat((den, (clean_empty * sw).sum((0, 2))[None]))
            mg = mg | clean_empty
        if group is not None:
            heads = len(sums)
            packed = torch.cat((sums.detach(), den))
            dist.all_reduce(packed, group=group)
            sums = packed[:heads] + (sums - sums.detach()) * dist.get_world_size(group)
            den = packed[heads:]
        mask_kl, occ_bce, *empty_kl = (sums / torch.where(den > 0, den, 1.)).unbind()
        if use_absent:
            mask_kl = mask_kl + absent_mask_kl_weight * empty_kl[0]
        return g59.EndpointKD(mask_kl, occ_bce, iou.float(), mg, og)


_HRING_KERNELS = {"_g65_hring_tuple_fwd_kernel", "_g65_hring_tuple_bwd_dh_kernel",
                  "_g65_hring_tuple_bwd_dk_kernel"}
_SHORT_KERNELS = {"_g65_short3_fwd_kernel", "_g65_short3_bwd_kernel"}
_OUTER_KERNELS = {"_g65_outer_fwd_kernel", "_g65_outer_bwd_kernel", "_g65_outer_dw_kernel"}
_KV_KERNELS = {"_kv_pack_fwd_kernel", "_kv_pack_bwd_kernel", "_kv_materialize_slots_kernel"}
_ROLLOUT_KERNELS = _HRING_KERNELS | _SHORT_KERNELS | _OUTER_KERNELS | _KV_KERNELS
_KL_KERNELS = {"_g65_kl_fwd", "_g65_kl_bwd"}


def _valid_kernel_set(names, *, rollout=True):
    required = _KL_KERNELS | (_ROLLOUT_KERNELS if rollout else set())
    return required <= names <= required | {"_g65_repair_counts"}


def audit_sm103a():
    """Assemble the actual G65 runtime specializations under all three policies."""
    audit = g62._bind(g63b._audit_ptx, _WORK=_WORK)
    # Unit tests audit individual families. Benchmark sections separately
    # enforce the required coverage for their own execution mode.
    names = set(_PTX)
    if (names not in (_HRING_KERNELS, _SHORT_KERNELS, _OUTER_KERNELS, _KV_KERNELS)
            and not _valid_kernel_set(names, rollout=bool(names & _ROLLOUT_KERNELS))):
        raise RuntimeError("missing G65 kernel executions")
    rows = []
    for name, variants in sorted(_PTX.items()):
        for obj in variants.values():
            if obj.n_spills:
                raise RuntimeError(f"{name} runtime spills")
            rows.append(audit(name, obj.asm["ptx"]))
    return rows


class _TrainBatchFields(NamedTuple):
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
    hard_gt_only: bool | None = False
    unknown_void_frames: torch.Tensor | None = None
    target_vanished: torch.Tensor | None = None

    def hard_only(self, bridge):
        return bridge.hard_gt_only or self.hard_gt_only is True


class _TrainBatch(_TrainBatchFields):
    __slots__ = ()

    def __new__(cls, frames, prompt, target_masks, valid_objects=None, valid_frame_mask=None,
                supervise_frame_mask=None, ignore_pixel_mask=None, sample_weights=None, distractor_mask=None,
                context_frame_mask=None, label_valid_mask=None, hard_gt_only=False, unknown_void_frames=None,
                target_vanished=None):
        hard_gt_only = None if hard_gt_only is None else _cfg_bool(hard_gt_only, "hard_gt_only")
        return super().__new__(cls, frames, prompt, target_masks, valid_objects, valid_frame_mask,
                               supervise_frame_mask, ignore_pixel_mask, sample_weights, distractor_mask,
                               context_frame_mask, label_valid_mask, hard_gt_only,
                               _walnut_flags(unknown_void_frames, void=True), _walnut_flags(target_vanished, void=True))

    @classmethod
    def _make(cls, iterable):
        # namedtuple._replace otherwise bypasses __new__, including on Stage3View.
        values = tuple(iterable)
        if len(values) != len(cls._fields):
            raise TypeError(f"expected {len(cls._fields)} arguments, got {len(values)}")
        return cls(*values)

    def chunk(self, index):
        if not 0 <= index < self.frames.size(1) // 16:
            raise IndexError(index)
        fixed = {"prompt", "valid_objects", "sample_weights", "hard_gt_only"}
        fields = {}
        for name, t in self._asdict().items():
            if name not in fixed and t is not None:
                if t.shape[:2] != self.frames.shape[:2]:
                    raise ValueError(f"expected {name} [B,T,...]")
                fields[name] = t[:, index*16:(index+1)*16]
        return self._replace(**fields)

    def options(self):
        return dict(zip(self._fields[3:], self[3:], strict=True))

    def prepare(self, bridge):
        return bridge._prepare_chunk(self.frames, self.prompt, self.valid_frame_mask, self.valid_objects,
                                     context_frame_mask=self.context_frame_mask,
                                     label_valid_mask=self.label_valid_mask,
                                     ignore_pixel_mask=self.ignore_pixel_mask)


_RolloutChunks = int | str | tuple[int, ...] | list[int]
_CHUNK_ERROR = "rollout_chunks must be 1, 3, 4, 'auto', or a subset of (3, 4)"


def _normalize_rollout_chunks(value):
    if type(value) is str:
        if value == "auto":
            return (3, 4)
        raise ValueError(_CHUNK_ERROR)
    if type(value) in (tuple, list):
        if (not value or any(type(c) is not int or c not in (3, 4) for c in value)
                or len(set(value)) != len(value)):
            raise ValueError(_CHUNK_ERROR)
        return value[0] if len(value) == 1 else (3, 4)
    chunks = _cfg_scalar(value, "rollout_chunks")
    _rollout_length(chunks)
    return chunks


def _resolve_chunks(frames, chunks):
    if isinstance(chunks, int):
        return chunks
    if frames.ndim != 5 or frames.shape[1] % 16 or frames.shape[1] // 16 not in chunks:
        raise ValueError("expected frames [B,16*rollout_chunks,3,H,W]")
    return frames.shape[1] // 16


def _prepare_chunk(frames, prompt, valid_frame_mask=None, valid_objects=None, *,
                   context_frame_mask=None, label_valid_mask=None, ignore_pixel_mask=None, rollout_chunks=1):
    """Decode failures end the causal prefix. Missing annotations do not."""
    if isinstance(rollout_chunks, tuple):
        rollout_chunks = _resolve_chunks(frames, rollout_chunks)
    if frames.ndim != 5 or frames.shape[1:3] != (_rollout_length(rollout_chunks), 3):
        raise ValueError("expected frames [B,16*rollout_chunks,3,H,W]")
    b, t, _, h, w = frames.shape
    if min(b, h, w) <= 0:
        raise ValueError("expected nonempty rollout batch and spatial dimensions")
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


def _ddp_warmup_steps(rollout_chunks):
    # Each chunk completes one backward on both reducers.
    return (_DDP_WARMUP + rollout_chunks - 1) // rollout_chunks


def _rollout_length(chunks):
    if type(chunks) is not int or chunks not in (1, 3, 4):
        raise ValueError(_CHUNK_ERROR)
    return 16 * chunks


def _sink_attention(qm, queries, keys, values, coarse):
    """A zero-mass extra attention option. Keep the native spatial read bit-exact at init."""
    spatial = type(qm)._cross_attn(qm, queries, keys, values, coarse)
    return g63b._provider()._qm_absent_sink_blend_torch(
        qm.ca_q(queries), qm.absent_null_sink, coarse.float().sigmoid(), spatial)


def _ablation_scalar(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real scalar")
    value = float(value)
    if positive and value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


def _ablation_settings(freeze, sink, bias, scale):
    bias = _ablation_scalar(bias, "gdn2_l5_occ_freeze_init_bias")
    scale = _ablation_scalar(scale, "qm_absent_null_sink_lr_scale", positive=True)
    if not freeze and bias != 0.:
        raise ValueError("gdn2_l5_occ_freeze_init_bias requires gdn2_l5_soft_occ_freeze")
    if not sink and scale != 1.:
        raise ValueError("qm_absent_null_sink_lr_scale requires qm_absent_null_sink")
    return bias, scale


def _ablation_slots(module, names):
    """Record only registrations that will be replaced during promotion."""
    slots = {}
    for name in names:
        if name in module._buffers:
            slots[name] = ("buffer", module._buffers[name], name not in module._non_persistent_buffers_set)
        elif module._parameters.get(name) is None:
            slots[name] = ("param_none" if name in module._parameters else "absent", None, False)
    return slots, tuple(module._buffers)


def _restore_slots(module, slots):
    registrations, order = slots
    for name, (kind, original, persistent) in registrations.items():
        if name == "absent_null_sink":
            vars(module).pop("_g65_absent_null_sink_lr_scale", None)
        if kind == "param_none":
            # Optimizer checkpoints are positional, including across leases.
            module._parameters[name] = None
            continue
        module._parameters.pop(name, None)
        if kind == "buffer":
            module.register_buffer(name, original, persistent=persistent)
    if tuple(module._buffers) != order:
        restored = {key: module._buffers[key] for key in order if key in module._buffers}
        restored.update(module._buffers)
        module._buffers.clear()
        module._buffers.update(restored)


def _enable_ablation_grads(module, names, stack=None):
    for name in names:
        param = getattr(module, name)
        if not param.requires_grad:
            if stack is not None:
                stack.callback(param.requires_grad_, False)
            param.requires_grad_(True)


def _register_sink(raw, *, lr_scale=1.0):
    lr_scale = _ablation_scalar(lr_scale, "qm_absent_null_sink_lr_scale", positive=True)
    qm = raw.qm_refiner
    _validate_live_ablations(raw, freeze=False, sink=True, bias=0.)
    if qm._parameters.get("absent_null_sink") is None:
        value = qm._buffers.get("absent_null_sink")
        if value is None:
            value = qm.base_queries.new_zeros(qm.d_q)
        else:
            value = value.detach().clone()
        if "absent_null_sink" in qm._buffers:
            del qm.absent_null_sink
        qm.register_parameter("absent_null_sink", torch.nn.Parameter(value))
    g63b._tag_sink(qm, lr_scale)
    return qm


class _PickledMethod:
    """Rebuild a live MethodType from its function and the deserialized child."""

    def __init__(self, method):
        self.method = method

    def __reduce__(self):
        return self.method.__func__.__get__, (self.method.__self__,)


def _ablation_getstate(module, name):
    # The training/streaming providers check bound method identity. Only
    # substitute its pickle representation in the child's copied state.
    state = type(module).__getstate__(module)
    method = state.get(name)
    if isinstance(method, types.MethodType) and method.__self__ is module:
        state[name] = _PickledMethod(method)
    return state


def _install_sink(raw, stack=None, *, lr_scale=1.0):
    from types import MethodType
    qm = _register_sink(raw, lr_scale=lr_scale)
    attention = MethodType(_sink_attention, qm)
    if stack is None:
        qm._cross_attn = attention
        qm.__getstate__ = partial(_ablation_getstate, qm, "_cross_attn")
    else:
        stack.enter_context(patch.object(qm, "_cross_attn", attention))


def _anchor_prepared_sink(qm, args, out):
    # DDP still owns this parameter after native attention has been restored.
    if (torch.is_grad_enabled() and qm.absent_null_sink.requires_grad
            and qm._cross_attn.__func__ is type(qm)._cross_attn):
        anchor = qm.absent_null_sink.reshape(-1)[:0].sum()
        return (out[0] + anchor.to(out[0].dtype), *out[1:])


def _retain_prepared_sink(qm):
    qm._g65_sink_anchor = qm.register_forward_hook(_anchor_prepared_sink)


_mid_occ_reduce_forward = g63b._mid_occ_reduce_forward


_FREEZE_NAMES = ("occ_freeze_scale", "occ_freeze_bias")


def _freeze_block(raw):
    _, block, _ = g63b._ablation_parts(raw)
    if (getattr(block, "kind", None) != "G"
            or getattr(getattr(raw, "mid_corr_block", None), "mf_bank", None) is None):
        raise ValueError("soft freeze requires GDN2 block 5 and midpoint occupancy")
    return block


def _validate_live_ablations(raw, freeze, sink, bias):
    if sink:
        qm = raw.qm_refiner
        token = getattr(qm, "absent_null_sink", None)
        if token is not None:
            g63b._validate_ablation_value(token, _ABLATION_KEYS[0], qm.d_q, device=qm.base_queries.device)
    if freeze:
        mixer = _freeze_block(raw).mixer
        for key, name in zip(_FREEZE_NAMES, _ABLATION_KEYS[1:], strict=True):
            value = getattr(mixer, key, None)
            if value is not None:
                g63b._validate_ablation_value(value, name, device=mixer.d_skip.device)
        if getattr(mixer, "occ_freeze_bias", None) is None:
            # Match the actual destination cast without reading back a CUDA tensor.
            value = torch.tensor(bias, dtype=mixer.d_skip.dtype, device="cpu")
            if not value.float().isfinite():
                raise ValueError("gdn2_l5_occ_freeze_init_bias must be finite in the parameter dtype and FP32")


def _register_soft_freeze(raw, *, init_bias=0.0, tensors=None):
    mixer = _freeze_block(raw).mixer
    bias = _ablation_scalar(init_bias, "gdn2_l5_occ_freeze_init_bias")
    _validate_live_ablations(raw, freeze=True, sink=False, bias=bias)
    for key, default in zip(_FREEZE_NAMES, (1., bias), strict=True):
        source = None if tensors is None else tensors[f"blocks.5.mixer.{key}"]
        param = mixer._parameters.get(key)
        if param is None:
            value = mixer._buffers.get(key)
            if value is None:
                value = mixer.d_skip.new_tensor(default)
                if source is not None:
                    value = value.to(source.dtype).reshape(source.shape)
            else:
                value = value.detach().clone()
            if key in mixer._buffers:
                delattr(mixer, key)
            param = torch.nn.Parameter(value)
            mixer.register_parameter(key, param)
        param._g65_ablation_param = True
        param._no_weight_decay = True
        if source is not None:
            with torch.no_grad():
                param.copy_(source.reshape_as(param))


def _anchor_prepared_soft_freeze(block, args, out):
    mixer = block.mixer
    if torch.is_grad_enabled() and not mixer.use_occ_freeze:
        anchor = (mixer.occ_freeze_scale.reshape(-1)[:0].sum()
                  + mixer.occ_freeze_bias.reshape(-1)[:0].sum())
        if isinstance(out, tuple):
            return (out[0] + anchor.to(out[0].dtype), *out[1:])
        return out + anchor.to(out.dtype)


def _retain_prepared_soft_freeze(block):
    block._g65_freeze_anchor = block.register_forward_hook(_anchor_prepared_soft_freeze)


def _soft_freeze(raw, stack=None, *, tensors=None, init_bias=0.0):
    block = _freeze_block(raw)
    mixer, mid = block.mixer, raw.mid_corr_block
    # Track the weights of a newly enabled gate even when DDP already owns them.
    installed = []
    for key in _FREEZE_NAMES:
        existing = mixer._parameters.get(key) is not None
        if not mixer.use_occ_freeze or not existing:
            installed.append(f"blocks.5.mixer.{key}")
    if stack is not None:
        stack.callback(_restore_slots, mixer, _ablation_slots(mixer, _FREEZE_NAMES))
    _register_soft_freeze(raw, init_bias=init_bias, tensors=tensors)
    # A restored mixer may still have stale dispatch flags on its block.
    flags = ["_gdn2_accepts_occ_freeze"]
    if "occ_logit" in inspect.signature(mixer._forward_from_qkv).parameters:
        flags.append("_gdn2_qkv_accepts_occ_freeze")
    for flag in flags:
        if getattr(block, flag, False) is not True:
            if stack is None:
                setattr(block, flag, True)
            else:
                stack.enter_context(patch.object(block, flag, True, create=True))
    if getattr(mid, "mem_quality", None) is None and not getattr(mid.forward, "_g65_mid_occ_reduced", False):
        wrapped = types.MethodType(_mid_occ_reduce_forward, mid)
        if stack is None:
            mid.forward = wrapped
            mid.__getstate__ = partial(_ablation_getstate, mid, "forward")
        else:
            stack.enter_context(patch.object(mid, "forward", wrapped))
    if not mixer.use_occ_freeze:
        if stack is None:
            mixer.use_occ_freeze = True
        else:
            stack.enter_context(patch.object(mixer, "use_occ_freeze", True))
    return tuple(installed)


def _finite_update(ok, new, old):
    return torch.where(ok.view(-1, *([1] * (new.ndim - 1))), new, old)


_RESET_GUARDS = ContextVar("g65_reset_guards", default=frozenset())


class _ZeroInvalidRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, ok):
        ctx.save_for_backward(ok)
        return _finite_update(ok, value, 0.)

    @staticmethod
    def backward(ctx, grad):
        ok, = ctx.saved_tensors
        return _finite_update(ok, grad, 0.), None


def _zero_invalid_rows(value, ok):
    return value if ok is None else _ZeroInvalidRows.apply(value, ok)


class _MFTileSumCPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # Triton's interpreter uses NumPy's reduction order over all 64 lanes.
        ctx.orig_len = x.size(-1)
        padded = F.pad(x, (0, 64 - ctx.orig_len)) if ctx.orig_len < 64 else x
        return torch.from_numpy(np.sum(padded.detach().numpy(), axis=-1, keepdims=True))

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.expand(*grad_output.shape[:-1], ctx.orig_len).contiguous()


class _MFExp2CPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # Match the Triton interpreter's FP32 rounding at BF16 midpoints.
        y = torch.from_numpy(np.exp2(x.detach().numpy()))
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        return grad_output * y * math.log(2.0)


class _MFLog2CPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.from_numpy(np.log2(x.detach().numpy()))

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output / (x * math.log(2.0))


def _mf_exp2(x):
    return torch.exp2(x) if x.is_cuda else _MFExp2CPU.apply(x)


def _mf_log2(x):
    return torch.log2(x) if x.is_cuda else _MFLog2CPU.apply(x)


def _mf_tile_sum(x):
    if not x.is_cuda:
        return _MFTileSumCPU.apply(x)
    if x.size(-1) < 64:
        x = F.pad(x, (0, 64 - x.size(-1)))
    while x.size(-1) > 1:
        x = x[..., ::2] + x[..., 1::2]
    return x


@triton.jit
def _kv_read_slot(BaseK, BaseV, ChunkK, ChunkV, Owner, bh, s, j, Heads, T, LD, HAS_BASE: tl.constexpr):
    own = tl.load(Owner + (bh // Heads).to(tl.int64) * 15 + s)
    if (own >= 0) & (own < T):
        idx = (bh.to(tl.int64) * T + own) * LD + j
        k = tl.load(ChunkK + idx, j < LD, 0.)
        v = tl.load(ChunkV + idx, j < LD, 0.)
    else:
        idx = (bh.to(tl.int64) * 15 + s) * LD + j
        limit = tl.where(own < 0, LD, 0)
        k = tl.load(BaseK + idx, (j < limit) & HAS_BASE, 0.)
        v = tl.load(BaseV + idx, (j < limit) & HAS_BASE, 0.)
    return k, v


@triton.jit
def _kv_pack_fwd_kernel(PK, PV, BaseK, BaseV, ChunkK, ChunkV, Owner, K, V,
                        Heads, T, PD, LD, N, HAS_BASE: tl.constexpr, BLOCK: tl.constexpr):
    tile, bh = tl.program_id(0), tl.program_id(1)
    # Tile counts fit the launch grid. Element pitches can exceed INT32_MAX.
    PD, LD = tl.cast(PD, tl.int64), tl.cast(LD, tl.int64)
    prompt_tiles = tl.cdiv(PD, BLOCK).to(tl.int32)
    out = bh.to(tl.int64) * (PD + N * LD)
    if tile < prompt_tiles:
        j = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        idx = bh.to(tl.int64) * PD + j
        tl.store(K + out + j, tl.load(PK + idx, j < PD, 0.), j < PD)
        tl.store(V + out + j, tl.load(PV + idx, j < PD, 0.), j < PD)
    else:
        tiles = tl.cdiv(LD, BLOCK).to(tl.int32)
        s = (tile - prompt_tiles) // tiles
        j = ((tile - prompt_tiles) % tiles).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        k, v = _kv_read_slot(BaseK, BaseV, ChunkK, ChunkV, Owner, bh, s, j, Heads, T, LD, HAS_BASE)
        dst = out + PD + s * LD + j
        tl.store(K + dst, k, j < LD)
        tl.store(V + dst, v, j < LD)


@triton.jit
def _kv_pack_bwd_kernel(DK, DV, Owner, DPK, DPV, DChunkK, DChunkV, Heads, T, PD, LD, N,
                        NEED_PK: tl.constexpr, NEED_PV: tl.constexpr, BLOCK: tl.constexpr):
    tile, bh = tl.program_id(0), tl.program_id(1)
    # Tile counts fit the launch grid. Element pitches can exceed INT32_MAX.
    PD, LD = tl.cast(PD, tl.int64), tl.cast(LD, tl.int64)
    prompt_tiles = tl.cdiv(PD, BLOCK).to(tl.int32)
    src = bh.to(tl.int64) * (PD + N * LD)
    if tile < prompt_tiles:
        j = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        idx = bh.to(tl.int64) * PD + j
        if NEED_PK:
            tl.store(DPK + idx, tl.load(DK + src + j, j < PD, 0.), j < PD)
        if NEED_PV:
            tl.store(DPV + idx, tl.load(DV + src + j, j < PD, 0.), j < PD)
    else:
        tiles = tl.cdiv(LD, BLOCK).to(tl.int32)
        s = (tile - prompt_tiles) // tiles
        own = tl.load(Owner + (bh // Heads).to(tl.int64) * 15 + s)
        # Each tick wrote exactly one slot per row. Live owners are unique,
        # and the dependency edge serializes additions across ticks.
        if (own >= 0) & (own < T):
            j = ((tile - prompt_tiles) % tiles).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            idx = (bh.to(tl.int64) * T + own) * LD + j
            pos = src + PD + s * LD + j
            dk = tl.load(DChunkK + idx, j < LD, 0.).to(tl.float32)
            dv = tl.load(DChunkV + idx, j < LD, 0.).to(tl.float32)
            tl.store(DChunkK + idx, dk + tl.load(DK + pos, j < LD, 0.).to(tl.float32), j < LD)
            tl.store(DChunkV + idx, dv + tl.load(DV + pos, j < LD, 0.).to(tl.float32), j < LD)


@triton.jit
def _kv_materialize_slots_kernel(BaseK, BaseV, ChunkK, ChunkV, Owner, K, V,
                                 Heads, T, LD, HAS_BASE: tl.constexpr, BLOCK: tl.constexpr):
    bh, s = tl.program_id(1), tl.program_id(2)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    k, v = _kv_read_slot(BaseK, BaseV, ChunkK, ChunkV, Owner, bh, s, j, Heads, T, LD, HAS_BASE)
    idx = (bh.to(tl.int64) * 15 + s) * LD + j
    tl.store(K + idx, k, j < LD)
    tl.store(V + idx, v, j < LD)


class _KVChunk:
    """Append-only writes. Autograd retains only owner snapshots and per-task gradients."""

    def __init__(self, base_k, base_v, kh, length, first):
        b, heads, lk, d = kh.shape
        shape = (b, heads, length, lk, d)
        self.k, self.v = kh.new_empty(shape), kh.new_empty(shape)
        if (base_k is None) != (base_v is None):
            raise ValueError("expected paired KV base tensors")
        self.has_base = base_k is not None
        self.base = (base_k, base_v) if self.has_base else (self.k, self.v)
        self.owner = kh.new_full((b, 15), -1, dtype=torch.int32)
        self.dep = kh.new_zeros(1)
        self.first = first
        self.bwd_tasks: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def pack(self, pk, pv, kh, vh, slot, u, n):
        previous = self.owner
        self.owner = previous.scatter(1, slot[:, None], u)
        try:
            keys, values, self.dep = _G65KVPackStepFn.apply(pk, pv, kh, vh, self.dep, self, u, n)
        except BaseException:
            self.owner = previous
            raise
        return keys, values

    def _validate_storage(self, *operands):
        if self.k.ndim != 5 or not self.k.numel():
            raise ValueError("expected nonempty KV chunk")
        b, heads, _, lk, d = self.k.shape
        base_shape = (b, heads, 15, lk, d) if self.has_base else self.k.shape
        if (self.v.shape != self.k.shape or self.owner.shape != (b, 15) or self.owner.dtype != torch.int32
                or self.owner.device != self.k.device or not self.owner.is_contiguous()
                or len(self.base) != 2 or any(x is None or x.shape != base_shape for x in self.base)
                or self.k.dtype not in _ROLLOUT_DTYPES
                or any(x.device != self.k.device or x.dtype != self.k.dtype
                       or x.layout != torch.strided or not x.is_contiguous()
                       for x in (self.k, self.v, *self.base, *operands))):
            raise ValueError("invalid KV pack geometry, layout, device or dtype")

    def materialize(self):
        self._validate_storage()
        b, heads, length, lk, d = self.k.shape
        shape = (b, heads, 15, lk, d)
        sk, sv = self.k.new_empty(shape), self.v.new_empty(shape)
        with torch.cuda.device(self.k.device):
            _remember(_kv_materialize_slots_kernel[(triton.cdiv(lk*d, 256), b*heads, 15)](
                *self.base, self.k, self.v, self.owner, sk, sv, heads, length, lk*d, self.has_base, 256))
        return sk, sv


class _G65KVPackStepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pk, pv, kh, vh, dep, chunk, u, n):
        if (chunk.k.ndim != 5 or pk.ndim != 4 or not chunk.k.numel() or not pk.numel()
                or type(n) is not int or not 0 <= n <= 15
                or type(u) is not int or not 0 <= u < chunk.k.size(2)):
            raise ValueError("expected nonempty KV inputs and valid slot and chunk indices")
        b, heads, length, lk, d = chunk.k.shape
        chunk._validate_storage(pk, pv, kh, vh, dep)
        if (pk.shape != (b, heads, pk.size(2), d) or pv.shape != pk.shape
                or kh.shape != (b, heads, lk, d) or vh.shape != kh.shape):
            raise ValueError("invalid KV pack geometry, layout, device or dtype")
        chunk.k[:, :, u].copy_(kh)
        chunk.v[:, :, u].copy_(vh)
        shape = (b, heads, pk.size(2) + n*lk, d)
        keys, values = kh.new_empty(shape), vh.new_empty(shape)
        pd, ld = pk.size(2)*d, lk*d
        ctx.grid = (triton.cdiv(pd, 256) + n*triton.cdiv(ld, 256), b*heads)
        ctx.args = heads, length, pd, ld, n
        ctx.shapes = pk.shape, chunk.k.shape
        ctx.dtype = kh.dtype
        ctx.u, ctx.first, ctx.bwd_tasks = u, chunk.first, chunk.bwd_tasks
        ctx.save_for_backward(chunk.owner)
        ctx.set_materialize_grads(False)
        with torch.cuda.device(kh.device):
            _remember(_kv_pack_fwd_kernel[ctx.grid](
                pk, pv, *chunk.base, chunk.k, chunk.v, chunk.owner, keys, values, *ctx.args, chunk.has_base, 256))
        return keys, values, dep

    @staticmethod
    def backward(ctx, dk, dv, ddep):
        owner, = ctx.saved_tensors
        prompt_shape, shape = ctx.shapes
        # Nested backward must leave the outer task's partial sums intact.
        # Capture records both zero fills. The completion callback only drops
        # Python references, including when pruning skips the first write.
        task_id = torch._C._current_graph_task_id()
        tasks = ctx.bwd_tasks
        if task_id not in tasks:
            retire = partial(tasks.pop, task_id, None)
            # The engine discards queued callbacks on an exception. Also
            # retire the scratch when that callback itself is discarded.
            weakref.finalize(retire, tasks.pop, task_id, None)
            torch.autograd.Variable._execution_engine.queue_callback(retire)
            tasks[task_id] = (owner.new_zeros(shape, dtype=ctx.dtype), owner.new_zeros(shape, dtype=ctx.dtype))
        ck, cv = tasks[task_id]
        npk, npv, nk, nv, ndep = ctx.needs_input_grad[:5]
        dpk = dpv = None
        if dk is not None or dv is not None:
            dk = dk.contiguous() if dk is not None else torch.zeros_like(dv, memory_format=torch.contiguous_format)
            dv = dv.contiguous() if dv is not None else torch.zeros_like(dk)
            dpk = dk.new_empty(prompt_shape) if npk else None
            dpv = dv.new_empty(prompt_shape) if npv else None
            with torch.cuda.device(dk.device):
                _remember(_kv_pack_bwd_kernel[ctx.grid](
                    dk, dv, owner, dpk if npk else dk, dpv if npv else dv, ck, cv, *ctx.args, npk, npv, 256))
        if ctx.u == ctx.first:
            tasks.pop(task_id)
        if ndep and ddep is None:
            ddep = owner.new_zeros(1, dtype=ctx.dtype)
        # Earlier ticks cannot refer to this owner again.
        return (dpk, dpv, ck[:, :, ctx.u] if nk else None, cv[:, :, ctx.u] if nv else None,
                ddep if ndep else None, None, None, None)


class _Rollout:
    """Per-clip G63B controller with differentiable T=1 transitions.

    The eval streamer freezes parameters and overwrites workspaces saved by
    autograd. Borrow its controller, decoder and memory decisions with private
    bindings, use PyTorch training ops for the mixers and keep no stream on
    the bridge between draws.
    """

    def __init__(self, raw, freeze=False):
        from gb300_speedup_lab.walnut_h4k4_lab import stateful_streaming_128m as ss
        self.ss = ss
        self.g = g = g63b._provider()
        self.model = raw
        self.freeze = freeze
        controller = dict(g63b.FULL_CONTROLLER)
        pool = controller.pop("pool_kv")
        self.cfg = g.G28B2StreamConfig(**controller, mf_num_mature=4,
            asym_kv_mode="pool_t_gt_0" if pool else "match_causal_full",
            compile_regions=False, cuda_graph=False)
        self._failed = False
        self.step_idx = 0
        self.step_t = torch.zeros(1, device=next(raw.parameters()).device, dtype=torch.long)
        self.dec_state = g._DecoderState()
        self._engine_coord_cache, self._engine_yx_cache, self._engine_base_yx_cache = {}, {}, {}
        self.rope_q_table, self.rope_k_table = {}, {}
        self.kv, self.hyena, self.gdn = {}, {}, {}
        self._kv_chunks = {}
        self._chunk_len = self._chunk_tick = None
        self._kv_heads = {}
        self._prompt_ok = None
        self.qm_state = self.qm_seed = self.ic2_slots = self.bank = None
        self.mf_state = self.motion_state = self.mf_reliability = None
        self.phi0_mid = self.phi_prev_mid = self.m0_2ch_mid = None
        self._dec_top_fn = self._dec_bot_fn = None
        self._prompt_area_t = None
        self.ddp_anchors = ()
        self.recompute = False
        self.object_streams = ()
        self._shared_stem = None
        engine = g.G28B2SlimB128MStreamEngine
        # Only bind pure/reference paths. The inference-only fused kernels
        # for these operators have no registered backward.
        for name in ("_get_engine_coords", "_get_engine_yx", "_get_engine_base_yx",
                     "_get_step_rope", "_dynamic_kv_stride", "_bind_prompt_mask",
                     "_ensure_mf_state"):
            setattr(self, name, getattr(engine, name).__get__(self))
        # PR-2K registers training backward for Q2 anchor, local 4D/2D
        # correlation, IC2 statistics and bilinear upsampling. Avoid the
        # unfolded neighborhood and quadratic reference activations on SM103.
        self.fast_corr = _sm103(self.step_t.device) and raw.config.d_model == 1024
        # G28 checks prompt projections eagerly. The rollout also records
        # reset inside a graph, so its checks must stay on device.
        def check_prompt(name, *values):
            ok = torch.stack([g._finite_rows(x) for x in values]).all(0)
            self._record_prompt(name, ok)

        self._check_prompt = check_prompt
        self._motion = g62._bind(engine._motion_gate_step, _require_finite_prompt=check_prompt).__get__(self)
        for name in ("_s8_anchor_corr_step_owned", "_decoder_step"):
            setattr(self, name, g62._bind(getattr(engine, name), _require_finite_prompt=check_prompt).__get__(self))
        self._iter_corr_2pass_step = g62._bind(engine._iter_corr_2pass_step, _require_finite_prompt=check_prompt,
            _HAS_TRITON=self.fast_corr).__get__(self)
        self._anchor = g62._bind(engine._anchor_cv_step, _HAS_TRITON=self.fast_corr).__get__(self)
        self._adj = g62._bind(engine._adj_corr_step, _HAS_TRITON=self.fast_corr).__get__(self)
        self._mid_trunk_step = g62._bind(engine._mid_trunk_step, _require_finite_prompt=check_prompt,
            **({} if self.fast_corr else {"_ck_mod": None})).__get__(self)
        self._mf_slot_copy_inplace = g62._bind(engine._mf_slot_copy_inplace, _HAS_TRITON=False).__get__(self)
        self._mf_step = g62._bind(engine._mf_bank_step, _ck_mod=None, _require_finite_prompt=check_prompt,
                                  g28b2_mf_bank_stream_t1=self._read_bank).__get__(self)

    @staticmethod
    def _norm(module, x, dt):
        return module(x).to(dt)

    def _lin(self, x, module, dt):
        y = module(x).to(dt)
        if not self.step_idx and self._prompt_ok is not None:
            rows = y.reshape(self.rows.numel(), -1)
            y = self._prompt_projection("mid projection", rows).view_as(y)
        return y

    def _adj_corr_step(self, module, prev, cur, dt):
        return self._adj(module, prev.clone(), cur, dt)

    def _anchor_cv_step(self, *args):
        if self.recompute and not self.fast_corr:
            return torch.utils.checkpoint.checkpoint(self._anchor, *args, use_reentrant=False,
                                                     preserve_rng_state=False)
        return self._anchor(*args)

    @staticmethod
    def _mf_read(q, keys, masks, prev, best, wp, wb, scale, dust, pmid, *,
                 fg_thresh=.05, scale_norm_dustbin=False):
        # The controller supplies two valid slots and token-adjusted dust.
        # Gather before the ring mutates. Both slots may refer to one key.
        b, n, c = q.shape
        rows = torch.arange(b, device=q.device)
        with torch.autocast(q.device.type, enabled=False):
            kp, kb = (keys[rows, slot.long()] for slot in (prev, best))
            mp, mb = (masks[rows, slot.long()].float() for slot in (prev, best))
            if q.is_cuda and q.dtype == torch.bfloat16 and c <= 128 and not masks.requires_grad:
                from second_opt.vos.corr_kernels import triton_mf_bank_flash_q2

                # Q2 indexes queries and keys in one time axis. Only row 0
                # contributes to the loss. Its backward scatters into both
                # key rows, while confidence weighting stays differentiable.
                phi = torch.stack((q, kp, kb), 1)
                mem = torch.stack((torch.zeros_like(mp), mp, mb), 1)
                tp = torch.ones((b, 3), dtype=torch.int32, device=q.device)
                result = triton_mf_bank_flash_q2(
                    phi, mem, tp, tp + 1, wp[:, None].expand_as(tp), wb[:, None].expand_as(tp),
                    scale, dust, fg_thresh=fg_thresh)
                fields = ("p_warp_mf", "f_warp_mf", "fg_bg_margin", "s_fg", "p_dust_mf")
                return torch.cat((*[result[key][:, 0] for key in fields], pmid[..., None].to(q.dtype)), -1)

            # Differentiable CPU counterpart of the two Q2 passes. Seed the
            # online softmax with dust, and round only the feature-dot
            # probabilities to the activation dtype before accumulation.
            log2e = math.log2(math.e)
            scale2, dust2 = scale.float() * log2e, dust.float() * log2e
            maximum = dust2.expand(b, n, 1)
            denom = torch.ones_like(maximum)
            sums = [q.new_zeros((b, n, 2), dtype=torch.float32) for _ in range(2)]
            features = torch.zeros_like(q, dtype=torch.float32)
            peaks = [torch.full_like(maximum, -torch.inf) for _ in range(2)]
            query = q.float()
            for half, (key, mask, weight) in enumerate(((kp, mp, wp), (kb, mb, wb))):
                for start in range(0, n, 64):
                    tile = key[:, start:start+64].float()
                    values = mask[:, start:start+64]
                    cos = torch.bmm(query, tile.transpose(1, 2))
                    fg = values[:, None, :, 1] * weight[:, None, None] > fg_thresh
                    for i, valid in enumerate((fg, ~fg)):
                        peak = cos.masked_fill(~valid, -torch.inf).max(-1, keepdim=True).values
                        peaks[i] = torch.where(peak > peaks[i], peak, peaks[i])
                    logits = cos * scale2
                    new_max = torch.maximum(maximum, logits.amax(-1, keepdim=True))
                    alpha = _mf_exp2(maximum - new_max)
                    p = _mf_exp2(logits - new_max)
                    denom = denom * alpha + _mf_tile_sum(p)
                    features = torch.baddbmm(features * alpha, p.to(q.dtype).float(), tile)
                    sums = [s * alpha for s in sums]
                    sums[half] = sums[half] + torch.cat(
                        [_mf_tile_sum(p * values[:, None, :, j]) for j in range(2)], -1)
                    maximum = new_max
            inv = denom.reciprocal()
            pw = (sums[0] * inv) * wp[:, None, None] + (sums[1] * inv) * wb[:, None, None]
            fg, bg = peaks
            score = torch.where(fg.isfinite(), fg, 0.)
            margin = torch.where(fg.isfinite() & bg.isfinite(), fg - bg, 0.)
            pd = _mf_exp2(dust2 - (maximum + _mf_log2(denom)))
            return torch.cat((pw, features * inv, margin, score, pd, pmid[..., None]), -1).to(q.dtype)

    def _read_bank(self, q, keys, masks, prev, best, wp, wb, scale, dust, pmid, *, out_buf, **kwargs):
        # The delayed reliability write follows this read. Give it new
        # storage so gather backward sees the original confidence vector.
        st = self.mf_state
        st.conf_bank = st.conf_bank.clone()
        # G63B's CPU FP32 oracle uses G28's native FP32 reduction order.
        # Keep that transition bitwise for discrete admission. BF16 and
        # CUDA use the separate normalized reductions below.
        reader = (self.g.g28b2_mf_bank_stream_t1 if not q.is_cuda and q.dtype == torch.float32
                  else self._mf_read)
        if self.recompute:
            # G28 overwrites the oldest slot immediately after attention.
            args = (q, keys.clone(), masks.clone(), prev, best, wp, wb, scale.clone(), dust.clone(), pmid)
            # Flash already avoids saving the quadratic attention maps.
            if (q.is_cuda and _sm103(q.device) and q.dtype == torch.bfloat16
                    and q.size(-1) <= 128 and not masks.requires_grad):
                return reader(*args, **kwargs)
            return torch.utils.checkpoint.checkpoint(
                reader, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
        return reader(q, keys, masks, prev, best, wp, wb, scale.clone(), dust.clone(), pmid, **kwargs)

    def _mf_bank_step(self, *args):
        result = self._mf_step(*args)
        self.mid_occ = result["conf_logits"]
        return result

    def _motion_gate_step(self, *args):
        # Motion writes its tiny running moments in place after reading them.
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
            return self._motion(*args)

    @staticmethod
    def _has_hooks(module, *, include_global=True):
        return (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                or module._backward_pre_hooks or getattr(module, "_full_backward_hooks", None)
                or (include_global and any(_global_hook_key())))

    @staticmethod
    def _can_fuse_hyena(m):
        # An earlier module can register a hook during this very tick.
        if (m.short_conv_mode != "separable" or m.film_mode != "none"
                or m.spatial_temporal_mode == "3d"
                or _Rollout._has_hooks(m)
                or any(_Rollout._has_hooks(sub, include_global=False)
                       for sub in m._modules.values() if sub is not None)):
            return False

        def stock(sub, cls):
            return type(sub) is cls and "forward" not in vars(sub)

        return (all(stock(proj, torch.nn.Linear) and proj.bias is None for proj in (m.wq, m.wk, m.wv))
                and stock(m.short_conv, torch.nn.Conv3d) and stock(m.short_conv_t, torch.nn.Conv3d)
                and m.short_conv.kernel_size == (1, 3, 3) and m.short_conv_t.kernel_size == (3, 1, 1)
                and m.short_conv.padding == (0, 1, 1) and m.short_conv_t.padding == (0, 0, 0)
                and _short3_parameters(m.short_conv_t.weight, m.short_conv_t.bias, 3*m.d_model, m.wq.weight.device)
                and all(conv.in_channels == conv.out_channels == conv.groups == 3*m.d_model
                        and conv.stride == conv.dilation == (1, 1, 1)
                        and conv.padding_mode == "zeros" for conv in (m.short_conv, m.short_conv_t)))

    @staticmethod
    def _stock_history(state, x, step_idx):
        ring = state.h_ring
        if isinstance(state.short_hist, tuple):
            state.short_hist = torch.stack(state.short_hist, 2)
        if isinstance(ring, tuple):
            state.h_ring = torch.stack(ring, 2)
        elif ring is not None and ring.ndim == 3:
            # CPU physical slots -> newest-first spatial, oldest-first short.
            b, _, h, w, _ = x.shape
            slots = [ring[(step_idx-1-i) % len(ring)].view(b, h, w, -1)
                     for i in range(min(step_idx, len(ring)))]
            state.h_ring = torch.stack(slots, 1).movedim(-1, 1).contiguous()
            state.short_hist = state.short_hist.roll(-(step_idx % 2), 0).permute(1, 4, 0, 2, 3).contiguous()
        if state.h_ring is not ring:
            # Stock caches a complex spectrum, fused paths cache a spatial kernel.
            state.kern_hw_fft = state.kern_t_exp = None

    def _stock_hyena_step(self, m, x, state, *, step_idx, max_hist, prompt_mask):
        def step(value, *, prompt_mask):
            # Install only after fusion selection. A projection hook must run
            # before stock concatenates QKV or saves a convolution input.
            guard = nullcontext()
            if not step_idx and self._prompt_ok is not None:
                # Earlier modules can install observers during this tick.
                # Recheck the conditioned generators immediately before use.
                generators = (m.kernel_gen, m.temporal_kernel) if m.film_mode != "none" else ()
                observed = (sub for gen in generators if gen is not None
                            for sub in gen.modules() if sub._forward_hooks)
                guard = self._guard_prompt_projections(
                    m.wq, m.wk, m.wv, m.short_conv, m.short_conv_t, m.wo, *observed)
            with guard:
                return self.ss._hyena_step(m, value, state, step_idx=step_idx, max_hist=max_hist,
                                           prompt_mask=prompt_mask)

        if self._has_hooks(m):
            # Route the streaming operation through Module.__call__ for mixer hooks.
            with patch.object(m, "forward", step):
                return m(x, prompt_mask=prompt_mask)
        return step(x, prompt_mask=prompt_mask)

    def _hyena_reference(self, m, x, state):
        # G63B reduces in physical slot order, with channels contiguous.
        # Keep these updates functional so BPTT can read earlier states.
        b, _, h, w, _ = x.shape
        c = m.d_model
        length = self.cfg.eff_hyena_history
        if state.kern_hw_fft is None:
            kernel, coords = m.kernel_gen((1, h, w), conditioning=None, use_triton=False)
            state.kern_hw_fft = m.mask.apply_and_to_bhl(kernel, coords, use_triton=False).squeeze(2).contiguous()
            taps = m.temporal_kernel(length, conditioning=None, causal=True, out_dtype=torch.float32)
            slots = torch.arange(length, device=x.device)
            lags = (slots[:, None] - slots) % length
            state.kern_t_exp = taps[0].repeat_interleave(m.kernel_group_size, 0)[:, lags].permute(1, 2, 0).contiguous()
        cur = self._hyena_short_spatial(m, x, self.step_idx).movedim(1, -1).contiguous()
        # Stock rounds the causal conv, both long-conv stages and the
        # pre-output norm to the projected dtype, even without wo.
        dt = cur.dtype
        if state.short_hist is None:
            state.short_hist = cur.new_zeros(2, b, h, w, 3*c)
            state.h_ring = cur.new_zeros(length, b*h*w, c)
        idx = self.step_idx % 2

        def rms(value, weight):
            return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + m.rms_norm_eps) * weight

        prev2, prev1 = state.short_hist[idx], state.short_hist[1-idx]
        if dt == torch.bfloat16:
            # BF16 boundaries require stock's Conv3d and channel-first reductions.
            win = torch.stack((prev2, prev1, cur), 1)
            qkv = m.short_conv_t(win.movedim(-1, 1).contiguous())
            z, v = self._hyena_inner_gate(m, qkv, self.step_idx)
        else:
            # Preserve G63B's exact FP32 controller decisions at the admission threshold.
            temporal = m.short_conv_t
            wt = temporal.weight.to(dt).float().view(3*c, 3)
            short = prev2.float()*wt[:, 0] + prev1.float()*wt[:, 1] + cur.float()*wt[:, 2]
            if temporal.bias is not None:
                short = short + temporal.bias.to(dt).float()
            if not self.step_idx and self._prompt_ok is not None:
                short = self._prompt_projection("Hyena short convolution", short)
            q, k, v = short.to(dt).float().chunk(3, -1)
            normed = q * torch.rsqrt(q.square().sum(-1, keepdim=True).clamp_min(1e-24))
            z = rms(normed * F.silu(k), m.in_norm_w).to(dt).permute(0, 3, 1, 2).contiguous().unsqueeze(2)
        state.short_hist = state.short_hist.to(torch.promote_types(state.short_hist.dtype, dt), copy=True)
        state.short_hist[idx] = cur
        spatial = self.g._hyena640_fftconv2d_fwd_op(z, state.kern_hw_fft, m.shortcut, h-1, w-1)
        idx = self.step_idx % length
        state.h_ring = state.h_ring.to(torch.promote_types(state.h_ring.dtype, dt), copy=True)
        state.h_ring[idx] = spatial.squeeze(2).permute(0, 2, 3, 1).reshape(-1, c)
        if dt == torch.bfloat16:
            slots = [(idx-i) % length for i in range(min(self.step_idx+1, length))]
            history = [state.h_ring[i].view(b, h, w, c).movedim(-1, 1) for i in slots]
            taps = state.kern_t_exp[idx, slots].T.unsqueeze(0)
            mixed = self._hyena_cpu_temporal(m, taps, history, dt)
            return self._hyena_outer_gate(m, v, mixed)
        mixed = (state.h_ring * state.kern_t_exp[idx, :, None]).sum(0)
        mixed = mixed + m.temporal_kernel.shortcut_t.reshape(-1) * state.h_ring[idx]
        y = rms(v.reshape(-1, c).contiguous().sigmoid() * mixed.to(dt).float(), m.out_norm_w).to(dt)
        return (m.wo(y) if m.wo is not None else y).reshape(b, 1, h, w, c)

    def _hyena_short_spatial(self, m, x_t, step_idx):
        b, _, h, w, cin = x_t.shape
        c = m.d_model
        weights = torch.cat((m.wq.weight, m.wk.weight, m.wv.weight))
        qkv = F.linear(x_t.reshape(b*h*w, cin), weights).view(b, h, w, 3*c)
        if not step_idx and self._prompt_ok is not None:
            qkv = self._prompt_projection("Hyena QKV", qkv)
        conv = m.short_conv
        if not qkv.is_cuda and qkv.dtype == torch.bfloat16:
            cur = conv(qkv.movedim(-1, 1).contiguous().unsqueeze(2)).squeeze(2)
        else:
            inputs = qkv.permute(0, 3, 1, 2)
            if not inputs.is_cuda:
                inputs = inputs.contiguous()
            cur = F.conv2d(inputs, conv.weight.squeeze(2), conv.bias,
                           padding=1, groups=3*c).contiguous()
        if not step_idx and self._prompt_ok is not None:
            cur = self._prompt_projection("Hyena spatial projection", cur)
        return cur

    @staticmethod
    def _hyena_cpu_temporal(m, taps, history, dtype):
        # Round once after reducing newest-first, then adding the shortcut.
        ring = torch.stack(history, 2).contiguous().float()
        mixed = (ring * taps[..., None, None]).sum(2, keepdim=True)
        return (mixed + m.temporal_kernel.shortcut_t.float().view(1, -1, 1, 1, 1) * ring[:, :, :1]).to(dtype)

    def _hyena_inner_gate(self, m, qkv, step_idx):
        if not step_idx and self._prompt_ok is not None:
            qkv = self._prompt_projection("Hyena short convolution", qkv)
        q, k, v = qkv.chunk(3, dim=1)
        q_hat = F.normalize(q.float(), p=2.0, dim=1, eps=1e-12)
        z = m._rmsnorm_cf_pytorch(q_hat * F.silu(k.float()), m.in_norm_w, m.rms_norm_eps)
        return z.to(qkv.dtype), v

    @staticmethod
    def _hyena_outer_gate(m, v, mixed):
        y = m._rmsnorm_cf_pytorch(torch.sigmoid(v.float()) * mixed.float(), m.out_norm_w, m.rms_norm_eps)
        y = y.to(v.dtype).movedim(1, -1).contiguous()
        return m.wo(y) if m.wo is not None else y

    def _hyena_cuda_step(self, m, x_t, state, *, step_idx, max_hist, prompt_mask=None):
        # Once materialized, keep the stock history until the next reset.
        if not self._can_fuse_hyena(m) or torch.is_tensor(state.h_ring):
            self._stock_history(state, x_t, step_idx)
            return self._stock_hyena_step(m, x_t, state, step_idx=step_idx, max_hist=max_hist,
                                          prompt_mask=prompt_mask)
        temporal = m.short_conv_t
        h, w = x_t.shape[2:4]
        if min(x_t.size(0), h, w) <= 0:
            raise ValueError("expected nonempty Hyena input")
        c = m.d_model
        cur = self._hyena_short_spatial(m, x_t, step_idx)
        if state.short_hist is None:
            prev2 = prev1 = torch.zeros_like(cur)
        else:
            prev2, prev1 = state.short_hist
        if not cur.is_cuda and cur.dtype == torch.bfloat16:
            qkv = temporal(torch.stack((prev2, prev1, cur), 2)).squeeze(2)
        elif (cur.is_cuda and _sm103(cur.device) and cur.dtype in _ROLLOUT_DTYPES
              and all(t.dtype == cur.dtype and t.device == cur.device and t.shape == cur.shape
                      and t.is_contiguous() for t in (prev2, prev1, cur))
              and cur.size(1) == 3*c and _short3_parameters(temporal.weight, temporal.bias, 3*c, cur.device)):
            qkv = _G65ShortTConv3Fn.apply(prev2, prev1, cur, temporal.weight, temporal.bias)
        else:
            wt = temporal.weight.to(cur.dtype).float().view(1, 3*c, 3, 1, 1)
            qkv = prev2.float() * wt[:, :, 0] + prev1.float() * wt[:, :, 1] + cur.float() * wt[:, :, 2]
            if temporal.bias is not None:
                qkv = qkv + temporal.bias.to(cur.dtype).float().view(1, 3*c, 1, 1)
            qkv = qkv.to(cur.dtype)
        if prev1.dtype != cur.dtype:
            history_dtype = torch.promote_types(prev1.dtype, cur.dtype)
            prev1, cur = prev1.to(history_dtype), cur.to(history_dtype)
        state.short_hist = (prev1, cur)
        z_t, v = self._hyena_inner_gate(m, qkv.unsqueeze(2), step_idx)

        length = max(1, int(max_hist))
        if state.kern_hw_fft is None or state.kern_t_exp is None:
            kernel, coords = m.kernel_gen((1, h, w), conditioning=None, use_triton=False)
            state.kern_hw_fft = m.mask.apply_and_to_bhl(kernel, coords, use_triton=False).squeeze(2).contiguous()
            taps = m.temporal_kernel(length, conditioning=None, causal=True, out_dtype=torch.float32)
            if m.kernel_group_size > 1:
                taps = taps.repeat_interleave(m.kernel_group_size, dim=1)
            state.kern_t_exp = taps.contiguous()
        spatial = self.g._hyena640_fftconv2d_fwd_op(
            z_t.contiguous(), state.kern_hw_fft, m.shortcut, h - 1, w - 1)
        history = () if state.h_ring is None else state.h_ring[:length - 1]
        ring = (spatial.squeeze(2).contiguous(),) + history
        if history and history[0].dtype != spatial.dtype:
            history_dtype = torch.promote_types(history[0].dtype, spatial.dtype)
            ring = tuple(t.to(history_dtype) for t in ring)
        state.h_ring = ring
        taps = state.kern_t_exp[:, :, :len(ring)]
        if not spatial.is_cuda and spatial.dtype == torch.bfloat16:
            mixed = self._hyena_cpu_temporal(m, taps, ring, z_t.dtype)
        else:
            mixed = _G65HRingTupleTConv.apply(taps, m.temporal_kernel.shortcut_t, *ring)
        mixed = mixed.to(z_t.dtype)
        # v is the final channel slice of QKV, with a 3*C batch stride.
        if (v.is_cuda and _sm103(v.device) and v.numel() and 0 < c <= 2048 and c & (c-1) == 0
                and v.dtype in _ROLLOUT_DTYPES and v[0].is_contiguous()
                and mixed.shape == v.shape and mixed.dtype == v.dtype and mixed.is_contiguous()
                and m.out_norm_w.shape == (c,) and m.out_norm_w.is_contiguous()
                and m.out_norm_w.dtype in (v.dtype, torch.float32) and m.out_norm_w.device == v.device):
            fn = _G65HyenaOuterGateNormFn if m.out_norm_w.dtype == v.dtype else _G65HyenaOuterGateFP32WeightFn
            y = fn.apply(v, mixed, m.out_norm_w, m.rms_norm_eps)
            return m.wo(y) if m.wo is not None else y
        return self._hyena_outer_gate(m, v, mixed)

    def _pack_kv(self, i, kh, vh):
        pk, pv, old_k, old_v = self.kv[i]
        n = min(self.step_idx, 15)
        chunk = self._kv_chunks.get(i)
        grad = torch.is_grad_enabled()
        if chunk is not None and grad:
            # Keep the autograd chain even after eval() or a layout change.
            b, heads, length, lk, d = chunk.k.shape
            if (not kh.is_cuda or kh.shape != (b, heads, lk, d) or vh.shape != kh.shape
                    or pk.ndim != 4 or pk.shape != (b, heads, pk.size(2), d) or pv.shape != pk.shape
                    or self._chunk_len != length or self._chunk_tick is None or not 0 <= self._chunk_tick < length
                    or any(x.device != chunk.k.device or x.dtype != chunk.k.dtype or x.layout != torch.strided
                           for x in (kh, vh, pk, pv))):
                raise RuntimeError("cannot switch KV packing mode mid-chunk while gradients are enabled")
            return chunk.pack(pk.contiguous(), pv.contiguous(), kh.contiguous(), vh.contiguous(),
                              self.slot, self._chunk_tick, n)

        b, heads, lk, d = kh.shape
        if (grad and kh.is_cuda and _sm103(kh.device) and self.model.training
                and self._chunk_len is not None and self._chunk_len <= 32
                and vh.shape == kh.shape and pk.ndim == 4 and pk.shape == (b, heads, pk.size(2), d)
                and pv.shape == pk.shape and (old_k is None) == (old_v is None)
                and all(t is None or (not t.requires_grad and t.shape == (b, heads, 15, lk, d))
                        for t in (old_k, old_v))
                and kh.dtype in _ROLLOUT_DTYPES and all(
                    x is None or (x.dtype == kh.dtype and x.device == kh.device and x.is_contiguous())
                    for x in (pk, pv, old_k, old_v, kh, vh))):
            chunk = self._kv_chunks[i] = _KVChunk(old_k, old_v, kh, self._chunk_len, self._chunk_tick)
            return chunk.pack(pk, pv, kh, vh, self.slot, self._chunk_tick, n)

        if i in self._kv_chunks:
            # A switch to no_grad must see writes made earlier in this chunk.
            old_k, old_v = self._kv_chunks.pop(i).materialize()
        # Keep the physical slot order (including the spare) used by
        # zero-copy G63B. A rejected write is overwritten next tick.
        indices = (self.rows[:, None], self._kv_heads[heads], self.slot[:, None])

        def stage(old, value):
            if old is None:
                old = value.new_zeros((b, heads, 15, lk, d))
            return old.index_put(indices, value)

        sk, sv = stage(old_k, kh), stage(old_v, vh)
        self.kv[i] = pk, pv, sk, sv
        return (torch.cat((pk, sk[:, :, :n].view(b, heads, n*lk, d)), 2),
                torch.cat((pv, sv[:, :, :n].view(b, heads, n*lk, d)), 2))

    def _attention(self, i, block, x, v0):
        m = block.mixer
        b, _, h, w, d = x.shape
        stride = self._dynamic_kv_stride(m, h, w) if self.step_idx else 1
        kv = x.reshape(b, h*w, d)
        if stride == 2 and h % 2 == w % 2 == 0:
            kv = x.view(b, h//2, 2, w//2, 2, d).mean((2, 4), dtype=torch.float32).to(x.dtype).reshape(b, -1, d)
        elif stride > 1:
            kv = F.avg_pool2d(x[:, 0].movedim(-1, 1), stride, stride, ceil_mode=True,
                              count_include_pad=False).flatten(2).transpose(1, 2)
        _canonicalize_rope_ref(m)
        rope = self._get_step_rope(m, h, w, stride > 1, x.device) if m.use_3d_rope else (None,) * 4

        def project(linear, src, norm, angles, heads):
            z = linear(src).reshape(b, -1, heads, m.head_dim)
            if not self.step_idx and self._prompt_ok is not None:
                z = self._prompt_projection("attention projection", z)
            return self.g._apply_norm_and_3d_rope(z, norm, *angles, m.rms_norm_eps, self.fast_corr)

        q = project(m.wq, x, m.q_norm_w, rope[:2], m.n_heads)
        k = project(m.wk, kv, m.k_norm_w, rope[2:], m.n_kv_heads)
        v = m.wv(kv).reshape_as(k)
        if block.use_value_resid and v0 is not None:
            if not self.step_idx and self._prompt_ok is not None:
                v = self._prompt_projection("attention value", v)
            v = m._apply_v0_resid(v, v0, block.v_resid_logit)
        if not self.step_idx:
            self._check_prompt("KV", k, v)
            # The first attention block also publishes v for later residuals.
            v = _zero_invalid_rows(v, self._prompt_ok)
        kh = k.transpose(1, 2).contiguous()
        vh = v.transpose(1, 2).contiguous()
        mask = None
        if self._prompt_ok is not None:
            kh = _finite_update(self._prompt_ok, kh, 0.)
            if self.step_idx:
                vh = _finite_update(self._prompt_ok, vh, 0.)
        if not self.step_idx:
            if m.n_kv_heads not in self._kv_heads:
                self._kv_heads[m.n_kv_heads] = torch.arange(m.n_kv_heads, device=x.device)
            self.kv[i] = (kh, vh, None, None)
            keys, values = kh, vh
        else:
            keys, values = self._pack_kv(i, kh, vh)
            # Bound the physical prefix by elapsed ticks, then mask rejected
            # slots separately per object entirely on device.
            n_slots, lk = min(self.step_idx, 15), kh.size(2)

            end = h*w + n_slots*lk
            lengths = h*w + self.staged_counts*lk
            mask = torch.arange(end, device=x.device) < lengths[:, None, None, None]
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2).contiguous(), keys, values, attn_mask=mask, enable_gqa=m.enable_gqa)
        out = attended.transpose(1, 2).reshape(b, 1, h, w, -1)
        return (m.wo(out) if m.wo is not None else out), v

    def _advance(self, out, finite, anchor, q):
        g, bank = self.g, self.bank
        mask, occ = out["mask_logits"].detach(), out["occ_logits"].detach().float()
        quality = g.g28b2_frame_quality(mask, occ, mode=self.cfg.quality_mode, prompt_area=self._prompt_area_t)
        if finite is not None:
            quality = torch.where(finite, quality, 0.)
        if not self.step_idx:
            quality = torch.ones_like(quality)
            self.mf_reliability = quality
            if q is not None:
                self.qm_state = torch.where(g._finite_rows(q)[:, None, None], q, 0.)
                self.qm_seed = self.qm_state
        else:
            if q is not None:
                ok = g._finite_rows(q)
                if finite is not None:
                    ok &= finite
                prev = self.qm_state
                q = torch.where(ok[:, None, None], q, prev)
                vis = (occ.sigmoid() * quality[:, None, None]).nan_to_num().clamp(0, 1)
                carry = torch.lerp(prev.float(), q.float(), vis)
                if self.step_idx > 15:
                    carry = torch.lerp(carry, self.qm_seed.float(), self.cfg.qm_prompt_alpha)
                self.qm_state = torch.where(ok[:, None, None], carry.to(prev.dtype), prev)
            if self.mf_state is not None:
                a = anchor[..., 0].float().flatten(1)
                p = F.interpolate(mask[:, 0].float().sigmoid(), size=anchor.shape[2:4], mode="area").flatten(1)
                dice = 2 * (a * p).sum(1) / (a + p).sum(1).clamp_min(1e-6)
                self.mf_reliability = (quality * dice).nan_to_num().clamp(0, 1)
                mf = self.mf_state
                mf.conf_bank = torch.where(mf.step_bank == self.step_t, self.mf_reliability[:, None], mf.conf_bank)
            bank.phys = bank.phys.contiguous()
            plan = bank.plan_commit(quality, self.step_t, policy=self.cfg.kv_policy,
                                    min_gap=self.cfg.mem_min_gap, num_key=self.cfg.num_key,
                                    min_commit_qual=self.cfg.min_commit_qual, zero_copy=True, admissible=finite)
            if self.ic2_slots is not None:
                ds = self.dec_state
                obs = torch.cat((ds.ic2_fg_dyn_num, ds.ic2_fg_dyn_den, ds.ic2_bg_dyn_num, ds.ic2_bg_dyn_den), 1)
                slots = self.ic2_slots
                kept = slots.gather(1, plan["keep"][:, :, None].expand(-1, -1, slots.size(2)))
                self.ic2_slots = torch.where(plan["accept"][:, :, None], torch.cat((kept, obs[:, None]), 1), slots)
            for name in ("phys", "valid", "step", "qual"):
                setattr(bank, name, plan[name])
        self.last_quality = quality
        self.step_idx += 1
        self.step_t = self.step_t + 1

    def _record_prompt(self, name, ok):
        if ok.is_cuda or self._prompt_ok is not None:
            # Device assertions can poison a replaying context. Keep failed
            # rows invalid across all chunks until the next rollout reset.
            self._prompt_ok = ok if self._prompt_ok is None else self._prompt_ok & ok
        else:
            torch._assert_async(ok.all(), f"nonfinite prompt {name}")

    def _prompt_projection(self, name, value):
        # Mask before normalization or any operation whose backward saves
        # the projection. A zero upstream gradient cannot cancel a NaN Jacobian.
        self._record_prompt(name, self.g._finite_rows(value))
        return _zero_invalid_rows(value, self._prompt_ok)

    @contextmanager
    def _guard_prompt_projections(self, *projections, global_hooks=False):
        active = _RESET_GUARDS.get()
        targets = frozenset(projections) - active - {None}
        if not targets:
            yield
            return

        def guard(module, inputs, output):
            def clean(t):
                if (not torch.is_tensor(t) or not t.is_floating_point() or t.ndim < 2
                        or not t.numel() or isinstance(t, torch.nn.Parameter)):
                    return t
                n = self.rows.numel()
                if t.shape[0] == n:
                    return self._prompt_projection("projection", t)
                # Accept explicit [B, K, ...] axes and linears that fold
                # spatial positions into the batch. Shared kernels lack K.
                if ((t.ndim >= 3 and t.shape[:2] == getattr(self, "_object_shape", None))
                        or (isinstance(module, torch.nn.Linear) and t.ndim == 2 and t.shape[0] % n == 0)):
                    return self._prompt_projection("projection", t.reshape(n, -1)).reshape_as(t)
                return t

            return clean(output) if torch.is_tensor(output) else torch.utils._pytree.tree_map(clean, output)

        with ExitStack() as stack:
            local = targets
            if global_hooks:
                # Adding local hooks to unobserved layers can disable fused
                # norms and change rounding. Follow global observers in their
                # own hook chain, scoped to this student and calling thread.
                owner = threading.get_ident()
                local = frozenset(mod for mod in targets if mod._forward_hooks)

                def after_global(module, inputs, output):
                    if threading.get_ident() == owner and module in targets and module not in local:
                        return guard(module, inputs, output)

                stack.enter_context(torch.nn.modules.module.register_module_forward_hook(after_global))
            # Local observers run last, after any global replacements.
            for proj in local:
                stack.enter_context(proj.register_forward_hook(guard))
            stack.callback(_RESET_GUARDS.reset, _RESET_GUARDS.set(active | targets))
            yield

    def _sanitize_prompt_state(self):
        # A late rejection (e.g. IC2) also invalidates earlier seeds. Replace
        # references once at reset, without mutating tensors saved for backward.
        ok = self._prompt_ok

        def clean(t):
            if not torch.is_tensor(t):
                return t
            return _finite_update(ok, t, False if t.dtype == torch.bool else 0)

        for name in ("phi_prev_in", "m0_2ch_in", "phi0_mid", "phi_prev_mid", "m0_2ch_mid",
                     "_prompt_mask_t0", "_prompt_area_t", "mid_occ", "ic2_slots", "qm_state",
                     "mf_reliability", "last_quality"):
            if hasattr(self, name):
                setattr(self, name, clean(getattr(self, name)))
        self.phi0_in = self.phi_prev_in.flatten(2, 3)
        self.qm_seed = self.qm_state
        for obj in (self.dec_state, self.motion_state, *self.gdn.values()):
            if obj is not None:
                for name, t in vars(obj).items():
                    if torch.is_tensor(t):
                        setattr(obj, name, clean(t))
        if self.mf_state is not None:
            for name in ("k_bank", "m_bank", "conf_bank", "best_conf", "best_score"):
                setattr(self.mf_state, name, clean(getattr(self.mf_state, name)))
        self.kv = {i: tuple(map(clean, values)) for i, values in self.kv.items()}
        for state in self.hyena.values():
            if state.cond_t0 is not None:
                # Only conditioned kernels have an object axis. Unconditioned
                # FFTs and taps are shared and must never be expanded per row.
                for name in ("kern_hw_fft", "kern_t_exp", "kern_3d_fft"):
                    setattr(state, name, clean(getattr(state, name)))
            physical = torch.is_tensor(state.h_ring) and state.h_ring.ndim == 3
            for name in ("short_hist", "h_ring", "z_ring", "cond_t0"):
                t = getattr(state, name)
                if isinstance(t, tuple):
                    t = tuple(map(clean, t))
                elif physical and t is not None and name != "cond_t0":
                    t = clean(t.reshape(len(t), ok.numel(), -1).transpose(0, 1)).transpose(0, 1).reshape_as(t)
                else:
                    t = clean(t)
                setattr(state, name, t)

    def _commit_recurrence(self, old, state, b, physical):
        # The training mixers replace attributes on a shallow copy. Commit
        # all histories of a mixer together, independently for each object.
        ring = getattr(state, "h_ring", None)
        if isinstance(ring, tuple):
            # Older entries were guarded at insertion. Keep their storage
            # and advance time with zeros for failed objects only.
            short = getattr(state, "short_hist", None)
            ok = self.g._finite_rows(ring[0])
            if isinstance(short, tuple):
                ok = ok & self.g._finite_rows(short[1])
            if not self.step_idx:
                self._record_prompt("recurrent state", ok)
            if self._prompt_ok is not None:
                ok = ok & self._prompt_ok
            state.h_ring = (_finite_update(ok, ring[0], 0.),) + ring[1:]
            if isinstance(short, tuple):
                state.short_hist = (short[0], _finite_update(ok, short[1], 0.))
            vars(old).update(vars(state))
            return
        candidates = {}
        for key in ("S", "theta_prev", "WU_prev", "short_hist", "h_ring", "z_ring"):
            new = getattr(state, key, None)
            if new is None:
                continue
            prior = getattr(old, key)
            if isinstance(prior, tuple):
                prior = torch.stack(prior, 2)
            if physical:
                size = new.size(0)
                idx = self.step_idx % size
                new = new[idx].reshape(b, -1)
                if prior is not None:
                    prior = prior[idx].reshape(b, -1)
            elif prior is not None and prior.shape != new.shape:
                # Temporal histories grow until they reach the ring limit.
                prior = torch.cat((prior, torch.zeros_like(new[:, :, :1])), 2)
            candidates[key] = new, prior
        if candidates:
            # The retained prefix was validated at its own insertion.
            # Only the newest spatial slice can introduce a bad value.
            checks = []
            for key, (value, _) in candidates.items():
                if not physical and key in ("h_ring", "z_ring"):
                    value = value[:, :, 0]
                checks.append(self.g._finite_rows(value))
            ok = torch.stack(checks).all(0)
            if not self.step_idx:
                self._record_prompt("recurrent state", ok)
            if self._prompt_ok is not None:
                ok = ok & self._prompt_ok
            for key, (new, prior) in candidates.items():
                kept = _finite_update(ok, new, 0. if prior is None else prior)
                if physical:
                    ring = getattr(state, key).clone()
                    slot = ring[self.step_idx % len(ring)]
                    slot.copy_(kept.reshape_as(slot))
                    kept = ring
                setattr(state, key, kept)
        vars(old).update(vars(state))

    def _objects(self, count):
        if not self.step_idx:
            self.engines = [_Rollout(self.model, self.freeze) for _ in range(count)]
            for i, engine in enumerate(self.engines):
                engine.recompute = self.recompute
                if self._prompt_ok is not None:
                    engine._prompt_ok = self._prompt_ok[i:i+1]
        return self.engines

    def _collect_objects(self):
        # Publish a batched snapshot for diagnostics. The singleton engines
        # own the actual histories and perform their own discrete admissions.
        first = self.engines[0]
        self.bank = copy.copy(first.bank)
        for key in ("phys", "valid", "step", "qual", "prompt_step"):
            setattr(self.bank, key, torch.cat([getattr(e.bank, key) for e in self.engines]))
        self.last_quality = torch.cat([e.last_quality for e in self.engines])
        if not self.step_idx and first._prompt_ok is not None:
            self._prompt_ok = torch.cat([e._prompt_ok for e in self.engines])
        self.step_idx, self.step_t = first.step_idx, first.step_t

    @staticmethod
    def _propagate_stem(stem, rgb):
        # G28 switches from the patch GEMM to a convolution for global
        # observers on continuation ticks. Expose the same projection through
        # Module.__call__ without changing its reduction order.
        if torch.nn.modules.module._global_forward_hooks:
            pe = stem.patch_embed
            proj, p = pe.rgb_proj, pe.patch_size
            if (type(proj) is torch.nn.Conv2d and "forward" not in vars(proj)
                    and pe._can_use_patch_linear(proj, p, *rgb.shape[-2:])):
                def project(x):
                    return pe._patch_conv2d_linear(proj, x, p).movedim(-1, 1)

                with patch.object(proj, "forward", project):
                    return stem(rgb)
        return stem(rgb)

    def _batch_objects(self, frames, count):
        return (count > 1 and not self.object_streams and frames.is_cuda and _sm103(frames.device)
                and hasattr(self.model, "qm_refiner"))

    def _tick(self, frame, prompt, *, stem_features=None):
        if self._failed:
            raise RuntimeError("rollout invalidated by a failed chunk")
        if self.step_idx:
            return self._transition(frame, prompt, stem_features=stem_features)
        try:
            m = self.model
            if ((self._prompt_ok is not None or frame.is_cuda)
                    and (len(frame) == 1 or not hasattr(m, "qm_refiner") or self._batch_objects(frame, len(frame)))):
                # Guard observed activations before their consumers save them
                # for backward, including FiLM and both conditioned kernel MLPs.
                global_hooks = bool(torch.nn.modules.module._global_forward_hooks)
                tap_id = getattr(self, "_feature_tap_id", None)

                def observed(mod):
                    hooks = mod._forward_hooks
                    return global_hooks or (hooks and (len(hooks) > 1 or tap_id not in hooks))

                hooked = (mod for mod in m.modules() if mod is not m and observed(mod))
                with self._guard_prompt_projections(*hooked, global_hooks=global_hooks):
                    return self._transition(frame, prompt)
            return self._transition(frame, prompt)
        except Exception:
            # A rejected reset must not leave partially seeded histories
            # available to a retry on the same stream.
            raw, freeze = self.model, self.freeze
            self.close()
            self.__init__(raw, freeze)
            raise
        except BaseException:
            # An interrupt can land after committing history but before _advance.
            self._invalidate()
            raise

    def _transition(self, frame, prompt, *, stem_features=None):
        # Retain singleton reduction order on the reference and side-stream paths.
        b = frame.size(0)
        if b > 1 and hasattr(self.model, "qm_refiner") and not self._batch_objects(frame, b):
            masks = prompt.split(1) if prompt is not None else [None]*b
            outputs = [engine._tick(x.contiguous(), p) for engine, x, p in
                       zip(self._objects(b), frame.split(1), masks, strict=True)]
            self._collect_objects()
            return {name: torch.cat([o[name] for o in outputs]) for name in ("mask_logits", "occ_logits")}
        m, ss = self.model, self.ss
        first = self.step_idx == 0
        b, _, _, h, w = frame.shape
        if first:
            self.rows = torch.arange(b, device=frame.device)
            self.bank = self.g._G28B2KVBankBHLD(14, phys=torch.arange(14, device=frame.device).expand(b, -1).contiguous(),
                valid=torch.zeros((b, 14), device=frame.device, dtype=torch.bool),
                step=self.step_t.new_full((b, 14), -1), qual=frame.new_full((b, 14), -1., dtype=torch.float32),
                prompt_step=self.step_t.new_zeros((b, 1)))
            if prompt.is_cuda and self._prompt_ok is None:
                self._record_prompt("mask", prompt.isfinite().flatten(1).all(1))
            if self._prompt_ok is not None:
                prompt = _finite_update(self._prompt_ok, prompt, 0.)
            prompt = self._bind_prompt_mask(prompt)
            f2, f4 = m.stem(frame, prompt)
            x = m.patch_embed(frame, prompt)
            hp, wp = x.shape[2:4]
            self._check_prompt("stem", f2, f4, x, prompt)
            if self._prompt_ok is not None:
                f2, f4, x = (_finite_update(self._prompt_ok, t, 0.) for t in (f2, f4, x))
            phi = m.corr_enc(f4)
            if self._prompt_ok is not None:
                # Mask before normalization so its backward never sees NaN inputs.
                phi = self._prompt_projection("input projection", phi)
            phi = F.interpolate(phi, size=(hp, wp), mode="bilinear", align_corners=False)
            phi = phi.movedim(1, -1)[:, None].contiguous()
            if self.fast_corr:
                from second_opt.vos.corr_kernels import l2_normalize_last_fast
                phi = l2_normalize_last_fast(phi, x.dtype)
            else:
                phi = F.normalize(phi.float(), dim=-1, eps=1e-6).to(x.dtype)
            self._check_prompt("input correlation", phi)
            if self._prompt_ok is not None:
                phi = _finite_update(self._prompt_ok, phi, 0.)
            self.phi0_in = phi.flatten(2, 3)
            self.phi_prev_in = phi
            self.m0_2ch_in = self.g._dual_area_max_prompt(prompt, hp, wp).flatten(2).transpose(1, 2).to(x.dtype)
            self.stem = self.g._StatelessStemPropagate(m.stem, m.patch_embed, m.corr_enc)
        else:
            prompt = None
            self.slot = self.bank.staging_slot(True)
            self.staged_counts = 1 + self.bank.valid.sum(1, dtype=torch.int32)
            if stem_features is None:
                stem_features = self._propagate_stem(self.stem, frame[:, 0])
            f2, f4, x, phi = stem_features
        dt = x.dtype
        cv = self._anchor_cv_step(m.anchor_cv_in, phi, self.phi0_in, self.m0_2ch_in, dt)
        adj = self._adj_corr_step(m.adj_corr_in, self.phi_prev_in, phi, dt)
        if not first:
            self.phi_prev_in = _finite_update(self.g._finite_rows(phi), phi, self.phi_prev_in)
        corr = m.corr_in_norm(torch.cat((cv["dense"], *adj), -1))
        projected = m.corr_to_trunk(corr)
        if first and self._prompt_ok is not None:
            projected = self._prompt_projection("correlation projection", projected)
        x = x + torch.tanh(m.gamma_in.to(dt)) * projected
        del projected
        if first and self._prompt_ok is not None:
            x = self._prompt_projection("trunk input", x)
        taps, v0, mid = [], None, None
        for i, block in enumerate(m.blocks):
            z = block.norm1(x).to(dt)
            if block.kind == "H":
                if first and self._prompt_ok is not None:
                    # Both patch_mean and prompt_fg reduce z before generating
                    # the cached spatial and temporal kernels.
                    z = self._prompt_projection("Hyena conditioning", z)
                old = self.hyena.setdefault(i, ss._HyenaBlockState())
                accelerated = _sm103(z.device)
                physical = (not accelerated and not z.is_cuda and self._can_fuse_hyena(block.mixer)
                            and (old.h_ring is None or old.h_ring.ndim == 3))
                if not physical and not accelerated:
                    self._stock_history(old, z, self.step_idx)
                state = copy.copy(old)
                if physical:
                    delta = self._hyena_reference(block.mixer, z, state)
                else:
                    step = self._hyena_cuda_step if accelerated else self._stock_hyena_step
                    delta = step(block.mixer, z, state, step_idx=self.step_idx,
                                 max_hist=self.cfg.eff_hyena_history, prompt_mask=prompt)
            elif block.kind == "G":
                old = self.gdn.setdefault(i, ss._GDN2BlockState())
                state = copy.copy(old)
                _canonicalize_rope_ref(block.mixer)
                delta = ss._gdn2_step(block.mixer, z, state, step_idx=self.step_idx,
                                      occ_logit=self.mid_occ if self.freeze and i == 5 else None)
            else:
                delta, value = self._attention(i, block, z, v0)
                if m.use_value_resid and i == m.first_a_idx:
                    v0 = value
            if block.kind in ("H", "G"):
                self._commit_recurrence(old, state, b, block.kind == "H" and physical)
            x = x + delta
            if first and self._prompt_ok is not None:
                x = self._prompt_projection("mixer output", x)
            x = x + block.mlp(block.norm2(x).flatten(1, 3)).reshape_as(x)
            if i == m.mid_requery_idx:
                mid = self._mid_trunk_step(m.mid_corr_block, x, prompt, cv["occ_stats"], first, dt)
                x = x + mid["delta_x"]
            if i in m.tap_indices:
                taps.append(m.norm_f(x).to(dt) if i == len(m.blocks)-1 else x)
        q = None
        if hasattr(m, "qm_refiner"):
            taps[-1], _, q = m.qm_refiner(taps[-1], self._prompt_mask_t0, online_state=self.qm_state)
        stats = torch.cat((cv["occ_stats"], mid["occ_stats"]), -1)
        pending = []
        guard = nullcontext()
        if first and self._prompt_ok is not None:
            guard = self._guard_prompt_projections(getattr(m.decoder.iter_corr, "s8_sem_proj", None),
                                                   getattr(m.decoder.s8_anchor_corr, "s8_enc", None))
        with guard:
            if m.decoder.use_fast_2tap_v2:
                out, finite = self._decoder_step(taps, f2, f4, (h, w), prompt, frame, mid["u_flow"], stats, first, dt, pending=pending)
            else:
                def refine(ic, f, pm, occ, state, **kwargs):
                    nonlocal finite
                    refined, finite = self._iter_corr_2pass_step(ic, f, pm, occ, first, dt, pending=pending)
                    return refined, None, None
                finite = None
                decode = g62._bind(ss._decoder_step, _iter_corr_2pass_step=refine)
                out = decode(m.decoder, taps, f2, f4, (h, w), prompt_mask=prompt, frame_rgb_t=frame,
                             u_flow_s16_t=mid["u_flow"], occ_stats_t=stats, mid_dist_margin_t=mid["dist_margin"],
                             dec_state=self.dec_state, step_idx=self.step_idx)
        rows_ok = self.g._finite_rows
        valid = rows_ok(out["mask_logits"]) & rows_ok(out["occ_logits"])
        for flag in (mid["mf_finite"], finite):
            if flag is not None:
                valid = valid & flag
        if first:
            if q is not None:
                valid = valid & rows_ok(q)
            self._record_prompt("anchor", valid)
        if self._prompt_ok is not None:
            valid = valid & self._prompt_ok
            if first:
                out["mask_logits"] = _finite_update(self._prompt_ok, out["mask_logits"], 0.)
            out["occ_logits"] = _finite_update(self._prompt_ok, out["occ_logits"], float("nan"))
        for buf, value in pending:
            update = _finite_update(valid, value, buf)
            if buf is self.ic2_slots:
                self.ic2_slots = update
            else:
                key = next(k for k, v in vars(self.dec_state).items() if v is buf)
                setattr(self.dec_state, key, update)
        self._advance(out, valid, cv["p_warp"].detach(), q)
        if first and self._prompt_ok is not None:
            self._sanitize_prompt_state()
        return out

    def close(self):
        # Bound provider methods form cycles. Drop every object's references
        # promptly, including during graph capture with cyclic GC disabled.
        for engine in getattr(self, "engines", ()):
            engine.close()
        vars(self).clear()

    def detach(self):
        # Recompute weight-dependent convolution kernels in the next chunk.
        for state in self.hyena.values():
            state.kern_hw_fft = state.kern_t_exp = state.kern_3d_fft = None
            for key in ("h_ring", "short_hist"):
                history = getattr(state, key)
                if isinstance(history, tuple):
                    setattr(state, key, tuple(t.detach() for t in history))
        for obj in (self, self.dec_state, self.mf_state, self.motion_state, *self.hyena.values(), *self.gdn.values()):
            if obj is not None:
                for k, v in vars(obj).items():
                    if torch.is_tensor(v):
                        setattr(obj, k, v.detach())
        for i, chunk in self._kv_chunks.items():
            self.kv[i] = (*self.kv[i][:2], *chunk.materialize())
        self._kv_chunks.clear()
        self.kv = {i: tuple(x.detach() if x is not None else None for x in values)
                   for i, values in self.kv.items()}

    def _invalidate(self):
        self._failed = True
        self._kv_chunks.clear()
        for engine in getattr(self, "engines", ()):
            engine._invalidate()

    def __call__(self, frames, prompt, **kwargs):
        if self._failed:
            raise RuntimeError("rollout invalidated by a failed chunk")
        if not frames.numel() or not prompt.numel():
            raise ValueError("expected nonempty rollout inputs")
        self._chunk_len = frames.size(1)
        try:
            return self._run_chunk(frames, prompt)
        except BaseException:
            # A rejected prompt can reset at tick zero. Continuation ticks
            # can mutate histories even before advancing the step counter.
            if self.step_idx or any(e.step_idx or e._failed for e in getattr(self, "engines", ())):
                self._invalidate()
            raise
        finally:
            self._chunk_len = self._chunk_tick = None
            self._kv_chunks.clear()

    def _run_chunk(self, frames, prompt):
        b, k, h, w = prompt.shape
        t_chunk = frames.size(1)
        batched = self._batch_objects(frames, b*k)
        if b*k > 1 and hasattr(self.model, "qm_refiner") and not batched:
            # Fork once per chunk, not once per frame. Each engine sees
            # exactly the same shapes as the singleton inference streamer.
            outputs = []
            owner = torch.cuda.current_stream(frames.device) if self.object_streams else None
            engines = self._objects(b*k)
            try:
                for i, engine in enumerate(engines):
                    side = self.object_streams[i] if owner is not None else None
                    if side is not None:
                        side.wait_stream(owner)
                        if not engine.step_idx:
                            engine.step_t.record_stream(side)
                        # No cached weight cast may be consumed on another
                        # stream before its producing stream completes.
                        torch.clear_autocast_cache()
                    with torch.cuda.stream(side) if side is not None else nullcontext():
                        j, obj = divmod(i, k)
                        outputs.append(engine(frames[j:j+1], prompt[j:j+1, obj:obj+1].contiguous()))
            finally:
                for side in self.object_streams:
                    owner.wait_stream(side)
            if owner is not None:
                for output in outputs:
                    for tensor in output.values():
                        tensor.record_stream(owner)
            self._collect_objects()
            result = {name: torch.cat([o[name] for o in outputs]).reshape(b, k, t_chunk, *outputs[0][name].shape[3:])
                      .transpose(1, 2).contiguous() for name in ("mask_logits", "occ_logits")}
            result["features"] = torch.cat([o["features"] for o in outputs])
            for param in self.ddp_anchors:
                result["occ_logits"] = result["occ_logits"] + param[:0].sum().to(result["occ_logits"].dtype)
            return result
        features = []
        def tap(module, inputs, output):
            features.append(output)
        with self.model.mid_corr_block.mid_q_norm.register_forward_hook(tap) as handle:
            self._feature_tap_id = handle.id
            self._object_shape = (b, k)
            rows = []
            prompts = prompt.reshape(b*k, 1, h, w)
            for self._chunk_tick, frame in enumerate(frames.split(1, 1)):
                shared = None
                if batched and self.step_idx and k > 1:
                    if self._shared_stem is None:
                        m = self.model
                        self._shared_stem = self.g._StatelessStemPropagate(m.stem, m.patch_embed, m.corr_enc)
                    shared = tuple(t.unsqueeze(1).expand(b, k, *t.shape[1:]).reshape(b*k, *t.shape[1:]).contiguous()
                                   for t in self._propagate_stem(self._shared_stem, frame[:, 0]))
                rows.append(self._tick(_expand(frame, k), prompts, stem_features=shared))
        result = {key: torch.cat([row[key] for row in rows], 1).reshape(b, k, t_chunk, *rows[0][key].shape[3:])
                       .transpose(1, 2).contiguous() for key in ("mask_logits", "occ_logits")}
        result["features"] = torch.cat(features, 1)
        for chunk in self._kv_chunks.values():
            occ = result["occ_logits"]
            result["occ_logits"] = occ + chunk.dep.sum().to(occ.dtype) * 0
        # Prompt-only weights participate on every DDP iteration, including
        # continuation chunks. Empty sums preserve the exact output values.
        for param in self.ddp_anchors:
            result["occ_logits"] = result["occ_logits"] + param[:0].sum().to(result["occ_logits"].dtype)
        self.detach()
        return result


_FRAME_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_FLAG_FLOATS = (*_FRAME_DTYPES, torch.float64)
_MASK_DTYPES = (torch.bool, torch.uint8, *_FLAG_FLOATS)
_TARGET_DTYPES = (*_MASK_DTYPES, torch.int8, torch.int16, torch.int32, torch.int64)


def _walnut_flags(x, *, void):
    """Match Walnut's float32 thresholding; reject ambiguous integer void flags."""
    if x is None or x.dtype == torch.bool:
        return x
    if x.dtype == torch.uint8:
        return x.bool()
    if x.dtype in _FLAG_FLOATS:
        f = x.float()
        finite = torch.isfinite(f)
        return (~finite | (f > .5)) if void else (finite & (f > .5))
    if not void:
        if x.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            return x > 0
        if x.dtype in (torch.uint16, torch.uint32, torch.uint64):
            return x != 0  # Some backends lack unsigned greater-than kernels.
    raise ValueError(f"unsupported {'void flag' if void else 'distractor_mask'} dtype {x.dtype}")


def _distractor_mask(d, truth):
    """Keep shared masks shared for the writer, including after nearest resize."""
    if d is None:
        return None
    b, t, k, h, w = truth.shape
    if d.ndim == 4:
        d = d.unsqueeze(2)
    if (d.ndim != 5 or d.shape[:2] != (b, t) or d.size(2) not in (1, k)
            or min(d.shape[-2:]) < 1 or d.device != truth.device):
        raise ValueError("expected distractor_mask [B,T,H,W], [B,T,1,H,W] or [B,T,K,H,W] on target device")
    d = _walnut_flags(d, void=False)
    if d.shape[-2:] != (h, w):
        d = F.interpolate(d.flatten(0, 1).float(), size=(h, w), mode="nearest").bool().unflatten(0, (b, t))
    return d


def _distractor_compete(mask, truth, distractor, context, queries, ignore, objects, sample_weights,
                        unknown, vanished, group):
    """Run Walnut's single-object loss with a joint denominator over active objects."""
    from second_opt.vos.ws2_losses import compute_distractor_compete_loss

    b, t, k, h, w = mask.shape

    def flatten(x):
        return x.transpose(1, 2).reshape(b*k, t, 1, h, w)

    if distractor is not None:
        active = objects[:, None, :, None, None]
        target_any = ((truth > .5) & active).any(2, keepdim=True)
        ignore_any = (ignore & active).any(2, keepdim=True)
        distractor = flatten(distractor.expand_as(truth) & ~(target_any | ignore_any))
    sw = objects.float()
    if sample_weights is not None:
        sw = sample_weights.detach().float().reshape(b, 1) * sw
    void = _walnut_flags(unknown, void=True)
    if vanished is not None:
        vanished = _walnut_flags(vanished, void=True)
        void = vanished if void is None else void | vanished
    # Even a rank with no distractors must contribute its known frame weight.
    return compute_distractor_compete_loss(
        flatten(mask), flatten(truth), distractor, valid_frame_mask=_expand(context, k),
        supervise_frame_mask=_expand(queries, k), ignore_pixel_mask=flatten(ignore),
        sample_weights=sw.reshape(b*k), unknown_void_frames=None if void is None else _expand(void, k),
        slice_prop=True, void_absent_guard=True, sync_ddp_denoms=group is not None, ddp_group=group)


class _Call:
    """Keep prepared endpoints local to this invocation of the G62 objective."""

    def __init__(self, bridge, targets=None):
        self.targets = targets
        self.bridge = bridge
        self._lease, self._group = bridge._lease, bridge._group
        self.student, self.writer_aux = bridge.student, bridge.writer_aux
        self.q4, self._writer_loss = bridge._checked_q4(), bridge._writer_loss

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

    def _objective(self, batch):
        for block in _raw(self.student).blocks:
            if block.kind in ("A", "G"):
                _canonicalize_rope_ref(block.mixer)
        target_masks = batch.target_masks
        x, p, objects, context = batch.prepare(self.bridge)
        labels = batch.label_valid_mask if batch.label_valid_mask is not None else batch.valid_frame_mask
        supervise = _supervision(context, labels, objects, batch.supervise_frame_mask)
        for name in ("unknown_void_frames", "target_vanished"):
            flags = getattr(batch, name)
            if flags is not None:
                if flags.shape != context.shape:
                    raise ValueError(f"expected {name} [B,T]")
                supervise &= ~flags
        if labels is not None:
            # Do this before G59 computes its implicit pixel-void flags.
            target_masks = target_masks.masked_fill(~labels.bool()[..., None, None, None], 0)
        hard_only = batch.hard_only(self.bridge)
        if hard_only:
            self.targets = ()
        kd = partial(_endpoint_kd, context_frame_mask=context, label_valid_mask=labels,
                     target_vanished=batch.target_vanished,
                     absent_mask_kl_weight=self.bridge.absent_mask_kl_weight,
                     unlabeled_kd_gate=self.bridge.unlabeled_kd_gate, hard_gt_only=hard_only)
        w_dc = self.bridge.distractor_compete_weight
        distractor = _distractor_mask(batch.distractor_mask, target_masks)
        if distractor is not None:
            orig_writer = self._writer_loss
            active = objects[:, None, :, None, None]
            def _writer_with_distractor(*args, target_masks, **kwargs):
                return orig_writer(*args, target_masks=target_masks.masked_fill(~active, 0),
                                   distractor_mask=distractor, **kwargs)
            self._writer_loss = _writer_with_distractor
        objective = g62._bind(g62.CausalEndpointStage3Bridge.__call__, endpoint_kd_loss=kd)
        result = objective(self, x, p, target_masks=target_masks, valid_objects=objects,
                           valid_frame_mask=context, supervise_frame_mask=supervise,
                           ignore_pixel_mask=batch.ignore_pixel_mask, sample_weights=batch.sample_weights,
                           unknown_void_frames=batch.unknown_void_frames)
        if w_dc:
            ok = g59._valid_pixels(target_masks, batch.ignore_pixel_mask)
            dc = _distractor_compete(result.mask_logits, target_masks, distractor, context, supervise, ~ok,
                                     objects, batch.sample_weights, batch.unknown_void_frames,
                                     batch.target_vanished, self._group)
            term = w_dc * dc
            result = result._replace(loss=result.loss + term, hard_loss=result.hard_loss + term)
        if hard_only:
            # Keep zero-gradient writer edges for both static and dynamic DDP.
            zero = result.writer_aux_loss.reshape(-1)[:0].sum()
            result = result._replace(loss=result.hard_loss + zero, writer_aux_loss=zero)
        if self.bridge._anchors_occupancy():
            # Q4 may omit occupancy entirely. Keep its reducer hooks even without KD.
            result = result._replace(loss=result.loss + result.occ_logits.reshape(-1)[:0].sum(dtype=torch.float32))
        return result

    def __call__(self, frames, prompt=None, **kwargs):
        batch = frames if isinstance(frames, _TrainBatch) else _TrainBatch(frames, prompt, **kwargs)
        frames = batch.frames
        # Decide from the original clip batch, before expansion over objects
        # or teacher chunking. This scope includes static step recording.
        with self._lease._lock, self.bridge._count_stairs(), ExitStack() as stack:
            if self.bridge.accelerated and _use_checkpoint(
                    self.bridge.checkpoint_large_blocks, frames.size(-1), frames.size(0)):
                _checkpoint_large_blocks(stack, _raw(self.student),
                                         force=self.bridge.checkpoint_large_blocks is True)
                self.bridge.stats["checkpoint_calls"] += 1
            return self._objective(batch)


def _expand(x, k):
    return x if k == 1 else x.repeat_interleave(k, 0)


def _teacher_cap(size, batch_size):
    # Two 1024 clips amortize the prefix launches at MBS 2. At MBS 4
    # the second clip raises the peak size of the shared graph pool.
    if size == 512:
        return 4
    return 1 if batch_size >= 4 else 2


_NATIVE_LINEAR_FORWARD = inspect.getattr_static(torch.nn.Linear, "forward")
_NATIVE_MODULE_CALL = inspect.getattr_static(torch.nn.Module, "__call__")
_NATIVE_CALL_IMPL = inspect.getattr_static(torch.nn.Module, "_call_impl")


def _native_dispatch_function(cls, attr, reference, module, owner, name):
    # Identity catches later replacements. Check provenance too, since a
    # wrapper (even functools.wraps) can already be installed at import.
    # A descriptor can return the native function only for class access.
    fn = inspect.getattr_static(cls, attr)
    return (inspect.isfunction(fn) and fn is reference and fn is getattr(cls, attr)
            and fn.__module__ == module.__name__ and fn.__qualname__ == f"{owner}.{name}"
            and fn.__globals__ is vars(module) and fn.__code__.co_filename == module.__file__
            and fn.__code__.co_name == name and fn.__closure__ is None
            and fn.__defaults__ is None and fn.__kwdefaults__ is None)


def _native_module_dispatch(cls):
    module = torch.nn.modules.module
    return (module.__name__ == "torch.nn.modules.module"
            and _native_dispatch_function(cls, "__call__", _NATIVE_MODULE_CALL, module, "Module", "_wrapped_call_impl")
            and _native_dispatch_function(cls, "_call_impl", _NATIVE_CALL_IMPL, module, "Module", "_call_impl"))


def _native_linear_dispatch(cls):
    if cls is not torch.nn.Linear or not _native_module_dispatch(cls):
        return False
    module = torch.nn.modules.linear
    return (module.__name__ == "torch.nn.modules.linear"
            and _native_dispatch_function(cls, "forward", _NATIVE_LINEAR_FORWARD, module, "Linear", "forward")
            and _NATIVE_LINEAR_FORWARD.__code__.co_names == ("F", "linear", "weight", "bias"))


def _teacher_engines_eligible(model, *, size=None, t_len=None):
    # Recheck the live trunk before every engine scope. G26 consumes weights
    # directly, so even eager dispatch must respect projection hooks.
    config = getattr(model, "config", None)
    if (not hasattr(model, "blocks") or getattr(config, "d_model", None) != 2048
            or getattr(config, "causal_temporal", False) or any(_global_hook_key())
            or not _native_linear_dispatch(torch.nn.Linear)):
        return False
    from second_opt.vos.models import VOSHybridBlock
    from second_opt.vos.pre_mem_vis import vis_pre_model_output_hook

    try:
        if not g63a._RGBWindows.eligible(types.SimpleNamespace(model=model)):
            return False
        for module in model.modules():
            if ("forward" in vars(module) or "_call_impl" in vars(module)
                    or not _native_module_dispatch(type(module))
                    or module._compiled_call_impl is not None):
                return False
            for name in _HOOK_DICTS:
                for hook in getattr(module, name).values():
                    if not (module is model and name == "_forward_hooks" and hook is vis_pre_model_output_hook):
                        return False
        if any(p._backward_hooks or p._post_accumulate_grad_hooks for p in model.parameters()):
            return False
        # G26 requires eight prefix rows from registers and prompt anchors.
        if model.registers is not None and model.registers.ndim != 3:
            return False
        registers = 0 if model.registers is None else model.registers.size(1)
        if registers + getattr(model.anchor_tok, "num_anchors", 0) != 8:
            return False
        if size is not None and size not in (512, 1024):
            return False
        grid = None if size is None else (t_len or 8, size // 16, size // 16)
        for block in model.blocks:
            if type(block) is not VOSHybridBlock:
                return False
            if block.kind != "A":
                continue
            mx = block.mixer
            # PR-2K calls the head count n_heads. Reject conflicting aliases.
            if (mx.n_heads != 16 or mx.n_kv_heads != 16 or getattr(mx, "num_heads", mx.n_heads) != 16
                    or mx.head_dim != 128 or type(mx.asym_kv_min_hw) is not int
                    or (grid is not None and not g63a._pool_kv(mx, grid))):
                return False
            for layer in (mx.wq, mx.wk, mx.wv, mx.wo):
                if (not _native_linear_dispatch(type(layer)) or layer.in_features != 2048
                        or layer.out_features != 2048 or layer.weight.shape != (2048, 2048)):
                    return False
        return True
    except (AttributeError, TypeError):
        return False  # Nonstandard blocks without the Soup7 mixer interface.


@contextmanager
def _native_teacher_fft():
    g29 = sys.modules.get(g63a.__package__ + ".g29_128m_fp8_staircase_and_fast_teacher_v2_sm103")
    if g29 is None:
        yield
        return
    owner = types.SimpleNamespace(enable_hyena_tc_fft_eval=False)
    with patch.object(g29._TLS, "active_g29_teacher_v2", owner, create=True):
        # Older G29 releases check global installs before the TLS flag.
        # Override only for this owner if a global student still wins.
        with g63a._CAPTURE_LOCK, ExitStack() as stack:
            previous = g29._hyena_caller_in_scope
            if previous():
                def in_scope():
                    return getattr(g29._TLS, "active_g29_teacher_v2", None) is not owner and previous()

                stack.enter_context(patch.object(g29, "_hyena_caller_in_scope", in_scope))
            yield


@contextmanager
def _endpoint_suffix(model, lengths):
    """Scope banked suffix patches to the actual teacher forwards, never replay."""
    if getattr(model.config, "objbank_mode", "none") == "none":
        yield True
        return
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as g71c

    eligible = (isinstance(model, g71c.models.CorrHyena4DV3) and g71c._g1_available(model)
                and all(g71c._suffix_eligible(model, t_frames=n, n_query=1, update_objbank_state=False,
                                              objbank_update_last_n=None) for n in lengths))
    if "forward" in vars(model):
        # G71C records objbank_suffix only in the installed method's closure.
        # Check the defining module and code name since @wraps hides the wrapper name.
        forward = model.forward
        fn = getattr(forward, "__func__", None)
        compatible = (eligible and getattr(forward, "__self__", None) is model
                      and isinstance(fn, types.FunctionType)
                      and fn.__globals__ is vars(g71c)
                      and fn.__code__.co_qualname == "install_g71c_g1_streaming.<locals>.forward"
                      and inspect.getclosurevars(fn).nonlocals.get("objbank_suffix") is True)
        yield compatible
        return
    with ExitStack() as stack:
        if eligible:
            stack.enter_context(g71c.install_g71c_g1_streaming(model, objbank_suffix=True))
        yield eligible


def _avg_hflip_endpoint(orig, flipped):
    """Align only the spatial logits. Occlusion columns retain their object order."""
    m0, o0 = orig
    m1, o1 = flipped
    mask_avg = ((m0.float() + m1.float().flip(-1)) * 0.5).to(dtype=m0.dtype).contiguous()
    occ_avg = ((o0.float() + o1.float()) * 0.5).to(dtype=o0.dtype).contiguous()
    return mask_avg, occ_avg


def _pair(model, frames, prompt, objects):
    with _endpoint_suffix(model, (8, 16)) as suffix:
        return _prefix_pair(model, frames, prompt, objects, suffix)


def _prefix_pair(model, frames, prompt, objects, suffix):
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
        # Only suffix decoders need a single f2 row. All correspondence, MoE,
        # SDPA and temporal filters are recomputed on the physical prefix.
        payload = {key: _expand(v[:, n-1:n] if suffix and key == "f2_rgb" else v[:, :n], k)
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


def _release_rollout_pins(pins, pre=0):
    dicts = [item for item in pins[pre:] if isinstance(item, dict)]
    if dicts:
        leaves = []
        stack = list(dicts)
        while stack:
            obj = stack.pop()
            if torch.is_tensor(obj):
                leaves.append(obj)
            elif isinstance(obj, dict):
                stack.extend(obj.values())
            elif isinstance(obj, (tuple, list)):
                stack.extend(obj)
        if leaves:
            g29 = g63a._providers().g29
            with g29._LOCK:
                for t in leaves:
                    kid = id(t)
                    cur = g29._EVAL_KF_TC_SIDE.get(kid)
                    if cur is not None and cur[0]() is t:
                        g29._EVAL_KF_TC_SIDE.pop(kid, None)
        for d in dicts:
            d.clear()
    pins.clear()


def _collect_rollout_filters(*, drain):
    gc.collect()
    if drain:
        g29 = g63a._providers().g29
        with g29._LOCK:
            g29._drain_dead_eval_kf_locked()


_RUNTIME_CACHE_DICTS = ("_rope_tables", "_asym_rope_tables", "_rope_cache", "_cached_rope",
                        "_coord_cache", "_grid_cache", "_scan_mask_cache", "_ptr_grid_cache",
                        "_causal_mask_cache", "_eval_filter_cache")


def _private_plan_model(model):
    """Preserve shared weights and module aliases, isolate runtime state before any engine patches."""
    copies = {}
    for module in model.modules():
        private = copy.copy(module)
        private._parameters = module._parameters.copy()
        private._buffers = module._buffers.copy()
        for name in _RUNTIME_CACHE_DICTS:
            if isinstance(vars(module).get(name), dict):
                setattr(private, name, {})
        copies[module] = private
    for module, private in copies.items():
        private._modules = {name: copies[child] if child is not None else None
                            for name, child in module._modules.items()}
    return copies[model]


class _Plan:
    """One ordered CUDA graph for the shared encoder and both prefix DAGs."""

    def __init__(self, model, inputs, mode, *, pool):
        if not _teacher_engines_eligible(model, size=inputs[0].shape[-1]):
            raise ValueError("unsupported teacher for single-chunk graph")
        # Keep packed spatial weights alive for this graph only. The source
        # teacher retains its exact parameter storage and version signature.
        self.packed = model = g63b._pack_convolutions(_private_plan_model(model))
        self.inputs = tuple(x.contiguous().clone() if x is not None else None for x in inputs)
        self.graph = torch.cuda.CUDAGraph()
        self.pins = []
        try:
            self._record(model, inputs, mode, pool)
        except BaseException:
            try:
                if inputs[0].is_cuda:
                    torch.cuda.synchronize(inputs[0].device)
            finally:
                _release_rollout_pins(self.pins)
                _collect_rollout_filters(drain=True)
            raise

    def _record(self, model, inputs, mode, pool):
        counts = defaultdict(int)
        size = inputs[0].shape[-1]
        # Cached allocator blocks belong to a stream. Use the training
        # stream for both graphs so their temporary storage can be reused.
        caller = torch.cuda.current_stream()
        stream = caller
        if caller == torch.cuda.default_stream(inputs[0].device):
            stream = torch.cuda.Stream(device=inputs[0].device)
            stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False), \
                g63a._preserve_teacher_diagnostics(model), \
                g63a._engines(model, size, g63a._MODES[mode], self.pins, counts), ExitStack() as hooks:
            state = types.SimpleNamespace(capturing=False)
            g63a._pin_hyena_tables(hooks, state, self.pins)
            # Warmup creates persistent filters and position tables. Earlier
            # graphs can still write any free block in the shared pool.
            _pair(model, *self.inputs)
            self._pin_tables()
            counts.clear()
            state.capturing = True
            with _capture_graph(self.graph, stream=stream, pool=pool.id):
                self.outputs = _pair(model, *self.inputs)
                self._pin_tables()
        if stream != caller:
            caller.wait_stream(stream)
        self.calls = dict(counts)
        if counts["g26_qkv"] != 8 or (mode == "fp8_fast" and (
                counts["fp8_sdpa"] != 8 or (size == 1024 and counts["g29_fft"] != 8))):
            raise RuntimeError(f"incomplete teacher engines {self.calls}")

    def _pin_tables(self):
        # Keep the actual storage even if a cache entry is replaced. Retirement
        # clears the private dictionaries and drops the snapshots after sync.
        caches = [cache for module in self.packed.modules() for name in _RUNTIME_CACHE_DICTS
                  if isinstance(cache := vars(module).get(name), dict) and cache]
        pinned = {id(item) for item in self.pins if isinstance(item, dict)}
        self.pins.extend(cache for cache in caches if id(cache) not in pinned)
        self.pins.append(tuple(t for t in torch.utils._pytree.tree_leaves(caches) if torch.is_tensor(t)))

    def replay(self, inputs):
        for dst, src in zip(self.inputs, inputs, strict=True):
            if dst is not None:
                dst.copy_(src)
        self.graph.replay()
        return self.outputs


def apply_g65_ablation_lr_scales(param_groups):
    """Split tagged parameters before optimizer construction, preserving group options."""
    groups = []
    for group in param_groups:
        if group.get("_lr_scale_applied"):
            groups.append(group)
            continue
        params = list(group["params"])
        names = group.get("param_names")
        if names is not None and len(names) != len(params):
            raise ValueError("param_names must match params")
        ordinary, tagged = [], []
        for i, param in enumerate(params):
            scale = _ablation_scalar(getattr(param, "_lr_scale", 1.), "_lr_scale", positive=True)
            # Stock Hyena positional weights carry BOTH a scale and a no-decay
            # hint. G65 AdamW historically ignored both on those tensors.
            no_decay = getattr(param, "_no_weight_decay", False)
            named_ablation = names is not None and names[i].rsplit(".", 1)[-1] in ("absent_null_sink", *_FREEZE_NAMES)
            managed = named_ablation or getattr(param, "_g65_ablation_param", False)
            if not managed and (scale == 1. or no_decay):
                ordinary.append(i)
                continue
            single = dict(group, params=[param], lr=group["lr"] * scale,
                          base_lr=group.get("base_lr", group["lr"]) * scale, _lr_scale_applied=True)
            if names is not None:
                single["param_names"] = [names[i]]
            if "initial_lr" in group:
                single["initial_lr"] = group["initial_lr"] * scale
            if managed:
                single["weight_decay"] = 0.
            tagged.append(single)
        if not tagged and isinstance(group["params"], (list, tuple)):
            groups.append(group)
        elif ordinary:
            stock = dict(group, params=[params[i] for i in ordinary])
            if names is not None:
                stock["param_names"] = [names[i] for i in ordinary]
            groups.append(stock)
        groups.extend(tagged)
    return groups


def build_g65_ablation_adamw_param_groups(model, *, lr, weight_decay=0.0):
    """Build AdamW groups for the trainable parameters of a student or bridge."""
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    groups = apply_g65_ablation_lr_scales([dict(params=list(trainable.values()), param_names=list(trainable),
                                              lr=lr, weight_decay=weight_decay)])
    for group in groups:
        del group["param_names"]
    return groups


def _check_ddp_ablations(student, names):
    # _module_parameters also contains frozen tensors. Only GradBucket exposes
    # the identities actually captured by the C++ reducer at DDP construction.
    owned = {id(p) for bucket in student.reducer._get_zeros_like_grad_buckets()
             for p in bucket.parameters()}
    captured = {}
    for name in names:
        param = student.module.get_parameter(name)
        if not param.requires_grad or id(param) not in owned:
            raise ValueError(f"{name} is frozen or missing from the DDP reducer. "
                             "Load the checkpoint and prepare the student before wrapping in DDP.")
        captured[name] = param
    return captured


def prepare_g65_student_for_ddp(
    student, *, qm_absent_null_sink: bool = False, gdn2_l5_soft_occ_freeze: bool = False,
    gdn2_l5_occ_freeze_init_bias: float | None = None, qm_absent_null_sink_lr_scale: float | None = None,
):
    """Register trainable ablations and set strides before DDP snapshots the student."""
    if isinstance(student, DDP):
        raise ValueError("prepare the bare student before constructing DDP")
    if type(gdn2_l5_soft_occ_freeze) is not bool or type(qm_absent_null_sink) is not bool:
        raise TypeError("gdn2_l5_soft_occ_freeze and qm_absent_null_sink must be bool")
    restored = getattr(student, "_g65_ablations", {})
    qm = getattr(student, "qm_refiner", None)
    # A layout-only prepare (e.g. the DDP smoke test) leaves restored options alone.
    bias, scale = _ablation_settings(
        gdn2_l5_soft_occ_freeze, qm_absent_null_sink,
        0. if gdn2_l5_occ_freeze_init_bias is None else gdn2_l5_occ_freeze_init_bias,
        (g63b._sink_lr_scale(qm) if qm_absent_null_sink else 1.)
        if qm_absent_null_sink_lr_scale is None else qm_absent_null_sink_lr_scale)
    _validate_live_ablations(student, gdn2_l5_soft_occ_freeze, qm_absent_null_sink, bias)
    if gdn2_l5_soft_occ_freeze:
        mixer = _freeze_block(student).mixer
        if not restored.get("gdn2_l5_soft_occ_freeze") and not getattr(student, "_g65_prepared_soft_freeze", False):
            student._g65_freeze_slots = _ablation_slots(mixer, _FREEZE_NAMES)
            student._g65_prepared_soft_freeze = True
            if getattr(mixer, "occ_freeze_bias", None) is None:
                student._g65_prepared_occ_freeze_init_bias = bias
        _register_soft_freeze(student, init_bias=bias)
        _enable_ablation_grads(mixer, _FREEZE_NAMES)
    if qm_absent_null_sink:
        if not restored.get("qm_absent_null_sink") and not getattr(student, "_g65_prepared_sink", False):
            student._g65_sink_slots = _ablation_slots(qm, ("absent_null_sink",))
            student._g65_prepared_sink = True
        _register_sink(student, lr_scale=scale)
        _enable_ablation_grads(qm, ("absent_null_sink",))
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

    def wrap(mod):
        fn = mod.forward

        def forward(x):
            if (force or x.numel() >= 2**29) and torch.is_grad_enabled():
                # A reset guard goes away before backward. A one-shot user
                # hook may also produce a different value on replay. Retain
                # just this guarded block on this tick, then resume checkpointing.
                guarded = _RESET_GUARDS.get()
                if guarded and not guarded.isdisjoint(mod.modules()):
                    return fn(x)
                return checkpoint(fn, x, use_reentrant=False, preserve_rng_state=False)
            return fn(x)
        return forward

    for path in ("stem.s2_blk", "stem.s4_blk", "decoder.fuse_s4.1", "decoder.iter_corr.iter_fb_s4.1"):
        try:
            mod = raw.get_submodule(path)
        except AttributeError:
            continue
        stack.enter_context(patch.object(mod, "forward", wrap(mod)))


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
    # G29 may compile this instance in place. Undo that after its hooks
    # detach and before a temporary sink parameter leaves the module.
    refiner = getattr(raw, "qm_refiner", None)
    if refiner is not None and refiner._compiled_call_impl is None:
        stack.enter_context(patch.object(refiner, "_compiled_call_impl", None))
        # The native forward also checks this mode before allowing live grads.
        stack.enter_context(patch.object(refiner, "_g3_compile_mode",
                                         getattr(refiner, "_g3_compile_mode", ""), create=True))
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


class _GraphDDPLogger:
    """Skip event synchronization on this wrapper only. Keep the reducer's native logger alive."""

    def __init__(self, logger):
        self._logger = logger

    @classmethod
    def install(cls, stack, wrapper, sample_rate=100):
        proxy = cls(wrapper.logger)
        # DDP exposes a setter but no getter. Track successful lease-local changes.
        proxy.sample_rate = sample_rate
        setter = wrapper._set_ddp_runtime_logging_sample_rate

        def set_rate(sample_rate):
            setter(sample_rate)
            proxy.sample_rate = sample_rate

        stack.enter_context(patch.object(wrapper, "logger", proxy))
        stack.enter_context(patch.object(wrapper, "_set_ddp_runtime_logging_sample_rate", set_rate))
        return wrapper, proxy, set_rate, sample_rate

    def set_runtime_stats_and_log(self):
        # Keep eager warmups and shape switches free of timing synchronizations.
        pass

    def __getattr__(self, name):
        return getattr(self._logger, name)


@contextmanager
def _capture_training_graph(bridge, graph, **kwargs):
    # After DDP's ten mandatory timing iterations, keep the native reducer
    # from recording graph-owned events that its logger could read after close.
    with ExitStack() as restore:
        for wrapper in (bridge.student, bridge.writer_aux):
            if isinstance(wrapper, DDP):
                setter = wrapper.reducer._set_ddp_runtime_logging_sample_rate
                setter(2147483647)
                restore.callback(setter, wrapper.logger.sample_rate)
        with _capture_graph(graph, **kwargs):
            yield


@dataclass
class _GraphPlans:
    # The student depends on the teacher plan. Retire them together.
    teacher: _Plan | None = None
    signature: tuple | None = None
    training: _StaticTrainStep | _StaticRollout | None = None
    warm: int = 0
    hyena_tables: tuple = ()
    teacher_filters: dict | None = None


def _hyena_table_spec(entry):
    # Check live leaves without reading device data or retaining pool storage.
    return torch.utils._pytree.tree_map(
        lambda t: (t.shape, t.dtype, t.device) if torch.is_tensor(t) and t.data_ptr() else None, entry)


_HYENA_TABLE_CACHES = {
    "_w10_get_1d_dft_tables": "_W10_DFT1D_TABLE_CACHE",
    "_w10_get_cufft_bwd_phase": "_W10_PHASE_TABLE_CACHE",
    "_get_temporal_dft_tables": "_DFT_CACHE",
    "_get_spatial_2d_dft_tables": "_SPATIAL_2D_DFT_CACHE",
}


def _table_args(getter, args, kwargs):
    return inspect.signature(getter).bind(*args, **kwargs).args if kwargs else args


_TABLE_OWNER = "g65_hyena_table_owner"


def _table_dispatch(name, getter, lock, active):
    @wraps(getter)
    def lookup(*args, **kwargs):
        # Deep reentrant backward may still move to an engine worker.
        # PyTorch propagates its TLS to that worker, unlike threading.local.
        tid = threading.get_ident()
        with lock:
            frames = active.get(tid)
            if not frames and torch._C._is_key_in_tls(_TABLE_OWNER):
                frames = active.get(torch._C._get_obj_in_tls(_TABLE_OWNER))
            callback = frames[-1][1] if frames else None
        return getter(*args, **kwargs) if callback is None else callback(name, getter, *args, **kwargs)

    return lookup


@contextmanager
def _legacy_table_hooks(names, callback):
    # Older accepted G63A releases predate the shared dispatcher.
    from second_opt.vos import hyena_nd

    lock, registry = vars(hyena_nd).setdefault("_G77_TABLE_HOOK_DISPATCHER", (threading.Lock(), {}))
    tid, token = threading.get_ident(), object()
    installed = []
    try:
        with lock:
            for name in names:
                if name not in registry:
                    getter, active = getattr(hyena_nd, name), {}
                    setattr(hyena_nd, name, _table_dispatch(name, getter, lock, active))
                    registry[name] = getter, active
                _, active = registry[name]
                active.setdefault(tid, []).append((token, callback))
                installed.append(name)
        yield
    finally:
        with lock:
            for name in installed:
                getter, active = registry[name]
                frames = active[tid]
                frames[:] = [frame for frame in frames if frame[0] is not token]
                if not frames:
                    del active[tid]
                if not active:
                    setattr(hyena_nd, name, getter)
                    del registry[name]


@contextmanager
def _student_table_hooks(callback):
    from second_opt.vos import hyena_nd

    hooks = getattr(g63a, "_hyena_table_hooks", None) or _legacy_table_hooks
    with hooks(_HYENA_TABLE_CACHES, callback):
        # Keep G63A's registry and teardown, including overlapping teacher
        # scopes. Always dispatch from the original getter, never a wrapper.
        lock, registry = hyena_nd._G77_TABLE_HOOK_DISPATCHER
        with lock:
            for name in _HYENA_TABLE_CACHES:
                getter, active = registry[name]
                setattr(hyena_nd, name, _table_dispatch(name, getter, lock, active))
        yield


@contextmanager
def _autograd_table_owner():
    # Hook lifetimes can span threads. Only the lexical execution scope
    # may change the caller's autograd state and propagate it to workers.
    owner = threading.get_ident()
    present = torch._C._is_key_in_tls(_TABLE_OWNER)
    prior = torch._C._get_obj_in_tls(_TABLE_OWNER) if present else None
    with ExitStack() as restore:
        restore.enter_context(torch.autograd.grad_mode.set_multithreading_enabled(False))
        torch._C._stash_obj_in_tls(_TABLE_OWNER, owner)
        if present:
            restore.callback(torch._C._stash_obj_in_tls, _TABLE_OWNER, prior)
        else:
            restore.callback(torch._C._remove_obj_from_tls, _TABLE_OWNER)
        try:
            yield
        finally:
            if threading.get_ident() != owner:
                restore.pop_all()
                raise RuntimeError("autograd table owner must exit on its entering thread")


@contextmanager
def _record_hyena_tables(pair):
    # Warmup evacuates new tensors from the scratch pool. Retain only specs.
    required = dict(pair.hyena_tables)

    def track(name, getter, *args, **kwargs):
        args = _table_args(getter, args, kwargs)
        entry = getter(*args)
        if (name, args) not in required:
            required[name, args] = _hyena_table_spec(entry)
        return entry

    with _student_table_hooks(track):
        yield
    pair.hyena_tables = tuple(required.items())


def _ensure_warm_hyena_tables(pair):
    from second_opt.vos import hyena_nd as hyena

    # Keep strong references as each lookup completes. The bounded global
    # caches may evict any of these entries before recording even starts.
    tables = {}
    for (name, args), spec in pair.hyena_tables:
        device = args[-1]
        key = (*args[:-1], device.type, device.index)
        cache_name = _HYENA_TABLE_CACHES[name]
        if cache_name == "_W10_PHASE_TABLE_CACHE" and not hasattr(hyena, cache_name):
            cache_name = "_W10_BWD_PHASE_CACHE"
        cache = getattr(hyena, cache_name)
        entry = cache.get(key)
        if _hyena_table_spec(entry) != spec:
            cache.pop(key, None)
            entry = getattr(hyena, name)(*args)
            if _hyena_table_spec(entry) != spec:
                raise RuntimeError("Hyena table missing after warmup")
        tables[name, args] = entry
    return tables


def _capture_hyena_tables(tables):
    def lookup(name, getter, *args, **kwargs):
        key = name, _table_args(getter, args, kwargs)
        if key not in tables:
            raise RuntimeError("missing warmed Hyena table during capture")
        return tables[key]

    return _student_table_hooks(lookup)


def _lease_locked(fn):
    @wraps(fn)
    def call(self, *args, **kwargs):
        with self._lease._lock:
            return fn(self, *args, **kwargs)
    return call


def _preserve_teacher_diagnostics(fn):
    @wraps(fn)
    def call(self, frames, *args, **kwargs):
        teacher = self.teacher
        missing = object()
        mid = getattr(teacher, "mid_corr_block", None)
        saved = [(module, name, getattr(module, name, missing))
                 for module in (teacher, mid) if module is not None
                 for name in ("_last_mid_tap", "_last_mid_delta_x", "_pre_occ_last")]
        try:
            # Cached windows execute inside the already-validated FP8 scope.
            # Its temporary QKV/SDPA overrides would fail a second eligibility check.
            native = (self.teacher_mode == "bf16_exact"
                      or (kwargs.get("rgb_cache") is None
                          and not _teacher_engines_eligible(teacher, size=frames.size(-1))))
            with _native_teacher_fft() if native else nullcontext():
                return fn(self, frames, *args, **kwargs)
        finally:
            for module, name, value in saved:
                if value is not missing:
                    setattr(module, name, value)
                elif hasattr(module, name):
                    delattr(module, name)
    return call


_POOL_CACHES = {
    "gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe": ("_CONST_SCALARS_CACHE",),
    "gb300_speedup_lab.walnut_h4k4_lab.g29_128m_fp8_staircase_and_fast_teacher_v2_sm103": ("_DFT_MATS_CACHE",),
    "second_opt.vos.corr_kernels": ("_COORD_CACHE",),
    "second_opt.vos.hyena_nd": ("_DFT_CACHE", "_SPATIAL_2D_DFT_CACHE", "_CONV1D_T_DIAG_CACHE",
                                "_W10_DFT1D_TABLE_CACHE", "_W10_PHASE_TABLE_CACHE", "_W10_BWD_PHASE_CACHE"),
    "second_opt.vos.sm103_speedups.gluon_nvfp4_hyena_sm103": (
        "_GLUON_HYENA_DFT_CACHE", "_GLUON_EMPTY_SENTINELS", "_GLUON_Q64_DESC_CACHE"),
    "second_opt.vos.nvfp4_mlp": ("_RHT16_MAT_CACHE", "_RHT64_BF16_CACHE", "_GPU_SR_SEED_BUFS"),
    "second_opt.vos.nvfp4_qkv": ("_EMPTY_SENTINELS",),
    "second_opt.vos.attention_3d": ("_CUDNN_CONST_SCALARS_CACHE", "_CUDNN_DEV_SCRATCH_CACHE"),
    "second_opt.vos.metrics": ("_DISK_KERNEL_TORCH_CACHE",),
    "second_opt.vos.loss_kernels_q4": ("_DUMMY_CACHE", "_ONES_CACHE", "_SCRATCH_CACHE"),
}


# Instance checks can consult a control's __class__. Admit only concrete
# scalar types, excluding numeric subclasses and NumPy dates and durations.
_EXACT_BOOL_IDS = frozenset(map(id, (bool, np.bool_)))
_EXACT_INT_IDS = frozenset(map(id, (int, np.int8, np.int16, np.int32, np.int64, np.longlong,
                                    np.uint8, np.uint16, np.uint32, np.uint64, np.ulonglong)))
_EXACT_FLOAT_IDS = frozenset(map(id, (float, np.float16, np.float32, np.float64)))
_EXACT_REAL_IDS = _EXACT_INT_IDS | _EXACT_FLOAT_IDS
_EXACT_SCALAR_IDS = _EXACT_REAL_IDS | _EXACT_BOOL_IDS | frozenset(map(id, (str, type(None))))
_EXACT_NP_IDS = frozenset(map(id, (
    np.bool_, np.int8, np.int16, np.int32, np.int64, np.longlong,
    np.uint8, np.uint16, np.uint32, np.uint64, np.ulonglong,
    np.float16, np.float32, np.float64, np.longdouble, np.complex64, np.complex128, np.clongdouble,
    np.str_, np.bytes_, np.void, np.datetime64, np.timedelta64,
)))
_CONTAINER_IDS = frozenset(map(id, (dict, list, tuple, set, frozenset, deque)))
_POLICY_BASE_IDS = _CONTAINER_IDS | frozenset(map(id, (
    bool, int, float, complex, str, bytes, bytearray, memoryview, array.array,
    Decimal, Fraction, np.generic, np.ndarray, torch.Tensor,
)))
_EXACT_POLICY_IDS = _POLICY_BASE_IDS | _EXACT_NP_IDS
_STATE_HOOKS = frozenset(("_state_dict_hooks", "_state_dict_pre_hooks",
                          "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks"))
_NUMERIC_OPS = ("__float__", "__int__", "__index__", "__bool__", "__complex__",
                "__lt__", "__le__", "__gt__", "__ge__")
# CPython populates wrapper_descriptor rich-compare slots on these exact non-orderable C types.
_SAFE_IDENTITY_IDS = frozenset(map(id, (
    weakref.ReferenceType, types.MethodType, types.BuiltinFunctionType,
)))
_TENSOR_ID = id(torch.Tensor)
_REG_TENSOR_IDS = frozenset(map(id, (torch.nn.Parameter, torch.nn.Buffer)))
_EXACT_TENSOR_IDS = _REG_TENSOR_IDS | {_TENSOR_ID}
_DICT_IDS = frozenset(map(id, (dict, OrderedDict)))
_JSON_NUMBER_IDS = frozenset(map(id, (int, float)))


_TYPE_MRO = type.__dict__["__mro__"].__get__
_TYPE_DICT = type.__dict__["__dict__"].__get__


def _mro_ids(v):
    return tuple(map(id, _TYPE_MRO(type(v))))


def _static_dataclass_fields(bases):
    # Read the first declaration in MRO order without binding descriptors.
    for base in bases:
        namespace = _TYPE_DICT(base)
        if "__dataclass_fields__" in namespace:
            fields = namespace["__dataclass_fields__"]
            if type(fields) is not dict or not all(
                    type(k) is str and type(f) is Field and type(f.name) is str and f.name == k
                    for k, f in fields.items()):
                return NotImplemented
            # Like dataclasses.fields(), exclude ClassVar and InitVar.
            return tuple(f.name for f in fields.values() if f._field_type is _FIELD)
    return None


def _is_tensor(v):
    return _TENSOR_ID in _mro_ids(v)


def _is_registered_tensor(v):
    # PyTorch can return a plain Tensor tagged as a Buffer or Parameter.
    return (not _REG_TENSOR_IDS.isdisjoint(_mro_ids(v)) or
            (type(v) is torch.Tensor and
             (vars(v).get("_is_buffer") is True or vars(v).get("_is_param") is True)))


def _norm_scalar(v):
    if id(type(v)) in _EXACT_BOOL_IDS:
        return "b", bool(v)
    if id(type(v)) in _EXACT_INT_IDS:
        return "i", int(v)
    if id(type(v)) in _EXACT_FLOAT_IDS:
        return "f", float(v)
    if type(v) is complex:
        return "c", float(v.real), float(v.imag)
    if type(v) is str or v is None:
        return v
    return NotImplemented


def _norm_attr(v):
    # Registered tensors live in _parameters and _buffers and have separate
    # storage keys. Only read a configuration tensor's value on the CPU.
    if id(type(v)) in _EXACT_TENSOR_IDS:
        if v.numel() == 1 and v.device.type == "cpu":
            if v.ndim == 0:
                return "cpu0", str(v.dtype), _norm_scalar(v.item())
            version = None if v.is_inference() else v._version
            return "cpu1", str(v.dtype), v.shape, v.stride(), version, _norm_scalar(v.item())
        version = None if v.is_inference() else v._version
        return v.device, v.dtype, v.shape, v.stride(), v.data_ptr(), version
    return _norm_scalar(v)


def _cfg_scalar(v, name, *, read=True):
    if id(type(v)) in _EXACT_TENSOR_IDS:
        if _is_registered_tensor(v):
            raise TypeError(f"{name} cannot be a parameter or buffer")
        if v.device.type != "cpu" or v.ndim != 0 or v.is_complex():
            raise TypeError(f"{name} must be a Python or CPU scalar, got {v.device} tensor")
        return v.item() if read else v
    if id(type(v)) not in _EXACT_SCALAR_IDS:
        raise TypeError(f"{name} must be a Python or CPU scalar")
    return v


def _cfg_float(obj, name, default):
    return float(_cfg_scalar(getattr(obj, name, default), name))


def _cfg_bool(v, name, *, read=True):
    v = _cfg_scalar(v, name, read=False)
    if id(type(v)) in _EXACT_TENSOR_IDS:
        if v.dtype != torch.bool:
            raise TypeError(f"{name} must be bool")
        return v.item() if read else v
    if id(type(v)) not in _EXACT_BOOL_IDS:
        raise TypeError(f"{name} must be bool")
    return bool(v)


_FLOAT32_MAX = torch.finfo(torch.float32).max
_INT32_MAX = 2**31 - 1
_LOV_SEED_RANGE = (-2**62, 2**62 - 1)
_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64,
               torch.uint8, torch.uint16, torch.uint32, torch.uint64)
_WEIGHT_DTYPES = (*_FLAG_FLOATS, torch.bool, *(dt for dt in _INT_DTYPES if dt != torch.uint16))
_Q4_INT_BOUNDS = {
    "_py_lov_seed": _LOV_SEED_RANGE,
    "empty_topk_pixels": (1, _INT32_MAX),
    "lovasz_num_points": (1, _INT32_MAX),
    "ohem_min_pixels": (1, _INT32_MAX),
    "boundary_radius": (0, _INT32_MAX),
    "distractor_guard_radius": (0, _INT32_MAX),
    "flicker_guard_radius": (0, _INT32_MAX),
    "distractor_topk_pixels": (0, _INT32_MAX),
    "_py_distractor_topk_pixels": (0, _INT32_MAX),
}
_Q4_MARGINS = frozenset(("empty_max_logit_margin", "distractor_margin", "proto_margin_same",
                         "proto_margin_anc", "mo_compete_margin"))


_Q4_POSITIVE = frozenset(("dice_eps", "scale_area_beta", "scale_area_ref", "scale_area_min", "scale_area_max"))
_Q4_UNIT_INTERVAL = frozenset(("focal_alpha", "tversky_alpha", "tversky_beta", "distractor_topk_blend"))


def _q4_int(v, name, bounds, *, read):
    v = _cfg_scalar(v, name, read=False)
    if id(type(v)) in _EXACT_TENSOR_IDS:
        if v.dtype not in _INT_DTYPES:
            raise TypeError(f"{name} must be an integer")
        if not read:
            return v
        v = v.item()
    if id(type(v)) not in _EXACT_INT_IDS:
        raise TypeError(f"{name} must be an integer")
    value = int(v)
    if not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"{name} outside integer range {bounds}")
    return value


def _q4_float(v, name, *, read, signed):
    v = _cfg_scalar(v, name, read=False)
    if id(type(v)) in _EXACT_TENSOR_IDS:
        if v.dtype == torch.bool:
            raise ValueError(f"{name} cannot be bool")
        if not v.is_floating_point() and v.dtype not in _INT_DTYPES:
            raise TypeError(f"{name} must be a real scalar")
        if not read:
            return v
        v = v.item()
    if id(type(v)) in _EXACT_BOOL_IDS:
        raise ValueError(f"{name} cannot be bool")
    if id(type(v)) not in _EXACT_REAL_IDS:
        raise TypeError(f"{name} must be a real scalar")
    # Keep integer comparisons exact even one unit beyond the float32 limit.
    value = int(v) if id(type(v)) in _EXACT_INT_IDS else float(v)
    if not (-_FLOAT32_MAX if signed else 0.) <= value <= _FLOAT32_MAX:
        raise ValueError(f"{name} must be {'finite' if signed else 'nonnegative and finite'} in float32")
    if value != 0 and float(np.float32(float(value))) == 0.:
        raise ValueError(f"{name} underflows to zero in float32")
    if (name in _Q4_UNIT_INTERVAL or name == "set_distractor_topk_blend") and not 0. <= value <= 1.:
        raise ValueError(f"{name} must be in [0, 1]")
    if name in ("ohem_top_frac", "ohem_max_frac", "set_ohem_top_frac") and not (0. < value <= 1. and np.float32(value) > 0.):
        raise ValueError(f"{name} must be in (0, 1]")
    if name == "ohem_label_smoothing" and not (0. <= value < 1. and np.float32(value) < 1.):
        raise ValueError(f"{name} must be in [0, 1)")
    if name in _Q4_POSITIVE and np.float32(value) <= 0.:
        raise ValueError(f"{name} must be positive")
    if name == "distractor_min_pixels" and value < 1.:
        raise ValueError(f"{name} must be at least 1")
    return float(value)


def _loss_weight(v, name, *, read=True):
    return _q4_float(v, name, read=read, signed=False)


_Q4_FLAGS = frozenset((
    "sync_ddp_denoms", "_fixed_lovasz_seed", "fixed_lovasz_seed", "lovasz_error_ordered", "aux_native_res",
    "mo_corr_aux_proto", "_compile_core", "_q4_native", "_buffers_ready", "training",
))
_Q4_CONTROLS = frozenset(_Q4_INT_BOUNDS).union((
    "ohem_max_frac", "mo_ce_weight", "mo_obj_weight", "mo_compete_weight", "mo_compete_margin",
    "mo_iou_weight", "mo_occ_weight", "mo_prompt_ce_scale", "mo_occ_focal_gamma", "mo_occ_brier_weight",
))
_Q4_INTERNAL = frozenset(("_py_scalars", "_buffers_ready", "_py_distractor_topk_pixels"))
_HOOK_DICTS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
_HOOK_META = ("_forward_pre_hooks_with_kwargs", "_forward_hooks_with_kwargs", "_forward_hooks_always_called")
_HOOK_ATTRS = _HOOK_DICTS + _HOOK_META


_Q4_SCALARS = weakref.WeakKeyDictionary()
_Q4_PROXIES = weakref.WeakKeyDictionary()


def _read_q4_scalars(mapping):
    owner = mapping._owner()
    if owner is None:
        raise ReferenceError("Q4 owner no longer exists")
    return _Q4_SCALARS[owner]


class _ReadOnlyScalars(Mapping):
    """Live Q4 values. Reflected operations may only see disposable copies."""

    __slots__ = ("_owner",)

    def __new__(cls, owner):
        self = super().__new__(cls)
        object.__setattr__(self, "_owner", weakref.ref(owner))
        return self

    def __setattr__(self, name, value):
        raise TypeError("_py_scalars is read-only")

    def __delattr__(self, name):
        raise TypeError("_py_scalars is read-only")

    def __getitem__(self, key):
        return _read_q4_scalars(self)[key]

    def __iter__(self):
        return iter(tuple(_read_q4_scalars(self)))

    def __len__(self):
        return len(_read_q4_scalars(self))

    def copy(self):
        return dict(_read_q4_scalars(self))

    def __eq__(self, other):
        return self.copy() == other

    def __ne__(self, other):
        return self.copy() != other

    def __or__(self, other):
        return self.copy() | other

    def __ror__(self, other):
        return other | self.copy()

    def __repr__(self):
        return repr(self.copy())


def _publish_scalars(q4, values):
    _Q4_SCALARS[q4] = dict(values)
    proxy = _Q4_PROXIES[q4] = _ReadOnlyScalars(q4)
    object.__setattr__(q4, "_py_scalars", proxy)


class _ScalarWriter:
    """Give the native update method write access without ever unlocking Q4."""

    def __init__(self, q4):
        object.__setattr__(self, "_q4", q4)
        object.__setattr__(self, "_py_scalars", _Q4_SCALARS[q4])

    def __getattr__(self, name):
        return getattr(self._q4, name)

    def __setattr__(self, name, value):
        setattr(self._q4, name, value)


def _check_native_buffer(name, value, dtype):
    if id(type(value)) not in _EXACT_TENSOR_IDS or value.dtype is not dtype:
        raise TypeError(f"{name} must be a {dtype} buffer")


def _native_setter(name):
    return name.startswith("set_") and not hasattr(torch.nn.Module, name)


def _q4_control(obj, name, value, *, read, in_storage=False, scalar_entry=False):
    if type(name) is not str:
        raise TypeError("Q4 control name must be a string")
    if name in type(obj)._native_dtypes:
        _check_native_buffer(name, value, type(obj)._native_dtypes[name])
        return value
    if name.startswith(("_buf_", "_last_")):
        return value
    if name in ("_device_scalar", "_update_scalar") or _native_setter(name):
        raise TypeError(f"cannot override {name} on a bridge criterion")
    flag = name in _Q4_FLAGS or name.startswith(("_enable_", "_en_"))
    scalar = scalar_entry or name in type(obj)._scalar_fields or name in obj._py_scalars
    if in_storage and (flag or scalar or name in ("_base_v1", "loss_version", "_py_scalars")):
        raise TypeError(f"{name} cannot be registered on a bridge criterion")
    if name == "_base_v1":
        if value is not None:
            raise TypeError("_base_v1 must be None")
    elif name == "loss_version":
        if type(value) is not str or value != "v2":
            raise TypeError("loss_version must be 'v2'")
    elif name == "_py_scalars":
        if scalar_entry or value is not _Q4_PROXIES[obj]:
            raise TypeError("_py_scalars must be the owned read-only mapping")
    elif flag:
        return _cfg_bool(value, name, read=read)
    elif scalar:
        if value is None and name == "ohem_max_frac":
            return value
        if name in _Q4_INT_BOUNDS:
            return _q4_int(value, name, _Q4_INT_BOUNDS[name], read=read)
        return _q4_float(value, name, read=read, signed=name in _Q4_MARGINS)
    elif not in_storage and _is_tensor(value):
        # Optional schedules retain identity. Registered tensors can also be vectors.
        _cfg_scalar(value, name, read=False)
    return value


def _validate_native_flags(obj):
    # Preflight every storage location before a setter can branch or read its
    # arguments. Registration dictionaries can contain shadowed names.
    attrs = vars(obj)
    if id(type(attrs)) not in _DICT_IDS:
        raise TypeError("Q4 attributes must be a dict or OrderedDict")
    scalars = attrs.get("_py_scalars")
    if type(scalars) is not _ReadOnlyScalars or scalars is not _Q4_PROXIES.get(obj):
        raise TypeError("_py_scalars must be locked")
    if attrs.get("_buffers_ready") is not True:
        raise TypeError("_buffers_ready must be True")
    for hook_attr in _HOOK_ATTRS:
        if id(type(attrs.get(hook_attr))) not in _DICT_IDS:
            raise TypeError(f"{hook_attr} must be a dict or OrderedDict")
    storage = obj._buffers, obj._parameters, obj._modules
    if id(type(obj._buffers)) not in _DICT_IDS or not type(obj)._native_dtypes.keys() <= obj._buffers.keys():
        raise TypeError("Q4 storage must contain all native buffers")
    for fields in (attrs, *storage, scalars):
        if fields is not scalars and id(type(fields)) not in _DICT_IDS:
            raise TypeError("Q4 storage must be a dict or OrderedDict")
        # Compare by identity so dictionary equality never compares tensors.
        in_storage = any(fields is registered for registered in storage)
        for name, value in fields.items():
            _q4_control(obj, name, value, read=False, in_storage=in_storage, scalar_entry=fields is scalars)


def _validate_q4(q4):
    _validate_native_flags(q4)
    if "loss_version" not in vars(q4):
        raise TypeError("loss_version must be 'v2'")
    # Only after all maps pass preflight may we read CPU scalar values.
    for fields in (vars(q4), q4._py_scalars):
        for name, value in fields.items():
            if name in type(q4)._scalar_fields and id(type(value)) in _EXACT_TENSOR_IDS:
                _q4_control(q4, name, value, read=True)


def _checked_setter(method):
    name = method.__name__

    def argument(v, *, read):
        if name == "set_lovasz_seed":
            return _q4_int(v, name, _LOV_SEED_RANGE, read=read)
        if name == "set_distractor_topk_pixels":
            return _q4_int(v, name, _Q4_INT_BOUNDS["distractor_topk_pixels"], read=read)
        # Validate the input before native clamping, including the negative bound.
        return _q4_float(v, name, read=read, signed=True)

    def checked_args(args, kwargs, *, read):
        return (tuple(argument(v, read=read) for v in args),
                {k: argument(v, read=read) if k != "fixed" else
                 None if v is None else _cfg_bool(v, k, read=read) for k, v in kwargs.items()})

    @wraps(method)
    def checked(self, *args, **kwargs):
        checked_args(args, kwargs, read=False)
        _validate_native_flags(self)
        args, kwargs = checked_args(args, kwargs, read=True)
        return method(self, *args, **kwargs)
    return checked


_Q4_CLASS_LOCK = threading.RLock()


def __getattr__(name):
    if name != "_BridgeQ4":
        raise AttributeError(name)
    # Publish a stable module global so pickle can resolve it before any
    # bridge has been constructed, without importing PR-2K at module load.
    with _Q4_CLASS_LOCK:
        if name not in globals():
            _verify()
            from second_opt.vos.loss_kernels_q4 import VOSMultiObjLossQ4, _VOS_Q4_SCALAR_FIELDS

            class _BridgeQ4(VOSMultiObjLossQ4):
                __slots__ = ()
                _scalar_fields = _Q4_CONTROLS.union(_VOS_Q4_SCALAR_FIELDS)
                _native_dtypes = {f"_buf_{field}": torch.float32 for field in (
                    *_VOS_Q4_SCALAR_FIELDS, "w8", "call_w8", "s4_w2", "call_s4_w2", "zero",
                    "call_corr_aux_weight", "call_pointrend_weight", "call_proto_loss_weight",
                    "call_flicker_loss_weight", "call_flicker_occ_weight", "call_occ_brier_weight")}
                _native_dtypes.update(_buf_lov_seed=torch.int64, _buf_distractor_topk_pixels=torch.int32)

                def __init__(self, *args, **kwargs):
                    # The native constructor populates a plain dict before
                    # registering all packed buffers. Lock it before publication.
                    object.__setattr__(self, "_initializing_scalars", True)
                    try:
                        super().__init__(*args, **kwargs)
                        _publish_scalars(self, self._py_scalars)
                    finally:
                        object.__delattr__(self, "_initializing_scalars")
                    _validate_q4(self)

                @wraps(VOSMultiObjLossQ4.forward)
                def forward(self, *args, **kwargs):
                    # Native Q4 increments before using a dynamic seed. Restart
                    # at zero on crossing the upper bound, including eager calls.
                    if (type(self._py_lov_seed) is int and self._py_lov_seed == _LOV_SEED_RANGE[1]
                            and not _fixed_lovasz_seed(self)
                            and _lovasz_enabled(self)):
                        self.set_lovasz_seed(-1)
                    return super().forward(*args, **kwargs)

                def __copy__(self):
                    raise TypeError("Q4 requires deepcopy to keep flags and buffers independent")

                def __getstate__(self):
                    _validate_q4(self)
                    state = super().__getstate__()
                    state["_py_scalars"] = self._py_scalars.copy()
                    return state

                def __setstate__(self, state):
                    super().__setstate__(state)
                    _publish_scalars(self, self._py_scalars)
                    _validate_q4(self)

                def _apply(self, fn, recurse=True):
                    # Preflight every native conversion before replacing any buffer.
                    _validate_native_flags(self)
                    converted = {}
                    for name, dtype in type(self)._native_dtypes.items():
                        buf = self._buffers[name]
                        result = fn(buf)
                        _check_native_buffer(name, result, dtype)
                        converted[id(buf)] = result
                    return super()._apply(lambda t: converted[id(t)] if id(t) in converted else fn(t), recurse)

                def __setattr__(self, key, value):
                    if type(key) is not str:
                        raise TypeError("Q4 control name must be a string")
                    if key in _Q4_INTERNAL or key == "_initializing_scalars":
                        raise TypeError(f"{key} is read-only")
                    if "_initializing_scalars" not in vars(self):
                        _validate_native_flags(self)
                    registered = (key in self._buffers or key in self._parameters or key in self._modules
                                  or _is_registered_tensor(value))
                    value = _q4_control(self, key, value, read=not registered, in_storage=registered)
                    super().__setattr__(key, value)

                def __delattr__(self, key):
                    if (key in _Q4_INTERNAL or key in type(self)._native_dtypes or key in ("_base_v1", "loss_version")
                            or key in _Q4_FLAGS or key.startswith(("_enable_", "_en_"))
                            or key in type(self)._scalar_fields):
                        raise TypeError(f"{key} is read-only")
                    super().__delattr__(key)

                def _update_scalar(self, name, value):
                    if type(name) is not str or name not in _VOS_Q4_SCALAR_FIELDS:
                        raise TypeError("unknown native scalar")
                    _validate_native_flags(self)
                    value = _q4_control(self, name, value, read=True)
                    VOSMultiObjLossQ4._update_scalar(_ScalarWriter(self), name, value)

            _BridgeQ4.__qualname__ = name
            for attr in dir(VOSMultiObjLossQ4):
                if _native_setter(attr):
                    setattr(_BridgeQ4, attr, _checked_setter(getattr(VOSMultiObjLossQ4, attr)))
            globals()[name] = _BridgeQ4
        return globals()[name]


def _iter_named_members(root, attr):
    # A shared module contributes every registration path to the graph key.
    active: set[int] = set()

    def visit(module, prefix):
        mid = id(module)
        if mid in active:
            return
        active.add(mid)
        try:
            for name, value in getattr(module, attr).items():
                if value is not None:
                    yield prefix + name, value
            for name, child in module._modules.items():
                if child is not None:
                    yield from visit(child, prefix + name + ".")
        finally:
            active.remove(mid)

    yield from visit(root, "")


def _make_bridge_q4(device, options):
    cls = sys.modules[__name__]._BridgeQ4
    from second_opt.vos.metrics import VOSLoss

    return cls(VOSLoss(loss_version="v2", prompt_recon_weight=0., **options),
               mo_prompt_ce_scale=0., device=device, fixed_lovasz_seed=True)


def _lovasz_enabled(q4):
    return (_cfg_bool(getattr(q4, "_enable_lovasz", False), "_enable_lovasz")
            and _cfg_float(q4, "mo_obj_weight", 1.) > 0.)


def _lovasz_active(q4):
    return _lovasz_enabled(q4) and _cfg_float(q4, "lovasz_weight", 0.) > 0.


def _fixed_lovasz_seed(q4):
    return _cfg_bool(getattr(q4, "_fixed_lovasz_seed", True), "_fixed_lovasz_seed")


def _positive_int(value, name):
    value = _cfg_scalar(value, name)
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _config_property(name, validate):
    def get(self):
        return getattr(self, "_" + name)

    def set_value(self, value):
        setattr(self, "_" + name, validate(value, name))

    return property(get, set_value)


@dataclass
class _ProfileHook:
    timer: _Profile
    event: str

    def __call__(self, *_):
        self.timer.split(self.event)


def _hook_snapshot(roots):
    mod_hooks, meta_hooks, param_hooks = set(), set(), set()
    for root in roots:
        for module in root.modules():
            mid = id(module)
            for name in _HOOK_DICTS:
                for key, hook in getattr(module, name).items():
                    mod_hooks.add((mid, name, key, id(hook)))
            for name in _HOOK_META:
                for key in getattr(module, name):
                    meta_hooks.add((mid, name, key))
            for param in module.parameters(recurse=False):
                pid = id(param)
                for attr in ("_backward_hooks", "_post_accumulate_grad_hooks"):
                    hooks = getattr(param, attr)
                    if hooks:
                        for key, hook in hooks.items():
                            param_hooks.add((pid, attr, key, id(hook)))
    return mod_hooks, meta_hooks, param_hooks


def _global_hook_key():
    mod = torch.nn.modules.module
    return tuple(
        tuple((key, id(hook)) for key, hook in getattr(mod, name, {}).items() if type(hook) is not _ProfileHook)
        for name in ("_global_forward_pre_hooks", "_global_forward_hooks",
                     "_global_backward_pre_hooks", "_global_backward_hooks", "_global_full_backward_hooks")
    )


def _ddp_comm_hook_state(root):
    if id(DDP) not in _mro_ids(root):
        return None
    attrs = vars(root)
    hooks = attrs.get("_comm_hooks")
    hook = attrs.get("_comm_hook")
    buffer_hook = attrs.get("buffer_hook")
    # Built-in reducer hooks are recorded only by the native DDP logger.
    logger = attrs.get("logger")
    name = (logger._get_ddp_logging_data().strs_map.get("comm_hook")
            if logger is not None and hasattr(logger, "_get_ddp_logging_data") else None)
    if hooks or hook is not None or buffer_hook is not None or name:
        return tuple(map(id, hooks or ())), id(hook), id(buffer_hook), name
    return None


def _forward_hook_key(module):
    # Keep registration order, hook flags, and distinguish replacement under the same handle.
    return (
        *(tuple((key, id(hook)) for key, hook in getattr(module, name).items() if type(hook) is not _ProfileHook)
          for name in _HOOK_DICTS),
        *(tuple(sorted(getattr(module, name))) for name in _HOOK_META),
    )


# Reserve a student under the registry lock, then run PyTorch callbacks unlocked.
# Ordinary native tensor copies still permit a close or a new overlapping owner.
_POLICY_LOCK = threading.RLock()
_POLICY_LEASES = {}
_PENDING_LOADS = {}
_TRANSITIONING_STUDENTS = {}


def _check_lease_transition(raw):
    pending = _PENDING_LOADS.get(id(raw))
    if pending is not None and pending.mutating:
        raise RuntimeError("cannot transition student lease ownership during active policy commit/rollback")
    transition = _TRANSITIONING_STUDENTS.get(id(raw))
    if transition is not None and transition[0] == threading.get_ident():
        raise RuntimeError("G65 student lease transition already in progress")


def _wait_for_transition(raw):
    # Called under _POLICY_LOCK. A different waiter may win after each wakeup.
    while True:
        _check_lease_transition(raw)
        transition = _TRANSITIONING_STUDENTS.get(id(raw))
        if transition is None:
            return
        transition[1].wait()


@contextmanager
def _lease_transition(raw):
    with _POLICY_LOCK:
        _wait_for_transition(raw)
        done = threading.Condition(_POLICY_LOCK)
        _TRANSITIONING_STUDENTS[id(raw)] = threading.get_ident(), done
    try:
        yield
    finally:
        with _POLICY_LOCK:
            del _TRANSITIONING_STUDENTS[id(raw)]
            done.notify_all()


def _canonicalize_rope_ref(mixer):
    # Serialized pairs are lists. PR-2K also uses the live pair as a dict key.
    for name in ("_rope_ref_hw", "rope_ref_hw", "ref_hw"):
        ref = vars(mixer).get(name)
        if type(ref) is list:
            validated = g63b._u1_rope_settings(getattr(mixer, "_fov_norm_rope", False), ref)
            setattr(mixer, name, tuple(validated["rope_ref_hw"]))


def _canonicalize_student_rope(raw):
    for _, mixer in g63b._rope_mixers(raw):
        _canonicalize_rope_ref(mixer)


@torch.no_grad()
def _restore_rope_table(table, saved):
    try:
        table.copy_(saved)
    except BaseException:
        # An intercepting mode can reject a transition even during undo.
        # Finish this copy before ExitStack unwinds the remaining tables.
        with torch._C.DisableTorchFunction():
            table.copy_(saved)
        raise


def _restore_rope_cache(cache, saved):
    cache.clear()
    cache.update(saved)


def _save_policy_undo(stack, raw, *, dustbin, rope):
    if rope:
        _save_attribute(stack, raw, "_g63b_u1_base")
        # The setter clears both caches and updates the reference only after
        # both copies. Its fast path cannot repair an interrupted refresh.
        for _, mixer in g63b._rope_mixers(raw):
            for name in ("_default_rope_cos", "_default_rope_sin"):
                table = getattr(mixer, name, None)
                if table is not None:
                    stack.callback(_restore_rope_table, table, table.detach().clone())
            for name in ("_rope_tables", "_asym_rope_tables"):
                cache = getattr(mixer, name, None)
                if cache is not None:
                    stack.callback(_restore_rope_cache, cache, cache.copy())
            for name in ("_default_rope_ref_hw", "_default_grid_thw", "_fov_norm_rope",
                         "_rope_ref_hw", "fov_norm_rope", "rope_ref_hw", "ref_hw"):
                _save_attribute(stack, mixer, name)
    if dustbin:
        stack.callback(g63b._restore_dustbin, raw, g63b._dustbin_policy(raw))


def _student_policies(raw):
    return g63b._dustbin_policy(raw), g63b._u1_rope_policy(raw)


def _save_attribute(stack, obj, name):
    if name in vars(obj):
        stack.callback(setattr, obj, name, vars(obj)[name])
    else:
        stack.callback(vars(obj).pop, name, None)


def _save_sink_scale(stack, qm):
    _save_attribute(stack, qm, "_g65_absent_null_sink_lr_scale")
    _save_attribute(stack, qm, "_g63b_sink_lr_scale")
    token = getattr(qm, "absent_null_sink", None)
    if token is not None:
        _save_attribute(stack, token, "_lr_scale")
        _save_attribute(stack, token, "_muon_lr_scale")


@dataclass(frozen=True)
class _StudentMutations:
    freeze: bool
    sink: bool
    bias: float
    channels_last: bool
    ddp: bool
    grad_layout: bool
    anchor_aux: bool
    wrapper_id: int
    static_graph: bool
    accelerated: bool
    cuda_graph: bool
    compile_student: bool
    fp8: bool
    stream: object
    sample_rate: int | None

    @property
    def ablation_keys(self):
        return (_ABLATION_KEYS[:1] if self.sink else ()) + (_ABLATION_KEYS[1:] if self.freeze else ())


def _prepared_ablations(raw):
    restored = getattr(raw, "_g65_ablations", {})
    return (getattr(raw, "_g65_prepared_soft_freeze", False) and not restored.get("gdn2_l5_soft_occ_freeze"),
            getattr(raw, "_g65_prepared_sink", False) and not restored.get("qm_absent_null_sink"))


def _install_shared_mutations(stack, raw, config, scale):
    qm, block, mixer = g63b._ablation_parts(raw)
    prepared_freeze, prepared_sink = _prepared_ablations(raw)
    if config.anchor_aux:
        stack.enter_context(raw.register_forward_hook(_anchor_unused_aux))
    if config.channels_last:
        stack.enter_context(_channels_last(raw, config.ddp))
    if config.grad_layout:
        _rollout_grad_layout(stack, raw)
    installed = []
    if config.freeze:
        anchor = vars(block).pop("_g65_freeze_anchor", None)
        if anchor is not None:
            anchor.remove()
        if config.ddp and prepared_freeze:
            stack.callback(_retain_prepared_soft_freeze, block)
        elif prepared_freeze:
            stack.callback(_restore_slots, mixer, raw._g65_freeze_slots)
            for attr in ("_g65_prepared_soft_freeze", "_g65_prepared_occ_freeze_init_bias", "_g65_freeze_slots"):
                stack.callback(vars(raw).pop, attr, None)
        installed.extend(_soft_freeze(raw, stack, init_bias=config.bias))
        _enable_ablation_grads(mixer, _FREEZE_NAMES, stack)
    if config.sink:
        anchor = vars(qm).pop("_g65_sink_anchor", None)
        if anchor is not None:
            anchor.remove()
        if config.ddp and prepared_sink:
            stack.callback(_retain_prepared_sink, qm)
        elif prepared_sink:
            stack.callback(_restore_slots, qm, raw._g65_sink_slots)
            stack.callback(delattr, raw, "_g65_sink_slots")
            stack.callback(delattr, raw, "_g65_prepared_sink")
        elif qm._parameters.get("absent_null_sink") is None:
            stack.callback(_restore_slots, qm, _ablation_slots(qm, ("absent_null_sink",)))
        elif scale != g63b._sink_lr_scale(qm):
            _save_sink_scale(stack, qm)
        _install_sink(raw, stack, lr_scale=scale)
        _enable_ablation_grads(qm, ("absent_null_sink",), stack)
        installed.append(_ABLATION_KEYS[0])
    return tuple(installed)


class _StudentPolicyLease:
    """Own all reversible student registrations until the last bridge closes."""

    def __init__(self, student, rope, dustbin, config, scale):
        raw = _raw(student)
        self.owners = set()
        self.runtime_owners = set()
        self.policy_revision = 0
        self.config = config
        self.ablation_keys = config.ablation_keys
        self.sink_lr_scale = scale
        with ExitStack() as stack:
            if rope is not None or dustbin is not None:
                _save_policy_undo(stack, raw, dustbin=dustbin is not None, rope=rope is not None)
                g63b.apply_u1_rope_and_dustbin_policy(
                    raw, u1_ref_hw=None if rope is None else tuple(rope["rope_ref_hw"]), **(dustbin or {}))
            _canonicalize_student_rope(raw)
            self.effective_policy = _student_policies(raw)
            before = _hook_snapshot((raw,)) if config.anchor_aux or config.grad_layout else None
            self.installed = _install_shared_mutations(stack, raw, config, scale)
            # Later owners see these shared DDP hooks in their initial snapshot.
            self.hooks = (set(), set(), set()) if before is None else tuple(
                after - prior for after, prior in zip(_hook_snapshot((raw,)), before, strict=True))
            # Guard every active reducer before running any restoration hooks.
            guard = stack.enter_context(raw.register_load_state_dict_pre_hook(self.guard_load))
            raw._load_state_dict_pre_hooks.move_to_end(guard.id, last=False)
            _checkpoint_hooks(raw, stack)
            if config.ddp:
                _wrap_student_load(student, stack, "module")
            _save_attribute(stack, raw, "_g65_ablations")
            self.stack = stack.pop_all()

    def attach_runtime(self, stack, bridge, allow_live_repo):
        # G54 shares the writer with the student. Detach these patches before
        # the last underlying bridge releases that writer and its reducer.
        writer = bridge.writer_aux if bridge._train_stream is not None else _raw(bridge.writer_aux)
        if not self.runtime_owners:
            with ExitStack() as runtime:
                raw = _raw(bridge.student)
                before = _hook_snapshot((raw,))
                self.writer = writer
                self.loggers = ()
                if bridge._train_stream is not None:
                    self.loggers = (
                        _GraphDDPLogger.install(runtime, bridge.student, self.config.sample_rate),
                        _GraphDDPLogger.install(runtime, writer),
                    )
                self.master = self.repair_counts = None
                if bridge.accelerated:
                    if self.config.fp8:
                        self.repair_counts = torch.zeros(len(_REPAIR_STATS), device=bridge._device,
                                                         dtype=torch.int64)
                    self.master = _install_student(runtime, raw, allow_live_repo,
                                                   use_fp8_staircase=self.config.fp8,
                                                   repair_counts=self.repair_counts)
                    for name in bridge.compiled_regions:
                        mod = _raw(self.writer) if name == "writer_aux" else getattr(raw, name)
                        forward = mod.forward
                        if name == "decoder" and not self.config.ddp:
                            forward = _decoder_region(forward)
                        compiled = torch.compile(forward, backend="inductor", mode="default",
                                                 fullgraph=True, dynamic=False)
                        if self.config.ddp:
                            # The reducer is already part of the training graph.
                            compiled = torch._dynamo.config.patch(optimize_ddp=False)(compiled)
                        runtime.enter_context(patch.object(mod, "forward", compiled))
                for shared, prior, after in zip(self.hooks, before, _hook_snapshot((raw,)), strict=True):
                    shared.update(after - prior)
                self.runtime = runtime.pop_all()
        elif writer is not self.writer:
            raise RuntimeError("conflicting active G65 writer lease")
        self.runtime_owners.add(bridge)
        stack.callback(self.detach_runtime, bridge)
        bridge.master, bridge._repair_counts = self.master, self.repair_counts

    def detach_runtime(self, bridge):
        self.runtime_owners.remove(bridge)
        if not self.runtime_owners:
            self.runtime.close()

    def guard_load(self, raw, state, prefix, metadata, *args):
        with _POLICY_LOCK:
            if id(raw) not in _PENDING_LOADS:
                # Nested loads check policy first in _restore_ablation.
                return
            owners = tuple(self.owners)
        for bridge in owners:
            bridge._guard_ablation_load(raw, state, prefix, metadata)

    def release(self, raw, bridge):
        with _POLICY_LOCK:
            self.owners.remove(bridge)
            if self.owners:
                return
            del _POLICY_LEASES[id(raw)]
        self.stack.close()


def _lease_student_policy(stack, student, bridge, compile_student, u1_ref_hw, scale_norm_dustbin, dustbin_ref_tokens,
                          gdn2_l5_soft_occ_freeze, qm_absent_null_sink, gdn2_l5_occ_freeze_init_bias,
                          qm_absent_null_sink_lr_scale):
    raw, ddp = _raw(student), isinstance(student, DDP)
    with _POLICY_LOCK:
        lease = _POLICY_LEASES.get(id(raw))
    if lease is not None and ddp and not student.static_graph:
        raise RuntimeError("overlapping dynamic DDP bridges would duplicate the writer reducer")
    restored = getattr(raw, "_g65_ablations", {})

    def resolve(name, option):
        if option is None:
            return _cfg_bool(restored.get(name, False), name)
        option = _cfg_bool(option, name)
        if lease is None and name in restored and option != restored[name]:
            raise ValueError(f"{name} conflicts with restored ablations")
        return option

    gdn2_l5_soft_occ_freeze = resolve("gdn2_l5_soft_occ_freeze", gdn2_l5_soft_occ_freeze)
    qm_absent_null_sink = resolve("qm_absent_null_sink", qm_absent_null_sink)
    bridge._gdn2_l5_soft_occ_freeze = gdn2_l5_soft_occ_freeze
    bridge._qm_absent_null_sink = qm_absent_null_sink
    qm, _, mixer = g63b._ablation_parts(raw)
    registered_sink = qm is not None and isinstance(qm._parameters.get("absent_null_sink"), torch.nn.Parameter)
    registered_freeze = mixer is not None and all(
        isinstance(mixer._parameters.get(key), torch.nn.Parameter) for key in _FREEZE_NAMES)
    if lease is not None and (lease.config.freeze != gdn2_l5_soft_occ_freeze
                              or lease.config.sink != qm_absent_null_sink):
        raise RuntimeError("conflicting active G65 student mutation lease")
    if qm_absent_null_sink and ddp and not registered_sink:
        raise ValueError("enable qm_absent_null_sink in prepare_g65_student_for_ddp before wrapping")
    if not qm_absent_null_sink and registered_sink:
        raise ValueError("student has registered absent_null_sink; pass qm_absent_null_sink=True")
    if gdn2_l5_soft_occ_freeze and ddp and not registered_freeze:
        raise ValueError("enable gdn2_l5_soft_occ_freeze in prepare_g65_student_for_ddp before wrapping")
    if not gdn2_l5_soft_occ_freeze and registered_freeze:
        raise ValueError("student has registered occ_freeze parameters; pass gdn2_l5_soft_occ_freeze=True")

    prepared_freeze, prepared_sink = _prepared_ablations(raw)
    prepared_bias = getattr(raw, "_g65_prepared_occ_freeze_init_bias", 0.)
    prepared_scale = g63b._sink_lr_scale(qm) if registered_sink else 1.
    bridge._optimizer_sink_lr_scale = None
    bias, scale = _ablation_settings(
        gdn2_l5_soft_occ_freeze, qm_absent_null_sink,
        prepared_bias if gdn2_l5_occ_freeze_init_bias is None else gdn2_l5_occ_freeze_init_bias,
        prepared_scale if qm_absent_null_sink_lr_scale is None else qm_absent_null_sink_lr_scale)
    bridge._explicit_sink_lr_scale = scale if qm_absent_null_sink_lr_scale is not None else None
    _validate_live_ablations(raw, gdn2_l5_soft_occ_freeze, qm_absent_null_sink, bias)
    channels_last = bridge.accelerated or (bridge._is_rollout_mode and _sm103(bridge._device)
                                            and raw.config.d_model == 1024)
    if (ddp and not student.static_graph and not student.find_unused_parameters
            and getattr(raw.decoder, "aux_heads", None) is not None):
        bridge._anchored_aux = raw.decoder.aux_heads
    stream = bridge._train_stream
    if bridge.accelerated and stream is None and bridge._device.type == "cuda":
        stream = torch.cuda.current_stream(bridge._device)
    rate = bridge.ddp_runtime_logging_sample_rate if bridge._train_stream is not None else None
    config = _StudentMutations(
        gdn2_l5_soft_occ_freeze, qm_absent_null_sink, bias, channels_last,
        ddp, ddp and bridge._is_rollout_mode, bridge._anchored_aux is not None,
        wrapper_id=id(student), static_graph=ddp and student.static_graph, accelerated=bridge.accelerated,
        cuda_graph=bridge.cuda_graph, compile_student=compile_student, fp8=bridge.use_fp8_staircase,
        stream=stream, sample_rate=rate)
    if lease is not None and (lease.config != config or lease.sink_lr_scale != scale):
        raise RuntimeError("conflicting active G65 student mutation lease")
    if lease is not None and lease.runtime_owners:
        for wrapper, proxy, setter, initial_rate in lease.loggers:
            if (wrapper.logger is not proxy or wrapper._set_ddp_runtime_logging_sample_rate is not setter
                    or proxy.sample_rate != initial_rate):
                raise RuntimeError("conflicting active G65 DDP logger lease")
    if prepared_sink and scale != prepared_scale:
        raise ValueError("qm_absent_null_sink_lr_scale conflicts with prepared student")
    if prepared_freeze and hasattr(raw, "_g65_prepared_occ_freeze_init_bias") and bias != prepared_bias:
        raise ValueError("gdn2_l5_occ_freeze_init_bias conflicts with prepared student")

    rope = g63b._u1_rope_settings(True, u1_ref_hw) if u1_ref_hw is not None else None
    dustbin = None
    if scale_norm_dustbin is not None or dustbin_ref_tokens is not None:
        dustbin = g63b._dustbin_settings(
            True if scale_norm_dustbin is None else scale_norm_dustbin,
            raw.config.dustbin_ref_tokens if dustbin_ref_tokens is None else dustbin_ref_tokens)
    # Query the reducer once, before changing any registrations.
    bridge._ddp_ablations = None
    if ddp:
        keys = config.ablation_keys
        bridge._ddp_ablations = _check_ddp_ablations(student, keys) if keys else {}
    if lease is None:
        lease = _StudentPolicyLease(student, rope, dustbin, config, scale)
    elif (_student_policies(raw) != lease.effective_policy
          or (rope is not None and lease.effective_policy[1] != rope)
          or (dustbin is not None and lease.effective_policy[0] != dustbin)):
        raise RuntimeError("conflicting active G65 student policy lease")
    with _POLICY_LOCK:
        _POLICY_LEASES[id(raw)] = lease
        lease.owners.add(bridge)
    stack.callback(lease.release, raw, bridge)
    bridge._ablation_keys = lease.ablation_keys
    bridge._installed_ablation_keys = lease.installed
    return lease


class Stage3TrainAccelBridge(g62.CausalEndpointStage3Bridge):
    """Opt-in G62 objective with independent prefix graphs and a reversible student stack."""

    def __init__(self, teacher, student, *, teacher_mode="bf16_exact", cuda_graph=True,
                 ddp_runtime_logging_sample_rate: int = 100,
                 max_graph_shapes: int = 2, compile_student=True, checkpoint_large_blocks="auto", allow_live_repo=True,
                 use_fp8_staircase: bool = False, unlabeled_kd_gate: bool = False,
                 absent_mask_kl_weight: float = 0.0, distractor_compete_weight: float = 0.0,
                 q4_occ_weight: float | None = None, q4_empty_max_logit_weight: float | None = None,
                 q4_joint_empty_weight: float | None = None,
                 q4_occ_pos_weight: float | None = None, q4_empty_topk_pixels: int | None = None,
                 teacher_hflip_tta: bool = False, hard_gt_only: bool = False, veto_norm_max: float = _MAX_GRAD_NORM,
                 ema_callback=None, rollout_chunks: _RolloutChunks = 1, teacher_window: int = 16,
                 gdn2_l5_soft_occ_freeze: bool | None = None, qm_absent_null_sink: bool | None = None,
                 gdn2_l5_occ_freeze_init_bias: float | None = None,
                 qm_absent_null_sink_lr_scale: float | None = None,
                 u1_ref_hw: tuple[int, int] | None = None, scale_norm_dustbin: bool | None = None,
                 dustbin_ref_tokens: int | None = None):
        rollout_chunks = _normalize_rollout_chunks(rollout_chunks)
        self._rollout_chunks = rollout_chunks
        self._max_graph_shapes = _positive_int(max_graph_shapes, "max_graph_shapes")
        self._ddp_runtime_logging_sample_rate = _positive_int(
            ddp_runtime_logging_sample_rate, "ddp_runtime_logging_sample_rate")
        q4_weights = dict(occ_weight=q4_occ_weight, empty_max_logit_weight=q4_empty_max_logit_weight,
                          joint_empty_weight=q4_joint_empty_weight, occ_pos_weight=q4_occ_pos_weight)
        q4_options = {k: _loss_weight(v, f"q4_{k}") for k, v in q4_weights.items() if v is not None}
        if q4_empty_topk_pixels is not None:
            q4_options["empty_topk_pixels"] = _q4_int(
                q4_empty_topk_pixels, "q4_empty_topk_pixels", _Q4_INT_BOUNDS["empty_topk_pixels"], read=True)
        self.absent_mask_kl_weight = absent_mask_kl_weight
        self.distractor_compete_weight = distractor_compete_weight
        self.teacher_window = teacher_window
        self._use_fp8_staircase = use_fp8_staircase = _cfg_bool(use_fp8_staircase, "use_fp8_staircase")
        self.unlabeled_kd_gate = unlabeled_kd_gate
        self.teacher_hflip_tta = _cfg_bool(teacher_hflip_tta, "teacher_hflip_tta")
        self.hard_gt_only = hard_gt_only
        self.veto_norm_max = veto_norm_max
        self.ema_callback = ema_callback
        self._reset_pending()
        self.step_vetoed = False
        self.teacher_mode = teacher_mode
        if type(cuda_graph) is not bool or type(compile_student) is not bool:
            raise TypeError("cuda_graph and compile_student must be bool")
        self.checkpoint_large_blocks = checkpoint_large_blocks
        _verify(allow_live_repo)
        raw, teacher = _raw(student), _raw(teacher)
        teacher_ob_mode = _teacher_mode(teacher.config)
        self._closed_policies = None
        device = next(raw.parameters()).device
        if next(teacher.parameters()).device != device:
            raise ValueError("student and teacher must share a device")
        self._device = device
        self.accelerated = _sm103(device) and not self._is_rollout_mode
        self._rollout_graph = (cuda_graph and compile_student and self._is_rollout_mode
                               and _sm103(device)
                               and _teacher_engines_eligible(teacher)
                               and raw.config.d_model == 1024)
        ddp = isinstance(student, DDP)
        self._train_stream = None
        if ddp and cuda_graph and (self.accelerated or self._rollout_graph):
            if (student.static_graph and dist.get_backend(student.process_group) == "nccl"
                    and torch.cuda.current_stream(device) != torch.cuda.default_stream(device)):
                self._train_stream = torch.cuda.current_stream(device)
            self._rollout_graph = self._rollout_graph and self._train_stream is not None
        self.cuda_graph = cuda_graph and (self.accelerated or self._rollout_graph)
        self.stats = defaultdict(int, dict.fromkeys(_STAIR_STATS, 0))
        self._g29_stats = None
        self.compiled_regions = ()
        self._stack = self.master = self._training_key = None
        self._training_plans: OrderedDict[tuple, _GraphPlans] = OrderedDict()
        self._current = _GraphPlans()
        self._manual = _GraphPlans()
        self._graph_pool = None
        self._pooled_grad_storages: dict[tuple[int, int], weakref.ref] = {}
        self._pool_live = False
        self._in_update = False
        self._object_streams = ()
        self._warm_rollout_grids = set()
        self._warm_student_tables = frozenset()
        self._used_g29_rollout = False
        self._sync_ddp_denoms = ddp
        self._anchored_aux = None
        with _lease_transition(raw), ExitStack() as stack:
            # G59 accepts only static DDP and G54 unconditionally builds a
            # static writer reducer. Acquire the bare lease for accumulation
            # and give the writer its own matching reducer exactly once.
            dynamic = ddp and not student.static_graph
            before_mod, before_meta, before_param = _hook_snapshot((raw, teacher))
            policy_lease = _lease_student_policy(
                stack, student, self, compile_student, u1_ref_hw, scale_norm_dustbin, dustbin_ref_tokens,
                gdn2_l5_soft_occ_freeze, qm_absent_null_sink, gdn2_l5_occ_freeze_init_bias,
                qm_absent_null_sink_lr_scale)
            self._initializing_q4 = True
            try:
                if teacher_ob_mode == "none":
                    _init_bridge(self, teacher, raw if dynamic else student, fast=False, allow_live_repo=allow_live_repo)
                else:
                    _init_banked_bridge(self, teacher, raw if dynamic else student, allow_live_repo)
                stack.callback(super().close)
                # G54 shares the children. Give each owner a separately revocable root.
                self.trainable = torch.nn.ModuleDict(self.trainable.items())
                loader = _TransactionalLoadStateDict(self.trainable, "student", caller=self)
                self.trainable.load_state_dict = loader
                # Outer containers bypass the public loader. Keep this guard
                # registered even after the bridge releases its shared children.
                self.trainable._register_load_state_dict_pre_hook(loader.guard_trainable)
                stack.callback(loader.retire)
                # G54's tap belongs to the shared lease owner. Identify its
                # exact registration, never a new hook with the same function.
                norm = raw.mid_corr_block.mid_q_norm
                self._writer_tap = next(
                    (id(norm), key, id(hook)) for key, hook in norm._forward_hooks.items()
                    if type(hook) is types.MethodType and hook.__func__ is self._lease._tap.__func__
                    and type(hook.__self__) is type(self._lease) and hook.__self__._box is self._lease._box)
                q4_options.setdefault("occ_weight", 1.)
                self._q4 = _make_bridge_q4(device, q4_options)
                self._q4.sync_ddp_denoms = self._sync_ddp_denoms
            finally:
                del self._initializing_q4
            # G59 installs G39's function as an instance attribute.
            self._prepare_chunk = partial(_prepare_chunk, rollout_chunks=rollout_chunks)
            self._closed_ablation = {}
            if dynamic:
                self._group = student.process_group
                if dist.get_world_size(self._group) != dist.get_world_size():
                    raise ValueError("writer denominator reduction requires world-size DDP")
                self.student = student
                self.writer_aux = DDP(self.writer_aux, process_group=self._group, static_graph=False)
            if self.accelerated:
                self._window = (g63a._RGBWindows(teacher, self.teacher_mode)
                                if hasattr(teacher, "stem") else None)
                self._g29_stats = g63a._providers().g29.G29_STATS
                if compile_student and (not ddp or self._train_stream is not None):
                    self.compiled_regions = _DDP_REGIONS if ddp else _REGIONS
            if self.accelerated or self._train_stream is not None:
                policy_lease.attach_runtime(stack, self, allow_live_repo)
            else:
                self._repair_counts = None
            # The shared FP8 kernels update one set of device-resident counters.
            if self._repair_counts is not None:
                self.stats.update(zip(_REPAIR_STATS, self._repair_counts.unbind(), strict=True))
            else:
                self.stats.update(dict.fromkeys(_REPAIR_STATS, 0))
            shared_mod, shared_meta, shared_param = policy_lease.hooks
            from second_opt.vos.pre_mem_vis import vis_pre_model_output_hook

            after_mod, after_meta, after_param = _hook_snapshot((raw, teacher))
            vis_hooks = {
                (id(root), "_forward_hooks", key, id(hook))
                for root in (raw, teacher)
                for key, hook in root._forward_hooks.items()
                if hook is vis_pre_model_output_hook
            }
            self._trusted_mod_hooks = frozenset(after_mod - before_mod) | shared_mod | vis_hooks | {
                (self._writer_tap[0], "_forward_hooks", self._writer_tap[1], self._writer_tap[2])
            }
            self._trusted_meta_hooks = frozenset(after_meta - before_meta) | shared_meta
            self._trusted_param_hooks = frozenset(after_param - before_param) | shared_param
            self._stack = stack.pop_all()

    distractor_compete_weight = _config_property("distractor_compete_weight", _loss_weight)
    absent_mask_kl_weight = _config_property("absent_mask_kl_weight", _loss_weight)
    hard_gt_only = _config_property("hard_gt_only", _cfg_bool)
    unlabeled_kd_gate = _config_property("unlabeled_kd_gate", _cfg_bool)
    cuda_graph = _config_property("cuda_graph", _cfg_bool)

    @property
    def teacher_hflip_tta(self):
        return self._teacher_hflip_tta

    @teacher_hflip_tta.setter
    def teacher_hflip_tta(self, enabled):
        # A static rollout records both views. Keep the policy fixed for its lifetime.
        if hasattr(self, "_teacher_hflip_tta"):
            raise AttributeError("teacher_hflip_tta is read-only")
        self._teacher_hflip_tta = enabled

    @property
    def use_fp8_staircase(self):
        return self._use_fp8_staircase

    @property
    def gdn2_l5_soft_occ_freeze(self):
        return self._gdn2_l5_soft_occ_freeze

    @property
    def qm_absent_null_sink(self):
        return self._qm_absent_null_sink

    @property
    def ddp_runtime_logging_sample_rate(self):
        return self._ddp_runtime_logging_sample_rate

    @property
    def max_graph_shapes(self):
        return self._max_graph_shapes

    @max_graph_shapes.setter
    def max_graph_shapes(self, value):
        value = _positive_int(value, "max_graph_shapes")
        while len(self._training_plans) > value:
            self._evict_oldest_plan()
        self._max_graph_shapes = value

    @property
    def veto_norm_max(self):
        return self._veto_norm_max

    @veto_norm_max.setter
    def veto_norm_max(self, value):
        value = _cfg_scalar(value, "veto_norm_max")
        if id(type(value)) not in _EXACT_REAL_IDS or not math.isfinite(value) or value <= 0:
            raise ValueError("veto_norm_max must be positive and finite")
        self._veto_norm_max = float(value)

    @property
    def teacher_window(self):
        return self._teacher_window

    @teacher_window.setter
    def teacher_window(self, value):
        value = _cfg_scalar(value, "teacher_window")
        if type(value) is not int or value not in (16, 24):
            raise ValueError("teacher_window must be 16 or 24")
        self._teacher_window = value

    @property
    def rollout_chunks(self):
        return self._rollout_chunks

    @property
    def _is_rollout_mode(self):
        return self._rollout_chunks != 1

    @property
    def _allowed_rollout_chunks(self):
        chunks = self._rollout_chunks
        return (chunks,) if isinstance(chunks, int) else chunks

    def _try_batch_chunks(self, frames):
        student = getattr(self.student, "module", self.student)
        patch = getattr(student, "patch_embed", None)
        config = getattr(student, "config", None)
        min_hw = getattr(patch, "patch_size", getattr(config, "stem_stride", 1))
        if (torch.is_tensor(frames) and frames.layout == torch.strided and not frames.is_nested
                and frames.ndim == 5 and frames.dtype in _FRAME_DTYPES
                and frames.size(0) >= 1 and frames.size(2) == 3 and frames.size(-1) == frames.size(-2) >= min_hw
                and frames.size(1) % 16 == 0):
            chunks = frames.size(1) // 16
            if chunks in self._allowed_rollout_chunks:
                return chunks, None
        return None, "expected frames [B,16*rollout_chunks,3,H,W]"

    def _try_batch_layout(self, fields, *, train_step=False):
        """Canonicalize metadata only. A bad rank must still enter the layout vote."""
        try:
            fields, chunks = self._checked_batch_layout(fields, train_step=train_step)
            return fields, chunks, None
        except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as exc:
            # Tensor metadata/views and scalar flag reads can themselves fail.
            return fields, None, f"{exc} on every rank"

    def _checked_batch_layout(self, fields, *, train_step):
        frames, prompt, target, objects = fields[:4]
        chunks, error = self._try_batch_chunks(frames)
        if error:
            raise ValueError(error)
        if frames.device != self._device:
            raise ValueError("expected frames on the student device")
        # CUDA training enters BF16 autocast around the rollout. On CPU the
        # RGB stem feeds frames directly to Conv2d unless the caller enables AMP.
        if frames.device.type == "cpu" and not torch.is_autocast_enabled("cpu"):
            student = getattr(self.student, "module", self.student)
            models = (student,) if fields.hard_only(self) else (student, self.teacher)
            for model in models:
                stem = getattr(model, "stem", None)
                if stem is not None and frames.dtype != stem.s2_in.conv.weight.dtype:
                    raise ValueError("expected frames dtype to match the CPU stem weights")

        def dense(x):
            return (torch.is_tensor(x) and x.layout == torch.strided and not x.is_nested
                    and x.device == frames.device and not x.is_quantized)

        b, t, _, h, w = frames.shape
        if not dense(prompt) or prompt.dtype not in _MASK_DTYPES:
            raise ValueError("expected dense prompt with supported dtype on the frames device")
        if prompt.ndim == 3:
            prompt = prompt[:, None]
        if prompt.ndim != 4 or prompt.size(0) != b or prompt.size(1) < 1 or prompt.shape[-2:] != (h, w):
            raise ValueError("expected prompt [B,K,H,W]")
        k = prompt.size(1)
        if objects is not None:
            if not dense(objects) or objects.dtype not in _MASK_DTYPES:
                raise ValueError("expected dense valid_objects with supported dtype on the frames device")
            if objects.ndim == 1:
                objects = objects[:, None]
            if objects.shape != (b, k):
                raise ValueError("expected valid_objects [B,K]")
        if not dense(target) or target.ndim != 5 or target.dtype not in _TARGET_DTYPES:
            raise ValueError("expected target_masks [B,T,K,H,W]")
        # G62/G67 and chunk slicing use time-major masks. Preserve that
        # interpretation when the object and temporal axes are ambiguous.
        if k != t and target.shape == (b, k, t, h, w):
            target = target.transpose(1, 2)
        if target.shape != (b, t, k, h, w):
            raise ValueError("expected target_masks [B,T,K,H,W]")
        if train_step and (frames.requires_grad or prompt.requires_grad or (
                target.dtype != torch.bool and fields.label_valid_mask is None and fields.valid_frame_mask is None)):
            raise ValueError("expected dense boolean labels and detached inputs")

        for name in ("valid_frame_mask", "context_frame_mask", "label_valid_mask", "supervise_frame_mask",
                     "unknown_void_frames", "target_vanished"):
            mask = getattr(fields, name)
            if mask is None:
                continue
            if not dense(mask) or mask.shape != (b, t):
                raise ValueError(f"expected {name} [B,T]")
            if mask.dtype not in _MASK_DTYPES:
                raise ValueError(f"unsupported {name} dtype {mask.dtype}")

        for name in ("ignore_pixel_mask", "distractor_mask"):
            mask = getattr(fields, name)
            if mask is None:
                continue
            if not (dense(mask) and mask.ndim in (4, 5) and mask.shape[:2] == (b, t)
                    and (mask.ndim == 4 or mask.size(2) in (1, k))
                    and mask.dtype in (torch.bool, *_FLAG_FLOATS, *_INT_DTYPES)
                    and min(mask.shape[-2:]) > 0
                    and (name == "distractor_mask" or mask.shape[-2:] == (h, w))):
                raise ValueError(f"expected {name} [B,T,H,W], [B,T,1,H,W] or [B,T,K,H,W]")
        weights = fields.sample_weights
        if weights is not None and not (dense(weights) and weights.numel() == b and weights.dtype in _WEIGHT_DTYPES):
            raise ValueError("expected sample_weights [B]")
        hard = fields.hard_gt_only
        if hard is not None:
            hard = _cfg_bool(hard, "hard_gt_only")
        fields = fields._replace(prompt=prompt, valid_objects=objects, target_masks=target, hard_gt_only=hard)
        return fields, chunks

    def _batch_chunks(self, frames):
        return _resolve_chunks(frames, self._rollout_chunks)

    @property
    def teacher_mode(self):
        return self._teacher_mode

    @teacher_mode.setter
    def teacher_mode(self, value):
        value = _cfg_scalar(value, "teacher_mode")
        if type(value) is not str or value not in _MODES:
            raise ValueError(f"teacher_mode must be one of {_MODES}")
        self._teacher_mode = str(value)
        if "_window" in vars(self) and hasattr(self._window, "mode"):
            self._window.mode = self._teacher_mode
            self._window.stages = g63a._MODES[self._teacher_mode].copy()

    @property
    def checkpoint_large_blocks(self):
        return self._checkpoint_large_blocks

    @checkpoint_large_blocks.setter
    def checkpoint_large_blocks(self, value):
        value = _cfg_scalar(value, "checkpoint_large_blocks")
        if type(value) is str and value == "auto":
            self._checkpoint_large_blocks = "auto"
        elif id(type(value)) in _EXACT_BOOL_IDS:
            self._checkpoint_large_blocks = bool(value)
        else:
            raise ValueError("checkpoint_large_blocks must be 'auto', True or False")

    @property
    def q4(self):
        # DDP requires global denominators even after in-place schedule edits.
        if self._sync_ddp_denoms and self._q4.sync_ddp_denoms is not True:
            _validate_native_flags(self._q4)
            self._q4.sync_ddp_denoms = True
        return self._q4

    @q4.setter
    def q4(self, criterion):
        if not vars(self).get("_initializing_q4"):
            raise AttributeError("q4 is read-only")
        self._q4 = criterion

    def _checked_q4(self):
        # Validate even short-circuited weights before native Python branches
        # or signature construction can consume a device scalar.
        q4 = self.q4
        _validate_q4(q4)
        return q4

    def _lovasz_enabled(self):
        q4 = self._checked_q4()
        return _lovasz_enabled(q4)

    def _lovasz_active(self):
        q4 = self._checked_q4()
        return _lovasz_active(q4)

    def _fixed_lovasz_seed(self):
        q4 = self._checked_q4()
        return _fixed_lovasz_seed(q4)

    def _has_user_hooks(self):
        if any(_global_hook_key()):
            return True
        for root in (self.student, self.writer_aux):
            if _ddp_comm_hook_state(root) is not None:
                return True
        for root in (self._q4, self.student, self.writer_aux, self.teacher):
            for module in root.modules():
                mid = id(module)
                for name in _HOOK_META:
                    for key in getattr(module, name):
                        if (mid, name, key) not in self._trusted_meta_hooks:
                            return True
                for name in _HOOK_DICTS:
                    for key, hook in getattr(module, name).items():
                        if type(hook) is _ProfileHook:
                            continue
                        if (mid, name, key, id(hook)) not in self._trusted_mod_hooks:
                            return True
                for param in module.parameters(recurse=False):
                    pid = id(param)
                    for attr in ("_backward_hooks", "_post_accumulate_grad_hooks"):
                        hooks = getattr(param, attr)
                        if hooks:
                            for key, hook in hooks.items():
                                if type(hook) is _ProfileHook:
                                    continue
                                if (pid, attr, key, id(hook)) not in self._trusted_param_hooks:
                                    return True
        return False

    def _q4_graph_eligible(self):
        q4 = self._checked_q4()
        return not self._has_user_hooks() and (_fixed_lovasz_seed(q4) or not _lovasz_active(q4))

    @contextmanager
    def _preserve_lovasz_seed(self):
        q4 = self._checked_q4()
        seed_before = getattr(q4, "_py_lov_seed", None)
        try:
            yield
        finally:
            if seed_before is not None:
                q4._py_lov_seed = seed_before

    def _advance_lovasz_seed(self, chunks=None):
        eff = self._rollout_chunks if chunks is None else chunks
        if isinstance(eff, tuple):
            raise ValueError("multi-shape replay requires the captured chunk count")
        # Native Q4 advances once per chunk even after annealing to zero.
        if not self._fixed_lovasz_seed() and self._lovasz_enabled():
            seed = self.q4._py_lov_seed + eff
            if seed > _LOV_SEED_RANGE[1]:
                seed -= _LOV_SEED_RANGE[1] + 1
            self.q4._py_lov_seed = seed

    @property
    def active(self):
        return self._stack is not None

    def staircase_stats(self):
        """Logging only. The optional FP8 counters live on device across graph replays."""
        counts = [0] * len(_REPAIR_STATS) if self._repair_counts is None else self._repair_counts.tolist()
        return {**dict(zip(_REPAIR_STATS, counts, strict=True)), **{k: int(self.stats[k]) for k in _STAIR_STATS}}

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

    @property
    def _training_plan(self):
        return self._current.training

    @property
    def _plan(self):
        return self._current.teacher

    @property
    def _warm(self):
        return self._current.warm

    def _retire_plans(self, plans):
        if any(pair.training is not None or pair.teacher is not None for pair in plans):
            torch.cuda.synchronize(next(self.trainable.parameters()).device)
        drain = False
        for pair in plans:
            pins = getattr(pair.training, "pins", None)
            drain |= pair.teacher is not None or bool(pins)
            if pins is not None:
                _release_rollout_pins(pins, getattr(pair.training, "_pre_pins", 0))
            teacher_pins = getattr(pair.teacher, "pins", None)
            if isinstance(teacher_pins, list):
                _release_rollout_pins(teacher_pins)
            pair.teacher_filters = None
            pair.training = pair.teacher = pair.signature = None
            pair.warm = 0
            pair.hyena_tables = ()
        if drain or self._used_g29_rollout:
            _collect_rollout_filters(drain=True)

    def _shared_pool(self):
        if not self.cuda_graph or not next(self.trainable.parameters()).is_cuda:
            return None
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.MemPool()
        return self._graph_pool

    @contextmanager
    def _publish_pooled_grads(self):
        # Backward can publish only a subset before a hook or clipping fails.
        # Snapshot before optimizer hooks can install independent replacements.
        try:
            with self._live_replay():
                yield
        finally:
            # Detached aliases can outlive zero_grad() and later publications.
            self._prune_grad_storages()
            for p in self.trainable.parameters():
                if p.grad is not None:
                    storage = p.grad.untyped_storage()
                    start = storage.data_ptr()
                    self._pooled_grad_storages[start, start + storage.nbytes()] = weakref.ref(storage)

    def _prune_grad_storages(self):
        refs = self._pooled_grad_storages
        for ptr in [ptr for ptr, ref in refs.items() if ref() is None]:
            del refs[ptr]

    def _owns_grad_storage(self, p):
        # A DLPack slice may rewrap only an interior range of a pooled storage.
        self._prune_grad_storages()
        if p.grad is None:
            return False
        storage = p.grad.untyped_storage()
        p_ptr = p.grad.data_ptr()
        g_start = storage.data_ptr()
        g_end = g_start + storage.nbytes()
        return any(start <= p_ptr < end or start <= g_start < end
                   or (g_end > g_start and start < g_end and g_start < end)
                   for start, end in self._pooled_grad_storages)

    def _has_live_pooled_grads(self):
        self._prune_grad_storages()
        return bool(self._pooled_grad_storages) and any(self._owns_grad_storage(p) for p in self.trainable.parameters())

    def _drop_graph(self):
        self._warm_rollout_grids.clear()
        self._warm_student_tables = frozenset()
        self._retire_plans((*self._training_plans.values(), self._manual))
        self._training_plans.clear()
        self._current = _GraphPlans()
        self._training_key = None
        if self._pooled_grad_storages:
            with torch.inference_mode(False), torch.no_grad():
                for p in self.trainable.parameters():
                    if self._owns_grad_storage(p):
                        p.grad = p.grad.detach().clone()
            self._pooled_grad_storages.clear()
        if self._graph_pool is not None:
            self._graph_pool = None
            gc.collect()
            torch.cuda.empty_cache()

    def _stale_rollouts(self, key):
        # The final module entry holds all frozen teacher dependencies. Other
        # configuration changes may coexist as independent resident plans.
        return self._rollout_graph and key is not None and any(
            not self._is_pure_cache_extension(old[-1][-1:], key[-1][-1:])
            for old in self._training_plans)

    def _lookup_graph(self, key):
        # Manual forwards may have extended the tables since the last warmup.
        if isinstance(key, tuple) and key not in self._training_plans and self._training_plans:
            self._refresh_warmup_keys(key[-1])
        return self._training_plans.get(key)

    def _evict_oldest_plan(self):
        oldest = next(iter(self._training_plans))
        self._retire_plans((self._training_plans[oldest],))
        del self._training_plans[oldest]

    def _select_graph(self, key):
        if key == self._training_key:
            return
        if self._lookup_graph(key) is not None:
            self._training_plans.move_to_end(key)
        else:
            if self._manual.teacher is not None:
                self._retire_plans((self._manual,))
            while len(self._training_plans) >= self.max_graph_shapes:
                self._evict_oldest_plan()
            self._training_plans[key] = _GraphPlans()
        self._current = self._training_plans[key]
        self._training_key = key

    def close(self):
        raw = _raw(self.student)
        with _POLICY_LOCK:
            _check_lease_transition(raw)
            if self._stack is None:
                return
        with _lease_transition(raw):
            with self._lease._lock:
                stack, self._stack = self._stack, None
            if stack is None:
                return
            try:
                self._drop_graph()
                policies = _student_policies(raw)
                if _ABLATION_KEYS[0] in self._ablation_keys:
                    self._closed_sink_lr_scale = g63b._sink_lr_scale(raw.qm_refiner)
                self._closed_ablation = {k: raw.get_parameter(k).detach().clone()
                                         for k in self._ablation_keys}
                # Publish the complete snapshot before removing shared patches.
                with _POLICY_LOCK:
                    self._closed_policies = policies
            finally:
                stack.close()

    restore = uninstall = close

    @torch.no_grad()
    @_lease_locked
    @_preserve_teacher_diagnostics
    def _targets(self, frames, prompt, objects):
        orig = self._targets_single(frames, prompt, objects)
        if not self.teacher_hflip_tta:
            return orig
        # Each replay copies out both endpoints before the next view reuses the plan.
        flipped = self._targets_single(frames.flip(-1).contiguous(), prompt.flip(-1).contiguous(), objects)
        self.stats["teacher_hflip_tta_calls"] += 1
        return tuple(_avg_hflip_endpoint(o, f) for o, f in zip(orig, flipped, strict=True))

    def _targets_single(self, frames, prompt, objects):
        model = self.teacher
        if model.training:
            raise RuntimeError("frozen teacher must stay in eval mode")
        if not hasattr(model, "encode_rgb_stem_2d") or not self._lease._teacher_single_object:
            # Single-object prompts are already masked. G34 would erase RGB
            # for invalid K=1 rows, but shared ID banks need the slot mask.
            valid = None if self._lease._teacher_single_object else objects
            return tuple(self._teacher_endpoint(frames[:, :n], prompt, valid_objects=valid)
                         for n in g62.PREFIXES)
        inputs = frames.detach(), prompt.detach(), objects
        size = frames.shape[-1]
        eligible = (self.accelerated and size in (512, 1024) and frames.ndim == 5
                    and frames.is_floating_point() and frames.size(0) > 0 and frames.shape[1:4] == (16, 3, size)
                    and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
                    and _teacher_engines_eligible(model, size=size))
        # Bound teacher scratch space independently of student batch size.
        # Encode each RGB frame once across prompts and both prefixes.
        # Split only independent clips, never tokens or timesteps.
        # Optimizer hooks and EMA may request diagnostics during replay.
        # A resident teacher can overwrite live student gradients in this pool.
        # Only the initial training target acquisition precedes student allocations.
        graph = (eligible and self.cuda_graph
                 and (self._in_update or not (self._pool_live or self._has_live_pooled_grads()))
                 and self._q4_graph_eligible())
        cap = _teacher_cap(size, frames.size(0))
        if graph and frames.size(0) > cap:
            chunk = math.gcd(cap, frames.size(0))
            parts = [self._targets_single(frames[i:i+chunk], prompt[i:i+chunk],
                                          None if objects is None else objects[i:i+chunk])
                     for i in range(0, frames.size(0), chunk)]
            return tuple(tuple(torch.cat([part[i][j] for part in parts]) for j in (0, 1)) for i in (0, 1))
        plan = None
        frozen = self._module_signature(for_capture=True, teacher_only=True) if graph else None
        if frozen is not None:
            with torch.cuda.device(frames.device), torch.inference_mode():
                signature = (tuple((x.shape, x.dtype, x.device) if x is not None else None for x in inputs),
                             g63a._RGBWindows._signature(self._window, frames.device), self.teacher_mode, frozen)
                if signature[1] is None:
                    raise RuntimeError("Soup7 graph requires versioned tensors on one device")
                if self._in_update:
                    pair = self._current
                else:
                    # Diagnostics may borrow a matching teacher, but must never
                    # replace either graph in a resident training pair.
                    pair = next((p for p in (*self._training_plans.values(), self._manual)
                                 if p.teacher is not None and p.signature == signature),
                                None if self._training_plans else self._manual)
                if pair is not None:
                    if signature != pair.signature:
                        if pair.teacher is not None:
                            self._retire_plans((pair,))
                        pair.teacher = _Plan(model, inputs, self.teacher_mode, pool=self._shared_pool())
                        pair.signature = signature
                        self.stats["captures"] += 1
                    plan = pair.teacher
                    outputs = plan.replay(inputs)
        if plan is not None:
            self.stats["replays"] += 1
            for key, count in plan.calls.items():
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

    def _rollout_fp8(self, frames):
        if self.teacher_mode != "fp8_fast" or self._try_batch_chunks(frames)[1]:
            return False
        size = frames.size(-1)
        return (size in (512, 1024)
                and _sm103(frames.device) and _teacher_engines_eligible(self.teacher, size=size)
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)

    @torch.no_grad()
    @_lease_locked
    @_preserve_teacher_diagnostics
    def _cached_rollout_targets(self, frames, prompt, objects, pins):
        """Release the per-step RGB cache before allocating student activations."""
        chunks = self._batch_chunks(frames)
        size = frames.size(-1)
        fp8 = self._rollout_fp8(frames)
        if not fp8:
            return [self._window_targets(frames, prompt, objects, i*16) for i in range(chunks)]
        stages = g63a._MODES["fp8_fast"]
        if pins is None:
            # The G29 consumer runs only during capture. Eager registration
            # would leave unused spectra in its process-wide side table.
            stages = stages - {"fft"}
        elif "fft" in stages:
            self._used_g29_rollout = True
        engines = g63a._engines(self.teacher, size, stages, [] if pins is None else pins, self.stats)
        with ((torch.cuda.device(frames.device) if frames.is_cuda else nullcontext()), engines,
              _endpoint_suffix(self.teacher, (8, 16, self.teacher_window)) as suffix):
            cache = {}

            def run_view(src_frames, src_prompt):
                for i, chunk in enumerate(src_frames.split(16, dim=1)):
                    # Copy into compact storage so a view of two f2 rows never
                    # retains the other fourteen, even while encoding the next chunk.
                    for key, value in self.teacher.encode_rgb_stem_2d(chunk).items():
                        if suffix and key == "f2_rgb":
                            value = value[:, 7::8]
                        n = value.size(1)
                        if key not in cache:
                            cache[key] = value.new_empty((value.size(0), n*chunks, *value.shape[2:]))
                        cache[key][:, i*n:(i+1)*n].copy_(value)
                        del value
                    self.stats["stem_calls"] += 1
                return [self._window_targets(src_frames, src_prompt, objects, i*16, rgb_cache=cache, suffix=suffix)
                        for i in range(chunks)]

            # Each window owns its logits. Refill the same stem storage for view two.
            targets = run_view(frames, prompt)
            if self.teacher_hflip_tta:
                flipped = run_view(frames.flip(-1).contiguous(), prompt.flip(-1).contiguous())
                targets = [[_avg_hflip_endpoint(o, f) for o, f in zip(oc, fc, strict=True)]
                           for oc, fc in zip(targets, flipped, strict=True)]
                self.stats["teacher_hflip_tta_calls"] += 1
            del cache
            self.stats["cached_rollout_steps"] += 1
            return targets

    @torch.no_grad()
    @_lease_locked
    @_preserve_teacher_diagnostics
    def _window_targets(self, frames, prompt, objects, start, *, rgb_cache=None, suffix=None):
        if start == 0 and rgb_cache is None:
            return self._targets(frames[:, :16], prompt, objects)
        lengths = (self.teacher_window,) if start else (8, 16)
        with (_endpoint_suffix(self.teacher, lengths) if suffix is None else nullcontext(suffix)) as suffix:
            orig = self._window_rows(frames, prompt, objects, start, rgb_cache, suffix)
            if rgb_cache is not None or not self.teacher_hflip_tta:
                return orig
            flipped = self._window_rows(frames.flip(-1).contiguous(), prompt.flip(-1).contiguous(),
                                        objects, start, None, suffix)
            self.stats["teacher_hflip_tta_calls"] += 1
            return [_avg_hflip_endpoint(o, f) for o, f in zip(orig, flipped, strict=True)]

    def _window_rows(self, frames, prompt, objects, start, rgb_cache, suffix):
        rows = []
        for end in (start + 8, start + 16):
            # G63A sliding window: retain the immutable prompt and the
            # W-1 most recent frames, including this endpoint.
            def window_of(x):
                if start == 0:
                    return x[:, :end]
                return torch.cat((x[:, :1], x[:, end-self.teacher_window+1:end]), 1)

            window = window_of(frames)
            if hasattr(self.teacher, "encode_rgb_stem_2d") and self._lease._teacher_single_object:
                b, k, h, w = prompt.shape
                pm = prompt.reshape(b*k, 1, h, w)
                kwargs = {}
                if rgb_cache is not None:
                    kwargs["cached_rgb_stem"] = {
                        key: _expand(v[:, end//8-1:end//8] if suffix and key == "f2_rgb" else window_of(v), k)
                        for key, v in rgb_cache.items()}
                if rgb_cache is None:
                    self.stats["stem_calls"] += 1  # Native forward encodes the entire window.
                # Cached stems consume RGB read-only. Flattening B,K for B>1
                # still needs a copy to preserve clip-major order.
                rgb = (window.expand(k, -1, -1, -1, -1)
                       if rgb_cache is not None and window.size(0) == 1 and k > 1 else _expand(window, k))
                result = self.teacher(rgb, pm, query_only_last_n=1, **kwargs)
                rows.append((result["mask_logits"][:, -1].reshape(b, k, h, w).float().clone(),
                             result["occ_logits"][:, -1].reshape(b, k).float().clone()))
            else:
                valid = None if self._lease._teacher_single_object else objects
                rows.append(self._teacher_endpoint(window, prompt, valid_objects=valid))
            self.stats["prefix_calls"] += 1
        return rows

    def _anchors_occupancy(self):
        # The zero edge also fixes the order in which autograd accumulates the
        # shared mid-occupancy gradient. Keep that order identical outside DDP.
        return (self._group is not None or self.gdn2_l5_soft_occ_freeze) and self._occ_inactive()

    def _occ_inactive(self):
        q4 = self._checked_q4()
        if _cfg_float(q4, "mo_obj_weight", 1.) <= 0:
            return True
        # Every chunk has >2 frames. Scheduled Q4 kernels stay enabled
        # after annealing to zero, so check their effective weights too.
        return not any(_cfg_bool(getattr(q4, "_enable_" + term, False), "_enable_" + term)
                       and _cfg_float(q4, term + "_weight", 0.) > 0
                       for term in ("occ", "joint_empty", "occ_brier", "flicker_occ"))

    def _chunk_loss(self, batch, mask, occ, features, targets, anchor, *, q4_only=False, prompt_ok=None):
        b, k, h, w = batch.prompt.shape
        labels = batch.label_valid_mask
        if labels is None:
            labels = batch.valid_frame_mask
        context, objects = batch.context_frame_mask, batch.valid_objects
        truth = batch.target_masks.detach()
        if labels is not None:
            truth = truth.masked_fill(~labels.bool()[..., None, None, None], 0)
        ok = g59._valid_pixels(truth, batch.ignore_pixel_mask)
        truth = truth.masked_fill(~ok, 0.)
        # Only Q4 and the writer share implicit pixel voids across objects.
        # KD applies the explicit frame vetoes and its own per-object pixel test.
        eff_unknown = (~(truth > .5).any((-2, -1)) & ~ok.all((-2, -1)) & objects[:, None]).any(2)
        queries = context.clone()
        for flags in (batch.unknown_void_frames, batch.target_vanished):
            if flags is not None:
                queries &= ~flags
        if batch.unknown_void_frames is not None:
            eff_unknown |= batch.unknown_void_frames
        if labels is not None:
            queries &= labels.bool()
        if batch.supervise_frame_mask is not None:
            queries &= batch.supervise_frame_mask.bool()
        if anchor is None:
            queries[:, 0] = False
        common = dict(valid_objects=objects, sample_weights=batch.sample_weights)
        # Q4 and the writer both reserve row zero for a prompt. Prepend
        # the actual prompt on continuation chunks so frame 16/32/48 is
        # supervised normally and never used to re-seed the writer.
        def prepend(t, first=None):
            if anchor is None or t is None:
                return t
            first = torch.zeros_like(t[:, :1]) if first is None else first
            return torch.cat((first, t), 1)

        ignore = prepend(~ok)
        shared = (ignore & objects[:, None, :, None, None]).any(2, keepdim=True)
        hard_frames = prepend(queries & ~eff_unknown) & ~shared.flatten(2).all(-1)
        y = prepend(truth.float(), batch.prompt[:, None].float())
        pred = prepend(mask)
        if prompt_ok is not None:
            # Keep diagnostic NaNs out of the differentiable losses on every chunk.
            occ = torch.where(prompt_ok[:, None], occ, 0.)
        hard, _ = self.q4(pred, y, occ_logits=prepend(occ), valid_frame_mask=hard_frames,
                          ignore_pixel_mask=shared, return_metrics=False, **common)
        distractor = _distractor_mask(batch.distractor_mask, truth)
        if self.distractor_compete_weight:
            dc = _distractor_compete(pred, y, prepend(distractor), prepend(context, context[:, :1]),
                                     prepend(queries), ignore, objects, batch.sample_weights,
                                     prepend(batch.unknown_void_frames), prepend(batch.target_vanished), self._group)
            hard = hard + self.distractor_compete_weight * dc
        if self._anchors_occupancy():
            hard = hard + occ.reshape(-1)[:0].sum(dtype=torch.float32)
        if anchor is None and prompt_ok is not None:
            # Prompt frames are unsupervised. Even when all occupancy losses
            # are masked, report prompt rejection to the finite-step veto.
            hard = hard.masked_fill(~prompt_ok.all(), float("nan"))
        if q4_only:
            return hard
        if targets:
            tm, to = (torch.stack(pair, 1) for pair in zip(*targets, strict=True))
        else:
            tm, to = mask.new_zeros((b, 2, k, h, w)), occ.new_zeros((b, 2, k))
        endpoints = _endpoint_kd(mask, occ, tm, to, truth, group=self._group, context_frame_mask=context,
            label_valid_mask=labels, supervise_frame_mask=queries, ignore_pixel_mask=~ok,
            unknown_void_frames=batch.unknown_void_frames, target_vanished=batch.target_vanished,
            unlabeled_kd_gate=self.unlabeled_kd_gate, absent_mask_kl_weight=self.absent_mask_kl_weight,
            hard_gt_only=batch.hard_only(self), **common)
        mid = self.writer_aux(prepend(features, anchor), batch.prompt.reshape(b*k, 1, h, w))
        if batch.hard_only(self):
            aux = mid["admit_logit"][:0].sum()
        else:
            writer_y = y.masked_fill(~objects[:, None, :, None, None], 0) if distractor is not None else y
            aux, _ = self._writer_loss({"mid": mid}, mask_logits=pred, target_masks=writer_y,
                unknown_void_frames=prepend(eff_unknown), valid_frame_mask=prepend(context, context[:, :1]),
                supervise_frame_mask=prepend(queries), ignore_pixel_mask=ignore,
                distractor_mask=prepend(distractor), sync_ddp_denoms=self._group is not None, **common)
        kd = endpoints.loss
        return g59.Stage3Result(hard + g59.WRITER_WEIGHT * aux + kd, mask, occ, hard, aux, kd, endpoints, tm, to, mid)

    def _rollout(self, batch, backward_scale=None, *, pool=None, pins=None, precomputed=None):
        if not self.active or self.teacher.training:
            raise RuntimeError("rollout requires an active bridge and frozen teacher")
        self._checked_q4()
        # Preparation replaces nonfinite pixels with background. Keep the
        # original per-object verdict for the captured finite-step veto.
        raw_prompt = batch.prompt
        raw_objects = batch.valid_objects
        if raw_prompt.ndim == 3:
            raw_prompt = raw_prompt.unsqueeze(1)
        if raw_objects is not None and raw_objects.ndim == 1 and raw_prompt.size(1) == 1:
            raw_objects = raw_objects.unsqueeze(1)
        if raw_prompt is not batch.prompt or raw_objects is not batch.valid_objects:
            batch = batch._replace(prompt=raw_prompt, valid_objects=raw_objects)
        ignored = None if batch.ignore_pixel_mask is None else batch.ignore_pixel_mask[:, 0]
        frames, prompt, objects, context = batch.prepare(self)
        chunks = self._batch_chunks(frames)
        if batch.target_masks.shape != (*frames.shape[:2], *prompt.shape[1:]):
            raise ValueError("expected target_masks [B,T,K,H,W]")
        batch = batch._replace(frames=frames, prompt=prompt, valid_objects=objects, context_frame_mask=context)
        raw = _raw(self.student)
        stream = _Rollout(raw, self.gdn2_l5_soft_occ_freeze)
        finite = raw_prompt.isfinite()
        if ignored is not None:
            finite |= ignored.unsqueeze(1).bool() if ignored.ndim == 3 else ignored.bool()
        active = context[:, :1] if raw_objects is None else context[:, :1] & raw_objects.bool()
        stream._prompt_ok = (~active | finite.flatten(2).all(2)).flatten()
        del finite
        prompt_ok = None
        count = prompt.size(0) * prompt.size(1)
        # Graph capture is SM103-only. Other CUDA devices warm their tables
        # on the owner stream before using the eager side-stream fallback.
        parallel = (frames.is_cuda and not _sm103(frames.device) and 1 < count <= 4
                    and frames.size(-1) < 1024 and hasattr(raw, "qm_refiner"))
        if parallel:
            def rope_key(m):
                _canonicalize_rope_ref(m)
                return (id(m), bool(m.use_2d_rope), getattr(m, "_fov_norm_rope", False),
                        getattr(m, "_rope_ref_hw", None))

            rope = tuple(rope_key(m) for m in raw.modules() if hasattr(m, "use_2d_rope"))
            grid = (frames.shape[-2:], frames.dtype, frames.device,
                    torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None,
                    torch.cuda.current_stream(frames.device), rope)
            if not self._warm_student_tables <= self._cached_tables(raw):
                self._warm_rollout_grids.clear()
        if parallel and grid in self._warm_rollout_grids:
            if len(self._object_streams) != count:
                self._object_streams = tuple(torch.cuda.Stream(device=frames.device) for _ in range(count))
            stream.object_streams = self._object_streams
        if isinstance(self.student, DDP):
            # Dynamic reducers without unused-parameter discovery also need
            # edges to the diagnostic heads detached by the IC2 controller.
            dynamic = not self.student.static_graph and not self.student.find_unused_parameters
            diag_anchors = tuple(
                p for name, p in raw.named_parameters()
                if dynamic and name.startswith(("decoder.iter_corr.unc_head.", "decoder.iter_corr.pass1_mask_head.")))
            if diag_anchors and torch.is_grad_enabled() and self.student.training:
                self._pending_diag_anchors = diag_anchors
            stream.ddp_anchors = tuple(
                p for name, p in raw.named_parameters()
                if name.startswith(("stem.prompt_s4.", "patch_embed.prompt_")) or
                (dynamic and name.startswith(("decoder.iter_corr.unc_head.", "decoder.iter_corr.pass1_mask_head.",
                                              "mid_corr_block.mf_bank.mid_occ_head."))))
        anchor = None
        outputs, parts, metrics = [], [], []
        with self._lease._lock, ExitStack() as stack:
            stack.callback(stream.close)
            stream.recompute = backward_scale is not None and (
                self.checkpoint_large_blocks is True or
                (self.checkpoint_large_blocks == "auto" and frames.size(-1) >= 1024))
            if stream.recompute:
                _checkpoint_large_blocks(stack, raw, force=True)
                self.stats["checkpoint_calls"] += 1
            stack.enter_context(patch.object(raw, "forward", stream))
            hard_only = batch.hard_only(self)
            online = not hard_only and precomputed is None
            fp8 = (online and self._rollout_fp8(frames) and hasattr(self.teacher, "encode_rgb_stem_2d")
                   and self._lease._teacher_single_object
                   and getattr(self._window_targets, "__func__", None) is Stage3TrainAccelBridge._window_targets)
            if online and not fp8 and isinstance(self._rollout_chunks, tuple):
                # G63A already isolates FP8 spectra. Give native BF16 a per-plan
                # cache too, so a full eight-entry LRU from prior evaluations
                # cannot invalidate another shape. Install before _student_pool
                # so warmup evacuates these tensors from shared scratch storage.
                # A manual call gets a transient cache. It must neither evict
                # resident spectra nor reuse them after a teacher update.
                resident = pool is not None or pins is not None
                filters_by_module = self._current.teacher_filters if resident else None
                if filters_by_module is None:
                    filters_by_module = {
                        m: {} for m in self.teacher.modules() if isinstance(vars(m).get("_eval_filter_cache"), dict)}
                    if resident:
                        self._current.teacher_filters = filters_by_module
                for mixer, filters in filters_by_module.items():
                    stack.enter_context(patch.object(mixer, "_eval_filter_cache", filters))
            if fp8 and pins is None:
                # Permanent SDPA scales, G29 DFT tables, cuFFT 2D plans, and
                # TC-FFT cubin must be ready on the owner stream before capture
                # (warmup skips G29 "fft" to avoid unused _EVAL_KF_TC_SIDE rows).
                providers = g63a._providers()
                providers.cudnn_fp8_sdpa_probe._get_const_scalars(frames.device)
                if frames.size(-1) == 1024:
                    _warm_g29_fft128(self.teacher, frames.device)
            # Keep a cold single-stream pass out of the shared capture pool so
            # owner-stream arenas never stack on top of later side-stream arenas.
            active_pool = None if (parallel and not stream.object_streams) else pool
            with self._student_pool(active_pool):
                cached = self._cached_rollout_targets(frames, prompt, objects, pins) if fp8 else precomputed
                for i in range(chunks):
                    chunk = batch.chunk(i)
                    targets = ()
                    if not hard_only:
                        targets = cached[i] if cached is not None else self._window_targets(frames, prompt, objects, i*16)
                    out = self.student(chunk.frames, prompt, valid_objects=objects, return_aux=False)
                    if not i:
                        # Forward hooks may edit the published logits. Only the
                        # engines own the reset verdict used by loss and commit.
                        prompt_ok = stream._prompt_ok.view_as(objects)
                    if backward_scale is None:
                        parts.append((chunk, out, targets, anchor))
                    else:
                        result = self._chunk_loss(chunk, out["mask_logits"], out["occ_logits"],
                                                  out["features"], targets, anchor, prompt_ok=prompt_ok)
                        metrics.append(_loss_metrics(result))
                        with torch.autocast(frames.device.type, enabled=False):
                            _backward(self, result, backward_scale / chunks)
                        del result
                    if i == 0:
                        anchor = out["features"][:, :1].detach().clone()
                    self.stats["rollout_chunks"] += 1
                    del out
            if parallel and not stream.object_streams and pins is None:
                # Record the evacuated tables only after a complete owner pass.
                current = self._cached_tables(raw)
                if not self._warm_student_tables <= current:
                    self._warm_rollout_grids.clear()
                self._warm_student_tables = current
                self._warm_rollout_grids.add(grid)
                if pool is not None and frames.is_cuda:
                    gc.collect()
                    torch.cuda.empty_cache()
            if backward_scale is not None:
                return torch.stack(metrics).mean(0)
            # Manual forward exposes the complete logits in the loss graph
            # for diagnostics. train_step above releases each graph immediately.
            mask, occ = (torch.cat([o[name] for _, o, _, _ in parts], 1)
                         for name in ("mask_logits", "occ_logits"))
            for i, (chunk, o, targets, anchor) in enumerate(parts):
                sl = slice(i*16, (i+1)*16)
                outputs.append(self._chunk_loss(chunk, mask[:, sl], occ[:, sl], o["features"], targets, anchor,
                                                prompt_ok=prompt_ok))

        def mean(name):
            return torch.stack([getattr(row, name) for row in outputs]).mean()

        endpoints = g59.EndpointKD(*(torch.cat(values, 0 if i < 2 else 1)
                                     for i, values in enumerate(zip(*(o.endpoints for o in outputs), strict=True))))
        mid = dict(outputs[0].writer_aux)
        for key in ("writer_tok", "writer_fg_frame", "admit_logit", "admit_prob"):
            mid[key] = torch.cat([o.writer_aux[key][:, int(i > 0):] for i, o in enumerate(outputs)], 1)
        return g59.Stage3Result(mean("loss"), mask, occ, mean("hard_loss"), mean("writer_aux_loss"),
            mean("kd_loss"), endpoints, *(torch.cat([getattr(o, key) for o in outputs], 1) for key in _LOGITS), mid)

    def _rollout_step(self, batch, optimizer, zero_grad, step_optimizer, loss_scale, *, warmup=False):
        if zero_grad:
            self.zero_grad()
        else:
            self._pending_accum = True
        if not step_optimizer:
            self._pending_accum = True
        self._pending_hooks |= self._has_user_hooks()
        pool = self._shared_pool() if warmup else None
        with self._publish_pooled_grads() if warmup else nullcontext():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.frames.is_cuda, cache_enabled=False):
                metrics = self._rollout(batch, loss_scale, pool=pool)
            norm = torch.nn.utils.clip_grad_norm_(self.trainable.parameters(), 1.) if step_optimizer else _grad_norm(self)
        if warmup and self._training_key is not None:
            self._refresh_warmup_keys()
        if self._pending_metrics is not None:
            self._record_veto(self._pending_metrics)
        self._pending_metrics = metrics
        self._track_heads(batch.hard_only(self))
        if step_optimizer:
            self._commit(optimizer, metrics, norm, hard_only=self._pending_hard_only)
        else:
            self._record_veto(metrics, norm)
        return torch.cat((metrics, norm.detach().float().reshape(1)))

    def _check_live_ddp_ablations(self):
        if self._ddp_ablations is not None:
            qm, _, mixer = g63b._ablation_parts(self.student.module)
            for name, owner in zip(_ABLATION_KEYS, (qm, mixer, mixer), strict=True):
                live = getattr(owner, name.rsplit(".", 1)[1], None)
                if live is not self._ddp_ablations.get(name) or (live is not None and not live.requires_grad):
                    raise ValueError(f"{name} changed after DDP reducer construction. Rebuild DDP before training.")

    @_lease_locked
    def _forward(self, frames, prompt, *, target_masks, targets=None, manual=False, **kwargs):
        self._check_live_ddp_ablations()
        if manual and isinstance(self.student, DDP):
            fields = _TrainBatchFields(frames, prompt, target_masks, **kwargs)
            fields, chunks, error = self._try_batch_layout(fields)
            self._vote_layout(self._device, fields.hard_only(self), chunks=chunks, layout_error=error)
            batch = _TrainBatch(*fields)
        else:
            batch = _TrainBatch(frames, prompt, target_masks, **kwargs)
        if torch.is_grad_enabled() and self.student.training:
            self._pending_hooks |= self._has_user_hooks()
        if not self._is_rollout_mode:
            out = _Call(self, targets)(batch)
        else:
            # Precomputed rollouts use the same per-chunk endpoint pairs as the RGB cache.
            out = self._rollout(batch, precomputed=targets)
        if torch.is_grad_enabled() and self.student.training:
            # A manual caller may issue several forwards before backward.
            # Fold in the previous metrics before replacing the snapshot.
            if self._pending_metrics is not None:
                self._record_veto(self._pending_metrics)
            self._pending_metrics = _loss_metrics(out)
            self._pending_manual |= manual
            self._track_heads(batch.hard_only(self))
        return out

    def forward(self, frames, prompt, *, target_masks, context_frame_mask=None, label_valid_mask=None, **kwargs):
        out = self._forward(frames, prompt, target_masks=target_masks, context_frame_mask=context_frame_mask,
                            label_valid_mask=label_valid_mask, manual=True, **kwargs)
        if torch.is_grad_enabled() and self.student.training and out.loss.requires_grad:
            # Manual backward has no step_optimizer flag. Observe the accumulated
            # gradients before another backward can cancel a catastrophic norm.
            metrics = self._pending_metrics

            def on_backward(grad):
                before = self._stair_snapshot()
                queue = (getattr(torch.autograd.graph, "queue_callback", None)
                         or torch.autograd.Variable._execution_engine.queue_callback)
                queue(partial(self._finish_manual_backward, metrics, before))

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
        ddp = isinstance(self.student, DDP)
        fields = _TrainBatchFields(frames, prompt, target_masks, valid_objects, valid_frame_mask,
                                   supervise_frame_mask, ignore_pixel_mask, sample_weights, distractor_mask,
                                   context_frame_mask, label_valid_mask, hard_gt_only, unknown_void_frames,
                                   target_vanished)
        fields, chunks, error = self._try_batch_layout(fields, train_step=True)
        if error and not ddp:
            raise ValueError(error)
        with self._lease._lock, torch.cuda.device(self._device) if self._device.type == "cuda" else nullcontext():
            self._check_live_ddp_ablations()
            if not self.active or not self.student.training or not self.writer_aux.training:
                raise RuntimeError("train_step requires an active training bridge")
            if self.teacher.training:
                raise RuntimeError("train_step requires a frozen Soup7 teacher")
            graph = (not error and self._can_capture(frames, zero_grad, step_optimizer, loss_scale)
                     and self._q4_graph_eligible())
            key = self._training_signature(fields, for_capture=True) if graph else None
            if ddp:
                self._vote_layout(self._device, fields.hard_only(self), key, chunks, layout_error=error)
            elif self._stale_rollouts(key):
                self._drop_graph()
            batch = _TrainBatch(*fields)
            if key is not None:
                metrics, _ = self._update(optimizer, batch, key=key)
            else:
                unsynced = ddp and not self.student.require_backward_grad_sync
                if unsynced and (self.student.static_graph or step_optimizer):
                    raise ValueError("no_sync requires static_graph=False and step_optimizer=False")
                if self._training_key is not None:
                    self._drop_graph()
                with self.writer_aux.no_sync() if unsynced else nullcontext():
                    if self._is_rollout_mode:
                        metrics = self._rollout_step(batch, optimizer, zero_grad, step_optimizer, loss_scale)
                    else:
                        out, norm, _ = _train_step(self, optimizer, batch, zero_grad=zero_grad,
                                                   step_optimizer=step_optimizer, loss_scale=loss_scale,
                                                   layout_checked=True)
                        metrics = _metrics(out, norm)
            def status_tensor(value):
                if not torch.is_tensor(value):
                    return torch.full((), value, device=metrics.device)
                if value.is_cuda:
                    value.record_stream(torch.cuda.current_stream(value.device))
                return value.clone()
            return dict(zip(_FIELDS, metrics.unbind(), strict=True),
                        vetoed_steps=status_tensor(self.stats["vetoed_steps"]),
                        step_vetoed=status_tensor(step_optimizer and self.step_vetoed))

    def _vote_layout(self, device, hard_only, key=None, chunks=None, *, layout_error=None):
        """Agree on layout and retirement with one scalar D2H read, even on DDP replay."""
        if layout_error:
            # Use a legal placeholder solely to construct the collective packet.
            # The invalid status takes precedence over all replay decisions.
            key, chunks = None, self._allowed_rollout_chunks[0]
        eff_chunks = self._rollout_chunks if chunks is None else chunks
        if type(eff_chunks) is not int or eff_chunks not in self._allowed_rollout_chunks:
            raise ValueError("expected an allowed positive rollout_chunks count")
        # Even no_sync microbatches run objective collectives. Check the
        # packet layout and graph transition before any of those launches.
        pair = self._lookup_graph(key)
        status = int(key is not None)
        if pair is not None:
            # Phase zero replays, one captures, and larger values warm up.
            phase = 0 if pair.training is not None else 1 + _ddp_warmup_steps(eff_chunks) - pair.warm
            status = 2 + 2 * phase + int(key == self._training_key)
        cold = int(key is not None) * 5 + eff_chunks
        status = status * 5 + eff_chunks
        # G59 and _chunk_loss pass occ_logits but no pred_iou, pred_occ
        # or auxiliary masks. CE/competition share one packet. Native v2
        # adds the object packet and optionally prompt reconstruction.
        q4 = self._checked_q4()
        objects = _cfg_float(q4, "mo_obj_weight", 1.) > 0
        native = objects and q4.loss_version == "v2"
        for flag in (self._q4_graph_eligible(), self.student.require_backward_grad_sync,
                     _cfg_bool(getattr(q4, "sync_ddp_denoms", False), "sync_ddp_denoms"),
                     _cfg_float(q4, "mo_ce_weight", 0.) > 0 or _cfg_float(q4, "mo_compete_weight", 0.) > 0,
                     objects, native,
                     native and _cfg_bool(getattr(q4, "_enable_prompt_recon", False), "_enable_prompt_recon"),
                     self._anchors_occupancy(), self.distractor_compete_weight > 0,
                     hard_only, self.absent_mask_kl_weight > 0):
            status = (status << 1) | int(flag)
            cold = (cold << 1) | int(flag)
        # A sum can equal one rank's expectation even with divergent peers.
        # MAX prioritizes invalid input (2) over retirement (1) and replay (0).
        local = torch.full((), status, dtype=torch.int32, device=device)
        dirty = torch.full_like(local, 2 if layout_error else int(self._stale_rollouts(key)))
        reset = torch.full_like(local, cold)
        bounds = torch.stack((local, -local, dirty, reset, -reset))
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=self._group)
        # One unavoidable scalar agreement check on DDP steady-state replay.
        decision = int(bounds[2])
        if decision == 2:
            raise ValueError(layout_error or "expected frames, prompt, targets and optional masks to align on every rank")
        if self._rollout_graph and key is not None and decision:
            self._drop_graph()
            # Ignore obsolete replay phases, still check the cold schedule
            # and objective flags without a second collective.
            bounds = bounds[3:]
        torch._assert_async(bounds[0] == -bounds[1],
                            "DDP objective layout mismatch or stale graph, retire DDP graphs on all ranks")

    def _can_capture(self, frames, zero_grad, step_optimizer, loss_scale):
        if not (self.cuda_graph and (self.accelerated or self._rollout_graph)
                and zero_grad and step_optimizer and loss_scale == 1.
                and not self._try_batch_chunks(frames)[1] and frames.size(-1) in (512, 1024)
                and self._lease._teacher_single_object
                and _teacher_engines_eligible(self.teacher, size=frames.size(-1))):
            return False
        if not isinstance(self.student, DDP):
            return True
        # DDP pins AccumulateGrad to its construction stream. The default
        # stream cannot join capture. Keep such pre-wrapped models eager.
        return (self.student.static_graph and self.writer_aux.static_graph
                and self.student.require_backward_grad_sync and self.writer_aux.require_backward_grad_sync
                and self._train_stream is not None and self._train_stream != torch.cuda.default_stream(frames.device)
                and dist.get_backend(self._group) == "nccl")

    def retire_ddp_graph(self):
        """Call on every rank before changing a single rank's input geometry."""
        with self._lease._lock:
            self._drop_graph()

    @staticmethod
    def _storage(t):
        # Optimizer writes and in-place device schedules are visible to replay.
        return id(t), t.data_ptr(), t.device, t.dtype, t.shape, t.stride(), t.requires_grad

    def _cached_tables(self, root, pins=None):
        """Snapshot leaf storage, including nested Hyena spectra and RoPE pairs."""
        tables = set()
        if pins is not None:
            # The student FFT operators read process-global bounded tables.
            # Pin their leaves independently of the mutable cache dictionaries
            # and keep unrelated LRU churn out of the module signature.
            path = "second_opt.vos.hyena_nd"
            hyena = sys.modules.get(path)
            for name in _POOL_CACHES[path]:
                cache = getattr(hyena, name, None)
                if isinstance(cache, dict):
                    pins.extend(x for x in torch.utils._pytree.tree_leaves(cache.copy()) if torch.is_tensor(x))
        for module in root.modules():
            def record(name, key, value):
                tensors = [x for x in torch.utils._pytree.tree_leaves(value) if torch.is_tensor(x)]
                if pins is not None:
                    pins.extend(tensors)
                if tensors:
                    tables.add(((id(module), name, key), tuple(
                        (self._storage(x), None if x.is_inference() else x._version) for x in tensors)))

            for name, cache in vars(module).items():
                if (root is self.teacher and isinstance(self._rollout_chunks, tuple)
                        and name == "_eval_filter_cache"):
                    continue  # Dual-length plans own private spectra.
                if name.startswith("_last_"):
                    continue
                if "rope" in name or "cache" in name:
                    if isinstance(cache, dict):
                        for key, value in cache.items():
                            record(name, key, value)
                    elif isinstance(cache, (tuple, list, torch.Tensor)):
                        record(name, None, cache)
            for name, value in module._buffers.items():
                if "rope" in name:
                    record(name, None, value)
        return frozenset(tables)

    def _module_signature(self, *, for_capture=False, teacher_only=False):
        seen = set()
        opaque = False

        def opaque_key():
            # Diagnostics still get distinct keys. Training skips warmup and
            # plan eviction entirely when Python conversion cannot be modeled.
            nonlocal opaque
            opaque = True
            return object()

        def policy(value, cls):
            # Student policies accept more representations than Q4 controls.
            # Snapshot mutable arrays and preserve extended precision without
            # storing NumPy objects whose equality may return an array.
            normalized = _norm_attr(value)
            if normalized is not NotImplemented:
                return normalized
            if cls is np.ndarray or id(cls) in _EXACT_NP_IDS:
                if value.dtype.hasobject:
                    return opaque_key()  # Object pointers cannot identify the contents.
                return "numpy", id(cls), value.dtype, value.shape, value.tobytes()
            if cls is Decimal:
                return "decimal", value.as_tuple()
            if cls is Fraction:
                return "fraction", value.numerator, value.denominator
            if cls is bytearray:
                return "bytearray", bytes(value)
            if cls is array.array:
                return "array", value.typecode, value.tobytes()
            if cls is memoryview:
                try:
                    return "view", value.format, value.shape, value.strides, value.readonly, value.tobytes()
                except ValueError:
                    return "released", id(value)
            if cls is torch.dtype or cls is torch.device or cls is bytes:
                return value
            return NotImplemented

        def config(value, *, cache=False):
            cls = type(value)
            mro = _mro_ids(value)
            # A subclass can override comparisons or conversions, even when
            # decorated as a dataclass. Check before inspecting any fields.
            if id(cls) not in _EXACT_POLICY_IDS and not _POLICY_BASE_IDS.isdisjoint(mro):
                return opaque_key()
            if cache and cls is torch.Tensor:
                return self._storage(value)
            normalized = policy(value, cls)
            if normalized is not NotImplemented:
                return normalized
            bases = _TYPE_MRO(cls)
            if (id(cls) not in _CONTAINER_IDS and id(cls) not in _SAFE_IDENTITY_IDS and any(
                    base is not object and any(op in _TYPE_DICT(base) for op in _NUMERIC_OPS)
                    for base in bases)):
                return opaque_key()
            fields = None if id(type) in mro else _static_dataclass_fields(bases)
            if fields is NotImplemented:
                return opaque_key()
            if fields is not None or id(Enum) in mro or id(cls) in _CONTAINER_IDS:
                if id(value) in seen:
                    return "cycle", id(value)
                seen.add(id(value))
                try:
                    if id(Enum) in mro:
                        return "enum", id(cls), value.name, config(value.value, cache=cache)
                    if id(dict) in mro:
                        return tuple((config(k, cache=cache), config(v, cache=cache)) for k, v in value.items())
                    if id(set) in mro or id(frozenset) in mro:
                        return id(cls), frozenset(config(v, cache=cache) for v in value)
                    if fields is not None:
                        return id(cls), tuple(
                            (name, config(getattr(value, name), cache=cache)) for name in fields)
                    limit = value.maxlen if id(deque) in mro else None
                    return id(cls), limit, tuple(config(v, cache=cache) for v in value)
                finally:
                    seen.remove(id(value))
            return id(value)

        # Parameters, buffers and children have dedicated storage/module keys.
        # Keep caches separate so warmup can recognize pure table extensions.
        def opaque_registration(module):
            return any(t is not None and id(type(t)) not in _EXACT_TENSOR_IDS
                       for registry in (module._parameters, module._buffers) for t in registry.values())

        def module_key(module):
            if opaque_registration(module):
                return id(module), (opaque_key(),), ()
            attrs = [("forward_hooks", _forward_hook_key(module))]
            for name, param in module._parameters.items():
                # Optimizer writes to trainable weights are visible to replay.
                # Frozen schedules can instead be consumed by Python at capture.
                if param is None:
                    continue
                if not param.requires_grad:
                    version = None if param.is_inference() else param._version
                    attrs.append((name, version, _norm_attr(param)))
                elif param.ndim == 0 and param.device.type == "cpu" and param.is_complex():
                    attrs.append((name, _norm_attr(param)))
            caches = []
            for name, value in vars(module).items():
                if name.startswith("_last_") or name in ("_parameters", "_modules", "_buffers"):
                    continue
                if name in _HOOK_ATTRS:
                    continue
                if name == "_nvfp4_qkv_ring_rotated_this_step" and value is False:
                    continue
                # PyTorch stores its state-dict hook registries in OrderedDicts.
                if name in _STATE_HOOKS and type(value) is OrderedDict:
                    value = dict(value)
                if ("rope" in name or "cache" in name) and type(value) is dict:
                    caches.append((name, config(value, cache=True)))
                else:
                    attrs.append((name, config(value)))
            return id(module), tuple(attrs), tuple(caches)

        signature = ()
        if not teacher_only:
            signature = tuple(map(module_key, self.trainable.modules()))
            # The raw writer is trainable, but its DDP wrapper and Q4 can have extra registrations.
            if not opaque and any(opaque_registration(module)
                                  for root in (self.writer_aux, self._q4) for module in root.modules()):
                signature += ((id(self.writer_aux), (opaque_key(),), ()),)

        # Unlike trainable weights, frozen tensors can feed packed weights
        # and cached spectra. Both identity and version must stay current.
        def frozen_tensor(t):
            if t is None:
                return None
            if t.is_inference():
                return opaque_key()
            return self._storage(t), t._version

        teacher = [config(vars(self.teacher.config))]
        if not _native_linear_dispatch(torch.nn.Linear):
            teacher.append(opaque_key())
        for path, module in self.teacher.named_modules(remove_duplicate=False):
            if (opaque_registration(module) or not _native_module_dispatch(type(module))
                    or (isinstance(module, torch.nn.Linear) and type(module) is not torch.nn.Linear)):
                teacher.append(opaque_key())
                continue
            weights = tuple(tuple((name, frozen_tensor(t)) for name, t in registry.items())
                            for registry in (module._parameters, module._buffers))
            attrs = []
            for name, value in vars(module).items():
                if (name.startswith("_last_") or name in _HOOK_ATTRS or name in _STATE_HOOKS
                        or name in ("_pre_occ_last", "_parameters", "_buffers", "_modules")
                        or (name == "config" and value is self.teacher.config)
                        or (("rope" in name or "cache" in name) and isinstance(value, dict))):
                    continue
                if name == "_nvfp4_qkv_ring_rotated_this_step" and value is False:
                    continue
                # Probe/observer histories are mutable output collections.
                if name in ("calls", "objects") and type(value) is list:
                    continue
                attrs.append((name, config(value)))
            dispatch = tuple(id(inspect.getattr_static(type(module), name))
                             for name in ("forward", "__call__", "_call_impl"))
            teacher.append((path, id(module), type(module), dispatch, _forward_hook_key(module),
                            weights, tuple(attrs)))
        # Rollout graphs consume the live teacher tables. Single-chunk
        # graphs own a packed view with private filters and separate pins.
        tables = self._cached_tables(self.teacher) if self._is_rollout_mode else frozenset()
        signature += ((id(self.teacher), tuple(teacher), (("teacher", tables),)),)
        return None if for_capture and opaque else signature

    def _training_signature(self, batch, *, for_capture=False):
        comm_hooks = tuple(_ddp_comm_hook_state(root) for root in (self.student, self.writer_aux))
        if for_capture and any(comm_hooks):
            return None
        storage = self._storage
        q4 = self._checked_q4()
        lovasz = _lovasz_active(q4)
        modules = self._module_signature(for_capture=for_capture)
        if modules is None:
            return None

        def scalars():
            for k, v in vars(q4).items():
                if k.startswith("_last_"):
                    continue
                # Q4 can still advance the seed after annealing the weight to zero.
                if k == "_py_lov_seed" and not lovasz:
                    continue
                normalized = _norm_attr(v)
                if normalized is not NotImplemented:
                    yield k, normalized

        def singleton_key(t, layout):
            if t.numel() != 1:
                return layout
            version = None if t.is_inference() else t._version
            if t.device.type == "cpu":
                return (*layout, version, _norm_attr(t.reshape(())))
            return (*layout, version)

        def buffer_key(t):
            if id(type(t)) not in _EXACT_TENSOR_IDS:
                return object()
            return singleton_key(t, (t.device, t.dtype, t.shape, t.stride(), t.data_ptr()))

        def buffers(members):
            return tuple((name, buffer_key(t)) for name, t in members)

        def parameter_key(t, *, criterion=False):
            if id(type(t)) not in _EXACT_TENSOR_IDS:
                return object()
            key = storage(t)
            if not t.requires_grad:
                return singleton_key(t, key)
            if criterion and t.ndim == 0 and t.device.type == "cpu":
                return (*key, _norm_attr(t))
            return key

        # Native Q4 keeps scalar properties in _py_scalars and chooses kernel
        # branches from Python flags. Neither is represented in state_dict().
        criterion = (id(q4), _forward_hook_key(q4), _global_hook_key(), tuple(scalars()),
                     tuple((k, _norm_attr(v)) for k, v in q4._py_scalars.items()),
                     buffers(_iter_named_members(q4, "_buffers")),
                     tuple((n, parameter_key(t, criterion=True)) for n, t in _iter_named_members(q4, "_parameters")))
        raw = _raw(self.student)
        qm = getattr(raw, "qm_refiner", None)
        refiner = None if qm is None else id(qm._compiled_call_impl)

        return (tuple((x.device, x.dtype, x.shape, x.stride()) if _is_tensor(x) else x for x in batch),
                self.hard_gt_only, self.unlabeled_kd_gate, self.absent_mask_kl_weight,
                self.distractor_compete_weight, self.teacher_window, self.teacher_mode,
                self._batch_chunks(batch.frames), self.use_fp8_staircase,
                self.gdn2_l5_soft_occ_freeze, self.qm_absent_null_sink,
                torch.cuda.current_stream().cuda_stream, self.checkpoint_large_blocks,
                criterion, refiner, comm_hooks,
                buffers(self.trainable.named_buffers(remove_duplicate=False)),
                buffers(self.writer_aux.named_buffers(remove_duplicate=False)),
                tuple((name, parameter_key(p))
                      for name, p in self.trainable.named_parameters(remove_duplicate=False)),
                modules)

    def _warmup_caches(self):
        for root in (self.trainable, self.teacher):
            for module in root.modules():
                for name, cache in vars(module).items():
                    if ("rope" in name or "cache" in name) and id(dict) in _mro_ids(cache):
                        yield cache, False
        yield self.q4._zero_distractor_cache, False
        for path, names in _POOL_CACHES.items():
            module = sys.modules.get(path)
            if module is not None:
                for name in names:
                    cache = getattr(module, name, None)
                    if isinstance(cache, dict):
                        yield cache, name in ("_SCRATCH_CACHE", "_GLUON_Q64_DESC_CACHE")

    @contextmanager
    def _student_pool(self, pool):
        if pool is None:
            yield
            return

        # A caller may have moved the native criterion again after installation.
        if self.q4._buf_aux_weight.device != self._device:
            self.q4.to(self._device)
        # Older replays can write to every scratch address. Rescan on exit
        # for lazy imports and LRU entries replaced under an existing key.
        previous = {id(cache): cache.copy() for cache, _ in self._warmup_caches()}
        try:
            with torch.cuda.use_mem_pool(pool):
                yield
        finally:
            for cache, discard in self._warmup_caches():
                old = previous.get(id(cache), {})
                for key, value in tuple(cache.items()):
                    if key in old and old[key] is value:
                        continue
                    if discard:
                        # Scratch is ephemeral and descriptors embed raw pointers.
                        del cache[key]
                    else:
                        cache[key] = torch.utils._pytree.tree_map_only(torch.Tensor, torch.clone, value)

    @staticmethod
    def _is_pure_cache_extension(previous, current):
        if len(previous) != len(current):
            return False
        for (mid, attrs, caches), (new_mid, new_attrs, new_caches) in zip(previous, current, strict=True):
            if mid != new_mid or attrs != new_attrs:
                return False
            tables = dict(new_caches)
            for name, items in caches:
                if name not in tables or not dict(items).items() <= dict(tables[name]).items():
                    return False
        return True

    def _refresh_warmup_keys(self, current=None):
        # A later resolution can add tables even after earlier captures.
        # Preserve the LRU order and never bless a changed or removed table.
        if current is None:
            current = self._module_signature()
            if current == self._training_key[-1]:
                return
        plans = OrderedDict()
        for key, pair in self._training_plans.items():
            if self._is_pure_cache_extension(key[-1], current):
                updated = (*key[:-1], current)
                if updated not in self._training_plans and updated not in plans:
                    key = updated
                    if pair is self._current:
                        self._training_key = key
            plans[key] = pair
        self._training_plans.clear()
        self._training_plans.update(plans)

    @contextmanager
    def _live_replay(self):
        previous = self._pool_live
        self._pool_live = True
        completed = False
        try:
            yield
            completed = True
        finally:
            # An interrupted pooled update may never reach _commit's reset.
            if not completed:
                self._reset_pending()
            self._pool_live = previous

    def _update(self, opt, batch, reference=None, *, key=None):
        if key is None:
            fields, chunks, error = self._try_batch_layout(_TrainBatchFields(*batch))
            if error and not isinstance(self.student, DDP):
                raise ValueError(error)
            key = None if error else self._training_signature(fields)
            if isinstance(self.student, DDP):
                self._vote_layout(self._device, fields.hard_only(self), key, chunks, layout_error=error)
            elif self._stale_rollouts(key):
                self._drop_graph()
            batch = _TrainBatch(*fields)
        self._select_graph(key)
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

    def _training_targets(self, batch):
        # Acquire the teacher before routing student allocations to the pool.
        # Only this call can attach a teacher to the selected training pair.
        if batch.hard_only(self):
            return ()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            x, p, objects, _ = batch.prepare(self)
            self._in_update = True
            try:
                return self._targets(x, p, objects)
            finally:
                self._in_update = False

    def _update_on_stream(self, opt, batch, reference):
        chunks = self._batch_chunks(getattr(batch, "frames", None))
        warmup = _ddp_warmup_steps(chunks) if isinstance(self.student, DDP) else _SINGLE_WARMUP
        if self._warm < warmup:
            with self._live_replay():
                if self._rollout_graph:
                    _ensure_warm_hyena_tables(self._current)
                    with _record_hyena_tables(self._current), _autograd_table_owner():
                        metrics = self._rollout_step(batch, opt, True, True, 1., warmup=True)
                    parity = None
                else:
                    out, norm, parity = _train_step(self, opt, batch, reference=reference, warmup=True)
                    if self._plan is None and not batch.hard_only(self):
                        raise ValueError("train_step requires a supported Soup7 shape")
                    metrics = _metrics(out, norm)
                self._current.warm += 1
                return metrics, parity
        if self._rollout_graph:
            self.zero_grad()
            if self._training_plan is None:
                _collect_rollout_filters(drain=self._used_g29_rollout)
                torch.cuda.empty_cache()
                self._current.training = _StaticRollout(self, batch)
                if self._training_key is not None:
                    self._refresh_warmup_keys()
                self.stats["train_captures"] += 1
            return self._training_plan.step(self, opt, batch), None
        self._current.training, values = _static_update(self, opt, batch)
        return values, None

    def trainable_parameters(self):
        """Yield each trainable student and writer parameter once."""
        return (p for p in self.trainable.parameters() if p.requires_grad)

    def _guard_ablation_load(self, raw, state, prefix, metadata, *args):
        _check_checkpoint_policy(raw, metadata)
        self._check_live_ddp_ablations()
        if metadata.get("assign_to_params_buffers"):
            raise ValueError("assign=True would replace parameters behind an active bridge")
        if tuple(k for k in _ABLATION_KEYS if prefix + k in state) != self._ablation_keys:
            raise ValueError("checkpoint ablation topology does not match active bridge")
        if self.qm_absent_null_sink:
            scale = g63b._sink_lr_scale(raw.qm_refiner, metadata)
            if self._explicit_sink_lr_scale is not None and scale != self._explicit_sink_lr_scale:
                raise ValueError("checkpoint sink lr_scale conflicts with explicit bridge override")
            if self._optimizer_sink_lr_scale is not None and scale != self._optimizer_sink_lr_scale:
                raise ValueError("changing sink lr_scale requires a fresh optimizer and bridge")

    def _write_student_metadata(self, state, prefix):
        raw = _raw(self.student)
        meta = state._metadata[prefix.rstrip(".")]
        if self._closed_policies is None:
            dustbin, rope = _student_policies(raw)
        else:
            dustbin, rope = copy.deepcopy(self._closed_policies)
            for key in _ABLATION_KEYS:
                state.pop(prefix + key, None)
            state.update((prefix + key, value) for key, value in self._closed_ablation.items())
        meta["g65_dustbin"] = dustbin
        if rope is None:
            meta.pop("g65_u1_rope", None)
        else:
            meta["g65_u1_rope"] = rope
        if _ABLATION_KEYS[0] in self._ablation_keys:
            meta["qm_absent_null_sink_lr_scale"] = (g63b._sink_lr_scale(raw.qm_refiner)
                                                   if self._closed_policies is None else self._closed_sink_lr_scale)
        else:
            meta.pop("qm_absent_null_sink_lr_scale", None)
        return dustbin, rope

    def _serialize_student(self, module, prefix):
        # Keep state_dict hooks and live policy traversal outside the lock.
        # Check both ends so even a complete commit during a hook is detected.
        raw = _raw(self.student)
        revision = _serialization_revision(raw)
        state = module.state_dict()
        policy = self._write_student_metadata(state, prefix)
        if revision != _serialization_revision(raw):
            raise RuntimeError("student policy changed during serialization")
        return state, policy

    def state_dict_with_aux(self):
        """Return a standard shallow state dict independent of the DDP wrappers."""
        return self._serialize_student(self.trainable, "student.")[0]

    def load_state_dict_with_aux(self, state_dict, *, strict=True):
        """Copy both sets of weights in place, preserving optimizer and DDP references."""
        return _load_with_policy(self.trainable, "student", state_dict, strict, caller=self)

    def make_optimizer(self, lr=1e-4, **kwargs):
        kwargs.setdefault("fused", self._is_rollout_mode or next(self.trainable.parameters()).is_cuda)
        if not (self.qm_absent_null_sink or self.gdn2_l5_soft_occ_freeze):
            return torch.optim.AdamW(self.trainable_parameters(), lr=lr, **kwargs)
        groups = build_g65_ablation_adamw_param_groups(self.trainable, lr=lr,
                                                       weight_decay=kwargs.get("weight_decay", 0.01))
        optimizer = torch.optim.AdamW(groups, lr=lr, **kwargs)
        if self.qm_absent_null_sink:
            self._optimizer_sink_lr_scale = g63b._sink_lr_scale(_raw(self.student).qm_refiner)
        return optimizer

    def _reset_pending(self):
        self._pending_manual = False
        self._pending_accum = False
        self._pending_hooks = False
        self._pending_diag_anchors = ()
        self._pending_metrics = None
        self._pending_veto = None
        self._pending_hard_only = True
        self._pending_occ_inactive = True

    def _track_heads(self, hard_only):
        # A KD microbatch or a nonzero Q4 occupancy term makes the entire
        # accumulated gradient real, even if later microbatches only anchor.
        self._pending_hooks |= self._has_user_hooks()
        self._pending_hard_only &= hard_only
        self._pending_occ_inactive &= hard_only and self._occ_inactive()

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

    def _commit(self, optimizer, metrics, norm, *, hard_only=False, manual=False):
        """Run after eager backward or replay, never inside a captured graph."""
        if hasattr(optimizer, "found_inf"):
            raise RuntimeError("optimizer already has an active AMP scaler")
        gated_ema = getattr(self.ema_callback, "step_if", None)
        if gated_ema is not None and not callable(gated_ema):
            raise TypeError("ema_callback must be callable or implement step_if")
        if self.ema_callback is not None and gated_ema is None and not callable(self.ema_callback):
            raise TypeError("ema_callback must be callable or implement step_if")
        self._record_veto(metrics, norm)
        bad_flag = self._pending_veto.to(torch.int32)
        if self._group is not None:
            dist.all_reduce(bad_flag, op=dist.ReduceOp.MAX, group=self._group)
        # Static replay has a single objective and no pending eager forwards.
        occ_inactive = (self._pending_occ_inactive if self._pending_metrics is not None
                        else hard_only and self._occ_inactive())
        diag_anchors = self._pending_diag_anchors
        check_gradients = (manual or self._pending_manual or self._pending_accum
                           or self._pending_hooks or self._has_user_hooks())
        self._reset_pending()

        def clear_anchor(params):
            if not check_gradients:
                for p in params:
                    p.grad = None
                return
            # Hooks, accumulation and manual losses can add real gradients to reducer anchors.
            for p in params:
                if p.grad is not None and not bool(p.grad.any()):
                    p.grad = None

        if hard_only:
            clear_anchor(self.writer_aux.parameters())
        if occ_inactive:
            clear_anchor(_raw(self.student).decoder.occ_head.parameters())
        if self._anchored_aux is not None:
            clear_anchor(self._anchored_aux.parameters())
        if diag_anchors:
            clear_anchor(diag_anchors)
        supports_device_found_inf = (
            (isinstance(optimizer, torch.optim.AdamW) and all(group["fused"] for group in optimizer.param_groups))
            or bool(getattr(optimizer, "_supports_device_found_inf", False))
        )
        if supports_device_found_inf and (self.ema_callback is None or gated_ema is not None):
            optimizer.found_inf = bad_flag.float()
            try:
                optimizer.step()
            finally:
                del optimizer.found_inf
            self.step_vetoed = bad_flag.bool()
            self.stats["vetoed_steps"] = self.stats["vetoed_steps"] + bad_flag.long()
            # Preserve accepted gradients for diagnostics. A rejected
            # update must not poison later accumulation, including NaNs.
            for parameter in self.trainable.parameters():
                if parameter.grad is not None:
                    parameter.grad.masked_fill_(self.step_vetoed, 0.)
            if gated_ema is not None:
                gated_ema(~self.step_vetoed)
            return
        # Arbitrary optimizers and zero-argument Python callbacks have no
        # device predicate. Keep their synchronous eager contract.
        self.step_vetoed = bool(bad_flag)
        if self.step_vetoed:
            # The optimizer may own only the student. Keep graph-owned buffers intact.
            self.trainable.zero_grad(set_to_none=True)
            self.stats["vetoed_steps"] += 1
        else:
            optimizer.step()
            if callable(self.ema_callback):
                self.ema_callback()
        if gated_ema is not None and not callable(self.ema_callback):
            gated_ema(torch.tensor(not self.step_vetoed, device=self._device, dtype=torch.bool))

    def finish_step(self, optimizer, max_norm=1.):
        """Return the pre-clip norm. Inspect step_vetoed before external EMA updates."""
        if self.accelerated:
            g63a._providers().g29.finalize_g29_qm_grads(_raw(self.student))
        norm = torch.nn.utils.clip_grad_norm_(self.trainable.parameters(), max_norm)
        self._commit(optimizer, norm if self._pending_metrics is None else self._pending_metrics, norm,
                     hard_only=self._pending_metrics is not None and self._pending_hard_only, manual=True)
        return norm

    def export_clean_student(self, *, bare=None):
        raw = _raw(self.student)
        state, (policy, u1_policy) = self._serialize_student(raw, "")
        if bare is raw:
            raise ValueError("bare student must be independent of the training lease")
        if bare is not None and g63b._dustbin_policy(bare) != policy:
            raise ValueError("bare student dustbin policy mismatch")
        if bare is not None and g63b._u1_rope_policy(bare) != u1_policy:
            raise ValueError("bare student u1_rope policy mismatch")
        if bare is None:
            bare = type(raw)(copy.deepcopy(raw.config))
            if hasattr(raw, "qm_refiner"):
                from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as qm
                qm.patch_walnut_h4k4_query_mask_k2(bare, copy.deepcopy(raw.qm_refiner.cfg),
                                                  strict_pattern=False, iter1_aux=False)
            bare.to(next(raw.parameters()).device)
        _checkpoint_hooks(bare)
        bare.load_state_dict(state, strict=True)
        if g63b._dustbin_policy(bare) != policy:
            raise RuntimeError("export changed dustbin policy")
        g63b._check_u1_rope(bare, u1_policy)
        return bare.eval()


_ABLATION_KEYS = ("qm_refiner.absent_null_sink", "blocks.5.mixer.occ_freeze_scale",
                  "blocks.5.mixer.occ_freeze_bias")


def _save_dustbin(raw, state, prefix, metadata):
    # PyTorch persists local metadata even in a weights-only state dict.
    # Keep the strict native tensor keys unchanged.
    metadata["g65_dustbin"] = g63b._dustbin_policy(raw)
    if prefix + _ABLATION_KEYS[0] in state:
        metadata["qm_absent_null_sink_lr_scale"] = g63b._sink_lr_scale(raw.qm_refiner)


def _save_u1_rope(raw, state, prefix, metadata):
    if (policy := g63b._u1_rope_policy(raw)) is not None:
        metadata["g65_u1_rope"] = policy


def _preflight_policies(raw, metadata):
    dustbin = rope = None
    if "g65_dustbin" in metadata:
        dustbin = g63b._validated_dustbin(metadata["g65_dustbin"])
        names = {name for name, mod in raw.named_modules() if hasattr(mod, "scale_norm_dustbin")}
        if dustbin.get("overrides", {}).keys() - names:
            raise ValueError("unknown dustbin override")
    if "g65_u1_rope" in metadata:
        rope = g63b._validated_u1_rope(metadata["g65_u1_rope"])
        mixers = dict(g63b._rope_mixers(raw))
        overrides = rope.get("overrides", {})
        if overrides.keys() - mixers.keys():
            raise ValueError("unknown u1_rope override")
        if len(overrides) == len(mixers):
            raise ValueError("no mixer uses the u1_rope base settings")
    return dustbin, rope


def _check_checkpoint_policy(raw, metadata, *, new_owner=False):
    dustbin, rope = _preflight_policies(raw, metadata)
    lease = _POLICY_LEASES.get(id(raw))
    if lease is not None and (len(lease.owners) > 1 or new_owner):
        current_dustbin, current_rope = lease.effective_policy
        if ((dustbin is not None and dustbin != current_dustbin)
                or (rope is not None and rope != current_rope)):
            raise RuntimeError("cannot change student policy via checkpoint load while overlapping G65 bridges are active")
        if lease.config.sink and g63b._sink_lr_scale(raw.qm_refiner, metadata) != lease.sink_lr_scale:
            raise RuntimeError("cannot change sink lr_scale while overlapping G65 bridges are active")
    return dustbin, rope


def _serialization_revision(raw):
    with _POLICY_LOCK:
        pending = _PENDING_LOADS.get(id(raw))
        if pending is not None and pending.mutating:
            raise RuntimeError("cannot serialize student while policy commit/rollback is in progress")
        lease = _POLICY_LEASES.get(id(raw))
        return lease, lease.policy_revision if lease is not None else None


class _PendingLoad:
    """One writer per student. Other threads can still serialize or close."""

    def __init__(self, raw, caller):
        self.thread = threading.get_ident()
        self.lease = _POLICY_LEASES.get(id(raw))
        self.owners = frozenset(self.lease.owners) if self.lease is not None else frozenset()
        self.caller = caller
        self.undo = ExitStack()
        self.mutating = False
        self.commit = None
        self.check_owner(raw)

    def begin_mutation(self, raw, *, rollback=False):
        # Called under _POLICY_LOCK. Keep the reservation through undo.close().
        if not self.mutating:
            _wait_for_transition(raw)
        if not rollback:
            self.check_owner(raw)
        if self.lease is not None:
            self.lease.policy_revision += 1
        self.mutating = True

    def check_owner(self, raw):
        if _POLICY_LEASES.get(id(raw)) is not self.lease:
            raise RuntimeError("G65 student lease changed during checkpoint load")
        if self.caller is not None:
            if not self.caller.active or self.lease is None or self.caller not in self.lease.owners:
                raise RuntimeError("checkpoint load requires an active G65 student lease owner")
        elif self.lease is not None and not any(owner.active for owner in self.lease.owners):
            raise RuntimeError("G65 student lease closed during checkpoint load")


def _load_with_policy(module, root, state_dict, strict, assign=False, *, caller=None, verify=None):
    raw = module.get_submodule(root)
    metadata = getattr(state_dict, "_metadata", {}).get(root, {})
    with _POLICY_LOCK:
        _wait_for_transition(raw)
        if id(raw) in _PENDING_LOADS:
            raise RuntimeError("G65 student checkpoint load already in progress")
        pending = _PendingLoad(raw, caller)
        _PENDING_LOADS[id(raw)] = pending
    try:
        if caller is not None:
            caller._guard_ablation_load(raw, state_dict, "student.", metadata)
            with caller._lease._lock, _POLICY_LOCK:
                pending.check_owner(raw)
            caller._drop_graph()
        elif len(pending.owners) > 1:
            _check_checkpoint_policy(raw, metadata)
        # Only the public root knows whether every sibling loaded successfully.
        result = type(module).load_state_dict(module, state_dict, strict=strict, assign=assign)
        with _POLICY_LOCK:
            pending.begin_mutation(raw)
            if pending.commit is None:
                raise RuntimeError("G65 student checkpoint pre-hook did not run")
            lease = pending.lease
            joined = lease is not None and not lease.owners.issubset(pending.owners)
        _check_checkpoint_policy(raw, pending.metadata, new_owner=joined)
        pending.commit()
        if verify is not None:
            verify()
        if lease is not None and len(lease.owners) == 1:
            policy = _student_policies(raw)
            scale = g63b._sink_lr_scale(raw.qm_refiner) if lease.config.sink else lease.sink_lr_scale
            _save_attribute(pending.undo, lease, "effective_policy")
            _save_attribute(pending.undo, lease, "sink_lr_scale")
            lease.effective_policy, lease.sink_lr_scale = policy, scale
    except BaseException:
        with _POLICY_LOCK:
            pending.begin_mutation(raw, rollback=True)
        pending.undo.close()
        raise
    finally:
        with _POLICY_LOCK:
            del _PENDING_LOADS[id(raw)]
    pending.undo.pop_all()
    return result


class _TransactionalLoadStateDict:
    # A dynamically bound method unpickles by looking up its function name
    # on the model class. This callable instead round-trips the module reference.
    def __init__(self, module, root, *, caller=None):
        self.module = module
        self.root = root
        self.caller = caller

    def guard_trainable(self, *_):
        caller = self.caller
        if caller is None or not caller.active:
            raise RuntimeError("cannot load state_dict through closed G65 bridge trainable root")

    def retire(self):
        # Invalidate saved references to the callable as well as the module entry.
        self.module = None
        self.caller = None

    def __call__(self, state_dict, strict=True, assign=False):
        caller, module = self.caller, self.module
        if module is None:
            raise RuntimeError("cannot load state_dict through closed G65 bridge trainable root")
        return _load_with_policy(module, self.root, state_dict, strict, assign, caller=caller)


def _wrap_student_load(module, stack, root=""):
    if not isinstance(module.load_state_dict, _TransactionalLoadStateDict):
        stack.enter_context(patch.object(module, "load_state_dict", _TransactionalLoadStateDict(module, root)))


def _check_nested_policy(raw, state, prefix, metadata):
    # Child hooks always see strict=True, even when the outer caller passed False.
    # Leave ordinary key and shape diagnostics entirely to the native loader.
    dustbin, rope = _preflight_policies(raw, metadata)
    live = _registered_ablations(raw)
    sink = live["qm_absent_null_sink"]
    freeze = live["gdn2_l5_soft_occ_freeze"]
    if ((dustbin is not None and dustbin != g63b._dustbin_policy(raw))
            or (rope is not None and rope != g63b._u1_rope_policy(raw))
            or any(prefix + key in state and not registered
                   for key, registered in zip(_ABLATION_KEYS, (sink, freeze, freeze), strict=True))
            or ("qm_absent_null_sink_lr_scale" in metadata and (
                not sink or g63b._sink_lr_scale(raw.qm_refiner, metadata) != g63b._sink_lr_scale(raw.qm_refiner)))):
        raise RuntimeError("policy- or ablation-changing load requires calling load_state_dict "
                           "on the student or active G65 bridge directly")


def _restore_ablation(raw, state, prefix, metadata=None, strict=False, *args):
    metadata = {} if metadata is None else metadata
    with _POLICY_LOCK:
        pending = _PENDING_LOADS.get(id(raw))
        if pending is not None:
            if pending.thread != threading.get_ident() or pending.commit is not None or pending.mutating:
                raise RuntimeError("G65 student checkpoint load already in progress")
            pending.begin_mutation(raw)
    if pending is None:
        _check_nested_policy(raw, state, prefix, metadata)
        with _POLICY_LOCK:
            lease = _POLICY_LEASES.get(id(raw))
            owners = tuple(lease.owners) if lease is not None else ()
        for owner in owners:
            owner._guard_ablation_load(raw, state, prefix, metadata)
        _validate_student_state(raw, state, prefix, metadata)
        return

    dustbin, rope = _check_checkpoint_policy(raw, metadata)
    tensors, scale = _validate_student_state(raw, state, prefix, metadata)
    _save_ablation_parameters(pending.undo, raw, metadata.get("assign_to_params_buffers", False))
    # A provisional registration must stay reserved until commit or rollback.
    # With no new slots, owners may still join or leave during native copying.
    promoted = False
    for key, source in tensors.items():
        path, attr = key.rsplit(".", 1)
        owner = raw.get_submodule(path)
        if owner._parameters.get(attr) is None:
            promoted = True
            if key == _ABLATION_KEYS[0]:
                _save_attribute(pending.undo, owner, "_g65_absent_null_sink_lr_scale")
            pending.undo.callback(_restore_slots, owner, _ablation_slots(owner, (attr,)))
            device = (owner.base_queries if key == _ABLATION_KEYS[0] else owner.d_skip).device
            if attr in owner._buffers:
                delattr(owner, attr)
            owner.register_parameter(attr, torch.nn.Parameter(torch.empty_like(source, device=device)))
    # Recheck exactly the validated values even if a later hook edits metadata.
    pending.metadata = {}
    if dustbin is not None:
        pending.metadata["g65_dustbin"] = dustbin
    if rope is not None:
        pending.metadata["g65_u1_rope"] = rope
    if _ABLATION_KEYS[0] in tensors:
        pending.metadata["qm_absent_null_sink_lr_scale"] = scale
    pending.commit = partial(_restore_student_state, raw, tensors, scale, dustbin, rope, pending.undo)
    with _POLICY_LOCK:
        pending.mutating = promoted


@torch.no_grad()
def _restore_ablation_parameter(param, saved):
    with torch._C.DisableTorchFunction():
        param.copy_(saved)


def _save_ablation_parameters(undo, raw, assign):
    # Native copying happens after this pre-hook, before final verification.
    qm, _, mixer = g63b._ablation_parts(raw)
    for module, names in ((qm, ("absent_null_sink",)), (mixer, _FREEZE_NAMES)):
        if module is None:
            continue
        for name in names:
            param = module._parameters.get(name)
            if param is not None:
                undo.callback(_restore_ablation_parameter, param, param.detach().clone())
                if assign:
                    undo.callback(module._parameters.__setitem__, name, param)


def _registered_ablations(raw):
    qm, _, mixer = g63b._ablation_parts(raw)
    sink = qm is not None and isinstance(qm._parameters.get("absent_null_sink"), torch.nn.Parameter)
    freeze = [mixer is not None and isinstance(mixer._parameters.get(key), torch.nn.Parameter)
              for key in _FREEZE_NAMES]
    if any(freeze) != all(freeze):
        raise ValueError("incomplete registered occ_freeze parameters")
    return dict(qm_absent_null_sink=sink, gdn2_l5_soft_occ_freeze=all(freeze))


def _validate_student_state(raw, state, prefix, metadata):
    # Validate every prospective registration before changing flags or slots.
    tensors = {k: state[prefix + k] for k in _ABLATION_KEYS if prefix + k in state}
    sink = _ABLATION_KEYS[0] in tensors
    freeze = _ABLATION_KEYS[1] in tensors
    qm = getattr(raw, "qm_refiner", None)
    live = _registered_ablations(raw)
    lease = _POLICY_LEASES.get(id(raw))
    required = (dict(qm_absent_null_sink=lease.config.sink, gdn2_l5_soft_occ_freeze=lease.config.freeze)
                if lease is not None else getattr(raw, "_g65_ablations", None))
    if required is not None and live != required:
        raise ValueError("registered ablation topology differs from student policy")
    scale = g63b._sink_lr_scale(qm, metadata) if sink else 1.
    if not sink and not live["qm_absent_null_sink"] and "qm_absent_null_sink_lr_scale" in metadata:
        raise ValueError("qm_absent_null_sink_lr_scale requires a sink tensor")
    if live["gdn2_l5_soft_occ_freeze"]:
        # A partial checkpoint may update either member of an existing pair.
        for key, source in tensors.items():
            g63b._validate_ablation_value(source, key, qm.d_q if sink else 256)
    else:
        g63b._validate_ablation_state(tensors, qm.d_q if sink else 256)
    _validate_live_ablations(raw, freeze or live["gdn2_l5_soft_occ_freeze"], sink or live["qm_absent_null_sink"], 0.)
    for key, source in tensors.items():
        path, attr = key.rsplit(".", 1)
        owner = raw.get_submodule(path)
        current = getattr(owner, attr, None)
        if current is not None and (current.shape != source.shape or current.dtype != source.dtype):
            raise ValueError(f"checkpoint shape or dtype differs from registered {key}")
        if metadata and metadata.get("assign_to_params_buffers"):
            device = (qm.base_queries if sink and owner is qm else owner.d_skip).device
            if source.device != device:
                raise ValueError(f"checkpoint device differs from registered {key}")
    return tensors, scale


def _restore_student_state(raw, tensors, scale, dustbin, rope, undo):
    # Record changes in application order on the provisional slots' stack.
    # A late checkpoint identity failure must also undo the runtime methods.
    _save_policy_undo(undo, raw, dustbin=dustbin is not None, rope=rope is not None)
    if dustbin is not None:
        g63b._restore_dustbin(raw, dustbin)
    if rope is not None:
        g63b._restore_u1_rope(raw, rope)
        _canonicalize_student_rope(raw)
    if not tensors:
        return
    qm, block, mixer = g63b._ablation_parts(raw)
    if _ABLATION_KEYS[0] in tensors:
        _save_sink_scale(undo, qm)
        for name in ("_no_weight_decay", "_g65_ablation_param"):
            _save_attribute(undo, qm.absent_null_sink, name)
        if "_cross_attn" not in vars(qm):
            _save_attribute(undo, qm, "_cross_attn")
            _save_attribute(undo, qm, "__getstate__")
            _install_sink(raw, lr_scale=scale)
        else:
            _register_sink(raw, lr_scale=scale)
    if _ABLATION_KEYS[1] in tensors and id(raw) not in _POLICY_LEASES:
        for key in _FREEZE_NAMES:
            for name in ("_no_weight_decay", "_g65_ablation_param"):
                _save_attribute(undo, getattr(mixer, key), name)
        for name in ("_gdn2_accepts_occ_freeze", "_gdn2_qkv_accepts_occ_freeze"):
            _save_attribute(undo, block, name)
        for name in ("forward", "__getstate__"):
            _save_attribute(undo, raw.mid_corr_block, name)
        _save_attribute(undo, mixer, "use_occ_freeze")
        _soft_freeze(raw)
    # Non-strict loads may omit an entire ablation without removing its parameters.
    _save_attribute(undo, raw, "_g65_ablations")
    raw._g65_ablations = _registered_ablations(raw)


def _retag_ablations(raw, incompatible_keys):
    with _POLICY_LOCK:
        if id(raw) in _PENDING_LOADS:
            # The commit retags the final parameters, including assign=True replacements.
            return
    # assign=True replaces the Parameter objects after the pre-hook runs.
    qm, _, mixer = g63b._ablation_parts(raw)
    if isinstance(getattr(qm, "absent_null_sink", None), torch.nn.Parameter):
        g63b._tag_sink(qm, g63b._sink_lr_scale(qm))
    for key in _FREEZE_NAMES:
        param = getattr(mixer, key, None)
        if isinstance(param, torch.nn.Parameter):
            param._g65_ablation_param = param._no_weight_decay = True


def _checkpoint_hooks(raw, stack=None):
    """Use the same checkpoint contract for native, external and exported students."""
    with ExitStack() as local:
        _wrap_student_load(raw, local)
        if _save_dustbin not in raw._state_dict_hooks.values():
            local.enter_context(raw.register_state_dict_post_hook(_save_dustbin))
        if _save_u1_rope not in raw._state_dict_hooks.values():
            local.enter_context(raw.register_state_dict_post_hook(_save_u1_rope))
        if not any(getattr(h, "hook", h) is _restore_ablation for h in raw._load_state_dict_pre_hooks.values()):
            local.enter_context(raw.register_load_state_dict_pre_hook(_restore_ablation))
        if _retag_ablations not in raw._load_state_dict_post_hooks.values():
            local.enter_context(raw.register_load_state_dict_post_hook(_retag_ablations))
        installed = local.pop_all()
        if stack is not None:
            stack.enter_context(installed)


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
    _checkpoint_hooks(raw)
    return raw.train()


def install_g65_stage3_train_accel(teacher, student, *, teacher_mode="bf16_exact",
                                  teacher_hflip_tta: bool = False,
                                  use_fp8_staircase: bool = False, rollout_chunks: _RolloutChunks = 1,
                                  gdn2_l5_soft_occ_freeze: bool | None = None, qm_absent_null_sink: bool | None = None,
                                  gdn2_l5_occ_freeze_init_bias: float | None = None,
                                  qm_absent_null_sink_lr_scale: float | None = None,
                                  u1_ref_hw: tuple[int, int] | None = None, scale_norm_dustbin: bool | None = None,
                                  dustbin_ref_tokens: int | None = None,
                                  max_graph_shapes: int = 2, ddp_runtime_logging_sample_rate: int = 100,
                                  absent_mask_kl_weight: float = 0.0, distractor_compete_weight: float = 0.0,
                                  q4_occ_weight: float | None = None, q4_empty_max_logit_weight: float | None = None,
                                  q4_joint_empty_weight: float | None = None,
                                  q4_occ_pos_weight: float | None = None, q4_empty_topk_pixels: int | None = None,
                                  **options):
    with _POLICY_LOCK:
        _check_lease_transition(_raw(student))
    return Stage3TrainAccelBridge(teacher, student, teacher_mode=teacher_mode, rollout_chunks=rollout_chunks,
                                  teacher_hflip_tta=teacher_hflip_tta,
                                  u1_ref_hw=u1_ref_hw, scale_norm_dustbin=scale_norm_dustbin,
                                  dustbin_ref_tokens=dustbin_ref_tokens,
                                  gdn2_l5_soft_occ_freeze=gdn2_l5_soft_occ_freeze,
                                  gdn2_l5_occ_freeze_init_bias=gdn2_l5_occ_freeze_init_bias,
                                  qm_absent_null_sink_lr_scale=qm_absent_null_sink_lr_scale,
                                  qm_absent_null_sink=qm_absent_null_sink,
                                  ddp_runtime_logging_sample_rate=ddp_runtime_logging_sample_rate,
                                  max_graph_shapes=max_graph_shapes, absent_mask_kl_weight=absent_mask_kl_weight,
                                  distractor_compete_weight=distractor_compete_weight,
                                  q4_occ_weight=q4_occ_weight, q4_empty_max_logit_weight=q4_empty_max_logit_weight,
                                  q4_joint_empty_weight=q4_joint_empty_weight, q4_occ_pos_weight=q4_occ_pos_weight,
                                  q4_empty_topk_pixels=q4_empty_topk_pixels,
                                  use_fp8_staircase=use_fp8_staircase, **options)


class _TeacherInitRNG(torch.utils._python_dispatch.TorchDispatchMode):
    """Keep CPU initialization local to this thread without restoring global RNG."""

    def __init__(self):
        super().__init__()
        self.generator = torch.Generator(device="cpu")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if torch.Tag.nondeterministic_seeded in func.tags and kwargs.get("generator") is None:
            # The pinned constructor uses randn for token embeddings and
            # in-place normal/uniform for weights. Fail closed on new draws.
            aten = torch.ops.aten
            if func is aten.randn.default:
                func = aten.randn.generator
            elif func is aten.rand.default:
                func = aten.rand.generator
            elif func not in (aten.normal_.default, aten.uniform_.default):
                raise RuntimeError(f"unsupported teacher initialization RNG operation {func}")
            kwargs = dict(kwargs, generator=self.generator)
        return func(*args, **kwargs)


def _load_frozen_teacher(checkpoint, device, *, allow_live_repo):
    """Retain G62 lineage checks and match the complete banked model schema."""
    g62.verify_pr2i_stage3_hashes(allow_live_repo=allow_live_repo)
    from second_opt.vos import models, self_kd
    from second_opt.vos.object_bank_v1 import normalize_objbank_mode

    self_kd.validate_cleanroom_teacher_source(checkpoint)
    path = Path(checkpoint).expanduser()
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(ckpt, Mapping):
        raise ValueError("expected a Soup7 checkpoint mapping")
    self_kd.validate_cleanroom_teacher_source(path, ckpt)
    cfg = ckpt.get("model_config")
    if not isinstance(cfg, Mapping) or not ckpt.get("model_preset"):
        raise ValueError("Soup7 requires model_config and model_preset")
    mode = normalize_objbank_mode(cfg.get("objbank_mode", "none"))
    if mode == "none" and cfg.get("objbank_mode", "none") != "none":
        raise ValueError("expected a non-causal, bank-free Soup7")
    if cfg.get("causal_temporal") or mode not in _SUPPORTED_TEACHER_OBJBANK_MODES:
        raise ValueError("expected a non-causal presence or CompIC2 teacher")
    for key, expected in (("rgb_norm", g62.RGB_NORM), ("router_rev", g62.ROUTER_REV)):
        if ckpt.get(key) != expected:
            raise ValueError(f"expected {key}={expected!r}, got {ckpt.get(key)!r}")
    state = (g59._soup_state(ckpt) if mode == "none" else
             next((ckpt[k] for k in ("ema_state_dict", "model_state_dict", "model", "state_dict")
                   if k in ckpt), None))
    if not isinstance(state, Mapping) or not all(isinstance(x, torch.Tensor) for x in state.values()):
        raise ValueError("expected a Soup7 tensor state dict")
    state = self_kd._strip_state_dict_prefixes(state)
    opts = {k: v for k, v in cfg.items()
            if k in models.VOSModelConfig.__dataclass_fields__ and k != "preset_name"}
    for key in ("layer_pattern", "gmoe_layer_indices"):
        if opts.get(key) is not None:
            opts[key] = tuple(opts[key])
    cuda = torch.device(device).type == "cuda"
    opts.update(objbank_mode=mode, hyena_backend="triton" if cuda else "pytorch", grad_checkpoint=False,
                use_fp8_sdpa=cuda and cfg.get("use_fp8_sdpa", False))
    # Construct on CPU so non-persistent RoPE, Hyena and decoder buffers
    # receive their native values even though strict loading omits them.
    with _TeacherInitRNG():
        teacher = models.build_vos_model(ckpt["model_preset"], **opts)
    if mode == "none" and len(state) != 366:
        raise ValueError("Soup7 must match all 366 PR-2I model keys exactly")
    if state.keys() != teacher.state_dict().keys():
        raise ValueError("Soup7 must match all model keys exactly")
    # A checkpoint's training-time FP8 preference cannot opt an unsupported
    # trunk into FP8 evaluation. Runtime dispatch revalidates the live model.
    if opts["use_fp8_sdpa"] and not _teacher_engines_eligible(teacher):
        from second_opt.vos.attention_3d import set_fp8_sdpa_enabled

        set_fp8_sdpa_enabled(teacher, False)
    teacher.load_state_dict(state, strict=True)
    return teacher.to(device).eval().requires_grad_(False)


def build_g65_stage3_train_accel_bridge(teacher=None, student=None, *, checkpoint=None, device=None,
                                       size=512, teacher_mode="bf16_exact", use_fp8_staircase: bool = False,
                                       teacher_hflip_tta: bool = False,
                                       allow_live_repo=True, rollout_chunks: _RolloutChunks = 1, distractor_compete_weight: float = 0.0,
                                       gdn2_l5_soft_occ_freeze: bool | None = None, qm_absent_null_sink: bool | None = None,
                                       gdn2_l5_occ_freeze_init_bias: float | None = None,
                                       qm_absent_null_sink_lr_scale: float | None = None,
                                       u1_ref_hw: tuple[int, int] | None = None, scale_norm_dustbin: bool | None = None,
                                       dustbin_ref_tokens: int | None = None,
                                       **options):
    rollout_chunks = _normalize_rollout_chunks(rollout_chunks)
    if (teacher is None) == (checkpoint is None):
        raise ValueError("provide exactly one teacher or checkpoint")
    if teacher is None:
        if device is None:
            device = "cpu" if student is None else next(student.parameters()).device
        teacher = _load_frozen_teacher(checkpoint, device, allow_live_repo=allow_live_repo)
    if student is None:
        _verify(allow_live_repo)
        student = _student(next(teacher.parameters()).device, size)
    return install_g65_stage3_train_accel(teacher, student, teacher_mode=teacher_mode,
                                          teacher_hflip_tta=teacher_hflip_tta,
                                          u1_ref_hw=u1_ref_hw, scale_norm_dustbin=scale_norm_dustbin,
                                          dustbin_ref_tokens=dustbin_ref_tokens,
                                          rollout_chunks=rollout_chunks, gdn2_l5_soft_occ_freeze=gdn2_l5_soft_occ_freeze,
                                          gdn2_l5_occ_freeze_init_bias=gdn2_l5_occ_freeze_init_bias,
                                          qm_absent_null_sink_lr_scale=qm_absent_null_sink_lr_scale,
                                          qm_absent_null_sink=qm_absent_null_sink, use_fp8_staircase=use_fp8_staircase,
                                          distractor_compete_weight=distractor_compete_weight,
                                          allow_live_repo=allow_live_repo, **options)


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
        prefix = bridge._prefix

        def timed_prefix(x, *args):
            self.split(f"teacher_t{x.shape[1]}_fwd")
            return prefix(x, *args)

        with ExitStack() as stack:
            stack.enter_context(patch.object(bridge, "_prefix", timed_prefix))
            stack.enter_context(bridge.q4.register_forward_pre_hook(_ProfileHook(self, "q4_loss")))
            stack.enter_context(bridge.student.register_forward_pre_hook(_ProfileHook(self, "student_fwd")))
            stack.enter_context(bridge.student.register_forward_hook(_ProfileHook(self, "loss_setup")))
            stack.enter_context(bridge.writer_aux.register_forward_pre_hook(_ProfileHook(self, "g54_writer_aux")))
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


def _rollout_grad_layout(stack, raw):
    # cuDNN can assign an arbitrary stride to a singleton axis (notably
    # depthwise convolutions). Only correct metadata, never change values.
    def match(grad, *, stride):
        if grad.stride() != stride and all(n == 1 or want == got for n, want, got in
                                           zip(grad.shape, stride, grad.stride(), strict=True)):
            return grad.as_strided(grad.shape, stride)
        return grad

    for p in raw.parameters():
        if p.requires_grad and 1 in p.shape:
            stack.enter_context(p.register_hook(partial(match, stride=p.stride())))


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
        state = checkpoint.get("model_state_dict", checkpoint)
        policy = g63b._checkpoint_dustbin(checkpoint, state)
        u1_policy = g63b._checkpoint_u1_rope(checkpoint, state)
        config = checkpoint.get("model_config") or {}
        if policy is None and ("scale_norm_dustbin" in config or "dustbin_ref_tokens" in config):
            policy = g63b._dustbin_settings(config.get("scale_norm_dustbin", False),
                                            config.get("dustbin_ref_tokens", 1024))
        # Route external declarations through the same pre-hook as embedded
        # metadata, without modifying the caller's state or loading twice.
        metadata = dict(getattr(state, "_metadata", {}))
        root = metadata[""] = dict(metadata.get("", {}))
        if policy is not None:
            root["g65_dustbin"] = policy
        if u1_policy is not None:
            root["g65_u1_rope"] = u1_policy
        _preflight_policies(raw, root)
        state = OrderedDict(state)
        state._metadata = metadata

        def verify():
            g63b._check_u1_rope(raw, u1_policy)
            g63b._check_dustbin(raw, policy)
            after = path.stat()
            if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
                raise RuntimeError("student_ckpt changed while loading")

        with ExitStack() as hooks:
            _checkpoint_hooks(raw, hooks)
            _load_with_policy(raw, "", state, strict=True, verify=verify)
            hooks.pop_all()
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
            restored = getattr(student, "_g65_ablations", {})

            def enabled(key):
                value = options.get(key)
                return restored.get(key, False) if value is None else value

            bias = options.get("gdn2_l5_occ_freeze_init_bias")
            scale = options.get("qm_absent_null_sink_lr_scale")
            raw = prepare_g65_student_for_ddp(
                student,
                gdn2_l5_soft_occ_freeze=enabled("gdn2_l5_soft_occ_freeze"),
                qm_absent_null_sink=enabled("qm_absent_null_sink"),
                gdn2_l5_occ_freeze_init_bias=bias,
                qm_absent_null_sink_lr_scale=scale)
            student = DDP(raw, device_ids=[device.index], bucket_cap_mb=25, static_graph=True)
        return build_g65_stage3_train_accel_bridge(teacher, student, size=size, teacher_mode=mode, **options)


def _backward(bridge, out, loss_scale=1.):
    # Both eager training and static graph capture use this backward path.
    with bridge._count_stairs() if isinstance(bridge, Stage3TrainAccelBridge) else nullcontext():
        (out.loss if loss_scale == 1. else out.loss * loss_scale).backward()
        if out.loss.is_cuda and (not isinstance(bridge, Stage3TrainAccelBridge) or bridge.accelerated):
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
                step_optimizer=True, loss_scale=1., warmup=False, layout_checked=False):
    frames, prompt, truth = batch[:3]
    options = batch.options() if isinstance(batch, _TrainBatch) else {}
    if profile:
        profile.split("prepare")
    g65 = isinstance(bridge, Stage3TrainAccelBridge)
    if g65 and not warmup and not layout_checked and isinstance(bridge.student, DDP):
        # Direct eager reference calls (including G67 Stage3View) bypass train_step.
        fields, chunks, error = bridge._try_batch_layout(_TrainBatchFields(frames, prompt, truth, **options))
        bridge._vote_layout(bridge._device, fields.hard_only(bridge), chunks=chunks, layout_error=error)
        batch = _TrainBatch(*fields)
        frames, prompt, truth = batch[:3]
        options = batch.options()
    if zero_grad:
        if g65:
            bridge.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)
    elif g65:
        bridge._pending_accum = True
    if g65 and not step_optimizer:
        bridge._pending_accum = True
    # Keep the benchmark's G62 model stack, but compare gradients under
    # the same v5 objective. The legacy full-frame KL has different gradients.
    forward = bridge._forward if g65 else partial(_benchmark_objective, bridge)
    pool = bridge._shared_pool() if warmup else None
    if warmup:
        options["targets"] = bridge._training_targets(batch)
    with (bridge._publish_pooled_grads() if warmup else nullcontext(),
          bridge._student_pool(pool) if warmup else nullcontext()):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=frames.is_cuda, cache_enabled=False):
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
    if warmup and bridge._training_key is not None:
        bridge._refresh_warmup_keys()
    # AdamW lazily creates persistent optimizer state on its first step.
    if step_optimizer:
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
            stats["vetoed_steps"] = int(stats.get("vetoed_steps", 0))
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
    delta = (expected - flat).abs().amax()
    # All ranks must reject together before the next gather, even if only
    # one replica differs or contains nonfinite parameters.
    delta = torch.nan_to_num(delta, nan=math.inf, posinf=math.inf)
    dist.all_reduce(delta, op=dist.ReduceOp.MAX)
    delta = delta.item()
    if not math.isfinite(delta) or delta != 0.:
        raise RuntimeError(f"DDP replicas diverged by {delta}")
    return delta


def _grad_sync_max_abs(raw):
    """Check presence before reducing values so all ranks take the same collectives."""
    params = list(raw.parameters())
    present = torch.tensor([p.grad is not None for p in params], device=params[0].device, dtype=torch.int32)
    minimum = present.clone()
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
    if not torch.equal(present, minimum):
        raise RuntimeError("DDP gradient presence differs across ranks")
    grads = [p.grad.detach().reshape(-1) for p in params if p.grad is not None]
    if not grads:
        raise RuntimeError("DDP rollout has no gradients to certify")
    high = torch.cat(grads)
    # A rank-local NaN may disappear in a MIN/MAX reduction. Convert it to
    # infinity so either the spread or the subtraction is always nonfinite.
    high.nan_to_num_(nan=math.inf, posinf=math.inf, neginf=-math.inf)
    low = high.clone()
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    dist.all_reduce(low, op=dist.ReduceOp.MIN)
    delta = high.sub_(low).abs_().amax().item()
    if not math.isfinite(delta) or delta != 0.:
        raise RuntimeError(f"DDP gradients diverged by {delta}")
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


def _check_occ_dispatch(model):
    _, block, mixer = g63b._ablation_parts(model)
    freeze = getattr(mixer, "use_occ_freeze", False)
    if (freeze and "occ_logit" in inspect.signature(mixer._forward_from_qkv).parameters
            and getattr(block, "_gdn2_qkv_accepts_occ_freeze", False) is not True):
        raise RuntimeError("invalid ablations: inactive occupancy QKV dispatch")
    return freeze


@torch.no_grad()
def _certify_student_export(reference, clean, frames, prompt, work):
    # Only the soft-freeze midpoint needs a single-object streaming probe.
    # Always compare the full native outputs, including multi-object logits.
    _check_occ_dispatch(reference)
    freeze = _check_occ_dispatch(clean)
    certify = g62._bind(g63b._certify_export, _WORK=work)
    multi = prompt.ndim == 4 and prompt.size(1) > 1
    report = certify(reference, clean, frames, prompt[:, :1] if multi and freeze else prompt)
    with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=frames.is_cuda):
        expected = reference(frames, prompt, return_aux=False)
        actual = clean(frames, prompt, return_aux=False)
    if expected.keys() != actual.keys():
        raise RuntimeError("native export changed output keys")
    for key, value in expected.items():
        if torch.is_tensor(value) != torch.is_tensor(actual[key]):
            raise RuntimeError(f"native export changed type of {key}")
        if torch.is_tensor(value) and (not value.isfinite().all() or not actual[key].isfinite().all()
                                       or not g63b._bitwise(value, actual[key])):
            raise RuntimeError(f"native export changed {key}")
    return report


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
                if change:
                    # All ranks enter this explicit geometry boundary even
                    # though only rank one changes its local batch size.
                    bridge.retire_ddp_graph()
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
                      metrics=rows, engines={k: int(v) for k, v in bridge.stats.items()}, mode=mode, gpu_index=1,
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
        result["export"] = _certify_student_export(raw, clean, batch.frames, batch.prompt, _WORK)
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


def _rollout_metrics(row):
    if row["step_vetoed"] != 0:
        raise RuntimeError("rollout update vetoed")
    return dict(_values(_training_values(row)), step_vetoed=0)


def _valid_rollout_metrics(row, max_grad_norm=_MAX_GRAD_NORM):
    return (type(row) is dict and all(type(k) is str for k in row)
            and set(row) == {*_FIELDS, "step_vetoed"}
            and all(id(type(v)) in _JSON_NUMBER_IDS and math.isfinite(v) for v in row.values())
            and row["step_vetoed"] == 0 and 0 < row["grad_norm"] <= max_grad_norm)


def _validate_rollout_rows(section, frames, binding):
    _check_student(section, binding, require_s2=True)
    cases = section.get("cases", {})
    if frames not in (48, 64) or set(cases) != {f"{size}:{frames}" for size in (512, 1024)}:
        raise RuntimeError("missing rollout cases")
    for size, mbs in ((512, 2), (1024, 1)):
        yield size, mbs, cases[f"{size}:{frames}"]


def _rollout_limit_ms(size, frames):
    return (4500 if size == 512 else 6500) * (frames / 48.0)


def _valid_rollout_counts(engines, chunks, steps):
    # BF16 shares the first 8/16 stem. Each continuation encodes two windows.
    expected = dict(train_captures=1, stem_calls=(2*chunks-1)*steps, prefix_calls=2*chunks*steps)
    return all(type(engines.get(k)) is int and engines[k] == v for k, v in expected.items())


def _validate_rollout_row(row, frames, size, mbs, binding, *, ddp, min_samples, max_grad_norm):
    _check_benchmark_row(row, binding)
    times = row.get("step_ms", [])
    warmup = row.get("warmup")
    engines = row["engines"]
    eager = _ddp_warmup_steps(frames//16) if ddp else _SINGLE_WARMUP
    if ((row.get("hw"), row.get("frames"), row.get("mbs"), row.get("objects")) != (size, frames, mbs, 2)
            or row.get("options") != {"rollout_chunks": frames//16} or row.get("hard_gt_only") is not False
            or type(warmup) is not int or warmup <= eager
            or not isinstance(times, list) or len(times) < min_samples or row.get("iters") != len(times)
            or not all(id(type(ms)) in _JSON_NUMBER_IDS and 0 < ms < math.inf for ms in times)
            or row.get("ms_per_step") != statistics.median(times)
            or row["ms_per_step"] > _rollout_limit_ms(size, frames)
            or not 0 < row.get("peak_vram_gib", 0) <= 210
            or engines.get("vetoed_steps") != 0
            or not _valid_rollout_counts(engines, frames//16, warmup + len(times))
            or engines.get("rollout_chunks") != frames//16 * (warmup + len(times))
            or engines.get("train_replays", 0) != warmup + len(times) - eager
            or len(row.get("metrics", [])) != warmup + len(times)
            or not all(_valid_rollout_metrics(m, max_grad_norm) for m in row["metrics"])):
        raise RuntimeError("invalid rollout benchmark")


def _validate_single_rollout(section, frames, binding):
    for size, mbs, row in _validate_rollout_rows(section, frames, binding):
        _validate_rollout_row(row, frames, size, mbs, binding, ddp=False,
                              min_samples=_MIN_ITERS, max_grad_norm=_MAX_GRAD_NORM)


def _validate_rollout(section, frames, binding, *, min_samples=_MIN_ITERS, max_grad_norm=_MAX_GRAD_NORM):
    """Validate eager NCCL evidence independently of single-device graph replays."""
    for size, mbs, case in _validate_rollout_rows(section, frames, binding):
        ranks = case.get("ranks")
        if not isinstance(ranks, list) or len(ranks) != 2:
            raise RuntimeError("rollout requires both participating ranks")
        for rank, row in enumerate(ranks):
            sync = (row.get("sync_max_abs"), row.get("grad_sync_max_abs"))
            if (any(id(type(v)) not in _JSON_NUMBER_IDS or not math.isfinite(v) or v != 0. for v in sync)
                    or row.get("rank") != rank or row.get("hostname") != _HOSTS[rank][0]
                    or row.get("backend") != "nccl" or row.get("world_size") != 2
                    or row.get("gpu_index") != 1 or "GB300" not in row.get("gpu", "")):
                raise RuntimeError("invalid rollout rank")
            _validate_rollout_row(row, frames, size, mbs, binding, ddp=True,
                                  min_samples=min_samples, max_grad_norm=max_grad_norm)
        left, right = ranks
        if (left["warmup"] != right["warmup"] or left["iters"] != right["iters"]
                or any(not math.isclose(u["grad_norm"], v["grad_norm"], rel_tol=1e-5)
                       for u, v in zip(left["metrics"], right["metrics"], strict=True))):
            raise RuntimeError("inconsistent rollout rank records")
        # Use the slower participant at each step, even when it alternates.
        worst = statistics.median(map(max, zip(left["step_ms"], right["step_ms"], strict=True)))
        if worst > _rollout_limit_ms(size, frames):
            raise RuntimeError("rollout worst-rank timing")


def _benchmark_distractors(truth, rank):
    # Dense bands away from the foreground, with different areas per rank.
    background = ~(truth > .5).any(2, keepdim=True)
    background[..., truth.size(-1) // (2 + rank):] = False
    return background


def _rollout_benchmark(teacher, warmup, iters, student_ckpt, hard_gt_only, distributed, options):
    # Do not certify rollout kernels from an earlier benchmark in this process.
    _PTX.clear()
    chunks = options.get("rollout_chunks", 1)
    device = next(teacher.parameters()).device
    rank = dist.get_rank() if distributed else 0
    cases = {}
    for size, mbs in ((512, 2), (1024, 1)):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with _make(teacher, size, "bf16_exact", distributed, student_ckpt=student_ckpt,
                   hard_gt_only=hard_gt_only, **options) as bridge:
            opt = bridge.make_optimizer()
            times, metrics = [], []
            grad_sync_max_abs = 0.
            for i in range(warmup + iters):
                clips = [g62.procedural_batch(mbs, size, 2, seed=_SEED+1000*rank+i*chunks+j,
                                              device=device) for j in range(chunks)]
                x, y = (torch.cat([row[n] for row in clips], 1) for n in (0, 2))
                distractor = _benchmark_distractors(y, rank) if bridge.distractor_compete_weight else None
                if distributed:
                    dist.barrier()
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                result = bridge.train_step(x, clips[0][1], target_masks=y, optimizer=opt,
                                           distractor_mask=distractor)
                torch.cuda.synchronize(device)
                elapsed = 1000 * (time.perf_counter() - start)
                if i >= warmup:
                    times.append(elapsed)
                if distributed:
                    grad_sync_max_abs = max(grad_sync_max_abs, _grad_sync_max_abs(bridge.trainable))
                metrics.append(_rollout_metrics(result))
            engines = {key: int(value) for key, value in bridge.stats.items()}
            _check_staircase(engines)
            row = dict(**_loaded_student(bridge), hw=size, frames=16*chunks, mbs=mbs, objects=2,
                       step_ms=times, metrics=metrics, warmup=warmup, iters=iters,
                       ms_per_step=statistics.median(times), peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,
                       engines=engines, options=options, hard_gt_only=hard_gt_only)
            key = f"{size}:{16*chunks}"
            if distributed:
                row.update(sync_max_abs=_sync_max_abs(bridge), grad_sync_max_abs=grad_sync_max_abs,
                           rank=rank, hostname=socket.gethostname(),
                           backend=dist.get_backend(), world_size=dist.get_world_size(),
                           gpu_index=1, gpu=torch.cuda.get_device_name())
                cases[key] = dict(ranks=_gather(row))
            else:
                cases[key] = row
            print(key, json.dumps(row, allow_nan=False), flush=True)
        del bridge, opt, clips, x, y, result
    return cases


def _verify_ddp_config(hashes, hard_gt_only, options, *, warmup, iters):
    calibration = {name: options.get(name, default) for name, default in _CALIBRATION_DEFAULTS.items()}
    rollout = {name: options.get(name, default) for name, default in _ROLLOUT_DEFAULTS.items()}
    execution = dict(warmup=warmup, iters=iters, use_fp8_staircase=options.get("use_fp8_staircase", False))
    local = (hashes, hard_gt_only, calibration, rollout, execution)
    if any(peer != local for peer in _gather(local)):
        raise RuntimeError("DDP sources or objective settings differ")


def _ddp(rank, port, warmup, iters, *, hard_gt_only=False, student_ckpt=_S2_STUDENT, **options):
    """Run one guarded NCCL worker on each member of the GB300 pair."""
    from datetime import timedelta
    warmup = max(warmup, _ddp_warmup_steps(options.get("rollout_chunks", 1)) + 1)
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
        _verify_ddp_config(hashes, hard_gt_only, options, warmup=warmup, iters=iters)
        teacher = g62.load_pr2i_frozen_soup_teacher(SOUP7, device)
        if options:
            cases = _rollout_benchmark(teacher, warmup, iters, student_ckpt, hard_gt_only, True, options)
            if any(h != hashes for h in _gather(files_sha256(student_ckpt))):
                raise RuntimeError("DDP sources changed")
            if (rank == 0 and not hard_gt_only and student_ckpt == _S2_STUDENT
                    and set(options) == {"rollout_chunks"} and options["rollout_chunks"] in (3, 4)):
                frames = 16 * options["rollout_chunks"]
                binding = _student_binding(student_ckpt)
                section = dict(**binding, cases=cases, audit_sm103a=audit_sm103a())
                _validate_kernel_audit(section["audit_sm103a"])
                _validate_rollout(section, frames, binding)
                _save_section(f"rollout_{frames}", section, hashes)
            return cases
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
        raise RuntimeError("requires unchanged inputs in sim_live_walnut_pr2k")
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


def benchmark(*, warmup=3, iters=_MIN_ITERS, hard_gt_only=False, student_ckpt=_S2_STUDENT, **options):
    if warmup < 3 or iters < 1:
        raise ValueError("three warmups include graph recording, followed by at least one timed step")
    device, name = _gpu1()
    hashes = files_sha256(student_ckpt)
    teacher = g62.load_pr2i_frozen_soup_teacher(SOUP7, device)
    binding = dict(student_ckpt=str(Path(student_ckpt).resolve()), student_ckpt_sha256=hashes["student_ckpt"])
    if options:
        cases = _rollout_benchmark(teacher, warmup, iters, student_ckpt, hard_gt_only, False, options)
        if (not hard_gt_only and student_ckpt == _S2_STUDENT and set(options) == {"rollout_chunks"}
                and options["rollout_chunks"] in (3, 4)):
            frames = 16 * options["rollout_chunks"]
            section = dict(**binding, cases=cases, audit_sm103a=audit_sm103a())
            _validate_kernel_audit(section["audit_sm103a"])
            _validate_single_rollout(section, frames, binding)
            _save_section(f"single_rollout_{frames}", section, hashes)
        return cases
    _PTX.clear()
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
                objective="G65 v6 band-balanced endpoint KD on both G62 and G65 model stacks",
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


def _warm_g29_fft128(teacher, device):
    """Warm G29 DFT tables, cuFFT 2D plans, and TC-FFT n=128 cubin outside capture."""
    g29 = g63a._providers().g29
    mats = g29.get_dft_mats(device, 128)
    if not (isinstance(device, torch.device) and device.type == "cuda"):
        return list(mats.values())
    ck_pairs = {
        (int(getattr(mx, "d_model", 0)),
         int(getattr(mx, "kernel_channels", 0)
             or getattr(getattr(mx, "kernel_gen", None), "out_dim", 0)
             or getattr(mx, "kernel_groups", 0)
             or getattr(mx, "d_model", 0)))
        for b in getattr(teacher, "blocks", ())
        for mx in (getattr(b, "mixer", None),)
        if mx is not None and hasattr(mx, "kernel_gen")
    }
    valid = sorted(
        p for p in ck_pairs if p[0] > 0 and p[1] > 0 and (p[0] % p[1]) == 0 and ((p[0] // p[1]) % 2) == 0
    )
    if valid:
        with torch.no_grad():
            for c_m, ck in valid:
                k_w = torch.zeros((1, ck, 127, 127), device=device, dtype=torch.bfloat16)
                kfh_w, sg_w = g29.build_kf_hat_general(k_w, 63, 63, 128)
                x_w = torch.zeros((1, 1, c_m, 64, 64), device=device, dtype=torch.bfloat16)
                sc_w = torch.zeros((c_m,), device=device, dtype=torch.bfloat16)
                with g29._LOCK:
                    prev_stat = g29.G29_STATS.get("tc_fft_n128_eval", 0)
                g29.g29_hyena_tc_fft_eval_fwd_op(x_w, kfh_w, sg_w, sc_w, 128)
                with g29._LOCK:
                    g29.G29_STATS["tc_fft_n128_eval"] = prev_stat
    return list(mats.values())


class _StaticRollout:
    """Record the full sequence so KV admissions stay dynamic on replay.

    Chunk backward and detach occur inside the graph. AdamW, the finite
    check and EMA remain outside and run exactly once per accepted update.
    """

    chunks = None  # Uninitialized fixed-mode replay adapters use the bridge count.

    def __init__(self, bridge, batch):
        self.chunks = bridge._batch_chunks(batch.frames)
        self.inputs = _TrainBatch(*(x.clone() if _is_tensor(x) else x for x in batch))
        self.graph = torch.cuda.CUDAGraph()
        parameters = list(bridge.trainable.parameters())
        self.pins = []
        # Pin incoming hits before any bounded LRU can evict them, then
        # include lazy tables populated during capture alongside engine pins.
        tables = _ensure_warm_hyena_tables(bridge._current)
        self.pins.extend(t for t in torch.utils._pytree.tree_leaves(tables) if torch.is_tensor(t))
        if self.inputs.frames.is_cuda and self.inputs.frames.size(-1) == 1024 and not self.inputs.hard_only(bridge):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                fp8_cap = (bridge._rollout_fp8(self.inputs.frames)
                           and hasattr(bridge.teacher, "encode_rgb_stem_2d")
                           and bridge._lease._teacher_single_object
                           and getattr(bridge._window_targets, "__func__", None)
                           is Stage3TrainAccelBridge._window_targets)
            if fp8_cap:
                self.pins.extend(_warm_g29_fft128(bridge.teacher, self.inputs.frames.device))
        bridge._cached_tables(bridge.teacher, self.pins)
        self._pre_pins = len(self.pins)
        before = dict(bridge.stats)
        try:
            with (_capture_hyena_tables(tables), _autograd_table_owner(),
                  bridge._preserve_lovasz_seed(), bridge._publish_pooled_grads(),
                  _capture_training_graph(bridge, self.graph, stream=torch.cuda.current_stream(),
                                          pool=bridge._shared_pool().id), _CaptureDispatch()):
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    metrics = bridge._rollout(self.inputs, 1., pins=self.pins)
                self.norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
                self.metrics = torch.cat((metrics, self.norm.float().reshape(1)))
            bridge._cached_tables(bridge.teacher, self.pins)
        except BaseException:
            # Release capture-owned G29 side entries and filter dicts before
            # traceback frames can retain them or delay weakref eviction.
            _release_rollout_pins(self.pins, self._pre_pins)
            _collect_rollout_filters(drain=True)
            raise
        self.grads = [(p, p.grad) for p in parameters]
        self.counts = {key: value-before.get(key, 0) for key, value in bridge.stats.items()
                       if type(value) is int and value != before.get(key, 0)}
        for key, value in self.counts.items():
            bridge.stats[key] -= value

    def step(self, bridge, optimizer, batch):
        for dst, src in zip(self.inputs, batch, strict=True):
            if torch.is_tensor(dst):
                dst.copy_(src)
        with bridge._live_replay():
            self.graph.replay()
            bridge._advance_lovasz_seed(self.chunks)
            with bridge._publish_pooled_grads():
                for p, grad in self.grads:
                    p.grad = grad
            for key, value in self.counts.items():
                bridge.stats[key] += value
            bridge.stats["train_replays"] += 1
            metrics = self.metrics.clone()
            bridge._commit(optimizer, metrics, self.norm, hard_only=batch.hard_only(bridge))
        return metrics


class _StaticTrainStep:
    """Fixed-shape dense-mask path. Replay student and loss backward together.

    Capture after eager warmup. Gradients have dedicated graph
    addresses. AdamW remains outside the graph and consumes them once, with
    no accumulation across replays. Use one stream for each such lease.
    """

    def __init__(self, bridge, batch, targets):
        self.graph = torch.cuda.CUDAGraph()
        self.inputs = _TrainBatch(*(x.clone() if _is_tensor(x) else x for x in batch))
        self.targets = tuple(tuple(t.clone() for t in pair) for pair in targets)
        self.stream = torch.cuda.current_stream()
        self.plan = bridge._plan
        self.parameters = list(bridge.trainable.parameters())
        pool = bridge._shared_pool().id
        before = {k: bridge.stats[k] for k in _STAIR_STATS}
        with (bridge._preserve_lovasz_seed(), bridge._publish_pooled_grads(), g61._kv_scope(),
              _capture_training_graph(bridge, self.graph, stream=self.stream, pool=pool)):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = _Call(bridge, self.targets)(self.inputs)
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
        with bridge._live_replay():
            self.graph.replay()
            bridge._advance_lovasz_seed(1)
            for k, value in self.stairs.items():
                bridge.stats[k] += value
            with bridge._publish_pooled_grads():
                for p, grad in zip(self.parameters, self.grads, strict=True):
                    p.grad = grad
            metrics = self.metrics.clone()
            bridge._commit(opt, metrics, self.norm, hard_only=batch.hard_only(bridge))
            bridge.stats["train_replays"] += 1
        return metrics


def _static_update(bridge, opt, batch):
    bridge.zero_grad()
    targets = bridge._training_targets(batch)
    plan = bridge._training_plan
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
    if id(type(startup)) not in _JSON_NUMBER_IDS or not 0 <= startup < 15.:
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
    for frames in (48, 64):
        for key in (f"single_rollout_{frames}", f"rollout_{frames}"):
            _validate_kernel_audit(report[key].get("audit_sm103a", []))
        _validate_single_rollout(report[f"single_rollout_{frames}"], frames, binding)
        _validate_rollout(report[f"rollout_{frames}"], frames, binding)
    _validate_cases(bench, 1, binding)
    _validate_cases(ddp, 2, binding)
    if bench["speedups"] != _speedups(report):
        raise RuntimeError("mismatched speedups")
    _validate_kernel_audit(bench["audit_sm103a"], rollout=False)
    return report


def _validate_kernel_audit(audit, *, rollout=True):
    if not _valid_kernel_set({r["kernel"] for r in audit}, rollout=rollout):
        raise RuntimeError("missing kernel audit")
    for row in audit:
        if row["atomics"] or row["div64"] or row["pred_barriers"] or row["target"] != "sm_103a":
            raise RuntimeError("PTX gate")
        for policy in ("O3", "RA2", "RUL2"):
            stats = row["by_mode"][policy]
            if stats["registers"] <= 0 or stats["stack_B"] or stats["spill_loads_B"] or stats["spill_stores_B"]:
                raise RuntimeError("ptxas gate")


def validate_report():
    if not (_MODULE.stat().st_mtime_ns < _TESTS.stat().st_mtime_ns < BENCH_JSON.stat().st_mtime_ns):
        raise RuntimeError("stale file timestamps")
    return _validate(json.loads(BENCH_JSON.read_text()))


_CALIBRATION_DEFAULTS = dict(absent_mask_kl_weight=0., distractor_compete_weight=0.,
                             q4_occ_weight=None, q4_empty_max_logit_weight=None,
                             q4_joint_empty_weight=None, q4_occ_pos_weight=None, q4_empty_topk_pixels=None)
_ROLLOUT_DEFAULTS = dict(rollout_chunks=1, teacher_window=16, teacher_hflip_tta=False,
                         gdn2_l5_soft_occ_freeze=None, qm_absent_null_sink=None,
                         gdn2_l5_occ_freeze_init_bias=None, qm_absent_null_sink_lr_scale=None)


def _rollout_arguments(parser):
    for name, default in _CALIBRATION_DEFAULTS.items():
        flag = name.replace("_", "-")
        flags = ["--g65-" + flag]
        if name.startswith("q4_"):
            flags.append("--" + flag)
        parser.add_argument(*flags, dest=name, type=int if name == "q4_empty_topk_pixels" else float, default=default)
    parser.add_argument("--rollout-chunks", type=int, choices=(1, 3, 4), default=1)
    parser.add_argument("--teacher-window", type=int, choices=(16, 24), default=16)
    parser.add_argument("--teacher-hflip-tta", action="store_true", default=False,
                        help="average teacher logits over the original and horizontally flipped views")
    parser.add_argument("--gdn2-l5-soft-occ-freeze", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--qm-absent-null-sink", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gdn2-l5-occ-freeze-init-bias", type=float)
    parser.add_argument("--qm-absent-null-sink-lr-scale", type=float)


def _rollout_options(parser, args):
    options = {k: getattr(args, k) for k, v in _ROLLOUT_DEFAULTS.items() if getattr(args, k) != v}
    options.update({k: getattr(args, k) for k, v in _CALIBRATION_DEFAULTS.items() if getattr(args, k) != v})
    if options and not (args.bench or args.ddp):
        parser.error("rollout options require --bench or --ddp")
    return options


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
    parser.add_argument("--hard-gt-only", action="store_true",
                        help="train on Q4 plus optional distractor_compete_weight supervision and print separate results")
    _rollout_arguments(parser)
    args = parser.parse_args()
    options = _rollout_options(parser, args)
    if args.hard_gt_only and not (args.bench or args.ddp):
        parser.error("--hard-gt-only requires --bench or --ddp")
    if args.cpu and not args.pytest:
        parser.error("--cpu requires --pytest")
    if args.bench:
        benchmark(warmup=args.warmup, iters=args.iters, hard_gt_only=args.hard_gt_only,
                  student_ckpt=args.student_ckpt, **options)
    elif args.pytest:
        _pytest(cpu=args.cpu, student_ckpt=args.student_ckpt)
    elif args.ddp:
        if args.rank is None or args.warmup < 3 or args.iters < 1:
            parser.error("--ddp needs --rank 0 or 1, at least three warmups and a timed step")
        with torch._dynamo.config.patch(recompile_limit=64, optimize_ddp=False):
            _ddp(args.rank, args.port, args.warmup, args.iters, hard_gt_only=args.hard_gt_only,
                 student_ckpt=args.student_ckpt, **options)
    else:
        report = validate_report()
        print("Validated", BENCH_JSON, report["bench"]["max_mbs"])


if __name__ == "__main__":
    main()

