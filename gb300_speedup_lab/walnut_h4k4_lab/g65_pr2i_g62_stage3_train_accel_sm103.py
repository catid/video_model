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

Set rc1_streaming_rollout=True to stream T=16 or 24 as one chunk.
By default a single chunk uses the parallel T=16 student. For T=32/48/64
use rollout_chunks=2/3/4. "auto" retains (3, 4). A tuple of multiple
counts always streams. Optionally pin rollout_frames for a fixed count.
train_step backpropagates the mean loss one chunk at a time. The manual
forward retains every chunk graph for logit inspection. Both detach at
chunk boundaries and start each draw with an empty stream. Use
teacher_window=16 (default) or 24 for prompt-pinned sliding endpoints.
teacher_window_policy="spread_v2" samples history across the causal prefix.
rollout_controller overrides individual G28 settings on the student.
bridge.kd_gate_counts() reads rank-local committed-step KD gate counts
at a logging boundary. Vetoed updates and diagnostic probes are excluded.
Mask counts split visible and clean-empty endpoints. Occupancy counts
split visible and absent endpoints, including accepted pseudo-labels.
The default bf16_exact uses the original per-window teacher computation.
teacher_rollout_engine="g83a" opts eligible fp8_fast Soup7 rollouts into
a private packed teacher with BF16 H0 and per-view correspondence reuse.
At 1024 only H1, H4 and H5 use G29 TC-FFT, in both eager and graph execution.
The short single-chunk teacher shares RGB features between endpoints.
FP8 rollouts also reuse these features across chunks. Both modes warm the teacher and student in the same scratch pool.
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
and the bridge before training. Set gdn2_l5_occ_freeze_lr_scale to
scale the learning rate of both freeze parameters without weight decay.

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
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence, Sized
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import Field, _FIELD, dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from numbers import Real
from functools import partial, wraps
from typing import Any, NamedTuple
import gc
import hashlib
import heapq
import inspect
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import struct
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
from torch.utils.weak import WeakIdRef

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
    """Weighted KL per endpoint. Only two inverse band counts per row survive forward."""

    @staticmethod
    def forward(ctx, s, t, y, ignore=None, sample_weights=None, missing=None, full_empty=False):
        if y.shape != s.shape or t.shape != s.shape or s.ndim != 5:
            raise ValueError("expected aligned [B,E,K,H,W] mask tensors")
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


_KD_GATE_STATS = ("kd_visible_accepted", "kd_clean_empty_accepted",
                  "kd_occ_visible_accepted", "kd_occ_absent_accepted")


def _endpoint_kd(mask, occ, tm, to, truth, *, group=None, valid_objects=None,
                 valid_frame_mask=None, supervise_frame_mask=None, ignore_pixel_mask=None,
                 unknown_void_frames=None, target_vanished=None, sample_weights=None, context_frame_mask=None,
                 label_valid_mask=None, unlabeled_kd_gate=False, hard_gt_only=False,
                 absent_mask_kl_weight: float = 0.0, gate_counts_out: torch.Tensor | None = None):
    """Pool labeled and opt-in missing-label rows once, independently by head and endpoint."""
    if hard_gt_only:
        empty = torch.zeros_like(to, dtype=torch.bool)
        zero = mask.new_zeros(to.size(1), dtype=torch.float32)
        return g59.EndpointKD(zero, zero, empty.float(), empty, empty)
    if (mask.ndim != 5 or mask.shape[1] not in (16, 24) or truth.shape != mask.shape or occ.shape != mask.shape[:3]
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
        occ_absent = absent & (o.detach() > logits)
        finite_occ = o.isfinite()
        og = (visible | occ_absent) & finite_occ
        if gate_counts_out is not None:
            empty_mask = clean_empty if use_absent else torch.zeros_like(mg)
            gate_counts_out.add_(torch.stack((mg.sum(), empty_mask.sum(), (visible & finite_occ).sum(),
                                              (occ_absent & finite_occ).sum())))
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


@torch.no_grad()
def compute_kd_gate_decisions(mask, occ, tm, to, truth, *, valid_objects=None, valid_frame_mask=None,
                              supervise_frame_mask=None, ignore_pixel_mask=None, unknown_void_frames=None,
                              target_vanished=None, sample_weights=None, context_frame_mask=None,
                              label_valid_mask=None, unlabeled_kd_gate=False, absent_mask_kl_weight=0.):
    """Untimed row audit on the same prepared student inputs as _endpoint_kd.

    Supply [B,T,K,H,W] masks and [B,T,K] occupancy logits. Teacher tensors
    contain just the endpoints. Student and label tensors may also be sliced
    to endpoints if context has already been prefix-truncated. For whole clips
    context must include decoded RGB validity and valid_objects must include
    prompt validity. Return aligned [B,endpoints,K] fields before DDP pooling.
    Normalize mask and clean numerators independently by their weights, then
    add absent_mask_kl_weight times the normalized clean KL to the mask KL.
    """
    if (mask.ndim != 5 or mask.shape != truth.shape or occ.shape != mask.shape[:3]
            or tm.ndim != 5 or tm.shape[:3] != to.shape
            or not (mask.device == occ.device == tm.device == to.device == truth.device)):
        raise ValueError("misaligned endpoint tensors")
    endpoints = slice(None) if mask.shape == tm.shape else slice(7, None, 8)
    if mask[:, endpoints].shape != tm.shape or min(tm.shape) < 1:
        raise ValueError("misaligned endpoint tensors")
    b, t, k = occ.shape
    with (torch.autocast(mask.device.type, enabled=False),
          torch.cuda.device(mask.device) if mask.is_cuda else nullcontext()):
        context = torch.ones((b, t), device=mask.device, dtype=torch.bool)
        if context_frame_mask is not None:
            context = torch.cummin(context_frame_mask.to(torch.int8), dim=1).values.bool()
        labels = label_valid_mask if label_valid_mask is not None else valid_frame_mask
        missing = (torch.zeros_like(context) if labels is None else ~labels.bool())[:, endpoints, None]
        queries = ~missing
        if supervise_frame_mask is not None:
            queries = queries & supervise_frame_mask[:, endpoints, None].bool()
        active = (context.new_ones((b, 1, k)) if valid_objects is None else valid_objects[:, None].bool())
        sw = to.new_ones((b, 1, 1), dtype=torch.float32)
        if sample_weights is not None:
            sw = sample_weights.float().reshape(b, 1, -1)
            sw = torch.where(sw.isfinite() & (sw > 0), sw, 0.)
        base = context[:, endpoints, None] & active & (sw > 0)
        for flags in (unknown_void_frames, target_vanished):
            if flags is not None:
                base &= ~_walnut_flags(flags[:, endpoints, None], void=True)

        # As in _chunk_loss, missing truth is zeroed before applying per-object ignore.
        y = truth[:, endpoints].masked_fill(missing[..., None, None], 0.)
        ignore = None if ignore_pixel_mask is None else ignore_pixel_mask[:, endpoints]
        invalid = ~g59._valid_pixels(y, ignore)
        use_absent = absent_mask_kl_weight > 0
        kl, counts = _MaskKL.apply(mask[:, endpoints], tm, y.masked_fill(invalid, 0.), invalid,
                                   sw, missing, use_absent)
        nr, nb, inter, union, gt, pred, valid, bad = counts.unbind(-1)
        iou = inter.double() / union.double().clamp_min(1e-6)
        ramp = ((iou - .35) / .35).clamp(0., 1.).float()
        logits, o = to.float(), occ[:, endpoints].float()
        prob = logits.sigmoid()
        full = valid == mask.size(-1) * mask.size(-2)
        labeled = base & queries & (valid > 0)
        visible = labeled & (gt > 0)
        empty = labeled & (gt == 0) & full
        sparse = base & missing & (full | ~active).all(-1, keepdim=True)
        if not (unlabeled_kd_gate and labels is not None):
            sparse = torch.zeros_like(base)

        finite = (bad == 0) & logits.isfinite()
        vis_l = visible & finite & (prob >= g62.OCC_VIS_MIN)
        area = pred < g62.ABS_FG_AREA_MAX * valid
        abs_l = empty & finite & (prob <= OCC_ABS_MAX) & area
        mg_l = vis_l & (ramp > 0) & (nr + nb > 0)
        clean = abs_l & (pred == 0) & (nr + nb == valid) & use_absent
        pos = sparse & finite & (prob >= .85) & (pred >= .001 * valid)
        neg = sparse & finite & (prob <= .05) & (pred < .0005 * valid)
        mg0 = mg_l | (pos & (nr + nb > 0))
        oa = (abs_l | neg) & (o > logits)
        og = (vis_l | pos | oa) & o.isfinite()
        wm = torch.where(mg0, torch.where(pos, 1., ramp), 0.)
        bce = F.binary_cross_entropy_with_logits(
            torch.where(og, o, 0.), torch.where(og, prob, 0.), reduction="none")
        return dict(L=labeled, V=visible, E=empty, U=sparse, base=base, finite=finite,
                    nr=nr, nb=nb, gt=gt, pred=pred, valid=valid, bad=bad, inter=inter, union=union,
                    iou=iou, ramp=ramp, prob=prob, logits=logits, student_occ=o,
                    iou_ge_035=iou >= .35, iou_ge_070=iou >= .70, ramp_pos=ramp > 0, ramp_sat=ramp == 1,
                    occ_ge_050=prob >= g62.OCC_VIS_MIN, occ_le_012=prob <= OCC_ABS_MAX,
                    vis_L=vis_l, abs_L=abs_l, mg_L=mg_l, clean_empty=clean, area_abs=area,
                    zero_fg=pred == 0, all_kept=nr + nb == valid, pos_U=pos, neg_U=neg,
                    occ_ge_085=prob >= .85, occ_le_005=prob <= .05,
                    area_pos=pred >= .001 * valid, area_neg=pred < .0005 * valid,
                    mg0=mg0, mg=mg0 | clean, oa=oa, og=og, occ_visible=(vis_l | pos) & o.isfinite(),
                    occ_absent=oa & o.isfinite(), mask_weight=wm * sw, occ_weight=og * sw,
                    clean_weight=clean * sw, kl=kl,
                    mask_numerator=torch.where(mg0, kl * wm, 0.),
                    clean_numerator=torch.where(clean, kl, 0.), occ_numerator=bce * (og.float() * sw))


def _gate_confusion(ref, fast, population):
    code = 2 * ref.long() + fast.long()
    n00, n01, n10, n11 = torch.bincount(code[population], minlength=4).tolist()
    n = n00 + n01 + n10 + n11
    flips = n01 + n10

    def rate(count, total):
        return count / total if total else None

    return dict(n00=n00, n01=n01, n10=n10, n11=n11, N=n, flips=flips,
                passes=n > 0 and 100 * flips < n, flip_rate=rate(flips, n), flip_pct=rate(100 * flips, n),
                ref_positive=n10 + n11, fast_positive=n01 + n11, delta=n01 - n10,
                delta_rate=rate(n01 - n10, n), false_admission_rate=rate(n01, n00 + n01),
                false_rejection_rate=rate(n10, n10 + n11), disagreement_over_union=rate(flips, flips + n11),
                coverage=bool(n00 + n01 and n10 + n11))


@torch.no_grad()
def audit_fp8_fast_kd_gate_parity(mask, occ, ref_tm, ref_to, fast_tm, fast_to, truth, **options):
    """Compare paired bf16_exact and fp8_fast targets after any HFlip alignment.

    Rates are fractions except flip_pct. Counts pool rows, never per-clip
    percentages. Supply all paired rows for one K/view setting. Row keys are
    (batch, endpoint slot, object). Empty denominators have no rate.
    """
    def evaluate(tm, to):
        rows = compute_kd_gate_decisions(mask, occ, tm, to, truth, **options)
        return {key: value.cpu() for key, value in rows.items()}

    if ref_tm.shape != fast_tm.shape or ref_to.shape != fast_to.shape:
        raise ValueError("paired teacher shapes must match")
    ref, fast = evaluate(ref_tm, ref_to), evaluate(fast_tm, fast_to)
    populations = {key: ref[key] for key in ("V", "E", "U", "L")}
    union = populations["A"] = ref["V"] | ref["E"] | ref["U"]
    groups = dict(V=("iou_ge_035", "iou_ge_070", "ramp_pos", "ramp_sat", "occ_ge_050", "vis_L", "mg_L"),
                  E=("occ_le_012", "area_abs", "zero_fg", "all_kept", "abs_L", "clean_empty"),
                  U=("occ_ge_085", "occ_le_005", "area_pos", "area_neg", "pos_U", "neg_U"),
                  A=("mg0", "mg", "og", "oa", "occ_visible", "occ_absent"))
    requested = ("iou_ge_035", "iou_ge_070", "occ_ge_050", "occ_le_012", "clean_empty")
    tables, changed = {}, {}
    for group, names in groups.items():
        for name in names:
            pop = populations[group]
            tables[name] = dict(population=group, **_gate_confusion(ref[name], fast[name], pop))
            changed[name] = pop & (ref[name] ^ fast[name])
    any_requested = torch.stack([changed[k] for k in requested]).any(0)
    any_changed = torch.stack(list(changed.values())).any(0)
    nonfinite = (ref["L"] | ref["U"]) & ~(ref["finite"] & fast["finite"])
    raw = {key: _gate_confusion(ref[key], fast[key], ref["L"]) for key in requested}
    pooled = _gate_confusion(*(torch.stack([rows[key] for key in requested]) for rows in (ref, fast)),
                             ref["L"].expand(len(requested), *union.shape))

    def scalar(value):
        x = value.item()
        return x if math.isfinite(x) else None

    def diagnostics(index):
        def fields(rows):
            return {k: scalar(rows[k][index]) for k in rows if k not in populations}
        return dict(row=list(index), changed=[k for k, v in changed.items() if v[index]],
                    reference=fields(ref), candidate=fields(fast))

    deltas, worst = {}, {}
    for name in ("iou", "prob", "ramp"):
        delta = fast[name].double() - ref[name].double()
        valid = union & delta.isfinite()
        values = delta[valid]
        if not values.numel():
            deltas[name] = worst[name] = None
            continue
        q = torch.tensor([0., .5, .9, .95, .99, 1.], dtype=torch.float64)
        deltas[name] = dict(quantiles=q.tolist(), signed=values.quantile(q).tolist(),
                            absolute=values.abs().quantile(q).tolist(), mean_abs=values.abs().mean().item())
        worst[name] = diagnostics(tuple(valid.nonzero()[values.abs().argmax()].tolist()))

    checked = list(requested) + ["mg", "og"]
    if not options.get("absent_mask_kl_weight", 0.) > 0:
        checked.remove("clean_empty")
    if options.get("unlabeled_kd_gate", False):
        checked.extend(("pos_U", "neg_U"))
    def worst_rate(names):
        return max((tables[k]["flip_pct"] for k in names if tables[k]["N"]), default=None)

    effective = ("mg", "og", "clean_empty")
    membership = {group: {name: _gate_confusion(ref[name], fast[name], populations[group])
                          for name in effective} for group in ("V", "E", "U")}
    by_endpoint = [{name: _gate_confusion(ref[name][:, i], fast[name][:, i], union[:, i])
                    for name in effective} for i in range(union.size(1))]
    return dict(populations={key: int(pop.sum()) for key, pop in populations.items()},
                bits=tables, labeled=raw, labeled_pooled=pooled,
                worst_requested_flip_pct=worst_rate(requested), nonfinite=int(nonfinite.sum()),
                worst_composite_flip_pct=worst_rate(("vis_L", "abs_L", "mg_L", "pos_U", "neg_U", *effective)),
                by_population=membership, by_endpoint=by_endpoint,
                passes=not nonfinite.any().item() and all(tables[k]["passes"] for k in checked),
                coverage=all(tables[k]["coverage"] for k in checked),
                any_requested=int(any_requested.sum()), any_changed=int(any_changed.sum()),
                requested_row_flip_rate=float(any_requested.sum() / union.sum().double()) if union.any() else None,
                row_flip_rate=float(any_changed.sum() / union.sum().double()) if union.any() else None,
                deltas=deltas, worst_rows=worst,
                flips=[diagnostics(tuple(idx)) for idx in (any_changed | nonfinite).nonzero().tolist()])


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
        width = _chunk_width(self.frames.size(1))
        if not 0 <= index < self.frames.size(1) // width:
            raise IndexError(index)
        fixed = {"prompt", "valid_objects", "sample_weights", "hard_gt_only"}
        fields = {}
        for name, t in self._asdict().items():
            if name not in fixed and t is not None:
                if t.shape[:2] != self.frames.shape[:2]:
                    raise ValueError(f"expected {name} [B,T,...]")
                fields[name] = t[:, index*width:(index+1)*width]
        return self._replace(**fields)

    def options(self):
        return dict(zip(self._fields[3:], self[3:], strict=True))

    def prepare(self, bridge):
        return bridge._prepare_chunk(self.frames, self.prompt, self.valid_frame_mask, self.valid_objects,
                                     context_frame_mask=self.context_frame_mask,
                                     label_valid_mask=self.label_valid_mask,
                                     ignore_pixel_mask=self.ignore_pixel_mask)


_RolloutChunks = int | str | tuple[int, ...] | list[int]
_CHUNK_COUNTS = (1, 2, 3, 4)
_CHUNK_ERROR = "rollout_chunks must be 1, 2, 3, 4, 'auto', or a nonempty subset of (1, 2, 3, 4)"
_FRAME_ERROR = "expected frames [B,16*rollout_chunks,3,H,W] or streaming [B,24,3,H,W] for one chunk"


def _chunk_width(length):
    # T=24 is a single differentiable sequence, including the last eight ticks.
    return 24 if length == 24 else 16


def _check_rc1_streaming_rollout(rc1_streaming_rollout):
    if type(rc1_streaming_rollout) is not bool:
        raise TypeError("rc1_streaming_rollout must be bool")


def _check_rollout_options(chunks, rc1_streaming_rollout, rollout_frames):
    _check_rc1_streaming_rollout(rc1_streaming_rollout)
    if not isinstance(chunks, tuple) and (type(chunks) is not int or chunks not in _CHUNK_COUNTS):
        raise ValueError(_CHUNK_ERROR)
    if rollout_frames is not None:
        if type(chunks) is not int:
            raise ValueError("rollout_frames requires a fixed rollout_chunks count")
        _rollout_length(chunks, rollout_frames, rc1_streaming_rollout=rc1_streaming_rollout)


def _normalize_rollout_controller(controller: Mapping[str, Any] | None) -> dict[str, Any]:
    ctrl = dict(g63b.FULL_CONTROLLER, mf_num_mature=4)
    if controller is None:
        return ctrl
    if not isinstance(controller, Mapping):
        raise TypeError("rollout_controller must be a mapping")
    for key, value in controller.items():
        if key not in ctrl:
            raise ValueError(f"unknown rollout_controller key {key!r}")
        if key in ("kv_policy", "quality_mode"):
            choices = (("fifo", "spread", "transformed_age_qual") if key == "kv_policy"
                       else ("fg_conf", "occ_fg_conf"))
            if type(value) is not str or value not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        elif key == "protect_recent":
            if type(value) is not int:
                raise ValueError("protect_recent must be an integer")
            g63b._provider()._validate_protect_recent(value, 14)
        elif key == "mf_num_mature":
            if type(value) is not int or value < 0:
                raise ValueError("mf_num_mature must be a nonnegative integer")
        elif key in ("min_commit_qual", "qm_prompt_alpha", "ic2_dyn_decay"):
            value = _ablation_scalar(value, key)
            if not 0. <= value <= 1.:
                raise ValueError(f"{key} must be in [0, 1]")
        elif type(value) is not bool:
            raise TypeError(f"{key} must be bool")
        ctrl[key] = value
    if "mf_num_mature" not in controller:
        ctrl["mf_num_mature"] = 4 if ctrl["mf_delayed_rel"] else 0
    return ctrl


def _teacher_rollout_engine(engine):
    if type(engine) is not str or engine not in ("legacy", "g83a"):
        raise ValueError("teacher_rollout_engine must be 'legacy' or 'g83a'")
    return engine


def _teacher_window_policy(policy):
    if not isinstance(policy, str) or policy not in ("recent", "spread_v2"):
        raise ValueError("teacher_window_policy must be 'recent' or 'spread_v2'")
    return str(policy)


def teacher_window_indices(end: int, window: int, policy: str = "recent") -> tuple[int, ...]:
    """Return prompt-pinned frame indices for the exclusive causal endpoint."""
    if type(end) is not int or end < 1 or type(window) is not int or window < 2:
        raise ValueError("expected integer end >= 1 and window >= 2")
    policy = _teacher_window_policy(policy)
    if end <= window:
        return tuple(range(end))
    if policy == "recent":
        return (0, *range(end - window + 1, end))
    e, cap = end - 1, window - 2
    if not cap:
        return (0, e)
    span = float(e - 2)
    raw = [1 + int(round((1.0 - ((cap - 1 - i) / float(cap)) ** 1.6) * span)) for i in range(cap)]
    raw = [max(1, min(e - 1, j)) for j in raw]
    raw[-1] = e - 1
    # Resolve rounded duplicates toward the past, then reserve room for the prompt.
    for i in range(cap - 2, -1, -1):
        raw[i] = min(raw[i], raw[i + 1] - 1)
    for i in range(cap):
        raw[i] = max(raw[i], 1 + i)
    return (0, *raw, e)


def _normalize_rollout_chunks(value):
    if type(value) is str:
        if value == "auto":
            return (3, 4)
        raise ValueError(_CHUNK_ERROR)
    if type(value) in (tuple, list):
        if (not value or any(type(c) is not int or c not in _CHUNK_COUNTS for c in value)
                or len(set(value)) != len(value)):
            raise ValueError(_CHUNK_ERROR)
        return value[0] if len(value) == 1 else tuple(sorted(value))
    chunks = _cfg_scalar(value, "rollout_chunks")
    _rollout_length(chunks)
    return chunks


def _chunks_for_length(length, chunks, rc1_streaming_rollout, rollout_frames=None):
    allowed = chunks if isinstance(chunks, tuple) else (chunks,)
    if rollout_frames is not None and length != rollout_frames:
        return None
    if length == 24 and rc1_streaming_rollout and 1 in allowed:
        return 1
    if length % 16 == 0 and length // 16 in allowed:
        return length // 16
    return None


def _resolve_chunks(frames, chunks, *, rc1_streaming_rollout=False, rollout_frames=None):
    if frames is None and type(chunks) is int:
        return chunks  # Fixed-count replay adapters without a batch.
    if frames.ndim == 5:
        count = _chunks_for_length(frames.size(1), chunks, rc1_streaming_rollout, rollout_frames)
        if count is not None:
            return count
    raise ValueError(_FRAME_ERROR)


def _prepare_chunk(frames, prompt, valid_frame_mask=None, valid_objects=None, *,
                   context_frame_mask=None, label_valid_mask=None, ignore_pixel_mask=None, rollout_chunks=1,
                   rc1_streaming_rollout=False, rollout_frames=None):
    """Decode failures end the causal prefix. Missing annotations do not."""
    if type(rollout_chunks) is not int:
        rollout_chunks = _normalize_rollout_chunks(rollout_chunks)
    _check_rollout_options(rollout_chunks, rc1_streaming_rollout, rollout_frames)
    _resolve_chunks(frames, rollout_chunks, rc1_streaming_rollout=rc1_streaming_rollout, rollout_frames=rollout_frames)
    if frames.size(2) != 3:
        raise ValueError(_FRAME_ERROR)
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


def _rollout_length(chunks, rollout_frames=None, *, rc1_streaming_rollout=False):
    _check_rc1_streaming_rollout(rc1_streaming_rollout)
    if type(chunks) is not int or chunks not in _CHUNK_COUNTS:
        raise ValueError(_CHUNK_ERROR)
    if rollout_frames is None:
        return 16 * chunks
    if (type(rollout_frames) is not int
            or _chunks_for_length(rollout_frames, chunks, rc1_streaming_rollout) is None):
        raise ValueError("rollout_frames must match rollout_chunks (24 requires rc1_streaming_rollout=True)")
    return rollout_frames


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


def _ablation_settings(freeze, sink, bias, sink_scale, freeze_scale=1.0):
    bias = _ablation_scalar(bias, "gdn2_l5_occ_freeze_init_bias")
    sink_scale = _ablation_scalar(sink_scale, "qm_absent_null_sink_lr_scale", positive=True)
    freeze_scale = _ablation_scalar(freeze_scale, "gdn2_l5_occ_freeze_lr_scale", positive=True)
    if not freeze and freeze_scale != 1.:
        raise ValueError("gdn2_l5_occ_freeze_lr_scale requires gdn2_l5_soft_occ_freeze")
    if not freeze and bias != 0.:
        raise ValueError("gdn2_l5_occ_freeze_init_bias requires gdn2_l5_soft_occ_freeze")
    if not sink and sink_scale != 1.:
        raise ValueError("qm_absent_null_sink_lr_scale requires qm_absent_null_sink")
    return bias, sink_scale, freeze_scale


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
        elif name in _FREEZE_NAMES:
            vars(module).pop("_g65_occ_freeze_lr_scale", None)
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


_freeze_lr_scale = g63b._freeze_lr_scale
_tag_freeze = g63b._tag_freeze
_ABLATION_TAGS = ("_lr_scale", "_muon_lr_scale", "_no_weight_decay", "_g65_ablation_param")


def _sink_lr_scale(qm):
    scale = g63b._sink_lr_scale(qm)
    token = getattr(qm, "absent_null_sink", None)
    for name in ("_lr_scale", "_muon_lr_scale"):
        if _ablation_scalar(getattr(token, name, scale), name, positive=True) != scale:
            raise ValueError("inconsistent qm_absent_null_sink_lr_scale across sink tags")
    return scale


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


def _register_soft_freeze(raw, *, init_bias=0.0, lr_scale=1.0, tensors=None):
    lr_scale = _ablation_scalar(lr_scale, "gdn2_l5_occ_freeze_lr_scale", positive=True)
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
        if source is not None:
            with torch.no_grad():
                param.copy_(source.reshape_as(param))
    _tag_freeze(mixer, lr_scale)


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


def _soft_freeze(raw, stack=None, *, tensors=None, init_bias=0.0, lr_scale=1.0):
    block = _freeze_block(raw)
    mixer, mid = block.mixer, raw.mid_corr_block
    # Track the weights of a newly enabled gate even when DDP already owns them.
    installed = []
    for key in _FREEZE_NAMES:
        existing = mixer._parameters.get(key) is not None
        if not mixer.use_occ_freeze or not existing:
            installed.append(f"blocks.5.mixer.{key}")
    if stack is not None:
        slots = _ablation_slots(mixer, _FREEZE_NAMES)
        if slots[0] or lr_scale != _freeze_lr_scale(mixer):
            _save_freeze_scale(stack, mixer)
        else:
            # Non-LR hints are borrowed even if a load commits a new scale.
            temporary = ExitStack()
            _save_attribute(temporary, mixer, "_g65_occ_freeze_lr_scale")
            for key in _FREEZE_NAMES:
                param = getattr(mixer, key)
                for attr in ("_no_weight_decay", "_g65_ablation_param"):
                    _save_attribute(stack, param, attr)
                for attr in ("_lr_scale", "_muon_lr_scale"):
                    _save_attribute(temporary, param, attr)

            def restore_tags():
                if getattr(mixer, "_g65_occ_freeze_lr_scale", lr_scale) == lr_scale:
                    temporary.close()

            stack.callback(restore_tags)
        if slots[0]:
            stack.callback(_restore_slots, mixer, slots)
    _register_soft_freeze(raw, init_bias=init_bias, lr_scale=lr_scale, tensors=tensors)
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

    With matched FP32 operations and reduction order, these T=1 transitions
    match G28B2SlimB128MStreamEngine at 0.0 ULP. Chunk boundaries detach
    history without changing its values. For a fixed dtype and execution
    path, streaming T=16 and T=24 therefore match the corresponding rc=3
    T=48 prefix at 0.0 ULP, including in BF16.

    G28's CUDA inference path (w_qkv_cat, g28b2_hyena_t1_pre_fft,
    ks_ri_cufft/nvsubq and g28b2_hyena_t1_post_fft) has no autograd backward.
    Fusion changes rounding points, so the matched-op result does not
    imply bitwise deployment parity. The same training/eval difference
    applies to rc=3 and rc=4. CUDA BF16 mask-logit differences of ~0.06-0.25
    are <1% of the full [-18, +18] span, versus 12.28 for parallel T=16.
    """

    def __init__(self, raw, freeze=False, controller=None):
        from gb300_speedup_lab.walnut_h4k4_lab import stateful_streaming_128m as ss
        self.ss = ss
        self.g = g = g63b._provider()
        self.model = raw
        self.freeze = freeze
        self._controller = None if controller is None else dict(controller)
        ctrl = _normalize_rollout_controller(controller)
        pool = ctrl.pop("pool_kv")
        self.cfg = g.G28B2StreamConfig(**ctrl,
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
        # G28 writes both confidences in place after attention. Preserve
        # the storage saved by gather and square without detaching history.
        st = self.mf_state
        st.conf_bank = st.conf_bank.clone()
        st.best_conf = st.best_conf.clone()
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
        if (grad and self.cfg.zero_copy_kv and kh.is_cuda and _sm103(kh.device) and self.model.training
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
        q_occ = quality
        if (self.cfg.qm_vis_gate or self.cfg.mf_delayed_rel) and self.cfg.quality_mode != "occ_fg_conf":
            q_occ = g.g28b2_frame_quality(mask, occ, mode="occ_fg_conf", prompt_area=self._prompt_area_t)
            if finite is not None:
                q_occ = torch.where(finite, q_occ, 0.)
        if not self.step_idx:
            quality = torch.ones_like(quality)
            if self.cfg.mf_delayed_rel:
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
                carry = q.float()
                if self.cfg.qm_vis_gate:
                    vis = (occ.sigmoid() * q_occ[:, None, None]).nan_to_num().clamp(0, 1)
                    carry = torch.lerp(prev.float(), carry, vis)
                if self.cfg.qm_prompt_alpha and self.step_idx > 15:
                    carry = torch.lerp(carry, self.qm_seed.float(), self.cfg.qm_prompt_alpha)
                if self._controller is not None:
                    carry = carry.to(prev.dtype)
                    ok = ok & g._finite_rows(carry)
                self.qm_state = torch.where(ok[:, None, None], carry.to(prev.dtype), prev)
            if self.mf_state is not None and self.cfg.mf_delayed_rel:
                a = anchor[..., 0].float().flatten(1)
                p = F.interpolate(mask[:, 0].float().sigmoid(), size=anchor.shape[2:4], mode="area").flatten(1)
                dice = 2 * (a * p).sum(1) / (a + p).sum(1).clamp_min(1e-6)
                self.mf_reliability = (q_occ * dice).nan_to_num().clamp(0, 1)
                mf = self.mf_state
                mf.conf_bank = torch.where(mf.step_bank == self.step_t, self.mf_reliability[:, None], mf.conf_bank)
            bank.phys = bank.phys.contiguous()
            plan = bank.plan_commit(
                quality, self.step_t, policy=self.cfg.kv_policy, protect_recent=self.cfg.protect_recent,
                min_gap=self.cfg.mem_min_gap, num_key=self.cfg.num_key,
                min_commit_qual=self.cfg.min_commit_qual, zero_copy=self.cfg.zero_copy_kv, admissible=finite)
            if not self.cfg.zero_copy_kv and not plan.get("noop"):
                # G28 copies the spare into the evicted slot only at saturation.
                # Keep prior attention inputs intact for backward. A -1 hits no slot.
                grid = torch.arange(14, device=quality.device, dtype=torch.int64).view(1, 1, 14, 1, 1)
                hit = grid == plan["p"].view(-1, 1, 1, 1, 1)

                def commit(t):
                    spare = t[:, :, 14:15]
                    return torch.cat((torch.where(hit, spare, t[:, :, :14]), spare), 2)

                for i, (pk, pv, sk, sv) in list(self.kv.items()):
                    if sk is not None:
                        self.kv[i] = pk, pv, commit(sk), commit(sv)
            if self.ic2_slots is not None and self.cfg.ic2_slot_aligned and not plan.get("noop"):
                ds = self.dec_state
                obs = torch.cat((ds.ic2_fg_dyn_num, ds.ic2_fg_dyn_den, ds.ic2_bg_dyn_num, ds.ic2_bg_dyn_den), 1)
                slots = self.ic2_slots
                kept = slots.gather(1, plan["keep"][:, :, None].expand(-1, -1, slots.size(2)))
                self.ic2_slots = torch.where(plan["accept"][:, :, None], torch.cat((kept, obs[:, None]), 1), slots)
            if not plan.get("noop"):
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
            self.engines = [_Rollout(self.model, self.freeze, self._controller) for _ in range(count)]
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
            raw, freeze, controller = self.model, self.freeze, self._controller
            self.close()
            self.__init__(raw, freeze, controller)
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
            self.slot = self.bank.staging_slot(self.cfg.zero_copy_kv)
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

    def __init__(self, bridge, targets=None, *, fwd_kd=None):
        self.fwd_kd = fwd_kd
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
                     gate_counts_out=self.bridge._last_kd_gate_counts,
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
        with self._lease._lock, self.bridge._count_stairs(), self.bridge._count_kd_gates(self.fwd_kd), ExitStack() as stack:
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
    # Thread-local mode keeps strict capture validation on the capturing thread
    # while allowing background host prefetchers (e.g. G67's worker waiting on
    # copy_done_event) to run without invalidating a multi-chunk capture.
    kwargs.setdefault("capture_error_mode", "thread_local")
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


_ABLAT_GROUP_SEQ = itertools.count(1)


def _snapshot_rate(rate):
    return rate.detach().clone() if torch.is_tensor(rate) else rate


def _check_scaled_rate(checks, group, name, source):
    scaled = checks.rate(group[name], name)
    if source > 0 and scaled == 0:
        raise ValueError(f"scaled {name} underflowed to zero from positive source rate")


def apply_g65_ablation_lr_scales(param_groups):
    """Split tagged parameters before optimizer construction, preserving group options."""
    checks = _OptimizerChecks()
    groups = []
    for group in param_groups:
        sources = {name: checks.rate(group[name], name) for name in ("lr", "base_lr", "initial_lr")
                   if name in group}
        if "lr" in sources:
            sources.setdefault("base_lr", sources["lr"])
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
                          base_lr=group.get("base_lr", group["lr"]) * scale, _lr_scale_applied=True,
                          _g65_parent_lr_ratio=scale)
            if names is not None:
                single["param_names"] = [names[i]]
            if "initial_lr" in group:
                single["initial_lr"] = group["initial_lr"] * scale
            if managed:
                # Without names, only the sink is a vector of query width.
                sink = names[i].rsplit(".", 1)[-1] == "absent_null_sink" if named_ablation else param.numel() > 1
                single.update(weight_decay=0., _g65_ablation_lr_scale=scale,
                              _g65_ablation_kind="sink" if sink else "freeze")
            for name, source in sources.items():
                _check_scaled_rate(checks, single, name, source)
            tagged.append(single)
        if tagged:
            # Keep source identity even when there is no ordinary parent left.
            token = f"g65_src_{next(_ABLAT_GROUP_SEQ)}"
            for single in tagged:
                single["_g65_source_group_id"] = token
        if ordinary or not tagged:
            stock = group
            if tagged or not isinstance(group["params"], (list, tuple)):
                stock = dict(group, params=[params[i] for i in ordinary])
            if tagged and names is not None:
                stock["param_names"] = [names[i] for i in ordinary]
            if "lr" in stock and "base_lr" not in stock:
                stock = dict(stock, base_lr=_snapshot_rate(stock["lr"]))
            if tagged:
                stock["_g65_source_group_id"] = token
            groups.append(stock)
        else:
            # A scheduler may add initial_lr later and mutate lr in place.
            for single in tagged:
                if "_g65_ablation_kind" in single:
                    single["_g65_standalone_ablation"] = True
                single["_g65_parent_rates"] = dict(
                    base_lr=_snapshot_rate(group.get("base_lr", group["lr"])),
                    initial_lr=_snapshot_rate(group.get("initial_lr", group["lr"])))
        groups.extend(tagged)
    return groups


def _sync_ablation_tags_from_model(model):
    # Parameter deepcopy drops custom attributes. Validate both owners
    # before restoring any missing tags from surviving module metadata.
    model = _raw(model)
    raw = _raw(getattr(model, "student", model))
    qm, _, mixer = g63b._ablation_parts(raw)
    live = _registered_ablations(raw)
    sink = _sink_lr_scale(qm) if live["qm_absent_null_sink"] else None
    freeze = _freeze_lr_scale(mixer) if live["gdn2_l5_soft_occ_freeze"] else None
    if sink is not None:
        g63b._tag_sink(qm, sink)
    if freeze is not None:
        _tag_freeze(mixer, freeze)


def build_g65_ablation_adamw_param_groups(model, *, lr, weight_decay=0.0):
    """Build AdamW groups for the trainable parameters of a student or bridge."""
    _OptimizerChecks().rate(lr, "lr")
    if isinstance(model, Stage3TrainAccelBridge):
        model = model.trainable
    _sync_ablation_tags_from_model(model)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    groups = apply_g65_ablation_lr_scales([dict(params=list(trainable.values()), param_names=list(trainable),
                                              lr=lr, weight_decay=weight_decay)])
    for group in groups:
        del group["param_names"]
    return groups


_NATIVE_MUON_MODULE = None
_NATIVE_MUON_LOCK = threading.Lock()
_MUON_STAMP = ContextVar("g65_muon_stamp", default=None)
_MUON_LEDGER_LOCK = threading.Lock()
_MUON_ROLE_KEYS = ("use_muon", "is_new_module", "is_backbone", "is_projector")


class _MuonBuildLedger(weakref.WeakKeyDictionary):
    # Stock weakref equality invokes Tensor.__eq__, which is elementwise.
    def setdefault(self, key, default=None):
        return self.data.setdefault(WeakIdRef(key, self._remove), default)

    def get(self, key, default=None):
        return self.data.get(WeakIdRef(key), default)


_MUON_BUILD_LEDGER = _MuonBuildLedger()
_MUON_BUILD_SUMMARY = _MuonBuildLedger()
_AMBIGUOUS_FAMILY = object()
_UNREADABLE_PEAK = object()


def _is_cuda_capturing():
    return torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()


def _muon_role_signature(buckets):
    return frozenset((ref, b[1]) for b in buckets for ref in b[0])


def _peaks_close(a, b):
    if a is _UNREADABLE_PEAK or b is _UNREADABLE_PEAK:
        return False
    if a == b:
        return True
    return (isinstance(a, Real) and isinstance(b, Real) and not isinstance(a, bool) and not isinstance(b, bool)
            and a > 0 and b > 0 and math.isclose(a, b, rel_tol=1e-6, abs_tol=0.))


class _MuonBuildSummary:
    """Retain membership and conflicting peaks after detailed builds age out."""

    def __init__(self):
        self.built_param_sets = set()
        self.overflow_built = False
        self.role_signatures = set()
        self.family_peaks = {}
        self.overflow_ambiguous = False

    def record_prebuilt(self, membership, signature, profiles):
        if not self.overflow_built:
            if len(self.built_param_sets) >= 16 and membership not in self.built_param_sets:
                self.built_param_sets = {entry for entry in self.built_param_sets
                                         if all(r() is not None for r in entry[0])}
            if len(self.built_param_sets) >= 64 and membership not in self.built_param_sets:
                self.overflow_built = True
            else:
                self.built_param_sets.add(membership)
        if self.overflow_ambiguous:
            return
        if len(self.role_signatures) >= 4096 and signature not in self.role_signatures:
            self.overflow_ambiguous = True
            return
        self.role_signatures.add(signature)
        for matrix, profile in profiles:
            key = signature, matrix
            prior = self.family_peaks.setdefault(key, profile)
            if prior is not _AMBIGUOUS_FAMILY and prior != profile:
                self.family_peaks[key] = _AMBIGUOUS_FAMILY

    def record(self, buckets, refs):
        built_set = frozenset(refs)
        aux_set = frozenset(ref for b in buckets if not b[1][0] for ref in b[0])
        bucket_sets = frozenset(b[0] for b in buckets if len(b[0]) > 1)
        signature = _muon_role_signature(buckets)
        profiles = tuple(
            (matrix, profile) for matrix in (False, True)
            if (profile := frozenset((ref, b[2]) for b in buckets if b[1][0] is matrix and b[2] is not None
                                     for ref in b[0])))
        self.record_prebuilt((built_set, aux_set, bucket_sets), signature, profiles)


def _has_muon_build_history(groups):
    if not all(isinstance(g, dict) and isinstance(g.get("params"), (list, tuple))
               and all(torch.is_tensor(p) for p in g["params"]) for g in groups):
        return False
    refs = frozenset(WeakIdRef(p) for group in groups for p in group["params"])
    if not refs:
        return False
    with _MUON_LEDGER_LOCK:
        for ref in refs:
            summary = _MUON_BUILD_SUMMARY.get(ref())
            if summary is None:
                continue
            if summary.overflow_built or any(
                    len(refs & built) * 2 >= len(built)
                    or (len(aux) >= 4 and len(refs & aux) * 2 >= len(aux))
                    or any(b <= refs or (len(b) >= 8 and len(refs & b) * 2 >= len(b)) for b in buckets)
                    for built, aux, buckets in summary.built_param_sets):
                return True
        return False


def _muon_roles(group):
    return tuple(group.get(k) for k in _MUON_ROLE_KEYS)


def _group_build_fingerprint(group):
    return (frozenset(WeakIdRef(p) for p in group["params"]), _muon_roles(group),
            _initial_base_lr(group, allow_device=not _is_cuda_capturing()),
            group.get("_g65_backbone_lr_scale"), group.get("_g65_respect_param_lr_scale"),
            group.get("new_module_lr_scale") if group.get("is_new_module") else None,
            group.get("_g65_ablation_lr_scale"))


def _record_muon_build(groups, meta, *, buckets=None):
    anchor = next((p for g in groups for p in g["params"]), None)
    if anchor is None:
        return
    if buckets is None:
        buckets = tuple(map(_group_build_fingerprint, groups))
    param_to_bucket = {ref: idx for idx, bucket in enumerate(buckets) for ref in bucket[0]}
    built_set = frozenset(param_to_bucket)
    aux_set = frozenset(ref for b in buckets if not b[1][0] for ref in b[0])
    bucket_sets = frozenset(b[0] for b in buckets if len(b[0]) > 1)
    membership = built_set, aux_set, bucket_sets
    signature = _muon_role_signature(buckets)
    # A decay-only split or permutation preserves every parameter's peak.
    profiles = tuple(
        (matrix, profile) for matrix in (False, True)
        if (profile := frozenset((ref, b[2]) for b in buckets if b[1][0] is matrix and b[2] is not None
                                 for ref in b[0])))
    entry = meta[:3], buckets, param_to_bucket
    with _MUON_LEDGER_LOCK:
        for ref in built_set:
            if (param := ref()) is not None:
                _MUON_BUILD_SUMMARY.setdefault(param, _MuonBuildSummary()).record_prebuilt(
                    membership, signature, profiles)
        history = _MUON_BUILD_LEDGER.setdefault(anchor, [])
        history[:] = [old for old in history if old != entry and all(ref() is not None for ref in old[2])][-1023:]
        history.append(entry)


def _match_muon_build_ledger(groups):
    """Accept permutations and splits, never a merge across original buckets."""
    unmatched = None, frozenset()
    if not all(isinstance(g, dict) and isinstance(g.get("params"), (list, tuple)) and g["params"]
               and all(type(g.get(k)) in (type(None), bool) for k in _MUON_ROLE_KEYS)
               and all(torch.is_tensor(p) for p in g["params"]) for g in groups):
        return unmatched
    candidates = tuple(map(_group_build_fingerprint, groups))
    if any(isinstance(value, (torch.Tensor, np.ndarray)) for bucket in candidates for value in bucket[3:]):
        return unmatched
    refs = {ref for bucket in candidates for ref in bucket[0]}
    if len(refs) != sum(len(g["params"]) for g in groups):
        return unmatched
    # The original anchor may now be in any fragment or position.
    signature = _muon_role_signature(candidates)
    profiles = {False: set(), True: set()}
    with _MUON_LEDGER_LOCK:
        history = [entry for ref in refs for entry in _MUON_BUILD_LEDGER.get(ref(), ())]
        for ref in refs:
            summary = _MUON_BUILD_SUMMARY.get(ref())
            if summary is None:
                continue
            for matrix in profiles:
                profile = (_AMBIGUOUS_FAMILY if summary.overflow_ambiguous else
                           summary.family_peaks.get((signature, matrix)))
                if profile is not None:
                    profiles[matrix].add(profile)
    matches = []
    for meta, buckets, lookup in history:
        if len(refs) != len(lookup) or not refs.issubset(lookup) or any(ref() is None for ref in lookup):
            continue
        for members, roles, rate, bb, respect, new, ab in candidates:
            idx = lookup[next(iter(members))]
            saved = buckets[idx]
            if roles != saved[1] or any(lookup[ref] != idx for ref in members):
                break
            # A first public bind can materialize the builder's implicit new scale.
            if (not _peaks_close(rate, saved[2]) or (bb, respect, ab) != (saved[3], saved[4], saved[6])
                    or (new != saved[5] and not (saved[5] is None and roles[1] and new == meta[2]))):
                break
        else:
            matches.append(meta)
    if not matches:
        return unmatched
    matched = tuple(field[0] if len(set(field)) == 1 else None for field in zip(*matches, strict=True))
    return matched, frozenset(matrix for matrix, peaks in profiles.items()
                              if _AMBIGUOUS_FAMILY in peaks or len(peaks) > 1)


def _check_matched_build(origin, bb, respect, new_scale):
    matched = origin.get("matched_build")
    if matched is None:
        return
    m_bb, m_respect, m_new = matched
    if m_bb is not None and bb is not None and not math.isclose(bb, m_bb, rel_tol=1e-6):
        raise ValueError("conflicting optimizer backbone_lr_scale")
    if m_respect is not None and respect is not None and respect is not m_respect:
        raise ValueError("conflicting optimizer respect_param_lr_scale")
    if m_new is not None and new_scale is not None and not math.isclose(new_scale, m_new, rel_tol=1e-6):
        raise ValueError("conflicting optimizer new_module_lr_scale")


class _MuonParamList(list):
    __slots__ = ("_g65_build_meta",)

    def __init__(self, params, meta):
        super().__init__(params)
        self._g65_build_meta = meta

    def copy(self):
        return type(self)(self, self._g65_build_meta)

    __copy__ = copy

    def __reduce__(self):
        return list, (list(self),)


class _MuonGroupDict(dict):
    __slots__ = ("_g65_build_meta",)

    def __init__(self, group, meta):
        super().__init__(group)
        self._g65_build_meta = meta

    def copy(self):
        return type(self)(self, self._g65_build_meta)

    __copy__ = copy

    def __reduce__(self):
        return dict, (dict(self),)


def _muon_build_provenance(groups):
    """A plain split loses metadata. A contradicted build record invalidates the whole optimizer."""
    build = None
    missing = invalidated = False
    for group in groups:
        if isinstance(group, _MuonGroupDict):
            meta, rate, refs, orig_roles = group._g65_build_meta
            params = group.get("params")
            if isinstance(params, _MuonParamList) and params._g65_build_meta is not group._g65_build_meta:
                invalidated = True
        elif isinstance(group, dict) and isinstance(group.get("params"), _MuonParamList):
            params = group["params"]
            meta, rate, refs, orig_roles = params._g65_build_meta
        else:
            missing = True
            continue
        if not isinstance(params, (tuple, list)) or not Counter(map(id, params)) <= Counter(
                id(p) for ref in refs if (p := ref()) is not None):
            invalidated = True
        elif len(params) < len(refs):
            missing = True
        if (any(type(group.get(k)) is not bool for k in _MUON_ROLE_KEYS if k in group)
                or _muon_roles(group) != orig_roles
                or not _peaks_close(_initial_base_lr(group, allow_device=not _is_cuda_capturing()), rate)
                or (build is not None and meta[3] is not build[3])
                or group.get("_g65_respect_param_lr_scale", meta[1]) is not meta[1]):
            invalidated = True
        for key, expected in (("_g65_backbone_lr_scale", meta[0]), ("new_module_lr_scale", meta[2])):
            if key == "new_module_lr_scale" and not group.get("is_new_module"):
                continue
            value = group.get(key, expected)
            if isinstance(value, bool) or not isinstance(value, Real) or value != expected:
                invalidated = True
        build = meta
    if invalidated or missing or build is None:
        return None, invalidated
    return build[:3], False


def _muon_build_meta(groups):
    return _muon_build_provenance(groups)[0]


def _verified_muon_split(groups):
    """Recover a wrapped build only if all groups partition the original buckets without alteration."""
    if not all(isinstance(g, dict) for g in groups):
        return None
    build = None
    for group in groups:
        if isinstance(group, _MuonGroupDict):
            rec = group._g65_build_meta
        elif isinstance(group.get("params"), _MuonParamList):
            rec = group["params"]._g65_build_meta
        else:
            continue
        meta = rec[0]
        if build is not None and meta[3] is not build[3]:
            return None
        build = meta
    if build is None or not isinstance(build[4], tuple):
        return None
    orig_buckets = build[4]
    orig_param_to_bucket = {}
    for bi, bucket in enumerate(orig_buckets):
        for ref in bucket[0]:
            p = ref()
            if p is None:
                return None
            orig_param_to_bucket[id(p)] = bi
    seen = set()
    for group in groups:
        params = group.get("params")
        if (not isinstance(params, (list, tuple)) or not params
                or not all(type(group.get(k)) in (type(None), bool) for k in _MUON_ROLE_KEYS)):
            return None
        fingerprint = _group_build_fingerprint(group)[1:]
        if any(isinstance(v, (torch.Tensor, np.ndarray)) for v in fingerprint[2:]):
            return None
        bucket_idx = None
        for p in params:
            pid = id(p)
            bi = orig_param_to_bucket.get(pid)
            if bi is None or pid in seen or (bucket_idx is not None and bi != bucket_idx):
                return None
            seen.add(pid)
            bucket_idx = bi
        expected = orig_buckets[bucket_idx][1:]
        if expected[0][1] and expected[4] is None and fingerprint[4] == build[2]:
            expected = (*expected[:4], build[2], expected[5])
        if (not _peaks_close(expected[1], fingerprint[1])
                or (expected[0], *expected[2:]) != (fingerprint[0], *fingerprint[2:])):
            return None
    return build[:3] if len(seen) == len(orig_param_to_bucket) else None


def _muon_origin_provenance(groups):
    # Fingerprinting and origin capture must observe the same rate and device value.
    # Preserve the caller's wrappers and leave the live schedule untouched.
    captured_base = {}
    groups = list(groups)
    allow_device = not _is_cuda_capturing()
    for i, group in enumerate(groups):
        if isinstance(group, dict) and ("base_lr" in group or "lr" in group):
            rate = _initial_base_lr(group, allow_device=allow_device)
            captured_base[i] = rate
            if torch.is_tensor(group.get("base_lr")) or torch.is_tensor(group.get("lr")):
                groups[i] = group.copy()
                groups[i]["base_lr" if "base_lr" in group else "lr"] = rate
    meta, invalidated = _muon_build_provenance(groups)
    matched, ambiguous = None, ()
    has_any_wrapper = any(
        isinstance(g, _MuonGroupDict) or (isinstance(g, dict) and isinstance(g.get("params"), _MuonParamList))
        for g in groups)
    if meta is None and not invalidated:
        if has_any_wrapper:
            meta = _verified_muon_split(groups)
            if meta is None:
                invalidated = True
        else:
            matched, ambiguous = _match_muon_build_ledger(groups)
    role_keys = ("is_new_module", "is_backbone", "_lr_scale_applied",
                 "_g65_backbone_lr_scale", "_g65_respect_param_lr_scale")
    raw_role_keys = any(isinstance(g, dict) and any(k in g for k in role_keys) for g in groups)
    return dict(build_meta=meta, matched_build=matched, invalidated=invalidated, ambiguous_families=ambiguous,
                captured_base=captured_base,
                has_role_keys=raw_role_keys or meta is not None or matched is not None or _has_muon_build_history(groups))


def _instrument_muon(module):
    cls = module.MuonWithAuxAdamW
    build = module.build_muon_param_groups
    if not getattr(build, "_g65_instrumented", False):
        @wraps(build)
        def build_groups(*args, **kwargs):
            groups = build(*args, **kwargs)
            stamp = _MUON_STAMP.get()
            if stamp is not None:
                _stamp_muon_groups(groups, **stamp)
            buckets = tuple(map(_group_build_fingerprint, groups))
            meta = (float(kwargs.get("backbone_lr_scale", 1.)), bool(kwargs.get("respect_param_lr_scale", False)),
                    float(kwargs.get("new_module_lr_scale", 1.)), object(), buckets)
            _record_muon_build(groups, meta, buckets=buckets)
            wrapped = []
            for group in groups:
                record = (meta, _initial_base_lr(group), tuple(weakref.ref(p) for p in group["params"]),
                          _muon_roles(group))
                group["params"] = _MuonParamList(group["params"], record)
                wrapped.append(_MuonGroupDict(group, record))
            return wrapped

        build_groups._g65_instrumented = True
        module.build_muon_param_groups = build_groups

    init, load = cls.__init__, cls.load_state_dict
    if getattr(init, "_g65_instrumented", False):
        return

    @wraps(init)
    def initialize(self, params, *args, **kwargs):
        # Optimizer.add_param_group replaces each group's params with a plain list.
        provenance = {}
        saved = []
        missing_base = ()
        if not isinstance(params, (torch.Tensor, set)):
            params = list(params)
            missing_base = tuple(i for i, g in enumerate(params)
                                 if isinstance(g, dict) and "base_lr" not in g and "lr" in g)
            provenance = _muon_origin_provenance(params)
            saved = [(group, group["params"]._g65_build_meta) for group in params
                     if isinstance(group, dict) and isinstance(group.get("params"), _MuonParamList)]
        init(self, params, *args, **kwargs)
        for group, param_meta in saved:
            if isinstance(group.get("params"), list) and not isinstance(group["params"], _MuonParamList):
                group["params"] = _MuonParamList(group["params"], param_meta)
        if missing_base and (provenance.get("build_meta") is not None or provenance.get("matched_build") is not None):
            captured = provenance.get("captured_base", {})
            for i in missing_base:
                if i < len(self.param_groups) and isinstance(captured.get(i), float):
                    self.param_groups[i]["base_lr"] = captured[i]
        _capture_muon_origin(self, **provenance)

    @wraps(load)
    def restore(self, *args, **kwargs):
        if not hasattr(self, "_g65_origin"):
            _capture_muon_origin(self, recovering=True, **_muon_origin_provenance(self.param_groups))
        _maybe_adopt_paused_schedule(self, self.param_groups, _initial_snapshots(self))
        self._g65_loaded_state_dict = True

        # Observe the effective checkpoint after user hooks and before native
        # loading fills omissions and normalizes use_muon to bool.
        invalid_role = False

        def inspect_roles(opt, checkpoint):
            nonlocal invalid_role
            expected = getattr(opt, "_g65_origin", {}).get("roles", ())
            groups = checkpoint.get("param_groups") if isinstance(checkpoint, Mapping) else None
            if (not isinstance(groups, Sized) or not isinstance(groups, Iterable)
                    or isinstance(groups, (str, bytes, bytearray, Mapping))):
                return
            materialized = groups if isinstance(groups, Sequence) else list(groups)
            if len(materialized) == len(expected):
                invalid_role = any(
                    isinstance(group, Mapping) and (key in group or role[index] is not None)
                    and type(group.get(key)) is not bool
                    for group, role in zip(materialized, expected, strict=True)
                    for index, key in ((0, "use_muon"), (3, "is_projector")))
            if materialized is not groups:
                return {**checkpoint, "param_groups": materialized}

        # Plain native optimizers keep their temporary load hooks scoped to the load.
        refresh = (nullcontext() if getattr(self, "_g65_fused_scalars_hooked", False)
                   else self.register_load_state_dict_post_hook(_refresh_fused_scalars))
        with self.register_load_state_dict_pre_hook(inspect_roles), refresh:
            result = load(self, *args, **kwargs)
        self._g65_missing_muon_role = invalid_role
        return result

    initialize._g65_instrumented = True
    cls.__init__, cls.load_state_dict = initialize, restore


def _load_native_muon():
    """Resolve native Muon without putting a second src package on sys.path."""
    global _NATIVE_MUON_MODULE
    with _NATIVE_MUON_LOCK:
        muon = _NATIVE_MUON_MODULE
        if muon is None:
            try:
                from src.optim import muon
            except ImportError:
                muon = None
            if not (hasattr(muon, "build_muon_optimizer") and hasattr(muon, "MuonWithAuxAdamW")):
                path = Path(__file__).resolve().parents[2] / "hyena_attn_128m/src/optim/muon.py"
                if not path.is_file():
                    raise ImportError(f"cannot find native Muon at {path}")
                name = "_g65_native_muon"
                muon = sys.modules.get(name)
                if muon is None:
                    spec = importlib.util.spec_from_file_location(name, path)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    muon = sys.modules.setdefault(name, module)
            _NATIVE_MUON_MODULE = muon
        for module in (muon, sys.modules.get("src.optim.muon"), sys.modules.get("_g65_native_muon")):
            if hasattr(module, "MuonWithAuxAdamW") and hasattr(module, "build_muon_param_groups"):
                _instrument_muon(module)
        return muon


def _optimizer_structure(groups):
    # Tokens change across processes. Only the equivalence classes must survive a resume.
    sources, partition, roles = {}, [], []
    for index, group in enumerate(groups):
        token = group.get("_g65_source_group_id")
        source = None if token is None else sources.setdefault(token, index)
        partition.append((source, group.get("_g65_standalone_ablation") is True,
                          group.get("_g65_ablation_kind")))
        roles.append(tuple(None if key not in group else bool(group[key]) for key in _MUON_ROLE_KEYS)
                     + (tuple(id(p) for p in group["params"]),))
    return tuple(partition), tuple(roles)


def _initial_key_lr(group, key, *, allow_device=True):
    value = group.get(key)
    if value is None:
        return None
    if torch.is_tensor(value):
        if (value.numel() != 1 or value.layout != torch.strided or value.is_meta or torch.is_complex(value)
                or value.dtype == torch.bool or isinstance(value, torch._subclasses.FakeTensor)):
            return _UNREADABLE_PEAK
        if (value.is_cuda or value.device.type != "cpu") and (
                not allow_device or _is_cuda_capturing() or value.device.type not in ("cpu", "cuda")):
            return _UNREADABLE_PEAK
        value = value.detach().item()
    if isinstance(value, Real) and not isinstance(value, bool):
        value = float(value)
        if math.isfinite(value):
            return value
    return _UNREADABLE_PEAK


def _initial_base_lr(group, *, allow_device=True):
    if "base_lr" not in group:
        return _initial_key_lr(group, "lr", allow_device=allow_device)
    base = _initial_key_lr(group, "base_lr", allow_device=allow_device)
    if base == 0. and "lr" in group:
        live = _initial_key_lr(group, "lr", allow_device=allow_device)
        if live is _UNREADABLE_PEAK or (live or 0.) != 0:
            return _UNREADABLE_PEAK
    return base


def _initial_schedule_lr(group, *, allow_device=True):
    return _initial_key_lr(group, "initial_lr", allow_device=allow_device)


def _initial_weight_decay(group, *, allow_device=True):
    if "weight_decay" not in group:
        return 0.
    return _initial_key_lr(group, "weight_decay", allow_device=allow_device)


def _construction_rates(groups, *, allow_device, captured_base=None):
    return (tuple(captured_base[i] if captured_base and i in captured_base else
                  _initial_base_lr(g, allow_device=allow_device) for i, g in enumerate(groups)),
            tuple(_initial_schedule_lr(g, allow_device=allow_device) for g in groups))


def _initial_snapshots(optimizer):
    origin = getattr(optimizer, "_g65_origin", {})
    return (getattr(optimizer, "_g65_bound_initial_base_lrs", origin.get("initial_base_lrs")),
            getattr(optimizer, "_g65_bound_initial_schedule_lrs", origin.get("initial_schedule_lrs")))


def _maybe_adopt_paused_schedule(optimizer, groups, snapshots, *, commit=True):
    """Only a pristine paused destination can supply a scheduler peak after construction."""
    base, schedule = snapshots
    if (getattr(optimizer, "_g65_loaded_state_dict", False) or base is None or getattr(optimizer, "state", None)
            or any(v is _UNREADABLE_PEAK or (v or 0.) > 0 for v in base)
            or (schedule is not None and any(v is not None for v in schedule))
            or not any("initial_lr" in g for g in groups)):
        return snapshots
    allow_device = not _is_cuda_capturing()
    if any((_initial_key_lr(g, k, allow_device=allow_device) or 0.) != 0
           for g in groups for k in ("lr", "base_lr") if k in g):
        return snapshots
    schedule = tuple(_initial_schedule_lr(g, allow_device=allow_device) for g in groups)
    if commit:
        optimizer._g65_bound_initial_schedule_lrs = schedule
    return base, schedule


_G65_BOUND_ATTRS = (
    "_g65_bound_partition",
    "_g65_bound_roles",
    "_g65_bound_respect_param_lr_scale",
    "_g65_bound_backbone_lr_scale",
    "_g65_bound_new_module_lr_scale",
    "_g65_bound_initial_base_lrs",
    "_g65_bound_initial_schedule_lrs",
    "_g65_bound_initial_weight_decays",
)
_MISSING_ATTR = object()


def _snapshot_bound_attrs(optimizer):
    if optimizer is None:
        return None
    return {attr: getattr(optimizer, attr, _MISSING_ATTR) for attr in _G65_BOUND_ATTRS}


def _restore_bound_attrs(optimizer, snapshot):
    if optimizer is None or snapshot is None:
        return
    for attr, value in snapshot.items():
        if value is _MISSING_ATTR:
            if hasattr(optimizer, attr):
                delattr(optimizer, attr)
        else:
            setattr(optimizer, attr, value)


def _rollback_bound_attrs(optimizer, checks):
    if checks is None:
        return
    _restore_bound_attrs(optimizer, checks.rollback_bound)
    if optimizer is not None and checks.rollback_cache is not None:
        if checks.rollback_cache is _MISSING_ATTR:
            if hasattr(optimizer, "_g65_fused_scalars"):
                delattr(optimizer, "_g65_fused_scalars")
        else:
            optimizer._g65_fused_scalars = checks.rollback_cache
    checks.rollback_bound = None
    checks.rollback_cache = None
    checks.adopted_schedule = None


def _commit_adopted_schedule(optimizer, checks):
    if checks is None:
        return
    if checks.adopted_schedule is not None:
        optimizer._g65_bound_initial_schedule_lrs = checks.adopted_schedule
        checks.adopted_schedule = None
    checks.rollback_bound = None
    checks.rollback_cache = None


def _canonical_scale(value, *candidates, rel_tol=1e-6):
    if value is None:
        return None
    for candidate in candidates:
        if (candidate is not None and not torch.is_tensor(candidate)
                and not isinstance(candidate, bool)
                and isinstance(candidate, (int, float, np.integer, np.floating))):
            cand = float(candidate)
            if math.isfinite(cand) and math.isclose(value, cand, rel_tol=rel_tol):
                return cand
    return float(value)


def _unreadable_snapshot(snapshots):
    return any(v is _UNREADABLE_PEAK for rates in snapshots if rates is not None for v in rates)


def _resolved_initial_lrs(snapshots) -> tuple[tuple | None, bool]:
    """Use scheduler peaks for a paused build, never splice two different schedules."""
    if _unreadable_snapshot(snapshots):
        return None, True
    base, schedule = snapshots
    base_positive = base and any((r or 0.) > 0 for r in base)
    if base_positive and schedule is not None:
        for b, s in zip(base, schedule, strict=True):
            if s is None:
                continue
            if b is None or (b > 0) != (s > 0) or (b > 0 and not math.isclose(b, s, rel_tol=1e-6)):
                return None, True
    if not base_positive and schedule and any((r or 0.) > 0 for r in schedule):
        return schedule, False
    return base if base is not None else schedule, False


def _infer_across_snapshots(snapshots, fn, error_msg, *, structural=False):
    if _unreadable_snapshot(snapshots):
        raise ValueError(error_msg)
    inferred = None
    for index, rates in enumerate(snapshots):
        if not (structural and index == 0) and not (rates and any((r or 0.) > 0 for r in rates)):
            continue
        value = fn(rates)
        if value is None:
            continue
        if inferred is not None and (value is not inferred if isinstance(value, bool)
                                     else not math.isclose(value, inferred, rel_tol=1e-6)):
            raise ValueError(error_msg)
        inferred = value
    return inferred


def _muon_stamp(groups, name):
    values = []
    for group in groups:
        if "use_muon" not in group:
            continue
        value = group.get("_g65_" + name)
        if value is not None:
            if name == "respect_param_lr_scale":
                if type(value) is not bool:
                    raise ValueError("invalid optimizer respect_param_lr_scale")
            else:
                value = _ablation_scalar(value, name, positive=True)
        if values and values[0] != value:
            raise ValueError(f"inconsistent optimizer {name}")
        values.append(value)
    return values[0] if values else None


def _stamp_precision(raw):
    if torch.is_tensor(raw):
        if raw.is_floating_point():
            return -math.log2(torch.finfo(raw.dtype).eps)
        if raw.dtype != torch.bool and not raw.is_complex():
            return float(torch.iinfo(raw.dtype).bits)
        return -1.
    if isinstance(raw, np.floating):
        return -math.log2(float(np.finfo(raw.dtype).eps))
    if isinstance(raw, (int, float, np.integer)) and not isinstance(raw, bool):
        return 52.
    return -1.


def _initial_group_scale(groups, key, *, allow_device):
    if not groups or any(key not in g for g in groups):
        return None
    pairs = [(g[key], _initial_key_lr(g, key, allow_device=allow_device)) for g in groups]
    if any(v in (None, _UNREADABLE_PEAK) or v <= 0 for _, v in pairs):
        return None
    _, canonical = max(pairs, key=lambda item: _stamp_precision(item[0]))
    for raw, val in pairs:
        expected = _canonical_replay_scalar(raw, canonical)
        if expected is None or val != expected:
            return None
    return canonical


def _capture_muon_origin(optimizer, *, build_meta=None, matched_build=None, ambiguous_families=(),
                         invalidated=False, recovering=False, has_role_keys=False, captured_base=None):
    groups = optimizer.param_groups
    partition, roles = _optimizer_structure(groups)
    bb, respect, native_new = build_meta or (None, None, None)
    stamped_bb = any("_g65_backbone_lr_scale" in g for g in groups)
    stamped_respect = any("_g65_respect_param_lr_scale" in g for g in groups)
    new_groups = [g for g in groups if g.get("is_new_module") and "new_module_lr_scale" in g]
    trusted_stamps = (not invalidated) and (build_meta is not None or matched_build is not None)
    new = native_new if stamped_bb or stamped_respect else None
    if new_groups and trusted_stamps:
        new = _ablation_scalar(new_groups[0]["new_module_lr_scale"], "new_module_lr_scale", positive=True)
    # Without a construction snapshot, absence of a stamp at restore time
    # cannot establish that the original destination allowed omission.
    stamped_new = bool(new_groups) or (recovering and any(g.get("is_new_module") for g in groups))
    allow_device = not _is_cuda_capturing()
    base, schedule = _construction_rates(groups, allow_device=allow_device, captured_base=captured_base)
    base = tuple(
        _UNREADABLE_PEAK if b == 0. and "lr" in g and (
            (live := _initial_key_lr(g, "lr", allow_device=allow_device)) is _UNREADABLE_PEAK
            or (live or 0.) != 0)
        else b
        for b, g in zip(base, groups, strict=True))
    initial_new = _initial_group_scale(
        [g for g in groups if g.get("is_new_module")], "new_module_lr_scale", allow_device=allow_device)
    initial_bb = _initial_group_scale(
        [g for g in groups if "use_muon" in g], "_g65_backbone_lr_scale", allow_device=allow_device)
    optimizer._g65_origin = types.MappingProxyType(dict(
        invalidated=bool(invalidated), partition=partition, roles=roles,
        matched_build=matched_build, ambiguous_families=frozenset(ambiguous_families),
        has_role_keys=bool(has_role_keys or _has_muon_build_history(groups)),
        initial_schedule_lrs=schedule, initial_base_lrs=base,
        initial_weight_decays=tuple(_initial_weight_decay(g, allow_device=allow_device) for g in groups),
        initial_new_module_lr_scale=initial_new, initial_backbone_lr_scale=initial_bb,
        backbone_lr_scale=_muon_stamp(groups, "backbone_lr_scale") if stamped_bb and trusted_stamps else bb,
        respect_param_lr_scale=(_muon_stamp(groups, "respect_param_lr_scale")
                                if stamped_respect and trusted_stamps else respect),
        stamped_respect=stamped_respect, stamped_backbone=stamped_bb, stamped_new=stamped_new,
        g65_new_module_lr_scale=new, native_new_module_lr_scale=native_new))
    optimizer._g65_require_respect_stamp = stamped_respect
    optimizer._g65_require_backbone_stamp = stamped_bb
    optimizer._g65_require_new_stamp = stamped_new
    if allow_device:
        _setup_fused_scalars(optimizer, refresh=True)


try:
    _load_native_muon()
except ImportError:
    pass


def _optimizer_config(optimizer, name):
    value = getattr(optimizer, "_g65_bound_" + name, None)
    if value is None:
        key = "g65_new_module_lr_scale" if name == "new_module_lr_scale" else name
        value = getattr(optimizer, "_g65_origin", {}).get(key)
    return value


def bind_g65_ablation_optimizer(optimizer, *, new_module_lr_scale: float | None = None,
                                respect_param_lr_scale: bool | None = None, backbone_lr_scale: float | None = None):
    """Bind native optimizer configuration independently of loadable parameter groups."""
    scale = (None if new_module_lr_scale is None else
             _ablation_scalar(new_module_lr_scale, "new_module_lr_scale", positive=True))
    if respect_param_lr_scale is not None and type(respect_param_lr_scale) is not bool:
        raise TypeError("respect_param_lr_scale must be bool")
    groups = optimizer.param_groups
    bb = None if backbone_lr_scale is None else _ablation_scalar(backbone_lr_scale, "backbone_lr_scale", positive=True)
    bound = hasattr(optimizer, "_g65_bound_partition")
    origin = getattr(optimizer, "_g65_origin", {})

    def resolve(name, requested):
        expected = _optimizer_config(optimizer, name)
        if not bound and not origin and name != "new_module_lr_scale":
            expected = _muon_stamp(groups, name)
        if expected is not None and requested is not None and requested != expected:
            raise ValueError(f"conflicting optimizer {name}")
        return expected if requested is None else requested

    bb = resolve("backbone_lr_scale", bb)
    respect = resolve("respect_param_lr_scale", respect_param_lr_scale)
    new = resolve("new_module_lr_scale", scale)
    _check_matched_build(origin, bb, respect, new)
    native_new = origin.get("native_new_module_lr_scale")
    if scale is not None and native_new is not None and scale != native_new:
        raise ValueError("conflicting optimizer new_module_lr_scale")
    snapshots = _initial_snapshots(optimizer)
    if not bound and not origin:
        snapshots = _construction_rates(groups, allow_device=not _is_cuda_capturing())
    snapshots = _maybe_adopt_paused_schedule(optimizer, groups, snapshots)
    # A disagreement between readable snapshots belongs to collective preflight.
    _, conflict = _resolved_initial_lrs(snapshots)
    if (scale is not None and native_new is None and not origin.get("invalidated")
            and (not conflict or _unreadable_snapshot(snapshots))):
        ablation_ids = {id(p) for group in groups for p in group["params"]
                        if getattr(p, "_g65_ablation_param", False)}
        # A requested hint policy is not independent evidence for the multiplier.
        inferred = _infer_across_snapshots(
            snapshots, lambda rates: _infer_new_scale(
                groups, rates, ablation_ids, None, origin.get("respect_param_lr_scale"), bb),
            "conflicting optimizer new_module_lr_scale")
        if inferred is not None and not math.isclose(inferred, scale, rel_tol=1e-6):
            raise ValueError("conflicting optimizer new_module_lr_scale")
    if not bound:
        if origin:
            partition, roles = origin["partition"], origin["roles"]
        else:
            partition, roles = _optimizer_structure(groups)
        optimizer._g65_bound_partition, optimizer._g65_bound_roles = partition, roles
        optimizer._g65_bound_initial_base_lrs, optimizer._g65_bound_initial_schedule_lrs = snapshots
        optimizer._g65_bound_initial_weight_decays = (origin["initial_weight_decays"] if origin else tuple(
            _initial_weight_decay(g, allow_device=not _is_cuda_capturing()) for g in groups))
        optimizer._g65_require_respect_stamp = origin.get("stamped_respect", respect is not None)
        optimizer._g65_require_backbone_stamp = origin.get("stamped_backbone", False)
        optimizer._g65_require_new_stamp = origin.get("stamped_new", False)
        if scale is not None:
            for group in groups:
                if group.get("is_new_module"):
                    group.setdefault("new_module_lr_scale", scale)
    optimizer._g65_bound_backbone_lr_scale = bb
    optimizer._g65_bound_new_module_lr_scale = new
    optimizer._g65_bound_respect_param_lr_scale = respect
    _setup_fused_scalars(optimizer, refresh=True)
    return optimizer


def _validate_muon_builder_rates(lr, muon_lr, projector_lr_scale):
    proj_scale = _ablation_scalar(projector_lr_scale, "projector_lr_scale")
    if proj_scale < 0:
        raise ValueError("projector_lr_scale must be nonnegative")
    checks = _OptimizerChecks()
    src_lr = checks.rate(lr, "lr")
    return src_lr, src_lr if muon_lr is None else checks.rate(muon_lr, "muon_lr"), proj_scale


def _stamp_muon_groups(groups, new_module_lr_scale, respect_param_lr_scale, backbone_lr_scale=1.,
                       *, src_lr, src_muon_lr, projector_lr_scale):
    checks = _OptimizerChecks()
    for group in groups:
        if group.get("is_projector"):
            source = 0. if projector_lr_scale == 0. else src_lr
        else:
            source = src_muon_lr if group.get("use_muon") else src_lr
        for name in ("lr", "base_lr", "initial_lr"):
            if name in group:
                _check_scaled_rate(checks, group, name, source)
        group["_g65_backbone_lr_scale"] = float(backbone_lr_scale)
        group["_g65_respect_param_lr_scale"] = bool(respect_param_lr_scale)
        if group["is_new_module"]:
            group["new_module_lr_scale"] = float(new_module_lr_scale)
        for param in group["params"]:
            if getattr(param, "_g65_ablation_param", False):
                group["_g65_ablation_lr_scale"] = float(param._muon_lr_scale)
                break


def build_g65_ablation_muon_param_groups(student, *, lr, new_module_param_ids=None,
                                         new_module_lr_scale=1., respect_param_lr_scale=False, **kwargs):
    """Build native Muon groups with independent role and ablation scales."""
    src_lr, src_muon_lr, proj_scale = _validate_muon_builder_rates(
        lr, kwargs.get("muon_lr"), kwargs.get("projector_lr_scale", 1.))
    bb_scale = _ablation_scalar(kwargs.get("backbone_lr_scale", 1.), "backbone_lr_scale", positive=True)
    muon = _load_native_muon()
    _sync_ablation_tags_from_model(student)
    # Apply stamps before the instrumented builder fingerprints the groups.
    token = _MUON_STAMP.set(dict(new_module_lr_scale=new_module_lr_scale,
                                 respect_param_lr_scale=respect_param_lr_scale, backbone_lr_scale=bb_scale,
                                 src_lr=src_lr, src_muon_lr=src_muon_lr, projector_lr_scale=proj_scale))
    try:
        return muon.build_muon_param_groups(
            student, lr=lr, new_module_param_ids=new_module_param_ids, new_module_lr_scale=new_module_lr_scale,
            respect_param_lr_scale=respect_param_lr_scale, **kwargs)
    finally:
        _MUON_STAMP.reset(token)


def build_g65_ablation_muon_optimizer(student, *, lr, new_module_param_ids=None,
                                     new_module_lr_scale=1., respect_param_lr_scale=False, **kwargs):
    """Build a MuonWithAuxAdamW whose role multipliers survive checkpointing."""
    src_lr, src_muon_lr, proj_scale = _validate_muon_builder_rates(
        lr, kwargs.get("muon_lr"), kwargs.get("projector_lr_scale", 1.))
    bb_scale = _ablation_scalar(kwargs.get("backbone_lr_scale", 1.), "backbone_lr_scale", positive=True)
    muon = _load_native_muon()
    _sync_ablation_tags_from_model(student)
    # Stamp before native __init__ snapshots the destination. Keep concurrent native builds isolated.
    token = _MUON_STAMP.set(dict(new_module_lr_scale=new_module_lr_scale,
                                 respect_param_lr_scale=respect_param_lr_scale, backbone_lr_scale=bb_scale,
                                 src_lr=src_lr, src_muon_lr=src_muon_lr, projector_lr_scale=proj_scale))
    try:
        optimizer = muon.build_muon_optimizer(
            student, lr=lr, new_module_param_ids=new_module_param_ids, new_module_lr_scale=new_module_lr_scale,
            respect_param_lr_scale=respect_param_lr_scale, **kwargs)
    finally:
        _MUON_STAMP.reset(token)
    return bind_g65_ablation_optimizer(optimizer, new_module_lr_scale=new_module_lr_scale,
                                        respect_param_lr_scale=respect_param_lr_scale, backbone_lr_scale=bb_scale)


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
    gdn2_l5_occ_freeze_lr_scale: float | None = None,
):
    """Register trainable ablations and set strides before DDP snapshots the student."""
    if isinstance(student, DDP):
        raise ValueError("prepare the bare student before constructing DDP")
    if type(gdn2_l5_soft_occ_freeze) is not bool or type(qm_absent_null_sink) is not bool:
        raise TypeError("gdn2_l5_soft_occ_freeze and qm_absent_null_sink must be bool")
    with _POLICY_LOCK, _lease_transition(student), ExitStack() as undo:
        if id(student) in _POLICY_LEASES or id(student) in _PENDING_LOADS:
            raise RuntimeError("cannot prepare student during an active G65 lease or checkpoint load")
        policy = _prepare_ablations(student, undo, qm_absent_null_sink, gdn2_l5_soft_occ_freeze,
                                     gdn2_l5_occ_freeze_init_bias, qm_absent_null_sink_lr_scale,
                                     gdn2_l5_occ_freeze_lr_scale)
        _checkpoint_hooks(student, undo)
        # The model deliberately skips some convolutions. Use its actual
        # converted strides to detect drift without reformatting intact weights.
        weights = [m.weight for m in student.modules() if isinstance(m, torch.nn.Conv2d)]
        if (not hasattr(student, "_g65_prepared_policy") or not student.stem._channels_last_input
                or tuple(w.stride() for w in weights) != getattr(student, "_g65_conv_strides", None)):
            _save_attribute(undo, student.stem, "_channels_last_input")
            for weight in weights:
                undo.callback(setattr, weight, "data", weight.detach())
            student.enable_channels_last_conv()
            student._g65_conv_strides = tuple(w.stride() for w in weights)
        student._g65_prepared_policy = policy
        undo.pop_all()
    return student


def _prepare_ablations(student, undo, qm_absent_null_sink, gdn2_l5_soft_occ_freeze,
                       gdn2_l5_occ_freeze_init_bias, qm_absent_null_sink_lr_scale,
                       gdn2_l5_occ_freeze_lr_scale):
    restored = getattr(student, "_g65_ablations", {})
    qm = getattr(student, "qm_refiner", None)
    topology = dict(gdn2_l5_soft_occ_freeze=gdn2_l5_soft_occ_freeze, qm_absent_null_sink=qm_absent_null_sink)
    previous = getattr(student, "_g65_prepared_policy", None)
    if previous is not None and any(previous[k] != v for k, v in topology.items()):
        raise ValueError("ablation topology conflicts with prepared student")
    if restored and topology != restored:
        raise ValueError("ablation topology conflicts with restored student")
    if gdn2_l5_occ_freeze_init_bias is None:
        gdn2_l5_occ_freeze_init_bias = (previous["bias"] if previous is not None
                                        else getattr(student, "_g65_prepared_occ_freeze_init_bias", 0.))
    bias, scale, freeze_scale = _ablation_settings(
        gdn2_l5_soft_occ_freeze, qm_absent_null_sink,
        gdn2_l5_occ_freeze_init_bias,
        (g63b._sink_lr_scale(qm) if qm_absent_null_sink else 1.)
        if qm_absent_null_sink_lr_scale is None else qm_absent_null_sink_lr_scale,
        (_freeze_lr_scale(_freeze_block(student).mixer) if gdn2_l5_soft_occ_freeze else 1.)
        if gdn2_l5_occ_freeze_lr_scale is None else gdn2_l5_occ_freeze_lr_scale)
    _validate_live_ablations(student, gdn2_l5_soft_occ_freeze, qm_absent_null_sink, bias)
    policy = dict(topology, bias=bias, sink_scale=scale, freeze_scale=freeze_scale)
    if gdn2_l5_soft_occ_freeze:
        mixer = _freeze_block(student).mixer
        current_freeze = _freeze_lr_scale(mixer)
    if qm_absent_null_sink:
        current_sink = _sink_lr_scale(qm)
    if previous is not None:
        if (previous != policy or (gdn2_l5_soft_occ_freeze and current_freeze != freeze_scale)
                or (qm_absent_null_sink and current_sink != scale)):
            raise ValueError("ablation policy conflicts with prepared student")
    # Registration also repairs tags lost to Parameter deepcopy and
    # restores trainability without replacing existing parameters.
    if gdn2_l5_soft_occ_freeze:
        _save_freeze_scale(undo, mixer)
        undo.callback(_restore_slots, mixer, _ablation_slots(mixer, _FREEZE_NAMES))
        for name in ("_g65_freeze_slots", "_g65_prepared_soft_freeze", "_g65_prepared_occ_freeze_init_bias"):
            _save_attribute(undo, student, name)
        if not restored.get("gdn2_l5_soft_occ_freeze") and not getattr(student, "_g65_prepared_soft_freeze", False):
            student._g65_freeze_slots = _ablation_slots(mixer, _FREEZE_NAMES)
            student._g65_prepared_soft_freeze = True
            if getattr(mixer, "occ_freeze_bias", None) is None:
                student._g65_prepared_occ_freeze_init_bias = bias
        _register_soft_freeze(student, init_bias=bias, lr_scale=freeze_scale)
        _enable_ablation_grads(mixer, _FREEZE_NAMES, undo)
    if qm_absent_null_sink:
        _save_sink_scale(undo, qm)
        undo.callback(_restore_slots, qm, _ablation_slots(qm, ("absent_null_sink",)))
        for name in ("_g65_sink_slots", "_g65_prepared_sink"):
            _save_attribute(undo, student, name)
        if not restored.get("qm_absent_null_sink") and not getattr(student, "_g65_prepared_sink", False):
            student._g65_sink_slots = _ablation_slots(qm, ("absent_null_sink",))
            student._g65_prepared_sink = True
        _register_sink(student, lr_scale=scale)
        _enable_ablation_grads(qm, ("absent_null_sink",), undo)
    return policy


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


def _checkpoint_large_blocks(stack, raw, *, force=False, include_mlp=False):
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

    paths = ["stem.s2_blk", "stem.s4_blk", "decoder.fuse_s4.1", "decoder.iter_corr.iter_fb_s4.1"]
    if include_mlp:
        blocks = getattr(raw, "blocks", ())
        for idx, blk in enumerate(blocks):
            mlp = getattr(blk, "mlp", None)
            # Only checkpoint stateless dense MLPs (never stateful MoE routers).
            if mlp is not None and hasattr(mlp, "w1") and hasattr(mlp, "w2") and not hasattr(mlp, "experts"):
                paths.append(f"blocks.{idx}.mlp")
    for path in paths:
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


@dataclass(frozen=True)
class _G83AWindow:
    end: int
    frames: tuple
    edges: tuple
    new_frames: tuple
    new_edges: tuple
    live_frames: frozenset
    live_edges: frozenset
    frame_slots: tuple
    edge_slots: tuple


def _g83a_schedule(length, window, policy):
    """Color closed first/last-use intervals independently for frames and directed edges."""
    windows = [teacher_window_indices(e, window, policy) for e in range(8, length + 1, 8)]
    edges = [tuple(zip((w[0], *w[:-1]), w, strict=True)) for w in windows]

    def assign(rows):
        last = {key: i for i, row in enumerate(rows) for key in row}
        slots = {}
        for i, row in enumerate(rows):
            new = tuple(key for key in row if key not in slots)
            free = iter(sorted(set(range(len(last))) - set(slots.values())))
            slots.update((key, next(free)) for key in new)
            order = tuple(slots[key] for key in row)
            slots = {key: slot for key, slot in slots.items() if last[key] > i}
            yield new, frozenset(slots), order

    return tuple(_G83AWindow(8 * (i + 1), w, pairs, nf, ne, lf, le, fs, es)
                 for i, (w, pairs, (nf, lf, fs), (ne, le, es)) in enumerate(
                     zip(windows, edges, assign(windows), assign(edges), strict=True)))


class _G83AIndices:
    """Only immutable addressing survives a replay. Each scratch row has one writer."""

    def __init__(self, step, k, device, *, batch=1):
        self.step = step
        index = partial(torch.tensor, device=device, dtype=torch.long)
        self.window = index(step.frames)
        positions = [i for i, f in enumerate(step.frames) if f in step.new_frames]
        self.tile = index(positions if 0 in step.new_frames else [0, *positions])
        self.new = index(positions)
        self.frame_write = index([step.frame_slots[i] for i in positions])
        self.frame_read = index(step.frame_slots)
        # Clip-major B*K rows. Unprompted edges may share object zero's
        # result within a clip, never across independent RGB sequences.
        prev, cur, write, read = [], [], [], []
        for obj in range(batch * k):
            first = obj - obj % k
            for i, ((a, b), slot) in enumerate(zip(step.edges, step.edge_slots, strict=True)):
                row = slot * batch * k + (obj if a == 0 else first)
                read.append(row)
                if (a, b) in step.new_edges and (a == 0 or obj == first):
                    base = obj * len(step.frames)
                    prev.append(base + max(0, i - 1))
                    cur.append(base + i)
                    write.append(row)
        self.prev, self.cur = index(prev), index(cur)
        self.edge_write, self.edge_read = index(write), index(read)


def _g83a_split_k(a, b):
    batch, rows, length = a.shape
    width = b.shape[-1]
    chunk = length // 64
    left = a.reshape(batch, rows, 64, chunk).transpose(1, 2).reshape(batch * 64, rows, chunk)
    right = b.reshape(batch * 64, chunk, width)
    return torch.bmm(left, right).reshape(batch, 64, rows, width).sum(dim=1)


def _g83a_ic2_bmm(a, b):
    # Static IC2 shapes. The slot-zero reduction and suffix similarities stay native.
    if a.is_cuda and a.shape[1] == 2 and a.shape[2] >= 32768 and a.shape[2] % 64 == 0:
        return _g83a_split_k(a, b)
    return torch.bmm(a, b)


class _G83APaddedLinear(torch.nn.Module):
    def __init__(self, layer, width):
        super().__init__()
        self.pad = width - layer.in_features
        self.register_buffer("weight", F.pad(layer.weight.detach().bfloat16(), (0, self.pad)))
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().bfloat16())

    def forward(self, x):
        return F.linear(F.pad(x, (0, self.pad)), self.weight, self.bias)


class _G83AFuseS4(torch.nn.Module):
    def __init__(self, fuse):
        super().__init__()
        self.fuse = fuse

    def forward(self, f8, skip):
        return self.fuse(f8, None, h_skip_precomputed=skip)


class _G83AVision(torch.nn.Module):
    """One private Dynamo code object per canonical length, independent of student guards."""

    def __init__(self, module, lengths, *, decoder=False, backend="inductor"):
        super().__init__()
        self._orig_mod = module
        self.decoder = decoder
        self.by_length = {}
        for length in lengths:
            forward = g62._bind(type(module).forward)
            forward.__code__ = forward.__code__.replace()
            self.by_length[length] = torch.compile(forward, backend=backend, dynamic=False, fullgraph=False)
        self.eval()

    def forward(self, x, *args, **kwargs):
        length = (x[-1] if self.decoder else x).shape[1]
        # Non-infra Python dispatch modes make Dynamo silently run eager.
        # Suspend only our own recording guard for the warmed vision region.
        dispatch = torch.utils._python_dispatch
        guard = dispatch._get_current_dispatch_mode()
        scope = dispatch._pop_mode_temporarily() if type(guard) is _CaptureDispatch else nullcontext()
        with scope:
            return self.by_length[length](self._orig_mod, x, *args, **kwargs)


def _g83a_adapt(private, lengths):
    """Install the paired S4 contract only on the packed replica, before first compilation."""
    decoder = getattr(private.decoder, "_orig_mod", private.decoder)
    mid = getattr(private.mid_corr_block, "_orig_mod", private.mid_corr_block)
    if private.corr_to_trunk.in_features == 463:
        private.corr_to_trunk = _G83APaddedLinear(private.corr_to_trunk, 480)
    for adj in (private.adj_corr_in, mid.adj_corr_mid):
        if adj is not None and adj.mlp[0].in_features == 441:
            adj.mlp[0] = _G83APaddedLinear(adj.mlp[0], 448)
    prompt_skip = decoder.s4_prompt_skip
    fuse = decoder.fuse_s4[0]
    decoder.s4_prompt_skip = None
    decoder.fuse_s4[0] = _G83AFuseS4(fuse)
    # Rebind the pinned IC2 function's globals, never torch.bmm or a shared class.
    ic2 = decoder.iter_corr
    local = types.SimpleNamespace(**vars(torch))
    local.bmm = _g83a_ic2_bmm
    forward = g62._bind(type(ic2).forward, torch=local)
    ic2.forward = types.MethodType(forward, ic2)
    if lengths:
        # _pack's optimized modules are lazy. Specialize their underlying
        # regions before the first call so T8/16/24 never invalidate one another.
        private.decoder = _G83AVision(decoder, lengths, decoder=True)
        private.mid_corr_block = _G83AVision(mid, lengths)
    return prompt_skip, fuse.conv_skip


def _g83a_adjacent(adj, previous, current):
    """Native AdjacentFrameCostVolume with explicit, already normalized endpoints."""
    from second_opt.vos import models

    dtype = models._autocast_compute_dtype(previous)
    previous, current = previous.to(dtype), current.to(dtype)
    if previous.is_cuda:
        kernels = models._get_corr_kernels()
        c4d, c2d = kernels.triton_local_4d_corr(previous, current, radius=adj.radius, return_c2d=True)
    else:
        c2d, c4d = adj._corr_pair(previous, current)
    if adj.inward_logit_scale:
        scale = models._clamp_with_inward_grad(adj.logit_scale.float(), 0., math.log(50.)).exp()
    else:
        scale = adj.logit_scale.float().exp().clamp(max=40.)
    if previous.is_cuda:
        aux = kernels.triton_adj_c2d_stats_flow(c2d, scale, radius=adj.radius).to(dtype)
    else:
        with torch.autocast("cpu", enabled=False):
            values = c2d.float()
            flow = torch.softmax(values * scale, -1) @ adj._offset_grid.float()
            top = values.topk(2, dim=-1).values
            aux = torch.cat((flow, top[..., :1], top[..., :1] - top[..., 1:]), -1).to(dtype)
    return adj.mlp(c4d), aux


class _G83AView:
    """Per-orientation scratch. Slot maps forget IDs at last use, including holes in spread history."""

    def __init__(self, schedule, k, skip):
        self.frame_capacity = 1 + max(max(w.frame_slots) for w in schedule)
        self.edge_capacity = k * (1 + max(max(w.edge_slots) for w in schedule))
        self.skip, self.conv_skip = skip
        self.buffers = {}
        self.prototypes = None

    def close(self):
        self.buffers.clear()
        self.prototypes = None

    def _gather(self, name, tile, indices, *, edge=False):
        # Copy out of tiles so no slice retains the expired rows of an old tile.
        if edge:
            write, read, capacity, axis = indices.edge_write, indices.edge_read, self.edge_capacity, 0
        else:
            write, read, capacity, axis = indices.frame_write, indices.frame_read, self.frame_capacity, 1
        if name not in self.buffers:
            shape = list(tile.shape)
            shape[axis] = capacity
            self.buffers[name] = tile.new_empty(shape)
        storage = self.buffers[name]
        storage.index_copy_(axis, write, tile)
        return storage.index_select(axis, read)

    def anchor(self, indices, forward, phi, prompt, **kwargs):
        tile = forward(phi.index_select(1, indices.tile), prompt, **kwargs)
        start = int(0 not in indices.step.new_frames)
        return {key: self._gather(key, value[:, start:], indices) if value is not None else None
                for key, value in tile.items()}

    def adjacent(self, indices, adj, phi, *, pre_normalized):
        if not pre_normalized or adj.bidir:
            raise RuntimeError("unexpected G83-A adjacency contract")
        k, t = phi.shape[:2]
        flat = phi.flatten(0, 1)
        pair = _g83a_adjacent(adj, flat.index_select(0, indices.prev)[None],
                              flat.index_select(0, indices.cur)[None])
        return tuple(self._gather(name, tile[0], indices, edge=True).unflatten(0, (k, t))
                     for name, tile in zip(("motion", "adj_aux"), pair, strict=True))

    def s4(self, indices, raw, prompt):
        # DualPathS4PromptSkip separated at its only temporal dependency, the
        # two FP32 prototypes from the prompted raw slot zero of this view.
        from second_opt.vos import models

        k = prompt.size(0)
        n = len(indices.step.new_frames)
        tile = raw.unflatten(0, (k, -1)).index_select(1, indices.new).flatten(0, 1)
        cl = raw.is_contiguous(memory_format=torch.channels_last)
        if cl:
            tile = tile.contiguous(memory_format=torch.channels_last)
        dtype = models._autocast_compute_dtype(tile)
        emb = self.skip.sim_proj(tile).to(dtype).permute(0, 2, 3, 1).contiguous()
        _, h, w, c = emb.shape
        with torch.autocast(raw.device.type, enabled=False):
            emb = F.rms_norm(emb, (c,), eps=1e-12 / c) * (1. / math.sqrt(c))
            features = emb.view(k, n, h, w, c).float()
            if self.prototypes is None:
                masks = models._extract_s4_fg_bg_masks(prompt, h, w)

                def prototype(mask):
                    weights = mask[:, 0, :, :, None]
                    mean = (features[:, 0] * weights).sum((1, 2)) / weights.sum((1, 2)).clamp_min(1e-4)
                    return F.normalize(mean, p=2., dim=-1, eps=1e-6)

                self.prototypes = tuple(map(prototype, masks))
            fg, bg = (torch.einsum("bthwc,bc->bthw", features, proto) for proto in self.prototypes)
            affinity = torch.stack((fg, bg, fg - bg), dim=-1 if cl else 2).flatten(0, 1)
            if cl:
                affinity = affinity.permute(0, 3, 1, 2)
        enriched = tile + self.skip.aff_fuse(affinity.to(dtype)).to(tile.dtype)
        projected = self.conv_skip(enriched.to(dtype))
        skip = self._gather("skip", projected.permute(0, 2, 3, 1).unflatten(0, (k, n)), indices)
        return skip.flatten(0, 1).permute(0, 3, 1, 2)

    def pre_trunk(self, model, indices, frames, prompt, **kwargs):
        # Native prompt injection, anchor tokens, corr_enc, role embeddings,
        # concat RMSNorm and residual projection still consume the original F4.
        anchor, adj = model.anchor_cv_in, model.adj_corr_in
        with (patch.object(anchor, "forward", partial(self.anchor, indices, anchor.forward)),
              patch.object(adj, "forward", partial(self.adjacent, indices, adj))):
            result = type(model)._forward_pre_trunk(model, frames, prompt, **kwargs)
        result["f_s4"] = self.s4(indices, result["f_s4"], prompt)
        return result


# SHA-256 of sorted (key, shape) pairs in the 366-key Soup7 state, independent of values.
_G83A_SCHEMA = "de2c6d36e3a12761c2f4ce222961b08ad9290d265e7b0b74a3ed9ffc7d6d9ee5"


def _g83a_stock(model, frames, provider):
    from second_opt.vos import models
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    if not _teacher_engines_eligible(model, size=frames.size(-1)) or not provider._supported_model(model, frames):
        return False
    try:
        cfg, decoder, mid = model.config, model.decoder, model.mid_corr_block
        if (cfg.objbank_mode != "none" or model.id_bank is not None or cfg.corr_bidir_adj
                or model.adj_corr_in.bidir or mid.adj_corr_mid.bidir or cfg.ic2_causal_proto
                or tuple(model.tap_indices) != (3, 7) or cfg.use_sprint_vos or cfg.use_pointrend
                or model.recycle_conv is not None or model.roi_refiner is not None or model.cutie_drm is not None
                or mid.obj_dist_q8 is not None or decoder.use_multi_obj_idbank or not decoder.use_fast_2tap_v2
                or decoder.devos_skip is not None or decoder.s8_win_fusion is not None or decoder.s8_recmem is not None
                or type(decoder) is not models.SimpleFPNSkipDecoderV2
                or type(decoder.fuse_s4[0]) is not models.FastUpsampleFuse2x
                or type(decoder.s4_prompt_skip) is not models.DualPathS4PromptSkip
                or type(decoder.iter_corr) is not models.DecoderIterCorr2Pass
                or type(model.adj_corr_in) is not models.AdjacentFrameCostVolume
                or type(model.anchor_cv_in) is not models.AllPairsAnchorCostVolumeV2
                or tuple(i for i, b in enumerate(model.blocks) if type(b.mlp) is VideoGroupedMoE) != (4, 5, 6, 7)):
            return False
        for name in ("_forward_pre_trunk", "encode_rgb_stem_2d"):
            if name in vars(model) or not provider._native_function(
                    getattr(type(model), name), models, "CorrHyena4DV3." + name):
                return False
        for layer in (model, model.adj_corr_in, model.anchor_cv_in, decoder, decoder.iter_corr,
                      decoder.fuse_s4[0], decoder.s4_prompt_skip, mid):
            cls = "SimpleFPNSkipDecoder" if layer is decoder else type(layer).__name__
            if not provider._native_function(type(layer).forward, models, cls + ".forward"):
                return False
        # Avoid calling state_dict hooks or reading device scalars for admission.
        schema = []
        for path, module in model.named_modules(remove_duplicate=False):
            if module.training or any(getattr(module, name) for name in _STATE_HOOKS):
                return False
            for registry in (module._parameters, module._buffers):
                for name, tensor in registry.items():
                    if tensor is None:
                        continue
                    if (tensor.is_inference() or tensor.requires_grad or tensor.device != frames.device
                            or tensor.layout != torch.strided):
                        return False
                    if registry is module._buffers and name in module._non_persistent_buffers_set:
                        continue
                    schema.append(((path + "." if path else "") + name, tuple(tensor.shape)))
        return len(schema) == 366 and hashlib.sha256(repr(sorted(schema)).encode()).hexdigest() == _G83A_SCHEMA
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def _g83a_relu2_mlp_forward(mlp, owner, stats, x):
    """Fused ReLU^2 -> MXFP8 row-quant + static W2 scaled_mm for private dense MLPs."""
    from second_opt.vos import fp8_fused, fp8_linear

    if (not x.is_cuda or x.is_inference() or mlp.w1.bias is not None or mlp.w2.bias is not None
            or x.ndim < 2 or mlp.w1.weight.shape[0] % 32 != 0):
        return type(mlp).forward(mlp, x)
    h_pre = mlp.w1(x)
    shape = h_pre.shape[:-1]
    width = h_pre.shape[-1]
    rows = h_pre.numel() // width
    h_q, s_h, _, _ = fp8_fused._mxfp8_relu2_fwd_quant_v1(h_pre.reshape(rows, width), False)
    del h_pre
    w2_qt, sw2 = owner.pins.moe_cache.get_or_quant_linear_2d(mlp.w2.weight)
    out_features = mlp.w2.weight.shape[0]
    out = fp8_linear._mxfp8_scaled_mm_fast(h_q, w2_qt, s_h, sw2, output_dtype=torch.bfloat16)
    del h_q, s_h
    out = out[:rows, :out_features].reshape(*shape, out_features)
    stats["mxfp8_dense"] += 1
    stats["g83a_fused_relu2_mlp"] += 1
    return out


def _cache_stem_tile(cache, model, chunk, start, length, suffix):
    # The final tile can be shorter. Address by absolute frame, including
    # in the compact endpoint-only F2 buffer. No source tile stays live.
    for key, value in model.encode_rgb_stem_2d(chunk).items():
        stride = 8 if suffix and key == "f2_rgb" else 1
        if stride == 8:
            value = value[:, 7::8]
        if key not in cache:
            cache[key] = value.new_empty((value.size(0), length // stride, *value.shape[2:]))
        offset = start // stride
        cache[key][:, offset:offset + value.size(1)].copy_(value)


class _G83ATeacherResource:
    """One packed teacher per resident rollout. Only immutable state crosses views.

    Soup7 has causal_temporal=False. Its bidirectional temporal Hyena and
    attention would mix future frames into earlier outputs of a full-clip
    forward. With PR-2K src/ read-only, each view runs the trunk once per
    causal endpoint, ending at 8 and 16 frames for T=16, plus 24 for T=24
    (subject to the configured window). Only frames through that endpoint
    enter its trunk, and query_only_last_n=1 decodes exactly one target.
    Thus there are no wasted endpoints or future-frame contributions.
    Prefixes share the framewise RGB stem, correspondence and S4 skip
    caches within a view. g83a_rollout_steps counts logical rollouts,
    while prefix_calls counts physical forwards across all views.
    """

    fused_mlps = ()

    def __init__(self, source, frames, k, window, policy, provider):
        self.owner = self.model = self.skip = None
        self.indices = self.schedule = ()
        self.fused_mlps = ()
        self.tables = []
        self.device = frames.device
        self.g29 = g63a._providers().g29
        self.stages = g63a._MODES["fp8_fast"]
        if frames.size(-1) != 1024:
            self.stages = self.stages - {"fft"}
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("G83-A requires eager warmup before capture")
        try:
            self.schedule = _g83a_schedule(frames.size(1), window, policy)
            self.indices = tuple(_G83AIndices(step, k, frames.device, batch=frames.size(0))
                                 for step in self.schedule)
            self.model = provider._pack(source, compile_vision=True)
            owner = self.owner = provider._Owner(self.model, self.stages, self.g29)
            # Keep H0 (blocks[0]) on the native BF16 reference path (excluded from
            # MXFP8 dense quantization and G29 TC-FFT while preserving its native
            # allow_reduced_precision setting to match bf16_exact without FP32 FFT
            # fallback) while running H1..A7 dense + all 4 GMoEs in MXFP8.
            early = set(self.model.blocks[0].modules())
            owner.dense = [layer for layer in owner.dense if layer not in early]
            dense_set = set(owner.dense)
            self.fused_mlps = tuple(
                block.mlp for block in self.model.blocks[1:4]
                if getattr(block, "mlp", None) is not None
                and getattr(block.mlp, "w1", None) in dense_set
                and getattr(block.mlp, "w2", None) in dense_set
            )
            self.skip = _g83a_adapt(self.model, sorted({len(step.frames) for step in self.schedule}))
            # Pre-quantize static MXFP8 weights outside any shared capture pool
            # so warmup activations can share the student pool without pinning
            # fragmented default-allocator segments (prevents K=3 pool stacking).
            if self.device.type == "cuda":
                mc = owner.pins.moe_cache
                for layer in owner.dense:
                    mc.get_or_quant_linear_2d(layer.weight)
                for moe in owner.experts:
                    for sub in (getattr(moe, "proj", None), getattr(moe, "merge", None),
                                getattr(getattr(moe, "shared", None), "fc1", None),
                                getattr(getattr(moe, "shared", None), "fc2", None)):
                        if sub is not None and hasattr(sub, "weight"):
                            mc.get_or_quant_linear_2d(sub.weight)
                    exp = getattr(moe, "experts", None)
                    if exp is not None and hasattr(exp, "w1") and hasattr(exp, "w2"):
                        mc.get_or_quant_experts_3d(exp.w1, exp.w2)
        except BaseException:
            self.close()
            raise

    def close(self, *, synced=False):
        if not synced:
            torch.cuda.synchronize(self.device)
        with ExitStack() as cleanup:
            if not synced:
                cleanup.callback(_collect_rollout_filters, drain=True)
            cleanup.callback(self._release_packed_model)
            if self.owner is not None:
                cleanup.callback(self.owner.clear_tables)
                self.owner.pins.close(self.g29)

    def _release_packed_model(self):
        model, self.model = self.model, None
        self.owner = self.skip = None
        self.indices = self.schedule = self.fused_mlps = ()
        if model is not None:
            for region in (model.decoder, model.mid_corr_block):
                if isinstance(region, _G83AVision):
                    region.by_length.clear()
            # Break the private IC2 bound-method cycle even on partial adaptation.
            decoder = getattr(model.decoder, "_orig_mod", model.decoder)
            if getattr(decoder, "iter_corr", None) is not None:
                vars(decoder.iter_corr).pop("forward", None)
        for table in self.tables:
            table.clear()
        self.tables.clear()

    def _endpoint(self, view, indices, frames, pm, cache):
        step = indices.step
        b, h, w = frames.size(0), pm.size(-2), pm.size(-1)
        k = pm.size(0) // b

        def window(x):
            return x[:, :step.end] if len(step.frames) == step.end else x.index_select(1, indices.window)

        cached = {key: _expand(value[:, step.end//8-1:step.end//8] if key == "f2_rgb" else window(value), k)
                  for key, value in cache.items()}
        rgb = window(frames)
        rgb = rgb.expand(k, -1, -1, -1, -1) if b == 1 else _expand(rgb, k)
        pre = partial(view.pre_trunk, self.model, indices)
        with patch.object(self.model, "_forward_pre_trunk", pre):
            out = self.model(rgb, pm, query_only_last_n=1, cached_rgb_stem=cached)
        return (out["mask_logits"][:, -1].reshape(b, k, h, w).float().clone(),
                out["occ_logits"][:, -1].reshape(b, k).float().clone())

    def _view(self, frames, prompt, stats, slot):
        cache, rows = {}, []
        b, k, h, w = prompt.shape
        pm = prompt.reshape(b*k, 1, h, w)
        view = _G83AView(self.schedule, b*k, self.skip)
        try:
            for start in range(0, frames.size(1), 16):
                chunk = frames[:, start:start+16]
                _cache_stem_tile(cache, self.model, chunk, start, frames.size(1), True)
                stats["stem_calls"] += 1
                # Only the frame-independent RGB stem can see past the endpoint.
                for indices in self.indices[start//8:(start+chunk.size(1))//8]:
                    try:
                        fft_before = stats["g29_fft"]
                        rows.append(self._endpoint(view, indices, frames, pm, cache))
                        if w == 1024 and "fft" in self.stages and stats["g29_fft"] - fft_before != 3:
                            raise RuntimeError("expected G29 TC-FFT on H1, H4 and H5 for each G83-A prefix")
                        stats["prefix_calls"] += 1
                    finally:
                        slot.clear()
                        mid = self.model.mid_corr_block
                        for module in (self.model, mid, getattr(mid, "_orig_mod", mid)):
                            for name in ("_last_mid_tap", "_last_mid_delta_x", "_pre_occ_last", "_last_sprint_info"):
                                if name in vars(module):
                                    setattr(module, name, None)
            return rows
        finally:
            slot.clear()
            view.close()
            cache.clear()

    @contextmanager
    def _engines(self, frames, pins, stats):
        owner = self.owner
        stages = self.stages if frames.size(-1) == 1024 else self.stages - {"fft"}
        try:
            with ExitStack() as stack:
                stack.enter_context(g63a._engines(
                    self.model, frames.size(-1), stages,
                    owner.pins.eager_pins if pins is None else pins, stats,
                    eager_cache=owner.pins.eager_cache if pins is None else None))
                stack.enter_context(patch.object(owner, "enable_hyena_tc_fft_eval", "fft" in stages))
                slot = stack.enter_context(owner.activate(self.g29, stats))
                if "fft" in stages:
                    # Both ordinary and fused QKV paths enter here, before
                    # FFT eligibility, filter construction and consumption.
                    h0 = self.model.blocks[0].mixer
                    original = h0._forward_from_qkv

                    def exact_h0(*args, **kwargs):
                        with patch.object(owner, "enable_hyena_tc_fft_eval", False):
                            return original(*args, **kwargs)

                    stack.enter_context(patch.object(h0, "_forward_from_qkv", exact_h0))
                for mlp in self.fused_mlps:
                    stack.enter_context(patch.object(
                        mlp, "forward", partial(_g83a_relu2_mlp_forward, mlp, owner, stats)))
                yield slot
        finally:
            if pins is None:
                owner.pins.clear_eager(self.g29)

    @torch.no_grad()
    def targets(self, frames, prompt, hflip, pins, stats):
        owner = self.owner
        with (torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
              self._engines(frames, pins, stats) as slot):
            rows = self._view(frames, prompt, stats, slot)
            if hflip:
                flipped = self._view(frames.flip(-1).contiguous(), prompt.flip(-1).contiguous(), stats, slot)
                rows = [_avg_hflip_endpoint(a, b) for a, b in zip(rows, flipped, strict=True)]
                stats["teacher_hflip_tta_calls"] += 1
        if pins is None and owner.pins.moe_cache.num_entries != len(owner.dense) + 5 * len(owner.experts):
            raise RuntimeError("incomplete G83-A static MXFP8 teacher weight cache")
        stats["cached_rollout_steps"] += 1
        stats["g83a_rollout_steps"] += 1
        per_chunk = _chunk_width(frames.size(1)) // 8
        return [rows[i:i+per_chunk] for i in range(0, len(rows), per_chunk)]


@dataclass
class _GraphPlans:
    # The student depends on the teacher plan. Retire them together.
    teacher: _Plan | None = None
    signature: tuple | None = None
    training: _StaticTrainStep | _StaticRollout | None = None
    warm: int = 0
    hyena_tables: tuple = ()
    teacher_filters: dict | None = None
    g83a: _G83ATeacherResource | None = None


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


def _save_freeze_scale(stack, mixer):
    _save_attribute(stack, mixer, "_g65_occ_freeze_lr_scale")
    for key in _FREEZE_NAMES:
        param = mixer._parameters.get(key)
        if param is not None:
            for attr in _ABLATION_TAGS:
                _save_attribute(stack, param, attr)


def _save_sink_scale(stack, qm):
    _save_attribute(stack, qm, "_g65_absent_null_sink_lr_scale")
    _save_attribute(stack, qm, "_g63b_sink_lr_scale")
    token = getattr(qm, "absent_null_sink", None)
    if token is not None:
        for attr in _ABLATION_TAGS:
            _save_attribute(stack, token, attr)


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


def _install_shared_mutations(stack, raw, config, scale, freeze_scale):
    qm, block, mixer = g63b._ablation_parts(raw)
    prepared_freeze, prepared_sink = _prepared_ablations(raw)
    live_before = _registered_ablations(raw)
    temp_freeze = config.freeze and not live_before["gdn2_l5_soft_occ_freeze"]
    temp_sink = config.sink and not live_before["qm_absent_null_sink"]
    borrowed = {}
    if not config.ddp and (prepared_freeze or prepared_sink):
        stack.callback(vars(raw).pop, "_g65_prepared_policy", None)
        stack.callback(vars(raw).pop, "_g65_conv_strides", None)
    elif hasattr(raw, "_g65_prepared_policy"):
        policy = raw._g65_prepared_policy
        requested = dict(bias=config.bias, freeze_scale=freeze_scale, sink_scale=scale)
        borrowed = {key: policy[key] for key, value in requested.items() if value != policy[key]}
        if temp_freeze:
            borrowed.update(bias=policy["bias"], freeze_scale=policy["freeze_scale"])
        if temp_sink:
            borrowed.update(sink_scale=policy["sink_scale"])
    if borrowed or temp_freeze or temp_sink:
        # LIFO runs this after the registration slots and pre-lease metadata
        # are restored. A load can replace the policy and commit unrelated scales.
        def restore_overrides():
            live = _registered_ablations(raw)
            if hasattr(raw, "_g65_prepared_policy"):
                raw._g65_prepared_policy.update(live, **borrowed)
            if hasattr(raw, "_g65_ablations") or any(v and not live_before[k] for k, v in live.items()):
                raw._g65_ablations = live

        stack.callback(restore_overrides)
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
        installed.extend(_soft_freeze(raw, stack, init_bias=config.bias, lr_scale=freeze_scale))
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

    def __init__(self, student, rope, dustbin, config, scale, freeze_scale):
        raw = _raw(student)
        self.owners = set()
        self.runtime_owners = set()
        self.policy_revision = 0
        self.config = config
        self.ablation_keys = config.ablation_keys
        self.sink_lr_scale = scale
        self.freeze_lr_scale = freeze_scale
        with ExitStack() as stack:
            if rope is not None or dustbin is not None:
                _save_policy_undo(stack, raw, dustbin=dustbin is not None, rope=rope is not None)
                g63b.apply_u1_rope_and_dustbin_policy(
                    raw, u1_ref_hw=None if rope is None else tuple(rope["rope_ref_hw"]), **(dustbin or {}))
            _canonicalize_student_rope(raw)
            self.effective_policy = _student_policies(raw)
            before = _hook_snapshot((raw,)) if config.anchor_aux or config.grad_layout else None
            self.installed = _install_shared_mutations(stack, raw, config, scale, freeze_scale)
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
                          qm_absent_null_sink_lr_scale, gdn2_l5_occ_freeze_lr_scale):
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
    prepared_bias = getattr(raw, "_g65_prepared_policy", {}).get(
        "bias", getattr(raw, "_g65_prepared_occ_freeze_init_bias", 0.))
    prepared_scale = _sink_lr_scale(qm) if registered_sink else 1.
    prepared_freeze_scale = _freeze_lr_scale(mixer) if registered_freeze else 1.
    bridge._optimizer_freeze_lr_scale = None
    bridge._optimizer_sink_lr_scale = None
    bias, scale, freeze_scale = _ablation_settings(
        gdn2_l5_soft_occ_freeze, qm_absent_null_sink,
        prepared_bias if gdn2_l5_occ_freeze_init_bias is None else gdn2_l5_occ_freeze_init_bias,
        prepared_scale if qm_absent_null_sink_lr_scale is None else qm_absent_null_sink_lr_scale,
        prepared_freeze_scale if gdn2_l5_occ_freeze_lr_scale is None else gdn2_l5_occ_freeze_lr_scale)
    bridge._explicit_freeze_lr_scale = freeze_scale if gdn2_l5_occ_freeze_lr_scale is not None else None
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
    if lease is not None and (lease.config != config or lease.sink_lr_scale != scale
                              or lease.freeze_lr_scale != freeze_scale):
        raise RuntimeError("conflicting active G65 student mutation lease")
    if lease is not None and lease.runtime_owners:
        for wrapper, proxy, setter, initial_rate in lease.loggers:
            if (wrapper.logger is not proxy or wrapper._set_ddp_runtime_logging_sample_rate is not setter
                    or proxy.sample_rate != initial_rate):
                raise RuntimeError("conflicting active G65 DDP logger lease")
    if prepared_freeze and freeze_scale != prepared_freeze_scale:
        raise ValueError("gdn2_l5_occ_freeze_lr_scale conflicts with prepared student")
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
        lease = _StudentPolicyLease(student, rope, dustbin, config, scale, freeze_scale)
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


_DDP_OPT_MISMATCH = "DDP optimizer schedule or configuration mismatch across ranks"
_CONSENSUS_OPTIONS = (
    "lr", "base_lr", "initial_lr", "_g65_parent_rates", "weight_decay", "eps", "betas", "momentum",
    "dampening", "nesterov", "nesterov_alpha", "ns_steps", "ns_precond", "rms_scale", "scale_mode",
    "mup_d_ref", "cautious", "amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused",
    "decoupled_weight_decay", "_g65_backbone_lr_scale", "_g65_respect_param_lr_scale", "new_module_lr_scale",
    "_g65_ablation_lr_scale", "_g65_parent_lr_ratio",
)


def _optimizer_consensus_signature(optimizer, *, device, valid, graph=False, param_names=None,
                                   before_backward: bool = False):
    """Hash rank-independent structure and fold live scalar bits in their canonical order."""
    if not valid:
        return torch.zeros(3, dtype=torch.int64, device=device)
    words_host, positions, tensors = [], [], []

    def canonical(value):
        if isinstance(value, Mapping):
            return tuple((k, canonical(v)) for k, v in sorted(value.items()))
        if isinstance(value, (tuple, list)):
            return tuple(map(canonical, value))
        pos = len(words_host)
        if torch.is_tensor(value):
            if value.numel() != 1:
                return ("tensor", tuple(value.shape), str(value.dtype))
            scalar = value.detach().reshape(())
            if value.is_floating_point():
                v = scalar.to(device=device, dtype=torch.float64, non_blocking=True)
                word = torch.where(v == 0, 0., v).view(torch.int64)
                tag = "float_scalar"
            else:
                # Counters above 2**53 must never pass through floating point.
                word = scalar.to(device=device, dtype=torch.int64, non_blocking=True)
                tag = "int_scalar"
            positions.append(pos)
            tensors.append(word)
            words_host.append(0)
            return (tag, pos)
        if isinstance(value, (float, np.floating)):
            words_host.append(struct.unpack("<q", struct.pack("<d", 0. if value == 0. else float(value)))[0])
            return ("float_scalar", pos)
        return int(value) if isinstance(value, np.integer) else value

    groups = getattr(optimizer, "param_groups", ())
    state_map = getattr(optimizer, "state", None)
    if param_names is None:
        param_names = {}
    partition, roles = _optimizer_structure(groups)
    has_new_module = any(g.get("is_new_module") for g in groups)
    structure = [type(optimizer).__name__, getattr(optimizer, "fused_adamw", None),
                 canonical(_optimizer_config(optimizer, "backbone_lr_scale")),
                 canonical(_optimizer_config(optimizer, "new_module_lr_scale") if has_new_module else None),
                 _optimizer_config(optimizer, "respect_param_lr_scale"),
                 getattr(optimizer, "_g65_bound_partition", None), len(groups)]
    for group, source, role in zip(groups, partition, roles, strict=True):
        params = []
        for idx, p in enumerate(group["params"]):
            identity = param_names.get(id(p), ("external", idx))
            if identity[0] == "external" and "param_names" in group:
                identity += (group["param_names"][idx],)
            active = p.grad is not None or (before_backward and p.requires_grad)
            state = state_map.get(p) if isinstance(state_map, Mapping) else None
            has_state = isinstance(state, Mapping) and bool(state)
            state_keys = tuple(sorted(k for k in state if k in (
                "step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"))) if has_state else ()
            step_token = canonical(state["step"]) if has_state and "step" in state else None
            params.append((identity, tuple(p.shape), str(p.dtype), p.requires_grad,
                           active, has_state, state_keys, step_token))
        options = []
        for key in _CONSENSUS_OPTIONS:
            if key in group:
                options.append((key, canonical(group[key])))
            elif key == "_g65_backbone_lr_scale" and getattr(optimizer, "_g65_require_backbone_stamp", False):
                # Legacy restores have the same effective destination multiplier.
                options.append((key, canonical(_optimizer_config(optimizer, "backbone_lr_scale"))))
            elif key == "new_module_lr_scale" and group.get("is_new_module"):
                effective_new = _optimizer_config(optimizer, "new_module_lr_scale")
                if effective_new is not None:
                    options.append((key, canonical(effective_new)))
        structure.append((source, role[:4], params, options))
    digest = hashlib.blake2b(repr(structure).encode(), digest_size=8).digest()
    seed = int.from_bytes(digest, "little", signed=True)
    bits = torch.tensor(words_host, dtype=torch.int64).to(device, non_blocking=True)
    if positions:
        indices = torch.tensor(positions, dtype=torch.int64).to(device, non_blocking=True)
        bits.index_copy_(0, indices, torch.stack(tensors))
    # Mix each word with its position before reducing. Integer overflow is
    # intentional. No tensor scalar crosses to the host, including on replay.
    words = bits ^ (torch.arange(len(words_host), device=device) * -7046029254386353131)

    # SplitMix64 uses logical shifts, while torch.int64 shifts are signed.
    def scramble(x, shift):
        return x ^ ((x >> shift) & ((1 << (64 - shift)) - 1))

    words = scramble(words, 30) * -4658895280553007687
    words = scramble(words, 27) * -7723592293110705685
    total = scramble(words, 31).sum() ^ seed
    mask = (1 << 30) - 1
    return torch.stack((torch.ones_like(total), total & mask, (total >> 30) & mask))


def _optimizer_consensus(optimizer, group, device, error, *, param_names, before_backward: bool, graph=False):
    if (group is None or not isinstance(group, dist.ProcessGroup)
            or dist.get_world_size(group) <= 1 or group.size() <= 1):
        return error, None
    try:
        # Only traverse the models for a live multi-rank optimizer vote.
        if not error and optimizer is not None and callable(param_names):
            param_names = param_names()
        sig = _optimizer_consensus_signature(optimizer, device=device, valid=not error, graph=graph,
                                             param_names=param_names, before_backward=before_backward)
    except (AttributeError, IndexError, KeyError, OverflowError, RuntimeError, TypeError, ValueError) as exc:
        error = f"optimizer consensus failed ({exc})"
        sig = torch.zeros(3, dtype=torch.int64, device=device)
    if not graph:
        rows = [torch.empty_like(sig) for _ in range(group.size())]
        dist.all_gather(rows, sig, group=group)
        if len({(a, b) for ok, a, b in torch.stack(rows).tolist() if ok == 1}) > 1:
            error = error or _DDP_OPT_MISMATCH
    return error, sig


def _native_scalar(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(float(value))):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(value)


def _unsafe_scalar_tensor(value):
    return value.requires_grad or value.is_inference() or value.is_neg() or value.is_conj()


class _OptimizerChecks:
    """Read eager scalars live and keep graph-step CUDA predicates on device."""

    def __init__(self, graph=False, *, before_backward=False, allow_staged_rates=False):
        self.allow_staged_rates = allow_staged_rates and not graph and not before_backward
        self.before_backward = before_backward
        self.graph = graph
        self.invalid = self.stale_lr = None
        self.active_spans = {}
        self.inactive_spans = {}
        self.dtypes = {}
        self.defer_adopt = False
        self.adopted_schedule = None
        self.rollback_bound = None
        self.rollback_cache = None

    @property
    def bad(self):
        if self.stale_lr is None:
            return self.invalid
        return self.stale_lr if self.invalid is None else self.invalid | self.stale_lr

    def valid(self, condition):
        if not torch.is_tensor(condition):
            return condition
        self.invalid = ~condition if self.invalid is None else self.invalid | ~condition
        return True

    def require(self, condition, message, *, replay_lr=False):
        if torch.is_tensor(condition):
            condition = condition.reshape(())
            if self.graph and condition.is_cuda:
                if replay_lr:
                    self.stale_lr = ~condition if self.stale_lr is None else self.stale_lr | ~condition
                else:
                    self.valid(condition)
                return
            if torch.equal(condition, torch.ones_like(condition)):
                return
        elif condition:
            return
        raise ValueError(message)

    def scalar(self, value, name):
        if not torch.is_tensor(value):
            return _native_scalar(value, name)
        if (_unsafe_scalar_tensor(value) or value.numel() != 1 or value.device.type not in ("cpu", "cuda")
                or value.layout != torch.strided or value.is_complex() or value.dtype == torch.bool):
            raise ValueError(f"expected a scalar optimizer {name}")
        if self.graph:
            result = value.detach().reshape(()).double()
            self.require(torch.isfinite(result), f"nonfinite optimizer {name}")
        else:
            if value.is_cuda and torch.cuda.is_current_stream_capturing():
                raise ValueError(f"cannot read optimizer {name} during CUDA capture")
            # Storage aliases can change a scalar without bumping _version.
            result = _ablation_scalar(value.detach().item(), name)
        # Hold the result alive so its id cannot be reused during this check.
        self.dtypes[id(result)] = (result, value.dtype)
        return result

    def rate(self, value, name):
        if torch.is_tensor(value) and value.dtype in (torch.float32, torch.float64):
            dtype = value.dtype
        elif type(value) is float or type(value) is np.float64:
            dtype = torch.float64
        elif type(value) is np.float32:
            dtype = torch.float32
        else:
            raise ValueError(f"ablation optimizer {name} requires float, float32, or float64 "
                             f"(got {type(value).__name__})")
        result = self.scalar(value, name)
        self.dtypes[id(result)] = (result, dtype)
        tiny = torch.finfo(dtype).tiny
        self.require((result == 0) | (result >= tiny),
                     f"ablation optimizer {name} must be zero or a normal {dtype} value")
        return result

    def proportional(self, a, scale, b, factor, *, exact_equal=True):
        if not self.valid((a >= 0) & (b >= 0) & ((a == 0) == (b == 0))):
            return False
        equal_scale = scale == factor
        full_a = self.dtypes.get(id(a), (None, torch.float64))[1]
        full_b = self.dtypes.get(id(b), (None, torch.float64))[1]
        if exact_equal and full_a == full_b:
            # Equal scales under the same schedule must agree down to the last bit.
            if torch.is_tensor(equal_scale):
                self.valid(~equal_scale | (a == b))
            elif equal_scale:
                return self.valid(a == b)
        return self._close(a, b * (scale / factor))

    def matches(self, current, parent, ratio=1., *, exact_equal=True):
        return self.proportional(current, ratio, parent, 1., exact_equal=exact_equal)

    def exact_scalar(self, saved, raw, expected):
        """Compare a scalar stamp bit-for-bit after rounding expected to raw's dtype."""
        if torch.is_tensor(expected):
            if torch.is_tensor(raw) and raw.is_floating_point():
                expected = expected.to(raw.dtype).double()
            return self.valid(saved == expected)
        canonical = _canonical_replay_scalar(raw, expected)
        if canonical is None:
            return self.valid(
                torch.zeros((), dtype=torch.bool, device=saved.device) if torch.is_tensor(saved) else False)
        return self.valid(saved == canonical)

    def _close(self, current, expected):
        if torch.is_tensor(current) or torch.is_tensor(expected):
            if not torch.is_tensor(current):
                current = torch.full_like(expected, current)
            if not torch.is_tensor(expected):
                expected = torch.full_like(current, expected)
            return self.valid((current >= 0) & (expected >= 0) & torch.isclose(current, expected, rtol=1e-5, atol=0.))
        return min(current, expected) >= 0 and math.isclose(current, expected, rel_tol=1e-5)


def _validate_adamw_options(group, checks, *, native_adamw):
    betas = group["betas"]
    if not isinstance(betas, Sequence) or len(betas) != 2:
        raise ValueError("optimizer group betas must contain two values")
    if native_adamw and not (all(isinstance(b, float) for b in betas) or all(torch.is_tensor(b) for b in betas)):
        raise ValueError("AdamW betas must be both floats or both tensors")
    if group.get("fused") and any(torch.is_tensor(b) and b.ndim for b in betas):
        raise ValueError("fused AdamW requires scalar betas")
    values = tuple(checks.scalar(beta, "betas") for beta in betas)
    for value in values:
        if not checks.valid((value >= 0) & (value < 1)):
            raise ValueError("optimizer group betas must be in [0, 1)")
    for name in ("amsgrad", "maximize", "capturable", "differentiable", "foreach", "fused", "decoupled_weight_decay"):
        if name in ("foreach", "fused") and group.get(name) is None:
            continue
        if name in group and type(group[name]) is not bool:
            raise ValueError(f"optimizer group {name} must be bool")
    if group.get("fused") and group.get("differentiable"):
        raise ValueError("fused AdamW does not support differentiable=True")
    if group.get("fused") and group.get("foreach"):
        raise ValueError("fused and foreach cannot both be True")
    if group.get("foreach") and group.get("differentiable"):
        raise ValueError("foreach AdamW does not support differentiable=True")
    if group.get("foreach") and not group.get("capturable"):
        if torch.is_tensor(group["lr"]):
            raise ValueError("tensor lr requires capturable=True when foreach=True")
        if any(torch.is_tensor(b) for b in betas):
            raise ValueError("tensor betas require capturable=True when foreach=True")
    return values


def _is_muon_optimizer(optimizer):
    return ((type(optimizer).__name__ == "MuonWithAuxAdamW" and hasattr(optimizer, "param_groups"))
            or any("use_muon" in g for g in getattr(optimizer, "param_groups", ())))


def _fused_scalar_keys(group, *, muon=False):
    if muon:
        keys = [k for k in ("lr", "eps", "weight_decay") if torch.is_tensor(group.get(k))]
        if not group.get("use_muon") and any(torch.is_tensor(b) for b in group.get("betas", ())):
            keys.append("betas")
        return keys
    if group.get("fused") is not True:
        return ()
    keys = [k for k in ("eps", "weight_decay") if torch.is_tensor(group[k]) and group[k].is_cuda]
    if any(torch.is_tensor(b) and b.is_cuda for b in group["betas"]):
        keys.append("betas")
    return keys


def _replay_scalars(optimizer, gi, group, keys):
    owner, cached = getattr(optimizer, "_g65_fused_scalars", {}).get(gi, (None, {}))
    if owner is not group or any(k not in cached for k in keys):
        raise ValueError("fused CUDA scalars require eager optimizer preflight before replay")
    return cached


def _canonical_replay_scalar(raw, saved):
    """Round only the host cache to the live dtype, without reading the live tensor."""
    if not torch.is_tensor(raw):
        return saved
    # Shape-only dispatch has no live scalar to round to. Preserve the host
    # arguments for abstract kernels without materializing symbolic values.
    if isinstance(raw, torch._subclasses.FakeTensor) and raw.constant is None:
        return saved
    if not raw.is_floating_point():
        if not float(saved).is_integer():
            return None
        saved = int(saved)
        info = torch.iinfo(raw.dtype)
        if not info.min <= saved <= info.max:
            return None
    # tolist on a 0-D CPU constant returns its Python number without dispatching
    # a scalar read. Explicit CPU placement also works under a CUDA default device.
    return float(torch.tensor(saved, dtype=raw.dtype, device="cpu").tolist())


def _cache_fused_scalars(optimizer, gi, group, values, checks, *, muon=False):
    keys = values.keys() if muon and not checks.graph else _fused_scalar_keys(group, muon=muon)
    if not keys:
        return
    if not checks.graph:
        optimizer._g65_fused_scalars[gi] = (group, {k: values[k] for k in keys})
        return
    cached = _replay_scalars(optimizer, gi, group, keys)
    for key in keys:
        pairs = zip(group[key], cached[key], strict=True) if key == "betas" else ((group[key], cached[key]),)
        for raw, saved in pairs:
            canonical = _canonical_replay_scalar(raw, saved)
            if canonical is None:
                valid = torch.zeros((), dtype=torch.bool, device=raw.device) if torch.is_tensor(raw) else False
            elif torch.is_tensor(raw):
                valid = raw.detach().reshape(()).double() == canonical
            else:
                valid = raw == canonical
            checks.require(valid, f"stale fused {key}", replay_lr=key == "lr")


def _refresh_fused_scalars(optimizer):
    optimizer._g65_fused_scalars = {}
    muon = _is_muon_optimizer(optimizer)
    for gi, group in enumerate(optimizer.param_groups):
        if muon or group.get("fused") is True:
            try:
                _validate_group_options(optimizer, gi, group, _OptimizerChecks(), adamw=not muon, muon=muon,
                                        cache_only=True)
            except (AttributeError, KeyError, OverflowError, RuntimeError, TypeError, ValueError):
                # Leave malformed groups uncached for collective preflight.
                continue


def _on_load_state_dict(optimizer):
    optimizer._g65_loaded_state_dict = True
    _refresh_fused_scalars(optimizer)


def _setup_fused_scalars(optimizer, *, refresh=False):
    if not _is_muon_optimizer(optimizer) and not (
            isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
            and any(group.get("fused") is True for group in optimizer.param_groups)):
        return
    if (getattr(optimizer, "_g65_origin", {}).get("has_role_keys", True)
            and not getattr(optimizer, "_g65_fused_scalars_hooked", False)
            and hasattr(optimizer, "register_load_state_dict_post_hook")):
        optimizer.register_load_state_dict_post_hook(_on_load_state_dict)
        optimizer._g65_fused_scalars_hooked = True
    if refresh:
        _refresh_fused_scalars(optimizer)
    elif not hasattr(optimizer, "_g65_fused_scalars"):
        optimizer._g65_fused_scalars = {}


def _step_optimizer(optimizer, graph, veto=None):
    # Keep invalid counters away from native assertions and lossy fused
    # increment/subtract. Only publish accepted counters to the original views.
    adam_opt = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
    muon_opt = _is_muon_optimizer(optimizer)
    swap = graph and (adam_opt or muon_opt)
    if veto is None and not swap:
        optimizer.step()
        return
    options, counters = [], []
    try:
        for gi, group in enumerate(getattr(optimizer, "param_groups", ())):
            if swap:
                keys = _fused_scalar_keys(group, muon=muon_opt)
                if keys:
                    cached = _replay_scalars(optimizer, gi, group, keys)
                    options.append((group, {k: group[k] for k in keys}))
                    for key in keys:
                        if key == "betas":
                            vals = tuple(_canonical_replay_scalar(raw, saved)
                                         for raw, saved in zip(group[key], cached[key], strict=True))
                            if any(v is None for v in vals):
                                raise ValueError("stale fused betas")
                            group[key] = vals
                        else:
                            val = _canonical_replay_scalar(group[key], cached[key])
                            if val is None:
                                raise ValueError(f"stale fused {key}")
                            group[key] = val
            if veto is not None:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = optimizer.state.get(p)
                    step = state.get("step") if state else None
                    if torch.is_tensor(step):
                        counters.append((state, step))
                        state["step"] = torch.where(veto.to(step.device), torch.zeros_like(step), step)
        optimizer.step()
        with torch.no_grad():
            for state, step in counters:
                updated = state["step"].to(step.dtype).reshape_as(step)
                step.copy_(torch.where(veto.to(step.device), step, updated))
    finally:
        for state, step in counters:
            state["step"] = step
        for group, saved in options:
            group.update(saved)


def _validate_muon_options(group):
    if not 0 <= _native_scalar(group["momentum"], "momentum") < 1:
        raise ValueError("optimizer group momentum must be in [0, 1)")
    if _native_scalar(group["rms_scale"], "rms_scale") < 0:
        raise ValueError("optimizer group rms_scale must be nonnegative")
    if not 0 <= _native_scalar(group.get("nesterov_alpha", 1.), "nesterov_alpha") <= 1e150:
        raise ValueError("optimizer group nesterov_alpha must be in [0, 1e150]")
    for name, minimum in (("ns_steps", 1), ("mup_d_ref", 0)):
        value = _native_scalar(group.get(name, 768), name)
        if not value.is_integer() or value < minimum:
            raise ValueError(f"optimizer group {name} must be an integer >= {minimum}")
    muon = _load_native_muon()
    muon.normalize_ns_precond(group.get("ns_precond"))
    muon.normalize_muon_scale_mode(group.get("scale_mode"))


def _adamw_foreach(group):
    from torch.optim.optimizer import _default_to_fused_or_foreach

    if group.get("foreach") is not None or group.get("fused") is not None:
        return bool(group.get("foreach"))
    if torch.is_tensor(group["lr"]) and not group.get("capturable"):
        return False
    return _default_to_fused_or_foreach(group["params"], group.get("differentiable", False),
                                        use_fused=False)[1]


def _validate_adamw_scalar_shape(group, name, value, checks, foreach):
    tensor = group[name]
    if not torch.is_tensor(tensor) or not tensor.ndim:
        return
    # Fused takes scalar arguments. Foreach skips zero decay before calling
    # _foreach_mul_. Single-tensor operations broadcast into each parameter.
    if group.get("fused"):
        raise ValueError(f"fused AdamW requires scalar {name}")
    if foreach or any(tensor.ndim > p.ndim + (name == "eps" and p.is_complex()) for p in group["params"]):
        if name != "weight_decay" or not checks.valid(value == 0):
            raise ValueError(f"AdamW requires scalar {name} for this group")


_MAX_EXACT_OFFSETS = 262_144


def _is_dense_non_overlapping(tensor):
    if tensor.numel() <= 1:
        return True
    expected = 1
    for stride, size in sorted((st, n) for n, st in zip(tensor.shape, tensor.stride()) if n > 1):
        if stride != expected:
            return False
        expected *= size
    return True


def _same_effective_strides(a, b):
    return a.shape == b.shape and all(a.stride(i) == b.stride(i) for i, n in enumerate(a.shape) if n > 1)


def _element_offsets(tensor):
    # Measure from the lowest address, reversing any negative-stride axis.
    offsets = torch.zeros(1, dtype=torch.int64, device="cpu")
    for n, st in zip(tensor.shape, tensor.stride()):
        if n > 1:
            axis = torch.arange(n, dtype=torch.int64, device="cpu") * abs(st)
            offsets = (offsets[:, None] + axis).flatten()
    return offsets


def _has_internal_overlap(tensor):
    if _is_dense_non_overlapping(tensor):
        return False
    dims = sorted((abs(st), n) for n, st in zip(tensor.shape, tensor.stride()) if n > 1)
    if dims[0][0] == 0:
        return True
    span = 1
    for stride, size in dims:
        if stride < span:
            break
        span += (size - 1) * stride
    else:
        return False
    if len(dims) == 2:
        (st0, n0), (st1, n1) = dims
        # Smallest nonzero index differences giving the same offset.
        divisor = math.gcd(st0, st1)
        return st1 // divisor < n0 and st0 // divisor < n1
    if tensor.numel() > _MAX_EXACT_OFFSETS:
        return True
    # Even under FakeTensorMode these offsets are concrete CPU metadata.
    from torch._subclasses.fake_tensor import unset_fake_temporarily
    with unset_fake_temporarily():
        return torch.unique(_element_offsets(tensor)).numel() < tensor.numel()


def _record_optimizer_storage(checks, tensor, *, active=True, mutable=False):
    if mutable:
        if not torch.is_tensor(tensor) or tensor.layout != torch.strided or tensor.is_inference():
            raise ValueError("optimizer step and moments must be writable and strided")
        if tensor.is_neg() or tensor.is_conj():
            raise ValueError("optimizer writable storage must not use lazy neg/conj views")
        if _has_internal_overlap(tensor):
            raise ValueError("internally overlapping optimizer state storage")
    if not tensor.numel():
        return
    elem = tensor.element_size()
    device = tensor.device
    if hasattr(tensor, "fake_mode"):
        # FakeTensor has storage identity and offsets but no physical address.
        device = (device, tensor.untyped_storage()._cdata)
        base = tensor.storage_offset() * elem
    else:
        base = tensor.data_ptr()
    lo = hi = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        offset = (size - 1) * stride
        lo += min(0, offset)
        hi += max(0, offset)
    spans = checks.active_spans if active else checks.inactive_spans
    spans.setdefault(device, []).append((base + lo * elem, base + (hi + 1) * elem, tensor))


def _optimizer_bytes_overlap(start_a, a, start_b, b):
    """Resolve intersecting bounding spans without reading parameter data."""
    if _is_dense_non_overlapping(a) and _is_dense_non_overlapping(b):
        return True
    width_a, width_b = a.element_size(), b.element_size()
    divisor = math.gcd(*(abs(st) * t.element_size() for t in (a, b)
                         for n, st in zip(t.shape, t.stride()) if n > 1 and st))
    if divisor:
        # Rotate both residue intervals so A starts at zero. B must fit
        # entirely in the gap after A, without wrapping through zero.
        delta = (start_b - start_a) % divisor
        if width_a <= delta and delta + width_b <= divisor:
            return False
    if any(t.numel() > _MAX_EXACT_OFFSETS or hasattr(t, "fake_mode") for t in (a, b)):
        return True
    starts_a = _element_offsets(a).sort().values * width_a + start_a
    starts_b = _element_offsets(b) * width_b + start_b
    # For each B element, count A starts strictly inside (B - width_a, B + width_b).
    lower = torch.searchsorted(starts_a, starts_b - width_a, right=True)
    upper = torch.searchsorted(starts_a, starts_b + width_b)
    return not torch.equal(lower, upper)


def _validate_optimizer_storage(checks):
    for device, active in checks.active_spans.items():
        intervals = [(start, end, True, t) for start, end, t in active]
        intervals.extend((start, end, False, t) for start, end, t in checks.inactive_spans.get(device, ()))
        intervals.sort(key=lambda row: row[0])
        open_active, open_inactive = {}, {}
        expiry = []
        for index, (start, end, is_active, tensor) in enumerate(intervals):
            while expiry and expiry[0][0] <= start:
                _, old, opened = heapq.heappop(expiry)
                del opened[old]
            candidates = open_active.values()
            if is_active:
                candidates = itertools.chain(candidates, open_inactive.values())
            for other_start, other in candidates:
                if _optimizer_bytes_overlap(start, tensor, other_start, other):
                    raise ValueError("overlapping optimizer state storage")
            opened = open_active if is_active else open_inactive
            opened[index] = (start, tensor)
            heapq.heappush(expiry, (end, index, opened))


def _validate_optimizer_step(step, p, checks, *, muon_opt, multi_tensor, fused=False):
    if (not torch.is_tensor(step) or step.numel() != 1 or step.layout != torch.strided
            or step.is_complex() or step.dtype == torch.bool or step.is_inference()):
        raise ValueError("optimizer state step must be a writable real scalar tensor")
    if multi_tensor and step.dtype not in (p.dtype, torch.float32, torch.float64):
        raise ValueError("unsupported multi-tensor AdamW step dtype")
    if step.device.type not in ("cpu", p.device.type):
        raise ValueError("invalid optimizer step device")
    fp32_backend = fused or muon_opt
    if step.is_floating_point():
        safe = {torch.float16: 2047., torch.bfloat16: 255., torch.float32: 16777215.,
                torch.float64: float((1 << 53) - 1)}.get(step.dtype)
        if safe is None:
            raise ValueError("unsupported optimizer step dtype")
        if fp32_backend:
            safe = min(safe, 16777215.)
        valid = torch.isfinite(step) & (step >= 0) & (step <= safe) & (step == torch.trunc(step))
    else:
        safe = torch.iinfo(step.dtype).max - 1
        if fp32_backend:
            safe = min(safe, (1 << 24) - 1)
        valid = (step >= 0) & (step <= safe)
    checks.require(valid, "invalid optimizer step counter")


_NORM_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128)


def _record_optimizer_gradient(checks, p):
    grad = p.grad
    if grad is not None:
        if (grad.layout != torch.strided or grad.is_sparse or grad.is_inference()
                or grad.shape != p.shape or grad.device != p.device
                or grad.dtype != p.dtype or grad.dtype not in _NORM_DTYPES
                or grad.is_neg() or grad.is_conj()):
            raise ValueError("optimizer requires writable dense gradients matching their parameters")
        _record_optimizer_storage(checks, grad, active=True, mutable=True)


def _record_optimizer_options(checks, group):
    seen = set()

    def record(value):
        if torch.is_tensor(value):
            if value.layout != torch.strided:
                raise ValueError("optimizer tensor options must be strided")
            _record_optimizer_storage(checks, value, active=False)
        elif (isinstance(value, (Mapping, Sequence)) and not isinstance(value, (str, bytes))
              and id(value) not in seen):
            seen.add(id(value))
            for item in value.values() if isinstance(value, Mapping) else value:
                record(item)

    for key, value in group.items():
        if key not in ("params", "param_names"):
            record(value)


def _valid_optimizer_moment(moment, name):
    # Adam updates the two components of complex tensors independently.
    components = (moment.real, moment.imag) if moment.is_complex() else (moment,)
    valid = torch.isfinite(components[0]).all()
    if len(components) == 2:
        valid = valid & torch.isfinite(components[1]).all()
    if name in ("exp_avg_sq", "max_exp_avg_sq"):
        for component in components:
            valid = valid & (component >= 0).all()
    return valid


def _validate_optimizer_state(optimizer, group, checks, *, seen_states, matrix, native_adamw, muon_opt,
                              foreach, group_lr):
    from torch.optim.optimizer import _device_dtype_check_for_fused, _get_capturable_supported_devices

    sgd_opt = isinstance(optimizer, torch.optim.SGD)
    uses_device_predicate = _load_native_muon()._uses_device_predicate if muon_opt and not matrix else None
    lr_nonzero = True if torch.is_tensor(group_lr) else group_lr != 0.
    fused_momentum = sgd_opt and group.get("fused") is True and group["momentum"] != 0
    initialized = None
    moments = ("momentum_buffer",) if matrix else ("exp_avg", "exp_avg_sq")
    if not matrix and group.get("amsgrad"):
        moments += ("max_exp_avg_sq",)
    for p in group["params"]:
        _record_optimizer_gradient(checks, p)
        grad = p.grad
        # DDP train_step votes before gradients are populated, whereas
        # finish_step already knows which parameters participate.
        if muon_opt and not p.is_floating_point():
            raise ValueError("Muon requires real floating-point parameters")
        if matrix:
            if not p.numel() or not (p.ndim == 2 or (p.ndim == 4 and p.shape[2:] == (1, 1))):
                raise ValueError("Muon parameter must be nonempty and 2D or 1x1 Conv2d")
            if grad is not None and grad.dtype == torch.float64:
                checks.require(~(grad.isfinite() & (grad.abs() > torch.finfo(torch.float32).max)).any(),
                               "FP64 gradient exceeds FP32 momentum_buffer range")
        if p.layout != torch.strided:
            raise ValueError("optimizer requires dense parameters")
        active = grad is not None or (checks.before_backward and p.requires_grad)
        has_state = p in optimizer.state
        if active and not has_state and (native_adamw or muon_opt or (sgd_opt and group["momentum"] != 0)):
            if type(optimizer.state) is not defaultdict or optimizer.state.default_factory is not dict:
                raise ValueError("optimizer.state must be defaultdict(dict) to initialize missing active parameters")
        state = optimizer.state[p] if has_state else None
        if has_state:
            # Distinct mapping wrappers can share a writable backing store.
            if type(state) is not dict:
                raise ValueError("optimizer parameter state must be a mutable mapping of type dict")
            if id(state) in seen_states:
                raise ValueError("shared optimizer parameter state container across parameters")
            seen_states.add(id(state))
        muon_fused = (active and uses_device_predicate is not None and bool(getattr(optimizer, "fused_adamw", False))
                      and not bool(group.get("cautious", False)) and bool(uses_device_predicate(p.device))
                      and lr_nonzero)
        fused = (active and not matrix and bool(group.get("fused"))) or muon_fused
        if fused:
            try:
                _device_dtype_check_for_fused(p)
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc
            if not _is_dense_non_overlapping(p):
                raise ValueError("fused optimizer requires dense non-overlapping parameter layout")
            if grad is not None and (grad.dtype != p.dtype or grad.device != p.device
                                     or not _is_dense_non_overlapping(grad) or not _same_effective_strides(grad, p)):
                raise ValueError("fused optimizer requires matching dense non-overlapping gradient layout")
        _record_optimizer_storage(checks, p, active=active, mutable=active)
        if active and sgd_opt and state and (group["momentum"] != 0 or "momentum_buffer" in state):
            buf = state.get("momentum_buffer")
            if (not torch.is_tensor(buf) or buf.layout != torch.strided or buf.shape != p.shape
                    or buf.device != p.device or buf.dtype != p.dtype):
                raise ValueError("missing or invalid SGD momentum_buffer")
            checks.require(_valid_optimizer_moment(buf, "momentum_buffer"), "nonfinite SGD momentum_buffer")
        if active and fused_momentum:
            present = has_state and "momentum_buffer" in state
            if initialized is not None and present != initialized:
                raise ValueError("fused SGD requires momentum_buffer on all or none of the active parameters in a group")
            initialized = present
        if not active or (not native_adamw and not muon_opt):
            for name, value in (state or {}).items():
                if not torch.is_tensor(value):
                    continue
                if fused and (not sgd_opt or name == "momentum_buffer"):
                    match_param = name != "step" or (value.shape == p.shape and value.numel() > 1)
                    if (not _is_dense_non_overlapping(value)
                            or match_param and (value.device != p.device or not _same_effective_strides(value, p))):
                        raise ValueError(f"fused optimizer requires matching dense non-overlapping {name} layout")
                _record_optimizer_storage(checks, value, active=active, mutable=active)
            continue
        capturable = native_adamw and group.get("capturable") and not group.get("fused")
        if capturable and p.device.type not in _get_capturable_supported_devices():
            raise ValueError("unsupported device for capturable AdamW")
        if not state:
            continue
        multi_tensor = native_adamw and (foreach or group.get("fused"))
        for name in moments:
            moment = state.get(name)
            # Only Muon matrix momentum is converted to FP32 before use.
            match_dtype = not matrix
            if (not torch.is_tensor(moment) or moment.layout != torch.strided or moment.shape != p.shape
                    or moment.device != p.device or moment.is_inference()
                    or not (moment.is_floating_point() or (native_adamw and p.is_complex() and moment.dtype == p.dtype))
                    or (match_dtype and moment.dtype != p.dtype)):
                raise ValueError(f"missing or invalid optimizer state {name}")
            valid = _valid_optimizer_moment(moment, name)
            if matrix:
                checks.require(valid, "nonfinite Muon momentum_buffer")
                if moment.dtype == torch.float64:
                    checks.require((moment.abs() <= torch.finfo(torch.float32).max).all(),
                                   "FP64 Muon momentum_buffer exceeds FP32 range")
            else:
                checks.require(valid, f"invalid numerical values in optimizer state {name}")
            if fused and (not _is_dense_non_overlapping(moment) or not _same_effective_strides(moment, p)):
                raise ValueError(f"fused AdamW requires matching dense non-overlapping {name} layout")
        for name in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
            if name in state:
                _record_optimizer_storage(checks, state[name], mutable=True)
        if not matrix:
            step = state.get("step")
            _validate_optimizer_step(step, p, checks, muon_opt=muon_opt, multi_tensor=multi_tensor,
                                     fused=fused)
            if group.get("differentiable") and step.requires_grad:
                raise ValueError("differentiable AdamW does not support step.requires_grad")
            if capturable and step.device.type != p.device.type:
                raise ValueError("capturable AdamW requires step on the parameter device")


def _validate_sgd_options(group):
    for name in ("lr", "momentum", "dampening", "weight_decay", "nesterov", "maximize",
                 "foreach", "differentiable", "fused"):
        if name not in group:
            raise ValueError(f"missing required optimizer group {name}")
    for name in ("nesterov", "maximize", "differentiable", "foreach", "fused"):
        if name in ("foreach", "fused") and group[name] is None:
            continue
        if type(group[name]) is not bool:
            raise ValueError(f"optimizer group {name} must be bool")
    if sum(bool(group[name]) for name in ("fused", "foreach", "differentiable")) > 1:
        raise ValueError("SGD fused, foreach and differentiable are mutually exclusive")

    def scalar(name):
        value = group[name]
        # Native SGD takes host scalars. Keep the original tensor in the group
        # so the storage check can still detect aliases with mutable gradients.
        if (torch.is_tensor(value) and not value.is_cuda and value.device.type == "cpu"
                and value.ndim == 0 and value.layout == torch.strided and not _unsafe_scalar_tensor(value)):
            value = value.detach().item()
        return _native_scalar(value, name)

    momentum = scalar("momentum")
    dampening = scalar("dampening")
    if momentum < 0 or scalar("weight_decay") < 0:
        raise ValueError("SGD momentum and weight_decay must be nonnegative")
    if group["nesterov"] and (momentum <= 0 or dampening != 0):
        raise ValueError("SGD nesterov requires positive momentum and zero dampening")


def _validate_group_options(optimizer, gi, group, checks, *, adamw, muon, cache_only=False):
    if muon:
        for name in ("cautious", "use_muon", "nesterov", "is_new_module", "is_backbone", "is_projector"):
            if name in group and type(group[name]) is not bool:
                raise ValueError(f"optimizer group {name} must be bool")
        if type(getattr(optimizer, "fused_adamw", False)) is not bool:
            raise ValueError("optimizer fused_adamw must be bool")
    matrix = muon and group.get("use_muon", False)
    required = ("lr", "weight_decay", "eps") + (("momentum", "ns_steps", "rms_scale") if matrix else ("betas",))
    if adamw:
        required += ("amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused")
        # AdamW versions inheriting Adam.step also index this option.
        if "decoupled_weight_decay" in optimizer.defaults:
            required += ("decoupled_weight_decay",)
    for name in required:
        if name not in group:
            raise ValueError(f"missing required optimizer group {name}")
    foreach = adamw and _adamw_foreach(group)
    values = {"lr": checks.rate(group["lr"], "lr")}
    if not cache_only:
        for name in ("base_lr", "initial_lr"):
            if name in group:
                checks.rate(group[name], name)
    for name in ("weight_decay", "eps"):
        value = values[name] = checks.scalar(group[name], name)
        positive = muon and name == "eps"
        if not checks.valid(value > 0 if positive else value >= 0):
            raise ValueError(f"optimizer group {name} must be {'positive' if positive else 'nonnegative'}")
        if adamw:
            if (name == "weight_decay" and not isinstance(optimizer, torch.optim.AdamW)
                    and torch.is_tensor(group[name]) and group[name].ndim):
                raise ValueError("Adam requires scalar weight_decay")
            _validate_adamw_scalar_shape(group, name, value, checks, foreach)
    if matrix:
        _validate_muon_options(group)
    else:
        values["betas"] = _validate_adamw_options(group, checks, native_adamw=adamw)
    if adamw or muon:
        _cache_fused_scalars(optimizer, gi, group, values, checks, muon=muon)
    return matrix, foreach, values["lr"]


def _validate_optimizer_groups(optimizer, groups, checks, *, model_params=None, readonly_params=()):
    if optimizer is not None and type(getattr(optimizer, "state", None)) not in (dict, defaultdict):
        raise ValueError("invalid optimizer state mapping")
    visited = set()
    seen_states = set()
    adam_opt = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
    sgd_opt = isinstance(optimizer, torch.optim.SGD)
    checks.active_spans.clear()
    checks.inactive_spans.clear()
    muon = _is_muon_optimizer(optimizer)
    bound_respect = _optimizer_config(optimizer, "respect_param_lr_scale")
    if bound_respect is not None and type(bound_respect) is not bool:
        raise ValueError("bound respect_param_lr_scale must be bool")
    bound_bb = _optimizer_config(optimizer, "backbone_lr_scale")
    if bound_bb is not None:
        bound_bb = _ablation_scalar(bound_bb, "backbone_lr_scale", positive=True)
    if (adam_opt or muon) and not checks.graph:
        _setup_fused_scalars(optimizer)
    require_respect = getattr(optimizer, "_g65_require_respect_stamp", bound_respect is not None)
    # Legacy checkpoints omit the backbone stamp throughout. Reject partial loss.
    require_bb = (getattr(optimizer, "_g65_require_backbone_stamp", False)
                  and any("_g65_backbone_lr_scale" in g for g in groups))
    for gi, group in enumerate(groups):
        respect = group.get("_g65_respect_param_lr_scale")
        if "_g65_respect_param_lr_scale" in group:
            if type(respect) is not bool or bound_respect is not None and respect is not bound_respect:
                raise ValueError("invalid optimizer respect_param_lr_scale")
        elif require_respect and "use_muon" in group:
            raise ValueError("missing optimizer respect_param_lr_scale")
        if require_bb and "_g65_backbone_lr_scale" not in group:
            raise ValueError("missing optimizer backbone_lr_scale")
        if muon and "_g65_backbone_lr_scale" in group:
            bb_scale = _ablation_scalar(group["_g65_backbone_lr_scale"], "backbone_lr_scale", positive=True)
            if bound_bb is not None and bb_scale != bound_bb:
                raise ValueError("invalid optimizer backbone_lr_scale")
        if not adam_opt and not muon:
            if sgd_opt:
                _validate_sgd_options(group)
            elif group.get("fused") is not None and type(group["fused"]) is not bool:
                raise ValueError("optimizer group fused must be bool")
            for name in ("lr", "base_lr", "initial_lr"):
                if name in group:
                    checks.rate(group[name], name)
            matrix = foreach = False
            group_lr = group.get("lr")
        else:
            matrix, foreach, group_lr = _validate_group_options(
                optimizer, gi, group, checks, adamw=adam_opt, muon=muon)
        _record_optimizer_options(checks, group)
        visited.update(id(p) for p in group["params"])
        _validate_optimizer_state(optimizer, group, checks, seen_states=seen_states, matrix=matrix,
                                  native_adamw=adam_opt, muon_opt=muon, foreach=foreach, group_lr=group_lr)
    if model_params is not None:
        for p in model_params:
            if id(p) not in visited:
                visited.add(id(p))
                _record_optimizer_storage(checks, p, active=False)
                _record_optimizer_gradient(checks, p)
    for p in readonly_params:
        if id(p) not in visited:
            _record_optimizer_storage(checks, p, active=False)
    _validate_optimizer_storage(checks)


def _peer_params(group, ablation_ids, bound_respect):
    respect = bound_respect if bound_respect is not None else group.get("_g65_respect_param_lr_scale", True)
    if "use_muon" in group:
        return (p for p in group["params"] if id(p) not in ablation_ids and _muon_param_scale(p, respect) == 1.)
    return (p for p in group["params"] if id(p) not in ablation_ids and getattr(p, "_muon_lr_scale", 1.) == 1.
            and getattr(p, "_lr_scale", 1.) == 1.)


def _distinct_backbone(group, bound_backbone):
    # Only a known unit multiplier permits unseparated backbone parameters as base peers.
    return bool(group.get("is_backbone")) or ("use_muon" in group and bound_backbone != 1.)


def _unscaled_peer(group, ablation_ids, *, bound_respect=None, backbone_ids=(), bound_backbone=None):
    # Native Muon merges parameters by multiplier, even across backbone and ablation roles.
    distinct = _distinct_backbone(group, bound_backbone) and not group.get("is_new_module")
    return (not group.get("is_projector") and not group.get("is_backbone")
            and any(not distinct or id(p) not in backbone_ids
                    for p in _peer_params(group, ablation_ids, bound_respect)))


def _backbone_peer(group, ablation_ids, backbone_ids, *, bound_respect=None, bound_backbone=None):
    return (not group.get("is_projector") and not group.get("is_new_module")
            and _distinct_backbone(group, bound_backbone)
            and any(id(p) in backbone_ids for p in _peer_params(group, ablation_ids, bound_respect)))


def _same_rate_metadata(a, b):
    return all((name in a) == (name in b) for name in ("base_lr", "initial_lr"))


def _muon_peer_families(peers):
    base_aux = [g for g in peers if not g.get("use_muon") and not g.get("is_new_module")]
    new_aux = [g for g in peers if not g.get("use_muon") and g.get("is_new_module")]
    base_matrix = [g for g in peers if g.get("use_muon") and not g.get("is_new_module")]
    new_matrix = [g for g in peers if g.get("use_muon") and g.get("is_new_module")]
    return base_aux, new_aux, base_matrix, new_matrix


def _muon_param_scale(p, respect):
    attr = "_muon_lr_scale"
    if respect and not hasattr(p, attr):
        attr = "_lr_scale"
    return _ablation_scalar(getattr(p, attr, 1.), attr, positive=True)


def _param_lr_hint(p):
    if hasattr(p, "_muon_lr_scale"):
        return None
    return _ablation_scalar(getattr(p, "_lr_scale", 1.), "_lr_scale", positive=True)


def _infer_respect_param_lr_scale(groups, initial, ablation_ids, backbone_ids, bound_bb, *, new_scale=None,
                                  check_separation=True, initial_wds=None):
    """Recover native hint handling from destination buckets and construction peaks only."""
    evidence = set()
    refs = defaultdict(set)
    hinted = []
    unscaled_keys, hinted_keys = set(), set()
    unscaled_unknown, hinted_unknown = set(), set()
    error = "inconsistent optimizer respect_param_lr_scale"
    for index, group in enumerate(groups):
        if group.get("is_projector"):
            continue
        new = bool(group.get("is_new_module"))
        marked = bool(group.get("is_backbone"))
        if not new and backbone_ids is None and bound_bb != 1. and not marked:
            continue
        family = bool(group.get("use_muon")), new
        peak = None if initial is None else initial[index]
        reference = (not marked and peak is not None and peak > 0
                     and not any(id(p) in ablation_ids for p in group["params"]))
        buckets = defaultdict(lambda: (set(), set()))
        for p in group["params"]:
            if id(p) in ablation_ids:
                continue
            in_bb = not new and backbone_ids is not None and id(p) in backbone_ids
            hints, explicit = buckets[in_bb]
            hint = _param_lr_hint(p)
            if hint is None:
                explicit.add(_muon_param_scale(p, False))
            else:
                hints.add(hint)
            if reference and (not in_bb or bound_bb == 1.):
                if hint in (None, 1.):
                    refs[family].add(peak / _muon_param_scale(p, False))
                else:
                    hinted.append((family, peak, hint))
        # With zero peaks, native grouping itself distinguishes a separated
        # hint from an ordinary bucket. Never read tensor decay during replay.
        wd = initial_wds[index] if initial_wds is not None else _initial_weight_decay(group, allow_device=False)
        if not marked and set(buckets) == {False} and not any(id(p) in ablation_ids for p in group["params"]):
            hints, explicit = buckets[False]
            if not explicit and len(hints) == 1:
                if isinstance(wd, Real) and not isinstance(wd, bool):
                    keys = unscaled_keys if 1. in hints else hinted_keys
                    keys.add((*family, marked, float(wd)))
                else:
                    unknown = unscaled_unknown if 1. in hints else hinted_unknown
                    unknown.add((*family, marked))
        for hints, explicit in buckets.values():
            if len(hints) > 1:
                evidence.add(False)
            for scale in explicit:
                for hint in hints:
                    if scale == 1.:
                        if hint != 1.:
                            evidence.add(False)
                    elif math.isclose(scale, hint, rel_tol=1e-6):
                        evidence.add(True)
                    elif hint != 1.:
                        raise ValueError(error)
    for (matrix, new), peak, hint in hinted:
        bases = refs[matrix, new]
        if not bases and new_scale is not None:
            bases = {r * new_scale if new else r / new_scale for r in refs[matrix, not new]}
        for base in bases:
            ratio = peak / base
            if math.isclose(ratio, hint, rel_tol=1e-5):
                evidence.add(True)
            elif math.isclose(ratio, 1., rel_tol=1e-5):
                evidence.add(False)
            else:
                raise ValueError(error)
    if check_separation and not evidence:
        unscaled_families = {k[:3] for k in unscaled_keys} | unscaled_unknown
        hinted_families = {k[:3] for k in hinted_keys} | hinted_unknown
        if (unscaled_keys & hinted_keys or unscaled_unknown & hinted_families
                or hinted_unknown & unscaled_families):
            evidence.add(True)
    if len(evidence) > 1:
        raise ValueError(error)
    return next(iter(evidence), None)


def _infer_new_scale(groups, initial, ablation_ids, backbone_ids, respect, bound_bb, *, ablation_scales=None):
    """Recover role ratios from destination peaks, never from checkpoint rates."""
    if initial is None or not any(g.get("is_new_module") for g in groups):
        return None
    # A singleton base bucket can consist entirely of unmarked backbone parameters.
    if backbone_ids is None and bound_bb != 1. and not any(g.get("is_backbone") for g in groups):
        return None
    peaks = defaultdict(set)
    for group, peak in zip(groups, initial, strict=True):
        if peak is None or peak <= 0 or group.get("is_projector") or group.get("is_backbone"):
            continue
        new = bool(group.get("is_new_module"))
        ablation = any(id(p) in ablation_ids for p in group["params"])
        if ablation and (not new or ablation_scales is None or "_g65_source_group_id" in group
                         or "_g65_ablation_kind" in group):
            continue
        scales = []
        for p in group["params"]:
            if ablation and id(p) in ablation_scales:
                scales.append(ablation_scales[id(p)])
                continue
            if respect is None and _param_lr_hint(p) not in (None, 1.):
                continue
            scale = _muon_param_scale(p, bool(respect))
            if not new and backbone_ids is not None and id(p) in backbone_ids:
                if bound_bb is None:
                    continue
                scale *= bound_bb
            scales.append(scale)
        if scales and scales[0] > 0 and all(math.isclose(scales[0], s, rel_tol=1e-6) for s in scales):
            peaks[bool(group.get("use_muon")), new].add(peak / scales[0])
    scale = None
    for matrix in (False, True):
        bases, news = peaks[matrix, False], peaks[matrix, True]
        if not bases or not news:
            continue
        # Binding has no model names to distinguish an unmarked backbone.
        # Defer ambiguous families until bridge validation has those names.
        if backbone_ids is None and len(bases) > 1:
            continue
        for base in bases:
            for new in news:
                ratio = _ablation_scalar(new / base, "new_module_lr_scale", positive=True)
                if scale is not None and not math.isclose(scale, ratio, rel_tol=1e-6):
                    raise ValueError("inconsistent optimizer new_module_lr_scale")
                scale = ratio
    return scale


def _zero_rates(groups, checks):
    return all(checks.valid(checks.rate(group[k], k) == 0)
               for group in groups for k in ("lr", "base_lr", "initial_lr") if k in group)


def _validate_all_new_rates(groups, initial, checks):
    return _validate_anchored_rates(groups, initial, checks, only_new=True)


def _validate_anchored_rates(groups, initial, checks, *, only_new=False):
    # With no ordinary reference, a common multiplier error preserves every
    # group ratio. Anchor peaks to the destination, allowing a paused schedule.
    ref = None
    for group, peak in zip(groups, initial, strict=True):
        if only_new and not group.get("is_new_module"):
            continue
        if peak is None or peak <= 0:
            if not _zero_rates([group], checks):
                return False
            continue
        limit = peak
        for key in ("base_lr", "initial_lr"):
            if key not in group:
                continue
            value = checks.rate(group[key], key)
            if torch.is_tensor(value):
                checks.valid((value == 0) | torch.isclose(value, torch.full_like(value, peak), rtol=1e-5, atol=0.))
            elif value != 0 and not checks.matches(value, peak, exact_equal=False):
                return False
            if key == "base_lr":
                limit = value
        # checks.rate already requires nonnegative rates, so a zero limit
        # allows only a zero live rate.
        if not checks.valid(checks.rate(group["lr"], "lr") <= limit * (1. + 1e-5)):
            return False
        if ref is None:
            ref, ref_peak = group, peak
        elif not _rates_match(group, ref, peak, checks, factor=ref_peak):
            return False
    return True


def _validate_tagged_ablation_members(group, live):
    tagged = "_g65_source_group_id" in group or "_g65_ablation_kind" in group
    if tagged and any(p not in live or group.get("_g65_ablation_kind", live[p][0]) != live[p][0]
                      for p in group["params"]):
        raise ValueError("stale freeze or sink lr_scale, rebuild the optimizer after checkpoint load")
    return tagged


def _validate_mixed_muon_bucket(group, ablation, live, checks, respect, backbone_ids, bound_bb):
    if _validate_tagged_ablation_members(group, live):
        return
    scales = {live[p][1] for p in ablation if p.requires_grad}
    if not scales:
        return
    error = "stale freeze or sink lr_scale, rebuild the optimizer after checkpoint load"
    if len(scales) != 1:
        raise ValueError(error)
    ab_scale, = scales
    for p in group["params"]:
        if p in live:
            continue
        backbone = not group.get("is_new_module") and id(p) in backbone_ids
        if ((respect is None and _param_lr_hint(p) not in (None, 1.)) or (backbone and bound_bb is None)):
            if not _zero_rates([group], checks):
                raise ValueError(error)
            continue
        scale = _muon_param_scale(p, bool(respect)) * (bound_bb if backbone else 1.)
        if not math.isclose(scale, ab_scale, rel_tol=1e-6):
            raise ValueError(error)


def _validate_muon_new_module_roles(optimizer, groups, peers, checks, *, ablation_ids=(), respect=None,
                                    inferred_new=None, backbone_ids=(), bound_bb=None, snapshots=None):
    origin = getattr(optimizer, "_g65_origin", {})
    if origin.get("invalidated"):
        return False
    base_aux, new_aux, base_matrix, new_matrix = _muon_peer_families(peers)
    # Hand-built Aux groups without module roles can have independent warmups.
    if not ablation_ids and not origin.get("has_role_keys", any("is_new_module" in g for g in groups)):
        base_aux = []
    for family in (base_aux, base_matrix, new_matrix, new_aux):
        if not all(_rates_match(g, family[0], 1., checks) for g in family[1:]):
            return False
    native = origin.get("native_new_module_lr_scale")
    for group in groups:
        matrix = bool(group.get("use_muon"))
        if group.get("is_new_module") and not (base_matrix if matrix else base_aux):
            if native is None and (origin.get("matched_build") is None
                                   or matrix in origin.get("ambiguous_families", ())):
                return False
    initial, conflict = _resolved_initial_lrs(_initial_snapshots(optimizer) if snapshots is None else snapshots)
    if conflict:
        return False
    rates = {} if initial is None else {id(g): r for g, r in zip(groups, initial, strict=True)}
    bound = _optimizer_config(optimizer, "new_module_lr_scale") or native or inferred_new
    if (bound is None and base_matrix and new_matrix
            and (initial is None or all((rates[id(g)] or 0.) > 0 for g in (base_matrix[0], new_matrix[0])))):
        bound, _, _ = _muon_new_multiplier(peers, checks, new_aux + base_aux, has_bound=False)
        if bound is None:
            return False

    if not base_aux and not base_matrix:
        if initial is not None and not _validate_all_new_rates(groups, initial, checks):
            return False
    else:
        for new, base, other_base in ((new_aux, base_aux, base_matrix), (new_matrix, base_matrix, base_aux)):
            if not new:
                continue
            if base:
                if bound is None:
                    if not _zero_rates(new, checks):
                        return False
                elif not all(_rates_match(g, base[0], bound, checks) for g in new):
                    return False
            elif initial is not None:
                peak, ref = rates[id(new[0])], rates[id(other_base[0])]
                if peak is not None and peak > 0 and ref is not None and ref > 0:
                    if not _rates_match(new[0], other_base[0], peak, checks, factor=ref):
                        return False
                else:
                    # A disabled schedule cannot anchor its counterpart.
                    family = [g for g in groups if g.get("is_new_module")
                              and g.get("use_muon") == new[0].get("use_muon")]
                    if not _validate_all_new_rates(family, [rates[id(g)] for g in family], checks):
                        return False

    peer_ids = {id(g) for g in peers}
    for group in groups:
        params = group["params"]
        if (group.get("is_projector") or group.get("is_backbone")
                or any(p.requires_grad and id(p) in ablation_ids for p in params)):
            continue
        if any(id(p) in ablation_ids for p in params):
            params = [p for p in params if id(p) not in ablation_ids]
            if not params:
                continue
        is_new = bool(group.get("is_new_module"))
        if is_new:
            if "new_module_lr_scale" in group:
                raw_stamp = group["new_module_lr_scale"]
                saved = checks.scalar(raw_stamp, "new_module_lr_scale")
                if not checks.valid(saved > 0) or (
                        bound is not None and not checks.exact_scalar(saved, raw_stamp, bound)):
                    return False
            elif bound is not None and getattr(optimizer, "_g65_require_new_stamp", False):
                return False
        if not params:
            return False
        peer = id(group) in peer_ids
        if not peer and not is_new and all(id(p) in backbone_ids and _param_lr_hint(p) in (None, 1.)
                                           and _muon_param_scale(p, False) == 1. for p in params):
            continue  # Validated by _validate_backbone_groups.
        if ((respect is None and any(_param_lr_hint(p) not in (None, 1.) for p in params))
                or (not is_new and bound_bb is None and any(id(p) in backbone_ids for p in params))):
            if not _zero_rates([group], checks):
                return False
            continue

        # Native buckets may merge ordinary and unmarked backbone parameters
        # when their effective multipliers coincide.
        scales = (_muon_param_scale(p, bool(respect)) * (bound_bb if not is_new and id(p) in backbone_ids else 1.)
                  for p in params)
        scale = 1. if peer else next(scales)
        if not all(math.isclose(scale, s, rel_tol=1e-6) for s in scales):
            return False
        if peer:
            continue
        same_new, same_base, other_base = ((new_matrix, base_matrix, base_aux) if group.get("use_muon")
                                           else (new_aux, base_aux, base_matrix))
        direct, opposite = (same_new, same_base) if is_new else (same_base, same_new)
        if direct:
            if (checks.graph and "initial_lr" not in direct[0] and torch.is_tensor(group.get("initial_lr"))):
                # Report unmatched device metadata through the replay veto.
                checks.valid(torch.zeros_like(group["initial_lr"], dtype=torch.bool).reshape(()))
                continue
            if not _rates_match(group, direct[0], scale, checks):
                # A direct setup probe may inspect a flat warmup before the
                # scheduler applies ordinary hints. Never relax step preflight,
                # replay, or groups replaced by load_state_dict.
                if not (checks.allow_staged_rates and not is_new and isinstance(group, _MuonGroupDict)
                        and all(p.grad is None and _param_lr_hint(p) not in (None, 1.) for p in params)
                        and "initial_lr" not in group and group["lr"] == direct[0]["lr"]
                        and (group.get("base_lr") == rates.get(id(group))
                             or (group["lr"] == 0. and group.get("base_lr") == direct[0].get("base_lr")))):
                    return False
        elif opposite:
            if bound is None:
                if not _zero_rates([group], checks):
                    return False
            elif not _rates_match(group, opposite[0], bound * scale if is_new else scale, checks,
                                  factor=1. if is_new else bound):
                return False
        elif initial is not None:
            peak = rates[id(group)]
            ref = other_base[0] if other_base else None
            if (peak or 0.) > 0 and ref is not None and (rates[id(ref)] or 0.) > 0:
                if not _rates_match(group, ref, peak, checks, factor=rates[id(ref)]):
                    return False
            elif not _validate_anchored_rates([group], [peak], checks):
                return False
        else:
            return False
    return True


def _infer_backbone_scale(groups, rates, backbone_ids, ablation_ids, respect, new_scale=None, *,
                          strict: bool = True, measured=None):
    # Native Muon can merge backbone and ordinary parameters at unit scale.
    if new_scale is None:
        new_scale = _infer_new_scale(groups, rates, ablation_ids, backbone_ids, respect, None)
    bases, new_bases = defaultdict(set), defaultdict(set)
    pure = []
    for group, rate in zip(groups, rates, strict=True):
        if group.get("is_projector") or not group["params"]:
            continue
        matrix = bool(group.get("use_muon"))
        if group.get("is_new_module"):
            if new_scale and rate is not None and any(True for _ in _peer_params(group, ablation_ids, respect)):
                new_bases[matrix].add(rate / new_scale)
        elif all(id(p) in backbone_ids and id(p) not in ablation_ids for p in group["params"]):
            if respect is None and any(_param_lr_hint(p) not in (None, 1.) for p in group["params"]):
                if strict and rate not in (None, 0):
                    raise ValueError("cannot infer optimizer backbone_lr_scale")
                continue
            param_scales = [_muon_param_scale(p, bool(respect)) for p in group["params"]]
            if not all(math.isclose(param_scales[0], s, rel_tol=1e-6) for s in param_scales):
                raise ValueError("inconsistent optimizer backbone_lr_scale")
            pure.append((matrix, None if rate is None else rate / param_scales[0]))
        elif not group.get("is_backbone") and any(
                id(p) not in backbone_ids for p in _peer_params(group, ablation_ids, respect)):
            bases[matrix].add(rate)
    scale = None
    unmatched = False
    for matrix, rate in pure:
        refs = bases[matrix] | new_bases[matrix]
        pos_refs = {r for r in refs if r is not None and r > 0}
        if pos_refs:
            if rate is None:
                if strict:
                    raise ValueError("cannot infer optimizer backbone_lr_scale")
                continue
            for base in pos_refs:
                ratio = _ablation_scalar(rate / base, "backbone_lr_scale", positive=True)
                if scale is not None and not math.isclose(scale, ratio, rel_tol=1e-5):
                    raise ValueError("inconsistent optimizer backbone_lr_scale")
                scale = ratio
                if measured is not None:
                    measured.append(True)
        elif 0. in refs:
            if rate != 0 and strict:
                raise ValueError("cannot infer optimizer backbone_lr_scale")
        else:
            unmatched = True
    if strict and unmatched and scale is None and any(rate != 0 for _, rate in pure):
        raise ValueError("cannot infer optimizer backbone_lr_scale")
    return 1. if strict and not pure else scale


def _validate_backbone_groups(optimizer, groups, peers, checks, *, backbone_ids, ablation_ids,
                              bound_respect, bound_backbone, new_scale=None, snapshots=None):
    initial, conflict = _resolved_initial_lrs(_initial_snapshots(optimizer) if snapshots is None else snapshots)
    if conflict:
        return False
    bb_peers = [g for g in groups if _backbone_peer(g, ablation_ids, backbone_ids, bound_respect=bound_respect,
                                                    bound_backbone=bound_backbone)]
    for group in bb_peers:
        for p in group["params"]:
            if id(p) in ablation_ids:
                continue
            if group.get("is_backbone") and id(p) not in backbone_ids:
                return False
            if bound_backbone is None or (bound_respect is None and _param_lr_hint(p) not in (None, 1.)):
                if not _zero_rates([group], checks):
                    return False
                continue
            scale = _muon_param_scale(p, bool(bound_respect))
            if id(p) in backbone_ids:
                scale *= bound_backbone
            if not math.isclose(scale, bound_backbone, rel_tol=1e-6):
                return False
    bb_aux = [g for g in bb_peers if not g.get("use_muon")]
    bb_matrix = [g for g in bb_peers if g.get("use_muon")]
    base_aux, new_aux, base_matrix, new_matrix = _muon_peer_families(peers)
    if new_scale is None:
        new_scale = getattr(optimizer, "_g65_origin", {}).get("native_new_module_lr_scale")
    if bound_backbone is not None and ((bb_aux and not base_aux and new_aux)
                                       or (bb_matrix and not base_matrix and new_matrix)):
        if new_scale is not None or (base_matrix and new_matrix):
            new_peers = new_aux + new_matrix
            new_scale = _verified_new_multiplier(optimizer, peers, checks, new_peers[0], base_aux, new_peers[1:],
                                                 bound=new_scale)
            if new_scale is None:
                return False

    def _check_bb_family(bb_family, base_family, new_family, param_scale=1.):
        if not bb_family:
            return True
        if not all(_rates_match(g, bb_family[0], 1., checks) for g in bb_family[1:]):
            return False
        if bound_backbone is None:
            references = base_family or new_family
            return bool(references) and _zero_rates(bb_family + references, checks)
        if base_family:
            ref, ratio = base_family[0], bound_backbone * param_scale
        elif new_family and new_scale is not None and checks.valid(new_scale > 0):
            ref, ratio = new_family[0], bound_backbone * param_scale / new_scale
        elif new_family and new_scale is None:
            if initial is None:
                return False
            rates = {id(g): rate for g, rate in zip(groups, initial, strict=True)}
            ref = new_family[0]
            init_bb, init_new = rates[id(bb_family[0])], rates[id(ref)]
            if (init_bb or 0.) <= 0 or (init_new or 0.) <= 0:
                return False
            ratio = init_bb / init_new
        else:
            return False
        for group in bb_family:
            if not group.get("is_backbone") or "base_lr" not in group:
                if not _rates_match(group, ref, ratio, checks):
                    return False
                continue
            if not _same_rate_metadata(group, ref):
                return False
            for key in ("base_lr", "initial_lr"):
                if key in group and not checks.proportional(
                        checks.rate(group[key], key), ratio, checks.rate(ref[key], key), 1.):
                    return False
            # Only explicitly separated groups participate in native freeze/ramp.
            lr = checks.rate(group["lr"], "lr")
            ref_lr = checks.rate(ref["lr"], "lr")
            if not checks.valid((lr >= 0) & (lr <= ref_lr * ratio * (1. + 1e-5))):
                return False
        return True

    if not (_check_bb_family(bb_aux, base_aux, new_aux) and _check_bb_family(bb_matrix, base_matrix, new_matrix)):
        return False
    ramp_groups = [g for g in (bb_aux[:1] + bb_matrix[:1]) if g.get("is_backbone") and "base_lr" in g]
    bb_peer_ids = {id(g) for g in bb_peers}
    for group in groups:
        if (not group.get("is_backbone") or id(group) in bb_peer_ids or group.get("is_projector")
                or group.get("is_new_module") or any(id(p) in ablation_ids for p in group["params"])):
            continue
        if bound_respect is None and any(_param_lr_hint(p) not in (None, 1.) for p in group["params"]):
            if not _zero_rates([group], checks):
                return False
            continue
        scales = (_muon_param_scale(p, bool(bound_respect)) for p in group["params"])
        scale = next(scales, None)
        if scale is None or not all(math.isclose(scale, s, rel_tol=1e-6) for s in scales):
            return False
        base, new = (base_matrix, new_matrix) if group.get("use_muon") else (base_aux, new_aux)
        if not _check_bb_family([group], base, new, scale):
            return False
        if "base_lr" in group:
            ramp_groups.append(group)
    for group in ramp_groups[1:]:
        pair = (ramp_groups[0], group)
        a, b = (checks.rate(g["base_lr"], "base_lr") for g in pair)
        live = (a > 0) & (b > 0)
        x, y = (checks.rate(g["lr"], "lr") for g in pair)
        if torch.is_tensor(live):
            # Mask zero peaks without branching on a device scalar.
            x, a, y, b = (torch.where(live, torch.as_tensor(v, device=live.device, dtype=torch.float64), 1.)
                          for v in (x, a, y, b))
        elif not live:
            continue
        if not checks.proportional(x, a, y, b, exact_equal=False):
            return False
    return True


def _muon_new_multiplier(peers, checks, aux_groups, *, has_bound):
    muon = [g for g in peers if g.get("use_muon")]
    new_groups = [g for g in muon if g.get("is_new_module")]
    base_groups = [g for g in muon if not g.get("is_new_module")]
    if not new_groups or not base_groups:
        return None, False, False
    new, base = new_groups[0], base_groups[0]
    if not _same_rate_metadata(new, base):
        return None, True, False
    # A paused schedule may expose its role ratio only through initial_lr.
    keys = ("lr", "base_lr", "initial_lr")
    lr, peak, init = (checks.rate(base.get(k, 0.), k) for k in keys)
    new_lr, new_peak, new_init = (checks.rate(new.get(k, 0.), k) for k in keys)
    has_rate = (lr > 0) | (peak > 0) | (init > 0)
    if not has_bound and not all(checks.valid(has_rate | (checks.rate(g[k], k) == 0))
                                 for g in (*aux_groups, *base_groups, *new_groups) for k in keys if k in g):
        return None, True, False
    if torch.is_tensor(has_rate):
        lr, peak, init = (torch.as_tensor(v, device=has_rate.device, dtype=torch.float64)
                          for v in (lr, peak, init))
        extra = torch.where(init > 0, new_init / init, 1.)
        extra = torch.where(peak > 0, new_peak / peak, extra)
        extra = torch.where(lr > 0, new_lr / lr, extra)
    elif lr > 0:
        extra = new_lr / lr
    elif peak > 0:
        extra = new_peak / peak
    elif init > 0:
        extra = new_init / init
    else:
        extra = 1.
    if (checks.valid(extra > 0) and checks.matches(new_lr, lr * extra, exact_equal=False)
            and checks.matches(new_peak, peak * extra, exact_equal=False)
            and checks.matches(new_init, init * extra, exact_equal=False)):
        return extra, True, ~has_rate if torch.is_tensor(has_rate) else not has_rate
    return None, True, False


def _matches_matrix_ratio(checks, value, extra, all_zero):
    # A zero pair has no observable role ratio. Keep that decision on device
    # during replay, and resume checking the ratio as soon as rates are live.
    if torch.is_tensor(all_zero):
        return checks.matches(value, torch.where(all_zero, value, extra), exact_equal=False)
    return all_zero or checks.matches(value, extra, exact_equal=False)


def _verified_new_multiplier(optimizer, peers, checks, group, base_peers, same_role_peers, *, bound=None,
                             inferred_new=None):
    if bound is None:
        bound = _optimizer_config(optimizer, "new_module_lr_scale")
    if bound is not None:
        bound = _ablation_scalar(bound, "new_module_lr_scale", positive=True)
    aux_groups = [group, *same_role_peers, *base_peers]
    native_new = getattr(optimizer, "_g65_origin", {}).get("native_new_module_lr_scale")
    extra, has_peers, all_zero = _muon_new_multiplier(
        peers, checks, aux_groups, has_bound=bound is not None or native_new is not None or inferred_new is not None)
    if has_peers and extra is None:
        return None
    if not has_peers and bound is None and not same_role_peers:
        raise ValueError("cannot verify ablation lr_scale on isolated is_new_module group without an unscaled "
                         "new_module peer or bind_g65_ablation_optimizer(..., new_module_lr_scale=...)")
    if bound is None and (native_new is not None or inferred_new is not None):
        bound = _ablation_scalar(native_new or inferred_new, "new_module_lr_scale", positive=True)

    def agrees_with_peers(value):
        return not has_peers or _matches_matrix_ratio(checks, value, extra, all_zero)

    if bound is not None and not agrees_with_peers(bound):
        return None
    reference = bound
    matrices = [g for g in peers if g.get("use_muon") and g.get("is_new_module")]
    sources = (group, *same_role_peers, *matrices)
    if reference is None:
        sources = sorted(
            sources, key=lambda s: -_stamp_precision(s["new_module_lr_scale"]) if "new_module_lr_scale" in s else 1)
    for source in sources:
        if "new_module_lr_scale" not in source:
            if bound is not None and getattr(optimizer, "_g65_require_new_stamp", True):
                return None
            continue
        raw_stamp = source["new_module_lr_scale"]
        saved = checks.scalar(raw_stamp, "new_module_lr_scale")
        if (not checks.valid(saved > 0) or not agrees_with_peers(saved)
                or (reference is not None and not checks.exact_scalar(saved, raw_stamp, reference))):
            return None
        if reference is None:
            reference = saved
    return bound if bound is not None else extra if has_peers else reference


def _rates_match(group, peer, scale, checks, *, factor=1.):
    if not _same_rate_metadata(group, peer) or "lr" not in group or "lr" not in peer:
        return False
    for name in ("base_lr", "initial_lr", "lr"):
        if name not in peer:
            continue
        a, b = checks.rate(group[name], name), checks.rate(peer[name], name)
        if not checks.proportional(a, scale, b, factor):
            return False
    return True


def _valid_standalone_rates(group, groups, scale, checks):
    token = group.get("_g65_source_group_id")
    rates = group.get("_g65_parent_rates")
    if (not isinstance(token, str) or not token or not isinstance(rates, Mapping)
            or "base_lr" not in rates or "initial_lr" not in rates):
        return False
    base = checks.rate(rates["base_lr"], "base_lr")
    initial = checks.rate(rates["initial_lr"], "initial_lr")
    # Only children of this source share its schedule. A scheduler may add
    # initial_lr after construction, or vary lr independently of base_lr.
    for sibling in groups:
        if sibling.get("_g65_source_group_id") != token:
            continue
        parent = sibling.get("_g65_parent_rates")
        managed = "_g65_ablation_kind" in sibling
        key = "_g65_ablation_lr_scale" if managed else "_g65_parent_lr_ratio"
        if ((sibling.get("_g65_standalone_ablation") is True) != managed or key not in sibling
                or "base_lr" not in sibling or ("initial_lr" in sibling) != ("initial_lr" in group)
                or not isinstance(parent, Mapping) or "base_lr" not in parent or "initial_lr" not in parent):
            return False
        factor = checks.scalar(sibling[key], key)
        if not managed and any(not checks.valid(factor == _ablation_scalar(
                getattr(p, "_lr_scale", 1.), "_lr_scale", positive=True)) for p in sibling["params"]):
            return False
        if (not checks.valid(factor > 0)
                or not checks.matches(checks.rate(parent["base_lr"], "base_lr"), base)
                or not checks.matches(checks.rate(parent["initial_lr"], "initial_lr"), initial)
                or not checks.matches(checks.rate(sibling["base_lr"], "base_lr"), base, factor)
                or not _rates_match(group, sibling, scale, checks, factor=factor)):
            return False
        if "initial_lr" in sibling and not checks.matches(
                checks.rate(sibling["initial_lr"], "initial_lr"), initial, factor):
            return False
    return True


def _valid_ablation_rates(optimizer, group, groups, peers, kind, scale, checks, *, inferred_new=None):
    if group.get("use_muon") or group.get("_g65_ablation_kind", kind) != kind:
        return False
    for name in ("_g65_ablation_lr_scale", "_g65_parent_lr_ratio"):
        if name in group and not checks.valid(checks.scalar(group[name], name) == scale):
            return False
    if group.get("_g65_standalone_ablation") is True:
        return _valid_standalone_rates(group, groups, scale, checks)
    if "_g65_source_group_id" in group or "_g65_ablation_kind" in group:
        token = group.get("_g65_source_group_id")
        if not isinstance(token, str) or not token:
            return False
        parents = [g for g in groups if g.get("_g65_source_group_id") == token
                   and not g.get("_lr_scale_applied") and "_g65_ablation_lr_scale" not in g]
        if len(parents) != 1:
            return False
        peer, = parents
        # Explicit AdamW splits preserve stock Hyena parameters whose
        # positional scale hints are ignored by this builder.
        if (peer.get("use_muon") or peer.get("is_projector") or not peer["params"]
                or any(getattr(p, "_g65_ablation_param", False) for p in peer["params"])):
            return False
    else:
        if any(group is p for p in peers) and scale != 1.:
            return False
        candidates = [p for p in peers if not p.get("use_muon")]
        base_peers = [p for p in candidates if not p.get("is_new_module")]
        native_new = getattr(optimizer, "_g65_origin", {}).get("native_new_module_lr_scale") or inferred_new
        same_role_peers = [p for p in candidates if p.get("is_new_module")]
        if not group.get("is_new_module"):
            if base_peers:
                return all(_rates_match(group, peer, scale, checks) for peer in base_peers)
            if not same_role_peers:
                return False
            extra = _verified_new_multiplier(optimizer, peers, checks, same_role_peers[0], (), same_role_peers[1:],
                                             bound=_optimizer_config(optimizer, "new_module_lr_scale") or native_new)
            return (extra is not None and checks.valid(extra > 0)
                    and all(_rates_match(group, peer, scale, checks, factor=extra) for peer in same_role_peers))
        if any(not _rates_match(group, peer, scale, checks) for peer in same_role_peers):
            return False
        if not base_peers and not same_role_peers:
            return False
        matrices = [p for p in peers if p.get("use_muon")]
        independent = (_optimizer_config(optimizer, "new_module_lr_scale") is not None
                       or native_new is not None
                       or {bool(p.get("is_new_module")) for p in matrices} == {False, True}
                       or any("new_module_lr_scale" in p for p in (group, *same_role_peers, *matrices)))
        if not all(_rates_match(b, base_peers[0], 1., checks) for b in base_peers[1:]):
            return False
        if same_role_peers and not independent:
            return True
        extra = _verified_new_multiplier(optimizer, peers, checks, group, base_peers, same_role_peers,
                                         inferred_new=inferred_new)
        if not base_peers:
            return extra is not None and checks.valid(extra > 0)
        return (extra is not None and checks.valid(extra > 0)
                and all(_rates_match(peer, base, extra, checks) for base in base_peers for peer in same_role_peers)
                and all(_rates_match(group, base, scale * extra, checks) for base in base_peers))
    return _rates_match(group, peer, scale, checks)


_NO_CLIP = object()


def _validate_max_norm(max_norm):
    if max_norm is None or isinstance(max_norm, bool):
        raise TypeError("max_norm must be a real scalar >= 0")
    if torch.is_tensor(max_norm):
        if (max_norm.numel() != 1 or max_norm.layout != torch.strided
                or max_norm.is_complex() or max_norm.dtype == torch.bool):
            raise ValueError("max_norm must be a real scalar tensor")
        if max_norm.is_cuda and torch.cuda.is_current_stream_capturing():
            raise ValueError("cannot read tensor max_norm during CUDA capture")
        val = float(max_norm.detach().item())
    elif isinstance(max_norm, Real):
        val = float(max_norm)
    else:
        raise TypeError("max_norm must be a real scalar >= 0")
    if math.isnan(val) or val < 0.:
        raise ValueError("max_norm must be non-NaN and >= 0")
    return val


class Stage3TrainAccelBridge(g62.CausalEndpointStage3Bridge):
    """Opt-in G62 objective with independent prefix graphs and a reversible student stack."""

    _optimizer_warmup = False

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
                 gdn2_l5_occ_freeze_lr_scale: float | None = None,
                 rc1_streaming_rollout: bool = False, rollout_frames: int | None = None,
                 rollout_controller: Mapping[str, Any] | None = None,
                 teacher_window_policy: str = "recent",
                 teacher_rollout_engine: str = "legacy",
                 u1_ref_hw: tuple[int, int] | None = None, scale_norm_dustbin: bool | None = None,
                 dustbin_ref_tokens: int | None = None):
        rollout_chunks = _normalize_rollout_chunks(rollout_chunks)
        _check_rollout_options(rollout_chunks, rc1_streaming_rollout, rollout_frames)
        self._rollout_chunks = rollout_chunks
        self._rc1_streaming_rollout = rc1_streaming_rollout
        self._rollout_frames = rollout_frames
        if rollout_controller is not None and not self._is_rollout_mode:
            raise ValueError("rollout_controller requires rollout_chunks > 1 or rc1_streaming_rollout=True")
        self._rollout_controller = (None if rollout_controller is None
                                    else _normalize_rollout_controller(rollout_controller))
        self._teacher_window_policy = _teacher_window_policy(teacher_window_policy)
        self._teacher_rollout_engine = _teacher_rollout_engine(teacher_rollout_engine)
        self._spread_idx_cache = {}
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
        self._pending_close = None
        self._g29_drain_pending = False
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
                qm_absent_null_sink_lr_scale, gdn2_l5_occ_freeze_lr_scale)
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
            self._prepare_chunk = partial(_prepare_chunk, rollout_chunks=rollout_chunks,
                                          rc1_streaming_rollout=rc1_streaming_rollout, rollout_frames=rollout_frames)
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
            self._kd_gate_counts = torch.zeros(4, device=device, dtype=torch.int64)
            self._last_kd_gate_counts = torch.zeros_like(self._kd_gate_counts)
            self._pending_kd_gate_counts = torch.zeros_like(self._kd_gate_counts)
            self._kd_update_gen = 0
            self._kd_diagnostic = False
            self.stats.update(zip(_KD_GATE_STATS, self._kd_gate_counts.unbind(), strict=True))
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

    @contextmanager
    def _count_kd_gates(self, fwd_kd=None):
        self._last_kd_gate_counts.zero_()
        yield
        if torch.is_grad_enabled() and self.student.training and not self._kd_diagnostic:
            # Manual losses may be discarded or backpropagated out of order.
            dest = self._pending_kd_gate_counts if fwd_kd is None else fwd_kd
            dest.add_(self._last_kd_gate_counts)

    def kd_gate_counts(self) -> dict[str, int]:
        """Read rank-local committed KD counts outside capture and replay."""
        return dict(zip(_KD_GATE_STATS, self._kd_gate_counts.tolist(), strict=True))

    @property
    def rollout_controller(self) -> dict[str, Any]:
        return _normalize_rollout_controller(self._rollout_controller)

    @property
    def teacher_rollout_engine(self) -> str:
        return self._teacher_rollout_engine

    @property
    def teacher_window_policy(self) -> str:
        return self._teacher_window_policy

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
    def rc1_streaming_rollout(self):
        return self._rc1_streaming_rollout

    @property
    def rollout_frames(self):
        return self._rollout_frames

    @property
    def _is_rollout_mode(self):
        return self._rollout_chunks != 1 or self.rc1_streaming_rollout

    @property
    def _multiple_rollout_lengths(self):
        return isinstance(self._rollout_chunks, tuple) or (
            self._rollout_chunks == 1 and self.rc1_streaming_rollout and self.rollout_frames is None)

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
                and frames.size(0) >= 1 and frames.size(2) == 3 and frames.size(-1) == frames.size(-2) >= min_hw):
            chunks = _chunks_for_length(frames.size(1), self._rollout_chunks, self.rc1_streaming_rollout,
                                        self.rollout_frames)
            if chunks is not None:
                return chunks, None
        return None, _FRAME_ERROR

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
                if stem is None or type(stem) is torch.nn.Identity:
                    continue
                if frames.dtype != stem.s2_in.conv.weight.dtype:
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
        return _resolve_chunks(frames, self._rollout_chunks, rc1_streaming_rollout=self.rc1_streaming_rollout,
                               rollout_frames=self.rollout_frames)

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

    def _retire_plans(self, plans, *, drop_pool=False):
        if any(pair.training is not None or pair.teacher is not None or pair.g83a is not None for pair in plans):
            torch.cuda.synchronize(next(self.trainable.parameters()).device)
        # Only a successful sync permits detaching graphs and their shared storage.
        # Detach every plan before any pin release can fail, then unwind in plan order.
        with ExitStack() as cleanup:
            if drop_pool:
                cleanup.callback(self._release_graph_pool)
            for pair in reversed(plans):
                pins = getattr(pair.training, "pins", None)
                teacher_pins = getattr(pair.teacher, "pins", None)
                self._g29_drain_pending |= pair.g83a is not None or pair.teacher is not None or bool(pins)
                if isinstance(teacher_pins, list):
                    cleanup.callback(_release_rollout_pins, teacher_pins)
                if pair.g83a is not None:
                    cleanup.callback(pair.g83a.close, synced=True)
                if pins is not None:
                    cleanup.callback(_release_rollout_pins, pins, getattr(pair.training, "_pre_pins", 0))
                pair.teacher_filters = None
                pair.training = pair.teacher = pair.signature = pair.g83a = None
                pair.warm = 0
                pair.hyena_tables = ()
        # A retry may have no remaining plans to tell us a drain was interrupted.
        if self._g29_drain_pending or self._used_g29_rollout:
            _collect_rollout_filters(drain=True)
            self._g29_drain_pending = False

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
        self._retire_plans((*self._training_plans.values(), self._manual), drop_pool=True)

    def _release_graph_pool(self):
        self._warm_rollout_grids.clear()
        self._warm_student_tables = frozenset()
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
            if self._stack is None and self._pending_close is None:
                return
        with _lease_transition(raw):
            with self._lease._lock:
                stack = self._stack or self._pending_close
                self._stack = self._pending_close = None
            if stack is None:
                return
            try:
                self._drop_graph()
            except BaseException:
                # Keep the lease for a retry without reopening the bridge to training.
                self._pending_close = stack
                raise
            try:
                policies = _student_policies(raw)
                if _ABLATION_KEYS[0] in self._ablation_keys:
                    self._closed_sink_lr_scale = g63b._sink_lr_scale(raw.qm_refiner)
                if _ABLATION_KEYS[1] in self._ablation_keys:
                    self._closed_freeze_lr_scale = _freeze_lr_scale(_freeze_block(raw).mixer)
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

    def _g83a_provider(self, frames, prompt):
        if (self.teacher_rollout_engine != "g83a" or self.teacher_mode != "fp8_fast"
                or not _sm103(frames.device) or self._try_batch_chunks(frames)[1] or prompt.ndim != 4
                or prompt.size(0) != frames.size(0) or prompt.size(1) not in (2, 3)
                or frames.size(-1) not in (512, 1024) or not self._is_rollout_mode
                or not self._lease._teacher_single_object or torch.is_inference_mode_enabled()
                or getattr(self._window_targets, "__func__", None) is not Stage3TrainAccelBridge._window_targets
                or getattr(self._window_rows, "__func__", None) is not Stage3TrainAccelBridge._window_rows):
            return None
        from gb300_speedup_lab.walnut_h4k4_lab import g79a_ws3_selfkd_teacher_accel_sm103 as provider
        return provider if _g83a_stock(self.teacher, frames, provider) else None

    def _g83a_signature(self, batch):
        if self.teacher_rollout_engine == "legacy" or batch.hard_only(self):
            return None
        provider = self._g83a_provider(batch.frames, batch.prompt)
        if provider is None:
            return None
        return (provider._execution_policy(), id(provider._pack), id(provider._Owner),
                id(provider._Owner.activate), id(g63a._engines), id(type(self.teacher)._forward_pre_trunk),
                id(type(self.teacher).encode_rgb_stem_2d), torch.backends.cudnn.benchmark,
                self.teacher_window, self.teacher_window_policy, batch.prompt.size(1), batch.frames.size(-1))

    def _g83a_targets(self, frames, prompt, pins, provider, resident):
        pair = self._current if resident else None
        resource = pair.g83a if resident else None
        if resource is None:
            if pins is not None:
                raise RuntimeError("G83-A capture requires a warmed resident teacher")
            resource = _G83ATeacherResource(self.teacher, frames, prompt.size(1), self.teacher_window,
                                           self.teacher_window_policy, provider)
            if resident:
                pair.g83a = resource
        try:
            if "fft" in resource.stages:
                self._used_g29_rollout = True
            return resource.targets(frames, prompt, self.teacher_hflip_tta, pins, self.stats)
        finally:
            if not resident:
                resource.close()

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
    def _cached_rollout_targets(self, frames, prompt, objects, pins, *, warmup=False):
        """Release the per-step RGB cache before allocating student activations."""
        chunks = self._batch_chunks(frames)
        size = frames.size(-1)
        fp8 = self._rollout_fp8(frames)
        if not fp8:
            return [self._window_targets(frames, prompt, objects, i*16) for i in range(chunks)]
        if self.teacher_rollout_engine == "g83a":
            provider = self._g83a_provider(frames, prompt)
            if provider is not None:
                with torch.cuda.device(frames.device):
                    return self._g83a_targets(frames, prompt, pins, provider, warmup or pins is not None)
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
                for start in range(0, src_frames.size(1), 16):
                    _cache_stem_tile(cache, self.teacher, src_frames[:, start:start+16], start,
                                     src_frames.size(1), suffix)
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
        if start == 0 and rgb_cache is None and frames.size(1) != 24:
            return self._targets(frames[:, :16], prompt, objects)
        lengths = (self.teacher_window,) if start else (8, 16, self.teacher_window)
        with (_endpoint_suffix(self.teacher, lengths) if suffix is None else nullcontext(suffix)) as suffix:
            orig = self._window_rows(frames, prompt, objects, start, rgb_cache, suffix)
            if rgb_cache is not None or not self.teacher_hflip_tta:
                return orig
            flipped = self._window_rows(frames.flip(-1).contiguous(), prompt.flip(-1).contiguous(),
                                        objects, start, None, suffix)
            self.stats["teacher_hflip_tta_calls"] += 1
            return [_avg_hflip_endpoint(o, f) for o, f in zip(orig, flipped, strict=True)]

    def _spread_index(self, end, device):
        key = (end, self.teacher_window, device)
        if key not in self._spread_idx_cache:
            indices = teacher_window_indices(end, self.teacher_window, self.teacher_window_policy)
            self._spread_idx_cache[key] = torch.tensor(indices, dtype=torch.long, device=device)
        return self._spread_idx_cache[key]

    def _teacher_index_tensors(self, chunks, device, *, length=None):
        # A graph reads these addresses on every replay. Allocate before entering
        # the shared student pool, whose scratch storage can be reused by other plans.
        if self.teacher_window_policy == "spread_v2":
            length = chunks * 16 if length is None else length
            for end in range(self.teacher_window + 8, length + 1, 8):
                self._spread_index(end, device)

    def _window_rows(self, frames, prompt, objects, start, rgb_cache, suffix):
        rows = []
        # Soup7 is bidirectional. Decode the last query of each physical
        # prefix, even when the complete clip fits inside teacher_window.
        if (rgb_cache is None and frames.size(1) == 24 and hasattr(self.teacher, "encode_rgb_stem_2d")
                and self._lease._teacher_single_object):
            rgb_cache = {}
            _cache_stem_tile(rgb_cache, self.teacher, frames, 0, frames.size(1), suffix)
            self.stats["stem_calls"] += 1
        for end in range(start + 8, start + _chunk_width(frames.size(1)) + 1, 8):
            spread = self.teacher_window_policy == "spread_v2"
            idx = self._spread_index(end, frames.device) if spread and end > self.teacher_window else None

            def window_of(x):
                if end <= self.teacher_window:
                    return x[:, :end]
                if idx is not None:
                    return x.index_select(1, idx)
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
            count = mask.size(1) // 8
            tm, to = mask.new_zeros((b, count, k, h, w)), occ.new_zeros((b, count, k))
        endpoints = _endpoint_kd(mask, occ, tm, to, truth, group=self._group, context_frame_mask=context,
            label_valid_mask=labels, supervise_frame_mask=queries, ignore_pixel_mask=~ok,
            unknown_void_frames=batch.unknown_void_frames, target_vanished=batch.target_vanished,
            unlabeled_kd_gate=self.unlabeled_kd_gate, absent_mask_kl_weight=self.absent_mask_kl_weight,
            hard_gt_only=batch.hard_only(self), gate_counts_out=self._last_kd_gate_counts, **common)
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

    def _rollout(self, batch, backward_scale=None, *, pool=None, pins=None, precomputed=None, fwd_kd=None):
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
        stream = _Rollout(raw, self.gdn2_l5_soft_occ_freeze, controller=self._rollout_controller)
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
        with self._lease._lock, self._count_kd_gates(fwd_kd), ExitStack() as stack:
            stack.callback(stream.close)
            stream.recompute = backward_scale is not None and (
                self.checkpoint_large_blocks is True or
                (self.checkpoint_large_blocks == "auto" and frames.size(-1) >= 1024))
            if stream.recompute:
                _checkpoint_large_blocks(stack, raw, force=True, include_mlp=_chunk_width(frames.size(1)) > 16)
                self.stats["checkpoint_calls"] += 1
            stack.enter_context(patch.object(raw, "forward", stream))
            hard_only = batch.hard_only(self)
            online = not hard_only and precomputed is None
            fp8 = (online and self._rollout_fp8(frames) and hasattr(self.teacher, "encode_rgb_stem_2d")
                   and self._lease._teacher_single_object
                   and getattr(self._window_targets, "__func__", None) is Stage3TrainAccelBridge._window_targets)
            if online and not fp8 and self._multiple_rollout_lengths:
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
                # (legacy warmup skips G29, G83-A also exercises it eagerly).
                providers = g63a._providers()
                providers.cudnn_fp8_sdpa_probe._get_const_scalars(frames.device)
                if frames.size(-1) == 1024:
                    _warm_g29_fft128(self.teacher, frames.device)
            # Keep a cold single-stream pass out of the shared capture pool so
            # owner-stream arenas never stack on top of later side-stream arenas.
            active_pool = None if (parallel and not stream.object_streams) else pool
            if online:
                self._teacher_index_tensors(chunks, frames.device, length=frames.size(1))
            # Pack and pre-quantize static MXFP8 weights outside the shared
            # warmup pool, then run warmup targets inside active_pool so teacher
            # and student share one pool (zero default-pool stacking at K=3).
            g83a_resident = False
            if (fp8 and self.teacher_rollout_engine == "g83a" and pool is not None):
                prov = self._g83a_provider(frames, prompt)
                if prov is not None:
                    g83a_resident = True
                    if self._current.g83a is None:
                        with torch.cuda.device(frames.device):
                            self._current.g83a = _G83ATeacherResource(
                                self.teacher, frames, prompt.size(1), self.teacher_window,
                                self.teacher_window_policy, prov)
            with self._student_pool(active_pool):
                cached = self._cached_rollout_targets(
                    frames, prompt, objects, pins, warmup=g83a_resident) if fp8 else precomputed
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
                width = chunk.frames.size(1)
                sl = slice(i*width, (i+1)*width)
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
    def _forward(self, frames, prompt, *, target_masks, targets=None, manual=False, fwd_kd=None, **kwargs):
        self._check_live_ddp_ablations()
        if manual and isinstance(self.student, DDP):
            fields = _TrainBatchFields(frames, prompt, target_masks, **kwargs)
            fields, chunks, error = self._try_batch_layout(fields)
            self._vote_layout(self._device, fields.hard_only(self), chunks=chunks, frames=fields.frames, layout_error=error)
            batch = _TrainBatch(*fields)
        else:
            batch = _TrainBatch(frames, prompt, target_masks, **kwargs)
        if torch.is_grad_enabled() and self.student.training:
            self._pending_hooks |= self._has_user_hooks()
        if not self._is_rollout_mode:
            out = _Call(self, targets, fwd_kd=fwd_kd)(batch)
        else:
            # Precomputed rollouts use the same per-chunk endpoint pairs as the RGB cache.
            out = self._rollout(batch, precomputed=targets, fwd_kd=fwd_kd)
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
        fwd_kd = torch.zeros_like(self._last_kd_gate_counts)
        out = self._forward(frames, prompt, target_masks=target_masks, context_frame_mask=context_frame_mask,
                            label_valid_mask=label_valid_mask, manual=True, fwd_kd=fwd_kd, **kwargs)
        if torch.is_grad_enabled() and self.student.training and out.loss.requires_grad:
            # Manual backward has no step_optimizer flag. Observe the accumulated
            # gradients before another backward can cancel a catastrophic norm.
            metrics = self._pending_metrics

            recorded_gen = None

            def on_backward(grad):
                # autograd.grad(loss, logits) visits the loss hook too.
                # Only a backward that reached AccumulateGrad contributes KD.
                grads = [] if recorded_gen == self._kd_update_gen else [
                    (p, None if p.grad is None else (id(p.grad), p.grad._version))
                    for p in self.trainable.parameters() if p.requires_grad]
                before = self._stair_snapshot()
                queue = (getattr(torch.autograd.graph, "queue_callback", None)
                         or torch.autograd.Variable._execution_engine.queue_callback)

                def finish():
                    nonlocal recorded_gen
                    grad_accumulated = any(p.grad is not None and (id(p.grad), p.grad._version) != old
                                           for p, old in grads)
                    if grad_accumulated and recorded_gen != self._kd_update_gen:
                        self._pending_kd_gate_counts.add_(fwd_kd)
                        recorded_gen = self._kd_update_gen
                    self._finish_manual_backward(metrics, before)

                queue(finish)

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
            if not self.active or not self.student.training or not self.writer_aux.training:
                raise RuntimeError("train_step requires an active training bridge")
            if self.teacher.training:
                raise RuntimeError("train_step requires a frozen Soup7 teacher")
            graph = (not error and self._can_capture(frames, zero_grad, step_optimizer, loss_scale)
                     and self._q4_graph_eligible())
            # Single-device replay validates at commit on the replay stream.
            key = self._training_signature(fields, for_capture=True) if graph else None
            if ddp or not graph:
                pair = self._lookup_graph(key) if graph else None
                checks = _OptimizerChecks(pair is not None and pair.training is not None, before_backward=ddp)
                error = self._optimizer_preflight(optimizer, error, checks)
            if ddp:
                # A bad input or a cold shape can miss the local cache while a peer
                # replays. Graph-enabled bridges must agree on collective order.
                error, sig = _optimizer_consensus(optimizer, self._group, self._device, error,
                                                  param_names=self._consensus_param_names, before_backward=True,
                                                  graph=self.cuda_graph or checks.graph)
                try:
                    self._vote_layout(self._device, fields.hard_only(self), key, chunks, frames=fields.frames, layout_error=error,
                                      bad_optimizer=checks.invalid, stale_lr=checks.stale_lr, opt_sig=sig)
                except Exception:
                    _rollback_bound_attrs(optimizer, checks)
                    raise
                _commit_adopted_schedule(optimizer, checks)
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

    def _optimizer_preflight(self, optimizer, layout_error, checks=None):
        try:
            if hasattr(optimizer, "found_inf") or hasattr(optimizer, "grad_scale"):
                raise RuntimeError("optimizer already has an active AMP scaler")
            self._check_live_ddp_ablations()
            if checks is None:
                checks = _OptimizerChecks()
            prev = checks.allow_staged_rates
            prev_defer = checks.defer_adopt
            checks.allow_staged_rates = False
            checks.defer_adopt = self._group is not None
            try:
                self._check_optimizer_ablation_scales(optimizer, checks)
            finally:
                checks.allow_staged_rates = prev
                checks.defer_adopt = prev_defer
        except (AttributeError, KeyError, OverflowError, RuntimeError, TypeError, ValueError) as exc:
            if self._group is None:
                raise
            return layout_error or f"optimizer preflight failed ({exc})"
        return layout_error

    def _vote_layout(self, device, hard_only, key=None, chunks=None, *, frames=None, layout_error=None,
                     bad_optimizer=None, stale_lr=None, opt_sig=None):
        """Agree on objective layout, optimizer validity and graph retirement."""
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
        # Distinguish parallel T16, streaming T16 and streaming T24 before
        # ranks launch different reducers or differently sized KD collectives.
        if eff_chunks == 1 and self._is_rollout_mode:
            layout = 2 if not layout_error and frames is not None and frames.size(1) == 24 else 1
            status |= layout << 9
            cold |= layout << 9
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
        if self.teacher_rollout_engine == "g83a":
            # Reserve high bits in the same MAX packet so every rank agrees
            # on the recipe and active accelerated layout before capture.
            recipe = 1 + int(self.teacher_hflip_tta)
            if key is not None and key[-2] is not None:
                window, policy, k, size = key[-2][-4:]
                recipe += 2 + 4 * (k - 2) + 8 * (size == 1024) + 16 * (window == 24) + 32 * (policy == "spread_v2")
            status |= recipe << 23
            cold |= recipe << 23
        # A sum can equal one rank's expectation even with divergent peers.
        # MAX prioritizes invalid input (2) over retirement (1) and replay (0).
        local = torch.full((), status, dtype=torch.int32, device=device)
        dirty = torch.full_like(local, 2 if layout_error else int(self._stale_rollouts(key)))
        cold_layout = torch.full_like(local, cold)
        reset = cold_layout
        if bad_optimizer is not None:
            dirty.masked_fill_(bad_optimizer, 2)
        if stale_lr is not None:
            if opt_sig is None:
                dirty.masked_fill_(stale_lr, 2)
            else:
                # A changed replay LR can also be a rank mismatch. Carry the
                # device veto in the cold-layout maximum so both decisions
                # survive MAX and a mismatch can be reported on every rank.
                reset = cold_layout.masked_fill(stale_lr, torch.iinfo(torch.int32).max)
        packet = (local, -local, dirty, reset, -reset)
        if opt_sig is not None:
            h1, h2 = opt_sig[1:].to(torch.int32).unbind()
            packet += (h1, -h1, h2, -h2)
        bounds = torch.stack(packet)
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=self._group)
        # A matching MAX packet (including the negated fields) proves all
        # ranks agree and no rank requested retirement or a veto. This remains
        # a synchronous DDP barrier and host boolean check, avoiding scalar
        # extraction on normal replay.
        expected = torch.stack((*packet[:2], torch.zeros_like(dirty), cold_layout, -cold_layout, *packet[5:]))
        if torch.equal(bounds, expected):
            return
        code = bounds[2]
        if opt_sig is not None:
            mismatch = (bounds[5] != -bounds[6]) | (bounds[7] != -bounds[8])
            code = torch.where((code != 2) & mismatch, 3, code)
            code = torch.where((code < 2) & (bounds[3] == torch.iinfo(torch.int32).max), 2, code)
        decision = int(code)
        if decision == 3:
            raise ValueError(_DDP_OPT_MISMATCH)
        if decision == 2:
            raise ValueError(layout_error or "expected frames, prompt, targets and optional masks to align "
                             "and a valid optimizer on every rank")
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
                if (root is self.teacher and self._multiple_rollout_lengths
                        and name == "_eval_filter_cache"):
                    continue  # Multi-length plans own private spectra.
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
                self.teacher_window_policy, self.teacher_rollout_engine, self.teacher_hflip_tta,
                None if self._rollout_controller is None else tuple(sorted(self._rollout_controller.items())),
                self._batch_chunks(batch.frames), self.use_fp8_staircase,
                self.gdn2_l5_soft_occ_freeze, self.qm_absent_null_sink,
                torch.cuda.current_stream().cuda_stream, self.checkpoint_large_blocks,
                criterion, refiner, comm_hooks,
                buffers(self.trainable.named_buffers(remove_duplicate=False)),
                buffers(self.writer_aux.named_buffers(remove_duplicate=False)),
                tuple((name, parameter_key(p))
                      for name, p in self.trainable.named_parameters(remove_duplicate=False)),
                self._g83a_signature(batch), modules)

    def _warmup_caches(self):
        roots = ((self.trainable, self.teacher) if self._current.g83a is None or self._current.g83a.model is None
                 else (self.trainable, self.teacher, self._current.g83a.model))
        for root in roots:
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
    def _live_replay(self, *, warmup=False):
        previous = self._pool_live
        old_warmup = self._optimizer_warmup
        self._optimizer_warmup = warmup or old_warmup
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
            self._optimizer_warmup = old_warmup

    def _update(self, opt, batch, reference=None, *, key=None):
        if key is None:
            fields, chunks, error = self._try_batch_layout(_TrainBatchFields(*batch))
            if error and not isinstance(self.student, DDP):
                raise ValueError(error)
            ddp = isinstance(self.student, DDP)
            key = None if error else self._training_signature(fields)
            if ddp:
                pair = self._lookup_graph(key)
                checks = _OptimizerChecks(pair is not None and pair.training is not None, before_backward=True)
                error = self._optimizer_preflight(opt, error, checks)
                error, sig = _optimizer_consensus(opt, self._group, self._device, error,
                                                  param_names=self._consensus_param_names, before_backward=True,
                                                  graph=self.cuda_graph or checks.graph)
                try:
                    self._vote_layout(self._device, fields.hard_only(self), key, chunks, frames=fields.frames, layout_error=error,
                                      bad_optimizer=checks.invalid, stale_lr=checks.stale_lr, opt_sig=sig)
                except Exception:
                    _rollback_bound_attrs(opt, checks)
                    raise
                _commit_adopted_schedule(opt, checks)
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
        try:
            return self._run_update_on_stream(opt, batch, reference)
        except BaseException:
            if self._current.g83a is not None:
                self._retire_plans((self._current,))
            raise

    def _run_update_on_stream(self, opt, batch, reference):
        chunks = self._batch_chunks(getattr(batch, "frames", None))
        warmup = _ddp_warmup_steps(chunks) if isinstance(self.student, DDP) else _SINGLE_WARMUP
        if self._warm < warmup:
            with self._live_replay(warmup=True):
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
        sink = g63b._sink_lr_scale(raw.qm_refiner, metadata) if self.qm_absent_null_sink else None
        freeze = (_freeze_lr_scale(_freeze_block(raw).mixer, metadata, default=1.)
                  if self.gdn2_l5_soft_occ_freeze else None)
        self._check_load_scales(sink, freeze)

    def _check_load_scales(self, sink, freeze):
        if self.qm_absent_null_sink:
            scale = sink
            if self._explicit_sink_lr_scale is not None and scale != self._explicit_sink_lr_scale:
                raise ValueError("checkpoint sink lr_scale conflicts with explicit bridge override")
            if self._optimizer_sink_lr_scale is not None and scale != self._optimizer_sink_lr_scale:
                raise ValueError("changing sink lr_scale requires a fresh optimizer and bridge")
        if self.gdn2_l5_soft_occ_freeze:
            scale = freeze
            if self._explicit_freeze_lr_scale is not None and scale != self._explicit_freeze_lr_scale:
                raise ValueError("checkpoint freeze lr_scale conflicts with explicit bridge override")
            if self._optimizer_freeze_lr_scale is not None and scale != self._optimizer_freeze_lr_scale:
                raise ValueError("changing freeze lr_scale requires a fresh optimizer and bridge")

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
        if _ABLATION_KEYS[1] in self._ablation_keys:
            meta["gdn2_l5_occ_freeze_lr_scale"] = (_freeze_lr_scale(_freeze_block(raw).mixer)
                                                    if self._closed_policies is None else self._closed_freeze_lr_scale)
        else:
            meta.pop("gdn2_l5_occ_freeze_lr_scale", None)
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

    def _consensus_param_names(self):
        names = {id(p): ("student", name) for name, p in _raw(self.student).named_parameters()}
        for role, module in (("writer_aux", _raw(self.writer_aux)), ("trainable", self.trainable),
                             ("teacher", _raw(self.teacher))):
            for name, p in module.named_parameters():
                names.setdefault(id(p), (role, name))
        return names

    def _protected_model_params(self):
        clipped = {id(p): p for p in self.trainable.parameters()}
        modules = (_raw(self.student), self.writer_aux, self.teacher)
        readonly = {id(p): p for module in modules for p in module.parameters() if id(p) not in clipped}
        return list(clipped.values()), list(readonly.values())

    def _check_optimizer_ablation_scales(self, optimizer, checks=None):
        if checks is None:
            checks = _OptimizerChecks(allow_staged_rates=True)
        # A rejected eager/graph schedule must not replace the last validated replay
        # scalars or leave inferred optimizer bindings pinned after local/DDP rejection.
        cache = None if checks.graph else getattr(optimizer, "_g65_fused_scalars", _MISSING_ATTR)
        bound_snapshot = _snapshot_bound_attrs(optimizer)
        if isinstance(cache, dict):
            optimizer._g65_fused_scalars = cache.copy()
        if checks.defer_adopt and checks.rollback_bound is None:
            checks.rollback_bound = bound_snapshot
        if not checks.graph and checks.defer_adopt and checks.rollback_cache is None and cache is not None:
            checks.rollback_cache = cache
        try:
            self._validate_optimizer(optimizer, checks)
        except Exception:
            if not checks.graph:
                if cache is _MISSING_ATTR:
                    if hasattr(optimizer, "_g65_fused_scalars"):
                        delattr(optimizer, "_g65_fused_scalars")
                elif cache is not None:
                    optimizer._g65_fused_scalars = cache
            _restore_bound_attrs(optimizer, bound_snapshot)
            checks.rollback_bound = None
            checks.rollback_cache = None
            checks.adopted_schedule = None
            raise

    def _validate_optimizer(self, optimizer, checks):
        if optimizer is None and not self._ablation_keys:
            return
        groups = getattr(optimizer, "param_groups", ())
        clipped, readonly = self._protected_model_params()
        _validate_optimizer_groups(optimizer, groups, checks, model_params=clipped, readonly_params=readonly)
        auto_bind = bool(groups) and not hasattr(optimizer, "_g65_bound_partition")
        origin = getattr(optimizer, "_g65_origin", {})
        partition, roles = _optimizer_structure(groups)
        expected_partition = getattr(optimizer, "_g65_bound_partition", origin.get("partition", partition))
        expected_roles = getattr(optimizer, "_g65_bound_roles", origin.get("roles", roles))
        if roles != expected_roles or getattr(optimizer, "_g65_missing_muon_role", False):
            raise ValueError("stale optimizer parameter roles, rebuild the optimizer")
        if partition != expected_partition:
            for (_, _, kind), (_, _, expected) in zip(partition, expected_partition):
                if kind != expected:
                    reason = "unexpected" if expected is None else "inconsistent"
                    raise ValueError(f"{reason} ablation metadata in optimizer partition")
            kind = "freeze" if self.gdn2_l5_soft_occ_freeze else "sink"
            raise ValueError(f"stale {kind} optimizer partition, rebuild the optimizer")
        if self._ablation_keys or any("use_muon" in group for group in groups):
            self._validate_ablation_groups(optimizer, groups, checks, auto_bind)
            if auto_bind:
                optimizer._g65_bound_partition, optimizer._g65_bound_roles = partition, roles

    def _validate_ablation_groups(self, optimizer, groups, checks, auto_bind):
        raw = _raw(self.student)
        live = {}
        if self.qm_absent_null_sink:
            live[raw.qm_refiner.absent_null_sink] = ("sink", _sink_lr_scale(raw.qm_refiner))
        if self.gdn2_l5_soft_occ_freeze:
            mixer = _freeze_block(raw).mixer
            scale = _freeze_lr_scale(mixer)
            for key in _FREEZE_NAMES:
                live[getattr(mixer, key)] = ("freeze", scale)
        missing = {p for p in live if p.requires_grad}
        ablation_ids = {id(p) for p in live}
        backbone_ids = {id(p) for name, p in raw.named_parameters()
                        if name.startswith(("backbone.", "feature_encoder.backbone."))}
        respect = _optimizer_config(optimizer, "respect_param_lr_scale")
        bound_bb = _optimizer_config(optimizer, "backbone_lr_scale")
        muon = any("use_muon" in g for g in groups)
        new_scale = _optimizer_config(optimizer, "new_module_lr_scale")
        inferred_new = None
        if muon:
            origin = getattr(optimizer, "_g65_origin", {})
            _check_matched_build(origin, bound_bb, respect, new_scale)
            if respect is None and not origin:
                respect = _muon_stamp(groups, "respect_param_lr_scale")
            student_ids = {id(p) for p in raw.parameters()}
            for group in groups:
                if sum(bool(group.get(k)) for k in ("is_new_module", "is_backbone", "is_projector")) > 1:
                    raise ValueError("conflicting optimizer parameter group roles")
                if group.get("is_projector") and any(id(p) in student_ids for p in group["params"]):
                    raise ValueError("invalid optimizer is_projector parameter membership")
                if group.get("is_backbone") and (not group["params"] or any(
                        id(p) not in backbone_ids for p in group["params"])):
                    raise ValueError("invalid optimizer is_backbone parameter membership")
            snapshots = _initial_snapshots(optimizer)
            if snapshots[0] is None and auto_bind:
                if bound_bb is None:
                    bound_bb = _muon_stamp(groups, "backbone_lr_scale")
                if checks.graph and any(torch.is_tensor(g.get(k)) for g in groups
                                        for k in ("base_lr" if "base_lr" in g else "lr", "initial_lr")):
                    raise ValueError("optimizer tensor peaks require eager binding")
                snapshots = _construction_rates(groups, allow_device=not checks.graph)
            if not checks.graph:
                adopted = _maybe_adopt_paused_schedule(optimizer, groups, snapshots, commit=False)
                if adopted[1] is not snapshots[1]:
                    snapshots = adopted
                    checks.adopted_schedule = adopted[1]
            _, conflict = _resolved_initial_lrs(snapshots)
            if conflict:
                raise ValueError("conflicting optimizer initial_lr")
            initial_wds = getattr(optimizer, "_g65_bound_initial_weight_decays", origin.get("initial_weight_decays"))
            if initial_wds is None:
                if checks.graph and any(torch.is_tensor(g.get("weight_decay")) for g in groups):
                    raise ValueError("optimizer tensor weight_decay requires eager binding")
                initial_wds = tuple(_initial_weight_decay(g, allow_device=not checks.graph) for g in groups)

            def infer_respect():
                # Separation can contradict an explicit policy. A plain split alone
                # cannot authorize resuming an unbound zero-peak schedule.
                return _infer_across_snapshots(
                    snapshots, lambda rates: _infer_respect_param_lr_scale(
                        groups, rates, ablation_ids, backbone_ids, bound_bb, new_scale=new_scale,
                        check_separation=respect is not None, initial_wds=initial_wds),
                    "conflicting optimizer respect_param_lr_scale", structural=True)

            inferred_respect = None
            matched_build = origin.get("matched_build")
            if origin.get("respect_param_lr_scale") is None:
                inferred_respect = infer_respect()
                if inferred_respect is not None:
                    if respect is not None and respect is not inferred_respect:
                        raise ValueError("conflicting optimizer respect_param_lr_scale")
                    respect = inferred_respect
            if origin.get("native_new_module_lr_scale") is None:
                ablation_scales = {id(p): scale for p, (_, scale) in live.items() if p.requires_grad}
                inferred_new = _infer_across_snapshots(
                    snapshots, lambda rates: _infer_new_scale(
                        groups, rates, ablation_ids, backbone_ids, respect, bound_bb, ablation_scales=ablation_scales),
                    "conflicting optimizer new_module_lr_scale")
                if new_scale is not None and inferred_new is not None and not math.isclose(
                        new_scale, inferred_new, rel_tol=1e-6):
                    raise ValueError("conflicting optimizer new_module_lr_scale")
                new_scale = new_scale or inferred_new
            # If only hinted parameters are new and all hints are new, the
            # snapshot identifies their combined ratio, not its two factors.
            # When matched_build already records respect_param_lr_scale, use it
            # to factor a positive snapshot ratio without authorizing zero peaks;
            # otherwise normalize by hints for this check only, without binding.
            combined_only = False
            if respect is None and new_scale is None and snapshots[0] is not None:
                if any(group.get("is_new_module") for group in groups) and all(
                        bool(group.get("is_new_module")) == (_param_lr_hint(p) not in (None, 1.))
                        for group in groups for p in group["params"]):
                    if matched_build is not None and matched_build[1] is not None:
                        inferred_new = _infer_across_snapshots(
                            snapshots, lambda rates: _infer_new_scale(
                                groups, rates, ablation_ids, backbone_ids, matched_build[1], bound_bb),
                            "conflicting optimizer new_module_lr_scale")
                        if inferred_new is not None:
                            inferred_new = _canonical_scale(inferred_new, matched_build[2])
                            respect, new_scale = matched_build[1], inferred_new
                    elif matched_build is not None and matched_build[2] is not None:
                        matches, saw_evidence = [], False
                        for candidate in (False, True):
                            try:
                                ratio = _infer_across_snapshots(
                                    snapshots, lambda rates, c=candidate: _infer_new_scale(
                                        groups, rates, ablation_ids, backbone_ids, c, bound_bb),
                                    "conflicting optimizer new_module_lr_scale")
                            except ValueError:
                                saw_evidence = True
                                continue
                            if ratio is not None:
                                saw_evidence = True
                                if math.isclose(ratio, matched_build[2], rel_tol=1e-6):
                                    matches.append(candidate)
                        if len(matches) == 1:
                            respect = matches[0]
                            new_scale = inferred_new = float(matched_build[2])
                        elif saw_evidence:
                            raise ValueError("conflicting optimizer new_module_lr_scale")
                    else:
                        inferred_new = _infer_across_snapshots(
                            snapshots, lambda rates: _infer_new_scale(
                                groups, rates, ablation_ids, backbone_ids, True, bound_bb),
                            "conflicting optimizer new_module_lr_scale")
                        new_scale = inferred_new
                        combined_only = new_scale is not None
            if origin.get("respect_param_lr_scale") is None and inferred_respect is None and new_scale is not None:
                inferred_respect = infer_respect()
                if inferred_respect is not None:
                    if respect is not None and respect is not inferred_respect:
                        raise ValueError("conflicting optimizer respect_param_lr_scale")
                    respect = inferred_respect
            if respect is None:
                ambiguous = (group for group in groups if any(
                    _param_lr_hint(p) not in (None, 1.) for p in group["params"]))
                if not _zero_rates(ambiguous, checks):
                    raise ValueError("unresolved optimizer respect_param_lr_scale, bind_g65_ablation_optimizer required")
        # Reject misplaced metadata before using any group as a rate reference.
        ablation_groups, deferred_buckets = [], []
        for group in groups:
            group_ablation = [p for p in group["params"] if p in live]
            if group_ablation:
                if muon and bound_bb is None and any(id(p) in backbone_ids for p in group["params"]):
                    deferred_buckets.append((group, group_ablation))
                elif muon:
                    _validate_mixed_muon_bucket(group, group_ablation, live, checks, respect, backbone_ids, bound_bb)
                else:
                    _validate_tagged_ablation_members(group, live)
                ablation_groups.append((group, group_ablation))
            elif any(key in group for key in ("_g65_ablation_lr_scale", "_g65_ablation_kind",
                                              "_g65_standalone_ablation")):
                raise ValueError("unexpected ablation metadata on non-ablation optimizer group")
        if muon:
            inferred_bb_from_rates = False
            if origin.get("backbone_lr_scale") is None:
                if not backbone_ids:
                    if bound_bb is None:
                        bound_bb = (matched_build[0] if matched_build is not None and matched_build[0] is not None
                                    else 1.)
                else:
                    bb_measured = []
                    inferred_bb = _infer_across_snapshots(
                        snapshots, lambda rates: _infer_backbone_scale(
                            groups, rates, backbone_ids, ablation_ids, respect, new_scale,
                            strict=bound_bb is None, measured=bb_measured),
                        "conflicting optimizer backbone_lr_scale")
                    inferred_bb_from_rates = bool(bb_measured)
                    # With no peaks, a backbone merged into ordinary buckets still
                    # carries the native unit multiplier.
                    if inferred_bb is None and bound_bb is None and snapshots[0] is not None and not any(
                            snap and any((r or 0.) > 0 for r in snap) for snap in snapshots):
                        inferred_bb = _infer_backbone_scale(groups, snapshots[0], backbone_ids, ablation_ids,
                                                            respect, new_scale)
                    if inferred_bb is not None:
                        if bound_bb is None:
                            bound_bb = inferred_bb
                        elif not math.isclose(bound_bb, inferred_bb, rel_tol=1e-5):
                            raise ValueError("conflicting optimizer backbone_lr_scale")
            _check_matched_build(origin, bound_bb if backbone_ids else _optimizer_config(optimizer, "backbone_lr_scale"),
                                 None if combined_only else respect, None if combined_only else new_scale)
            if (inferred_bb_from_rates and bound_bb is not None
                    and _optimizer_config(optimizer, "backbone_lr_scale") is None):
                bound_bb = _canonical_scale(
                    bound_bb, matched_build[0] if matched_build is not None else None,
                    origin.get("initial_backbone_lr_scale"))
            if (not combined_only and new_scale is not None
                    and _optimizer_config(optimizer, "new_module_lr_scale") is None):
                new_scale = _canonical_scale(
                    new_scale, origin.get("native_new_module_lr_scale"),
                    matched_build[2] if matched_build is not None else None,
                    origin.get("initial_new_module_lr_scale"))
                if inferred_new is not None:
                    inferred_new = _canonical_scale(inferred_new, new_scale)
            if bound_bb is not None and any(
                    "_g65_backbone_lr_scale" in g
                    and _ablation_scalar(g["_g65_backbone_lr_scale"], "backbone_lr_scale", positive=True) != bound_bb
                    for g in groups):
                raise ValueError("invalid optimizer backbone_lr_scale")
            if respect is not None and any(g.get("_g65_respect_param_lr_scale", respect) is not respect for g in groups):
                raise ValueError("invalid optimizer respect_param_lr_scale")
            for group, group_ablation in deferred_buckets:
                _validate_mixed_muon_bucket(group, group_ablation, live, checks, respect, backbone_ids, bound_bb)
        peers = [g for g in groups if _unscaled_peer(g, ablation_ids, bound_respect=respect,
                                                     backbone_ids=backbone_ids, bound_backbone=bound_bb)]
        if muon and (not _validate_muon_new_module_roles(optimizer, groups, peers, checks, ablation_ids=ablation_ids,
                                                        respect=respect, inferred_new=inferred_new,
                                                        backbone_ids=backbone_ids, bound_bb=bound_bb,
                                                        snapshots=snapshots)
                     or not _validate_backbone_groups(optimizer, groups, peers, checks, backbone_ids=backbone_ids,
                                                      ablation_ids=ablation_ids, bound_respect=respect,
                                                      bound_backbone=bound_bb, new_scale=new_scale,
                                                      snapshots=snapshots)):
            raise ValueError("stale freeze or sink lr_scale, rebuild the optimizer after checkpoint load")
        freeze_groups = []
        for group, group_ablation in ablation_groups:
            for param in group_ablation:
                kind, scale = live[param]
                if not param.requires_grad:
                    key = "_g65_ablation_lr_scale"
                    if (group.get("_g65_ablation_kind", kind) != kind
                            or key in group and not checks.valid(checks.scalar(group[key], key) == scale)):
                        raise ValueError("inconsistent ablation metadata on optimizer group")
                    continue
                missing.discard(param)
                if ("weight_decay" in group
                        and not checks.valid(checks.scalar(group["weight_decay"], "weight_decay") == 0.)):
                    raise ValueError(f"{kind} weight_decay must be zero, rebuild the optimizer")
                if not _valid_ablation_rates(optimizer, group, groups, peers, kind, scale, checks,
                                             inferred_new=inferred_new):
                    raise ValueError(f"stale {kind} lr_scale, rebuild the optimizer after checkpoint load")
                if kind == "freeze":
                    freeze_groups.append(group)
        if len(freeze_groups) > 1:
            # Both parameters belong to one gate, including ordinary and mixed sources.
            peer = freeze_groups[0]
            for group in freeze_groups[1:]:
                if not _rates_match(group, peer, 1., checks):
                    raise ValueError("stale freeze lr_scale across coupled parameters, rebuild the optimizer")
        if missing:
            raise ValueError("missing trainable ablation parameters, rebuild the optimizer after registration")

        if muon:
            if respect is not None and not combined_only:
                optimizer._g65_bound_respect_param_lr_scale = respect
            if bound_bb is not None:
                optimizer._g65_bound_backbone_lr_scale = float(bound_bb)
            if (_optimizer_config(optimizer, "new_module_lr_scale") is None and not combined_only
                    and any(g.get("is_new_module") for g in groups)):
                eff_new = new_scale if new_scale is not None else origin.get("native_new_module_lr_scale")
                if eff_new is not None:
                    optimizer._g65_bound_new_module_lr_scale = float(eff_new)
            if auto_bind:
                optimizer._g65_bound_initial_base_lrs = snapshots[0]
                if not checks.defer_adopt or checks.adopted_schedule is None:
                    optimizer._g65_bound_initial_schedule_lrs = snapshots[1]
                optimizer._g65_bound_initial_weight_decays = initial_wds
            if not checks.defer_adopt:
                _commit_adopted_schedule(optimizer, checks)

    def make_optimizer(self, lr=1e-4, **kwargs):
        with _POLICY_LOCK:
            if id(_raw(self.student)) in _PENDING_LOADS:
                raise RuntimeError("cannot create optimizer during checkpoint load")
            return self._make_optimizer(lr, **kwargs)

    def _make_optimizer(self, lr, **kwargs):
        kwargs.setdefault("fused", self._is_rollout_mode or next(self.trainable.parameters()).is_cuda)
        if not (self.qm_absent_null_sink or self.gdn2_l5_soft_occ_freeze):
            optimizer = torch.optim.AdamW(self.trainable_parameters(), lr=lr, **kwargs)
            return bind_g65_ablation_optimizer(optimizer)
        groups = build_g65_ablation_adamw_param_groups(self.trainable, lr=lr,
                                                       weight_decay=kwargs.get("weight_decay", 0.01))
        optimizer = torch.optim.AdamW(groups, lr=lr, **kwargs)
        self._check_optimizer_ablation_scales(optimizer)
        if self.qm_absent_null_sink:
            self._optimizer_sink_lr_scale = g63b._sink_lr_scale(_raw(self.student).qm_refiner)
        if self.gdn2_l5_soft_occ_freeze:
            self._optimizer_freeze_lr_scale = _freeze_lr_scale(_freeze_block(_raw(self.student)).mixer)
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
        self._pending_kd_gate_counts.zero_()
        self._kd_update_gen += 1
        self._reset_pending()

    def _record_veto(self, metrics, norm=None):
        bad = ~torch.isfinite(metrics).all()
        if norm is not None:
            bad |= ~torch.isfinite(norm) | (norm > self.veto_norm_max)
        self._pending_veto = bad if self._pending_veto is None else self._pending_veto | bad

    def _finish_manual_backward(self, metrics, before):
        self._record_stairs(before)
        self._record_veto(metrics, _grad_norm(self))

    def _commit(self, optimizer, metrics, norm, *, hard_only=False, manual=False, clip_max_norm=_NO_CLIP, preflight=None):
        """Run after eager backward or replay, never inside a captured graph."""
        # DDP train_step already voted during preflight. Manual finish_step
        # has no layout vote, so encode invalid optimizers above the veto bit.
        if preflight is not None:
            opt_error, checks = preflight
        else:
            checks = _OptimizerChecks(graph=self._pool_live and not self._optimizer_warmup and not manual)
            opt_error = None
            if manual or self._group is None:
                opt_error = self._optimizer_preflight(optimizer, None, checks)
        gated_ema = getattr(self.ema_callback, "step_if", None)
        if gated_ema is not None and not callable(gated_ema):
            raise TypeError("ema_callback must be callable or implement step_if")
        if self.ema_callback is not None and gated_ema is None and not callable(self.ema_callback):
            raise TypeError("ema_callback must be callable or implement step_if")
        self._record_veto(metrics, norm)
        if checks.bad is not None:
            self._pending_veto |= checks.bad
        bad_flag = self._pending_veto.to(torch.int32)
        if self._group is not None:
            if manual:
                opt_error, _ = _optimizer_consensus(optimizer, self._group, self._device, opt_error,
                                                     param_names=self._consensus_param_names, before_backward=False)
            if opt_error:
                bad_flag.fill_(2)
            dist.all_reduce(bad_flag, op=dist.ReduceOp.MAX, group=self._group)
            if manual and int(bad_flag) == 2:
                _rollback_bound_attrs(optimizer, checks)
                raise ValueError(opt_error or "invalid ablation optimizer on another rank, rebuild the optimizer")
            if manual:
                _commit_adopted_schedule(optimizer, checks)
        else:
            _commit_adopted_schedule(optimizer, checks)
        if clip_max_norm is not _NO_CLIP:
            torch.nn.utils.clip_grads_with_norm_(self.trainable.parameters(), clip_max_norm, norm)
        # Publish the entire accumulated update only after the global veto
        # vote. Both replay and eager backward write the same device buffer.
        accepted_counts = torch.where(bad_flag.bool(), 0, self._pending_kd_gate_counts)
        self._pending_kd_gate_counts.zero_()
        self._kd_update_gen += 1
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
            (isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
             and all(group["fused"] for group in optimizer.param_groups))
            or bool(getattr(optimizer, "_supports_device_found_inf", False))
        )
        if supports_device_found_inf and (self.ema_callback is None or gated_ema is not None):
            optimizer.found_inf = bad_flag.float()
            try:
                _step_optimizer(optimizer, checks.graph, bad_flag.bool())
            finally:
                del optimizer.found_inf
            self._kd_gate_counts.add_(accepted_counts)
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
            _step_optimizer(optimizer, checks.graph)
            self._kd_gate_counts.add_(accepted_counts)
            if callable(self.ema_callback):
                self.ema_callback()
        if gated_ema is not None and not callable(self.ema_callback):
            gated_ema(torch.tensor(not self.step_vetoed, device=self._device, dtype=torch.bool))

    def finish_step(self, optimizer, max_norm=1.):
        """Return the pre-clip norm. Inspect step_vetoed before external EMA updates."""
        checks = _OptimizerChecks(graph=False)
        try:
            validated_max_norm = _validate_max_norm(max_norm)
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            if self._group is None:
                raise
            validated_max_norm = _NO_CLIP
            opt_error = f"optimizer preflight failed ({exc})"
        else:
            if self.accelerated:
                g63a._providers().g29.finalize_g29_qm_grads(_raw(self.student))
            opt_error = self._optimizer_preflight(optimizer, None, checks)
        if opt_error is None:
            try:
                norm = _grad_norm(self)
            except (RuntimeError, TypeError, ValueError) as exc:
                if self._group is None:
                    raise
                opt_error = f"gradient norm failed ({exc})"
        if opt_error is not None:
            norm = torch.zeros((), device=self._device)
        self._commit(optimizer, norm if self._pending_metrics is None else self._pending_metrics, norm,
                     hard_only=self._pending_metrics is not None and self._pending_hard_only, manual=True,
                     clip_max_norm=validated_max_norm, preflight=(opt_error, checks))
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
    if prefix + _ABLATION_KEYS[1] in state:
        metadata["gdn2_l5_occ_freeze_lr_scale"] = _freeze_lr_scale(_freeze_block(raw).mixer)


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


def _validate_scale_metadata(raw, metadata):
    if "gdn2_l5_occ_freeze_lr_scale" in metadata:
        g63b._validate_freeze_lr_scale_value(metadata["gdn2_l5_occ_freeze_lr_scale"])
    if "qm_absent_null_sink_lr_scale" in metadata:
        g63b._sink_lr_scale(getattr(raw, "qm_refiner", None), metadata)


def _check_checkpoint_policy(raw, metadata, *, new_owner=False):
    _validate_scale_metadata(raw, metadata)
    dustbin, rope = _preflight_policies(raw, metadata)
    lease = _POLICY_LEASES.get(id(raw))
    if lease is not None and (len(lease.owners) > 1 or new_owner):
        current_dustbin, current_rope = lease.effective_policy
        if ((dustbin is not None and dustbin != current_dustbin)
                or (rope is not None and rope != current_rope)):
            raise RuntimeError("cannot change student policy via checkpoint load while overlapping G65 bridges are active")
        if lease.config.sink and g63b._sink_lr_scale(raw.qm_refiner, metadata) != lease.sink_lr_scale:
            raise RuntimeError("cannot change sink lr_scale while overlapping G65 bridges are active")
        if (lease.config.freeze
                and _freeze_lr_scale(_freeze_block(raw).mixer, metadata, default=1.) != lease.freeze_lr_scale):
            raise RuntimeError("cannot change freeze lr_scale while overlapping G65 bridges are active")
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
        # A sibling or post-hook can reject the load after native copying.
        _save_load_tensors(pending.undo, module, assign)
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
            if lease.config.freeze:
                _save_attribute(pending.undo, lease, "freeze_lr_scale")
                lease.freeze_lr_scale = _freeze_lr_scale(_freeze_block(raw).mixer)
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
    _validate_scale_metadata(raw, metadata)
    # Child hooks always see strict=True, even when the outer caller passed False.
    # Leave ordinary key and shape diagnostics entirely to the native loader.
    dustbin, rope = _preflight_policies(raw, metadata)
    live = _registered_ablations(raw)
    sink = live["qm_absent_null_sink"]
    freeze = live["gdn2_l5_soft_occ_freeze"]
    mixer = _freeze_block(raw).mixer if freeze else None
    if ((dustbin is not None and dustbin != g63b._dustbin_policy(raw))
            or (rope is not None and rope != g63b._u1_rope_policy(raw))
            or any(prefix + key in state and not registered
                   for key, registered in zip(_ABLATION_KEYS, (sink, freeze, freeze), strict=True))
            or (("gdn2_l5_occ_freeze_lr_scale" in metadata or any(prefix + k in state for k in _ABLATION_KEYS[1:]))
                and (not freeze or _freeze_lr_scale(mixer, metadata, default=1.) != _freeze_lr_scale(mixer)))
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
    tensors, scale, freeze_scale = _validate_student_state(raw, state, prefix, metadata)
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
            else:
                _save_attribute(pending.undo, owner, "_g65_occ_freeze_lr_scale")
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
    if freeze_scale is not None:
        pending.metadata["gdn2_l5_occ_freeze_lr_scale"] = freeze_scale
    pending.commit = partial(_restore_student_state, raw, tensors, scale, freeze_scale, dustbin, rope, pending.undo)
    with _POLICY_LOCK:
        pending.mutating = promoted


@torch.no_grad()
def _restore_load_tensor(tensor, saved):
    with torch._C.DisableTorchFunction():
        tensor.copy_(saved)


def _save_load_tensors(undo, root, assign):
    seen = set()
    for module in root.modules():
        for slots in (module._parameters, module._buffers):
            for name, tensor in slots.items():
                if tensor is None:
                    continue
                if id(tensor) not in seen:
                    undo.callback(_restore_load_tensor, tensor, tensor.detach().clone())
                    seen.add(id(tensor))
                if assign:
                    undo.callback(slots.__setitem__, name, tensor)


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
    _validate_scale_metadata(raw, metadata)
    tensors = {k: state[prefix + k] for k in _ABLATION_KEYS if prefix + k in state}
    sink = _ABLATION_KEYS[0] in tensors
    freeze = any(key in tensors for key in _ABLATION_KEYS[1:])
    qm = getattr(raw, "qm_refiner", None)
    live = _registered_ablations(raw)
    lease = _POLICY_LEASES.get(id(raw))
    required = (dict(qm_absent_null_sink=lease.config.sink, gdn2_l5_soft_occ_freeze=lease.config.freeze)
                if lease is not None else getattr(raw, "_g65_ablations", None))
    if required is not None and live != required:
        raise ValueError("registered ablation topology differs from student policy")
    scale = g63b._sink_lr_scale(qm, metadata) if sink else 1.
    freeze_scale = _freeze_lr_scale(_freeze_block(raw).mixer, metadata, default=1.) if freeze else None
    # Partial loads can repeat a live scale, but cannot change it without weights.
    if not freeze and "gdn2_l5_occ_freeze_lr_scale" in metadata:
        if (not live["gdn2_l5_soft_occ_freeze"]
                or metadata["gdn2_l5_occ_freeze_lr_scale"] != _freeze_lr_scale(_freeze_block(raw).mixer)):
            raise ValueError("changing gdn2_l5_occ_freeze_lr_scale requires freeze tensors")
    if not sink and "qm_absent_null_sink_lr_scale" in metadata:
        if not live["qm_absent_null_sink"] or metadata["qm_absent_null_sink_lr_scale"] != _sink_lr_scale(qm):
            raise ValueError("changing qm_absent_null_sink_lr_scale requires a sink tensor")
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
    return tensors, scale, freeze_scale


def _restore_student_state(raw, tensors, scale, freeze_scale, dustbin, rope, undo):
    # Native hooks may change lease ownership after the preflight.
    lease = _POLICY_LEASES.get(id(raw))
    if lease is not None:
        for bridge in lease.owners:
            bridge._check_load_scales(scale, freeze_scale)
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
        if "_cross_attn" not in vars(qm):
            _save_attribute(undo, qm, "_cross_attn")
            _save_attribute(undo, qm, "__getstate__")
            _install_sink(raw, lr_scale=scale)
        else:
            _register_sink(raw, lr_scale=scale)
    if freeze_scale is not None:
        _save_freeze_scale(undo, mixer)
        if id(raw) in _POLICY_LEASES:
            _tag_freeze(mixer, freeze_scale)
        else:
            for name in ("_gdn2_accepts_occ_freeze", "_gdn2_qkv_accepts_occ_freeze"):
                _save_attribute(undo, block, name)
            for name in ("forward", "__getstate__"):
                _save_attribute(undo, raw.mid_corr_block, name)
            _save_attribute(undo, mixer, "use_occ_freeze")
            _soft_freeze(raw, lr_scale=freeze_scale)
    # Non-strict loads may omit an entire ablation without removing its parameters.
    _save_attribute(undo, raw, "_g65_ablations")
    raw._g65_ablations = _registered_ablations(raw)
    if hasattr(raw, "_g65_prepared_policy"):
        _save_attribute(undo, raw, "_g65_prepared_policy")
        policy = dict(raw._g65_prepared_policy, **raw._g65_ablations)
        if _ABLATION_KEYS[0] in tensors:
            policy["sink_scale"] = scale
        if freeze_scale is not None:
            policy["freeze_scale"] = freeze_scale
        raw._g65_prepared_policy = policy


def _retag_ablations(raw, incompatible_keys):
    with _POLICY_LOCK:
        if id(raw) in _PENDING_LOADS:
            # The commit retags the final parameters, including assign=True replacements.
            return
    # assign=True replaces the Parameter objects after the pre-hook runs.
    qm, _, mixer = g63b._ablation_parts(raw)
    if isinstance(getattr(qm, "absent_null_sink", None), torch.nn.Parameter):
        g63b._tag_sink(qm, g63b._sink_lr_scale(qm))
    if all(isinstance(getattr(mixer, key, None), torch.nn.Parameter) for key in _FREEZE_NAMES):
        _tag_freeze(mixer, _freeze_lr_scale(mixer))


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
                                  gdn2_l5_occ_freeze_lr_scale: float | None = None,
                                  rc1_streaming_rollout: bool = False, rollout_frames: int | None = None,
                                  rollout_controller: Mapping[str, Any] | None = None,
                                  teacher_window_policy: str = "recent",
                                  teacher_rollout_engine: str = "legacy",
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
                                  teacher_rollout_engine=teacher_rollout_engine,
                                  u1_ref_hw=u1_ref_hw, scale_norm_dustbin=scale_norm_dustbin,
                                  dustbin_ref_tokens=dustbin_ref_tokens,
                                  gdn2_l5_soft_occ_freeze=gdn2_l5_soft_occ_freeze,
                                  gdn2_l5_occ_freeze_init_bias=gdn2_l5_occ_freeze_init_bias,
                                  qm_absent_null_sink_lr_scale=qm_absent_null_sink_lr_scale,
                                  gdn2_l5_occ_freeze_lr_scale=gdn2_l5_occ_freeze_lr_scale,
                                  rc1_streaming_rollout=rc1_streaming_rollout, rollout_frames=rollout_frames,
                                  rollout_controller=rollout_controller, teacher_window_policy=teacher_window_policy,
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
                                       gdn2_l5_occ_freeze_lr_scale: float | None = None,
                                       rc1_streaming_rollout: bool = False, rollout_frames: int | None = None,
                                       rollout_controller: Mapping[str, Any] | None = None,
                                       teacher_window_policy: str = "recent",
                                       teacher_rollout_engine: str = "legacy",
                                       u1_ref_hw: tuple[int, int] | None = None, scale_norm_dustbin: bool | None = None,
                                       dustbin_ref_tokens: int | None = None,
                                       **options):
    rollout_chunks = _normalize_rollout_chunks(rollout_chunks)
    _check_rollout_options(rollout_chunks, rc1_streaming_rollout, rollout_frames)
    _teacher_rollout_engine(teacher_rollout_engine)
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
                                          teacher_rollout_engine=teacher_rollout_engine,
                                          u1_ref_hw=u1_ref_hw, scale_norm_dustbin=scale_norm_dustbin,
                                          dustbin_ref_tokens=dustbin_ref_tokens,
                                          rollout_chunks=rollout_chunks, gdn2_l5_soft_occ_freeze=gdn2_l5_soft_occ_freeze,
                                          gdn2_l5_occ_freeze_init_bias=gdn2_l5_occ_freeze_init_bias,
                                          qm_absent_null_sink_lr_scale=qm_absent_null_sink_lr_scale,
                                          gdn2_l5_occ_freeze_lr_scale=gdn2_l5_occ_freeze_lr_scale,
                                          rc1_streaming_rollout=rc1_streaming_rollout, rollout_frames=rollout_frames,
                                          rollout_controller=rollout_controller, teacher_window_policy=teacher_window_policy,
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
                gdn2_l5_occ_freeze_lr_scale=options.get("gdn2_l5_occ_freeze_lr_scale"),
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
    grads = [p.grad for p in bridge.trainable.parameters() if p.grad is not None]
    if not grads:
        dev = getattr(bridge, "_device", None)
        if dev is None:
            first = next(bridge.trainable.parameters(), None)
            dev = first.device if first is not None else torch.device("cpu")
        return torch.zeros((), device=dev)
    return torch.nn.utils.get_total_norm(grads)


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
        checks = _OptimizerChecks(before_backward=True)
        error = bridge._optimizer_preflight(opt, error, checks)
        error, sig = _optimizer_consensus(opt, bridge._group, bridge._device, error,
                                          param_names=bridge._consensus_param_names, before_backward=True)
        try:
            bridge._vote_layout(bridge._device, fields.hard_only(bridge), chunks=chunks, frames=fields.frames, layout_error=error, opt_sig=sig)
        except Exception:
            _rollback_bound_attrs(opt, checks)
            raise
        _commit_adopted_schedule(opt, checks)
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
    diagnostic = g65 and reference is not None and not step_optimizer
    with (bridge._publish_pooled_grads() if warmup else nullcontext(),
          bridge._student_pool(pool) if warmup else nullcontext(),
          patch.object(bridge, "_kd_diagnostic", True) if diagnostic else nullcontext()):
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


def _materialize_stats(stats):
    """Snapshot device scalars only at reporting and serialization boundaries."""
    return {key: value.detach().item() if torch.is_tensor(value) and value.ndim == 0 else value
            for key, value in stats.items()}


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
        stats = _materialize_stats(getattr(bridge, "stats", {}))
        if mode == "g62":
            stats.update(_materialize_stats({k: counters[k] - initial[k] for k in _STAIR_STATS}))
        else:
            stats.update(_materialize_stats(bridge.staircase_stats()))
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
        student = raw
        if distributed:
            prepare_g65_student_for_ddp(raw, **getattr(raw, "_g65_ablations", {}))
            student = DDP(raw, device_ids=[device.index], bucket_cap_mb=25, static_graph=static_graph)
        lease = install_g65_stage3_train_accel(teacher, student, teacher_mode=mode)
    accum = 2 if distributed and not static_graph else 1
    rows = []
    before = _breaks()
    torch.cuda.reset_peak_memory_stats()
    with lease as bridge, torch.cuda.stream(lease._train_stream):
        if not bridge.accelerated:
            raise RuntimeError("expected SM103 acceleration")
        opt = bridge.make_optimizer()
        with patch.object(bridge, "_kd_diagnostic", True):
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
                        with torch.random.fork_rng(devices=[device]), patch.object(bridge, "_kd_diagnostic", True):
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
        engines = _materialize_stats(bridge.stats)
        _check_staircase(engines)
        result = dict(rank=rank, world_size=world, gpu=torch.cuda.get_device_name(device), hw=size,
                      compiled_regions=list(bridge.compiled_regions),
                      accelerated=bridge.accelerated, frames=16, grad_accum=accum, steps=steps,
                      **_loaded_student(bridge),
                      metrics=rows, engines=engines, mode=mode, gpu_index=1,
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
            with patch.object(bridge, "_kd_diagnostic", True):
                result["causality"] = _causal(bridge, batch)
            result["engines"].update(_materialize_stats(bridge.staircase_stats()))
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
    if isinstance(value, dict) and "engines" in value:
        value = dict(value, engines=_materialize_stats(value["engines"]))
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


def _benchmark_length(options):
    return _rollout_length(options.get("rollout_chunks", 1), options.get("rollout_frames"),
                           rc1_streaming_rollout=options.get("rc1_streaming_rollout", False))


def _g83a_sweep(options):
    # Preserve the original G83-A certification matrix for unpinned long runs.
    return (options.get("teacher_rollout_engine") == "g83a" and not options.get("rc1_streaming_rollout")
            and options.get("rollout_chunks", 1) != 2 and options.get("rollout_frames") is None)


def _rollout_benchmark(teacher, warmup, iters, student_ckpt, hard_gt_only, distributed, options):
    # Do not certify rollout kernels from an earlier benchmark in this process.
    _PTX.clear()
    g83a = options.get("teacher_rollout_engine") == "g83a"
    if _g83a_sweep(options):
        geometries = [(size, 1, chunks, k) for size, chunks in ((512, 3), (1024, 4)) for k in (2, 3)]
    else:
        geometries = [(size, mbs, options.get("rollout_chunks", 1), 2) for size, mbs in ((512, 2), (1024, 1))]
    device = next(teacher.parameters()).device
    rank = dist.get_rank() if distributed else 0
    cases = {}
    for size, mbs, chunks, objects in geometries:
        settings = dict(options, rollout_chunks=chunks) if g83a else options
        length = _benchmark_length(settings)
        tiles = (length + 15) // 16
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with _make(teacher, size, "fp8_fast" if g83a else "bf16_exact", distributed, student_ckpt=student_ckpt,
                   hard_gt_only=hard_gt_only, **settings) as bridge:
            opt = bridge.make_optimizer()
            times, metrics = [], []
            grad_sync_max_abs = 0.
            for i in range(warmup + iters):
                if g83a and i == warmup:
                    warmup_steps = _materialize_stats(bridge.stats).get("g83a_rollout_steps", 0)
                clips = [g62.procedural_batch(mbs, size, objects, seed=_SEED+1000*rank+i*tiles+j,
                                              device=device) for j in range(tiles)]
                x, y = (torch.cat([row[n] for row in clips], 1)[:, :length] for n in (0, 2))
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
            engines = _materialize_stats(bridge.stats)
            # Every rank must reach the same collective before rejecting a case.
            error = None
            try:
                _check_staircase(engines)
            except Exception as exc:
                error = str(exc)
            delta = engines.get("g83a_rollout_steps", 0) - warmup_steps if g83a else None
            checks = _gather((error, delta)) if distributed else [(error, delta)]
            for peer, (reason, _) in enumerate(checks):
                if reason is not None:
                    raise RuntimeError(f"rank {peer}: {reason}")
            if g83a:
                timed_steps = [steps for _, steps in checks]
                if any(steps != iters for steps in timed_steps):
                    raise RuntimeError(f"expected {iters} timed g83a_rollout_steps per rank, got {timed_steps}")
            row = dict(**_loaded_student(bridge), hw=size, frames=length, mbs=mbs, objects=objects,
                       step_ms=times, metrics=metrics, warmup=warmup, iters=iters,
                       ms_per_step=statistics.median(times), peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,
                       engines=engines, options=settings, hard_gt_only=hard_gt_only)
            key = f"{size}:{length}"
            if g83a:
                key += f":k{objects}"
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
    chunks = 3 if _g83a_sweep(options) else options.get("rollout_chunks", 1)
    warmup = max(warmup, _ddp_warmup_steps(chunks) + 1)
    device, _ = _gpu1()
    host, address = _HOSTS[rank]
    if socket.gethostname() != host:
        raise RuntimeError(f"rank {rank} requires {host}")
    with socket.socket() as check:
        check.bind((address, 0))
    hash_options = {"teacher_rollout_engine": "g83a"} if options.get("teacher_rollout_engine") == "g83a" else {}
    hashes = files_sha256(student_ckpt, **hash_options)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=device,
                            init_method=f"tcp://{_HOSTS[0][1]}:{port}", timeout=timedelta(minutes=20))
    try:
        _verify_ddp_config(hashes, hard_gt_only, options, warmup=warmup, iters=iters)
        teacher = g62.load_pr2i_frozen_soup_teacher(SOUP7, device)
        if options:
            cases = _rollout_benchmark(teacher, warmup, iters, student_ckpt, hard_gt_only, True, options)
            if any(h != hashes for h in _gather(files_sha256(student_ckpt, **hash_options))):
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


def files_sha256(student_ckpt=_S2_STUDENT, *, teacher_rollout_engine="legacy"):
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
    if _teacher_rollout_engine(teacher_rollout_engine) == "g83a":
        paths["g79a"] = _MODULE.with_name("g79a_ws3_selfkd_teacher_accel_sm103.py")
        paths["grouped_mm"] = _MODULE.with_name("fp8_nvfp4_grouped_mm_sm103.py")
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
    hash_options = {"teacher_rollout_engine": "g83a"} if options.get("teacher_rollout_engine") == "g83a" else {}
    hashes = files_sha256(student_ckpt, **hash_options)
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
        if not batch.hard_only(bridge):
            bridge._teacher_index_tensors(self.chunks, batch.frames.device, length=batch.frames.size(1))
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
        resource = bridge._current.g83a
        if resource is not None:
            bridge._cached_tables(resource.model, self.pins)
            self.pins.extend(resource.owner.pins.moe_cache.collect_tensors())
        self._pre_pins = len(self.pins)
        before = {k: v for k, v in bridge.stats.items() if type(v) is int}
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
            if resource is not None:
                bridge._cached_tables(resource.model, self.pins)
                resource.owner.finish_graph(resource)
        except BaseException:
            if resource is not None:
                torch.cuda.synchronize(resource.device)
                self.graph = None
                bridge._current.g83a = None
                bridge._current.warm = 0
            # Release capture-owned G29 side entries and filter dicts before
            # traceback frames can retain them or delay weakref eviction.
            bridge._g29_drain_pending = True
            try:
                if resource is not None:
                    resource.close(synced=True)
            finally:
                _release_rollout_pins(self.pins, self._pre_pins)
            _collect_rollout_filters(drain=True)
            bridge._g29_drain_pending = False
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
_ROLLOUT_DEFAULTS = dict(teacher_rollout_engine="legacy", rollout_chunks=1, teacher_window=16, teacher_hflip_tta=False,
                         rc1_streaming_rollout=False, rollout_frames=None,
                         rollout_controller=None, teacher_window_policy="recent", gdn2_l5_occ_freeze_lr_scale=None,
                         gdn2_l5_soft_occ_freeze=None, qm_absent_null_sink=None,
                         gdn2_l5_occ_freeze_init_bias=None, qm_absent_null_sink_lr_scale=None)


def _rollout_arguments(parser):
    for name, default in _CALIBRATION_DEFAULTS.items():
        flag = name.replace("_", "-")
        flags = ["--g65-" + flag]
        if name.startswith("q4_"):
            flags.append("--" + flag)
        parser.add_argument(*flags, dest=name, type=int if name == "q4_empty_topk_pixels" else float, default=default)
    parser.add_argument("--rollout-chunks", type=int, choices=_CHUNK_COUNTS, default=1)
    parser.add_argument("--g65-rc1-streaming-rollout", dest="rc1_streaming_rollout", action="store_true")
    parser.add_argument("--g65-rollout-frames", "--rollout-frames", dest="rollout_frames", type=int,
                        help="pin the clip length (use 24 with --g65-rc1-streaming-rollout)")
    parser.add_argument("--teacher-window", type=int, choices=(16, 24), default=16)
    parser.add_argument("--teacher-rollout-engine", choices=("legacy", "g83a"), default="legacy")
    parser.add_argument("--teacher-window-policy", choices=("recent", "spread_v2"), default="recent")
    parser.add_argument("--rollout-controller", type=json.loads, help="JSON object of G28 rollout overrides")
    parser.add_argument("--gdn2-l5-occ-freeze-lr-scale", type=float)
    parser.add_argument("--teacher-hflip-tta", action="store_true", default=False,
                        help="average teacher logits over the original and horizontally flipped views")
    parser.add_argument("--gdn2-l5-soft-occ-freeze", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--qm-absent-null-sink", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gdn2-l5-occ-freeze-init-bias", type=float)
    parser.add_argument("--qm-absent-null-sink-lr-scale", type=float)


def _rollout_options(parser, args):
    try:
        _check_rollout_options(args.rollout_chunks, args.rc1_streaming_rollout, args.rollout_frames)
    except ValueError as exc:
        parser.error(str(exc))
    if getattr(args, "hard_gt_only", False) and args.teacher_rollout_engine == "g83a":
        parser.error("--teacher-rollout-engine g83a cannot be combined with --hard-gt-only")
    if args.rollout_chunks == 1 and not args.rc1_streaming_rollout:
        if args.rollout_frames is not None and args.teacher_rollout_engine == "g83a":
            parser.error("T=16 with --teacher-rollout-engine g83a requires --g65-rc1-streaming-rollout")
        if args.rollout_controller is not None:
            parser.error("rollout_controller requires rollout_chunks > 1 or rc1_streaming_rollout=True")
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

