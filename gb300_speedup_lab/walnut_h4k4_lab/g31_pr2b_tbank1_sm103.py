"""G31-TBank1 v4 for PR-2B. Install before compiling or capturing the model.

Only the adapter and benchmark need the training checkout. The kernels and
their CPU implementations depend on PyTorch and (on CUDA) Triton. We retain
the native GEMMs, normalization reductions, top-k tie ordering and sigmoid.
Run with --bench to repeat the Phase 1 sequential-carry workload in isolated
workers, or --audit to assemble the kernels offline.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import subprocess
import sys
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _propagating_max(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit
    def _peak_kernel(X, Valid, W, Y, G, DX, L, M, WEIGHTED: tl.constexpr, BACKWARD: tl.constexpr, WIDTH: tl.constexpr):
        # One warp-sized group of slots per row. A program owns all the
        # derivatives of a row, including ties between identical prototypes.
        row = tl.program_id(0) * 8 + tl.arange(0, 8)
        col = tl.arange(0, WIDTH)
        b = tl.program_id(1)
        bank = b * M + col
        offsets = (b * L + row[:, None]) * M + col[None, :]
        mask = (row[:, None] < L) & (col[None, :] < M)
        x = tl.load(X + offsets, mask, 0.0)
        valid = tl.load(Valid + bank, col < M, 0).to(tl.int1)
        score = _propagating_max(-1.0, tl.minimum(1.0, x, propagate_nan=tl.PropagateNan.ALL))
        if WEIGHTED:
            w = tl.load(W + bank, col < M, 0.0)
            score = score * w[None, :]
        score = tl.where(valid[None, :], score, -2.0)
        out = b * L + row
        if BACKWARD:
            y = tl.load(Y + out, row < L, 0.0)
            g = tl.load(G + out, row < L, 0.0)
            hit = score == y[:, None]
            count = tl.sum(hit.to(tl.int32), 1)
            share = tl.div_rn(g, tl.maximum(count, 1).to(tl.float32))
            # amax multiplies by the tie mask before where clears invalid
            # slots. A valid miss must preserve inf * 0 = NaN.
            dx = tl.where(valid[None, :], share[:, None] * hit.to(tl.float32), 0.0)
            if WEIGHTED:
                dx = dx * w[None, :]
            tl.store(DX + offsets, tl.where((x >= -1.0) & (x <= 1.0), dx, 0.0), mask)
        else:
            best = tl.reduce(score, 1, _propagating_max)
            tl.store(Y + out, tl.where(best == -2.0, 0.0, best), row < L)

    @triton.jit
    def _dots_kernel(A, B, Out, T, P, D, AB, AT, AP, AD, BB, BT, BP, BD):
        # One warp per pair. Broadcast dimensions have stride zero, so the
        # prompt/part banks need neither expansion copies nor pointer arrays.
        row = tl.program_id(0)
        part = row % P
        frame = (row // P) % T
        obj = (row // P) // T
        # Slices can span more storage than their logical element count.
        obj = obj.to(tl.int64)
        frame = frame.to(tl.int64)
        part = part.to(tl.int64)
        a = A + obj * AB + frame * AT + part * AP
        b = B + obj * BB + frame * BT + part * BP
        acc = tl.full((128,), 0.0, tl.float32)
        for start in range(0, tl.cast(D, tl.int64), 128):
            col = start + tl.arange(0, 128)
            x = tl.load(a + col * AD, col < D, 0.0)
            y = tl.load(b + col * BD, col < D, 0.0)
            acc += x * y
        tl.store(Out + row, tl.sum(acc, 0))

    @triton.jit
    def _first_min(cost, slot):
        return tl.min(tl.where(cost == tl.min(cost, 0), slot, 8), 0)

    @triton.jit
    def _decoder_kernel(Bank, Strength, Valid, Candidates, Keep, T, S, D, Decay):
        # Only the last write to each competitor survives the suffix.
        b = tl.program_id(0)
        slot = tl.arange(0, 8)
        ix = b * S + slot
        strength = tl.load(Strength + ix, slot < S, 0.0)
        live = tl.load(Valid + ix, slot < S, 0).to(tl.int1)
        source = tl.full((8,), -1, tl.int32)
        for t in range(T):
            strength *= Decay
            live = live & (strength >= 0.15)
            cost = tl.where(live, strength, -float("inf"))
            dst = _first_min(tl.where(slot < S, cost, float("inf")), slot)
            write = (slot == dst) & tl.load(Keep + b * T + t).to(tl.int1)
            live = live | write
            source = tl.where(write, t, source)
            strength = tl.where(write, 1.0, strength)
        tl.store(Strength + ix, strength, slot < S)
        tl.store(Valid + ix, live, slot < S)
        col = tl.arange(0, 64)
        mask = ((source >= 0) & (slot < S))[:, None] & (col < D)[None, :]
        value = tl.load(Candidates + (b * T + source[:, None]) * D + col[None, :], mask, 0.0)
        tl.store(Bank + ix[:, None] * D + col[None, :], value, mask)

    @triton.jit
    def _drm_kernel(
        Bank,
        Live,
        Strength,
        Age,
        Queue,
        Pending,
        Count,
        Wait,
        Loc,
        CancelD,
        CancelP,
        ScoreD,
        ScoreP,
        Match,
        Mine,
        Neg,
        Center,
        BlendD,
        BlendP,
        M,
        P,
        D,
        Decay,
        TTL,
        MinObs,
    ):
        # One warp owns both queues for an object. The native mv scores and
        # normalized blends refer to the incoming state. Expired and cancelled
        # rows are excluded before either match, so those rows cannot be read
        # as a reinforcement or promotion source.
        b = tl.program_id(0)
        slot = tl.arange(0, 8)
        di = b * M + slot
        pi = b * P + slot
        dm = slot < M
        pm = slot < P
        live = tl.load(Live + di, dm, 0).to(tl.int1)
        strength = tl.load(Strength + di, dm, 0.0)
        strength = tl.where(tl.max(live.to(tl.int32), 0) != 0, strength * Decay, strength)
        age = tl.load(Age + di, dm, 0) + live.to(tl.int32)
        purge = live & ((strength < 0.15) | tl.load(CancelD + di, dm, 0).to(tl.int1))
        strength = tl.where(purge, 0.0, strength)
        live = live & ~purge
        pending = tl.load(Pending + pi, pm, 0).to(tl.int1)
        wait = tl.load(Wait + pi, pm, 0) + pending.to(tl.int32)
        clear = pending & ((wait > TTL) | tl.load(CancelP + pi, pm, 0).to(tl.int1))
        pending = pending & ~clear
        mine = tl.load(Mine + b).to(tl.int1)
        score = tl.where(live, tl.load(ScoreD + di, dm, 0.0), -2.0)
        # The FP32 representation of 0.84 is just below the Python double.
        reinforce = mine & (tl.max(score, 0) > 0.84)
        # Triton 3.9's interpreter can widen broadcast scalar predicates to
        # integers. Compare after broadcasting to keep memory masks boolean.
        hit = (reinforce & (slot == _first_min(-score, slot))) != 0
        match = pending & tl.load(Match + pi, pm, 0).to(tl.int1)
        found = tl.max(match.to(tl.int32), 0) != 0
        similarity = tl.load(ScoreP + pi, pm, 0.0)
        cost = tl.where(
            found, tl.where(match, -similarity, 2.0), tl.where(pending, -wait.to(tl.float32), -float("inf"))
        )
        idx = _first_min(tl.where(pm, cost, float("inf")), slot)
        touch = (mine & ~reinforce & (slot == idx)) != 0
        count = tl.load(Count + pi, pm, 0)
        count = tl.where(touch, tl.where(found, count + 1, 1), tl.where(clear, 0, count))
        promote = (touch & found & (count >= MinObs)) != 0
        move = tl.max(promote.to(tl.int32), 0) != 0
        weakest = tl.where(live, strength, -float("inf"))
        dst = (move & (slot == _first_min(tl.where(dm, weakest, float("inf")), slot))) != 0
        strength = tl.where(hit, tl.minimum(strength + 0.25, 1.0), strength)
        tl.store(Strength + di, tl.where(dst, 1.0, strength), dm)
        tl.store(Age + di, tl.where(hit | dst, 0, age), dm)
        tl.store(Live + di, live | dst, dm)
        tl.store(Count + pi, tl.where(promote, 0, count), pm)
        tl.store(Wait + pi, tl.where(touch, 0, wait), pm)
        tl.store(Pending + pi, (pending | touch) & ~promote, pm)
        for axis in tl.static_range(2):
            old = tl.load(Loc + pi * 2 + axis, pm, 0.0)
            center = tl.load(Center + b * 2 + axis)
            tl.store(Loc + pi * 2 + axis, tl.where(found, 0.5 * old + 0.5 * center, center), pm & touch)
        # Stripe the feature axis to bound register use even at D=128.
        for start in range(0, D, 16):
            col = start + tl.arange(0, 16)
            dst_ix = di[:, None] * D + col[None, :]
            src_ix = pi[:, None] * D + col[None, :]
            bank_mask = (dm & (hit | dst | purge))[:, None] & (col < D)[None, :]
            queue_mask = (pm & (touch | clear))[:, None] & (col < D)[None, :]
            chosen = tl.load(BlendP + (b * P + idx) * D + col, ((col < D) & move) != 0, 0.0)
            updated = tl.load(BlendD + dst_ix, bank_mask & hit[:, None], 0.0)
            tl.store(Bank + dst_ix, tl.where(dst[:, None], chosen[None, :], updated), bank_mask)
            incoming = tl.load(Neg + b * D + col, col < D, 0.0)
            blend = tl.load(BlendP + src_ix, queue_mask, 0.0)
            value = tl.where(found, blend, incoming[None, :])
            tl.store(Queue + src_ix, tl.where((touch & ~promote)[:, None], value, 0.0), queue_mask)

    @triton.jit
    def _clean_kernel(X, Y, N, CLIP: tl.constexpr):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        x = tl.load(X + i, i < N, 0.0).to(tl.float32)
        if CLIP:
            y = tl.where(x == x, tl.maximum(-20.0, tl.minimum(20.0, x)), 0.0)  # noqa: PLR0124
        else:
            y = tl.where(tl.abs(x) < float("inf"), x, 0.0)
        tl.store(Y + i, y, i < N)

    @triton.jit
    def _iou_kernel(P, Target, Valid, Intersection, Union, N):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        m = i < N
        p = tl.load(P + i, m, 0.0) * tl.load(Valid + i, m, 0.0)
        t = tl.load(Target + i, m, 0.0)
        pt = p * t
        tl.store(Intersection + i, pt, m)
        tl.store(Union + i, (p + t) - pt, m)

    @triton.jit
    def _attention_kernel(X, Valid, Y, L, M, Scale, BACKWARD: tl.constexpr):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        b = tl.program_id(1)
        pos = b * L + i
        x = tl.load(X + pos, i < L, 0.0)
        keep = tl.load(Valid + b * M + i % M, i < L, 0).to(tl.int1)
        tl.store(Y + pos, tl.where(keep, x * Scale, 0.0 if BACKWARD else -1.0e4), i < L)

    @triton.jit
    def _refine_kernel(X, Writer, Cues, Out, N, D, S, SX, SC, SWX, SWC):
        # Physical output is NCHW, including when the projections are NHWC.
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        pix = i % S
        ch = (i // S) % (D + 7)
        frame = i // (S * (D + 7))
        base = frame * D * S
        valid = (i < N) & (ch < D)
        x = tl.load(X + base + pix * SX + ch * SC, valid, 0.0)
        w = tl.load(Writer + base + pix * SWX + ch * SWC, valid, 0.0)
        c = tl.load(Cues + (frame * 7 + ch - D) * S + pix, (i < N) & (ch >= D), 0.0)
        tl.store(Out + i, tl.where(ch < D, x + 0.25 * w, c), i < N)

    @triton.jit
    def _spatial_peak_kernel(X, Y, Count, N, D):
        # One program owns sixteen feature channels of one frame. Retain
        # multiplicity online instead of materializing a full tie mask.
        channel = tl.program_id(0) * 16 + tl.arange(0, 16)
        frame = tl.program_id(1)
        best = tl.full((16,), -float("inf"), tl.float32)
        ties = tl.full((16,), 0, tl.int32)
        # The last increment can exceed INT_MAX even for a valid int32 index.
        for start in range(0, tl.cast(N, tl.int64), 64):
            pixel = start + tl.arange(0, 64)
            ix = (frame * N + pixel[:, None]) * D + channel[None, :]
            valid = (pixel[:, None] < N) & (channel[None, :] < D)
            x = tl.load(X + ix, valid, -float("inf"))
            local = tl.reduce(x, 0, _propagating_max)
            num = tl.sum((valid & (x == local[None, :])).to(tl.int32), 0)
            ties = tl.where(local > best, num, ties + tl.where(local == best, num, 0))
            best = _propagating_max(best, local)
        out = frame * D + channel
        tl.store(Y + out, best, channel < D)
        tl.store(Count + out, tl.where(best == best, ties, 0), channel < D)  # noqa: PLR0124


@torch.library.custom_op("g31_tbank1::spatial_peak", mutates_args=())
def _spatial_peak(x: Tensor) -> tuple[Tensor, Tensor]:
    b, t, n, d = x.shape
    if _cuda(x) and x.dtype == torch.float32 and b * t <= 65535:
        best = x.new_empty((b, t, d))
        ties = x.new_empty((b, t, d), dtype=torch.int32)
        with torch.cuda.device(x.device):
            _spatial_peak_kernel[(triton.cdiv(d, 16), b * t)](x.contiguous(), best, ties, n, d, num_warps=4)
        return best, ties
    best = x.amax(2)
    return best, (x == best.unsqueeze(2)).sum(2, dtype=torch.int32)


@_spatial_peak.register_fake
def _spatial_fake(x):
    b, t, _, d = x.shape
    return x.new_empty((b, t, d)), x.new_empty((b, t, d), dtype=torch.int32)


def _save_spatial(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], *output)
    ctx.mark_non_differentiable(output[1])


def _spatial_backward(ctx, grad, _):
    x, best, ties = ctx.saved_tensors
    return (grad / ties).unsqueeze(2) * (x == best.unsqueeze(2))


_spatial_peak.register_autograd(_spatial_backward, setup_context=_save_spatial)


@torch.library.custom_op("g31_tbank1::refine", mutates_args=())
def _refine(x: Tensor, writer: Tensor, cues: Tensor) -> Tensor:
    b, d, h, w = x.shape
    if writer.shape != x.shape or cues.shape != (b, 7, h, w):
        raise ValueError("Inconsistent CompIC2 feature shapes")
    total = b * (d + 7) * h * w
    if (
        _cuda(x)
        and total < 2**31
        and x.device == writer.device == cues.device
        and x.dtype == writer.dtype == cues.dtype == torch.float32
        and all(a.is_contiguous() or a.is_contiguous(memory_format=torch.channels_last) for a in (x, writer))
    ):
        out = x.new_empty(b, d + 7, h, w)
        with torch.cuda.device(x.device):
            _refine_kernel[(triton.cdiv(total, 256),)](
                x,
                writer,
                cues.contiguous(),
                out,
                total,
                d,
                h * w,
                1 if x.is_contiguous() else d,
                h * w if x.is_contiguous() else 1,
                1 if writer.is_contiguous() else d,
                h * w if writer.is_contiguous() else 1,
                enable_fp_fusion=False,
                num_warps=4,
            )
        return out
    return torch.cat((x + 0.25 * writer, cues), 1).contiguous()


@_refine.register_fake
def _refine_fake(x, writer, cues):
    dtype = torch.promote_types(torch.result_type(x, writer), cues.dtype)
    return x.new_empty(x.shape[0], x.shape[1] + 7, *x.shape[2:], dtype=dtype)


def _refine_backward(ctx, g):
    features, cues = g[:, :-7], g[:, -7:]
    return features, features * 0.25, cues


_refine.register_autograd(_refine_backward)


def _cuda(x):
    return triton is not None and x.is_cuda and 0 < x.numel() < 2**31


def _scores(x, valid, weights):
    s = x.clamp(-1.0, 1.0)
    if weights is not None:
        s = s * weights[:, None]
    return torch.where(valid[:, None], s, -2.0)


def _peak_torch(x, valid, weights):
    y = _scores(x, valid, weights).amax(-1)
    return torch.where(valid.any(-1, keepdim=True), y, 0.0)


def _launch_peak(x, valid, weights, y, grad=None):
    b, length, slots = x.shape
    if valid.shape != (b, slots) or valid.device != x.device or valid.dtype != torch.bool:
        raise ValueError("Expected a matching Boolean bank mask")
    if weights is not None and (weights.shape != valid.shape or weights.device != x.device):
        raise ValueError("Expected one weight per slot")
    if grad is not None and (
        grad.shape != y.shape or y.shape != (b, length) or grad.device != x.device or y.device != x.device
    ):
        raise ValueError("Expected one value and gradient per query")
    dx = torch.empty_like(x, memory_format=torch.contiguous_format) if grad is not None else None
    with torch.cuda.device(x.device):
        _peak_kernel[(triton.cdiv(length, 8), b)](
            x.contiguous(),
            valid.contiguous(),
            weights.contiguous() if weights is not None else y,
            y,
            grad.contiguous() if grad is not None else y,
            dx if dx is not None else y,
            length,
            slots,
            weights is not None,
            grad is not None,
            max(16, triton.next_power_of_2(slots)),
            num_warps=1,
        )
    return dx


def _can_launch_peak(x, weights):
    return (
        _cuda(x)
        and x.shape[0] <= 65535
        and x.shape[-1] <= 64
        and x.dtype == torch.float32
        and (weights is None or weights.dtype == torch.float32)
    )


@torch.library.custom_op("g31_tbank1::peak", mutates_args=())
def _peak(x: Tensor, valid: Tensor, weights: Tensor | None) -> Tensor:
    if _can_launch_peak(x, weights):
        y = x.new_empty(x.shape[:-1])
        _launch_peak(x, valid, weights, y)
        return y
    return _peak_torch(x, valid, weights)


@_peak.register_fake
def _peak_fake(x, valid, weights):
    dtype = x.dtype if weights is None else torch.result_type(x, weights)
    return x.new_empty(x.shape[:-1], dtype=dtype)


def _split_grad(x, valid, weights, y, g):
    mask = _scores(x, valid, weights) == y[..., None]
    share = g / mask.sum(-1).clamp_min(1)
    return torch.where(valid[:, None], share[..., None] * mask, 0.0)


@torch.library.custom_op("g31_tbank1::peak_grad", mutates_args=())
def _peak_grad(x: Tensor, valid: Tensor, weights: Tensor | None, y: Tensor, g: Tensor) -> Tensor:
    if _can_launch_peak(x, weights) and y.dtype == g.dtype == torch.float32:
        return _launch_peak(x, valid, weights, y.contiguous(), g)
    dx = _split_grad(x, valid, weights, y, g)
    if weights is not None:
        dx = dx * weights[:, None]
    return torch.where((x >= -1) & (x <= 1), dx, 0.0).contiguous()


@_peak_grad.register_fake
def _peak_grad_fake(x, valid, weights, y, g):
    dtype = g.dtype if weights is None else torch.result_type(g, weights)
    return x.new_empty(x.shape, dtype=dtype)


def _save_peak(ctx, inputs, output):
    ctx.save_for_backward(*inputs, output)


def _peak_backward(ctx, g):
    x, valid, w, y = ctx.saved_tensors
    dw = None
    if ctx.needs_input_grad[2]:
        dw = (_split_grad(x, valid, w, y, g) * x.clamp(-1.0, 1.0)).sum(1)
    return _peak_grad(x, valid, w, y, g), None, dw


_peak.register_autograd(_peak_backward, setup_context=_save_peak)


@torch.library.custom_op("g31_tbank1::clean", mutates_args=())
def _clean(x: Tensor, clip: bool) -> Tensor:
    if _cuda(x) and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
        y = torch.empty_like(x, dtype=torch.float32)
        # Linear physical traversal also covers channels-last and permutations.
        src = x if x.stride() == y.stride() else x.clone(memory_format=torch.preserve_format)
        with torch.cuda.device(x.device):
            _clean_kernel[(triton.cdiv(x.numel(), 256),)](src, y, x.numel(), clip, num_warps=4)
        return y
    if clip:
        return torch.nan_to_num(x.float(), nan=0.0).clamp(-20.0, 20.0)
    return torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)


@_clean.register_fake
def _clean_fake(x, clip):
    return torch.empty_like(x, dtype=torch.float32)


def _save_clean(ctx, inputs, output):
    ctx.clip = inputs[1]
    ctx.save_for_backward(inputs[0])


def _clean_backward(ctx, g):
    (x,) = ctx.saved_tensors
    xf = x.float()
    if ctx.clip:
        g = torch.where((xf >= -20) & (xf <= 20), g, 0.0)
    return (g * torch.isfinite(xf)).to(x.dtype), None


_clean.register_autograd(_clean_backward, setup_context=_save_clean)


@torch.library.custom_op("g31_tbank1::iou_terms", mutates_args=())
def _iou_terms(p: Tensor, target: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    # Detached pixel labels, before the two native FP32 frame reductions.
    if p.shape != target.shape or p.shape != valid.shape or not p.device == target.device == valid.device:
        raise ValueError("IoU maps must have equal sizes and devices")
    if _cuda(p) and p.dtype == target.dtype == valid.dtype == torch.float32:
        inter, union = p.new_empty(p.shape), p.new_empty(p.shape)
        with torch.cuda.device(p.device):
            _iou_kernel[(triton.cdiv(p.numel(), 256),)](
                p.contiguous(),
                target.contiguous(),
                valid.contiguous(),
                inter,
                union,
                p.numel(),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return inter, union
    pv = p * valid
    inter = pv * target
    return inter.contiguous(), (pv + target - inter).contiguous()


@_iou_terms.register_fake
def _iou_fake(p, target, valid):
    dtype = torch.promote_types(torch.result_type(p, valid), target.dtype)
    return p.new_empty(p.shape, dtype=dtype), p.new_empty(p.shape, dtype=dtype)


@torch.library.custom_op("g31_tbank1::attention_mask", mutates_args=())
def _attention_mask(x: Tensor, valid: Tensor, scale: float, backward: bool) -> Tensor:
    if valid.shape != (x.size(0), x.size(-1)) or valid.device != x.device:
        raise ValueError("Expected one attention mask per batch row")
    if _cuda(x) and x.shape[0] <= 65535 and x.dtype == torch.float32:
        y = x.new_empty(x.shape)
        size = x.numel() // x.shape[0]
        with torch.cuda.device(x.device):
            _attention_kernel[(triton.cdiv(size, 256), x.shape[0])](
                x.contiguous(), valid.contiguous(), y, size, x.shape[-1], scale, backward, num_warps=4
            )
        return y
    return torch.where(valid[:, None, None], x * scale, 0.0 if backward else -1.0e4).contiguous()


@_attention_mask.register_fake
def _attention_fake(x, valid, scale, backward):
    return x.new_empty(x.shape)


def _save_attention(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])
    ctx.scale = inputs[2]


def _attention_backward(ctx, g):
    return _attention_mask(g, ctx.saved_tensors[0], ctx.scale, True), None, None, None


_attention_mask.register_autograd(_attention_backward, setup_context=_save_attention)


def _launch_dots(a, b):
    out = a.new_empty(a.shape[:-1])
    while a.ndim < 4:
        a, b = a.unsqueeze(0), b.unsqueeze(0)
    _dots_kernel[(out.numel(),)](a, b, out, *a.shape[1:], *a.stride(), *b.stride(), num_warps=1, enable_fp_fusion=False)
    return out


@torch.library.custom_op("g31_tbank1::dots", mutates_args=())
def _dots(a: Tensor, b: Tensor) -> Tensor:
    # Only explicit PR-2B dot products use this path. They stay FP32 in AMP.
    a, b = torch.broadcast_tensors(a, b)
    shape = a.shape[:-1]
    rows = math.prod(shape)
    if not rows:
        return a.new_empty(shape)
    if a.is_cuda:
        if _cuda(a) and a.ndim <= 4 and a.dtype == b.dtype == torch.float32 and a.device == b.device:
            with torch.cuda.device(a.device):
                return _launch_dots(a, b)
        return torch.linalg.vecdot(a, b)
    # The CPU BLAS dot and sum-of-products can straddle a decision threshold.
    x, y = a.reshape(rows, a.size(-1)), b.reshape(rows, b.size(-1))
    return torch.stack(tuple(map(torch.dot, x, y))).view(shape)


@_dots.register_fake
def _dots_fake(a, b):
    return a.new_empty(torch.broadcast_shapes(a.shape, b.shape)[:-1])


def _autocast(op, device):
    def redispatch(*args, **kwargs):
        with torch.amp.autocast(device, enabled=False):
            return op(*args, **kwargs)

    return redispatch


_amp = torch.library.Library("g31_tbank1", "FRAGMENT")
for _name in ("clean", "peak", "peak_grad", "attention_mask", "iou_terms", "refine", "spatial_peak", "dots"):
    _op = getattr(torch.ops.g31_tbank1, _name).default
    _amp.impl(_name, _autocast(_op, "cuda"), "AutocastCUDA")
    _amp.impl(_name, _autocast(_op, "cpu"), "AutocastCPU")


def _unit(x, eps=1.0e-6):
    f = _clean(x, False)
    return f / f.norm(dim=-1, keepdim=True).clamp_min(eps)


def compute_finite_spherical_margin(
    z_tok, pos_protos, pos_valid, neg_protos=None, neg_valid=None, neg_weights=None, *, tau=4.0
):
    z = _unit(z_tok)

    def match(protos, valid, w=None):
        if protos is None or valid is None or protos.shape[1] == 0:
            return z.sum(-1) * 0.0
        raw = torch.bmm(z, _unit(protos).transpose(1, 2))
        mask = valid.to(device=z.device, dtype=torch.bool)
        if w is not None:
            w = torch.nan_to_num(w.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        # Standalone calls under AMP may have low-precision bmm outputs.
        if raw.dtype != torch.float32:
            return _peak_torch(raw, mask, w)
        return _peak(raw, mask, w)

    pos = match(pos_protos, pos_valid)
    neg = match(neg_protos, neg_valid, neg_weights)
    return pos, neg, (float(tau) * (pos - neg)).clamp(-8.0, 8.0)


def _sink_attention(self, q_tok, bank_tokens, bank_roles, bank_valid):
    b, length, d = q_tok.shape
    if not bank_tokens.size(1):
        return q_tok.new_zeros((b, length, d), dtype=torch.float32)
    valid = bank_valid.to(device=q_tok.device, dtype=torch.bool)
    ddp = torch.nn.parallel.DistributedDataParallel._get_active_ddp_module()
    if ddp is not None and ddp.static_graph and self.enable_pos_bank and bank_roles.size(1) == 1 + self.num_parts:
        # Cold starts omit the carry slots. Empty views keep their role
        # parameters in the static DDP graph with exactly zero gradient.
        roles = [bank_roles, self.role_pos.float().expand(b, 0, d)]
        if self.enable_drm_bank:
            roles.append(self.role_neg.float().expand(b, 0, d))
        bank_roles = torch.cat(roles, dim=1)
    kv = torch.where(valid[..., None], bank_tokens + bank_roles, 0.0)

    def heads(t):
        return t.reshape(b, -1, self.num_heads, self.head_dim).transpose(1, 2)

    q = heads(self.read_q_proj(q_tok))
    k = F.pad(heads(self.read_k_proj(kv)), (0, 0, 0, 1))
    v = F.pad(heads(self.read_v_proj(kv)), (0, 0, 0, 1))
    mask = F.pad(valid, (0, 1), value=True)
    scores = _attention_mask(q @ k.transpose(-1, -2), mask, 1.0 / math.sqrt(self.head_dim), False)
    read = (scores.softmax(-1) @ v).transpose(1, 2).contiguous().view(b, length, d)
    return torch.where(valid.any(-1)[:, None, None], read, 0.0)


def _presence(
    self,
    *,
    taps,
    f8,
    f4,
    logits_full,
    occ_logits,
    prompt_mask,
    B,
    K,
    T,
    out_hw,
    objbank_mid_out=None,
    bank_state=None,
    valid_objects=None,
):
    x = taps[-1]
    bk, n, d = B * K, x.size(2) * x.size(3), self.hidden_dim
    with torch.amp.autocast(x.device.type, enabled=False):
        proj = self.tap_proj(_clean(x, False)).view(B, 1, T, n, d)
        proj = proj.expand(B, K, T, n, d).reshape(bk, T, n, d)
        avg, peak = proj.mean(2), _spatial_peak(proj)[0]
        occ = _clean(occ_logits.detach().reshape(bk, T, 1), True)
        mid = objbank_mid_out
        if mid is None or "reid_margin_map" not in mid:
            pooled = avg
            stats = F.pad(occ, (5, 0))
        else:
            maps = [mid[key].float().reshape(bk, T, n) for key in ("reid_margin_map", "s_pos_map", "s_neg_map")]
            weights = maps[0].softmax(-1).view(bk * T, 1, n)
            pooled = torch.bmm(weights, proj.reshape(bk * T, n, d)).view(bk, T, d)
            tops = [m.topk(min(n, 8), dim=-1).values.mean(-1, keepdim=True) for m in maps]
            stats = torch.cat(
                [*tops, mid["r_trig"].float().reshape_as(occ), mid["admit_prob"].float().reshape_as(occ), occ], -1
            )
        hidden = F.gelu(self.fc1(self.norm(torch.cat((avg, peak, pooled, stats), -1))))
        if valid_objects is not None and valid_objects.numel() == bk:
            hidden = torch.where(valid_objects.to(x.device).bool().reshape(bk, 1, 1), hidden, 0.0)
        delta = self.pres_occ_out(hidden)
        aux = self.pres_aux_head(hidden)
    return {
        "logits_full": logits_full,
        "occ_logits": occ_logits + delta.reshape_as(occ_logits).to(occ_logits.dtype),
        "delta_occ_pres": delta,
        "aux_presence_logit": aux,
        "presence_hidden": hidden,
    }


def _decoder(
    self,
    *,
    taps,
    f8,
    f4,
    logits_full,
    occ_logits,
    prompt_mask,
    B,
    K,
    T,
    out_hw,
    objbank_mid_out=None,
    bank_state=None,
    valid_objects=None,
):
    bk, d = B * K, self.comp_dim
    h, w = f4.shape[-2:]
    n, batch = h * w, bk * T
    with torch.amp.autocast(f4.device.type, enabled=False):
        fine = _clean(f4, False)
        coarse = self.s8_proj(_clean(f8, False))
        emb = self.s4_proj(fine) + 0.5 * F.interpolate(coarse, (h, w), mode="bilinear", align_corners=False)
        query = _unit(emb.permute(0, 2, 3, 1)).reshape(bk, T, n, d)
        writer = _unit(self.writer_s4_proj(fine).permute(0, 2, 3, 1)).reshape(bk, T, n, d)
        if prompt_mask is None:
            fg = ring = fine.new_zeros(bk, n)
        else:
            prompt = torch.nan_to_num(prompt_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            if prompt.shape[-2:] != (h, w):
                prompt = F.interpolate(prompt, (h, w), mode="area")
            fg = prompt.reshape(bk, n)
            ring = (F.max_pool2d(prompt, 5, 1, 2) - prompt).clamp(0.0, 1.0).reshape(bk, n)

        def prototype(weights):
            mass = weights.sum(-1, keepdim=True)
            v = mass > 0.001
            proto = _unit(torch.bmm(weights[:, None], query[:, 0]) / mass.clamp_min(1.0e-4)[..., None])
            return torch.where(v[..., None], proto, 0.0), v

        live, present = prototype(fg)
        border, border_valid = prototype(ring)
        anchor, valid = live, present
        negatives, active, strength = [border], [border_valid], [fine.new_ones(bk, 1)]
        s = bank_state
        if s is not None and s.initialized:
            if s.dec_fg_proto is not None and s.dec_fg_valid is not None:
                saved = s.dec_fg_valid.detach().to(present)
                anchor = torch.where(saved[..., None], s.dec_fg_proto.detach().to(live), live)
                valid = saved | present
            if s.dec_comp_protos is not None and s.dec_comp_valid is not None:
                negatives.append(s.dec_comp_protos.detach().to(live))
                active.append(s.dec_comp_valid.detach().to(present))
                strength.append(
                    s.dec_comp_strength.detach().to(fine.device)
                    if s.dec_comp_strength is not None
                    else torch.ones_like(active[-1])
                )
        pos, neg, margin = compute_finite_spherical_margin(
            query.reshape(bk, T * n, d),
            anchor,
            valid,
            torch.cat(negatives, 1),
            torch.cat(active, 1),
            torch.cat(strength, 1),
        )
        spatial = (batch, 1, h, w)
        a, c, m = pos.view(spatial), neg.view(spatial), margin.view(spatial) / 4.0
        p = F.interpolate(_clean(logits_full.detach(), True), (h, w), mode="area").sigmoid()
        uncertainty = 4.0 * p * (1.0 - p)
        obj = None
        if valid_objects is not None and valid_objects.numel() == bk:
            obj = valid_objects.to(fine.device).bool().reshape(B, K, 1, 1, 1)
        if K == 1:
            other = ((1.0 - p) * (4.0 * (a - 0.35)).sigmoid()).clamp(0.0, 1.0)
        else:
            per_object = p.view(B, K, T, h, w)
            if obj is not None:
                per_object = torch.where(obj, per_object, -1.0)
            top, idx = per_object.topk(2, dim=1)
            own = idx[:, :1] == torch.arange(K, device=p.device).view(1, K, 1, 1, 1)
            other = torch.where(own, top[:, 1:], top[:, :1]).clamp_min(0.0).reshape(spatial)
        wake = ((1.0 - p) * m.relu()).clamp(0.0, 2.0)
        mass = p.view(bk, T, n).sum(-1, keepdim=True).clamp_min(1.0e-4)
        pooled = torch.bmm(p.view(batch, 1, n), writer.reshape(batch, n, d))
        descriptor = _unit(pooled.view(bk, T, d) / mass)
        occ = _clean(occ_logits.detach().reshape(bk, T, 1), True).sigmoid()
        admit = self.admission_fc(
            torch.cat(
                (
                    descriptor,
                    pos.view(bk, T, n).amax(-1, keepdim=True),
                    margin.view(bk, T, n).amax(-1, keepdim=True) / 4.0,
                    occ,
                ),
                -1,
            )
        ).squeeze(-1)
        broadcast = admit.sigmoid().view(batch, 1, 1, 1).expand(spatial)
        cues = torch.cat((a, c, m, other, uncertainty, wake, broadcast), 1)
        packed = _refine(emb, writer.reshape(batch, h, w, d).permute(0, 3, 1, 2), cues)
        first = F.gelu(self.gn1(self.conv1(packed)))
        hidden = F.gelu(self.gn2(self.conv2(first)))
        if obj is not None:
            hidden = torch.where(obj.expand(B, K, T, 1, 1).reshape(batch, 1, 1, 1), hidden, 0.0)
        delta = F.interpolate(self.w_mask_out(hidden), out_hw, mode="bilinear", align_corners=False)
        summary = torch.cat((hidden.mean((-2, -1)), hidden.amax((-2, -1))), -1)
        offset = self.w_occ_out(summary).reshape_as(occ_logits)
    maps = (bk, T, h, w)
    return {
        "logits_full": logits_full + delta.to(logits_full.dtype),
        "occ_logits": occ_logits + offset.to(occ_logits.dtype),
        "comp_hidden": hidden,
        "writer_tok": writer.reshape(*maps, d),
        "writer_fg_frame": descriptor,
        "admit_logit": admit,
        "admit_prob": admit.sigmoid(),
        "s_pos_map": a.view(maps),
        "s_neg_map": c.view(maps),
        "reid_margin_map": (m * 4.0).view(maps),
        "live_prompt_proto": live,
        "live_prompt_valid": present,
        "live_part_protos": live,
        "live_part_valid": present,
    }


def _matmul_inputs(a, b):
    # PR-2B calls matmul under AMP. Cast once per batch before slicing
    # instead of scheduling two conversions for each native mm or mv.
    if torch.is_autocast_enabled(a.device.type):
        dtype = torch.get_autocast_dtype(a.device.type)
        return a.to(dtype), b.to(dtype)
    return a, b


# Carry. A 1 x N by N x D mm and a batched matmul can choose different
# reduction trees, even for the same weights. Keep each decision-sensitive
# projection in its native geometry, including the strided part columns.
def _pool(weights, features):
    bk, frames, _ = weights.shape
    weights, features = _matmul_inputs(weights, features)
    rows = []
    for t in range(frames):
        for b in range(bk):
            matrix = features if features.ndim == 2 else features[b, t]
            rows.append(weights[b, t].unsqueeze(0) @ matrix)
    return torch.cat(rows).view(frames, bk, -1).transpose(0, 1)


def _choose(valid, cost):
    # argmin breaks ties by slot order, so a hole always wins over replacement.
    return torch.where(valid, cost, -torch.inf).argmin(1)


def _slots(valid, idx, enabled):
    return enabled[:, None] & (torch.arange(valid.size(1), device=idx.device) == idx[:, None])


def _put(x, mask, values):
    return torch.where(mask[..., None], values[:, None], x)


def _fifo_indices(enabled, slots):
    # The FIFO is only read by the next chunk. Rank accepted frames after
    # the original slots and retain the final window in chronological order.
    order = torch.arange(slots + enabled.size(1), device=enabled.device)
    keep = F.pad(enabled, (slots, 0), value=True)
    return torch.where(keep, order, -1).topk(slots, dim=1).indices.flip(1)


def _fifo(x, values, indices):
    if x.ndim == 3:
        indices = indices[..., None].expand(-1, -1, x.size(-1))
    return torch.cat((x, values), 1).gather(1, indices)


def _similarity(bank, query):
    # Each PR-2B bank @ vector is a native mv, including under autocast.
    # There is one launch per matrix, independent of the number of slots.
    bank, query = _matmul_inputs(bank, query)
    return torch.stack(tuple(map(torch.mv, bank, query)))


def _valid_max(bank, valid, query):
    # PR-2B selects valid rows *before* mv. Even the matrix height can
    # affect rounding. Pack in slot order and compute the possible prefix
    # products with static shapes, then select the live length on device.
    bk, slots, d = bank.shape
    frames = query.size(1)
    order = valid.int().argsort(dim=1, descending=True, stable=True)
    packed = bank.gather(1, order[..., None].expand(-1, -1, d))
    packed, query = _matmul_inputs(packed, query)
    products = []
    for matrix, vectors in zip(packed, query, strict=True):
        prefixes = [matrix[:i] for i in range(1, slots + 1)]
        for vector in vectors:
            products.extend(torch.mv(prefix, vector) for prefix in prefixes)
    scores = torch.cat(products).view(bk, frames, -1)
    count = valid.sum(1, keepdim=True)
    col = torch.arange(slots, device=bank.device)
    # The prefix of length m starts at triangular number m*(m-1)/2.
    idx = ((count * (count - 1)) >> 1) + col
    active = scores.gather(2, idx[:, None].expand(-1, frames, -1))
    return active.float().masked_fill((col >= count)[:, None], -torch.inf).amax(-1)


def _anchors(s, candidates):
    prompt = _dots(candidates, s.prompt_proto).masked_fill(~s.prompt_valid, -torch.inf)
    if not s.part_valid.size(1):
        return prompt.double()
    part = _valid_max(s.immutable_part_protos, s.part_valid, candidates)
    return torch.maximum(prompt, part).double()


def _long_write(s, candidate, quality, eligible, gap, diagonal):
    valid = s.long_valid
    last = s.long_step.masked_fill(~valid, torch.iinfo(torch.int64).min).amax(1)
    spaced = ~valid.any(1) | (s.global_frame_step - last >= gap)
    sim = _valid_max(s.long_protos, valid, candidate[:, None])[:, 0]
    novelty = torch.where(valid.any(1), 1.0 - sim.double(), 1.0)
    gram = torch.stack([bank @ bank.T for bank in s.long_protos]).clamp(-1.0, 1.0)
    diversity = (1.0 - gram.masked_fill(diagonal, -1.0).amax(-1)).clamp_min(0.05)
    utility = s.long_qual * diversity
    better = ~valid.all(1) | (quality * novelty.clamp_min(0.05) > utility.amin(1))
    write = _slots(valid, _choose(valid, utility), eligible & spaced & (novelty >= 0.06) & better)
    s.long_protos = _put(s.long_protos, write, candidate)
    s.long_step = torch.where(write, s.global_frame_step[:, None], s.long_step)
    s.long_qual = torch.where(write, quality.float()[:, None], s.long_qual)
    s.long_valid = valid | write


def _clear_pending(s, clear):
    s.prov_neg_valid = s.prov_neg_valid & ~clear
    s.prov_neg_count = s.prov_neg_count.masked_fill(clear, 0)
    s.prov_neg_protos = s.prov_neg_protos.masked_fill(clear[..., None], 0.0)


def _launch_drm(s, pos, cancel, threshold, decay, ttl, neg, center, mine, min_obs):
    bank, queue = s.drm_protos, s.prov_neg_protos
    # Compute both queries against the original banks. The kernel masks
    # evictions before using the negative similarities.
    d_mat, p_mat = _matmul_inputs(bank, queue)
    fg, bg = _matmul_inputs(pos, neg)
    cancel_d = cancel[:, None] & (_similarity(d_mat, fg) >= threshold)
    cancel_p = cancel[:, None] & (_similarity(p_mat, fg) >= threshold)
    score_d = _similarity(d_mat, bg)
    score_p = _similarity(p_mat, bg)
    dist = (s.prov_neg_centroid - center[:, None]).norm(dim=-1)
    match = (score_p >= 0.76) & (dist <= 0.60)
    blend_d = _unit(0.8 * bank + 0.2 * neg[:, None])
    blend_p = _unit(0.65 * queue + 0.35 * neg[:, None])
    _drm_kernel[(bank.size(0),)](
        bank,
        s.drm_valid,
        s.drm_strength,
        s.drm_age,
        queue,
        s.prov_neg_valid,
        s.prov_neg_count,
        s.prov_neg_age,
        s.prov_neg_centroid,
        cancel_d,
        cancel_p,
        score_d.float(),
        score_p.float(),
        match,
        mine.contiguous(),
        neg.contiguous(),
        center.float().contiguous(),
        blend_d,
        blend_p,
        bank.size(1),
        queue.size(1),
        bank.size(2),
        float(decay),
        ttl,
        min_obs,
        num_warps=1,
        enable_fp_fusion=False,
    )


def _negative_step(s, pos, cancel, threshold, decay, ttl, neg, center, mine, min_obs):
    if (
        _cuda(s.drm_protos)
        and _cuda(s.prov_neg_protos)
        and s.drm_valid.size(1) <= 8
        and s.prov_neg_valid.size(1) <= 8
        and s.drm_protos.shape[:2] == s.drm_valid.shape == s.drm_age.shape == s.drm_strength.shape
        and s.prov_neg_protos.shape[:2] == s.prov_neg_valid.shape == s.prov_neg_age.shape == s.prov_neg_count.shape
        and s.prov_neg_centroid.shape == (*s.prov_neg_valid.shape, 2)
        and all(
            x.is_contiguous() and x.device == pos.device
            for x in (
                s.drm_protos,
                s.drm_valid,
                s.drm_strength,
                s.drm_age,
                s.prov_neg_protos,
                s.prov_neg_valid,
                s.prov_neg_count,
                s.prov_neg_age,
                s.prov_neg_centroid,
            )
        )
    ):
        with torch.cuda.device(pos.device):
            _launch_drm(s, pos, cancel, threshold, decay, ttl, neg, center, mine, min_obs)
        return
    # Expiry and reacquisition precede both reinforcement and promotion.
    if s.drm_valid.size(1):
        live = s.drm_valid
        strength = torch.where(live.any(1, keepdim=True), s.drm_strength * decay, s.drm_strength)
        s.drm_age = s.drm_age + live.int()
        purge = live & ((strength < 0.15) | (cancel[:, None] & (_similarity(s.drm_protos, pos) >= threshold)))
        live = live & ~purge
        bank = s.drm_protos.masked_fill(purge[..., None], 0.0)
        s.drm_strength = strength.masked_fill(purge, 0.0)
        s.drm_valid, s.drm_protos = live, bank

    if not s.prov_neg_valid.size(1):
        return
    pending = s.prov_neg_valid
    s.prov_neg_age = s.prov_neg_age + pending.int()
    collide = cancel[:, None] & (_similarity(s.prov_neg_protos, pos) >= threshold)
    _clear_pending(s, pending & ((s.prov_neg_age > ttl) | collide))

    if s.drm_valid.size(1):
        score = _similarity(bank, neg).float().masked_fill(~live, -2.0)
        best, idx = score.max(1)
        reinforce = mine & (best.double() >= 0.84)
        hit = _slots(live, idx, reinforce)
        s.drm_protos = torch.where(hit[..., None], _unit(0.8 * bank + 0.2 * neg[:, None]), bank)
        s.drm_strength = torch.where(hit, (s.drm_strength + 0.25).clamp_max(1.0), s.drm_strength)
        s.drm_age = s.drm_age.masked_fill(hit, 0)
        mine = mine & ~reinforce

    pending = s.prov_neg_valid
    score = _similarity(s.prov_neg_protos, neg)
    dist = (s.prov_neg_centroid - center[:, None]).norm(dim=-1)
    match = pending & (score >= 0.76) & (dist <= 0.60)
    found = match.any(1)
    idx = torch.where(found, score.masked_fill(~match, -2.0).argmax(1), _choose(pending, -s.prov_neg_age.float()))
    touched = _slots(pending, idx, mine)
    blend = _unit(0.65 * s.prov_neg_protos + 0.35 * neg[:, None])
    target = torch.where(found[:, None, None], blend, neg[:, None])
    loc = torch.where(found[:, None, None], 0.5 * s.prov_neg_centroid + 0.5 * center[:, None], center[:, None])
    count = torch.where(found[:, None], s.prov_neg_count + 1, 1)
    s.prov_neg_protos = torch.where(touched[..., None], target, s.prov_neg_protos)
    s.prov_neg_centroid = torch.where(touched[..., None], loc, s.prov_neg_centroid)
    s.prov_neg_valid = pending | touched
    s.prov_neg_age = s.prov_neg_age.masked_fill(touched, 0)
    s.prov_neg_count = torch.where(touched, count, s.prov_neg_count)

    if s.drm_valid.size(1):
        promote = touched & found[:, None] & (count >= min_obs)
        dst = _slots(live, _choose(live, s.drm_strength), promote.any(1))
        value = blend.gather(1, idx[:, None, None].expand(-1, 1, blend.size(-1)))[:, 0]
        s.drm_protos = _put(s.drm_protos, dst, value)
        s.drm_strength = s.drm_strength.masked_fill(dst, 1.0)
        s.drm_age = s.drm_age.masked_fill(dst, 0)
        s.drm_valid = live | dst
        _clear_pending(s, promote)


def _decoder_write(s, p, z, score, decay, cap):
    if s.dec_comp_valid is None or s.dec_comp_strength is None:
        return
    w = (1.0 - p) * (score > 0.35)
    mass = w.sum(-1)
    pooled = _pool(w, z)
    cand = _unit((pooled.float() / mass[..., None]).to(pooled.dtype))
    if s.dec_fg_valid is not None and s.dec_fg_proto is not None:
        sim = _dots(cand, s.dec_fg_proto)
        keep = s.dec_fg_valid & (mass.double() > 0.01) & ~(sim.double() > cap)
    else:
        keep = torch.zeros_like(mass, dtype=torch.bool)
    bank = s.dec_comp_protos
    if (
        bank is not None
        and _cuda(bank)
        and _cuda(cand)
        and bank.size(1) <= 8
        and bank.size(2) <= 64
        and bank.shape[:2] == s.dec_comp_valid.shape == s.dec_comp_strength.shape
        and bank.size(2) == cand.size(2)
        and bank.size(0) == cand.size(0)
        and bank.device == cand.device == s.dec_comp_valid.device == s.dec_comp_strength.device
        and bank.is_contiguous()
        and s.dec_comp_strength.is_contiguous()
        and s.dec_comp_valid.is_contiguous()
    ):
        with torch.cuda.device(bank.device):
            _decoder_kernel[(bank.size(0),)](
                bank,
                s.dec_comp_strength,
                s.dec_comp_valid,
                cand.contiguous(),
                keep.contiguous(),
                p.size(1),
                bank.size(1),
                bank.size(2),
                float(decay),
                num_warps=1,
                enable_fp_fusion=False,
            )
        return
    for t in range(p.size(1)):
        strength = s.dec_comp_strength * decay
        valid = s.dec_comp_valid & (strength >= 0.15)
        if valid.size(1) and s.dec_comp_protos is not None:
            write = _slots(valid, _choose(valid, strength), keep[:, t])
            s.dec_comp_protos = _put(s.dec_comp_protos, write, cand[:, t])
            strength = strength.masked_fill(write, 1.0)
            valid = valid | write
        s.dec_comp_valid, s.dec_comp_strength = valid, strength


def _parts_write(s, p, z, quality, rate):
    bk, frames, _ = p.shape
    parts = s.part_valid.size(1)
    if not parts:
        return
    rows, masses = [], []
    for t in range(frames):
        for b in range(bk):
            matrix = z[b, t]
            affinity = (6.0 * (matrix @ s.immutable_part_protos[b].T)).softmax(-1)
            weights = p[b, t, :, None] * affinity
            masses.append(weights.sum(0))
            for part in range(parts):
                rows.append(weights[:, part].unsqueeze(0) @ matrix)
    cand = _unit(torch.cat(rows).view(frames, bk, parts, -1)).transpose(0, 1)
    mass = torch.stack(masses).view(frames, bk, parts).transpose(0, 1)
    sim = _dots(cand, s.immutable_part_protos[:, None])
    frame = (quality >= 0.70) & (p.sum(-1) > 0.25)
    accept = frame[..., None] & s.part_valid[:, None] & (mass.double() > 0.05) & (sim.double() >= 0.70)
    for t in range(p.size(1)):
        alpha = rate * quality[:, t, None, None]
        new = _unit((1.0 - alpha).float() * s.slow_part_protos + alpha.float() * cand[:, t])
        s.slow_part_protos = torch.where(accept[:, t, :, None], new, s.slow_part_protos)


def _mid_write(s, p, z, score, occ, quality, h, w, ttl, decay, cap, threshold, gap, min_obs):
    drm = s.mode in ("pos_provisional_drm", "pos_drm_presence")
    enough = p.sum(-1).double() > 0.001
    # Both foreground and background projections reuse the same writer cast.
    fg, z = _matmul_inputs(p, z)
    pos = _unit(_pool(fg, z)).masked_fill(~enough[..., None], 0.0)
    anchor = _anchors(s, pos)
    admit = enough & (occ >= 0.48) & (quality >= 0.42) & (anchor >= 0.30)
    reentry = enough & (occ >= 0.28) & (occ < 0.48) & (anchor >= 0.35)
    confident = enough & (occ >= 0.55) & (anchor >= 0.45)
    long_ok = admit & (occ >= 0.58) & (quality >= 0.50) & (anchor >= 0.42)
    diag = torch.eye(s.long_valid.size(1), device=p.device, dtype=torch.bool)
    if drm:
        weights = (1.0 - p) * (score > 0.30) * score.relu()
        mass = weights.sum(-1)
        neg = _unit(_pool(weights, z))
        y = torch.linspace(-1.0, 1.0, h, device=p.device, dtype=torch.float32)
        x = torch.linspace(-1.0, 1.0, w, device=p.device, dtype=torch.float32)
        coords = torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).reshape(-1, 2)
        center = _pool(weights, coords)
        center = (center.float() / mass[..., None]).to(center.dtype)
        safe = (s.prompt_valid | s.part_valid.any(1, keepdim=True)) & (_anchors(s, neg) <= cap)
        mine = (mass.double() > 0.01) & safe & ~(confident & (_dots(neg, pos).double() >= threshold))

    frames = torch.arange(1, p.size(1) + 1, device=p.device)
    steps = s.global_frame_step[:, None] + frames
    last = torch.where(admit, frames, 0).amax(1).int()
    s.occ_streak = torch.where(last > 0, -last, s.occ_streak) + p.size(1)
    if s.recent_valid.size(1):
        idx = _fifo_indices(admit, s.recent_valid.size(1))
        s.recent_protos = _fifo(s.recent_protos, pos, idx)
        s.recent_qual = _fifo(s.recent_qual, quality.float(), idx)
        s.recent_step = _fifo(s.recent_step, steps, idx)
        s.recent_valid = _fifo(s.recent_valid, admit, idx)
    idx = _fifo_indices(reentry, s.prov_pos_valid.size(1))
    s.prov_pos_protos = _fifo(s.prov_pos_protos, pos, idx)
    s.prov_pos_valid = _fifo(s.prov_pos_valid, reentry, idx)

    # These banks are read again within the suffix and must advance serially.
    for t in range(p.size(1)):
        s.global_frame_step = steps[:, t]
        accept, c = admit[:, t], pos[:, t]
        if s.long_valid.size(1):
            _long_write(s, c, quality[:, t], long_ok[:, t], gap, diag)
        if drm:
            _negative_step(
                s, c, accept & confident[:, t], threshold, decay, ttl, neg[:, t], center[:, t], mine[:, t], min_obs
            )
    s.global_frame_step = steps[:, -1].contiguous()


@torch.compiler.disable
def _replay_active():
    from second_opt.vos import graft_harness as harness

    return harness.is_checkpoint_or_aux_replay_active()


def update_object_bank_post_chunk(**kwargs):
    # Autograd task state can change between invocations of the same graph.
    # Sample it eagerly and let Dynamo guard the writer on the resulting bool.
    return _update_object_bank_post_chunk(replay=_replay_active(), **kwargs)


@torch.no_grad()
def _update_object_bank_post_chunk(
    *,
    replay: bool,
    mode,
    incoming_state,
    mid_out,
    dec_out,
    mask_logits,
    occ_logits,
    pred_iou=None,
    d_bank=128,
    num_parts=4,
    recent_slots=6,
    long_slots=8,
    prov_neg_slots=6,
    drm_slots=8,
    part_ema_rate=0.03,
    min_confirm_obs=2,
    prov_neg_ttl=12,
    max_anchor_sim_cap=0.80,
    cancel_reacq_sim=0.72,
    drm_decay=0.96,
    min_long_gap=4,
    objbank_update_last_n=None,
):
    from second_opt.vos import graft_harness as harness
    from second_opt.vos import object_bank_v1 as bank

    mode = bank.normalize_objbank_mode(mode)
    if mode == "none" or replay:
        return harness.clone_detached_tree(incoming_state)
    if mask_logits.ndim != 5:
        raise ValueError(f"Expected 5D mask_logits, got {mask_logits.shape}")
    b, frames, k, height, width = mask_logits.shape
    bk = b * k
    n = frames - 1 if objbank_update_last_n is None else objbank_update_last_n
    if not isinstance(n, int) or not 0 <= n < frames:
        raise ValueError(f"objbank_update_last_n={n} must exclude prompt slot zero (T={frames})")
    s = incoming_state
    if s is not None and (s.mode != mode or s.prompt_proto.size(0) != bk):
        raise ValueError("Object-bank mode or batch geometry changed within episode")
    if s is None or not s.initialized:
        s = bank.make_empty_object_bank_state(
            bk,
            mode=mode,
            device=mask_logits.device,
            d_bank=d_bank,
            num_parts=num_parts,
            recent_slots=recent_slots,
            long_slots=long_slots,
            prov_neg_slots=prov_neg_slots,
            drm_slots=drm_slots,
        )
    else:
        s = harness.clone_detached_tree(s)
    decoder = mode == "decoder_compic2"
    out = dec_out if decoder else mid_out
    if out is None or (decoder and "writer_tok" not in out):
        return s
    if decoder:
        if s.dec_fg_valid is not None and s.dec_fg_proto is not None:
            s.dec_fg_proto = torch.where(
                s.dec_fg_valid[..., None], s.dec_fg_proto, out["live_prompt_proto"].detach().float()
            )
            s.dec_fg_valid = s.dec_fg_valid | out["live_prompt_valid"].detach().bool()
    else:
        saved = s.prompt_valid[..., None]
        parts = out["live_part_protos"].detach().float()
        s.prompt_proto = torch.where(saved, s.prompt_proto, out["live_prompt_proto"].detach().float())
        s.immutable_part_protos = torch.where(saved, s.immutable_part_protos, parts)
        s.slow_part_protos = torch.where(saved, s.slow_part_protos, parts)
        s.part_valid = torch.where(s.prompt_valid, s.part_valid, out["live_part_valid"].detach().bool())
        s.prompt_valid = s.prompt_valid | out["live_prompt_valid"].detach().bool()
    parts_only = mode == "prompt_parts"
    if decoder or parts_only:
        s.global_frame_step = s.global_frame_step + n
    if n == 0 or (parts_only and part_ema_rate <= 0):
        return s
    z = out["z_enc" if parts_only else "writer_tok"].detach()[:, -n:].float()
    h, w, d = z.shape[2:]
    z = z.reshape(bk, n, h * w, d)
    mask = mask_logits.detach()[:, -n:].float().transpose(1, 2).reshape(bk, n, height, width)
    p = F.interpolate(mask.sigmoid().reshape(bk * n, 1, height, width), (h, w), mode="area").view(bk, n, -1)
    if not parts_only:
        score = out["s_pos_map"].detach()[:, -n:].float().reshape(bk, n, h * w)
    if decoder:
        _decoder_write(s, p, z, score, drm_decay, max_anchor_sim_cap)
        return s

    def frames_bkt(x):
        x = x.detach()
        if x.ndim == 3 and x.shape[1:] == (frames, k):
            x = x.transpose(1, 2)
        return x.float().reshape(bk, frames)[:, -n:]

    # Host scalar arithmetic in PR-2B uses double precision at these thresholds.
    occ = _clean(frames_bkt(occ_logits), True).sigmoid().double()
    iou = occ if pred_iou is None else frames_bkt(pred_iou).clamp(0.0, 1.0).double()
    if parts_only:
        _parts_write(s, p, z, 0.5 * occ + 0.5 * iou, part_ema_rate)
    else:
        quality = 0.4 * occ + 0.35 * iou + 0.25 * out["admit_prob"].detach()[:, -n:].float().double()
        _mid_write(
            s,
            p,
            z,
            score,
            occ,
            quality,
            h,
            w,
            prov_neg_ttl,
            drm_decay,
            max_anchor_sim_cap,
            cancel_reacq_sim,
            min_long_gap,
            min_confirm_obs,
        )
    return s


def _writer_losses(src, gt, valid, visible, usable, distractor):
    bk, t, height, width = gt.shape
    tokens = src["writer_tok"]
    h, w, d = tokens.shape[2:]
    writer = _unit(tokens).reshape(bk * t, h * w, d)

    def area(x):
        return F.interpolate(x.reshape(bk * t, 1, height, width), (h, w), mode="area").reshape(bk, t, h * w)

    def project(weights):
        mass = weights.sum(-1, keepdim=True)
        avg = torch.bmm(weights.reshape(bk * t, 1, h * w), writer).reshape(bk, t, d)
        return _unit(avg / mass.clamp_min(1.0e-4)), mass.squeeze(-1) > 0.001

    low, support = area(gt), area(valid)
    fg, present = project(low * support)
    pv = src["live_prompt_valid"].to(device=gt.device, dtype=torch.bool)
    anchors, valid_anchors = _unit(src["live_prompt_proto"]), pv
    if isinstance(src.get("live_part_protos"), Tensor) and isinstance(src.get("live_part_valid"), Tensor):
        anchors = torch.cat((anchors, _unit(src["live_part_protos"])), 1)
        valid_anchors = torch.cat((pv, src["live_part_valid"].to(pv)), 1)
    pos = compute_finite_spherical_margin(fg, anchors, valid_anchors, tau=1.0)[0]
    active = visible & present & pv
    if t > 1:
        active = active & (torch.arange(t, device=gt.device) > 0)
    contrast = ((1.0 - pos) * active.float()).sum() / active.float().sum().clamp_min(1.0)
    background = (1.0 - low).clamp(0.0, 1.0) * support
    if distractor is not None:
        dm = area(distractor * valid)
        background = torch.where(dm.sum(-1, keepdim=True) > 0.001, dm, background)
    bg, has_bg = project(background)
    neg = compute_finite_spherical_margin(bg, anchors, valid_anchors, tau=1.0)[0]
    allowed = usable & has_bg & pv
    pair, absent = (active & allowed).float(), (~visible & allowed).float()
    num = (F.relu(0.35 - (pos - neg)) * pair).sum() + 0.5 * (F.relu(neg - 0.15) * absent).sum()
    return contrast, num / (pair.sum() + 0.5 * absent.sum()).clamp_min(1.0)


def compute_objbank_writer_aux_loss(
    objbank_aux,
    *,
    mask_logits,
    target_masks,
    distractor_mask=None,
    valid_frame_mask=None,
    supervise_frame_mask=None,
    ignore_pixel_mask=None,
    unknown_void_frames=None,
    valid_objects=None,
    contrastive_weight=0.40,
    margin_weight=0.35,
    admission_weight=0.25,
    presence_weight=0.30,
):
    device = mask_logits.device
    zero = mask_logits.new_zeros((), dtype=torch.float32)
    contrast = margin = admission = presence = zero
    if objbank_aux:
        if mask_logits.ndim != 5:
            raise ValueError(f"Expected 5D mask_logits, got {mask_logits.shape}")
        b, t, k, h, w = mask_logits.shape
        bk = b * k

        def pixels(x):
            return x.expand(b, t, k, h, w).transpose(1, 2).contiguous().view(bk, t, h, w)

        def counts(x):
            return x.flatten(2).sum(-1)

        with torch.amp.autocast(device.type, enabled=False):
            target = target_masks.float()
            if target.ndim == 5 and target.size(2) == k:
                target = pixels(target)
            else:
                target = target.reshape(bk, t, h, w)
            gt = (target > 0.5).float()
            frames = torch.ones((b, t), device=device, dtype=torch.bool)
            for flag in (valid_frame_mask, supervise_frame_mask):
                if flag is not None:
                    frames = frames & flag.to(frames)
            if unknown_void_frames is not None:
                frames = frames & ~unknown_void_frames.to(frames)
            usable = frames[:, None].expand(b, k, t).reshape(bk, t)
            if valid_objects is not None and valid_objects.numel() == bk:
                usable = usable & valid_objects.reshape(bk, 1).to(frames)
            if ignore_pixel_mask is None:
                valid = torch.ones_like(gt)
            else:
                valid = (~pixels(ignore_pixel_mask.bool())).float()
                gt = gt * valid
            has_valid_pix = counts(valid) > 0
            usable = usable & has_valid_pix
            visible = usable & (counts(gt) > 0.5)
            dec = objbank_aux.get("dec") or {}
            src = objbank_aux.get("mid") or dec
            writer_keys = ("writer_tok", "live_prompt_proto", "live_prompt_valid")
            if h and w and all(isinstance(src.get(key), Tensor) for key in writer_keys):
                dm = None if distractor_mask is None else pixels(distractor_mask.float())
                contrast, margin = _writer_losses(src, gt, valid, visible, usable, dm)

            def reduce_frames(values):
                return (values * usable.float()).sum() / usable.float().sum().clamp_min(1.0)

            if isinstance(src.get("admit_logit"), Tensor):
                pred = pixels(_clean(mask_logits.detach(), True).sigmoid())
                inter, union = _iou_terms(pred, gt, valid)
                iou = torch.where(visible, counts(inter) / counts(union).clamp_min(1.0e-4), 0.0).clamp(0.0, 1.0)
                logits = src["admit_logit"].float().reshape(bk, t)
                admission = reduce_frames(F.smooth_l1_loss(logits.sigmoid(), iou, beta=0.1, reduction="none"))
            if isinstance(dec.get("aux_presence_logit"), Tensor):
                logits = dec["aux_presence_logit"].float().reshape(bk, t)
                presence = reduce_frames(F.binary_cross_entropy_with_logits(logits, visible.float(), reduction="none"))
    total = (
        contrastive_weight * contrast
        + margin_weight * margin
        + admission_weight * admission
        + presence_weight * presence
    )
    return total, {
        "loss_contrastive": contrast.detach(),
        "loss_margin": margin.detach(),
        "loss_admission": admission.detach(),
        "loss_presence": presence.detach(),
    }


_lock = threading.RLock()
_patches = []


def g31_pr2b_status():
    with _lock:
        return {
            "installed": bool(_patches),
            "triton": triton is not None,
            "patches": [f"{owner.__name__}.{key}" for owner, key, _, _ in _patches],
            "active": bool(_patches) and all(getattr(o, k) is new for o, k, _, new in _patches),
        }


def install_g31_pr2b_tbank1_fastpath(model=None):
    """Process-wide hooks include already constructed models.

    The midpoint branch resolves normalization, margin and attention at call
    time. Installing on a model never replaces parameters or changes its state dict.
    """
    from second_opt.vos import object_bank_v1 as bank

    with _lock:
        if _patches:
            return g31_pr2b_status()
        changes = [
            (bank, "update_object_bank_post_chunk", update_object_bank_post_chunk),
            (bank, "compute_finite_spherical_margin", compute_finite_spherical_margin),
            (bank, "compute_objbank_writer_aux_loss", compute_objbank_writer_aux_loss),
            (bank, "_safe_l2_norm_fp32", _unit),
            (bank.RevisedTBank1MidBranch, "_safe_sink_cross_attention", _sink_attention),
            (bank.DecoupledPresenceHead, "forward", _presence),
            (bank.DecoderCompIC2Branch, "forward", _decoder),
        ]
        try:
            for owner, key, new in changes:
                _patches.append((owner, key, getattr(owner, key), new))
                setattr(owner, key, new)
        except BaseException:
            uninstall_g31_pr2b_tbank1_fastpath()
            raise
        return g31_pr2b_status()


def uninstall_g31_pr2b_tbank1_fastpath():
    with _lock:
        while _patches:
            owner, key, old, new = _patches.pop()
            if getattr(owner, key, None) is new:
                setattr(owner, key, old)
        return g31_pr2b_status()


_ARMS = ("a1b_pos_bank", "a1d_pos_drm_presence", "a2_decoder_compic2")


def _bench_worker(args):
    spec = importlib.util.spec_from_file_location("phase_one_pr2b", args.harness)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    harness.ITERS, harness.WARMUP = args.iters, args.warmup
    harness.PROFILE_ARM = None  # compare timings without an extra Kineto step
    if args.fast:
        install_g31_pr2b_tbank1_fastpath()
    try:
        result = harness.run_arm(args.worker, False)
        print("G31_RESULT " + json.dumps(result), flush=True)
    finally:
        if args.fast:
            uninstall_g31_pr2b_tbank1_fastpath()


def _bench(args):
    if not args.harness.is_file():
        raise SystemExit("Pass --harness /path/to/Phase1/profile_pr2b.py")
    if not torch.cuda.is_available():
        raise SystemExit("The paired Phase 1 benchmark requires CUDA.")
    for arm in _ARMS:
        pair = {}
        for name in ("upstream", "g31"):
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                arm,
                "--harness",
                str(args.harness.resolve()),
                "--iters",
                str(args.iters),
                "--warmup",
                str(args.warmup),
            ]
            if name == "g31":
                cmd.append("--fast")
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
                for line in proc.stdout:
                    if line.startswith("G31_RESULT "):
                        pair[name] = json.loads(line.split(" ", 1)[1])
                    else:
                        print(line, end="", file=sys.stderr, flush=True)
                if proc.wait() or name not in pair:
                    raise RuntimeError(f"{arm} {name} benchmark failed")
        speedup = pair["upstream"]["ms_per_step"] / pair["g31"]["ms_per_step"]
        print(json.dumps(dict(arm=arm, speedup=speedup, **pair)), flush=True)


def audit_sm103a():
    """Offline audit of Triton specializations. No CUDA context required."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if __package__:
        from .ptx_barrier_scan import ptxas_stats, scan
    else:
        from ptx_barrier_scan import ptxas_stats, scan

    rows = []

    def check(fn, signature, warps=4, **constants):
        for aligned in (False, True):
            assemble(fn, signature, warps, aligned, constants)

    def assemble(fn, signature, warps, aligned, constants):
        types = dict(zip(fn.arg_names, signature.split() + ["constexpr"] * len(constants), strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(types.values()) if aligned and t.startswith("*")}
        src = ASTSource(fn, signature=types, constexprs=constants, attrs=attrs)
        no_fusion = (_iou_kernel, _refine_kernel, _dots_kernel, _drm_kernel, _decoder_kernel)
        compiled = triton.compile(
            src,
            target=GPUTarget("cuda", 103, 32),
            options={"num_warps": warps, "enable_fp_fusion": fn not in no_fusion},
        )
        ptx = compiled.asm["ptx"]
        forbidden = r"\b(?:atom\.|red\.|(?:div|rem)\.[us]64\b)|@!?%p\d+\s+(?:bar|barrier)\."
        if ".target sm_103a" not in ptx or scan(ptx) or re.search(forbidden, ptx):
            raise RuntimeError(f"PTX gate failed for {fn.__name__} {constants}")
        flags = (("-O3",), ("-O3", "-lineinfo", "--regAllocOptLevel=2"), ("-O3", "--register-usage-level=2"))
        regs, stack, stores, loads = ptxas_stats(ptx, flag_sets=flags)
        if not regs or any((stack, stores, loads)):
            raise RuntimeError(f"{fn.__name__} failed assembly gate {regs, stack, stores, loads}")
        rows.append(
            dict(
                kernel=fn.__name__,
                signature=signature,
                aligned=aligned,
                **constants,
                registers=regs,
                stack=stack,
                spill_stores=stores,
                spill_loads=loads,
            )
        )

    for backward in (False, True):
        for weighted in (False, True):
            for width in (16, 32, 64):
                check(
                    _peak_kernel,
                    "*fp32 *i1 *fp32 *fp32 *fp32 *fp32 i32 i32",
                    1,
                    WEIGHTED=weighted,
                    BACKWARD=backward,
                    WIDTH=width,
                )
        check(_attention_kernel, "*fp32 *i1 *fp32 i32 i32 fp32", BACKWARD=backward)
    for dtype in ("fp32", "bf16", "fp16"):
        for clip in (False, True):
            check(_clean_kernel, f"*{dtype} *fp32 i32", CLIP=clip)
    check(_decoder_kernel, "*fp32 *fp32 *i1 *fp32 *i1 i32 i32 i32 fp32", 1)
    check(
        _drm_kernel,
        "*fp32 *i1 *fp32 *i32 *fp32 *i1 *i32 *i32 *fp32 "
        "*i1 *i1 *fp32 *fp32 *i1 *i1 *fp32 *fp32 *fp32 *fp32 i32 i32 i32 fp32 i32 i32",
        1,
    )
    check(_dots_kernel, "*fp32 *fp32 *fp32" + " i32" * 11, 1)
    check(_iou_kernel, "*fp32 *fp32 *fp32 *fp32 *fp32 i32")
    check(_refine_kernel, "*fp32 *fp32 *fp32 *fp32 i32 i32 i32 i32 i32 i32 i32")
    check(_spatial_peak_kernel, "*fp32 *fp32 *i32 i32 i32")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--harness", type=Path, default=Path(__file__).resolve().parents[3] / "cache/tmp_g31_tbank1/profile_pr2b.py"
    )
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.iters <= 0 or args.warmup < 0:
        parser.error("need positive --iters and nonnegative --warmup")
    if args.worker:
        _bench_worker(args)
    elif args.audit:
        print(json.dumps(audit_sm103a(), indent=2))
    else:
        _bench(args)


if __name__ == "__main__":
    main()
