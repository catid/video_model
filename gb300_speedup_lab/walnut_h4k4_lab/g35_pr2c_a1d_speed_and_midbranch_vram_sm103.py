"""G35 PR-2D A1d speed and midbranch VRAM, v2 (also supports PR-2C).

Install after the Walnut fast stack, before DDP and regional compile. An
existing G32 v4 installation is borrowed. Uninstall in reverse order.
Only the eager, detached suffix writer changes carry. The checkpointed
regions read the incoming state and have no writer side effects.

Use --audit for CPU-only sm_103a assembly. --bench runs each comparison
in fresh processes on the v270 1024x16 sequential carry workload.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2d_src/src"
_WAVE = "G35-PR2D-A1d-Speed-VRAM"
_VERSION = "v2"

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if __name__ == "__main__" and importlib.util.find_spec("second_opt") is None:
    sys.path.append(str(_SRC))

from gb300_speedup_lab.walnut_h4k4_lab import (
    g32_pr2b_tbank1_amp_vram_and_stack_sm103 as g32,
)

triton = g32.triton
bank = g32._bank
_original_step = g32._negative_step_pr2c
_original_writer = g32._update_object_bank_post_chunk
_PR2D = False
if g32._PR2C:
    from second_opt.vos import attention_3d

    _PR2D = hasattr(attention_3d.FlashAttention3D, "_frame_causal_mask")
    if not _PR2D:
        _SRC = _ROOT / "cache/walnut_pr2c_src/src"

_FIELDS = (
    "drm_protos",
    "drm_valid",
    "drm_strength",
    "drm_age",
    "prov_neg_protos",
    "prov_neg_valid",
    "prov_neg_count",
    "prov_neg_age",
    "prov_neg_centroid",
)
_FLOAT = torch.float32
_BOOL = torch.bool
_INT = torch.int32

if triton is not None:
    import triton.language as tl

    from gb300_speedup_lab.walnut_h4k4_lab.g31_pr2b_tbank1_sm103 import (
        _first_min,
        _propagating_max,
    )

    @triton.jit
    def _queue_kernel(
        Bank,
        Live,
        Strength,
        Age,
        Queue,
        Pending,
        Count,
        Wait,
        Loc,
        Pos,
        Cancel,
        Neg,
        Center,
        Mine,
        Anchors,
        Valid,
        OB,
        OL,
        OS,
        OA,
        OQ,
        OP,
        OC,
        OW,
        OLoc,
        M,
        P,
        D,
        A,
        Threshold,
        Decay,
        TTL,
        MinObs,
        Cap,
    ):
        # One CTA per object. All reads come from the previous frame.
        # A single selected blend serves either reinforcement or promotion.
        b = tl.program_id(0)
        i = tl.arange(0, 8)
        j = tl.arange(0, 128)
        dm, pm = i < M, i < P
        di, pi = b * M + i, b * P + i
        db = di[:, None] * D + j[None, :]
        pq = pi[:, None] * D + j[None, :]
        md = dm[:, None] & (j < D)[None, :]
        mp = pm[:, None] & (j < D)[None, :]
        pos = tl.load(Pos + b * D + j, j < D, 0.0)
        neg = tl.load(Neg + b * D + j, j < D, 0.0)
        cancel = tl.load(Cancel + b).to(tl.int1)
        mine = tl.load(Mine + b).to(tl.int1)
        live = tl.load(Live + di, dm, 0).to(tl.int1)
        strength = tl.load(Strength + di, dm, 0.0)
        strength = tl.where(tl.max(live.to(tl.int32), 0) != 0, strength * Decay, strength)
        age = tl.load(Age + di, dm, 0) + live.to(tl.int32)
        d = tl.load(Bank + db, md, 0.0)
        collision = tl.sum(d * pos[None, :], 1) >= Threshold
        purge = live & ((strength < 0.15) | (cancel & collision))
        live = live & ~purge
        strength = tl.where(purge, 0.0, strength)
        scores = tl.where(live, tl.sum(d * neg[None, :], 1), -2.0)
        best = _first_min(-scores, i)
        # float32(0.84) lies below the Python float used by PR-2C.
        confirmed = tl.max(scores, 0) > 0.84

        pending = tl.load(Pending + pi, pm, 0).to(tl.int1)
        wait = tl.load(Wait + pi, pm, 0) + pending.to(tl.int32)
        q = tl.load(Queue + pq, mp, 0.0)
        collide = tl.sum(q * pos[None, :], 1) >= Threshold
        clear = pending & ((wait > TTL) | (cancel & collide))
        pending = pending & ~clear
        y = tl.load(Loc + pi * 2, pm, 0.0)
        x = tl.load(Loc + pi * 2 + 1, pm, 0.0)
        cy, cx = tl.load(Center + b * 2), tl.load(Center + b * 2 + 1)
        dy, dx = y - cy, x - cx
        sim = tl.sum(q * neg[None, :], 1)
        match = pending & (sim >= 0.76) & (tl.sqrt_rn(dy * dy + dx * dx) <= 0.60)
        found = tl.max(match.to(tl.int32), 0) != 0
        cost = tl.where(
            found,
            tl.where(match, -sim, 2.0),
            tl.where(pending, -wait.to(tl.float32), -float("inf")),
        )
        idx = _first_min(tl.where(pm, cost, float("inf")), i)
        old_d = tl.load(Bank + (b * M + best) * D + j, ((j < D) & (best < M)) != 0, 0.0)
        old_p = tl.load(Queue + (b * P + idx) * D + j, ((j < D) & (idx < P)) != 0, 0.0)
        raw = tl.where(confirmed, 0.8 * old_d + 0.2 * neg, 0.65 * old_p + 0.35 * neg)
        sq = tl.sum(raw * raw, 0)
        good = (sq > 1.0e-12) & (sq < float("inf"))
        blend = tl.where(good, tl.div_rn(raw, tl.sqrt_rn(tl.where(good, sq, 1.0))), 0.0)

        # The separate G32 mine predicate has already checked the incoming
        # descriptor. Check the normalized update against every immutable
        # anchor, including the prompt. NaNs in valid anchors fail closed.
        ai = b * A + i
        valid = tl.load(Valid + ai, i < A, 0).to(tl.int1)
        anc = tl.load(
            Anchors + ai[:, None] * D + j[None, :],
            valid[:, None] & (j < D)[None, :],
            0.0,
        )
        passes = tl.sum(anc * blend[None, :], 1) <= Cap
        safe = tl.min((~valid | passes).to(tl.int32), 0) != 0
        mine = mine & (tl.max(valid.to(tl.int32), 0) != 0)
        hit = (mine & confirmed & safe & (i == best)) != 0
        # Rejected confirmed hits cannot fall through to a new queue slot.
        touch = (mine & ~confirmed & (~found | safe) & (i == idx)) != 0
        count = tl.load(Count + pi, pm, 0)
        count = tl.where(touch, tl.where(found, count + 1, 1), tl.where(clear, 0, count))
        promote = (touch & found & (count >= MinObs)) != 0
        move = tl.max(promote.to(tl.int32), 0) != 0
        weakest = tl.where(live, strength, -float("inf"))
        dst = (move & (i == _first_min(tl.where(dm, weakest, float("inf")), i))) != 0
        strength = tl.where(hit, tl.minimum(strength + 0.25, 1.0), strength)
        tl.store(OS + di, tl.where(dst, 1.0, strength), dm)
        tl.store(OA + di, tl.where(hit | dst, 0, age), dm)
        tl.store(OL + di, live | dst, dm)
        tl.store(OC + pi, tl.where(promote, 0, count), pm)
        tl.store(OW + pi, tl.where(touch, 0, wait), pm)
        tl.store(OP + pi, (pending | touch) & ~promote, pm)
        tl.store(
            OLoc + pi * 2,
            tl.where(touch, tl.where(found, 0.5 * y + 0.5 * cy, cy), y),
            pm,
        )
        tl.store(
            OLoc + pi * 2 + 1,
            tl.where(touch, tl.where(found, 0.5 * x + 0.5 * cx, cx), x),
            pm,
        )
        tl.store(
            OB + db,
            tl.where((hit | dst)[:, None], blend[None, :], tl.where(purge[:, None], 0.0, d)),
            md,
        )
        candidate = tl.where(found, blend, neg)
        tl.store(
            OQ + pq,
            tl.where(
                (touch & ~promote)[:, None],
                candidate[None, :],
                tl.where((clear | promote)[:, None], 0.0, q),
            ),
            mp,
        )

    @triton.jit
    def _pool_kernel(X, W, Mean, Peak, Pool, Ties, N, D):
        # Reuse each spatial load for all reductions. Count ties online so
        # backward never saves a full-resolution mask.
        c = tl.program_id(0) * 16 + tl.arange(0, 16)
        f = tl.program_id(1)
        total = tl.full((16,), 0.0, tl.float32)
        weighted = tl.full((16,), 0.0, tl.float32)
        peak = tl.full((16,), -float("inf"), tl.float32)
        ties = tl.full((16,), 0, tl.int32)
        for start in range(0, N, 64):
            p = start + tl.arange(0, 64)
            mask = (p < N)[:, None] & (c < D)[None, :]
            x = tl.load(X + (f * N + p[:, None]) * D + c[None, :], mask, 0.0)
            w = tl.load(W + f * N + p, p < N, 0.0)
            total += tl.sum(x, 0)
            weighted += tl.sum(x * w[:, None], 0)
            local = tl.reduce(tl.where(mask, x, -float("inf")), 0, _propagating_max)
            hits = tl.sum((mask & (x == local[None, :])).to(tl.int32), 0)
            ties = tl.where(local > peak, hits, ties + tl.where(local == peak, hits, 0))
            peak = _propagating_max(peak, local)
        out = f * D + c
        # Triton specializes N=1 to a Python integer in both pooling kernels.
        tl.store(Mean + out, tl.div_rn(total, tl.cast(N, tl.float32)), c < D)
        tl.store(Peak + out, peak, c < D)
        tl.store(Pool + out, weighted, c < D)
        tl.store(Ties + out, tl.where(peak == peak, ties, 0), c < D)  # noqa: PLR0124

    @triton.jit
    def _pool_grad_kernel(X, W, Peak, Ties, GM, GP, GW, DX, DW, N, D):
        p = tl.program_id(0) * 8 + tl.arange(0, 8)
        c = tl.arange(0, 128)
        f = tl.program_id(1)
        row = f * N + p
        col = f * D + c
        off = row[:, None] * D + c[None, :]
        mask = (p < N)[:, None] & (c < D)[None, :]
        x = tl.load(X + off, mask, 0.0)
        w = tl.load(W + row, p < N, 0.0)
        peak = tl.load(Peak + col, c < D, 0.0)
        ties = tl.load(Ties + col, c < D, 1).to(tl.float32)
        gm = tl.load(GM + col, c < D, 0.0)
        gp = tl.load(GP + col, c < D, 0.0)
        gw = tl.load(GW + col, c < D, 0.0)
        share = tl.div_rn(gp, ties)
        dx = tl.div_rn(gm, tl.cast(N, tl.float32))[None, :] + w[:, None] * gw[None, :]
        dx += (x == peak[None, :]).to(tl.float32) * share[None, :]
        tl.store(DX + off, dx, mask)
        tl.store(DW + row, tl.sum(x * gw[None, :], 1), p < N)

    @triton.jit
    def _presence_loss_kernel(Z, Visible, Valid, Weight, Num, Den, Grad, N):
        # Weights are FP64 per object/frame. The collective remains shared
        # with admission, margin and contrastive supervision.
        i = tl.arange(0, 1024)
        valid = tl.load(Valid + i, i < N, 0).to(tl.int1)
        z = tl.load(Z + i, valid, 0.0)
        y = tl.load(Visible + i, valid, 0).to(tl.float32)
        w = tl.load(Weight + i, valid, 0.0)
        # Stable log1p, including small losses on confident examples.
        exp = tl.exp(-tl.abs(z))
        u = 1.0 + exp
        correction = tl.where(u == 1.0, exp, tl.log(u) * tl.div_rn(exp, tl.where(u == 1.0, 1.0, u - 1.0)))
        loss = tl.maximum(z, 0.0) - y * z + correction
        tl.store(Num, tl.sum(loss.to(tl.float64) * w, 0))
        tl.store(Den, tl.sum(w, 0))
        tl.store(Grad + i, tl.where(valid, tl.sigmoid(z) - y, 0.0), i < N)


def _checked(tensors, shapes, dtypes):
    for x, shape, dtype in zip(tensors, shapes, dtypes, strict=True):
        if x.shape != shape or x.device != tensors[0].device or x.layout != torch.strided:
            raise ValueError("expected matching strided tensors on one device")
        if x.dtype != dtype:
            raise TypeError(f"expected {dtype}, got {x.dtype}")


def _empty(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _queue_meta(args):
    b, m, d = args[0].shape
    p, a = args[4].size(1), args[14].size(1)
    bm, bp = (b, m), (b, p)
    _checked(
        args[:16],
        [
            (b, m, d),
            bm,
            bm,
            bm,
            (b, p, d),
            bp,
            bp,
            bp,
            (b, p, 2),
            (b, d),
            (b,),
            (b, d),
            (b, 2),
            (b,),
            (b, a, d),
            (b, a),
        ],
        [
            _FLOAT,
            _BOOL,
            _FLOAT,
            _INT,
            _FLOAT,
            _BOOL,
            _INT,
            _INT,
            _FLOAT,
            _FLOAT,
            _BOOL,
            _FLOAT,
            _FLOAT,
            _BOOL,
            _FLOAT,
            _BOOL,
        ],
    )
    return b, m, p, d, a


def _launch_queue(args):
    b, m, p, d, a = _queue_meta(args)
    out = tuple(map(_empty, args[:9]))
    _queue_kernel[(b,)](
        *(x.contiguous() for x in args[:16]),
        *out,
        m,
        p,
        d,
        a,
        *args[16:],
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g35_pr2c::queue", mutates_args=())
def _queue(
    db: Tensor,
    live: Tensor,
    strength: Tensor,
    age: Tensor,
    q: Tensor,
    pending: Tensor,
    count: Tensor,
    wait: Tensor,
    loc: Tensor,
    pos: Tensor,
    cancel: Tensor,
    neg: Tensor,
    center: Tensor,
    mine: Tensor,
    anchors: Tensor,
    valid: Tensor,
    threshold: float,
    decay: float,
    ttl: int,
    min_obs: int,
    cap: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    args = (
        db,
        live,
        strength,
        age,
        q,
        pending,
        count,
        wait,
        loc,
        pos,
        cancel,
        neg,
        center,
        mine,
        anchors,
        valid,
        threshold,
        decay,
        ttl,
        min_obs,
        cap,
    )
    _, m, p, d, a = _queue_meta(args)
    if (
        g32._cuda(db)
        and 0 < m <= 8
        and 0 < p <= 8
        and 0 < d <= 128
        and 0 < a <= 8
        and max(t.numel() for t in args[:16]) < 2**31
        and all(-(2**31) <= v < 2**31 for v in (ttl, min_obs))
    ):
        with torch.cuda.device(db.device):
            return _launch_queue(args)
    state = SimpleNamespace(**dict(zip(_FIELDS, args[:9])))
    _original_step(
        state,
        pos,
        cancel,
        threshold,
        decay,
        ttl,
        neg,
        center,
        mine,
        min_obs,
        anchors,
        valid,
        cap,
    )
    return tuple(getattr(state, k).clone(memory_format=torch.contiguous_format) for k in _FIELDS)


@_queue.register_fake
def _queue_fake(*args):
    _queue_meta(args)
    return tuple(map(_empty, args[:9]))


def _save_queue(ctx, inputs, output):
    # No gradient path between chronological training chunks.
    ctx.mark_non_differentiable(*output)


def _queue_backward(ctx, *grads):
    return (None,) * 21


_queue.register_autograd(_queue_backward, setup_context=_save_queue)


def _step(
    s,
    pos,
    cancel,
    threshold,
    decay,
    ttl,
    neg,
    center,
    mine,
    min_obs,
    anchors,
    valid,
    cap,
):
    if not s.drm_valid.size(1) or not s.prov_neg_valid.size(1):
        return _original_step(
            s,
            pos,
            cancel,
            threshold,
            decay,
            ttl,
            neg,
            center,
            mine,
            min_obs,
            anchors,
            valid,
            cap,
        )
    result = _queue(
        *(getattr(s, k) for k in _FIELDS),
        pos,
        cancel,
        neg,
        center,
        mine,
        anchors,
        valid,
        float(threshold),
        float(decay),
        ttl,
        min_obs,
        float(cap),
    )
    for k, value in zip(_FIELDS, result):
        setattr(s, k, value)


def _purge_anchor_conflicts(s, cap):
    # A PR-2C carry can already contain the colliding anchor (U-FV3-87).
    anchors = torch.cat((s.prompt_proto, s.immutable_part_protos), 1).transpose(1, 2)
    active = torch.cat((s.prompt_valid, s.part_valid), 1)[:, None, :]
    for protos, valid, weight, age, centroid in (
        (s.drm_protos, s.drm_valid, s.drm_strength, s.drm_age, None),
        (s.prov_neg_protos, s.prov_neg_valid, s.prov_neg_count, s.prov_neg_age, s.prov_neg_centroid),
    ):
        purge = valid & (((protos @ anchors) > cap) & active).any(-1)
        valid.masked_fill_(purge, False)
        protos.masked_fill_(purge[..., None], 0)
        weight.masked_fill_(purge, 0)
        age.masked_fill_(purge, 0)
        if centroid is not None:
            centroid.masked_fill_(purge[..., None], 0)


@torch.no_grad()
@g32._writer_precision
def _update_object_bank_post_chunk(
    *,
    replay,
    mode,
    incoming_state,
    mid_out,
    dec_out,
    mask_logits,
    occ_logits,
    pred_iou=None,
    part_ema_rate=0.03,
    min_confirm_obs=2,
    prov_neg_ttl=12,
    max_anchor_sim_cap=0.80,
    cancel_reacq_sim=0.72,
    drm_decay=0.96,
    min_long_gap=4,
    objbank_update_last_n=None,
    **geometry,
):
    """PR-2D tensor body. G32 samples replay eagerly and seeds one detached snapshot."""
    mode = bank.normalize_objbank_mode(mode)
    s = _original_writer(
        replay=replay, mode=mode, incoming_state=incoming_state, mid_out=mid_out, dec_out=dec_out,
        mask_logits=mask_logits, occ_logits=occ_logits, objbank_update_last_n=0, **geometry,
    )
    if replay or mode == "none":
        return s
    b, frames, k, height, width = mask_logits.shape
    bk = b * k
    n = frames - 1 if objbank_update_last_n is None else objbank_update_last_n
    if not isinstance(n, int) or not 0 <= n < frames:
        raise ValueError(f"objbank_update_last_n={n} must exclude prompt slot zero (T={frames})")
    decoder = mode == "decoder_compic2"
    out = dec_out if decoder else mid_out
    if out is None or (decoder and "writer_tok" not in out):
        return s
    if incoming_state is not None and mode in ("pos_provisional_drm", "pos_drm_presence"):
        _purge_anchor_conflicts(s, max_anchor_sim_cap)
    if n == 0:
        return s

    parts_only = mode == "prompt_parts"
    if decoder or parts_only:
        s.global_frame_step = s.global_frame_step + n
    if parts_only and part_ema_rate <= 0:
        return s

    def frames_bkt(x):
        x = x.detach().float()
        if x.ndim == 3 and x.shape[1:] == (frames, k):
            x = x.transpose(1, 2)
        return x.contiguous().view(bk, frames)

    # Only the frontier needs full-resolution storage. Check raw logits
    # before sigmoid can turn either infinity into plausible evidence.
    mask = mask_logits.detach()[:, -n:].float().transpose(1, 2).reshape(bk, n, height, width)
    logits = frames_bkt(occ_logits)
    eligible = torch.isfinite(logits)
    eligible[:, -n:] &= torch.isfinite(mask).all((-2, -1))
    # Preserve full-window sigmoid rounding at the admission thresholds.
    occ = torch.where(eligible, logits, 0.0).clamp(-20.0, 20.0).sigmoid()
    iou = occ if pred_iou is None else frames_bkt(pred_iou)
    eligible = eligible[:, -n:] & torch.isfinite(iou[:, -n:])
    if not (decoder or parts_only) or "admit_prob" in out:
        admit = out["admit_prob"].detach().reshape(bk, frames)[:, -n:]
        eligible = eligible & torch.isfinite(admit)

    z = out["z_enc" if parts_only else "writer_tok"].detach()[:, -n:].float()
    h, w, d = z.shape[2:]
    z = z.reshape(bk, n, h * w, d)
    p = F.interpolate(mask.sigmoid().reshape(bk * n, 1, height, width), (h, w), mode="area").view(bk, n, -1)
    if not parts_only:
        score = out["s_pos_map"].detach()[:, -n:].float().reshape(bk, n, h * w)
    if decoder:
        g32._decoder_write(s, p, z, score, drm_decay, max_anchor_sim_cap, eligible)
        return s
    occ = occ[:, -n:].double()
    iou = iou[:, -n:].clamp(0.0, 1.0).double()
    if parts_only:
        g32._parts_write(s, p, z, 0.5 * occ + 0.5 * iou, part_ema_rate, eligible)
    else:
        quality = 0.4 * occ + 0.35 * iou + 0.25 * admit.float().double()
        g32._mid_write(
            s, p, z, score, occ, quality, h, w, prov_neg_ttl, drm_decay,
            max_anchor_sim_cap, cancel_reacq_sim, min_long_gap, min_confirm_obs, eligible,
        )
    return s


def _pool_meta(x, w):
    f, n, d = x.shape
    _checked((x, w), (x.shape, (f, n)), (_FLOAT, _FLOAT))
    if not n:
        raise ValueError("empty spatial grid")
    shape = f, d
    return (*[x.new_empty(shape) for _ in range(3)], x.new_empty(shape, dtype=_INT))


def _can_pool(x):
    f, n, d = x.shape
    return g32._cuda(x) and f <= 65535 and n < 2**31 - 64 and d <= 128


def _launch_pool(x, w):
    f, n, d = x.shape
    out = _pool_meta(x, w)
    _pool_kernel[(triton.cdiv(d, 16), f)](
        x.contiguous(), w.contiguous(), *out, n, d, num_warps=4, enable_fp_fusion=False
    )
    return out


@torch.library.custom_op("g35_pr2c::pool", mutates_args=())
def _pool(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if _can_pool(x):
        with torch.cuda.device(x.device):
            return _launch_pool(x, w)
    _pool_meta(x, w)
    peak = x.amax(1)
    return (
        x.mean(1),
        peak,
        torch.bmm(w[:, None], x).squeeze(1),
        (x == peak[:, None]).sum(1, dtype=_INT),
    )


_pool.register_fake(_pool_meta)


def _grad_meta(x, w, peak, ties, gm, gp, gw):
    f, n, d = x.shape
    _checked(
        (x, w, peak, ties, gm, gp, gw),
        (x.shape, (f, n), *((f, d),) * 5),
        (_FLOAT, _FLOAT, _FLOAT, _INT, _FLOAT, _FLOAT, _FLOAT),
    )
    return _empty(x), _empty(w)


def _launch_grad(x, w, peak, ties, gm, gp, gw):
    f, n, d = x.shape
    args = x, w, peak, ties, gm, gp, gw
    out = _grad_meta(*args)
    _pool_grad_kernel[(triton.cdiv(n, 8), f)](
        *(t.contiguous() for t in args), *out, n, d, num_warps=4, enable_fp_fusion=False
    )
    return out


@torch.library.custom_op("g35_pr2c::pool_grad", mutates_args=())
def _pool_grad(
    x: Tensor, w: Tensor, peak: Tensor, ties: Tensor, gm: Tensor, gp: Tensor, gw: Tensor
) -> tuple[Tensor, Tensor]:
    if _can_pool(x):
        with torch.cuda.device(x.device):
            return _launch_grad(x, w, peak, ties, gm, gp, gw)
    _grad_meta(x, w, peak, ties, gm, gp, gw)
    dx = gm[:, None] / x.size(1) + w[..., None] * gw[:, None]
    dx = dx + (gp / ties)[:, None] * (x == peak[:, None])
    return dx.contiguous(), (x * gw[:, None]).sum(-1).contiguous()


_pool_grad.register_fake(_grad_meta)


def _save_pool(ctx, inputs, output):
    ctx.save_for_backward(*inputs, output[1], output[3])
    ctx.mark_non_differentiable(output[3])


def _pool_backward(ctx, gm, gp, gw, _):
    return _pool_grad(*ctx.saved_tensors, gm, gp, gw)


_pool.register_autograd(_pool_backward, setup_context=_save_pool)


def _loss_meta(z, visible, valid, weight):
    _checked(
        (z, visible, valid, weight),
        (z.shape,) * 4,
        (_FLOAT, _BOOL, _BOOL, torch.float64),
    )
    return weight.new_empty(()), weight.new_empty(()), _empty(z)


def _launch_loss(z, visible, valid, weight):
    args = z, visible, valid, weight
    out = _loss_meta(*args)
    _presence_loss_kernel[(1,)](
        *(x.contiguous() for x in args),
        *out,
        z.numel(),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g35_pr2c::presence_loss", mutates_args=())
def _presence_loss(z: Tensor, visible: Tensor, valid: Tensor, weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if g32._cuda(z) and z.numel() <= 1024:
        with torch.cuda.device(z.device):
            return _launch_loss(z, visible, valid, weight)
    _loss_meta(z, visible, valid, weight)
    clean = torch.where(valid, z, 0.0)
    loss = F.binary_cross_entropy_with_logits(clean, visible.float(), reduction="none")
    w = torch.where(valid, weight, 0.0)
    return (
        (loss * w).sum(),
        w.sum(),
        torch.where(valid, clean.sigmoid() - visible.float(), 0.0).contiguous(),
    )


_presence_loss.register_fake(_loss_meta)


def _save_loss(ctx, inputs, output):
    ctx.save_for_backward(output[2], inputs[2], inputs[3])
    ctx.mark_non_differentiable(output[1], output[2])


def _loss_backward(ctx, grad, _den, _slope):
    slope, valid, weight = ctx.saved_tensors
    # Downcast after multiplying the FP64 DDP scale and sample weights.
    return torch.where(valid, (grad * weight).float() * slope, 0.0), None, None, None


_presence_loss.register_autograd(_loss_backward, setup_context=_save_loss)
_amp = torch.library.Library("g35_pr2c", "FRAGMENT")
for _name in ("pool", "pool_grad", "presence_loss", "queue"):
    _op = getattr(torch.ops.g35_pr2c, _name).default
    for _device in ("cpu", "cuda"):
        _amp.impl(_name, g32._autocast(_op, _device), "Autocast" + _device.upper())


def audit_sm103a():
    """Compile both generic and aligned pointer layouts, then run all three ptxas gates."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    state = "*fp32 *i1 *fp32 *i32 *fp32 *i1 *i32 *i32 *fp32"
    cases = (
        (
            _queue_kernel,
            (f"{state} *fp32 *i1 *fp32 *fp32 *i1 *fp32 *i1 {state} i32 i32 i32 i32 fp32 fp32 i32 i32 fp32"),
            4,
        ),
        (_pool_kernel, "*fp32 *fp32 *fp32 *fp32 *fp32 *i32 i32 i32", 4),
        (
            _pool_grad_kernel,
            "*fp32 *fp32 *fp32 *i32 *fp32 *fp32 *fp32 *fp32 *fp32 i32 i32",
            4,
        ),
        (_presence_loss_kernel, "*fp32 *i1 *i1 *fp64 *fp64 *fp64 *fp32 i32", 4),
    )
    modes = {
        "O3": ("-O3",),
        "RA2": ("-O3", "-lineinfo", "--regAllocOptLevel=2"),
        "RUL2": ("-O3", "--register-usage-level=2"),
    }
    forbidden = r"\b(?:atom\.|red\.|(?:div|rem)\.(?:\w+\.)*[us]64\b)|@!?%p\d+\s+(?:bar|barrier)\."
    rows = []
    for fn, signature, warps in cases:
        types = dict(zip(fn.arg_names, signature.split(), strict=True))
        for aligned in (False, True):
            attrs = {
                (i,): [["tt.divisibility", 16]] for i, t in enumerate(types.values()) if aligned and t.startswith("*")
            }
            src = ASTSource(fn, signature=types, constexprs={}, attrs=attrs)
            ptx = triton.compile(
                src,
                target=GPUTarget("cuda", 103, 32),
                options={"num_warps": warps, "enable_fp_fusion": False},
            ).asm["ptx"]
            if ".target sm_103a" not in ptx or scan(ptx) or re.search(forbidden, ptx):
                raise RuntimeError(f"PTX gate failed for {fn.__name__}, aligned={aligned}")
            registers = {}
            for name, flags in modes.items():
                regs, stack, stores, loads = ptxas_stats(ptx, flag_sets=(flags,))
                if not regs or stack or stores or loads:
                    raise RuntimeError(f"{fn.__name__} {name} failed assembly {regs, stack, stores, loads}")
                registers[name] = regs
            rows.append(
                {
                    "kernel": fn.__name__,
                    "aligned": aligned,
                    "registers": max(registers.values()),
                    "registers_by_mode": registers,
                    "stack": stack,
                    "spill_stores": stores,
                    "spill_loads": loads,
                }
            )
    return rows


# Adapted from G32 v4 _mid and _presence. Each regional graph must
# explicitly return shared summaries across the trunk/decoder boundary.
def _mid(
    self,
    x_norm_bk,
    pm_bk,
    *,
    p_mid=None,
    conf=None,
    log_g=None,
    bank_state=None,
    valid_objects=None,
):
    from second_opt.vos.object_bank_v1 import _downsample_mask_area

    BK, T, Hp, Wp, _ = x_norm_bk.shape
    N = Hp * Wp
    L = T * N
    amp = g32._bf16(self, x_norm_bk)
    device = x_norm_bk.device
    with torch.amp.autocast(device.type, enabled=False):
        encoded, written = g32._tap_projections(self, x_norm_bk, amp, self.encoder_proj, self.writer_proj)
        z_enc = g32._unit(encoded)
        z_flat = z_enc.reshape(BK, L, self.d_bank)
        w_tok = g32._unit(written)

        m0_s16 = _downsample_mask_area(pm_bk, (Hp, Wp)).reshape(BK, N)
        live_p_proto, live_p_valid, live_part_protos, live_part_valid = self.extract_prompt_and_soft_parts(
            z_enc[:, 0].reshape(BK, N, self.d_bank), m0_s16
        )

        if bank_state is not None and bank_state.initialized:
            prompt_proto = bank_state.prompt_proto.detach().to(device=device, dtype=torch.float32)
            prompt_valid = bank_state.prompt_valid.detach().to(device=device, dtype=torch.bool)
            imm_parts = bank_state.immutable_part_protos.detach().to(device=device, dtype=torch.float32)
            slow_parts = bank_state.slow_part_protos.detach().to(device=device, dtype=torch.float32)
            part_valid = bank_state.part_valid.detach().to(device=device, dtype=torch.bool)
            use_saved = prompt_valid.unsqueeze(-1)
            prompt_proto = torch.where(use_saved, prompt_proto, live_p_proto)
            imm_parts = torch.where(use_saved, imm_parts, live_part_protos)
            slow_parts = torch.where(use_saved, slow_parts, live_part_protos)
            part_valid = torch.where(prompt_valid, part_valid, live_part_valid)
            prompt_valid = prompt_valid | live_p_valid
            occ_streak = bank_state.occ_streak.detach().to(device=device, dtype=torch.int32)
        else:
            prompt_proto = live_p_proto
            prompt_valid = live_p_valid
            imm_parts = live_part_protos
            slow_parts = live_part_protos
            part_valid = live_part_valid
            occ_streak = torch.zeros((BK,), device=device, dtype=torch.int32)

        pos_list = [prompt_proto, slow_parts]
        pos_val_list = [prompt_valid, part_valid]
        role_list = [
            self.role_prompt.float().expand(BK, 1, self.d_bank),
            self.role_part.float().expand(BK, self.num_parts, self.d_bank),
        ]

        if self.enable_pos_bank and bank_state is not None and bank_state.initialized:
            rec_p = bank_state.recent_protos.detach().to(device=device, dtype=torch.float32)
            rec_v = bank_state.recent_valid.detach().to(device=device, dtype=torch.bool)
            lng_p = bank_state.long_protos.detach().to(device=device, dtype=torch.float32)
            lng_v = bank_state.long_valid.detach().to(device=device, dtype=torch.bool)
            pos_list.extend([rec_p, lng_p])
            pos_val_list.extend([rec_v, lng_v])
            role_list.extend(
                [
                    self.role_pos.float().expand(BK, rec_p.shape[1], self.d_bank),
                    self.role_pos.float().expand(BK, lng_p.shape[1], self.d_bank),
                ]
            )

        pos_protos_all = torch.cat(pos_list, dim=1)
        pos_valid_all = torch.cat(pos_val_list, dim=1)

        neg_protos_all: torch.Tensor | None = None
        neg_valid_all: torch.Tensor | None = None
        neg_weights_all: torch.Tensor | None = None
        if self.enable_drm_bank and bank_state is not None and bank_state.initialized:
            prov_n = bank_state.prov_neg_protos.detach().to(device=device, dtype=torch.float32)
            prov_v = bank_state.prov_neg_valid.detach().to(device=device, dtype=torch.bool)
            drm_n = bank_state.drm_protos.detach().to(device=device, dtype=torch.float32)
            drm_v = bank_state.drm_valid.detach().to(device=device, dtype=torch.bool)
            drm_s = bank_state.drm_strength.detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

            neg_protos_all = torch.cat([prov_n, drm_n], dim=1)
            neg_valid_all = torch.cat([prov_v, drm_v], dim=1)
            prov_w = torch.full(
                (BK, prov_n.shape[1]),
                self.prov_neg_weight,
                device=device,
                dtype=torch.float32,
            )
            neg_weights_all = torch.cat([prov_w, drm_s], dim=1)

        s_pos_flat, s_neg_flat, margin_flat = g32._branch_margin(
            z_flat,
            pos_protos_all,
            pos_valid_all,
            neg_protos_all,
            neg_valid_all,
            neg_weights_all,
            tau=self.margin_tau,
        )
        s_pos_map = s_pos_flat.reshape(BK, T, Hp, Wp)
        s_neg_map = s_neg_flat.reshape(BK, T, Hp, Wp)
        margin_map = margin_flat.reshape(BK, T, Hp, Wp)

        if neg_protos_all is not None and neg_valid_all is not None:
            assert neg_weights_all is not None
            bank_tokens = torch.cat([pos_protos_all, neg_protos_all * neg_weights_all.unsqueeze(-1)], dim=1)
            bank_valid = torch.cat([pos_valid_all, neg_valid_all], dim=1)
            bank_roles = torch.cat(
                [*role_list, self.role_neg.float() * neg_weights_all.unsqueeze(-1)],
                dim=1,
            )
        else:
            bank_tokens = pos_protos_all
            bank_valid = pos_valid_all
            bank_roles = torch.cat(role_list, dim=1)

        if self.enable_pos_bank and bank_roles.size(1) == 1 + self.num_parts:
            # Keep cold-start roles in the static DDP graph as in G31.
            ddp = torch.nn.parallel.DistributedDataParallel._get_active_ddp_module()
            if ddp is not None and ddp.static_graph:
                empty = [self.role_pos.float().expand(BK, 0, self.d_bank)]
                if self.enable_drm_bank:
                    empty.append(self.role_neg.float().expand(BK, 0, self.d_bank))
                bank_roles = torch.cat([bank_roles, *empty], 1)
        # PR-2C projects Q/K/V under AMP and disables it for the attention math.
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            attn_flat = self._safe_sink_cross_attention(z_flat, bank_tokens, bank_roles, bank_valid)
        attn_map = attn_flat.reshape(BK, T, Hp, Wp, self.d_bank)

        k_top = min(8, N)
        topk_margin = torch.topk(margin_map.reshape(BK, T, N), k=k_top, dim=-1).values.mean(dim=-1)
        topk_spos = torch.topk(s_pos_map.reshape(BK, T, N), k=k_top, dim=-1).values.mean(dim=-1)
        has_absence = (occ_streak > 0).float().unsqueeze(1)
        age_gate = has_absence * torch.sigmoid(3.0 * (occ_streak.float().clamp(0.0, 8.0) / 3.0 - 1.0)).unsqueeze(1)
        pos_evidence_gate = (topk_spos > 0.15).float() * torch.sigmoid(topk_margin - 0.75)
        r_trig = (age_gate * pos_evidence_gate).clamp(0.0, 1.0)

        if log_g is not None:
            lg_clean = torch.nan_to_num(log_g.detach().float(), nan=0.0, posinf=0.0, neginf=-12.0).clamp(-12.0, 0.0)
            motion_relief_map = (-lg_clean) * r_trig[:, :, None, None]
        else:
            motion_relief_map = torch.zeros_like(margin_map)

        if p_mid is not None:
            p_m_f = torch.nan_to_num(p_mid.detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        else:
            p_m_f = torch.zeros_like(margin_map)
        if conf is not None:
            conf_f = torch.nan_to_num(conf.detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        else:
            conf_f = torch.ones((BK, T), device=device, dtype=torch.float32)

        w_pool_mass = p_m_f.reshape(BK, T, N).sum(dim=-1, keepdim=True).clamp_min(1e-4)
        w_fg_frame = (
            torch.bmm(
                p_m_f.reshape(BK * T, 1, N),
                w_tok.reshape(BK * T, N, self.d_bank),
            ).reshape(BK, T, self.d_bank)
            / w_pool_mass
        )
        w_fg_frame = g32._unit(w_fg_frame)

        admit_cues = torch.stack(
            [
                topk_spos,
                topk_margin / max(1.0, self.margin_tau),
                conf_f,
                p_m_f.reshape(BK, T, N).mean(dim=-1),
            ],
            dim=-1,
        )
        admit_in = torch.cat([w_fg_frame, admit_cues], dim=-1)
        admit_logit = self.admission_fc2(F.gelu(self.admission_fc1(admit_in))).squeeze(-1)
        admit_prob = torch.sigmoid(admit_logit)

        cues_8 = torch.stack(
            [
                s_pos_map,
                s_neg_map,
                margin_map / max(1.0, self.margin_tau),
                p_m_f,
                4.0 * p_m_f * (1.0 - p_m_f),
                r_trig[:, :, None, None].expand(BK, T, Hp, Wp),
                motion_relief_map / 12.0,
                admit_prob[:, :, None, None].expand(BK, T, Hp, Wp),
            ],
            dim=-1,
        )

        fuse_in = torch.cat([attn_map, z_enc, w_tok, cues_8], dim=-1)
        h_bank = F.gelu(g32._project(self.read_fuse, self.read_norm(fuse_in), amp).float())

        if valid_objects is not None and valid_objects.numel() == BK:
            v_mask = valid_objects.reshape(BK, 1, 1, 1, 1).to(device=h_bank.device, dtype=torch.bool)
            h_bank = torch.where(v_mask, h_bank, torch.zeros_like(h_bank))

        # Match the upstream residual boundary. The parent adds this directly
        # to delta_x_bk, so widening it promotes the entire second half of the trunk.
        delta_x_bk = g32._project(self.w_out, h_bank, amp).to(x_norm_bk.dtype)

    return {
        # Preserve the topk selection graph, including native tie indices.
        "_g35_top_margin": topk_margin,
        "_g35_top_pos": topk_spos,
        "delta_x_bk": delta_x_bk,
        "hidden_bank": h_bank,
        "z_enc": z_enc,
        "writer_tok": w_tok,
        "writer_fg_frame": w_fg_frame,
        "admit_logit": admit_logit,
        "admit_prob": admit_prob,
        "s_pos_map": s_pos_map,
        "s_neg_map": s_neg_map,
        "reid_margin_map": margin_map,
        "r_trig": r_trig,
        "live_prompt_proto": live_p_proto,
        "live_prompt_valid": live_p_valid,
        "live_part_protos": live_part_protos,
        "live_part_valid": live_part_valid,
        "active_prompt_proto": prompt_proto,
        "active_prompt_valid": prompt_valid,
        "active_imm_parts": imm_parts,
        "active_slow_parts": slow_parts,
        "active_part_valid": part_valid,
    }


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
    amp = g32._bf16(self, x)
    with torch.amp.autocast(x.device.type, enabled=False):
        (projected,) = g32._tap_projections(self, x, amp, self.tap_proj)
        proj = projected.float().view(B, 1, T, n, d)
        proj = proj.expand(B, K, T, n, d).reshape(bk, T, n, d)
        occ = g32._clean(occ_logits.detach().reshape(bk, T, 1), True)
        mid = objbank_mid_out
        if mid is None or "reid_margin_map" not in mid:
            avg, peak = proj.mean(2), g32._spatial_peak(proj)[0]
            pooled = avg
            stats = F.pad(occ, (5, 0))
        else:
            maps = [mid[key].float().reshape(bk, T, n) for key in ("reid_margin_map", "s_pos_map", "s_neg_map")]
            weights = maps[0].softmax(-1).reshape(bk * T, n)
            mean, maximum, pool, _ = _pool(proj.reshape(bk * T, n, d), weights)
            avg, peak, pooled = (v.reshape(bk, T, d) for v in (mean, maximum, pool))
            tops = []
            for key, m in zip(("_g35_top_margin", "_g35_top_pos", None), maps):
                top = mid.get(key) if key is not None else None
                if top is None:
                    top = m.topk(min(n, 8), dim=-1).values.mean(-1)
                tops.append(top.unsqueeze(-1))
            stats = torch.cat(
                [
                    *tops,
                    mid["r_trig"].float().reshape_as(occ),
                    mid["admit_prob"].float().reshape_as(occ),
                    occ,
                ],
                -1,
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


# PR-2C 716ce78 loss with the presence numerator and denominator fused
# before the single shared distributed reduction.
def compute_objbank_writer_aux_loss(
    objbank_aux: Mapping[str, Any] | None,
    *,
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    supervise_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    unknown_void_frames: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    occ_void_absent_guard: bool = False,
    sample_weights: torch.Tensor | None = None,
    sync_ddp_denoms: bool = False,
    contrastive_weight: float = 0.40,
    margin_weight: float = 0.35,
    admission_weight: float = 0.25,
    presence_weight: float = 0.30,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Current-chunk writer & presence auxiliary supervision (Astra-6.3 T3 §4.13).

    Ensures detached cross-chunk carry never starves the writer by supervising on the current chunk:
      1. `loss_contrastive`: pulls live visible writer prototypes toward live prompt/part anchors.
      2. `loss_margin`: enforces positive-vs-distractor/hard-background spherical margin (`>= 0.35`).
      3. `loss_admission`: calibrates deployable `admit_logit` against detached frame-level mask IoU * `gt_vis`.
      4. `loss_presence`: proper-scoring BCE on `aux_presence_logit` (`A1d` `pos_drm_presence`).
    """
    dev = mask_logits.device
    zero = torch.zeros((), device=dev, dtype=torch.float32)
    if not objbank_aux:
        return zero, {
            "loss_contrastive": zero,
            "loss_margin": zero,
            "loss_admission": zero,
            "loss_presence": zero,
        }

    if mask_logits.ndim != 5:
        raise ValueError(f"Expected 5D mask_logits, got {tuple(mask_logits.shape)}")
    B, T, K, H, W = mask_logits.shape
    BK = B * K

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        # Keep full-resolution masks boolean in native B,T,K order. Reorder only
        # after spatial reduction, so multi-object batches need no FP32 transpose.
        def as_btk(x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 4 and x.shape[:2] == (B, T):
                x = x.unsqueeze(2)
            if x.ndim == 5 and x.shape[:2] == (B, T):
                return x.expand(B, T, K, H, W)
            return x.reshape(B, K, T, H, W).transpose(1, 2)

        def as_bkt(x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2).reshape(BK, T, *x.shape[3:])

        gt_clean = as_btk(target_masks) > 0.5
        valid_pix = None
        if ignore_pixel_mask is not None:
            valid_pix = ~as_btk(ignore_pixel_mask).bool()
            gt_clean &= valid_pix
        weights = torch.ones((B,), device=dev, dtype=torch.float64)
        if sample_weights is not None:
            sw = sample_weights.detach().to(device=dev, dtype=torch.float64).reshape(B)
            weights = torch.where(torch.isfinite(sw) & (sw > 0), sw, 0.0)
        weights = weights.repeat_interleave(K)[:, None]
        frame_valid = torch.ones((B, T), device=dev, dtype=torch.bool)
        if valid_frame_mask is not None:
            frame_valid = frame_valid & valid_frame_mask.to(device=dev, dtype=torch.bool)
        if supervise_frame_mask is not None:
            frame_valid = frame_valid & supervise_frame_mask.to(device=dev, dtype=torch.bool)
        if unknown_void_frames is not None:
            frame_valid = frame_valid & (~unknown_void_frames.to(device=dev, dtype=torch.bool))
        fv_bkt = frame_valid.repeat_interleave(K, dim=0) & (weights > 0)
        if valid_objects is not None:
            fv_bkt &= valid_objects.reshape(BK, 1).to(device=dev, dtype=torch.bool)
        has_fg = as_bkt(gt_clean.any(dim=(-2, -1)))
        if valid_pix is not None:
            fv_bkt &= as_bkt(valid_pix.any(dim=(-2, -1)))
            if occ_void_absent_guard:
                fv_bkt &= has_fg | as_bkt(valid_pix.all(dim=(-2, -1)))
        gt_vis = fv_bkt & has_fg

        source_dict = objbank_aux.get("mid") or objbank_aux.get("dec") or {}
        # Pack all four terms into one collective, even on ranks with no labels.
        nums = [zero] * 4
        dens = [zero] * 4

        def accumulate(index: int, values: torch.Tensor, mask: torch.Tensor) -> None:
            w = weights * mask
            nums[index] = (values * w).sum()
            dens[index] = w.sum()

        w_tok = source_dict.get("writer_tok")
        p_proto = source_dict.get("live_prompt_proto")
        p_valid = source_dict.get("live_prompt_valid")
        part_protos = source_dict.get("live_part_protos")
        part_valid = source_dict.get("live_part_valid")
        admit_logit = source_dict.get("admit_logit")

        if isinstance(w_tok, torch.Tensor) and isinstance(p_proto, torch.Tensor) and isinstance(p_valid, torch.Tensor):
            Hp, Wp, D_w = int(w_tok.shape[2]), int(w_tok.shape[3]), int(w_tok.shape[4])
            Nw = Hp * Wp
            # Both producers already normalize writer tokens and live anchors.
            w_flat = w_tok.float().reshape(BK, T, Nw, D_w)

            def area(x: torch.Tensor) -> torch.Tensor:
                low = F.interpolate(x.reshape(-1, 1, H, W).float(), size=(Hp, Wp), mode="area")
                return as_bkt(low.reshape(B, T, K, Nw))

            gt_low = area(gt_clean)
            vp_low = area(valid_pix) if valid_pix is not None else torch.ones_like(gt_low)
            fg_w = gt_low
            fg_m = fg_w.sum(dim=-1, keepdim=True)
            vis_low = gt_vis & (fg_m.squeeze(-1) > 1e-3) & p_valid.reshape(BK, 1).to(device=dev, dtype=torch.bool)

            w_pos = torch.bmm(fg_w.reshape(BK * T, 1, Nw), w_flat.reshape(BK * T, Nw, D_w)).reshape(
                BK, T, D_w
            ) / fg_m.clamp_min(1e-4)
            w_pos = g32._unit(w_pos)

            if isinstance(part_protos, torch.Tensor) and isinstance(part_valid, torch.Tensor):
                anc_all = torch.cat([p_proto.float(), part_protos.float()], dim=1)
                anc_val = torch.cat(
                    [
                        p_valid.to(device=dev, dtype=torch.bool),
                        part_valid.to(device=dev, dtype=torch.bool),
                    ],
                    dim=1,
                )
            else:
                anc_all = p_proto.float()
                anc_val = p_valid.to(device=dev, dtype=torch.bool)

            sim_pos_anc, _, _ = bank._unit_margin(w_pos, anc_all, anc_val, tau=1.0)
            # Exclude t=0 self-match when T > 1 so writer trains on temporal propagation/reappearance!
            t_mask = torch.ones((BK, T), device=dev, dtype=torch.bool)
            if T > 1:
                t_mask[:, 0] = False
            eff_vis = vis_low & t_mask
            accumulate(0, 1.0 - sim_pos_anc, eff_vis)

            bg_w = (vp_low - gt_low).clamp_min(0.0)
            if distractor_mask is not None:
                dm = as_btk(distractor_mask)
                bg_src = area(dm if valid_pix is None else dm * valid_pix)
                bg_w = torch.where(bg_src.sum(-1, keepdim=True) > 1e-3, bg_src, bg_w)

            bg_m = bg_w.sum(dim=-1, keepdim=True)
            has_bg = fv_bkt & (bg_m.squeeze(-1) > 1e-3) & p_valid.reshape(BK, 1).to(device=dev, dtype=torch.bool)
            w_neg = torch.bmm(bg_w.reshape(BK * T, 1, Nw), w_flat.reshape(BK * T, Nw, D_w)).reshape(
                BK, T, D_w
            ) / bg_m.clamp_min(1e-4)
            w_neg = g32._unit(w_neg)
            sim_neg_anc, _, _ = bank._unit_margin(w_neg, anc_all, anc_val, tau=1.0)

            pair_mask = eff_vis & has_bg
            pair_hinge = F.relu(0.35 - (sim_pos_anc - sim_neg_anc))
            abs_neg_mask = (~gt_vis) & has_bg
            abs_hinge = F.relu(sim_neg_anc - 0.15)
            accumulate(
                1,
                torch.where(pair_mask, pair_hinge, abs_hinge),
                pair_mask.float() + 0.5 * abs_neg_mask.float(),
            )

        if isinstance(admit_logit, torch.Tensor):
            # Soft IoU over labeled pixels only. Reuse one detached FP32 buffer.
            pred = torch.nan_to_num(mask_logits.detach(), nan=0.0).float().clamp_(-20.0, 20.0).sigmoid_()
            if valid_pix is not None:
                pred.mul_(valid_pix)
            pred_mass = pred.sum((-2, -1))
            inter = pred.mul_(gt_clean).sum((-2, -1))
            union = pred_mass - inter + gt_clean.sum((-2, -1), dtype=torch.float32)
            true_iou = as_bkt(inter / union.clamp_min(1e-4)).clamp(0.0, 1.0)
            adm_z = torch.where(fv_bkt, admit_logit.float().reshape(BK, T), 0.0)
            adm_err = F.smooth_l1_loss(adm_z.sigmoid(), true_iou, reduction="none", beta=0.1)
            accumulate(2, adm_err, fv_bkt)

        dec_dict = objbank_aux.get("dec") or {}
        aux_pres_logit = dec_dict.get("aux_presence_logit")
        if isinstance(aux_pres_logit, torch.Tensor):
            nums[3], dens[3], _ = _presence_loss(
                aux_pres_logit.float().reshape(BK, T),
                gt_vis,
                fv_bkt,
                weights.expand(BK, T),
            )

        num, den = torch.stack(nums).double(), torch.stack(dens).double()
        if sync_ddp_denoms and dist.is_available() and dist.is_initialized():
            packed = torch.stack((num.detach(), den))
            dist.all_reduce(packed)
            # Report the global mean on each rank. DDP averages gradients, so
            # each local numerator contributes world_size / global_weight.
            num = packed[0] + (num - num.detach()) * dist.get_world_size()
            den = packed[1]
        means = (num / torch.where(den > 0, den, 1.0)).float()
        loss_contrastive, loss_margin, loss_admission, loss_presence = means.unbind()
        total_aux = (
            float(contrastive_weight) * loss_contrastive
            + float(margin_weight) * loss_margin
            + float(admission_weight) * loss_admission
            + float(presence_weight) * loss_presence
        )

    return total_aux, {
        "loss_contrastive": loss_contrastive.detach(),
        "loss_margin": loss_margin.detach(),
        "loss_admission": loss_admission.detach(),
        "loss_presence": loss_presence.detach(),
    }


_MODES = ("pos_bank", "pos_drm_presence")
_patches = []
_stack = None
_missing = object()


def _region(fn, region, enabled):
    @wraps(fn)
    def forward(self, *args, **kwargs):
        if region == "mid" and self.mode != "pos_drm_presence":
            if self.mode == "pos_bank" and enabled and self.training and torch.is_grad_enabled():
                return checkpoint(g32._mid, self, *args, use_reentrant=False, **kwargs)
            return g32._mid(self, *args, **kwargs)
        if region == "decoder" and self.objbank_mode not in _MODES:
            return fn(self, *args, **kwargs)
        if enabled and self.training and torch.is_grad_enabled():
            return checkpoint(fn, self, *args, use_reentrant=False, **kwargs)
        return fn(self, *args, **kwargs)

    return forward


def _patch(stack, owner, key, new, *extra_ledgers):
    old = vars(owner).get(key, _missing)
    # Parent providers check the identity of the effective hook.
    # Retain their original uninstall targets and restore only owned hooks.
    records = []
    for ledger in (g32._patches, g32.base._patches, *extra_ledgers):
        for i, row in enumerate(ledger):
            if row[0] is owner and row[1] == key:
                entry = (*row[:3], new)
                ledger[i] = entry
                records.append((ledger, i, row, entry))

    @stack.callback
    def restore():
        _patches.pop()
        for ledger, i, row, entry in records:
            if i < len(ledger) and ledger[i] is entry:
                ledger[i] = row
        if getattr(owner, key, _missing) is new:
            if old is _missing:
                delattr(owner, key)
            else:
                setattr(owner, key, old)

    _patches.append((owner, key, new))
    setattr(owner, key, new)


def _install_pr2d_attention(stack):
    from gb300_speedup_lab.walnut_h4k4_lab import g28_flagship_v3_compat_fast_teacher_sm103 as g28

    ledgers = ()
    if triton is not None:
        from gb300_speedup_lab.walnut_h4k4_lab import g29_400m_sub900_hyena_conv_attn_sm103 as g29

        require_mask = g29._require_causal_mask

        @wraps(require_mask)
        def require_unpacked_mask(module, lq, lkv, kwargs):
            external = kwargs.get("external_kv")
            if external is not None and getattr(external[0], "_topk_geometry", None) is not None:
                # Native forward validates the grid and intersects the caller
                # mask with causality using the producer's stride and top-k.
                return
            return require_mask(module, lq, lkv, kwargs)

        _patch(stack, g29, "_require_causal_mask", require_unpacked_mask)
        ledgers = (g29._slots,)

    # G28-A1 binds per instance. Adapt only its QKV slot, including leases
    # acquired after G35 installation, without replacing any instance methods.
    call = g28._G28Bound.__call__

    @wraps(call)
    def call_pr2d(bound, *args, **kwargs):
        if bound._slot_key[1] == "_forward_from_qkv" and kwargs.pop("packed_topk", False):
            # The legacy path cannot tag the returned K geometry and V layout.
            owner = bound.__self__
            return type(owner)._forward_from_qkv(owner, *args, packed_topk=True, **kwargs)
        return call(bound, *args, **kwargs)

    _patch(stack, g28._G28Bound, "__call__", call_pr2d, *ledgers)


def g35_status():
    with g32._lock:
        parent = g32.g32_status()
        active = bool(_patches) and parent["active"] and all(getattr(o, k, None) is new for o, k, new in _patches)
        return {
            "installed": _stack is not None,
            "active": active,
            "triton": triton is not None,
            "stack": (*parent["stack"], _WAVE) if active else (),
            "patches": [f"{o.__name__}.{k}" for o, k, _ in _patches],
        }


def install_g35_pr2c_a1d_speed_and_midbranch_vram(
    model=None,
    *,
    checkpoint_mid=True,
    checkpoint_presence=True,
    checkpoint_decoder=False,
):
    """Layer on G32 v4 once per process. Requires PR-2C or PR-2D.

    Set checkpoint_decoder=True to trade extra recomputation for lower peak VRAM.
    """
    global _stack
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("model must be an nn.Module or None")
    with g32._lock, g32.base._lock:
        if _stack is not None:
            if not g35_status()["active"]:
                raise RuntimeError("G35 provider changed while installed")
            return g35_status()
        if not g32._PR2C:
            return dict(g35_status(), reason="PR-2C or PR-2D object_bank_v1 required")
        from second_opt.vos import models

        with ExitStack() as stack:
            if not g32.g32_status()["installed"]:
                g32.install_g32_pr2b_full_stack(model)
                stack.callback(g32.uninstall_g32_pr2b_tbank1_amp_vram_and_stack)
            if not g32.g32_status()["active"] or g32._negative_step_pr2c is not _original_step:
                raise RuntimeError("inactive or modified G32 provider")
            if _PR2D:
                if g32._update_object_bank_post_chunk is not _original_writer:
                    raise RuntimeError("modified G32 writer")
                _patch(stack, g32, "_update_object_bank_post_chunk", _update_object_bank_post_chunk)
                _install_pr2d_attention(stack)
            _patch(stack, g32, "_negative_step_pr2c", _step)
            _patch(
                stack,
                bank,
                "compute_objbank_writer_aux_loss",
                compute_objbank_writer_aux_loss,
            )
            _patch(
                stack,
                bank.RevisedTBank1MidBranch,
                "forward",
                _region(_mid, "mid", checkpoint_mid),
            )
            _patch(
                stack,
                bank.DecoupledPresenceHead,
                "forward",
                _region(_presence, "presence", checkpoint_presence),
            )
            if checkpoint_decoder:
                decoder = models.SimpleFPNSkipDecoderV2
                _patch(stack, decoder, "forward", _region(decoder.forward, "decoder", True))
            _stack = stack.pop_all()
        return g35_status()


def uninstall_g35_pr2c_a1d_speed_and_midbranch_vram():
    global _stack
    with g32._lock, g32.base._lock:
        if _stack is not None:
            stack, _stack = _stack, None
            stack.close()
        return g35_status()


install_g35_pr2c_full_stack = install_g35_pr2c_a1d_speed_and_midbranch_vram
_ARMS = g32._ARMS
_PROVENANCE = ("seed", "mode", "parameters", "graft_tensors", "chunk_carry_len")
_REVISION = "6ae40c5" if _PR2D else "716ce78"
_HARNESS = _ROOT / "cache/tmp_g31_tbank1/profile_pr2b.py"
_PYTEST_FIELDS = (
    "pytest_cpu_pr2d",
    "pytest_cpu_pr2c",
    "pytest_cpu_pr2b",
    "pytest_cpu_fv3",
    "pytest_cpu_b300",
    "pytest_cpu_pr2c_ufv3",
    "pytest_cpu_pr2d_ufv3",
    "pytest_gpu1_pr2c",
    "pytest_gpu1_pr2d",
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify_source():
    from second_opt.vos import models, object_bank_v1

    if not g32._PR2C or bank is not object_bank_v1:
        raise RuntimeError("G32 must be imported against PR-2C or PR-2D")
    for module, filename, pr2d, pr2c in (
        (
            bank,
            "object_bank_v1.py",
            "1910b098eb42350da6630d818fce2a3f46d52a21615c8dbf6cf3e4e8f6a9c4c4",
            "29212d73c00efa1ea85e6a2f9e139de0f8f37652bcc9e09c511b80b368d6f886",
        ),
        (
            models,
            "models.py",
            "cef993a07f687d0c1d54d72fd1aec3bc0778a816b13d66fb9916d4fe91bc01de",
            "e7eb007b881f95fd402b2eeebb366b8dc581f8f293725c9d07a3d7777f51c791",
        ),
        (
            attention_3d,
            "attention_3d.py",
            "7f6a35fc873f0cbce37a96ca0738c459c40554d3d13bb8930ce3d922aafac283",
            "89f5627548bcc6a386091bc72e4cf9824ea8495cb89af1620ab95c9465d0c1dd",
        ),
    ):
        digest = pr2d if _PR2D else pr2c
        path = Path(module.__file__).resolve()
        if path != _SRC / "second_opt/vos" / filename or _sha(path) != digest:
            release = "PR-2D" if _PR2D else "PR-2C"
            raise RuntimeError(f"expected exact {release} {_REVISION} source for {filename}, got {path}")
    if _sha(g32.__file__) != "53d8f6d1a06b615710f566c1eca266eb4d249ba4cf0d7ec4c7096a8dfa9cf447":
        raise RuntimeError("expected G32 v4")


def _load_harness(path):
    _verify_source()
    spec = importlib.util.spec_from_file_location("phase_one", path)
    h = importlib.util.module_from_spec(spec)
    before = sys.path.copy()
    try:
        spec.loader.exec_module(h)
    finally:
        sys.path[:] = before
    h.ROOT, h.SRC, h.BANK = _SRC.parent, _SRC, _SRC / "second_opt/vos/object_bank_v1.py"
    if (h.HW, h.T, h.MBS, h.GA) != (1024, 16, 2, 2):
        raise RuntimeError("expected 1024:16 mbs=2 ga=2")
    for arm in _ARMS:
        if int(h.spec(arm)["chunk_carry_len"]) != 3:
            raise RuntimeError("expected three consecutive chunks")
    return h


def _worker(args):
    from unittest.mock import patch

    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._functorch import config

    h = _load_harness(args.harness)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("paired training requires sm_103")
    h.PROFILE_ARM, h.ITERS, h.WARMUP = None, args.iters, args.warmup
    apply = walnut.apply_walnut_fast_stack_v1
    with ExitStack() as stack:

        def stacked(model, *a, **kw):
            handle = apply(model, *a, **kw)
            g32.install_g32_pr2b_full_stack(model)
            stack.callback(g32.uninstall_g32_pr2b_tbank1_amp_vram_and_stack)
            if args.variant == "g35":
                install_g35_pr2c_full_stack(model)
                stack.callback(uninstall_g35_pr2c_a1d_speed_and_midbranch_vram)
            return handle

        with (
            patch.object(walnut, "apply_walnut_fast_stack_v1", stacked),
            config.patch(backward_pass_autocast="off"),
        ):
            result = h.run_arm(args.worker, False)
        status = g35_status() if args.variant == "g35" else g32.g32_status()
        if not status["active"] or "G28-C1" not in status["stack"]:
            raise RuntimeError(f"incomplete stack {status}")
        _verify_source()
        print(
            "G35_RESULT " + json.dumps(dict(result, waves=status["stack"]), allow_nan=False),
            flush=True,
        )


def _compare(arm, baseline, fast):
    for key in _PROVENANCE:
        expected = str if key == "mode" else int
        if type(baseline.get(key)) is not expected or type(fast.get(key)) is not expected or baseline[key] != fast[key]:
            raise RuntimeError(f"{arm} missing or mismatched {key}")
    if baseline["mode"] != arm.split("_", 1)[1] or baseline["chunk_carry_len"] != 3:
        raise RuntimeError(f"incorrect workload for {arm}")
    if baseline["parameters"] <= 0 or baseline["graft_tensors"] <= 0:
        raise RuntimeError("empty model or graft")
    for row in (baseline, fast):
        for key in ("median_ms_per_step", "peak_alloc_GiB"):
            if not math.isfinite(row[key]) or row[key] <= 0:
                raise RuntimeError(f"invalid {key}")
    saved = baseline["peak_alloc_GiB"] - fast["peak_alloc_GiB"]
    delta = fast["median_ms_per_step"] - baseline["median_ms_per_step"]
    return {
        "g32": baseline,
        "g35": fast,
        "saved_GiB": saved,
        "delta_ms_median": delta,
        "speedup": baseline["median_ms_per_step"] / fast["median_ms_per_step"],
    }


def _bench(args):
    _verify_source()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("paired training requires sm_103")
    module = Path(__file__).resolve()
    tests = module.parent / "tests" / ("test_" + module.name)
    report = dict(
        version=_VERSION,
        wave=_WAVE,
        source=str(_SRC),
        source_commit=_REVISION,
        stale_sections=[],
        gpu=torch.cuda.get_device_name(),
        warmup=args.warmup,
        iters=args.iters,
        files_sha256={
            "module": _sha(module),
            "tests": _sha(tests),
            "g32": _sha(g32.__file__),
            "harness": _sha(args.harness),
            "bank": _sha(bank.__file__),
            "models": _sha(_SRC / "second_opt/vos/models.py"),
            "attention_3d": _sha(attention_3d.__file__),
        },
        arms={},
        audit_sm103a=audit_sm103a(),
        **{k: getattr(args, k) for k in _PYTEST_FIELDS},
    )
    for arm in _ARMS:
        pair = []
        for variant in ("g32", "g35"):
            cmd = [
                sys.executable,
                "-B",
                str(module),
                "--worker",
                arm,
                "--variant",
                variant,
                "--harness",
                str(args.harness.resolve()),
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.iters),
            ]
            with subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            ) as proc:
                rows = []
                for line in proc.stdout:
                    if line.startswith("G35_RESULT "):
                        rows.append(json.loads(line.split(" ", 1)[1]))
                    else:
                        print(line, end="", file=sys.stderr, flush=True)
                if proc.wait() or len(rows) != 1:
                    raise RuntimeError(f"{arm} {variant} worker failed")
                pair.append(rows[0])
        report["arms"][arm] = _compare(arm, *pair)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--bench", action="store_true")
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=("g32", "g35"), help=argparse.SUPPRESS)
    parser.add_argument("--harness", type=Path, default=_HARNESS)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--output", type=Path)
    for key in _PYTEST_FIELDS:
        parser.add_argument(
            "--" + key.replace("_", "-"),
            default=None,
            help="pytest summary, null if unreported",
        )
    args = parser.parse_args()
    if args.warmup < 0 or args.iters <= 0:
        parser.error("expected nonnegative warmup and positive iters")
    if args.worker:
        if not args.variant:
            parser.error("--worker requires --variant")
        return _worker(args)
    data = json.dumps(audit_sm103a() if args.audit else _bench(args), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
