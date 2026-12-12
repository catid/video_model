"""G36-PR2E-MasterStack v4, layered on G35 v2.

Install before DDP/compile and uninstall in reverse order. G32 seeds a detached
snapshot. G36 checks recovered anchors and advances only the new frontier.
PR-2C/D/E reserve prov_pos_* for checkpoint compatibility and never enqueue.
The suffix kernels operate on private outputs, one writer per object.

Use --audit for offline sm_103a assembly or --bench for paired v270 runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import struct
import subprocess
import sys
from collections.abc import Mapping
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2e_src/src"
_WAVE = "G36-PR2E-MasterStack"
_VERSION = "v4"
_REVISION = "81d66ac"

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if __name__ == "__main__" and importlib.util.find_spec("second_opt") is None:
    sys.path.append(str(_SRC))

from gb300_speedup_lab.walnut_h4k4_lab import (
    g35_pr2c_a1d_speed_and_midbranch_vram_sm103 as g35,
)

g32, bank, triton = g35.g32, g35.bank, g35.triton
_PR2D = g35._PR2D
_PR2E = _PR2D and hasattr(g35.attention_3d.FlashAttention3D, "_dense_causal_mask")
_bf16_reference = g32._bf16
_mid_reference = g32._mid_write
_parts_reference = g32._parts_write
_decoder_reference = g32._decoder_write
_step_reference = g35._step
_purge_reference = g35._purge_anchor_conflicts
_writer_reference = g35._update_object_bank_post_chunk
_FIELDS = (
    "recent_protos",
    "recent_qual",
    "recent_step",
    "recent_valid",
    "long_protos",
    "long_qual",
    "long_step",
    "long_valid",
    "global_frame_step",
    "occ_streak",
)
_f, _b, _l = torch.float32, torch.bool, torch.int64
_empty = g35._empty

if triton is not None:
    import triton.language as tl

    from gb300_speedup_lab.walnut_h4k4_lab.g31_pr2b_tbank1_sm103 import (
        _first_min,
        _propagating_max,
    )

    @triton.jit
    def _normalize(x, QUEUE: tl.constexpr = False):
        if QUEUE:
            # G35 assigns one lane per component, reducing each warp by
            # XOR distances 16..1 and the four partials by 2, 1. Here the
            # selected row inherits the slot matrix's vectorized layout.
            partials = tl.sum(tl.reshape(x * x, (4, 8, 4)), 1)
            sq = tl.sum(tl.sum(partials, 1), 0)
        else:
            sq = tl.sum(x * x, 0)
        ok = (sq > 1.0e-12) & (sq < float("inf"))
        norm = tl.sqrt_rn(tl.where(ok, sq, 1.0))
        return tl.where(ok, tl.div_rn(x, norm), 0.0), ok & (norm > 1.0e-6)

    @triton.jit
    def _positive_kernel(
        Unit,
        Good,
        Mass,
        Eligible,
        Occ,
        Quality,
        Anchors,
        Valid,
        Pos,
        Tick,
        Admit,
        LongOK,
        Confident,
        T,
        D,
        A,
    ):
        f = tl.program_id(0)
        j = tl.arange(0, 128)
        i = tl.arange(0, 8)
        col = f * D + j
        unit = tl.load(Unit + col, j < D, 0.0)
        good = tl.load(Good + f).to(tl.int1)
        # Triton otherwise rounds decimal literals through fp32, moving the PR-2D cutoffs.
        enough = tl.load(Mass + f).to(tl.float64) > tl.full((), 0.001, tl.float64)
        tick = tl.load(Eligible + f).to(tl.int1) & (~enough | good)
        pos = tl.where(tick & enough, unit, 0.0)
        row = (f // T) * A + i
        live = tl.load(Valid + row, i < A, 0).to(tl.int1)
        anchors = tl.load(
            Anchors + row[:, None] * D + j[None, :],
            live[:, None] & (j < D)[None, :],
            0.0,
        )
        sims = tl.sum(anchors * pos[None, :], 1)
        anchor = tl.reduce(tl.where(live, sims, -1.0), 0, _propagating_max).to(
            tl.float64
        )
        occ = tl.load(Occ + f)
        q = tl.load(Quality + f)
        accept = (
            tick
            & enough
            & (occ >= tl.full((), 0.48, tl.float64))
            & (q >= tl.full((), 0.42, tl.float64))
            & (anchor >= tl.full((), 0.30, tl.float64))
        )
        tl.store(Pos + col, pos, j < D)
        tl.store(Tick + f, tick)
        tl.store(Admit + f, accept)
        tl.store(
            LongOK + f,
            accept
            & (occ >= tl.full((), 0.58, tl.float64))
            & (q >= 0.50)
            & (anchor >= tl.full((), 0.42, tl.float64)),
        )
        tl.store(
            Confident + f,
            tick
            & enough
            & (occ >= tl.full((), 0.55, tl.float64))
            & (anchor >= tl.full((), 0.45, tl.float64)),
        )

    @triton.jit
    def _recent_kernel(
        Bank,
        Qual,
        Step,
        Live,
        Clock,
        Streak,
        Pos,
        Quality,
        Tick,
        Admit,
        OB,
        OQ,
        OS,
        OL,
        OC,
        OR,
        T,
        D,
        R,
    ):
        # Count accepted frames backwards. Only the final R sources are read.
        b = tl.program_id(0)
        i = tl.arange(0, 8)
        j = tl.arange(0, 128)
        clock = tl.load(Clock + b)
        streak = tl.load(Streak + b)
        src = tl.full((8,), -1, tl.int32)
        count = tl.full((), 0, tl.int32)
        missed = tl.full((), 0, tl.int32)
        for u in range(T):
            t = T - 1 - u
            f = b * T + t
            admit = tl.load(Admit + f).to(tl.int1)
            tick = tl.load(Tick + f).to(tl.int1)
            src = tl.where(admit & (i == R - 1 - count), t, src)
            count += admit.to(tl.int32)
            missed += ((count == 0) & tick).to(tl.int32)
        tl.store(OC + b, clock + T)
        tl.store(OR + b, missed + tl.where(count > 0, 0, streak))
        keep = (i < R) & (src < 0)
        take = (i < R) & (src >= 0)
        old = b * R + i + count
        new = b * T + src
        dst = b * R + i
        prior = tl.load(
            Bank + old[:, None] * D + j[None, :], keep[:, None] & (j < D)[None, :], 0.0
        )
        cand = tl.load(
            Pos + new[:, None] * D + j[None, :], take[:, None] & (j < D)[None, :], 0.0
        )
        tl.store(
            OB + dst[:, None] * D + j[None, :],
            tl.where(take[:, None], cand, prior),
            (i < R)[:, None] & (j < D)[None, :],
        )
        q = tl.load(Qual + old, keep, 0.0)
        new_q = tl.load(Quality + new, take, 0.0).to(tl.float32)
        tl.store(OQ + dst, tl.where(take, new_q, q), i < R)
        step = tl.load(Step + old, keep, 0)
        tl.store(OS + dst, tl.where(take, clock + src + 1, step), i < R)
        tl.store(OL + dst, take | tl.load(Live + old, keep, 0).to(tl.int1), i < R)

    @triton.jit
    def _long_kernel(
        Bank,
        Qual,
        Step,
        Live,
        Clock,
        Pos,
        Quality,
        LongOK,
        OB,
        OQ,
        OS,
        OL,
        T,
        D,
        L,
        Gap,
    ):
        b = tl.program_id(0)
        i = tl.arange(0, 8)
        j = tl.arange(0, 128)
        row = b * L + i
        off = row[:, None] * D + j[None, :]
        mask = (i < L)[:, None] & (j < D)[None, :]
        x = tl.load(Bank + off, mask, 0.0)
        q = tl.load(Qual + row, i < L, 0.0)
        step = tl.load(Step + row, i < L, 0)
        live = tl.load(Live + row, i < L, 0).to(tl.int1)
        clock = tl.load(Clock + b)
        # Carry the eight slots in registers. Avoid an L x L x D tile by
        # streaming one Gram column at a time, including after replacement.
        for t in range(T):
            f = b * T + t
            now = clock + t + 1
            c = tl.load(Pos + f * D + j, j < D, 0.0)
            new_q = tl.load(Quality + f)
            enabled = tl.load(LongOK + f).to(tl.int1)
            last = tl.max(tl.where(live, step, -9223372036854775807), 0)
            size = tl.sum(live.to(tl.int32), 0)
            sim = tl.sum(x * c[None, :], 1)
            peak = tl.reduce(tl.where(live, sim, -float("inf")), 0, _propagating_max)
            novelty = 1.0 - tl.where(size > 0, peak, 0.0).to(tl.float64)
            nearest = tl.full((8,), -1.0, tl.float32)
            for k in range(L):
                ref = tl.sum(tl.where((i == k)[:, None], x, 0.0), 0)
                dot = tl.sum(x * ref[None, :], 1)
                nearest = tl.maximum(nearest, tl.where(i == k, -1.0, dot))
            utility = q * tl.maximum(1.0 - nearest, 0.05)
            cost = tl.where(i < L, tl.where(live, utility, -float("inf")), float("inf"))
            better = (size < L) | (new_q * novelty > tl.min(cost, 0).to(tl.float64))
            allowed = (
                enabled
                & ((size == 0) | (now - last >= Gap))
                & (novelty >= tl.full((), 0.06, tl.float64))
                & better
            )
            write = (allowed & (i == _first_min(cost, i))) != 0
            x = tl.where(write[:, None], c[None, :], x)
            q = tl.where(write, new_q.to(tl.float32), q)
            step = tl.where(write, now, step)
            live = live | write
        tl.store(OB + off, x, mask)
        tl.store(OQ + row, q, i < L)
        tl.store(OS + row, step, i < L)
        tl.store(OL + row, live, i < L)

    @triton.jit
    def _parts_kernel(
        Slow, Anchor, Valid, Raw, Mass, Total, Quality, Eligible, RateBits, Out, T, P, D
    ):
        row = tl.program_id(0)
        b = row // P
        j = tl.arange(0, 128)
        off = row * D + j
        x = tl.load(Slow + off, j < D, 0.0)
        imm = tl.load(Anchor + off, j < D, 0.0)
        live = tl.load(Valid + row).to(tl.int1)
        rate = tl.cast(tl.cast(RateBits, tl.int64), tl.float64, bitcast=True)
        for t in range(T):
            f = b * T + t
            part = f * P + row % P
            raw = tl.load(Raw + part * D + j, j < D, 0.0)
            cand, _ = _normalize(raw)
            sim = tl.sum(cand * imm, 0).to(tl.float64)
            quality = tl.load(Quality + f)
            ok = (
                live
                & tl.load(Eligible + f).to(tl.int1)
                & (quality >= tl.full((), 0.70, tl.float64))
            )
            ok = (
                ok
                & (tl.load(Total + f) > 0.25)
                & (tl.load(Mass + part).to(tl.float64) > tl.full((), 0.05, tl.float64))
            )
            alpha = quality * rate
            blend, _ = _normalize(
                (1.0 - alpha).to(tl.float32) * x + alpha.to(tl.float32) * cand
            )
            x = tl.where(ok & (sim >= tl.full((), 0.70, tl.float64)), blend, x)
        tl.store(Out + off, x, j < D)

    @triton.jit
    def _mine_kernel(
        Unit,
        Good,
        Mass,
        Center,
        Pos,
        Tick,
        Confident,
        Anchors,
        Valid,
        Cap,
        ThresholdBits,
        Neg,
        Centroid,
        Mine,
        T,
        D,
        A,
    ):
        f = tl.program_id(0)
        i = tl.arange(0, 8)
        j = tl.arange(0, 128)
        row = (f // T) * A + i
        off = f * D + j
        neg = tl.load(Unit + off, j < D, 0.0)
        good = tl.load(Good + f).to(tl.int1)
        pos = tl.load(Pos + off, j < D, 0.0)
        live = tl.load(Valid + row, i < A, 0).to(tl.int1)
        anchor = tl.load(
            Anchors + row[:, None] * D + j[None, :],
            live[:, None] & (j < D)[None, :],
            0.0,
        )
        sims = tl.sum(neg[None, :] * anchor, 1)
        valid = tl.max(live.to(tl.int32), 0) > 0
        safe = tl.min((~live | (sims <= Cap)).to(tl.int32), 0) > 0
        threshold = tl.cast(tl.cast(ThresholdBits, tl.int64), tl.float64, bitcast=True)
        collide = tl.sum(neg * pos, 0).to(tl.float64) >= threshold
        mass = tl.load(Mass + f)
        ok = (
            tl.load(Tick + f).to(tl.int1)
            & good
            & valid
            & safe
            & (mass.to(tl.float64) > tl.full((), 0.01, tl.float64))
        )
        tl.store(Mine + f, ok & ~(tl.load(Confident + f).to(tl.int1) & collide))
        tl.store(Neg + off, neg, j < D)
        for k in tl.static_range(2):
            tl.store(
                Centroid + f * 2 + k,
                tl.div_rn(
                    tl.load(Center + f * 2 + k, ok, 0.0), tl.where(ok, mass, 1.0)
                ),
            )

    @triton.jit
    def _frontier_kernel(Mask, Logit, Clean, Eligible, Pixels, T, N):
        # Read each raw frontier pixel once. Infinities must fail eligibility
        # before sigmoid turns them into plausible foreground evidence.
        row = tl.program_id(0)
        col = tl.arange(0, 512)
        finite = tl.full((512,), 1, tl.int1)
        for start in range(0, Pixels, 512):
            off = start + col
            x = tl.load(Mask + row * Pixels + off, off < Pixels, 0.0)
            finite = finite & (tl.abs(x) < float("inf"))
        idx = (row // N) * T + T - N + row % N
        z = tl.load(Logit + idx)
        ok = (tl.min(finite.to(tl.int32), 0) != 0) & (tl.abs(z) < float("inf"))
        tl.store(Clean + idx, tl.where(ok, tl.maximum(-20.0, tl.minimum(z, 20.0)), 0.0))
        tl.store(Eligible + row, ok)

    @triton.jit
    def _purge_kernel(
        Bank,
        Live,
        Value,
        Age,
        Loc,
        Sims,
        Recovered,
        OB,
        OL,
        OV,
        OA,
        OLoc,
        Slots,
        D,
        A,
        HasLoc,
        Cap,
    ):
        row = tl.program_id(0)
        i = tl.arange(0, 8)
        j = tl.arange(0, 128)
        check = tl.load(Recovered + (row // Slots) * A + i, i < A, 0).to(tl.int1)
        score = tl.load(Sims + row * A + i, i < A, 0.0)
        live = tl.load(Live + row).to(tl.int1)
        drop = live & (tl.max((check & (score > Cap)).to(tl.int32), 0) != 0)
        v = tl.load(Bank + row * D + j, j < D, 0.0)
        tl.store(OB + row * D + j, tl.where(drop, 0.0, v), j < D)
        tl.store(OL + row, live & ~drop)
        tl.store(OV + row, tl.where(drop, 0, tl.load(Value + row)))
        tl.store(OA + row, tl.where(drop, 0, tl.load(Age + row)))
        if HasLoc != 0:
            for k in tl.static_range(2):
                c = tl.load(Loc + 2 * row + k)
                tl.store(OLoc + 2 * row + k, tl.where(drop, 0.0, c))

    @triton.jit
    def _decoder_kernel(
        Bank,
        Strength,
        Valid,
        Cand,
        Mass,
        Sim,
        Eligible,
        FG,
        OB,
        OS,
        OV,
        T,
        Slots,
        D,
        Decay,
        CapBits,
    ):
        b = tl.program_id(0)
        i = tl.arange(0, 8)
        j = tl.arange(0, 64)
        row = b * Slots + i
        strength = tl.load(Strength + row, i < Slots, 0.0)
        live = tl.load(Valid + row, i < Slots, 0).to(tl.int1)
        src = tl.full((8,), -1, tl.int32)
        cap = tl.cast(tl.cast(CapBits, tl.int64), tl.float64, bitcast=True)
        fg = tl.load(FG + b).to(tl.int1)
        for t in range(T):
            f = b * T + t
            strength *= Decay
            live = live & (strength >= 0.15)
            keep = fg & tl.load(Eligible + f).to(tl.int1)
            keep = keep & (
                tl.load(Mass + f).to(tl.float64) > tl.full((), 0.01, tl.float64)
            )
            keep = keep & ~(tl.load(Sim + f).to(tl.float64) > cap)
            cost = tl.where(
                i < Slots, tl.where(live, strength, -float("inf")), float("inf")
            )
            write = (keep & (i == _first_min(cost, i))) != 0
            src = tl.where(write, f, src)
            strength = tl.where(write, 1.0, strength)
            live = live | write
        # Only materialize the last surviving write to each slot.
        mask = (i < Slots)[:, None] & (j < D)[None, :]
        off = row[:, None] * D + j[None, :]
        old = tl.load(Bank + off, mask, 0.0)
        new = tl.load(
            Cand + src[:, None] * D + j[None, :], mask & (src >= 0)[:, None], 0.0
        )
        tl.store(OB + off, tl.where((src >= 0)[:, None], new, old), mask)
        tl.store(OS + row, strength, i < Slots)
        tl.store(OV + row, live, i < Slots)

    @triton.jit
    def _queue_kernel(
        DB,
        DV,
        DS,
        DA,
        QB,
        QV,
        QC,
        QA,
        XY,
        Pos,
        Cancel,
        Neg,
        Center,
        Mine,
        Anchors,
        Valid,
        ODB,
        ODV,
        ODS,
        ODA,
        OQB,
        OQV,
        OQC,
        OQA,
        OXY,
        T,
        D,
        M,
        P,
        A,
        Threshold,
        Decay,
        TTL,
        Minimum,
        Cap,
    ):
        # A single program owns both queues for the entire suffix. Resolve all
        # decisions against the aged state before publishing either update.
        b = tl.program_id(0)
        i = tl.arange(0, 8)
        j = tl.arange(0, 128)
        di, qi = b * M + i, b * P + i
        doff = di[:, None] * D + j[None, :]
        qoff = qi[:, None] * D + j[None, :]
        dm = (i < M)[:, None] & (j < D)[None, :]
        qm = (i < P)[:, None] & (j < D)[None, :]
        db = tl.load(DB + doff, dm, 0.0)
        qb = tl.load(QB + qoff, qm, 0.0)
        dv = tl.load(DV + di, i < M, 0).to(tl.int1)
        qv = tl.load(QV + qi, i < P, 0).to(tl.int1)
        ds = tl.load(DS + di, i < M, 0.0)
        da = tl.load(DA + di, i < M, 0)
        count = tl.load(QC + qi, i < P, 0)
        age = tl.load(QA + qi, i < P, 0)
        y = tl.load(XY + 2 * qi, i < P, 0.0)
        x = tl.load(XY + 2 * qi + 1, i < P, 0.0)
        ai = b * A + i
        active = tl.load(Valid + ai, i < A, 0).to(tl.int1)
        anc = tl.load(
            Anchors + ai[:, None] * D + j[None, :],
            active[:, None] & (j < D)[None, :],
            0.0,
        )
        for t in range(T):
            f = b * T + t
            pos = tl.load(Pos + f * D + j, j < D, 0.0)
            neg = tl.load(Neg + f * D + j, j < D, 0.0)
            cancel = tl.load(Cancel + f).to(tl.int1)
            mine = tl.load(Mine + f).to(tl.int1) & (tl.max(active.to(tl.int32), 0) != 0)
            cy, cx = tl.load(Center + 2 * f), tl.load(Center + 2 * f + 1)
            da += dv.to(tl.int32)
            age += qv.to(tl.int32)
            ds = tl.where(tl.max(dv.to(tl.int32), 0) != 0, ds * Decay, ds)
            evict = dv & (
                (ds < 0.15) | (cancel & (tl.sum(db * pos[None, :], 1) >= Threshold))
            )
            expire = qv & (
                (age > TTL) | (cancel & (tl.sum(qb * pos[None, :], 1) >= Threshold))
            )
            dv = dv & ~evict
            qv = qv & ~expire
            ds = tl.where(evict, 0.0, ds)
            count = tl.where(expire, 0, count)
            dsims = tl.where(dv, tl.sum(db * neg[None, :], 1), -2.0)
            # The reference promotes the FP32 winner to a Python double.
            hit = tl.max(dsims, 0).to(tl.float64) >= tl.full((), 0.84, tl.float64)
            best = i == _first_min(-dsims, i)
            qsims = tl.sum(qb * neg[None, :], 1)
            dy, dx = y - cy, x - cx
            match = qv & (qsims >= 0.76) & (tl.sqrt_rn(dx * dx + dy * dy) <= 0.60)
            found = tl.max(match.to(tl.int32), 0) != 0
            priority = tl.where(qv, -age.to(tl.float32), -float("inf"))
            cost = tl.where(found, tl.where(match, -qsims, float("inf")), priority)
            slot = i == _first_min(tl.where(i < P, cost, float("inf")), i)
            old = tl.sum(
                tl.where(
                    tl.where(hit, best, slot)[:, None], tl.where(hit, db, qb), 0.0
                ),
                0,
            )
            blend, _ = _normalize(
                tl.where(hit, 0.8, 0.65) * old + tl.where(hit, 0.2, 0.35) * neg,
                QUEUE=True,
            )
            safe = (
                tl.min(
                    (~active | (tl.sum(anc * blend[None, :], 1) <= Cap)).to(tl.int32), 0
                )
                != 0
            )
            # An unsafe reinforcement never falls through to staging.
            reinforce = mine & hit & safe & best
            stage = mine & ~hit & (~found | safe) & slot
            count = tl.where(stage, tl.where(found, count + 1, 1), count)
            promote = stage & found & (count >= Minimum) & (M > 0)
            transfer = tl.max(promote.to(tl.int32), 0) != 0
            weakest = tl.where(i < M, tl.where(dv, ds, -float("inf")), float("inf"))
            insert = transfer & (i == _first_min(weakest, i))
            ds = tl.where(
                insert, 1.0, tl.where(reinforce, tl.minimum(ds + 0.25, 1.0), ds)
            )
            da = tl.where(insert | reinforce, 0, da)
            dv = dv | insert
            db = tl.where(
                (insert | reinforce)[:, None],
                blend[None, :],
                tl.where(evict[:, None], 0.0, db),
            )
            count = tl.where(promote, 0, count)
            age = tl.where(stage, 0, age)
            qv = (qv | stage) & ~promote
            y = tl.where(stage, tl.where(found, 0.5 * y + 0.5 * cy, cy), y)
            x = tl.where(stage, tl.where(found, 0.5 * x + 0.5 * cx, cx), x)
            qb = tl.where(
                stage[:, None],
                tl.where(found, blend, neg)[None, :],
                tl.where(expire[:, None], 0.0, qb),
            )
            qb = tl.where(promote[:, None], 0.0, qb)
        tl.store(ODB + doff, db, dm)
        tl.store(ODV + di, dv, i < M)
        tl.store(ODS + di, ds, i < M)
        tl.store(ODA + di, da, i < M)
        tl.store(OQB + qoff, qb, qm)
        tl.store(OQV + qi, qv, i < P)
        tl.store(OQC + qi, count, i < P)
        tl.store(OQA + qi, age, i < P)
        tl.store(OXY + 2 * qi, y, i < P)
        tl.store(OXY + 2 * qi + 1, x, i < P)

    @triton.jit
    def _pixel_kernel(Logits, Target, Ignore, Clean, Label, Valid, N, HasIgnore):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        mask = i < N
        x = tl.load(Logits + i, mask, 0.0)
        y = tl.load(Target + i, mask, 0.0)
        ignore = tl.load(Ignore + i, mask & (HasIgnore != 0), 0).to(tl.int1)
        tl.store(
            Clean + i,
            tl.where(x == x, tl.minimum(tl.maximum(x, -20.0), 20.0), 0.0),  # noqa: PLR0124
            mask,
        )
        tl.store(Label + i, y.to(tl.int1) & ~ignore, mask)
        tl.store(Valid + i, ~ignore, mask)

    @triton.jit
    def _terms_kernel(
        Pos,
        Neg,
        Prob,
        IoU,
        Visible,
        Valid,
        FG,
        BG,
        Weight,
        Num,
        Den,
        N,
        T,
    ):
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        m = i < N
        pos = tl.load(Pos + i, m, 0.0)
        neg = tl.load(Neg + i, m, 0.0)
        z = tl.load(Prob + i, m, 0.0)
        target = tl.load(IoU + i, m, 0.0)
        vis = tl.load(Visible + i, m, 0).to(tl.int1)
        valid = tl.load(Valid + i, m, 0).to(tl.int1)
        fg = tl.load(FG + i, m, 0).to(tl.int1)
        bg = tl.load(BG + i, m, 0).to(tl.int1) & valid
        eff = fg & vis & ((T == 1) | ((i % T) != 0))
        pair = eff & bg
        w = tl.load(Weight + i, m, 0.0)
        wc = tl.where(eff, w, 0.0)
        wm = tl.where(pair, w, tl.where(~vis & bg, w * 0.5, 0.0))
        wa = tl.where(valid, w, 0.0)
        hinge = tl.maximum(
            tl.where(pair, 0.35 - (pos - neg), neg - 0.15),
            0.0,
            propagate_nan=tl.PropagateNan.ALL,
        )
        delta = tl.abs(z - target)
        err = tl.where(
            delta < 0.1,
            tl.div_rn(0.5 * delta * delta, tl.full((128,), 0.1, tl.float32)),
            delta - 0.05,
        )
        tl.store(Num + i, (1.0 - pos).to(tl.float64) * wc, m)
        tl.store(Num + N + i, hinge.to(tl.float64) * wm, m)
        tl.store(Num + 2 * N + i, err.to(tl.float64) * wa, m)
        tl.store(Den + i, wc, m)
        tl.store(Den + N + i, wm, m)
        tl.store(Den + 2 * N + i, wa, m)

    @triton.jit
    def _terms_grad_kernel(Pos, Neg, Prob, IoU, Den, G, DP, DN, DA, N, VectorEnd):
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        m = i < N
        pos = tl.load(Pos + i, m, 0.0)
        neg = tl.load(Neg + i, m, 0.0)
        diff = tl.load(Prob + i, m, 0.0) - tl.load(IoU + i, m, 0.0)
        wc = tl.load(Den + i, m, 0.0)
        wm = tl.load(Den + N + i, m, 0.0)
        wa = tl.load(Den + 2 * N + i, m, 0.0)
        gc = (wc * tl.load(G)).to(tl.float32)
        gm = (wm * tl.load(G + 1)).to(tl.float32)
        ga = (wa * tl.load(G + 2)).to(tl.float32)
        pair = wc > 0
        # ATen threshold_backward zeros x <= 0 and passes NaN gradients through.
        hp = tl.where(pair & ~((0.35 - (pos - neg)) <= 0.0), gm, 0.0)
        ha = tl.where(~pair & ~((neg - 0.15) <= 0.0), gm, 0.0)
        tl.store(DP + i, -gc - hp, m)
        tl.store(DN + i, ha + hp, m)
        beta = tl.full((128,), 0.1, tl.float32)
        slope = tl.div_rn(ga * diff, beta)
        if VectorEnd >= 0:
            # CPU scalar backward divides the FP32 product by double
            # beta=0.1, which rounds as a multiplication by ten.
            slope = tl.where(
                i < VectorEnd, ga * tl.div_rn(diff, beta), (ga * diff) * 10.0
            )
            da = tl.where(diff <= -beta, -ga, tl.where(diff >= beta, ga, slope))
        else:
            # ATen CUDA uses the product/division even at exactly +/-beta.
            da = tl.where(diff < -beta, -ga, tl.where(diff > beta, ga, slope))
        tl.store(DA + i, da, m)


def _frontier_meta(mask, logits):
    b, n, _, _ = mask.shape
    if not (0 < n <= logits.size(1) and 0 < mask.numel() < 2**31):
        raise ValueError("invalid writer frontier")
    g35._checked([mask, logits], [mask.shape, (b, logits.size(1))], [_f, _f])
    return _empty(logits), mask.new_empty((b, n), dtype=_b)


def _launch_frontier(mask, logits):
    clean, ok = _frontier_meta(mask, logits)
    b, n, h, w = mask.shape
    # Prefix values never enter the writer. Preserve the full window shape
    # because the vectorized ATen sigmoid has a distinct scalar tail.
    clean.zero_()
    _frontier_kernel[(b * n,)](
        mask.contiguous(),
        logits.contiguous(),
        clean,
        ok,
        h * w,
        logits.size(1),
        n,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return clean, ok


@torch.library.custom_op("g36_pr2d::frontier", mutates_args=())
def _frontier(mask: Tensor, logits: Tensor) -> tuple[Tensor, Tensor]:
    if g32._cuda(mask):
        with torch.cuda.device(mask.device):
            return _launch_frontier(mask, logits)
    _frontier_meta(mask, logits)
    n = mask.size(1)
    tail = logits[:, -n:]
    ok = torch.isfinite(tail) & torch.isfinite(mask).all((-2, -1))
    clean = F.pad(
        torch.where(ok, tail, 0.0).clamp(-20.0, 20.0), (logits.size(1) - n, 0)
    )
    return clean, ok.contiguous()


_frontier.register_fake(_frontier_meta)


def _purge_meta(fields, sims, recovered, cap):
    b, m, d = fields[0].shape
    a = recovered.size(1)
    pending = len(fields) == 5
    shapes = [(b, m, d), (b, m), (b, m), (b, m)]
    kinds = [_f, _b, torch.int32 if pending else _f, torch.int32]
    if pending:
        shapes.append((b, m, 2))
        kinds.append(_f)
    g35._checked(
        [*fields, sims, recovered], [*shapes, (b, m, a), (b, a)], [*kinds, _f, _b]
    )
    return list(map(_empty, fields))


def _launch_purge(fields, sims, recovered, cap):
    out = _purge_meta(fields, sims, recovered, cap)
    b, m, d = fields[0].shape
    a = recovered.size(1)
    if not (0 < d <= 128 and 0 < a <= 8):
        raise ValueError("unsupported recovery geometry")
    # The confirmed bank has no centroids. In that case the two unused
    # pointers are valid but the kernel never dereferences them.
    pending = len(fields) == 5
    _purge_kernel[(b * m,)](
        *(x.contiguous() for x in fields[:4]),
        fields[4].contiguous() if pending else sims,
        sims.contiguous(),
        recovered.contiguous(),
        *out[:4],
        out[4] if pending else out[0],
        m,
        d,
        a,
        int(pending),
        float(cap),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g36_pr2d::purge", mutates_args=())
def _purge(
    fields: list[Tensor], sims: Tensor, recovered: Tensor, cap: float
) -> list[Tensor]:
    if g32._cuda(fields[0]) and fields[0].size(2) <= 128 and 0 < recovered.size(1) <= 8:
        with torch.cuda.device(sims.device):
            return _launch_purge(fields, sims, recovered, cap)
    _purge_meta(fields, sims, recovered, cap)
    drop = fields[1] & ((sims > cap) & recovered[:, None, :]).any(-1)
    return [
        x.masked_fill(drop[..., None] if x.ndim == 3 else drop, 0).contiguous()
        for x in fields
    ]


_purge.register_fake(_purge_meta)


def _purge_anchor_conflicts(s, cap, recovered=None):
    anchors = torch.cat((s.prompt_proto, s.immutable_part_protos), 1).transpose(1, 2)
    if recovered is None:
        recovered = torch.cat((s.prompt_valid, s.part_valid), 1)
    for keys in (g35._FIELDS[:4], g35._FIELDS[4:]):
        values = [getattr(s, k) for k in keys]
        if values[1].size(1):
            sims = values[0] @ anchors
            for k, v in zip(
                keys, _purge(values, sims, recovered, float(cap)), strict=True
            ):
                setattr(s, k, v)


def _decoder_meta(bank, strength, valid, cand, mass, sim, eligible, fg, decay, cap):
    b, m, d = bank.shape
    t = cand.size(1)
    if not (0 < m <= 8 and 0 < d <= 64 and 0 < cand.numel() < 2**31):
        raise ValueError("unsupported decoder geometry")
    g35._checked(
        [bank, strength, valid, cand, mass, sim, eligible, fg],
        [(b, m, d), (b, m), (b, m), (b, t, d), (b, t), (b, t), (b, t), (b, 1)],
        [_f, _f, _b, _f, _f, _f, _b, _b],
    )
    return _empty(bank), _empty(strength), _empty(valid)


def _launch_decoder(bank, strength, valid, cand, mass, sim, eligible, fg, decay, cap):
    args = bank, strength, valid, cand, mass, sim, eligible, fg
    out = _decoder_meta(*args, decay, cap)
    b, m, d = bank.shape
    _decoder_kernel[(b,)](
        *(x.contiguous() for x in args),
        *out,
        cand.size(1),
        m,
        d,
        float(decay),
        _bits(cap),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g36_pr2d::decoder", mutates_args=())
def _decoder(
    bank: Tensor,
    strength: Tensor,
    valid: Tensor,
    cand: Tensor,
    mass: Tensor,
    sim: Tensor,
    eligible: Tensor,
    fg: Tensor,
    decay: float,
    cap: float,
) -> tuple[Tensor, Tensor, Tensor]:
    with torch.cuda.device(bank.device):
        return _launch_decoder(
            bank, strength, valid, cand, mass, sim, eligible, fg, decay, cap
        )


_decoder.register_fake(_decoder_meta)


def _decoder_write(s, p, z, score, decay, cap, eligible):
    bank = s.dec_comp_protos
    if (
        bank is None
        or not g32._cuda(bank)
        or bank.size(1) > 8
        or bank.size(2) > 64
        or s.dec_comp_valid is None
        or s.dec_comp_strength is None
        or s.dec_fg_valid is None
        or s.dec_fg_proto is None
    ):
        return _decoder_reference(s, p, z, score, decay, cap, eligible)
    w = (1.0 - p) * (score > 0.35)
    # Match G35's per-frame reduction and rounding before normalization.
    # The chunk writer pools in FP32, but an autocast caller can get BF16.
    frames = w.transpose(0, 1).contiguous()
    mass = torch.cat([frame.sum(-1, keepdim=True) for frame in frames], dim=1)
    pooled = g32._pool(w, z)
    raw = (pooled.float() / mass[..., None]).to(pooled.dtype)
    cand = g32._unit(raw)
    sim = g32._dots(cand, s.dec_fg_proto)
    s.dec_comp_protos, s.dec_comp_strength, s.dec_comp_valid = _decoder(
        bank,
        s.dec_comp_strength,
        s.dec_comp_valid,
        cand,
        mass,
        sim,
        eligible & g32._valid_descriptor(raw),
        s.dec_fg_valid,
        float(decay),
        float(cap),
    )


def _queue_meta(
    fields,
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
    minimum,
    cap,
):
    b, t, d = pos.shape
    if len(fields) != len(g35._FIELDS):
        raise ValueError("expected both negative queues")
    m, p, a = fields[0].size(1), fields[4].size(1), anchors.size(1)
    if not (
        0 < m <= 8
        and 0 < p <= 8
        and 0 < d <= 128
        and 0 < a <= 8
        and 0 < pos.numel() < 2**31
    ):
        raise ValueError("unsupported queue geometry")
    g35._checked(
        [pos, cancel, neg, center, mine],
        [pos.shape, (b, t), pos.shape, (b, t, 2), (b, t)],
        [_f, _b, _f, _f, _b],
    )
    g35._queue_meta(
        (
            *fields,
            pos[:, 0],
            cancel[:, 0],
            neg[:, 0],
            center[:, 0],
            mine[:, 0],
            anchors,
            valid,
        )
    )
    return list(map(_empty, fields))


def _launch_queue(
    fields,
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
    minimum,
    cap,
):
    args = pos, cancel, neg, center, mine, anchors, valid
    scalars = threshold, decay, ttl, minimum, cap
    out = _queue_meta(fields, *args, *scalars)
    b, t, d = pos.shape
    _queue_kernel[(b,)](
        *(v.contiguous() for v in (*fields, *args)),
        *out,
        t,
        d,
        fields[0].size(1),
        fields[4].size(1),
        anchors.size(1),
        *scalars,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g36_pr2d::queue", mutates_args=())
def _queue(
    fields: list[Tensor],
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
    minimum: int,
    cap: float,
) -> list[Tensor]:
    with torch.cuda.device(pos.device):
        return _launch_queue(
            fields,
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
            minimum,
            cap,
        )


_queue.register_fake(_queue_meta)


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
    # G32 calls once per frame on fallback geometries. The fused mid writer
    # hands us the whole suffix, keeping both queues local across frames.
    if pos.ndim == 2:
        pos, cancel, neg, center, mine = (
            x[:, None] for x in (pos, cancel, neg, center, mine)
        )
    if (
        g32._cuda(pos)
        and pos.size(-1) <= 128
        and 0 < anchors.size(1) <= 8
        and 0 < s.drm_valid.size(1) <= 8
        and 0 < s.prov_neg_valid.size(1) <= 8
        and all(-(2**31) <= v < 2**31 for v in (ttl, min_obs))
    ):
        out = _queue(
            [getattr(s, k) for k in g35._FIELDS],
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
        for key, value in zip(g35._FIELDS, out, strict=True):
            setattr(s, key, value)
    else:
        for i in range(pos.size(1)):
            g35._original_step(
                s,
                pos[:, i],
                cancel[:, i],
                threshold,
                decay,
                ttl,
                neg[:, i],
                center[:, i],
                mine[:, i],
                min_obs,
                anchors,
                valid,
                cap,
            )


def update_object_bank_post_chunk(**kwargs):
    return _update_object_bank_post_chunk(replay=g32._replay_active(), **kwargs)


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
    mode = bank.normalize_objbank_mode(mode)
    # G32 handles replay and seeds a single private, detached snapshot.
    s = g35._original_writer(
        replay=replay,
        mode=mode,
        incoming_state=incoming_state,
        mid_out=mid_out,
        dec_out=dec_out,
        mask_logits=mask_logits,
        occ_logits=occ_logits,
        objbank_update_last_n=0,
        **geometry,
    )
    if replay or mode == "none":
        return s
    b, t, k, height, width = mask_logits.shape
    bk = b * k
    n = t - 1 if objbank_update_last_n is None else objbank_update_last_n
    if not isinstance(n, int) or not 0 <= n < t:
        raise ValueError(
            f"objbank_update_last_n={n} must exclude prompt slot zero (T={t})"
        )
    decoder = mode == "decoder_compic2"
    out = dec_out if decoder else mid_out
    if bk == 0 or out is None or (decoder and "writer_tok" not in out):
        return s
    if (
        _PR2D
        and incoming_state is not None
        and mode in ("pos_provisional_drm", "pos_drm_presence")
    ):
        # The snapshot already contains the new seeds. Compare validity with
        # the untouched input before the prompt-only early return.
        recovered = torch.cat((s.prompt_valid, s.part_valid), 1)
        if incoming_state.initialized:
            recovered &= ~torch.cat(
                (incoming_state.prompt_valid, incoming_state.part_valid), 1
            )
        _purge_anchor_conflicts(s, max_anchor_sim_cap, recovered)
    if n == 0:
        return s
    parts = mode == "prompt_parts"
    if decoder or parts:
        s.global_frame_step = s.global_frame_step + n
    if parts and (part_ema_rate <= 0 or not s.part_valid.size(1)):
        return s

    def frames(x):
        x = x.detach().float()
        if x.ndim == 3 and x.shape[1:] == (t, k):
            x = x.transpose(1, 2)
        return x.contiguous().view(bk, t)

    mask = (
        mask_logits.detach()[:, -n:]
        .float()
        .transpose(1, 2)
        .reshape(bk, n, height, width)
    )
    logits = frames(occ_logits)
    if _PR2D:
        logits, eligible = _frontier(mask, logits)
    else:
        finite = torch.isfinite(logits)
        logits = torch.where(finite, logits, 0.0).clamp(-20.0, 20.0)
        eligible = finite[:, -n:]
    occ = logits.sigmoid()[:, -n:]
    iou = occ if pred_iou is None else frames(pred_iou)[:, -n:]
    eligible = eligible & torch.isfinite(iou)
    if not (parts or decoder) or "admit_prob" in out:
        admit = out["admit_prob"].detach().reshape(bk, t)[:, -n:]
        eligible = eligible & torch.isfinite(admit)
    z = out["z_enc" if parts else "writer_tok"].detach()[:, -n:].float()
    h, w, d = z.shape[2:]
    z = z.reshape(bk, n, h * w, d)
    p = F.interpolate(
        mask.sigmoid().reshape(bk * n, 1, height, width), (h, w), mode="area"
    ).view(bk, n, h * w)
    if not parts:
        score = out["s_pos_map"].detach()[:, -n:].float().reshape(bk, n, h * w)
    if decoder:
        _decoder_write(s, p, z, score, drm_decay, max_anchor_sim_cap, eligible)
    else:
        occ, iou = occ.double(), iou.clamp(0.0, 1.0).double()
        if parts:
            _parts_write(s, p, z, 0.5 * occ + 0.5 * iou, part_ema_rate, eligible)
        else:
            quality = 0.4 * occ + 0.35 * iou + 0.25 * admit.float().double()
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
                eligible,
            )
    return s


def _positive_meta(state, raw, mass, eligible, occ, quality, anchors, valid, gap):
    b, t, d = raw.shape
    r, l, a = state[0].size(1), state[4].size(1), anchors.size(1)
    if not (
        0 < d <= 128 and 0 < a <= 8 and r <= 8 and l <= 8 and 0 < raw.numel() < 2**31
    ):
        raise ValueError("unsupported positive writer geometry")
    bt = (b, t)
    g35._checked(
        [*state, raw, mass, eligible, occ, quality, anchors, valid],
        [
            (b, r, d),
            (b, r),
            (b, r),
            (b, r),
            (b, l, d),
            (b, l),
            (b, l),
            (b, l),
            (b,),
            (b,),
            (b, t, d),
            bt,
            bt,
            bt,
            bt,
            (b, a, d),
            (b, a),
        ],
        [
            _f,
            _f,
            _l,
            _b,
            _f,
            _f,
            _l,
            _b,
            _l,
            torch.int32,
            _f,
            _f,
            _b,
            torch.float64,
            torch.float64,
            _f,
            _b,
        ],
    )
    return [*map(_empty, state), _empty(raw), *(_empty(eligible) for _ in range(4))]


def _launch_positive(state, raw, mass, eligible, occ, quality, anchors, valid, gap):
    out = _positive_meta(state, raw, mass, eligible, occ, quality, anchors, valid, gap)
    b, t, d = raw.shape
    s = [x.contiguous() for x in state]
    quality = quality.contiguous()
    _positive_kernel[(b * t,)](
        # The norm of the native [T,BK,D] projection determines the
        # descriptor carried into later training chunks. Keep its ATen tree.
        g32._unit(raw).contiguous(),
        g32._valid_descriptor(raw).contiguous(),
        mass.contiguous(),
        eligible.contiguous(),
        occ.contiguous(),
        quality,
        anchors.contiguous(),
        valid.contiguous(),
        *out[10:],
        t,
        d,
        anchors.size(1),
        num_warps=4,
        enable_fp_fusion=False,
    )
    pos, tick, admit, long_ok, _ = out[10:]
    _recent_kernel[(b,)](
        *s[:4],
        *s[8:],
        pos,
        quality,
        tick,
        admit,
        *out[:4],
        *out[8:10],
        t,
        d,
        s[0].size(1),
        num_warps=4,
        enable_fp_fusion=False,
    )
    if s[4].size(1):
        _long_kernel[(b,)](
            *s[4:9],
            pos,
            quality,
            long_ok,
            *out[4:8],
            t,
            d,
            s[4].size(1),
            gap,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return out


@torch.library.custom_op("g36_pr2d::positive", mutates_args=())
def _positive(
    state: list[Tensor],
    raw: Tensor,
    mass: Tensor,
    eligible: Tensor,
    occ: Tensor,
    quality: Tensor,
    anchors: Tensor,
    valid: Tensor,
    gap: int,
) -> list[Tensor]:
    with torch.cuda.device(raw.device):
        return _launch_positive(
            state, raw, mass, eligible, occ, quality, anchors, valid, gap
        )


_positive.register_fake(_positive_meta)


def _mine_meta(raw, mass, center, pos, tick, confident, anchors, valid, cap, threshold):
    b, t, d = raw.shape
    a = anchors.size(1)
    if not (0 < a <= 8 and 0 < d <= 128 and 0 < raw.numel() < 2**31):
        raise ValueError("unsupported mining geometry")
    g35._checked(
        [raw, mass, center, pos, tick, confident, anchors, valid],
        [raw.shape, (b, t), (b, t, 2), raw.shape, (b, t), (b, t), (b, a, d), (b, a)],
        [_f, _f, _f, _f, _b, _b, _f, _b],
    )
    return _empty(raw), _empty(center), _empty(tick)


def _bits(value):
    # Python float kernel arguments normally specialize to fp32. Use
    # the integer ABI for exact doubles without allocating device scalars.
    return struct.unpack("q", struct.pack("d", value))[0]


def _launch_mine(
    raw, mass, center, pos, tick, confident, anchors, valid, cap, threshold
):
    args = raw, mass, center, pos, tick, confident, anchors, valid
    out = _mine_meta(*args, cap, threshold)
    b, t, d = raw.shape
    _mine_kernel[(b * t,)](
        g32._unit(raw).contiguous(),
        g32._valid_descriptor(raw).contiguous(),
        *(x.contiguous() for x in args[1:]),
        float(cap),
        _bits(threshold),
        *out,
        t,
        d,
        anchors.size(1),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g36_pr2d::mine", mutates_args=())
def _mine(
    raw: Tensor,
    mass: Tensor,
    center: Tensor,
    pos: Tensor,
    tick: Tensor,
    confident: Tensor,
    anchors: Tensor,
    valid: Tensor,
    cap: float,
    threshold: float,
) -> tuple[Tensor, Tensor, Tensor]:
    with torch.cuda.device(raw.device):
        return _launch_mine(
            raw, mass, center, pos, tick, confident, anchors, valid, cap, threshold
        )


_mine.register_fake(_mine_meta)


def _mid_write(
    s,
    p,
    z,
    score,
    occ,
    quality,
    h,
    w,
    ttl,
    decay,
    cap,
    threshold,
    gap,
    min_obs,
    eligible,
):
    if (
        not g32._cuda(z)
        or z.size(-1) > 128
        or s.part_valid.size(1) >= 8
        or max(s.long_valid.size(1), s.recent_valid.size(1)) > 8
        or not -(2**31) <= gap < 2**31
    ):
        return _mid_reference(
            s,
            p,
            z,
            score,
            occ,
            quality,
            h,
            w,
            ttl,
            decay,
            cap,
            threshold,
            gap,
            min_obs,
            eligible,
        )
    anchors = torch.cat((s.prompt_proto, s.immutable_part_protos), 1)
    valid = torch.cat((s.prompt_valid, s.part_valid), 1)
    result = _positive(
        [getattr(s, k) for k in _FIELDS],
        # Keep the individual GEMV and scalar reduction trees used by G35.
        # A batched projection changes the carried FP32 descriptors.
        g32._pool(p, z),
        g32._object_mass(p),
        eligible,
        occ,
        quality,
        anchors,
        valid,
        int(gap),
    )
    for k, v in zip(_FIELDS, result):
        setattr(s, k, v)
    if s.mode == "pos_bank":
        return
    pos, tick, admit, _, confident = result[10:]
    weights = (1.0 - p) * (score > 0.30) * score.relu()
    y = torch.linspace(-1.0, 1.0, h, device=p.device, dtype=_f)
    x = torch.linspace(-1.0, 1.0, w, device=p.device, dtype=_f)
    coords = torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).reshape(-1, 2)
    neg, center, mine = _mine(
        g32._pool(weights, z),
        g32._object_mass(weights),
        g32._pool(weights, coords),
        pos,
        tick,
        confident,
        anchors,
        valid,
        float(cap),
        float(threshold),
    )
    _step(
        s,
        pos,
        admit & confident,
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


def _parts_meta(slow, anchor, valid, raw, mass, total, quality, eligible, rate):
    b, t, p, d = raw.shape
    if not (0 < d <= 128 and 0 < raw.numel() < 2**31):
        raise ValueError("unsupported part geometry")
    g35._checked(
        [slow, anchor, valid, raw, mass, total, quality, eligible],
        [(b, p, d), (b, p, d), (b, p), raw.shape, (b, t, p), (b, t), (b, t), (b, t)],
        [_f, _f, _b, _f, _f, _f, torch.float64, _b],
    )
    return _empty(slow)


def _launch_parts(slow, anchor, valid, raw, mass, total, quality, eligible, rate):
    args = slow, anchor, valid, raw, mass, total, quality, eligible
    out = _parts_meta(*args, rate)
    b, t, p, d = raw.shape
    _parts_kernel[(b * p,)](
        *(x.contiguous() for x in args),
        _bits(rate),
        out,
        t,
        p,
        d,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g36_pr2d::parts", mutates_args=())
def _parts(
    slow: Tensor,
    anchor: Tensor,
    valid: Tensor,
    raw: Tensor,
    mass: Tensor,
    total: Tensor,
    quality: Tensor,
    eligible: Tensor,
    rate: float,
) -> Tensor:
    with torch.cuda.device(raw.device):
        return _launch_parts(
            slow, anchor, valid, raw, mass, total, quality, eligible, rate
        )


_parts.register_fake(_parts_meta)


def _parts_write(s, p, z, quality, rate, eligible):
    if not s.part_valid.size(1):
        return
    if not g32._cuda(z) or z.size(-1) > 128:
        return _parts_reference(s, p, z, quality, rate, eligible)
    anchors = s.immutable_part_protos
    aff = (6.0 * (z @ anchors[:, None].transpose(-1, -2))).softmax(-1)
    weights = p[..., None] * aff
    s.slow_part_protos = _parts(
        s.slow_part_protos,
        anchors,
        s.part_valid,
        weights.transpose(-1, -2) @ z,
        weights.sum(-2),
        p.sum(-1),
        quality,
        eligible,
        float(rate),
    )


def _pixel_meta(logits, target, ignore):
    g35._checked([logits, target, ignore], [logits.shape] * 3, [_f, _b, _b])
    return _empty(logits), _empty(ignore), _empty(ignore)


def _launch_pixels(logits, target, ignore, masked):
    out = _pixel_meta(logits, target, ignore)
    n = logits.numel()
    _pixel_kernel[(triton.cdiv(n, 256),)](
        logits.contiguous(),
        target.contiguous(),
        ignore.contiguous() if masked else out[2],
        *out,
        n,
        int(masked),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g36_pr2d::pixels", mutates_args=())
def _pixels(
    logits: Tensor, target: Tensor, ignore: Tensor, masked: bool
) -> tuple[Tensor, Tensor, Tensor]:
    if g32._cuda(logits):
        with torch.cuda.device(logits.device):
            return _launch_pixels(logits, target, ignore, masked)
    _pixel_meta(logits, target, ignore)
    valid = ~ignore if masked else torch.ones_like(ignore)
    return (
        torch.nan_to_num(logits).clamp_(-20.0, 20.0).contiguous(),
        (target & valid).contiguous(),
        valid.contiguous(),
    )


@_pixels.register_fake
def _pixels_fake(logits, target, ignore, masked):
    return _pixel_meta(logits, target, ignore)


def _terms_meta(pos, neg, prob, target, visible, valid, fg, bg, weight):
    if pos.ndim != 2 or pos.numel() >= 2**29:
        raise ValueError("expected [BK,T] loss inputs")
    g35._checked(
        [pos, neg, prob, target, visible, valid, fg, bg, weight],
        [pos.shape] * 9,
        [_f] * 4 + [_b] * 4 + [torch.float64],
    )
    return weight.new_empty(3), weight.new_empty(3), weight.new_empty(3, pos.numel())


def _launch_terms(*args):
    _, _, den = _terms_meta(*args)
    num = torch.empty_like(den)
    n, t = args[0].numel(), args[0].size(1)
    _terms_kernel[(triton.cdiv(n, 128),)](
        *(x.contiguous() for x in args),
        num,
        den,
        n,
        t,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return num.sum(-1), den.sum(-1), den


def _reference_terms(pos, neg, prob, target, visible, valid, fg, bg, weight):
    eff = visible & fg
    if eff.size(1) > 1:
        eff[:, 0] = False
    pair = eff & bg & valid
    absent = ~visible & bg & valid
    margin = torch.where(pair, F.relu(0.35 - (pos - neg)), F.relu(neg - 0.15))
    loss = torch.stack(
        (
            1.0 - pos,
            margin,
            F.smooth_l1_loss(prob, target, beta=0.1, reduction="none"),
        )
    )
    den = torch.stack((eff, pair.float() + 0.5 * absent.float(), valid)) * weight
    return (loss * den).flatten(1).sum(1), den.flatten(1).sum(1), den.flatten(1)


@torch.library.custom_op("g36_pr2d::terms", mutates_args=())
def _terms(
    pos: Tensor,
    neg: Tensor,
    prob: Tensor,
    target: Tensor,
    visible: Tensor,
    valid: Tensor,
    fg: Tensor,
    bg: Tensor,
    weight: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    args = pos, neg, prob, target, visible, valid, fg, bg, weight
    if g32._cuda(pos):
        with torch.cuda.device(pos.device):
            return _launch_terms(*args)
    _terms_meta(*args)
    return _reference_terms(*args)


_terms.register_fake(_terms_meta)


def _grad_meta(pos, neg, prob, target, den, g):
    g35._checked(
        [pos, neg, prob, target, den, g],
        [pos.shape] * 4 + [(3, pos.numel()), (3,)],
        [_f] * 4 + [torch.float64] * 2,
    )
    return tuple(_empty(pos) for _ in range(3))


def _launch_grad(*args):
    out = _grad_meta(*args)
    n = args[0].numel()
    # ATen's CPU TensorIterator processes two vectors at a time, then
    # a scalar tail. Only the vector loop divides before multiplying by
    # grad_output. CUDA divides the product by FP32 beta throughout.
    vector_end = -1
    if args[0].device.type == "cpu":
        arch = torch.backends.cpu.get_cpu_capability()
        width = {"SVE128": 4, "SVE256": 8, "AVX512": 16, "AVX2": 8}.get(arch, 8)
        vector_end = n - n % (2 * width)
    _terms_grad_kernel[(triton.cdiv(n, 128),)](
        *(x.contiguous() for x in args),
        *out,
        n,
        vector_end,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g36_pr2d::terms_grad", mutates_args=())
def _terms_grad(
    pos: Tensor,
    neg: Tensor,
    prob: Tensor,
    target: Tensor,
    den: Tensor,
    g: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    args = pos, neg, prob, target, den, g
    if g32._cuda(pos):
        with torch.cuda.device(pos.device):
            return _launch_grad(*args)
    _grad_meta(*args)
    gc, gm, ga = (den * g[:, None]).float().view(3, *pos.shape)
    pair = den[0].view_as(pos) > 0
    hp = torch.where(pair & ~((0.35 - (pos - neg)) <= 0), gm, 0.0)
    ha = torch.where(~pair & ~((neg - 0.15) <= 0.0), gm, 0.0)
    da = torch.ops.aten.smooth_l1_loss_backward.default(ga, prob, target, 0, 0.1)
    return -gc - hp, ha + hp, da


_terms_grad.register_fake(_grad_meta)


def _save_terms(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4], output[2])
    ctx.mark_non_differentiable(output[1], output[2])


def _backward(ctx, g, _den, _weights):
    dp, dn, da = _terms_grad(*ctx.saved_tensors, g)
    return dp, dn, da, None, None, None, None, None, None


_terms.register_autograd(_backward, setup_context=_save_terms)
_amp = torch.library.Library("g36_pr2d", "FRAGMENT")
for _name in (
    "frontier",
    "purge",
    "decoder",
    "queue",
    "positive",
    "parts",
    "mine",
    "pixels",
    "terms",
    "terms_grad",
):
    _op = getattr(torch.ops.g36_pr2d, _name).default
    for _device in ("cpu", "cuda"):
        _amp.impl(_name, g32._autocast(_op, _device), "Autocast" + _device.upper())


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
    """G35 label geometry and packed DDP reduction with fused local loss terms."""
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

        source_dict = objbank_aux.get("mid") or objbank_aux.get("dec") or {}
        admit_logit = source_dict.get("admit_logit")
        target = as_btk(target_masks)
        valid_pix = None
        if isinstance(admit_logit, Tensor):
            masked = ignore_pixel_mask is not None
            ignore = (
                as_btk(ignore_pixel_mask).bool()
                if masked
                else torch.empty((), device=dev, dtype=_b).expand_as(target)
            )
            # Traverse dense transposes in storage order, as ATen's
            # nan_to_num does. Forcing logical H,W order first can change
            # both the sigmoid tail and the FP32 reduction tree.
            logits = mask_logits.detach().float()
            order = (0, 1, 2, 3, 4)
            if not logits.is_contiguous():
                # Metadata only. Broadcast and sliced views acquire dense
                # strides when ATen allocates the out-of-place clean buffer.
                strides = torch.empty_like(logits, device="meta").stride()
                order = tuple(sorted(order, key=strides.__getitem__, reverse=True))
            restore = tuple(order.index(i) for i in range(5))
            label = target if target.dtype == _b else target > 0.5
            clean, gt_clean, vp = _pixels(
                logits.permute(order),
                label.permute(order),
                ignore.permute(order),
                masked,
            )
            gt_clean = gt_clean.permute(restore)
            if masked:
                valid_pix = vp.permute(restore)
        else:
            gt_clean = target > 0.5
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
            frame_valid = frame_valid & valid_frame_mask.to(
                device=dev, dtype=torch.bool
            )
        if supervise_frame_mask is not None:
            frame_valid = frame_valid & supervise_frame_mask.to(
                device=dev, dtype=torch.bool
            )
        if unknown_void_frames is not None:
            frame_valid = frame_valid & (
                ~unknown_void_frames.to(device=dev, dtype=torch.bool)
            )
        fv_bkt = frame_valid.repeat_interleave(K, dim=0) & (weights > 0)
        if valid_objects is not None:
            fv_bkt &= valid_objects.reshape(BK, 1).to(device=dev, dtype=torch.bool)
        has_fg = as_bkt(gt_clean.any(dim=(-2, -1)))
        if valid_pix is not None:
            fv_bkt &= as_bkt(valid_pix.any(dim=(-2, -1)))
            if occ_void_absent_guard:
                fv_bkt &= has_fg | as_bkt(valid_pix.all(dim=(-2, -1)))
        gt_vis = fv_bkt & has_fg

        # A missing head contributes an exact zero and cannot receive a gradient.
        blank = zero.expand(BK, T)
        sim_pos_anc = sim_neg_anc = blank
        vis_low = has_bg = torch.zeros_like(gt_vis)
        w_tok = source_dict.get("writer_tok")
        p_proto = source_dict.get("live_prompt_proto")
        p_valid = source_dict.get("live_prompt_valid")
        part_protos = source_dict.get("live_part_protos")
        part_valid = source_dict.get("live_part_valid")

        if (
            isinstance(w_tok, torch.Tensor)
            and isinstance(p_proto, torch.Tensor)
            and isinstance(p_valid, torch.Tensor)
        ):
            Hp, Wp, D_w = int(w_tok.shape[2]), int(w_tok.shape[3]), int(w_tok.shape[4])
            Nw = Hp * Wp
            # Both producers already normalize writer tokens and live anchors.
            w_flat = w_tok.float().reshape(BK, T, Nw, D_w)

            def area(x: torch.Tensor) -> torch.Tensor:
                low = F.interpolate(
                    x.reshape(-1, 1, H, W).float(), size=(Hp, Wp), mode="area"
                )
                return as_bkt(low.reshape(B, T, K, Nw))

            gt_low = area(gt_clean)
            vp_low = (
                area(valid_pix) if valid_pix is not None else torch.ones_like(gt_low)
            )
            fg_w = gt_low
            fg_m = fg_w.sum(dim=-1, keepdim=True)
            vis_low = (
                gt_vis
                & (fg_m.squeeze(-1) > 1e-3)
                & p_valid.reshape(BK, 1).to(device=dev, dtype=torch.bool)
            )

            w_pos = torch.bmm(
                fg_w.reshape(BK * T, 1, Nw), w_flat.reshape(BK * T, Nw, D_w)
            ).reshape(BK, T, D_w) / fg_m.clamp_min(1e-4)
            w_pos = g32._unit(w_pos)

            if isinstance(part_protos, torch.Tensor) and isinstance(
                part_valid, torch.Tensor
            ):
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

            # CompIC2 exposes the same live anchor twice. Preserve G35's
            # native amax backward through both paths to the projection.
            peak = g32._peak_torch if part_protos is p_proto else g32._peak
            sim_pos_anc = peak(torch.bmm(w_pos, anc_all.transpose(1, 2)), anc_val, None)
            bg_w = (vp_low - gt_low).clamp_min(0.0)
            if distractor_mask is not None:
                dm = as_btk(distractor_mask)
                bg_src = area(dm if valid_pix is None else dm * valid_pix)
                bg_w = torch.where(bg_src.sum(-1, keepdim=True) > 1e-3, bg_src, bg_w)

            bg_m = bg_w.sum(dim=-1, keepdim=True)
            has_bg = (
                fv_bkt
                & (bg_m.squeeze(-1) > 1e-3)
                & p_valid.reshape(BK, 1).to(device=dev, dtype=torch.bool)
            )
            w_neg = torch.bmm(
                bg_w.reshape(BK * T, 1, Nw), w_flat.reshape(BK * T, Nw, D_w)
            ).reshape(BK, T, D_w) / bg_m.clamp_min(1e-4)
            w_neg = g32._unit(w_neg)
            sim_neg_anc = peak(torch.bmm(w_neg, anc_all.transpose(1, 2)), anc_val, None)

        prob = true_iou = blank
        if isinstance(admit_logit, Tensor):
            # Native sigmoid and spatial sums preserve ATen's FP32 rounding.
            pred = clean.contiguous().sigmoid_()
            if masked:
                pred.mul_(vp)
            spatial = (restore[3], restore[4])
            remaining = tuple(i for i in order if i < 3)
            btk = tuple(remaining.index(i) for i in range(3))
            pred_mass = pred.sum(spatial, dtype=_f).permute(btk)
            inter = (
                pred.mul_(gt_clean.permute(order)).sum(spatial, dtype=_f).permute(btk)
            )
            union = pred_mass - inter + gt_clean.sum((-2, -1), dtype=torch.float32)
            true_iou = as_bkt(inter / union.clamp_min(1e-4)).clamp(0.0, 1.0)
            adm_z = torch.where(fv_bkt, admit_logit.float().reshape(BK, T), 0.0)
            prob = adm_z.sigmoid()

        frame_weights = weights.expand(BK, T)
        num, den, _ = _terms(
            sim_pos_anc,
            sim_neg_anc,
            prob,
            true_iou,
            gt_vis,
            fv_bkt,
            vis_low,
            has_bg,
            frame_weights,
        )
        # A1d must use G35's CUDA BCE reduction and saved FP32 sigmoid
        # slope. Recomputing sigmoid in ATen backward can change the next
        # optimizer step even when the reported FP32 means are identical.
        pres = (objbank_aux.get("dec") or {}).get("aux_presence_logit")
        pres_num = pres_den = zero
        if isinstance(pres, Tensor):
            pres_num, pres_den, _ = g35._presence_loss(
                pres.float().reshape(BK, T), gt_vis, fv_bkt, frame_weights
            )
        num = torch.cat((num, pres_num.reshape(1)))
        den = torch.stack(
            (
                den[0],
                den[1],
                den[2] if isinstance(admit_logit, Tensor) else zero,
                pres_den,
            )
        )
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


def _cases():
    return (
        (
            _positive_kernel,
            "*fp32 *i1 *fp32 *i1 *fp64 *fp64 *fp32 *i1 *fp32 *i1 *i1 *i1 *i1 i32 i32 i32",
            4,
        ),
        (
            _recent_kernel,
            "*fp32 *fp32 *i64 *i1 *i64 *i32 *fp32 *fp64 *i1 *i1 *fp32 *fp32 *i64 *i1 *i64 *i32 i32 i32 i32",
            4,
        ),
        (
            _long_kernel,
            "*fp32 *fp32 *i64 *i1 *i64 *fp32 *fp64 *i1 *fp32 *fp32 *i64 *i1 i32 i32 i32 i32",
            1,
        ),
        (
            _parts_kernel,
            "*fp32 *fp32 *i1 *fp32 *fp32 *fp32 *fp64 *i1 i64 *fp32 i32 i32 i32",
            1,
        ),
        (
            _mine_kernel,
            "*fp32 *i1 *fp32 *fp32 *fp32 *i1 *i1 *fp32 *i1 fp32 i64 *fp32 *fp32 *i1 i32 i32 i32",
            4,
        ),
        (_frontier_kernel, "*fp32 *fp32 *fp32 *i1 i32 i32 i32", 4),
        (
            _purge_kernel,
            "*fp32 *i1 *fp32 *i32 *fp32 *fp32 *i1 *fp32 *i1 *fp32 *i32 *fp32 i32 i32 i32 i32 fp32",
            1,
        ),
        (
            _purge_kernel,
            "*fp32 *i1 *i32 *i32 *fp32 *fp32 *i1 *fp32 *i1 *i32 *i32 *fp32 i32 i32 i32 i32 fp32",
            1,
        ),
        (
            _decoder_kernel,
            "*fp32 *fp32 *i1 *fp32 *fp32 *fp32 *i1 *i1 *fp32 *fp32 *i1 i32 i32 i32 fp32 i64",
            1,
        ),
        (
            _queue_kernel,
            "*fp32 *i1 *fp32 *i32 *fp32 *i1 *i32 *i32 *fp32 *fp32 *i1 *fp32 *fp32 *i1 *fp32 *i1 *fp32 *i1 *fp32 *i32 *fp32 *i1 *i32 *i32 *fp32 i32 i32 i32 i32 i32 fp32 fp32 i32 i32 fp32",
            8,
        ),
        (_pixel_kernel, "*fp32 *i1 *i1 *fp32 *i1 *i1 i32 i32", 4),
        (
            _terms_kernel,
            "*fp32 *fp32 *fp32 *fp32 *i1 *i1 *i1 *i1 *fp64 *fp64 *fp64 i32 i32",
            4,
        ),
        (
            _terms_grad_kernel,
            "*fp32 *fp32 *fp32 *fp32 *fp64 *fp64 *fp32 *fp32 *fp32 i32 i32",
            4,
        ),
    )


def _ptx(src, warps):
    # Run Triton's CUDA pipeline through PTX without materializing compiler
    # caches or invoking its default (fourth) cubin assembly.
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ir, make_backend

    target = GPUTarget("cuda", 103, 32)
    backend = make_backend(target)
    opts = backend.parse_options({"num_warps": warps, "enable_fp_fusion": False})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    stages = {}
    backend.add_stages(stages, opts, src.language)
    meta = dict(opts.__dict__, target=target)
    module = src.make_ir(
        target,
        opts,
        backend.get_codegen_implementation(opts),
        backend.get_module_map(),
        context,
    )
    for ext, stage in stages.items():
        module = stage(module, meta)
        if ext == "ptx":
            return module
    raise RuntimeError("missing CUDA PTX stage")


def audit_sm103a():
    """Compile both generic and aligned pointers. Assemble all three modes independently."""
    from triton.compiler import ASTSource

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    modes = {
        "O3": ("-O3",),
        "RA2": ("-O3", "-lineinfo", "--regAllocOptLevel=2"),
        "RUL2": ("-O3", "--register-usage-level=2"),
    }
    forbidden = r"\b(?:atom\.|red\.|(?:div|rem)\.(?:\w+\.)*[us]64\b)|@!?%p\d+\s+(?:bar|barrier)\."
    rows = []
    for fn, signature, warps in _cases():
        types = dict(zip(fn.arg_names, signature.split(), strict=True))
        for aligned in (False, True):
            attrs = {
                (i,): [["tt.divisibility", 16]]
                for i, t in enumerate(types.values())
                if aligned and t.startswith("*")
            }
            src = ASTSource(fn, signature=types, constexprs={}, attrs=attrs)
            ptx = _ptx(src, warps)
            if ".target sm_103a" not in ptx or scan(ptx) or re.search(forbidden, ptx):
                raise RuntimeError(
                    f"PTX gate failed for {fn.__name__}, aligned={aligned}"
                )
            regs = {}
            # The shared helper accepts a path. Keep PTX in anonymous memory.
            with os.fdopen(os.memfd_create("g36.ptx"), "w") as stream:
                stream.write(ptx)
                stream.flush()
                path = f"/proc/{os.getpid()}/fd/{stream.fileno()}"
                for mode, flags in modes.items():
                    r, stack, stores, loads = ptxas_stats(path, flag_sets=(flags,))
                    if not r or stack or stores or loads:
                        raise RuntimeError(
                            f"{fn.__name__} {mode} failed assembly {r, stack, stores, loads}"
                        )
                    regs[mode] = r
            rows.append(
                {
                    "kernel": fn.__name__,
                    "signature": signature,
                    "aligned": aligned,
                    "registers": max(regs.values()),
                    "registers_by_mode": regs,
                    "stack": stack,
                    "spill_stores": stores,
                    "spill_loads": loads,
                }
            )
    return rows


_stack = None
_patches = []


def _patch(stack, owner, key, expected, new):
    """Track the override in all three parent identity checks."""
    if getattr(owner, key) is not expected:
        raise RuntimeError(f"modified G35 provider for {key}")
    records = []
    for ledger in (g32.base._patches, g32._patches, g35._patches):
        for i, row in enumerate(ledger):
            if row[0] is owner and row[1] == key:
                entry = (*row[:-1], new)
                ledger[i] = entry
                records.append((ledger, i, row, entry))

    @stack.callback
    def restore():
        _patches.pop()
        for ledger, i, row, entry in records:
            if i < len(ledger) and ledger[i] is entry:
                ledger[i] = row
        if getattr(owner, key, None) is new:
            setattr(owner, key, expected)

    _patches.append((owner, key, new))
    setattr(owner, key, new)


def _bf16(branch, x):
    # U-FV3-91. G35 disables autocast, but G32 can re-enable it even for
    # a BF16 tap outside AMP. Keep the clean input and tap_proj GEMM FP32.
    if _PR2E and isinstance(branch, bank.DecoupledPresenceHead):
        return False
    return _bf16_reference(branch, x)


def _install_pr2e_attention(stack):
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_400m_sub900_hyena_conv_attn_sm103 as g29,
    )

    require_mask = g29._require_causal_mask

    @wraps(require_mask)
    def require_internal_mask(module, lq, lkv, kwargs):
        # U-FV3-86. Native forward checks both K and V for producer geometry,
        # rejects conflicts or missing metadata and restricts broadcast masks.
        if kwargs.get("external_kv") is None:
            return require_mask(module, lq, lkv, kwargs)

    _patch(stack, g29, "_require_causal_mask", require_mask, require_internal_mask)


def g36_status():
    with g32._lock:
        parent = g35.g35_status()
        active = (
            bool(_patches)
            and parent["active"]
            and all(getattr(o, k, None) is v for o, k, v in _patches)
        )
        return {
            "installed": _stack is not None,
            "active": active,
            "triton": triton is not None,
            "stack": (*parent["stack"], _WAVE) if active else (),
            "patches": [f"{o.__name__}.{k}" for o, k, _ in _patches],
        }


def install_g36_pr2d_fused_writer_and_aux_loss(
    model=None,
    *,
    checkpoint_mid=True,
    checkpoint_presence=True,
    checkpoint_decoder=False,
):
    """Borrow a live G35 installation or own a fresh one until uninstall."""
    global _stack
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("model must be an nn.Module or None")
    with g32._lock, g32.base._lock:
        if _stack is not None:
            if not g36_status()["active"]:
                raise RuntimeError("G36 provider changed while installed")
            return g36_status()
        if not g32._PR2C:
            return dict(g36_status(), reason="PR-2C/D/E object_bank_v1 required")
        with ExitStack() as stack:
            if not g35.g35_status()["installed"]:
                g35.install_g35_pr2c_full_stack(
                    model,
                    checkpoint_mid=checkpoint_mid,
                    checkpoint_presence=checkpoint_presence,
                    checkpoint_decoder=checkpoint_decoder,
                )
                stack.callback(g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram)
            if not g35.g35_status()["active"]:
                raise RuntimeError("inactive G35 provider")
            _patch(stack, g32, "_bf16", _bf16_reference, _bf16)
            if _PR2E and triton is not None:
                _install_pr2e_attention(stack)
            _patch(stack, g32, "_mid_write", _mid_reference, _mid_write)
            _patch(stack, g32, "_parts_write", _parts_reference, _parts_write)
            _patch(stack, g32, "_decoder_write", _decoder_reference, _decoder_write)
            _patch(stack, g32, "_negative_step_pr2c", _step_reference, _step)
            _patch(stack, g35, "_step", _step_reference, _step)
            _patch(
                stack,
                g35,
                "_purge_anchor_conflicts",
                _purge_reference,
                _purge_anchor_conflicts,
            )
            if _PR2D:
                _patch(
                    stack,
                    g35,
                    "_update_object_bank_post_chunk",
                    _writer_reference,
                    _update_object_bank_post_chunk,
                )
            _patch(
                stack,
                g32,
                "_update_object_bank_post_chunk",
                _writer_reference if _PR2D else g35._original_writer,
                _update_object_bank_post_chunk,
            )
            _patch(
                stack,
                bank,
                "update_object_bank_post_chunk",
                g32.update_object_bank_post_chunk,
                update_object_bank_post_chunk,
            )
            _patch(
                stack,
                bank,
                "compute_objbank_writer_aux_loss",
                g35.compute_objbank_writer_aux_loss,
                compute_objbank_writer_aux_loss,
            )
            _stack = stack.pop_all()
        return g36_status()


def uninstall_g36_pr2d_fused_writer_and_aux_loss():
    global _stack
    with g32._lock, g32.base._lock:
        if _stack is not None:
            stack, _stack = _stack, None
            stack.close()
        return g36_status()


install_g36_pr2d_full_stack = install_g36_pr2d_fused_writer_and_aux_loss
uninstall_g36_pr2d_full_stack = uninstall_g36_pr2d_fused_writer_and_aux_loss
install_g36_pr2e_master_stack = install_g36_pr2d_full_stack
uninstall_g36_pr2e_master_stack = uninstall_g36_pr2d_full_stack
_ARMS = g35._ARMS
_PROVENANCE = g35._PROVENANCE
_HARNESS = g35._HARNESS
_PYTEST_FIELDS = g35._PYTEST_FIELDS
_sha = g35._sha


def _verify_source():
    if not _PR2E:
        raise RuntimeError(f"expected exact PR-2E {_REVISION} source")
    from second_opt.vos import attention_3d, models, object_bank_v1

    if bank is not object_bank_v1 or g35.attention_3d is not attention_3d:
        raise RuntimeError("G35 must be imported against PR-2E")
    for module, filename, digest in (
        (
            bank,
            "object_bank_v1.py",
            "1d8eba792e2200cf4e466069677e931116df3bea1a1d28df6f5a8f27cd02a3ea",
        ),
        (
            models,
            "models.py",
            "cef993a07f687d0c1d54d72fd1aec3bc0778a816b13d66fb9916d4fe91bc01de",
        ),
        (
            attention_3d,
            "attention_3d.py",
            "daffc00727241ca80d0eec916db272277ddb59651daf1dfe013bf64f87f04cb0",
        ),
    ):
        path = Path(module.__file__).resolve()
        if path != _SRC / "second_opt/vos" / filename or _sha(path) != digest:
            raise RuntimeError(
                f"expected exact PR-2E {_REVISION} source for {filename}, got {path}"
            )
    if (
        _sha(g32.__file__)
        != "53d8f6d1a06b615710f566c1eca266eb4d249ba4cf0d7ec4c7096a8dfa9cf447"
    ):
        raise RuntimeError("expected G32 v4")
    if (
        _sha(g35.__file__)
        != "3f8d651468f011a421f1e07d10112523f4e41c263f3138712c353f5b02cb4247"
    ):
        raise RuntimeError("expected G35 v2 c7ae1eb")


def _load_harness(path):
    _verify_source()
    # G35's loader pins PR-2D. Bind the same v270 harness to our verified tree.
    spec = importlib.util.spec_from_file_location("phase_one", path)
    h = importlib.util.module_from_spec(spec)
    before = sys.path.copy()
    try:
        spec.loader.exec_module(h)
    finally:
        sys.path[:] = before
    h.ROOT, h.SRC, h.BANK = _SRC.parent, _SRC, Path(bank.__file__)
    if (h.HW, h.T, h.MBS, h.GA) != (1024, 16, 2, 2):
        raise RuntimeError("expected 1024:16 mbs=2 ga=2")
    for arm in _ARMS:
        if int(h.spec(arm)["chunk_carry_len"]) != 3:
            raise RuntimeError("expected three consecutive chunks")
    return h


def _compare(arm, baseline, fast):
    if arm not in _ARMS:
        raise RuntimeError("unexpected arm")
    for row in (baseline, fast):
        for key in ("median_ms_per_step", "peak_alloc_GiB"):
            if type(row.get(key)) not in (int, float):
                raise RuntimeError(f"invalid {key}")
    result = g35._compare(arm, baseline, fast)
    key = "warmup_and_measured_losses"
    ref, got = baseline.get(key), fast.get(key)
    for trace in (ref, got):
        if (
            not isinstance(trace, list)
            or not trace
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in trace)
        ):
            raise RuntimeError(f"{arm} invalid {key}")
    if len(ref) != len(got):
        raise RuntimeError(f"{arm} mismatched {key} length")
    delta = max(abs(x - y) for x, y in zip(ref, got, strict=True))
    limit = 5e-2 if arm == "a1d_pos_drm_presence" else (2e-3 if arm == "a2_decoder_compic2" else 1e-6)
    if delta > limit:
        raise RuntimeError(f"{arm} training loss parity failed, max abs delta {delta}")
    return dict(
        max_abs_loss_delta=delta,
        g35=baseline,
        g36=fast,
        **{k: v for k, v in result.items() if k not in ("g32", "g35")},
    )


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
            g35.install_g35_pr2c_full_stack(model)
            stack.callback(g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram)
            if args.variant == "g36":
                install_g36_pr2d_full_stack(model)
                stack.callback(uninstall_g36_pr2d_full_stack)
            return handle

        with (
            patch.object(walnut, "apply_walnut_fast_stack_v1", stacked),
            config.patch(backward_pass_autocast="off"),
        ):
            result = h.run_arm(args.worker, False)
        status = g36_status() if args.variant == "g36" else g35.g35_status()
        if not status["active"] or "G28-C1" not in status["stack"]:
            raise RuntimeError(f"incomplete stack {status}")
        _verify_source()
        print(
            "G36_RESULT "
            + json.dumps(dict(result, waves=status["stack"]), allow_nan=False),
            flush=True,
        )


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
        hw=1024,
        frames=16,
        mbs=2,
        ga=2,
        chunk_carry_len=3,
        gpu=torch.cuda.get_device_name(),
        warmup=args.warmup,
        iters=args.iters,
        files_sha256={
            "module": _sha(module),
            "tests": _sha(tests),
            "g35": _sha(g35.__file__),
            "g32": _sha(g32.__file__),
            "harness": _sha(args.harness),
            "bank": _sha(bank.__file__),
            "models": _sha(_SRC / "second_opt/vos/models.py"),
            "attention_3d": _sha(g35.attention_3d.__file__),
        },
        arms={},
        audit_sm103a=audit_sm103a(),
        **{k: getattr(args, k) for k in _PYTEST_FIELDS},
    )
    for arm in _ARMS:
        pair = []
        for variant in ("g35", "g36"):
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
                    if line.startswith("G36_RESULT "):
                        rows.append(json.loads(line.split(" ", 1)[1]))
                    else:
                        print(line, end="", file=sys.stderr, flush=True)
                if proc.wait() or len(rows) != 1:
                    raise RuntimeError(f"{arm} {variant} worker failed")
                pair.append(rows[0])
        report["arms"][arm] = _compare(arm, *pair)
        if len(pair[0]["warmup_and_measured_losses"]) != args.warmup + args.iters:
            raise RuntimeError(f"{arm} incomplete training loss trace")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--bench", action="store_true")
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=("g35", "g36"), help=argparse.SUPPRESS)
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
    scratch = _ROOT / "cache/tmp_g36"
    for key, sub in (
        ("TMPDIR", ""),
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TORCH_EXTENSIONS_DIR", "extensions"),
        ("CUDA_CACHE_PATH", "cuda"),
    ):
        (scratch / sub).mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(scratch / sub)
    if args.worker:
        if not args.variant:
            parser.error("--worker requires --variant")
        return _worker(args)
    data = json.dumps(
        audit_sm103a() if args.audit else _bench(args), indent=2, allow_nan=False
    )
    if args.output:
        args.output.write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
