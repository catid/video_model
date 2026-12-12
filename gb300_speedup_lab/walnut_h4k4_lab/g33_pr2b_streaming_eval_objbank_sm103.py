"""G33-PR2D-Eval-Stream v5. Eager evaluation of PR-2D, PR-2C and PR-2B windows.

Slot zero is the pinned prompt. Pass the absolute query indices of the entire
window (including zero) to step(). A suffix is committed only after every view
succeeds. Use reset(video) before reusing a video ID for another episode.
eval_video_streaming_objbank handles window construction and reset automatically.

Run as a module with --audit for offline assembly or --bench on the GB300.
"""
from __future__ import annotations

import argparse
import contextlib
import contextvars
import hashlib
import importlib.util
import json
import math
import re
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

if __package__:
    from . import g28c_hyena72_1152_and_eval_fastpath_sm103 as g28c2
else:
    import g28c_hyena72_1152_and_eval_fastpath_sm103 as g28c2

# Share G32's operator registrations even when invoked as a script.
from gb300_speedup_lab.walnut_h4k4_lab import g31_pr2b_tbank1_sm103 as bank

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

BENCH_JSON = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g33_pr2b_streaming_eval_gb300_bench.json")


def _upstream():
    try:
        available = importlib.util.find_spec("second_opt.vos.object_bank_v1")
    except ModuleNotFoundError:
        available = None
    if available is None:
        raise ImportError("Evaluation requires walnut_pr2b_src/src or walnut_pr2c_src/src on PYTHONPATH")
    from second_opt.vos import object_bank_v1
    return object_bank_v1


def _usable(x):
    norm = x.float().norm(dim=-1)
    return torch.isfinite(norm) & (norm > 1e-6)


def _guard_anchors(aux, decoder):
    # Test each descriptor independently. A rejected prompt must be seedable
    # again on the next window, even if the first mask had substantial mass.
    out = dict(aux)
    pairs = [("live_prompt_proto", "live_prompt_valid")]
    if not decoder:
        pairs.append(("live_part_protos", "live_part_valid"))
    for vector, flag in pairs:
        valid = aux[flag].bool() & _usable(aux[vector])
        out[flag] = valid
        out[vector] = torch.where(valid[..., None], aux[vector], 0.0)
    return out


def _blend_allowed(s, pos, cancel, neg, center, cap, threshold, ttl, decay):
    """Predict G31's winning slot *after* expiry and cancellation, before mutation."""
    allowed = torch.ones_like(cancel)
    reinforce = torch.zeros_like(cancel)
    for confirmed in (True, False):
        if confirmed:
            vectors, live = s.drm_protos, s.drm_valid & (s.drm_strength * decay >= 0.15)
        else:
            vectors, live = s.prov_neg_protos, s.prov_neg_valid & (s.prov_neg_age + 1 <= ttl)
        if not live.size(1):
            continue
        live = live & ~(cancel[:, None] & (bank._similarity(vectors, pos) >= threshold))
        score = bank._similarity(vectors, neg)
        if confirmed:
            match = live & (score.double() >= 0.84)
        else:
            near = (s.prov_neg_centroid - center[:, None]).norm(dim=-1) <= 0.60
            match = live & (score >= 0.76) & near
        idx = score.masked_fill(~match, -torch.inf).argmax(1)
        old = vectors.gather(1, idx[:, None, None].expand(-1, 1, vectors.size(-1)))
        raw = (0.8 * old + 0.2 * neg[:, None] if confirmed
               else 0.65 * old + 0.35 * neg[:, None])
        safe = _usable(raw) & (bank._anchors(s, bank._unit(raw)) <= cap)
        if confirmed:
            reinforce = match.any(1)
            allowed = ~reinforce | safe[:, 0]
        else:
            allowed &= ~match.any(1) | safe[:, 0] | reinforce
    return allowed


def _strict_pr2b_write(*, mode, incoming_state, mid_out, dec_out, mask_logits, occ_logits,
                  objbank_update_last_n, pred_iou=None, max_anchor_sim_cap=0.80,
                  cancel_reacq_sim=0.72, drm_decay=0.96, prov_neg_ttl=12,
                  min_long_gap=4, min_confirm_obs=2, **geometry):
    mode = _upstream().normalize_objbank_mode(mode)
    decoder = mode == "decoder_compic2"
    if mode not in ("pos_bank", "pos_provisional_drm", "pos_drm_presence", "decoder_compic2"):
        raise ValueError(f"Unsupported PR-2B evaluation mode {mode}")
    aux = dec_out if decoder else mid_out
    if aux is None or "writer_tok" not in aux:
        raise ValueError("PR-2B writer features missing")
    b, t, k, height, width = mask_logits.shape
    n = objbank_update_last_n
    if type(n) is not int or not 0 <= n < t:
        raise ValueError("objbank_update_last_n must exclude the prompt")
    aux = _guard_anchors(aux, decoder)
    # G31 owns allocation, detached snapshotting and immutable seeding.
    s = bank._update_object_bank_post_chunk(
        replay=False, mode=mode, incoming_state=incoming_state,
        mid_out=None if decoder else aux, dec_out=aux if decoder else None,
        mask_logits=mask_logits, occ_logits=occ_logits, objbank_update_last_n=0, **geometry)
    if not n:
        return s

    def suffix(x):
        if x.ndim == 3 and x.shape[1:] == (t, k):
            x = x.transpose(1, 2)
        return x.reshape(b * k, t)[:, -n:].float()

    ml = mask_logits[:, -n:].transpose(1, 2).reshape(b * k, n, height, width).float()
    z = aux["writer_tok"][:, -n:].float()
    h, w, d = z.shape[2:]
    z = z.reshape(b * k, n, h * w, d)
    score = aux["s_pos_map"][:, -n:].reshape(b * k, n, -1).float()
    raw_occ = suffix(occ_logits)
    occ = raw_occ.clamp(-20, 20).sigmoid()
    iou = suffix(pred_iou) if pred_iou is not None else occ
    admit = aux["admit_prob"][:, -n:].float() if "admit_prob" in aux else torch.ones_like(occ)
    eligible = (torch.isfinite(raw_occ) & torch.isfinite(iou) & torch.isfinite(admit)
                & torch.isfinite(ml).all((-1, -2)) & torch.isfinite(z).all((-1, -2))
                & torch.isfinite(score).all(-1))
    # An invalid observation advances clocks and expiry, but cannot write,
    # cancel, re-enter, or confirm. In particular NaN visibility is never 0.5.
    p = ml.flatten(0, 1)[:, None].sigmoid()
    if (height, width) != (h, w):
        p = F.interpolate(p, (h, w), mode="area")
    p = p.view(b * k, n, -1)
    p = torch.where(eligible[..., None], p, 0.0)
    score = torch.where(eligible[..., None], score, 0.0)
    cap = max_anchor_sim_cap
    if decoder:
        weights = (1 - p) * (score > 0.35)
        raw = bank._pool(weights, z) / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        score = torch.where(_usable(raw)[..., None], score, 0.0)
        bank._decoder_write(s, p, z, score, drm_decay, cap)
        s.global_frame_step = s.global_frame_step + n
        return s

    quality = 0.4 * occ.double() + 0.35 * iou.clamp(0, 1).double() + 0.25 * admit.double()
    raw_pos = bank._pool(p, z)
    enough = _usable(raw_pos) & (p.sum(-1).double() > 0.001)
    pos = bank._unit(raw_pos)
    sim = bank._anchors(s, pos)
    accept = enough & (occ.double() >= 0.48) & (quality >= 0.42) & (sim >= 0.30)
    reentry = enough & (occ.double() >= 0.28) & (occ.double() < 0.48) & (sim >= 0.35)
    long_ok = accept & (occ.double() >= 0.58) & (quality >= 0.50) & (sim >= 0.42)
    diagonal = torch.eye(s.long_valid.size(1), dtype=torch.bool, device=p.device)
    steps = s.global_frame_step[:, None] + torch.arange(1, n + 1, device=p.device)
    if s.recent_valid.size(1):
        idx = bank._fifo_indices(accept, s.recent_valid.size(1))
        s.recent_protos = bank._fifo(s.recent_protos, pos, idx)
        s.recent_valid = bank._fifo(s.recent_valid, accept, idx)
        s.recent_step = bank._fifo(s.recent_step, steps, idx)
        s.recent_qual = bank._fifo(s.recent_qual, quality.float(), idx)
    idx = bank._fifo_indices(reentry, s.prov_pos_valid.size(1))
    s.prov_pos_protos = bank._fifo(s.prov_pos_protos, pos, idx)
    s.prov_pos_valid = bank._fifo(s.prov_pos_valid, reentry, idx)

    drm = mode != "pos_bank"
    if drm:
        weights = (1 - p) * (score > 0.30) * score.relu()
        mass = weights.sum(-1)
        grid = [torch.linspace(-1, 1, size, device=p.device, dtype=torch.float32) for size in (h, w)]
        coords = torch.stack(torch.meshgrid(*grid, indexing="ij"), -1).reshape(-1, 2)
        centers = bank._pool(weights, coords) / mass.clamp_min(1e-12)[..., None]
        raw_neg = bank._pool(weights, z)
        neg = bank._unit(raw_neg)
        confident = enough & (occ.double() >= 0.55) & (sim >= 0.45)
        mine = (eligible & (mass.double() > 0.01) & _usable(raw_neg)
                & (s.prompt_valid | s.part_valid.any(1, keepdim=True))
                & (bank._anchors(s, neg) <= cap)
                & ~(confident & (bank._dots(neg, pos).double() >= cancel_reacq_sim)))

    for i in range(n):
        s.global_frame_step = steps[:, i]
        s.occ_streak = torch.where(accept[:, i], 0, s.occ_streak + 1)
        if s.long_valid.size(1):
            bank._long_write(s, pos[:, i], quality[:, i], long_ok[:, i], min_long_gap, diagonal)
        if drm:
            cancel = accept[:, i] & confident[:, i]
            safe = _blend_allowed(s, pos[:, i], cancel, neg[:, i], centers[:, i],
                                  cap, cancel_reacq_sim, prov_neg_ttl, drm_decay)
            bank._negative_step(s, pos[:, i], cancel, cancel_reacq_sim, drm_decay, prov_neg_ttl,
                                neg[:, i], centers[:, i], mine[:, i] & safe, min_confirm_obs)
    s.global_frame_step = steps[:, -1].contiguous()
    return s


def _guard_pr2c_inputs(mode, kwargs, strict):
    """Signal nonfinite spatial inputs through G32's frame eligibility mask."""
    aux = kwargs["dec_out" if mode == "decoder_compic2" else "mid_out"]
    mask = kwargs["mask_logits"]
    if aux is None or mask.ndim != 5:
        return
    b, t, k = mask.shape[:3]
    n = kwargs.get("objbank_update_last_n")
    n = t - 1 if n is None else n
    if not isinstance(n, int) or not 0 < n < t:
        return  # G32 validates the suffix and handles seed-only calls.
    # PR-2D rejects raw +/-inf before sigmoid even with optional guards off.
    finite = torch.isfinite(mask[:, -n:].float()).all((-1, -2)).transpose(1, 2).reshape(b * k, n)
    if strict and "writer_tok" in aux:
        for name in ("writer_tok", "s_pos_map"):
            finite &= torch.isfinite(aux[name][:, -n:]).flatten(2).all(-1)
    occ = kwargs["occ_logits"]
    if occ.ndim == 3 and occ.shape[1:] == (t, k):
        occ = occ.transpose(1, 2)
    occ = occ.reshape(b * k, t).clone()
    occ[:, -n:].masked_fill_(~finite, torch.nan)
    kwargs["occ_logits"] = occ


def _purge_anchor_conflicts(state, cap):
    """Recheck both negative queues against every valid immutable anchor."""
    anchors = torch.cat((state.prompt_proto, state.immutable_part_protos), dim=1)
    anchor_valid = torch.cat((state.prompt_valid, state.part_valid), dim=1)
    for protos, valid, strength, age, centroid in (
        (state.drm_protos, state.drm_valid, state.drm_strength, state.drm_age, None),
        (state.prov_neg_protos, state.prov_neg_valid, state.prov_neg_count,
         state.prov_neg_age, state.prov_neg_centroid),
    ):
        sims = protos @ anchors.transpose(1, 2)
        purge = valid & ((sims > cap) & anchor_valid[:, None, :]).any(dim=-1)
        valid &= ~purge
        protos.masked_fill_(purge.unsqueeze(-1), 0)
        strength.masked_fill_(purge, 0)
        age.masked_fill_(purge, 0)
        if centroid is not None:
            centroid.masked_fill_(purge.unsqueeze(-1), 0)


@torch.no_grad()
def update_object_bank_eval(*, strict_eval_guards: bool = True, **kwargs):
    """Use the loaded source tree's writer precision, descriptor and queue rules."""
    ob = _upstream()
    if hasattr(ob, "_valid_descriptor"):
        from gb300_speedup_lab.walnut_h4k4_lab import g32_pr2b_tbank1_amp_vram_and_stack_sm103 as g32

        replay = bank._replay_active()
        mode = ob.normalize_objbank_mode(kwargs["mode"])
        if replay or mode == "none":
            return g32._update_object_bank_post_chunk(replay=replay, **kwargs)
        if (mode in ("pos_provisional_drm", "pos_drm_presence")
                and kwargs["incoming_state"] is not None and kwargs["mid_out"] is not None):
            # Seed on G32's detached snapshot before any suffix frame can
            # reinforce a stale slot or compete with it for queue space.
            state = g32._update_object_bank_post_chunk(
                replay=False, **{**kwargs, "objbank_update_last_n": 0})
            with torch.autocast(kwargs["mask_logits"].device.type, enabled=False):
                _purge_anchor_conflicts(state, kwargs.get("max_anchor_sim_cap", 0.80))
            if kwargs.get("objbank_update_last_n") == 0:
                return state
            kwargs["incoming_state"] = state
        _guard_pr2c_inputs(mode, kwargs, strict_eval_guards)
        return g32._update_object_bank_post_chunk(replay=False, **kwargs)

    if not strict_eval_guards or bank._replay_active():
        return bank.update_object_bank_post_chunk(**kwargs)
    with torch.autocast(kwargs["mask_logits"].device.type, enabled=False):
        return _strict_pr2b_write(**kwargs)


# PR-2B imports its writer inside _update_objbank_output. Scope that binding to
# this forward, forwarding unrelated threads to their original implementation.
_writer_lock = threading.RLock()
_policy = contextvars.ContextVar("g33_eval_policy", default=None)


@contextlib.contextmanager
def _writer_scope(strict, n):
    ob = _upstream()
    with _writer_lock:
        # PR-2C already guards raw descriptors and computes margins in FP32.
        # Keep its native reads intact, including under joint BF16 autocast.
        patch_reads = strict and not hasattr(ob, "_valid_descriptor")
        previous = ob.update_object_bank_post_chunk
        normalize = ob._safe_l2_norm_fp32
        branch = ob.RevisedTBank1MidBranch
        extract = branch.extract_prompt_and_soft_parts
        margin = ob.compute_finite_spherical_margin
        replay = bank._replay_active()

        def dispatch(**kwargs):
            nonlocal replay
            current = _policy.get()
            if current is None:
                return previous(**kwargs)
            if kwargs.get("objbank_update_last_n") != current[1]:
                raise ValueError("Writer suffix differs from query_only_last_n")
            # A model may enter the carry guard inside forward, after step()
            # starts. Remember any skipped write for the entire transaction.
            replay = replay or bank._replay_active()
            return update_object_bank_eval(strict_eval_guards=current[0], **kwargs)

        def guarded_norm(x, eps=1e-6):
            y = normalize(x, eps)
            # Check raw descriptors before normalization can amplify tiny vectors,
            # including 4D decoder queries and 5D midpoint features.
            if _policy.get() == (True, n) and x.ndim >= 2:
                y = torch.where(_usable(x)[..., None], y, 0.0)
            return y

        def guarded_extract(self, z_t0, prompt_mask_s16):
            proto, valid, parts, flags = extract(self, z_t0, prompt_mask_s16)
            if _policy.get() == (True, n):
                valid = valid & _usable(proto)
                flags = flags & _usable(parts)
            return proto, valid, parts, flags

        def guarded_margin(z_tok, pos_protos, pos_valid, neg_protos=None, neg_valid=None,
                           neg_weights=None, *, tau=4.0):
            if _policy.get() != (True, n):
                return margin(z_tok, pos_protos, pos_valid, neg_protos, neg_valid, neg_weights, tau=tau)
            # Decoder foreground and ring validity are local to forward. Filter
            # them at their first read, including on a cold-start window.
            with torch.autocast(z_tok.device.type, enabled=False):
                pos_valid = pos_valid & _usable(pos_protos)
                if neg_protos is not None and neg_valid is not None:
                    neg_valid = neg_valid & _usable(neg_protos)
                return bank.compute_finite_spherical_margin(
                    z_tok, pos_protos, pos_valid, neg_protos, neg_valid, neg_weights, tau=tau)

        token = _policy.set((strict, n))
        ob.update_object_bank_post_chunk = dispatch
        if patch_reads:
            ob._safe_l2_norm_fp32 = guarded_norm
            branch.extract_prompt_and_soft_parts = guarded_extract
            ob.compute_finite_spherical_margin = guarded_margin
        try:
            yield lambda: replay
        finally:
            _policy.reset(token)
            ob.update_object_bank_post_chunk = previous
            if patch_reads:
                ob._safe_l2_norm_fp32 = normalize
                branch.extract_prompt_and_soft_parts = extract
                ob.compute_finite_spherical_margin = margin


if triton is not None:
    @triton.jit
    def _unpack_kernel(Masks, Occ, M, O, T, N, K, H, W, Size, FLIP: tl.constexpr):
        # One destination index space, with occupancy stored after the masks.
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        plane = H * W
        row = i // plane
        src = row + (row // (N * K) + 1) * ((T - N) * K)
        col = i % W
        pixel = i % plane
        if FLIP:
            pixel = pixel + (W - 1 - 2 * col)
        value = tl.load(Masks + src * plane + pixel, i < Size, 0.0)
        tl.store(M + i, value.to(tl.float32), i < Size)
        j = i - Size
        keep = (j >= 0) & (j < Size // plane)
        slot = j + (j // (N * K) + 1) * ((T - N) * K)
        tl.store(O + j, tl.load(Occ + slot, keep, 0.0).to(tl.float32), keep)

    @triton.jit
    def _log_pair(x, y):
        # logaddexp with a separate all-negative-infinity case.
        high = tl.maximum(x, y, propagate_nan=tl.PropagateNan.ALL)
        return tl.where(high == -float("inf"), high, high + tl.log(1.0 + tl.exp(-tl.abs(x - y))))

    @triton.jit
    def _roots(z, log_weight):
        v = tl.where(log_weight == -float("inf"), 0.0, z).to(tl.float64)
        common = log_weight - 0.5 * tl.log(1.0 + tl.exp(-tl.abs(v)))
        return common + 0.5 * tl.minimum(v, 0.0), common - 0.5 * tl.maximum(v, 0.0)

    @triton.jit
    def _hellinger_kernel(A, B, C, D, OA, OB, OC, OD, LogWeights, Logit, Prob, Occ, OccProb, Size, Count):
        # Separate program ranges keep mask loads vectorizable even when the
        # occupancy tail contains just one scalar. Both use the same math.
        block = tl.program_id(0)
        tiles = tl.cdiv(Size, 128)
        is_occ = block >= tiles
        i = tl.where(is_occ, block - tiles, block) * 128 + tl.arange(0, 128)
        mask = i < tl.where(is_occ, Count, Size)
        if is_occ:
            a = tl.load(OA + i, mask, 0.0)
            b = tl.load(OB + i, mask, 0.0)
            c = tl.load(OC + i, mask, 0.0)
            d = tl.load(OD + i, mask, 0.0)
        else:
            a = tl.load(A + i, mask, 0.0)
            b = tl.load(B + i, mask, 0.0)
            c = tl.load(C + i, mask, 0.0)
            d = tl.load(D + i, mask, 0.0)
        w = tl.load(LogWeights)
        u = tl.load(LogWeights + 1)
        ap, an = _roots(a, w)
        bp, bn = _roots(b, w)
        cp, cn = _roots(c, u)
        dp, dn = _roots(d, u)
        pos = _log_pair(_log_pair(ap, bp), _log_pair(cp, dp))
        neg = _log_pair(_log_pair(an, bn), _log_pair(cn, dn))
        z = (2.0 * (pos - neg)).to(tl.float32)
        p = tl.sigmoid(z)
        if is_occ:
            tl.store(Occ + i, z, mask)
            tl.store(OccProb + i, p, mask)
        else:
            tl.store(Logit + i, z, mask)
            tl.store(Prob + i, p, mask)


def _validate_unpack(mask, occ, n):
    if mask.ndim != 5 or mask.shape[:3] != occ.shape or mask.device != occ.device:
        raise ValueError("Expected co-located [B,T,K,H,W] and [B,T,K] logits")
    b, t, k, h, w = mask.shape
    if not 0 < n <= t or min(b, k, h, w) < 1:
        raise ValueError("Invalid suffix or empty geometry")


@torch.library.custom_op("g33_stream::unpack", mutates_args=())
def streaming_logit_unpack(mask: Tensor, occ: Tensor, n: int, hflip: bool) -> tuple[Tensor, Tensor]:
    """Materialize only the new suffix, reversing horizontal augmentation."""
    _validate_unpack(mask, occ, n)
    _, t, k, h, w = mask.shape
    if (triton is not None and mask.is_cuda and mask.is_contiguous() and occ.is_contiguous()
            and mask.dtype in (torch.float32, torch.bfloat16) and occ.dtype in (torch.float32, torch.bfloat16)
            and mask.numel() + occ.numel() < 2**31 - 256):
        m, o = _unpack_outputs(mask, occ, n)
        with torch.cuda.device(mask.device):
            _unpack_kernel[(triton.cdiv(m.numel() + o.numel(), 256),)](
                mask, occ, m, o, t, n, k, h, w, m.numel(), hflip)
        return m, o
    cut = mask[:, -n:]
    if hflip:
        cut = cut.flip(-1)
    return (cut.to(torch.float32, copy=True, memory_format=torch.contiguous_format),
            occ[:, -n:].to(torch.float32, copy=True, memory_format=torch.contiguous_format))


def _unpack_outputs(mask, occ, n):
    return tuple(x.new_empty((x.size(0), n, *x.shape[2:]), dtype=torch.float32) for x in (mask, occ))


@streaming_logit_unpack.register_fake
def _unpack_fake(mask, occ, n, hflip):
    _validate_unpack(mask, occ, n)
    return _unpack_outputs(mask, occ, n)


def _hellinger_torch(views, log_w):
    pairs = [(x.double(), log_w[i // 2]) for i, x in enumerate(views) if math.isfinite(log_w[i // 2])]

    def combine(sign):
        values = [w + 0.5 * F.logsigmoid(sign * x) for x, w in pairs]
        return torch.logsumexp(torch.stack(values), 0)

    z = (2 * (combine(1) - combine(-1))).float()
    return z, z.sigmoid()


def _validate_hellinger(masks, occ, ms_weight):
    if len(masks) != 4 or len(occ) != 4 or not 0 <= ms_weight <= 1:
        raise ValueError("Expected four views and a finite scale weight in [0,1]")
    for views in (masks, occ):
        if any(x.shape != views[0].shape or x.device != masks[0].device for x in views):
            raise ValueError("View geometries and devices must match")


@torch.library.custom_op("g33_stream::hellinger", mutates_args=())
def fused_hellinger(masks: list[Tensor], occ: list[Tensor], ms_weight: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return mask logits, mask probabilities, occupancy logits and occupancy probabilities.

    Views are base, flip, auxiliary, flip. FP64 log-space sums preserve the tails
    even when every probability rounds to zero or one. Zero-weight views are ignored.
    """
    _validate_hellinger(masks, occ, ms_weight)
    a, b = masks[0], occ[0]
    log_w = [math.log(v) if v else -math.inf for v in (1.0 - ms_weight, ms_weight)]
    if (triton is not None and a.is_cuda and min(a.numel(), b.numel()) > 0
            and max(a.numel(), b.numel()) < 2**31 - 128):
        with torch.cuda.device(a.device):
            # Device fills avoid a synchronous CPU-to-CUDA scalar copy.
            lw = torch.empty(2, device=a.device, dtype=torch.float64)
            lw[0].fill_(log_w[0])
            lw[1].fill_(log_w[1])
            outputs = _hellinger_outputs(a, b)
            args = [x.float().contiguous() for x in (*masks, *occ)]
            blocks = triton.cdiv(a.numel(), 128) + triton.cdiv(b.numel(), 128)
            _hellinger_kernel[(blocks,)](*args, lw, *outputs, a.numel(), b.numel())
            return outputs
    return (*_hellinger_torch(masks, log_w), *_hellinger_torch(occ, log_w))


def _hellinger_outputs(a, b):
    return tuple(x.new_empty(x.shape, dtype=torch.float32) for x in (a, a, b, b))


@fused_hellinger.register_fake
def _hellinger_fake(masks, occ, ms_weight):
    _validate_hellinger(masks, occ, ms_weight)
    return _hellinger_outputs(masks[0], occ[0])


_amp = torch.library.Library("g33_stream", "IMPL")
for _name in ("unpack", "hellinger"):
    _op = getattr(torch.ops.g33_stream, _name).default
    _amp.impl(_name, bank._autocast(_op, "cuda"), "AutocastCUDA")


def _audit_alignments(fn, types):
    """Representative Triton divisibility attributes for contiguous views and fresh outputs."""
    args = dict(zip(fn.arg_names, types, strict=True))
    pointers = {name for name, ty in args.items() if ty.startswith("*")}
    scalars = {name for name, ty in args.items() if ty == "i32"}
    # A contiguous input can have a storage offset. Fresh outputs and log
    # weights stay aligned even when only the mask or occupancy inputs shift.
    if fn is _unpack_kernel:
        groups = [{"Masks"}, {"Occ"}, {"Masks", "Occ"}]
        spatial = {"Size", "H", "W"}
    else:
        groups = [{"A", "B", "C", "D"}, {"OA", "OB", "OC", "OD"}, {"B", "OD"}]
        spatial = {"Size"}
    yield set(), set()
    for aligned in (pointers, *(pointers - group for group in groups)):
        yield aligned, set()
        yield aligned, spatial
        if "T" in scalars:
            yield aligned, spatial | {"T"}  # full 16-frame output
    # Include arbitrary resolution tails and larger joint batches. Never
    # attach divisibility to a constexpr (in particular T=N=K=1 or Count=1).
    for name in sorted(scalars - {"Size"}):
        profile = {name, "Size"}
        if profile != spatial and profile != scalars:
            yield pointers, profile
    if spatial != {"Size"}:
        yield pointers, {"Size"}
    if scalars not in (spatial, spatial | {"T"}):
        yield pointers, scalars


def audit_sm103a():
    """Compile without a CUDA driver and assemble each specialization three ways."""
    if triton is None:
        raise RuntimeError("Triton required for offline assembly")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    if __package__:
        from .ptx_barrier_scan import ptxas_stats, scan
    else:
        from ptx_barrier_scan import ptxas_stats, scan

    modes = {"O3": ("-O3",), "RA2": ("-O3", "-lineinfo", "--regAllocOptLevel=2"),
             "RUL2": ("-O3", "--register-usage-level=2")}
    # Triton specializes integer arguments equal to one. Upstream normally
    # trims to T=N=1, but a full-window output has dynamic T. K may be joint.
    kernels = []

    def add(fn, types, **constants):
        signature = ["constexpr" if name in constants else ty
                     for name, ty in zip(fn.arg_names, types, strict=True)]
        kernels.append((fn, signature, constants))

    fusion = ["*fp32"] * 8 + ["*fp64"] + ["*fp32"] * 4 + ["i32"] * 2
    add(_hellinger_kernel, fusion)
    add(_hellinger_kernel, fusion, Count=1)
    for mask in ("*fp32", "*bf16"):
        for occ in ("*fp32", "*bf16"):
            for flip in (False, True):
                types = [mask, occ, "*fp32", "*fp32"] + ["i32"] * 6 + ["constexpr"]
                for suffix in ({}, {"N": 1}, {"T": 1, "N": 1}):
                    add(_unpack_kernel, types, FLIP=flip, **suffix)
                    add(_unpack_kernel, types, FLIP=flip, K=1, **suffix)
    # Different alignment hints can produce byte-identical PTX.
    assemble = cache(ptxas_stats)
    rows = []
    for fn, types, constants in kernels:
        for pointers, scalars in _audit_alignments(fn, types):
            attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(fn.arg_names)
                     if name in pointers or name in scalars}
            src = ASTSource(fn, signature=dict(zip(fn.arg_names, types, strict=True)),
                            constexprs=constants, attrs=attrs)
            ptx = triton.compile(src, target=GPUTarget("cuda", 103, 32), options={"num_warps": 4}).asm["ptx"]
            forbidden = r"\b(?:atom\.|red\.|(?:div|rem)\.[us]64\b)|@!?%p\d+\s+(?:bar|barrier)\."
            if ".target sm_103a" not in ptx or re.search(forbidden, ptx) or scan(ptx):
                raise RuntimeError(f"PTX safety gate failed for {fn.__name__}")
            for mode, flags in modes.items():
                regs, stack, st, ld = assemble(ptx, flag_sets=(flags,))
                if not regs or stack or st or ld:
                    raise RuntimeError(f"{fn.__name__} {mode} failed assembly gate {regs, stack, st, ld}")
                rows.append(dict(kernel=fn.__name__, signature=" ".join(types), **constants, mode=mode,
                                 aligned=len(pointers) == sum(t.startswith("*") for t in types),
                                 aligned_args=sorted(pointers), divisible_by_16=sorted(scalars),
                                 registers=regs, stack=stack, spill_stores=st, spill_loads=ld))
    return rows


def _inputs(frames, prompt):
    if frames.ndim == 4:
        frames = frames[None]
    if frames.ndim != 5 or frames.size(0) != 1 or frames.size(2) != 3 or frames.size(1) < 2:
        raise ValueError("Expected one video [1,T,3,H,W] with prompt and queries")
    if prompt.ndim == 2:
        prompt = prompt[None, None]
    elif prompt.ndim == 3:
        prompt = prompt[None]
    if (prompt.ndim != 4 or prompt.size(0) != 1 or prompt.size(1) < 1
            or prompt.shape[-2:] != frames.shape[-2:] or prompt.device != frames.device):
        raise ValueError("Expected aligned prompts [1,K,H,W] on the frames device")
    if not frames.is_floating_point():
        raise ValueError("Pass model-ready floating point RGB frames")
    return frames, prompt.float()


@dataclass
class _ViewWindow:
    # Stage B checks tensor identity and version. Small versioned tokens avoid
    # pinning an entire input allocation for each retained frame.
    layout: tuple
    frame_objs: dict[int, Tensor]
    rgb: Tensor | None = None
    prompt: Tensor | None = None
    prompt_source: Tensor | None = None
    prompt_token: tuple | None = None


@contextlib.contextmanager
def _hyena_scope(model):
    """Route only PR-2B's large-grid calls, keeping spectra across windows."""
    from second_opt.vos import hyena_nd

    # The last Hyena72Handle.uninstall() clears KHAT_CACHE. Scope just the
    # upstream call site so paired upstream forwards still use stock kernels.
    with _writer_lock:
        layers = getattr(getattr(model, "config", None), "n_layers", 0)
        cache = g28c2.KHAT_CACHE
        # Each mixer keeps up to eight live (T, H, W, dtype, ...) filters.
        cache.capacity = max(cache.capacity, 64, 8 * layers)
        original = hyena_nd._hyena640_fftconv2d_fwd_op

        def route(x, k, shortcut, crop_h, crop_w):
            if _policy.get() is None or not g28c2.router_eligible(x, k, crop_h, crop_w):
                return original(x, k, shortcut, crop_h, crop_w)
            # PR-2B takes this branch for BF16/FP16 only when the mixer allows
            # reduced precision. Keep FP32 strict and avoid the shortcut
            # uniformity check (.item() on every new filter).
            return g28c2.hyena72_fftconv2d(
                x, k, shortcut, crop_h, crop_w, allow_reduced_precision=x.dtype != torch.float32,
                use_cache=True, absorb_shortcut=False)

        hyena_nd._hyena640_fftconv2d_fwd_op = route
        try:
            yield
        finally:
            hyena_nd._hyena640_fftconv2d_fwd_op = original


class PR2BObjectBankStreamingEval:
    """One model, arbitrarily interleaved tracks. Indices are host ints.

    step() takes an already constructed window. The pinned frame is index 0,
    followed by optional old context and a contiguous new suffix. Returned
    tensors use the model's [1,n,K,...] layout. For joint prompts, obj_id
    identifies the ordered group (e.g. a tuple of IDs). Keep that order fixed
    until reset. Within a track each absolute index denotes immutable RGB,
    even when the caller repacks the window. No full-window aux is retained.
    Strict online mode requires one new frame per step. Set strict_online_causal
    to False for multi-query windows, still evaluated one prefix at a time.
    """

    def __init__(self, model, *, strict_eval_guards: bool = True, strict_online_causal: bool = True):
        _upstream()
        self.model = model
        self.strict_eval_guards = strict_eval_guards
        self.strict_online_causal = strict_online_causal
        self.states: dict[tuple, Any] = {}
        self._last: dict[tuple, int] = {}
        self._views: dict[tuple, _ViewWindow] = {}
        self._stage_b = (g28c2.StageBHandle(model, enable_suffix=False)
                         if isinstance(model, torch.nn.Module) else None)

    def reset(self, video=None, obj_id=None):
        """Without arguments, release all episodes. Otherwise reset matching tracks."""
        for key in list(self.states):
            if (video is None or key[0] == video) and (obj_id is None or key[1] == obj_id):
                del self.states[key], self._last[key], self._views[key]
        if not self.states and self._stage_b is not None:
            self._stage_b.uninstall()

    def _view(self, key, ids, frames):
        layout = (frames.shape[-2:], frames.dtype, frames.device)
        old = self._views.get(key)
        if old is None or old.layout != layout:
            old = None
        prev = old.frame_objs if old is not None else {}
        objs = {i: prev[i] if i in prev else torch.empty(0, device="cpu") for i in ids}
        return _ViewWindow(layout, objs), old

    def _predict(self, frames, prompt, key, ids, requested, pending, view):
        last = self._last.get(key, 0)
        n = ids[-1] - last
        if (not 0 < n < len(ids) or ids[-n:] != tuple(range(last + 1, ids[-1] + 1))
                or (requested is not None and (type(requested) is not int or requested != n))):
            raise ValueError(f"Invalid, replayed or missing query suffix after frame {last}")
        if self.strict_online_causal and n != 1:
            raise ValueError("strict_online_causal requires chunk_size=1 (one new query per step)")
        flip = key[-1] == "hflip"
        k = prompt.size(1)
        state = self.states.get(key)
        if state is not None and state.global_frame_step.shape != (k,):
            raise ValueError("Object count changed within episode, reset the group first")
        predictions = []
        if self._stage_b is not None and k == 1 and len(ids) >= self._stage_b.n_pad:
            self._stage_b.install()
        # Only a directly supplied inference tensor needs a versioned copy.
        # Resized and flipped views are already versioned by step().
        if frames.is_inference():
            frames = frames.clone()
        objs = tuple(view.frame_objs.values())
        tag = f"{key[2]}:{key[3]}"
        # Even prompt features can attend to the entire input. Restrict the
        # input itself and carry each write into the very next prefix.
        with _writer_scope(self.strict_eval_guards, 1) as replayed:
            for end in range(len(ids) - n + 1, len(ids) + 1):
                prefix = frames[:, :end]
                with g28c2.stage_b_window(1, (objs[:end],), tag, expected_frames=prefix):
                    out = self.model(prefix, prompt, return_aux=False, objbank_state=state,
                                     update_objbank_state=True, query_only_last_n=1, objbank_update_last_n=1)
                if not replayed():
                    state = out.get("objbank_next_state")
                    if state is None or state.global_frame_step.shape != (k,):
                        raise RuntimeError("Expected one PR-2B object-bank row per prompt")
                mask, occ = streaming_logit_unpack(out["mask_logits"], out["occ_logits"], 1, flip)
                result = {"mask_logits": mask, "occ_logits": occ}
                if out.get("pred_iou") is not None:
                    result["pred_iou"] = out["pred_iou"][:, -1:].to(torch.float32, copy=True)
                predictions.append(result)
                del out
        pending[key] = None if replayed() else (state, ids[-1], view)
        if n == 1:
            return predictions[0]
        return {name: torch.cat([p[name] for p in predictions], 1) for name in predictions[0]}

    def _window(self, frames, prompt, video, obj_id, ids, n, pending):
        key = (video, obj_id, tuple(frames.shape[-2:]), "native")
        view, _ = self._view(key, ids, frames)
        return self._predict(frames, prompt, key, ids, n, pending, view)

    @torch.inference_mode(False)
    @torch.no_grad()
    def step(self, frames, prompt_mask, *, video, obj_id, frame_indices, query_only_last_n=None):
        if getattr(self.model, "training", False):
            raise ValueError("Call model.eval() before streaming evaluation")
        frames, prompt = _inputs(frames, prompt_mask)
        if isinstance(frame_indices, Tensor):
            raise TypeError("Provide frame_indices as a sequence of Python integers")
        ids = tuple(frame_indices)
        if (len(ids) != frames.size(1) or any(type(i) is not int for i in ids)
                or ids[0] != 0 or any(y <= x for x, y in zip(ids, ids[1:]))):
            raise ValueError("Expected increasing frame_indices starting with prompt 0")
        pending = {}
        largest_view = getattr(self, "ms_img_size", max(frames.shape[-2:]))
        scope = _hyena_scope(self.model) if largest_view == 1152 else contextlib.nullcontext()
        with scope:
            result = self._window(frames, prompt, video, obj_id, ids, query_only_last_n, pending)
        if any(entry is None for entry in pending.values()):
            return result  # No view may advance if any writer was suppressed.
        for key, (state, last, view) in pending.items():
            self.states[key], self._last[key], self._views[key] = state, last, view
        return result


def _resize_rgb(frames, size):
    return F.interpolate(frames[0], (size, size), mode="bilinear", align_corners=False)[None]


def _resize_prompt(prompt, size):
    return (F.interpolate(prompt, (size, size), mode="nearest") > 0.5).float()


def _resize_inputs(frames, prompt, size):
    if frames.shape[-2:] == (size, size):
        return frames, prompt
    return _resize_rgb(frames, size), _resize_prompt(prompt, size)


def _transform_view(view, old, frames, prompt, size, flip):
    """Resize once per scale and flip only the newly arriving RGB suffix."""
    if not flip and frames.shape[-2:] == (size, size):
        return frames, prompt
    retained = []
    if old is not None and old.rgb is not None:
        positions = {idx: i for i, idx in enumerate(old.frame_objs)}
        for idx in view.frame_objs:
            if idx not in positions:
                break
            retained.append(old.rgb[0, positions[idx]])
    fresh = frames[:, len(retained):]
    transformed = fresh.flip(-1) if flip else _resize_rgb(fresh, size)
    view.rgb = (torch.stack([*retained, *transformed[0].unbind()])[None]
                if retained else transformed)

    # Keep the source allocation alive while its version + pointer key is in
    # use. An edited or unversioned prompt must be transformed again.
    view.prompt_token = g28c2._tensor_token(prompt)
    view.prompt_source = prompt.detach()
    if old is not None and view.prompt_token is not None and old.prompt_token == view.prompt_token:
        view.prompt = old.prompt
    else:
        view.prompt = prompt.flip(-1) if flip else _resize_prompt(prompt, size)
    return view.rgb, view.prompt


class PR2BPostFusionHellingerTTA(PR2BObjectBankStreamingEval):
    """G28-C2 Hyena72 with a per-view object bank. Fusion never feeds another view's memory.

    Default hflip_ms1152 runs native and flipped 512 and 1152 views. Other
    auxiliary sizes (e.g. 640 or 1024) use the same four-view policy. Supply
    full-resolution frames to avoid losing detail in the auxiliary stream.
    All four masks are fused at the input frames' height and width.
    """

    def __init__(self, model, *, base_size=512, ms_img_size=1152, ms_weight=0.5,
                 strict_eval_guards: bool = True, strict_online_causal: bool = True):
        super().__init__(model, strict_eval_guards=strict_eval_guards, strict_online_causal=strict_online_causal)
        if not 0 < base_size < ms_img_size or not 0 <= ms_weight <= 1:
            raise ValueError("Expected increasing positive scales and ms_weight in [0,1]")
        self.base_size, self.ms_img_size = base_size, ms_img_size
        self.ms_weight = float(ms_weight)

    def _window(self, frames, prompt, video, obj_id, ids, n, pending):
        masks, occ, ious = [], [], []
        target = frames.shape[-2:]
        for size in (self.base_size, self.ms_img_size):
            rgb, pm = frames, prompt
            for orientation in ("native", "hflip"):
                key = (video, obj_id, (size, size), orientation)
                view, old = self._view(key, ids, frames)
                rgb, pm = _transform_view(view, old, rgb, pm, size, orientation == "hflip")
                out = self._predict(rgb, pm, key, ids, n, pending, view)
                mask = out["mask_logits"]
                if mask.shape[-2:] != target:
                    mask = F.interpolate(mask[0], target, mode="bilinear", align_corners=False)[None]
                masks.append(mask)
                occ.append(out["occ_logits"])
                ious.append(out.get("pred_iou"))
        z, p, o, q = fused_hellinger(masks, occ, self.ms_weight)
        result = dict(mask_logits=z, mask_probs=p, occ_logits=o, occ_probs=q)
        if all(v is not None for v in ious):
            weights = [1 - self.ms_weight] * 2 + [self.ms_weight] * 2
            result["pred_iou"] = sum(0.5 * w * v.double() for w, v in zip(weights, ious) if w).float()
        return result


@torch.inference_mode(False)
@torch.no_grad()
def eval_video_streaming_objbank(model, frames, prompt_mask, *, video=0, obj_id=0,
                                 window_size=16, chunk_size=1, strict_eval_guards: bool = True,
                                 strict_online_causal: bool = True, ms_img_size=None, base_size=512, ms_weight=0.5):
    """Evaluate one episode, returning concatenated query predictions (frames 1..T-1).

    Provide [T,3,H,W] or [1,T,3,H,W] RGB and [H,W], [K,H,W] or [1,K,H,W] prompts.
    Set ms_img_size to enable four-view TTA. For bounded-memory incremental
    consumption, call the runner's step() directly instead of concatenating.
    """
    if strict_online_causal and chunk_size != 1:
        raise ValueError("strict_online_causal requires chunk_size=1")
    if type(chunk_size) is not int or not 0 < chunk_size < window_size:
        raise ValueError("chunk_size must fit alongside a prompt")
    frames, prompt = _inputs(frames, prompt_mask)
    policy = dict(strict_eval_guards=strict_eval_guards, strict_online_causal=strict_online_causal)
    if ms_img_size is None:
        runner = PR2BObjectBankStreamingEval(model, **policy)
    else:
        runner = PR2BPostFusionHellingerTTA(model, base_size=base_size, ms_img_size=ms_img_size,
                                           ms_weight=ms_weight, **policy)
    chunks = []
    try:
        for start in range(1, frames.size(1), chunk_size):
            end = min(start + chunk_size, frames.size(1))
            first = max(1, end - window_size + 1)
            window = frames[:, :end] if first == 1 else torch.cat((frames[:, :1], frames[:, first:end]), 1)
            chunks.append(runner.step(window, prompt, video=video, obj_id=obj_id,
                                      frame_indices=(0, *range(first, end)), query_only_last_n=end - start))
        return {key: torch.cat([x[key] for x in chunks], 1) for key in chunks[0]}
    finally:
        runner.reset()


def _source_provenance():
    """Identify the actual imports, including source snapshots without .git."""
    from second_opt.vos import attention_3d, graft_harness, hyena_nd, models

    ob = _upstream()
    paths = {m.__name__: Path(m.__file__).resolve() for m in (ob, models, graft_harness, attention_3d, hyena_nd)}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    # Only use the Git revision if the resolved writer belongs to that checkout.
    writer = paths[ob.__name__]
    try:
        git = ["git", "-C", str(writer.parent)]
        subprocess.check_output([*git, "ls-files", "--error-unmatch", writer.name], stderr=subprocess.DEVNULL)
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "sha256:" + hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return dict(tree="PR-2C" if hasattr(ob, "_valid_descriptor") else "PR-2B", revision=revision,
                paths={name: str(path) for name, path in paths.items()}, sha256=hashes)


def _screen_configs():
    """Resolve the production 400M-active preset and overrides from the resolved checkout."""
    from second_opt.vos.models import VOSModelConfig

    specs = Path(_upstream().__file__).resolve().parents[3] / "results_vos" / "specs"
    for arm in ("a1b_pos_bank", "a1d_pos_drm_presence", "a2_decoder_compic2"):
        name = f"pr2_screen_v270_{arm}"
        spec = json.loads((specs / f"{name}.json").read_text())
        defaults = spec["defaults"]
        flags = defaults["extra_args"]
        options = {k: v for k, v in defaults.items() if k in VOSModelConfig.__dataclass_fields__}
        options.update(defaults["model_kwargs"])
        for key in ("layer_pattern", "gmoe_layer_indices"):
            options[key] = tuple(options[key])
        options.update(t_len=16, img_size=int(flags[flags.index("--model-ref-img-size") + 1]),
                       hyena_backend="triton", use_fp8_sdpa=defaults["fp8_sdpa"],
                       use_v_rmsnorm="--use-v-rmsnorm" in flags,
                       vis_pre_into_mfbank="--vis-pre-into-mfbank" in flags,
                       use_s4_occ_iou_head="--s4-occ-iou-head" in flags,
                       scale_norm_dustbin="--scale-norm-dustbin" in flags,
                       s4_occ_scale_norm="--s4-occ-scale-norm" in flags)
        yield name, spec["runs"][0]["model_preset"], options


def _upstream_query(model, frames, prompt, states, scales):
    """Direct upstream forwards and writer, with eager unflip and reference fusion."""
    masks, occ, ious = [], [], []
    tta = len(scales) == 2
    for size in scales:
        rgb, pm = _resize_inputs(frames, prompt, size)
        for flip in ((False, True) if tta else (False,)):
            key = (size, flip)
            out = model(rgb.flip(-1) if flip else rgb, pm.flip(-1) if flip else pm,
                        return_aux=False, objbank_state=states.get(key), update_objbank_state=True,
                        objbank_update_last_n=1, query_only_last_n=1)
            states[key] = out["objbank_next_state"]
            m = out["mask_logits"][:, -1:].float()
            if flip:
                m = m.flip(-1)
            if tta and m.shape[-2:] != frames.shape[-2:]:
                m = F.interpolate(m[0], frames.shape[-2:], mode="bilinear", align_corners=False)[None]
            masks.append(m)
            occ.append(out["occ_logits"][:, -1:].float())
            if out.get("pred_iou") is not None:
                ious.append(out["pred_iou"][:, -1:].float())
            del out
    if tta:
        weights = [math.log(0.5)] * 2
        z, p = _hellinger_torch(masks, weights)
        o, q = _hellinger_torch(occ, weights)
        result = dict(mask_logits=z, mask_probs=p, occ_logits=o, occ_probs=q)
    else:
        result = dict(mask_logits=masks[0], occ_logits=occ[0])
    if ious:
        result["pred_iou"] = (sum(x.double() for x in ious) / len(ious)).float()
    return result


@torch.no_grad()
def _nonzero_head_parity(model, size=512):
    """Check joint AMP carry separately from timing and the approximate Hyena72 path."""
    heads = {name: p for name, p in model.named_parameters() if "objbank_" in name and name.endswith("out.weight")}
    if not heads:
        raise ValueError("Expected object-bank output heads for the parity check")
    device = next(iter(heads.values())).device
    generator = torch.Generator(device=device).manual_seed(3498)
    frames = torch.randn(1, 4, 3, size, size, device=device, generator=generator)
    prompt = (frames[:, 0, :1] > 0).float()
    states = {}
    runner = PR2BObjectBankStreamingEval(model, strict_eval_guards=hasattr(_upstream(), "_valid_descriptor"))
    # Preserve supplied weights and leave the timed synthetic baseline unchanged.
    saved = {name: p.clone() for name, p in heads.items() if not torch.count_nonzero(p)}
    try:
        for name in saved:
            heads[name].normal_(std=0.04, generator=generator)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            for end in range(2, frames.size(1) + 1):
                rgb = frames[:, :end]
                ref = _upstream_query(model, rgb, prompt, states, (size,))
                out = runner.step(rgb, prompt, video=0, obj_id=1, frame_indices=range(end))
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
                actual = runner.states[0, 1, (size, size), "native"]
                expected = states[size, False]
                # assert_close handles nested tensors and None, but not string modes.
                left, right = vars(actual).copy(), vars(expected).copy()
                if left.pop("mode") != right.pop("mode"):
                    raise AssertionError("Object-bank mode mismatch")
                torch.testing.assert_close(left, right, rtol=1e-5, atol=2e-6)
        return dict(exact=True, heads=sorted(heads), objects=2, queries=end - 1, size=size,
                    bank_fields=sorted(vars(actual)))
    finally:
        runner.reset()
        for name, value in saved.items():
            heads[name].copy_(value)


def _paired_bench(model, scales, iterations):
    # Both arms see the same rolling history, with independent view memories.
    # Warm up through the first full window so every timed query has T=16.
    window = 16
    rgb = torch.rand(1, window + iterations, 3, scales[-1], scales[-1], device="cuda") * 2 - 1
    prompt = (rgb[:, 0, :1] > 0).float()
    states = {}
    runner = (PR2BPostFusionHellingerTTA(model, base_size=scales[0], ms_img_size=scales[1])
              if len(scales) == 2 else PR2BObjectBankStreamingEval(model))
    samples = {"upstream": [], "g33": []}
    errors = []
    stage_b = runner._stage_b
    with contextlib.ExitStack() as cleanup, torch.autocast("cuda", dtype=torch.bfloat16):
        cleanup.callback(runner.reset)
        for i in range(1, window + iterations):
            if i == window:
                # Exclude the variable-T calibration passes from reuse counts.
                if stage_b is not None:
                    stage_b.counters.clear()
                khat_start = g28c2.STATS.copy()
            ids = (0, *range(max(1, i - window + 2), i + 1))
            frames = rgb[:, ids]
            outputs = {}
            # Alternate order and include host synchronization in upstream writer latency.
            for arm in (("upstream", "g33") if i % 2 == 0 else ("g33", "upstream")):
                torch.cuda.synchronize()
                start = time.perf_counter()
                if arm == "upstream":
                    outputs[arm] = _upstream_query(model, frames, prompt, states, scales)
                else:
                    outputs[arm] = runner.step(frames, prompt, video=0, obj_id=0, frame_indices=ids)
                torch.cuda.synchronize()
                if i >= window:
                    samples[arm].append((time.perf_counter() - start) * 1000)
            if i >= window:
                errors.append(torch.stack([(outputs["upstream"][k] - outputs["g33"][k]).abs().amax()
                                           for k in ("mask_logits", "occ_logits")]))
    upstream, g33 = (statistics.median(samples[k]) for k in ("upstream", "g33"))
    mask_err, occ_err = torch.stack(errors).amax(0).tolist()
    khat = {k: v - khat_start[k] for k, v in g28c2.STATS.items() if k.startswith("hy72_khat_cache_")}
    return dict(scales=scales, window=window, queries_per_step=1, upstream_ms=upstream, g33_ms=g33,
                stage_b=dict(stage_b.counters) if stage_b is not None else {}, khat=khat,
                speedup=upstream / g33, samples_ms=samples, max_abs_mask_error=mask_err,
                max_abs_occ_error=occ_err)


@torch.no_grad()
def benchmark(path=BENCH_JSON, *, iterations=10, model=None):
    """Paired median end-to-end latency on identical synthetic episodes and weights."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("The GB300 benchmark requires sm_103")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    audit = audit_sm103a()
    import triton.testing
    from second_opt.vos.models import build_vos_model

    def ms(fn):
        return float(triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median"))

    masks = [torch.randn(1, 1, 1, 512, 512, device="cuda") for _ in range(4)]
    occ = [torch.randn(1, 1, 1, device="cuda") for _ in range(4)]
    timings = {
        "unpack_flip_last_1": ms(lambda: streaming_logit_unpack(masks[0], occ[0], 1, True)),
        "hellinger_masks_and_occ": ms(lambda: fused_hellinger(masks, occ, 0.5)),
    }
    paired = {}
    configs = _screen_configs() if model is None else [(type(model).__name__, None, {})]
    for name, preset, options in configs:
        torch.manual_seed(1414)
        net = build_vos_model(preset, **options).cuda().eval() if model is None else model
        paired[name] = dict(preset=preset, model_kwargs=options, parameters=sum(p.numel() for p in net.parameters()),
                            nonzero_head_bank_parity=_nonzero_head_parity(net),
                            native_1024=_paired_bench(net, (1024,), iterations),
                            hflip_ms1152=_paired_bench(net, (512, 1152), iterations))
        del net
    report = dict(version="v5", stale_sections=[], source=_source_provenance(),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  triton=triton.__version__, weights="synthetic" if model is None else "supplied",
                  iterations=iterations, milliseconds=timings, paired=paired, audit=audit)
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bench", action="store_true")
    action.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(benchmark() if args.bench else audit_sm103a(), indent=2))
