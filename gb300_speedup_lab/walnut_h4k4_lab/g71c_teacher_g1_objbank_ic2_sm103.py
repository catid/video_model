"""G71-C runtime extensions for the pinned PR-2J-v7 teacher.

All installs return closeable context managers. Model patches are local to
the given instance. Shared Walnut entry points are reference counted.
"""
from __future__ import annotations

from contextlib import ExitStack
from functools import cache, wraps
import hashlib
import inspect
from pathlib import Path
from textwrap import dedent
import threading
from types import MethodType

import torch
import triton
import triton.language as tl

from second_opt.vos import models, object_bank_v1 as bank


def _spatial_tap(x, prefix, thw):
    # Taps are read-only in evaluation. A contiguous single-video slice
    # needs no copy and has no SliceBackward node in inference mode.
    return x[:, prefix:].view(x.shape[0], *thw, x.shape[-1]).contiguous()


@cache
def _streaming_trunk():
    """Compose the pinned G1 loop with V3's full streaming prologue and epilogue.

    Keep both sides of the decoder contract together (including PointRend,
    visibility hooks, diagnostics and full-window bank writes before slicing).
    Only compile verified bytes, in a private namespace, once at install time.
    """
    from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as seams

    def pinned(module, digest):
        data = Path(module.__file__).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"expected PR-2J-v7 at {module.__file__}")
        return data.decode()

    native = pinned(models, "dadd25103a43e6209762b49352f698496186aa8c93deda62cc109f9db27094bc")
    g1 = pinned(seams, "ab0abbd22327ccd46541d32f1c2542692a50de9d7f794cd56efea83be73a1d1a")
    start = native.index("    def forward(\n", native.index("class CorrHyena4DV3("))
    native = dedent(native[start:native.index("    def estimate_fwd_flops(", start)])
    # The G1 loop directly invokes the H pending-residual helper. No H
    # methods or global model functions have to be rebound for this route.
    start = g1.index("    corr_aux_list:", g1.index("def _g1_corrgdn2_forward("))
    body = g1[start:g1.index("    out = self.decoder(", start)]
    # The flat H helper only runs the MLP on spatial tokens. Route H
    # blocks that update the prefix through the loop's forward_5d_pending
    # path, which runs a single joint MLP on registers and spatial tokens.
    body = body.replace('and ((blk_kind != "H") or (x_cat is not None))',
                        'and (blk_kind != "H" or (x_cat is not None and not orig_blk.hyena_registers_in_mlp))')
    source = (native[:native.index("    corr_aux_list:")] + body
              + native[native.index("    out = self.decoder("):])
    scope = {**vars(seams), "_update_objbank_output": models._update_objbank_output,
             "fused_drop_prefix_5d": _spatial_tap}
    exec(compile(source, "<PR-2J-v7 G71-C streaming G1>", "exec"), scope)
    return scope["forward"]


def _g1_available(model):
    return (getattr(model, "_g1_a_to_h_enabled", True) and model.sprint_fusion is None
            and model.attn_res is None and not model.training)


@wraps(models.CorrHyena4DV3.forward)
def _g1_corrgdn2_forward(self, frames_rgb, prompt_mask, **kw):
    if not _g1_available(self):
        return models.CorrHyena4DV3.forward(self, frames_rgb, prompt_mask, **kw)
    return _streaming_trunk()(self, frames_rgb, prompt_mask, **kw)


def _restore_attr(obj, key, previous, installed):
    if vars(obj).get(key) is installed:
        if previous is None:
            delattr(obj, key)
        else:
            setattr(obj, key, previous)


def install_g71c_g1_streaming(model):
    """Enable streaming G1 on one CorrHyena4DV3, preserving preinstalled G1."""
    from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as seams

    if not isinstance(model, models.CorrHyena4DV3):
        raise TypeError("expected CorrHyena4DV3")
    _streaming_trunk()
    previous = vars(model).get("forward")
    if previous is not None and not isinstance(previous, seams._G1BoundMethod):
        raise RuntimeError("model.forward already overridden")
    stack = ExitStack()
    installed = MethodType(_g1_corrgdn2_forward, model)
    model.forward = installed
    stack.callback(_restore_attr, model, "forward", previous, installed)
    return stack


_PATCH_LOCK = threading.RLock()
_shared = {}


def _acquire(name, create):
    """Share one patch across overlapping leases (including out-of-order close)."""
    with _PATCH_LOCK:
        if name not in _shared:
            stack = ExitStack()
            try:
                create(stack)
            except BaseException:
                stack.close()
                raise
            _shared[name] = [stack, 0]
        entry = _shared[name]
        entry[1] += 1

    def release():
        with _PATCH_LOCK:
            entry[1] -= 1
            if not entry[1]:
                del _shared[name]
                entry[0].close()

    lease = ExitStack()
    lease.callback(release)
    return lease


def _guard_ic2(stack):
    # The pinned fused forward reads this flag on every call and delegates
    # to _orig_ic2pm_forward when disabled. A data descriptor covers even
    # previously bound methods and cached installer aliases without walking
    # the heap or changing the identities used by upstream unpatch.
    cls = models.DecoderIterCorr2Pass
    key = "_ic2pm_disabled"
    previous = vars(cls).get(key)

    def disabled(mod):
        return mod.ic2_causal_proto or vars(mod).get(key, False)

    def set_disabled(mod, value):
        # Reinstalling IC2 tries to clear the flag even when the guard alone
        # disabled fusion. Avoid leaving a new instance attribute in that case.
        if value or key in vars(mod):
            vars(mod)[key] = value

    guard = property(disabled, set_disabled)
    stack.callback(_restore_attr, cls, key, previous, guard)
    setattr(cls, key, guard)


def install_g71c_ic2_causal_guard(model=None):
    """Guard all existing and future IC2 patches. The optional model is kept for compatibility."""
    return _acquire("ic2", _guard_ic2)


@triton.jit
def _halves(x, N: tl.constexpr):
    return tl.split(tl.trans(tl.reshape(x, (2, N // 2))))


@triton.jit
def _sum_four(x, N: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (N // 4, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return ((a + b) + c) + d


@triton.jit
def _butterfly(x, GROUPS: tl.constexpr, LANES: tl.constexpr, C: tl.constexpr):
    # Always pair opposite halves first, regardless of the CTA layout.
    for step in tl.static_range(LANES.bit_length() - 1):
        x = tl.sum(tl.reshape(x, (GROUPS, 2, (LANES >> (step + 1)) * C)), 1)
    return x


@triton.jit
def _row_mass(x, N: tl.constexpr, BLOCK: tl.constexpr):
    # Match ATen's scalar CUDA sum. Each of 512 threads accumulates
    # float4 vectors at stride 2048, then adds its components in order.
    if 128 <= N and N <= 8192 and N % 4 == 0:
        if BLOCK == 8192:
            lo, hi = _halves(x, BLOCK)
            a, b = _halves(lo, 4096)
            c, d = _halves(hi, 4096)
            sums = _sum_four(((a + b) + c) + d, 2048)
        elif BLOCK == 4096:
            a, b = _halves(x, BLOCK)
            sums = _sum_four(a + b, 2048)
        else:
            sums = _sum_four(x, BLOCK)
        return tl.reshape(_butterfly(sums, 1, min(BLOCK // 4, 512), 1), ())
    if N == 64:
        return tl.reshape(_butterfly(x, 1, 64, 1), ())
    return tl.sum(x, 0)


@triton.jit
def _coordinate(i, size: tl.constexpr):
    # ATen forms the second half from the opposite endpoint.
    if size == 1:
        return tl.full(i.shape, -1., tl.float32)
    left = i < size // 2
    delta = tl.where(left, i, i - (size - 1)).to(tl.float32)
    return tl.fma(delta, tl.full(i.shape, 2. / (size - 1), tl.float32), tl.where(left, -1., 1.))


@triton.jit
def _centroid_dot(bg, coord, N: tl.constexpr, BLOCK: tl.constexpr):
    if N == 64:
        a, c = tl.split(tl.reshape(bg, (16, 2, 2)))
        b, d = tl.split(tl.reshape(coord, (16, 2, 2)))
        w0, w2 = tl.split(a)
        w1, w3 = tl.split(c)
        x0, x2 = tl.split(b)
        x1, x3 = tl.split(d)
        dots = tl.fma(w3, x3, tl.fma(w2, x2, tl.fma(w1, x1, w0 * x0)))
        return tl.reshape(_butterfly(dots, 1, 16, 1), ())
    if N == 2304 or N == 4096 or N == 5184:
        # Pinned two-column GEMV reduces 128-cell blocks, then adds
        # every fourth partial in ascending order. At 5184 cells its
        # 37 blocks wrap the last 448 products back onto the first.
        if N == 5184:
            w, wh = _halves(bg, BLOCK)
            x, xh = _halves(coord, BLOCK)
            wt, _ = _halves(wh, 4096)
            xt, _ = _halves(xh, 4096)
            j = tl.arange(0, 4096)
            src = tl.where(j < 448, j + 640, 2047)
            low = tl.fma(tl.gather(wt, src, 0), tl.gather(xt, src, 0), w * x)
            high = tl.where(j < 640, wh * xh, 0.)
            parts = _butterfly(low, 32, 128, 1) + _butterfly(high, 32, 128, 1)
        else:
            parts = _butterfly(bg * coord, 32, 128, 1)
        acc = tl.full((4,), 0., tl.float32)
        for i in tl.static_range(8):
            acc += tl.sum(tl.where(tl.arange(0, 8)[:, None] == i, tl.reshape(parts, (8, 4)), 0.), 0)
        return tl.sum(_sum_four(acc, 4), 0)
    return tl.sum(bg * coord, 0)


# Stage A. Pool the whole frontier in parallel, including the v1.1 binary
# halo. Keep raw nonfinite flags separate from probabilities (sigmoid maps
# infinities to finite values). Each row belongs to just one object/frame.
@triton.jit
def _pool_kernel(Soft, Hard, Halo, Spatial, FG, BG, Center, Flags, Valid, Occ, IoU, Admit, Quality,
                 HP: tl.constexpr, WP: tl.constexpr, BLOCK: tl.constexpr, V11: tl.constexpr, DRM: tl.constexpr):
    N: tl.constexpr = HP * WP
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    off = row * N + j
    s = tl.load(Soft + off, j < N, 0.)
    # Reduce in FP32, then widen exactly as float(tensor.sum().item()).
    mass = tl.sum(s, 0).to(tl.float64)
    min_mass = tl.full((), 0.001, tl.float64)
    if V11:
        h = tl.load(Hard + off, j < N, 0.)
        min_support = tl.full((), 0.25, tl.float64)
        support = (mass >= min_support) & (tl.sum(h, 0).to(tl.float64) >= min_support)
        fg = tl.where(h > 0., s, 0.)
    else:
        support = mass > min_mass
        fg = s
    tl.store(FG + off, fg, j < N)
    valid = tl.load(Valid + row)
    occ = tl.load(Occ + row).to(tl.float64)
    iou = tl.load(IoU + row).to(tl.float64)
    admit = tl.load(Admit + row).to(tl.float64)
    # Flag bits 0..5 encode eligible, usable mass, recent, long,
    # recognizable foreground, and permission to mine a negative.
    # The original scalar gates compare exact FP32 inputs to Python doubles.
    q = (occ * tl.full((), 0.40, tl.float64) + iou * tl.full((), 0.35, tl.float64)
         + admit * 0.25)
    tl.store(Quality + row, q)
    if V11:
        recent = (occ >= tl.full((), 0.55, tl.float64)) & (iou >= tl.full((), 0.40, tl.float64))
        recent &= admit >= tl.full((), 0.35, tl.float64)
        long_ok = (occ >= tl.full((), 0.70, tl.float64)) & (iou >= tl.full((), 0.55, tl.float64))
        long_ok &= admit >= tl.full((), 0.50, tl.float64)
    else:
        recent = occ >= tl.full((), 0.48, tl.float64)
        long_ok = occ >= tl.full((), 0.58, tl.float64)
    recent &= support & (q >= tl.full((), 0.42, tl.float64))
    long_ok &= q >= tl.full((), 0.50, tl.float64)
    has_desc = support & (tl.sum(fg, 0).to(tl.float64) > min_mass)
    recognizable = support & (occ >= tl.full((), 0.55, tl.float64))
    flags = (valid.to(tl.int32) | (has_desc.to(tl.int32) << 1) | (recent.to(tl.int32) << 2)
             | (long_ok.to(tl.int32) << 3) | (recognizable.to(tl.int32) << 4))
    if DRM:
        score = tl.load(Spatial + off, j < N, 0.)
        # Upstream compares the spatial tensor directly in FP32.
        bg = (1. - s) * (score > 0.30).to(tl.float32) * tl.maximum(score, 0., propagate_nan=tl.PropagateNan.ALL)
        if V11:
            bg = tl.where(tl.load(Halo + off, j < N, 0.) > 0., 0., bg)
            mine = support & (occ >= tl.full((), 0.60, tl.float64))
        else:
            mine = valid
        tl.store(BG + off, bg, j < N)
        bg_mass = _row_mass(bg, N, BLOCK)
        finite = tl.abs(bg_mass) < float("inf")
        mine &= finite & (bg_mass.to(tl.float64) > tl.full((), 0.01, tl.float64))
        flags |= mine.to(tl.int32) << 5
        inv = tl.div_rn(1., tl.maximum(bg_mass, 0.01))
        y_coord = _coordinate(j // WP, HP)
        x_coord = _coordinate(j % WP, WP)
        tl.store(Center + 2 * row, _centroid_dot(bg, y_coord, N, BLOCK) * inv)
        tl.store(Center + 2 * row + 1, _centroid_dot(bg, x_coord, N, BLOCK) * inv)
    tl.store(Flags + row, flags)


@triton.jit
def _butterfly32(x, C: tl.constexpr):
    return tl.reshape(_butterfly(x, 1, 32, C), (C,))


@triton.jit
def _descriptor_kernel(FG, BG, Z, Pos, Neg, N: tl.constexpr, D: tl.constexpr,
                       TILE: tl.constexpr, CHUNK: tl.constexpr, DRM: tl.constexpr, PARTS: tl.constexpr):
    # Reproduce the FP32 reduction order of the pinned GB300 GEMV:
    # contiguous per-lane FMA runs, butterfly, then ascending split sums.
    # Pool both descriptors from the same token load.
    row = tl.program_id(1)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, 32)
    p = tl.full((TILE,), 0., tl.float32)
    q = tl.full((TILE,), 0., tl.float32)
    for split in tl.range(0, tl.cdiv(N, CHUNK), num_stages=1):
        f = tl.full((32, TILE), 0., tl.float32)
        g = tl.full((32, TILE), 0., tl.float32)
        for j in tl.static_range(tl.cdiv(CHUNK, 32)):
            offset = lane * tl.cdiv(CHUNK, 32) + j
            idx = split * CHUNK + offset
            mask = (offset < CHUNK) & (idx < N)
            loc = row * N + idx
            tok = (row // PARTS) * N + idx
            x = tl.load(Z + tok[:, None] * D + col[None, :], mask[:, None], 0.)
            f = tl.fma(x, tl.load(FG + loc, mask, 0.)[:, None], f)
            if DRM:
                g = tl.fma(x, tl.load(BG + loc, mask, 0.)[:, None], g)
        p += _butterfly32(f, TILE)
        if DRM:
            q += _butterfly32(g, TILE)
    tl.store(Pos + row * D + col, p)
    if DRM:
        tl.store(Neg + row * D + col, q)


@triton.jit
def _read_slots(X, b, idx, d, S: tl.constexpr, D: tl.constexpr):
    return tl.load(X + (b * S + idx[:, None]) * D + d[None, :],
                   (idx[:, None] < S) & (d[None, :] < D), 0.)


@triton.jit
def _write_slots(X, b, idx, d, val, S: tl.constexpr, D: tl.constexpr):
    tl.store(X + (b * S + idx[:, None]) * D + d[None, :], val,
             (idx[:, None] < S) & (d[None, :] < D))


@triton.jit
def _sim(slots, vec):
    return tl.sum(slots * vec[None, :], 1)


@triton.jit
def _best(slots, valid, vec):
    values = tl.where(valid, _sim(slots, vec), -float("inf"))
    return tl.where(tl.sum((values != values).to(tl.int32), 0) > 0, float("nan"), tl.max(values, 0))


@triton.jit
def _select(slots, mask):
    return tl.sum(tl.where(mask[:, None], slots, 0.), 0)


@triton.jit
def _unit(v):
    # CUDA sum uses four adjacent FP32 elements per lane at D=128.
    # Preserve its within-lane order before the butterfly reduction.
    sq = v * v
    if v.shape[0] == 128:
        from_sq = tl.sum(_sum_four(sq, 128), 0)
    elif v.shape[0] == 64:
        from_sq = tl.sum(_butterfly32(tl.sum(tl.reshape(sq, (2, 32, 1)), 0), 1), 0)
    elif v.shape[0] == 32:
        from_sq = tl.sum(_butterfly32(tl.reshape(sq, (32, 1)), 1), 0)
    else:
        from_sq = tl.sum(sq, 0)
    ok = (from_sq > 1.e-12) & (from_sq < float("inf"))
    return tl.where(ok, tl.div_rn(v, tl.sqrt_rn(from_sq)), 0.)


@triton.jit
def _separate(v, anchor, av, recent, rv, long_mem, lv, pos, veto,
              anchor_cap: tl.constexpr, pos_cap: tl.constexpr):
    a = _best(anchor, av, v)
    r = _best(recent, rv, v)
    l = _best(long_mem, lv, v)
    return ((a > -float("inf")) & (a <= anchor_cap) & (r < pos_cap) & (l < pos_cap)
            & (~veto | (tl.sum(v * pos, 0).to(tl.float64) < tl.full((), pos_cap, tl.float64))))


@triton.jit
def _long_write(mem, qual, stamp, valid, idx, pos, score, step, admit,
                L: tl.constexpr, GAP: tl.constexpr):
    sim = _best(mem, valid, pos)
    latest = tl.max(tl.where(valid, stamp, -9223372036854775807), 0)
    free = tl.min(tl.where((idx < L) & ~valid, idx, L), 0)
    nonempty = tl.sum(valid.to(tl.int32), 0) > 0
    novelty = tl.where(nonempty, 1. - sim.to(tl.float64), 1.)
    insert = admit & (~nonempty | (step - latest >= GAP)) & (novelty >= tl.full((), 0.06, tl.float64))
    # Stream Gram rows instead of materializing L x L x D. Uniform
    # control flow keeps all CTA barriers outside data-dependent branches.
    closest = tl.full(idx.shape, -1., tl.float32)
    for i in range(L):
        dots = _sim(mem, _select(mem, idx == i))
        closest = tl.maximum(closest, tl.where(idx == i, -1., dots))
    utility = tl.where(idx < L, qual * tl.maximum(0.05, 1. - closest), float("inf"))
    weakest = tl.argmin(utility, 0)
    replace = tl.where(score * novelty > tl.min(utility, 0), weakest, L)
    slot = tl.where(free < L, free, replace)
    wr = insert & (idx == slot) & (idx < L)
    return (tl.where(wr[:, None], pos[None, :], mem), tl.where(wr, score.to(tl.float32), qual),
            tl.where(wr, step, stamp), valid | wr)


@triton.jit
def _scan_kernel(Pos, Neg, Center, Flags, Quality, Anchor, AnchorValid,
                 Recent, RecentQual, RecentStep, RecentValid, Long, LongQual, LongStep, LongValid,
                 Prov, Count, Age, XY, ProvValid, Drm, Strength, DrmAge, DrmValid, Step, Streak,
                 n, D: tl.constexpr, WIDTH: tl.constexpr, A: tl.constexpr, R: tl.constexpr,
                 L: tl.constexpr, P: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                 DRM: tl.constexpr, GAP: tl.constexpr, TTL: tl.constexpr, DECAY: tl.constexpr,
                 OBS: tl.constexpr, ACAP: tl.constexpr, PCAP: tl.constexpr):
    # One program owns all mutable slots for a BK row. No cross-CTA
    # coordination, atomics, or data-dependent host work between frames.
    b = tl.program_id(0)
    j = tl.arange(0, S)
    d = tl.arange(0, WIDTH)
    anchor = _read_slots(Anchor, b, j, d, A, D)
    av = tl.load(AnchorValid + b * A + j, j < A, False)
    recent = _read_slots(Recent, b, j, d, R, D)
    ri = b * R + j
    rq = tl.load(RecentQual + ri, j < R, 0.)
    rt = tl.load(RecentStep + ri, j < R, -1)
    rv = tl.load(RecentValid + ri, j < R, False)
    long_mem = _read_slots(Long, b, j, d, L, D)
    li = b * L + j
    lq = tl.load(LongQual + li, j < L, 0.)
    lt = tl.load(LongStep + li, j < L, -1)
    lv = tl.load(LongValid + li, j < L, False)
    if DRM:
        prov = _read_slots(Prov, b, j, d, P, D)
        pi = b * P + j
        pv = tl.load(ProvValid + pi, j < P, False)
        count = tl.load(Count + pi, j < P, 0)
        age = tl.load(Age + pi, j < P, 0)
        cy = tl.load(XY + 2 * pi, j < P, 0.)
        cx = tl.load(XY + 2 * pi + 1, j < P, 0.)
        drm = _read_slots(Drm, b, j, d, M, D)
        mi = b * M + j
        dv = tl.load(DrmValid + mi, j < M, False)
        strength = tl.load(Strength + mi, j < M, 0.)
        da = tl.load(DrmAge + mi, j < M, 0)
    step = tl.load(Step + b)
    streak = tl.load(Streak + b)
    # Represent the FIFO as a circular buffer until the final store.
    head = tl.full((), 0, tl.int32)
    for i in tl.range(0, n, num_stages=1):
        row = b * n + i
        step += 1
        flag = tl.load(Flags + row)
        eligible = (flag & 1) != 0
        pos = tl.load(Pos + row * D + d, d < D, 0.)
        score = tl.load(Quality + row)
        sim = _best(anchor, av, pos).to(tl.float64)
        accepted = eligible & ((flag & 6) == 6) & (sim >= tl.full((), 0.30, tl.float64))
        streak = tl.where(accepted, 0, streak + eligible.to(tl.int32))
        if R > 0:
            put = accepted & (j == head)
            recent = tl.where(put[:, None], pos[None, :], recent)
            rq = tl.where(put, score.to(tl.float32), rq)
            rt = tl.where(put, step, rt)
            rv = rv | put
            head = (head + accepted.to(tl.int32)) % R
        if L > 0:
            admit = accepted & ((flag & 8) != 0) & (sim >= tl.full((), 0.42, tl.float64))
            long_mem, lq, lt, lv = _long_write(long_mem, lq, lt, lv, j, pos, score, step, admit, L, GAP)
        if DRM:
            # Expiry and cancellation precede mining even on a frame
            # whose foreground write replaces the last matching positive.
            age += pv.to(tl.int32)
            discard = pv & ((age > TTL) | (accepted & (_sim(prov, pos) >= PCAP)))
            pv = pv & ~discard
            prov = tl.where(discard[:, None], 0., prov)
            count = tl.where(discard, 0, count)
            age = tl.where(discard, 0, age)
            cy = tl.where(discard, 0., cy)
            cx = tl.where(discard, 0., cx)
            da += dv.to(tl.int32)
            strength = tl.where(tl.sum(dv.to(tl.int32), 0) > 0, strength * DECAY, strength)
            evict = dv & ((strength < 0.15) | (accepted & (_sim(drm, pos) >= PCAP)))
            dv = dv & ~evict
            drm = tl.where(evict[:, None], 0., drm)
            strength = tl.where(evict, 0., strength)
            da = tl.where(evict, 0, da)
            if P > 0:
                neg = tl.load(Neg + row * D + d, d < D, 0.)
                y = tl.load(Center + 2 * row)
                x = tl.load(Center + 2 * row + 1)
                veto = accepted | (((flag & 16) != 0) & (sim >= tl.full((), 0.45, tl.float64)))
                mine = eligible & ((flag & 32) != 0)
                mine &= _separate(neg, anchor, av, recent, rv, long_mem, lv, pos, veto, ACAP, PCAP)
                ds = tl.where(dv, _sim(drm, neg), -2.)
                hit_d = tl.max(ds, 0).to(tl.float64) >= tl.full((), 0.84, tl.float64)
                best_d = tl.argmax(ds, 0)
                near = tl.sqrt_rn((cy - y) * (cy - y) + (cx - x) * (cx - x)) <= 0.60
                ps = tl.where(pv & near, _sim(prov, neg), -2.)
                hit_p = tl.max(ps, 0) >= 0.76
                best_p = tl.argmax(ps, 0)
                # Exactly one blend needs a second collision check.
                old_d = _select(drm, j == best_d)
                old_p = _select(prov, j == best_p)
                blend = _unit(tl.where(hit_d, 0.8 * old_d + 0.2 * neg, 0.65 * old_p + 0.35 * neg))
                safe = _separate(blend, anchor, av, recent, rv, long_mem, lv, pos, veto, ACAP, PCAP)
                match = hit_d | hit_p
                write = mine & (~match | safe)
                next_count = tl.max(tl.where(j == best_p, count, 0), 0) + 1
                promote = write & ~hit_d & hit_p & (next_count >= OBS) & (M > 0)
                free_d = tl.min(tl.where(~dv & (j < M), j, M), 0)
                weak = tl.argmin(tl.where(j < M, strength, float("inf")), 0)
                new_d = promote & (j == tl.where(free_d < M, free_d, weak))
                boost = write & hit_d & (j == best_d)
                drm = tl.where((new_d | boost)[:, None], blend[None, :], drm)
                strength = tl.where(new_d, 1., tl.where(boost, tl.minimum(1., strength + 0.25), strength))
                da = tl.where(new_d | boost, 0, da)
                dv = dv | new_d
                free_p = tl.min(tl.where(~pv & (j < P), j, P), 0)
                oldest = tl.argmax(tl.where(j < P, age, -1), 0)
                slot = tl.where(hit_p, best_p, tl.where(free_p < P, free_p, oldest))
                put_p = write & ~hit_d & (j == slot)
                remove = promote & put_p
                pv = (pv | put_p) & ~remove
                age = tl.where(put_p, 0, age)
                count = tl.where(put_p, tl.where(promote, 0, tl.where(hit_p, next_count, 1)), count)
                cy = tl.where(put_p, tl.where(promote, 0., tl.where(hit_p, 0.5 * (cy + y), y)), cy)
                cx = tl.where(put_p, tl.where(promote, 0., tl.where(hit_p, 0.5 * (cx + x), x)), cx)
                new_p = tl.where(promote, 0., tl.where(hit_p, blend, neg))
                prov = tl.where(put_p[:, None], new_p[None, :], prov)
    tl.store(Step + b, step)
    tl.store(Streak + b, streak)
    if R > 0:
        dest = (j + R - head) % R
        _write_slots(Recent, b, tl.where(j < R, dest, R), d, recent, R, D)
        tl.store(RecentQual + b * R + dest, rq, j < R)
        tl.store(RecentStep + b * R + dest, rt, j < R)
        tl.store(RecentValid + b * R + dest, rv, j < R)
    _write_slots(Long, b, j, d, long_mem, L, D)
    tl.store(LongQual + li, lq, j < L)
    tl.store(LongStep + li, lt, j < L)
    tl.store(LongValid + li, lv, j < L)
    if DRM:
        _write_slots(Prov, b, j, d, prov, P, D)
        tl.store(Count + pi, count, j < P)
        tl.store(Age + pi, age, j < P)
        tl.store(XY + 2 * pi, cy, j < P)
        tl.store(XY + 2 * pi + 1, cx, j < P)
        tl.store(ProvValid + pi, pv, j < P)
        _write_slots(Drm, b, j, d, drm, M, D)
        tl.store(Strength + mi, strength, j < M)
        tl.store(DrmAge + mi, da, j < M)
        tl.store(DrmValid + mi, dv, j < M)


_NATIVE_WRITER = bank.update_object_bank_post_chunk
_WRITER_SIGNATURE = inspect.signature(_NATIVE_WRITER)
WRITER_MODES = ("prompt_parts", "pos_bank", "pos_provisional_drm", "pos_drm_presence", "decoder_compic2")


def _descriptors(weights, tokens):
    if weights.ndim == 3:
        return torch.bmm(weights, tokens)
    return torch.bmm(weights[:, None, :], tokens).squeeze(1)


def _pool_descriptors(weights, tokens, kernels, bg=None):
    rows, cells, d = tokens.shape
    drm = bg is not None
    if (d == 128 and cells in (2304, 4096, 5184)) or (cells == 64 and d % 8 == 0):
        # GB300 uses nine vector-aligned splits at teacher resolutions
        # and a single four-products-per-lane reduction for small maps.
        chunk = 128 if cells == 64 else triton.cdiv(cells, 9 * 8) * 8
        parts = weights.size(1) if weights.ndim == 3 else 1
        raw = tokens.new_empty((*weights.shape[:-1], d))
        neg = torch.empty_like(raw) if drm else None
        kernels.append(_descriptor_kernel[(d // 8, rows * parts)](
            weights.contiguous(), bg, tokens.contiguous(), raw, neg, cells, d, 8, chunk, drm, parts,
            num_warps=2, enable_fp_fusion=False))
        return raw, neg
    return _descriptors(weights, tokens), _descriptors(bg, tokens) if drm else None


@triton.jit
def _competitor_descriptor_kernel(W, Z, Raw, Mass, N: tl.constexpr, BLOCK: tl.constexpr):
    # The decoder's 48-channel GEMV uses 16 blocks of 128 lanes.
    row = tl.program_id(1)
    col = tl.program_id(0) * 4 + tl.arange(0, 4)
    lane = tl.arange(0, 128)
    raw = tl.full((4,), 0., tl.float32)
    for i in tl.static_range(4):
        acc = tl.full((4,), 0., tl.float32)
        for j in tl.range(4, num_stages=1):
            v = tl.full((128, 4), 0., tl.float32)
            for k in tl.static_range(tl.cdiv(N, 2048)):
                idx = k * 2048 + j * 512 + i * 128 + lane
                loc = row * N + idx
                z = tl.load(Z + loc[:, None] * 48 + col[None, :], idx[:, None] < N, 0.)
                v = tl.fma(z, tl.load(W + loc, idx < N, 0.)[:, None], v)
            acc += tl.reshape(_butterfly(v, 1, 128, 4), (4,))
        raw += acc
    tl.store(Raw + row * 48 + col, raw)
    if tl.program_id(0) == 0:
        cell = tl.arange(0, BLOCK)
        w = tl.load(W + row * N + cell, cell < N, 0.)
        tl.store(Mass + row, _row_mass(w, N, BLOCK))


@triton.jit
def _competitor_scan(Candidates, Keep, Protos, Valid, Strength, n,
                     D: tl.constexpr, WIDTH: tl.constexpr, S: tl.constexpr,
                     BLOCK: tl.constexpr, DECAY: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    d = tl.arange(0, WIDTH)
    idx = b * S + j
    slots = _read_slots(Protos, b, j, d, S, D)
    valid = tl.load(Valid + idx, j < S, False)
    strength = tl.load(Strength + idx, j < S, 0.)
    for i in range(n):
        strength *= DECAY
        valid = valid & (strength >= 0.15)
        free = tl.min(tl.where((j < S) & ~valid, j, S), 0)
        weak = tl.argmin(tl.where(j < S, strength, float("inf")), 0)
        row = b * n + i
        write = tl.load(Keep + row) & (j == tl.where(free < S, free, weak))
        v = tl.load(Candidates + row * D + d, d < D, 0.)
        slots = tl.where(write[:, None], v[None, :], slots)
        strength = tl.where(write, 1., strength)
        valid = valid | write
    _write_slots(Protos, b, j, d, slots, S, D)
    tl.store(Valid + idx, valid, j < S)
    tl.store(Strength + idx, strength, j < S)


@triton.jit
def _parts_scan(Candidates, Keep, Rates, Slow, n,
                P: tl.constexpr, D: tl.constexpr, WIDTH: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, WIDTH)
    for part in range(P):
        dest = (b * P + part) * D + j
        v = tl.load(Slow + dest, j < D, 0.)
        for i in range(n):
            row = b * n + i
            idx = row * P + part
            c = tl.load(Candidates + idx * D + j, j < D, 0.)
            rate = tl.load(Rates + row)
            blend = (1. - rate).to(tl.float32) * v + rate.to(tl.float32) * c
            v = tl.where(tl.load(Keep + idx), _unit(blend), v)
        tl.store(Slow + dest, v, j < D)


def _write_competitors(kw, state, n, acap, decay, kernels):
    dec = kw["dec_out"]
    if dec is None or "writer_tok" not in dec:
        return state
    if state.dec_fg_valid is not None and state.dec_fg_proto is not None:
        live = dec["live_prompt_proto"].float()
        seed = ~state.dec_fg_valid & dec["live_prompt_valid"].bool() & bank._valid_descriptor(live)
        state.dec_fg_valid |= seed
        state.dec_fg_proto = torch.where(seed[..., None], live, state.dec_fg_proto)
    state.global_frame_step += n
    if not n or state.dec_comp_valid is None or state.dec_comp_strength is None:
        return state
    bk, slots = state.dec_comp_valid.shape
    if not bk or not slots:
        return state
    if state.dec_fg_valid is None or state.dec_comp_protos is None:
        for _ in range(n):
            state.dec_comp_strength.mul_(decay)
            state.dec_comp_valid &= state.dec_comp_strength >= 0.15
        return state
    tokens, _, soft, valid, _, _, _ = _frontier(kw, n, dec, "writer_tok")
    rows, cells, d = tokens.shape
    if d != state.dec_comp_protos.size(-1):
        raise ValueError("incompatible competitor width")
    spatial = dec["s_pos_map"][:, -n:].float().reshape(rows, cells)
    weights = (1. - soft.reshape(rows, cells)) * (spatial > 0.35)
    if d == 48 and cells in (2304, 4096, 5184):
        mass = weights.new_empty(rows)
        raw = tokens.new_empty((rows, d))
        kernels.append(_competitor_descriptor_kernel[(d // 4, rows)](
            weights.contiguous(), tokens.contiguous(), raw, mass, cells, triton.next_power_of_2(cells),
            num_warps=4, enable_fp_fusion=False))
    else:
        mass = weights.sum(1)
        raw, _ = _pool_descriptors(weights, tokens, kernels)
    raw = raw * mass.clamp_min(0.01).reciprocal()[:, None]
    candidate = bank._safe_l2_norm_fp32(raw)
    valid &= (mass.double() > 0.01) & bank._valid_descriptor(raw)
    valid &= state.dec_fg_valid.expand(bk, n).reshape(rows)
    if state.dec_fg_proto is not None:
        sim = (candidate.view(bk, n, d) * state.dec_fg_proto).sum(-1)
        valid &= ~(sim.flatten().double() > acap)
    kernels.append(_competitor_scan[(bk,)](
        candidate, valid, state.dec_comp_protos, state.dec_comp_valid, state.dec_comp_strength,
        n, d, triton.next_power_of_2(d), slots, triton.next_power_of_2(slots), decay,
        num_warps=1, enable_fp_fusion=False))
    return state


def _write_parts(kw, state, n, kernels):
    state.global_frame_step += n
    rate = kw["part_ema_rate"]
    bk, parts, d = state.immutable_part_protos.shape
    if rate <= 0 or not parts:
        return state
    z, _, soft, valid, occ, iou, _ = _frontier(kw, n, kw["mid_out"], "z_enc")
    rows, cells, _ = z.shape
    quality = 0.5 * (occ.double() + iou.double())
    valid &= (quality >= 0.70) & (soft.flatten(1).sum(1).double() > 0.25)
    imm = state.immutable_part_protos
    scores = torch.bmm(z.reshape(bk, n * cells, d), imm.transpose(1, 2)).view(rows, cells, parts)
    weights = soft.view(rows, cells, 1) * torch.softmax(6. * scores, -1)
    raw, _ = _pool_descriptors(weights.transpose(1, 2), z, kernels)
    cand = bank._safe_l2_norm_fp32(raw)
    sim = (cand.view(bk, n, parts, d) * imm[:, None]).sum(-1)
    keep = valid[:, None] & (weights.sum(1).double() > 0.05)
    keep &= (state.part_valid[:, None] & (sim.double() >= 0.70)).view(rows, parts)
    kernels.append(_parts_scan[(bk,)](
        cand, keep, quality * rate, state.slow_part_protos, n, parts, d,
        triton.next_power_of_2(d), num_warps=1, enable_fp_fusion=False))
    return state


def _frontier(kw, n, mid, token_key):
    mask = kw["mask_logits"]
    b, t, k, h, w = mask.shape
    rows = b * k * n
    tokens = mid[token_key][:, -n:].float()
    hp, wp, d = tokens.shape[-3:]
    cells = hp * wp
    tokens = tokens.reshape(rows, cells, d)
    logits = mask[:, -n:].transpose(1, 2).reshape(rows, 1, h, w).float()

    def frontier(x):
        if x.shape == (b, t, k):
            x = x.transpose(1, 2)
        return x.reshape(b * k, t)[:, -n:].reshape(rows).float().contiguous()

    occ = frontier(kw["occ_logits"])
    valid = torch.isfinite(logits).flatten(1).all(1) & torch.isfinite(occ)
    admit = None
    if "admit_prob" in mid:
        admit = mid["admit_prob"].reshape(b * k, t)[:, -n:].reshape(rows).float().contiguous()
        valid &= torch.isfinite(admit)
    occ = torch.sigmoid(occ.clamp(-20., 20.))
    iou = occ
    if kw["pred_iou"] is not None:
        raw = frontier(kw["pred_iou"])
        valid &= torch.isfinite(raw)
        iou = raw.clamp(0., 1.)

    # Use ATen's adaptive-area convention even for nonintegral strides.
    soft = torch.nn.functional.adaptive_avg_pool2d(torch.sigmoid(logits), (hp, wp))
    return tokens, logits, soft, valid, occ, iou, admit


def _pool(kw, n, drm, kernels):
    mid = kw["mid_out"]
    tokens, logits, soft, valid, occ, iou, admit = _frontier(kw, n, mid, "writer_tok")
    rows, cells, d = tokens.shape
    hp, wp = soft.shape[-2:]
    if admit is None:
        raise KeyError("admit_prob")
    v11 = bool(kw["objbank_v11_gates"])
    hard = torch.nn.functional.adaptive_avg_pool2d((logits > 0).float(), (hp, wp)) if v11 else None
    halo = torch.nn.functional.max_pool2d((hard > 0).float(), 5, 1, 2) if v11 and drm else None
    sp = mid["s_pos_map"][:, -n:].float().reshape(rows, cells).contiguous() if drm else None
    fg = soft.new_empty((rows, cells))
    bg = torch.empty_like(fg) if drm else None
    center = soft.new_empty((rows, 2)) if drm else None
    flags = soft.new_empty(rows, dtype=torch.int32)
    quality = soft.new_empty(rows, dtype=torch.float64)
    kernels.append(_pool_kernel[(rows,)](
        soft, hard, halo, sp, fg, bg, center, flags, valid, occ, iou, admit, quality,
        hp, wp, triton.next_power_of_2(cells), v11, drm, num_warps=4, enable_fp_fusion=False))

    raw, raw_neg = _pool_descriptors(fg, tokens, kernels, bg)
    pos = bank._safe_l2_norm_fp32(raw)
    # A bad descriptor skips this frame entirely. A finite empty frame
    # still increments the rejection streak and may mine a v1 negative.
    flags &= ~(((flags & 2) != 0) & ~bank._valid_descriptor(raw)).int()
    neg = None
    if drm:
        neg = bank._safe_l2_norm_fp32(raw_neg)
        flags &= ~((~bank._valid_descriptor(raw_neg)).int() << 5)
    return pos, neg, center, flags, quality


def _check_carry(state, bk, device):
    """Reject malformed carry before handing any raw slot pointers to Triton."""
    d = state.prompt_proto.size(-1)
    parts = state.part_valid.size(1)
    if (state.prompt_proto.shape != (bk, 1, d) or state.prompt_valid.shape != (bk, 1)
            or state.part_valid.shape != (bk, parts)
            or state.immutable_part_protos.shape != (bk, parts, d)
            or state.slow_part_protos.shape != (bk, parts, d)
            or state.global_frame_step.shape != (bk,) or state.occ_streak.shape != (bk,)):
        raise ValueError("inconsistent object-bank anchor or counter geometry")
    for prefix, extra in (("recent", ("qual", "step")), ("long", ("qual", "step")),
                          ("prov_neg", ("age", "count")), ("drm", ("strength", "age"))):
        valid = getattr(state, prefix + "_valid")
        shape = (bk, valid.size(1))
        if (valid.shape != shape or getattr(state, prefix + "_protos").shape != (*shape, d)
                or any(getattr(state, prefix + "_" + key).shape != shape for key in extra)):
            raise ValueError(f"inconsistent object-bank {prefix} geometry")
    if state.prov_neg_centroid.shape != (*state.prov_neg_valid.shape, 2):
        raise ValueError("inconsistent provisional centroid geometry")
    if state.dec_comp_valid is not None:
        shape = (bk, state.dec_comp_valid.size(1))
        if (state.dec_comp_valid.shape != shape
                or (state.dec_comp_protos is not None and state.dec_comp_protos.shape[:-1] != shape)
                or (state.dec_comp_strength is not None and state.dec_comp_strength.shape != shape)):
            raise ValueError("inconsistent decoder competitor geometry")
    if any(x.device != device for x in vars(state).values() if isinstance(x, torch.Tensor)):
        raise ValueError("object-bank carry and logits must share a device")


def _write(kw, kernels):
    mode = bank.normalize_objbank_mode(kw["mode"])
    mask = kw["mask_logits"]
    if mask.ndim != 5:
        raise ValueError(f"Expected 5D mask_logits, got shape={tuple(mask.shape)}")
    b, t, k, _, _ = mask.shape
    bk = b * k
    n = kw["objbank_update_last_n"]
    if n is None:
        n = t - 1
    if not isinstance(n, int) or not 0 <= n < t:
        raise ValueError(f"objbank_update_last_n={n} must exclude prompt slot zero (T={t})")
    incoming = kw["incoming_state"]
    if incoming is not None and (incoming.mode != mode or incoming.prompt_proto.size(0) != bk):
        raise ValueError("Object-bank mode or batch geometry changed within episode")
    if incoming is not None and incoming.initialized:
        _check_carry(incoming, bk, mask.device)
        state = bank.clone_detached_tree(incoming)
        for key, value in vars(state).items():
            if isinstance(value, torch.Tensor) and not value.is_contiguous():
                setattr(state, key, value.contiguous())
    else:
        state = bank.make_empty_object_bank_state(
            bk, mode=mode, device=mask.device, **{key: kw[key] for key in (
                "d_bank", "num_parts", "recent_slots", "long_slots", "prov_neg_slots", "drm_slots")})
    v11 = bool(kw["objbank_v11_gates"])
    drm = mode in ("pos_provisional_drm", "pos_drm_presence")
    acap, pcap = bank.resolve_drm_similarity_caps(**{key: kw[key] for key in (
        "objbank_v11_gates", "max_anchor_sim_cap", "max_pos_sim_cap", "cancel_reacq_sim")})
    decay = (0.90 if v11 else 0.96) if kw["drm_decay"] is None else float(kw["drm_decay"])
    if mode == "decoder_compic2":
        return _write_competitors(kw, state, n, acap, decay, kernels)
    mid = kw["mid_out"]
    if mid is None:
        return state
    prompt, parts = mid["live_prompt_proto"].float(), mid["live_part_protos"].float()
    seed = ~state.prompt_valid & mid["live_prompt_valid"].bool() & bank._valid_descriptor(prompt)
    state.prompt_proto = torch.where(seed[..., None], prompt, state.prompt_proto)
    state.prompt_valid |= seed
    add = ~state.part_valid & state.prompt_valid & mid["live_part_valid"].bool() & bank._valid_descriptor(parts)
    state.immutable_part_protos = torch.where(add[..., None], parts, state.immutable_part_protos)
    state.slow_part_protos = torch.where(add[..., None], parts, state.slow_part_protos)
    state.part_valid |= add
    if incoming is not None and drm:
        bank.purge_anchor_colliding_negatives(
            state, acap, anchor_mask=torch.cat((seed, add), 1),
            include_live_positives=True, live_pos_sim_cap=pcap)
    if not bk or not n:
        return state

    if mode == "prompt_parts":
        return _write_parts(kw, state, n, kernels)
    d = state.prompt_proto.size(-1)
    if mid["writer_tok"].shape[:2] != (bk, t) or mid["writer_tok"].size(-1) != d:
        raise ValueError("incompatible object-bank writer geometry")
    anchor = torch.cat((state.prompt_proto, state.immutable_part_protos), 1)
    av = torch.cat((state.prompt_valid, state.part_valid), 1)
    if av.shape != anchor.shape[:2] or anchor.size(-1) != d:
        raise ValueError("incompatible object-bank anchors")
    dims = [x.size(1) for x in (av, state.recent_valid, state.long_valid, state.prov_neg_valid, state.drm_valid)]
    obs = kw["min_confirm_obs"]
    pooled = _pool(kw, n, drm, kernels)
    kernels.append(_scan_kernel[(bk,)](
        *pooled, anchor, av, state.recent_protos, state.recent_qual, state.recent_step, state.recent_valid,
        state.long_protos, state.long_qual, state.long_step, state.long_valid,
        state.prov_neg_protos, state.prov_neg_count, state.prov_neg_age, state.prov_neg_centroid,
        state.prov_neg_valid, state.drm_protos, state.drm_strength, state.drm_age, state.drm_valid,
        state.global_frame_step, state.occ_streak, n, d, triton.next_power_of_2(d),
        *dims, triton.next_power_of_2(max(dims)), drm, int(kw["min_long_gap"]), int(kw["prov_neg_ttl"]),
        decay, (3 if v11 else 2) if obs is None else int(obs), acap, pcap,
        num_warps=8 if drm else 4, enable_fp_fusion=False))
    return state


@torch.no_grad()
def _dispatch(kwargs, kernels):
    mask = kwargs["mask_logits"]
    if (not mask.is_cuda or bank.normalize_objbank_mode(kwargs["mode"]) not in WRITER_MODES
            or bank.is_checkpoint_or_aux_replay_active()
            or torch.cuda.get_device_capability(mask.device) != (10, 3)):
        return _NATIVE_WRITER(**kwargs)
    bound = _WRITER_SIGNATURE.bind(**kwargs)
    bound.apply_defaults()
    with torch.cuda.device(mask.device), torch.autocast("cuda", enabled=False):
        return _write(bound.arguments, kernels)


@wraps(_NATIVE_WRITER)
def update_object_bank_post_chunk(**kwargs):
    return _dispatch(kwargs, [])


def _install_writer(stack):
    key = "update_object_bank_post_chunk"
    if getattr(bank, key) is not _NATIVE_WRITER:
        raise RuntimeError("ObjectBank writer already overridden")
    stack.callback(_restore_attr, bank, key, _NATIVE_WRITER, update_object_bank_post_chunk)
    setattr(bank, key, update_object_bank_post_chunk)


def install_g71c_objbank_triton():
    """Install the SM103 post-chunk writer until the last lease closes."""
    return _acquire("writer", _install_writer)
