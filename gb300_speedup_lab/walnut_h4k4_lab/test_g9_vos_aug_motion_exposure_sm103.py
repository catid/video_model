#!/usr/bin/env python3
"""Standalone runner for Task G9-B #2 (`g9_vos_aug_motion_exposure_sm103.py`): fused motion blur + exposure ramp.

  --mode gpu      bit-exact parity vs the pure-torch FP32 reference (planner + blur/exposure; gates FP32 <= 2 ULP,
                  BF16 <= 1 ULP of ref.to(bf16)) over portrait / landscape / odd / degenerate sizes x both norms x
                  4D / 5D / strided layouts x BF16 / FP32; adversarial L=1 / theta edges / huge steps / reflect /
                  extreme exposure / out-of-range inputs; all-inactive + mixed batches bit-untouched (+ scratch
                  untouched); reference semantics cross-checked against F.grid_sample(border / reflection);
                  vos_aug splice conventions (flat flags on strided scratch slices, foreign flag bits preserved,
                  blur_tmp-like scratch slice); 0 host syncs (sync_debug_mode=error); CUDA-graph replay == eager
  --mode spills   ptxas 0/0/0 B (-O3 and -O3 -lineinfo --regAllocOptLevel=2) + 0 divergent barriers + SMEM <= 99 KB
                  over every launched G9 specialization
  --mode bench    CUDA-graph-timed 8x8x512 / 8x16x512 (B x T x S): all-active / ~25%-active / none-active -> JSON
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from gb300_speedup_lab.walnut_h4k4_lab import g9_vos_aug_motion_exposure_sm103 as g9  # noqa: E402

if __name__ != "__main__" and not torch.cuda.is_available():  # standalone GPU runner; keep pytest CPU collection clean
    import pytest

    pytest.skip("test_g9_vos_aug_motion_exposure_sm103 is a CUDA-only standalone runner", allow_module_level=True)

DEV = torch.device("cuda")
MB, EX, RF = g9.G9_FLAG_MOTION_BLUR, g9.G9_FLAG_EXPOSURE, g9.G9_FLAG_REFLECT_PAD
VOS_FOREIGN_BITS = (1 << 0) | (1 << 2) | (1 << 5) | (1 << 7) | (1 << 12)  # OOB_MEAN_PAD, ZERO_MASKS, DO_CJ, DO_BLUR, AA
NORMS = ("imagenet", "minus1_1")
DTYPES = (torch.float32, torch.bfloat16)
STATS = {"fp32_elems": 0, "fp32_neq": 0, "fp32_max_ulp": 0, "bf16_elems": 0, "bf16_neq": 0, "bf16_max_ulp": 0}


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _frames(B, T, H, W, dt, seed, norm, scale=1.0):
    """Normalized frames from linear pixels in ~[-0.15, 1.15]*scale (exercises the exposure clamp)."""
    g = _gen(seed)
    lin = (torch.rand((B, T, 3, H, W), device=DEV, generator=g) * 1.3 - 0.15) * scale
    mean, std = g9._norm_consts(norm)
    m = torch.tensor(mean, device=DEV).view(1, 1, 3, 1, 1)
    s = torch.tensor(std, device=DEV).view(1, 1, 3, 1, 1)
    return ((lin - m) / s).to(dt)


def _ulp_f32(ref: torch.Tensor) -> torch.Tensor:
    a = ref.abs().clamp_min(torch.finfo(torch.float32).tiny)
    return torch.nextafter(a, torch.full_like(a, math.inf)) - a


def _ulp_bf16(ref_bf: torch.Tensor) -> torch.Tensor:
    a = ref_bf.float().abs()
    e = torch.floor(torch.log2(a.clamp_min(2.0 ** -126)))
    return torch.exp2(e - 7)


def _check(out: torch.Tensor, frames_in: torch.Tensor, flags, meta, norm, tag) -> None:
    ref = g9.g9_motion_exposure_reference(frames_in, flags, meta, rgb_norm=norm)
    if out.dtype == torch.float32:
        d = (out - ref).abs()
        ulps = d / _ulp_f32(ref)
        n_neq = int((out != ref).sum())
        mu = float(ulps.max()) if out.numel() else 0.0
        STATS["fp32_elems"] += out.numel(); STATS["fp32_neq"] += n_neq; STATS["fp32_max_ulp"] = max(STATS["fp32_max_ulp"], mu)
        assert torch.isfinite(out).all(), tag
        assert mu <= 2.0, (tag, "fp32 ulp", mu, float(d.max()))
    else:
        rb = ref.to(torch.bfloat16)
        d = (out.float() - rb.float()).abs()
        ulps = d / _ulp_bf16(rb)
        n_neq = int((out != rb).sum())
        mu = float(ulps.max()) if out.numel() else 0.0
        STATS["bf16_elems"] += out.numel(); STATS["bf16_neq"] += n_neq; STATS["bf16_max_ulp"] = max(STATS["bf16_max_ulp"], mu)
        assert torch.isfinite(out.float()).all(), tag
        assert mu <= 1.0, (tag, "bf16 ulp", mu)
    # inactive frames are bit-untouched (never read nor written)
    f5i, f5o = g9._as5d(frames_in), g9._as5d(out)
    fl = flags.reshape(-1).cpu()
    mt = meta.reshape(-1, g9.G9_ME_STRIDE)[:, 2].cpu()
    N = f5i.shape[0] * f5i.shape[1]
    for i in range(N):
        act = ((int(fl[i]) & MB) and int(mt[i]) > 1) or (int(fl[i]) & EX)
        if not act:
            b, t = divmod(i, f5i.shape[1])
            assert torch.equal(f5i[b, t], f5o[b, t]), (tag, "inactive frame touched", i)


def _run(frames: torch.Tensor, flags, meta, norm, **kw) -> torch.Tensor:
    out = frames.clone()
    g9.g9_motion_exposure_(out, flags, meta, rgb_norm=norm, **kw)
    return out


# ----------------------------------------------------------------------------- tests


def test_plan_exact() -> dict[str, Any]:
    n = 0
    cfgs = [
        dict(p_blur=0.5, p_expo=0.5),
        dict(p_blur=1.0, p_expo=1.0, blur_taps=(1, 64), blur_step=1.5),
        dict(p_blur=0.0, p_expo=1.0, gain_range=(0.25, 4.0), gamma_range=(0.3, 3.0), offset_range=(-0.3, 0.3)),
        dict(p_blur=1.0, p_expo=0.0, blur_taps=(1, 1)),
        dict(p_blur=0.3, p_expo=0.7, blur_taps=(64, 64), blur_step=0.25),
    ]
    for (B, T) in ((1, 1), (3, 1), (8, 8), (8, 16), (5, 7), (16, 2), (1, 33)):
        for ci, cfg in enumerate(cfgs):
            seed = 1000 + n
            fl_in = torch.randint(0, 1 << 15, (B, T), device=DEV, dtype=torch.int32, generator=_gen(seed))
            flags, meta, rand = g9.g9_plan_motion_exposure(B, T, DEV, flags=fl_in.clone(), generator=_gen(seed + 1), **cfg)
            fr, mr = g9.g9_plan_motion_exposure_reference(rand, T, flags_in=fl_in, **cfg)
            assert torch.equal(flags, fr), ("plan flags", B, T, ci)
            assert torch.equal(meta, mr), ("plan meta", B, T, ci, float((meta - mr).abs().max()))
            assert torch.equal(flags & ~(MB | EX), fl_in & ~(MB | EX)), "foreign flag bits not preserved"
            nt = meta[..., 2]
            lo, hi = cfg.get("blur_taps", (3, 15))
            assert bool(((nt >= lo) & (nt <= hi) & (nt == nt.round())).all()), "taps out of range"
            if T > 1:  # smooth ramp hits both endpoints exactly
                r = rand
                g0 = torch.exp(torch.tensor(math.log(cfg.get("gain_range", (0.6, 1.6))[0]), device=DEV) +
                               torch.tensor(math.log(cfg.get("gain_range", (0.6, 1.6))[1]) - math.log(cfg.get("gain_range", (0.6, 1.6))[0]), device=DEV) * r[:, 4])
                assert torch.equal(meta[:, 0, 4], g0), "ramp start != gain0"
            n += 1
    print(f"  [plan] {n} (B,T,cfg) combos: flags & meta torch.equal vs FP32 reference; foreign bits preserved")
    return {"combos": n}


APPLY_SHAPES = [  # (B, T, H, W)
    (2, 4, 37, 53), (1, 3, 96, 40), (2, 2, 33, 97), (1, 2, 1, 9), (1, 2, 7, 1), (2, 3, 128, 96), (1, 1, 65, 63),
    (1, 2, 64, 64), (1, 2, 3, 130), (1, 2, 512, 512), (1, 2, 640, 360),
]


def test_apply_exact() -> dict[str, Any]:
    n = 0
    for si, (B, T, H, W) in enumerate(APPLY_SHAPES):
        for norm in NORMS:
            for dt in DTYPES:
                seed = 50 + 7 * n
                fr = _frames(B, T, H, W, dt, seed, norm)
                flags, meta, _ = g9.g9_plan_motion_exposure(B, T, DEV, generator=_gen(seed + 1), p_blur=0.6, p_expo=0.6,
                                                            blur_taps=(1, 13), blur_step=1.0 + 0.5 * (si % 3))
                flags.view(-1)[::3] |= RF  # every third frame uses reflect padding
                for layout in ("5d", "4d", "strided5d"):
                    if layout == "5d":
                        out = _run(fr, flags, meta, norm)
                        _check(out, fr, flags, meta, norm, (B, T, H, W, norm, dt, layout))
                    elif layout == "4d":
                        f4 = fr.reshape(B * T, 3, H, W)
                        out = _run(f4, flags, meta, norm)
                        _check(out, f4, flags, meta, norm, (B, T, H, W, norm, dt, layout))
                    else:  # frames live in a bigger [B, 2T, 3, H, W+5] buffer (strided B/T/H, unit W stride)
                        big = torch.zeros((B, 2 * T, 3, H, W + 5), device=DEV, dtype=dt)
                        view = big[:, ::2, :, :, 2:2 + W]
                        view.copy_(fr)
                        snap = big.clone()
                        g9.g9_motion_exposure_(view, flags, meta, rgb_norm=norm)
                        _check(view, fr, flags, meta, norm, (B, T, H, W, norm, dt, layout))
                        mask = torch.ones_like(big, dtype=torch.bool)
                        mask[:, ::2, :, :, 2:2 + W] = False
                        assert torch.equal(big[mask], snap[mask]), "wrote outside the strided view"
                    n += 1
    print(f"  [apply] {n} (shape x norm x dtype x layout) configs; FP32 {STATS['fp32_neq']}/{STATS['fp32_elems']} elems "
          f"!= ref (max {STATS['fp32_max_ulp']:.2f} ULP); BF16 {STATS['bf16_neq']}/{STATS['bf16_elems']} != bf16(ref) "
          f"(max {STATS['bf16_max_ulp']:.2f} ULP)")
    return {"configs": n, **STATS}


def _meta(N, *, cth=1.0, sth=0.0, taps=5, step=1.0, gain=1.0, gamma=1.0, off=0.0):
    m = torch.zeros((N, g9.G9_ME_STRIDE), device=DEV, dtype=torch.float32)
    m[:, 0], m[:, 1], m[:, 2], m[:, 3], m[:, 4], m[:, 5], m[:, 6] = cth, sth, float(taps), step, gain, gamma, off
    return m


def test_adversarial() -> dict[str, Any]:
    n = 0
    B, T, H, W = 2, 3, 45, 31
    N = B * T
    for norm in NORMS:
        for dt in DTYPES:
            fr = _frames(B, T, H, W, dt, 7 + n, norm, scale=1.0)
            # L = 1 (and L <= 0 / NaN-free garbage-low taps) with blur flag only -> exact no-op, scratch never touched
            for taps in (1.0, 0.0, -3.0, 1.9):
                flags = torch.full((N,), MB, device=DEV, dtype=torch.int32)
                tmp = torch.full((B, T, 3, H, W), float("nan"), device=DEV, dtype=dt)
                out = _run(fr, flags, _meta(N, taps=taps), norm, tmp=tmp)
                assert torch.equal(out, fr) and torch.isnan(tmp.float()).all(), ("L<=1 not a no-op", taps)
                n += 1
            # theta edge angles (exact axis-aligned, diagonals, tiny, negative, > pi), integer & fractional steps
            for th in (0.0, math.pi / 2, math.pi, -math.pi / 2, 3 * math.pi / 4, 1e-7, -1e-7, 2.5 * math.pi, math.pi / 4):
                for (taps, step) in ((2, 1.0), (5, 1.0), (9, 0.37), (64, 1.0), (3, 41.0)):
                    flags = torch.full((N,), MB, device=DEV, dtype=torch.int32)
                    flags[1::2] |= RF
                    meta = _meta(N, cth=math.cos(th), sth=math.sin(th), taps=taps, step=step)
                    _check(_run(fr, flags, meta, norm), fr, flags, meta, norm, ("theta", th, taps, step, norm, dt))
                    n += 1
            # exact axis-aligned unit vectors (cos/sin exactly 0/+-1)
            for (c, s) in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)):
                flags = torch.full((N,), MB | EX, device=DEV, dtype=torch.int32)
                meta = _meta(N, cth=c, sth=s, taps=7, gain=1.3, gamma=0.8, off=0.02)
                _check(_run(fr, flags, meta, norm), fr, flags, meta, norm, ("axis", c, s, norm, dt))
                n += 1
            # extreme exposure + out-of-range linear inputs (clamps), exposure-only and blur+exposure
            fr_wide = _frames(B, T, H, W, dt, 99 + n, norm, scale=1.8)
            for (gain, gamma, off) in ((0.0, 1.0, 0.0), (4.0, 0.3, -0.2), (0.25, 3.0, 0.3), (1.0, 1.0, 0.0), (1.7, 1e-3, 0.0)):
                for fl in (EX, MB | EX, EX | RF):
                    flags = torch.full((N,), fl, device=DEV, dtype=torch.int32)
                    meta = _meta(N, cth=0.6, sth=0.8, taps=4, step=2.0, gain=gain, gamma=gamma, off=off)
                    _check(_run(fr_wide, flags, meta, norm), fr_wide, flags, meta, norm, ("expo", gain, gamma, off, fl, norm, dt))
                    n += 1
    print(f"  [adversarial] {n} cases: L<=1 exact no-op (scratch untouched), 9 theta edges x 5 (taps, step) incl. "
          f"64 taps & step 41 px > W (border + reflect), exact axis vectors, extreme gain/gamma/offset + clamps: PASS")
    return {"cases": n}


def test_inactive_and_mixed() -> dict[str, Any]:
    n = 0
    B, T, H, W = 4, 6, 70, 50
    N = B * T
    for norm in NORMS:
        for dt in DTYPES:
            fr = _frames(B, T, H, W, dt, 300 + n, norm)
            # all-inactive (incl. foreign vos_aug bits + reflect): bit-untouched, scratch untouched
            for fl_val in (0, VOS_FOREIGN_BITS | RF):
                flags = torch.full((N,), fl_val, device=DEV, dtype=torch.int32)
                tmp = torch.full((B, T, 3, H, W), 7.0, device=DEV, dtype=dt)
                out = _run(fr, flags, _meta(N, taps=9, gain=2.0), norm, tmp=tmp)
                assert torch.equal(out, fr) and bool((tmp == 7.0).all()), "inactive batch touched"
                n += 1
            # mixed: 25 % of clips active (per-clip) + per-frame mixing inside a clip
            flags, meta, _ = g9.g9_plan_motion_exposure(B, T, DEV, generator=_gen(400 + n), p_blur=1.0, p_expo=1.0, blur_taps=(2, 11))
            flags.view(B, T)[1:] = 0
            flags.view(B, T)[2, 1::2] = MB
            flags.view(B, T)[3, 0] = EX | VOS_FOREIGN_BITS
            _check(_run(fr, flags, meta, norm), fr, flags, meta, norm, ("mixed", norm, dt))
            n += 1
    print(f"  [inactive/mixed] {n} cases: all-inactive (incl. foreign vos_aug bits) bit-untouched + scratch untouched; "
          f"mixed per-clip / per-frame batches exact, inactive frames bit-untouched")
    return {"cases": n}


def test_reference_vs_grid_sample() -> dict[str, Any]:
    """Independent semantics check of the reference: mean of L F.grid_sample(align_corners=False) taps in linear space."""
    n = 0
    for (H, W) in ((37, 53), (64, 33), (5, 80)):
        for refl in (False, True):
            for (th, taps, step) in ((0.3, 7, 1.0), (2.0, 12, 0.6), (math.pi / 2, 3, 9.0), (4.0, 5, 30.0)):
                fr = _frames(1, 1, H, W, torch.float32, 11 + n, "imagenet")
                flags = torch.tensor([MB | (RF if refl else 0)], device=DEV, dtype=torch.int32)
                meta = _meta(1, cth=math.cos(th), sth=math.sin(th), taps=taps, step=step)
                ref = g9.g9_motion_exposure_reference(fr, flags, meta, rgb_norm="imagenet")
                mean = torch.tensor(g9.IMAGENET_MEAN, device=DEV).view(1, 3, 1, 1)
                std = torch.tensor(g9.IMAGENET_STD, device=DEV).view(1, 3, 1, 1)
                lin = fr[0] * std + mean
                ys, xs = torch.meshgrid(torch.arange(H, device=DEV, dtype=torch.float64),
                                        torch.arange(W, device=DEV, dtype=torch.float64), indexing="ij")
                acc = torch.zeros_like(lin, dtype=torch.float64)
                for k in range(taps):
                    o = (k - (taps - 1) / 2) * step
                    gx = (2 * (xs + o * math.cos(th)) + 1) / W - 1
                    gy = (2 * (ys + o * math.sin(th)) + 1) / H - 1
                    grid = torch.stack([gx, gy], -1)[None]
                    acc += F.grid_sample(lin.double(), grid, mode="bilinear",
                                         padding_mode="reflection" if refl else "border", align_corners=False)
                gs = (acc / taps - mean.double()) / std.double()
                err = float((ref[0].double() - gs).abs().max())
                assert err < 2e-5, (H, W, refl, th, taps, step, err)
                n += 1
    print(f"  [semantics] reference == mean of L F.grid_sample(bilinear, border|reflection, align_corners=False) taps "
          f"(FP64) to < 2e-5 over {n} cases")
    return {"cases": n}


def test_vos_aug_splice_conventions() -> dict[str, Any]:
    """vos_aug passes `sc.flags[:B, :T]` slices of a bigger [max_b, max_t] scratch and indexes them flat (b*T+t),
    plus `sc.blur_tmp[:B, :T, :, :H, :W]` scratch slices. The low-level launcher must honour exactly that."""
    B, T, H, W = 3, 4, 48, 40
    nb, nt, nhw = 4, 8, 64
    res = {}
    for norm in NORMS:
        for dt in DTYPES:
            fr = _frames(B, T, H, W, dt, 77, norm)
            sc_flags = torch.full((nb, nt), VOS_FOREIGN_BITS, device=DEV, dtype=torch.int32)
            sc_meta = torch.zeros((nb, nt, g9.G9_ME_STRIDE), device=DEV, dtype=torch.float32)
            fl_slice, me_slice = sc_flags[:B, :T], sc_meta[:B, :T]
            rand = torch.rand((B, g9.G9_N_RAND), device=DEV, generator=_gen(5))
            g9.g9_plan_motion_exposure(B, T, DEV, flags=fl_slice, meta=me_slice, rand=rand, p_blur=0.7, p_expo=0.7)
            flat_fl = sc_flags.view(-1)[: B * T].view(B, T)  # vos_aug flat convention
            flat_me = sc_meta.view(-1)[: B * T * g9.G9_ME_STRIDE].view(B, T, g9.G9_ME_STRIDE)
            fr_ref, me_ref = g9.g9_plan_motion_exposure_reference(rand, T, flags_in=torch.full((B, T), VOS_FOREIGN_BITS, device=DEV, dtype=torch.int32), p_blur=0.7, p_expo=0.7)
            assert torch.equal(flat_fl, fr_ref) and torch.equal(flat_me, me_ref), "flat flags/meta convention broken"
            btmp_buf = torch.empty((nb, nt, 3, nhw, nhw), device=DEV, dtype=dt)
            btmp = btmp_buf[:B, :T, :, :H, :W]
            out = fr.clone()
            g9.g9_launch_motion_exposure(out, btmp, fl_slice, me_slice, norm_id=g9.NORM_IDS[norm])
            out2 = _run(fr, flat_fl.contiguous(), flat_me.contiguous(), norm)
            assert torch.equal(out, out2), "blur_tmp slice / flat-flag launch differs"
            _check(out, fr, flat_fl.contiguous(), flat_me.contiguous(), norm, ("splice", norm, dt))
            res[f"{norm}_{str(dt)[6:]}"] = int((flat_fl & (MB | EX) != 0).sum())
    print(f"  [splice] vos_aug sc.flags[:B,:T] flat addressing + foreign-bit preservation + sc.blur_tmp[:B,:T,:,:H,:W] "
          f"scratch slice: identical to contiguous path, exact vs reference ({res})")
    return res


def test_no_sync_and_graph() -> dict[str, Any]:
    B, T, H, W = 4, 8, 96, 128
    res = {}
    for norm in NORMS:
        for dt in DTYPES:
            fr = _frames(B, T, H, W, dt, 9, norm)
            rand = torch.rand((B, g9.G9_N_RAND), device=DEV, generator=_gen(3))
            flags = torch.zeros((B, T), device=DEV, dtype=torch.int32)
            meta = torch.empty((B, T, g9.G9_ME_STRIDE), device=DEV, dtype=torch.float32)
            work = fr.clone()
            tmp = torch.empty_like(fr)

            def step():
                flags.zero_()
                g9.g9_plan_motion_exposure(B, T, DEV, flags=flags, meta=meta, rand=rand, p_blur=0.5, p_expo=0.5)
                work.copy_(fr)
                g9.g9_motion_exposure_(work, flags, meta, rgb_norm=norm, tmp=tmp)

            step(); torch.cuda.synchronize()
            eager = work.clone()
            torch.cuda.set_sync_debug_mode("error")
            try:
                for _ in range(3):
                    step()
            finally:
                torch.cuda.set_sync_debug_mode(0)
            torch.cuda.synchronize()
            assert torch.equal(work, eager)
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                step()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                step()
            work.zero_()
            g.replay(); torch.cuda.synchronize()
            assert torch.equal(work, eager), "graph replay != eager"
            rand.copy_(torch.rand((B, g9.G9_N_RAND), device=DEV, generator=_gen(4)))  # new randomness through the graph
            g.replay(); torch.cuda.synchronize()
            fl2, me2 = g9.g9_plan_motion_exposure_reference(rand, T, p_blur=0.5, p_expo=0.5)
            assert torch.equal(flags, fl2) and torch.equal(meta, me2)
            _check(work, fr, flags, meta, norm, ("graph", norm, dt))
            res[f"{norm}_{str(dt)[6:]}"] = "ok"
            del g
    print("  [sync/graph] plan+apply under torch.cuda.set_sync_debug_mode('error'): 0 host syncs; CUDA-graph replay "
          "== eager, fresh rand through the captured graph exact vs reference")
    return res


def test_input_validation() -> dict[str, Any]:
    fr = _frames(1, 2, 16, 16, torch.bfloat16, 1, "imagenet")
    fl = torch.zeros((1, 2), device=DEV, dtype=torch.int32)
    me = torch.zeros((1, 2, g9.G9_ME_STRIDE), device=DEV)
    bad = [
        lambda: g9.g9_motion_exposure_(fr.half(), fl, me),
        lambda: g9.g9_motion_exposure_(fr.cpu(), fl.cpu(), me.cpu()),
        lambda: g9.g9_motion_exposure_(fr.transpose(-1, -2), fl, me),
        lambda: g9.g9_motion_exposure_(fr[:, :, :2], fl, me),
        lambda: g9.g9_motion_exposure_(fr, fl.long(), me),
        lambda: g9.g9_motion_exposure_(fr, fl[:, :1], me),
        lambda: g9.g9_motion_exposure_(fr, fl, me[:, :, :4]),
        lambda: g9.g9_motion_exposure_(fr, fl, me.double()),
        lambda: g9.g9_motion_exposure_(fr, fl, me, rgb_norm="zero_one"),
        lambda: g9.g9_motion_exposure_(fr, fl, me, tmp=torch.empty_like(fr, dtype=torch.float32)),
        lambda: g9.g9_plan_motion_exposure(2, 4, DEV, blur_taps=(0, 3)),
        lambda: g9.g9_plan_motion_exposure(2, 4, DEV, blur_taps=(3, 65)),
        lambda: g9.g9_plan_motion_exposure(2, 4, DEV, gamma_range=(0.0, 1.0)),
        lambda: g9.g9_plan_motion_exposure(2, 4, DEV, blur_step=float("inf")),
        lambda: g9.g9_plan_motion_exposure(2, 4, DEV, rand=torch.rand(2, 5, device=DEV)),
        lambda: g9.g9_motion_exposure_(fr, fl, me, block_h=16, num_warps=8),  # unaudited tile config (spills)
        lambda: g9.g9_launch_motion_exposure(torch.empty(65536, 3, 1, 1, device=DEV), torch.empty(65536, 3, 1, 1, device=DEV),
                                             torch.zeros(65536, device=DEV, dtype=torch.int32),
                                             torch.zeros(65536 * g9.G9_ME_STRIDE, device=DEV), norm_id=0),  # grid-y
    ]
    for i, f in enumerate(bad):
        try:
            f()
        except ValueError:
            continue
        raise AssertionError(f"bad input #{i} not rejected")
    print(f"  [validation] {len(bad)} malformed inputs rejected with ValueError")
    return {"rejected": len(bad)}


GPU_TESTS = ("test_input_validation", "test_plan_exact", "test_apply_exact", "test_adversarial", "test_inactive_and_mixed",
             "test_reference_vs_grid_sample", "test_vos_aug_splice_conventions", "test_no_sync_and_graph")


def run_gpu() -> dict[str, Any]:
    res = {}
    sel = [t for t in os.environ.get("G9_AUG_TESTS", ",".join(GPU_TESTS)).split(",") if t]
    for fn in (globals()[t] for t in sel):
        t0 = time.time()
        print(f"[gpu] {fn.__name__} ...", flush=True)
        res[fn.__name__] = fn()
        print(f"[gpu] {fn.__name__} PASS ({time.time() - t0:.1f}s)", flush=True)
    res["inspect"] = g9.inspect_g9_spills_and_smem()
    print(f"  [inspect] {res['inspect']}")
    return res


# ----------------------------------------------------------------------------- bench


def _cg_bench(fn, iters: int = 30, inner: int = 10) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / inner)
    del g
    return sorted(ts)[len(ts) // 2]


def run_bench() -> dict[str, Any]:
    """In-place op on the same buffer each replay (values drift, timing unaffected: no data-dependent control flow
    except the flag gates). Cases per (B, T): all-active blur(L=9)+exposure, all-active random L in 3..15,
    exposure-only, ~25 %-active (2 of 8 clips), none-active; plus planner cost."""
    S = int(os.environ.get("G9_BENCH_S", "512"))
    cfgs = [tuple(int(v) for v in s.split("x")) for s in os.environ.get("G9_BENCH_SHAPES", "8x8,8x16").split(",")]
    dts = [{"bf16": torch.bfloat16, "fp32": torch.float32}[d] for d in os.environ.get("G9_BENCH_DTYPES", "bf16,fp32").split(",")]
    kw_grid = json.loads(os.environ.get("G9_BENCH_KW", "[{}]"))
    res: dict[str, Any] = {}
    for (B, T) in cfgs:
        for dt in dts:
            fr = _frames(B, T, S, S, dt, 1, "imagenet")
            tmp = torch.empty_like(fr)
            rand = torch.rand((B, g9.G9_N_RAND), device=DEV, generator=_gen(2))
            N = B * T
            cases = {}
            _, m9, _ = g9.g9_plan_motion_exposure(B, T, DEV, rand=rand, p_blur=1.0, p_expo=1.0, blur_taps=(9, 9))
            _, mr, _ = g9.g9_plan_motion_exposure(B, T, DEV, rand=rand, p_blur=1.0, p_expo=1.0, blur_taps=(3, 15))
            all_both = torch.full((B, T), MB | EX, device=DEV, dtype=torch.int32)
            q = all_both.clone(); q[B // 4:] = 0
            cases["all_active_L9"] = (all_both, m9)
            cases["all_active_L3to15"] = (all_both, mr)
            cases["all_expo_only"] = (torch.full((B, T), EX, device=DEV, dtype=torch.int32), m9)
            cases["all_blur_only_L9"] = (torch.full((B, T), MB, device=DEV, dtype=torch.int32), m9)
            cases["25pct_active_L9"] = (q, m9)
            cases["none_active"] = (torch.zeros((B, T), device=DEV, dtype=torch.int32), m9)
            key = f"{B}x{T}x{S}_{str(dt)[6:]}"
            res[key] = {}
            for kw in kw_grid:
                kt = ",".join(f"{k}={v}" for k, v in kw.items()) or "default"
                row = {}
                for cname, (fl, me) in cases.items():
                    ms = _cg_bench(lambda: g9.g9_motion_exposure_(fr, fl, me, rgb_norm="imagenet", tmp=tmp, **kw))
                    row[cname] = round(ms, 4)
                res[key][kt] = row
                print(f"  {key} [{kt}]: " + "  ".join(f"{c} {v:.4f}" for c, v in row.items()) + " ms", flush=True)
            flags = torch.zeros((B, T), device=DEV, dtype=torch.int32)
            meta = torch.empty((B, T, g9.G9_ME_STRIDE), device=DEV, dtype=torch.float32)
            res[key]["planner_ms"] = round(_cg_bench(lambda: g9.g9_plan_motion_exposure(B, T, DEV, flags=flags, meta=meta, rand=rand)), 4)
            gb = 2 * N * 3 * S * S * fr.element_size() / 1e9
            res[key]["expo_only_eff_GBps"] = round(gb / (res[key][next(iter(res[key]))]["all_expo_only"] / 1e3), 1)
            print(f"  {key}: planner {res[key]['planner_ms']:.4f} ms; exposure-only effective {res[key]['expo_only_eff_GBps']} GB/s", flush=True)
            del fr, tmp
            torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- spills


def run_spills() -> dict[str, Any]:
    import glob
    import re
    import subprocess

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = Path(os.environ.get("G9_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g9aug")) / f"spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir), TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"))
    pr = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", "spills_inner"], env=env, timeout=1800)
    assert pr.returncode == 0, "spills_inner failed"
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))
    rows = []
    for ptx in ptxs:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g9_me_"):
            continue
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        bars = scan(txt)
        meta_json = Path(ptx).with_suffix(".json")
        shared = json.loads(meta_json.read_text()).get("shared", 0) if meta_json.exists() else 0
        rows.append({"kernel": name, "regs": max(v[0] for v in st.values()), "stack": max(v[1] for v in st.values()),
                     "worst_bytes": max(max(v[1:]) for v in st.values()), "barriers": len(bars), "shared": shared,
                     "per_flags": {k: list(v) for k, v in st.items()}})
    assert rows, "no g9 PTX emitted"
    bad = [r for r in rows if r["worst_bytes"] or r["barriers"] or r["shared"] > 99 * 1024]
    assert not bad, bad[:5]
    kinds = sorted({r["kernel"] for r in rows})
    print(f"  [spills] {len(rows)} launched G9 specializations ({len(kinds)} kernels) x (-O3, -O3 -lineinfo RA2): "
          f"0/0/0 B stack/spill-st/spill-ld, 0 divergent barriers, max SMEM {max(r['shared'] for r in rows)} B, "
          f"max regs {max(r['regs'] for r in rows)}")
    for r in rows:
        print(f"    {r['kernel']}: regs {r['regs']} per-flag {r['per_flags']} smem {r['shared']}")
    return {"specializations": len(rows), "kernels": kinds, "worst_bytes": 0, "barriers": 0,
            "max_regs": max(r["regs"] for r in rows), "max_shared": max(r["shared"] for r in rows), "rows": rows}


def run_spills_inner() -> None:
    """Launch every reachable G9 specialization: norm x dtype x (aligned / odd / strided / 4D) shapes x bench config."""
    for norm in NORMS:
        for dt in DTYPES:
            for (B, T, H, W) in ((2, 4, 37, 53), (2, 8, 64, 64), (1, 3, 512, 512), (1, 1, 1, 9)):
                fr = _frames(B, T, H, W, dt, 1, norm)
                flags, meta, _ = g9.g9_plan_motion_exposure(B, T, DEV, p_blur=1.0, p_expo=0.5)
                flags.view(-1)[::2] |= RF
                g9.g9_motion_exposure_(fr.clone(), flags, meta, rgb_norm=norm)
                g9.g9_motion_exposure_(fr.clone().reshape(B * T, 3, H, W), flags, meta, rgb_norm=norm)
                big = torch.zeros((B, 2 * T, 3, H, W + 3), device=DEV, dtype=dt)
                g9.g9_motion_exposure_(big[:, ::2, :, :, 1:1 + W], flags, meta, rgb_norm=norm)
    torch.cuda.synchronize()
    print(f"  [spills_inner] runtime inspect: {g9.inspect_g9_spills_and_smem()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gpu", "bench", "spills", "spills_inner"), required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--key", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if a.mode == "spills_inner":
        run_spills_inner()
        return
    res = {"gpu": run_gpu, "bench": run_bench, "spills": run_spills}[a.mode]()
    if a.out:
        p = Path(a.out)
        blob = json.loads(p.read_text()) if p.exists() else {}
        blob[a.key or ("g9_aug_" + a.mode)] = {"result": res, "gpu": torch.cuda.get_device_name(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        p.write_text(json.dumps(blob, indent=2, default=str))
    print(f"[{a.mode}] ALL PASS")


if __name__ == "__main__":
    main()
