#!/usr/bin/env python3
"""Tests for G20-B1 `g20_phase9_live_kd_bridge.py`.

Modes:
  python test_g20_phase9_live_kd_bridge.py cpu     >= 240 FP64 adversarial trials of the masked KD vs an independent
                                                   loop reference (nums / dens), exact 0.0 void isolation (void
                                                   pixels / frames / lanes / weights / footprints, NaN / Inf teacher and
                                                   student corners, all-void frames): loss and every grad bitwise
                                                   unchanged when void entries are replaced by garbage, void grads
                                                   exactly 0.0. 2-process gloo DDP (uneven + rank-1 all-void):
                                                   DDP-averaged grads == single-process concat (bitwise). Void-spec /
                                                   unknown_void_frames semantics, checkpoint loader, hygiene.
  python test_g20_phase9_live_kd_bridge.py gpu     compiled (fullgraph) KD region == eager, 0 graph breaks
  python test_g20_phase9_live_kd_bridge.py ptxas   0 spills (-O3 & RA2) / 0 atomics / 0 non-assert barriers over every
                                                   KD-region kernel compiled by `--mode kdptx` (CPU only)
JSON: --json OUT (one section per mode).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g20_phase9_live_kd_bridge as G  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

HAS_CUDA = torch.cuda.is_available()
RESULTS: dict[str, Any] = {}
SCRATCH = Path(os.environ.get("G20_SCRATCH", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k/g20"))
# `--mode kdptx` is run under `run_gpu16t.sh g20kdptx` (TRITON_CACHE_DIR = cache/triton_g16_fp8k_<TAG>)
KDPTX_TRITON_DIR = Path(os.environ.get("G20_KDPTX_TRITON_DIR", "/home/catid/gb300_runs/alf_128m/cache/triton_g16_fp8k_g20kdptx"))


class _Skip(Exception):
    pass


def _skip(msg: str) -> None:
    if pytest is not None and "pytest" in sys.modules and os.environ.get("PYTEST_CURRENT_TEST"):
        pytest.skip(msg)
    raise _Skip(msg)


def _need_cuda() -> None:
    if not HAS_CUDA:
        if pytest is not None:
            pytest.skip("CUDA not available")
        raise _Skip("CUDA not available")


def bitwise_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.is_floating_point():
        iv = {8: torch.int64, 4: torch.int32, 2: torch.int16}[x.element_size()]
        return torch.equal(x.contiguous().view(iv), y.contiguous().view(iv))
    return torch.equal(x, y)


# ---------------------------------------------------------------------------------------------------------------
# Random cases + independent reference
# ---------------------------------------------------------------------------------------------------------------


def _case(rng: random.Random, seed: int) -> dict[str, Any]:
    B, T = rng.randint(1, 3), rng.randint(1, 4)
    S = rng.choice([16, 32])
    D = rng.choice([4, 8])
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    c: dict[str, Any] = {"B": B, "T": T, "S": S, "D": D}
    c["s"] = {"mask": r(B, T, 1, S, S) * 2, "occ": r(B, T, 1), "pre": r(B, T, 1), "s4": r(B, T, 1, S // 4, S // 4),
              "aux": [r(B, T, 1, S // 16, S // 16) for _ in range(2)], "ft": r(B, T, S // 16, S // 16, D) + 0.3,
              "fd": r(B, T, S // 16, S // 16, D) + 0.3}
    c["t"] = {"mask": r(B, T, 1, S, S) * 2, "occ": r(B, T, 1), "pre": r(B, T, 1), "s4": r(B, T, 1, S // 4, S // 4),
              "aux": [r(B, T, 1, S // 16, S // 16) for _ in range(2)], "ft": r(B, T, S // 16, S // 16, D) + 0.3,
              "fd": r(B, T, S // 16, S // 16, D) + 0.3}
    mode = rng.choice(["none", "frames", "all_void", "mixed", "mixed", "mixed"])
    fv = torch.ones(B, T, dtype=torch.float64)
    if mode in ("frames", "mixed"):
        fv[torch.rand(B, T, generator=g) < 0.3] = 0.0
        if rng.random() < 0.5:
            fv[rng.randrange(B), rng.randrange(T)] = float("nan")
    if mode == "all_void":
        fv.zero_()
    c["fv"] = None if mode == "none" else fv
    vp = torch.rand(B, T, S, S, generator=g) < (0.02 if mode != "none" else 0.0)
    if mode == "mixed" and rng.random() < 0.5:
        y, x = rng.randrange(S - 4), rng.randrange(S - 4)
        vp[rng.randrange(B), rng.randrange(T), y:y + 4, x:x + 4] = True
    c["vp"] = vp if mode != "none" else None
    pix = rng.random() < 0.4
    if pix:
        wpx = torch.rand(B, T, S, S, generator=g, dtype=torch.float64) + 0.25
        wpx[torch.rand(B, T, S, S, generator=g) < 0.05] = 0.0
        wpx = torch.where(vp, torch.zeros_like(wpx), wpx) if c["vp"] is not None else wpx
        c["wpx"], c["lane"] = wpx, None
    else:
        c["wpx"] = None
        lane = torch.rand(B, generator=g, dtype=torch.float64) + 0.5
        if B > 1 and rng.random() < 0.5:
            lane[rng.randrange(B)] = rng.choice([0.0, -1.0, float("nan")])
        c["lane"] = lane if rng.random() < 0.8 else None
    # non-finite corners at VALID-looking positions (become void by the isfinite rule)
    if rng.random() < 0.5:
        c["t"]["mask"][0, 0, 0, 0, 0] = rng.choice([float("nan"), float("inf"), -float("inf")])
        c["s"]["s4"][-1, -1, 0, -1, -1] = rng.choice([float("nan"), float("inf")])
        c["t"]["occ"][0, -1, 0] = float("nan")
        c["t"]["fd"][0, 0, 0, 0, 0] = float("inf")
    c["tau"] = rng.choice([1.0, 2.0, 3.5])
    c["w"] = torch.tensor([0.5, 0.1, 0.1, 0.1, 0.05, 0.1, 0.25, 1.0 / c["tau"]], dtype=torch.float64)
    return c


def _ref_valid_weight(c: dict[str, Any], Hz: int | None, Wz: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Loop reference of element validity / weight on a (Hz, Wz) grid (None = frame-level)."""
    B, T, S = c["B"], c["T"], c["S"]
    shape = (B, T) if Hz is None else (B, T, Hz, Wz)
    valid = torch.zeros(shape, dtype=torch.bool)
    weight = torch.zeros(shape, dtype=torch.float64)
    for b in range(B):
        lw = 1.0
        if c["lane"] is not None:
            v = float(c["lane"][b])
            lw = v if (math.isfinite(v) and v > 0.0) else 0.0
        for t in range(T):
            fok = True
            if c["fv"] is not None:
                v = float(c["fv"][b, t])
                fok = math.isfinite(v) and v > 0.5
            if not fok or lw <= 0.0:
                continue
            if Hz is None:
                wf = 1.0 if c["wpx"] is None else float(c["wpx"][b, t].mean())
                if wf > 0.0:
                    valid[b, t] = True
                    weight[b, t] = lw * wf
                continue
            fh, fw = S // Hz, S // Wz
            for i in range(Hz):
                for j in range(Wz):
                    blk = (slice(i * fh, (i + 1) * fh), slice(j * fw, (j + 1) * fw))
                    if c["vp"] is not None and bool(c["vp"][b, t][blk].any()):
                        continue
                    valid[b, t, i, j] = True
                    weight[b, t, i, j] = lw * (1.0 if c["wpx"] is None else float(c["wpx"][b, t][blk].mean()))
    return valid, weight


def _ref_kd(c: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    tau = c["tau"]
    nums, dens, valids = [], [], {}
    mask_valid: list[Any] = [None]

    def kl_sum(zs: torch.Tensor, zt: torch.Tensor, Hz: int | None) -> tuple[float, float, torch.Tensor]:
        v, w = _ref_valid_weight(c, Hz, Hz)
        zs2 = zs.reshape(v.shape)
        zt2 = zt.reshape(v.shape)
        mask_valid[0] = v.clone()                       # validity from the void masks alone (poisoning target)
        v = v & torch.isfinite(zs2) & torch.isfinite(zt2)
        num = den = 0.0
        for idx in v.nonzero().tolist():
            a, b_ = float(zs2[tuple(idx)]) / tau, float(zt2[tuple(idx)]) / tau
            sp = lambda x: max(x, 0.0) + math.log1p(math.exp(-abs(x)))  # noqa: E731
            p = 1.0 / (1.0 + math.exp(-b_))
            kl = sp(a) - sp(b_) - p * (a - b_)
            num += float(w[tuple(idx)]) * kl * tau * tau
            den += float(w[tuple(idx)])
        return num, den, v

    for name, Hz in (("mask", c["S"]), ("occ", None), ("pre", None), ("s4", c["S"] // 4)):
        n_, d_, v = kl_sum(c["s"][name], c["t"][name], Hz)
        nums.append(n_)
        dens.append(d_)
        valids[name] = v
        valids[f"{name}@mask"] = mask_valid[0]
    na = da = 0.0
    for k in range(2):
        n_, d_, v = kl_sum(c["s"]["aux"][k], c["t"]["aux"][k], c["S"] // 16)
        na, da = na + n_, da + d_
        valids[f"aux{k}"] = v
        valids[f"aux{k}@mask"] = mask_valid[0]
    nums.append(na)
    dens.append(da)
    for name in ("ft", "fd"):
        Hz = c["S"] // 16
        v, w = _ref_valid_weight(c, Hz, Hz)
        fs, ft = c["s"][name], c["t"][name]
        valids[f"{name}@mask"] = v.clone()
        v = v & torch.isfinite(fs).all(-1) & torch.isfinite(ft).all(-1)
        num = den = 0.0
        for idx in v.nonzero().tolist():
            x, y = fs[tuple(idx)], ft[tuple(idx)]
            cos = float((x * y).sum() / (x.norm() * y.norm()))
            num += float(w[tuple(idx)]) * (1.0 - cos)
            den += float(w[tuple(idx)])
        nums.append(num)
        dens.append(den)
        valids[name] = v
    return torch.tensor(nums, dtype=torch.float64), torch.tensor(dens, dtype=torch.float64), valids


def _run_kd(c: dict[str, Any], s: dict[str, Any], t: dict[str, Any], *, wpx: Any = "case", lane: Any = "case"
            ) -> tuple[torch.Tensor, torch.Tensor]:
    vp = c["vp"]
    return G.g20_kd_parts(s["mask"], t["mask"], s["occ"], t["occ"], s["pre"], t["pre"], s["s4"], t["s4"], s["aux"],
                          t["aux"], s["ft"], t["ft"], s["fd"], t["fd"], c["w"], c["fv"], vp,
                          c["wpx"] if wpx == "case" else wpx, c["lane"] if lane == "case" else lane)


def _leaf_copy(d: dict[str, Any], grad: bool) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, list):
            out[k] = [x.detach().clone().requires_grad_(grad) for x in v]
        else:
            out[k] = v.detach().clone().requires_grad_(grad)
    return out


_GARBAGE = (float("nan"), float("inf"), -float("inf"), 1e30, -1e30, 7.0)


def _poison(x: torch.Tensor, void: torch.Tensor, rng: random.Random, feat: bool = False) -> torch.Tensor:
    """Replace every VOID element (cell for features) by garbage."""
    y = x.detach().clone()
    if void.numel() == y.numel():                     # logits: [B,T,1,H,W] / [B,T,1] vs void [B,T,H,W] / [B,T]
        v = void.reshape(y.shape)
    else:                                             # features: [B,T,H,W,D] vs void cells [B,T,H,W]
        v = void.reshape(void.shape + ((1,) * (y.dim() - void.dim()))).expand_as(y)
    vals = torch.tensor([rng.choice(_GARBAGE) for _ in range(int(v.sum()))], dtype=y.dtype)
    y[v] = vals
    return y


# ---------------------------------------------------------------------------------------------------------------
# CPU tests
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_fp64_adversarial_reference_and_void_isolation():
    rng = random.Random(2020)
    n_trials, worst, void_elems, all_void_trials = 0, 0.0, 0, 0
    for trial in range(240):
        c = _case(rng, 10_000 + trial)
        ref_n, ref_d, valids = _ref_kd(c)
        s = _leaf_copy(c["s"], True)
        t = _leaf_copy(c["t"], False)
        nums, dens = _run_kd(c, s, t)
        for got, want in ((nums.detach(), ref_n), (dens, ref_d)):
            for k in range(G.N_TERMS):
                g_, w_ = float(got[k]), float(want[k])
                assert math.isfinite(g_), (trial, k, g_)
                rel = abs(g_ - w_) / max(abs(w_), 1e-300) if w_ != 0.0 else abs(g_)
                assert rel < 1e-10 or abs(g_ - w_) < 1e-15, (trial, k, g_, w_, rel)
                worst = max(worst, rel)
        dens_eff = G.g20_global_denoms(dens)
        loss, _ = G.g20_kd_finalize(nums, dens_eff, c["w"])
        loss.backward()
        grads = {k: ([x.grad.clone() for x in v] if isinstance(v, list) else v.grad.clone()) for k, v in s.items()}
        # poison every void student / teacher element (+ void pixel weights, void lane weights) with garbage
        sp, tp = dict(c["s"]), dict(c["t"])
        vmap = {"mask": valids["mask"], "occ": valids["occ"], "pre": valids["pre"], "s4": valids["s4"],
                "ft": valids["ft"], "fd": valids["fd"]}
        for name, v in vmap.items():
            void = ~valids[f"{name}@mask"]
            void_elems += int(void.sum())
            sp[name] = _poison(c["s"][name], void, rng)
            tp[name] = _poison(c["t"][name], void, rng)
        sp["aux"] = [_poison(c["s"]["aux"][k], ~valids[f"aux{k}@mask"], rng) for k in range(2)]
        tp["aux"] = [_poison(c["t"]["aux"][k], ~valids[f"aux{k}@mask"], rng) for k in range(2)]
        wpx2 = c["wpx"]
        if wpx2 is not None and c["vp"] is not None:
            wpx2 = torch.where(c["vp"], torch.full_like(wpx2, float("nan")), wpx2)    # weights at void pixels
        lane2 = c["lane"]
        if lane2 is not None:
            bad = ~(torch.isfinite(lane2) & (lane2 > 0))
            lane2 = torch.where(bad, torch.full_like(lane2, -3.0), lane2)
        s2 = _leaf_copy(sp, True)
        t2 = _leaf_copy(tp, False)
        nums2, dens2 = _run_kd(c, s2, t2, wpx=wpx2, lane=lane2)
        assert bitwise_equal(nums2.detach(), nums.detach()) and bitwise_equal(dens2, dens), trial
        loss2, _ = G.g20_kd_finalize(nums2, G.g20_global_denoms(dens2), c["w"])
        assert bitwise_equal(loss2.detach(), loss.detach()), trial
        loss2.backward()
        for k, v in s2.items():
            g2 = [x.grad for x in v] if isinstance(v, list) else [v.grad]
            g1 = grads[k] if isinstance(grads[k], list) else [grads[k]]
            for a_, b_ in zip(g1, g2):
                assert bitwise_equal(a_, b_), (trial, k)
                assert bool(torch.isfinite(b_).all()), (trial, k)
        for name in ("mask", "occ", "pre", "s4"):                      # void grads are exactly 0.0
            void = ~valids[name]
            gv = s2[name].grad.reshape(void.shape)
            assert float(gv[void].abs().sum()) == 0.0 if void.any() else True, (trial, name)
        for name in ("ft", "fd"):
            gv = s2[name].grad[~valids[name]]
            assert float(gv.abs().sum()) == 0.0 if gv.numel() else True, (trial, name)
        if c["fv"] is not None and float(torch.nan_to_num(c["fv"], nan=0.0).abs().sum()) == 0.0:
            all_void_trials += 1
            assert float(loss.detach()) == 0.0 and float(dens.abs().sum()) == 0.0, trial
            assert all(float(x.abs().sum()) == 0.0 for k in grads for x in (grads[k] if isinstance(grads[k], list) else [grads[k]]))
        n_trials += 1
    assert n_trials >= 200 and all_void_trials >= 5, (n_trials, all_void_trials)
    RESULTS["fp64_adversarial"] = {"trials": n_trials, "max_rel_vs_reference": worst, "void_elements_poisoned": void_elems,
                                   "all_void_trials": all_void_trials, "loss_and_grads_bitwise_invariant": True,
                                   "void_grads_exactly_zero": True}
    print("fp64 adversarial", RESULTS["fp64_adversarial"])


def _ddp_worker(rank: int, ws: int, port: int, path: str) -> None:
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    data = torch.load(path, weights_only=False)
    out = {}
    for case in data["cases"]:
        Bp = case["B_per"]
        sl = slice(rank * Bp, (rank + 1) * Bp)
        c = dict(case["c"])
        c["fv"] = case["c"]["fv"][sl] if case["c"]["fv"] is not None else None
        c["vp"] = case["c"]["vp"][sl] if case["c"]["vp"] is not None else None
        c["wpx"] = case["c"]["wpx"][sl] if case["c"]["wpx"] is not None else None
        c["lane"] = case["c"]["lane"][sl] if case["c"]["lane"] is not None else None
        s = {k: ([x[sl].clone().requires_grad_(True) for x in v] if isinstance(v, list) else v[sl].clone().requires_grad_(True))
             for k, v in case["c"]["s"].items()}
        t = {k: ([x[sl].clone() for x in v] if isinstance(v, list) else v[sl].clone()) for k, v in case["c"]["t"].items()}
        nums, dens = _run_kd(c, s, t)
        dens_eff = G.g20_global_denoms(dens)                      # ONE all_reduce (gloo), floor before / ws
        loss, _ = G.g20_kd_finalize(nums, dens_eff, c["w"])
        loss.backward()
        lt = loss.detach().clone()
        dist.all_reduce(lt)
        out[case["name"]] = {"loss": lt / ws, "local_dens": dens.clone(), "eff": dens_eff.clone(),
                             "grads": {k: ([x.grad / ws for x in v] if isinstance(v, list) else v.grad / ws) for k, v in s.items()}}
    torch.save(out, path + f".rank{rank}")
    dist.destroy_process_group()


def test_cpu_ddp_global_denominators_gloo_exact():
    """2-rank gloo: rank 1 all-void, uneven void frames / lanes / pixel weights. DDP-averaged grads (grad / ws) of
    every rank's slice and the global loss equal the single-process concatenated batch bitwise; the effective
    denominators are identical on both ranks and equal max(sum D_local, floor) / ws."""
    import socket as _s

    import torch.multiprocessing as mp

    rng = random.Random(7)
    cases = []
    for name, mode in (("rank1_all_void", "r1void"), ("uneven", "uneven"), ("pixel_weights", "pix"), ("global_all_void", "allv")):
        c = _case(rng, 777 + len(cases))
        while c["B"] != 1:
            c = _case(rng, rng.randrange(10 ** 6))
        # build a B=2 batch by stacking two independent B=1 cases' tensors
        c2 = _case(rng, rng.randrange(10 ** 6))
        while c2["B"] != 1 or c2["T"] != c["T"] or c2["S"] != c["S"] or c2["D"] != c["D"]:
            c2 = _case(rng, rng.randrange(10 ** 6))
        cat = lambda a, b: torch.cat([a, b], 0)  # noqa: E731
        B, T, S = 2, c["T"], c["S"]
        m: dict[str, Any] = {"B": B, "T": T, "S": S, "D": c["D"], "tau": c["tau"], "w": c["w"]}
        m["s"] = {k: ([cat(x, y) for x, y in zip(c["s"][k], c2["s"][k])] if k == "aux" else cat(c["s"][k], c2["s"][k])) for k in c["s"]}
        m["t"] = {k: ([cat(x, y) for x, y in zip(c["t"][k], c2["t"][k])] if k == "aux" else cat(c["t"][k], c2["t"][k])) for k in c["t"]}
        fv = torch.ones(B, T, dtype=torch.float64)
        vp = torch.rand(B, T, S, S, generator=torch.Generator().manual_seed(3)) < 0.03
        m["wpx"], m["lane"] = None, torch.tensor([1.0, 0.75], dtype=torch.float64)
        if mode == "r1void":
            fv[1] = 0.0
        elif mode == "uneven":
            fv[0, 0] = 0.0
            m["lane"] = torch.tensor([1.0, float("nan")], dtype=torch.float64) if T == 1 else m["lane"]
        elif mode == "pix":
            m["wpx"] = torch.where(vp, torch.zeros(B, T, S, S, dtype=torch.float64),
                                   torch.rand(B, T, S, S, generator=torch.Generator().manual_seed(4), dtype=torch.float64) + 0.1)
            m["lane"] = None
        elif mode == "allv":
            fv.zero_()
        m["fv"], m["vp"] = fv, vp
        cases.append({"name": name, "B_per": 1, "c": m})
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(SCRATCH)) as td:
        path = os.path.join(td, "data.pt")
        torch.save({"cases": cases}, path)
        s_ = _s.socket()
        s_.bind(("127.0.0.1", 0))
        port = s_.getsockname()[1]
        s_.close()
        mp.start_processes(_ddp_worker, args=(2, port, path), nprocs=2, join=True, start_method="spawn")
        outs = [torch.load(path + f".rank{r}", weights_only=False) for r in range(2)]
    rows = {}
    for case in cases:
        c = case["c"]
        s = _leaf_copy(c["s"], True)
        t = _leaf_copy(c["t"], False)
        nums, dens = _run_kd(c, s, t)
        o0, o1 = outs[0][case["name"]], outs[1][case["name"]]
        # the concatenated batch's denominators equal the sum of the per-rank local ones up to summation order
        # (random pixel weights are not exactly representable); grads are compared with the SAME grouping d0 + d1
        d_sum = o0["local_dens"] + o1["local_dens"]
        assert torch.allclose(dens, d_sum, rtol=1e-14, atol=0.0), (case["name"], dens, d_sum)
        loss, _ = G.g20_kd_finalize(nums, d_sum.clamp_min(G.DEN_FLOOR), c["w"])
        loss.backward()
        assert bitwise_equal(o0["eff"], o1["eff"]), case["name"]
        assert bitwise_equal(o0["eff"], (o0["local_dens"] + o1["local_dens"]).clamp_min(G.DEN_FLOOR) / 2), case["name"]
        maxd = 0.0
        for r, o in enumerate((o0, o1)):
            sl = slice(r, r + 1)
            for k, v in s.items():
                full = [x.grad for x in v] if isinstance(v, list) else [v.grad]
                part = o["grads"][k] if isinstance(o["grads"][k], list) else [o["grads"][k]]
                for fg, pg in zip(full, part):
                    d = (fg[sl] - pg).abs().max()
                    maxd = max(maxd, float(d))
                    assert bitwise_equal(fg[sl].contiguous(), pg.contiguous()), (case["name"], r, k)
        lv = float(loss.detach())
        assert abs(float(o0["loss"]) - lv) <= 1e-12 * max(1.0, abs(lv)), (case["name"], float(o0["loss"]), lv)
        if case["name"] == "rank1_all_void":
            assert float(o1["local_dens"].abs().sum()) == 0.0
        if case["name"] == "global_all_void":
            assert lv == 0.0
        rows[case["name"]] = {"grad_max_abs_diff": maxd, "eff_denoms": o0["eff"].tolist(),
                              "local": [o0["local_dens"].tolist(), o1["local_dens"].tolist()]}
    RESULTS["ddp_gloo_exact"] = rows
    print("ddp gloo", json.dumps(rows)[:400])


def test_cpu_void_spec_and_unknown_void_frames():
    fv = G.frame_valid_from_unknown_void(2, 4, [[1, 9], [0, 3]], torch.tensor([[1.0, 1.0, float("nan"), 0.7],
                                                                               [0.2, 1.0, 1.0, 1.0]]))
    assert fv.tolist() == [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]], fv.tolist()
    assert G.frame_valid_from_unknown_void(1, 2, None, None) is None
    try:
        G.frame_valid_from_unknown_void(2, 2, [[0]], None)
    except ValueError:
        pass
    else:
        raise AssertionError("lane-count mismatch accepted")
    tg = torch.zeros(1, 2, 1, 4, 4)
    tg[0, 0, 0, 0, 0] = 255.0
    tg[0, 0, 0, 0, 1] = float("nan")
    tg[0, 1, 0, 0, 2] = -1.0
    tg[0, 1, 0, 3, 3] = 1.0
    ign = torch.zeros(1, 2, 4, 4)
    ign[0, 1, 1, 1] = float("nan")
    wpx = torch.ones(1, 2, 4, 4)
    wpx[0, 0, 2, 2] = 0.0
    wpx[0, 0, 2, 3] = float("nan")
    wpx[0, 1, 3, 0] = -2.0
    vs = G.build_void_spec(tg, ignore_pixel_mask=ign, unknown_void_frames=[[5]], sample_weights=wpx)
    want_void = {(0, 0, 0), (0, 0, 1), (1, 0, 2), (1, 1, 1), (0, 2, 2), (0, 2, 3), (1, 3, 0)}
    got_void = {(t, y, x) for t, y, x in vs.kd_void_px[0].nonzero().tolist()}
    assert got_void == want_void, got_void
    assert bool(torch.isfinite(vs.targets).all()) and float(vs.targets[0, 1, 0, 3, 3]) == 1.0
    assert vs.kd_w_px is not None and float(vs.kd_w_px[vs.kd_void_px].abs().sum()) == 0.0 and vs.lane_w is None
    assert vs.frame_valid is not None and vs.frame_valid.tolist() == [[1.0, 1.0]]      # index 5 out of range: ignored
    vs2 = G.build_void_spec(torch.zeros(2, 2, 1, 4, 4), sample_weights=torch.tensor([1.0, float("nan")]))
    assert vs2.lane_w.tolist() == [1.0, 0.0] and vs2.kd_w_px is None and vs2.masked
    vs3 = G.build_void_spec(torch.zeros(1, 2, 1, 4, 4))
    assert not vs3.masked and vs3.frame_valid is None and float(vs3.kd_void_px.sum()) == 0.0
    RESULTS["void_spec"] = {"ok": True}


def test_cpu_checkpoint_loader():
    m = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    src = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(SCRATCH)) as td:
        p = os.path.join(td, "ck.pt")
        torch.save({"model": {f"module._orig_mod.{k}": v for k, v in src.state_dict().items()}, "step": 7}, p)
        rep = G.load_state_dict_flexible(m, p)
        assert rep["loaded"] == 4 and not rep["missing"] and not rep["unexpected"]
        assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), src.state_dict().values()))
        torch.save({k: v for k, v in list(src.state_dict().items())[:2]}, p)
        try:
            G.load_state_dict_flexible(m, p)
        except RuntimeError as e:
            assert "missing" in str(e)
        else:
            raise AssertionError("strict load accepted a partial checkpoint")
        rep2 = G.load_state_dict_flexible(m, p, strict=False)
        assert rep2["loaded"] == 2 and len(rep2["missing"]) == 2
        # Walnut train_vos.py payload: model + EMA state dicts + metadata (EMA preferred for the teacher)
        ema_src = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
        torch.save({"model_preset": "x", "model_config": {"d": 4}, "step": 11, "dataset_version": "v",
                    "model_state_dict": src.state_dict(), "ema_state_dict": {f"module.{k}": v for k, v in ema_src.state_dict().items()},
                    "best_ema_decay": 0.999}, p)
        r_ema = G.load_state_dict_flexible(m, p, prefer_ema=True)
        assert r_ema["picked"] == "ema_state_dict" and all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), ema_src.state_dict().values()))
        r_mod = G.load_state_dict_flexible(m, p, prefer_ema=False)
        assert r_mod["picked"] == "model_state_dict" and all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), src.state_dict().values()))
        # a fork-style blob (`"ema"` holds non-tensor EMA bookkeeping) is never mistaken for a state dict
        torch.save({"ema": {"decays": [0.99], "step": 3}, "model_state_dict": src.state_dict()}, p)
        assert G.load_state_dict_flexible(m, p, prefer_ema=True)["picked"] == "model_state_dict"
        torch.save({"ema": {"decays": [0.99]}, "step": 3}, p)
        try:
            G.load_state_dict_flexible(m, p)
        except RuntimeError as e:
            assert "no state dict" in str(e)
        else:
            raise AssertionError("a payload without a state dict was accepted")
        # whole-component stripping: `foo_module.` survives, `module.` / `_orig_mod.` components go, collisions raise
        assert G._strip_wrappers("module._orig_mod.a.module.b") == "a.b"
        assert G._strip_wrappers("foo_module.w") == "foo_module.w" and G._strip_wrappers("x._orig_mod_y.w") == "x._orig_mod_y.w"
        torch.save({"0.weight": src[0].weight, "module.0.weight": src[0].weight}, p)
        try:
            G.load_state_dict_flexible(m, p, strict=False)
        except RuntimeError as e:
            assert "collapse" in str(e)
        else:
            raise AssertionError("colliding stripped keys were accepted")
        assert "sha256" not in G.load_state_dict_flexible(m, _resave(src, p), hash_file=False)
    RESULTS["checkpoint_loader"] = {"ok": True, "train_vos_format": True, "prefer_ema": True}


def _resave(src: nn.Module, p: str) -> str:
    torch.save({"model_state_dict": src.state_dict()}, p)
    return p


def test_cpu_hygiene():
    bad = ["subquadratic" + "_ops_torch", "tvm" + "_ffi", "import " + "warp", "qu" + "ack", "nvSub" + "quadratic",
           "." + "gemini", "w" + "y4", "alf" + "_slim", "ve" + "da"]
    for f in (Path(G.__file__), Path(__file__)):
        s = f.read_text().lower()
        hits = [b for b in bad if b.lower() in s]
        assert not hits, (f.name, hits)


# ---------------------------------------------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------------------------------------------


def test_gpu_compiled_kd_region_matches_eager():
    _need_cuda()
    from torch._dynamo.utils import counters

    dev = torch.device("cuda", torch.cuda.current_device())
    rng = random.Random(3)
    fn = torch.compile(G.g20_kd_parts, fullgraph=True, dynamic=False)
    gb0 = int(sum(counters["graph_break"].values()))
    worst = 0.0
    for trial in range(6):
        c = _case(rng, 500 + trial)
        to = lambda x: None if x is None else (x.float().to(dev))  # noqa: E731
        cc = {**c, "w": c["w"].float().to(dev), "fv": to(c["fv"]), "vp": None if c["vp"] is None else c["vp"].to(dev),
              "wpx": to(c["wpx"]), "lane": to(c["lane"])}
        s = {k: ([x.float().to(dev) for x in v] if isinstance(v, list) else v.float().to(dev)) for k, v in c["s"].items()}
        t = {k: ([x.float().to(dev) for x in v] if isinstance(v, list) else v.float().to(dev)) for k, v in c["t"].items()}
        outs = []
        for f in (G.g20_kd_parts, fn):
            sl = _leaf_copy(s, True)
            n_, d_ = f(sl["mask"], t["mask"], sl["occ"], t["occ"], sl["pre"], t["pre"], sl["s4"], t["s4"], sl["aux"],
                       t["aux"], sl["ft"], t["ft"], sl["fd"], t["fd"], cc["w"], cc["fv"], cc["vp"], cc["wpx"], cc["lane"])
            loss, _ = G.g20_kd_finalize(n_, G.g20_global_denoms(d_), cc["w"])
            loss.backward()
            outs.append((n_.detach(), d_, sl["mask"].grad))
        (n0, d0, g0), (n1, d1, g1) = outs
        rel = float(((n0 - n1).abs() / n0.abs().clamp_min(1e-6)).max())
        worst = max(worst, rel)
        assert rel < 1e-4 and torch.allclose(d0, d1, rtol=1e-5), (trial, rel)
        assert bool(torch.isfinite(g1).all()) and torch.allclose(g0, g1, rtol=1e-3, atol=1e-7), trial
    gbs = int(sum(counters["graph_break"].values())) - gb0
    assert gbs == 0, gbs
    RESULTS["compiled_kd_vs_eager"] = {"trials": 6, "max_rel_nums": worst, "graph_breaks": gbs}


# ---------------------------------------------------------------------------------------------------------------
# PTX audit of the KD-region kernels (CPU only; run after `--mode kdptx`)
# ---------------------------------------------------------------------------------------------------------------


def test_ptxas_kd_region_kernels():
    import glob

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    g17 = G._lab("g17_phase9_128m_student_verify")
    ptxs = sorted(glob.glob(str(KDPTX_TRITON_DIR / "**" / "*.ptx"), recursive=True))
    if not ptxs:
        _skip(f"no PTX under {KDPTX_TRITON_DIR}: run `--mode kdptx` with TRITON_CACHE_DIR={KDPTX_TRITON_DIR}")
    sel_json = g17._selected_json(KDPTX_TRITON_DIR)
    sel = json.loads(sel_json.read_text()) if sel_json.exists() else []
    tmp = SCRATCH / "ptxas_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    sel_hashes = {str(s_["cache_hash"]) for s_ in sel}
    rows = []
    for p in ptxs:
        txt = Path(p).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        st = {tag: ptxas_stats(p, flag_sets=(f,), arch="sm_103a", tmp_dir=str(tmp))
              for tag, f in (("O3", ("-O3",)), ("RA2", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        finds = scan(txt)
        rows.append({"kernel": name, "selected": Path(p).parent.name in sel_hashes, "o3": list(st["O3"]),
                     "ra2": list(st["RA2"]), "spill": max(max(v[2:]) for v in st.values()),
                     "stack": max(v[1] for v in st.values()),
                     "local_ops": len(re.findall(r"\b(st|ld)\.local\b", txt)),
                     "local_depot_bytes": sum(int(x) for x in re.findall(r"__local_depot\d+\[(\d+)\]", txt)),
                     "barrier_findings": len(finds), "assert_path_only": g17._assert_path_only(txt, finds) if finds else True,
                     "atomics": len(re.findall(r"^\s*(@!?%p\d+\s+)?(atom|red)\.", txt, flags=re.M))})
    selected = [r for r in rows if r["selected"]]
    # A non-zero ptxas stack frame is only accepted when it is the NVPTX backend's unreferenced 1-byte
    # `__local_depot` (0 local-memory instructions, 0 spill bytes): ptxas then reports an 8 B frame that is never
    # touched at runtime.
    phantom = [r for r in selected if r["stack"] and not r["local_ops"] and 0 < r["local_depot_bytes"] <= 8]
    real_stack = [r for r in selected if r["stack"] and r not in phantom]
    res = {"ptx_files": len(rows), "selected_launchers": len(sel), "selected_audited": len(selected),
           "selected_spilling": [r for r in selected if r["spill"]], "selected_atomics": [r for r in selected if r["atomics"]],
           "selected_local_memory_ops": [r for r in selected if r["local_ops"]],
           "selected_stack_frames_phantom_depot": [{"kernel": r["kernel"][:80], "stack": r["stack"],
                                                     "depot_bytes": r["local_depot_bytes"]} for r in phantom],
           "selected_stack_frames_real": real_stack,
           "selected_inductor_n_spills": sorted({(str(s_["kernel"])[:80], s_.get("n_spills")) for s_ in sel if s_.get("n_spills")}),
           "note_inductor_n_spills": ("inductor's per-launcher `n_spills` is Triton's LOCAL_SIZE_BYTES / 4: the 8 B ptxas "
                                      "frame of an unreferenced 1-byte `__local_depot0` reports as n_spills = 2. These "
                                      "kernels have 0 spill-store / spill-load bytes and 0 ld/st.local (gated above)."),
           "selected_nonassert_barriers": [r["kernel"] for r in selected if r["barrier_findings"] and not r["assert_path_only"]],
           "candidates_spilling_report_only": sum(1 for r in rows if r["spill"] and not r["selected"]),
           "max_regs_selected": max((max(r["o3"][0], r["ra2"][0]) for r in selected), default=0)}
    RESULTS["kd_region_ptx"] = res
    print("kd region ptx", json.dumps(res)[:600])
    assert sel and len(selected) == len(sel), res
    assert not res["selected_spilling"] and not res["selected_atomics"] and not res["selected_nonassert_barriers"], res
    assert not res["selected_local_memory_ops"] and not res["selected_stack_frames_real"], res


# ---------------------------------------------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------------------------------------------

if pytest is not None:
    for _n, _f in list(globals().items()):
        if _n.startswith("test_gpu_") and callable(_f):
            globals()[_n] = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")(_f)


def _run(mode: str, out_json: str | None) -> int:
    names = [n for n in globals() if n.startswith(f"test_{mode}_") and callable(globals()[n])]
    results, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except _Skip as e:
            st = f"skip: {e}"
        except BaseException as e:  # noqa: BLE001
            if pytest is not None and type(e).__name__ == "Skipped":
                st = f"skip: {e}"
            else:
                st = "FAIL"
                fails += 1
                traceback.print_exc()
        results[n] = {"status": st, "sec": round(time.perf_counter() - t0, 3)}
        print(f"{st:6s} {results[n]['sec']:8.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        G.write_json(f"tests_{mode}", {"mode": mode, "results": results, "fails": fails, "metrics": RESULTS}, out_json)
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "ptxas"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    raise SystemExit(_run(a.mode, a.json))
