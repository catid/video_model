#!/usr/bin/env python3
"""Tests + GB300 gates for Task G23-B (1024^2 operator breakdown + hotspot fusions).

Modes (GPU modes must run under `flock -E 98 -w 1800 /tmp/gb300_gpu1.lock`):
  breakdown    real 400M H4-K4 A6_1024 step (1024:16 mbs=2 ga=2 by default): fwd / bwd / opt ms, per-bucket fwd / bwd ms
               (CUDA events inside the production step) + CUDA kernel table (torch.profiler) + peak VRAM + compile /
               static_graph gate (`--ga 1` => DDP static_graph=True); `--fp8sdpa-1024 1` installs `install_g23b`
  sdpa_parity  FP8-SDPA vs BF16-SDPA on the real attention mixer calls (captured inputs / weights): y, dx, dW
  region_ops   isolated fwd+bwd of one production region (aten-op + kernel tables)
  ab           interleaved in-process A/B on one trainer: A0 baseline / A1 + install_g23b / A2 A1 + cudnn.benchmark
  cpu_pytest   run the CPU unit tests below (also: `pytest -p no:cacheprovider <this file>`)
"""
from __future__ import annotations

import argparse
import json
import statistics
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g23_1024_hotspot_fusions_sm103 as G  # noqa: E402

RESULTS: dict[str, Any] = {}


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": G.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": os.uname().nodename,
           "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


# =============================================================================
# CPU unit tests (pytest -p no:cacheprovider; no GPU)
# =============================================================================


class _FakeEv:
    """Stand-in for torch.cuda.Event with a fixed timestamp (ms)."""

    def __init__(self, t: float) -> None:
        self.t = float(t)

    def elapsed_time(self, other: "_FakeEv") -> float:
        return other.t - self.t


def _fa3d(**kw: Any) -> torch.nn.Module:
    from second_opt.vos.attention_3d import FlashAttention3D

    return FlashAttention3D(d_model=256, n_heads=2, head_dim=128, **kw)


def test_finding_static_sets_lack_1024_lengths() -> None:
    from second_opt.vos.attention_3d import STATIC_FP8_SDPA_ASYM_KV_LS, STATIC_FP8_SDPA_TRAIN_LS

    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import S15_STATIC_KV_LS, S15_STATIC_TRAIN_LS

    for T in (8, 16, 24, 32):
        lq, lk = G.lens_for(1024, T)
        assert (lq, lk) == (G.L_1024[T], G.LKV_1024[T])
        assert lq not in STATIC_FP8_SDPA_TRAIN_LS and lq not in S15_STATIC_TRAIN_LS
        assert lk not in STATIC_FP8_SDPA_ASYM_KV_LS and lk not in S15_STATIC_KV_LS
    # the formula reproduces the verified 512^2 / 640^2 production entries
    assert G.lens_for(512, 16) == (16392, 4872) and G.lens_for(512, 8) == (8200, 2824)
    assert G.lens_for(640, 8) == (12808, 4408)
    for img, T in ((512, 16), (512, 8), (640, 8), (640, 16)):
        lq, lk = G.lens_for(img, T)
        assert lq in STATIC_FP8_SDPA_TRAIN_LS and lq in S15_STATIC_TRAIN_LS
        assert lk in (STATIC_FP8_SDPA_ASYM_KV_LS | S15_STATIC_KV_LS)
    assert G.lens_for(1024, 16) == (65544, 19464) and G.lens_for(1024, 8) == (32776, 11272)


def test_install_uninstall_g23b_roundtrip() -> None:
    m = torch.nn.ModuleList([_fa3d(use_fp8_sdpa=True), _fa3d(use_fp8_sdpa=True)])
    m[1].s15_fp8_sdpa_active = True                         # simulate the S15 patch on one module
    m[1]._s15_static_ls = frozenset({16392})
    m[1]._s15_static_kv_ls = frozenset({4872})
    orig = [G._static_sets(o) for o in m]
    w0 = [p.detach().clone() for p in m.parameters()]
    assert G.fp8_sdpa_static_report(m, 16392, 4872)["fp8_dispatch_accepts"] == 2      # 512^2 T16: stock accepts
    rep = G.install_g23b(m, img=1024, T=16)
    assert rep["modules"] == 2 and rep["L_q"] == [65544] and rep["L_kv"] == [19464] and rep["all_modules_accept"]
    assert rep["fp8_dispatch_accepts_before"] == [0] and rep["fp8_dispatch_accepts_after"] == [2]
    for o, og in zip(m, orig):
        for a, new in G._static_sets(o).items():
            assert og[a] <= new and (new - og[a]) == ({19464} if "_kv_" in a else {65544})
    rep2 = G.install_g23b(m, img=1024, T=(8, 16))           # idempotent / additive
    assert rep2["fp8_dispatch_accepts_before"] == [0, 2] and rep2["fp8_dispatch_accepts_after"] == [2, 2]
    assert all(torch.equal(a, b) for a, b in zip(w0, m.parameters()))
    m[0]._fp8_sdpa_static_ls = m[0]._fp8_sdpa_static_ls | {77777}   # a later caller's length must survive uninstall
    assert G.uninstall_g23b(m) == 2
    assert G._static_sets(m[0]) == {**orig[0], "_fp8_sdpa_static_ls": orig[0]["_fp8_sdpa_static_ls"] | {77777}}
    assert G._static_sets(m[1]) == orig[1]
    assert G.fp8_sdpa_static_report(m, 65544, 19464)["fp8_dispatch_accepts"] == 0
    assert all(G._G23B_ADDED_ATTR not in o.__dict__ for o in m) and G.uninstall_g23b(m) == 0


def test_report_requires_kv_length() -> None:
    m = torch.nn.ModuleList([_fa3d(use_fp8_sdpa=True)])
    G.extend_fp8_sdpa_static_ls(m, [65544], [])              # q admitted, AsymKV L_kv not: dispatch still rejects
    r = G.fp8_sdpa_static_report(m, 65544, 19464)
    assert r["fp8_dispatch_accepts"] == 0 and r["sets_accept"] == 0
    assert G.fp8_sdpa_static_report(m, 65544)["fp8_dispatch_accepts"] == 1           # symmetric (L_kv == L_q) is fine
    G.extend_fp8_sdpa_static_ls(m, [], [19464])
    assert G.fp8_sdpa_static_report(m, 65544, 19464)["fp8_dispatch_accepts"] == 1
    m[0].use_fp8_sdpa = False                                # neither path enabled -> not an FP8 dispatch
    assert G.fp8_sdpa_static_report(m, 65544, 19464)["fp8_dispatch_accepts"] == 0


def test_bucket_timers_are_temporary() -> None:
    nn = torch.nn

    class Blk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mixer, self.mlp, self.norm1, self.norm2 = nn.Linear(4, 4), nn.Linear(4, 4), nn.LayerNorm(4), nn.LayerNorm(4)

    class Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem, self.decoder, self.norm_f = nn.Linear(4, 4), nn.Linear(4, 4), nn.LayerNorm(4)
            self.blocks = nn.ModuleList([Blk(), Blk()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.stem(x)
            for b in self.blocks:
                x = x + b.mlp(b.norm2(x + b.mixer(b.norm1(x))))
            return self.decoder(self.norm_f(x))

    m = Toy()
    keys0 = list(m.state_dict())
    x = torch.randn(3, 4)
    y0 = m(x)
    t = G.BucketTimer()
    G.install_bucket_timers(m, t, ("stem", "decoder"))
    assert isinstance(m.stem, G._TimedRegion) and len(t.handles) == 2 * (4 * 2 + 1)
    assert torch.equal(m(x), y0)                             # timer disabled: numerically transparent
    G.remove_bucket_timers(m, t, ("stem", "decoder"))
    assert list(m.state_dict()) == keys0 and not isinstance(m.stem, G._TimedRegion) and not t.handles
    for mod in m.modules():
        assert not mod._forward_hooks and not mod._forward_pre_hooks


def test_bucketize_partition() -> None:
    raw = {"stem": {"fwd_ms": 1.0, "bwd_ms": 0.0}, "stem_tail": {"fwd_ms": 0.0, "bwd_ms": 2.0},
           "blk0.mixer.hyena": {"fwd_ms": 3.0, "bwd_ms": 4.0}, "blk2.mixer.attn": {"fwd_ms": 5.0, "bwd_ms": 6.0},
           "blk0.mlp.dense": {"fwd_ms": 1.5, "bwd_ms": 0.5}, "blk1.mlp.gmoe": {"fwd_ms": 7.0, "bwd_ms": 8.0},
           "blk0.norms": {"fwd_ms": 0.25, "bwd_ms": 0.25}, "norm_f": {"fwd_ms": 0.5, "bwd_ms": 0.0},
           "corr_enc": {"fwd_ms": 1.0, "bwd_ms": 1.0}, "anchor_cv_in": {"fwd_ms": 1.0, "bwd_ms": 0.0},
           "mid_corr_block": {"fwd_ms": 2.0, "bwd_ms": 2.0}, "decoder": {"fwd_ms": 9.0, "bwd_ms": 10.0},
           "loss": {"fwd_ms": 0.75, "bwd_ms": 0.25}}
    b = G.bucketize(raw)
    assert [k for k, _ in G.BUCKETS] == list(b)
    assert b["1_stem"]["total_ms"] == 3.0 and b["2a_hyena_mixer"]["total_ms"] == 7.0
    assert b["2b_attn_fp8sdpa_mixer"]["total_ms"] == 11.0 and b["3_gmoe"]["total_ms"] == 15.0
    assert b["2d_norms"]["total_ms"] == 1.0 and b["4a_corr_in"]["total_ms"] == 3.0 and b["5_loss"]["total_ms"] == 1.0
    tot = sum(v["fwd_ms"] + v["bwd_ms"] for v in raw.values())
    assert abs(sum(v["total_ms"] for v in b.values()) - tot) < 1e-9   # every raw name lands in exactly one bucket
    for n in raw:
        assert sum(bool(p(n)) for _, p in G.BUCKETS) == 1


def test_bwdmark_identity_and_callback() -> None:
    calls: list[int] = []
    x = torch.randn(4, 3, requires_grad=True)
    y = torch.randn(4, 3, requires_grad=True)
    xm, ym = G._BwdMark.apply(lambda: calls.append(1), x, y)
    assert torch.equal(xm, x) and torch.equal(ym, y) and not calls
    ((xm * 2.0).sum() + (ym ** 2).sum()).backward()
    assert calls == [1]
    assert torch.equal(x.grad, torch.full_like(x, 2.0)) and torch.allclose(y.grad, 2.0 * y.detach())


def test_mark_inputs_reroutes_and_partitions(monkeypatch: Any) -> None:
    clock = iter(float(i) for i in range(1000))
    monkeypatch.setattr(G.BucketTimer, "_ev", staticmethod(lambda: _FakeEv(next(clock))))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    t = G.BucketTimer()
    t.enabled = True
    a = torch.randn(3, requires_grad=True)
    b = torch.randn(3, requires_grad=True)
    c = torch.randn(3)                                       # no grad: untouched
    args, kw = t.mark_inputs("loss", (a, [b, c], 5), {"z": b, "n": None})
    assert args[0] is not a and args[1][0] is not b and args[1][1] is c and args[2] == 5 and kw["n"] is None
    assert torch.equal(args[0], a) and torch.equal(kw["z"], b)
    t.bwd_begin()
    (args[0].sum() * 3.0 + args[1][0].sum() + kw["z"].sum()).backward()
    t.bwd_end(_FakeEv(100.0))
    assert torch.equal(a.grad, torch.full_like(a, 3.0)) and torch.equal(b.grad, torch.full_like(b, 2.0))
    assert [n for n, _ in t.segments[0]] == ["__begin__", "loss", "stem_tail"]
    r = t.result()
    begin_t, mark_t = (e.t for _, e in t.segments[0][:2])
    assert r["loss"]["bwd_ms"] == mark_t - begin_t and r["stem_tail"]["bwd_ms"] == 100.0 - mark_t
    t.enabled = False
    args2, kw2 = t.mark_inputs("loss", (a,), {})              # disabled: passthrough
    assert args2[0] is a


def test_g23b_gpu_free_import_surface() -> None:
    for name in G.__all__:
        assert hasattr(G, name), name
    assert set(G.files_sha256()) == set(G.OWN_FILES)


def _capture_call(tr: Any, mod: torch.nn.Module, seed: int) -> tuple[tuple, dict]:
    """Real (args, kwargs) of `mod`'s first call inside a production forward (no backward)."""
    cap: dict[str, Any] = {}

    def pre(_m: Any, args: Any, kwargs: Any) -> None:
        if "a" not in cap:
            cap["a"] = tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args)
            cap["k"] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}

    h = mod.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        b = G.make_batch(tr.cfg.mbs, tr.cfg.T, tr.cfg.img, tr.dev, seed)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tr.model(b["frames"], b["prompt"], return_aux=True)
    finally:
        h.remove()
    return cap["a"], cap["k"]


def _cmp(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.double().flatten(), b.double().flatten()
    return {"rel_l2": float((a - b).norm() / b.norm().clamp_min(1e-30)),
            "cos": float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-30)),
            "max_abs": float((a - b).abs().max())}


def sdpa_parity(a: Any) -> dict[str, Any]:
    """FP8-SDPA vs BF16-SDPA on a REAL attention mixer call (captured inputs, real weights): out / dx / dW."""
    from second_opt.vos.attention_3d import FlashAttention3D

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    cfg = G.G23Cfg(img=a.img, T=a.T, mbs=a.mbs, ga=1, precision=a.precision, compile_regions=False, ema=False)
    tr = G.Trainer23(cfg, dev)
    L = 8 + a.T * (a.img // 16) ** 2
    Lkv = 8 + (a.img // 16) ** 2 + (a.T - 1) * (a.img // 32) ** 2
    res: dict[str, Any] = {"img": a.img, "T": a.T, "L_q": L, "L_kv": Lkv, "layers": {}}
    for li, blk in enumerate(tr.model.blocks):
        mix = blk.mixer
        o = getattr(mix, "_orig_mod", mix)
        if not isinstance(o, FlashAttention3D):
            continue
        args, kwargs = _capture_call(tr, mix, 77 + li)
        base_s15 = frozenset(getattr(o, "_s15_static_ls", frozenset()))
        base_nat = frozenset(getattr(o, "_fp8_sdpa_static_ls", frozenset()))
        base_kv15 = frozenset(getattr(o, "_s15_static_kv_ls", frozenset()))
        base_kvn = frozenset(getattr(o, "_fp8_sdpa_static_kv_ls", frozenset()))
        g = torch.Generator(device=dev).manual_seed(5)
        outs: dict[str, Any] = {}
        for mode in ("bf16", "fp8"):
            if mode == "fp8":
                G.extend_fp8_sdpa_static_ls(tr.model, [L], [Lkv])
            else:                                       # force the BF16 cuDNN path (lengths not admitted)
                o._s15_static_ls, o._fp8_sdpa_static_ls = base_s15 - {L}, base_nat - {L}
                o._s15_static_kv_ls, o._fp8_sdpa_static_kv_ls = base_kv15 - {Lkv}, base_kvn - {Lkv}
            ring = getattr(o, "_s15_fp8_sdpa_amax_ring", None)
            ring0 = ring.detach().clone() if torch.is_tensor(ring) else None
            for rep in range(int(a.reps)):              # warm the S15 delayed-amax rings; keep the last rep
                x = args[0].detach().clone().requires_grad_(True)
                mix.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = mix(x, *args[1:], **kwargs)
                y = y[0] if isinstance(y, tuple) else y
                if rep == 0 and mode == "bf16":
                    gw = torch.randn(y.shape, device=dev, dtype=torch.float32, generator=g)
                (y.float() * gw).sum().backward()
            outs[mode] = {"y": y.detach().float(), "dx": x.grad.detach().float(),
                          "dW": {n: p.grad.detach().float().clone() for n, p in mix.named_parameters() if p.grad is not None}}
            ring1 = getattr(o, "_s15_fp8_sdpa_amax_ring", None)
            outs[mode]["ring_changed"] = (bool(ring0 is not None and torch.is_tensor(ring1) and not torch.equal(ring0, ring1)))
            outs[mode]["ring_finite"] = bool(torch.isfinite(ring1.float()).all()) if torch.is_tensor(ring1) else None
        o._s15_static_ls, o._fp8_sdpa_static_ls, o._s15_static_kv_ls, o._fp8_sdpa_static_kv_ls = base_s15, base_nat, base_kv15, base_kvn
        b, f = outs["bf16"], outs["fp8"]
        dw = {n: _cmp(f["dW"][n], b["dW"][n]) for n in b["dW"] if n in f["dW"]}
        res["layers"][f"blk{li}"] = {"y": _cmp(f["y"], b["y"]), "dx": _cmp(f["dx"], b["dx"]),
                                     "dW_worst_rel_l2": max((v["rel_l2"] for v in dw.values()), default=None),
                                     "dW_min_cos": min((v["cos"] for v in dw.values()), default=None),
                                     "dW": dw, "fp8_ring_changed": f["ring_changed"], "fp8_ring_finite": f["ring_finite"]}
        print("[g23] sdpa parity", f"blk{li}", json.dumps({k: v for k, v in res["layers"][f"blk{li}"].items() if k != "dW"}), flush=True)
    return res


def region_ops(a: Any) -> dict[str, Any]:
    """Isolated fwd+bwd of one production region (captured real inputs, compiled as in production): aten-op table."""
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.backends.cudnn.benchmark = bool(a.cudnn_benchmark)
    cfg = G.G23Cfg(img=a.img, T=a.T, mbs=a.mbs, ga=1, precision=a.precision, compile_regions=bool(a.compile), ema=False)
    tr = G.Trainer23(cfg, dev)
    tr.step(1)
    reg = getattr(tr.model, a.region)
    inner = getattr(reg, "inner", reg)
    args, kwargs = _capture_call(tr, inner, 11)
    leaves = [x for x in list(args) + list(kwargs.values()) if torch.is_tensor(x) and x.is_floating_point()]
    for x in leaves:
        x.requires_grad_(True)

    def run() -> None:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = inner(*args, **kwargs)
        outs = [t for t in G.BucketTimer._tensors(out) if t.requires_grad]
        loss = sum((t.float() * 1e-3).sum() for t in outs)
        loss.backward()

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5):
        run()
    e1.record()
    torch.cuda.synchronize()
    return {"region": a.region, "fwd_bwd_ms": round(e0.elapsed_time(e1) / 5, 3),
            "ops": G.op_table(run, top=int(a.top), stack=True), "kernels": G.kernel_table(run, top=int(a.top))}


def ab(a: Any) -> dict[str, Any]:
    """Interleaved in-process A/B of the G23-B levers on ONE trainer (no rebuild noise):
    A0 = baseline (BF16 SDPA at 1024^2: L not admitted), A1 = + FP8-SDPA@1024 (`install_g23b`), A2 = A1 + cuDNN
    benchmark.  Rounds x arms x (1 warm + n timed) steps; medians per arm."""
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.backends.cudnn.benchmark = False
    cfg = G.G23Cfg(img=a.img, T=a.T, mbs=a.mbs, ga=a.ga, precision=a.precision, compile_regions=bool(a.compile))
    tr = G.Trainer23(cfg, dev)
    fas = G._fa3d_modules(tr.model)
    base = [G._static_sets(o) for o in fas]
    Lq, Lkv = G.lens_for(a.img, a.T)

    def set_arm(arm: str) -> dict[str, Any]:
        G.uninstall_g23b(tr.model)
        for o, b in zip(fas, base):
            assert G._static_sets(o) == b
        rep: dict[str, Any] = {}
        if arm in ("A1", "A2"):
            rep = G.install_g23b(tr.model, img=a.img, T=a.T)
        rep["dispatch"] = G.fp8_sdpa_static_report(tr.model, Lq, Lkv)["fp8_dispatch_accepts"]
        torch.backends.cudnn.benchmark = arm == "A2"
        return rep

    for i in range(int(a.warmup)):
        tr.step(100 + i)
    times: dict[str, list[float]] = {"A0": [], "A1": [], "A2": []}
    parts: dict[str, list[dict[str, float]]] = {"A0": [], "A1": [], "A2": []}
    reports = {}
    seed = 1000
    for r in range(int(a.rounds)):
        for arm in ("A0", "A1", "A2"):
            reports[arm] = set_arm(arm)
            tr.step(seed)                               # warm after the switch (cuDNN autotune for A2)
            seed += 1
            for _ in range(int(a.steps)):
                s = tr.step(seed)
                seed += 1
                times[arm].append(s["total_ms"])
                parts[arm].append({k: s[k] for k in ("fwd_ms", "bwd_ms", "opt_ms")})
            print("[g23] ab", r, arm, [round(x, 1) for x in times[arm][-int(a.steps):]], flush=True)
    set_arm("A0")
    med = statistics.median
    out = {"cfg": vars(a), "median_total_ms": {k: round(med(v), 2) for k, v in times.items()},
           "fp8_dispatch_accepts_per_arm": {k: v["dispatch"] for k, v in reports.items()},
           "median_parts_ms": {k: {p: round(med([x[p] for x in v]), 2) for p in ("fwd_ms", "bwd_ms", "opt_ms")} for k, v in parts.items()},
           "all_total_ms": {k: [round(x, 2) for x in v] for k, v in times.items()}, "install_report": reports.get("A1")}
    m0 = out["median_total_ms"]["A0"]
    out["speedup_vs_A0_pct"] = {k: round(100.0 * (m0 - v) / m0, 2) for k, v in out["median_total_ms"].items()}
    print("[g23] ab result", json.dumps({k: out[k] for k in ("median_total_ms", "speedup_vs_A0_pct")}), flush=True)
    return out


def breakdown(a: Any) -> dict[str, Any]:
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.backends.cudnn.benchmark = bool(a.cudnn_benchmark)
    cfg = G.G23Cfg(img=a.img, T=a.T, mbs=a.mbs, ga=a.ga, precision=a.precision, compile_regions=bool(a.compile))
    t0 = time.perf_counter()
    L, Lkv = G.lens_for(a.img, a.T)

    def hook(model: Any) -> dict[str, Any]:
        rep = {"fp8_sdpa_before": G.fp8_sdpa_static_report(model, L, Lkv)}
        if a.fp8sdpa_1024:
            rep["install_g23b"] = G.install_g23b(model, img=a.img, T=a.T)
            rep["fp8_sdpa_after"] = G.fp8_sdpa_static_report(model, L, Lkv)
        return rep

    tr = G.Trainer23(cfg, dev, pre_ddp_hook=hook)
    build_s = time.perf_counter() - t0
    print("[g23] patch", json.dumps(tr.patch_report, default=str), flush=True)
    warm = []
    for i in range(int(a.warmup)):
        warm.append(round(tr.step(1000 + i)["total_ms"], 1))
        print("[g23] warm", i, warm[-1], flush=True)
    torch.cuda.reset_peak_memory_stats(dev)
    steps = [tr.step(2000 + i) for i in range(int(a.steps))]
    for s in steps:
        print("[g23] step", {k: round(v, 1) for k, v in s.items() if k.endswith("_ms")}, flush=True)
    peak = {"alloc_GiB": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
            "reserved_GiB": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2)}
    timed = tr.step(3000, timed=True)
    print("[g23] timed step", round(timed["total_ms"], 1), flush=True)
    kt = G.kernel_table(lambda: tr.step(4000), top=int(a.top)) if a.top > 0 else []
    ot = G.op_table(lambda: tr.step(5000), top=int(a.top)) if a.ops else []
    med = lambda k: statistics.median(s[k] for s in steps)  # noqa: E731
    res = {"cfg": vars(a), "build_s": round(build_s, 1), "warmup_total_ms": warm, "patch_report": tr.patch_report,
           "median_ms": {k: round(med(k), 2) for k in ("total_ms", "fwd_ms", "bwd_ms", "opt_ms")},
           "steps_ms": [{k: round(v, 2) for k, v in s.items() if k.endswith("_ms")} for s in steps],
           "loss": [s["loss"] for s in steps], "peak_mem": peak,
           "timed_step": {k: round(v, 2) for k, v in timed.items() if k.endswith("_ms")},
           "buckets_raw": timed["buckets"], "buckets": G.bucketize(timed["buckets"]), "kernels": kt, "ops": ot}
    acc = sum(v["total_ms"] for v in res["buckets"].values())
    res["bucket_coverage_of_fwd_plus_bwd"] = round(acc / max(1e-9, timed["fwd_ms"] + timed["bwd_ms"]), 3)
    from torch._dynamo.utils import counters

    res["gate"] = {"ddp_static_graph": bool(tr.static_graph), "regional_compile_fullgraph": bool(a.compile),
                   "dynamo_graph_breaks": int(sum(counters["graph_break"].values())),
                   "dynamo_unique_graphs": int(counters["stats"].get("unique_graphs", 0)),
                   "losses_finite": bool(all(all(x == x and abs(x) < 1e30 for x in s["loss"]) for s in steps))}
    print("[g23] gate", json.dumps(res["gate"]), flush=True)
    print("[g23] buckets", json.dumps(res["buckets"]), flush=True)
    return res


def cpu_pytest(a: Any) -> dict[str, Any]:
    """Run this file's CPU unit tests (no GPU) and record the outcome."""
    import subprocess

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", str(Path(__file__).resolve())],
                       env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    print("[g23] pytest", p.returncode, tail, flush=True)
    return {"returncode": p.returncode, "tail": tail}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("breakdown", "sdpa_parity", "region_ops", "ab", "cpu_pytest"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--precision", default="bf16_fp8sdpa")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--fp8sdpa-1024", type=int, default=0, help="admit the 1024^2 L to the FP8-SDPA static sets")
    ap.add_argument("--ops", type=int, default=0, help="also collect the aten-op table (shapes)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--region", default="decoder")
    ap.add_argument("--cudnn-benchmark", type=int, default=0, help="torch.backends.cudnn.benchmark (train_vos --cudnn-benchmark)")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    try:
        r = {"breakdown": breakdown, "sdpa_parity": sdpa_parity, "region_ops": region_ops, "ab": ab, "cpu_pytest": cpu_pytest}[a.mode](a)
    except BaseException:
        traceback.print_exc()
        raise
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g23] {a.mode} done", flush=True)
