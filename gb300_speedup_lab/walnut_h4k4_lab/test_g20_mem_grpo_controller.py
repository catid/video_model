#!/usr/bin/env python3
"""Tests + acceptance gates for Task G20-B2 (bounded Mem-GRPO controller, consumable by G19-A).

Modes:
  cpu        CPU tests (feature parity with G19-A, tie guard / all-void, >=200 FP64 void-isolation trials, analytic
             KL, causal leak + leaky negative control on the dummy model, GRPO learns, gloo 2-proc DDP parity)
  tables     build offline Mem-GRPO tables from G19-A per-episode NPZ (--npz-dirs) -> --tables OUT.pt
  gates      real 400M H4-K4 (W=16, 512^2): controller-driven causal leak 60f@30 / 200f@100 + 200f VRAM drift
  ddp2node   live 2-node RoCE DDP Mem-GRPO training over the G19-A tables (+ all-void / tied episodes): cross-rank
             params / Adam state / global loss / global advantages bitwise; greedy held-out reward before vs after
  kernels    confirm pure torch (no custom kernels)
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import re
import socket
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g19_counterfactual_oracle_probe as G19  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g20_mem_grpo_controller as M  # noqa: E402

RESULTS: dict[str, Any] = {}
TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g20b"))


def _rand_table(g: torch.Generator, key: str, T1: int, dtype=torch.float64, void_frac: float = 0.3, all_void: bool = False) -> M.EpisodeTable:
    ann = torch.rand(T1, generator=g) > void_frac
    if all_void:
        ann[:] = False
    return M.EpisodeTable(key, "rec" + key[-1], torch.randn(T1, len(G19.GRU_FEATS), generator=g, dtype=dtype), ann,
                          (torch.rand(T1, generator=g) > 0.3).to(dtype), torch.rand(T1, generator=g, dtype=dtype),
                          (torch.rand(T1, generator=g) > 0.7).to(dtype), torch.rand(T1, generator=g, dtype=dtype),
                          torch.rand(T1, generator=g) > 0.5)


def test_cpu_online_features_equal_g19_offline() -> None:
    m = G19.DummyWindowModel(W=8, S=64)
    ep = G19.synthetic_episode(3, S=64, T_override=30)
    out = G19.run_all_policies(m, ep, G19.PolicyCfg(W=8))
    d = TMP / f"g20_feat_{os.getpid()}"
    G19.save_episode_npz(d / f"{ep.key}.npz", ep, out)
    z = dict(np.load(d / f"{ep.key}.npz"))
    off = torch.from_numpy(G19.gru_features(z, "A"))
    on = torch.stack([M.frame_features(out["A"]["occ"][i], out["A"]["area"][i], out["A"]["peak"][i], out["A"]["fgconf"][i],
                                       out["A"]["cadj"][i], out["A"]["p_hmm"][i], out["A"]["q"][i], ep.orig_hw) for i in range(ep.T - 1)])
    assert torch.equal(off, on)
    tab = M.build_table(ep, z)
    assert tab.feats.shape == (ep.T - 1, len(G19.GRU_FEATS)) and bool(tab.annotated.all())
    import shutil
    shutil.rmtree(d, ignore_errors=True)


def test_cpu_tie_guard_and_all_void_zero() -> None:
    cfg = M.GRPOCfg(G=6)
    R = torch.full((6,), 0.37, dtype=torch.float64)
    assert torch.equal(M.group_advantage(R, cfg.adv_eps), torch.zeros(6, dtype=torch.float64))
    g = torch.Generator().manual_seed(1)
    tab = _rand_table(g, "void0", 15, all_void=True)
    torch.manual_seed(0)
    pi = M.MemGRPOController().double()
    ref = copy.deepcopy(pi)
    loss, info = M.grpo_loss(pi, ref, [tab], cfg, 0, 0)
    loss.backward()
    assert float(loss) == 0.0 and torch.equal(info["R"], torch.zeros(6, dtype=torch.float64))
    assert torch.equal(info["A"], torch.zeros(6, dtype=torch.float64))
    assert all(float(p.grad.abs().max()) == 0.0 for p in pi.parameters())


def test_cpu_void_isolation_200_fp64_trials() -> None:
    """Mutating GT / reward tables on void (unannotated) frames -- incl. NaN / Inf payloads and all-void episodes --
    leaves reward, advantage, KL, loss and EVERY parameter gradient bitwise unchanged."""
    cfg = M.GRPOCfg(G=4, kl_beta=0.1)
    fails, n_void = [], 0
    for trial in range(220):
        g = torch.Generator().manual_seed(1000 + trial)
        tabs = [_rand_table(g, f"e{trial}_{i}", int(torch.randint(3, 25, (1,), generator=g)), all_void=(trial % 13 == 0 and i == 0))
                for i in range(2)]
        torch.manual_seed(trial)
        pi = M.MemGRPOController().double()
        ref = M.MemGRPOController().double()

        def run(ts):
            p = copy.deepcopy(pi)
            loss, info = M.grpo_loss(p, ref, ts, cfg, trial, 0)
            loss.backward()
            return loss.detach(), info, [q.grad.detach().clone() for q in p.parameters()]

        a = run(tabs)
        mut = []
        for t in tabs:
            v = ~t.annotated
            n_void += int(v.sum())
            junk = torch.tensor([float("nan"), float("inf"), -float("inf"), 7.0, -3.0], dtype=torch.float64)
            pick = junk[torch.randint(0, 5, (int(t.annotated.numel()),), generator=g)]
            mut.append(dataclasses.replace(t, gt_vis=torch.where(v, pick, t.gt_vis), jf_base=torch.where(v, pick.flip(0), t.jf_base),
                                           jf_empty=torch.where(v, -pick, t.jf_empty), jf_zoom=torch.where(v, pick * 2, t.jf_zoom),
                                           zoom_avail=torch.where(v, ~t.zoom_avail, t.zoom_avail)))
        b = run(mut)
        ok = (torch.equal(a[0], b[0]) and torch.equal(a[1]["R"], b[1]["R"]) and torch.equal(a[1]["A"], b[1]["A"])
              and torch.equal(a[1]["kl_mean"], b[1]["kl_mean"]) and all(torch.equal(x, y) for x, y in zip(a[2], b[2]))
              and bool(torch.isfinite(a[0])) and all(bool(torch.isfinite(x).all()) for x in b[2]))
        if not ok:
            fails.append(trial)
    RESULTS["void_isolation"] = {"trials": 220, "void_frames_mutated": n_void, "fails": fails}
    assert not fails, fails


def test_cpu_analytic_kl() -> None:
    lp = torch.tensor([-3.0, -0.2, 0.0, 1.5, 9.0], dtype=torch.float64)
    lq = torch.tensor([0.5, -1.0, 2.0, 1.5, -9.0], dtype=torch.float64)
    p, q = torch.sigmoid(lp), torch.sigmoid(lq)
    ref = p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))
    assert torch.allclose(M.bern_kl(lp, lq), ref, rtol=1e-10, atol=1e-12) and float(M.bern_kl(lp, lp).abs().max()) == 0.0


def test_cpu_controller_causal_leak_and_leaky_negative_control() -> None:
    m = G19.DummyWindowModel(W=16, S=64)
    ep = G19.synthetic_episode(1, S=64, T_override=60)
    c = M.active_controller()
    r = M.controller_leak_check(m, ep, c, 30)
    RESULTS["cpu_leak"] = {k: v for k, v in r.items() if k != "fields"}
    assert r["pass"], r
    orig_w, orig_run = G19._window, M.run_controller_episode
    cur: dict[str, Any] = {}

    def run_spy(model, e, ctrl, **kw):
        cur["ep"] = e
        return orig_run(model, e, ctrl, **kw)

    def leaky(prompt_u8, bank, cur_u8, W):
        seq = orig_w(prompt_u8, bank, cur_u8, W)
        seq[1] = cur["ep"].frame(cur["ep"].T - 1)
        return seq

    G19._window, M.run_controller_episode = leaky, run_spy
    try:
        r2 = M.controller_leak_check(m, ep, c, 30)
    finally:
        G19._window, M.run_controller_episode = orig_w, orig_run
    assert not r2["bit_identical_upto_t"]


def _learnable_tables(n: int, seed: int) -> list[M.EpisodeTable]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        T1 = 40
        vis = (torch.rand(T1, generator=g) > 0.35).float()
        f = torch.randn(T1, len(G19.GRU_FEATS), generator=g) * 0.3
        f[:, 1] = vis + 0.2 * torch.randn(T1, generator=g)            # informative presence feature
        gain = torch.rand(T1, generator=g) > 0.7
        f[:, 2] = gain.float() + 0.2 * torch.randn(T1, generator=g)    # informative zoom-gain feature
        jb = torch.where(vis > 0.5, 0.6 + 0.1 * torch.rand(T1, generator=g), torch.zeros(T1))
        jz = torch.where(gain & (vis > 0.5), jb + 0.2, jb)
        out.append(M.EpisodeTable(f"L{i:02d}", f"r{i % 6}", f, torch.ones(T1, dtype=torch.bool), vis, jb, 1.0 - vis, jz,
                                  torch.ones(T1, dtype=torch.bool)))
    return out


def test_cpu_grpo_learns_heldout() -> None:
    tr, ho = _learnable_tables(12, 3), _learnable_tables(6, 4)
    cfg = M.GRPOCfg(G=8, kl_beta=0.0, lr=1e-2)
    torch.manual_seed(0)
    ref = M.MemGRPOController()
    pi = copy.deepcopy(ref)
    before = M.evaluate_greedy(pi, ho, cfg)
    M.train_grpo(pi, ref, tr, cfg, 40)
    after = M.evaluate_greedy(pi, ho, cfg)
    RESULTS["cpu_learns"] = {"before": before, "after": after}
    assert after["mean_reward"] > before["mean_reward"] + 0.05, (before, after)


def test_cpu_ppo_clip_binds_with_k_epochs_and_empty_rank_rejected() -> None:
    tr = _learnable_tables(6, 7)
    torch.manual_seed(0)
    ref = M.MemGRPOController()
    pi = copy.deepcopy(ref)
    log: list = []
    M.train_grpo(pi, ref, tr, M.GRPOCfg(G=8, lr=5e-2, epochs=3, kl_beta=0.0), 2, log=log)
    first = [x for x in log if x["epoch"] == 0]
    later = [x for x in log if x["epoch"] > 0]
    assert all(float(x["clip_frac"]) == 0.0 for x in first)              # ratio == 1 at the sampling policy
    assert any(float(x["clip_frac"]) > 0.0 for x in later)               # the clip binds on re-used samples
    RESULTS["ppo_clip"] = {"clip_frac_epochs_1_2": [round(float(x["clip_frac"]), 4) for x in later]}
    try:
        M.train_grpo(pi, ref, [], M.GRPOCfg(), 1)
        raise AssertionError("empty rank must be rejected")
    except ValueError:
        pass


def _gloo_worker(rank: int, ws: int, port: int, out: str) -> None:
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    tabs = _learnable_tables(8, 5)
    mine = tabs[rank::ws] + [dataclasses.replace(tabs[0], key=f"void{rank}", annotated=torch.zeros(40, dtype=torch.bool))]
    torch.manual_seed(0)
    ref = M.MemGRPOController()
    pi = copy.deepcopy(ref)
    log: list = []
    opt = M.train_grpo(pi, ref, mine, M.GRPOCfg(G=4, epochs=2), 5, rank=rank, ws=ws, log=log)
    losses = torch.stack([x["loss"] for x in log])
    dist.all_reduce(losses)
    torch.save({"params": [p.detach() for p in pi.parameters()],
                "adam": [opt.state[p]["exp_avg"].clone() for p in pi.parameters()], "gloss": losses / ws}, os.path.join(out, f"r{rank}.pt"))
    dist.barrier()
    dist.destroy_process_group()


def test_cpu_gloo_ddp_training_parity() -> None:
    import shutil

    import torch.multiprocessing as mp

    d = tempfile.mkdtemp(prefix="g20_gloo_", dir=str(TMP))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.start_processes(_gloo_worker, args=(2, port, d), nprocs=2, join=True, start_method="spawn")
    a, b = torch.load(os.path.join(d, "r0.pt")), torch.load(os.path.join(d, "r1.pt"))
    shutil.rmtree(d, ignore_errors=True)
    assert all(torch.equal(x, y) for x, y in zip(a["params"], b["params"]))
    assert all(torch.equal(x, y) for x, y in zip(a["adam"], b["adam"])) and torch.equal(a["gloss"], b["gloss"])


# ---------------------------------------------------------------------------------------------------------------


def _run_cpu(out_json: str | None) -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    names = [n for n in globals() if n.startswith("test_cpu_") and callable(globals()[n])]
    res, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except BaseException:  # noqa: BLE001
            st, fails = "FAIL", fails + 1
            traceback.print_exc()
        res[n] = {"status": st, "sec": round(time.perf_counter() - t0, 2)}
        print(f"{st:5s} {res[n]['sec']:7.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        _write(out_json, "cpu", {"results": res, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": M.files_sha256(), "g19_files_sha256": G19.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "torch": torch.__version__, "host": os.uname().nodename,
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


def tables(a: Any) -> dict[str, Any]:
    eps = G19.synthetic_benchmark(96, S=a.img)
    tabs = M.build_tables([Path(d) for d in a.npz_dirs.split(",") if d], eps, zoom_source=a.zoom_source)
    M.save_tables(Path(a.tables), tabs)
    import hashlib
    return {"n": len(tabs), "zoom_source": a.zoom_source, "frames": int(sum(t.feats.shape[0] for t in tabs)),
            "zoom_avail": int(sum(int(t.zoom_avail.sum()) for t in tabs)),
            "tables_sha256": hashlib.sha256(Path(a.tables).read_bytes()).hexdigest(), "fails": [] if len(tabs) == 96 else ["missing"]}


def gates(a: Any) -> dict[str, Any]:
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    model = G19.H4K4WindowModel(dev, W=16, S=a.img)
    c = M.active_controller()
    res: dict[str, Any] = {}
    try:
        res["leak_60f_t30"] = M.controller_leak_check(model, G19.synthetic_episode(5, S=a.img, T_override=60), c, 30)
        print("[g20] leak60", json.dumps({k: v for k, v in res["leak_60f_t30"].items() if k != "fields"}), flush=True)
        ep200 = G19.synthetic_episode(29, S=a.img, T_override=200)
        res["leak_200f_t100"] = M.controller_leak_check(model, ep200, c, 100)
        print("[g20] leak200", res["leak_200f_t100"]["pass"], flush=True)
        res["vram_200f"] = M.controller_vram_check(model, ep200, c, dev)
        print("[g20] vram", json.dumps(res["vram_200f"]), flush=True)
    finally:
        model.close()
    res["fails"] = [k for k in ("leak_60f_t30", "leak_200f_t100", "vram_200f") if not res[k]["pass"]]
    return res


def ddp2node(a: Any) -> dict[str, Any]:
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import g15_phase9_128m_e2e_verify as G15P9

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    all_tabs = M.load_tables(Path(a.tables))
    folds = {r: i % 2 for i, r in enumerate(sorted({t.recording_id for t in all_tabs}, key=lambda r: __import__("hashlib").sha256(r.encode()).hexdigest()))}
    cal = [t for t in all_tabs if folds[t.recording_id] == 0]
    ho = [t.to(dev) for t in all_tabs if folds[t.recording_id] == 1]
    mine = [t.to(dev) for t in cal[rank::ws]]
    void_ep = dataclasses.replace(mine[0], key=f"allvoid_r{rank}", annotated=torch.zeros_like(mine[0].annotated))   # tie
    mine = mine + [void_ep]
    cfg = M.GRPOCfg(G=int(a.G), kl_beta=float(a.kl_beta), lr=float(a.lr), roi_cost=float(a.roi_cost), epochs=int(a.epochs))
    ref = M.pretrain_reference([t.to(dev) for t in cal], cfg, epochs=int(a.pre_epochs), device=dev)   # same on every rank
    for p in ref.parameters():
        dist.broadcast(p.data, 0)
        p.requires_grad_(False)
    pi = copy.deepcopy(ref)
    for p in pi.parameters():
        p.requires_grad_(True)
    before = M.evaluate_greedy(pi, ho, cfg)
    log: list = []
    t0 = time.perf_counter()
    opt = M.train_grpo(pi, ref, mine, cfg, int(a.steps), rank=rank, ws=ws, log=log)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    after = M.evaluate_greedy(pi, ho, cfg)
    losses = torch.stack([x["loss"] for x in log]).contiguous()
    gl = losses.clone()
    dist.all_reduce(gl)
    adv = torch.cat([x["A"] for x in log]).contiguous()
    lens = torch.tensor([adv.numel()], device=dev)
    all_len = [torch.zeros_like(lens) for _ in range(ws)]
    dist.all_gather(all_len, lens)
    adv_all = [torch.zeros(int(n.item()), device=dev, dtype=adv.dtype) for n in all_len]
    dist.all_gather(adv_all, adv)
    state = {f"param/{n}": p.data for n, p in pi.named_parameters()}
    for n, p in pi.named_parameters():
        for k, v in opt.state[p].items():
            if torch.is_tensor(v):
                state[f"opt/{n}/{k}"] = v.to(dev) if v.device != dev else v
    state["ctrl/global_loss_trace"] = gl
    state["ctrl/global_advantages"] = torch.cat(adv_all)
    cr = G15P9.compare_across_ranks(state)
    tie_steps = int(sum(int(bool((x["A"][-cfg.G:] == 0).all())) for x in log))   # the all-void episode -> A == 0
    boot = M.delta_bootstrap(before, after, ho, B=2000, seed=0)
    clip = [float(x["clip_frac"]) for x in log]
    res = {"rank": rank, "host": socket.gethostname(), "n_train_local": len(mine), "n_heldout": len(ho), "steps": int(a.steps),
           "wall_s": round(wall, 2), "epochs": cfg.epochs,
           "before_heldout": {k: v for k, v in before.items() if not k.startswith("per_episode")},
           "after_heldout": {k: v for k, v in after.items() if not k.startswith("per_episode")},
           "heldout_delta_bootstrap": boot, "clip_frac_max": max(clip), "clip_frac_mean_epoch_gt0": float(np.mean(
               [float(x["clip_frac"]) for x in log if x["epoch"] > 0])) if cfg.epochs > 1 else 0.0,
           "reward_improvement": after["mean_reward"] - before["mean_reward"],
           "exec_JF_improvement": after["mean_exec_JF"] - before["mean_exec_JF"],
           "cross_rank": cr, "nonfinite_loss": int((~torch.isfinite(losses)).sum()), "tie_guard_steps_allvoid_A0": tie_steps,
           "loss_first_last_local": [float(losses[0]), float(losses[-1])]}
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    dist.destroy_process_group()
    fails = []
    for r in gathered:
        if not r["cross_rank"]["same_tensor_set"] or any(r["cross_rank"]["mismatch"].values()):
            fails.append((r["rank"], "cross-rank mismatch"))
        if r["nonfinite_loss"]:
            fails.append((r["rank"], "nonfinite"))
        if r["reward_improvement"] <= 0:
            fails.append((r["rank"], "no held-out reward improvement"))
        if r["heldout_delta_bootstrap"]["reward"]["delta_ci95"][0] <= 0:
            fails.append((r["rank"], "reward-improvement CI includes 0"))
        if r["tie_guard_steps_allvoid_A0"] != int(a.steps) * max(1, int(a.epochs)):
            fails.append((r["rank"], "tie guard"))
    if rank == 0:
        print("G20_2NODE " + json.dumps(gathered, default=str), flush=True)
    return {"ranks": gathered, "fails": fails}


def kernels(_a: Any) -> dict[str, Any]:
    src = Path(M.__file__).read_text()
    pats = (r"@triton\.jit", r"@gluon\.jit", r"\bload_inline\b", r"\bcpp_extension\b", r"(?<![A-Za-z_.])tl\.load\b", r"__global__",
            r"^\s*import triton", r"^\s*from triton")
    found = [p for p in pats if re.search(p, src, flags=re.M)]
    return {"custom_kernel_markers": found, "pure_torch": not found, "fails": ["custom kernel"] if found else []}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "tables", "gates", "ddp2node", "kernels"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--npz-dirs", default="")
    ap.add_argument("--tables", default=str(TMP / "g20_tables.pt"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--roi-cost", type=float, default=0.02)
    ap.add_argument("--pre-epochs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2, help="GRPO inner epochs per sampled group (K>1: PPO clip binds)")
    ap.add_argument("--zoom-source", default="causal", choices=("causal", "causal+oracle"))
    a = ap.parse_args()
    if a.mode == "cpu":
        sys.exit(_run_cpu(a.json))
    r = {"tables": tables, "gates": gates, "ddp2node": ddp2node, "kernels": kernels}[a.mode](a)
    if a.json and int(os.environ.get("RANK", "0")) == 0:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g20] {a.mode} done fails={r.get('fails')}", flush=True)
    sys.exit(1 if r.get("fails") else 0)
