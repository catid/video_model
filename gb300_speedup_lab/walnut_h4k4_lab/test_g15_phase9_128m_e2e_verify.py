#!/usr/bin/env python3
"""Tests + acceptance gates for G15-B2 `g15_phase9_128m_e2e_verify.py`.

Modes:
  cpu        source hygiene, replicated GRPO update == G12 `mem_grpo_update` at world_size 1, grad all-reduce helper,
             twin name mapping
  pilot      1-node (world_size=1) E2E pilot: --steps N, timing + hook / verify / NaN checks (pre-flight for ddp2node)
  stream     >= 1,024-frame streaming gate (384^2 / 512^2 x k_mem 8 / 16), causal no-leak, exact G=8 sibling isolation,
             pre-cast graphed Mem streamer == eager FP32-weight Mem streamer (0.0)
  ddp2node   --det {1,0} --steps 100   live 2-node RoCEv2 DDP gate (launched by run_2node.sh); det=0 = negative control
JSON: --json OUT (one section per mode / arm, each with the file SHA-256s).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g12_grpo_controller_harness as G  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g15_phase9_128m_e2e_verify as E  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
RESULTS: dict[str, Any] = {}


class _Skip(Exception):
    pass


def _need_cuda() -> None:
    if not HAS_CUDA:
        raise _Skip("CUDA not available")


# ---------------------------------------------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_source_hygiene():
    src = Path(E.__file__).read_text() + Path(__file__).read_text()
    forbidden = ["/." + "gemini/", "/" + "tmp/", "subquadratic_" + "ops_torch", "tvm_" + "ffi", "qu" + "ack", "import " + "warp",
                 "p05_" + "void"]
    for bad in forbidden:
        assert bad not in src, bad


def _synth_sibs(G_: int, H: int, F: int, A: int, seed: int) -> tuple[list[G.SiblingResult], torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sibs = []
    for _ in range(G_):
        acts = torch.randint(0, A, (H, 1), generator=g)
        acts[1::3] = -1
        sibs.append(G.SiblingResult(mask_logits=torch.zeros(H, 1, 1, 4, 4), actions=acts, feats=torch.randn(H, 1, F, generator=g),
                                    logp=-torch.rand(H, 1, generator=g), decide=torch.tensor([i % 2 == 0 for i in range(H)]),
                                    h0=torch.zeros(1, 64)))
    return sibs, torch.rand(G_, generator=g, dtype=torch.float64)


def test_cpu_replicated_grpo_equals_g12_at_ws1():
    M = 6
    F, A = G.mem_feat_dim(M), G.mem_n_actions(M)
    torch.manual_seed(0)
    c1 = G.CausalControllerGRU64(F, A)
    c2 = copy.deepcopy(c1)
    ref = copy.deepcopy(c1).eval()
    o1 = torch.optim.Adam(c1.parameters(), lr=1e-2, foreach=False)
    o2 = torch.optim.Adam(c2.parameters(), lr=1e-2, foreach=False)
    cfg = G.GRPOConfig(G=8, horizon=8, kl_coef=0.01)
    for it in range(3):
        sibs, R = _synth_sibs(8, 8, F, A, it)
        G.mem_grpo_update(c1, ref, sibs, R, o1, cfg)
        E.mem_grpo_update_replicated(c2, ref, sibs, R, o2, cfg, world_size=1)
    for (n, a), b in zip(c1.named_parameters(), c2.parameters()):
        assert torch.equal(a, b), n
    # tied group on every rank: G12 skips the step; the replicated path joins the collective (zero grads + valid flag)
    # and skips the Adam step on every rank because the global valid count is 0
    sibs, _ = _synth_sibs(8, 8, F, A, 9)
    before = [p.detach().clone() for p in c2.parameters()]
    r = E.mem_grpo_update_replicated(c2, ref, sibs, torch.ones(8, dtype=torch.float64), o2, cfg, world_size=1)
    assert r["tied"] and not r["local_valid"] and r["global_valid_ranks"] == 0 and r["adam_steps"] == 0
    assert all(torch.equal(a, b) for a, b in zip(before, c2.parameters()))        # no rank valid -> no Adam step
    RESULTS["cpu_grpo"] = {"ws1_bit_identical_to_g12": True}


def test_cpu_soft_jaccard_rewards_scored_only():
    H = 6
    gt = torch.zeros(H, 4, 4, dtype=torch.bool)
    gt[:, :2] = True
    scored = torch.tensor([True, True, False, True, False, True])
    sibs, _ = _synth_sibs(4, H, 8, 4, 3)
    for i, s in enumerate(sibs):
        s.mask_logits = torch.randn(H, 1, 1, 4, 4, generator=torch.Generator().manual_seed(i)) * 3
    r = E.soft_jaccard_rewards(sibs, gt, scored)
    # unscored ticks never matter
    for s in sibs:
        s.mask_logits[~scored] = 1e4
    assert torch.equal(r, E.soft_jaccard_rewards(sibs, gt, scored))
    p = torch.sigmoid(sibs[0].mask_logits[:, 0].double().reshape(H, -1))
    g = gt.double().reshape(H, -1)
    ref = ((p * g).sum(1) / (p + g - p * g).sum(1))[scored].mean()
    assert abs(float(r[0]) - float(ref)) < 1e-12 and len(set(r.tolist())) == 4
    assert torch.isnan(E.soft_jaccard_rewards(sibs, gt, torch.zeros(H, dtype=torch.bool))).all()


def test_cpu_allreduce_helper_ws1_and_twin_mapping():
    lin = nn.Linear(4, 3)
    lin.weight.grad = torch.randn(3, 4)
    w = lin.weight.grad.clone()
    assert E.allreduce_mean_grads_(list(lin.parameters()), 1) == 1
    assert torch.equal(lin.weight.grad, w) and torch.equal(lin.bias.grad, torch.zeros(3))
    assert E.allreduce_mean_grads_(list(lin.parameters()), 1, local_valid=False) == 0

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self._orig_mod = m

    stu = nn.Sequential(Wrap(nn.Linear(4, 4)), nn.Linear(4, 2))
    stu.carry = nn.Linear(2, 2)                            # student-only params are allowed
    twin = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    pairs = E.twin_param_pairs(stu, twin)
    assert len(pairs) == 4
    E.sync_twin_(pairs)
    assert all(torch.equal(a, b) for a, b in pairs)
    bad = nn.Sequential(nn.Linear(4, 5), nn.Linear(5, 2))
    try:
        E.twin_param_pairs(stu, bad)
    except RuntimeError:
        pass
    else:
        raise AssertionError("shape mismatch not detected")


# ---------------------------------------------------------------------------------------------------------------
# E2E driver (shared by pilot / ddp2node)
# ---------------------------------------------------------------------------------------------------------------


def _staging(opt: Any) -> dict[str, int]:
    from gb300_speedup_lab.walnut_h4k4_lab import g14_det_ddp_cpp_and_okls_sm103 as g14

    rep = g14.okls_staging_nan_report(opt)
    stag = {k: v for k, v in rep.items() if ".stag_" in k}
    return {"staging_tensors": len(stag), "staging_nan": int(sum(stag.values())),
            "persistent_nan": int(sum(v for k, v in rep.items() if ".stag_" not in k))}


def _verify(ddp: Any) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as g13
    try:
        return {"pass": True, **g13.g13_verify_ddp_deterministic(ddp)}
    except RuntimeError as exc:
        return {"pass": False, "rejected": str(exc)[:200]}


def run_e2e(a: argparse.Namespace, rank: int, ws: int, dev: torch.device) -> dict[str, Any]:
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    det = bool(int(a.det))
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "det": det, "steps": int(a.steps)}
    if det:
        res["det_stack"] = E.install_det_stack()
    cfg = E.G15E2EConfig(img=int(a.img), mbs=int(a.mbs), ep_mbs=int(a.ep_mbs), student_stack=a.student_stack,
                         mem_every=int(a.mem_every), mem_k=int(a.mem_k))
    res["cfg"] = dataclasses_asdict(cfg)
    t0 = time.perf_counter()
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    with p7.tf32_enabled():
        e = E.G15Phase9E2E(cfg, dev, rank=rank, world_size=ws)
        res["build_s"] = round(time.perf_counter() - t0, 1)
        res["hook_state_type"] = type(e.hook_state).__name__
        res["n_trainable"] = e.n_train
        res["twin_pairs"] = len(e.twin_pairs)
        res["verify_before"] = _verify(e.h.base.student)
        res["staging_before"] = _staging(e.h.base.optimizer)
        torch.cuda.reset_peak_memory_stats(dev)
        t1 = time.perf_counter()
        t_ends = []
        for s in range(int(a.steps)):
            o = e.train_step(s)
            t_ends.append(o["t_end"])
        res["train_s"] = round(time.perf_counter() - t1, 1)
        res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2)
        ms = sorted(e.step_ms[2:]) if len(e.step_ms) > 4 else sorted(e.step_ms)
        res["step_ms_median"] = round(ms[len(ms) // 2], 2)
        res["step_ms_p95"] = round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 2)
        ws_ = sorted(e.wall_step_s[2:]) if len(e.wall_step_s) > 4 else sorted(e.wall_step_s)
        res["wall_step_s_median"] = round(ws_[len(ws_) // 2], 3)
        res["mem_round_s"] = [round(x, 2) for x in e.mem_round_s]
        loss = torch.cat(e.loss_hist)
        clip = torch.cat(e.clip_hist)
        res["loss_first_last"] = [round(float(loss[0]), 5), round(float(loss[-1]), 5)]
        res["loss_trajectory_every10"] = [round(float(x), 5) for x in loss[::10]]
        res["nonfinite_loss_steps"] = int((~torch.isfinite(loss)).sum())
        res["zero_clip_scale_steps"] = int((clip <= 0).sum())       # guard_nonfinite zeroes clip_scale on NaN/Inf grads
        res["t_end_hist"] = t_ends[:20]
        res["mem_rounds"] = e.mem_rounds
        res["mem_rounds_exactly_tied"] = sum(int(m["tied"]) for m in e.mem_rounds)
        res["mem_rounds_effectively_tied_range_lt_1e-4"] = sum(int(m["effectively_tied_range_lt_1e-4"]) for m in e.mem_rounds)
        ng = [int(m["net_growth_bytes"]) for m in e.mem_rounds]
        res["mem_net_growth_bytes"] = ng
        res["mem_net_growth_after_round1_all_zero"] = bool(len(ng) > 1 and all(x == 0 for x in ng[1:]))
        res["mem_alloc_before_siblings"] = [int(m["mem_alloc_before_siblings"]) for m in e.mem_rounds]
        res["hook_used"] = bool(e.hook_state.buckets_accumulated > 0 and not e.hook_state.fallback_required)
        res["hook_buckets"] = int(e.hook_state.buckets_accumulated)
        res["verify_after"] = _verify(e.h.base.student)
        res["staging_after"] = _staging(e.h.base.optimizer)
        state = e.collect_state()
        res["n_state_tensors"] = len(state)
        nonfin_state = [n for n, t in state.items() if t.is_floating_point() and not bool(torch.isfinite(t).all())]
        res["nonfinite_state_tensors"] = nonfin_state[:12]
        res["n_nonfinite_state_tensors"] = len(nonfin_state)
        if ws > 1:
            res["cross_rank"] = E.compare_across_ranks(state)
        e.close()
    return res


def dataclasses_asdict(x: Any) -> dict[str, Any]:
    import dataclasses
    return dataclasses.asdict(x)


class _PG:
    def __enter__(self) -> "_PG":
        import torch.distributed as dist
        self.own = False
        if not dist.is_initialized():
            s_ = socket.socket()
            s_.bind(("127.0.0.1", 0))
            os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(s_.getsockname()[1])
            s_.close()
            dist.init_process_group("nccl", rank=0, world_size=1)
            self.own = True
        return self

    def __exit__(self, *exc: Any) -> None:
        import torch.distributed as dist
        if self.own:
            dist.destroy_process_group()


def pilot(a: argparse.Namespace) -> dict[str, Any]:
    _need_cuda()
    dev = torch.device("cuda", torch.cuda.current_device())
    with _PG():
        r = run_e2e(a, 0, 1, dev)
    print("G15_PILOT " + json.dumps(r, default=str))
    return r


def ddp2node(a: argparse.Namespace) -> dict[str, Any]:
    import torch.distributed as dist
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lr)
    dev = torch.device("cuda", lr)
    r = run_e2e(a, rank, ws, dev)
    dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, r)
    dist.destroy_process_group()
    if rank == 0:
        print("G15_2NODE " + json.dumps(gathered, default=str))
    return {"ranks": gathered}


# ---------------------------------------------------------------------------------------------------------------
# Streaming gate
# ---------------------------------------------------------------------------------------------------------------


def precast_mem_exact(S: int = 384, k_mem: int = 8, n: int = 121) -> dict[str, Any]:
    """Pre-cast graphed Mem streamer vs the eager Mem streamer on the ORIGINAL FP32 weights (same controller)."""
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
    dev = torch.device("cuda")
    with p7.tf32_enabled():
        model, frames, pm = E.build_stream_inputs(S, n, dev)
        st_f, info, ctrl, _fast = E.make_fast_mem_streamer(model, frames, pm, k_mem=k_mem, decision_every=1)
        a = E._run_stream(st_f, frames, pm, n)
        cfg = p7.Phase7StreamConfig(k_mem=k_mem, kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True, cuda_graph=False)
        st_e = G.MemControlledStreamer(model, cfg, ctrl, G.MemControlConfig(decision_every=1, default_mode="sliding"))
        b = E._run_stream(st_e, frames, pm, n)
        graph = bool(st_f.graph_active)
        st_f.close()
        st_e.close()
    return {"img": S, "k_mem": k_mem, "frames": n, "precast_params": int(info["precast_params"]), "graph": graph,
            "max_abs_diff_vs_eager_fp32_weights": float((a["mask_logits"] - b["mask_logits"]).abs().max()),
            "actions_identical": bool(torch.equal(a["actions"], b["actions"]))}


def stream(a: argparse.Namespace) -> dict[str, Any]:
    _need_cuda()
    out: dict[str, Any] = {}
    gates = {384: 208.0, 512: 166.0}
    out["precast_exact"] = r = precast_mem_exact(384, 8)
    print("precast_exact", r, flush=True)
    # (sliding, every tick) = controller on every tick; (policy, every 2nd tick) = the Part-1 training configuration
    for mode, de in (("sliding", 1), ("policy", 2)):
        for S in (384, 512):
            for k in (8, 16):
                r = E.stream_gate(S, k, n_frames=int(a.frames), decision_every=de, default_mode=mode, reps=3)
                r["fps_gate"] = gates[S]
                r["fps_gate_pass"] = bool(r["fps_wall"] >= gates[S])
                out[f"stream_{S}_k{k}_{mode}_de{de}"] = r
                print(f"stream {S} k{k} {mode} de{de}", {kk: v for kk, v in r.items() if kk != "mem_log"}, flush=True)
    out["causal_no_leak"] = r = E.causal_no_leak(384, 8)
    print("causal", r, flush=True)
    out["sibling_isolation_G8"] = r = E.sibling_isolation(384, 8, G_=8)
    print("siblings", r, flush=True)
    # the Part-1 training configuration (policy default mode, decision every 2nd tick, horizon 8)
    out["sibling_isolation_G8_train_cfg"] = r = E.sibling_isolation(384, 8, G_=8, horizon=8, decision_every=2,
                                                                    default_mode="policy")
    print("siblings_train_cfg", r, flush=True)
    fails = []
    for k, v in out.items():
        if k.startswith("stream_"):
            if not (v["cuda_graph"] and v["allocated_drift_bytes"] == 0 and v["reserved_drift_bytes"] == 0 and v["nonfinite"] == 0):
                fails.append((k, "drift/graph/nonfinite"))
            if v["k_mem"] == 8 and not v["fps_gate_pass"]:
                fails.append((k, "fps"))
    pe = out["precast_exact"]
    if not (pe["max_abs_diff_vs_eager_fp32_weights"] == 0.0 and pe["actions_identical"] and pe["graph"]):
        fails.append(("precast_exact", pe))
    c = out["causal_no_leak"]
    if not (c["max_abs_leak_t_le_t0"] == 0.0 and c["actions_identical_t_le_t0"] and c["max_abs_change_after_t0"] > 0):
        fails.append(("causal", c))
    for key in ("sibling_isolation_G8", "sibling_isolation_G8_train_cfg"):
        s = out[key]
        if not (s["repeat_bit_identical"] and s["alone_reverse_order_bit_identical"] and s["continuation_after_group_bit_identical"]
                and s["distinct_action_sequences"] > 1):
            fails.append((key, s))
        if s["net_growth_bytes_two_groups"] != 0:
            fails.append((key, "net_growth"))
    out["fails"] = fails
    print("STREAM_FAILS", fails)
    return out


# ---------------------------------------------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------------------------------------------


def _run_cpu(out_json: str | None) -> int:
    names = [n for n in globals() if n.startswith("test_cpu_") and callable(globals()[n])]
    results, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except _Skip as e_:
            st = f"skip: {e_}"
        except BaseException:  # noqa: BLE001
            st = "FAIL"
            fails += 1
            traceback.print_exc()
        results[n] = {"status": st, "sec": round(time.perf_counter() - t0, 3)}
        print(f"{st:6s} {results[n]['sec']:8.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        _write(out_json, "cpu", {"results": results, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    files = [Path(E.__file__).resolve(), Path(__file__).resolve()]
    rec = {**rec, "device": torch.cuda.get_device_name(0) if HAS_CUDA else "cpu", "torch": torch.__version__,
           "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "pilot", "stream", "ddp2node"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--det", type=int, default=1)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--img", type=int, default=384)
    ap.add_argument("--mbs", type=int, default=4)
    ap.add_argument("--ep-mbs", type=int, default=2)
    ap.add_argument("--mem-every", type=int, default=10)
    ap.add_argument("--mem-k", type=int, default=8)
    ap.add_argument("--frames", type=int, default=1100)
    ap.add_argument("--student-stack", type=str, default="nvfp4")
    ap.add_argument("--key", type=str, default="")
    a = ap.parse_args()
    if a.mode == "cpu":
        sys.exit(_run_cpu(a.json))
    if a.mode == "pilot":
        r = pilot(a)
        if a.json:
            _write(a.json, a.key or f"pilot_det{a.det}", {"result": r})
        sys.exit(0)
    if a.mode == "stream":
        r = stream(a)
        if a.json:
            _write(a.json, a.key or "stream", {"result": r})
        sys.exit(1 if r["fails"] else 0)
    r = ddp2node(a)
    if a.json and int(os.environ.get("RANK", "0")) == 0:
        _write(a.json, a.key or f"ddp2node_det{int(a.det)}", {"result": r})
    sys.exit(0)
