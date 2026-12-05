#!/usr/bin/env python3
"""Task G17-B: Phase-9 128M SPRINT-VOS v2 + QM-K2 (16 queries = 8 FG + 8 BG, K_mem=16) bounded-state student audit,
fixes and verification.

Fixes (in the audited modules, see the test file for the adversarial regressions):
  * `alf_and_query_mask_dropin._pool_qm_targets`: explicit bool void mask (non-finite / `> 1.5` / `< -0.5` targets,
    non-finite or `> 0.5` ignore entries -- `NaN > 0.5` used to be False) built BEFORE any arithmetic and max-pooled;
    correctness no longer relies on NaN surviving `clamp` / pooling under inductor. `_qm_iso_terms`: negative sample
    weights clamp to 0. `_seed_queries_from_prompt`: `< -0.5` prompt pixels are void. `_state_update` (convex):
    non-finite candidate / gate elements keep the previous state element (bit-identical for finite values).
  * `looped_moe_128m.compute_qm_coarse_mask_loss` (legacy contract): `where` isolation (no `NaN * 0`), NaN-safe masks,
    all-void lanes excluded from the per-sample mean, weights clamped; clean inputs bit-identical.
  * `phase7_128m_online_distill`: `phase7_kd_terms_masked` = `phase7_kd_terms_masked_parts` (compilable local
    numerators / denominators with void pixels, lane weights and non-finite isolation) + `phase7_kd_global_denoms`
    (ONE detached all_reduce under DDP) + `phase7_kd_finalize`; `sanitize_void_masks` (NaN-safe canonical masks,
    target-derived void pixels); the harness takes the masked path whenever ANY mask is given (the mask-free
    zero-sync path is untouched, bit-identical). `g12_phase9_e2e_kd_dagger_polish` uses the same helpers.

Verification entrypoints (`run_mode`): `gpu_kd` (8x8x512 KD harness step time / VRAM / graph breaks / finiteness),
`ptxas` (spill / barrier / atomics audit of the inductor kernels that run compiled), `stream` (g17-stream's gates),
`ddp2node` (live 2-node DDP with uneven valid lanes: global denominators + cross-rank bitwise parity).
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import shutil
import socket
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3
from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

KD_AUDIT_TRITON_DIR = Path(os.environ.get("G17_KD_AUDIT_TRITON_DIR", "/home/catid/gb300_runs/alf_128m/cache/triton_g17_kd_audit"))


# =============================================================================
# CPU helpers
# =============================================================================


def kd_inputs(B: int = 2, T: int = 4, S: int = 32, Hp: int = 4, D: int = 16, seed: int = 0, dtype: torch.dtype = torch.float32):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=dtype)  # noqa: E731
    return (r(B, T, 1, S, S) * 2, r(B, T, 1, S, S) * 2, r(B, T, 1), r(B, T, 1), r(B, T, 1, S // 4, S // 4),
            r(B, T, 1, S // 4, S // 4), r(B, T, Hp, Hp, D), r(B, T, Hp, Hp, D))


def _ddp_worker(rank: int, ws: int, port: int, out_dir: str) -> None:
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    torch.manual_seed(0)
    data = torch.load(os.path.join(out_dir, "data.pt"))
    sl = slice(rank * data["B_per"], (rank + 1) * data["B_per"])
    res: dict[str, Any] = {}
    # QM isolated aux loss (DDP-global denominators inside compute_qm_mask_loss_isolated)
    # Each rank's per-sample logits are "its" activations; DDP divides every gradient by world_size, so the global
    # loss gradient w.r.t. rank r's slice is (local grad of rank r) / ws.  The global loss is sum_r loss_r / ws.
    for sync in (True, False):
        lg = data["qm_lg"][sl].clone().requires_grad_(True)
        loss = g3.compute_qm_mask_loss_isolated(lg, data["qm_tgt"][sl], ignore_pixel_mask=data["qm_ign"][sl],
                                                valid_frame_mask=data["qm_vf"][sl], sample_weights=data["qm_sw"][sl],
                                                sync_ddp_denoms=sync, compiled=False)
        loss.backward()
        g = lg.grad.detach().clone() / ws                                 # DDP gradient averaging
        lt = loss.detach().clone()
        dist.all_reduce(lt)
        res[f"qm_sync{int(sync)}"] = (lt / ws, g)
        if sync:
            _, _, den = g3._qm_iso_terms(lg.detach(), data["qm_tgt"][sl], data["qm_ign"][sl], data["qm_vf"][sl], data["qm_sw"][sl])
            res["qm_local_den"] = den
    # masked KD terms (DDP-global denominators in phase7_kd_terms_masked)
    for sync in (True, False):
        xs = [x[sl].clone().requires_grad_(i in (0, 2, 4, 6)) for i, x in enumerate(data["kd"])]
        s, _ = p7.phase7_kd_terms_masked(*xs, data["kd_w"], data["kd_fv"][sl], data["kd_ign"][sl], data["kd_sw"][sl],
                                         sync_ddp_denoms=sync)
        s.backward()
        gs = [xs[i].grad.detach().clone() / ws for i in (0, 2, 4, 6)]
        lt = s.detach().clone()
        dist.all_reduce(lt)
        res[f"kd_sync{int(sync)}"] = (lt / ws, gs)
        if sync:
            _, dens = p7.phase7_kd_terms_masked_parts(*[x.detach() for x in xs], data["kd_w"], data["kd_fv"][sl],
                                                      data["kd_ign"][sl], data["kd_sw"][sl])
            res["kd_local_den"] = dens
    torch.save(res, os.path.join(out_dir, f"rank{rank}.pt"))
    dist.barrier()
    dist.destroy_process_group()


def ddp_denominator_exactness_cpu(world_size: int = 2) -> dict[str, Any]:
    """2-process gloo DDP on CPU: per-rank losses with DDP-global denominators + DDP gradient averaging must equal
    ONE rank holding the concatenated batch (uneven valid lanes / frames / pixels / weights across the ranks)."""
    import tempfile

    import torch.multiprocessing as mp

    B_per = 2
    B = B_per * world_size
    g = torch.Generator().manual_seed(11)
    T, Hp, Wp, s = 3, 4, 5, 8
    qm_lg = torch.randn(B, T, 1, Hp, Wp, generator=g) * 2
    qm_tgt = (torch.rand(B, T, 1, Hp * s, Wp * s, generator=g) > 0.6).float()
    qm_ign = (torch.rand(B, T, Hp * s, Wp * s, generator=g) > 0.997).float()   # ~18% of 8x8 coarse cells void
    qm_ign[0, 0, :8, :8] = 1.0                                                 # rank 0: one guaranteed void cell
    qm_ign[0, 1, 2, 2] = float("nan")                                          # NaN ignore entry -> void cell
    qm_vf = torch.ones(B, T)
    qm_vf[B_per:, 1:] = 0.0                                   # rank 1: most frames void (uneven)
    qm_vf[B_per + 1, 0] = float("nan")
    qm_sw = torch.tensor([1.0, 0.7] + [2.0, -1.0] * (world_size - 1))[:B]
    kd = list(kd_inputs(B=B, T=4, S=32, Hp=4, D=16, seed=3))
    kd_w = torch.tensor([0.5, 0.1, 0.1, 0.25, 0.5])
    kd_fv = torch.ones(B, 4)
    kd_fv[B_per:, 2:] = 0.0
    kd_ign = torch.zeros(B, 4, 32, 32)
    kd_ign[0, 0, :16, :16] = 1.0
    kd_ign[B_per, 1, 3, 3] = float("nan")
    kd_sw = torch.tensor([1.0, 0.5] + [1.5, 0.0] * (world_size - 1))[:B]
    tmp = tempfile.mkdtemp(prefix="g17_ddp_", dir=os.environ.get("TMPDIR") or None)
    torch.save({"B_per": B_per, "qm_lg": qm_lg, "qm_tgt": qm_tgt, "qm_ign": qm_ign, "qm_vf": qm_vf, "qm_sw": qm_sw,
                "kd": kd, "kd_w": kd_w, "kd_fv": kd_fv, "kd_ign": kd_ign, "kd_sw": kd_sw}, os.path.join(tmp, "data.pt"))
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    mp.start_processes(_ddp_worker, args=(world_size, port, tmp), nprocs=world_size, join=True, start_method="spawn")
    r0 = torch.load(os.path.join(tmp, "rank0.pt"))
    r1 = torch.load(os.path.join(tmp, "rank1.pt"))
    # single-rank concatenated reference
    lg = qm_lg.clone().requires_grad_(True)
    l_ref = g3.compute_qm_mask_loss_isolated(lg, qm_tgt, ignore_pixel_mask=qm_ign, valid_frame_mask=qm_vf,
                                             sample_weights=qm_sw, sync_ddp_denoms=False, compiled=False)
    l_ref.backward()
    xs = [x.clone().requires_grad_(i in (0, 2, 4, 6)) for i, x in enumerate(kd)]
    s_ref, _ = p7.phase7_kd_terms_masked(*xs, kd_w, kd_fv, kd_ign, kd_sw, sync_ddp_denoms=False)
    s_ref.backward()

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))

    qm_l, kd_l = r0["qm_sync1"][0], r0["kd_sync1"][0]
    qm_g = torch.cat([r0["qm_sync1"][1], r1["qm_sync1"][1]], 0)
    kd_g = [torch.cat([a, b], 0) for a, b in zip(r0["kd_sync1"][1], r1["kd_sync1"][1])]
    qm_g0 = torch.cat([r0["qm_sync0"][1], r1["qm_sync0"][1]], 0)
    kd_g0 = [torch.cat([a, b], 0) for a, b in zip(r0["kd_sync0"][1], r1["kd_sync0"][1])]
    l_ref, s_ref = l_ref.detach(), s_ref.detach()
    out = {
        "world_size": world_size,
        "qm": {"loss_ref": float(l_ref), "loss_rel_diff": abs(float(qm_l) - float(l_ref)) / abs(float(l_ref)),
               "max_rel_grad_diff": rel(qm_g, lg.grad)},
        "kd": {"loss_ref": float(s_ref), "loss_rel_diff": abs(float(kd_l) - float(s_ref)) / abs(float(s_ref)),
               "max_rel_grad_diff": max(rel(a, xs[i].grad) for a, i in zip(kd_g, (0, 2, 4, 6)))},
        "local_denoms_differ": bool(not torch.equal(r0["kd_local_den"], r1["kd_local_den"])
                                    and not torch.equal(r0["qm_local_den"], r1["qm_local_den"])),
        "qm_local_den": [r0["qm_local_den"].tolist(), r1["qm_local_den"].tolist()],
        "kd_local_den": [r0["kd_local_den"].tolist(), r1["kd_local_den"].tolist()],
        "kd_local_mean_bias_rel": max(rel(a, xs[i].grad) for a, i in zip(kd_g0, (0, 2, 4, 6))),
        "qm_local_mean_bias_rel": rel(qm_g0, lg.grad),
        "ranks_identical_loss": bool(torch.equal(r0["kd_sync1"][0], r1["kd_sync1"][0])
                                     and torch.equal(r0["qm_sync1"][0], r1["qm_sync1"][0])),
    }
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def convex_carry_audit_cpu(seed: int = 0) -> dict[str, Any]:
    """`G3QueryMaskRefinerLoop._state_update` (carry="convex"): FP64 gradcheck, FP32 vs FP64 parity, non-finite
    guard, inference_mode safety, 1,000-step per-element / L2 envelope under normal / huge / zero / alternating
    candidates, and the `carry="convex"` default of `patch_walnut_h4k4_query_mask_k2`."""
    torch.manual_seed(seed)
    cfg = g3.make_walnut_h4k4_qm_k2_config()
    r64 = g3.G3QueryMaskRefinerLoop(64, cfg).double()
    r64.carry_mode = "convex"
    with torch.no_grad():
        for _n, prm in r64.named_parameters():
            if bool((prm == 0).all()):
                prm.normal_(0.0, 0.1)
        r64.state_norm_new.weight.normal_(1.0, 0.2)
    Q, D = int(r64.num_queries), int(r64.d_q)
    qp = torch.randn(2, Q, D, dtype=torch.float64, requires_grad=True)
    qc = (torch.randn(2, Q, D, dtype=torch.float64) * 3).requires_grad_(True)
    gc = bool(torch.autograd.gradcheck(lambda a, b: r64._state_update(a, b), (qp, qc), eps=1e-6, atol=1e-6, rtol=1e-5))
    r32 = g3.G3QueryMaskRefinerLoop(64, cfg)
    r32.load_state_dict({k: v.float() for k, v in r64.state_dict().items()})
    r32.carry_mode = "convex"
    qp32, qc32 = qp.detach().float().requires_grad_(True), qc.detach().float().requires_grad_(True)
    o32 = r32._state_update(qp32, qc32)
    o64 = r64._state_update(qp, qc)
    go = torch.randn_like(o64)
    o32.backward(go.float())
    g64 = torch.autograd.grad(o64, (qp, qc), go)
    rel = max(float((o32.double() - o64).abs().max() / o64.abs().max()),
              float((qp32.grad.double() - g64[0]).abs().max() / g64[0].abs().max()),
              float((qc32.grad.double() - g64[1]).abs().max() / g64[1].abs().max()))
    # non-finite candidate: state stays finite (keeps the previous element), finite inputs unaffected
    with torch.no_grad():
        q_prev = torch.randn(2, Q, D)
        bad = torch.randn(2, Q, D)
        bad[0, 0, 0] = float("inf")
        bad[1, 3, 5] = float("nan")
        out = r32._state_update(q_prev, bad)
        guard_ok = bool(torch.isfinite(out).all() and torch.equal(out[0, 0], q_prev[0, 0]) and torch.equal(out[1, 3], q_prev[1, 3]))
        ref_ok = torch.equal(r32._state_update(q_prev, bad.nan_to_num(0.0, 0.0, 0.0))[0, 1:], out[0, 1:])
        guard_ok = guard_ok and bool(ref_ok)
        with torch.inference_mode():
            o_inf = r32._state_update(q_prev, bad.nan_to_num(0.0, 0.0, 0.0))
        inf_ok = bool(torch.equal(o_inf, r32._state_update(q_prev, bad.nan_to_num(0.0, 0.0, 0.0))))
        # envelope over 1,000 steps for 4 candidate regimes (FP32 and BF16 state)
        w = r32.state_norm_new.weight.detach().float().abs()
        viol, maxratio = 0, 0.0
        for dt in (torch.float32, torch.bfloat16):
            for regime in ("normal", "huge", "zero", "alternating"):
                q0 = (torch.randn(1, Q, D) * 2).to(dt)
                q = q0
                b_el = torch.maximum(q0.float().abs(), math.sqrt(D) * w.view(1, 1, D))
                b_l2 = torch.maximum(q0.float().norm(dim=-1), torch.full((1, Q), math.sqrt(D) * float(w.max())))
                tol = (1.0 + 2.0 ** -7) if dt == torch.bfloat16 else (1.0 + 1e-6)
                g_ = torch.Generator().manual_seed(7)
                for t in range(1000):
                    if regime == "normal":
                        c = torch.randn(1, Q, D, generator=g_)
                    elif regime == "huge":
                        c = torch.randn(1, Q, D, generator=g_) * 1e18
                    elif regime == "zero":
                        c = torch.zeros(1, Q, D)
                    else:
                        c = torch.randn(1, Q, D, generator=g_) * (1e18 if t % 2 else 1e-18)
                    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dt == torch.bfloat16):
                        q = r32._state_update(q, c.to(dt))
                    qf = q.float()
                    viol += int((qf.abs() > b_el * tol).sum()) + int((qf.norm(dim=-1) > b_l2 * tol).sum())
                    viol += int((~torch.isfinite(qf)).sum())
                    maxratio = max(maxratio, float((qf.abs() / b_el).max()))
    default = inspect.signature(g3.patch_walnut_h4k4_query_mask_k2).parameters["carry"].default
    return {"gradcheck_fp64": gc, "fp32_vs_fp64_max_rel": rel, "finite_guard_ok": guard_ok, "inference_mode_ok": inf_ok,
            "bound_violations": viol, "max_elem_ratio_to_bound": round(maxratio, 6), "default_carry": default,
            "D_q_unit": D, "num_queries": Q, "n_fg": int(r64.n_fg), "cfg_d_q": int(cfg.d_q)}


# =============================================================================
# GPU: KD harness gate
# =============================================================================


def _build_kd_harness(S: int, dev: torch.device, *, student_stack: str = "nvfp4") -> Any:
    torch.manual_seed(0)
    te = p7.build_phase7_teacher_400m_h4k4(dev, img_size=S, t_len=8)
    stu = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True, sm103_stack=student_stack)
    raw = p7._raw_corr(stu)
    qm = raw.qm_refiner
    info = {"qm_num_queries": int(qm.num_queries), "qm_n_fg": int(qm.n_fg), "qm_n_bg": int(qm.n_bg),
            "qm_carry_mode": str(getattr(qm, "carry_mode", "?"))}
    h = p7.build_phase7_distill_harness(stu, te, device=dev, ddp=True)
    return h, info


def _kd_batch(S: int, B: int, dev: torch.device, seed: int, *, masks: bool, rank: int = 0, uneven: bool = False) -> dict[str, Any]:
    g = torch.Generator(device=dev).manual_seed(seed)
    frames = torch.rand(B, 8, 3, S, S, device=dev, generator=g)
    pm = torch.zeros(B, 1, S, S, device=dev)
    pm[:, :, S // 4: S // 2, S // 4: S // 2] = 1.0
    tg = (torch.rand(B, 8, 1, S, S, device=dev, generator=g) > 0.7).float()
    out: dict[str, Any] = {"frames": frames, "prompt_mask": pm, "targets": tg}
    if masks:
        ign = (torch.rand(B, 8, S, S, device=dev, generator=g) > 0.995).float()
        vf = torch.ones(B, 8, device=dev)
        sw = torch.ones(B, device=dev)
        if uneven and rank == 1:                       # rank 1: half its frames void, a NaN-ignore patch, weights
            vf[:, 4:] = 0.0
            ign[0, 1, :32, :32] = float("nan")
            sw[-1] = 0.5
        elif uneven:
            vf[0, 7] = 0.0
        else:
            vf[0, 5:] = 0.0
        tg = torch.where(ign > 0.5, torch.full_like(tg, 255.0).squeeze(2), tg.squeeze(2)).unsqueeze(2)
        out.update(targets=tg, ignore_pixel_mask=ign, valid_frame_mask=vf, sample_weights=sw)
    return out


def gpu_kd(a: Any) -> dict[str, Any]:
    from torch._dynamo.utils import counters

    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    S, B = int(a.img), int(a.mbs)
    if os.environ.get("G17_QM_SPILL_FREE", "0") == "1":     # opt-in QM-region inductor options (see alf module)
        g3.QM_INDUCTOR_OPTIONS.clear()
        g3.QM_INDUCTOR_OPTIONS.update(g3.QM_INDUCTOR_OPTIONS_SPILL_FREE)
    res: dict[str, Any] = {"img": S, "mbs": B, "T": 8, "student_stack": "nvfp4",
                           "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", ""),
                           "qm_inductor_options": dict(g3.QM_INDUCTOR_OPTIONS)}
    with p7.tf32_enabled():
        h, info = _build_kd_harness(S, dev)
        res.update(info)
        arms = [x for x in os.environ.get("G17_KD_ARMS", "unmasked,masked").split(",") if x]
        for arm, masks in (("unmasked", False), ("masked", True)):
            if arm not in arms:
                continue
            bat = _kd_batch(S, B, dev, 1, masks=masks)
            kw = {k: v for k, v in bat.items() if k in ("ignore_pixel_mask", "valid_frame_mask", "sample_weights")}
            gb0 = int(sum(counters["graph_break"].values()))
            for _ in range(int(a.warmup)):
                h.step(bat["frames"], bat["prompt_mask"], bat["targets"], **kw)
            torch.cuda.synchronize()
            gb_warm = int(sum(counters["graph_break"].values())) - gb0
            torch.cuda.reset_peak_memory_stats(dev)
            # timing methodology == the 209.7 ms reference (`test_phase7 bench_distill`): back-to-back `h.step`,
            # per-step CUDA events, ONE sync at the end (no per-step host sync bubbles)
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(int(a.steps))]
            logs = []
            for e0, e1 in ev:
                e0.record()
                logs.append(h.step(bat["frames"], bat["prompt_mask"], bat["targets"], **kw))
                e1.record()
            torch.cuda.synchronize()
            ts = [e0.elapsed_time(e1) for e0, e1 in ev]
            losses = torch.stack([lg["loss"].detach().float() for lg in logs]).tolist()
            clips = torch.stack([torch.as_tensor(lg.get("clip_scale", torch.ones((), device=dev))).float() for lg in logs]).tolist()
            clip0 = sum(int(c <= 0.0) for c in clips)
            # explicit finiteness of every grad on one more backward
            h.forward_backward(bat["frames"], bat["prompt_mask"], bat["targets"], **kw)
            nonfin = int(sum(int((~torch.isfinite(p.grad)).sum()) for p in h._params() if p.grad is not None))
            h.optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            st = sorted(ts)
            res[arm] = {"step_ms_median": round(st[len(st) // 2], 2), "step_ms_p95": round(st[min(len(st) - 1, int(0.95 * len(st)))], 2),
                        "step_ms_min": round(st[0], 2), "n": len(st), "peak_vram_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
                        "graph_breaks_warmup": gb_warm, "graph_breaks_timed": int(sum(counters["graph_break"].values())) - gb0 - gb_warm,
                        "nonfinite_grad_elems": nonfin, "zero_clip_scale_steps": clip0,
                        "loss_first_last": [round(losses[0], 5), round(losses[-1], 5)],
                        "nonfinite_loss_steps": sum(int(not math.isfinite(x)) for x in losses)}
            print(arm, res[arm], flush=True)
    fails = []
    for arm in ("unmasked", "masked"):
        if arm not in res:
            continue
        r = res[arm]
        if r["graph_breaks_warmup"] or r["graph_breaks_timed"] or r["nonfinite_grad_elems"] or r["nonfinite_loss_steps"] or r["zero_clip_scale_steps"]:
            fails.append((arm, "graph breaks / non-finite"))
    res["step_ms_target"] = 209.7
    if "unmasked" in res:
        res["target_met_unmasked"] = bool(res["unmasked"]["step_ms_median"] <= 209.7)
    # selected-launcher list lives next to THIS process's triton cache (the ptxas audit pairs it with that cache)
    res["selected_launchers"] = _dump_selected_launchers(_selected_json(Path(os.environ.get("TRITON_CACHE_DIR", str(KD_AUDIT_TRITON_DIR)))))
    res["fails"] = fails
    return res


def _selected_json(triton_dir: Path) -> Path:
    return Path(str(triton_dir).rstrip("/") + "_selected.json")


def _dump_selected_launchers(out: Path) -> int:
    """Record the autotuner-SELECTED launcher (triton cache key) of every inductor kernel loaded in this process, so
    the offline ptxas audit gates exactly the kernels that run (rejected autotune candidates, which inductor already
    skipped for > 16 B spills, stay in the cache but are report-only)."""
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    mods = list(PyCodeCache.modules) + list(getattr(PyCodeCache, "modules_no_attr", {}).values())
    rows, seen = [], set()
    for mod in mods:
        for name, v in vars(mod).items():
            if not isinstance(v, CachingAutotuner):
                continue
            for lch in getattr(v, "launchers", []) or []:
                key = (name, getattr(lch, "cache_hash", None))
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"kernel": getattr(getattr(v, "fn", None), "__name__", name), "attr": name,
                             "cache_hash": getattr(lch, "cache_hash", None), "config": str(getattr(lch, "config", "")),
                             "n_regs": getattr(lch, "n_regs", None), "n_spills": getattr(lch, "n_spills", None),
                             "module": getattr(mod, "__file__", "")})
    out.write_text(json.dumps(rows, indent=1))
    return len(rows)


# =============================================================================
# CPU: PTX audit of the kernels compiled by the gpu_kd run
# =============================================================================


def _assert_path_only(ptx: str, findings: list[Any]) -> bool:
    """Every divergent-barrier finding branches into a block that calls `__assertfail` / `trap` (inductor's
    indirect-indexing bounds check): threads diverge only on an out-of-bounds index, which traps."""
    lines = ptx.splitlines()
    labels = {ln.split("//")[0].strip()[:-1]: i for i, ln in enumerate(lines) if re.match(r"^\$L__\w+:$", ln.split("//")[0].strip())}
    for idx, body, _bars in findings:
        m = re.search(r"bra(?:\.uni)?\s+(\$L__\w+);", body)
        if not m or m.group(1) not in labels:
            return False
        j = labels[m.group(1)]
        lo, hi = (idx, j) if j > idx else (j, idx)
        seg = "\n".join(lines[lo: min(len(lines), hi + 40)])
        if "__assertfail" not in seg and "trap;" not in seg:
            return False
    return True


def ptxas_audit() -> dict[str, Any]:
    import glob
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    ptxs = sorted(glob.glob(str(KD_AUDIT_TRITON_DIR / "**" / "*.ptx"), recursive=True))
    tmp = KD_AUDIT_TRITON_DIR.parent / "tmp_g17_ptxas"
    tmp.mkdir(parents=True, exist_ok=True)

    def one(p: str) -> dict[str, Any]:
        txt = Path(p).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        st = {tag: ptxas_stats(p, flag_sets=(f,), arch="sm_103a", tmp_dir=str(tmp))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        finds = scan(txt)
        meta = Path(p).with_suffix(".json")
        smem = json.loads(meta.read_text()).get("shared", 0) if meta.exists() else 0
        return {"file": Path(p).name, "kernel": name, "inductor": name.startswith("triton_"),
                "o3": list(st["O3"]), "ra2": list(st["RA2_lineinfo"]),
                "spill": max(max(v[1:]) for v in st.values()), "regs": max(v[0] for v in st.values()),
                "barrier_findings": len(finds), "assert_path_only": _assert_path_only(txt, finds) if finds else True,
                "atomics": len(re.findall(r"^\s*(@!?%p\d+\s+)?(atom|red)\.", txt, flags=re.M)), "smem": smem}

    with ThreadPoolExecutor(24) as ex:
        rows = list(ex.map(one, ptxs))
    by_path = {p: r for p, r in zip(ptxs, rows)}
    # autotuner-selected inductor launchers recorded by `gpu_kd` (the kernels that actually run): GATED
    sel_rows, missing = [], []
    sel_json = _selected_json(KD_AUDIT_TRITON_DIR)
    sel = json.loads(sel_json.read_text()) if sel_json.exists() else []
    for s_ in sel:
        # one compiled kernel per triton cache-key dir (file names of long kernel names are truncated by triton)
        cands = sorted(glob.glob(str(KD_AUDIT_TRITON_DIR / str(s_["cache_hash"]) / "*.ptx")))
        p = cands[0] if len(cands) == 1 else str(KD_AUDIT_TRITON_DIR / str(s_["cache_hash"]) / f"{s_['kernel']}.ptx")
        if p in by_path:
            sel_rows.append(by_path[p])
        else:
            missing.append(s_["kernel"])
    ind = [r for r in rows if r["inductor"]]
    hand = [r for r in rows if not r["inductor"]]
    cand_spill = [r for r in ind if r["spill"]]
    sel_o3 = [r for r in sel_rows if max(r["o3"][1:])]
    sel_ra2 = [r for r in sel_rows if max(r["ra2"][1:])]
    sel_bar = [r for r in sel_rows if r["barrier_findings"] and not r["assert_path_only"]]
    sel_atom = [r for r in sel_rows if r["atomics"]]
    fails = []
    if not sel:
        fails.append(("no selected-launcher list", str(sel_json)))
    if missing:
        fails.append(("selected PTX missing from cache", len(missing)))
    if sel_o3:
        fails.append(("selected inductor kernels spilling under -O3", len(sel_o3)))
    if sel_ra2:
        fails.append(("selected inductor kernels spilling under -O3 -lineinfo --regAllocOptLevel=2", len(sel_ra2)))
    if sel_bar:
        fails.append(("selected inductor kernels with non-assert divergent barriers", len(sel_bar)))
    slim = lambda r: {"kernel": r["kernel"], "o3": r["o3"], "ra2": r["ra2"], "regs": r["regs"]}  # noqa: E731
    return {"ptx_files": len(rows), "inductor_ptx_incl_rejected_autotune_candidates": len(ind),
            "hand_written_kernels": len(hand), "selected_inductor_launchers": len(sel), "selected_audited": len(sel_rows),
            "selected_spilling_O3": [slim(r) for r in sel_o3], "selected_spilling_RA2": [slim(r) for r in sel_ra2],
            "selected_nonassert_barriers": [r["kernel"] for r in sel_bar],
            "selected_barrier_findings_assert_path_only": sorted({r["kernel"] for r in sel_rows if r["barrier_findings"] and r["assert_path_only"]}),
            "selected_atomics": [(r["kernel"], r["atomics"]) for r in sel_atom][:30],
            "candidates_spilling_report_only": len(cand_spill),
            "hand_written_report_only": [{"kernel": r["kernel"], "o3": r["o3"], "ra2": r["ra2"], "barrier_findings": r["barrier_findings"],
                                          "atomics": r["atomics"]} for r in hand if r["spill"] or r["barrier_findings"] or r["atomics"]][:60],
            "max_regs_selected": max((r["regs"] for r in sel_rows), default=0), "max_smem": max((r["smem"] for r in rows), default=0),
            "fails": fails}


# =============================================================================
# 2-node DDP: uneven valid lanes, global denominators, cross-rank parity
# =============================================================================


def ddp2node(a: Any) -> dict[str, Any]:
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import g15_phase9_128m_e2e_verify as g15
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_det_muon_zclip_sm103 as T13
    from second_opt.vos import ema_clip as ec

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    if int(a.det):
        g15.install_det_stack()
    S, B = int(a.img), int(a.mbs)
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "img": S, "mbs": B,
                           "steps": int(a.steps), "det": bool(int(a.det))}
    rec: list[dict[str, Any]] = []
    orig = p7.phase7_kd_global_denoms

    def spy(dens: torch.Tensor, **kw: Any) -> torch.Tensor:
        out = orig(dens, **kw)
        rec.append({"local": dens.detach().clone(), "eff": out.detach().clone()})
        return out

    p7.phase7_kd_global_denoms = spy
    try:
        with p7.tf32_enabled():
            h, info = _build_kd_harness(S, dev)
            res.update(info)
            for p in h.student.parameters():
                dist.broadcast(p.data, 0)
            zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
            for o in h.optimizer.opts:
                if not ec.attach_clip_scale_to_optimizer(o, zc):
                    raise RuntimeError("attach failed")
            h.zclip = None
            params = h._params()
            st = ec.register_bf16_zclip_comm_hook(h.student, expected_trainable_numel=sum(p.numel() for p in params), prefer_cpp=True)
            st.zclip = zc
            res["hook_state_type"] = type(st).__name__
            bat = _kd_batch(S, B, dev, 1000 + rank, masks=True, rank=rank, uneven=True)
            kw = {k: v for k, v in bat.items() if k in ("ignore_pixel_mask", "valid_frame_mask", "sample_weights")}
            losses, times = [], []
            for _s in range(int(a.steps)):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                st.reset_step()
                lg = h.forward_backward(bat["frames"], bat["prompt_mask"], bat["targets"], **kw)
                zc.clip(params, hook_state=st)
                h.clip_and_step()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
                losses.append(float(lg["loss"]))
            res["hook_used"] = bool(st.buckets_accumulated > 0 and not st.fallback_required)
            res["step_ms_median"] = round(sorted(times[2:])[len(times[2:]) // 2], 2)
            res["loss_first_last"] = [round(losses[0], 5), round(losses[-1], 5)]
            res["nonfinite_loss_steps"] = sum(int(not math.isfinite(x)) for x in losses)
            last = rec[-1]
            res["kd_local_denoms"] = last["local"].tolist()
            res["kd_effective_denoms"] = last["eff"].tolist()
            unit = h.student.module if hasattr(h.student, "module") else h.student
            res["cross_rank"] = g15.compare_across_ranks(T13.collect_state(unit, h.optimizer, zc))
            # global denominators: identical effective denominators on every rank, == mean of the local ones
            eff = last["eff"].clone()
            allv = [torch.zeros_like(eff) for _ in range(ws)]
            dist.all_gather(allv, eff)
            loc = last["local"].clone()
            alll = [torch.zeros_like(loc) for _ in range(ws)]
            dist.all_gather(alll, loc)
            res["effective_denoms_identical_across_ranks"] = all(torch.equal(allv[0], x) for x in allv)
            res["effective_denoms_equal_mean_of_local"] = bool(torch.allclose(allv[0], torch.stack(alll).mean(0), rtol=1e-6))
            res["local_denoms_uneven"] = not all(torch.equal(alll[0], x) for x in alll)
    finally:
        p7.phase7_kd_global_denoms = orig
    dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    dist.destroy_process_group()
    if rank == 0:
        print("G17_2NODE " + json.dumps(gathered, default=str))
    fails = []
    for r in gathered:
        cr = r.get("cross_rank", {})
        if int(a.det) and (not cr.get("same_tensor_set") or any(cr.get("mismatch", {"x": 1}).values())):
            fails.append((r["rank"], "cross-rank mismatch"))
        if cr.get("tensors_with_nan"):
            fails.append((r["rank"], "nan state"))
        for k in ("effective_denoms_identical_across_ranks", "effective_denoms_equal_mean_of_local", "local_denoms_uneven", "hook_used"):
            if not r.get(k):
                fails.append((r["rank"], k))
        if r.get("nonfinite_loss_steps", 1):
            fails.append((r["rank"], "nonfinite loss"))
    return {"ranks": gathered, "fails": fails}


def run_mode(a: Any) -> dict[str, Any]:
    if a.mode == "gpu_kd":
        return gpu_kd(a)
    if a.mode == "ptxas":
        return ptxas_audit()
    if a.mode == "ddp2node":
        return ddp2node(a)
    if a.mode == "stream":
        from gb300_speedup_lab.walnut_h4k4_lab import g17_phase9_128m_stream_gate as SG
        r = SG.run_all(S=int(a.img), k_mem=16)
        r["fails"] = [] if r["summary"]["all_pass"] else [k for k, v in r["summary"].items() if v is False]
        return r
    raise ValueError(a.mode)


__all__ = ["kd_inputs", "ddp_denominator_exactness_cpu", "convex_carry_audit_cpu", "gpu_kd", "ptxas_audit", "ddp2node",
           "run_mode"]
