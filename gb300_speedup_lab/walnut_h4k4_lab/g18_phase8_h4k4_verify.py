#!/usr/bin/env python3
"""Task G18-B: Phase-8 H4-K4 causal endpoint recovery (Exp 8.1) + zero-init predicted-mask MFBank carry (Exp 8.2):
audit / hardening verification of `g11_phase8_causal_recovery_mfbank_carry` on the REAL 400M H4-K4 model.

G18 fixes in `g11_phase8_causal_recovery_mfbank_carry.py` (verified here):
  * `endpoint_recovery_loss`: NaN-safe `ignore_pixel_mask` (`~isfinite | > 0.5`), negative / void targets
    (`~isfinite | > 1.5 | < -0.5`), NaN `frame_void` = void, new `sample_weights` (non-finite / negative -> 0, weight
    numerators AND denominators; `None` = the G11 path bit-identical), per-object ignore maps, and the DDP-global
    denominators floored BEFORE `/ world_size` (`max(D_global, floor) / ws`: exact also for `0 < D_global < ws`);
    `parts["den"]` = local raw denominators, `parts["den_eff"]` = effective ones.
  * `DAggerMaskMixer` / rollout carry validity / `gt_to_stride16`: NaN `frame_void` / NaN ignore entries are void,
    negative GT labels are void (never injected as GT).
  * `MFBankMaskCarry.set_carry` / `clear`: buffers always written under `inference_mode(False)` and re-bound if they
    were ever inference tensors -> an inference-mode rollout never leaks inference tensors into the carry.
  * `RegretReplaySampler`: non-finite regret drops a stale table entry; the uniform half is drawn without replacement
    from the non-void universe minus the batch's hard keys (exact 50/50, no duplicates); key-count check.

Gates (modes; JSON stamped with the sha256 of every touched file):
  cpu       240+ adversarial FP64-reference parity trials of `endpoint_recovery_loss` (values, gradients, 0.0 void
            gradient), 2-process gloo DDP with uneven valid / void endpoints vs the single-rank concatenated batch
            (normal, tiny-D, rank-all-void, global-all-void), RegretReplaySampler audit, inference_mode carry
            safety, NaN-void mixer.
  gpu       REAL 400M H4-K4 (HHAAHHAA, Walnut GMoE semantics, G1 fusions, walnut_fast_stack_v1, regional fullgraph
            compile): Step-0 identity parity (gamma = 0, valid non-zero carry; torch.equal outputs + loss + every
            gradient incl. d/dframes vs the stock bank path), 200-frame 512^2 no-grad causal rollout with carry
            (0 B allocated AND reserved drift over frames 20..200, 0 NaN/Inf, ms/frame, peak VRAM), future-frame causal
            proofs (T=24 @ t_end 12 and the 200-frame clip @ t_end 100), unknown_void isolation, inference_mode
            rollout -> grad endpoint step.
  ptxas     CPU-only spill / barrier / atomics audit of every kernel compiled by the gpu run (fresh Triton cache).
  ddp2node  live 2-node RoCE DDP (Exp 8.1 + 8.2 + RegretReplaySampler + EMA + FusedGPUZClip + G14 det comm hook +
            fast stack) with uneven void endpoints across ranks: 0 bit mismatches over params / opt state / zclip /
            EMA shadows (+ carry params), identical effective denominators, all-void step -> 0 grad.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as P8

HERE = Path(__file__).resolve().parent
TOUCHED = ("g11_phase8_causal_recovery_mfbank_carry.py", "test_g11_phase8_causal_recovery_mfbank_carry.py",
           "g12_phase9_e2e_kd_dagger_polish.py", "g18_phase8_h4k4_verify.py", "test_g18_phase8_h4k4_verify.py")


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (HERE / f).exists()}


# =============================================================================
# CPU 1: independent FP64 reference of the endpoint loss + adversarial parity
# =============================================================================


def ref_endpoint_loss_fp64(lg: torch.Tensor, tg: torch.Tensor, ol: torch.Tensor | None, ign: torch.Tensor | None,
                           fv: torch.Tensor | None, sw: torch.Tensor | None, occ_weight: float,
                           den_override: torch.Tensor | None = None, ws: int = 1) -> torch.Tensor:
    """Row-by-row FP64 reference written from the spec (no shared code with the module).  `lg` / `tg`
    `[B0, 1, K, H, W]`, `ol` `[B0, 1, K]`, `ign` `[B0, 1, H, W]`, `fv` `[B0]`, `sw` `[B0]`."""
    B0, _, K = lg.shape[0], lg.shape[1], lg.shape[2]
    floors = (1e-6, 1e-6, 1e-6)
    num = [lg.new_zeros(()), lg.new_zeros(()), lg.new_zeros(())]
    den = [0.0, 0.0, 0.0]
    for b in range(B0):
        f = float(fv[b]) if fv is not None else 0.0
        frame_void = (not math.isfinite(f)) or f > 0.5
        w = float(sw[b]) if sw is not None else 1.0
        w = w if (math.isfinite(w) and w > 0.0) else 0.0
        for k in range(K):
            x = lg[b, 0, k].reshape(-1).double()
            t = tg[b, 0, k].reshape(-1).double()
            ok = torch.isfinite(t) & (t <= 1.5) & (t >= -0.5)
            if ign is not None:
                ig = ign[b].reshape(-1).double()
                ok = ok & torch.isfinite(ig) & ~(ig > 0.5)
            if frame_void:
                ok = torch.zeros_like(ok)
            idx = torch.nonzero(ok).flatten()
            n = int(idx.numel())
            xs, ts = x[idx], t[idx].clamp(0.0, 1.0)
            if n:
                bce = (torch.clamp(xs, min=0) - xs * ts + torch.log1p(torch.exp(-xs.abs()))).sum()
                p = torch.sigmoid(xs)
                dice = 1.0 - (2.0 * (p * ts).sum() + 1.0) / (p.sum() + ts.sum() + 1.0)
                num[0] = num[0] + w * bce
                num[1] = num[1] + w * dice
                den[0] += w * n
                den[1] += w
                if ol is not None and occ_weight > 0.0:
                    z = ol[b, 0, k].double()
                    y = 1.0 if bool((ts > 0.5).any()) else 0.0
                    num[2] = num[2] + w * (torch.clamp(z, min=0) - z * y + torch.log1p(torch.exp(-z.abs())))
                    den[2] += w
    d = den_override.double().tolist() if den_override is not None else den
    eff = [max(d[i], floors[i]) / float(ws) for i in range(3)]
    return 0.5 * num[0] / eff[0] + 0.5 * num[1] / eff[1] + float(occ_weight) * num[2] / eff[2]


def _adv_case(g: torch.Generator, trial: int) -> dict[str, Any]:
    B0 = 1 + int(torch.randint(0, 4, (1,), generator=g))
    K = 1 + int(torch.randint(0, 2, (1,), generator=g))
    H = 3 + int(torch.randint(0, 8, (1,), generator=g))
    W = 3 + int(torch.randint(0, 8, (1,), generator=g))
    lg = torch.randn(B0, 1, K, H, W, generator=g, dtype=torch.float64) * 3.0
    tg = (torch.rand(B0, 1, K, H, W, generator=g, dtype=torch.float64) > 0.6).double()
    if trial % 3 == 0:
        tg = torch.rand(B0, 1, K, H, W, generator=g, dtype=torch.float64)          # soft labels
    u = torch.rand(B0, 1, K, H, W, generator=g)
    tg = torch.where(u < 0.05, torch.full_like(tg, float("nan")), tg)
    tg = torch.where((u >= 0.05) & (u < 0.08), torch.full_like(tg, 255.0), tg)
    tg = torch.where((u >= 0.08) & (u < 0.10), torch.full_like(tg, -1.0), tg)
    tg = torch.where((u >= 0.10) & (u < 0.11), torch.full_like(tg, float("inf")), tg)
    tg = torch.where((u >= 0.11) & (u < 0.12), torch.full_like(tg, -0.4), tg)   # soft negative in [-0.5, 0): valid
    ign = None
    if trial % 4 != 1:
        ign = (torch.rand(B0, 1, H, W, generator=g) > 0.85).double()
        v = torch.rand(B0, 1, H, W, generator=g)
        ign = torch.where(v < 0.05, torch.full_like(ign, float("nan")), ign)
        ign = torch.where((v >= 0.05) & (v < 0.08), torch.full_like(ign, 0.4), ign)  # 0.4: labelled
    fv = None
    if trial % 5 != 2:
        fv = torch.tensor([[0.0, 1.0, float("nan"), 0.3, float("inf"), -1.0][int(i)]
                           for i in torch.randint(0, 6, (B0,), generator=g).tolist()], dtype=torch.float64)
        if trial % 17 == 0:
            fv = torch.ones(B0, dtype=torch.float64)                           # all-void batch
    sw = None
    if trial % 2 == 0:
        sw = torch.tensor([[1.0, 0.5, 2.0, 0.0, -1.0, float("nan"), float("inf"), 1e-3][int(i)]
                           for i in torch.randint(0, 8, (B0,), generator=g).tolist()], dtype=torch.float64)
    ol = torch.randn(B0, 1, K, generator=g, dtype=torch.float64) * 2.0
    # garbage logits on void cells / rows must never leak
    void_px = ~(torch.isfinite(tg) & (tg <= 1.5) & (tg >= -0.5))
    if ign is not None:
        void_px = void_px | (~torch.isfinite(ign) | (ign > 0.5)).unsqueeze(2)
    if fv is not None:
        fvv = (~torch.isfinite(fv)) | (fv > 0.5)
        void_px = void_px | fvv.view(B0, 1, 1, 1, 1)
        ol = torch.where(fvv.view(B0, 1, 1), torch.full_like(ol, float("nan")), ol)
    lg = torch.where(void_px & (torch.rand(lg.shape, generator=g) < 0.5), torch.full_like(lg, float("nan")), lg)
    return {"lg": lg, "tg": tg, "ol": ol, "ign": ign, "fv": fv, "sw": sw, "void_px": void_px,
            "occ_weight": 0.5 if trial % 7 else 0.0}


def adversarial_parity_cpu(n_trials: int = 240, seed: int = 0) -> dict[str, Any]:
    """Module (FP32 math) vs the independent FP64 reference: value rel <= 2e-5, gradient abs <= 2e-6 x scale,
    finite gradients, EXACTLY 0.0 gradient on every void pixel / void row (also with NaN logits planted there)."""
    g = torch.Generator().manual_seed(seed)
    worst_val, worst_grad, void_grad_max, nonfinite, fails = 0.0, 0.0, 0.0, 0, []
    n_void_px = 0
    for trial in range(n_trials):
        c = _adv_case(g, trial)
        x = c["lg"].clone().requires_grad_(True)
        o = c["ol"].clone().requires_grad_(True)
        loss, _ = P8.endpoint_recovery_loss(x, c["tg"], occ_logits=o, ignore_pixel_mask=c["ign"], frame_void=c["fv"],
                                            sample_weights=c["sw"], occ_weight=c["occ_weight"], sync_ddp=False)
        loss.backward()
        if x.grad is None:
            x.grad = torch.zeros_like(x)
        if o.grad is None:                                  # occ_weight == 0: presence logits unused
            o.grad = torch.zeros_like(o)
        xr = torch.where(c["void_px"], torch.zeros_like(c["lg"]), c["lg"]).clone().requires_grad_(True)
        orr = torch.nan_to_num(c["ol"], nan=0.0).clone().requires_grad_(True)
        lr = ref_endpoint_loss_fp64(xr, c["tg"], orr, c["ign"], c["fv"], c["sw"], c["occ_weight"])
        lr.backward() if lr.requires_grad else None
        gx_ref = xr.grad if xr.grad is not None else torch.zeros_like(xr)
        go_ref = orr.grad if orr.grad is not None else torch.zeros_like(orr)
        fin = bool(torch.isfinite(loss)) and bool(torch.isfinite(x.grad).all()) and bool(torch.isfinite(o.grad).all())
        nonfinite += int(not fin)
        scale = max(1.0, abs(float(lr)))
        dv = abs(float(loss) - float(lr)) / scale
        dg = max(float((x.grad - gx_ref).abs().max()), float((o.grad - go_ref).abs().max()) if o.grad.numel() else 0.0)
        vg = float(x.grad[c["void_px"]].abs().max()) if bool(c["void_px"].any()) else 0.0
        if c["fv"] is not None:
            fvv = (~torch.isfinite(c["fv"])) | (c["fv"] > 0.5)
            if bool(fvv.any()):
                vg = max(vg, float(o.grad[fvv].abs().max()))
        n_void_px += int(c["void_px"].sum())
        worst_val, worst_grad, void_grad_max = max(worst_val, dv), max(worst_grad, dg), max(void_grad_max, vg)
        if not fin or dv > 2e-5 or dg > 2e-6 or vg != 0.0:
            fails.append({"trial": trial, "dv": dv, "dg": dg, "void_grad": vg, "finite": fin})
    # the unweighted single-process path is the G11 path (bit-identical on clean inputs) -- checked vs a verbatim copy
    return {"trials": n_trials, "void_pixels_checked": n_void_px, "max_value_rel_diff": worst_val,
            "max_grad_abs_diff": worst_grad, "void_grad_max_abs": void_grad_max, "nonfinite_trials": nonfinite,
            "fails": fails[:10], "n_fails": len(fails)}


# =============================================================================
# CPU 2: 2-process gloo DDP, uneven valid / void endpoints vs single-rank concat
# =============================================================================


def _ddp_scenarios() -> dict[str, dict[str, Any]]:
    g = torch.Generator().manual_seed(5)
    B, K, H, W = 6, 2, 6, 7
    base = {"lg": torch.randn(B, 1, K, H, W, generator=g) * 2.0,
            "tg": (torch.rand(B, 1, K, H, W, generator=g) > 0.5).float(),
            "ol": torch.randn(B, 1, K, generator=g),
            "ign": (torch.rand(B, 1, H, W, generator=g) > 0.9).float()}
    base["ign"][1, 0, 0, 0] = float("nan")
    base["tg"][2, 0, 1, :2, :2] = 255.0
    sc = {
        "uneven_void": {**base, "fv": torch.tensor([0.0, 0.0, 1.0, 0.0, float("nan"), 1.0]), "sw": None},
        "tiny_D": {**base, "fv": torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
                   "sw": torch.tensor([1e-3, 1.0, 2e-3, 1.0, 1.0, 5e-4])},
        "rank1_all_void": {**base, "fv": torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                           "sw": torch.tensor([1.0, 0.5, float("nan"), 1.0, 1.0, 1.0])},
        "global_all_void": {**base, "fv": torch.ones(6), "sw": None},
    }
    return sc


_DDP_SPLIT = (slice(0, 3), slice(3, 6))   # rank 0: rows 0..2, rank 1: rows 3..5 (uneven valid counts per scenario)


def _gloo_worker(rank: int, ws: int, port: int, out_dir: str) -> None:
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    sl = _DDP_SPLIT[rank]
    res = {}
    for name, c in _ddp_scenarios().items():
        x = c["lg"][sl].clone().requires_grad_(True)
        o = c["ol"][sl].clone().requires_grad_(True)
        loss, parts = P8.endpoint_recovery_loss(x, c["tg"][sl], occ_logits=o, ignore_pixel_mask=c["ign"][sl],
                                                frame_void=c["fv"][sl],
                                                sample_weights=c["sw"][sl] if c["sw"] is not None else None)
        loss.backward()
        lt = loss.detach().clone()
        dist.all_reduce(lt)
        res[name] = {"loss": lt / ws, "gx": x.grad / ws, "go": o.grad / ws, "den": parts["den"], "den_eff": parts["den_eff"]}
    torch.save(res, os.path.join(out_dir, f"r{rank}.pt"))
    dist.barrier()
    dist.destroy_process_group()


def ddp_uneven_endpoints_cpu() -> dict[str, Any]:
    import torch.multiprocessing as mp

    tmp = tempfile.mkdtemp(prefix="g18_ddp_", dir=os.environ.get("TMPDIR") or None)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    mp.start_processes(_gloo_worker, args=(2, port, tmp), nprocs=2, join=True, start_method="spawn")
    r = [torch.load(os.path.join(tmp, f"r{i}.pt")) for i in range(2)]
    shutil.rmtree(tmp, ignore_errors=True)
    out = {}
    for name, c in _ddp_scenarios().items():
        x = c["lg"].clone().requires_grad_(True)
        o = c["ol"].clone().requires_grad_(True)
        l_ref, _ = P8.endpoint_recovery_loss(x, c["tg"], occ_logits=o, ignore_pixel_mask=c["ign"], frame_void=c["fv"],
                                             sample_weights=c["sw"], sync_ddp=False)
        l_ref.backward()
        gx = torch.cat([r[0][name]["gx"], r[1][name]["gx"]])
        go = torch.cat([r[0][name]["go"], r[1][name]["go"]])
        sx = max(float(x.grad.abs().max()), 1e-30)
        so = max(float(o.grad.abs().max()), 1e-30)
        out[name] = {
            "loss_ref": float(l_ref), "loss_ddp": float(r[0][name]["loss"]),
            "loss_abs_diff": abs(float(r[0][name]["loss"]) - float(l_ref)),
            "grad_max_rel_diff": max(float((gx - x.grad).abs().max()) / sx, float((go - o.grad).abs().max()) / so),
            "local_den": [r[0][name]["den"].tolist(), r[1][name]["den"].tolist()],
            "den_eff_identical_across_ranks": bool(torch.equal(r[0][name]["den_eff"], r[1][name]["den_eff"])),
            "all_grads_zero": bool(float(gx.abs().max()) == 0.0 and float(go.abs().max()) == 0.0),
        }
    worst_rel = max(v["grad_max_rel_diff"] for k, v in out.items() if k != "global_all_void")
    worst_loss = max(v["loss_abs_diff"] for v in out.values())
    return {"scenarios": out, "worst_grad_rel_diff": worst_rel, "worst_loss_abs_diff": worst_loss,
            "global_all_void_zero": bool(out["global_all_void"]["all_grads_zero"] and out["global_all_void"]["loss_ddp"] == 0.0)}


# =============================================================================
# CPU 3: sampler / mixer / carry audits
# =============================================================================


def sampler_audit_cpu() -> dict[str, Any]:
    uni = [(v, t) for v in range(12) for t in (40, 80, 120)]

    def make() -> P8.RegretReplaySampler:
        s = P8.RegretReplaySampler(uni, capacity=10, seed=7)
        g = torch.Generator().manual_seed(3)
        for step in range(6):
            keys = [uni[int(i)] for i in torch.randint(0, len(uni), (6,), generator=g).tolist()]
            reg = torch.randn(6, generator=g)
            reg[0] = float("nan") if step == 2 else reg[0]
            s.update(keys, P8.endpoint_regret(reg, torch.zeros(6)), [step == 3 and i == 1 for i in range(6)])
        return s

    a, b = make(), make()
    det, no_dup, void_ok, split_ok = True, True, True, True
    for step in range(20):
        ka, ha = a.sample(8, step)
        kb, hb = b.sample(8, step)
        det &= (ka == kb and ha == hb)
        no_dup &= len(set(ka)) == len(ka)
        void_ok &= not (set(ka) & a.void)
        split_ok &= sum(ha) == min(4, len(a.regret))
    # ranking: hard keys = top regrets (key-order tie-break), stale entry dropped on non-finite regret
    s = P8.RegretReplaySampler(uni, seed=1)
    s.update([uni[0], uni[1], uni[2], uni[3]], [0.5, 0.9, 0.9, 0.1])
    top = s.hard_keys(3)
    rank_ok = top == sorted([uni[1], uni[2]], key=repr) + [uni[0]]
    s.update([uni[1]], [float("-inf")])
    stale_dropped = uni[1] not in s.regret and uni[1] not in s.hard_keys(10)
    s.update([uni[2]], [1.0], [True])
    void_drop = uni[2] not in s.regret and uni[2] in s.void and uni[2] not in s.sample(len(uni), 0)[0]
    s2 = P8.RegretReplaySampler(uni, capacity=3, seed=0)
    s2.update(uni[:6], [0.1, 0.6, 0.3, 0.6, 0.2, 0.9])
    cap_ok = set(s2.regret) == {uni[5], uni[1], uni[3]}
    return {"deterministic_across_instances": det, "no_duplicates": no_dup, "void_never_sampled": void_ok,
            "hard_uniform_split_exact": split_ok, "ranking_tiebreak_ok": rank_ok, "stale_nonfinite_dropped": stale_dropped,
            "void_update_drops": void_drop, "capacity_keeps_highest": cap_ok,
            "pass": bool(det and no_dup and void_ok and split_ok and rank_ok and stale_dropped and void_drop and cap_ok)}


def mixer_and_carry_audit_cpu() -> dict[str, Any]:
    mx = P8.DAggerMaskMixer(p_start=1.0, p_end=1.0, decay_steps=0, seed=1)
    pred = torch.rand(4, 3, 3)
    gt = torch.rand(4, 3, 3)
    m, v, used = mx.mix(pred, gt, torch.tensor([0.0, float("nan"), 1.0, float("inf")]), step=0, t=3)
    mixer_ok = used.tolist() == [True, False, False, False] and v.tolist() == [1.0, 0.0, 0.0, 0.0]
    # gt_to_stride16: negative / NaN-ignored pixels take the student's probability
    g = torch.ones(1, 1, 4, 4)
    g[0, 0, 0, 0] = -1.0
    ign = torch.zeros(1, 1, 4, 4)
    ign[0, 0, 1, 1] = float("nan")
    fb = torch.full((1, 1, 4, 4), 0.25)
    s16 = P8.gt_to_stride16(g, fb, 1, 1, ign)
    gt_ok = abs(float(s16) - (14 * 1.0 + 2 * 0.25) / 16) < 1e-7
    # inference_mode safety of the carry buffers
    c = P8.MFBankMaskCarry(8)
    with torch.inference_mode():
        mi = torch.rand(2, 3, 3)
        c.set_carry(mi, torch.ones(2))
    inf_buf_after_inf_mode = bool(c.carry_mask.is_inference() or c.carry_valid.is_inference())
    with torch.no_grad():
        c.gamma.fill_(0.5)
    c.set_carry(torch.rand(2, 3, 3), torch.tensor([1.0, float("nan")]))   # grad mode, in place
    r = c.residual(2, 3, 3, torch.float32)
    r.sum().backward()
    grad_ok = c.gamma.grad is not None and bool(torch.isfinite(c.gamma.grad).all())
    nan_valid_ok = float(c.carry_valid[1]) == 0.0 and float(c.carry_mask[1].abs().max()) == 0.0
    # a buffer that IS an inference tensor (e.g. assigned by older code) is re-bound, never updated in place
    with torch.inference_mode():
        c.carry_mask = torch.zeros(2, 3, 3)
    c.set_carry(torch.rand(2, 3, 3), torch.ones(2))
    rebound_ok = not c.carry_mask.is_inference()
    with torch.inference_mode():
        c.clear()
    clear_ok = not c.carry_mask.is_inference()
    return {"nan_inf_frame_void_never_gt": mixer_ok, "gt_negative_and_nan_ignore_void": gt_ok,
            "inference_tensor_in_buffers_after_inference_mode_set": inf_buf_after_inf_mode,
            "grad_mode_after_inference_mode_ok": grad_ok, "nan_valid_reads_invalid": nan_valid_ok,
            "inference_buffer_rebound": rebound_ok, "clear_under_inference_mode_ok": clear_ok,
            "pass": bool(mixer_ok and gt_ok and not inf_buf_after_inf_mode and grad_ok and nan_valid_ok and rebound_ok
                         and clear_ok)}


def mini_model_inference_rollout_cpu() -> dict[str, Any]:
    """CPU mini CorrGDN2 + MFBank: an inference_mode rollout followed by a grad-mode endpoint step (the leak path)."""
    from gb300_speedup_lab.walnut_h4k4_lab import test_stateful_streaming_128m as H

    m = H._build_mini_corrgdn2(img_size=64, t_len=4, use_mf_bank=True, seed=1)
    P8.patch_walnut_h4k4_mfbank_mask_carry(m)
    carry = P8.get_mfbank_mask_carry(m)
    with torch.no_grad():
        carry.gamma.normal_(0.0, 0.1)
    ro = P8.CausalRecoveryRollout(m, P8.RolloutConfig(window=4, amp_dtype=None))
    g = torch.Generator().manual_seed(0)
    fr = torch.randn(2, 9, 3, 64, 64, generator=g)
    pm = (torch.rand(2, 1, 64, 64, generator=g) > 0.7).float()
    tg = (torch.rand(2, 9, 1, 64, 64, generator=g) > 0.6).float()
    with torch.inference_mode():
        st_inf = ro.rollout(fr, pm, 7, gt_masks=tg, mixer=P8.DAggerMaskMixer(seed=2), step=0)
    leaked = bool(carry.carry_mask.is_inference() or carry.carry_valid.is_inference())
    st_ng = ro.rollout(fr, pm, 7, gt_masks=tg, mixer=P8.DAggerMaskMixer(seed=2), step=0)
    same = bool(torch.equal(st_inf.carry_mask, st_ng.carry_mask) and torch.equal(st_inf.carry_valid, st_ng.carry_valid))
    m.zero_grad(set_to_none=True)
    err = None
    try:
        loss, _ = ro.endpoint_step(fr, pm, st_inf, tg)
        ok = bool(torch.isfinite(loss)) and carry.gamma.grad is not None
    except RuntimeError as e:  # pragma: no cover - the pre-G18 failure mode
        ok, err = False, str(e)[:200]
    return {"carry_inference_tensor_after_inference_rollout": leaked, "inference_vs_no_grad_carry_identical": same,
            "grad_endpoint_after_inference_rollout_ok": ok, "error": err, "pass": bool(not leaked and same and ok)}


# =============================================================================
# GPU: REAL 400M H4-K4 gates
# =============================================================================


def _build(dev: torch.device, *, T: int = 24, B: int = 2, compile_: bool = True):
    from gb300_speedup_lab.walnut_h4k4_lab import g15_phase8_400m_e2e_verify as G15

    cfg = G15.E2EConfig(img=512, native=512, B=B, T=T, window=8, fast_stack=True, compile=compile_)
    built = G15.build_model(cfg, dev)
    return G15, cfg, built


def _bank(model: nn.Module) -> nn.Module:
    return P8._find_mfbank(model)


def step0_identity_parity(G15: Any, model: nn.Module, ro: P8.CausalRecoveryRollout, clip: Any, t_end: int) -> dict[str, Any]:
    """gamma = 0 + a VALID non-zero carry (v = 1, random mask): the carry-active bank vs the stock bank path
    (carry inactive: the wrapper returns the original bank output untouched).  From a bit-identical model state:
    every model output, the endpoint loss, every parameter gradient and d loss / d frames must be torch.equal; a
    repeat of the active run (control) must be bit-identical too."""
    bank = _bank(model)
    carry = P8.get_mfbank_mask_carry(model)
    with torch.no_grad():
        carry.gamma.zero_()
    B = int(clip.frames.shape[0])
    Hp, Wp = int(clip.frames.shape[-2]) // 16, int(clip.frames.shape[-1]) // 16
    g = torch.Generator(device=clip.frames.device).manual_seed(11)
    cm = torch.rand(B, Hp, Wp, device=clip.frames.device, generator=g)
    st = P8.RolloutState(t_end, cm, torch.ones(B, device=cm.device), cm.clone(), 0, torch.zeros((), device=cm.device, dtype=torch.long))
    outs: dict[str, list[torch.Tensor]] = {}

    def hook(_m, _i, out):
        outs.setdefault("cur", []).extend(t.detach().float().clone() for t in P8._flat_tensors(out))

    def run(active: bool) -> dict[str, Any]:
        bank.__dict__[P8._ACTIVE] = bool(active)
        outs["cur"] = []
        fr = clip.frames.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        loss, _ = ro.endpoint_step(fr, clip.prompt_mask, st, clip.targets, frame_void=clip.frame_void)
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        return {"outs": list(outs["cur"]), "loss": loss.detach().clone(), "grads": grads, "fgrad": fr.grad.detach().clone()}

    h = model.register_forward_hook(hook)
    det_prev, bench_prev = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        run(True)
        run(False)                                                     # compile / warm both graph variants
        snap = G15.ModelStateSnapshot(model)
        a = run(True)
        snap.restore()
        b = run(False)
        snap.restore()
        c = run(True)
        snap.restore()
    finally:
        h.remove()
        bank.__dict__[P8._ACTIVE] = True
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = det_prev, bench_prev

    def cmp(x: dict, y: dict, *, skip_carry: bool) -> dict[str, Any]:
        keys = [k for k in x["grads"] if not (skip_carry and P8._CHILD in k)]
        return {"outputs_equal": len(x["outs"]) == len(y["outs"]) and all(torch.equal(p, q) for p, q in zip(x["outs"], y["outs"])),
                "n_outputs": len(x["outs"]),
                "loss_equal": bool(torch.equal(x["loss"], y["loss"])),
                "grads_equal": all(k in y["grads"] and torch.equal(x["grads"][k], y["grads"][k]) for k in keys),
                "n_grads": len(keys),
                "frame_grad_equal": bool(torch.equal(x["fgrad"], y["fgrad"])),
                "max_abs_grad_diff": max([float((x["grads"][k] - y["grads"][k]).abs().max()) for k in keys if k in y["grads"]] or [0.0])}

    vs_stock = cmp(a, b, skip_carry=True)
    control = cmp(a, c, skip_carry=False)
    carry_grad = {k: float(v.abs().max()) for k, v in a["grads"].items() if P8._CHILD in k}
    ok = all(vs_stock[k] for k in ("outputs_equal", "loss_equal", "grads_equal", "frame_grad_equal")) and \
        all(control[k] for k in ("outputs_equal", "loss_equal", "grads_equal", "frame_grad_equal"))
    return {"vs_stock_bank": vs_stock, "control_repeat": control, "carry_param_grad_max_abs": carry_grad,
            "carry_valid_rows": int(st.carry_valid.sum()), "pass": bool(ok)}


def rollout_200_gate(model: nn.Module, ro: P8.CausalRecoveryRollout, clip: Any, dev: torch.device,
                     *, warm_from: int = 20) -> dict[str, Any]:
    """200-frame 512^2 no-grad causal rollout (own-prediction carry, constant 8-frame window)."""
    T = int(clip.frames.shape[1])
    mem: list[tuple[int, int, int]] = []
    bad = torch.zeros((), device=dev, dtype=torch.long)

    def on_call(t: int, out: dict[str, Any]) -> None:
        nonlocal bad
        ml = out["mask_logits"][:, -1]
        bad = bad + (~torch.isfinite(ml)).sum() + (~torch.isfinite(out["occ_logits"][:, -1])).sum()
        mem.append((t, torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)))

    ro.rollout(clip.frames, clip.prompt_mask, min(T, 12), frame_void=clip.frame_void, mixer=None)   # warm
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    st = ro.rollout(clip.frames, clip.prompt_mask, T, frame_void=clip.frame_void, mixer=None, on_call=on_call)
    torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    steady = [x for x in mem if x[0] >= warm_from]
    alloc = [x[1] for x in steady]
    resv = [x[2] for x in steady]
    carry = P8.get_mfbank_mask_carry(model)
    return {"frames": T, "calls": st.n_calls, "ms_per_frame": round(wall * 1e3 / max(1, st.n_calls), 2),
            "wall_s": round(wall, 2), "window": ro.cfg.window,
            "alloc_drift_bytes": max(alloc) - min(alloc), "reserved_drift_bytes": max(resv) - min(resv),
            "alloc_bytes_steady": alloc[-1], "reserved_bytes_steady": resv[-1], "frames_tracked": len(steady),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 2),
            "nonfinite_outputs": int(bad), "carry_valid_rows_final": int(st.carry_valid.sum()),
            "carry_is_inference": bool(carry.carry_mask.is_inference()),
            "pass": bool(max(alloc) - min(alloc) == 0 and max(resv) - min(resv) == 0 and int(bad) == 0)}


def inference_mode_gate(G15: Any, model: nn.Module, ro: P8.CausalRecoveryRollout, clip: Any, mixer: P8.DAggerMaskMixer,
                        t_end: int) -> dict[str, Any]:
    carry = P8.get_mfbank_mask_carry(model)
    snap = G15.ModelStateSnapshot(model)
    st_ng = ro.rollout(clip.frames, clip.prompt_mask, t_end, gt_masks=clip.targets, frame_void=clip.frame_void, mixer=mixer, step=3)
    snap.restore()
    with torch.inference_mode():
        st_inf = ro.rollout(clip.frames, clip.prompt_mask, t_end, gt_masks=clip.targets, frame_void=clip.frame_void,
                            mixer=mixer, step=3)
    leaked = bool(carry.carry_mask.is_inference() or carry.carry_valid.is_inference())
    same = bool(torch.equal(st_ng.carry_mask, st_inf.carry_mask) and torch.equal(st_ng.carry_valid, st_inf.carry_valid))
    model.zero_grad(set_to_none=True)
    err = None
    try:
        loss, _ = ro.endpoint_step(clip.frames, clip.prompt_mask, st_inf, clip.targets, frame_void=clip.frame_void)
        gfin = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
        ok = bool(torch.isfinite(loss)) and gfin
    except RuntimeError as e:
        ok, err = False, str(e)[:300]
    model.zero_grad(set_to_none=True)
    snap.restore()
    return {"carry_leaked_inference_tensor": leaked, "inference_vs_no_grad_carry_identical": same,
            "grad_endpoint_after_inference_rollout_ok": ok, "error": err, "pass": bool(not leaked and same and ok)}


def gpu_gates(a: Any) -> dict[str, Any]:
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    import torch._dynamo.utils as dyn_utils

    dyn_utils.counters.clear()
    run_start = time.time()
    res: dict[str, Any] = {"run_start_epoch": run_start, "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR", "")}
    from gb300_speedup_lab.walnut_h4k4_lab import g15_phase8_400m_e2e_verify as G15

    with G15.walnut_gmoe_semantics():
        t0 = time.perf_counter()
        G15m, cfg, built = _build(dev, T=24, B=2, compile_=True)
        model = built.model
        res["build"] = built.info
        res["build_s"] = round(time.perf_counter() - t0, 1)
        try:
            ro = P8.CausalRecoveryRollout(model, P8.RolloutConfig(window=cfg.window, mem_policy="recent"))
            mixer = P8.DAggerMaskMixer(p_start=0.9, p_end=0.1, decay_steps=100, seed=0)
            clip24 = G15.make_clip(cfg, 1, dev)
            res["step0_identity"] = step0_identity_parity(G15, model, ro, clip24, 12)
            print("[g18] step0", json.dumps(res["step0_identity"])[:600], flush=True)
            carry = P8.get_mfbank_mask_carry(model)
            with torch.no_grad():                                          # "trained" carry: the residual matters
                carry.gamma.copy_(torch.randn(carry.gamma.shape, generator=torch.Generator().manual_seed(5)).to(dev) * 0.1)
            cfg200 = dataclasses.replace(cfg, T=int(a.frames) + 1)
            clip200 = G15.make_clip(cfg200, 5, dev)
            res["rollout_200"] = rollout_200_gate(model, ro, clip200, dev)
            print("[g18] rollout200", json.dumps(res["rollout_200"]), flush=True)
            loop_end = time.time()
            res["causal_t24"] = G15.causal_proof_rollout_endpoint(model, ro, clip24, 12, mixer)
            print("[g18] causal24 pass", res["causal_t24"]["pass"], flush=True)
            res["causal_200f_t100"] = G15.causal_proof_rollout_endpoint(model, ro, clip200, int(a.frames) // 2, mixer)
            print("[g18] causal200 pass", res["causal_200f_t100"]["pass"], flush=True)
            res["void_isolation"] = G15.void_isolation_proof(ro, model, clip24, mixer)
            res["inference_mode"] = inference_mode_gate(G15, model, ro, clip24, mixer, 12)
            print("[g18] void", json.dumps(res["void_isolation"])[:300], "infmode", json.dumps(res["inference_mode"]), flush=True)
            res["loop_end_epoch"] = loop_end
        finally:
            if built.stack is not None:
                built.stack.uninstall()
    res["dynamo"] = {"graph_breaks": int(sum(dyn_utils.counters["graph_break"].values())),
                     "graph_break_reasons": dict(list(dyn_utils.counters["graph_break"].items())[:10])}
    v = res["void_isolation"]
    fails = []
    for k in ("step0_identity", "rollout_200", "inference_mode"):
        if not res[k]["pass"]:
            fails.append(k)
    for k in ("causal_t24", "causal_200f_t100"):
        if not res[k]["pass"] or res[k]["future_frame_grad_max_abs"] != 0.0:
            fails.append(k)
    if not (v["void_never_gt"] and v["void_endpoint_loss"] == 0.0 and v["void_endpoint_grad_max_abs"] == 0.0):
        fails.append("void_isolation")
    if res["dynamo"]["graph_breaks"]:
        fails.append("graph_breaks")
    res["fails"] = fails
    return res


def ptxas_audit(a: Any) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import g15_phase8_400m_e2e_verify as G15

    prev = json.loads(Path(a.json).read_text()).get("gpu", {}).get("result", {}) if a.json and Path(a.json).exists() else {}
    r = G15.audit_compiled_ptx(a.audit_dir, loop_end_epoch=prev.get("loop_end_epoch"), run_start_epoch=prev.get("run_start_epoch"))
    r.pop("rows", None)
    fails = []
    for k in ("spilling_outside_baseline", "scan_findings_unwaived", "float_atomics_outside_baseline"):
        if r.get(k):
            fails.append((k, r[k][:10]))
    r["fails"] = fails
    return r


# =============================================================================
# 2-node DDP gate (REAL 400M H4-K4)
# =============================================================================


def ddp2node(a: Any) -> dict[str, Any]:
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import g15_phase8_400m_e2e_verify as G15
    from gb300_speedup_lab.walnut_h4k4_lab import g15_phase9_128m_e2e_verify as G15P9
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_det_muon_zclip_sm103 as T13
    from second_opt.vos import ema_clip as ec

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    steps, T = int(a.steps), int(a.T)
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "steps": steps, "T": T}
    with G15.walnut_gmoe_semantics():
        _G, cfg, built = _build(dev, T=T, B=2, compile_=True)
        model, ema = built.model, built.ema
        orig_sync = P8._sync_dens
        try:
            for p in model.parameters():
                dist.broadcast(p.data, 0)
            for p in ema.parameters():
                dist.broadcast(p.data, 0)
            ddp = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index], static_graph=True, broadcast_buffers=False)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.0)
            zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
            res["clip_scale_fused"] = bool(ec.attach_clip_scale_to_optimizer(opt, zc))   # AdamW -> apply_scale path
            hook = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=sum(p.numel() for p in params), prefer_cpp=True)
            hook.zclip = zc
            res["hook_state_type"] = type(hook).__name__
            res["trainable_tensors"] = len(params)
            ro = P8.CausalRecoveryRollout(ddp, P8.RolloutConfig(window=cfg.window), toggle_requires_grad=False)
            mixer = P8.DAggerMaskMixer(p_start=0.9, p_end=0.1, decay_steps=steps, seed=0)
            sampler = P8.RegretReplaySampler([], seed=rank)
            spy: list[dict[str, torch.Tensor]] = []

            def sync_spy(den, *ar, **kw):
                out = orig_sync(den, *ar, **kw)
                if torch.is_grad_enabled():
                    spy.append({"local": den.detach().clone(), "eff": out.detach().clone()})
                return out

            P8._sync_dens = sync_spy
            lo = T // 2
            losses, times, nonfin, hard_used, void_steps = [], [], 0, 0, 0
            gen = torch.Generator().manual_seed(100 + rank)
            for s in range(steps):
                clip = G15.make_clip(cfg, 1000 * (rank + 1) + s, dev)          # per-rank data
                for t in range(lo, T):
                    sampler.universe.append((s, t))
                    if all(t in clip.void_frames[b] for b in range(cfg.B)):
                        sampler.void.add((s, t))
                if s >= 4:
                    keys, is_hard = sampler.sample(2, s)
                    pick = 0 if (s % 2 == 0 and is_hard and is_hard[0]) else len(keys) - 1
                    (key, t_end), hard = keys[pick], bool(is_hard[pick])
                else:
                    key, t_end, hard = s, int(torch.randint(lo, T, (1,), generator=gen)), False
                hard_used += int(hard)
                ep = clip if key == s else G15.make_clip(cfg, 1000 * (rank + 1) + key, dev)
                fv = ep.frame_void.clone()
                if rank == 1 and s % 4 == 1:          # uneven: rank 1's endpoint fully void on these steps
                    fv[:, t_end] = 1.0
                    void_steps += 1
                if rank == 0 and s % 4 == 2:
                    fv[1, t_end] = float("nan")       # NaN void flag on one row
                sw = torch.tensor([1.0, 0.5 if rank == 1 else 1.0], device=dev)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                st = ro.rollout(ep.frames, ep.prompt_mask, t_end, gt_masks=ep.targets, frame_void=fv, mixer=mixer, step=s)
                opt.zero_grad(set_to_none=True)
                hook.reset_step()
                loss, parts = ro.endpoint_step(ep.frames, ep.prompt_mask, st, ep.targets, frame_void=fv, sample_weights=sw)
                zc.clip(params, hook_state=hook)
                gfin = all(bool(torch.isfinite(p.grad).all()) for p in params if p.grad is not None)
                nonfin += int(not gfin)
                opt.step()
                P8.ema_update_(ema, model, 0.99)
                with torch.no_grad():
                    win = ro._window(ep.frames, t_end)
                    ema_ml = P8.ema_multiview_logits(ema, win, ep.prompt_mask)[:, -1:]
                    l_ema, _ = P8.endpoint_recovery_loss(ema_ml, ep.targets[:, t_end:t_end + 1], frame_void=fv[:, t_end],
                                                         sample_weights=sw, sync_ddp=False)
                    regret = P8.endpoint_regret(loss.float(), l_ema.float())
                row_void = [bool((not math.isfinite(float(fv[b, t_end]))) or float(fv[b, t_end]) > 0.5) for b in range(cfg.B)]
                sampler.update([(key, t_end)], regret.reshape(1).cpu(), [all(row_void)])
                torch.cuda.synchronize(dev)
                times.append((time.perf_counter() - t0) * 1e3)
                losses.append(float(loss))
            # global all-void step: every rank's endpoint void -> loss 0, every (reduced) gradient exactly 0
            clip = G15.make_clip(cfg, 1000 * (rank + 1) + steps, dev)
            fv = clip.frame_void.clone()
            fv[:, T - 2] = 1.0
            st = ro.rollout(clip.frames, clip.prompt_mask, T - 2, frame_void=fv, mixer=mixer, step=steps)
            opt.zero_grad(set_to_none=True)
            hook.reset_step()
            l_void, _ = ro.endpoint_step(clip.frames, clip.prompt_mask, st, clip.targets, frame_void=fv)
            res["all_void_loss"] = float(l_void)
            res["all_void_grad_max_abs"] = max((float(p.grad.abs().max()) for p in params if p.grad is not None), default=0.0)
            opt.zero_grad(set_to_none=True)
            P8._sync_dens = orig_sync
            res["step_ms_median"] = round(sorted(times[2:])[len(times[2:]) // 2], 1) if len(times) > 2 else None
            res["loss_first_last"] = [round(losses[0], 5), round(losses[-1], 5)]
            res["nonfinite_loss_steps"] = sum(int(not math.isfinite(x)) for x in losses)
            res["nonfinite_grad_steps"] = nonfin
            res["replay_hard_steps"] = hard_used
            res["rank_void_endpoint_steps"] = void_steps
            res["hook_used"] = bool(getattr(hook, "buckets_accumulated", 0) > 0 and not getattr(hook, "fallback_required", False))
            # uneven local vs identical effective denominators (step 1: rank 1 fully void)
            rec = spy[1]
            allv = [torch.zeros_like(rec["eff"]) for _ in range(ws)]
            dist.all_gather(allv, rec["eff"].contiguous())
            alll = [torch.zeros_like(rec["local"]) for _ in range(ws)]
            dist.all_gather(alll, rec["local"].contiguous())
            floors = torch.tensor(P8._DEN_FLOORS, device=dev)
            res["step1_local_den"] = rec["local"].tolist()
            res["step1_eff_den"] = rec["eff"].tolist()
            res["eff_den_identical_across_ranks"] = all(torch.equal(allv[0], x) for x in allv)
            res["eff_den_equals_global_floored_over_ws"] = bool(torch.allclose(
                allv[0], torch.maximum(torch.stack(alll).sum(0), floors) / ws, rtol=1e-6, atol=0.0))
            res["local_den_uneven"] = not all(torch.equal(alll[0], x) for x in alll)
            # cross-rank bitwise state: params (incl. carry params), opt, zclip, EMA shadows
            state = {k: v for k, v in T13.collect_state(model, opt, zc).items() if v.is_cuda}
            for n, p in ema.named_parameters():          # EMA shadow weights (EMA buffers mirror per-rank model
                state[f"ema/param/{n}"] = p.data          # buffers such as FP8 amax histories: per-rank by design)
            res["cross_rank"] = G15P9.compare_across_ranks(state)
            res["n_ema_tensors"] = sum(k.startswith("ema/") for k in state)
            res["n_carry_param_tensors"] = sum(P8._CHILD in k and k.startswith("param/") for k in state)
            carry = P8.get_mfbank_mask_carry(model)
            cm = carry.carry_mask.detach().clone().contiguous()
            allc = [torch.zeros_like(cm) for _ in range(ws)]
            dist.all_gather(allc, cm)
            res["carry_buffers_per_rank_differ"] = not all(torch.equal(allc[0], x) for x in allc)  # per-stream state
        finally:
            P8._sync_dens = orig_sync
            if built.stack is not None:
                built.stack.uninstall()
    dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    dist.destroy_process_group()
    fails = []
    for r in gathered:
        cr = r.get("cross_rank", {})
        if not cr.get("same_tensor_set") or any(cr.get("mismatch", {"x": 1}).values()):
            fails.append((r["rank"], "cross-rank mismatch"))
        if cr.get("tensors_with_nan"):
            fails.append((r["rank"], "nan state"))
        for k in ("eff_den_identical_across_ranks", "eff_den_equals_global_floored_over_ws", "local_den_uneven", "hook_used"):
            if not r.get(k):
                fails.append((r["rank"], k))
        if r.get("nonfinite_loss_steps", 1) or r.get("nonfinite_grad_steps", 1):
            fails.append((r["rank"], "non-finite"))
        if r.get("all_void_loss") != 0.0 or r.get("all_void_grad_max_abs") != 0.0:
            fails.append((r["rank"], "all-void grad"))
    if rank == 0:
        print("G18_2NODE " + json.dumps(gathered, default=str), flush=True)
    return {"ranks": gathered, "fails": fails}


def run_mode(a: Any) -> dict[str, Any]:
    if a.mode == "gpu":
        return gpu_gates(a)
    if a.mode == "ptxas":
        return ptxas_audit(a)
    if a.mode == "ddp2node":
        return ddp2node(a)
    raise ValueError(a.mode)


__all__ = ["adversarial_parity_cpu", "ddp_uneven_endpoints_cpu", "ddp2node", "files_sha256", "gpu_gates",
           "inference_mode_gate", "mini_model_inference_rollout_cpu", "mixer_and_carry_audit_cpu", "ptxas_audit",
           "ref_endpoint_loss_fp64", "rollout_200_gate", "run_mode", "sampler_audit_cpu", "step0_identity_parity"]
