#!/usr/bin/env python3
"""Tests + acceptance gates for Task G18-B (Phase-8 H4-K4 Exp 8.1 + 8.2 audit / hardening).

Modes:  cpu | gpu | ptxas (--audit-dir) | ddp2node   (--json OUT: one section per mode, stamped with file sha256s)
pytest: the CPU tests below (GPU work runs through the modes under the GPU lock).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as P8  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g18_phase8_h4k4_verify as V  # noqa: E402

RESULTS: dict[str, Any] = {}


def _orig_endpoint_recovery_loss(mask_logits, target_masks, *, occ_logits=None, ignore_pixel_mask=None, frame_void=None,
                                 occ_weight=0.5):
    """Verbatim pre-G18 math (single process, no sync) for the clean-input bit-identity check."""
    B0 = int(mask_logits.shape[0])
    K = int(mask_logits.shape[2]) if mask_logits.dim() == 5 else 1
    B = B0 * K
    lg = mask_logits.float().reshape(B, -1)
    tgt = target_masks.float().reshape(B, -1)
    dev = lg.device
    fvoid = (frame_void.to(device=dev).reshape(B0) > 0.5) if frame_void is not None else torch.zeros(B0, dtype=torch.bool, device=dev)
    fvoid = fvoid.repeat_interleave(K)
    valid = (~fvoid).view(B, 1) & torch.isfinite(tgt) & (tgt <= 1.5)
    if ignore_pixel_mask is not None:
        ign = ignore_pixel_mask.to(device=dev).reshape(B0, 1, -1) > 0.5
        valid = valid & ~ign.expand(B0, K, ign.shape[-1]).reshape(B, -1)
    zero = torch.zeros_like(lg)
    lg_v = torch.where(valid, lg, zero)
    tg_v = torch.where(valid, tgt.clamp(0.0, 1.0), zero)
    bce = torch.where(valid, F.binary_cross_entropy_with_logits(lg_v, tg_v, reduction="none"), zero)
    n_px = valid.float().sum(dim=1)
    has = (n_px > 0).float()
    pr = torch.where(valid, torch.sigmoid(lg_v), zero)
    inter = (pr * tg_v).sum(dim=1)
    dice = 1.0 - (2.0 * inter + 1.0) / (pr.sum(dim=1) + tg_v.sum(dim=1) + 1.0)
    num_bce = bce.sum()
    num_dice = (has * dice).sum()
    occ_valid = ((~fvoid) & (n_px > 0)).float()
    num_occ = torch.zeros((), device=dev)
    if occ_logits is not None and occ_weight > 0.0:
        ol = occ_logits.float().reshape(B)
        present = ((tg_v > 0.5) & valid).any(dim=1).float()
        ok = occ_valid > 0.5
        ol_v = torch.where(ok, ol, torch.zeros_like(ol))
        num_occ = torch.where(ok, F.binary_cross_entropy_with_logits(ol_v, present, reduction="none"), torch.zeros_like(ol)).sum()
    den = torch.stack([n_px.sum(), has.sum(), occ_valid.sum()]).detach()
    return 0.5 * (num_bce / den[0].clamp_min(1.0)) + 0.5 * (num_dice / den[1].clamp_min(1e-6)) + float(occ_weight) * (num_occ / den[2].clamp_min(1e-6))


def test_cpu_clean_inputs_bit_identical_to_pre_g18() -> None:
    g = torch.Generator().manual_seed(9)
    n = 0
    for K in (1, 2):
        for with_ign in (False, True):
            for with_fv in (False, True):
                lg = torch.randn(3, 1, K, 8, 9, generator=g) * 2
                tg = (torch.rand(3, 1, K, 8, 9, generator=g) > 0.5).float()
                ol = torch.randn(3, 1, K, generator=g)
                ign = (torch.rand(3, 1, 8, 9, generator=g) > 0.8).float() if with_ign else None
                fv = torch.tensor([0.0, 1.0, 0.0]) if with_fv else None
                xs = [lg.clone().requires_grad_(True) for _ in range(2)]
                os_ = [ol.clone().requires_grad_(True) for _ in range(2)]
                a, _ = P8.endpoint_recovery_loss(xs[0], tg, occ_logits=os_[0], ignore_pixel_mask=ign, frame_void=fv, sync_ddp=False)
                b = _orig_endpoint_recovery_loss(xs[1], tg, occ_logits=os_[1], ignore_pixel_mask=ign, frame_void=fv)
                a.backward()
                b.backward()
                assert torch.equal(a, b) and torch.equal(xs[0].grad, xs[1].grad) and torch.equal(os_[0].grad, os_[1].grad)
                n += 1
    RESULTS["clean_bit_identical_cases"] = n


def test_cpu_adversarial_fp64_parity_void_grad_zero() -> None:
    r = V.adversarial_parity_cpu(n_trials=240, seed=0)
    RESULTS["adversarial_fp64_parity"] = r
    assert r["n_fails"] == 0 and r["void_grad_max_abs"] == 0.0 and r["nonfinite_trials"] == 0, r


def test_cpu_gloo_ddp_uneven_endpoints_match_concat() -> None:
    r = V.ddp_uneven_endpoints_cpu()
    RESULTS["gloo_ddp_uneven_endpoints"] = r
    assert r["worst_grad_rel_diff"] <= 1e-6 and r["worst_loss_abs_diff"] <= 1e-6, r
    assert r["global_all_void_zero"], r
    assert all(v["den_eff_identical_across_ranks"] for v in r["scenarios"].values()), r


def test_cpu_override_tiny_D_exact() -> None:
    """Clamp-before-divide: simulated ranks via the override hooks equal the concat for D_global < ws."""
    g = torch.Generator().manual_seed(2)
    lg = torch.randn(4, 1, 1, 5, 5, generator=g)
    tg = (torch.rand(4, 1, 1, 5, 5, generator=g) > 0.5).float()
    ol = torch.randn(4, 1, 1, generator=g)
    for sw in (torch.tensor([1e-3, 2e-3, 5e-4, 1e-4]), torch.tensor([1.0, 0.0, 0.0, 0.0])):
        fv = torch.tensor([0.0, 1.0, 0.0, 1.0])
        x = lg.clone().requires_grad_(True)
        l_ref, _ = P8.endpoint_recovery_loss(x, tg, occ_logits=ol, frame_void=fv, sample_weights=sw, sync_ddp=False)
        l_ref.backward()
        dens = [P8.endpoint_recovery_loss(lg[s], tg[s], occ_logits=ol[s], frame_void=fv[s], sample_weights=sw[s],
                                          sync_ddp=False)[1]["den"] for s in (slice(0, 2), slice(2, 4))]
        dg = dens[0] + dens[1]
        gs, tot = [], 0.0
        for s in (slice(0, 2), slice(2, 4)):
            xr = lg[s].clone().requires_grad_(True)
            l, _ = P8.endpoint_recovery_loss(xr, tg[s], occ_logits=ol[s], frame_void=fv[s], sample_weights=sw[s],
                                             ddp_denoms_override=dg, ddp_world_size_override=2)
            l.backward()
            gs.append(xr.grad / 2)
            tot += float(l) / 2
        assert abs(tot - float(l_ref)) <= 1e-6 * max(1.0, abs(float(l_ref))), (sw, tot, float(l_ref), dg.tolist())
        assert torch.allclose(torch.cat(gs), x.grad, rtol=1e-6, atol=1e-12), sw


def test_cpu_sample_weights_zero_rows_isolated_and_scale_invariant() -> None:
    """bug-hunter #2685: a zero / NaN-weight row with a non-finite logit on a VALID pixel never poisons the loss
    (`where`, not `0 * NaN`), and the weighted loss is invariant to a global weight scale (tiny floors)."""
    g = torch.Generator().manual_seed(4)
    lg = torch.randn(3, 1, 1, 6, 6, generator=g)
    tg = (torch.rand(3, 1, 1, 6, 6, generator=g) > 0.5).float()
    ol = torch.randn(3, 1, 1, generator=g)
    lg_bad = lg.clone()
    lg_bad[2, 0, 0, 1, 1] = float("nan")
    ol_bad = ol.clone()
    ol_bad[2] = float("inf")
    for w_bad in (0.0, float("nan"), -1.0):
        sw = torch.tensor([1.0, 0.5, w_bad])
        x = lg_bad.clone().requires_grad_(True)
        o = ol_bad.clone().requires_grad_(True)
        l, _ = P8.endpoint_recovery_loss(x, tg, occ_logits=o, sample_weights=sw, sync_ddp=False)
        l.backward()
        x2 = lg[:2].clone().requires_grad_(True)
        l2, _ = P8.endpoint_recovery_loss(x2, tg[:2], occ_logits=ol[:2], sample_weights=sw[:2], sync_ddp=False)
        l2.backward()
        assert torch.isfinite(l) and torch.isfinite(x.grad).all() and torch.isfinite(o.grad).all(), w_bad
        assert torch.allclose(l, l2, rtol=1e-6, atol=0.0) and float(x.grad[2].abs().max()) == 0.0, w_bad
        assert torch.allclose(x.grad[:2], x2.grad, rtol=1e-6, atol=1e-12), w_bad
    base = torch.tensor([1.0, 0.5, 2.0])
    vals = [float(P8.endpoint_recovery_loss(lg, tg, occ_logits=ol, sample_weights=base * s, sync_ddp=False)[0])
            for s in (1.0, 1e-3, 37.0)]
    assert max(vals) - min(vals) <= 2e-6 * abs(vals[0]), vals
    RESULTS["sample_weight_scale_invariance"] = vals


def test_cpu_sampler_audit() -> None:
    r = V.sampler_audit_cpu()
    RESULTS["sampler_audit"] = r
    assert r["pass"], r


def test_cpu_mixer_and_carry_inference_mode() -> None:
    r = V.mixer_and_carry_audit_cpu()
    RESULTS["mixer_carry_audit"] = r
    assert r["pass"], r


def test_cpu_mini_model_inference_rollout_then_grad_endpoint() -> None:
    r = V.mini_model_inference_rollout_cpu()
    RESULTS["mini_inference_rollout"] = r
    assert r["pass"], r


# ---------------------------------------------------------------------------------------------------------------


def _run_cpu(out_json: str | None) -> int:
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
    rec = {**rec, "files_sha256": V.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "ptxas", "ddp2node"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--audit-dir", default="")
    a = ap.parse_args()
    if a.mode == "cpu":
        sys.exit(_run_cpu(a.json))
    r = V.run_mode(a)
    if a.json and int(os.environ.get("RANK", "0")) == 0:
        _write(a.json, a.mode, {"result": r})
    sys.exit(1 if isinstance(r, dict) and r.get("fails") else 0)
