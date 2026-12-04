"""Tests for Task G15-B1 (`g15_phase8_400m_e2e_verify`).

CPU tests: hygiene, procedural-clip determinism + Walnut label protocol (exact unknown_void set, no +-2f halo),
state-snapshot exactness, EMA alias detection, the Mode-A adapter window, the Gate-episode builder, and the causal
proofs on toy models (rollout + carry + endpoint, `CausalControllerGRU64`). The 400M live run is validated through
its artifact JSON (`test_full_run_artifact_gates`, skipped when the artifact is absent).
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as P8
from gb300_speedup_lab.walnut_h4k4_lab import g12_grpo_controller_harness as G12
from gb300_speedup_lab.walnut_h4k4_lab import g15_phase8_400m_e2e_verify as M

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g15_phase8_400m_e2e_gb300_bench.json"


def small_cfg(**kw):
    base = dict(steps=4, img=64, native=128, ann=32, B=2, T=12, window=4)
    base.update(kw)
    return M.E2EConfig(**base)


# ----------------------------------------------------------------------------- hygiene


def test_hygiene():
    banned_paths = ["." + "gemini", "b300_400m_scratch" + "/"]
    banned_imports = ["subquadratic" + "_ops_torch", "tvm" + "_ffi", "qua" + "ck"]
    for fn in ("g15_phase8_400m_e2e_verify.py", "test_g15_phase8_400m_e2e_verify.py"):
        src = open(os.path.join(HERE, fn)).read()
        for b in banned_paths:
            assert b not in src, (fn, b)
        for b in banned_imports:
            assert not re.search(rf"^\s*(import|from)\s+{b}\b", src, re.M), (fn, b)
        assert not re.search(r"^\s*(import|from)\s+warp\b", src, re.M), fn
        for bad in ("VE" + "DA", "sparse" + "_attn", "ALF" + "-SLIM"):
            assert bad not in src, (fn, bad)


# ----------------------------------------------------------------------------- data protocol


def test_make_clip_deterministic_and_protocol():
    cfg = small_cfg()
    a, b = M.make_clip(cfg, 5), M.make_clip(cfg, 5)
    assert torch.equal(a.frames, b.frames) and torch.equal(a.native_u8, b.native_u8)
    assert torch.equal(a.targets, b.targets) and a.void_frames == b.void_frames
    c = M.make_clip(cfg, 6)
    assert not torch.equal(a.frames, c.frames)
    B, T = cfg.B, cfg.T
    assert a.frames.shape == (B, T, 3, cfg.img, cfg.img) and a.native_u8.shape == (B, T, 3, cfg.native, cfg.native)
    assert a.native_u8.dtype == torch.uint8 and a.prompt_native.shape == (B, cfg.native, cfg.native)
    assert torch.equal(a.prompt_mask, a.targets[:, 0])
    for bb in range(B):
        assert len(a.void_frames[bb]) >= 1 and all(3 <= t < T for t in a.void_frames[bb])
        assert set(np.nonzero(a.frame_void[bb].numpy())[0].tolist()) == set(a.void_frames[bb])
        for tr, res in ((a.tracks[bb], cfg.ann), (a.tracks_native[bb], cfg.native)):
            assert set(tr.unknown_void) == set(a.void_frames[bb])
            assert tr.status(0) == "visible"                  # prompt frame always shows the object
            for t in range(1, T):
                st = tr.status(t)
                if t in a.void_frames[bb]:
                    assert st == "void"
                else:
                    assert st in ("visible", "absent")
                if st == "visible":
                    assert tr.masks[t].shape == (res, res) and tr.masks[t].any()
        assert bool(a.prompt_native[bb].any())
        assert np.array_equal(a.prompt_native[bb].numpy(), a.tracks_native[bb].masks[0])
        # verified-absent at native res => no object pixel, and the model target is empty too
        for t in a.absent_frames[bb]:
            assert a.tracks_native[bb].status(t) == "absent" and float(a.targets[bb, t].sum()) == 0.0


def test_void_halo_report_zero_and_detects_halo():
    cfg = small_cfg(T=16)
    tot = 0
    for k in range(6):
        r = M.void_halo_report(M.make_clip(cfg, k))
        assert r["halo_frames"] == 0 and r["void_set_mismatch"] == 0
        tot += r["neighbours_checked"]
    assert tot > 0
    # negative control: a synthetic +-1f halo on the native track is detected
    clip = M.make_clip(cfg, 0)
    tv = clip.void_frames[0][0]
    tr = clip.tracks_native[0]
    halo = frozenset(set(tr.unknown_void) | {tv + 1 if tv + 1 < cfg.T else tv - 1})
    clip.tracks_native[0] = type(tr)(track_id=tr.track_id, prompt_frame=tr.prompt_frame,
                                     masks={t: m for t, m in tr.masks.items() if t not in halo},
                                     verified_absent=frozenset(tr.verified_absent - halo), unknown_void=halo)
    r = M.void_halo_report(clip)
    assert r["void_set_mismatch"] >= 1 and r["halo_frames"] >= 1


# ----------------------------------------------------------------------------- snapshot / EMA alias


class _Stateful(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.register_buffer("amax_hist", torch.zeros(8))
        self.cached = torch.zeros(3)
        self.step = 0

    def forward(self, x):
        self.amax_hist[self.step % 8] = x.abs().max()
        self.cached.add_(1.0)
        self.step += 1
        return self.lin(x) + torch.rand(()) * 0


def test_model_state_snapshot_restores_everything():
    mod = types.ModuleType("gb300_speedup_lab._g15_test_state_mod")
    mod._SR_STEP_COUNTER = {"k": torch.zeros(2)}
    mod._COUNT = 3
    sys.modules[mod.__name__] = mod
    try:
        m = _Stateful()
        m(torch.randn(2, 4))
        snap = M.ModelStateSnapshot(m)
        ref_hist, ref_cached, ref_step = m.amax_hist.clone(), m.cached.clone(), m.step
        hist_obj, cached_obj, glob_obj = m.amax_hist, m.cached, mod._SR_STEP_COUNTER["k"]
        r0 = torch.rand(3)
        for _ in range(3):
            m(torch.randn(2, 4) * 7)
        mod._SR_STEP_COUNTER["k"].add_(5)
        mod._SR_STEP_COUNTER["new"] = torch.ones(1)
        mod._COUNT = 9
        m.cached = torch.full((3,), 42.0)                         # forward re-bound the attribute
        snap.restore()
        assert torch.equal(m.amax_hist, ref_hist) and m.amax_hist is hist_obj
        assert torch.equal(m.cached, ref_cached) and m.cached is cached_obj
        assert m.step == ref_step
        assert torch.equal(mod._SR_STEP_COUNTER["k"], torch.zeros(2)) and mod._SR_STEP_COUNTER["k"] is glob_obj
        assert "new" not in mod._SR_STEP_COUNTER and mod._COUNT == 3
        assert torch.equal(torch.rand(3), r0)                     # RNG restored
    finally:
        del sys.modules[mod.__name__]


def test_ema_alias_report():
    clean = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
    clean[0].forward = clean[0].forward                         # bound-method instance forward: re-bound by deepcopy
    ema = copy.deepcopy(clean)
    r = M.ema_alias_report(clean, ema)
    assert r["shared_param_storage"] == 0 and r["n_aliased_callables"] == 0
    bad = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3))
    live = bad[1]
    bad[1].forward = lambda x: nn.functional.linear(x, live.weight, live.bias)   # closure over the live module
    r = M.ema_alias_report(bad, copy.deepcopy(bad))
    assert r["n_aliased_callables"] == 1


# ----------------------------------------------------------------------------- adapter / gate episode


class _MockSeg(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Conv2d(3, 1, 1)
        self.seen = []

    def forward(self, x, pm):
        self.seen.append((x.detach().clone(), self.training))
        B, T, _, H, W = x.shape
        ml = self.decoder(x.flatten(0, 1)).view(B, T, 1, H, W) + pm[:, None] * 0.5
        return {"mask_logits": ml, "occ_logits": ml.mean((-1, -2))}


def test_streaming_adapter_window():
    if not torch.cuda.is_available():
        dev = torch.device("cpu")
    else:
        dev = torch.device("cuda")
    m = _MockSeg().to(dev).train()
    ad = M.Model400MStreaming(m, 6, dev)
    fr = [torch.full((3, 8, 8), i * 10, dtype=torch.uint8) for i in range(10)]
    pm = torch.ones(1, 8, 8)
    # short memory: padded to 6 by repeating the oldest entry after the prompt
    lg, occ = _cpu_autocast_ok(lambda: ad.predict(fr[5], [fr[3], fr[4]], fr[0], pm))
    x, training = m.seen[-1]
    assert x.shape == (1, 6, 3, 8, 8) and training is False and m.training is True
    vals = [int(round(float(x[0, i, 0, 0, 0]) * 0.25 * 255 + 0.45 * 255)) for i in range(6)]
    assert vals == [0, 30, 30, 30, 40, 50]
    # long memory: most recent W-2 entries, current frame last
    lg9, occ9 = ad.predict(fr[9], fr[1:9], fr[0], pm)
    x, _ = m.seen[-1]
    vals = [int(round(float(x[0, i, 0, 0, 0]) * 0.25 * 255 + 0.45 * 255)) for i in range(6)]
    assert vals == [0, 50, 60, 70, 80, 90]
    assert lg.shape == (8, 8) and isinstance(occ, float) and ad.calls == 2
    # batch replication (reuses the rollout-batch compiled graphs): identical rows, row 0 returned
    ad2 = M.Model400MStreaming(m, 6, dev, batch=2)
    lg2, occ2 = ad2.predict(fr[9], fr[1:9], fr[0], pm)
    x2, _ = m.seen[-1]
    assert x2.shape == (2, 6, 3, 8, 8) and torch.equal(x2[0], x2[1]) and torch.equal(x2[:1], x)
    assert torch.allclose(lg2, lg9) and abs(occ2 - occ9) < 1e-6


def _cpu_autocast_ok(fn):
    return fn()


def test_gate_episode_from_rollout_synthetic():
    cfg = small_cfg(T=12)
    clip = M.make_clip(cfg, 2)
    idx = list(range(1, cfg.T))
    g = torch.Generator().manual_seed(0)
    mla = torch.randn(len(idx), cfg.ann, cfg.ann, generator=g)
    occ = torch.randn(len(idx), generator=g)
    ep = M.gate_episode_from_rollout(clip, 0, mla, occ, idx, cfg.ann)
    assert ep.T == len(idx) and ep.A == 3
    assert torch.isfinite(ep.feats).all()
    # void frames are never scored
    for i, t in enumerate(idx):
        if t in clip.void_frames[0]:
            assert not bool(ep.scored[i])


def test_controller_freeze_for_eval_is_a_detached_copy():
    arm = M.ControllerArm("gate", 0.0, G12.BudgetSpec())
    arm.freeze_for_eval()
    assert arm.frozen is None
    arm.ctrl = G12.CausalControllerGRU64(5, 3)
    arm.freeze_for_eval()
    assert arm.frozen is not arm.ctrl and not arm.frozen.training
    with torch.no_grad():
        for p in arm.ctrl.parameters():
            p.add_(1.0)
    assert all(not torch.equal(a, b) for a, b in zip(arm.frozen.parameters(), arm.ctrl.parameters()))


# ----------------------------------------------------------------------------- causal proofs (toy models)


def test_causal_proof_controller_exact():
    c = G12.CausalControllerGRU64(9, 3)
    r = M.causal_proof_controller(c, T=16)
    assert r["future_perturbation_output_max_abs_diff"] == 0.0 and r["future_feature_grad_max_abs"] == 0.0


class _ToyCausalSeg(nn.Module):
    """Mixes all frames of the window it is given (like the real model) + an MFBank-style carry residual."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Conv2d(3, 4, 3, padding=1)
        self.decoder = nn.Conv2d(4, 1, 1)
        self.occ = nn.Linear(4, 1)

    def forward(self, x, pm):
        B, T, _, H, W = x.shape
        f = torch.tanh(self.enc(x.flatten(0, 1))).view(B, T, 4, H, W)
        f = f + f.mean(1, keepdim=True)                               # temporal mixing inside the window
        ml = self.decoder(f.flatten(0, 1)).view(B, T, 1, H, W) + pm[:, None]
        return {"mask_logits": ml, "occ_logits": self.occ(f.mean((-1, -2)))}


def test_causal_proof_rollout_endpoint_toy():
    torch.manual_seed(0)
    cfg = small_cfg(img=32, native=64, ann=16, T=10, window=4)
    clip = M.make_clip(cfg, 1)
    m = _ToyCausalSeg()
    P8.freeze_for_endpoint_training_(m)
    ro = P8.CausalRecoveryRollout(m, P8.RolloutConfig(window=4, amp_dtype=None, stride=16))
    mixer = P8.DAggerMaskMixer(p_start=0.5, p_end=0.5, decay_steps=1, seed=0)
    r = M.causal_proof_rollout_endpoint(m, ro, clip, 5, mixer)
    assert r["pass"], r
    assert r["max_frame_index_read"] <= 5 and r["future_frame_grad_max_abs"] == 0.0 and r["past_frame_grad_nonzero"]
    assert r["rollout_calls"] == 4 and r["n_grad_tensors"] >= 1
    assert r["perturbed"]["windows_bit_identical"] and r["control_repeat"]["trainable_grads_bit_identical"]


def test_causal_proof_detects_leak():
    """Negative control: a window builder that peeks one frame into the future fails the proof."""
    torch.manual_seed(0)
    cfg = small_cfg(img=32, native=64, ann=16, T=10, window=4)
    clip = M.make_clip(cfg, 1)
    m = _ToyCausalSeg()
    P8.freeze_for_endpoint_training_(m)
    ro = P8.CausalRecoveryRollout(m, P8.RolloutConfig(window=4, amp_dtype=None, stride=16))

    def leaky(frames, t):
        idx = torch.tensor(P8.window_indices(t, 4, "recent")[:-1] + [min(t + 1, frames.shape[1] - 1)])
        return frames.index_select(1, idx)

    ro._window = leaky
    mixer = P8.DAggerMaskMixer(p_start=0.5, p_end=0.5, decay_steps=1, seed=0)
    r = M.causal_proof_rollout_endpoint(m, ro, clip, 5, mixer)
    assert not r["pass"]
    assert not r["perturbed"]["endpoint_loss_bit_identical"] or r["future_frame_grad_max_abs"] > 0.0


# ----------------------------------------------------------------------------- spill-audit attribution


def test_kernel_attribution(tmp_path):
    base = "b300_400m_scratch" + os.sep
    assert M.kernel_family("triton_red_fused_x_1", []) == "inductor_generated"
    assert M.kernel_family("_k", [base + "src/a.py"]) == "baseline_second_opt"
    assert M.kernel_family("_k", [base + "src/a.py", "gb300_speedup_lab/x/a.py"]) == "baseline_second_opt+lab_copy"
    assert M.kernel_family("_k", ["gb300_speedup_lab/x/g14_k.py"]) == "gb300_lab:g14_k.py"
    assert M.kernel_family("_k", []) == "unknown"
    root = os.path.dirname(os.path.dirname(HERE))
    src = M.kernel_sources(["_g14_dau32_kernel", "triton_poi_x"], root)
    assert src["_g14_dau32_kernel"] == ["gb300_speedup_lab/walnut_h4k4_lab/g14_gmoe_bwd_sm103.py"]
    assert "triton_poi_x" not in src
    empty = M.audit_compiled_ptx(str(tmp_path))
    assert empty["n_ptx"] == 0 and not empty["spilling_outside_baseline"]


def test_branch_targets_trap():
    ptx = "\n".join([
        "ld.global.u32 %r1, [%rd1];", "setp.ne.s32 %p1, %r1, 0;", "@%p1 bra $L__BB0_2;", "bar.sync 0;",
        "$L__BB0_1:", "ret;", "$L__BB0_2:", "mov.u64 %rd2, 0;", "call.uni __assertfail, (param0);", "trap;",
        "$L__BB0_3:", "bar.sync 0;", "ret;"])
    assert M._branch_targets_trap(ptx, "@%p1 bra $L__BB0_2;")
    assert not M._branch_targets_trap(ptx, "@%p1 bra $L__BB0_1;")
    assert not M._branch_targets_trap(ptx, "@%p1 bra $L__BB0_3;")


def test_prerun_cache_hashes(tmp_path):
    import time as _t
    old = tmp_path / "triton_old" / "HASHA"
    old.mkdir(parents=True)
    (old / "k_a.ptx").write_text("x")
    mine = tmp_path / "triton_g15_mine" / "HASHB"
    mine.mkdir(parents=True)
    (mine / "k_b.ptx").write_text("x")
    late = tmp_path / "triton_other" / "HASHC"
    late.mkdir(parents=True)
    (late / "k_c.ptx").write_text("x")
    cut = _t.time() + 100
    os.utime(late / "k_c.ptx", (cut + 100, cut + 100))          # written after the run started -> not pre-run
    names = {}
    h = M.prerun_cache_hashes(str(tmp_path), cut, names_out=names)
    assert h == {"HASHA": "triton_old"} and names == {"k_a": "triton_old"}


# ----------------------------------------------------------------------------- live 400M artifact


@pytest.mark.skipif(not os.path.exists(ARTIFACT), reason="full 400M run artifact not present")
def test_full_run_artifact_gates():
    res = json.load(open(ARTIFACT))
    g = res["gates"]
    assert g["steps"] == 100 and res["config"]["fast_stack"] is True
    assert g["endpoint_grad_nonfinite_steps"] == 0 and g["loss_nonfinite"] == 0 and g["controller_nonfinite"] == 0
    assert g["regret_nonfinite"] == 0 and g["controller_updates"] > 0
    assert g["budget_ok"] and g["budget_max_prefix_ratio"] <= 1.20 + 1e-9
    assert g["causal_rollout_endpoint_pass"] and g["causal_future_frame_grad_max_abs"] == 0.0
    assert g["causal_controller_max_abs"] == 0.0
    assert g["void_never_gt"] and g["void_endpoint_loss"] == 0.0 and g["void_endpoint_grad_max_abs"] == 0.0
    assert g["void_halos"]["halo_frames"] == 0 and g["void_halos"]["void_set_mismatch"] == 0
    assert res["dynamo"]["graph_breaks"] == 0
    assert res["build"]["ema_alias"]["n_aliased_callables"] == 0 and res["build"]["ema_alias"]["shared_param_storage"] == 0
    pa = res["ptx_audit"]
    assert pa["n_ptx"] > 0 and pa["errors"] == 0 and pa["new_kernels_added_by_g15_b1"] == 0
    assert not pa["spilling_outside_baseline"] and not pa["scan_findings_unwaived"]
    assert not pa["float_atomics_outside_baseline"]
    assert res["files_sha256"] == M.files_sha256() and res["files_sha256_audit_matches_run"]
    vi = res["proofs"]["void_isolation"]
    assert vi["injected_set_equals_nonvoid_set"] and vi["injected_on_void"] == []
    for k in ("bc", "action_value", "bandit", "grpo", "online_grpo", "online_grpo_final_heldin"):
        assert k in res["benchmark"]["gate"] and k in res["benchmark"]["compute"]
    assert sum(x["used_gt"] for x in res["steps_log"]) > 0          # DAgger active in the endpoint rollouts
    assert len(res["trajectories"]["loss"]) == 100
