"""Bug-gate suite for Task G11-C (`g11_phase8_causal_recovery_mfbank_carry.py`).

CPU (mini SlimB/IC2 CorrHyena4DV3 with the real `SelfBootstrappedMultiFrameBank`):
  1. hygiene; 2. zero-init bit identity (outputs + every original grad `torch.equal`) / carry effect / sanitizing /
  reversible + idempotent + buried pass-through / multi-object expand; 3. causal windows; 4. DAgger mixer
  (deterministic, schedule, void never GT, detached); 5. rollout strict causality (future perturbation -> exact
  same state & endpoint loss), zero grad bleed through history, endpoint grad scope; 6. endpoint loss void
  isolation + DDP-average proof; 7. regret replay 50/50 + EMA helpers.
GPU: 200-frame BF16 rollout (0 B drift, 0 non-finite, causality), `torch.compile(fullgraph=True)` of the patched bank
  + loss, `DDP(static_graph=True)` endpoint training, ptxas 0/0/0 B (-O3 + RA2) + 0 divergent barriers on every
  compiled kernel.
CLI: `--mode bench --out <json>` (128M student, 200-frame BF16 streams; written to the G11 bench JSON).
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as g11

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("G11_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g11"))
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _helpers() -> Any:
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import test_stateful_streaming_128m as h
    finally:
        if prev is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev
    return h


H = _helpers()


def _mini(seed: int = 1, t_len: int = 8) -> nn.Module:
    m = H._build_mini_corrgdn2(img_size=64, t_len=t_len, use_mf_bank=True, seed=seed)
    H._activate_zero_init_weights(m, seed=seed)
    return m.eval()


def _clip(B: int = 2, T: int = 8, S: int = 64, seed: int = 2, dev: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, T, 3, S, S, generator=g).to(dev), H._make_prompt_mask(B, S, S, seed=seed).to(dev)


def _grads(m: nn.Module, fr: torch.Tensor, pm: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    m.train()
    m.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    out = m(fr, pm, return_aux=True)
    loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
    loss.backward()
    m.eval()
    return ({k: v.detach().clone() for k, v in out.items() if isinstance(v, torch.Tensor)},
            {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None})


# =============================================================================
# 1-2. hygiene, zero-init identity, carry semantics, patcher
# =============================================================================


def test_source_hygiene() -> None:
    src = Path(g11.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "/.gemini/"):
        assert bad not in src, bad
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert all(m.split(".")[0] in ("torch", "copy", "dataclasses", "math", "types", "typing", "__future__") for m in mods), mods


def test_zero_init_bit_identity_outputs_and_grads() -> None:
    m = _mini()
    fr, pm = _clip()
    out0, g0 = _grads(m, fr, pm)
    with torch.no_grad():
        ev0 = m(fr, pm)["mask_logits"]
    rep = g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    assert rep["patched"] and rep["carry_params"] == 3 * rep["out_dim"] + rep["out_dim"]
    c = g11.get_mfbank_mask_carry(m)
    c.set_carry(torch.rand(2, 4, 4), torch.ones(2))           # a LIVE carry: still exact identity at init
    with torch.no_grad():
        assert torch.equal(m(fr, pm)["mask_logits"], ev0)
    out1, g1 = _grads(m, fr, pm)
    for k in out0:
        assert torch.equal(out1[k], out0[k]), k
    for n in g0:
        assert torch.equal(g1[n], g0[n]), n
    assert set(g1) - set(g0) <= {"mid_corr_block.mf_bank.g11_mask_carry.gamma", "mid_corr_block.mf_bank.g11_mask_carry.proj.weight"}
    assert "mid_corr_block.mf_bank.g11_mask_carry.gamma" in g1          # gamma is live (learns from step 0)
    assert float(g1.get("mid_corr_block.mf_bank.g11_mask_carry.proj.weight", torch.zeros(1)).abs().max()) == 0.0


def test_carry_effect_detached_and_sanitized() -> None:
    m = _mini()
    fr, pm = _clip()
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    c = g11.get_mfbank_mask_carry(m)
    with torch.no_grad():
        c.gamma.fill_(0.5)
        c.set_carry(torch.zeros(2, 4, 4), torch.zeros(2))
        cold = m(fr, pm)["mask_logits"]
        c.set_carry(torch.ones(2, 4, 4), torch.ones(2))
        warm = m(fr, pm)["mask_logits"]
    assert float((warm - cold).abs().max()) > 1e-5
    src = torch.rand(2, 1, 4, 4, requires_grad=True)
    c.set_carry(src * 2.0, torch.tensor([1.0, 1.0]))
    assert not c.carry_mask.requires_grad and float(c.carry_mask.max()) <= 1.0
    bad = torch.rand(2, 4, 4)
    bad[1, 0, 0] = float("nan")
    c.set_carry(bad, torch.ones(2))
    assert torch.equal(c.carry_valid, torch.tensor([1.0, 0.0])) and torch.isfinite(c.carry_mask).all()
    assert float(c.carry_mask[1].abs().max()) == 0.0
    with pytest.raises(ValueError, match="rows"):
        c.set_carry(torch.rand(2, 4, 4), torch.ones(3))
    assert set(n for n, _ in c.named_buffers()) == {"carry_mask", "carry_valid"} and not c.state_dict().keys() - {"gamma", "proj.weight"}


def test_multi_object_expand_and_resize() -> None:
    c = g11.MFBankMaskCarry(8)
    with torch.no_grad():
        c.gamma.fill_(1.0)
    c.set_carry(torch.stack([torch.zeros(4, 4), torch.ones(4, 4)]), torch.ones(2))
    r = c.residual(4, 4, 4, torch.float32)                    # K = 2 objects per sample, (b, k) row order
    assert r.shape == (4, 1, 4, 4, 8)
    assert torch.equal(r[0], r[1]) and torch.equal(r[2], r[3]) and not torch.equal(r[0], r[2])
    r2 = c.residual(2, 2, 2, torch.float32)                   # carry resized (area) to the bank grid
    assert r2.shape == (2, 1, 2, 2, 8) and torch.allclose(r2[1], r[2][:, :2, :2])
    assert float(c.residual(3, 4, 4, torch.float32).abs().max()) == 0.0   # incompatible batch -> cold-start zeros


def test_patch_idempotent_reversible_and_buried_passthrough() -> None:
    m = _mini()
    fr, pm = _clip()
    with torch.no_grad():
        ref = m(fr, pm)["mask_logits"]
    keys0 = list(m.state_dict())
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    assert g11.patch_walnut_h4k4_mfbank_mask_carry(m).get("already")
    bank = m.mid_corr_block.mf_bank
    with torch.no_grad():
        g11.get_mfbank_mask_carry(m).gamma.fill_(0.7)
        g11.get_mfbank_mask_carry(m).set_carry(torch.ones(2, 4, 4), torch.ones(2))
    ours = bank.__dict__["forward"]
    calls = []

    def outer(*a: Any, **k: Any) -> Any:  # a later wrapper layered on top of ours
        calls.append(1)
        return ours(*a, **k)

    bank.forward = outer
    rep = g11.unpatch_walnut_h4k4_mfbank_mask_carry(m)
    assert rep["unpatched"] and not rep["restored_forward"]          # buried: chain kept, residual disabled
    with torch.no_grad():
        assert torch.equal(m(fr, pm)["mask_logits"], ref) and calls
    assert list(m.state_dict()) == keys0
    bank.forward = ours                                              # the outer layer leaves
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)                       # re-activates the buried layer in place
    assert bank.__dict__["forward"] is ours
    g11.unpatch_walnut_h4k4_mfbank_mask_carry(m)
    assert "forward" not in bank.__dict__ and g11._TAG not in bank.__dict__ and list(m.state_dict()) == keys0
    with torch.no_grad():
        assert torch.equal(m(fr, pm)["mask_logits"], ref)
    with pytest.raises(ValueError, match="mf_bank"):
        g11.patch_walnut_h4k4_mfbank_mask_carry(nn.Linear(2, 2))


# =============================================================================
# 3-4. causal windows, DAgger
# =============================================================================


@pytest.mark.parametrize("policy", ["recent", "spread"])
def test_window_indices_causal_fixed_length(policy: str) -> None:
    for W in (2, 3, 8, 16):
        for t in range(0, 64):
            idx = g11.window_indices(t, W, policy)
            assert len(idx) == W and idx[0] == 0 and idx[-1] == t and all(0 <= i <= t for i in idx)
            assert idx[1:] == sorted(idx[1:])
    with pytest.raises(ValueError):
        g11.window_indices(5, 1)


def test_dagger_mixer_schedule_determinism_void_never_gt() -> None:
    mx = g11.DAggerMaskMixer(p_start=1.0, p_end=0.0, decay_steps=100, seed=3)
    assert mx.p_gt(0) == 1.0 and mx.p_gt(50) == 0.5 and mx.p_gt(500) == 0.0
    assert torch.equal(mx.draws(64, 10, 4), mx.draws(64, 10, 4)) and not torch.equal(mx.draws(64, 10, 4), mx.draws(64, 10, 5))
    pred = torch.full((6, 4, 4), 0.25, requires_grad=True)
    gt = torch.ones(6, 4, 4)
    gt[0, 0, 0] = float("nan")
    void = torch.tensor([0, 1, 0, 1, 0, 0])
    m_all, v_all, used = g11.DAggerMaskMixer(p_start=1.0, decay_steps=0).mix(pred, gt, void, step=0, t=1)
    assert torch.equal(used, ~void.bool()) and torch.equal(v_all, 1.0 - void.float())
    assert torch.equal(m_all[1], pred[1].detach()) and torch.equal(m_all[2], gt[2]) and float(m_all[0, 0, 0]) == 0.0
    assert not m_all.requires_grad
    m0, _, used0 = g11.DAggerMaskMixer(p_start=0.0, decay_steps=0).mix(pred, gt, void, step=0, t=1)
    assert not used0.any() and torch.equal(m0, pred.detach())
    frac = float(g11.DAggerMaskMixer(p_start=0.5, decay_steps=0, seed=1).draws(20000, 7, 2).float().mean())
    assert abs(frac - 0.5) < 0.02


# =============================================================================
# 5. rollout causality, grad bleed, endpoint scope
# =============================================================================


def _rollout_setup(T: int = 12) -> tuple[nn.Module, g11.CausalRecoveryRollout, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = _mini(t_len=4)
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    with torch.no_grad():
        g11.get_mfbank_mask_carry(m).gamma.fill_(0.5)
    ro = g11.CausalRecoveryRollout(m, g11.RolloutConfig(window=4, mem_policy="recent", amp_dtype=None))
    fr, pm = _clip(T=T, seed=5)
    tgt = (torch.rand(2, T, 1, 64, 64, generator=torch.Generator().manual_seed(6)) > 0.6).float()
    return m, ro, fr, pm, tgt


def test_rollout_strict_causality_and_endpoint_future_invariance() -> None:
    m, ro, fr, pm, tgt = _rollout_setup()
    mx = g11.DAggerMaskMixer(p_start=0.5, decay_steps=0, seed=2)
    void = torch.zeros(2, 12)
    void[1, 4] = 1.0
    st_a = ro.rollout(fr, pm, 9, gt_masks=tgt, frame_void=void, mixer=mx, step=3)
    fr_b, tgt_b = fr.clone(), tgt.clone()
    fr_b[:, 9:] = torch.rand_like(fr_b[:, 9:])                      # frames >= t_end are never read by the rollout
    tgt_b[:, 9:] = 1.0 - tgt_b[:, 9:]
    st_b = ro.rollout(fr_b, pm, 9, gt_masks=tgt_b, frame_void=void, mixer=mx, step=3)
    assert torch.equal(st_a.carry_mask, st_b.carry_mask) and torch.equal(st_a.last_pred_s16, st_b.last_pred_s16)
    assert st_a.n_calls == 8 and torch.equal(st_a.carry_valid, torch.ones(2))
    fr_c = fr.clone()
    fr_c[:, 10:] = torch.rand_like(fr_c[:, 10:])                    # endpoint at 9 never reads > 9
    l_a, _ = ro.endpoint_step(fr, pm, st_a, tgt, backward=False)
    l_c, _ = ro.endpoint_step(fr_c, pm, st_a, tgt, backward=False)
    assert torch.equal(l_a, l_c)
    fr_d = fr.clone()
    fr_d[:, 3] = torch.rand_like(fr_d[:, 3])  # a PAST frame outside the last window still reaches t=8 via the carry chain
    st_p = ro.rollout(fr, pm, 9)
    assert not torch.equal(ro.rollout(fr_d, pm, 9).last_pred_s16, st_p.last_pred_s16)


def test_endpoint_grad_scope_and_zero_grad_bleed_through_history() -> None:
    m, ro, fr, pm, tgt = _rollout_setup()
    st = ro.rollout(fr, pm, 9, gt_masks=tgt, mixer=g11.DAggerMaskMixer(p_start=0.5, decay_steps=0))
    assert not st.carry_mask.requires_grad and not st.last_pred_s16.requires_grad
    rg0 = {n: p.requires_grad for n, p in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    frx = fr.clone().requires_grad_(True)
    loss, parts = ro.endpoint_step(frx, pm, st, tgt)
    assert torch.isfinite(loss) and float(loss) > 0
    got = {n for n, p in m.named_parameters() if p.grad is not None}
    assert got and all(g11.default_endpoint_trainable(n) for n in got)
    assert any(n.startswith("decoder.occ_head") for n in got) and any("g11_mask_carry.gamma" in n for n in got)
    assert {n: p.requires_grad for n, p in m.named_parameters()} == rg0          # scope toggling restored
    win = set(g11.window_indices(9, 4, "recent"))
    per_frame = frx.grad.abs().sum(dim=(0, 2, 3, 4))
    assert all(float(per_frame[i]) == 0.0 for i in range(12) if i not in win)   # no grad through the rollout history
    assert float(per_frame[9]) > 0.0


def test_freeze_helper_for_ddp_scope() -> None:
    m = _mini()
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    kept = g11.freeze_for_endpoint_training_(m)
    assert kept and all(g11.default_endpoint_trainable(n) for n in kept)
    assert all(p.requires_grad == (n in kept) for n, p in m.named_parameters())


# =============================================================================
# 6. endpoint loss: unknown_void isolation + global denominators
# =============================================================================


def _ep_inputs(seed: int, B: int = 4, S: int = 16):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, 1, 1, S, S, generator=g) * 2.0, (torch.rand(B, 1, 1, S, S, generator=g) > 0.6).float(),
            torch.randn(B, 1, 1, generator=g), (torch.rand(B, 1, S, S, generator=g) > 0.9).float())


def _ep(lg, tg, ol, **kw):
    x = lg.detach().clone().requires_grad_(True)
    o = ol.detach().clone().requires_grad_(True)
    loss, _ = g11.endpoint_recovery_loss(x, tg, occ_logits=o, **kw)
    loss.backward()
    return loss.detach(), x.grad, o.grad


def test_endpoint_loss_void_isolation() -> None:
    lg, tg, ol, ign = _ep_inputs(0)
    lg_m, tg_m, ol_m = lg.clone(), tg.clone(), ol.clone()
    lg_m[3], tg_m[3], ol_m[3] = float("nan"), float("nan"), float("inf")           # garbage in the void endpoint
    fv = torch.tensor([0.0, 0.0, 0.0, 1.0])
    l_m, gx_m, go_m = _ep(lg_m, tg_m, ol_m, ignore_pixel_mask=ign, frame_void=fv)
    l_v, gx_v, go_v = _ep(lg[:3], tg[:3], ol[:3], ignore_pixel_mask=ign[:3])
    assert torch.isfinite(l_m) and torch.isfinite(gx_m).all() and torch.isfinite(go_m).all()
    torch.testing.assert_close(l_m, l_v, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gx_m[:3], gx_v, atol=1e-7, rtol=1e-6)
    assert float(gx_m[3].abs().max()) == 0.0 and float(go_m[3].abs().max()) == 0.0
    tg_255 = tg.clone()
    tg_255[0, 0, 0, :4, :5] = 255.0                                                  # void_255 labels == ignore mask
    ign_255 = torch.zeros_like(ign)
    ign_255[0, 0, :4, :5] = 1.0
    a = _ep(lg, tg_255, ol)
    b = _ep(lg, tg, ol, ignore_pixel_mask=ign_255)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    l0, gx0, go0 = _ep(lg, tg, ol, frame_void=torch.ones(4))                        # all-void batch
    assert float(l0) == 0.0 and float(gx0.abs().max()) == 0.0 and float(go0.abs().max()) == 0.0


def test_endpoint_loss_global_denominators_match_ddp_average() -> None:
    lg, tg, ol, ign = _ep_inputs(1)
    fv = torch.tensor([0.0, 1.0, 0.0, 0.0])
    l_all, gx_all, go_all = _ep(lg, tg, ol, ignore_pixel_mask=ign, frame_void=fv)
    parts = [slice(0, 1), slice(1, 4)]
    dens = []
    for sl in parts:
        _, info = g11.endpoint_recovery_loss(lg[sl], tg[sl], occ_logits=ol[sl], ignore_pixel_mask=ign[sl], frame_void=fv[sl])
        dens.append(info["den"])
    den_sum = dens[0] + dens[1]
    gx, go = [], []
    for sl in parts:
        _, a, b = _ep(lg[sl], tg[sl], ol[sl], ignore_pixel_mask=ign[sl], frame_void=fv[sl],
                      ddp_denoms_override=den_sum, ddp_world_size_override=2)
        gx.append(a)
        go.append(b)
    torch.testing.assert_close(torch.cat(gx) / 2.0, gx_all, atol=1e-9, rtol=1e-5)
    torch.testing.assert_close(torch.cat(go) / 2.0, go_all, atol=1e-9, rtol=1e-5)


# =============================================================================
# 7. regret replay + EMA
# =============================================================================


def test_regret_replay_50_50_deterministic_void_excluded() -> None:
    uni = [(v, t) for v in range(10) for t in (50, 100, 150)]
    rs = g11.RegretReplaySampler(uni, capacity=8, seed=4)
    lc = torch.arange(30, dtype=torch.float32)
    le = torch.zeros(30)
    le[5] = float("nan")
    reg = g11.endpoint_regret(lc, le)
    assert float(reg[5]) == float("-inf")
    void = [k[0] == 9 for k in uni]
    rs.update(uni, reg, void=void)
    assert len(rs.regret) == 8 and all(k[0] != 9 for k in rs.regret)
    keys, hard = rs.sample(10, step=17)
    assert len(keys) == 10 and hard == [True] * 5 + [False] * 5
    top = [k for k, _ in sorted(((k, float(r)) for k, r in zip(uni, reg) if k[0] != 9), key=lambda kv: -kv[1])[:5]]
    assert keys[:5] == top
    assert all(k[0] != 9 for k in keys)
    assert rs.sample(10, step=17) == (keys, hard) and rs.sample(10, step=18)[0][5:] != keys[5:]
    empty = g11.RegretReplaySampler(uni, seed=1)
    k2, h2 = empty.sample(6, step=0)
    assert len(k2) == 6 and not any(h2)


def test_ema_helpers() -> None:
    a, b = nn.Linear(3, 3), nn.Linear(3, 3)
    ref = [p.detach().clone() for p in a.parameters()]
    g11.ema_update_(a, b, 0.9)
    for pa, r, pb in zip(a.parameters(), ref, b.parameters()):
        torch.testing.assert_close(pa, 0.9 * r + 0.1 * pb)
    m = _mini()
    fr, pm = _clip()
    sym_f = torch.cat([fr[..., :32], fr[..., :32].flip(-1)], dim=-1)
    sym_p = torch.cat([pm[..., :32], pm[..., :32].flip(-1)], dim=-1)
    mv = g11.ema_multiview_logits(m, sym_f, sym_p, amp_dtype=None)
    one = g11.ema_multiview_logits(m, sym_f, sym_p, views=("none",), amp_dtype=None)
    assert mv.shape == one.shape == (2, 8, 1, 64, 64) and torch.isfinite(mv).all()


# =============================================================================
# audit fixes (#2299): void GT injection, multi-object rows, EMA by name, presence gating, touch overflow
# =============================================================================


class _DummyBank(nn.Module):
    out_dim = 4

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, x_mid, phi, pm, occ_stats_in=None):  # never called by the stub model
        return {"dense": x_mid}


class _StubMO(nn.Module):
    """K-object stand-in with a real carry mount point: object k logits = (k + 1) * head(frames)."""

    def __init__(self, K: int = 2) -> None:
        super().__init__()
        self.mid_corr_block = nn.Module()
        self.mid_corr_block.mf_bank = _DummyBank()
        self.decoder = nn.Module()
        self.decoder.head = nn.Linear(3, 1)
        self.K = K

    def forward(self, frames: torch.Tensor, prompt: torch.Tensor, **kw: Any) -> dict[str, Any]:
        base = self.decoder.head(frames.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)       # [B, T, 1, H, W]
        ml = torch.cat([base * float(k + 1) for k in range(self.K)], dim=2)                  # [B, T, K, H, W]
        return {"mask_logits": ml, "occ_logits": ml.mean(dim=(-2, -1)), "huge": base * 0.0 + 3.0e38}


def test_gt_to_stride16_void_pixels_take_student_probability() -> None:
    gt = torch.zeros(1, 1, 32, 32)
    gt[0, 0, :16, :16] = 255.0                    # void_255 block (cell (0, 0) at stride 16)
    gt[0, 0, 16:, :16] = float("nan")             # NaN block (cell (1, 0))
    gt[0, 0, :16, 16:] = 1.0                      # labelled FG (cell (0, 1)), but ignored below
    fb = torch.full((1, 1, 32, 32), 0.25)
    ign = torch.zeros(1, 32, 32)
    ign[0, :16, 16:] = 1.0
    g = g11.gt_to_stride16(gt, fb, 2, 2, ign)
    assert torch.equal(g, torch.tensor([[[0.25, 0.25], [0.25, 0.0]]]))
    m, v, used = g11.DAggerMaskMixer(p_start=1.0, decay_steps=0).mix(torch.full((1, 2, 2), 0.25), g, None, step=0, t=1)
    assert bool(used.all()) and float(m.max()) == 0.25          # a void block never becomes a 1.0 FG carry


def test_multi_object_rollout_per_object_carry_rows() -> None:
    torch.manual_seed(0)
    m = _StubMO(K=2)
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    ro = g11.CausalRecoveryRollout(m, g11.RolloutConfig(window=3, amp_dtype=None))
    fr = torch.rand(2, 6, 3, 32, 32)
    pm = torch.zeros(2, 1, 32, 32)
    st = ro.rollout(fr, pm, 5)
    assert st.carry_mask.shape == (4, 2, 2) and st.carry_valid.shape == (4,)
    with torch.no_grad():
        ml = m(fr[:, [0, 3, 4]], pm)["mask_logits"][:, -1]                                   # [B, K, H, W]
    exp = torch.nn.functional.adaptive_avg_pool2d(torch.sigmoid(ml).reshape(4, 1, 32, 32), (2, 2))[:, 0]
    assert torch.equal(st.carry_mask, exp) and not torch.equal(st.carry_mask[0], st.carry_mask[1])
    gt = (torch.rand(2, 6, 2, 32, 32) > 0.5).float()
    void = torch.zeros(2, 6)
    void[1, 4] = 1.0
    st2 = ro.rollout(fr, pm, 5, gt_masks=gt, frame_void=void, mixer=g11.DAggerMaskMixer(p_start=1.0, decay_steps=0))
    assert torch.equal(st2.carry_valid, torch.tensor([1.0, 1.0, 0.0, 0.0]))                  # void sample -> both objects
    gpool = torch.nn.functional.adaptive_avg_pool2d(gt[:, 4].reshape(4, 1, 32, 32), (2, 2))[:, 0]
    assert torch.equal(st2.carry_mask[:2], gpool[:2]) and int(st2.used_gt) == 4 * 4 - 2  # 4 calls x 4 (b, k) rows, minus the void sample at t=4
    tgt = gt
    loss, parts = ro.endpoint_step(fr, pm, st2, tgt)                                          # K>1 endpoint rows
    assert torch.isfinite(loss) and float(parts["den"][2]) == 4.0
    c = g11.get_mfbank_mask_carry(m)                    # #2313 P3: B*K cold start -> buffer never re-bound
    for kw in ({"num_objects": 2}, {"gt_masks": gt}):
        ptrs = []
        st3 = ro.rollout(fr, pm, 5, on_call=lambda t, o: ptrs.append((c.carry_mask.data_ptr(), tuple(c.carry_mask.shape))), **kw)
        assert len(ptrs) == 4 and len(set(ptrs)) == 1 and ptrs[0][1] == (4, 2, 2), ptrs
        if "num_objects" in kw:
            assert torch.equal(st3.carry_mask, st.carry_mask)                                # same result as B-row cold start


def test_touch_term_never_overflows_and_presence_gating() -> None:
    m = _StubMO(K=1)
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    ro = g11.CausalRecoveryRollout(m, g11.RolloutConfig(window=3, amp_dtype=None))
    fr = torch.rand(2, 6, 3, 32, 32)
    pm = torch.zeros(2, 1, 32, 32)
    tgt = (torch.rand(2, 6, 1, 32, 32) > 0.5).float()
    st = ro.rollout(fr, pm, 5)
    loss, _ = ro.endpoint_step(fr, pm, st, tgt)              # "huge" (3e38 x 1024 px) output gets the zero touch
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.decoder.parameters())
    lg = torch.randn(2, 1, 1, 8, 8)
    ol = torch.randn(2, 1, 1, requires_grad=True)
    ign = torch.zeros(2, 1, 8, 8)
    ign[1] = 1.0                                             # frame not void but every pixel ignored
    l, info = g11.endpoint_recovery_loss(lg, (torch.rand(2, 1, 1, 8, 8) > 0.5).float(), occ_logits=ol, ignore_pixel_mask=ign)
    l.backward()
    assert float(ol.grad[1].abs().max()) == 0.0 and float(info["den"][2]) == 1.0


def test_ema_update_by_name_strict_and_carry_state_untouched() -> None:
    a, b = _StubMO(), _StubMO()
    g11.patch_walnut_h4k4_mfbank_mask_carry(b)
    with pytest.raises(ValueError, match="parameter mismatch"):
        g11.ema_update_(a, b, 0.9)                           # deep-copied BEFORE the patch: refuse, never mis-pair
    g11.patch_walnut_h4k4_mfbank_mask_carry(a)
    g11.get_mfbank_mask_carry(a).set_carry(torch.ones(1, 2, 2), torch.ones(1))
    g11.get_mfbank_mask_carry(b).set_carry(torch.zeros(3, 2, 2), torch.zeros(3))
    ref = {n: p.detach().clone() for n, p in a.named_parameters()}
    g11.ema_update_(a, b, 0.5)
    pb = dict(b.named_parameters())
    for n, p in a.named_parameters():
        torch.testing.assert_close(p, 0.5 * ref[n] + 0.5 * pb[n])
    assert g11.get_mfbank_mask_carry(a).carry_mask.shape == (1, 2, 2)      # per-stream state never copied
    fr, pm = torch.rand(1, 3, 3, 32, 32), torch.zeros(1, 1, 32, 32)
    g11.ema_multiview_logits(a, fr, pm, amp_dtype=None)
    assert torch.equal(g11.get_mfbank_mask_carry(a).carry_mask, torch.ones(1, 2, 2))   # carry restored after TTA


def test_ema_stale_carry_never_injected() -> None:
    """#2306 P3: an EMA deep-copied after a rollout must not inject the stale model carry into the reference."""
    m = _mini()
    fr, pm = _clip()
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    c = g11.get_mfbank_mask_carry(m)
    with torch.no_grad():
        c.gamma.fill_(0.5)
        c.proj.weight.normal_(0.0, 0.5)
    stale = torch.rand(2, 4, 4, generator=torch.Generator().manual_seed(9))
    c.set_carry(stale, torch.ones(2))                                     # a live rollout carry on the student
    ema = g11.make_ema(m)
    ce = g11.get_mfbank_mask_carry(ema)
    assert ce.carry_mask.numel() == 0 and not any(p.requires_grad for p in ema.parameters()) and not ema.training
    assert torch.equal(c.carry_mask, stale)                               # the student's carry is untouched
    clean = g11.ema_multiview_logits(ema, fr, pm, amp_dtype=None)
    ce.set_carry(stale, torch.ones(2))                                    # e.g. a plain deepcopy that inherited it
    assert torch.equal(g11.ema_multiview_logits(ema, fr, pm, amp_dtype=None), clean)   # default "clear" ignores it
    kept = g11.ema_multiview_logits(ema, fr, pm, amp_dtype=None, carry_mode="keep")
    assert float((kept - clean).abs().max()) > 1e-5                      # the carry is live, so "clear" is meaningful
    assert torch.equal(ce.carry_mask, stale) and torch.equal(ce.carry_valid, torch.ones(2))   # restored either way
    with pytest.raises(ValueError, match="carry_mode"):
        g11.ema_multiview_logits(ema, fr, pm, amp_dtype=None, carry_mode="bogus")


_DDP_WS2_INNER = r"""
import dataclasses, json, os, torch, torch.distributed as dist, torch.nn as nn
from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as g11
from gb300_speedup_lab.walnut_h4k4_lab import test_stateful_streaming_128m as H
rank, mode = int(os.environ['RANK']), os.environ['G11_MODE']
dist.init_process_group('gloo', rank=rank, world_size=2)
m = H._build_mini_corrgdn2(img_size=64, t_len=4, use_mf_bank=True, seed=1)
H._activate_zero_init_weights(m, seed=1)
m.eval()
g11.patch_walnut_h4k4_mfbank_mask_carry(m)
c = g11.get_mfbank_mask_carry(m)
with torch.no_grad():
    c.gamma.fill_(0.5)
g11.freeze_for_endpoint_training_(m)
res = {'rank': rank, 'ignore': sorted(m.__dict__.get('_ddp_params_and_buffers_to_ignore', []))}
if mode == 'unprepared':
    m.__dict__.pop('_ddp_params_and_buffers_to_ignore')
    ddp = nn.parallel.DistributedDataParallel(m, static_graph=True)
    try:
        g11.CausalRecoveryRollout(ddp, g11.RolloutConfig(window=4, amp_dtype=None))
        res['raised'] = False
    except ValueError as e:
        res['raised'] = 'broadcast' in str(e)
    try:                                                               # torch.compile(DDP(m)) is recognised too
        g11.CausalRecoveryRollout(torch.compile(ddp, backend='eager'), g11.RolloutConfig(window=4, amp_dtype=None))
        res['raised'] = False
    except ValueError as e:
        res['raised'] = res['raised'] and 'broadcast' in str(e)
    g11._ddp_carry_not_ignored = lambda _m: []                         # negative control: bypass the guard
    ro = g11.CausalRecoveryRollout(ddp, g11.RolloutConfig(window=4, amp_dtype=None))
else:
    ddp = nn.parallel.DistributedDataParallel(m, static_graph=True)
    ro = g11.CausalRecoveryRollout(ddp, g11.RolloutConfig(window=4, amp_dtype=None))
    ro_c = g11.CausalRecoveryRollout(torch.compile(ddp, backend='eager'), g11.RolloutConfig(window=4, amp_dtype=None))
    res['compiled_ddp_ok'] = ro_c.raw is m and not ro_c.toggle_requires_grad and ro_c.carry is c
if True:
    g = torch.Generator().manual_seed(100 + rank)                    # each rank streams a DIFFERENT video
    fr = torch.rand(2, 10, 3, 64, 64, generator=g)
    pm = H._make_prompt_mask(2, 64, 64, seed=3 + rank)
    tgt = (torch.rand(2, 10, 1, 64, 64, generator=g) > 0.6).float()
    seen = []
    m.mid_corr_block.mf_bank.register_forward_pre_hook(lambda mod, a: seen.append(round(float(c.carry_mask.mean()), 4)))
    for s in range(3):
        st = ro.rollout(fr, pm, 8, gt_masks=tgt)
        fill = 0.1 if rank == 0 else 0.9
        st = dataclasses.replace(st, carry_mask=torch.full_like(st.carry_mask, fill), carry_valid=torch.ones_like(st.carry_valid))
        seen.clear()
        m.zero_grad(set_to_none=True)
        loss, _ = ro.endpoint_step(fr, pm, st, tgt)
        res.setdefault('seen', []).append(seen[-1])
    res['carry_in_ddp_buffers'] = any(b is c.carry_mask or b is c.carry_valid for b in ddp.modules_buffers)
    gs = c.gamma.grad.detach().clone()
    lst = [torch.zeros_like(gs) for _ in range(2)]
    dist.all_gather(lst, gs)
    res['grad_allreduced'] = bool(torch.equal(lst[0], lst[1])) and float(gs.abs().sum()) > 0
dist.destroy_process_group()
print('G11RES ' + json.dumps(res))
"""


@pytest.mark.parametrize("mode", ["prepared", "unprepared"])
def test_ddp_ws2_each_rank_keeps_its_own_carry(mode: str) -> None:
    """#2308 P1: DDP `broadcast_buffers` must never overwrite a rank's carry with rank 0's (CPU gloo, world_size=2)."""
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    procs = []
    for r in range(2):
        env = dict(os.environ, RANK=str(r), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                   G11_MODE=mode, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        procs.append(subprocess.Popen([sys.executable, "-c", _DDP_WS2_INNER], env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, cwd=str(CACHE) if CACHE.is_dir() else None))
    outs = [p.communicate(timeout=600)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(o[-3000:] for o in outs)
    res = [json.loads(next(ln for ln in o.splitlines() if ln.startswith("G11RES "))[7:]) for o in outs]
    want = ["mid_corr_block.mf_bank.g11_mask_carry.carry_mask", "mid_corr_block.mf_bank.g11_mask_carry.carry_valid"]
    assert all(r["ignore"] == want for r in res), res
    if mode == "unprepared":
        assert all(r["raised"] for r in res), res                          # a broadcasting DDP wrapper is rejected
        assert all(r["seen"] == [0.1] * 3 for r in res), res               # negative control: the bug is real
        return
    for r in res:
        assert r["seen"] == [0.1 if r["rank"] == 0 else 0.9] * 3, res        # each rank's bank sees ITS OWN carry
        assert not r["carry_in_ddp_buffers"] and r["grad_allreduced"] and r["compiled_ddp_ok"], res


# =============================================================================
# GPU: 200-frame stream, compile, DDP, ptxas
# =============================================================================


@CUDA
def test_gpu_200_frame_bf16_rollout_zero_drift_finite_causal() -> None:
    dev = torch.device("cuda")
    m = _mini(seed=11, t_len=8).to(dev)
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    with torch.no_grad():
        g11.get_mfbank_mask_carry(m).gamma.fill_(0.5)
    ro = g11.CausalRecoveryRollout(m, g11.RolloutConfig(window=8, mem_policy="spread", amp_dtype=torch.bfloat16))
    T = 201
    fr, pm = _clip(B=2, T=T, seed=12, dev="cuda")
    tgt = (torch.rand(2, T, 1, 64, 64, device=dev) > 0.6).float()
    void = torch.zeros(2, T, device=dev)
    void[0, 50:60] = 1.0
    mem: list[int] = []
    nonfin = torch.zeros((), device=dev)

    def hook(t: int, out: dict) -> None:
        nonlocal nonfin
        nonfin = nonfin + (~torch.isfinite(out["mask_logits"])).sum()
        if t > 12:
            mem.append(torch.cuda.memory_allocated(dev))

    mx = g11.DAggerMaskMixer(p_start=0.7, p_end=0.1, decay_steps=10, seed=5)
    st = ro.rollout(fr, pm, 200, gt_masks=tgt, frame_void=void, mixer=mx, step=4, on_call=hook)
    torch.cuda.synchronize()
    assert float(nonfin) == 0.0 and max(mem) == min(mem), (min(mem), max(mem))
    assert st.n_calls == 199 and torch.isfinite(st.carry_mask).all()
    fr_f = fr.clone()
    fr_f[:, 200:] = torch.rand_like(fr_f[:, 200:])
    st_f = ro.rollout(fr_f, pm, 200, gt_masks=tgt, frame_void=void, mixer=mx, step=4)
    assert torch.equal(st.carry_mask, st_f.carry_mask)
    loss, _ = ro.endpoint_step(fr, pm, st, tgt, frame_void=void)
    assert torch.isfinite(loss)


@CUDA
def test_gpu_compile_fullgraph_and_ddp_static_graph_endpoint_training() -> None:
    dev = torch.device("cuda")
    torch._dynamo.reset()
    m = _mini(seed=21, t_len=4).to(dev)
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    bank = m.mid_corr_block.mf_bank
    c = g11.get_mfbank_mask_carry(m)
    with torch.no_grad():
        c.gamma.fill_(0.3)
    B, T, Hp, Wp = 2, 4, 4, 4
    x_mid = torch.randn(B, T, Hp, Wp, bank.d_in, device=dev)
    phi = torch.randn(B, T, Hp, Wp, max(bank.c_mf, 32), device=dev)
    pm = H._make_prompt_mask(B, 64, 64, seed=3).to(dev)
    c.set_carry(torch.rand(B, Hp, Wp, device=dev), torch.ones(B, device=dev))
    eager = bank(x_mid, phi, pm)["dense"]
    cfn = torch.compile(lambda a, b, p: bank(a, b, p)["dense"], fullgraph=True, dynamic=False)
    torch.testing.assert_close(cfn(x_mid, phi, pm), eager, atol=1e-5, rtol=1e-5)
    c.set_carry(torch.rand(B, Hp, Wp, device=dev), torch.ones(B, device=dev))        # new carry VALUES: no recompile
    from torch._dynamo.utils import counters

    n0 = int(counters["stats"].get("unique_graphs", 0))
    torch.testing.assert_close(cfn(x_mid, phi, pm), bank(x_mid, phi, pm)["dense"], atol=1e-5, rtol=1e-5)
    assert int(counters["stats"].get("unique_graphs", 0)) == n0
    lfn = torch.compile(g11.endpoint_recovery_loss, fullgraph=True, dynamic=False)
    lg = torch.randn(B, 1, 1, 64, 64, device=dev, requires_grad=True)
    tg = (torch.rand(B, 1, 1, 64, 64, device=dev) > 0.5).float()
    l1, _ = lfn(lg, tg, occ_logits=torch.randn(B, 1, 1, device=dev), frame_void=torch.tensor([0.0, 1.0], device=dev), sync_ddp=False)
    l1.backward()
    assert torch.isfinite(lg.grad).all() and float(lg.grad[1].abs().max()) == 0.0
    torch._dynamo.reset()
    # DDP(static_graph=True): frozen non-endpoint scope BEFORE wrapping, 3 rollout + endpoint steps
    g11.freeze_for_endpoint_training_(m)
    did = False
    if not dist.is_initialized():
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        did = True
    try:
        ddp = nn.parallel.DistributedDataParallel(m, device_ids=[dev.index or 0], static_graph=True, find_unused_parameters=False)
        ro = g11.CausalRecoveryRollout(ddp, g11.RolloutConfig(window=4, amp_dtype=torch.bfloat16))
        assert not ro.toggle_requires_grad
        opt = torch.optim.AdamW([p for p in ddp.parameters() if p.requires_grad], lr=1e-3)
        fr, pmk = _clip(B=2, T=10, seed=7, dev="cuda")
        tgt = (torch.rand(2, 10, 1, 64, 64, device=dev) > 0.6).float()
        g0 = c.gamma.detach().clone()
        for s in range(3):
            st = ro.rollout(fr, pmk, 8, gt_masks=tgt, mixer=g11.DAggerMaskMixer(p_start=0.5, decay_steps=0), step=s)
            opt.zero_grad(set_to_none=True)
            loss, _ = ro.endpoint_step(fr, pmk, st, tgt)
            assert torch.isfinite(loss)
            opt.step()
        assert not torch.equal(c.gamma.detach(), g0)
    finally:
        if did and dist.is_initialized():
            dist.destroy_process_group()


_SPILLS_INNER = r"""
import os, torch, glob, json
from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as g11
dev = torch.device('cuda')
c = g11.MFBankMaskCarry(286, device=dev)
with torch.no_grad(): c.gamma.fill_(0.3)
c.set_carry(torch.rand(8, 32, 32, device=dev), torch.ones(8, device=dev))
f = torch.compile(lambda d: d + c.residual(16, 32, 32, d.dtype), fullgraph=True, dynamic=False)
d = torch.randn(16, 8, 32, 32, 286, device=dev, dtype=torch.bfloat16, requires_grad=True)
f(d).float().square().mean().backward()
lf = torch.compile(g11.endpoint_recovery_loss, fullgraph=True, dynamic=False)
for B, S in ((8, 512), (2, 384)):
    lg = torch.randn(B, 1, 1, S, S, device=dev, requires_grad=True)
    loss, _ = lf(lg, (torch.rand(B, 1, 1, S, S, device=dev) > 0.5).float(), occ_logits=torch.randn(B, 1, 1, device=dev),
                 ignore_pixel_mask=(torch.rand(B, 1, S, S, device=dev) > 0.9).float(),
                 frame_void=(torch.arange(B, device=dev) % 3 == 0).float(), sync_ddp=False)
    loss.backward()
torch.cuda.synchronize()
print('INNER_OK')
"""


@CUDA
def test_gpu_ptxas_zero_spills_all_compiled_kernels() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import DEFAULT_FLAG_SETS, ptxas_stats, scan

    root = CACHE / f"spills_{os.getpid()}_{int(time.time())}"
    (root / "triton").mkdir(parents=True)
    (root / "inductor").mkdir(parents=True)
    env = dict(os.environ, TRITON_CACHE_DIR=str(root / "triton"), TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"))
    try:
        _ptxas_audit(root, env, DEFAULT_FLAG_SETS, ptxas_stats, scan)
    finally:
        import shutil

        shutil.rmtree(root, ignore_errors=True)  # fresh per-run cache: never leave scratch behind


def _ptxas_audit(root: Path, env: dict, DEFAULT_FLAG_SETS: Any, ptxas_stats: Any, scan: Any) -> None:
    res = subprocess.run([sys.executable, "-c", _SPILLS_INNER], env=env, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0 and "INNER_OK" in res.stdout, res.stderr[-3000:]
    ptxs = sorted((root / "triton").rglob("*.ptx"))
    assert len(ptxs) >= 4, len(ptxs)
    worst = 0
    for p in ptxs:
        txt = p.read_text()
        assert scan(txt) == [], p.name
        for flags in DEFAULT_FLAG_SETS:
            regs, stack, sst, sld = ptxas_stats(str(p), flag_sets=(flags,), arch="sm_103a", tmp_dir=str(root))
            worst = max(worst, stack, sst, sld)
            assert (stack, sst, sld) == (0, 0, 0), (p.name, flags, regs, stack, sst, sld)
    print(f"  [g11 spills] {len(ptxs)} compiled PTX (incl. autotune candidates) x {len(DEFAULT_FLAG_SETS)} flag sets: 0/0/0 B, 0 barriers")


# =============================================================================
# CLI bench (128M student, 200-frame BF16 streams)
# =============================================================================


def bench(a: argparse.Namespace) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

    dev = torch.device("cuda")
    torch.manual_seed(0)
    res: dict[str, Any] = {}
    with p7.tf32_enabled():
        m = p7.build_phase7_student_128m(dev, img_size=a.img, t_len=a.window, with_qm=False).eval()
        rep = g11.patch_walnut_h4k4_mfbank_mask_carry(m)
        c = g11.get_mfbank_mask_carry(m)
        with torch.no_grad():
            c.gamma.normal_(0.0, 0.05)
        T = a.frames + 1
        g = torch.Generator(device=dev).manual_seed(1)
        fr = torch.rand(a.mbs, T, 3, a.img, a.img, device=dev, generator=g)
        pm = torch.zeros(a.mbs, 1, a.img, a.img, device=dev)
        pm[:, :, a.img // 4: a.img // 2, a.img // 4: a.img // 2] = 1.0
        tgt = (torch.rand(a.mbs, T, 1, a.img, a.img, device=dev, generator=g) > 0.7).float()
        void = torch.zeros(a.mbs, T, device=dev)
        void[0, T // 3: T // 3 + 8] = 1.0
        mx = g11.DAggerMaskMixer(p_start=0.5, p_end=0.1, decay_steps=1000, seed=0)
        ro = g11.CausalRecoveryRollout(m, g11.RolloutConfig(window=a.window, mem_policy="spread", amp_dtype=torch.bfloat16))
        mem: list[int] = []
        times: list[float] = []
        nonfin = torch.zeros((), device=dev)
        last = [time.perf_counter()]

        def hook(t: int, out: dict) -> None:
            nonlocal nonfin
            nonfin = nonfin + (~torch.isfinite(out["mask_logits"])).sum()
            if t > 10:
                mem.append(torch.cuda.memory_allocated(dev))

        ro.rollout(fr[:, :12], pm, 11, gt_masks=tgt[:, :12], frame_void=void[:, :12], mixer=mx)   # warm
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        st = ro.rollout(fr, pm, a.frames, gt_masks=tgt, frame_void=void, mixer=mx, step=10, on_call=hook)
        torch.cuda.synchronize()
        t_roll = time.perf_counter() - t0
        m.zero_grad(set_to_none=True)
        ro.endpoint_step(fr, pm, st, tgt, frame_void=void)          # warm (backward graph / autotune / lazy init)
        torch.cuda.synchronize()
        e0 = time.perf_counter()
        for _ in range(3):
            m.zero_grad(set_to_none=True)
            loss, parts = ro.endpoint_step(fr, pm, st, tgt, frame_void=void)
        torch.cuda.synchronize()
        t_ep = (time.perf_counter() - e0) / 3
        res = {"img": a.img, "mbs": a.mbs, "window": a.window, "frames": a.frames, "carry": rep,
               "rollout_calls": st.n_calls, "rollout_s": round(t_roll, 3), "ms_per_causal_call": round(1e3 * t_roll / st.n_calls, 3),
               "endpoint_step_ms": round(1e3 * t_ep, 2), "steady_vram_drift_bytes": int(max(mem) - min(mem)),
               "steady_vram_mib": round(max(mem) / 2**20, 1), "peak_vram_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
               "non_finite": int(nonfin), "endpoint_loss": float(loss), "dagger_gt_injections": int(st.used_gt),
               "loss_parts": {k: float(v) if v.numel() == 1 else v.tolist() for k, v in parts.items()}}
    print(json.dumps(res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("bench",), required=True)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--key", type=str, default="")
    a = ap.parse_args()
    res = bench(a)
    if a.out:
        out = Path(a.out)
        blob = json.loads(out.read_text()) if out.exists() else {}
        blob[a.key or f"bench_{a.img}"] = {"result": res, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
                                          "gpu": torch.cuda.get_device_name()}
        out.write_text(json.dumps(blob, indent=2, default=str))


if __name__ == "__main__":
    main()
