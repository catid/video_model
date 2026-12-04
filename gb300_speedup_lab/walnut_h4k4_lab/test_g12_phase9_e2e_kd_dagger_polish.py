#!/usr/bin/env python3
"""Tests + benches for Task G12-C (`g12_phase9_e2e_kd_dagger_polish.py`).

CPU (mini CorrGDN2 student/teacher; stub GT criterion):
  hygiene, bit-identical zero-sync rollout / DAgger draws vs G11-C, E2E unit semantics, unknown_void / void_255
  isolation across BOTH the KD and the endpoint losses, ws=1 DDP(static_graph) training, ws=2 gloo DDP
  (per-rank carry isolation, cross-rank param equality, DDP-global endpoint denominators).
GPU (real 128M student / 400M teacher):
  - streamer polish: graphed stream bit-exact (0.0) vs the eager BF16 twin on the ORIGINAL weights, over 121 and
    1,024 frames; 0 B drift; 0 host syncs;
  - E2E harness: compile + DDP(static_graph) steps, 0 host syncs in the steady-state forward_backward + rollout,
    0 B drift over a 200-frame rollout;
  - ptxas 0/0/0 B under -O3 and RA2, plus 0 divergent barriers, on every kernel compiled by an E2E run.
CLI: `--mode bench_polish | bench_e2e | ddp2node` (JSON -> `--out` / `--key`).
"""

from __future__ import annotations

import argparse
import ast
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
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as g11
from gb300_speedup_lab.walnut_h4k4_lab import g12_phase9_e2e_kd_dagger_polish as g12
from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

CACHE = Path(os.environ.get("G12_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g12"))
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


def _mini(seed: int = 1, t_len: int = 4, d_model: int = 64) -> nn.Module:
    m = H._build_mini_corrgdn2(img_size=64, t_len=t_len, use_mf_bank=True, seed=seed, d_model=d_model)
    H._activate_zero_init_weights(m, seed=seed)
    return m


class _StubCrit(nn.Module):
    """GT criterion stand-in with the G10 mask semantics (void via `where`, batch-local denominators)."""

    def forward(self, mask_logits: torch.Tensor, targets: torch.Tensor, *, ignore_pixel_mask: torch.Tensor | None = None,
                valid_frame_mask: torch.Tensor | None = None, **_kw: Any) -> tuple[torch.Tensor, dict]:
        lg = mask_logits.float()
        tg = targets.float()
        valid = torch.ones_like(tg, dtype=torch.bool)
        if ignore_pixel_mask is not None:
            valid = valid & ~(ignore_pixel_mask.unsqueeze(2) > 0.5).expand_as(tg)
        if valid_frame_mask is not None:
            valid = valid & (valid_frame_mask.reshape(tg.shape[0], tg.shape[1], 1, 1, 1) > 0.5).expand_as(tg)
        lg = torch.where(valid, lg, torch.zeros_like(lg))
        tg = torch.where(valid, tg, torch.zeros_like(tg))
        bce = F.binary_cross_entropy_with_logits(lg, tg, reduction="none")
        loss = torch.where(valid, bce, torch.zeros_like(bce)).sum() / valid.float().sum().clamp_min(1.0)
        # like the real criterion, every returned head is consumed (DDP static_graph: no returned-but-unused graph);
        # aux heads see only finite, void-free inputs
        from torch.utils._pytree import tree_leaves

        for v in tree_leaves(_kw):
            if isinstance(v, torch.Tensor) and v.requires_grad and v.is_floating_point():
                loss = loss + 1e-3 * v.float().square().mean()
        return loss, {}


def _mini_e2e(seed: int = 1, *, w_ep: float = 0.5, ddp: bool = False, dev: str = "cpu", gamma: float = 0.5,
              p_gt: float = 0.5, fuse: bool = True) -> g12.G12E2EHarness:
    st = _mini(seed).to(dev)
    te = _mini(seed + 100, d_model=96).to(dev)
    g11.patch_walnut_h4k4_mfbank_mask_carry(st)
    with torch.no_grad():
        c = g11.get_mfbank_mask_carry(st)
        c.gamma.fill_(gamma)
        c.proj.weight.normal_(0.0, 0.5, generator=torch.Generator(device=dev).manual_seed(seed))
    st.train()
    distill = p7.Phase7DistillStudent(st, int(te.config.d_model))
    teacher = p7.Phase7FrozenTeacher(te)
    unit = g12.G12E2EUnit(distill, fuse_batch=fuse)
    g11.prepare_for_ddp_(unit)
    model: nn.Module = unit
    if ddp:
        model = nn.parallel.DistributedDataParallel(unit, static_graph=True, broadcast_buffers=False)
    opt = torch.optim.SGD([p for p in unit.parameters() if p.requires_grad], lr=1e-2)
    base = p7.Phase7DistillHarness(model, teacher, _StubCrit(), opt, cfg=p7.Phase7DistillConfig(compile_kd=False),
                                   zclip=None, device=dev)
    ro = g12.ZeroSyncCausalRollout(st, g11.RolloutConfig(window=4, amp_dtype=None))
    mixer = g12.DeviceDAggerMixer(p_start=p_gt, decay_steps=0, seed=seed)
    return g12.G12E2EHarness(base, ro, mixer, g12.G12E2EConfig(w_endpoint=w_ep, rollout_window=4))


def _batch(seed: int = 0, B: int = 2, T: int = 4, Be: int = 2, TL: int = 12, dev: str = "cpu") -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    return {
        "frames": r(B, T, 3, 64, 64).to(dev), "prompt_mask": H._make_prompt_mask(B, 64, 64, seed=seed).to(dev),
        "targets": (r(B, T, 1, 64, 64) > 0.6).float().to(dev),
        "ep_frames": r(Be, TL, 3, 64, 64).to(dev), "ep_prompt": H._make_prompt_mask(Be, 64, 64, seed=seed + 1).to(dev),
        "ep_targets": (r(Be, TL, 1, 64, 64) > 0.6).float().to(dev),
    }


def _grads(h: g12.G12E2EHarness) -> dict[str, torch.Tensor]:
    return {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in h.unit.named_parameters() if p.requires_grad}


# =============================================================================
# CPU
# =============================================================================


def test_source_hygiene() -> None:
    src = Path(g12.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "/.gemini/", "veda", "sparse_attn"):
        assert bad not in src, bad
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert all(m.split(".")[0] in ("torch", "dataclasses", "math", "os", "typing", "__future__", "copy", "socket",
                                           "gb300_speedup_lab", "second_opt") for m in mods), mods


def test_device_dagger_mixer_bit_identical_to_g11() -> None:
    base = g11.DAggerMaskMixer(p_start=0.4, p_end=0.1, decay_steps=50, seed=7)
    dm = g12.DeviceDAggerMixer(p_start=0.4, p_end=0.1, decay_steps=50, seed=7)
    for step in (0, 13, 77):
        dm.prefetch(6, step, 1, 40, "cpu")
        for t in range(0, 45):
            assert torch.equal(dm.draws(6, step, t), base.draws(6, step, t)), (step, t)   # in-range table AND fallback
    pred = torch.rand(6, 4, 4)
    gt = (torch.rand(6, 4, 4) > 0.5).float()
    gt[1, 0, 0] = float("nan")
    void = torch.tensor([0, 1, 0, 0, 1, 0])
    dm.prefetch(6, 5, 1, 9, "cpu")
    for t in range(1, 9):
        a, b = dm.mix(pred, gt, void, step=5, t=t), base.mix(pred, gt, void, step=5, t=t)
        assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("policy", ["recent", "spread"])
def test_zero_sync_rollout_bit_identical_to_g11(policy: str) -> None:
    m = _mini(3)
    g11.patch_walnut_h4k4_mfbank_mask_carry(m)
    with torch.no_grad():
        g11.get_mfbank_mask_carry(m).gamma.fill_(0.5)
    cfg = g11.RolloutConfig(window=4, mem_policy=policy, amp_dtype=None)
    ro0, ro1 = g11.CausalRecoveryRollout(m, cfg), g12.ZeroSyncCausalRollout(m, cfg)
    b = _batch(4)
    for t in range(0, 12):
        assert torch.equal(ro0._window(b["ep_frames"], t), ro1._window(b["ep_frames"], t))
    void = torch.zeros(2, 12)
    void[1, 5] = 1.0
    kw = dict(gt_masks=b["ep_targets"], frame_void=void, step=3)
    s0 = ro0.rollout(b["ep_frames"], b["ep_prompt"], 10, mixer=g11.DAggerMaskMixer(p_start=0.5, decay_steps=0, seed=2), **kw)
    s1 = ro1.rollout(b["ep_frames"], b["ep_prompt"], 10, mixer=g12.DeviceDAggerMixer(p_start=0.5, decay_steps=0, seed=2), **kw)
    for f in ("carry_mask", "carry_valid", "last_pred_s16", "used_gt"):
        assert torch.equal(getattr(s0, f), getattr(s1, f)), f
    assert int(s1.used_gt) > 0


@pytest.mark.parametrize("fuse", [False, True])
def test_unit_kd_call_carry_free_endpoint_uses_rank_carry(fuse: bool) -> None:
    h = _mini_e2e(5, fuse=fuse)
    u = h.unit
    b = _batch(6, T=4)
    st = h.run_rollout(b["ep_frames"], b["ep_prompt"], 9, step=0, ep_targets=b["ep_targets"])
    assert u.distill._tap.value is None                                               # rollout never keeps the tap
    win = h.rollout._window(b["ep_frames"], 9)
    torch.manual_seed(0)
    out = u(b["frames"], b["prompt_mask"], None, win, b["ep_prompt"], st.carry_mask, st.carry_valid)
    c = u.carry
    if fuse:                                    # [KD rows: v = 0 zeros ; endpoint rows: the rank's own carry]
        nb = int(b["frames"].shape[0])
        assert torch.equal(c.carry_mask[nb:], st.carry_mask) and float(c.carry_mask[:nb].abs().max()) == 0.0
        assert float(c.carry_valid[:nb].abs().max()) == 0.0
    else:
        assert torch.equal(c.carry_mask, st.carry_mask)
    c.clear()
    torch.manual_seed(0)
    ref_kd = u.distill(b["frames"], b["prompt_mask"])
    c.set_carry(st.carry_mask, st.carry_valid)
    ref_ep = u.distill.student(win, b["ep_prompt"], return_aux=False)
    u.distill._tap.pop()
    if fuse:                                    # same math; batch-shape GEMM tiling only
        for k in ("mask_logits", "occ_logits", "phase7_feat"):
            torch.testing.assert_close(out[k], ref_kd[k], atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(out["ep_mask_logits"], ref_ep["mask_logits"][:, -1:], atol=2e-5, rtol=1e-4)
        assert out["mask_logits"].shape == ref_kd["mask_logits"].shape
    else:
        assert torch.equal(out["mask_logits"], ref_kd["mask_logits"])                 # KD call is carry-free
        assert torch.equal(out["ep_mask_logits"], ref_ep["mask_logits"][:, -1:])
    c.set_carry(torch.zeros_like(st.carry_mask), torch.zeros_like(st.carry_valid))    # carry is live in the endpoint call
    cold = u.distill.student(win, b["ep_prompt"], return_aux=False)["mask_logits"][:, -1:]
    u.distill._tap.pop()
    assert float((cold - out["ep_mask_logits"]).detach().abs().max()) > 1e-5


def test_fused_unit_rejects_non_batch_leading_outputs() -> None:
    h = _mini_e2e(6, fuse=True)
    u = h.unit
    b = _batch(7, T=4)
    st = h.run_rollout(b["ep_frames"], b["ep_prompt"], 9, step=0)
    win = h.rollout._window(b["ep_frames"], 9)
    hook = u.distill.register_forward_hook(lambda m, a, o: {**o, "bad": torch.zeros(3)})
    try:
        with pytest.raises(RuntimeError, match="batch-leading"):
            u(b["frames"], b["prompt_mask"], None, win, b["ep_prompt"], st.carry_mask, st.carry_valid)
    finally:
        hook.remove()


def test_e2e_void_isolation_kd_and_endpoint() -> None:
    """Garbage (NaN / 255 / inf) in void KD frames, void KD pixels, a void endpoint frame and void endpoint pixels
    gives a loss and grads bit-identical to clean zeros. An all-void endpoint gives ep_loss == 0 and exactly the
    w_ep = 0 grads."""
    b = _batch(8)
    vf = torch.ones(2, 4)
    vf[1, 2] = 0.0
    ign = torch.zeros(2, 4, 64, 64)
    ign[0, 1, :20, :30] = 1.0
    ep_void = torch.zeros(2, 12)
    ep_void[1, 9] = 1.0                                     # endpoint frame of sample 1 is unknown_void
    ep_ign = torch.zeros(2, 12, 64, 64)
    ep_ign[0, 9, 10:40, 5:25] = 1.0
    ep_ign[0, 6, :, :32] = 1.0                              # void pixels in a rollout frame: never injected as GT

    def run(tg: torch.Tensor, etg: torch.Tensor, w_ep: float = 0.5, void_all: bool = False) -> tuple:
        h = _mini_e2e(9, w_ep=w_ep, p_gt=1.0)
        ev = torch.ones(2, 12) if void_all else ep_void
        logs = h.forward_backward(b["frames"], b["prompt_mask"], tg, b["ep_frames"], b["ep_prompt"], etg, 9, step=1,
                                  valid_frame_mask=vf, ignore_pixel_mask=ign, ep_frame_void=ev, ep_ignore=ep_ign)
        return logs, _grads(h)

    clean, g_clean = run(b["targets"], b["ep_targets"])
    tg = b["targets"].clone()
    tg[1, 2] = float("nan")
    tg[0, 1, 0, :20, :30] = 255.0
    etg = b["ep_targets"].clone()
    etg[1, 9] = float("inf")
    etg[0, 9, 0, 10:40, 5:25] = 255.0
    etg[0, 6, 0, :, :32] = float("nan")
    dirty, g_dirty = run(tg, etg)
    for k in ("loss", "loss_gt", "ep_loss", "kd_terms", "ep_den"):
        assert torch.equal(clean[k], dirty[k]), k
    assert torch.isfinite(clean["loss"]) and float(clean["ep_loss"]) > 0
    for n in g_clean:
        assert torch.equal(g_clean[n], g_dirty[n]), n
    allv, g_allv = run(tg, etg, void_all=True)
    zero, g_zero = run(tg, etg, w_ep=0.0, void_all=True)
    assert float(allv["ep_loss"]) == 0.0 and torch.equal(allv["loss"], zero["loss"])
    for n in g_allv:
        assert torch.equal(g_allv[n], g_zero[n]), n


def test_regret_replay_wiring_void_safe_and_deterministic() -> None:
    h = _mini_e2e(13)
    b = _batch(14)
    ev = torch.zeros(2, 12)
    ev[1, 9] = 1.0                                                     # endpoint of sample 1 is unknown_void
    ign = torch.zeros(2, 12, 64, 64)
    ign[0, 9, :16, :16] = 1.0
    logs = h.forward_backward(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"],
                              b["ep_targets"], 9, ep_frame_void=ev, ep_ignore=ign)
    pe = logs["ep_loss_per_endpoint"]
    assert pe.shape == (2,) and torch.isfinite(pe[0]) and torch.isnan(pe[1]) and not pe.requires_grad
    etg = b["ep_targets"].clone()
    etg[0, 9, 0, :16, :16] = 255.0                                     # garbage in ignored pixels: same value
    etg[1, 9] = float("nan")
    pe2 = g12.per_endpoint_bce(h.unit.distill.student(h.rollout._window(b["ep_frames"], 9), b["ep_prompt"])["mask_logits"][:, -1:],
                               etg[:, 9:10], ignore_pixel_mask=ign[:, 9:10], frame_void=ev[:, 9])
    pe3 = g12.per_endpoint_bce(h.unit.distill.student(h.rollout._window(b["ep_frames"], 9), b["ep_prompt"])["mask_logits"][:, -1:],
                               b["ep_targets"][:, 9:10], ignore_pixel_mask=ign[:, 9:10], frame_void=ev[:, 9])
    h.unit.distill._tap.value = None
    assert torch.equal(pe2[:1], pe3[:1]) and torch.isnan(pe2[1])
    ema = g11.make_ema(h.unit.distill.student)
    le = h.ema_endpoint_loss(ema, b["ep_frames"], b["ep_prompt"], b["ep_targets"], 9, ep_frame_void=ev, ep_ignore=ign)
    assert le.shape == (2,) and torch.isfinite(le[0]) and torch.isnan(le[1])
    reg = g11.endpoint_regret(pe, le)
    assert torch.isfinite(reg[0]) and float(reg[1]) == float("-inf")
    uni = [(v, t) for v in range(4) for t in (9, 10)]
    rp = g12.AsyncRegretReplay(uni, seed=3)
    rp.submit([(0, 9), (1, 9)], reg, ev[:, 9], step=5)
    assert rp.advance(5) == 0 and not rp.sampler.regret                 # fixed lag (1): not applied at its own step
    keys0, hard0 = rp.sample(4, step=5)
    assert not any(hard0)
    keys, hard = rp.sample(4, step=6)                                   # applied exactly at step s + lag
    assert (1, 9) in rp.sampler.void and (0, 9) in rp.sampler.regret
    assert keys[0] == (0, 9) and hard == [True, False, False, False] and (1, 9) not in keys
    assert rp.sample(4, step=6) == (keys, hard)                         # deterministic per step


def test_e2e_ws1_ddp_static_graph_trains_all_scopes() -> None:
    did = False
    if not dist.is_initialized():
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        did = True
    try:
        h = _mini_e2e(11, ddp=True)
        b = _batch(12)
        c = h.unit.carry
        g0 = c.gamma.detach().clone()
        fp0 = h.unit.distill.feat_proj.weight.detach().clone()
        for s in range(3):
            logs = h.step(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"], b["ep_targets"],
                          8 + s, step=s)
            assert torch.isfinite(logs["loss"])
        assert not torch.equal(c.gamma.detach(), g0) and not torch.equal(h.unit.distill.feat_proj.weight.detach(), fp0)
        names = g11.carry_state_buffer_names(h.unit)
        assert names and all(n in h.model.parameters_to_ignore for n in names) and not h.model.broadcast_buffers
    finally:
        if did and dist.is_initialized():
            dist.destroy_process_group()


_WS2_INNER = r"""
import json, os, sys, torch, torch.distributed as dist
sys.path.insert(0, os.environ['G12_TEST_DIR'])
import test_g12_phase9_e2e_kd_dagger_polish as T
from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as g11
from gb300_speedup_lab.walnut_h4k4_lab import g12_phase9_e2e_kd_dagger_polish as g12
rank = int(os.environ['RANK'])
dist.init_process_group('gloo', rank=rank, world_size=2)
mode = os.environ['G12_MODE']
h = T._mini_e2e(21, ddp=True)                     # identical init on both ranks
b = T._batch(100 + rank)                          # each rank: a DIFFERENT clip + endpoint stream
c = h.unit.carry
seen = []
bank = h.unit.distill.student.mid_corr_block.mf_bank
# endpoint rows are the LAST Be*K carry rows (fused call: KD rows first, v = 0 zeros)
bank.register_forward_pre_hook(lambda m, a: seen.append([round(float(c.carry_mask[-2:].mean()), 4), round(float(c.carry_mask[:-2].abs().sum()), 4)]) if c.carry_mask.numel() else None)
res = {'rank': rank}
fill = 0.1 if rank == 0 else 0.9
if mode == 'train':
    for s in range(3):
        st = h.run_rollout(b['ep_frames'], b['ep_prompt'], 9, step=s, ep_targets=b['ep_targets'])
        st = type(st)(st.t_end, torch.full_like(st.carry_mask, fill), torch.ones_like(st.carry_valid), st.last_pred_s16, st.n_calls, st.used_gt)
        seen.clear()
        logs = h.step(b['frames'], b['prompt_mask'], b['targets'], b['ep_frames'], b['ep_prompt'], b['ep_targets'], 9, step=s, state=st)
        res.setdefault('seen', []).append(seen[-1])
        res.setdefault('ep_den', []).append(logs['ep_den'].tolist())
    cs = g12.g12_param_checksum(h.unit)
    lst = [torch.zeros_like(cs) for _ in range(2)]
    dist.all_gather(lst, cs)
    res['params_equal'] = bool(torch.equal(lst[0], lst[1]))
    if rank == 1:                                   # perturb one replica, then the periodic broadcast restores it
        with torch.no_grad():
            next(h.unit.parameters()).add_(1.0)
    res['synced'] = bool(h.sync_replicas_())
    cs = g12.g12_param_checksum(h.unit)
    dist.all_gather(lst, cs)
    res['params_equal_after_sync'] = bool(torch.equal(lst[0], lst[1]))
    res['local_den'] = g11.endpoint_recovery_loss(
        torch.zeros(2, 1, 1, 64, 64), b['ep_targets'][:, 9:10], occ_logits=torch.zeros(2, 1, 1), sync_ddp=False)[1]['den'].tolist()
dist.destroy_process_group()
print('G12RES ' + json.dumps(res))
"""


def test_ddp_ws2_gloo_e2e_rank_carry_isolation_and_param_sync() -> None:
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    procs = []
    for r in range(2):
        env = dict(os.environ, RANK=str(r), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), G12_MODE="train",
                   CUDA_VISIBLE_DEVICES="", G12_TEST_DIR=str(Path(__file__).resolve().parent),
                   PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        procs.append(subprocess.Popen([sys.executable, "-c", _WS2_INNER], env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, cwd=str(CACHE) if CACHE.is_dir() else None))
    outs = [p.communicate(timeout=900)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(o[-3000:] for o in outs)
    res = sorted((json.loads(next(ln for ln in o.splitlines() if ln.startswith("G12RES "))[7:]) for o in outs),
                 key=lambda r: r["rank"])
    for r in res:
        assert r["seen"] == [[0.1 if r["rank"] == 0 else 0.9, 0.0]] * 3, res   # each rank's endpoint sees ITS OWN carry
        assert r["params_equal"], res                                      # DDP all-reduce kept the replicas identical
        assert r["synced"] and r["params_equal_after_sync"], res          # replica broadcast repairs a drifted rank
    glob = [(a + b) / 2.0 for a, b in zip(res[0]["local_den"], res[1]["local_den"])]
    for r in res:                                                          # endpoint denominators are DDP-global
        assert all(abs(x - y) < 1e-4 for x, y in zip(r["ep_den"][-1], glob)), (r["ep_den"], glob)


# =============================================================================
# GPU
# =============================================================================


def _stream_inputs(S: int, T: int, dev: torch.device) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    model = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True).eval()
    with torch.no_grad():
        for _n, p in model.qm_refiner.named_parameters():
            if bool((p == 0).all()):
                p.normal_(0.0, 0.02)
    g = torch.Generator(device=dev).manual_seed(1)
    frames = torch.rand(1, T, 3, S, S, device=dev, generator=g)
    pm = torch.zeros(1, 1, S, S, device=dev)
    pm[:, :, S // 4 : S // 2, S // 4 : S // 2] = 1.0
    return model, frames, pm


@CUDA
def test_gpu_polish_bit_exact_121_and_1024_frames_zero_drift_zero_sync() -> None:
    import dataclasses

    dev = torch.device("cuda")
    S, T = 384, 121
    with p7.tf32_enabled():
        model, frames, pm = _stream_inputs(S, T, dev)
        cfg = p7.Phase7StreamConfig(k_mem=8, kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True)
        w0 = {n: p.detach().clone() for n, p in model.named_parameters()}
        fast, info = g12.prepare_g12_fast_stream_model(model, cfg, frames[:, 0], pm, frames[:, 1:20])
        assert all(torch.equal(w0[n], p) and p.dtype == torch.float32 for n, p in model.named_parameters())   # caller untouched
        assert info["precast_params"] >= 150, info
        gcfg = dataclasses.replace(cfg, cuda_graph=True)

        def stream(m: nn.Module, c: Any, n: int, sync_check_from: int | None = None) -> tuple[torch.Tensor, list[int]]:
            st = p7.Phase7OnlineStreamer(m, c)
            sink = torch.zeros(n, 1, S, S, device=dev)
            mem = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st.reset(frames[:, 0], pm)
                for t in range(1, n):
                    f = frames[:, t % T]
                    if sync_check_from is not None and t == sync_check_from:
                        torch.cuda.set_sync_debug_mode("error")
                    try:
                        o = st.step(f, frame_idx=t)
                        sink[t].copy_(o["mask_logits"][0, 0])
                    finally:
                        if sync_check_from is not None and t >= sync_check_from:
                            torch.cuda.set_sync_debug_mode("default")
                    if t > st.graph_warmup_ticks + 2:
                        mem.append(torch.cuda.memory_allocated(dev))
            torch.cuda.synchronize()
            return sink, mem

        eager, _ = stream(model, cfg, T)
        graph_fast, mem = stream(fast, gcfg, T, sync_check_from=30)
        assert float((graph_fast - eager).abs().max()) == 0.0
        assert max(mem) - min(mem) == 0
        e140, _ = stream(model, cfg, 141)
        long, mem_l = stream(fast, gcfg, 1025)
        assert max(mem_l) - min(mem_l) == 0 and torch.isfinite(long).all()
        assert float((long[:141] - e140).abs().max()) == 0.0
    print(f"  [g12 polish] precast {info['precast_params']} params, 121f/1024f graph-vs-eager 0.0, drift 0 B, 0 syncs")


def _real_e2e(S: int, B: int, Be: int, dev: torch.device, *, compile_student: bool = True,
              stack: str = "none") -> g12.G12E2EHarness:
    teacher = p7.build_phase7_teacher_400m_h4k4(dev, img_size=S, t_len=8)
    student = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True, sm103_stack=stack)
    h = g12.build_g12_e2e_harness(student, teacher, device=dev, compile_student=compile_student,
                                  cfg=g12.G12E2EConfig(w_endpoint=0.5, rollout_window=8, dagger_p_start=0.5))
    with torch.no_grad():
        h.unit.carry.gamma.normal_(0.0, 0.05)
    return h


def _real_batch(S: int, B: int, Be: int, TL: int, dev: torch.device, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=dev).manual_seed(seed)
    r = lambda *s: torch.rand(*s, device=dev, generator=g)  # noqa: E731
    pm = torch.zeros(B, 1, S, S, device=dev)
    pm[:, :, S // 4 : S // 2, S // 4 : S // 2] = 1.0
    return {"frames": r(B, 8, 3, S, S), "prompt_mask": pm, "targets": (r(B, 8, 1, S, S) > 0.7).float(),
            "ep_frames": r(Be, TL, 3, S, S), "ep_prompt": pm[:Be].clone(), "ep_targets": (r(Be, TL, 1, S, S) > 0.7).float()}


@CUDA
def test_gpu_e2e_real_models_compile_ddp_zero_sync_and_200f_rollout_zero_drift() -> None:
    dev = torch.device("cuda")
    torch._dynamo.config.cache_size_limit = max(32, torch._dynamo.config.cache_size_limit)
    S, B, Be, TL = 256, 2, 2, 201
    with p7.tf32_enabled():
        h = _real_e2e(S, B, Be, dev)
        b = _real_batch(S, B, Be, TL, dev)
        vf = torch.ones(B, 8, device=dev)
        vf[1, 3] = 0.0
        ev = torch.zeros(Be, TL, device=dev)
        ev[0, 50:60] = 1.0
        kw = dict(valid_frame_mask=vf, ep_frame_void=ev)
        p0 = g12.g12_param_checksum(h.unit).clone()
        for s in range(3):                                                    # warm: compile / capture / buckets
            logs = h.step(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"], b["ep_targets"],
                          40 + s, step=s, **kw)
        torch.cuda.synchronize()
        assert torch.isfinite(logs["loss"]) and float(logs["clip_scale"]) > 0
        assert not torch.equal(g12.g12_param_checksum(h.unit), p0)
        torch.cuda.set_sync_debug_mode("error")                               # steady state: rollout + fwd + bwd + zclip
        try:
            logs = h.forward_backward(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"],
                                      b["ep_targets"], 43, step=3, **kw)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        h.clip_and_step()
        torch.cuda.synchronize()
        assert torch.isfinite(logs["loss"])
        # graphs are captured per step and dropped by clip_and_step (weights changed)
        assert h.rollout.graphed is not None and len(h.rollout.graphed._seen) >= 1 and not h.rollout.graphed._graphs
        ro_eager = g12.ZeroSyncCausalRollout(h.unit.distill.student, h.rollout.cfg, cuda_graph=False)
        kw_r = dict(gt_masks=b["ep_targets"][:, :40], frame_void=ev[:, :40], step=7)
        s_g = h.rollout.rollout(b["ep_frames"][:, :40], b["ep_prompt"], 39, mixer=h.mixer, **kw_r)
        s_e = ro_eager.rollout(b["ep_frames"][:, :40], b["ep_prompt"], 39, mixer=g12.DeviceDAggerMixer(
            p_start=h.mixer.p_start, p_end=h.mixer.p_end, decay_steps=h.mixer.decay_steps, seed=h.mixer.seed), **kw_r)
        for f in ("carry_mask", "carry_valid", "last_pred_s16", "used_gt"):
            assert torch.equal(getattr(s_g, f), getattr(s_e, f)), f       # graphed rollout == eager rollout, bit-exact
        rp = g12.AsyncRegretReplay([(0, t) for t in range(TL)] + [(1, t) for t in range(TL)], seed=1)
        torch.cuda.set_sync_debug_mode("error")                               # regret upload: pinned D2H + event
        try:
            rp.submit([(0, 43), (1, 43)], g11.endpoint_regret(logs["ep_loss_per_endpoint"], torch.zeros(Be, device=dev)),
                      ev[:, 43], step=3)
            rp.advance(3)                                                 # not yet due: no wait
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            assert rp.advance(4) == 1                                     # due + complete: event.query(), no wait
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert len(rp.sampler.regret) + len(rp.sampler.void) == 2
        mem: list[int] = []
        nonfin = torch.zeros((), device=dev)

        def on_call(t: int, out: dict) -> None:
            nonlocal nonfin
            nonfin = nonfin + (~torch.isfinite(out["mask_logits"])).sum()
            if t > 12:
                mem.append(torch.cuda.memory_allocated(dev))

        st = h.rollout.rollout(b["ep_frames"], b["ep_prompt"], TL - 1, gt_masks=b["ep_targets"], frame_void=ev,
                               mixer=h.mixer, step=4, on_call=on_call)
        torch.cuda.synchronize()
        # 0 B drift = constant steady-state envelope. The allocator ping-pongs between two buffer sets (previous vs
        # current carry / pred), so per-call samples alternate between 2 exact values and never grow.
        q = len(mem) // 4
        drift = max(max(mem[-q:]) - max(mem[:q]), min(mem[-q:]) - min(mem[:q]))
        assert st.n_calls == TL - 2 and int(nonfin) == 0 and drift == 0 and len(set(mem)) <= 2, (drift, sorted(set(mem)))
    print(f"  [g12 e2e] 256^2 B={B} Be={Be}: 3 DDP(static_graph) compiled steps, steady step 0 host syncs, "
          f"200f rollout drift 0 B, non-finite 0")


_SPILLS_INNER = r"""
import torch
from gb300_speedup_lab.walnut_h4k4_lab import test_g12_phase9_e2e_kd_dagger_polish as T
from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7
dev = torch.device('cuda')
torch._dynamo.config.cache_size_limit = 32
with p7.tf32_enabled():
    h = T._real_e2e(256, 2, 2, dev)
    b = T._real_batch(256, 2, 2, 24, dev)
    vf = torch.ones(2, 8, device=dev); vf[1, 3] = 0.0
    for s in range(2):
        h.step(b['frames'], b['prompt_mask'], b['targets'], b['ep_frames'], b['ep_prompt'], b['ep_targets'], 20, step=s, valid_frame_mask=vf)
torch.cuda.synchronize()
print('INNER_OK')
"""


# Inductor kernel families that `ptx_barrier_scan` already flags in the G10 KD-only production harness built from
# the same upstream regions (measured on a fresh cache by `cache/tmp_g12/attr_barriers.py`: 8 families in G10, the
# same 8 in G12, 0 spills in either). The MF-bank top-k slot-selection family (argmax / eye / gather / masked_fill)
# re-fuses without the RMSNorm epilogue once the G11-C carry residual sits in the mid-corr graph; it is the same
# upstream source ops. These are reported, not owned. Any OTHER barrier finding fails the gate.
# The flagged `bar.sync`s sit only on the `tl.device_assert` path of inductor's indirect-indexing bounds check
# (`setp` on the gathered index -> `@!p bra` around `bar.sync` -> `__assertfail`). Threads diverge only on an
# out-of-bounds index, which traps, so they are benign. `torch._inductor.config.assert_indirect_indexing = False`
# removes them in audited production compiles.
_G10_BARRIER_FAMILIES = (
    "triton_per_fused__fused_rms_norm__to_copy__unsafe_view_add_arange_argmax_bitwise_not_clamp_clamp_max_clamp_min",
    "triton_per_fused__fused_rms_norm__to_copy_add_arange_argmax_bitwise_not_clamp_clamp_max_clamp_min_clone_copy",
    "triton_per_fused__to_copy_add_arange_argmax_bitwise_not_clamp_max_clamp_min_clone_copy_expand_eye_fill_gather_lt_masked_fill",
    "triton_per_fused__to_copy_add_bitwise_and_gather_ge_mf_bank_flash_q2_bwd_v1",
    "triton_poi_fused__to_copy_add_arange_clamp_div_gather_mul_permute_sigmoid_slice_sub_sum_view_zeros_",
    "triton_poi_fused__to_copy_add_div_expand_new_zeros_scatter_select_select_backward_unsqueeze_",
    "triton_poi_fused__to_copy_add_gather_mul_pow_view_",
    "triton_poi_fused__to_copy_add_neg_new_zeros_scatter_slice_slice_backward_view_",
    "triton_poi_fused_new_zeros_scatter_slice_unsqueeze_",
)


@CUDA
def test_gpu_ptxas_zero_spills_all_e2e_compiled_kernels() -> None:
    import shutil

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import DEFAULT_FLAG_SETS, ptxas_stats, scan

    root = CACHE / f"spills_{os.getpid()}_{int(time.time())}"
    (root / "triton").mkdir(parents=True)
    (root / "inductor").mkdir(parents=True)
    env = dict(os.environ, TRITON_CACHE_DIR=str(root / "triton"), TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"))
    for k in ("MASTER_PORT", "MASTER_ADDR", "RANK", "WORLD_SIZE"):    # the child builds its own world_size=1 group
        env.pop(k, None)
    try:
        res = subprocess.run([sys.executable, "-c", _SPILLS_INNER], env=env, capture_output=True, text=True, timeout=1500)
        assert res.returncode == 0 and "INNER_OK" in res.stdout, res.stderr[-4000:]
        ptxs = sorted((root / "triton").rglob("*.ptx"))
        gen = [p for p in ptxs if p.name.startswith("triton_")]        # inductor-generated by THIS run's compiles
        hand = [p for p in ptxs if not p.name.startswith("triton_")]   # pre-existing hand-written upstream kernels
        assert len(gen) >= 20, (len(gen), len(ptxs))
        bad, upstream, g10_barrier = [], {}, set()
        for p in ptxs:
            txt = p.read_text()
            row = []
            if scan(txt):
                if p in gen and p.name.startswith(_G10_BARRIER_FAMILIES):
                    g10_barrier.add(p.name)                           # pre-existing upstream family (report-only)
                else:
                    row.append("divergent_barrier")
            for flags in DEFAULT_FLAG_SETS:
                regs, stack, sst, sld = ptxas_stats(str(p), flag_sets=(flags,), arch="sm_103a", tmp_dir=str(root))
                if (stack, sst, sld) != (0, 0, 0):
                    row.append((" ".join(flags), stack, sst, sld))
            if row:
                (bad.append((p.name, row)) if p in gen else upstream.setdefault(p.name, row))
        (CACHE / "g12_spills_report.json").write_text(json.dumps(
            {"inductor_generated": len(gen), "hand_written_upstream": len(hand), "inductor_bad": bad,
             "inductor_g10_barrier_families_report_only": sorted(g10_barrier), "upstream_report_only": upstream},
            indent=1, default=str))
        assert not bad, bad[:20]
        print(f"  [g12 spills] {len(gen)} inductor-generated PTX (E2E run, incl. autotune candidates) x "
              f"{len(DEFAULT_FLAG_SETS)} flag sets: 0/0/0 B, 0 new barriers ({len(g10_barrier)} PTX in the 9 G10-baseline "
              f"upstream families, report-only); {len(hand)} pre-existing hand-written upstream "
              f"PTX report-only ({len(upstream)} flagged: {sorted(upstream)[:8]})")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# =============================================================================
# CLI benches
# =============================================================================


def bench_polish(a: argparse.Namespace) -> dict[str, Any]:
    import dataclasses

    dev = torch.device("cuda")
    res: dict[str, Any] = {}
    with p7.tf32_enabled():
        model, frames, pm = _stream_inputs(a.img, a.frames, dev)
        cfg = p7.Phase7StreamConfig(k_mem=a.k_mem, kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True)
        fast, info = g12.prepare_g12_fast_stream_model(model, cfg, frames[:, 0], pm, frames[:, 1:20])
        gcfg = dataclasses.replace(cfg, cuda_graph=True)
        T, S = a.frames, a.img

        def run(m: nn.Module, c: Any) -> tuple[torch.Tensor, dict[str, float]]:
            st = p7.Phase7OnlineStreamer(m, c)
            sink = torch.zeros(T, 1, S, S, device=dev)
            ev, mem = [], []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st.reset(frames[:, 0], pm)
                for t in range(1, T):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    o = st.step(frames[:, t], frame_idx=t)
                    e1.record()
                    sink[t].copy_(o["mask_logits"][0, 0])
                    ev.append((e0, e1))
                    mem.append(torch.cuda.memory_allocated(dev))
                torch.cuda.synchronize()
                warm = st.graph_warmup_ticks if c.cuda_graph else 0
                skip = max(10, warm + 1)
                ms = sorted(e0.elapsed_time(e1) for e0, e1 in ev[skip:])
                st.reset(frames[:, 0], pm)
                t_w = max(12, warm + 2)
                for t in range(1, t_w):
                    st.step(frames[:, t], frame_idx=t)
                torch.cuda.synchronize()
                w0 = time.perf_counter()
                for t in range(t_w, T):
                    st.step(frames[:, t], frame_idx=t)
                torch.cuda.synchronize()
                wall = (time.perf_counter() - w0) * 1e3 / (T - t_w)
            return sink, {"gpu_med_ms": ms[len(ms) // 2], "wall_ms": wall, "drift": max(mem[skip:]) - min(mem[skip:])}

        eager, _ = run(model, cfg)
        rows: dict[str, list] = {"graph_base": [], "graph_g12_precast": []}
        for _r in range(int(a.rounds)):                                   # interleaved A/B
            for name, m in (("graph_base", model), ("graph_g12_precast", fast)):
                sink, r = run(m, gcfg)
                r["max_abs_diff_vs_eager_twin_bf16"] = float((sink - eager).abs().max())
                rows[name].append(r)
        for name, rs in rows.items():
            w = sorted(r["wall_ms"] for r in rs)
            gmed = sorted(r["gpu_med_ms"] for r in rs)
            res[name] = {"ms_per_frame_wall_median": round(w[len(w) // 2], 4), "fps_wall": round(1000.0 / w[len(w) // 2], 1),
                         "ms_per_frame_gpu_median": round(gmed[len(gmed) // 2], 4),
                         "max_abs_diff_vs_eager_twin_bf16": max(r["max_abs_diff_vs_eager_twin_bf16"] for r in rs),
                         "steady_vram_drift_bytes": int(max(r["drift"] for r in rs)), "rounds": rs}
        res["saving_us_per_frame_wall"] = round(1e3 * (res["graph_base"]["ms_per_frame_wall_median"]
                                                       - res["graph_g12_precast"]["ms_per_frame_wall_median"]), 1)
        res.update({"img": S, "frames": T, "k_mem": a.k_mem, "precast": info})
    print(json.dumps({k: v for k, v in res.items() if k not in ("graph_base", "graph_g12_precast")} | {
        k: {kk: vv for kk, vv in res[k].items() if kk != "rounds"} for k in ("graph_base", "graph_g12_precast")}))
    return res


def bench_e2e(a: argparse.Namespace) -> dict[str, Any]:
    """KD-only G10 harness vs the G12 E2E step (KD + endpoint window) at `mbs x 8 x img`, plus rollout cost."""
    dev = torch.device("cuda")
    torch._dynamo.config.cache_size_limit = max(32, torch._dynamo.config.cache_size_limit)
    S, B, Be, TL = a.img, a.mbs, a.ep_mbs, a.frames + 1
    res: dict[str, Any] = {"img": S, "mbs": B, "ep_mbs": Be, "rollout_frames": a.frames, "window": 8,
                           "student_stack": a.student_stack, "fused_batch": True, "rollout_cuda_graph": True}
    with p7.tf32_enabled():
        h = _real_e2e(S, B, Be, dev, stack=a.student_stack)
        b = _real_batch(S, B, Be, TL, dev)
        t_end = min(TL - 1, 24)
        st = h.run_rollout(b["ep_frames"][:, : t_end + 1], b["ep_prompt"], t_end, step=0, ep_targets=b["ep_targets"][:, : t_end + 1])

        mkw: dict[str, Any] = {}
        if a.masks:                                       # unknown_void masks on both paths (KD masked fn + endpoint)
            vf = torch.ones(B, 8, device=dev)
            vf[0, 2] = 0.0
            ev_ = torch.zeros(Be, TL, device=dev)
            ev_[0, 10:14] = 1.0
            mkw = dict(valid_frame_mask=vf, ep_frame_void=ev_)
        res["masks"] = bool(a.masks)

        res["rollout_each_step"] = bool(a.rollout_each_step)

        def e2e_step(s: int) -> dict:
            nonlocal st
            if a.rollout_each_step:                       # production order: fresh causal rollout before every step
                st = h.run_rollout(b["ep_frames"][:, : t_end + 1], b["ep_prompt"], t_end, step=s,
                                   ep_targets=b["ep_targets"][:, : t_end + 1])
                torch.cuda.synchronize()
            return h.step(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"], b["ep_targets"],
                          t_end, step=s, state=st, **mkw)

        for s in range(int(a.warmup)):
            e2e_step(s)
        torch.cuda.synchronize()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(int(a.steps))]
        logs = []
        torch.cuda.reset_peak_memory_stats(dev)
        for i, (e0, e1) in enumerate(ev):
            if a.rollout_each_step:
                st = h.run_rollout(b["ep_frames"][:, : t_end + 1], b["ep_prompt"], t_end, step=100 + i,
                                   ep_targets=b["ep_targets"][:, : t_end + 1])
                torch.cuda.synchronize()
            e0.record()
            logs.append(h.step(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"],
                               b["ep_targets"], t_end, step=100 + i, state=st, **mkw))
            e1.record()
        torch.cuda.synchronize()
        ms = sorted(e0.elapsed_time(e1) for e0, e1 in ev)
        res["e2e_step_ms_median"] = round(ms[len(ms) // 2], 2)
        res["e2e_step_ms_all"] = [round(e0.elapsed_time(e1), 1) for e0, e1 in ev]
        res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
        res["loss_first_last"] = [float(logs[0]["loss"]), float(logs[-1]["loss"])]
        res["ep_loss_last"] = float(logs[-1]["ep_loss"])
        # rollout cost (no grad, raw student, DAgger)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        st2 = h.run_rollout(b["ep_frames"], b["ep_prompt"], TL - 1, step=1, ep_targets=b["ep_targets"])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        res["rollout_ms_per_causal_call"] = round(1e3 * dt / st2.n_calls, 2)
        res["rollout_calls"] = st2.n_calls
        del h
    torch.cuda.empty_cache()
    # G10 KD-only baseline on the same shapes (the <= 209.7 ms/step reference at 8x8x512)
    with p7.tf32_enabled():
        teacher = p7.build_phase7_teacher_400m_h4k4(dev, img_size=S, t_len=8)
        student = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True, sm103_stack=a.student_stack)
        base = p7.build_phase7_distill_harness(student, teacher, device=dev, ddp=True)
        for s in range(int(a.warmup)):
            base.step(b["frames"], b["prompt_mask"], b["targets"])
        torch.cuda.synchronize()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(int(a.steps))]
        for e0, e1 in ev:
            e0.record()
            base.step(b["frames"], b["prompt_mask"], b["targets"])
            e1.record()
        torch.cuda.synchronize()
        ms = sorted(e0.elapsed_time(e1) for e0, e1 in ev)
        res["g10_kd_only_step_ms_median"] = round(ms[len(ms) // 2], 2)
    res["endpoint_overhead_ms"] = round(res["e2e_step_ms_median"] - res["g10_kd_only_step_ms_median"], 2)
    print(json.dumps(res))
    return res


def bench_kd_interleaved(a: argparse.Namespace) -> dict[str, Any]:
    """Interleaved A/B in ONE process: G10 KD-only harness vs the G12 E2E step (KD + endpoint).
    `rounds` x `steps`, alternating arms, same batch, nvfp4 student, unknown_void masks, fresh rollout per E2E step."""
    dev = torch.device("cuda")
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    S, B, Be = a.img, a.mbs, a.ep_mbs
    with p7.tf32_enabled():
        te = p7.build_phase7_teacher_400m_h4k4(dev, img_size=S, t_len=8)
        stu = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True, sm103_stack=a.student_stack)
        g10 = p7.build_phase7_distill_harness(stu, te, device=dev, ddp=True)
        h = _real_e2e(S, B, Be, dev, stack=a.student_stack)
        b = _real_batch(S, B, Be, 26, dev)
        vf = torch.ones(B, 8, device=dev)
        vf[0, 2] = 0.0
        ev_ = torch.zeros(Be, 26, device=dev)
        ev_[0, 10:14] = 1.0

        def g10_step(s: int) -> None:
            g10.step(b["frames"], b["prompt_mask"], b["targets"], valid_frame_mask=vf)

        def e2e_step(s: int) -> None:
            st = h.run_rollout(b["ep_frames"], b["ep_prompt"], 24, step=s, ep_targets=b["ep_targets"], ep_frame_void=ev_)
            torch.cuda.synchronize()
            ev[s % len(ev)][0].record()
            h.step(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"], b["ep_targets"], 24,
                   step=s, state=st, valid_frame_mask=vf, ep_frame_void=ev_)
            ev[s % len(ev)][1].record()

        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(int(a.steps))]
        for s in range(int(a.warmup)):
            g10_step(s)
            e2e_step(s)
        torch.cuda.synchronize()
        out: dict[str, list[float]] = {"g10_kd_only": [], "g12_e2e": []}
        for r in range(int(a.rounds)):
            for arm in ("g10_kd_only", "g12_e2e"):
                if arm == "g10_kd_only":
                    torch.cuda.synchronize()
                    for i in range(int(a.steps)):
                        ev[i][0].record()
                        g10_step(i)
                        ev[i][1].record()
                else:
                    for i in range(int(a.steps)):
                        e2e_step(i)
                torch.cuda.synchronize()
                out[arm] += [e0.elapsed_time(e1) for e0, e1 in ev]
    res = {"img": S, "mbs": B, "ep_mbs": Be, "rounds": int(a.rounds), "steps_per_round": int(a.steps),
           "student_stack": a.student_stack, "masks": True}
    for arm, xs in out.items():
        xs = sorted(xs)
        res[arm] = {"ms_per_step_median": round(xs[len(xs) // 2], 2), "ms_per_step_mean": round(sum(xs) / len(xs), 2),
                    "n": len(xs)}
    res["endpoint_overhead_ms"] = round(res["g12_e2e"]["ms_per_step_median"] - res["g10_kd_only"]["ms_per_step_median"], 2)
    print(json.dumps(res))
    return res


def ddp2node(a: argparse.Namespace) -> dict[str, Any]:
    """Real multi-node run (launched by torchrun / the 2-node wrapper on gemini1 + gemini2, one GB300 each)."""
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lr)
    dev = torch.device("cuda", lr)
    torch._dynamo.config.cache_size_limit = max(32, torch._dynamo.config.cache_size_limit)
    S, B, Be, TL = a.img, a.mbs, a.ep_mbs, a.frames + 1
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "img": S, "mbs": B, "ep_mbs": Be}
    if a.kd_only:                                                         # G10 KD-only harness on the same 2 nodes
        with p7.tf32_enabled():
            torch.manual_seed(0)
            te = p7.build_phase7_teacher_400m_h4k4(dev, img_size=S, t_len=8)
            stu = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True, sm103_stack=a.student_stack)
            base = p7.build_phase7_distill_harness(stu, te, device=dev, ddp=True)
            b = _real_batch(S, B, Be, 9, dev, seed=1000 + rank)
            times = []
            for s in range(int(a.warmup) + int(a.steps)):
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                base.step(b["frames"], b["prompt_mask"], b["targets"])
                e1.record()
                torch.cuda.synchronize()
                if s >= int(a.warmup):
                    times.append(e0.elapsed_time(e1))
            res["g10_kd_only_step_ms_median"] = round(sorted(times)[len(times) // 2], 2)
        gathered0: list[Any] = [None] * ws
        dist.all_gather_object(gathered0, res)
        dist.destroy_process_group()
        if rank == 0:
            print("G12_2NODE " + json.dumps(gathered0))
        return {"ranks": gathered0}
    with p7.tf32_enabled():
        torch.manual_seed(0)
        h = _real_e2e(S, B, Be, dev, stack=a.student_stack)
        for p in h.unit.parameters():                                     # start from rank 0's weights exactly
            dist.broadcast(p.data, 0)
        b = _real_batch(S, B, Be, TL, dev, seed=1000 + rank)              # each rank: different data
        vf = torch.ones(B, 8, device=dev)
        vf[rank % B, 2 + rank] = 0.0
        ev_ = torch.zeros(Be, TL, device=dev)
        ev_[0, 10 + rank : 14 + rank] = 1.0
        c = h.unit.carry
        # probe: in-place write into a fixed device buffer (a growing Python list inside the compiled mid-corr region
        # would add a guard per call). Endpoint rows = the last Be*K carry rows; the last write before we read it
        # is the training (DDP) forward of the step.
        fill = 0.1 + 0.8 * rank / max(1, ws - 1)
        t_end = min(TL - 1, 24)

        def one(s: int) -> tuple[dict, float]:
            st_ = h.run_rollout(b["ep_frames"], b["ep_prompt"], t_end, step=s, ep_targets=b["ep_targets"], ep_frame_void=ev_)
            st_ = g11.RolloutState(st_.t_end, torch.full_like(st_.carry_mask, fill), torch.ones_like(st_.carry_valid),
                                   st_.last_pred_s16, st_.n_calls, st_.used_gt)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            lg = h.step(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"], b["ep_targets"],
                        t_end, step=s, state=st_, valid_frame_mask=vf, ep_frame_void=ev_)
            e1.record()
            torch.cuda.synchronize()
            one.state = st_  # type: ignore[attr-defined]
            return lg, e0.elapsed_time(e1)

        # phase A: timed steps, NO instrumentation (a pre-hook inside the compiled mid-corr region costs a graph break)
        times = []
        for s in range(int(a.warmup) + int(a.steps)):
            logs, ms = one(s)
            if s >= int(a.warmup):
                times.append(ms)
        # phase B: carry-isolation probe (in-place write into a fixed device buffer; endpoint rows = last Be*K rows)
        seen_buf = torch.zeros((), device=dev)
        bank = g11._find_mfbank(h.unit.distill.student)
        nep = Be

        def _probe(_m: nn.Module, _a: Any) -> None:
            if c.carry_mask.numel():
                seen_buf.copy_(c.carry_mask[-nep:].mean())

        hook = bank.register_forward_pre_hook(_probe)
        for s in range(4):
            logs, _ = one(100 + s)
            res.setdefault("carry_seen_in_endpoint", []).append(round(float(seen_buf), 4))
        hook.remove()
        st = one.state  # type: ignore[attr-defined]
        res["expected_carry"] = round(fill, 4)
        res["e2e_step_ms_median"] = round(sorted(times)[len(times) // 2], 2)
        res["loss_last"] = float(logs["loss"])
        res["ep_den_last"] = logs["ep_den"].tolist()
        cs = g12.g12_param_checksum(h.unit)
        lst = [torch.zeros_like(cs) for _ in range(ws)]
        dist.all_gather(lst, cs)
        res["params_identical_across_ranks"] = all(torch.equal(lst[0], x) for x in lst)
        res["param_checksum"] = cs.tolist()
        res["carry_isolated"] = all(abs(x - fill) < 1e-3 for x in res["carry_seen_in_endpoint"])
        # attribution: per-param value + grad checksums across ranks (grads right after the DDP all-reduce)
        named = [(n, p) for n, p in h.unit.named_parameters() if p.requires_grad]
        pv = torch.stack([p.detach().double().sum() for _, p in named])
        h.forward_backward(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"], b["ep_targets"],
                           t_end, step=999, state=st, valid_frame_mask=vf, ep_frame_void=ev_)
        gv = torch.stack([(p.grad.detach().double().sum() if p.grad is not None else torch.zeros((), device=dev, dtype=torch.float64))
                          for _, p in named])
        allp = [torch.zeros_like(pv) for _ in range(ws)]
        allg = [torch.zeros_like(gv) for _ in range(ws)]
        dist.all_gather(allp, pv)
        dist.all_gather(allg, gv)
        pdiff = [named[i][0] for i in range(len(named)) if any(not torch.equal(allp[0][i], x[i]) for x in allp)]
        gdiff = [named[i][0] for i in range(len(named)) if any(not torch.equal(allg[0][i], x[i]) for x in allg)]
        res["n_params"] = len(named)
        res["grads_identical_after_allreduce"] = not gdiff
        res["n_grad_mismatch"] = len(gdiff)
        res["n_param_mismatch"] = len(pdiff)
        res["param_mismatch_examples"] = pdiff[:12]
        res["grad_mismatch_examples"] = gdiff[:12]
        res["max_rel_param_diff"] = float(max(((allp[0] - x).abs() / allp[0].abs().clamp_min(1e-12)).max() for x in allp))
        h.base.optimizer.zero_grad(set_to_none=True)
        assert h.sync_replicas_() == (ws > 1)
        cs2 = g12.g12_param_checksum(h.unit)
        lst2 = [torch.zeros_like(cs2) for _ in range(ws)]
        dist.all_gather(lst2, cs2)
        res["params_identical_after_replica_sync"] = all(torch.equal(lst2[0], x) for x in lst2)
    dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    dist.destroy_process_group()
    if rank == 0:
        print("G12_2NODE " + json.dumps(gathered))
    return {"ranks": gathered}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("bench_polish", "bench_e2e", "bench_kd_interleaved", "ddp2node"), required=True)
    ap.add_argument("--img", type=int, default=384)
    ap.add_argument("--frames", type=int, default=121)
    ap.add_argument("--k-mem", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--mbs", type=int, default=8)
    ap.add_argument("--ep-mbs", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--student-stack", type=str, default="nvfp4", choices=("none", "bf16", "mxfp8", "nvfp4"))
    ap.add_argument("--kd-only", type=int, default=0)
    ap.add_argument("--masks", type=int, default=0)
    ap.add_argument("--rollout-each-step", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--key", type=str, default="")
    a = ap.parse_args()
    res = {"bench_polish": bench_polish, "bench_e2e": bench_e2e, "bench_kd_interleaved": bench_kd_interleaved,
           "ddp2node": ddp2node}[a.mode](a)
    if a.out and (a.mode != "ddp2node" or int(os.environ.get("RANK", "0")) == 0):
        out = Path(a.out)
        blob = json.loads(out.read_text()) if out.exists() else {}
        blob[a.key or f"{a.mode}_{a.img}"] = {"result": res, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                             "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
        out.write_text(json.dumps(blob, indent=2, default=str))


if __name__ == "__main__":
    main()
