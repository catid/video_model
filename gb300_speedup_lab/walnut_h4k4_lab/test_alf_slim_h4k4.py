"""Bug-gate suite for Task G5 Part A (`alf_slim_h4k4.py`, tail-only / Pass-1 prefix-shared ALF-Win4-Sink).

Coverage (AGENTS.md Rule 1):
  1. Static hygiene + config validation (CPU).
  2. `l_start = 0` slim == full G3 ALF (same params) -- forward + every grad, both 4H:4A patterns.
  3. `l_start = k` slim == full ALF with prefix sublayers' rho forced to 0 (independent reference that re-runs the
     whole trunk twice), forward + grads, `k in {3, 5, 6}`, both patterns.
  4. Reversible patch/unpatch in G1 / QM / 5b / G4 orders -> canonical `[5B] -> QM -> ALF -> G1 -> BASE`.
  5. Start25 bit-exact identity + DDP zero-touch; `4x aux_lr` frontier_proj group on the tail-sized ALF.
  6. regional_compile(fullgraph=True) + CUDA-graph QM region; DDP(static_graph=True) Start25 toggling + G4 exact.
  7. eval_vos_streaming W=8 / W=16 1-pass f_{t-1} carry replay + per-TTA-view carry.
  8. ptxas-blackwell sm_103a 0/0/0 B + 0 data-dependent barrier branches for the tail-sized (S = 4/6/10) ALF kernels.
"""

from __future__ import annotations

import ast
import copy
import math
import re
import socket
import subprocess
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.alf_128m import alf_module as alf_mod
from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3
from gb300_speedup_lab.walnut_h4k4_lab import alf_slim_h4k4 as slim
from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
from gb300_speedup_lab.walnut_h4k4_lab.test_alf_and_query_mask_dropin import (
    CACHE_TMP,
    PATTERNS,
    PIDS,
    _alf_compiled_kernels,
    _assert_matches_ref,
    _find_ptxas,
    _fwd,
    _import_eval_streaming,
    _inputs,
    _mini,
    _Recorder,
    _scan_divergent_barriers,
    _small_qm_cfg,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _slim_cfg(l_start: int, **ov: Any) -> slim.ALFSlimConfig:
    return slim.make_walnut_h4k4_alf_slim_config(l_start=l_start, proj_rank=16, **ov)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().double().reshape(-1), b.detach().double().reshape(-1)  # FP64: ALF scalar grads are ~1e-8
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-300))


def _randomize_alf(alf: alf_mod.AttentionLatentFeedback, seed: int = 0) -> None:
    g = torch.Generator(device=alf.frontier_logit.device).manual_seed(seed)
    with torch.no_grad():
        alf.frontier_logit.copy_(torch.rand(alf.frontier_logit.shape, generator=g, device=alf.frontier_logit.device) * 2.0 - 2.0)
        alf.frontier_proj_up.copy_(torch.randn(alf.frontier_proj_up.shape, generator=g, device=alf.frontier_proj_up.device) * 0.05)
        if alf.embed_inject_proj is not None:
            alf.embed_inject_proj.copy_(torch.randn(alf.embed_inject_proj.shape, generator=g, device=alf.embed_inject_proj.device) * 0.05)


# =============================================================================
# 1. Static hygiene / config (CPU)
# =============================================================================


def test_source_hygiene_and_scope() -> None:
    p = Path(slim.__file__).resolve()
    assert p.parent.name == "walnut_h4k4_lab"
    tree = ast.parse(p.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for m in mods:
            assert m.split(".")[0] not in ("subquadratic_ops_torch", "tvm_ffi", "apache_tvm_ffi", "warp", "quack"), m
    assert "@triton.jit" not in p.read_text(encoding="utf-8")  # reuses the audited alf_triton_sm103 kernels only
    assert slim._alf_slim_forward._g3_alf_like is True


def test_config_defaults() -> None:
    c = slim.ALFSlimConfig()
    assert (c.l_start, c.mode, c.use_cmm_sink, c.sink_init_logit, c.win_size, c.alf_lr_scale) == (5, "alf_win4", True, -3.0, 4, 4.0)
    a = c.to_alf_config()
    assert a.mode == "alf_win4" and a.pass1_detach and a.pass1_loss_weight == 0.0
    assert (c.prefix_impl, c.pass1_impl) == ("flat", "flat")


@CUDA
def test_config_validation() -> None:
    m = _mini(PATTERNS[0], torch.device("cuda"))
    with pytest.raises(ValueError, match="l_start"):
        slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(8))
    with pytest.raises(ValueError, match="alf_win4"):
        slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(5, mode="alf_full"))
    with pytest.raises(ValueError, match="prefix_impl"):
        slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(5, prefix_impl="bogus"))
    rep = slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(5, embed_inject=False))
    with pytest.raises(RuntimeError, match="replace=True"):
        slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(6))
    assert slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(5, embed_inject=False), replace=True)["tail_blocks"] == 3
    assert rep["tail_blocks"] == 3 and rep["fed_sublayers"] == 6 and m.alf.embed_inject_proj is None
    assert m.alf.frontier_logit.shape == (6,) and m.alf.frontier_proj_down.shape[0] == 6


# =============================================================================
# 2-3. Semantic equivalence against full ALF
# =============================================================================


def _train_step(
    m: nn.Module, frames: torch.Tensor, prompt: torch.Tensor, *, amp: bool = True
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    m.train()
    m.zero_grad(set_to_none=True)
    if amp:
        out = _fwd(m, frames, prompt, return_aux=True)
    else:  # FP32 end to end: isolates semantic differences from BF16 path-order rounding
        torch.manual_seed(1234)
        out = m(frames.float(), prompt, return_aux=True)
    loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
    loss = loss + 0.01 * out["pass1_mask_logits_s4"].float().pow(2).mean() + 0.01 * out["unc_logits"].float().pow(2).mean()
    loss.backward()
    return out["mask_logits"].detach().float(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
@pytest.mark.parametrize("impl", ["fast5d", "flat"])
def test_l_start_0_equals_full_alf(pattern: tuple[str, ...], impl: str) -> None:
    """`fast5d` = the upstream Pass-1 walker (BF16, same kernels as full ALF); `flat` = FP32 semantic check."""
    dev = torch.device("cuda")
    base = _mini(pattern, dev)
    g1.patch_walnut_h4k4_g1_fusions(base)
    m_full, m_slim = copy.deepcopy(base), copy.deepcopy(base)
    g3.patch_walnut_h4k4_alf(m_full, g3.make_walnut_h4k4_alf_win4_sink_config(proj_rank=16))
    slim.patch_walnut_h4k4_alf_slim(m_slim, _slim_cfg(0, prefix_impl=impl, pass1_impl=impl))
    _randomize_alf(m_full.alf, 3)
    m_slim.alf.load_state_dict(m_full.alf.state_dict())
    frames, prompt, _ = _inputs(dev)
    amp = impl == "fast5d"
    ml_f, gr_f = _train_step(m_full, frames, prompt, amp=amp)
    ml_s, gr_s = _train_step(m_slim, frames, prompt, amp=amp)
    tol, cmin = (2e-2, 0.995) if amp else (2e-3, 0.999)
    torch.testing.assert_close(ml_s, ml_f, atol=tol, rtol=tol)
    assert set(gr_s) == set(gr_f)
    gmax = max(float(g.norm()) for g in gr_f.values())
    for n, gf in gr_f.items():
        if float(gf.norm()) > 1e-5 * gmax:
            assert _cos(gr_s[n], gf) > cmin, (n, _cos(gr_s[n], gf))


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
@pytest.mark.parametrize("l_start", [3, 5, 6])
@pytest.mark.parametrize("impl", ["fast5d", "flat"])
def test_tail_slim_equals_full_alf_with_prefix_rho_zero(pattern: tuple[str, ...], l_start: int, impl: str) -> None:
    """Independent reference: full ALF (whole trunk twice) with sublayers < 2*l_start forced to rho = 0."""
    dev = torch.device("cuda")
    base = _mini(pattern, dev)
    g1.patch_walnut_h4k4_g1_fusions(base)
    m_full, m_slim = copy.deepcopy(base), copy.deepcopy(base)
    g3.patch_walnut_h4k4_alf(m_full, g3.make_walnut_h4k4_alf_win4_sink_config(proj_rank=16))
    slim.patch_walnut_h4k4_alf_slim(m_slim, _slim_cfg(l_start, prefix_impl=impl, pass1_impl=impl))
    _randomize_alf(m_slim.alf, 5)
    j0 = 2 * l_start
    with torch.no_grad():
        fa, sa = m_full.alf, m_slim.alf
        fa.frontier_logit.fill_(-1.0e4)  # sigmoid(-1e4) == 0 exactly -> prefix sublayers untouched
        fa.frontier_logit[j0:].copy_(sa.frontier_logit)
        for nm in ("sink_logit", "sink_scale", "frontier_proj_down", "frontier_proj_up"):
            getattr(fa, nm)[j0:].copy_(getattr(sa, nm))
        fa.embed_inject_proj.zero_()  # injection site differs (trunk input vs tail input): disable in both
        sa.embed_inject_proj.zero_()
    frames, prompt, _ = _inputs(dev, seed=11)
    ml_f, gr_f = _train_step(m_full, frames, prompt, amp=False)
    ml_s, gr_s = _train_step(m_slim, frames, prompt, amp=False)
    torch.testing.assert_close(ml_s, ml_f, atol=2e-3, rtol=2e-3)
    gmax = max(float(g.norm()) for n, g in gr_f.items() if not n.startswith("alf."))
    worst = (1.0, "")
    for n, gf in gr_f.items():
        if n.startswith("alf.") or float(gf.norm()) <= 1e-4 * gmax:
            continue
        worst = min(worst, (_cos(gr_s[n], gf), n))
    assert worst[0] > 0.999, worst
    for nm in ("frontier_logit", "sink_logit", "sink_scale", "frontier_proj_down", "frontier_proj_up"):
        assert _cos(gr_s[f"alf.{nm}"], gr_f[f"alf.{nm}"][j0:]) > 0.999, nm
    # feedback really is live in the tail (not a vacuous identity)
    assert float(gr_s["alf.frontier_logit"].abs().max()) > 0.0


# =============================================================================
# 4-5. Reversibility, composition, Start25, optimizer
# =============================================================================


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
@pytest.mark.parametrize("order", ["g1_slim_qm", "qm_slim_g1", "5b_g1_slim_qm_g4", "slim_qm_5b_g1"])
def test_reversible_and_canonical(pattern: tuple[str, ...], order: str) -> None:
    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
        patch_fused_resid_add_and_memset_sm103,
        unpatch_fused_resid_add_and_memset_sm103,
    )
    from gb300_speedup_lab.walnut_h4k4_lab.gmoe_bf16_align128_bwd_dw import patch_gmoe_bf16_bwd_dw, unpatch_gmoe_bf16_bwd_dw

    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    keys0 = list(m.state_dict().keys())
    frames, prompt, _ = _inputs(dev)
    m.eval()
    with torch.no_grad():
        ref, ref2 = _fwd(m, frames, prompt)["mask_logits"], _fwd(m, frames, prompt)["mask_logits"]
    has5b = False
    for st in order.split("_"):
        if st == "g1":
            g3.apply_g1_fusions_preserving_g3_order(m)
        elif st == "slim":
            slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(5))
        elif st == "qm":
            g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
        elif st == "5b":
            patch_fused_resid_add_and_memset_sm103(m)
            has5b = True
        elif st == "g4":
            patch_gmoe_bf16_bwd_dw(m, dau_mode="exact")
    g3.canonicalize_walnut_h4k4_forward_chain(m)
    chain = g3.validate_walnut_h4k4_g3_stack(m)["forward_chain"]
    assert chain == (["5B_SCOPE"] if has5b else []) + ["QM", "ALF", "G1", "BASE"], chain
    sd = list(m.state_dict().keys())
    assert sd[: len(keys0)] == keys0 and all(k.startswith(("alf.", "qm_refiner.")) for k in sd[len(keys0):])
    out = _fwd(m.train(), frames, prompt, return_aux=True)
    (out["mask_logits"].float().square().mean() + out["qm_coarse_logits"].float().square().mean()).backward()
    assert m.alf.frontier_logit.grad is not None and m.alf.frontier_proj_up.grad is not None
    slim.unpatch_walnut_h4k4_alf_slim(m)
    g3.unpatch_walnut_h4k4_query_mask_k2(m)
    if "g4" in order:
        unpatch_gmoe_bf16_bwd_dw(m)
    g3.unpatch_walnut_h4k4_g3_stack(m)
    if has5b:
        unpatch_fused_resid_add_and_memset_sm103(m)
    assert list(m.state_dict().keys()) == keys0
    for a in ("forward", "_alf_orig_forward", "_alf_slim_cfg", "decoder", "_g3_alf_installed"):
        assert a not in m.__dict__, a
    m.eval()
    m.zero_grad(set_to_none=True)
    with torch.no_grad():
        _assert_matches_ref(_fwd(m, frames, prompt)["mask_logits"], ref, ref2, "after unpatch")


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
def test_start25_identity_zero_touch_and_optimizer(pattern: tuple[str, ...]) -> None:
    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    g1.patch_walnut_h4k4_g1_fusions(m)
    frames, prompt, _ = _inputs(dev)
    m.eval()
    with torch.no_grad():
        ref, ref2 = _fwd(m, frames, prompt)["mask_logits"], _fwd(m, frames, prompt)["mask_logits"]
    slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(6))
    g3.set_walnut_h4k4_alf_active(m, False)
    with torch.no_grad():
        _assert_matches_ref(_fwd(m, frames, prompt)["mask_logits"], ref, ref2, "slim inactive")
    m.train()
    out = _fwd(m, frames, prompt, return_aux=True)
    out["mask_logits"].float().sum().backward()
    assert all(p.grad is not None for p in m.alf.parameters())  # DDP static-graph zero-touch
    m.zero_grad(set_to_none=True)
    g3.set_walnut_h4k4_alf_active(m, True)
    opt = g3.build_walnut_h4k4_g3_optimizer(m, aux_lr=0.0011)
    gf = [g for g in opt.param_groups if g.get("group_name") == g3.G3_ALF_FRONTIER_GROUP][0]
    assert {id(p) for p in gf["params"]} == {id(m.alf.frontier_proj_down), id(m.alf.frontier_proj_up)}
    assert gf["lr"] == pytest.approx(4 * 0.0011) and gf["weight_decay"] > 0 and gf["cautious"] and gf["cautious_wd"]
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = _fwd(m, frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        loss = loss + 0.01 * out["pass1_mask_logits_s4"].float().pow(2).mean() + 0.01 * out["unc_logits"].float().pow(2).mean()
        loss.backward()
        # every ALF param and every trunk param (prefix AND tail) must receive a grad through the shared prefix
        missing = [n for n, p in m.named_parameters() if n.startswith(("alf.", "blocks.")) and p.requires_grad and p.grad is None]
        assert not missing, missing[:8]
        opt.step()
    assert float(m.alf.frontier_proj_up.detach().abs().max()) > 0.0  # zero-init low-rank map starts learning


# =============================================================================
# 6. regional_compile(fullgraph=True) + DDP(static_graph=True)
# =============================================================================


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
def test_regional_compile_fullgraph_with_qm_cudagraph(pattern: tuple[str, ...]) -> None:
    from torch._dynamo.utils import counters

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

    torch._dynamo.reset()
    counters.clear()
    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    g3.apply_g1_fusions_preserving_g3_order(m)
    slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(5))
    g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
    apply_regional_compile(m, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    g3.compile_walnut_h4k4_g3_regions(m, cudagraphs=True)
    frames, prompt, _ = _inputs(dev)
    for step in range(3):
        g3.set_walnut_h4k4_alf_active(m, step > 0)
        m.train()
        m.zero_grad(set_to_none=True)
        out = _fwd(m, frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["qm_coarse_logits_iter1"].float().square().mean()
        loss.backward()
        assert torch.isfinite(loss)
    m.eval()
    with torch.no_grad():
        assert torch.isfinite(_fwd(m, frames, prompt)["mask_logits"]).all()
    assert dict(counters["graph_break"]) == {}
    torch._dynamo.reset()


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
def test_ddp_static_graph_start25_with_qm_and_g4(pattern: tuple[str, ...]) -> None:
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.walnut_h4k4_lab.gmoe_bf16_align128_bwd_dw import patch_gmoe_bf16_bwd_dw

    dev = torch.device("cuda", torch.cuda.current_device())
    did_init = False
    if not dist.is_initialized():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        did_init = True
    try:
        m = _mini(pattern, dev)
        g3.apply_g1_fusions_preserving_g3_order(m)
        slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(5))
        g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
        patch_gmoe_bf16_bwd_dw(m, dau_mode="exact")
        opt = g3.build_walnut_h4k4_g3_optimizer(m)
        zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        attach_clip_scale_to_optimizer(opt, zclip)
        crit = g3.VOSLossQ4Gen20DWithQMAux(g3.build_walnut_h4k4_gen20d_criterion(dev))
        g3.compile_walnut_h4k4_g3_regions(m, cudagraphs=True)
        ddp_m = nn.parallel.DistributedDataParallel(m, device_ids=[dev.index or 0], static_graph=True)
        for step in range(4):
            g3.set_walnut_h4k4_alf_active(m, step >= 2)
            frames, prompt, targets = _inputs(dev, seed=20 + step)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_m(frames, prompt, return_aux=True)
                loss, _ = crit(
                    out["mask_logits"], targets, occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                    pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), unc_logits=out.get("unc_logits"),
                    return_metrics=False, **g3.qm_aux_loss_kwargs(out),
                )
                loss = loss + 0.01 * out["pass1_mask_logits_s4"].float().pow(2).mean() + 0.01 * out["unc_logits"].float().pow(2).mean()
            assert torch.isfinite(loss)
            loss.backward()
            missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
            assert not missing, f"step {step}: {missing[:8]}"
            zclip.clip(m.parameters())
            opt.step()
    finally:
        if did_init and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 7. eval_vos_streaming W=8 / W=16 carry
# =============================================================================


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
@pytest.mark.parametrize("window", [8, 16])
def test_streaming_carry_replay(pattern: tuple[str, ...], window: int) -> None:
    evs = _import_eval_streaming()
    dev = torch.device("cuda")
    m = _mini(pattern, dev, extra={"t_len": 16})
    g3.apply_g1_fusions_preserving_g3_order(m)
    slim.patch_walnut_h4k4_alf_slim(m, _slim_cfg(5))
    g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
    _randomize_alf(m.alf, 9)
    with torch.no_grad():
        m.qm_refiner.out_gate.fill_(0.5)
    m.eval()
    rec = _Recorder(m)
    wrap = g3.WalnutH4K4G3StreamingModel(rec)
    cfg = evs.SlidingWindowConfig(window_size=window, img_size=128, mem_policy="spread")
    ad = evs.SlidingWindowStreamingAdapter(wrap, cfg, device=dev)
    g = torch.Generator().manual_seed(4)
    vid = [torch.randint(0, 256, (3, 128, 128), dtype=torch.uint8, generator=g) for _ in range(window + 3)]
    pm = (torch.rand(1, 128, 128, generator=g) > 0.7).float()
    ad.reset(vid[0], pm, 0)
    for t in range(1, len(vid)):
        ml, _, info = ad.step_strict(vid[t], t)
        assert torch.isfinite(ml).all()
    n = len(vid) - 1
    assert wrap.stats["carry_ticks"] == n - 1 and wrap.stats["fresh_ticks"] == 1
    for k in range(1, n):
        prev, cur = rec.calls[k - 1], rec.calls[k]
        q_slots, q_z = cur["kw"]["alf_query_prev"]
        assert len(q_slots) == 6 and len(prev["slots"]) == 6  # tail-only slots (3 blocks x 2 sublayers)
        for a, b in zip(q_slots, prev["slots"]):
            assert torch.equal(a, b[:, -1:])
        assert torch.equal(q_z, prev["z"][:, -1:])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            again = m(cur["frames"], cur["prompt"], alf_query_prev=(q_slots, q_z))
        torch.testing.assert_close(again["mask_logits"], cur["ml"], atol=2e-2, rtol=1e-2)
    # per-TTA-view carry
    rec2 = _Recorder(m)
    wrap2 = g3.WalnutH4K4G3StreamingModel(rec2)
    ad2 = evs.SlidingWindowStreamingAdapter(wrap2, evs.SlidingWindowConfig(window_size=window, img_size=128, tta="hflip"), device=dev)
    pm2 = torch.zeros(1, 128, 128)
    pm2[:, 20:60, 70:120] = 1.0
    ad2.reset(vid[0], pm2, 0)
    for t in range(1, 5):
        ad2.step_strict(vid[t], t)
    assert wrap2.stats["carry_ticks"] == 2 * 3 and wrap2.stats["fresh_ticks"] == 2 and wrap2.stats["evictions"] == 0
    for i in range(2, len(rec2.calls)):
        q_slots, _ = rec2.calls[i]["kw"]["alf_query_prev"]
        assert torch.equal(q_slots[0], rec2.calls[i - 2]["slots"][0][:, -1:])


# =============================================================================
# 8. ptxas sm_103a for the tail-sized ALF kernel specializations
# =============================================================================


@CUDA
def test_ptxas_sm103a_tail_sized_alf_kernels() -> None:
    dev = torch.device("cuda")
    ptxas = _find_ptxas()
    for n_tail in (2, 3, 5):  # l_start 6 / 5 / 3 -> S = 4 / 6 / 10
        for D, N in ((128, 40), (2048, 2048), (2048, 16384)):  # mini, rpc 2, production rpc 16
            for dt in ((torch.bfloat16,) if D == 2048 else (torch.bfloat16, torch.float32)):
                cfg = slim.ALFSlimConfig(l_start=0, proj_rank=16, pass1_detach=False).to_alf_config()
                alf = alf_mod.AttentionLatentFeedback(D, n_tail, cfg).to(dev)
                B, T = 1, 4 if N > 1000 else 3
                slots = [torch.randn(B, T, N, D, device=dev, dtype=dt, requires_grad=True) for _ in range(2 * n_tail)]
                z = torch.randn(B, T, N, D, device=dev, dtype=dt, requires_grad=True)
                pv, ps, _dx = alf.prepare_feedback_inputs(slots, z)
                for j, nw in ((0, None), (2 * n_tail - 1, torch.ones(D, device=dev))):
                    x = torch.randn(B, T, N, D, device=dev, dtype=dt, requires_grad=True)
                    alf.mix_sublayer(j, x, pv, ps, norm_weight=nw).float().square().mean().backward(retain_graph=True)
                    if D == 128:
                        R = 8
                        xr = torch.randn(B, R + T * N, D, device=dev, dtype=dt, requires_grad=True)
                        alf.mix_sublayer(j, xr, pv, ps, norm_weight=nw, prefix_r=R, spatial_tn=(T, N)).float().sum().backward(retain_graph=True)
                del slots, z, pv
                torch.cuda.empty_cache()
    torch.cuda.synchronize()
    comp = _alf_compiled_kernels()
    spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    work = CACHE_TMP / "ptxas_audit_g5"
    work.mkdir(parents=True, exist_ok=True)
    bad: list[str] = []
    for idx, (name, ck) in enumerate(comp):
        init = getattr(ck, "_init_handles", None)
        if callable(init):
            init()
        ptx = ck.asm.get("ptx")
        assert ptx and ".target sm_103a" in ptx
        if _scan_divergent_barriers(ptx):
            bad.append(f"{name}: divergent barrier")
        pf, cf = work / f"g5_{idx}.ptx", work / f"g5_{idx}.cubin"
        pf.write_text(ptx, encoding="utf-8")
        for flags in (["-O3"], ["-O3", "-lineinfo", "--regAllocOptLevel=2"]):
            proc = subprocess.run([ptxas, "-arch=sm_103a", "-v", *flags, str(pf), "-o", str(cf)], capture_output=True, text=True, timeout=120)
            assert proc.returncode == 0, proc.stderr
            for st, ss, sl in spill_re.findall(proc.stderr + proc.stdout):
                if (int(st), int(ss), int(sl)) != (0, 0, 0):
                    bad.append(f"{name} {flags}: {st}/{ss}/{sl} B")
        pf.unlink(missing_ok=True)
        cf.unlink(missing_ok=True)
    assert len(comp) >= 12 and not bad, bad
