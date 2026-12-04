"""Bug-gate suite for Task G3 Parts A & B (`alf_and_query_mask_dropin.py`).

AGENTS.md Rule 1 coverage:
  1. Static / import hygiene (0 proprietary deps, writes only under walnut_h4k4_lab).
  2. Unit + adversarial: iter-1 QM subclass == base (bit-exact), QM online-state chunk equivalence,
     ALF zero-pollution (Start25 bit-exact, zero-init frontier_proj / embed-inject => delta == 0, rho -> 0 parity).
  3. Reversible patch/unpatch in every G1 / ALF / QM order on HHAAHHAA & HAHAHAHA (state_dict + forward chain).
  4. QM step-0 bit-exact identity (out_gate == 0) and kwargs transparency (ALF streaming kwargs through QM).
  5. Optimizer: dedicated 4x frontier_proj / 3x out_gate decayed cautious AdamW groups, 0 dup / 0 dropped,
     non-zero updates, weight decay live, lr-ratio check on the first Adam step.
  6. VOSLossQ4Gen20D (+QM coarse / iter-1 aux) fwd/bwd, exact passthrough without QM tensors.
  7. regional_compile(fullgraph=True) + compiled QM region: 0 graph breaks; DDP(static_graph=True) Start25 toggling.
  8. eval_vos_streaming SlidingWindowStreamingAdapter W=8 & W=16 parity + 1-pass ALF f_{t-1} carry replay.
  9. ptxas-blackwell -arch=sm_103a 0/0/0 B spills + 0 data-dependent barrier branches on all ALF kernels.
"""

from __future__ import annotations

import ast
import collections
import copy
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.alf_128m import alf_module as alf_mod
from gb300_speedup_lab.alf_128m import alf_triton_sm103 as alf_tri
from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3
from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
from gb300_speedup_lab.walnut_h4k4_lab.looped_moe_128m import QueryMaskRefinerLoop
from gb300_speedup_lab.walnut_h4k4_lab.test_hyena_a_to_h_and_seam_fusions import _build_mini_corrgdn2

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g3"))
PATTERNS = [("H", "H", "A", "A", "H", "H", "A", "A"), ("H", "A", "H", "A", "H", "A", "H", "A")]
PIDS = ["HHAAHHAA", "HAHAHAHA"]
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _inputs(dev: torch.device, B: int = 2, T: int = 4, S: int = 128, seed: int = 5) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device=dev).manual_seed(seed)
    frames = torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g)
    prompt = (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float()
    targets = (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()
    return frames, prompt, targets


def _fwd(m: nn.Module, frames: torch.Tensor, prompt: torch.Tensor, **kw: Any) -> dict[str, Any]:
    torch.manual_seed(1234)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return m(frames, prompt, **kw)


def _assert_matches_ref(out: torch.Tensor, ref: torch.Tensor, ref2: torch.Tensor, what: str) -> None:
    """Bit-exact when the reference is run-to-run deterministic; otherwise within its own noise floor."""
    if torch.equal(ref, ref2):
        assert torch.equal(out, ref), f"{what}: not bit-exact (max diff {(out.float() - ref.float()).abs().max():.3e})"
    else:
        noise = float((ref.float() - ref2.float()).abs().max())
        diff = float((out.float() - ref.float()).abs().max())
        assert diff <= 4.0 * noise + 1e-6, f"{what}: diff {diff:.3e} > 4x ref noise {noise:.3e}"


def _mini(pattern: tuple[str, ...], dev: torch.device, **kw: Any) -> nn.Module:
    kw.setdefault("with_gmoe", True)
    kw.setdefault("fp8_and_nvfp4", False)
    if kw["with_gmoe"]:
        # fp8-kernels #2114: `with_gmoe=True` alone silently falls back to dense VOSMLP; the preset builds real GMoE.
        kw["extra"] = {"gmoe_preset": "debug_g12a", **(kw.get("extra") or {})}
    m = _build_mini_corrgdn2(pattern, device=dev, d_model=128, d_ff=256, **kw)
    if kw["with_gmoe"]:
        from second_opt.vos.gmoe import collect_gmoe_layers

        assert len(collect_gmoe_layers(m)) >= 1, "mini model has no VideoGroupedMoE layers"
    return m


def _small_alf_cfg(**ov: Any) -> alf_mod.ALFConfig:
    return g3.make_walnut_h4k4_alf_win4_sink_config(proj_rank=16, **ov)


def _small_qm_cfg(**ov: Any) -> Any:
    return g3.make_walnut_h4k4_qm_k2_config(d_q=64, **ov)


# =============================================================================
# 1. Static hygiene (CPU)
# =============================================================================


def test_source_and_import_hygiene() -> None:
    src_path = Path(g3.__file__).resolve()
    assert src_path.parent.name == "walnut_h4k4_lab"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = ("subquadratic_ops_torch", "tvm_ffi", "apache_tvm_ffi", "warp", "quack", "QuACK")
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        for m in mods:
            assert m.split(".")[0] not in forbidden, f"forbidden import {m}"
    text = src_path.read_text(encoding="utf-8")
    for tok in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "quack"):
        assert tok not in text, tok
    assert "b300_400m_scratch/" not in text.replace("Zero edits to `b300_400m_scratch/`", "")


def test_configs_locked() -> None:
    c = g3.make_walnut_h4k4_alf_win4_sink_config()
    assert (c.mode, c.use_cmm_sink, c.sink_init_logit, c.win_size, c.proj_rank) == ("alf_win4", True, -3.0, 4, 64)
    assert c.pass1_detach and c.pass1_loss_weight == 0.0 and c.train_passes == 2
    q = g3.make_walnut_h4k4_qm_k2_config()
    assert (q.num_queries, q.n_fg, q.loop_k, q.out_gate_init) == (16, 8, 2, 0.0)


# =============================================================================
# 2. QM subclass + online-state (CPU, fp32)
# =============================================================================


@pytest.mark.parametrize("loop_k", [1, 2, 3])
@pytest.mark.parametrize("hw", [(4, 6), (6, 4), (5, 5)])  # portrait, landscape, odd
def test_qm_iter1_subclass_bit_exact_vs_base(loop_k: int, hw: tuple[int, int]) -> None:
    torch.manual_seed(0)
    cfg = _small_qm_cfg(loop_k=loop_k, out_gate_init=0.3, delta_gate_init=0.4)
    base = QueryMaskRefinerLoop(96, cfg)
    sub = g3.G3QueryMaskRefinerLoop(96, cfg)
    sub.load_state_dict(base.state_dict())
    assert list(sub.state_dict().keys()) == list(base.state_dict().keys())
    Hp, Wp = hw
    x = torch.randn(2, 3, Hp, Wp, 96)
    pm = (torch.rand(2, 1, Hp * 8, Wp * 8) > 0.6).float()
    r0 = base(x, pm)
    r1 = sub(x, pm)
    r2 = sub(x, pm, return_iter1=True)
    assert len(r1) == 3 and len(r2) == 4
    for a, b, c in zip(r0, r1, r2[:3]):
        assert torch.equal(a, b) and torch.equal(a, c)
    it1 = r2[3]
    assert it1.shape == r2[1].shape and torch.isfinite(it1).all()
    if loop_k >= 2:
        assert not torch.equal(it1, r2[1])


def test_qm_online_state_chunk_equivalence_and_shape_guard() -> None:
    torch.manual_seed(1)
    m = g3.G3QueryMaskRefinerLoop(64, _small_qm_cfg(out_gate_init=0.2, delta_gate_init=0.5)).eval()
    x = torch.randn(2, 6, 4, 4, 64)
    pm = (torch.rand(2, 1, 32, 32) > 0.5).float()
    with torch.no_grad():
        xf, cf, sf, if_ = m(x, pm, return_iter1=True)
        xa, ca, sa, ia = m(x[:, :2], pm, return_iter1=True)
        xb, cb, sb, ib = m(x[:, 2:], pm, online_state=sa, return_iter1=True)
    torch.testing.assert_close(torch.cat([ca, cb], 1), cf, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat([ia, ib], 1), if_, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat([xa, xb], 1), xf, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sb, sf, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="online_state expected shape"):
        m(x, pm, online_state=torch.zeros(2, 15, 64), return_iter1=True)


# =============================================================================
# 3. Reversible patching in every order (GPU mini 4H:4A)
# =============================================================================


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
@pytest.mark.parametrize("order", ["g1_alf_qm", "qm_alf_g1", "alf_qm_g1", "qm_g1_alf"])
def test_patch_orders_reversible_and_canonical_chain(pattern: tuple[str, ...], order: str) -> None:
    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    keys0 = list(m.state_dict().keys())
    ids0 = [id(p) for p in m.parameters()]
    frames, prompt, _ = _inputs(dev)
    m.eval()
    with torch.no_grad():
        ref = _fwd(m, frames, prompt)["mask_logits"]
        ref2 = _fwd(m, frames, prompt)["mask_logits"]

    for step in order.split("_"):
        if step == "g1":
            g1.patch_walnut_h4k4_g1_fusions(m)  # raw upstream patcher on purpose (not the order-preserving helper)
        elif step == "alf":
            g3.patch_walnut_h4k4_alf(m, _small_alf_cfg())
        else:
            g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
    g3.ensure_walnut_h4k4_g3_qm_outermost(m)
    rep = g3.validate_walnut_h4k4_g3_stack(m)
    assert rep["forward_chain"] == ["QM", "ALF", "G1", "BASE"], rep  # G1 trunk innermost (under ALF._alf_orig_forward)
    sd = list(m.state_dict().keys())
    assert sd[: len(keys0)] == keys0 and all(k.startswith(("alf.", "qm_refiner.")) for k in sd[len(keys0) :])

    m.train()
    out = _fwd(m, frames, prompt, return_aux=True)
    assert "qm_coarse_logits" in out and "qm_coarse_logits_iter1" in out and "qm_online_state" in out
    loss = out["mask_logits"].float().square().mean() + out["qm_coarse_logits"].float().square().mean()
    loss.backward()
    assert m.alf.frontier_logit.grad is not None and m.qm_refiner.sp_k_proj.weight.grad is not None

    g3.unpatch_walnut_h4k4_g3_stack(m)
    assert list(m.state_dict().keys()) == keys0 and [id(p) for p in m.parameters()] == ids0
    for a in ("forward", "_alf_orig_forward", "decoder", "_g3_bm_qm_forward", "_g1_bm_corrgdn2_forward"):
        assert a not in m.__dict__, f"leftover instance attr {a}"
    for a in ("_g3_qm_installed", "_g3_alf_installed", "alf", "qm_refiner"):
        assert not hasattr(m, a), a
    m.eval()
    m.zero_grad(set_to_none=True)
    with torch.no_grad():
        back = _fwd(m, frames, prompt)["mask_logits"]
    _assert_matches_ref(back, ref, ref2, "after full unpatch")


@CUDA
def test_g1_after_qm_without_alf_is_relayered() -> None:
    dev = torch.device("cuda")
    m = _mini(PATTERNS[0], dev)
    g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
    g1.patch_walnut_h4k4_g1_fusions(m)  # stacks the G1 trunk ON TOP of QM => would bypass QM
    with pytest.raises(AssertionError, match="forward chain must be"):
        g3.validate_walnut_h4k4_g3_stack(m)
    assert g3.ensure_walnut_h4k4_g3_qm_outermost(m) is True
    assert g3.validate_walnut_h4k4_g3_stack(m)["forward_chain"] == ["QM", "G1", "BASE"]
    frames, prompt, _ = _inputs(dev)
    with torch.no_grad():
        assert "qm_coarse_logits" in _fwd(m.eval(), frames, prompt)
    g1.unpatch_walnut_h4k4_g1_fusions(m)  # G1 splices itself out from UNDER QM
    assert g3.validate_walnut_h4k4_g3_stack(m)["forward_chain"] == ["QM", "BASE"]
    g3.unpatch_walnut_h4k4_query_mask_k2(m)
    assert "forward" not in m.__dict__


@CUDA
@pytest.mark.parametrize("order", ["g3_then_5b_then_g1", "5b_then_g3_then_g1", "g1_5b_g3", "5b_g1_g3", "5b_rawg1_alf_qm"])
def test_composes_with_compile_stem_5b_root_scope(order: str) -> None:
    """Pilot-bench catch: `compile_stem` 5b wraps the root `forward` in `_patched_root_forward_reset_slab`.

    G3 must keep `[5B_SCOPE] -> QM -> ALF` (QM outermost semantic layer, ALF below the transparent scope) in
    every order, keep running, and unpatch cleanly without disturbing the 5b layer.
    """
    from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
        patch_fused_resid_add_and_memset_sm103,
        unpatch_fused_resid_add_and_memset_sm103,
    )

    dev = torch.device("cuda")
    m = _mini(PATTERNS[1], dev)
    frames, prompt, _ = _inputs(dev)
    steps = {"g3_then_5b_then_g1": ["alf", "qm", "5b", "g1"], "5b_then_g3_then_g1": ["5b", "qm", "alf", "g1"],
             "g1_5b_g3": ["g1", "5b", "alf", "qm"], "5b_g1_g3": ["5b", "g1", "alf", "qm"],
             # neon #2119: shipped seq=3 stack order (5b, then raw G1 above the scope), then G3 on top
             "5b_rawg1_alf_qm": ["5b", "rawg1", "alf", "qm"]}[order]
    for st in steps:
        if st == "5b":
            patch_fused_resid_add_and_memset_sm103(m)
        elif st == "g1":
            g3.apply_g1_fusions_preserving_g3_order(m)
        elif st == "rawg1":
            g1.patch_walnut_h4k4_g1_fusions(m)
            assert g3._chain_labels(m)[0] == "G1"  # G1 above the 5b scope (bypasses it)
        elif st == "alf":
            g3.patch_walnut_h4k4_alf(m, _small_alf_cfg())
        else:
            g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
    chain = g3.validate_walnut_h4k4_g3_stack(m)["forward_chain"]
    assert chain == ["5B_SCOPE", "QM", "ALF", "G1", "BASE"], chain
    m.train()
    out = _fwd(m, frames, prompt, return_aux=True)
    assert "qm_coarse_logits_iter1" in out and torch.isfinite(out["mask_logits"]).all()
    (out["mask_logits"].float().square().mean() + out["qm_coarse_logits"].float().square().mean()).backward()
    assert m.alf.frontier_logit.grad is not None and m.qm_refiner.ca_q.weight.grad is not None
    g3.unpatch_walnut_h4k4_query_mask_k2(m)
    g3.unpatch_walnut_h4k4_alf(m)
    assert g3.validate_walnut_h4k4_g3_stack(m)["forward_chain"] == ["5B_SCOPE", "G1", "BASE"]
    m.eval()
    with torch.no_grad():
        o = _fwd(m, frames, prompt)
    assert "qm_coarse_logits" not in o and torch.isfinite(o["mask_logits"]).all()
    # Upstream layers unwind in LIFO order (5b scope first; G1 cannot splice itself out from under a 5b scope,
    # which is a pre-existing G1 x 5b property independent of G3).
    unpatch_fused_resid_add_and_memset_sm103(m)
    assert g3.validate_walnut_h4k4_g3_stack(m)["forward_chain"] == ["G1", "BASE"]
    g1.unpatch_walnut_h4k4_g1_fusions(m)
    assert "forward" not in m.__dict__, m.__dict__.get("forward")


# =============================================================================
# 4. Zero-pollution / step-0 identity
# =============================================================================


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
def test_qm_step0_bit_exact_and_kwargs_transparent(pattern: tuple[str, ...]) -> None:
    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    g1.patch_walnut_h4k4_g1_fusions(m)
    g3.patch_walnut_h4k4_alf(m, _small_alf_cfg())
    frames, prompt, _ = _inputs(dev)
    m.eval()
    with torch.no_grad():
        ref = _fwd(m, frames, prompt, eval_passes_override=1, alf_return_slots=True)
        ref2 = _fwd(m, frames, prompt, eval_passes_override=1, alf_return_slots=True)
    g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
    assert float(m.qm_refiner.out_gate.abs().max()) == 0.0
    with torch.no_grad():
        out = _fwd(m, frames, prompt, eval_passes_override=1, alf_return_slots=True)
        # refiner-level exact identity on the real trunk top features
        x_top = torch.randn(2, 4, 8, 8, 128, device=dev)
        xr = m.qm_refiner(x_top, prompt)[0]
    assert torch.equal(xr, x_top)
    _assert_matches_ref(out["mask_logits"], ref["mask_logits"], ref2["mask_logits"], "QM step-0 mask_logits")
    assert len(out["alf_slots"]) == 16 and out["alf_z_top"].shape == ref["alf_z_top"].shape  # ALF kwargs went through
    # query-slot streaming kwargs through QM
    with torch.no_grad():
        q = ([s[:, -1:].contiguous() for s in out["alf_slots"]], out["alf_z_top"][:, -1:].contiguous())
        o2 = _fwd(m, frames, prompt, alf_query_prev=q, alf_return_slots=True)
    assert torch.isfinite(o2["mask_logits"]).all() and o2["qm_online_state"].shape == (2, 16, 64)
    assert "qm_coarse_logits_iter1" not in o2  # iter-1 tap only in training


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
def test_alf_zero_pollution(pattern: tuple[str, ...]) -> None:
    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    g1.patch_walnut_h4k4_g1_fusions(m)
    frames, prompt, _ = _inputs(dev)
    m.eval()
    with torch.no_grad():
        ref = _fwd(m, frames, prompt)["mask_logits"]
        ref2 = _fwd(m, frames, prompt)["mask_logits"]
    rep = g3.patch_walnut_h4k4_alf(m, _small_alf_cfg())
    assert rep["sink_init_logit"] == -3.0 and rep["g1_trunk_under_alf"]
    alf = m.alf
    assert torch.all(alf.sink_logit == -3.0)
    # (a) Start25 inactive: bit-exact vs plain (eval) and exact zero-touch (train)
    g3.set_walnut_h4k4_alf_active(m, False)
    with torch.no_grad():
        _assert_matches_ref(_fwd(m, frames, prompt)["mask_logits"], ref, ref2, "ALF inactive eval")
    # (b) zero-init frontier_proj_up => M_s(v) == v exactly ; zero embed-inject => delta == 0 exactly
    assert float(alf.frontier_proj_up.abs().max()) == 0.0 and float(alf.embed_inject_proj.abs().max()) == 0.0
    B, T, N, D = 2, 4, 64, 128
    slots = [torch.randn(B, T, N, D, device=dev, dtype=torch.bfloat16) for _ in range(16)]
    z = torch.randn(B, T, N, D, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        pv, ps, dx = alf.prepare_feedback_inputs(slots, z)
        raw = torch.stack([s[:, :-1].reshape(-1, D) for s in slots], 0).contiguous()
        exp = alf_tri.fused_alf_win_mean_sm103(raw, win_size=4)
    assert ps is None and not isinstance(pv, tuple) and torch.equal(pv, exp)
    assert dx is not None and float(dx.abs().max()) == 0.0
    # (c) rho -> 0: ALF 2-pass active == plain 1-pass trunk (different block entrypoints => tolerance)
    g3.set_walnut_h4k4_alf_active(m, True)
    with torch.no_grad():
        alf.frontier_logit.fill_(-40.0)
        act = _fwd(m, frames, prompt)["mask_logits"]
    torch.testing.assert_close(act.float(), ref.float(), atol=3e-2, rtol=2e-2)
    g3.unpatch_walnut_h4k4_alf(m)


# =============================================================================
# 5. Optimizer groups
# =============================================================================


@CUDA
@pytest.mark.parametrize("og_mult", [2.0, 3.0, 4.0])
def test_g3_optimizer_dedicated_groups_and_updates(og_mult: float) -> None:
    dev = torch.device("cuda")
    m = _mini(PATTERNS[1], dev)
    g3.patch_walnut_h4k4_alf(m, _small_alf_cfg())
    g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
    aux_lr = 0.0011
    opt = g3.build_walnut_h4k4_g3_optimizer(m, aux_lr=aux_lr, out_gate_lr_mult=og_mult)
    groups = {g.get("group_name"): g for g in opt.param_groups}
    gf, go = groups[g3.G3_ALF_FRONTIER_GROUP], groups[g3.G3_QM_OUT_GATE_GROUP]
    assert {id(p) for p in gf["params"]} == {id(m.alf.frontier_proj_down), id(m.alf.frontier_proj_up)}
    assert [id(p) for p in go["params"]] == [id(m.qm_refiner.out_gate)]
    assert gf["lr"] == pytest.approx(4.0 * aux_lr) and gf["base_lr"] == pytest.approx(4.0 * aux_lr)
    assert go["lr"] == pytest.approx(og_mult * aux_lr)
    for g in (gf, go):
        assert g["weight_decay"] == pytest.approx(0.027) and g["cautious"] and g["cautious_wd"] and g["is_aux"]
    # 0 dup / 0 dropped (also re-verified internally)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == sum(1 for p in m.parameters() if p.requires_grad)
    # idempotent re-split
    g3.split_g3_aux_lr_param_groups(opt, m, aux_lr=aux_lr, out_gate_lr_mult=og_mult)
    assert len([g for g in opt.param_groups if g.get("group_name") == g3.G3_ALF_FRONTIER_GROUP]) == 1
    # first step: Adam update ~= lr * sign(g) => |dp| ~ 4 x aux_lr on frontier_proj; wd live on out_gate
    with torch.no_grad():
        m.qm_refiner.out_gate.fill_(0.5)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    torch.manual_seed(3)
    for n, p in m.named_parameters():
        p.grad = torch.randn_like(p) * 1e-2
    m.qm_refiner.out_gate.grad = torch.zeros_like(m.qm_refiner.out_gate)
    opt.step()
    torch.cuda.synchronize()
    for n in ("alf.frontier_proj_down", "alf.frontier_proj_up"):
        p = dict(m.named_parameters())[n]
        d = (p.detach() - before[n]).abs()
        assert float(d.max()) > 0.0, n
        med = float(d.float().median())
        assert 3.0 * aux_lr < med < 5.0 * aux_lr, f"{n} median |dp|={med:.3e}, expected ~4x aux_lr"
    og = m.qm_refiner.out_gate.detach()
    exp = 0.5 * (1.0 - og_mult * aux_lr * 0.027)
    torch.testing.assert_close(og, torch.full_like(og, exp), atol=1e-6, rtol=0)  # zero grad => pure decoupled wd
    with pytest.raises(ValueError):
        g3.split_g3_aux_lr_param_groups(opt, m, aux_lr=aux_lr, out_gate_lr_mult=1.5)
    with pytest.raises(RuntimeError, match="before the first optimizer step"):
        opt2_groups_owner = [o for o in g3._iter_opt_children(opt) if isinstance(o, torch.optim.Optimizer)]
        assert opt2_groups_owner
        for g in opt.param_groups:
            if g.get("group_name") == g3.G3_QM_OUT_GATE_GROUP:
                g["group_name"] = "aux_norms"  # simulate an un-split optimizer after stepping
        g3.split_g3_aux_lr_param_groups(opt, m, aux_lr=aux_lr, out_gate_lr_mult=og_mult)


@CUDA
def test_g3_optimizer_noop_without_alf_qm_matches_b0_builder() -> None:
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_128m_optimizer

    dev = torch.device("cuda")
    m = _mini(PATTERNS[0], dev)
    o_b0 = build_walnut_128m_optimizer(m, lr=0.025, aux_lr=0.0011, weight_decay=0.004, mlp_lr=0.00105, mlp_wd=0.043)
    o_g3 = g3.build_walnut_h4k4_g3_optimizer(m)
    sig = lambda o: [(g.get("group_name"), len(g["params"]), g["lr"], g.get("weight_decay")) for g in o.param_groups]  # noqa: E731
    assert sig(o_b0) == sig(o_g3)
    assert g3.G3_ALF_FRONTIER_GROUP not in [s[0] for s in sig(o_g3)]


# =============================================================================
# 6. Loss: VOSLossQ4Gen20D + QM aux
# =============================================================================


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
def test_gen20d_with_qm_aux_fwd_bwd(pattern: tuple[str, ...]) -> None:
    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    g3.apply_walnut_h4k4_g3_stack(m, alf_cfg=_small_alf_cfg(), qm_cfg=_small_qm_cfg())
    base_crit = g3.build_walnut_h4k4_gen20d_criterion(dev)
    crit = g3.patch_vos_loss_gen20d_qm_aux(base_crit, coarse_weight=0.15, iter1_weight=0.075)
    frames, prompt, targets = _inputs(dev)
    m.train()
    out = _fwd(m, frames, prompt, return_aux=True)
    kw = dict(
        occ_logits=out.get("occ_logits"), aux_mask_logits=out.get("aux_mask_logits"),
        corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
        unc_logits=out.get("unc_logits"),
    )
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_base, _ = base_crit(out["mask_logits"], targets, return_metrics=False, **kw)
        l_pass, _ = crit(out["mask_logits"], targets, return_metrics=False, **kw)
        l_qm, met = crit(out["mask_logits"], targets, return_metrics=True, **kw, **g3.qm_aux_loss_kwargs(out))
    assert torch.equal(l_pass, l_base)  # exact passthrough without QM tensors
    assert float(l_qm) > float(l_base) and "loss_qm_coarse" in met and "loss_qm_iter1" in met
    l_qm.backward()
    g = m.qm_refiner.sp_k_proj.weight.grad
    assert g is not None and float(g.abs().max()) > 0.0  # aux supervision trains QM even with out_gate == 0
    assert m.qm_refiner.out_gate.grad is not None
    assert g3.unpatch_vos_loss_gen20d_qm_aux(crit) is base_crit


# =============================================================================
# 7. regional_compile(fullgraph=True) + DDP(static_graph=True)
# =============================================================================


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
def test_regional_compile_fullgraph_zero_graph_breaks(pattern: tuple[str, ...]) -> None:
    from torch._dynamo.utils import counters

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

    torch._dynamo.reset()
    counters.clear()
    dev = torch.device("cuda")
    m = _mini(pattern, dev)
    g3.apply_walnut_h4k4_g3_stack(m, alf_cfg=_small_alf_cfg(), qm_cfg=_small_qm_cfg())
    apply_regional_compile(m, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    assert g3.compile_walnut_h4k4_g3_regions(m, fullgraph=True, cudagraphs=True) == ["qm_refiner"]
    assert m.qm_refiner._g3_compile_mode == "reduce-overhead"
    frames, prompt, targets = _inputs(dev)
    for step in range(3):
        g3.set_walnut_h4k4_alf_active(m, step > 0)  # Start25 -> active
        m.train()
        m.zero_grad(set_to_none=True)
        out = _fwd(m, frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["qm_coarse_logits_iter1"].float().square().mean()
        loss.backward()
        assert torch.isfinite(loss)
    # bug-hunter #2121: alive refiner .grads (grad accumulation / aux-only zeroing) must fail loudly, not corrupt
    with pytest.raises(RuntimeError, match="CUDA-graph"):
        _fwd(m, frames, prompt, return_aux=True)
    m.eval()
    with torch.no_grad():
        o = _fwd(m, frames, prompt)
    assert torch.isfinite(o["mask_logits"]).all()
    assert dict(counters["graph_break"]) == {}, dict(counters["graph_break"])
    torch._dynamo.reset()


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
def test_ddp_static_graph_alf_qm_start25(pattern: tuple[str, ...]) -> None:
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer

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
        g3.apply_walnut_h4k4_g3_stack(m, alf_cfg=_small_alf_cfg(), qm_cfg=_small_qm_cfg())
        opt = g3.build_walnut_h4k4_g3_optimizer(m)
        zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        attach_clip_scale_to_optimizer(opt, zclip)
        crit = g3.VOSLossQ4Gen20DWithQMAux(g3.build_walnut_h4k4_gen20d_criterion(dev))
        g3.compile_walnut_h4k4_g3_regions(m, cudagraphs=True)  # CUDA-graph QM region under DDP(static_graph)
        ddp_m = nn.parallel.DistributedDataParallel(m, device_ids=[dev.index or 0], static_graph=True)
        og0 = m.qm_refiner.out_gate.detach().clone()
        for step in range(4):
            g3.set_walnut_h4k4_alf_active(m, step >= 2)
            frames, prompt, targets = _inputs(dev, seed=10 + step)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_m(frames, prompt, return_aux=True)
                loss, _ = crit(
                    out["mask_logits"], targets, occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                    pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), unc_logits=out.get("unc_logits"),
                    return_metrics=False, **g3.qm_aux_loss_kwargs(out),
                )
                # Same as G1 `test_ddp_static_graph_both_patterns`: the Walnut criterion has pass1/unc weights 0,
                # so keep `iter_corr.{pass1_mask_head, unc_head}` in the graph (identical with/without G3).
                loss = loss + 0.01 * out["pass1_mask_logits_s4"].float().pow(2).mean()
                loss = loss + 0.01 * out["unc_logits"].float().pow(2).mean()
            assert torch.isfinite(loss)
            loss.backward()
            missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
            assert not missing, f"step {step}: params without grad under static_graph: {missing[:8]}"
            zclip.clip(m.parameters())
            opt.step()
        assert not torch.equal(m.qm_refiner.out_gate.detach(), og0)  # out_gate learns through the 3x group
    finally:
        if did_init and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 8. eval_vos_streaming W=8 / W=16 parity + 1-pass ALF f_{t-1} carry
# =============================================================================


def _import_eval_streaming() -> Any:
    p = str(REPO_ROOT / "b300_400m_scratch" / "results_vos")
    if p not in sys.path:
        sys.path.insert(0, p)
    import eval_vos_streaming as evs  # type: ignore

    return evs


class _Recorder(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.module = inner  # unwrappable like DDP
        self.calls: list[dict[str, Any]] = []

    def forward(self, frames: torch.Tensor, prompt: torch.Tensor, **kw: Any) -> dict[str, Any]:
        out = self.module(frames, prompt, **kw)
        rec_kw = {k: v for k, v in kw.items()}
        self.calls.append({"frames": frames.clone(), "prompt": prompt.clone(), "kw": rec_kw, "ml": out["mask_logits"].clone(),
                           "slots": [s.clone() for s in out.get("alf_slots", [])], "z": out.get("alf_z_top")})
        return out


@CUDA
@pytest.mark.parametrize("pattern", PATTERNS, ids=PIDS)
@pytest.mark.parametrize("window", [8, 16])
def test_eval_vos_streaming_parity_and_alf_carry(pattern: tuple[str, ...], window: int) -> None:
    evs = _import_eval_streaming()
    dev = torch.device("cuda")
    m = _mini(pattern, dev, extra={"t_len": 16})
    g3.apply_walnut_h4k4_g3_stack(m, alf_cfg=_small_alf_cfg(), qm_cfg=_small_qm_cfg())
    with torch.no_grad():  # open the gates so ALF + QM both influence outputs
        m.qm_refiner.out_gate.fill_(0.5)
        m.qm_refiner.delta_gates.fill_(0.5)
        m.alf.frontier_proj_up.normal_(0.0, 0.05)
    m.eval()
    rec = _Recorder(m)
    wrapper = g3.WalnutH4K4G3StreamingModel(rec)
    cfg = evs.SlidingWindowConfig(window_size=window, img_size=128, mem_policy="spread")
    ad = evs.SlidingWindowStreamingAdapter(wrapper, cfg, device=dev)
    g = torch.Generator().manual_seed(7)
    vid = [torch.randint(0, 256, (3, 128, 128), dtype=torch.uint8, generator=g) for _ in range(window + 4)]
    pm = (torch.rand(1, 128, 128, generator=g) > 0.7).float()
    ad.reset(vid[0], pm, 0)
    n_ticks = len(vid) - 1
    for t in range(1, len(vid)):
        ml, ol, info = ad.step_strict(vid[t], t)
        assert torch.isfinite(ml).all() and info["window_len"] <= window
    assert {k: wrapper.stats[k] for k in ("carry_ticks", "fresh_ticks", "passthrough_ticks", "evictions")} == \
        {"carry_ticks": n_ticks - 1, "fresh_ticks": 1, "passthrough_ticks": 0, "evictions": 0}
    assert rec.calls[0]["kw"].get("eval_passes_override") == 1
    # replay: each carried tick == direct model call with f_{t-1} from the PREVIOUS tick's last frame (causal)
    for k in range(1, n_ticks):
        prev, cur = rec.calls[k - 1], rec.calls[k]
        q_slots, q_z = cur["kw"]["alf_query_prev"]
        assert len(q_slots) == 16
        for a, b in zip(q_slots, prev["slots"]):
            assert torch.equal(a, b[:, -1:])
        assert torch.equal(q_z, prev["z"][:, -1:])
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            again = m(cur["frames"], cur["prompt"], alf_query_prev=(q_slots, q_z), return_aux=False)
        torch.testing.assert_close(again["mask_logits"], cur["ml"], atol=2e-2, rtol=1e-2)
    # new object/prompt => carry resets (no cross-stream leakage)
    ad.reset(vid[0], 1.0 - pm, 0)
    ad.step_strict(vid[1], 1)
    assert wrapper.stats["fresh_ticks"] == 2
    # plain (no carry) adapter == direct window forward (QM per-window causal state); W parity
    wrapper_plain = g3.WalnutH4K4G3StreamingModel(_Recorder(m), alf_query_carry=False)
    ad2 = evs.SlidingWindowStreamingAdapter(wrapper_plain, cfg, device=dev)
    ad2.reset(vid[0], pm, 0)
    for t in range(1, 6):
        ml2, _, _ = ad2.step_strict(vid[t], t)
        c = wrapper_plain.model.calls[-1]
        assert c["frames"].shape[1] <= window
        assert torch.equal(ml2, c["ml"][0, -1, 0].float().cpu())
    assert wrapper_plain.stats["passthrough_ticks"] == 5


@CUDA
@pytest.mark.parametrize("tta", ["hflip", "hflip_ms640"])
def test_eval_vos_streaming_alf_carry_per_tta_view(tta: str) -> None:
    """bug-hunter #2102 [P2]: TTA views must each keep their own f_{t-1} carry (no thrash, no cross-view leak)."""
    evs = _import_eval_streaming()
    dev = torch.device("cuda")
    m = _mini(PATTERNS[0], dev, extra={"t_len": 16})
    g3.apply_walnut_h4k4_g3_stack(m, alf_cfg=_small_alf_cfg(), qm_cfg=_small_qm_cfg())
    m.eval()
    rec = _Recorder(m)
    wrapper = g3.WalnutH4K4G3StreamingModel(rec)
    cfg = evs.SlidingWindowConfig(window_size=8, img_size=128, mem_policy="spread", tta=tta)
    ad = evs.SlidingWindowStreamingAdapter(wrapper, cfg, device=dev)
    g = torch.Generator().manual_seed(11)
    vid = [torch.randint(0, 256, (3, 128, 128), dtype=torch.uint8, generator=g) for _ in range(7)]
    pm = torch.zeros(1, 128, 128)
    pm[:, 30:70, 60:120] = 1.0  # deliberately NOT flip-symmetric
    ad.reset(vid[0], pm, 0)
    for t in range(1, len(vid)):
        ad.step_strict(vid[t], t)
    n_views = 2 if tta == "hflip" else 4
    n_ticks = len(vid) - 1
    st4 = {k: wrapper.stats[k] for k in ("carry_ticks", "fresh_ticks", "passthrough_ticks", "evictions")}
    assert st4 == {"carry_ticks": n_views * (n_ticks - 1), "fresh_ticks": n_views, "passthrough_ticks": 0, "evictions": 0}
    calls = rec.calls
    assert len(calls) == n_views * n_ticks
    for i in range(n_views, len(calls)):
        q_slots, q_z = calls[i]["kw"]["alf_query_prev"]
        same_view_prev = calls[i - n_views]
        assert torch.equal(calls[i]["prompt"], same_view_prev["prompt"])
        assert torch.equal(q_z, same_view_prev["z"][:, -1:])
        for a, b in zip(q_slots, same_view_prev["slots"]):
            assert torch.equal(a, b[:, -1:])
    # neon #2118 [P3]: an undersized cache degrades to correct-but-fresh ticks and says so (no cross-view mixing)
    small = g3.WalnutH4K4G3StreamingModel(m, max_views=1)
    ad_s = evs.SlidingWindowStreamingAdapter(small, cfg, device=dev)
    ad_s.reset(vid[0], pm, 0)
    with pytest.warns(UserWarning, match="evicted a carry entry"):
        for t in range(1, 4):
            ad_s.step_strict(vid[t], t)
    assert small.stats["carry_ticks"] == 0 and small.stats["fresh_ticks"] == 3 * n_views
    assert small.stats["evictions"] == 3 * n_views - 1


@CUDA
def test_qm_refiner_causal_no_future_leak() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(2)
    r = g3.G3QueryMaskRefinerLoop(128, _small_qm_cfg(out_gate_init=0.5, delta_gate_init=0.5)).to(dev).eval()
    x = torch.randn(1, 8, 8, 8, 128, device=dev)
    pm = (torch.rand(1, 1, 64, 64, device=dev) > 0.6).float()
    with torch.no_grad():
        a = r(x, pm, return_iter1=True)
        x2 = x.clone()
        x2[:, 5:] = torch.randn_like(x2[:, 5:])  # perturb future frames only
        b = r(x2, pm, return_iter1=True)
    assert torch.equal(a[1][:, :5], b[1][:, :5]) and torch.equal(a[3][:, :5], b[3][:, :5])
    assert torch.equal(a[0][:, :5], b[0][:, :5])
    assert not torch.equal(a[1][:, 5:], b[1][:, 5:])


# =============================================================================
# 9. ptxas sm_103a 0/0/0 + 0 data-dependent barrier branches (ALF kernels)
# =============================================================================



def _scan_divergent_barriers(ptx: str) -> list[tuple[int, str, list[str]]]:
    """Delegate to the vendored repo scanner (`ptx_barrier_scan.scan`: fixpoint taint + loop-label aware, #2151)."""
    from gb300_speedup_lab.walnut_h4k4_lab import ptx_barrier_scan

    return ptx_barrier_scan.scan(ptx)


def test_divergent_barrier_scanner_self_check() -> None:
    bad = "\n".join([
        "ld.global.b32 %r1, [%rd1];",
        "setp.gt.s32 %p1, %r1, 0;",
        "@%p1 bra $L__BB0_2;",
        "bar.sync 0;",
        "$L__BB0_2:",
        "ret;",
    ])
    good = bad.replace("ld.global.b32 %r1, [%rd1];", "mov.u32 %r1, %tid.x;")
    assert _scan_divergent_barriers(bad) and not _scan_divergent_barriers(good)


def _find_ptxas() -> str:
    cand = Path(torch.__file__).resolve().parents[1] / "triton" / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    if cand.is_file():
        return str(cand)
    p = shutil.which("ptxas-blackwell") or shutil.which("ptxas")
    assert p is not None, "ptxas-blackwell not found"
    return p


def _alf_compiled_kernels() -> list[tuple[str, Any]]:
    kernels = {
        "alf_slot_scores_fwd": alf_tri._alf_slot_scores_fwd_kernel,
        "alf_slot_scores_bwd_dv": alf_tri._alf_slot_scores_bwd_dv_kernel,
        "alf_mix_rmsnorm_fwd": alf_tri._alf_mix_rmsnorm_fwd_kernel,
        "alf_mix_rmsnorm_bwd": alf_tri._alf_mix_rmsnorm_bwd_kernel,
        "alf_win_mean_fwd": alf_tri._alf_win_mean_fwd_kernel,
        "alf_win_mean_bwd": alf_tri._alf_win_mean_bwd_kernel,
    }
    out: list[tuple[str, Any]] = []
    for name, kern in kernels.items():
        for entry in (getattr(kern, "device_caches", None) or {}).values():
            sub = entry[0] if isinstance(entry, (tuple, list)) and entry else entry
            if isinstance(sub, dict):
                out.extend((name, ck) for ck in sub.values())
    return out


@CUDA
def test_ptxas_sm103a_zero_spills_and_no_divergent_barriers_alf_kernels() -> None:
    dev = torch.device("cuda")
    ptxas = _find_ptxas()
    # Warm every production + adversarial ALF specialization: D in {128, 2048}, bf16/fp32, prefix R in {0, 8},
    # sink on/off, depth-softmax (slot scores) on/off, norm on/off.
    for D in (128, 2048):
        for dt in (torch.bfloat16, torch.float32):
            for mode, sink in (("alf_win4", True), ("alf_win4", False), ("alf_full", True)):
                cfg = alf_mod.ALFConfig(mode=mode, proj_rank=16, use_cmm_sink=sink, sink_init_logit=-3.0, pass1_detach=False)
                alf = alf_mod.AttentionLatentFeedback(D, 2, cfg).to(dev)
                with torch.no_grad():
                    if alf.frontier_query is not None:
                        alf.frontier_query.normal_(0, 0.1)
                B, T, N = 1, 3, 40
                slots = [torch.randn(B, T, N, D, device=dev, dtype=dt, requires_grad=True) for _ in range(4)]
                z = torch.randn(B, T, N, D, device=dev, dtype=dt, requires_grad=True)
                pv, ps, _dx = alf.prepare_feedback_inputs(slots, z)
                for R in (0, 8):
                    for j, nw in ((0, None), (1, torch.ones(D, device=dev))):
                        if R:
                            x = torch.randn(B, R + T * N, D, device=dev, dtype=dt, requires_grad=True)
                            h = alf.mix_sublayer(j, x, pv, ps, norm_weight=nw, prefix_r=R, spatial_tn=(T, N))
                        else:
                            x = torch.randn(B, T, N, D, device=dev, dtype=dt, requires_grad=True)
                            h = alf.mix_sublayer(j, x, pv, ps, norm_weight=nw)
                        h.float().square().mean().backward(retain_graph=True)
    # neon-auditor #2105: production H4-K4 row counts reach ROWS_PER_CTA = min(16, cdiv(rows, 4096)) = 16 at
    # 8x8x512 / 4x16x512 (D=2048, alf_win4 S_ELIG=1 + CMM sink, norm on/off, dpv on). Warm rpc in {2, 8, 16}.
    for N in (2048, 8192, 16384):
        cfg = g3.make_walnut_h4k4_alf_win4_sink_config(proj_rank=16, pass1_detach=False)
        alf = alf_mod.AttentionLatentFeedback(2048, 1, cfg).to(dev)
        B, T = 1, 4
        slots = [torch.randn(B, T, N, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
        z = torch.randn(B, T, N, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
        pv, ps, _dx = alf.prepare_feedback_inputs(slots, z)
        for j, nw in ((0, None), (1, torch.ones(2048, device=dev))):
            x = torch.randn(B, T, N, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
            alf.mix_sublayer(j, x, pv, ps, norm_weight=nw).float().square().mean().backward(retain_graph=True)
        del slots, z, pv, x
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    comp = _alf_compiled_kernels()
    names = {n for n, _ in comp}
    assert names == {"alf_slot_scores_fwd", "alf_slot_scores_bwd_dv", "alf_mix_rmsnorm_fwd", "alf_mix_rmsnorm_bwd",
                     "alf_win_mean_fwd", "alf_win_mean_bwd"}, names
    spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    work = CACHE_TMP / "ptxas_audit_g3"
    work.mkdir(parents=True, exist_ok=True)
    violations: list[str] = []
    for idx, (name, ck) in enumerate(comp):
        init = getattr(ck, "_init_handles", None)
        if callable(init):
            init()
        ptx = ck.asm.get("ptx")
        assert ptx and ".target sm_103a" in ptx, f"{name}: missing sm_103a PTX"
        assert int(getattr(ck.metadata, "shared", 0)) <= 99 * 1024
        assert not _scan_divergent_barriers(ptx), f"{name}: data-dependent branch around a CTA barrier"
        pf, cf = work / f"g3_{idx}.ptx", work / f"g3_{idx}.cubin"
        pf.write_text(ptx, encoding="utf-8")
        for flags in (["-O3"], ["-O3", "-lineinfo", "--regAllocOptLevel=2"]):
            proc = subprocess.run([ptxas, "-arch=sm_103a", "-v", *flags, str(pf), "-o", str(cf)], capture_output=True, text=True, timeout=120)
            assert proc.returncode == 0, proc.stderr
            mm = spill_re.findall(proc.stderr + proc.stdout)
            assert mm, proc.stderr
            for st, ss, sl in mm:
                if (int(st), int(ss), int(sl)) != (0, 0, 0):
                    cm = ck.metadata
                    violations.append(f"{name} nw={getattr(cm, 'num_warps', '?')} {flags}: {st}/{ss}/{sl} B "
                                      f"consts={getattr(getattr(ck, 'src', None), 'constants', None)}")
        pf.unlink(missing_ok=True)
        cf.unlink(missing_ok=True)
    assert len(comp) >= 12, len(comp)
    assert not violations, "sm_103a spill violations:\n" + "\n".join(violations)


# =============================================================================
# 10. G7 B-2: 8-GPU sharded HybridOptimizer `pre_seen_ids` invariance (Walnut upstream note)
# =============================================================================


def _build_sharded_hyb(m: nn.Module, rank: int, world: int) -> tuple[Any, Any]:
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    part = partition_vos_model(m)
    sharding = build_sharding_plan(part.matrix_params, rank=rank, world_size=world)
    kw = {  # identical to `bench_alf_power_sm103.build_walnut_128m_optimizer`
        "mlp_lr": 0.00105, "mlp_wd": 0.043, "mlp_ns_precond": "aol", "mlp_syrk_ns_mode": "auto",
        "aux_conv_lr": 0.001, "aux_conv_wd": 0.02, "aux_conv_ns_precond": "aol", "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5, "sketch_seed": 42, "use_tma_syrk": True, "exact_cov_every": 1,
        "staggered_refresh": True, "refresh_freq": 20, "stag_max_chunks": 8, "schur_min_block": 256,
        "split_pole_streams": True, "max_refresh_streams": 2, "bg_staggered_refresh": True,
    }
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3", partition=part, sharding=sharding, lr=0.025, aux_lr=0.0011,
        weight_decay=0.004, embed_weight_decay=0.027, betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=kw,
    )
    return opt, sharding


@CUDA
def test_verify_g3_sharded_pre_seen_ids_invariance() -> None:
    dev = torch.device("cuda")
    m = _mini(PATTERNS[1], dev)
    g3.patch_walnut_h4k4_alf(m, _small_alf_cfg())
    g3.patch_walnut_h4k4_query_mask_k2(m, _small_qm_cfg())
    trainable = {id(p) for p in m.parameters() if p.requires_grad}
    world = 8
    local_by_rank: list[set[int]] = []
    for rank in range(world):
        opt, sharding = _build_sharded_hyb(m, rank, world)
        pre = g3.g3_foreign_shard_param_ids(opt, sharding)
        assert pre, "a sharded rank must have foreign-owned params"
        rep = g3.split_g3_aux_lr_param_groups(opt, m, aux_lr=0.0011, pre_seen_ids=pre)
        assert set(rep["groups"]) == {g3.G3_ALF_FRONTIER_GROUP, g3.G3_QM_OUT_GATE_GROUP}
        local = {id(p) for g in opt.param_groups for p in g["params"]}
        local_by_rank.append(local)
        assert local | pre == trainable and not (local & pre)  # exact local ⊎ foreign partition
        # without pre_seen_ids the single-rank coverage invariant must fail loudly
        with pytest.raises(AssertionError, match="coverage mismatch"):
            g3.verify_g3_optimizer_groups(opt, m, aux_lr=0.0011)
        # adversarial pre_seen sets
        one_local = next(iter(local - {id(m.alf.frontier_proj_up)}))
        with pytest.raises(AssertionError, match="double ownership"):
            g3.verify_g3_optimizer_groups(opt, m, aux_lr=0.0011, pre_seen_ids=pre | {one_local})
        with pytest.raises(AssertionError, match="coverage mismatch"):
            g3.verify_g3_optimizer_groups(opt, m, aux_lr=0.0011, pre_seen_ids=set(list(pre)[1:]))
        with pytest.raises(AssertionError, match="not trainable"):
            g3.verify_g3_optimizer_groups(opt, m, aux_lr=0.0011, pre_seen_ids=pre | {id(object())})
        # bug-hunter #2178 P3(b): a G3 target that is not local (claimed foreign) must fail loudly
        gf = [g for g in opt.param_groups if g.get("group_name") == g3.G3_ALF_FRONTIER_GROUP][0]
        up = m.alf.frontier_proj_up
        gf["params"] = [q for q in gf["params"] if q is not up]
        with pytest.raises(AssertionError, match="held locally"):
            g3.verify_g3_optimizer_groups(opt, m, aux_lr=0.0011, pre_seen_ids=pre | {id(up)})
        gf["params"].append(up)
        g3.verify_g3_optimizer_groups(opt, m, aux_lr=0.0011, pre_seen_ids=pre)
    # G3 dedicated groups + every ALF param are replicated on all ranks; every other param owned by >= 1 rank
    for p in (m.alf.frontier_proj_down, m.alf.frontier_proj_up, m.qm_refiner.out_gate, *m.alf.parameters()):
        assert all(id(p) in loc for loc in local_by_rank)
    assert set().union(*local_by_rank) == trainable
    counts = {pid: sum(pid in loc for loc in local_by_rank) for pid in trainable}
    # bug-hunter #2178 P3(a): every param is either replicated on all ranks or owned by exactly one rank
    assert set(counts.values()) <= {1, world}, collections.Counter(counts.values())
    assert any(c == 1 for c in counts.values()), "sharding must split some matrices/experts across ranks"


# =============================================================================
# 10. Task G9-A Bug 3 (streaming wrapper) + Task G10 (QM-K2 hardening) -- CPU unless marked
# =============================================================================


class _StubALFModel(nn.Module):
    """Row-independent stand-in with a real (active) `AttentionLatentFeedback`: outputs are a deterministic function
    of each row's frames / prompt / carried `alf_query_prev` (exact fp32, batch-composition invariant)."""

    def __init__(self) -> None:
        super().__init__()
        self.alf = alf_mod.AttentionLatentFeedback(8, 1, _small_alf_cfg())
        self.calls: list[dict[str, Any]] = []
        self.eval()

    def forward(self, frames: torch.Tensor, prompt: torch.Tensor, *, alf_return_slots: bool = False,
                alf_query_prev: Any = None, eval_passes_override: int | None = None, **kw: Any) -> dict[str, Any]:
        B, T = int(frames.shape[0]), int(frames.shape[1])
        base = frames.double().mean(dim=(2, 3, 4)) + prompt.double().mean(dim=tuple(range(1, prompt.dim())))[:, None]
        if alf_query_prev is not None:
            carry = alf_query_prev[1].double().reshape(B, -1).sum(1) + sum(s.double().reshape(B, -1).sum(1) for s in alf_query_prev[0])
            base = base + 0.25 * torch.tanh(carry)[:, None]
        ml = base.float()
        self.calls.append({"B": B, "carried": alf_query_prev is not None, "epo": eval_passes_override, "kw": dict(kw)})
        out: dict[str, Any] = {"mask_logits": ml.view(B, T, 1, 1, 1).expand(B, T, 1, 2, 2).contiguous(),
                               "per_row_meta": torch.arange(B, dtype=torch.float32), "scalar_meta": 7}
        if alf_return_slots:
            out["alf_slots"] = [ml[:, :, None] * (j + 1) for j in range(2)]
            out["alf_z_top"] = ml[:, :, None, None]
        return out


def _stub_clip(seed: int, T: int = 3, S: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 12, 3, S, S, generator=g), (torch.rand(1, 1, S, S, generator=g) > 0.5).float()


def _window(clip: torch.Tensor, t: int, T: int = 3) -> torch.Tensor:
    """Pinned slot-0 frame + the last T-1 frames ending at t (sliding-window adapter layout)."""
    idx = [0] + [max(1, t - T + 2 + i) for i in range(T - 1)]
    return clip[:, idx]


def test_streaming_lru_identity_abb_and_eviction_no_tensor_eq_crash() -> None:
    m = _StubALFModel()
    w = g3.WalnutH4K4G3StreamingModel(m, max_views=2)
    (ca, pa), (cb, pb), (cc, pc) = _stub_clip(1), _stub_clip(2), _stub_clip(3)
    w(_window(ca, 1), pa)
    w(_window(cb, 1), pb)
    w(_window(cb, 2), pb)                 # A, B, B: LRU refresh of the 2nd entry (old `list.remove` -> tensor ==)
    w(_window(ca, 2), pa)                 # A carried, moved to MRU
    assert w.stats["fresh_ticks"] == 2 and w.stats["carry_ticks"] == 2 and w.stats["evictions"] == 0
    assert [e is w._entries[i] for i, e in enumerate(w._entries)] == [True, True]
    with pytest.warns(UserWarning, match="evicted a carry entry"):
        w(_window(cc, 1), pc)             # C evicts the LRU entry (= B)
    w(_window(ca, 3), pa)                 # A still cached
    w(_window(cb, 3), pb)                 # B was evicted -> fresh
    assert w.stats["evictions"] == 2 and w.stats["carry_ticks"] == 3 and w.stats["fresh_ticks"] == 4
    assert [c["carried"] for c in m.calls] == [False, False, True, True, False, True, False]


def test_streaming_eval_passes_override_pass_through() -> None:
    m = _StubALFModel()
    w = g3.WalnutH4K4G3StreamingModel(m)
    clip, pm = _stub_clip(4)
    w(_window(clip, 1), pm, eval_passes_override=2)          # caller override != 1 -> plain passthrough
    assert m.calls[-1]["epo"] == 2 and not m.calls[-1]["carried"] and w.stats["passthrough_ticks"] == 1
    w(_window(clip, 1), pm, eval_passes_override=1)          # == 1 -> carry protocol (fresh tick)
    w(_window(clip, 2), pm, eval_passes_override=1)          # carried tick keeps the caller's override
    assert [c["epo"] for c in m.calls[1:]] == [1, 1] and m.calls[2]["carried"]
    w(_window(clip, 3), pm, track_ids=["x"], eval_passes_override=3)
    assert m.calls[-1]["epo"] == 3 and "track_ids" not in m.calls[-1]["kw"]


def test_streaming_track_ids_dynamic_regroup_exact_vs_isolated_b1() -> None:
    clips = {f"trk{i}": _stub_clip(10 + i) for i in range(5)}
    # reference: every track streamed alone (B = 1, legacy batch-keyed carry)
    ref: dict[str, list[torch.Tensor]] = {}
    for tid, (clip, pm) in clips.items():
        wr = g3.WalnutH4K4G3StreamingModel(_StubALFModel())
        ref[tid] = [wr(_window(clip, t), pm)["mask_logits"] for t in range(1, 9)]
    # regrouped batches: tracks swap in / out of the rows, order changes, new tracks join late
    sched = [["trk0", "trk1"], ["trk1", "trk2", "trk0"], ["trk3", "trk0"], ["trk2", "trk3", "trk1", "trk0"],
             ["trk4", "trk2"], ["trk0", "trk4", "trk3", "trk1", "trk2"], ["trk1"], ["trk4", "trk0", "trk1"]]
    ticks = {tid: 0 for tid in clips}
    m = _StubALFModel()
    w = g3.WalnutH4K4G3StreamingModel(m)
    n_checked = 0
    for rows in sched:
        frames, pms, ts = [], [], []
        for tid in rows:
            ticks[tid] += 1
            clip, pm = clips[tid]
            frames.append(_window(clip, ticks[tid]))
            pms.append(pm)
            ts.append(ticks[tid])
        out = w(torch.cat(frames), torch.cat(pms), track_ids=rows, online_state=torch.arange(len(rows)).float())
        assert out["scalar_meta"] == 7
        for b, tid in enumerate(rows):
            assert torch.equal(out["mask_logits"][b : b + 1], ref[tid][ts[b] - 1]), (tid, ts[b])
            n_checked += 1
        carried = [ticks[tid] > 1 for tid in rows]
        pos_c = {b: i for i, b in enumerate([b for b in range(len(rows)) if carried[b]])}
        pos_f = {b: i for i, b in enumerate([b for b in range(len(rows)) if not carried[b]])}
        exp_meta = torch.tensor([float(pos_c[b] if carried[b] else pos_f[b]) for b in range(len(rows))])
        assert torch.equal(out["per_row_meta"], exp_meta)   # per-row tensors re-assembled in the caller's order
    assert n_checked == sum(len(r) for r in sched)
    assert w.stats["track_rows_fresh"] == 5 and w.stats["track_rows_carried"] == n_checked - 5
    # every mixed tick ran exactly 2 sub-batch calls; per-row tensor kwargs followed their rows
    assert all(c["kw"]["online_state"].numel() == c["B"] for c in m.calls)
    # a re-used track id with a NEW prompt starts fresh (no cross-video leak)
    clip, pm = clips["trk0"]
    w(_window(clip, 2), 1.0 - pm, track_ids=["trk0"])
    assert not m.calls[-1]["carried"]
    with pytest.raises(ValueError, match="unique"):
        w(torch.cat([_window(clip, 1)] * 2), torch.cat([pm] * 2), track_ids=["a", "a"])
    with pytest.raises(ValueError, match="entries for a batch"):
        w(_window(clip, 1), pm, track_ids=["a", "b"])


def test_streaming_track_lru_cap() -> None:
    m = _StubALFModel()
    w = g3.WalnutH4K4G3StreamingModel(m, max_tracks=2)
    clips = [_stub_clip(30 + i) for i in range(3)]
    for i, (c, p) in enumerate(clips):
        w(_window(c, 1), p, track_ids=[i])
    assert len(w._tracks) == 2 and w.stats["track_evictions"] == 1
    w(_window(clips[0][0], 2), clips[0][1], track_ids=[0])       # evicted -> fresh
    w(_window(clips[2][0], 2), clips[2][1], track_ids=[2])       # cached -> carried
    assert [c["carried"] for c in m.calls[-2:]] == [False, True]
    # per-row carry entries are standalone clones (never views pinning a whole sub-batch's storage)
    for e in w._tracks.values():
        for t_ in [*e["prev"][0], e["prev"][1]]:
            assert t_.untyped_storage().nbytes() == t_.numel() * t_.element_size()
    with pytest.raises(ValueError, match="not batch-major"):
        g3.WalnutH4K4G3StreamingModel._merge_rows([([0], torch.zeros(3, 1)), ([1, 2], torch.zeros(3, 2))], 3)
    w.reset()
    assert not w._tracks and not w._entries


# ---------------------------------------------------------------- G10 QM-K2: convex carry / norm bound / causality


def _qm_stream(r: Any, x: torch.Tensor, pm: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    st = None
    qs, cs = [], []
    with torch.no_grad():
        for t in range(x.shape[1]):
            _, c, st = r(x[:, t : t + 1], pm, online_state=st)[:3]
            qs.append(st)
            cs.append(c)
    return qs, cs


def test_qm_convex_carry_1024_frame_norm_bounded_and_legacy_default() -> None:
    torch.manual_seed(3)
    cfg = _small_qm_cfg(out_gate_init=0.5, delta_gate_init=1.0)
    r = g3.G3QueryMaskRefinerLoop(64, cfg).eval()
    assert r.carry_mode == "legacy"                 # class default stays bit-identical to the base class
    with torch.no_grad():                           # adversarial: wide-open gate, big residual updates
        r.state_gate_proj.bias.fill_(4.0)
        r.state_norm_new.weight.uniform_(0.5, 1.5)
        for lin in (r.ffn_w2, r.ca_o, r.sa_o):
            lin.weight.mul_(30.0)
    T = 1024
    x = torch.randn(1, T, 2, 2, 64) * 5.0
    pm = (torch.rand(1, 1, 16, 16) > 0.5).float()
    r.carry_mode = "convex"
    qs, cs = _qm_stream(r, x, pm)
    with torch.no_grad():
        q0 = r._seed_queries_from_prompt(r.sp_k_norm(r.sp_k_proj(x[:, 0].reshape(1, 4, 64))), r.sp_v_proj(x[:, 0].reshape(1, 4, 64)), pm, 2, 2)
    bound = torch.maximum(q0.abs(), (64 ** 0.5) * r.state_norm_new.weight.abs().view(1, 1, -1)) * (1 + 1e-5) + 1e-6
    norms = torch.stack([q.norm(dim=-1).max() for q in qs])
    assert all(torch.isfinite(q).all() for q in qs) and all(torch.isfinite(c).all() for c in cs)
    assert all(bool((q.abs() <= bound).all()) for q in qs), "convex carry left the per-element bound"
    rms = torch.stack([q.pow(2).mean().sqrt() for q in qs])
    assert float(rms[-256:].max() / rms[-256:].min()) < 4.0          # no collapse / blow-up in the steady state
    # the legacy additive carry with the same adversarial weights is NOT bounded by the same envelope
    r.carry_mode = "legacy"
    ql, _ = _qm_stream(r, x[:, :256], pm)
    assert float(torch.stack([q.norm(dim=-1).max() for q in ql]).max()) > float(norms[:256].max())


def test_qm_convex_carry_streaming_equals_full_clip_and_causal() -> None:
    torch.manual_seed(4)
    r = g3.G3QueryMaskRefinerLoop(64, _small_qm_cfg(out_gate_init=0.3, delta_gate_init=0.5)).eval()
    r.carry_mode = "convex"
    x = torch.randn(2, 12, 3, 4, 64)
    pm = (torch.rand(2, 1, 24, 32) > 0.6).float()
    with torch.no_grad():
        xf, cf, sf, itf = r(x, pm, return_iter1=True)
        xr, cr, sr = r(x, pm)                                   # base forward path uses the same carry
    assert torch.equal(cf, cr) and torch.equal(sf, sr) and torch.equal(xf, xr)
    qs, cs = _qm_stream(r, x, pm)
    torch.testing.assert_close(torch.cat(cs, 1), cf, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(qs[-1], sf, atol=1e-5, rtol=1e-5)
    x2 = x.clone()
    x2[:, 7:] = torch.randn_like(x2[:, 7:])
    with torch.no_grad():
        b = r(x2, pm, return_iter1=True)
    assert torch.equal(b[1][:, :7], cf[:, :7]) and not torch.equal(b[1][:, 7:], cf[:, 7:])


def test_patch_qm_default_convex_and_legacy_option() -> None:
    with pytest.raises(ValueError, match="carry must be one of"):
        g3.patch_walnut_h4k4_query_mask_k2(nn.Module(), carry="bogus")
    assert g3.QM_CARRY_MODES == ("legacy", "convex")


# ---------------------------------------------------------------- G10 QM-K2: void-safe query seeding


def test_qm_seeding_void_isolation() -> None:
    torch.manual_seed(5)
    cfg = _small_qm_cfg()
    base = QueryMaskRefinerLoop(64, cfg).eval()
    r = g3.G3QueryMaskRefinerLoop(64, cfg).eval()
    r.load_state_dict(base.state_dict())
    B, Hp, Wp = 2, 4, 6
    k0, v0 = torch.randn(B, Hp * Wp, 64), torch.randn(B, Hp * Wp, 64)
    pm = (torch.rand(B, 1, Hp * 4, Wp * 4) > 0.6).float()
    with torch.no_grad():
        assert torch.equal(r._seed_queries_from_prompt(k0, v0, pm, Hp, Wp), base._seed_queries_from_prompt(k0, v0, pm, Hp, Wp))
        pv = pm.clone()
        pv[:, :, :8, :8] = 255.0                             # void_255 block = coarse cells (0,0),(0,1),(1,0),(1,1)
        q_v = r._seed_queries_from_prompt(k0, v0, pv, Hp, Wp)
        pn = pm.clone()
        pn[:, :, :8, :8] = float("nan")                      # NaN-marked (qm_prompt_ignore path)
        assert torch.equal(r._seed_queries_from_prompt(k0, v0, pn, Hp, Wp), q_v)
        void_cells = torch.zeros(Hp, Wp, dtype=torch.bool)
        void_cells[:2, :2] = True
        k1, v1 = k0.clone(), v0.clone()
        k1[:, void_cells.reshape(-1)] += 100.0 * torch.randn_like(k1[:, void_cells.reshape(-1)])
        v1[:, void_cells.reshape(-1)] += 100.0 * torch.randn_like(v1[:, void_cells.reshape(-1)])
        q_v1 = r._seed_queries_from_prompt(k1, v1, pv, Hp, Wp)
        torch.testing.assert_close(q_v1, q_v, atol=1e-5, rtol=1e-5)    # void cells get zero FG AND BG weight
        allv = torch.full_like(pm, 255.0)                   # all-void lane: base queries only, finite
        q_a = r._seed_queries_from_prompt(k0, v0, allv, Hp, Wp)
        assert torch.isfinite(q_a).all() and torch.equal(q_a, r.base_queries.expand(B, -1, -1).float())


# ---------------------------------------------------------------- G10 QM-K2: unknown_void loss isolation


def _qm_loss_inputs(seed: int, B: int = 4, T: int = 3, Hp: int = 4, Wp: int = 4, S: int = 16):
    g = torch.Generator().manual_seed(seed)
    lg = torch.randn(B, T, 1, Hp, Wp, generator=g) * 2.0
    tgt = (torch.rand(B, T, 1, S, S, generator=g) > 0.6).float()
    ign = (torch.rand(B, T, S, S, generator=g) > 0.9).float()
    return lg, tgt, ign


def _loss_and_grad(lg: torch.Tensor, tgt: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
    x = lg.detach().clone().requires_grad_(True)
    loss = g3.compute_qm_mask_loss_isolated(x, tgt, **kw)
    loss.backward()
    return loss.detach(), x.grad


def test_qm_loss_void_lane_frame_and_pixel_isolation() -> None:
    lg, tgt, ign = _qm_loss_inputs(0)
    # mixed valid + all-void lane (garbage NaN / 255 targets + NaN logits in the void lane): == valid-only batch
    lg_m, tgt_m, ign_m = lg.clone(), tgt.clone(), ign.clone()
    ign_m[3] = 1.0
    tgt_m[3] = float("nan")
    lg_m[3] = float("nan")
    l_m, g_m = _loss_and_grad(lg_m, tgt_m, ignore_pixel_mask=ign_m)
    l_v, g_v = _loss_and_grad(lg[:3], tgt[:3], ignore_pixel_mask=ign[:3])
    assert torch.isfinite(l_m) and torch.isfinite(g_m).all()
    torch.testing.assert_close(l_m, l_v, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(g_m[:3], g_v, atol=1e-7, rtol=1e-6)
    assert float(g_m[3].abs().max()) == 0.0
    # partial-void frames via valid_frame_mask == dropping those frames (global, not per-frame, denominators)
    vf = torch.ones(4, 3)
    vf[1, 2] = 0.0
    lg_f, tgt_f = lg.clone(), tgt.clone()
    lg_f[1, 2] = float("inf")
    l_f, g_f = _loss_and_grad(lg_f, tgt_f, ignore_pixel_mask=ign, valid_frame_mask=vf)
    assert torch.isfinite(l_f) and torch.isfinite(g_f).all() and float(g_f[1, 2].abs().max()) == 0.0
    ign_f = ign.clone()
    ign_f[1, 2] = 1.0
    l_f2, g_f2 = _loss_and_grad(lg, tgt, ignore_pixel_mask=ign_f)
    torch.testing.assert_close(l_f, l_f2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(g_f, g_f2, atol=1e-7, rtol=1e-6)
    # pixel-level: void pixels' target value / NaN never matters
    tgt_p = tgt.clone()
    tgt_p[ign.unsqueeze(2).expand_as(tgt) > 0.5] = float("nan")
    l_p, g_p = _loss_and_grad(lg, tgt_p, ignore_pixel_mask=ign)
    l_q, g_q = _loss_and_grad(lg, tgt, ignore_pixel_mask=ign)
    assert torch.equal(l_p, l_q) and torch.equal(g_p, g_q)
    # void_255 labels without an ignore mask == the same pixels given as an ignore mask (loss/seeding agree)
    tgt_255 = tgt.clone()
    ign_255 = torch.zeros_like(ign)
    tgt_255[0, 1, 0, :5, :7] = 255.0
    ign_255[0, 1, :5, :7] = 1.0
    l_a, g_a = _loss_and_grad(lg, tgt_255)
    l_b, g_b = _loss_and_grad(lg, tgt, ignore_pixel_mask=ign_255)
    assert torch.equal(l_a, l_b) and torch.equal(g_a, g_b)
    # all-void batch: exactly 0 loss and 0 grad
    l_0, g_0 = _loss_and_grad(lg, tgt, ignore_pixel_mask=torch.ones_like(ign))
    assert float(l_0) == 0.0 and float(g_0.abs().max()) == 0.0


def test_qm_loss_global_denominators_match_ddp_average() -> None:
    lg, tgt, ign = _qm_loss_inputs(1, B=4)
    l_all, g_all = _loss_and_grad(lg, tgt, ignore_pixel_mask=ign)
    # 2 simulated ranks with uneven valid counts: per-rank losses use the synced (summed) denominators / world_size
    halves = [(slice(0, 1), None), (slice(1, 4), None)]
    dens = []
    for sl, _ in halves:
        n_valid, has = [], []
        lg_h, tgt_h, ign_h = lg[sl], tgt[sl], ign[sl]
        _, void = g3._pool_qm_targets(tgt_h, ign_h, tuple(lg_h.shape))
        nv = (~void).float().sum(dim=(1, 2, 3, 4))
        dens.append(torch.stack([nv.sum(), (nv > 0).float().sum()]))
    den_sum = dens[0] + dens[1]
    grads = []
    for sl, _ in halves:
        _, g_r = _loss_and_grad(lg[sl], tgt[sl], ignore_pixel_mask=ign[sl], ddp_denoms_override=den_sum,
                                ddp_world_size_override=2)
        grads.append(g_r)
    g_ddp = torch.cat(grads, 0) / 2.0                       # DDP averages the per-rank gradients
    torch.testing.assert_close(g_ddp, g_all, atol=1e-8, rtol=1e-5)


def test_qm_aux_wrapper_isolated_default_and_legacy_option() -> None:
    lg, tgt, ign = _qm_loss_inputs(2)

    class _Crit(nn.Module):
        def forward(self, ml: torch.Tensor, tm: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, dict]:
            return ml.float().mean() * 0.0, {}

    w_iso = g3.VOSLossQ4Gen20DWithQMAux(_Crit())
    w_leg = g3.VOSLossQ4Gen20DWithQMAux(_Crit(), qm_loss="legacy")
    assert w_iso.qm_loss == "isolated"
    l_iso, _ = w_iso(lg, tgt, qm_coarse_logits=lg, ignore_pixel_mask=ign, return_metrics=False)
    l_leg, _ = w_leg(lg, tgt, qm_coarse_logits=lg, ignore_pixel_mask=ign, return_metrics=False)
    ref_iso = 0.15 * g3.compute_qm_mask_loss_isolated(lg, tgt, ignore_pixel_mask=ign)
    ref_leg = 0.15 * g3.compute_qm_coarse_mask_loss(lg, tgt, ignore_pixel_mask=ign)
    assert torch.equal(l_iso, ref_iso) and torch.equal(l_leg, ref_leg)
    with pytest.raises(ValueError, match="qm_loss"):
        g3.VOSLossQ4Gen20DWithQMAux(_Crit(), qm_loss="x")


@CUDA
def test_qm_convex_carry_1024_frames_gpu_zero_vram_drift_and_bf16_bounded() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(6)
    r = g3.G3QueryMaskRefinerLoop(128, _small_qm_cfg(out_gate_init=0.5, delta_gate_init=1.0)).to(dev).eval()
    r.carry_mode = "convex"
    with torch.no_grad():
        r.state_gate_proj.bias.fill_(3.0)
    pm = (torch.rand(1, 1, 64, 64, device=dev) > 0.5).float()
    xs = torch.randn(1024, 1, 1, 8, 8, 128, device=dev) * 4.0
    st = None
    mem: list[int] = []
    nmax = 0.0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for t in range(1024):
            _, c, st = r(xs[t], pm, online_state=st)[:3]
            if t >= 8:
                mem.append(torch.cuda.memory_allocated(dev))
            if t % 128 == 127:
                nmax = max(nmax, float(st.float().norm(dim=-1).max()))
                assert torch.isfinite(st).all() and torch.isfinite(c).all()
    w_bound = float((128 ** 0.5) * r.state_norm_new.weight.abs().max())
    assert nmax <= (128 ** 0.5) * w_bound * 1.02 + 1.0
    assert max(mem) == min(mem), "VRAM drift over the 1,024-frame stream"


@CUDA
def test_streaming_track_ids_regroup_real_model_vs_isolated_b1() -> None:
    """Real mini 4H:4A + ALF + QM (eval): dynamically regrouped `track_ids` batches == isolated B=1 carry streams."""
    dev = torch.device("cuda")
    m = _mini(PATTERNS[0], dev, extra={"t_len": 16})
    g3.apply_walnut_h4k4_g3_stack(m, alf_cfg=_small_alf_cfg(), qm_cfg=_small_qm_cfg())
    with torch.no_grad():
        m.qm_refiner.out_gate.fill_(0.5)
        m.qm_refiner.delta_gates.fill_(0.5)
        m.alf.frontier_proj_up.normal_(0.0, 0.05)
    m.eval()
    g = torch.Generator(device=dev).manual_seed(17)
    clips = {i: (torch.randn(1, 10, 3, 128, 128, device=dev, generator=g),
                 (torch.rand(1, 1, 128, 128, device=dev, generator=g) > 0.7).float()) for i in range(3)}

    def win(c: torch.Tensor, t: int) -> torch.Tensor:
        return c[:, [0] + [max(1, t - 2), max(1, t - 1), t]]

    ref: dict[int, list[torch.Tensor]] = {}
    with torch.no_grad():
        for i, (c, p) in clips.items():
            w1 = g3.WalnutH4K4G3StreamingModel(m)
            ref[i] = [w1(win(c, t), p)["mask_logits"].float() for t in range(1, 6)]
        sched = [[0, 1], [1, 2, 0], [2, 0], [0, 1, 2], [1, 2], [2, 0, 1]]
        ticks = {i: 0 for i in clips}
        w = g3.WalnutH4K4G3StreamingModel(m)
        worst = 0.0
        for rows in sched:
            fr, pms, ts = [], [], []
            for i in rows:
                if ticks[i] >= 5:
                    continue
                ticks[i] += 1
                fr.append(win(clips[i][0], ticks[i]))
                pms.append(clips[i][1])
                ts.append((i, ticks[i]))
            out = w(torch.cat(fr), torch.cat(pms), track_ids=[i for i, _ in ts])
            for b, (i, t) in enumerate(ts):
                worst = max(worst, float((out["mask_logits"][b : b + 1].float() - ref[i][t - 1]).abs().max()))
    assert w.stats["track_rows_fresh"] == 3 and w.stats["track_rows_carried"] > 0
    assert worst <= 2e-2, f"regrouped vs isolated B=1 max |diff| {worst}"
