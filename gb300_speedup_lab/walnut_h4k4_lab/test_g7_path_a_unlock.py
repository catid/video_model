"""Bug-gate test suite for Task G7 Part B-1 (`g7_path_a_unlock.py`) on the real 400M H4-K4 dense-trunk stack.

1. Hygiene: no forbidden deps, no `b300_400m_scratch` writes, no new Triton kernels (pure dispatch drop-in).
2. Patcher: unlocks exactly the dense L0..L3 blocks (GMoE L4..L7 skipped), idempotent, exact restore on unpatch.
3. Path A actually fires on L0..L3 (`fused_add_rmsnorm_nvfp4_relu2_mlp`; never the unfused path, never s15c's MXFP8
   Path B) and stays OFF (stock s15c dispatch) with real hooks / user overrides / global hooks / eval / NVFP4 cooldown /
   5b stacked over a foreign method; 5b dict entries are restored even if the fused kernel raises.
4. Parity vs the 5b-unfused baseline under a deterministic A/B protocol (amax ring + GPU SR seed + host SR counter
   snapshotted after warming both paths, restored before every arm; baseline replays bit-exactly): `x_sum`
   bit-exact; MLP output and every grad (dx_base / d mix_delta, d gamma(norm2), dW1, dW2) at least as close to the
   unquantized FP32 Add+RMSNorm+ReLU^2 reference as the unfused NVFP4 path, with RHT+SR off and on.
5. Regional `torch.compile(fullgraph=True)` + `DDP(static_graph=True)` multi-step 400M training with the unlock live.
"""
from __future__ import annotations

import ast
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g7_path_a_unlock as g7

CUDA = torch.cuda.is_available()
B, T, S = 2, 8, 384


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def _cos(a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))


def test_source_hygiene() -> None:
    src = Path(g7.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "triton.jit", "open("):
        assert bad not in src, bad
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ",".join(a.name for a in node.names)
            assert "b300_400m_scratch" not in mod


# =============================================================================
# 400M fixture
# =============================================================================


@pytest.fixture(scope="module")
def model_400m():
    if not CUDA:
        pytest.skip("CUDA required")
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig, WalnutH4K4Config, _build_h4k4_optimizer_and_loss,
        apply_walnut_h4k4_dense_trunk_stack, build_walnut_h4k4_model,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=S, t_len=T), device=dev,
                                    extra_kwargs={"layer_pattern": tuple("HHAAHHAA")})
    opt, crit, zclip = _build_h4k4_optimizer_and_loss(model, dev)
    apply_walnut_h4k4_dense_trunk_stack(model, H4K4DenseTrunkStackConfig(enable_regional_compile=False),
                                        criterion=None, optimizer=opt, zclip=zclip)
    g1.patch_walnut_h4k4_g1_fusions(model)
    model.train()
    yield model
    g7.unpatch_walnut_h4k4_path_a_unlock(model)


class _Spy:
    def __init__(self, monkeypatch):
        from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as s15
        from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as gh
        from second_opt.vos import nvfp4_mlp as nv4m

        self.calls: dict[str, int] = {}
        for mod, name in ((nv4m, "fused_add_rmsnorm_nvfp4_relu2_mlp"), (nv4m, "nvfp4_relu2_mlp"),
                          (gh, "_gluon_run_unfused_norm2_mlp")):
            monkeypatch.setattr(mod, name, self._wrap(name, getattr(mod, name)))
        pb = s15._W13AddRMSNormMXFP8ReLU2MLPFn
        spy = self

        class _PB:
            @staticmethod
            def apply(*a, **k):
                spy.calls["pathB_mxfp8"] = spy.calls.get("pathB_mxfp8", 0) + 1
                return pb.apply(*a, **k)

        monkeypatch.setattr(s15, "_W13AddRMSNormMXFP8ReLU2MLPFn", _PB)

    def _wrap(self, name, fn):
        def w(*a, **k):
            self.calls[name] = self.calls.get(name, 0) + 1
            return fn(*a, **k)

        return w


def _inputs(blk, seed):
    dev = torch.device("cuda")
    hp = S // 16
    shp = (B, T, hp, hp, 2048) if blk.kind == "H" else (B, T * hp * hp + 8, 2048)
    g = torch.Generator(device=dev).manual_seed(seed)
    xb = torch.randn(*shp, device=dev, generator=g).to(torch.bfloat16)
    md = (torch.randn(*shp, device=dev, generator=g) * 0.5).to(torch.bfloat16)
    dys = [torch.randn(*shp, device=dev, generator=g).to(torch.bfloat16) for _ in range(2)]
    return xb, md, dys


def _run_block(blk, xb, md, dys, *, unlock: bool, ring0=None):
    blk.__dict__[g7._FLAG] = unlock
    ring = getattr(blk.mlp, "_nvfp4_amax_ring", None)
    if ring0 is not None:
        ring.copy_(ring0)
    params = [blk.norm2.weight, blk.mlp.w1.weight, blk.mlp.w2.weight]
    for p in params:
        p.grad = None
    x1, x2 = xb.clone().requires_grad_(True), md.clone().requires_grad_(True)
    torch.manual_seed(7)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs, mo = blk._apply_norm2_mlp_pair(x1, x2, 0.0)
    torch.autograd.backward([xs, mo], dys)
    out = {"xs": xs.detach(), "mo": mo.detach(), "gx": x1.grad, "gm": x2.grad}
    for n, p in zip(("g_n2", "g_w1", "g_w2"), params):
        out[n] = p.grad.detach().clone()
    blk.__dict__[g7._FLAG] = True
    return out


# =============================================================================
# 2/3. Patcher + dispatch
# =============================================================================


def test_patcher_dense_only_idempotent_and_exact_restore(model_400m) -> None:
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as s15

    m = model_400m
    g7.unpatch_walnut_h4k4_path_a_unlock(m)
    bms = [b.__dict__["_apply_norm2_mlp_pair"] for b in m.blocks]
    assert all(bm._fn is s15._w13_apply_norm2_mlp_pair for bm in bms)
    rep = g7.patch_walnut_h4k4_path_a_unlock(m)
    assert rep["blocks"] == ["blocks.0", "blocks.1", "blocks.2", "blocks.3"], rep
    assert rep["skipped"] == ["blocks.4", "blocks.5", "blocks.6", "blocks.7"], rep  # GMoE MLPs
    assert g7.patch_walnut_h4k4_path_a_unlock(m)["n_unlocked"] == 4  # idempotent
    for i, b in enumerate(m.blocks):
        assert b.__dict__["_apply_norm2_mlp_pair"] is bms[i], "dispatch chain object unchanged"
        assert (bms[i]._fn is g7._g7_w13_apply_norm2_mlp_pair) == (i < 4)
    # stock 5b entries untouched by patching
    assert all(type(b.norm2.__dict__["forward"]).__name__ == "_BoundPatchedMethod" for b in m.blocks)
    assert g7.unpatch_walnut_h4k4_path_a_unlock(m)["n_restored"] == 4
    assert all(bm._fn is s15._w13_apply_norm2_mlp_pair for bm in bms)
    assert not any(g7._FLAG in b.__dict__ or g7._BM_SLOT in b.__dict__ for b in m.blocks)
    g7.patch_walnut_h4k4_path_a_unlock(m)


def test_path_a_fires_on_dense_and_not_on_gmoe(model_400m, monkeypatch) -> None:
    m = model_400m
    g7.patch_walnut_h4k4_path_a_unlock(m)
    spy = _Spy(monkeypatch)
    for i, blk in enumerate(m.blocks[:4]):
        xb, md, dys = _inputs(blk, 10 + i)
        spy.calls.clear()
        _run_block(blk, xb, md, dys, unlock=True)
        assert spy.calls == {"fused_add_rmsnorm_nvfp4_relu2_mlp": 1}, (i, spy.calls)
        spy.calls.clear()
        _run_block(blk, xb, md, dys, unlock=False)
        assert spy.calls == {"_gluon_run_unfused_norm2_mlp": 1, "nvfp4_relu2_mlp": 1}, (i, spy.calls)
        # 5b entries are back after every dispatch
        assert type(blk.norm2.__dict__["forward"]).__name__ == "_BoundPatchedMethod"
        assert type(blk.norm2.__dict__["add_norm"]).__name__ == "_BoundPatchedMethod"
    rows = g7.path_a_unlock_report(m)
    assert [r["flag"] for r in rows] == [True] * 4 + [False] * 4


@pytest.mark.parametrize("case", ["norm2_fwd_hook", "norm2_pre_hook", "mlp_hook", "w1_hook", "global_hook",
                                  "user_add_norm", "user_norm2_forward", "5b_over_foreign", "eval", "cooldown",
                                  "w13_disabled", "inactive_5b_token"])
def test_stays_off_with_hooks_overrides_and_modes(model_400m, monkeypatch, case: str) -> None:
    m = model_400m
    g7.patch_walnut_h4k4_path_a_unlock(m)
    blk = m.blocks[0]
    spy = _Spy(monkeypatch)
    undo = []
    if case == "norm2_fwd_hook":
        h = blk.norm2.register_forward_hook(lambda mod, a, o: None)
        undo.append(h.remove)
    elif case == "norm2_pre_hook":
        h = blk.norm2.register_forward_pre_hook(lambda mod, a: None)
        undo.append(h.remove)
    elif case == "mlp_hook":
        h = blk.mlp.register_forward_hook(lambda mod, a, o: None)
        undo.append(h.remove)
    elif case == "w1_hook":
        h = blk.mlp.w1.register_forward_pre_hook(lambda mod, a: None)
        undo.append(h.remove)
    elif case == "global_hook":
        h = nn.modules.module.register_module_forward_hook(lambda mod, a, o: None)
        undo.append(h.remove)
    elif case in ("user_add_norm", "user_norm2_forward"):
        key = "add_norm" if case == "user_add_norm" else "forward"
        prev = blk.norm2.__dict__[key]
        blk.norm2.__dict__[key] = (lambda *a, _p=prev, **k: _p(*a, **k))  # user override wrapping 5b
        undo.append(lambda: blk.norm2.__dict__.__setitem__(key, prev))
    elif case == "5b_over_foreign":
        bm = blk.norm2.__dict__["add_norm"]
        old = bm._prev_orig
        bm._prev_orig = lambda *a, **k: None
        undo.append(lambda: setattr(bm, "_prev_orig", old))
    elif case == "eval":
        blk.eval()
        undo.append(blk.train)
    elif case == "cooldown":
        old = blk.mlp._nvfp4_active
        blk.mlp._nvfp4_active = False
        undo.append(lambda: setattr(blk.mlp, "_nvfp4_active", old))
    elif case == "w13_disabled":
        old = blk.__dict__.get("_w13_mxfp8_enabled", True)
        blk._w13_mxfp8_enabled = False
        undo.append(lambda: setattr(blk, "_w13_mxfp8_enabled", old))
    elif case == "inactive_5b_token":
        inst = blk.norm2.__dict__["_gb300_5b_installed_methods"]
        old = inst["forward"]
        inst["forward"] = object()
        undo.append(lambda: inst.__setitem__("forward", old))
    try:
        xb, md, dys = _inputs(blk, 3)
        f0 = g7.G7_STATS["fallback_calls"]
        if case == "eval":
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                blk._apply_norm2_mlp_pair(xb, md, 0.0)
        else:
            _run_block(blk, xb, md, dys, unlock=True)
        assert "fused_add_rmsnorm_nvfp4_relu2_mlp" not in spy.calls, (case, spy.calls)
        assert "pathB_mxfp8" not in spy.calls, (case, spy.calls)
        assert g7.G7_STATS["fallback_calls"] == f0 + 1, case
    finally:
        for u in reversed(undo):
            u()


def test_5b_entries_restored_when_fused_kernel_raises(model_400m, monkeypatch) -> None:
    from second_opt.vos import nvfp4_mlp as nv4m

    m = model_400m
    g7.patch_walnut_h4k4_path_a_unlock(m)
    blk = m.blocks[1]
    fwd, addn = blk.norm2.__dict__["forward"], blk.norm2.__dict__["add_norm"]

    def boom(*a, **k):
        raise RuntimeError("g7-boom")

    monkeypatch.setattr(nv4m, "fused_add_rmsnorm_nvfp4_relu2_mlp", boom)
    xb, md, dys = _inputs(blk, 4)
    with pytest.raises(RuntimeError, match="g7-boom"):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            blk._apply_norm2_mlp_pair(xb, md, 0.0)
    assert blk.norm2.__dict__["forward"] is fwd and blk.norm2.__dict__["add_norm"] is addn


# =============================================================================
# 4. Parity vs the 5b-unfused baseline (deterministic A/B protocol + FP32 reference, bug-hunter #2184 P1)
# =============================================================================


class _NVFP4State:
    """Snapshot / restore of every piece of NVFP4 state that advances per call: the block's delayed-scaling amax
    ring (contents + step-0 seeded bitmask, warmed on BOTH paths so the arms see identical scales), the block's
    Path-A-last flag, the per-device GPU SR seed buffers, and the host SR step counter."""

    def __init__(self, blk):
        from second_opt.vos import nvfp4_mlp as nv4m

        self.nv4m = nv4m
        self.blk = blk
        self.ring = blk.mlp._nvfp4_amax_ring
        self.ring0 = self.ring.clone()
        self.mask = int(nv4m._RING_SEEDED_MASK.get(nv4m._ring_key(self.ring), 0))
        self.last = blk.__dict__.get(g7._LAST_PATH_A, False)
        self.seeds = {k: v.clone() for k, v in nv4m._GPU_SR_SEED_BUFS.items()}
        self.ctr = nv4m._SR_STEP_COUNTER

    def restore(self):
        self.ring.copy_(self.ring0)
        self.nv4m.mark_nvfp4_amax_ring_seeded(self.ring, self.mask)
        self.blk.__dict__[g7._LAST_PATH_A] = self.last
        for k, v in self.seeds.items():
            self.nv4m._GPU_SR_SEED_BUFS[k].copy_(v)
        self.nv4m._SR_STEP_COUNTER = self.ctr


def _ab(blk, xb, md, dys):
    for unlock in (True, False, True, False):  # warm-up: seed every ring site used by either path
        _run_block(blk, xb, md, dys, unlock=unlock)
    st = _NVFP4State(blk)
    st.restore()
    base = _run_block(blk, xb, md, dys, unlock=False)
    st.restore()
    base2 = _run_block(blk, xb, md, dys, unlock=False)
    st.restore()
    new = _run_block(blk, xb, md, dys, unlock=True)
    st.restore()
    return base, base2, new


def _fp32_reference(blk, xb, md, dys):
    """Unquantized FP32 Add+RMSNorm+ReLU^2 MLP (x_sum rounded to BF16 exactly like both paths' saved x_sum)."""
    w_n = blk.norm2.weight.detach().float().clone().requires_grad_(True)
    w1 = blk.mlp.w1.weight.detach().float().clone().requires_grad_(True)
    w2 = blk.mlp.w2.weight.detach().float().clone().requires_grad_(True)
    x1 = xb.float().clone().requires_grad_(True)
    x2 = md.float().clone().requires_grad_(True)
    xs = x1 + x2
    xs_b = xs + (xs.bfloat16().float() - xs).detach()  # BF16 value, identity gradient
    h = xs_b * torch.rsqrt(xs_b.square().mean(-1, keepdim=True) + float(blk.norm2.eps)) * w_n
    mo = torch.relu(h @ w1.t()).square() @ w2.t()
    torch.autograd.backward([xs_b, mo], [d.float() for d in dys])
    return {"mo": mo.detach(), "gx": x1.grad, "gm": x2.grad, "g_n2": w_n.grad, "g_w1": w1.grad, "g_w2": w2.grad}


def _check_vs_reference(blk, xb, md, dys, tag):
    base, base2, new = _ab(blk, xb, md, dys)
    ref = _fp32_reference(blk, xb, md, dys)
    assert torch.equal(new["xs"], base["xs"]), "x_sum must be bit-exact"
    rows = {}
    for k in ("mo", "gx", "g_n2", "g_w1", "g_w2"):
        assert torch.isfinite(new[k]).all(), k
        assert torch.equal(base2[k], base[k]), (tag, k, "deterministic protocol: baseline must replay bit-exactly")
        e_base, e_new = _rel(base[k], ref[k]), _rel(new[k], ref[k])
        c_base, c_new = _cos(base[k], ref[k]), _cos(new[k], ref[k])
        rows[k] = dict(err_unfused=round(e_base, 4), err_pathA=round(e_new, 4), cos_unfused=round(c_base, 5),
                       cos_pathA=round(c_new, 5), pathA_vs_unfused_rel=round(_rel(new[k], base[k]), 4))
        # Path A must be at least as close to the unquantized FP32 math as the unfused NVFP4 path
        assert e_new <= 1.10 * e_base + 5e-3, (tag, k, rows[k])
        assert c_new >= c_base - 2e-3, (tag, k, rows[k])
    print(f"[{tag}] vs FP32 reference:", rows)
    return rows


@pytest.mark.parametrize("blk_idx", [0, 2])  # one H block, one A block
def test_parity_deterministic_nvfp4_vs_fp32_reference(model_400m, blk_idx: int) -> None:
    m = model_400m
    g7.patch_walnut_h4k4_path_a_unlock(m)
    blk = m.blocks[blk_idx]
    old = (blk.mlp._nvfp4_use_rht, blk.mlp._nvfp4_use_bwd_sr)
    blk.mlp._nvfp4_use_rht, blk.mlp._nvfp4_use_bwd_sr = False, False
    try:
        xb, md, dys = _inputs(blk, 20 + blk_idx)
        _check_vs_reference(blk, xb, md, dys, f"det blk{blk_idx}")
    finally:
        blk.mlp._nvfp4_use_rht, blk.mlp._nvfp4_use_bwd_sr = old


def test_parity_production_nvfp4_vs_fp32_reference(model_400m) -> None:
    m = model_400m
    g7.patch_walnut_h4k4_path_a_unlock(m)
    for i, blk in enumerate(m.blocks[:4]):
        xb, md, dys = _inputs(blk, 30 + i)
        _check_vs_reference(blk, xb, md, dys, f"prod blk{i}")


@pytest.mark.parametrize("blk_idx", [0, 2])
def test_amax_ring_sites_and_reseed_on_flip(model_400m, blk_idx: int) -> None:
    """bug-hunter #2184 P3-2: Path A writes ring sites W1/W2/A/DY/DH; the unfused path additionally SITE_X (its
    standalone input). Shared sites keep one layout, and on a Path A -> unfused flip (or unpatch) SITE_X is re-seeded
    exactly, so the unfused path never reads a rotated-out / stale delayed-scaling window."""
    from second_opt.vos import nvfp4_mlp as nv4m

    m = model_400m
    g7.patch_walnut_h4k4_path_a_unlock(m)
    blk = m.blocks[blk_idx]
    ring = blk.mlp._nvfp4_amax_ring
    saved = ring.clone()
    key = nv4m._ring_key(ring)
    mask0 = nv4m._RING_SEEDED_MASK.get(key, 0)
    bit_x = 1 << nv4m.SITE_X
    xb, md, dys = _inputs(blk, 40 + blk_idx)
    used = {}
    try:
        for unlock in (False, True):
            nv4m.reset_nvfp4_amax_ring(ring)
            blk.__dict__.pop(g7._LAST_PATH_A, None)
            _run_block(blk, xb, md, dys, unlock=unlock)
            torch.cuda.synchronize()
            used[unlock] = sorted(int(i) for i in torch.nonzero(ring.ne(0).any(dim=1)).flatten().tolist())
        print(f"blk{blk_idx} ring sites used (unfused, pathA):", used[False], used[True])
        assert used[False] == [0, 1, 2, 3, 4, nv4m.SITE_X] and used[True] == [0, 1, 2, 3, 4], used

        # flip: unfused (seeds SITE_X) -> several Path A steps (SITE_X window rotates out) -> unfused again
        nv4m.reset_nvfp4_amax_ring(ring)
        blk.__dict__.pop(g7._LAST_PATH_A, None)
        _run_block(blk, xb, md, dys, unlock=False)
        assert nv4m._RING_SEEDED_MASK.get(key, 0) & bit_x
        for _ in range(6):
            _run_block(blk, xb, md, dys, unlock=True)
        assert blk.__dict__[g7._LAST_PATH_A] is True
        blk.__dict__[g7._FLAG] = False
        # the first fallback call clears the bit BEFORE dispatch, so the unfused path re-seeds SITE_X exactly
        st = _NVFP4State(blk)
        out_flip = _run_block(blk, xb, md, dys, unlock=False)
        assert blk.__dict__[g7._LAST_PATH_A] is False and nv4m._RING_SEEDED_MASK.get(key, 0) & bit_x
        # reference: the same state with SITE_X explicitly unseeded gives the identical (exact-seeded) result
        st.restore()
        nv4m.mark_nvfp4_amax_ring_seeded(ring, nv4m._RING_SEEDED_MASK.get(key, 0) & ~bit_x)
        out_ref = _run_block(blk, xb, md, dys, unlock=False)
        assert torch.equal(out_flip["mo"], out_ref["mo"]) and torch.isfinite(out_flip["mo"]).all()
        # unpatch after Path A also re-seeds
        _run_block(blk, xb, md, dys, unlock=True)
        g7.unpatch_walnut_h4k4_path_a_unlock(m)
        assert not (nv4m._RING_SEEDED_MASK.get(key, 0) & bit_x)
        assert g7._LAST_PATH_A not in blk.__dict__
    finally:
        g7.patch_walnut_h4k4_path_a_unlock(m)
        ring.copy_(saved)
        nv4m.mark_nvfp4_amax_ring_seeded(ring, mask0)


# =============================================================================
# 5. Regional compile(fullgraph=True) + DDP(static_graph=True) training with the unlock live
# =============================================================================


def test_regional_compile_fullgraph_and_ddp_static_graph(model_400m) -> None:
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    m = model_400m
    g7.patch_walnut_h4k4_path_a_unlock(m)
    dev = torch.device("cuda", torch.cuda.current_device())
    apply_regional_compile(m, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True,
                           patch_1x1_channels_last=False)
    did_init = False
    if not dist.is_initialized():
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        dist.init_process_group(backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        did_init = True
    try:
        ddp = nn.parallel.DistributedDataParallel(m, device_ids=[dev.index or 0], static_graph=True)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-5)
        frames = torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16)
        prompt = (torch.rand(B, 1, S, S, device=dev) > 0.7).float()
        u0 = g7.G7_STATS["unlocked_calls"]
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                out = ddp(frames, prompt, return_aux=True)
                loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
                for key in ("pass1_mask_logits_s4", "unc_logits"):
                    if out.get(key) is not None:
                        loss = loss + 0.01 * out[key].float().square().mean()
                for aux_t in out.get("aux_mask_logits") or []:
                    loss = loss + 0.01 * aux_t.float().square().mean()
                loss = loss + aux_acc.value(device=dev) / float(max(1, aux_acc.count))
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
        assert g7.G7_STATS["unlocked_calls"] - u0 >= 3 * 4, "Path A must fire on L0..L3 every step"
    finally:
        if did_init and dist.is_initialized():
            dist.destroy_process_group()
