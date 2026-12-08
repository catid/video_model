"""CPU tests for G23-C (`g23_self_kd_teacher_and_t24_t32_lab.py`): selective-GC drop-in, frozen-teacher isolation,
self-KD loss, shape / alignment table, hygiene. GPU evidence lives in the bench JSON (checked when present)."""

from __future__ import annotations

import ast
import json
import os
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g23_self_kd_teacher_and_t24_t32_lab as G

MOD_PATH = Path(G.__file__)


# ---------------------------------------------------------------------------------------------------------------
# toy model with the CorrHyena4DV3 region names + config.grad_checkpoint
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class _Cfg:
    grad_checkpoint: bool = False


class _Counted(nn.Module):
    def __init__(self, d: int, drop: float = 0.0) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.drop = drop
        self.calls = 0

    def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        self.calls += 1
        y = torch.tanh(self.lin(x)) * scale
        if self.training and self.drop > 0:
            y = nn.functional.dropout(y, self.drop, True)   # consumes RNG: checkpoint must replay it
        return y


class _Toy(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.config = _Cfg()
        self.stem = _Counted(d, drop=0.1)
        self.patch_embed = _Counted(d)
        self.blocks = nn.ModuleList([_Counted(d) for _ in range(2)])
        self.decoder = _Counted(d, drop=0.1)
        self.trunk_ckpt_calls = 0

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.patch_embed(self.stem(x), scale=0.5)
        for b in self.blocks:
            if self.config.grad_checkpoint and self.training:
                self.trunk_ckpt_calls += 1
                h = torch.utils.checkpoint.checkpoint(b, h, use_reentrant=False)
            else:
                h = b(h)
        return {"mask_logits": self.decoder(h).reshape(x.shape[0], 1, 1, 4, 4), "occ_logits": h.sum(-1)}


def _grads(m: nn.Module, x: torch.Tensor, seed: int = 7) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    m.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    out = m(x)
    loss = out["mask_logits"].square().mean() + out["occ_logits"].mean()
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters()}


# ---------------------------------------------------------------------------------------------------------------
def test_alignment_table_matches_dispatch() -> None:
    exp = {(16, 2): 131088, (8, 2): 65552, (24, 1): 98312, (24, 2): 196624, (32, 1): 131080, (32, 2): 262160}
    for (T, mbs), M in exp.items():
        r = G.m_align_report(1024, T, mbs)
        assert r["M"] == M and r["M_mod32"] == M % 32
    assert G.m_align_report(1024, 16, 2)["M_mod32"] == 16
    assert G.m_align_report(1024, 24, 1)["M_mod32"] == 8
    assert G.m_align_report(1024, 16, 4)["M_mod32"] == 0       # fused-ga teacher batch (mbs*ga = 4) is aligned
    assert G.m_align_report(512, 16, 2)["M"] == 32784
    assert G.dense_tflops_per_step(1024, 16, 2, 2) == pytest.approx(6 * 398.24e6 * 131088 * 2 / 1e12)


@pytest.mark.parametrize("mode", G.GC_MODES)
def test_selective_gc_exact_grads_recompute_and_reversible(mode: str) -> None:
    torch.manual_seed(0)
    m = _Toy().double()
    x = torch.randn(3, 16, dtype=torch.float64)
    fwd_ids = {n: getattr(m, n).__dict__.get("forward") for n in ("stem", "patch_embed", "decoder")}
    l0, g0 = _grads(m, x)
    calls0 = {n: getattr(m, n).calls for n in ("stem", "patch_embed", "decoder")}
    h = G.install_selective_gc(m, mode)
    wrapped = set(h.report()["wrapped"])
    exp_wrapped = {"stem", "patch_embed", "decoder"} if mode in ("stem_decoder", "full") else set()
    assert wrapped == exp_wrapped
    assert m.config.grad_checkpoint is (mode in ("trunk", "full"))
    l1, g1 = _grads(m, x)
    assert torch.equal(l0, l1)
    for n in g0:                                               # bitwise (dropout RNG replayed by checkpoint)
        assert torch.equal(g0[n], g1[n]), n
    for n in ("stem", "patch_embed", "decoder"):               # forward ran twice (fwd + recompute) only if wrapped
        d = getattr(m, n).calls - calls0[n]
        assert d == (2 if n in exp_wrapped else 1), (n, d)
    # eval / no-grad: never checkpointed
    m.eval()
    c = m.stem.calls
    with torch.no_grad():
        m(x)
    assert m.stem.calls == c + 1
    m.train()
    if mode != "none":
        with pytest.raises(RuntimeError):
            G.install_selective_gc(m, mode if mode != "trunk" else "full")
    u = h.uninstall()
    assert u["uninstalled"] and not m.config.grad_checkpoint
    for n, f in fwd_ids.items():
        assert getattr(m, n).__dict__.get("forward") is f      # identity restored (class-bound forward again)
    assert not h.uninstall()["uninstalled"]                    # idempotent


def test_selective_gc_restores_instance_forward_and_refuses_foreign_rewrap() -> None:
    m = _Toy()
    inst = m.stem.forward                                       # bound method stored as instance attr
    m.stem.forward = inst
    h = G.install_selective_gc(m, "stem_decoder")
    foreign = m.decoder.forward
    m.decoder.forward = lambda *a, **k: foreign(*a, **k)       # someone re-wrapped after us
    with pytest.raises(RuntimeError):
        h.uninstall()
    m.decoder.forward = foreign
    h.uninstall()
    assert m.stem.__dict__["forward"] is inst


def test_selective_gc_wraps_compiled_call_impl_around_regional_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """A region compiled with `mod.compile()` is checkpointed around its compiled call (graph untouched)."""
    torch.manual_seed(0)
    ref = _Toy().double()
    m = _Toy().double()
    m.load_state_dict(ref.state_dict())
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    for n in ("stem", "decoder"):
        getattr(m, n).compile(backend="eager", fullgraph=True)
    cimpl = {n: m.__dict__["_modules"][n].__dict__["_compiled_call_impl"] for n in ("stem", "decoder")}
    x = torch.randn(3, 16, dtype=torch.float64)
    l0, g0 = _grads(ref, x)
    import torch.utils.checkpoint as ckpt_mod

    real, n_ckpt = ckpt_mod.checkpoint, [0]

    def counting(*a: object, **k: object) -> object:
        n_ckpt[0] += 1
        return real(*a, **k)

    monkeypatch.setattr(ckpt_mod, "checkpoint", counting)
    h = G.install_selective_gc(m, "stem_decoder")
    assert h.report()["wrapped_attr"] == {"stem": "_compiled_call_impl", "patch_embed": "forward",
                                          "decoder": "_compiled_call_impl"}
    l1, g1 = _grads(m, x)
    assert n_ckpt[0] == 3                                       # stem + decoder (compiled) + patch_embed (eager)
    assert torch.equal(l0, l1) and all(torch.equal(g0[k], g1[k]) for k in g0)
    h.uninstall()
    for n in ("stem", "decoder"):
        assert getattr(m, n).__dict__["_compiled_call_impl"] is cimpl[n]
    assert sum(torch._dynamo.utils.counters["graph_break"].values()) == 0


def test_selective_gc_rejects_unknown_mode_and_missing_trunk_flag() -> None:
    with pytest.raises(ValueError):
        G.install_selective_gc(_Toy(), "everything")
    m = _Toy()
    del m.config
    with pytest.raises(RuntimeError):
        G.install_selective_gc(m, "full")
    assert "forward" not in m.stem.__dict__                    # transactional: partial install rolled back


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_selective_gc_ddp_static_graph_and_compile_fullgraph_cpu() -> None:
    import torch.distributed as dist

    torch.manual_seed(0)
    ref = _Toy()
    m = _Toy()
    m.load_state_dict(ref.state_dict())
    x = torch.randn(4, 16)
    l_ref, g_ref = _grads(ref, x)
    h = G.install_selective_gc(m, "full")
    # regional-compile-style: compile the trunk block forwards (fullgraph) inside the checkpointed regions
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    for b in m.blocks:
        b.forward = torch.compile(b.forward, fullgraph=True, backend="eager")
    with tempfile.TemporaryDirectory(dir=str(G.CACHE) if G.CACHE.exists() else None) as td:
        dist.init_process_group("gloo", init_method=f"file://{td}/pg", rank=0, world_size=1)
        try:
            ddp = nn.parallel.DistributedDataParallel(m, static_graph=True)
            for _ in range(3):
                ddp.zero_grad(set_to_none=True)
                torch.manual_seed(7)
                out = ddp(x)
                loss = out["mask_logits"].square().mean() + out["occ_logits"].mean()
                loss.backward()
                assert torch.equal(loss.detach(), l_ref)
                for n, p in m.named_parameters():
                    assert torch.allclose(p.grad, g_ref[n], rtol=0, atol=1e-7), n
        finally:
            dist.destroy_process_group()
    assert sum(torch._dynamo.utils.counters["graph_break"].values()) == 0
    h.uninstall()


# ---------------------------------------------------------------------------------------------------------------
# teacher isolation
# ---------------------------------------------------------------------------------------------------------------
class _SideEffectTeacher(nn.Module):
    """Toy teacher whose forward pokes every guarded global: RNG, NVFP4 / S15 tables, GMoE aux TLS."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(16, 16)
        self.register_buffer("_s15_fp8_sdpa_amax_ring", torch.zeros(4, 6, dtype=torch.int32))

    def forward(self, frames: torch.Tensor, prompt: torch.Tensor) -> dict[str, torch.Tensor]:
        nv, a3d, gl = G._mods()
        torch.rand(3)                                           # consumes CPU RNG
        if a3d is not None:
            for k in list(a3d._S15_RING_SEEDED_MASK.keys()):
                a3d._S15_RING_SEEDED_MASK[k] = 15                # clobber a "student" key
            a3d._S15_RING_SEEDED_MASK[a3d._s15_ring_key(self._s15_fp8_sdpa_amax_ring)] = 3   # own key
        if nv is not None and hasattr(nv, "_SR_STEP_COUNTER"):
            nv._SR_STEP_COUNTER = int(nv._SR_STEP_COUNTER) + 1
        acc = getattr(getattr(gl, "_AUX_TLS", None), "active", None) if gl else None
        self.saw_aux = acc
        y = self.lin(frames)
        return {"mask_logits": y.reshape(frames.shape[0], 1, 1, 4, 4), "occ_logits": y.sum(-1)}


def test_teacher_isolation_restores_globals_keeps_own_ring_and_hides_aux_scope() -> None:
    nv, a3d, gl = G._mods()
    if a3d is None or gl is None:
        pytest.skip("upstream second_opt not importable")
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    student_ring = torch.zeros(4, 6, dtype=torch.int32)
    sk = a3d._s15_ring_key(student_ring)
    a3d._S15_RING_SEEDED_MASK[sk] = 1
    t = _SideEffectTeacher()
    teacher = G.FrozenSelfKDTeacher(t, G.TeacherSpec("toy", fp8_sdpa=False), device=torch.device("cpu"))
    x = torch.randn(2, 16)
    rng0 = torch.get_rng_state()
    ctr0 = getattr(nv, "_SR_STEP_COUNTER", None) if nv else None
    with gmoe_aux_z_loss_scope() as acc:
        out = teacher(x, x)
        assert gl._AUX_TLS.active is acc                       # student scope restored after the call
    assert t.saw_aux is None                                    # teacher ran strictly outside the scope
    assert torch.equal(torch.get_rng_state(), rng0)
    assert a3d._S15_RING_SEEDED_MASK[sk] == 1                   # student key restored
    tk = a3d._s15_ring_key(t._s15_fp8_sdpa_amax_ring)
    assert a3d._S15_RING_SEEDED_MASK.get(tk) == 3               # teacher-owned key kept
    if nv is not None and ctr0 is not None:
        assert nv._SR_STEP_COUNTER == ctr0
    raw = teacher.last_isolation["raw"]
    assert raw["cpu_rng_changed"] and str(sk) in raw["s15_mask"]["changed"]
    # outputs: normal (non-inference), detached, usable in a student loss backward
    for v in out.values():
        assert not v.is_inference() and not v.requires_grad
    s = torch.randn(2, 1, 1, 4, 4, requires_grad=True)
    G.self_kd_binary_kl(s, out["mask_logits"]).backward()
    assert s.grad is not None and all(p.grad is None for p in t.parameters())
    assert all(not p.requires_grad for p in t.parameters()) and not t.training
    a3d._S15_RING_SEEDED_MASK.pop(sk, None)
    a3d._S15_RING_SEEDED_MASK.pop(tk, None)


def test_teacher_without_isolation_leaks_and_inference_outputs_would_break_backward() -> None:
    """Negative controls: the guard is what removes the side effects, and the out-of-inference clone is required."""
    nv, a3d, gl = G._mods()
    if a3d is None:
        pytest.skip("upstream second_opt not importable")
    t = _SideEffectTeacher()
    teacher = G.FrozenSelfKDTeacher(t, G.TeacherSpec("toy", fp8_sdpa=False), device=torch.device("cpu"),
                                    isolate=False)
    xa, xb = torch.randn(2, 16), torch.randn(2, 16)
    rng0 = torch.get_rng_state()
    teacher(xa, xb)                                             # only the teacher forward consumes RNG here
    assert not torch.equal(torch.get_rng_state(), rng0)
    with torch.inference_mode():
        y = t(torch.randn(2, 16), torch.randn(2, 16))["mask_logits"]
    s = torch.randn(2, 1, 1, 4, 4, requires_grad=True)
    with pytest.raises(RuntimeError, match="[Ii]nference tensor"):
        (s * y).sum().backward()
    a3d._S15_RING_SEEDED_MASK.pop(a3d._s15_ring_key(t._s15_fp8_sdpa_amax_ring), None)


def test_process_globals_restore_drops_new_inference_seed_bufs_and_restores_existing_in_place() -> None:
    nv, _a3d, _gl = G._mods()
    if nv is None or not isinstance(getattr(nv, "_GPU_SR_SEED_BUFS", None), dict):
        pytest.skip("nvfp4 module not importable")
    old_key, new_key = ("fake", 98), ("fake", 99)
    with torch.inference_mode():
        nv._GPU_SR_SEED_BUFS[old_key] = torch.full((2,), 5, dtype=torch.int64)   # pre-existing inference tensor
    live = nv._GPU_SR_SEED_BUFS[old_key]
    snap = G.ProcessGlobals([])
    with torch.inference_mode():
        nv._GPU_SR_SEED_BUFS[new_key] = torch.full((2,), 7, dtype=torch.int64)   # created during the "call"
        live.add_(1)
    snap.restore()                                              # must not raise (in-place on inference tensor)
    assert new_key not in nv._GPU_SR_SEED_BUFS
    assert nv._GPU_SR_SEED_BUFS[old_key] is live and torch.equal(live, torch.full((2,), 5, dtype=torch.int64))
    nv._GPU_SR_SEED_BUFS.pop(old_key)


def test_process_globals_restore_never_rewinds_kept_teacher_keys() -> None:
    nv, a3d, _gl = G._mods()
    if a3d is None:
        pytest.skip("attention_3d not importable")
    tk, sk = ("teacher", 1, 1), ("student", 1, 2)
    a3d._S15_RING_SEEDED_MASK[tk] = 0                          # registered at patch time (pre-existing key)
    a3d._S15_RING_SEEDED_MASK[sk] = 1
    a3d._S15_DS_RINGS[tk] = torch.zeros(6, dtype=torch.int32)
    snap = G.ProcessGlobals([])
    a3d._S15_RING_SEEDED_MASK[tk] = 7
    a3d._S15_DS_RINGS[tk].fill_(123)
    a3d._S15_RING_SEEDED_MASK[sk] = 15
    snap.restore(keep={tk})
    assert a3d._S15_RING_SEEDED_MASK[tk] == 7 and int(a3d._S15_DS_RINGS[tk][0]) == 123
    assert a3d._S15_RING_SEEDED_MASK[sk] == 1
    for k in (tk, sk):
        a3d._S15_RING_SEEDED_MASK.pop(k, None)
        a3d._S15_DS_RINGS.pop(k, None)


def test_s15_detail_compare_splits_forward_and_backward_rows() -> None:
    r = torch.arange(24, dtype=torch.int32).reshape(4, 6)
    a = {"m": (r.clone(), 3, torch.zeros(6, dtype=torch.int32))}
    b = {"m": (r.clone(), 3, torch.zeros(6, dtype=torch.int32))}
    assert G.s15_detail_compare(a, b) == {"n_rings": 1, "missing": [], "mask_diff": [], "fwd_rows_diff": [],
                                          "bwd_row_diff": [], "ds_diff": []}
    b["m"][0][3, 4] += 1                                         # backward-written dO amax
    b["m"][2][0] += 1                                            # backward-written dS table
    d = G.s15_detail_compare(a, b)
    assert d["bwd_row_diff"] == ["m"] and d["ds_diff"] == ["m"] and not d["fwd_rows_diff"]
    rot = torch.roll(r, 1, dims=1)                               # a double rotation shifts the forward rows
    d = G.s15_detail_compare(a, {"m": (rot, 3, torch.zeros(6, dtype=torch.int32))})
    assert d["fwd_rows_diff"] == ["m"]


def test_asym_kv_len_matches_static_tables() -> None:
    assert G.asym_kv_len(512, 16, 2) == 4872                    # in upstream STATIC_FP8_SDPA_ASYM_KV_LS
    assert G.asym_kv_len(640, 8, 2) == 4408
    assert G.asym_kv_len(1024, 16, 2) == 19464


def test_self_kd_binary_kl_zero_at_equal_positive_otherwise_and_masked() -> None:
    torch.manual_seed(0)
    t = torch.randn(2, 3, 1, 5, 5)
    assert G.self_kd_binary_kl(t.clone(), t).abs().item() < 1e-6
    s = torch.randn(2, 3, 1, 5, 5)
    kl = G.self_kd_binary_kl(s, t, tau=2.0)
    p = torch.sigmoid(t / 2)
    q = torch.sigmoid(s / 2)
    ref = (p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())).mean() * 4.0
    assert kl.item() == pytest.approx(ref.item(), rel=1e-5) and kl.item() > 0
    vfm = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    km = G.self_kd_binary_kl(s, t, valid_frame_mask=vfm)
    s2 = s.clone()
    s2[0, 1] += 100.0                                           # invalid frame: no effect
    assert G.self_kd_binary_kl(s2, t, valid_frame_mask=vfm).item() == pytest.approx(km.item(), rel=1e-6)
    with pytest.raises(ValueError):
        G.self_kd_binary_kl(s, t.clone().requires_grad_(True))
    for bad_tau in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            G.self_kd_binary_kl(s, t, tau=bad_tau)
    e = torch.zeros(0, 3, 1, 5, 5, requires_grad=True)
    z = G.self_kd_binary_kl(e, torch.zeros(0, 3, 1, 5, 5))
    z.backward()
    assert z.item() == 0.0
    # inference-mode mask / teacher logits must not leak inference tensors into the saved graph
    with torch.inference_mode():
        vfm_inf = torch.ones(2, 3)
        t_inf = t.clone()
    s3 = s.clone().requires_grad_(True)
    G.self_kd_binary_kl(s3, t_inf, valid_frame_mask=vfm_inf).backward()
    assert s3.grad is not None and torch.isfinite(s3.grad).all()


def test_teacher_specs_ladder() -> None:
    sp = G.TEACHER_SPECS
    assert not sp["eager_bf16"].inference_mode and not sp["eager_bf16"].fp8_sdpa and not sp["eager_bf16"].mxfp8
    assert sp["inf_bf16"].inference_mode
    assert not any(v.fp8_sdpa for v in sp.values())           # FP8-SDPA is training-mode gated upstream
    assert sp["inf_mxfp8_compile_cg"].cuda_graph and sp["inf_mxfp8_compile_cg"].compile
    assert sp["inf_mxfp8_compile_cg"].mxfp8 and not sp["inf_bf16_compile"].mxfp8


def test_iso_gate_logic() -> None:
    good = {
        "side_effects": {"teacher_ring_keys": ["tk"],
                         "guarded": {"cpu_rng_changed": False, "cuda_rng_changed": [], "nv_ctr_changed": False,
                                     "nv_rank_seeded_changed": False,
                                     "nv_mask": {"added": [], "removed": [], "changed": []},
                                     "nv_seeds": {"added": [], "removed": [], "changed": []},
                                     "s15_mask": {"added": [], "removed": [], "changed": []},
                                     "s15_ds": {"added": [], "removed": [], "changed": []},
                                     "aux_active_changed": False},
                         "student_keys_touched_raw": [], "ring_keys_disjoint": True},
        "student_s15_across_teacher": {"n_rings": 4, "n_active_seeded_nonzero": 4, "changed": []},
        "rng_unchanged_by_teacher_build": True, "rng_unchanged_by_teacher_calls": True,
        "ab": {"noise_floor_A_vs_A2": {"n_mismatch": 5, "global_rel_diff": 1e-4},
               "A_vs_B_teacher_first": {"n_mismatch": 5, "loss_equal": True, "outputs_bitwise": True,
                                        "grads_missing": [], "global_rel_diff": 2e-4}},
        "kd_backward": {"ok": True, "teacher_out_is_inference": False, "teacher_params_with_grad": 0},
        "vram": {"drift_bytes_after_warm": 0},
        "gc_parity": {**{m: {"n_mismatch": 0, "loss_equal": True, "outputs_bitwise": True, "grads_missing": [],
                             "post_state_vs_none": {"fwd_state_equal": True, "bwd_amax_equal": False},
                             "uninstall": {"uninstalled": True}} for m in G.GC_MODES[1:]},
                      "noise_floor": {"global_rel_diff": 1e-4},
                      "post_state_floor": {"fwd_state_equal": True, "bwd_amax_equal": False}},
        "ddp_static_graph_full_gc": {"ok": True, "finite": True},
        "graph_breaks": 0,
    }
    assert G.iso_gate(good)["pass"]
    ok2 = json.loads(json.dumps(good))
    ok2["side_effects"]["guarded"]["s15_mask"]["changed"] = ["tk"]     # teacher-owned key may move
    assert G.iso_gate(ok2)["pass"]
    for mut in ("ab", "ab_fwd", "gc_fwd", "vram", "graph_breaks", "s15", "s15_student", "s15_inactive",
                "s15_partial", "rank_seeded", "nv_added", "rng_build", "gc_double", "gc_bwd_det", "missing"):
        bad = json.loads(json.dumps(good))
        if mut == "s15_partial":
            bad["student_s15_across_teacher"]["n_active_seeded_nonzero"] = 3
        elif mut == "rank_seeded":
            bad["side_effects"]["guarded"]["nv_rank_seeded_changed"] = True
        elif mut == "nv_added":
            bad["side_effects"]["guarded"]["nv_seeds"]["added"] = ["k"]
        elif mut == "rng_build":
            bad["rng_unchanged_by_teacher_build"] = False
        elif mut == "gc_double":
            bad["gc_parity"]["full"]["post_state_vs_none"]["fwd_state_equal"] = False
        elif mut == "gc_bwd_det":                                # bwd amax differs but the floor is exact
            bad["gc_parity"]["post_state_floor"]["bwd_amax_equal"] = True
        elif mut == "missing":
            del bad["vram"]
        if mut == "ab":
            bad["ab"]["A_vs_B_teacher_first"]["global_rel_diff"] = 1e-2  # beyond 3x the measured floor
        elif mut == "ab_fwd":
            bad["ab"]["A_vs_B_teacher_first"]["outputs_bitwise"] = False
        elif mut == "gc_fwd":
            bad["gc_parity"]["trunk"]["loss_equal"] = False
        elif mut == "s15_student":
            bad["student_s15_across_teacher"]["changed"] = ["blocks.2.mixer"]
        elif mut == "s15_inactive":
            bad["student_s15_across_teacher"]["n_active_seeded_nonzero"] = 0
        elif mut == "vram":
            bad["vram"]["drift_bytes_after_warm"] = 512
        elif mut == "graph_breaks":
            bad["graph_breaks"] = 1
        else:
            bad["side_effects"]["guarded"]["s15_mask"]["changed"] = ["k"]
        assert not G.iso_gate(bad)["pass"], mut


def test_hygiene_no_proprietary_imports_no_root_scratch() -> None:
    src = MOD_PATH.read_text()
    tree = ast.parse(src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module.split(".")[0])
    banned = {"subquadratic_ops_torch", "tvm_ffi", "warp", "quack", "nvSubquadratic", "sam2", "sam3"}
    assert not (mods & banned)
    for bad in ('"/tmp/', "'/tmp/", "/var/tmp", ".gemini"):
        assert bad not in src
    assert str(G.CACHE).startswith("/home/catid/") and str(G.JSON_PATH).startswith("/home/catid/")


def test_bench_json_gates_if_present() -> None:
    if not G.JSON_PATH.exists():
        pytest.skip("bench JSON not produced yet")
    d = json.loads(G.JSON_PATH.read_text())
    iso = [v for k, v in d.items() if k.startswith("iso_")]
    assert iso, "bench JSON has no iso_* section"
    for r in iso:
        assert G.iso_gate(r)["pass"], G.iso_gate(r)             # recomputed, not the stored flag
        assert r["files_sha256"]["g23_self_kd_teacher_and_t24_t32_lab.py"] == \
            G.files_sha256()["g23_self_kd_teacher_and_t24_t32_lab.py"]
