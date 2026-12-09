"""CPU tests for G24-B (`g24_128m_fast_live_kd_lab.py`): NaN-safe masked KL, U15 stride-16 grid helpers, the fast
teacher's FP8-attention re-flag + isolation, the scoped factory swap, the iso gate, hygiene. GPU evidence lives in
the bench JSON (re-gated here when present)."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g24_128m_fast_live_kd_lab as G

MOD_PATH = Path(G.__file__)


# ---------------------------------------------------------------------------------------------------------------
# masked_binary_kl
# ---------------------------------------------------------------------------------------------------------------
def _ref_kl(s: torch.Tensor, t: torch.Tensor, valid: torch.Tensor, tau: float) -> torch.Tensor:
    p, q = torch.sigmoid(t.double() / tau), torch.sigmoid(s.double() / tau)
    kl = p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())
    return (kl * valid).sum() / valid.sum().clamp_min(1) * tau * tau


def test_masked_binary_kl_matches_reference_and_is_zero_at_equal() -> None:
    torch.manual_seed(0)
    s, t = torch.randn(2, 3, 1, 4, 4), torch.randn(2, 3, 1, 4, 4)
    vfm = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, float("nan")]])
    vpx = torch.zeros(2, 3, 4, 4)
    vpx[0, 0, :2, :2] = 1.0
    valid = (torch.isfinite(vfm) & (vfm > 0.5)).reshape(2, 3, 1, 1, 1).expand_as(s) & ~(vpx > 0).reshape(2, 3, 1, 4, 4)
    got = G.masked_binary_kl(s, t, tau=2.0, valid_frame_mask=vfm, void_px=vpx)
    assert got.item() == pytest.approx(_ref_kl(s, t, valid.double(), 2.0).item(), rel=1e-5)
    assert G.masked_binary_kl(t.clone(), t).abs().item() < 1e-6


def test_masked_binary_kl_nan_on_masked_frames_contributes_exactly_zero() -> None:
    """#2894 P2-2: NaN / Inf in masked (w=0) frames or void pixels must not poison value or gradient."""
    torch.manual_seed(1)
    s, t = torch.randn(2, 4, 1, 4, 4), torch.randn(2, 4, 1, 4, 4)
    vfm = torch.tensor([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]])
    vpx = torch.zeros(2, 4, 4, 4)
    vpx[1, 2, 1:3, 1:3] = 1.0
    s_clean = s.clone().requires_grad_(True)
    k_clean = G.masked_binary_kl(s_clean, t, valid_frame_mask=vfm, void_px=vpx)
    k_clean.backward()
    s_bad = s.clone()
    t_bad = t.clone()
    s_bad[0, 1], t_bad[1, 0] = float("nan"), float("inf")              # masked frames
    s_bad[1, 2, 0, 1:3, 1:3], t_bad[1, 2, 0, 1:3, 1:3] = float("nan"), float("-inf")   # void pixels
    s_bad.requires_grad_(True)
    k_bad = G.masked_binary_kl(s_bad, t_bad, valid_frame_mask=vfm, void_px=vpx)
    k_bad.backward()
    assert torch.equal(k_bad, k_clean)
    assert torch.isfinite(s_bad.grad).all()
    assert torch.equal(s_bad.grad, s_clean.grad)
    assert (s_bad.grad[0, 1] == 0).all() and (s_bad.grad[1, 2, 0, 1:3, 1:3] == 0).all()
    # an unmasked non-finite logit is treated as void too (never NaN out)
    s3 = s.clone()
    s3[0, 0, 0, 0, 0] = float("nan")
    st: dict = {}
    assert torch.isfinite(G.masked_binary_kl(s3, t, valid_frame_mask=vfm, stats=st))
    assert st["n_student_nonfinite_valid"] == 1                          # divergence stays visible
    st2: dict = {}
    G.masked_binary_kl(s_bad.detach(), t_bad, valid_frame_mask=vfm, void_px=vpx, stats=st2)
    assert st2["n_student_nonfinite_valid"] == 0                         # masked NaNs are not counted


def test_masked_binary_kl_validation_and_inference_inputs() -> None:
    s, t = torch.randn(1, 2, 1, 3, 3), torch.randn(1, 2, 1, 3, 3)
    for bad in (0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            G.masked_binary_kl(s, t, tau=bad)
    with pytest.raises(ValueError):
        G.masked_binary_kl(s, t.clone().requires_grad_(True))
    with pytest.raises(ValueError):
        G.masked_binary_kl(s, t[:, :1])
    e = torch.zeros(0, 2, 1, 3, 3, requires_grad=True)
    z = G.masked_binary_kl(e, torch.zeros(0, 2, 1, 3, 3))
    z.backward()
    assert z.item() == 0.0
    with torch.inference_mode():
        t_inf, vfm_inf, vpx_inf = t.clone(), torch.ones(1, 2), torch.zeros(1, 2, 3, 3)
    s2 = s.clone().requires_grad_(True)
    G.masked_binary_kl(s2, t_inf, valid_frame_mask=vfm_inf, void_px=vpx_inf).backward()
    assert torch.isfinite(s2.grad).all()
    allvoid = G.masked_binary_kl(s, t, valid_frame_mask=torch.zeros(1, 2))
    assert allvoid.item() == 0.0


# ---------------------------------------------------------------------------------------------------------------
# U15 stride-16 grid
# ---------------------------------------------------------------------------------------------------------------
class _Capped(nn.Module):
    def __init__(self, cap: int) -> None:
        super().__init__()
        self.max_full_tokens = cap


class _Holder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.corr = _Capped(2048)
        self.mf = _Capped(8192)
        self.lin = nn.Linear(2, 2)


def test_stride16_grid_report_detects_1024_collapse_and_ensure_restores() -> None:
    m = _Holder()
    r = G.stride16_grid_report(m, 1024)
    rows = {x["module"]: x for x in r["modules"]}
    assert r["grid16"] == [64, 64] and r["tokens16"] == 4096
    assert rows["corr"]["effective_hw"] == [32, 32] and not rows["corr"]["exact"]      # stride-32 collapse
    assert rows["mf"]["exact"] and not r["all_exact"]
    assert G.stride16_grid_report(m, 512)["all_exact"]                                 # 32x32 = 1024 fits
    h = G.ensure_stride16_full_grid(m, 1024)
    assert m.corr.max_full_tokens == 4096 and m.mf.max_full_tokens == 8192             # never lowered
    assert G.stride16_grid_report(m, 1024)["all_exact"]
    assert h.uninstall() == 1 and m.corr.max_full_tokens == 2048
    h2 = G.ensure_stride16_full_grid(m, 1088, W=1920)                                  # 1080p-class: 68 x 120
    assert m.corr.max_full_tokens == 68 * 120 and G.stride16_grid_report(m, 1088, W=1920)["all_exact"]
    h2.uninstall()


def test_stride16_grid_uses_module_effective_hw_when_present() -> None:
    """Modules exposing `_effective_hw` (Home `AnchorCorrS16`, not imported here: it pulls a proprietary dep) are
    queried directly; the fallback reproduces its halving loop (`temporal_mem_attn.py:1510-1516`)."""
    class _WithFn(_Capped):
        def _effective_hw(self, h16: int, w16: int) -> tuple[int, int]:
            hc, wc = h16, w16
            while hc * wc > self.max_full_tokens and (hc > 2 or wc > 2):
                hc, wc = max((hc + 1) // 2, 1), max((wc + 1) // 2, 1)
            return hc, wc

    for cap in (256, 1024, 2048, 4096, 8192):
        a, b = _WithFn(cap), _Capped(cap)
        for hw in ((64, 64), (68, 120), (32, 32), (45, 80)):
            assert G._effective_hw(a, *hw) == G._effective_hw(b, *hw) == a._effective_hw(*hw)


def test_assert_exact_tap_grid() -> None:
    assert G.assert_exact_tap_grid([2, 16, 64, 64, 1024], 1024, 16)["exact"]
    assert G.assert_exact_tap_grid((8, 8, 32, 32, 1024), 512, 8)["exact"]
    for bad in ([2, 16, 32, 32, 1024], [2, 8, 64, 64, 1024], [2, 16 * 4096, 1024]):
        with pytest.raises(AssertionError):
            G.assert_exact_tap_grid(bad, 1024, 16)


def test_assert_exact_token_grid() -> None:
    assert G.assert_exact_token_grid(16 * 64 * 64 + 8, 1024, 16)["exact"]
    assert G.assert_exact_token_grid(8 * 32 * 32, 512, 8)["exact"]
    with pytest.raises(AssertionError):
        G.assert_exact_token_grid(16 * 32 * 32 + 8, 1024, 16)                           # stride-32 grid


# ---------------------------------------------------------------------------------------------------------------
# fast teacher (re-flag + isolation) on a toy model through the real G20InferenceTeacher
# ---------------------------------------------------------------------------------------------------------------
class _ToyDecoder(nn.Module):
    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        return taps[-1]


class _ToyAttn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_training: list[bool] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_training.append(self.training)
        return x


class _ToyTeacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.attn = _ToyAttn()
        self.decoder = _ToyDecoder()

    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, return_aux: bool = False) -> dict:
        torch.rand(2)                                          # consumes CPU RNG
        h = self.attn(self.lin(frames))
        y = self.decoder([h, h])
        return {"mask_logits": y.reshape(frames.shape[0], 1, 1, 2, 2), "occ_logits": y.sum(-1)}


def _toy_fast_teacher(isolate: bool = True) -> tuple[nn.Module, _ToyTeacher]:
    m = _ToyTeacher()
    try:
        t = G.make_fast_teacher(m, cuda_graph=False, fp8_attn=[m.attn], isolate=isolate)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"G20 bridge not importable on CPU: {e}")
    return t, m


def test_fast_teacher_reflags_attention_after_hostile_eval_and_train_calls() -> None:
    t, m = _toy_fast_teacher()
    assert m.attn.training and not m.lin.training                        # only the attention module is flagged
    m.eval()                                                             # hostile post-build eval (bypasses mixin)
    assert not m.attn.training
    x = torch.randn(2, 4)
    t(x, x)
    assert m.attn.seen_training[-1] is True                              # re-flagged BEFORE the forward
    t.train(True)                                                        # G20: never leaves eval ...
    assert not m.lin.training and m.attn.training                        # ... but FP8 attention stays flagged
    t.eval()
    assert m.attn.training
    assert t.fp8_reasserts >= 1


def test_fast_teacher_isolation_outputs_and_rng() -> None:
    t, m = _toy_fast_teacher()
    x = torch.randn(2, 4)
    rng0 = torch.get_rng_state()
    out = t(x, x)
    assert torch.equal(torch.get_rng_state(), rng0)                      # restored by teacher_isolation
    assert t.last_isolation["raw"]["cpu_rng_changed"] is True             # ... and it really was consumed
    for k in ("mask_logits", "occ_logits", "feat_trunk", "feat_dec"):
        assert k in out and not out[k].is_inference() and not out[k].requires_grad
    t2, _ = _toy_fast_teacher(isolate=False)
    rng1 = torch.get_rng_state()
    t2(x, x)
    assert not torch.equal(torch.get_rng_state(), rng1)                  # negative control


def test_swap_attr_restores_on_exception() -> None:
    class O:
        f = 1

    with pytest.raises(RuntimeError):
        with G._swap_attr(O, "f", 2):
            assert O.f == 2
            raise RuntimeError("boom")
    assert O.f == 1


def test_shapes_and_fast_teacher_specs() -> None:
    assert set(G.SHAPES) == {"512:8", "512:16", "1024:8", "1024:16"}
    sp = G.FAST_TEACHERS["inf_mxfp8_fp8sdpa_compile"]
    assert sp.mxfp8 and sp.fp8_sdpa_eval and sp.compile and sp.cuda_graph is None
    assert not G.FAST_TEACHERS["g20_baseline"].fp8_sdpa_eval


# ---------------------------------------------------------------------------------------------------------------
# iso gate
# ---------------------------------------------------------------------------------------------------------------
def _good() -> dict:
    empty = {"added": [], "removed": [], "changed": []}
    return {
        "side_effects": {"guarded": {"cpu_rng_changed": False, "cuda_rng_changed": [], "nv_ctr_changed": False,
                                     "nv_rank_seeded_changed": False, "nv_mask": dict(empty), "nv_seeds": dict(empty),
                                     "s15_mask": dict(empty), "s15_ds": dict(empty), "aux_active_changed": False},
                         "teacher_ring_keys": ["tk"], "student_keys_touched_raw": [], "ring_keys_disjoint": True},
        "student_rings_across_teacher": {"n_rings": 6, "n_active_nonzero": 6, "changed": []},
        "rng_unchanged_by_teacher_calls": True,
        "fp8_attn": {"n": 4, "flags_now": [True] * 4},
        "fp8_sdpa_kernel": {"fp8_fired": True},
        "ab": {"noise_floor_A_vs_A2": {"global_rel_diff": 1e-4},
               "A_vs_B_teacher_first": {"loss_equal": True, "outputs_bitwise": True, "grads_missing": [],
                                        "n_mismatch": 3, "global_rel_diff": 1e-4}},
        "teacher_repeat_bitwise": True,
        "kd_backward": {"teacher_out_is_inference": False, "teacher_params_with_grad": 0},
        "void255_parity": {"loss_equal": True, "outputs_bitwise": True, "grads_missing": [], "n_mismatch": 0,
                           "kd_equal": True},
        "teacher_nan_void_parity": {"loss_equal": True, "outputs_bitwise": True, "grads_missing": [],
                                    "n_mismatch": 0, "kd_equal": True, "loss_finite": True},
        "masked_binary_kl_nan_parity": {"value_finite": True, "grad_finite": True, "value_equal_to_clean": True,
                                        "grad_zero_on_void": True},
        "vram": {"drift_bytes_after_warm": 0},
        "n_leaks": 0, "mixed_steps": {"all_finite": True},
        "token_grid": {"exact": True}, "info": {"u15_grid_after": {"all_exact": True}},
        "ddp_static_graph": {"static_graph": True},
        "graph_breaks": 0,
    }


def test_g24_iso_gate_logic() -> None:
    try:
        g = G.g24_iso_gate(_good())
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"G23-C module not importable: {e}")
    assert g["pass"] and g["n_checks"] >= 17
    muts = {
        "nan_kd": lambda d: d["teacher_nan_void_parity"].__setitem__("kd_equal", False),
        "void255": lambda d: d["void255_parity"].__setitem__("outputs_bitwise", False),
        "rings": lambda d: d["student_rings_across_teacher"].__setitem__("changed", ["x"]),
        "no_rings": lambda d: d["student_rings_across_teacher"].__setitem__("n_rings", 0),
        "fp8": lambda d: d["fp8_sdpa_kernel"].__setitem__("fp8_fired", False),
        "reflag": lambda d: d["fp8_attn"].__setitem__("flags_now", [True, False, True, True]),
        "leak": lambda d: d.__setitem__("n_leaks", 2),
        "grid": lambda d: d["token_grid"].__setitem__("exact", False),
        "drift": lambda d: d["vram"].__setitem__("drift_bytes_after_warm", 512),
        "ab": lambda d: d["ab"]["A_vs_B_teacher_first"].__setitem__("global_rel_diff", 1e-2),
        "repeat": lambda d: d.__setitem__("teacher_repeat_bitwise", False),
        "s15": lambda d: d["side_effects"]["guarded"]["s15_mask"].__setitem__("changed", ["student"]),
        "mbkl": lambda d: d["masked_binary_kl_nan_parity"].__setitem__("grad_finite", False),
        "breaks": lambda d: d.__setitem__("graph_breaks", 1),
        "missing": lambda d: d.pop("vram"),
    }
    for name, f in muts.items():
        d = json.loads(json.dumps(_good()))
        f(d)
        assert not G.g24_iso_gate(d)["pass"], name
    ok = json.loads(json.dumps(_good()))
    ok["side_effects"]["guarded"]["s15_mask"]["changed"] = ["tk"]            # teacher-owned key may move
    assert G.g24_iso_gate(ok)["pass"]


def test_hygiene_no_proprietary_imports_no_root_scratch() -> None:
    src = MOD_PATH.read_text()
    mods = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module.split(".")[0])
    assert not (mods & {"subquadratic_ops_torch", "tvm_ffi", "warp", "quack", "nvSubquadratic", "sam2", "sam3"})
    for bad in ('"/tmp/', "'/tmp/", "/var/tmp", ".gemini"):
        assert bad not in src
    assert str(G.CACHE).startswith("/home/catid/") and str(G.JSON_PATH).startswith("/home/catid/")


def test_bench_json_gates_if_present() -> None:
    if not G.JSON_PATH.exists():
        pytest.skip("bench JSON not produced yet")
    d = json.loads(G.JSON_PATH.read_text())
    iso = {k: v for k, v in d.items() if k.startswith("iso_")}
    assert iso, "bench JSON has no iso_* section"
    sha = G.files_sha256()["g24_128m_fast_live_kd_lab.py"]
    for k, r in iso.items():
        assert G.g24_iso_gate(r)["pass"], (k, G.g24_iso_gate(r))
        assert r["files_sha256"]["g24_128m_fast_live_kd_lab.py"] == sha
    for k, r in d.items():
        if k.startswith("bench_") and r.get("status") == "ok":
            assert r["files_sha256"]["g24_128m_fast_live_kd_lab.py"] == sha
            assert r["kd_step"]["finite"] and r["student_only"]["finite"]
            assert r["stream"]["drift_bytes"] == 0 and r["stream"]["finite"]
            assert r["graph_breaks"] == 0 and math.isfinite(r["kd_step"]["total_ms"])


# ---------------------------------------------------------------------------------------------------------------
# teacher construction geometry (carbon #2911 P1 / bug-hunter #2912): per-layer reload parity, G20 + G24 builders
# ---------------------------------------------------------------------------------------------------------------
_DEBUG_PRESET = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb"     # H (HyenaND3D), G, A (FA3D), A


def _mixer_outputs(model: nn.Module, T: int, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.hyena_nd import HyenaND3D

    hy = next(b.mixer for b in model.blocks if isinstance(b.mixer, HyenaND3D))
    fa = next(b.mixer for b in model.blocks if isinstance(b.mixer, FlashAttention3D))
    C = int(model.config.d_model)
    g = torch.Generator().manual_seed(0)
    x5 = torch.randn(1, T, H, W, C, generator=g)
    x3 = torch.randn(1, T * H * W, C, generator=g)
    with torch.no_grad():
        yh = hy(x5)
        ya = fa(x3, grid_thw=(T, H, W))
    return yh, (ya[0] if isinstance(ya, tuple) else ya)


def _donor_ckpt(t_len: int, img: int, with_config: bool = True) -> tuple[nn.Module, Path]:
    from second_opt.vos.models import build_vos_model

    torch.manual_seed(3)
    donor = build_vos_model(_DEBUG_PRESET, t_len=t_len, img_size=img, hyena_backend="pytorch",
                            fov_norm_rope=True).eval()
    payload: dict = {"ema_state_dict": donor.state_dict()}
    if with_config:
        payload.update({"model_preset": _DEBUG_PRESET, "model_config": donor.config.to_dict()})
    G.CACHE.mkdir(parents=True, exist_ok=True)
    path = G.CACHE / f"cpu_test_donor_t{t_len}_s{img}_{int(with_config)}.pt"
    torch.save(payload, path)
    return donor, path


def test_teacher_reload_parity_hyena_and_fa3d_at_other_T_and_resolution() -> None:
    """A t_len=16 / 64^2 donor reloaded by the builders for a T=8 / 128^2 teacher, then run at T=16 on the 128^2 grid:
    the HyenaND3D and FA3D mixer outputs must be BITWISE the donor's. The old path (preset rebuilt at the runtime
    img with t_len=8, strict load) passes `strict=True` silently but drifts (negative control)."""
    pytest.importorskip("second_opt.vos.models")
    g20 = G._lab("g20_phase9_live_kd_bridge")
    from second_opt.vos.models import build_vos_model

    donor, path = _donor_ckpt(16, 64)
    try:
        ref_h, ref_a = _mixer_outputs(donor, 16, 8, 8)
        rebuilt, info = g20.build_teacher_base_model(torch.device("cpu"), img=128, t_len=8, ckpt=str(path),
                                                     hyena_backend="pytorch")
        assert info["source"] == "ckpt_model_config"
        assert info["geometry"] == g20.teacher_geometry(donor)
        yh, ya = _mixer_outputs(rebuilt, 16, 8, 8)
        assert torch.equal(yh, ref_h) and torch.equal(ya, ref_a)
        torch.manual_seed(5)
        naive = build_vos_model(_DEBUG_PRESET, t_len=8, img_size=128, hyena_backend="pytorch",
                                fov_norm_rope=True).eval()
        naive.load_state_dict(donor.state_dict(), strict=True)               # passes silently ...
        nh, na = _mixer_outputs(naive, 16, 8, 8)
        assert (nh - ref_h).norm() / ref_h.norm() > 0.05                     # ... yet drifts
        assert (na - ref_a).norm() / ref_a.norm() > 0.05
        assert g20.teacher_geometry(naive) != g20.teacher_geometry(donor)
        # explicit RoPE pin: a pre-U1 512 -> 1024 fork donor's reference grid
        pinned, pinfo = g20.build_teacher_base_model(torch.device("cpu"), img=128, t_len=8, ckpt=str(path),
                                                     rope_ref_hw=(2, 2), hyena_backend="pytorch")
        assert pinfo["geometry"]["rope_ref_hw"] == [[2, 2]] and pinfo["n_rope_modules_pinned"] >= 2
        assert not torch.equal(_mixer_outputs(pinned, 16, 8, 8)[1], ref_a)
    finally:
        path.unlink(missing_ok=True)


def test_teacher_builder_without_model_config_uses_longest_stage_T(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raw state-dict checkpoints / no checkpoint: `t_len = max(Ts)` (G24) or the longest `G20_CONFIGS` stage (G20)."""
    g20 = G._lab("g20_phase9_live_kd_bridge")
    seen: dict = {}

    def fake(dev: torch.device, **kw: object) -> tuple[nn.Module, dict]:
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(g20, "build_teacher_base_model", fake)
    with pytest.raises(RuntimeError, match="stop"):
        G.build_teacher_base_model(torch.device("cpu"), img=1024, Ts=(8, 16))
    assert seen["t_len"] == 16 and seen["img"] == 1024
    seen.clear()
    with pytest.raises(RuntimeError, match="stop"):
        g20.build_teacher_400m(torch.device("cpu"), img=512)
    assert seen["t_len"] == max(t for t, _ in g20.G20_CONFIGS) == 16


def test_read_ckpt_model_config_handles_raw_state_dicts() -> None:
    g20 = G._lab("g20_phase9_live_kd_bridge")
    _donor, path = _donor_ckpt(16, 64, with_config=False)
    try:
        assert g20.read_ckpt_model_config(str(path)) == (None, None)
    finally:
        path.unlink(missing_ok=True)


def test_resolve_teacher_cuda_graph_single_source() -> None:
    sp = G.FAST_TEACHERS["inf_mxfp8_fp8sdpa_compile"]
    assert G.resolve_teacher_cuda_graph(sp, 512) is True and G.resolve_teacher_cuda_graph(sp, 1024) is False
    assert G.resolve_teacher_cuda_graph(G.FastTeacherSpec("x", cuda_graph=True), 1024) is True


def test_teacher_factory_matches_g20_builder_interface() -> None:
    """The scoped rebinding must accept every keyword G20LiveKDBridge passes to `build_teacher_400m`."""
    import inspect

    g20 = G._lab("g20_phase9_live_kd_bridge")
    f = G.make_teacher_factory(G.FAST_TEACHERS["inf_mxfp8_fp8sdpa_compile"], (8, 16), {})
    want = [p for p in inspect.signature(g20.build_teacher_400m).parameters if p != "dev"]
    have = [p for p in inspect.signature(f).parameters if p != "dev_"]
    assert want == have
    src = inspect.getsource(g20.G20LiveKDBridge.__init__)
    call = src[src.index("build_teacher_400m("):]
    call = call[:call.index(")\n")]
    for kw in re.findall(r"(\w+)=", call):
        assert kw in have, kw
    with pytest.raises(ValueError):
        f(torch.device("cpu"), t_len=8)
