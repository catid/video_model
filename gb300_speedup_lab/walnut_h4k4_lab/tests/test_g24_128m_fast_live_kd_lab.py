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
        if k.startswith("student_resume_gpu_parity"):
            assert r["pass"] and r["files_sha256"]["g24_128m_fast_live_kd_lab.py"] == sha, k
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


# ---------------------------------------------------------------------------------------------------------------
# G25-C: student-side geometry (bug-hunter #2928 P2) -- 128M student resumed at 2x resolution and 2x T
# ---------------------------------------------------------------------------------------------------------------
def _student_mixers(model: nn.Module, T: int, H: int, W: int) -> tuple[torch.Tensor, torch.Tensor]:
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.hyena_nd import HyenaND3D

    g20 = G._lab("g20_phase9_live_kd_bridge")
    r = g20._raw(model)
    hy = next(b.mixer for b in r.blocks if isinstance(b.mixer, HyenaND3D))
    fa = next(b.mixer for b in r.blocks if isinstance(b.mixer, FlashAttention3D))
    C = int(r.config.d_model)
    g = torch.Generator().manual_seed(0)
    x5 = torch.randn(1, T, H, W, C, generator=g)
    x3 = torch.randn(1, T * H * W, C, generator=g)
    with torch.no_grad():
        yh = hy(x5)
        ya = fa(x3, grid_thw=(T, H, W))
    return yh, (ya[0] if isinstance(ya, tuple) else ya)


@pytest.fixture(scope="module")
def _student_donor() -> tuple[nn.Module, Path, Path]:
    pytest.importorskip("second_opt.vos.models")
    g20 = G._lab("g20_phase9_live_kd_bridge")
    p7 = G._lab("phase7_128m_online_distill")
    torch.manual_seed(0)
    donor = p7.build_phase7_student_128m("cpu", img_size=128, t_len=8, with_qm=True, sm103_stack="none",
                                         extra_model_kwargs={"hyena_backend": "pytorch"}).eval()
    G.CACHE.mkdir(parents=True, exist_ok=True)
    full = G.CACHE / "cpu_test_student_donor_cfg.pt"
    raw = G.CACHE / "cpu_test_student_donor_raw.pt"
    torch.save(g20.student_ckpt_payload(donor), full)             # what G20 --save-student now writes
    torch.save({"student": donor.state_dict()}, raw)                # legacy G20 payload (no model_config)
    yield donor, full, raw
    full.unlink(missing_ok=True)
    raw.unlink(missing_ok=True)


def test_student_reload_parity_512_8_to_1024_16_analogue(_student_donor: tuple) -> None:
    """The real 128M student preset (2H:2G:4A + QM-K2): a 128^2 / T=8 donor resumed by `build_student_128m` for a
    256^2 / T=16 run (the 512:8 -> 1024:16 resume, scaled to CPU): HyenaND3D and FA3D outputs at T=16 on the 16x16 grid
    are BITWISE the donor's, via (a) the checkpoint `model_config` and (b) a legacy raw payload + explicit G24-C pins.
    The old path (built at the runtime geometry, strict load) passes `strict=True` but drifts (negative control)."""
    g20 = G._lab("g20_phase9_live_kd_bridge")
    p7 = G._lab("phase7_128m_online_distill")
    donor, full, raw = _student_donor
    ref_h, ref_a = _student_mixers(donor, 16, 16, 16)
    a, ainfo = g20.build_student_128m(torch.device("cpu"), img=256, t_len=16, ckpt=str(full), sm103_stack="none",
                                      hyena_backend="pytorch")
    assert ainfo["source"] == "ckpt_model_config" and (ainfo["built_img_size"], ainfo["built_t_len"]) == (128, 8)
    assert ainfo["geometry"] == g20.teacher_geometry(donor)
    ah, aa = _student_mixers(a.eval(), 16, 16, 16)
    assert torch.equal(ah, ref_h) and torch.equal(aa, ref_a)
    b, binfo = g20.build_student_128m(torch.device("cpu"), img=256, t_len=16, ckpt=str(raw), rope_ref_hw=(8, 8),
                                      hyena_base_l_cache=(8, 8, 8), sm103_stack="none", hyena_backend="pytorch")
    assert binfo["source"] == "runtime" and "g24c_pins" in binfo
    assert binfo["geometry"]["geometry_buffers_sha256"] == ainfo["geometry"]["geometry_buffers_sha256"]
    bh, ba = _student_mixers(b.eval(), 16, 16, 16)
    assert torch.equal(bh, ref_h) and torch.equal(ba, ref_a)
    torch.manual_seed(0)
    naive = p7.build_phase7_student_128m("cpu", img_size=256, t_len=16, with_qm=True, sm103_stack="none",
                                         extra_model_kwargs={"hyena_backend": "pytorch"}).eval()
    naive.load_state_dict(torch.load(raw, weights_only=True)["student"], strict=True)     # passes silently ...
    nh, na = _student_mixers(naive, 16, 16, 16)
    assert (nh - ref_h).norm() / ref_h.norm() > 0.05 and (na - ref_a).norm() / ref_a.norm() > 0.05   # ... yet drifts


def test_student_builder_defaults_and_preset_guard(_student_donor: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    g20 = G._lab("g20_phase9_live_kd_bridge")
    _donor, full, _raw = _student_donor
    _m, info = g20.build_student_128m(torch.device("cpu"), img=256, t_len=16, ckpt=None, sm103_stack="none",
                                      hyena_backend="pytorch", load=False)
    assert info["source"] == "runtime" and info["geometry"]["t_len"] == 16 and info["geometry"]["img_size"] == 256
    blob = torch.load(full, weights_only=True)
    blob["model_preset"] = "corrgdn2_some_other_preset"
    bad = G.CACHE / "cpu_test_student_bad_preset.pt"
    torch.save(blob, bad)
    try:
        with pytest.raises(ValueError, match="not the 128M student preset"):
            g20.build_student_128m(torch.device("cpu"), img=256, t_len=16, ckpt=str(bad), sm103_stack="none")
    finally:
        bad.unlink(missing_ok=True)


def test_bridges_route_student_geometry_and_save_payload() -> None:
    """G20LiveKDBridge builds the student through `build_student_128m` (default t_len = longest G20 stage, never 8),
    G24 `make_bridge` passes max(Ts) + the pins, and `--save-student` writes `model_config`."""
    import inspect

    g20 = G._lab("g20_phase9_live_kd_bridge")
    src = inspect.getsource(g20.G20LiveKDBridge.__init__)
    assert "build_student_128m(" in src and "t_len=8" not in src
    assert "max(t for t, _ in G20_CONFIGS)" in src
    assert "student_ckpt_payload(" in inspect.getsource(g20.run_train)
    msrc = inspect.getsource(G.make_bridge)
    for kw in ("student_t_len=int(max(int(t) for t in Ts))", "student_rope_ref_hw=student_rope_ref_hw",
               "student_hyena_base_l_cache=student_hyena_base_l_cache"):
        assert kw in msrc, kw


def test_student_pinned_save_rebuild_round_trip_is_bitwise(_student_donor: tuple) -> None:
    """bug-hunter #2959 P3: a student resumed from a legacy raw payload WITH G24-C pins, saved by
    `student_ckpt_payload` (which must export the pins), and rebuilt WITHOUT any pin arguments stays bitwise the
    original donor (two-stage resume chain)."""
    g20 = G._lab("g20_phase9_live_kd_bridge")
    donor, _full, raw = _student_donor
    ref_h, ref_a = _student_mixers(donor, 16, 16, 16)
    pinned, pinfo = g20.build_student_128m(torch.device("cpu"), img=256, t_len=16, ckpt=str(raw), rope_ref_hw=(8, 8),
                                           hyena_base_l_cache=(8, 8, 8), sm103_stack="none", hyena_backend="pytorch")
    payload = g20.student_ckpt_payload(pinned)
    assert tuple(payload["model_config"]["rope_ref_hw"]) == (8, 8)
    assert tuple(payload["model_config"]["hyena_base_l_cache"]) == (8, 8, 8)
    stage2 = G.CACHE / "cpu_test_student_stage2.pt"
    torch.save(payload, stage2)
    try:
        again, ainfo = g20.build_student_128m(torch.device("cpu"), img=256, t_len=16, ckpt=str(stage2),
                                              sm103_stack="none", hyena_backend="pytorch")
        assert ainfo["source"] == "ckpt_model_config" and "g24c_pins" in ainfo
        assert ainfo["geometry"]["geometry_buffers_sha256"] == pinfo["geometry"]["geometry_buffers_sha256"]
        ah, aa = _student_mixers(again.eval(), 16, 16, 16)
        assert torch.equal(ah, ref_h) and torch.equal(aa, ref_a)
    finally:
        stage2.unlink(missing_ok=True)


def test_student_stack_owned_precision_fields_follow_the_requested_stack(_student_donor: tuple,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """carbon #2961 P2: `use_fp8_sdpa` / Gluon-NVFP4 fields come from the REQUESTED `sm103_stack`, never from the
    checkpoint `model_config` (BF16 <-> NVFP4 resume)."""
    g20 = G._lab("g20_phase9_live_kd_bridge")
    p7 = G._lab("phase7_128m_online_distill")
    from second_opt.vos.attention_3d import FlashAttention3D

    donor, full, _raw = _student_donor
    blob = torch.load(full, weights_only=True)
    for fp8 in (False, True):
        mc = dict(blob["model_config"])
        mc.update({"use_fp8_sdpa": fp8, "use_gluon_nvfp4_fwd": fp8, "use_gluon_nvfp4_bwd": fp8,
                   "nvfp4_save_hpre_fp8": fp8})
        path = G.CACHE / f"cpu_test_student_stack_{int(fp8)}.pt"
        torch.save({**blob, "model_config": mc}, path)
        try:
            seen: dict = {}
            real = p7.build_phase7_student_128m

            def spy(*a: object, **k: object) -> nn.Module:
                seen.update(k)
                return real(*a, **{**k, "sm103_stack": "none"})       # CPU: record, then build without the stack

            monkeypatch.setattr(p7, "build_phase7_student_128m", spy)
            for stack in ("nvfp4", "bf16"):
                seen.clear()
                g20.build_student_128m(torch.device("cpu"), img=256, t_len=16, ckpt=str(path), sm103_stack=stack,
                                       hyena_backend="pytorch")
                emk = seen.get("extra_model_kwargs") or {}
                assert seen["sm103_stack"] == stack
                assert not (set(emk) & set(g20._STACK_OWNED_CONFIG_KEYS)), (fp8, stack, emk)
            monkeypatch.setattr(p7, "build_phase7_student_128m", real)
            # real CPU build ("none" == pure BF16 request): an FP8-SDPA checkpoint must come back with BF16 SDPA
            m, _ = g20.build_student_128m(torch.device("cpu"), img=256, t_len=16, ckpt=str(path), sm103_stack="none",
                                          hyena_backend="pytorch")
            fa = [x for x in g20._raw(m).modules() if isinstance(x, FlashAttention3D)]
            assert fa and not any(bool(getattr(x, "use_fp8_sdpa", False)) for x in fa)
        finally:
            path.unlink(missing_ok=True)


def test_teacher_builder_applies_g24c_geometry_from_model_config() -> None:
    """carbon #2961 P3: a teacher checkpoint whose `model_config` carries G24-C U1/U2 fields (decoupled temporal
    omega + RoPE ref) is rebuilt bitwise on an UNPATCHED upstream tree (the fields are pinned, not dropped)."""
    pytest.importorskip("second_opt.vos.models")
    g20 = G._lab("g20_phase9_live_kd_bridge")
    g24c = G._lab("g24_u2_hyena_temporal_decouple")
    donor, path = _donor_ckpt(16, 64)
    try:
        g24c.decouple_hyena_temporal_omega(donor, base_l_cache=(16, 4, 4), rope_ref_hw=(4, 4),
                                           rescale_fresh_init=False)
        payload = {"model_preset": _DEBUG_PRESET, "model_config": donor.config.to_dict(),
                   "ema_state_dict": donor.state_dict()}
        assert payload["model_config"].get("hyena_temporal_decouple") is True
        torch.save(payload, path)
        ref_h, ref_a = _mixer_outputs(donor, 16, 8, 8)
        t, info = g20.build_teacher_base_model(torch.device("cpu"), img=128, t_len=8, ckpt=str(path),
                                               hyena_backend="pytorch")
        assert "g24c_pins" in info
        assert info["geometry"]["geometry_buffers_sha256"] == g20.teacher_geometry(donor)["geometry_buffers_sha256"]
        th, ta = _mixer_outputs(t, 16, 8, 8)
        assert torch.equal(th, ref_h) and torch.equal(ta, ref_a)
    finally:
        path.unlink(missing_ok=True)
