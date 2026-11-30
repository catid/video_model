"""Gen 10B SlimB-family preset tests (`#957` item 6).

Verifies:
  1. Each of the 4 official Gen 10B presets differs from the Gen 10A SlimB winner (`g10a_7`) by exactly one feature
     bundle (asserted field-by-field on the resolved `VOSModelConfig`), keeps `use_devos_skip=False`, and reuses the
     same bundle that was screened in Gen 9B/10A (cross-checked against the Gen 9/10A presets).
  2. Meta routing on all 4 official presets: ~400M params, exact 48/48 MXFP8 Tier-1 coverage, 1.0000x ZeRO-1
     (`[6]*8`), strictly original `nn.GroupNorm`, 0 `RMSNorm2D`, 0 duplicate `state_dict` keys.
  3. `scripts/run_vos_study.py` registration: separate `GEN10B_ARCH_PRESETS` list, unique tags, 110 official presets
     aligned 1:1 with `VOS_PRESETS`.
  4. GPU fwd+bwd on all 4 debug twins (eager and `apply_regional_compile(..., fullgraph=True)`): 0 unused params,
     0 non-finite grads.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.vos import models as vos_models
from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
from second_opt.vos.models import (
    DEBUG_VOS_PRESETS,
    GEN10B_SLIMB_BASE_PRESET,
    GEN10B_SLIMB_BUNDLES,
    GEN10B_SLIMB_DEBUG_BASE_PRESET,
    GEN10B_SLIMB_DEBUG_PRESETS,
    GEN10B_SLIMB_PRESETS,
    VOS_PRESETS,
    VOSModelConfig,
    build_vos_model,
    partition_vos_model,
)

G10A_0 = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8"

# Expected resolved-config diff vs SlimB (fields equal to the SlimB/default value drop out of the diff).
EXPECTED_DIFFS: dict[str, dict[str, object]] = {
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8": {
        "use_iter_corr_2pass": True,
        "use_fast_ic2": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_s8win2_2048_l8": {
        "use_s8_win_fusion": True,
        "use_ring_proto": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_closedloop_fgkv_2048_l8": {
        "asym_kv_topk_k": 64,
        "asym_kv_v0_resid_mode": "parent_gather",
        "use_trunk_mask_feedback": True,
        "use_recycled_top2": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_discmf_ptr_mq_2048_l8": {
        "use_discmf_triton": True,
        "use_obj_ptr_bank": True,
        "use_mem_quality_head": True,
        "use_gdn2_occ_freeze": True,
        "use_adaptive_motion_gate": True,
        "use_occ_head_v2": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3_2048_l8": {
        "use_multi_obj_idbank": True,
    },
}

# Source arm whose bundle each Gen 10B arm ports onto SlimB: (source preset, source base preset).
BUNDLE_SOURCES: dict[str, tuple[str, str]] = {
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_s8win2_2048_l8": (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8win2_2048_l8",
        G10A_0,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_closedloop_fgkv_2048_l8": (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_closedloop_fgkv_2048_l8",
        G10A_0,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_discmf_ptr_mq_2048_l8": (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq_2048_l8",
        G10A_0,
    ),
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3_2048_l8": (
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8",
        G10A_0,
    ),
}


def _cfg_diff(name: str, base: str) -> dict[str, object]:
    cfg = VOSModelConfig(**VOS_PRESETS[name]).to_dict()
    base_cfg = VOSModelConfig(**VOS_PRESETS[base]).to_dict()
    return {k: cfg[k] for k in base_cfg if cfg[k] != base_cfg[k]}


def _load_run_vos_study():
    root = pathlib.Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("run_vos_study_g10b", root / "scripts" / "run_vos_study.py")
    assert spec is not None and spec.loader is not None
    rvs = importlib.util.module_from_spec(spec)
    sys.modules["run_vos_study_g10b"] = rvs
    spec.loader.exec_module(rvs)
    return rvs


def test_gen10b_presets_are_pure_one_bundle_diffs_from_slimb() -> None:
    """Every Gen 10B preset == SlimB + exactly its bundle; `use_devos_skip=False`; bundle matches the screened arm."""
    assert set(GEN10B_SLIMB_PRESETS) == set(EXPECTED_DIFFS)
    assert len(GEN10B_SLIMB_PRESETS) == 5 and len(GEN10B_SLIMB_DEBUG_PRESETS) == 5
    slimb_cfg = VOSModelConfig(**VOS_PRESETS[GEN10B_SLIMB_BASE_PRESET]).to_dict()
    assert slimb_cfg["use_devos_skip"] is False
    assert slimb_cfg["fast_2tap_slim_s2"] is True and slimb_cfg["fast_2tap_d2"] == 48

    for name, expected in EXPECTED_DIFFS.items():
        diff = _cfg_diff(name, GEN10B_SLIMB_BASE_PRESET)
        print(f"[g10b diff] {name}: {diff}")
        assert diff == expected, f"{name}: diff vs SlimB\n  actual:   {diff}\n  expected: {expected}"
        cfg = VOSModelConfig(**VOS_PRESETS[name]).to_dict()
        assert cfg["use_devos_skip"] is False, f"{name}: use_devos_skip must stay False"
        # SlimB fields are inherited untouched
        for k in ("fast_2tap_slim_s2", "fast_2tap_d2", "use_gluon_nvfp4_fwd", "nvfp4_save_hpre_fp8"):
            assert cfg[k] == slimb_cfg[k], f"{name}: SlimB field {k} changed"
        # The stored bundle reproduces the preset exactly
        assert VOS_PRESETS[name] == {**VOS_PRESETS[GEN10B_SLIMB_BASE_PRESET], **GEN10B_SLIMB_BUNDLES[name]}

    # Ported bundles are identical to the bundle the Gen 9/10A source arm added over its own base
    for name, (src, src_base) in BUNDLE_SOURCES.items():
        assert _cfg_diff(src, src_base) == EXPECTED_DIFFS[name], f"{name}: bundle differs from source arm {src}"

    # IC2 bundle == the Gen 9 IC2 bundle minus the DeVOS confound that Fix #3 removed (`#925`)
    g9_ic2 = _cfg_diff("corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_2048_l8", G10A_0)
    g9_ic2_no_devos = {k: v for k, v in g9_ic2.items() if not k.startswith("devos_") and k != "use_devos_skip"}
    assert g9_ic2_no_devos == EXPECTED_DIFFS["corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8"]


def test_gen10b_debug_twins_match_official_feature_flags() -> None:
    """Debug twins = debug SlimB + the same feature flags (debug widths allowed to differ)."""
    flag_keys = ("use_iter_corr_2pass", "use_fast_ic2", "use_s8_win_fusion", "use_ring_proto", "asym_kv_topk_k",
                 "asym_kv_v0_resid_mode", "use_trunk_mask_feedback", "use_recycled_top2", "use_discmf_triton",
                 "use_obj_ptr_bank", "use_mem_quality_head", "use_gdn2_occ_freeze", "use_adaptive_motion_gate",
                 "use_occ_head_v2", "use_multi_obj_idbank", "use_devos_skip", "fast_2tap_slim_s2",
                 "use_gluon_nvfp4_fwd", "nvfp4_save_hpre_fp8")
    for name, dbg in zip(GEN10B_SLIMB_PRESETS, GEN10B_SLIMB_DEBUG_PRESETS):
        assert dbg in DEBUG_VOS_PRESETS
        off = VOSModelConfig(**VOS_PRESETS[name]).to_dict()
        db = VOSModelConfig(**DEBUG_VOS_PRESETS[dbg]).to_dict()
        for k in flag_keys:
            if k == "asym_kv_topk_k":
                assert (off[k] > 0) == (db[k] > 0), f"{dbg}: {k} on/off mismatch"
            else:
                assert off[k] == db[k], f"{dbg}: {k}={db[k]!r} != official {off[k]!r}"
    base_dbg = VOSModelConfig(**DEBUG_VOS_PRESETS[GEN10B_SLIMB_DEBUG_BASE_PRESET]).to_dict()
    assert base_dbg["fast_2tap_slim_s2"] is True


def test_gen10b_presets_meta_mxfp8_zero1_and_orig_gn() -> None:
    """All 4 official Gen 10B presets: ~400M, 48/48 MXFP8, 1.0000x ZeRO-1, orig GN, 0 RMSNorm2D, unique keys."""
    with torch.device("meta"):
        for name in GEN10B_SLIMB_PRESETS:
            m = build_vos_model(name)
            n_params = sum(p.numel() for p in m.parameters())
            print(f"[g10b meta] {name}: {n_params / 1e6:.2f}M params")
            assert 394.0e6 <= n_params <= 412.0e6, f"{name}: {n_params / 1e6:.2f}M outside ~400M band"
            assert m.config.use_devos_skip is False
            assert m.decoder.devos_skip is None
            assert not [mn for mn, mod in m.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
            n_gn = sum(1 for mod in m.modules() if isinstance(mod, nn.GroupNorm))
            assert n_gn >= 16, f"{name}: expected >=16 orig nn.GroupNorm (SlimB), got {n_gn}"
            sd_keys = list(m.state_dict().keys())
            assert len(sd_keys) == len(set(sd_keys)), f"{name}: duplicate state_dict keys"
            part = partition_vos_model(m)
            assert len(part.matrix_params) == 48, f"{name}: {len(part.matrix_params)} matrix_params != 48"
            plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
            assert plan.is_uniform_numel() and [len(s) for s in plan.specs_by_rank] == [6] * 8
            fp8_rep = replace_linear_with_fp8(
                m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
            )
            assert fp8_rep["converted"] == 48 and fp8_rep["skipped"] == 0, f"{name}: {fp8_rep}"


def test_gen10b_presets_registered_in_study_runner() -> None:
    """`GEN10B_ARCH_PRESETS` holds exactly the 4 presets with unique tags; 111 official presets aligned 1:1."""
    rvs = _load_run_vos_study()
    assert len(rvs.GEN10_ARCH_PRESETS) == 7
    assert [e["preset"] for e in rvs.GEN10B_ARCH_PRESETS] == list(GEN10B_SLIMB_PRESETS)
    for e in rvs.GEN10B_ARCH_PRESETS:
        assert e["family"] == VOS_PRESETS[e["preset"]]["family"] == "corr_gdn2_v3"
        assert e["default_bs"] == 4
    tags = [e["tag"] for e in rvs.ALL_OFFICIAL_PRESETS]
    assert len(tags) == len(set(tags)), "duplicate study tags"
    assert len(rvs.ALL_OFFICIAL_PRESETS) == 111
    assert {e["preset"] for e in rvs.ALL_OFFICIAL_PRESETS} == set(VOS_PRESETS)


def _fwd_bwd(model: nn.Module, k_obj: int, steps: int, tag: str) -> None:
    dev = torch.device("cuda")
    B, T, H, W = 2, 4, 64, 64
    for step in range(steps):
        model.zero_grad(set_to_none=True)
        frames = torch.randn(B, T, 3, H, W, device=dev)
        pm = torch.zeros(B, k_obj, H, W, device=dev)
        pm[0, 0, 10:28, 10:28] = 1.0
        pm[1, 0, 12:30, 30:48] = 1.0
        if k_obj > 1:
            pm[0, 1, 32:50, 32:50] = 1.0
            pm[1, 1, 34:52, 8:26] = 1.0
        if k_obj > 2:
            pm[0, 2, 10:26, 36:52] = 1.0
            pm[1, 2, 10:26, 8:24] = 1.0
        vo = torch.ones((B, k_obj), device=dev, dtype=torch.bool) if k_obj > 1 else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm, return_aux=True, valid_objects=vo) if vo is not None else model(frames, pm, return_aux=True)
            loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
            for a in out.get("aux_mask_logits", []):
                loss = loss + 0.1 * a.float().square().mean()
            for key in ("pass1_mask_logits_s4", "unc_logits", "pred_iou", "pred_occ"):
                if key in out:
                    loss = loss + 0.1 * out[key].float().square().mean()
        assert torch.isfinite(loss), f"{tag} step={step}: non-finite loss"
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"{tag} step={step}: unused params {missing}"
        bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"{tag} step={step}: non-finite grads {bad}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 10B debug-twin GPU smoke")
@pytest.mark.parametrize("preset", GEN10B_SLIMB_DEBUG_PRESETS)
@pytest.mark.parametrize("compiled", [False, True])
def test_gen10b_debug_twins_gpu_fwd_bwd(preset: str, compiled: bool) -> None:
    """Eager and regional-compiled (`fullgraph=True`) fwd+bwd: 0 unused params, 0 non-finite grads."""
    from second_opt.vos.regional_compile import apply_regional_compile, patch_channels_last_1x1

    torch._dynamo.reset()
    torch.manual_seed(957)
    model = build_vos_model(preset, t_len=4, img_size=64).to("cuda")
    model.enable_channels_last_conv()
    if compiled:
        model = apply_regional_compile(
            model, mode="default", dynamic=False, fullgraph=True, patch_1x1_channels_last=True
        )
        rep = model._regional_compile_report
        assert "stem" in rep.compiled_regions and "decoder" in rep.compiled_regions
    else:
        patch_channels_last_1x1(model)
    model.train()
    steps = 2 if model.config.use_recycled_top2 else 1
    k_obj = int(model.config.multi_obj_k_train) if model.config.use_multi_obj_idbank else 1
    _fwd_bwd(model, k_obj=k_obj, steps=steps, tag=f"{preset}[compiled={compiled}]")
