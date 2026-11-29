"""Zero-GPU CPU verification suite for Grand `600s` (`walnut`-Horizon) 5-Arm Flagship Showdown (`#257`).

Verifies all 5 locked `600s` flagship arms strictly on CPU (`meta` device, zero GPU contention!):
  1. Registry + `run_flagship_dry_run_audit()` across all 5 arms (`17/17` original `GroupNorm` intact,
     `0` `RMSNorm2D`, `48/48` FP8 trunk matrices, `1.0000x` 8-GPU ZeRO-1, `0` eval leakage, MXFP8 geometry,
     `NVFP4[0..6]` + `cuDNN 9.26 FP8 SDPA` on `flagship1`, `FusedAsymKV(min_hw=24)` on `flagship2` &
     `flagship4`, `fwd_interleave50` + `20%` SPRINT dense cd on `flagship3`).
  2. Safety guardrails: `/home` transient scratch refusal, fail-fast on invalid arm/budget/`use_s10_wave5`,
     and `_assert_groupnorm_intact` rejection of `RMSNorm2D` or missing `GroupNorm`.
  3. Uniform cross-schema `build_flagship_summary(...)` and exact JSON-sourced `render_flagship_report_md(...)`
     across all 4 underlying schemas (`ctrl_s7`, `ultimate_s9`, `t16_unified_s9`, `yaad_s9`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import RMSNorm2D
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import set_cudnn_fp8_attn_enabled
from gb300_frontier_archs.deltatok_v5_active.iso_comparison import _ensure_clean_shm_tmp
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import (
    ULTIMATE_S9_SPECS,
    _instantiate_ultimate_model,
    _upgrade_asymkv_nvfp4_blocks,
)
from gb300_frontier_archs.flagship_600s.run_flagship_600s import (
    FLAGSHIP_600S_ARMS,
    _assert_groupnorm_intact,
    build_flagship_summary,
    render_flagship_report_md,
    run_flagship_arm,
    run_flagship_dry_run_audit,
)
from gb300_frontier_archs.miras_yaad_ettt.run_yaad_ablation import YAAD_ABLATION_ARMS
from gb300_frontier_archs.synthetic_t16.curriculum import HORIZON_PRESETS
from gb300_frontier_archs.transfer_ablations.recipes import TRANSFER_ABLATION_ARMS


def test_flagship_registry_and_dry_run_all_5_arms() -> None:
    """Zero-GPU compliance, GroupNorm-intact, leakage, & geometry audit for all 5 flagship arms."""
    expected_arms = [
        "flagship0_ctrl_600s",
        "flagship1_ult2_nvfp4_sprint_600s",
        "flagship2_ult3_nvfp4_dense_asymkv_600s",
        "flagship3_ult5_nvfp4_dense_asymkv_t16_600s",
        "flagship4_yaad_s9_600s",
    ]
    assert list(FLAGSHIP_600S_ARMS.keys()) == expected_arms

    rep = run_flagship_dry_run_audit()
    lk = rep["leakage"]
    if not lk.get("skipped", False):
        assert lk["zero_leakage_verified"] is True
        assert int(lk["total_leaks"]) == 0
        assert int(lk["train_clips"]) > 0

    arms = rep["arms"]
    assert set(arms.keys()) == set(expected_arms)

    for name in expected_arms:
        a = arms[name]
        comp = a["compliance"]
        nc = a["norm_counts"]
        fp8 = a["fp8_conversion"]

        assert 385.0 <= float(comp["params_m"]) <= 415.0, f"{name}: params_m={comp['params_m']}"
        assert int(comp["n_prefix"]) == 8, f"{name}: n_prefix={comp['n_prefix']}"
        assert int(comp["n_tier1_matrices"]) == 48, f"{name}: n_tier1={comp['n_tier1_matrices']}"
        assert float(comp["tier1_share"]) >= 0.95, f"{name}: tier1_share={comp['tier1_share']}"
        assert float(comp["zero1_8gpu_imbalance"]) == 1.0, (
            f"{name}: zero1_8gpu_imbalance={comp['zero1_8gpu_imbalance']}"
        )
        # Strict GroupNorm-intact invariant across ALL 5 flagship arms: 17/17 GroupNorm, 0 RMSNorm2D!
        assert int(nc["groupnorm_count"]) == 17, f"{name}: norm_counts={nc}"
        assert int(nc["rmsnorm2d_count"]) == 0, f"{name}: norm_counts={nc}"
        assert int(fp8["converted"]) == 48, f"{name}: fp8={fp8}"
        assert len(a["geometry"]) >= 2
        for st_g in a["geometry"]:
            assert int(st_g["M_mod_32"]) == 0, f"{name}: bad geometry {st_g}"
            assert bool(st_g["mxfp8_active"]) is True, f"{name}: MXFP8 inactive {st_g}"

    # Arm-specific contracts
    ctrl = TRANSFER_ABLATION_ARMS[FLAGSHIP_600S_ARMS["flagship0_ctrl_600s"].source_arm]
    assert ctrl.schedule_name == "sqrt_wsd_22"
    assert ctrl.schedule_cfg().min_lr_ratio == pytest.approx(0.02)
    assert ctrl.progres_name == "two_stage_40_60"

    f1 = arms["flagship1_ult2_nvfp4_sprint_600s"]
    assert int(f1["nvfp4_blocks"]) == 7
    assert int(f1["fused_norm2_nvfp4_blocks"]) == 7
    assert int(f1["cudnn_fp8_sdpa"].get("patched", 0)) == 2
    assert int(f1["fused_gn_gelu"]["patched_groupnorms"]) == 17

    f2 = arms["flagship2_ult3_nvfp4_dense_asymkv_600s"]
    assert int(f2["nvfp4_blocks"]) == 7
    assert int(f2["fused_norm2_nvfp4_blocks"]) == 7
    assert int(f2["asymkv_nvfp4_blocks_upgraded"]) == 3
    assert int(f2["cudnn_fp8_sdpa"].get("patched", 0)) == 4
    assert int(f2["asymkv_fused_mxfp8"]["min_hw"]) == 24
    assert int(f2["asymkv_fused_mxfp8"]["mixers_patched"]) == 4
    assert int(f2["fused_gn_gelu"]["patched_groupnorms"]) == 17

    f3 = arms["flagship3_ult5_nvfp4_dense_asymkv_t16_600s"]
    assert int(f3["nvfp4_blocks"]) == 7
    assert int(f3["fused_norm2_nvfp4_blocks"]) == 7
    assert int(f3["asymkv_nvfp4_blocks_upgraded"]) == 3
    assert int(f3["cudnn_fp8_sdpa"].get("patched", 0)) == 4
    assert int(f3["asymkv_fused_mxfp8"]["min_hw"]) == 24
    assert int(f3["asymkv_fused_mxfp8"]["mixers_patched"]) == 4
    assert int(f3["fused_gn_gelu"]["patched_groupnorms"]) == 17
    f3_spec = FLAGSHIP_600S_ARMS["flagship3_ult5_nvfp4_dense_asymkv_t16_600s"]
    curr3 = HORIZON_PRESETS[f3_spec.t16_curriculum_name]
    assert curr3.stages[-1].t_len == 16
    assert curr3.stages[-1].synth_interleave_prob == pytest.approx(0.50)
    t_geom = f3["asymkv_t_geometry"]
    assert all(int(g["M_q_mod_32"]) == 0 and int(g["M_kv_mod_32"]) == 0 for g in t_geom)
    # Verify cuDNN FP8 SDPA expected on BOTH 512^2 T=8 (8200,2824) and 512^2 T=16 (16392,4872)
    fp8_pairs = {(int(g["L_q"]), int(g["L_kv"])) for g in t_geom if g["cudnn_fp8_expected"]}
    assert (8200, 2824) in fp8_pairs and (16392, 4872) in fp8_pairs

    f4 = arms["flagship4_yaad_s9_600s"]
    assert int(f4["fused_gn_gelu"]["patched_groupnorms"]) == 17
    assert int(f4["asymkv_fused_mxfp8"]["min_hw"]) == 24
    assert int(f4["asymkv_fused_mxfp8"]["mixers_patched"]) == 4
    yaad_cfg = YAAD_ABLATION_ARMS["yaad_arm6_s9_fused_asymkv_gn"]
    assert yaad_cfg.use_rmsnorm2d_stem_decoder is False
    assert yaad_cfg.use_s9_fused_gn_asymkv is True
    assert yaad_cfg.use_s8_yaad_cg is True


def test_flagship_guardrails_shm_tmp_and_fail_fast() -> None:
    """Guardrails: refuse /home transient scratch, invalid arm/budget, and pre-commit S10 flag."""
    with pytest.raises(ValueError, match="/home"):
        _ensure_clean_shm_tmp("/home/catid/forbidden_flagship_tmp")

    with pytest.raises(ValueError, match="Unknown flagship arm"):
        run_flagship_arm("flagship99_bogus", steps=5)

    with pytest.raises(ValueError, match="Specify --steps or --budget-s"):
        run_flagship_arm("flagship0_ctrl_600s", steps=None, budget_s=None)

    with pytest.raises(ValueError, match="use_s10_wave5"):
        run_flagship_arm("flagship0_ctrl_600s", steps=5, use_s10_wave5=True)


def test_flagship_norm_guard_rejects_rmsnorm2d() -> None:
    """`_assert_groupnorm_intact` enforces >0 nn.GroupNorm and 0 RMSNorm2D."""
    good = nn.Sequential(nn.GroupNorm(4, 16), nn.GroupNorm(4, 16))
    counts = _assert_groupnorm_intact(good)
    assert counts == {"groupnorm_count": 2, "rmsnorm2d_count": 0}

    bad_rms = nn.Sequential(nn.GroupNorm(4, 16), RMSNorm2D(16))
    with pytest.raises(RuntimeError, match="GroupNorm-intact guardrail violated"):
        _assert_groupnorm_intact(bad_rms)

    bad_zero = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))
    with pytest.raises(RuntimeError, match="GroupNorm-intact guardrail violated"):
        _assert_groupnorm_intact(bad_zero)


def _make_mock_dual_val(
    *,
    best_hmm_tag: str,
    pri_raw: float,
    pri_occ50: float,
    pri_hmm: float,
    davis: float,
    lvos: float,
    sav: float,
    cust_macro: float,
    cust_micro: float,
) -> dict[str, Any]:
    pri_block = {
        "n_clips": 598,
        "raw_JF": pri_raw,
        "occ50_JF": pri_occ50,
        "hmm_bayes_best_JF": pri_hmm,
        "reappear_J": 0.2500,
        "occ_f1": 0.8900,
        "per_dataset_JF": {"davis2017": davis, "lvos_v2": lvos, "sav": sav},
    }
    cust_block = {
        "n_clips": 1285,
        "raw_JF": cust_macro,
        "raw_micro_JF": cust_micro,
    }
    ws: dict[str, Any] = {"live": {"primary": pri_block, "custom": cust_block}}
    if best_hmm_tag != "live":
        ws[best_hmm_tag] = {"primary": pri_block, "custom": cust_block}
    return {
        "primary_clips": 598,
        "custom_clips": 1285,
        "custom_domains": 26,
        "max_restore_diff": 0.0,
        "weight_sets": ws,
        "headline": {
            "best_pri_raw_tag": best_hmm_tag,
            "best_pri_raw_JF": pri_raw,
            "best_pri_occ50_JF": pri_occ50,
            "best_pri_hmm_tag": best_hmm_tag,
            "best_pri_hmm_JF": pri_hmm,
            "best_cust_raw_tag": "live",
            "best_cust_macro_JF": cust_macro,
            "best_cust_micro_JF": cust_micro,
        },
    }


def _make_mock_t16(
    *,
    best_tag: str,
    raw_jf: float,
    occ50_jf: float,
    hmm_live: float,
    hmm_best: float,
    reapp_live: float,
    reapp_best: float,
    gap2: float,
    crossing: float,
    double_occ: float,
    cut_reentry: float,
    drift_live: float,
    drift_best: float,
) -> dict[str, Any]:
    def _entry(hmm_val: float, reapp_val: float, drift_val: float) -> dict[str, Any]:
        return {
            "raw_JF": raw_jf,
            "occ50_JF": occ50_jf,
            "hmm_bayes_best_JF": hmm_val,
            "raw_reappear_J": reapp_val,
            "raw_temporal_drift": drift_val,
            "long_horizon_raw": {
                "gap1_reappear_J": reapp_val + 0.01,
                "gap2_reappear_J": gap2,
            },
            "long_horizon_occ50": {
                "crossing_JF": crossing,
                "per_mode_JF": {
                    "double_occ_reappear": double_occ,
                    "cut_reentry": cut_reentry,
                },
            },
        }

    out = {"live": _entry(hmm_live, reapp_live, drift_live)}
    if best_tag != "live":
        out[best_tag] = _entry(hmm_best, reapp_best, drift_best)
    return out


def test_flagship_summary_and_markdown_report_rendering(tmp_path: Path) -> None:
    """Verify uniform summary normalization and JSON-sourced Markdown rendering across all 4 schemas."""
    # Schema variants matching ctrl_s7, ultimate_s9, t16_unified_s9 (bf16_cooldown_recompiles), yaad_s9
    mock_payloads: dict[str, dict[str, Any]] = {
        "flagship0_ctrl_600s": {
            "arm": "flagship0_ctrl_600s",
            "budget_s": 600.0,
            "total_steps": 3350,
            "train_wall_s": 601.2,
            "total_wall_s": 910.4,
            "peak_vram_gib": 66.20,
            "norm_counts": {"groupnorm_count": 17, "rmsnorm2d_count": 0},
            "stage_median_ms": {"384_T8": 141.0, "512_T8": 205.0},
            "cooldown_recompiles": 0,
            "zero_leakage": True,
            "dual_val": _make_mock_dual_val(
                best_hmm_tag="ema_0.105",
                pri_raw=0.4510,
                pri_occ50=0.4610,
                pri_hmm=0.4710,
                davis=0.5520,
                lvos=0.4100,
                sav=0.3910,
                cust_macro=0.6800,
                cust_micro=0.6750,
            ),
            "long_horizon_t16_eval": _make_mock_t16(
                best_tag="ema_0.105",
                raw_jf=0.4200,
                occ50_jf=0.4450,
                hmm_live=0.4520,
                hmm_best=0.4610,
                reapp_live=0.2810,
                reapp_best=0.2920,
                gap2=0.2650,
                crossing=0.3310,
                double_occ=0.4300,
                cut_reentry=0.4550,
                drift_live=0.0125,
                drift_best=0.0085,
            ),
        },
        "flagship1_ult2_nvfp4_sprint_600s": {
            "arm": "flagship1_ult2_nvfp4_sprint_600s",
            "budget_s": 600.0,
            "total_steps": 4890,
            "train_s": 602.5,
            "wall_s": 885.0,
            "peak_vram_gib": 36.60,
            "norm_counts": {"groupnorm_count": 17, "rmsnorm2d_count": 0},
            "stage_median_ms": {"256_T8": 67.5, "384_T8": 95.3, "512_T8": 135.4},
            "cooldown_recompiles": 0,
            "zero_leakage": True,
            "dual_val": _make_mock_dual_val(
                best_hmm_tag="swa_90",
                pri_raw=0.5120,
                pri_occ50=0.5210,
                pri_hmm=0.5315,
                davis=0.6250,
                lvos=0.4680,
                sav=0.4430,
                cust_macro=0.7320,
                cust_micro=0.7280,
            ),
            "long_horizon_t16_eval": _make_mock_t16(
                best_tag="swa_90",
                raw_jf=0.4650,
                occ50_jf=0.4890,
                hmm_live=0.4950,
                hmm_best=0.5060,
                reapp_live=0.3120,
                reapp_best=0.3240,
                gap2=0.2910,
                crossing=0.3620,
                double_occ=0.4710,
                cut_reentry=0.4980,
                drift_live=0.0040,
                drift_best=-0.0012,
            ),
        },
        "flagship3_ult5_nvfp4_dense_asymkv_t16_600s": {
            "arm": "flagship3_ult5_nvfp4_dense_asymkv_t16_600s",
            "budget_s": 600.0,
            "total_steps": 4420,
            "train_wall_s": 603.0,
            "total_wall_s": 900.1,
            "peak_vram_gib": 53.08,
            "norm_counts": {"groupnorm_count": 17, "rmsnorm2d_count": 0},
            "stage_median_ms": {"256_T8": 71.0, "384_T8": 103.5, "512_T8": 153.2, "512_T16": 277.6},
            "bf16_cooldown_recompiles": 0,
            "zero_leakage": True,
            "dual_val": _make_mock_dual_val(
                best_hmm_tag="ema_0.060",
                pri_raw=0.4980,
                pri_occ50=0.5080,
                pri_hmm=0.5180,
                davis=0.6050,
                lvos=0.4520,
                sav=0.4370,
                cust_macro=0.7180,
                cust_micro=0.7110,
            ),
            "long_horizon_t16_eval": _make_mock_t16(
                best_tag="ema_0.060",
                raw_jf=0.4920,
                occ50_jf=0.5140,
                hmm_live=0.5210,
                hmm_best=0.5340,
                reapp_live=0.3510,
                reapp_best=0.3640,
                gap2=0.3380,
                crossing=0.4150,
                double_occ=0.5120,
                cut_reentry=0.5410,
                drift_live=-0.0020,
                drift_best=-0.0035,
            ),
        },
        "flagship4_yaad_s9_600s": {
            "arm": "flagship4_yaad_s9_600s",
            "budget_s": 600.0,
            "total_steps": 4120,
            "train_s": 605.4,
            "wall_s": 895.2,
            "peak_vram_gib": 36.204,
            "norm_counts": {"groupnorm_count": 17, "rmsnorm2d_count": 0},
            "stage_median_ms": {"256_T8": 81.0, "384_T8": 120.6, "512_T8": 178.1},
            "cooldown_recompiles": 0,
            "zero_leakage": True,
            "dual_val": _make_mock_dual_val(
                best_hmm_tag="live",
                pri_raw=0.4890,
                pri_occ50=0.4990,
                pri_hmm=0.5090,
                davis=0.5980,
                lvos=0.4490,
                sav=0.4200,
                cust_macro=0.7150,
                cust_micro=0.7120,
            ),
            "long_horizon_t16_eval": _make_mock_t16(
                best_tag="live",
                raw_jf=0.4710,
                occ50_jf=0.4930,
                hmm_live=0.5040,
                hmm_best=0.5040,
                reapp_live=0.3420,
                reapp_best=0.3420,
                gap2=0.3190,
                crossing=0.3790,
                double_occ=0.4880,
                cut_reentry=0.5120,
                drift_live=0.0061,
                drift_best=0.0061,
            ),
        },
    }

    for name, payload in mock_payloads.items():
        spec = FLAGSHIP_600S_ARMS[name]
        summ = build_flagship_summary(spec, payload, budget_s=600.0)
        assert summ["cooldown_recompiles"] == 0
        assert summ["train_s"] is not None and summ["wall_s"] is not None
        assert summ["max_restore_diff"] == 0.0
        payload["flagship_summary"] = summ
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))

    md = render_flagship_report_md(tmp_path)
    assert "# Grand `600s` (`walnut`-Horizon!) 5-Arm Flagship Showdown Results" in md
    assert "flagship0_ctrl_600s" in md
    assert "flagship1_ult2_nvfp4_sprint_600s" in md
    assert "flagship3_ult5_nvfp4_dense_asymkv_t16_600s" in md
    assert "flagship4_yaad_s9_600s" in md
    assert "53.15%" in md
    assert "53.40%" in md
    assert "36.20 GiB" in md
    assert "36.40%" in md
    assert "+0.0040" in md and "-0.0012" in md
    assert "None" not in md
    assert "nan" not in md.lower()


def test_flagship2_ult3_meta_t16_eval_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero-GPU `meta` forward proof that `ult3` (`_FusedAsymKVNorm2NVFP4HybridBlock`) runs `T=16` eval cleanly."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from gb300_speedup_lab.compile_stem.arch_speedups import patch_asymkv_fa3d
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import patch_flat_register_concat
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8
    from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
        STATIC_ASYM_KV_LS,
        STATIC_TRAIN_LS,
        patch_fa3d_cudnn_fp8,
    )
    from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import patch_trunk_fused_nvfp4_rmsnorm
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    _orig_autocast = torch.amp.autocast

    def _meta_safe_autocast(device_type: str, *args: Any, **kwargs: Any) -> Any:
        if device_type == "meta":
            return _orig_autocast("cpu", enabled=False)
        return _orig_autocast(device_type, *args, **kwargs)

    monkeypatch.setattr(torch.amp, "autocast", _meta_safe_autocast)

    spec = ULTIMATE_S9_SPECS["ult3_s9_nvfp4_cudnn_fp8_dense_asymkv"]
    with torch.device("meta"):
        m = _instantiate_ultimate_model(spec, t_len=8, img_size=512, hyena_backend="pytorch")
        patch_flat_register_concat(m)
        patch_fused_groupnorm_stem_decoder(m)
        patch_asymkv_fa3d(m, pool_mode="avg")
        convert_vos_trunk_to_fp8(
            m, FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn")
        )
        patch_vos_mlp_fused_relu2(m)
        patch_vos_mlp_nvfp4(m, skip_last_n_blocks=1, use_rht=True, use_bwd_sr=True, min_m=10000, min_dim=512)
        patch_trunk_fused_rmsnorm_mxfp8(m, fuse_norm2=True)
        patch_trunk_fused_nvfp4_rmsnorm(m, fuse_norm2=True)
        patch_asymkv_fused_mxfp8(m, min_hw=24)
        upgraded = int(_upgrade_asymkv_nvfp4_blocks(m))
        assert upgraded == 3
        patch_fa3d_cudnn_fp8(
            m,
            static_train_ls=STATIC_TRAIN_LS,
            static_kv_ls=STATIC_ASYM_KV_LS | frozenset(spec.cudnn_fp8_extra_kv_ls),
        )
        assert _assert_groupnorm_intact(m) == {"groupnorm_count": 17, "rmsnorm2d_count": 0}
        assert int(set_cudnn_fp8_attn_enabled(m, False)) == 4
        m.eval()
        frames = torch.empty((2, 16, 3, 512, 512), dtype=torch.float32, device="meta")
        prompt = torch.empty((2, 1, 512, 512), dtype=torch.float32, device="meta")
        with torch.inference_mode():
            out = m(frames, prompt, return_aux=False)
        assert tuple(out["mask_logits"].shape) == (2, 16, 1, 512, 512)
        assert tuple(out["occ_logits"].shape) == (2, 16, 1)
