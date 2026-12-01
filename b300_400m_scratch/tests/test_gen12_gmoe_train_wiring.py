"""Regression tests for Gen 12 `GMoE-G4` training loop, EMA/SWA/Fork buffer shadowing,
study runner wiring, `[GMOE-P1-6]` `no_sync()` fix, and Gate/Full spec validation (`#1182` Lane C).
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.vos import train_vos as tv
from second_opt.vos.ema_clip import ShardedPowerModelEMA
from second_opt.vos.gmoe import (
    VideoGroupedMoE,
    accumulate_gmoe_packed_counts,
    alloc_gmoe_packed_counts,
    collect_gmoe_layers,
    update_route_biases,
    zero_gmoe_step_counts,
)
from second_opt.vos.models import BaseVOSModel, VOSModelConfig, VOS_PRESETS

REPO_ROOT = Path(__file__).resolve().parent.parent
GATE_SPEC_PATH = REPO_ROOT / "results_vos" / "specs" / "gen12_gmoe_gate.json"
FULL_SPEC_PATH = REPO_ROOT / "results_vos" / "specs" / "gen12_gmoe_full.json"


def _load_run_vos_study() -> Any:
    path = REPO_ROOT / "scripts" / "run_vos_study.py"
    if "run_vos_study_gen12" in sys.modules:
        return sys.modules["run_vos_study_gen12"]
    spec = importlib.util.spec_from_file_location("run_vos_study_gen12", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _train_vos_argv_from_torchrun_cmd(cmd: list[str]) -> list[str]:
    idx = cmd.index("second_opt.vos.train_vos")
    return cmd[idx + 1 :]


def _find_duplicate_flags(argv: list[str]) -> list[str]:
    seen: set[str] = set()
    dups: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            if tok in seen:
                dups.append(tok)
            seen.add(tok)
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                i += 2
                continue
        i += 1
    return dups


# ---------------------------------------------------------------------------
# 1. CLI, VOSRunSpec, Calibration Cache Key & is_valid_completed_run Wiring
# ---------------------------------------------------------------------------


def test_gen12_gmoe_cli_flags_and_study_wiring() -> None:
    rvs = _load_run_vos_study()
    spec = rvs.VOSRunSpec(
        run_name="g12_unit_check",
        phase="gen12_gmoe_gate",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8",
        optimizer="hyb_norokls_normuon_v3",
        lr=0.039,
        aux_lr=0.00156,
        weight_decay=0.0129,
        gmoe_routed_scale=8.0,
        gmoe_w2_mult=4.0,
        gmoe_router_z_loss_coef=0.001,
        gmoe_router_lr=0.002,
        gmoe_expert_wd=0.0414,
        gmoe_bias_rate=0.01,
        gmoe_use_gluon_fc2_combine_tma=True,
    )
    cmd = rvs.build_torchrun_command(
        spec,
        output_dir=REPO_ROOT / ".cache" / "pytest_tmp" / "g12_cli",
        train_manifest="/tmp/unused_train.json",
        val_manifest="/tmp/unused_val.json",
    )
    argv = _train_vos_argv_from_torchrun_cmd(cmd)
    assert _find_duplicate_flags(argv) == []
    assert "--gmoe-routed-scale" in argv
    assert "--gmoe-w2-mult" in argv
    assert "--gmoe-router-z-loss-coef" in argv
    assert "--gmoe-router-lr" in argv
    assert "--gmoe-expert-wd" in argv
    assert "--gmoe-bias-rate" in argv
    assert "--gmoe-use-gluon-fc2-combine-tma" in argv

    # Parse via live train_vos arg parser (both G12-A and G12-B are live in VOS_PRESETS!).
    assert spec.model_preset in tv.VOS_PRESETS
    args = tv.build_vos_arg_parser().parse_args(argv)
    assert args.gmoe_routed_scale == pytest.approx(8.0)
    assert args.gmoe_w2_mult == pytest.approx(4.0)
    assert args.gmoe_router_z_loss_coef == pytest.approx(0.001)
    assert args.gmoe_router_lr == pytest.approx(0.002)
    assert args.gmoe_expert_wd == pytest.approx(0.0414)
    assert args.gmoe_bias_rate == pytest.approx(0.01)
    assert args.gmoe_use_gluon_fc2_combine_tma is True

    # Calibration cache key: Gluon TMA changes step time; router_lr / expert_wd do NOT.
    spec_triton = rvs.VOSRunSpec(**{**asdict(spec), "gmoe_use_gluon_fc2_combine_tma": False})
    spec_diff_opt = rvs.VOSRunSpec(
        **{
            **asdict(spec),
            "optimizer_kwargs": {"router_lr": 0.005, "expert_wd": 0.09},
        }
    )
    assert rvs._calib_cache_key(spec, 8) != rvs._calib_cache_key(spec_triton, 8)
    assert rvs._calib_cache_key(spec, 8) == rvs._calib_cache_key(spec_diff_opt, 8)


def test_is_valid_completed_run_checks_all_7_gmoe_knobs(tmp_path: Path) -> None:
    rvs = _load_run_vos_study()
    base_spec = rvs.VOSRunSpec(
        run_name="g12g_2_test",
        phase="gen12_gmoe_gate",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8",
        optimizer="hyb_norokls_normuon_v3",
        lr=0.039,
        budget_seconds=120.0,
        self_calibrate_budget=120.0,
        gmoe_routed_scale=8.0,
        gmoe_w2_mult=4.0,
        gmoe_router_z_loss_coef=0.001,
        gmoe_router_lr=0.002,
        gmoe_expert_wd=0.0414,
        gmoe_bias_rate=0.01,
        gmoe_use_gluon_fc2_combine_tma=False,
    )
    summary_payload = {
        "model_preset": base_spec.model_preset,
        "optimizer": base_spec.optimizer,
        "dataset": {"train_manifest_sha256": "abc", "val_manifest_sha256": "def"},
        "results": {"completed_steps": 630, "final_ema_val_jf": 0.55},
        "training_config": {
            "self_calibrate_budget": 120.0,
            "gmoe_routed_scale": 8.0,
            "gmoe_w2_mult": 4.0,
            "gmoe_router_z_loss_coef": 0.001,
            "gmoe_router_lr": 0.002,
            "gmoe_expert_wd": 0.0414,
            "gmoe_bias_rate": 0.01,
            "gmoe_use_gluon_fc2_combine_tma": False,
        },
    }
    run_dir = tmp_path / "run_gmoe"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")

    ok, _ = rvs.is_valid_completed_run(
        run_dir, expected_train_sha="abc", expected_val_sha="def", expected_spec=base_spec
    )
    assert ok is True

    # Every single one of the 7 GMoE knobs MUST invalidate resume if mismatched!
    mutations: list[tuple[str, Any]] = [
        ("gmoe_routed_scale", 16.0),
        ("gmoe_w2_mult", 2.1),
        ("gmoe_router_z_loss_coef", 0.0),
        ("gmoe_router_lr", 0.003),
        ("gmoe_expert_wd", 0.0255),
        ("gmoe_bias_rate", 0.02),
        ("gmoe_use_gluon_fc2_combine_tma", True),
    ]
    for field_name, bad_val in mutations:
        mutated = rvs.VOSRunSpec(**{**asdict(base_spec), field_name: bad_val})
        ok_m, _ = rvs.is_valid_completed_run(
            run_dir, expected_train_sha="abc", expected_val_sha="def", expected_spec=mutated
        )
        assert ok_m is False, f"Expected mismatch on {field_name}={bad_val!r} to reject completed run"

    # Backward compatibility: legacy dense summary without any gmoe_* keys passes for dense spec.
    dense_dir = tmp_path / "run_dense"
    dense_dir.mkdir()
    dense_spec = rvs.VOSRunSpec(
        run_name="g12g_0_dense",
        phase="gen12_gmoe_gate",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8",
        optimizer="hyb_norokls_normuon_v3",
        lr=0.039,
        budget_seconds=120.0,
        self_calibrate_budget=120.0,
    )
    dense_summary = {
        "model_preset": dense_spec.model_preset,
        "optimizer": dense_spec.optimizer,
        "dataset": {"train_manifest_sha256": "abc", "val_manifest_sha256": "def"},
        "results": {"completed_steps": 740, "final_ema_val_jf": 0.56},
        "training_config": {"self_calibrate_budget": 120.0},
    }
    (dense_dir / "summary.json").write_text(json.dumps(dense_summary), encoding="utf-8")
    ok_d, _ = rvs.is_valid_completed_run(
        dense_dir, expected_train_sha="abc", expected_val_sha="def", expected_spec=dense_spec
    )
    assert ok_d is True


# ---------------------------------------------------------------------------
# 2. Gen 12 Gate (120s) & Full (600s) Spec JSON Audit & Dry-Run Validation
# ---------------------------------------------------------------------------


def test_gen12_gate_and_full_specs_valid_and_zero_duplicate_flags() -> None:
    rvs = _load_run_vos_study()
    assert GATE_SPEC_PATH.is_file()
    assert FULL_SPEC_PATH.is_file()

    gate_name, gate_specs = rvs.load_custom_spec_file(GATE_SPEC_PATH, default_budget_s=120.0)
    full_name, full_specs = rvs.load_custom_spec_file(FULL_SPEC_PATH, default_budget_s=600.0)
    assert gate_name == "gen12_gmoe_gate"
    assert full_name == "gen12_gmoe_full"
    assert len(gate_specs) == 8
    assert len(full_specs) == 8

    # Disjoint prefixes g12g_* vs g12f_*
    gate_names = [s.run_name for s in gate_specs]
    full_names = [s.run_name for s in full_specs]
    assert all(n.startswith("g12g_") for n in gate_names)
    assert all(n.startswith("g12f_") for n in full_names)
    assert set(gate_names).isdisjoint(set(full_names))

    # Verify Horizon-Law WDs, z-loss safety, Pro6k stack, Gluon arm, and Full --save-fork-frac 0.55.
    assert gate_specs[2].gmoe_routed_scale == pytest.approx(8.0)
    assert gate_specs[2].gmoe_w2_mult == pytest.approx(4.0)
    assert gate_specs[2].gmoe_router_z_loss_coef == pytest.approx(1e-3)
    assert gate_specs[2].gmoe_router_lr == pytest.approx(2e-3)
    assert gate_specs[2].gmoe_expert_wd == pytest.approx(0.0414)
    assert gate_specs[3].gmoe_routed_scale == pytest.approx(16.0)
    assert gate_specs[3].gmoe_w2_mult == pytest.approx(2.1)
    assert gate_specs[4].gmoe_routed_scale == pytest.approx(4.0)
    assert gate_specs[5].gmoe_expert_wd == pytest.approx(0.036)
    assert gate_specs[6].copy_paste_prob == pytest.approx(0.0)
    assert gate_specs[6].occluder_sweep_prob == pytest.approx(0.25)
    assert gate_specs[6].camera_affine_prob == pytest.approx(0.35)
    assert gate_specs[6].aug_downscale_aa is True
    assert gate_specs[7].run_name == "g12g_7_gmoe_a_gluon_dau_hybrid"
    assert gate_specs[7].gmoe_use_gluon_fc2_combine_tma is True
    assert gate_specs[7].weight_decay == pytest.approx(gate_specs[2].weight_decay)
    assert gate_specs[7].gmoe_expert_wd == pytest.approx(gate_specs[2].gmoe_expert_wd)
    assert gate_specs[7].optimizer_kwargs["mlp_wd"] == pytest.approx(gate_specs[2].optimizer_kwargs["mlp_wd"])
    assert gate_specs[7].optimizer_kwargs["aux_conv_wd"] == pytest.approx(gate_specs[2].optimizer_kwargs["aux_conv_wd"])

    assert full_specs[2].gmoe_expert_wd == pytest.approx(0.0255)
    assert full_specs[4].lr == pytest.approx(0.035)
    assert full_specs[4].prog_res_stages == "256:0.08,384:0.22,512:0.70"
    assert full_specs[4].gmoe_expert_wd == pytest.approx(0.0291)
    assert full_specs[5].gmoe_expert_wd == pytest.approx(0.0218)
    assert full_specs[7].run_name == "g12f_7_gmoe_a_gluon_dau_hybrid"
    assert full_specs[7].gmoe_use_gluon_fc2_combine_tma is True
    assert full_specs[7].weight_decay == pytest.approx(full_specs[2].weight_decay)
    assert full_specs[7].gmoe_expert_wd == pytest.approx(full_specs[2].gmoe_expert_wd)
    assert full_specs[7].optimizer_kwargs["mlp_wd"] == pytest.approx(full_specs[2].optimizer_kwargs["mlp_wd"])
    assert full_specs[7].optimizer_kwargs["aux_conv_wd"] == pytest.approx(full_specs[2].optimizer_kwargs["aux_conv_wd"])
    for idx in (2, 3, 4, 5, 6):
        assert "--save-fork-frac" in full_specs[idx].extra_args
        assert "0.55" in full_specs[idx].extra_args
    for idx in (0, 1, 7):
        assert "--save-fork-frac" not in full_specs[idx].extra_args

    # Build every torchrun command & validate LIVE with train_vos parser (0 duplicate flags!).
    parser = tv.build_vos_arg_parser()
    for expected_budget, specs in ((120.0, gate_specs), (600.0, full_specs)):
        for sp in specs:
            assert sp.model_preset in tv.VOS_PRESETS
            assert sp.budget_seconds == pytest.approx(expected_budget)
            assert sp.self_calibrate_budget == pytest.approx(expected_budget)
            assert sp.train_manifest == "/home/catid/second/data/manifests/train_manifest_v9_noleak.json"
            assert "--no-nccl-nvls-enable" in sp.extra_args
            cmd = rvs.build_torchrun_command(
                sp,
                output_dir=REPO_ROOT / ".cache" / "pytest_tmp" / sp.phase,
                train_manifest=sp.train_manifest,
                val_manifest=str(REPO_ROOT / "data" / "manifests" / "val_videos.json"),
            )
            argv = _train_vos_argv_from_torchrun_cmd(cmd)
            dups = _find_duplicate_flags(argv)
            assert dups == [], f"{sp.run_name} has duplicate CLI flags: {dups}"
            parsed = parser.parse_args(argv)
            assert parsed.model_preset == sp.model_preset
            assert parsed.gmoe_routed_scale == sp.gmoe_routed_scale
            assert parsed.gmoe_use_gluon_fc2_combine_tma == sp.gmoe_use_gluon_fc2_combine_tma


# ---------------------------------------------------------------------------
# 3. Tiny Real-VideoGroupedMoE Model Fixture for End-to-End `train_vos()` Tests
# ---------------------------------------------------------------------------


class _TinyGMoEBlock(nn.Module):
    def __init__(self, gmoe: VideoGroupedMoE) -> None:
        super().__init__()
        self.mlp = gmoe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _TinyGMoEVOSModel(BaseVOSModel):
    """Minimal BaseVOSModel hosting 2 real `VideoGroupedMoE` blocks for fast GPU/CPU `train_vos()` E2E tests."""

    def __init__(
        self,
        *,
        d_model: int = 64,
        gmoe_routed_scale: float = 8.0,
        gmoe_w2_mult: float = 4.0,
        gmoe_router_z_loss_coef: float = 0.01,
        gmoe_bias_rate: float = 0.05,
        gmoe_use_gluon_fc2_combine_tma: bool = False,
        **_ignored: Any,
    ) -> None:
        super().__init__()
        self.config = VOSModelConfig(
            family="corr_gdn2_v3",
            d_model=d_model,
            n_layers=2,
            min_matrix_dim=32,
            patch_size=16,
            img_size=64,
            t_len=4,
            gmoe_preset="g12a_1p5b",
            gmoe_routed_scale=float(gmoe_routed_scale),
            gmoe_w2_mult=float(gmoe_w2_mult),
            gmoe_router_z_loss_coef=float(gmoe_router_z_loss_coef),
            gmoe_bias_rate=float(gmoe_bias_rate),
            gmoe_use_gluon_fc2_combine_tma=bool(gmoe_use_gluon_fc2_combine_tma),
        )
        self.stem = nn.Conv2d(4, d_model, kernel_size=16, stride=16)
        self.blocks = nn.ModuleList(
            [
                _TinyGMoEBlock(
                    VideoGroupedMoE(
                        d_model=d_model,
                        groups=2,
                        experts_per_group=8,
                        top_k=2,
                        expert_ffn=16,
                        shared_ffn=32,
                        routed_scale=float(gmoe_routed_scale),
                        w2_mult=float(gmoe_w2_mult),
                        router_z_loss_coef=float(gmoe_router_z_loss_coef),
                        bias_rate=float(gmoe_bias_rate),
                        use_fused_router=False,
                        use_gluon_fc2_combine_tma=bool(gmoe_use_gluon_fc2_combine_tma),
                        layer_idx=i,
                    )
                )
                for i in range(2)
            ]
        )
        self.head = nn.Conv2d(d_model, 1, kernel_size=1)
        self.occ_head = nn.Linear(d_model, 1)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", blk) for i, blk in enumerate(self.blocks)]

    def estimate_fwd_flops(self, *args: Any, **kwargs: Any) -> float:
        return 1e9

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        b, t, _, h, w = frames.shape
        pm = prompt_mask.unsqueeze(1).expand(b, t, 1, h, w).to(dtype=frames.dtype)
        x = torch.cat([frames, pm], dim=2).reshape(b * t, 4, h, w)
        feat = self.stem(x)  # [B*T, D, Hp, Wp]
        hp, wp = feat.shape[-2], feat.shape[-1]
        tok = feat.flatten(2).transpose(1, 2).reshape(b, t * hp * wp, -1)
        for blk in self.blocks:
            tok = blk(tok)
        feat_out = tok.reshape(b * t, hp, wp, -1).permute(0, 3, 1, 2).contiguous()
        logits_s16 = self.head(feat_out)
        logits = nn.functional.interpolate(logits_s16, size=(h, w), mode="bilinear", align_corners=False)
        occ = self.occ_head(tok.reshape(b, t, hp * wp, -1).mean(dim=2)).squeeze(-1)
        return {"mask_logits": logits.view(b, t, 1, h, w), "occ_logits": occ}


# ---------------------------------------------------------------------------
# 4. EMA / SWA / Shadow-Soup / Fork State Shadowing for `route_bias`
# ---------------------------------------------------------------------------


def test_gmoe_route_bias_ema_swa_shadow_soup_and_fork_roundtrip() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _TinyGMoEVOSModel(gmoe_bias_rate=0.05).to(device)
    layers = collect_gmoe_layers(model)
    assert len(layers) == 2

    ema = ShardedPowerModelEMA(
        model,
        sigmas=[0.015, 0.060],
        update_every=1,
        shard_ema=False,
        swa_tail_fracs=[0.50],
        use_triton=False,
    )
    buf_shadow = tv._attach_gmoe_buffer_shadow(ema, layers)
    assert buf_shadow is not None and len(buf_shadow.buffers) == 2

    # Simulate 6 steps of changing route_bias + EMA/SWA updates (SWA triggers at progress >= 0.50 -> steps 4,5,6).
    for step in range(1, 7):
        progress = float(step - 1) / 6.0
        with torch.no_grad():
            for l_i, lyr in enumerate(layers):
                lyr.route_bias.fill_(float(step) * (l_i + 1) * 0.1)
        ema.update(step, progress=progress)
        buf_shadow.sync_step(step)

    live_b0 = layers[0].route_bias.detach().clone()
    live_b1 = layers[1].route_bias.detach().clone()

    # Check EMA swap_in swaps BOTH parameters and route_bias, then restores exact live route_bias.
    expected_ema_b0 = buf_shadow.shadows[0.060][0].detach().clone()
    assert not torch.allclose(live_b0, expected_ema_b0)
    with ema.swap_in(0.060):
        assert torch.allclose(layers[0].route_bias, expected_ema_b0, atol=1e-6)
    assert torch.equal(layers[0].route_bias, live_b0)

    # Check SWA swap_in swaps SWA-averaged route_bias (mean of steps 4, 5, 6 = 0.50 on layer 0).
    assert "swa_50" in ema.active_swa_keys
    with ema.swap_in("swa_50"):
        assert torch.allclose(layers[0].route_bias, torch.full_like(live_b0, 0.5), atol=1e-5)
    assert torch.equal(layers[0].route_bias, live_b0)

    # Check `_swap_in_ema_linear_combination` (in-eval shadow soup) blends route_bias & restores cleanly.
    expected_soup_b0 = 0.4 * buf_shadow.shadows[0.015][0] + 0.6 * buf_shadow.swa_shadows["swa_50"][0]
    with tv._swap_in_ema_linear_combination(ema, [(0.015, 0.4), ("swa_50", 0.6)]):
        assert torch.allclose(layers[0].route_bias, expected_soup_b0, atol=1e-5)
    assert torch.equal(layers[0].route_bias, live_b0)
    assert torch.equal(layers[1].route_bias, live_b1)

    # Check `_ema_fork_state` -> `_load_ema_fork_state` bit-exact roundtrip into fresh model/EMA!
    fork_st = tv._ema_fork_state(ema)
    assert fork_st is not None and "gmoe_buf_shadows" in fork_st and "gmoe_buf_swa_shadows" in fork_st

    model2 = _TinyGMoEVOSModel(gmoe_bias_rate=0.05).to(device)
    layers2 = collect_gmoe_layers(model2)
    ema2 = ShardedPowerModelEMA(
        model2,
        sigmas=[0.015, 0.060],
        update_every=1,
        shard_ema=False,
        swa_tail_fracs=[0.50],
        use_triton=False,
    )
    buf_shadow2 = tv._attach_gmoe_buffer_shadow(ema2, layers2)
    assert buf_shadow2 is not None
    tv._load_ema_fork_state(ema2, fork_st)
    for k in (0.015, 0.060):
        for a, b in zip(buf_shadow.shadows[k], buf_shadow2.shadows[k]):
            assert torch.equal(a, b)
    for a, b in zip(buf_shadow.swa_shadows["swa_50"], buf_shadow2.swa_shadows["swa_50"]):
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# 5. End-to-End `train_vos()` Loop: Z-Loss, Packed AllReduce, Cooldown Freeze,
#    DynMBS `aux_router` Immunity, Telemetry, Fork Resume & `[GMOE-P1-6]` no_sync
# ---------------------------------------------------------------------------


def test_train_vos_gmoe_e2e_zloss_bias_freeze_telemetry_and_fork(tmp_path: Path) -> None:
    """Runs real `train_vos()` on GPU 2 (or CPU fallback) with 2 real `VideoGroupedMoE` layers."""
    fake_preset = "tiny_gmoe_unit_preset"
    built_models: list[_TinyGMoEVOSModel] = []
    router_lrs_seen: list[tuple[int, float, float]] = []

    def _fake_build_vos_model(preset: str, **kw: Any) -> _TinyGMoEVOSModel:
        m = _TinyGMoEVOSModel(**kw)
        built_models.append(m)
        return m

    orig_set_lr_scale = tv.set_lr_scale
    opt_ref: list[Any] = []
    stage1_router_vs_main: list[tuple[float, float]] = []

    def _spy_set_lr_scale(opt: Any, sc: float) -> float:
        if not opt_ref:
            opt_ref.append(opt)
            orig_step = opt.step
            orig_step_async = getattr(opt, "step_async", None)

            def _record_lrs() -> None:
                r_lrs = [float(g["lr"]) for g in opt.param_groups if g.get("group_name") == "aux_router"]
                m_lrs = [float(g["lr"]) for g in opt.param_groups if not g.get("is_aux", False)]
                if r_lrs and m_lrs:
                    stage1_router_vs_main.append((r_lrs[0], m_lrs[0]))

            if callable(orig_step_async):
                # `[GMOE-GB-P2-1]`: wrap ONLY `step_async` when present so CPU `step() -> step_async()()` never double-records!
                def _wrapped_step_async(*a: Any, **kw: Any) -> Any:
                    _record_lrs()
                    return orig_step_async(*a, **kw)

                opt.step_async = _wrapped_step_async  # type: ignore[method-assign]
            else:
                def _wrapped_step(*a: Any, **kw: Any) -> Any:
                    _record_lrs()
                    return orig_step(*a, **kw)

                opt.step = _wrapped_step  # type: ignore[method-assign]
        # Verify real Lane B partitioner + build_aux_param_groups created `aux_router` with router_lr=0.002!
        assert any(g.get("group_name") == "aux_router" for g in opt.param_groups)
        res = orig_set_lr_scale(opt, sc)
        return res

    # Track bias snapshots before & after step 10 (`progress >= 0.90` hard freeze!)
    bias_calls: list[tuple[float, bool]] = []
    orig_update_biases = update_route_biases

    def _spy_update_route_biases(layers: Any, packed: torch.Tensor, bias_rate: float | None = None, freeze: bool = False) -> None:
        bias_calls.append((float(bias_rate or 0.0), bool(freeze)))
        orig_update_biases(layers, packed, bias_rate=bias_rate, freeze=freeze)

    out_dir = tmp_path / "gmoe_e2e"
    argv = [
        "--run-name", "g12_e2e_run",
        "--output-dir", str(out_dir),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "64",
        "--synthetic-w", "64",
        "--model-preset", fake_preset,
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--aux-lr", "1e-3",
        "--lr-schedule", "wsd",
        "--wsd-decay-frac", "0.4",
        "--min-lr-ratio", "0.0",
        "--steps", "10",
        "--warmup-steps", "2",
        "--log-every", "1",
        "--micro-batch-size", "2",
        "--grad-accum", "1",
        "--prog-res-stages", "64:0.50,64:0.50",
        "--prog-res-lr-mults", "1.15,1.00",
        "--ema-mode", "power",
        "--ema-power-sigmas", "0.015,0.060",
        "--swa-tail-fracs", "0.30",
        "--no-sharded-ema",
        "--no-compile",
        "--skip-final-eval",
        "--save-fork-frac", "0.50",
        "--gmoe-routed-scale", "8.0",
        "--gmoe-w2-mult", "4.0",
        "--gmoe-router-z-loss-coef", "0.02",
        "--gmoe-router-lr", "0.002",
        "--gmoe-expert-wd", "0.0255",
        "--gmoe-bias-rate", "0.05",
        "--no-gmoe-use-gluon-fc2-combine-tma",
    ]
    patched_presets = dict(VOS_PRESETS)
    patched_presets[fake_preset] = None  # type: ignore[assignment]

    with (
        mock.patch.dict(tv.VOS_PRESETS, patched_presets, clear=False),
        mock.patch.object(tv, "build_vos_model", side_effect=_fake_build_vos_model),
        mock.patch.object(tv, "set_lr_scale", side_effect=_spy_set_lr_scale),
        mock.patch("second_opt.vos.gmoe.update_route_biases", side_effect=_spy_update_route_biases),
    ):
        args = tv.build_vos_arg_parser().parse_args(argv)
        tv.train_vos(args)

    summary = json.loads((out_dir / "g12_e2e_run" / "summary.json").read_text(encoding="utf-8"))

    # 1. Verify summary config & telemetry
    tc = summary["training_config"]
    assert tc["has_gmoe"] is True
    assert tc["gmoe_num_layers"] == 2
    assert tc["gmoe_routed_scale"] == pytest.approx(8.0)
    assert tc["gmoe_w2_mult"] == pytest.approx(4.0)
    assert tc["gmoe_router_z_loss_coef"] == pytest.approx(0.02)
    assert tc["gmoe_router_lr"] == pytest.approx(0.002)
    assert tc["gmoe_expert_wd"] == pytest.approx(0.0255)
    assert tc["gmoe_bias_rate"] == pytest.approx(0.05)
    assert tc["gmoe_use_gluon_fc2_combine_tma"] is False

    g_tel = summary["results"]["gmoe_telemetry"]
    for req_k in ("gmoe_pmax", "gmoe_entropy", "gmoe_maxvio", "gmoe_dead_pct", "gmoe_bmax", "gmoe_zloss"):
        assert req_k in g_tel, f"Missing {req_k} in summary results.gmoe_telemetry"
    assert g_tel["gmoe_zloss"] > 0.0
    assert g_tel["gmoe_bmax"] > 0.0

    # 2. Verify metrics.jsonl logs GMoE telemetry
    metrics_lines = [
        json.loads(line)
        for line in (out_dir / "g12_e2e_run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_events = [r for r in metrics_lines if r.get("event") == "train"]
    assert len(train_events) == 10
    assert all("gmoe_zloss" in r and "gmoe_pmax" in r and "gmoe_bmax" in r for r in train_events)

    # 3. Verify cooldown-coupled bias_rate (u(t) = 0.05 * scale(t)) AND hard freeze at step 10 (progress = 9/10 = 0.90)!
    assert len(bias_calls) == 10
    assert bias_calls[1][1] is False and bias_calls[1][0] > 0.0  # active during warmup/plateau
    assert bias_calls[8][0] < bias_calls[2][0]  # decays with WSD cosine tail
    assert bias_calls[9][1] is True  # progress == 0.90 -> hard freeze!

    # 3b. Verify `aux_router` LR stayed immune to Stage-1 DynMBS `cur_stage_lr_mult = 1.15`!
    # At step 3 (index 2, plateau scale=1.0, Stage 1 mult=1.15): main lr = 1e-3 * 1.15, router lr = 2e-3 * 1.0!
    assert len(stage1_router_vs_main) == 10
    r_lr_s1, m_lr_s1 = stage1_router_vs_main[2]
    assert m_lr_s1 == pytest.approx(1e-3 * 1.15, rel=1e-5)
    assert r_lr_s1 == pytest.approx(2e-3 * 1.00, rel=1e-5)
    # At step 6 (index 5, plateau scale=1.0, Stage 2 mult=1.00): main lr = 1e-3, router lr = 2e-3!
    r_lr_s2, m_lr_s2 = stage1_router_vs_main[5]
    assert m_lr_s2 == pytest.approx(1e-3, rel=1e-5)
    assert r_lr_s2 == pytest.approx(2e-3, rel=1e-5)

    # 4. Verify fork saved at 0.50 includes `gmoe_buf_shadows` and resumes cleanly!
    fork_dir = out_dir / "g12_e2e_run" / "fork_step5"
    assert fork_dir.is_dir()
    rank0_state = torch.load(fork_dir / "rank0.pt", map_location="cpu", weights_only=False)
    assert "gmoe_buf_shadows" in rank0_state["ema"]
    assert "gmoe_buf_swa_shadows" in rank0_state["ema"]

    resume_argv = [
        "--run-name", "g12_e2e_resume",
        "--output-dir", str(out_dir),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "64",
        "--synthetic-w", "64",
        "--model-preset", fake_preset,
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--aux-lr", "1e-3",
        "--lr-schedule", "wsd",
        "--wsd-decay-frac", "0.4",
        "--min-lr-ratio", "0.0",
        "--steps", "10",
        "--warmup-steps", "2",
        "--log-every", "1",
        "--micro-batch-size", "2",
        "--prog-res-stages", "64:0.50,64:0.50",
        "--prog-res-lr-mults", "1.15,1.00",
        "--ema-mode", "power",
        "--ema-power-sigmas", "0.015,0.060",
        "--swa-tail-fracs", "0.30",
        "--no-sharded-ema",
        "--no-compile",
        "--skip-final-eval",
        "--resume-from-fork", str(fork_dir),
        "--gmoe-routed-scale", "8.0",
        "--gmoe-w2-mult", "4.0",
        "--gmoe-router-z-loss-coef", "0.02",
        "--gmoe-router-lr", "0.002",
        "--gmoe-expert-wd", "0.0255",
        "--gmoe-bias-rate", "0.05",
        "--no-gmoe-use-gluon-fc2-combine-tma",
    ]
    with (
        mock.patch.dict(tv.VOS_PRESETS, patched_presets, clear=False),
        mock.patch.object(tv, "build_vos_model", side_effect=_fake_build_vos_model),
    ):
        r_args = tv.build_vos_arg_parser().parse_args(resume_argv)
        tv.train_vos(r_args)
    r_summary = json.loads((out_dir / "g12_e2e_resume" / "summary.json").read_text(encoding="utf-8"))
    assert r_summary["results"]["completed_steps"] == 10
    assert r_summary["results"]["gmoe_telemetry"]["gmoe_zloss"] > 0.0
    # Verify exact fork-resume continuity on step 6 (first post-fork step matches original run!).
    r_metrics = [
        json.loads(line)
        for line in (out_dir / "g12_e2e_resume" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    r_step6 = next(r for r in r_metrics if r.get("event") == "train" and r.get("step") == 6)
    orig_step6 = next(r for r in train_events if r.get("step") == 6)
    assert r_step6["train_loss"] == pytest.approx(orig_step6["train_loss"], abs=1e-4)
    assert r_step6["gmoe_zloss"] == pytest.approx(orig_step6["gmoe_zloss"], abs=1e-5)
    assert r_step6["gmoe_bmax"] == pytest.approx(orig_step6["gmoe_bmax"], abs=1e-6)


def test_gmoe_packed_allreduce_grad_accum_no_sync_and_nan_zerofill(tmp_path: Path) -> None:
    """Verifies `[GMOE-P1-6]` forward+backward BOTH inside `model.no_sync()`, single packed `[L,G,N']`
    int64 `dist.all_reduce(SUM, async_op=True)` per step, and zero-sync GPU zero-fill on skipped steps!
    """
    fake_preset = "tiny_gmoe_nosync_preset"
    events: list[tuple[str, bool]] = []
    ar_calls: list[tuple[tuple[int, ...], torch.dtype, Any, bool]] = []

    class _FakeDDP(nn.Module):
        def __init__(self, module: nn.Module, **kw: Any) -> None:
            super().__init__()
            self.module = module
            self.broadcast_buffers = False
            self._has_rebuilt_buckets = True
            self._in_no_sync = False

        @contextlib.contextmanager
        def no_sync(self) -> Any:
            prev = self._in_no_sync
            self._in_no_sync = True
            try:
                yield
            finally:
                self._in_no_sync = prev

        def forward(self, *a: Any, **kw: Any) -> Any:
            events.append(("fwd", self._in_no_sync))
            out = self.module(*a, **kw)
            in_ns = self._in_no_sync
            out["mask_logits"].register_hook(lambda g: (events.append(("bwd", in_ns)), g)[1])
            return out

    class _FakeWork:
        def __init__(self) -> None:
            self.waited = False

        def wait(self) -> None:
            self.waited = True

    fake_works: list[_FakeWork] = []

    def _spy_all_reduce(tensor: torch.Tensor, op: Any = None, async_op: bool = False, **kw: Any) -> Any:
        if tensor.dtype == torch.int64 and tensor.ndim == 1 and tensor.numel() == 33:
            ar_calls.append((tuple(tensor.shape), tensor.dtype, op, bool(async_op)))
            # Simulate partial-rank NaN (`bad_ranks = 1` from a peer rank) on step 2 (`[G12-P2-2]`)!
            if len(ar_calls) == 2:
                tensor[-1] += 1
            w = _FakeWork()
            fake_works.append(w)
            return w if async_op else None
        return None

    fake_ctx = tv.DistContext(
        rank=0,
        local_rank=0,
        world_size=2,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        is_distributed=True,
    )
    out_dir = tmp_path / "gmoe_nosync"
    argv = [
        "--run-name", "g12_nosync_ga2",
        "--output-dir", str(out_dir),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "64",
        "--synthetic-w", "64",
        "--model-preset", fake_preset,
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--aux-lr", "1e-3",
        "--steps", "2",
        "--warmup-steps", "1",
        "--log-every", "1",
        "--micro-batch-size", "1",
        "--grad-accum", "2",
        "--no-shard-optimizer",
        "--no-bf16-allreduce",
        "--no-compile",
        "--skip-final-eval",
        "--gmoe-router-z-loss-coef", "0.01",
        "--gmoe-bias-rate", "0.05",
    ]
    patched_presets = dict(VOS_PRESETS)
    patched_presets[fake_preset] = None  # type: ignore[assignment]

    built_nosync_models: list[_TinyGMoEVOSModel] = []
    bias_snapshots: list[list[torch.Tensor]] = []
    orig_upd_b = update_route_biases

    def _spy_upd_b(layers: Any, packed: torch.Tensor, bias_rate: float | None = None, freeze: bool = False) -> None:
        orig_upd_b(layers, packed, bias_rate=bias_rate, freeze=freeze)
        bias_snapshots.append([l.route_bias.detach().clone() for l in layers])

    def _build_nosync(*a: Any, **kw: Any) -> _TinyGMoEVOSModel:
        m = _TinyGMoEVOSModel(**kw)
        built_nosync_models.append(m)
        return m

    with (
        mock.patch.dict(tv.VOS_PRESETS, patched_presets, clear=False),
        mock.patch.object(tv, "setup_distributed", return_value=fake_ctx),
        mock.patch.object(tv, "cleanup_distributed", return_value=None),
        mock.patch.object(tv, "broadcast_model_state", return_value=None),
        mock.patch.object(tv, "_pin_rank_cpu_affinity", return_value=[]),
        mock.patch.object(tv, "DDP", _FakeDDP),
        mock.patch.object(tv, "build_vos_model", side_effect=_build_nosync),
        mock.patch.object(dist, "is_initialized", return_value=True),
        mock.patch.object(dist, "all_reduce", side_effect=_spy_all_reduce),
        mock.patch.object(dist, "barrier", return_value=None),
        mock.patch("second_opt.vos.gmoe.update_route_biases", side_effect=_spy_upd_b),
    ):
        args = tv.build_vos_arg_parser().parse_args(argv)
        tv.train_vos(args)

    # `[GMOE-P1-6]`: 2 steps x 2 microbatches -> micro_step 0 has BOTH fwd & bwd inside no_sync=True;
    # micro_step 1 has BOTH fwd & bwd inside no_sync=False!
    assert events == [
        ("fwd", True), ("bwd", True), ("fwd", False), ("bwd", False),
        ("fwd", True), ("bwd", True), ("fwd", False), ("bwd", False),
    ]
    # `[G12-P2-2]`: Exactly ONE packed `[L*G*N' + 1 = 33]` int64 async `all_reduce(SUM)` per step, always waited!
    assert len(ar_calls) == 2
    for shape, dtype, op, async_op in ar_calls:
        assert shape == (33,)
        assert dtype == torch.int64
        assert op == dist.ReduceOp.SUM
        assert async_op is True
    assert all(w.waited for w in fake_works)
    # On step 2, simulated peer rank contributed `bad_ranks = 1` -> counts zeroed on-device -> 0.0 route_bias delta!
    assert len(bias_snapshots) == 2
    assert any(b.abs().max().item() > 0.0 for b in bias_snapshots[0])
    for b1, b2 in zip(bias_snapshots[0], bias_snapshots[1]):
        assert torch.equal(b1, b2)


def test_checkpoint_exports_winning_shadow_soup_weights_and_route_bias(tmp_path: Path) -> None:
    """`[G12-P1-2]` Regression: when `in_eval_shadow_soup` beats every individual EMA/SWA,
    `checkpoint.pt['ema_state_dict']` MUST export the winning soup's blended weights AND `route_bias`!
    """
    fake_preset = "tiny_gmoe_soup_ckpt_preset"
    built: list[_TinyGMoEVOSModel] = []
    out_dir = tmp_path / "soup_ckpt"

    def _fake_build(*a: Any, **kw: Any) -> _TinyGMoEVOSModel:
        m = _TinyGMoEVOSModel(**kw)
        built.append(m)
        return m

    # Return controlled J_and_F scores so `edm2_interp_55_45` (55% sigma=0.015 + 45% sigma=0.060) wins!
    eval_calls = {"n": 0}
    recorded_b0: list[torch.Tensor] = []
    recorded_w0: list[torch.Tensor] = []

    def _fake_eval(model: Any, *a: Any, **kw: Any) -> dict[str, Any]:
        eval_calls["n"] += 1
        raw_m = tv.unwrap_vos_model(model)
        recorded_b0.append(raw_m.blocks[0].mlp.route_bias.detach().cpu().clone())
        recorded_w0.append(raw_m.blocks[0].mlp.proj.weight.detach().cpu().clone())
        # Call 1 = raw (0.50), Call 2 = sigma=0.05 (0.60), Call 3 = sigma=0.20 (0.58),
        # Call 4 = edm2_interp_55_45 (0.75 -> WINNER!), Call 5 = edm2_sharpened_125_m25 (0.55).
        scores = {1: 0.50, 2: 0.60, 3: 0.58, 4: 0.75, 5: 0.55}
        jf = scores.get(eval_calls["n"], 0.52)
        return {
            "J": jf,
            "F": jf,
            "J_and_F": jf,
            "val_loss": 1.0 - jf,
            "occ_acc": 0.9,
            "occ_f1": 0.9,
            "num_clips": 2,
            "num_frames": 8,
            "per_dataset": {},
        }

    argv = [
        "--run-name", "g12_soup_ckpt_run",
        "--output-dir", str(out_dir),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "64",
        "--synthetic-w", "64",
        "--model-preset", fake_preset,
        "--optimizer", "adamw",
        "--lr", "5e-3",
        "--aux-lr", "5e-3",
        "--steps", "6",
        "--warmup-steps", "1",
        "--log-every", "6",
        "--micro-batch-size", "2",
        "--ema-mode", "power",
        "--ema-power-sigmas", "0.05,0.20",
        "--ema-update-every", "1",
        "--no-sharded-ema",
        "--in-eval-shadow-soup",
        "--save-checkpoint",
        "--no-compile",
        "--gmoe-router-z-loss-coef", "0.01",
        "--gmoe-bias-rate", "0.20",
    ]
    patched_presets = dict(VOS_PRESETS)
    patched_presets[fake_preset] = None  # type: ignore[assignment]

    with (
        mock.patch.dict(tv.VOS_PRESETS, patched_presets, clear=False),
        mock.patch.object(tv, "build_vos_model", side_effect=_fake_build),
        mock.patch.object(tv, "evaluate_vos_validation", side_effect=_fake_eval),
    ):
        args = tv.build_vos_arg_parser().parse_args(argv)
        tv.train_vos(args)

    ckpt_path = out_dir / "g12_soup_ckpt_run" / "checkpoint.pt"
    assert ckpt_path.is_file()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["best_ema_decay"] == "edm2_interp_55_45"
    assert ckpt["best_ema_individual_decay"] == pytest.approx(0.05)
    assert ckpt["shadow_soup_best_recipe"] == [[0.05, 0.55], [0.2, 0.45]]

    # Call 2 = sigma 0.05, Call 3 = sigma 0.20, Call 4 = winning 55/45 soup (both weights & route_bias!).
    b_sig0, b_sig1 = recorded_b0[1], recorded_b0[2]
    w_sig0, w_sig1 = recorded_w0[1], recorded_w0[2]
    expected_soup_b0 = 0.55 * b_sig0 + 0.45 * b_sig1
    expected_soup_w0 = 0.55 * w_sig0 + 0.45 * w_sig1
    exported_b0 = ckpt["ema_state_dict"]["blocks.0.mlp.route_bias"]
    exported_w0 = ckpt["ema_state_dict"]["blocks.0.mlp.proj.weight"]
    raw_b0 = ckpt["model_state_dict"]["blocks.0.mlp.route_bias"]
    raw_w0 = ckpt["model_state_dict"]["blocks.0.mlp.proj.weight"]
    assert not torch.allclose(b_sig0, b_sig1, atol=1e-5)
    assert not torch.allclose(w_sig0, w_sig1, atol=1e-5)
    assert torch.allclose(exported_b0, expected_soup_b0, atol=1e-5)
    assert torch.allclose(exported_w0, expected_soup_w0, atol=1e-5)
    assert not torch.allclose(exported_b0, b_sig0, atol=1e-5)
    assert not torch.allclose(exported_w0, w_sig0, atol=1e-5)
    assert torch.allclose(raw_b0, recorded_b0[0], atol=1e-6)
    assert torch.allclose(raw_w0, recorded_w0[0], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for zero-sync GPU audit")
def test_gmoe_step_helpers_zero_cuda_host_syncs_and_nan_zerofill() -> None:
    """Strictly asserts 0 CUDA host syncs (`set_sync_debug_mode('error')`) on non-flush GMoE step helpers."""
    device = torch.device("cuda")
    model = _TinyGMoEVOSModel(gmoe_bias_rate=0.05).to(device)
    layers = collect_gmoe_layers(model)
    packed = alloc_gmoe_packed_counts(layers, device=device)
    ema = ShardedPowerModelEMA(model, sigmas=[0.015, 0.060], update_every=1, shard_ema=False, use_triton=False)
    buf_shadow = tv._attach_gmoe_buffer_shadow(ema, layers)
    assert buf_shadow is not None

    x = torch.randn(1, 4, 3, 64, 64, device=device, dtype=torch.bfloat16)
    pm = (torch.rand(1, 1, 64, 64, device=device) > 0.5).to(torch.bfloat16)
    # Warmup once before enabling strict sync debug mode
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(x, pm)
    zero_gmoe_step_counts(layers, packed)
    torch.cuda.synchronize()

    bias_before = [l.route_bias.detach().clone() for l in layers]
    loss_nan = torch.tensor(float("nan"), device=device, dtype=torch.float32)

    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        zero_gmoe_step_counts(layers, packed)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x, pm)
        accumulate_gmoe_packed_counts(layers, packed)
        # GPU-only non-finite mask zero-fill (0 syncs!)
        ok_mask = torch.isfinite(loss_nan.reshape(()))
        packed.mul_(ok_mask.to(dtype=packed.dtype))
        update_route_biases(layers, packed, bias_rate=0.05, freeze=False)
        buf_shadow.sync_step(1)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    # Because loss_nan was non-finite, packed counts were zero-filled -> exact 0 change in route_bias!
    for lyr, b0 in zip(layers, bias_before):
        assert torch.equal(lyr.route_bias, b0)
