"""Unit tests for Gen 13 `sm_103` lossless `loss_corr` 5-pack wiring & study runner integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_vos_study import build_torchrun_command, is_valid_completed_run, load_custom_spec_file
from second_opt.vos.models import build_vos_model
from second_opt.vos.sm103_speedups import (
    apply_sm103_loss_corr_pack,
    unpatch_sm103_loss_corr_pack,
)
from second_opt.vos.train_vos import build_vos_arg_parser


def test_sm103_pack_patch_unpatch_idempotent_cpu() -> None:
    model = build_vos_model("debug_corr4d_v3")
    keys_before = list(model.state_dict().keys())

    rep1 = apply_sm103_loss_corr_pack(model)
    assert rep1["convnext_pw_mlp_resid"] is True
    assert rep1["hyena_toeplitz"] is True
    assert rep1["acv_q2"] is True
    assert list(model.state_dict().keys()) == keys_before

    # Second call must be cleanly idempotent
    rep2 = apply_sm103_loss_corr_pack(model)
    assert rep2["stem_dw3x3_gn"]["patched"] == 0
    assert rep2["convnext_pw_mlp_resid"] is False
    assert rep2["hyena_toeplitz"] is False
    assert rep2["acv_q2"] is False

    # Full unpatch restores clean state
    unrep = unpatch_sm103_loss_corr_pack(model)
    assert unrep["acv_q2"] is True
    assert unrep["hyena_toeplitz"] is True
    assert unrep["convnext_pw_mlp_resid"] is True
    assert list(model.state_dict().keys()) == keys_before


def test_train_vos_cli_sm103_flag() -> None:
    p = build_vos_arg_parser()
    args_default = p.parse_args(["--run-name", "t"])
    assert args_default.sm103_loss_corr_pack is False
    args_on = p.parse_args(["--run-name", "t", "--sm103-loss-corr-pack"])
    assert args_on.sm103_loss_corr_pack is True
    args_off = p.parse_args(["--run-name", "t", "--no-sm103-loss-corr-pack"])
    assert args_off.sm103_loss_corr_pack is False


def test_study_runner_sm103_flag_and_default_lr_override(tmp_path: Path) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "generation": "test_sm103",
                "budget_seconds": 120.0,
                "defaults": {
                    "lr": 0.0255,
                    "sm103_loss_corr_pack": True,
                },
                "runs": [
                    {
                        "run_name": "r_on",
                        "model_preset": "debug_corr4d_v3",
                        "optimizer": "hyb_norokls_normuon_v3",
                    },
                    {
                        "run_name": "r_off",
                        "model_preset": "debug_corr4d_v3",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "sm103_loss_corr_pack": False,
                        "lr": 0.018,
                    },
                ],
            }
        )
    )
    _, specs = load_custom_spec_file(spec_path, 120.0)
    assert len(specs) == 2
    assert abs(specs[0].lr - 0.0255) < 1e-9
    assert specs[0].sm103_loss_corr_pack is True
    assert abs(specs[1].lr - 0.018) < 1e-9
    assert specs[1].sm103_loss_corr_pack is False

    cmd_on = build_torchrun_command(
        specs[0],
        output_dir=tmp_path,
        train_manifest=str(tmp_path / "train.json"),
        val_manifest=str(tmp_path / "val.json"),
        nproc=8,
        master_port=29599,
    )
    assert "--sm103-loss-corr-pack" in cmd_on
    cmd_off = build_torchrun_command(
        specs[1],
        output_dir=tmp_path,
        train_manifest=str(tmp_path / "train.json"),
        val_manifest=str(tmp_path / "val.json"),
        nproc=8,
        master_port=29599,
    )
    assert "--no-sm103-loss-corr-pack" in cmd_off

    # Verify resume guard distinguishes sm103_loss_corr_pack mismatch
    run_dir = tmp_path / "r_on"
    run_dir.mkdir()
    summary = {
        "run_name": "r_on",
        "model_preset": "debug_corr4d_v3",
        "optimizer": "hyb_norokls_normuon_v3",
        "seed": 42,
        "dataset": {"train_manifest_sha256": "abc", "val_manifest_sha256": "def"},
        "results": {"completed_steps": 10, "final_val_jf": 0.5},
        "training_config": {
            "lr": 0.0255,
            "weight_decay": specs[0].weight_decay,
            "sm103_loss_corr_pack": False,
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary))
    ok, _ = is_valid_completed_run(
        run_dir,
        expected_spec=specs[0],
        expected_train_sha="abc",
        expected_val_sha="def",
    )
    assert ok is False
