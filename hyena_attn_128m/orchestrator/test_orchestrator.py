"""Unit and regression tests for /home/catid/distill_vos/orchestrator/."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_DISTILL_ROOT = Path("/home/catid/distill_vos")
if str(_DISTILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_DISTILL_ROOT))

from orchestrator.env_distill import (
    CLUSTER_DISTILL_YAML,
    assert_home_path,
    atomic_write_json,
    build_distill_env,
    load_distill_config,
    pick_safe_cuda_home,
    resolve_slot,
)
from orchestrator.launch_distill import (
    _execute_single_launch,
    build_distill_runner_command,
    build_parser,
    parse_dot_overrides,
    validate_wave_fairness,
)
from orchestrator.report_distill import generate_distill_report
from orchestrator.status_distill import render_distill_status, summarize_distill_run


def test_home_path_and_cuda_guards() -> None:
    for bad in ("/tmp", "/tmp/foo", "/var/tmp/bar", "/scratch/baz"):
        with pytest.raises(ValueError, match="Forbidden storage path"):
            assert_home_path(bad)
    assert assert_home_path("/home/catid/distill_vos_env/tmp") == "/home/catid/distill_vos_env/tmp"
    with pytest.raises(ValueError, match="CUDA 13.5 is forbidden"):
        pick_safe_cuda_home("/usr/local/cuda-13.5")
    assert pick_safe_cuda_home("/usr/local/cuda-13.4") == "/usr/local/cuda-13.4"


def test_cluster_inventory_zero_confounder_slots() -> None:
    cfg = load_distill_config(CLUSTER_DISTILL_YAML)
    hosts = cfg["hosts"]
    assert set(hosts.keys()) == {"foureyes", "ripper", "work", "loki", "acorn", "cashew"}
    for rh in ("foureyes", "ripper", "work", "loki", "acorn", "cashew"):
        assert hosts[rh]["cuda_home"] == "/usr/local/cuda-13.4"
    assert hosts["cashew"]["hf_sync_mode"] == "lan_from"
    assert hosts["cashew"]["hf_sync_source_host"] == "acorn"

    canon_2g = [resolve_slot(cfg, s) for s, sc in cfg["slots"].items() if sc.get("canonical_2g")]
    assert len(canon_2g) == 8
    by_tier: dict[str, list[str]] = {}
    for s in canon_2g:
        assert len(s["gpu_ids"]) == 2
        by_tier.setdefault(s["tier"], []).append(s["slot"])
    assert len(by_tier["maxq_2g"]) == 5
    assert len(by_tier["server_2g"]) == 2
    assert len(by_tier["ws_2g"]) == 1

    # Dual-slot hosts must have disjoint GPUs and distinct MASTER_PORTs
    for h in ("foureyes", "ripper"):
        sa = resolve_slot(cfg, f"{h}_a")
        sb = resolve_slot(cfg, f"{h}_b")
        assert set(sa["gpu_ids"]).isdisjoint(sb["gpu_ids"])
        assert sa["master_port"] != sb["master_port"]


def test_runner_command_uses_static_rdzv_and_home_only_env() -> None:
    cfg = load_distill_config(CLUSTER_DISTILL_YAML)
    sb = resolve_slot(cfg, "foureyes_b")
    cmd, env, run_dir, log_path, overlay, slot_meta = build_distill_runner_command(
        run_id="sweep_hhaa_30m",
        slot_name=sb["slot"],
        tier=sb["tier"],
        host_name=sb["host"],
        gpu_ids=sb["gpu_ids"],
        master_port=sb["master_port"],
        defaults=cfg["defaults"],
        host_cfg=sb["host_cfg"],
        config_rel_or_abs="configs/vid_hhaa_2d1d_pyr_128m.yaml",
        arch="vid_hhaa_2d1d_pyr_128m",
        teacher_model="facebook/sam2.1-hiera-large",
        time_budget_sec=1800,
        stage1_frac=0.25,
        group="arch_sweep_30m",
        config_overrides=parse_dot_overrides(["optim.ema.mode=karras", "train.batch_size=4"]),
    )
    assert "--standalone" not in cmd
    assert "--rdzv_backend=static" in cmd
    assert f"--master_port={sb['master_port']}" in cmd
    assert "--time-budget-sec 1800" in cmd
    assert "--stage1-frac 0.25" in cmd
    assert "--final-full-eval" in cmd
    assert "slot_meta.json" in cmd
    assert "effective_config.yaml" in cmd
    assert overlay is not None and overlay["optim"]["ema"]["mode"] == "karras"
    assert slot_meta["tier"] == "maxq_2g" and slot_meta["gpus"] == [2, 3]
    for k in ("TMPDIR", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        assert env[k].startswith("/home/catid/distill_vos_env/")
    assert env["CUDA_CACHE_PATH"] == "/home/catid/multidim_env/cache/nv_compute"
    assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert env["MASTER_PORT"] == str(sb["master_port"])
    assert env["HF_HUB_OFFLINE"] == "1"
    assert "export HF_HUB_OFFLINE=1" in cmd

    # Verify acorn/cashew NCCL overrides
    sc = resolve_slot(cfg, "cashew_a")
    _, c_env, *_ = build_distill_runner_command(
        run_id="cashew_test",
        slot_name=sc["slot"],
        tier=sc["tier"],
        host_name=sc["host"],
        gpu_ids=sc["gpu_ids"],
        master_port=sc["master_port"],
        defaults=cfg["defaults"],
        host_cfg=sc["host_cfg"],
        time_budget_sec=600,
    )
    assert c_env["NCCL_IB_DISABLE"] == "1"
    assert c_env["NCCL_SOCKET_IFNAME"] == "bond-data"


def test_wave_fairness_and_collision_guards() -> None:
    cfg = load_distill_config(CLUSTER_DISTILL_YAML)
    good_wave = [
        {"run_id": f"r{i}", "slot": s, "group": "maxq_arch_30m", "time_budget_sec": 1800}
        for i, s in enumerate(["foureyes_a", "foureyes_b", "ripper_a", "ripper_b", "loki_a"])
    ]
    res = validate_wave_fairness(cfg, good_wave)
    assert len(res) == 5

    # Mixed tier inside the SAME group must fail by default
    mixed_wave = [
        {"run_id": "m1", "slot": "loki_a", "group": "same_grp"},
        {"run_id": "m2", "slot": "acorn_a", "group": "same_grp"},
    ]
    with pytest.raises(ValueError, match="Hardware-tier fairness violation"):
        validate_wave_fairness(cfg, mixed_wave)
    assert len(validate_wave_fairness(cfg, mixed_wave, allow_mixed_tier=True)) == 2

    # Separate groups across tiers are allowed
    sep_groups = [
        {"run_id": "m1", "slot": "loki_a", "group": "grp_maxq"},
        {"run_id": "m2", "slot": "acorn_a", "group": "grp_server"},
    ]
    assert len(validate_wave_fairness(cfg, sep_groups)) == 2

    # Overlapping GPUs on same host must fail
    gpu_overlap = [
        {"run_id": "o1", "slot": "foureyes_a", "group": "g1"},
        {"run_id": "o2", "slot": "foureyes_4g", "group": "g2"},
    ]
    with pytest.raises(ValueError, match="GPU collision"):
        validate_wave_fairness(cfg, gpu_overlap)

    # Duplicate MASTER_PORT on same host must fail
    port_overlap = [
        {"run_id": "p1", "slot": "foureyes_a", "master_port": 29510, "group": "g1"},
        {"run_id": "p2", "slot": "foureyes_b", "master_port": 29510, "group": "g1"},
    ]
    with pytest.raises(ValueError, match="MASTER_PORT collision"):
        validate_wave_fairness(cfg, port_overlap)


def test_status_and_report_rendering(tmp_path: Path) -> None:
    cfg = load_distill_config(CLUSTER_DISTILL_YAML)
    run_info = {
        "run_id": "arch1_30m",
        "slot_meta": {"slot": "foureyes_a", "tier": "maxq_2g", "group": "sweep1", "gpus": [0, 1], "time_budget_sec": 1800},
        "last_train": {"step": 520, "elapsed_train_sec": 1800.4, "total_wall_sec": 1872.0, "loss": 0.42, "it_s": 0.29, "peak_vram_gb": 54.2, "nan_skips": 0},
        "last_val": {
            "step": 520,
            "elapsed_train_sec": 1800.0,
            "JF_mean": 0.785,
            "best_ema": "karras_g16",
            "ema_results": {"raw": {"JF_mean": 0.761}, "karras_g16": {"JF_mean": 0.785, "flicker_abs_err": 0.061}},
        },
        "val_history": [
            {"step": 250, "elapsed_train_sec": 900.0, "JF_mean": 0.742, "best_ema": "karras_g16"},
            {"step": 520, "elapsed_train_sec": 1800.0, "JF_mean": 0.785, "best_ema": "karras_g16"},
        ],
        "summary": {
            "arch": "vid_hhaa_2d1d_pyr_128m",
            "best_davis17_jf": 0.785,
            "best_ema": "karras_g16",
            "train_elapsed_sec": 1800.4,
            "total_wall_sec": 1872.0,
            "time_budget_sec": 1800,
            "nan_skips": 0,
            "ema_evals": {"raw": 0.761, "karras_g16": 0.785},
            "final_evals": {
                "davis17": {"JF_mean": 0.785, "flicker_abs_err": 0.061},
                "mose_dev": {"JF_mean": 0.632},
                "ytvos19_dev": {"JF_mean": 0.799},
                "autolabel": {"JF_mean": 0.841},
                "autolabel_v2": {"JF_mean": 0.850},
            },
        },
        "exit_code": 0,
        "has_last_ckpt": True,
        "has_best_ckpt": True,
    }
    s = summarize_distill_run("foureyes", run_info, set())
    assert s["status"] == "done"
    assert s["best_jf"] == pytest.approx(0.785)
    assert s["best_ema"] == "karras_g16"
    assert not s["flags"]

    host_reports = [
        {
            "host": "foureyes",
            "reachable": True,
            "home_free_gb": 210.0,
            "gpus": [
                {"index": i, "util_pct": 0, "mem_used_mb": 0, "mem_total_mb": 97887, "temp_c": 40}
                for i in range(4)
            ],
            "gpu_apps": {},
            "tmux": [],
            "runs": [run_info],
            "now_ts": 10000.0,
        }
    ]
    st_txt = render_distill_status(cfg, host_reports)
    assert "foureyes_a" in st_txt and "foureyes_b" in st_txt and "arch1_30m" in st_txt

    md = generate_distill_report(
        cfg,
        {"arch1_30m": s},
        teacher_info={"davis17_jf": 0.892},
        reachable_hosts=["foureyes"],
    )
    assert "Group `sweep1` — Hardware Tier `maxq_2g`" in md
    assert "78.50%" in md and "88.0%" in md and "84.10%" in md and "78.14%" in md  # 5-ds mean = 78.14%
    assert "karras_g16" in md

    # Verify atomic write strictly under /home (create inside /home/catid/distill_vos_env/tmp)
    probe_json = Path("/home/catid/distill_vos_env/tmp/_pytest_atomic_check.json")
    atomic_write_json(probe_json, {"ok": True, "path": Path("/home/catid/distill_vos")})
    assert probe_json.is_file()
    probe_json.unlink()


def test_multi_teacher_cli_flags_and_dry_run() -> None:
    parser = build_parser()
    st_args = parser.parse_args(["sync-teacher", "--teacher-repo", "facebook/dinov2-with-registers-large", "--dry-run"])
    assert st_args.repo_id == "facebook/dinov2-with-registers-large"
    st_args2 = parser.parse_args(["sync-teacher", "--repo-id", "facebook/sam2.1-hiera-large", "--dry-run"])
    assert st_args2.repo_id == "facebook/sam2.1-hiera-large"

    v_args = parser.parse_args(
        [
            "verify",
            "--teacher-repo",
            "facebook/sam2.1-hiera-large",
            "--teacher-repo",
            "facebook/dinov2-with-registers-large",
        ]
    )
    assert v_args.teacher_repo == [
        "facebook/sam2.1-hiera-large",
        "facebook/dinov2-with-registers-large",
    ]


def test_per_run_extra_env_override_and_home_guard() -> None:
    cfg = load_distill_config(CLUSTER_DISTILL_YAML)
    sw = resolve_slot(cfg, "work_a")
    cmd, env, *_ = build_distill_runner_command(
        run_id="r41_env_test",
        slot_name=sw["slot"],
        tier=sw["tier"],
        host_name=sw["host"],
        gpu_ids=sw["gpu_ids"],
        master_port=sw["master_port"],
        defaults=cfg["defaults"],
        host_cfg=sw["host_cfg"],
        config_rel_or_abs="configs/vid_vit5_s8_sprint_compic2_128m.yaml",
        arch="vid_vit5_s8_sprint_compic2_orthrope_128m",
        extra_env={"DISTILL_VOS_TRITON_SM120": "0"},
    )
    assert env["DISTILL_VOS_TRITON_SM120"] == "0"
    assert "export DISTILL_VOS_TRITON_SM120=0" in cmd
    with pytest.raises(ValueError, match="Forbidden storage path"):
        build_distill_runner_command(
            run_id="r41_env_bad",
            slot_name=sw["slot"],
            tier=sw["tier"],
            host_name=sw["host"],
            gpu_ids=sw["gpu_ids"],
            master_port=sw["master_port"],
            defaults=cfg["defaults"],
            host_cfg=sw["host_cfg"],
            extra_env={"TMPDIR": "/tmp/nope"},
        )


def test_tmux_command_uses_staged_launch_script_for_large_overrides() -> None:
    cfg = load_distill_config(CLUSTER_DISTILL_YAML)
    sr = resolve_slot(cfg, "ripper_4g")
    big_weights = {f"dataset_{i:02d}": round(0.05 + 0.01 * i, 3) for i in range(60)}
    plan = _execute_single_launch(
        cfg,
        run_id="r96_large_overlay_regression",
        slot_info=sr,
        master_port=sr["master_port"],
        time_budget_sec=10800,
        config_overrides={"data": {"source_weights": big_weights}},
        dry_run=True,
        no_sync=True,
    )
    assert plan["launch_script"].endswith("/r96_large_overlay_regression/launch_cmd.sh")
    assert len(plan["tmux_command"]) < 512
    assert "launch_cmd.sh" in plan["tmux_command"]
    assert len(plan["inner_command"]) > 4000
    assert "effective_config.yaml" in plan["inner_command"]



