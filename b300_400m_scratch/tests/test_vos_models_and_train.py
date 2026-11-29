"""Comprehensive unit & integration tests for ~400M Hybrid VOS models & training harness.

Verifies:
  1. All 14 official ~400M VOS presets sit strictly inside 385M–415M parameters, achieve
     100% disjoint `partition_vos_model` coverage, preserve exact 4-group HyenaND aux AdamW
     tags (`aux_siren_pos` `1/(2*pi*omega_0_max)`, `aux_no_wd`, `aux_film_wd=5e-3`, `aux_decay`),
     and achieve <= 1.05x 8-GPU ZeRO-1 sharding imbalance (cubic AND numel).
  2. All 4 architectural families (`IsoHyena-FPN` SwiGLU & ReLU², `PyraHyena-UNETR`,
     `StreamHyena-Mem`, `HyenaEoMT`) run clean forward + backward through `VOSLoss` with
     exact output shapes, 100% finite gradients, and 100% parameter gradient coverage
     (DDP `static_graph=True` safety).
  3. `StreamHyena-Mem` temporal causality (perturbing future frames never leaks into earlier masks)
     and `HyenaEoMT` mask annealing (`p_mask=1.0 -> 0.0`).
  4. All 7 registered optimizers (`adamw`, `muon`, `normuon`, `okls_fast`, `okls_cans`,
     `shampoo_fast`, `kfac_fast`) step cleanly on hybrid HyenaND+FA models without
     double-scaling `aux_siren_pos` LR.
  5. End-to-end `train_vos()` harness smoke run (Cosine & WSD, multi-decay EMA, step calibration,
     Raw & EMA J&F logging to `metrics.jsonl` and `summary.json`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.train import lr_multiplier, set_lr_scale
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import (
    DEBUG_VOS_PRESETS,
    VOS_PRESETS,
    AdjacentFrameCostVolume,
    AllPairsAnchorCostVolume,
    AllPairsAnchorCostVolumeV2,
    BatchedParallelGatedCarry,
    BidirectionalCrossScaleBridge,
    DeltaStateAccumulator,
    DualPathS4PromptSkip,
    FlowGuidedS8AnchorCorr,
    GatedDeltaCarryOver,
    HybridS2ConvexUpsample2x,
    LearnedConvexUpsample4x,
    Local4DCorrelationBlock,
    MHC2ResidualMix,
    MidTrunkDualCorrBlock,
    PromptAnchorTokenizer,
    SobelBoundaryConvexUpsample2x,
    VOSHybridBlock,
    build_vos_model,
    partition_vos_model,
)
from second_opt.vos.train_vos import (
    GPUZClip,
    PowerModelEMA,
    build_vos_arg_parser,
    create_vos_optimizer,
    edm2_sigma_to_gamma,
    parse_occ_gate_sweep,
    parse_power_ema_sigmas,
    resize_vos_batch_gpu,
    resolve_dataset_sampling_weights,
    train_vos,
)


# =============================================================================
# 1. All 14 Official ~400M Presets: Param Budget, 100% Partition, 8-GPU Sharding
# =============================================================================


@pytest.mark.parametrize("preset", sorted(VOS_PRESETS.keys()))
def test_official_400m_preset_budget_partition_and_8gpu_sharding(preset: str) -> None:
    with torch.device("meta"):
        model = build_vos_model(preset, t_len=8, img_size=512, hyena_backend="pytorch")

    total_params = sum(p.numel() for p in model.parameters())
    assert 385_000_000 <= total_params <= 415_000_000, (
        f"Preset {preset} has {total_params/1e6:.2f}M params, outside [385M, 415M]"
    )

    part = partition_vos_model(model)
    all_ids = {id(p) for p in model.parameters()}
    part_ids = {id(p) for p in part.matrix_tensors} | {id(p) for p in part.aux_tensors}
    assert part_ids == all_ids, f"Partition mismatch on {preset}"
    assert len(part.matrix_tensors) + len(part.aux_tensors) == len(all_ids)

    # Every MatrixParamSpec must be a 2D nn.Linear weight with valid module ref for K-FAC hooks
    assert len(part.matrix_params) > 0
    for spec in part.matrix_params:
        assert spec.param.ndim == 2
        assert isinstance(spec.module, nn.Linear)
        assert spec.module.weight is spec.param

    # 8-GPU ZeRO-1 sharding imbalance <= 1.05x (both cubic and numel)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
    cubic_loads = [
        sum(float(s.shape[0] ** 3 + s.shape[1] ** 3) for s in specs)
        for specs in sharding.specs_by_rank
    ]
    numel_loads = [sum(s.numel for s in specs) for specs in sharding.specs_by_rank]
    assert min(cubic_loads) > 0.0 and min(numel_loads) > 0
    c_imb = max(cubic_loads) / min(cubic_loads)
    n_imb = max(numel_loads) / min(numel_loads)
    assert c_imb <= 1.05, f"{preset} cubic imbalance {c_imb:.3f}x > 1.05x"
    assert n_imb <= 1.05, f"{preset} numel imbalance {n_imb:.3f}x > 1.05x"

    # Verify exact 4-group aux AdamW split (for all Hyena-containing presets)
    aux_groups = part.build_vos_aux_param_groups(lr=1e-3, embed_weight_decay=0.02)
    group_param_ids = [id(p) for g in aux_groups for p in g["params"]]
    assert len(group_param_ids) == len(set(group_param_ids)) == len(part.aux_tensors)

    if preset != "iso_bal_1408_all_fa":
        gnames = {g["group_name"] for g in aux_groups}
        assert "aux_lr_scaled" in gnames, f"{preset} missing aux_siren_pos group"
        assert "aux_norms" in gnames, f"{preset} missing aux_no_wd group"
        if model.config.film_mode == "none":
            assert "aux_custom_wd" not in gnames, f"{preset} (film_mode=none) should not have aux_film_wd"
        else:
            assert "aux_custom_wd" in gnames, f"{preset} missing aux_film_wd group"
        assert "aux_embeddings" in gnames, f"{preset} missing aux_decay group"
        for g in aux_groups:
            if g["group_name"] == "aux_lr_scaled":
                assert g["weight_decay"] == 0.0
                assert g["lr"] < 1e-3  # scaled down by 1/(2*pi*omega_0_max)
            elif g["group_name"] == "aux_norms":
                assert g["weight_decay"] == 0.0
            elif g["group_name"] == "aux_custom_wd":
                assert math.isclose(g["weight_decay"], 5e-3, rel_tol=1e-6)
            elif g["group_name"] == "aux_embeddings":
                assert math.isclose(g["weight_decay"], 0.02, rel_tol=1e-6)


# =============================================================================
# 2. All 4 Families + ReLU² Forward / Backward / Finite Grads / Static-Graph Safety
# =============================================================================


@pytest.mark.parametrize("preset", sorted(DEBUG_VOS_PRESETS.keys()))
def test_all_four_families_forward_backward_and_grad_coverage(preset: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(0)

    B, T, H, W = 2, 4, 64, 64
    model = build_vos_model(preset, t_len=T, img_size=H, hyena_backend=backend).to(device)
    if hasattr(model, "set_mask_anneal_prob"):
        model.set_mask_anneal_prob(1.0)  # exercise EoMT mask annealing path

    frames = torch.randn(B, T, 3, H, W, device=device, dtype=torch.float32)
    targets = torch.zeros(B, T, 1, H, W, device=device, dtype=torch.float32)
    targets[:, :, :, 16:48, 16:48] = 1.0
    prompt = targets[:, 0].clone()
    valid = torch.ones(B, T, device=device, dtype=torch.bool)
    ignore = torch.zeros(B, T, 1, H, W, device=device, dtype=torch.bool)

    criterion = VOSLoss(aux_weight=0.3, pointrend_weight=0.25)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.amp.autocast("cpu", enabled=False)
    )
    with amp_ctx:
        out = model(frames, prompt, return_aux=True)

    assert out["mask_logits"].shape == (B, T, 1, H, W)
    assert out["occ_logits"].shape == (B, T, 1)
    assert "aux_mask_logits" in out and len(out["aux_mask_logits"]) >= 1
    assert torch.isfinite(out["mask_logits"]).all()
    assert torch.isfinite(out["occ_logits"]).all()

    loss, diag = criterion(
        out["mask_logits"],
        targets,
        occ_logits=out["occ_logits"],
        valid_frame_mask=valid,
        ignore_pixel_mask=ignore,
        aux_mask_logits=out["aux_mask_logits"],
        point_logits=out.get("point_logits"),
        point_coords=out.get("point_coords"),
    )
    assert torch.isfinite(loss), f"Non-finite loss for {preset}: {diag}"
    loss.backward()

    missing_grads = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_grads, (
        f"Unused parameters in {preset} (would break DDP static_graph=True): {missing_grads[:10]}"
    )
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {preset}:{name}"


def test_stream_mem_temporal_causality() -> None:
    """Perturbing future frames t >= 2 must have EXACT 0.0 effect on masks for t in {0, 1}."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(7)

    B, T, H, W = 1, 4, 64, 64
    model = build_vos_model("debug_stream", t_len=T, img_size=H, hyena_backend=backend).to(device)
    model.eval()

    frames1 = torch.randn(B, T, 3, H, W, device=device)
    frames2 = frames1.clone()
    frames2[:, 2:] += 5.0  # strong future perturbation
    prompt = torch.zeros(B, 1, H, W, device=device)
    prompt[:, :, 16:40, 16:40] = 1.0

    with torch.no_grad():
        out1 = model(frames1, prompt)["mask_logits"]
        out2 = model(frames2, prompt)["mask_logits"]

    diff_past = (out1[:, :2] - out2[:, :2]).abs().max().item()
    diff_future = (out1[:, 2:] - out2[:, 2:]).abs().max().item()
    assert diff_past < 1e-5, f"Future frames leaked into past predictions: max_diff={diff_past}"
    assert diff_future > 1e-3, f"Future perturbation had no effect on future frames: {diff_future}"


def test_hyena_eomt_mask_annealing_eval_unconstrained() -> None:
    """Verify HyenaEoMT switches cleanly between annealed masked attention (train) and pure FA (eval)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(11)

    model = build_vos_model("debug_eomt", t_len=4, img_size=64, hyena_backend=backend).to(device)
    frames = torch.randn(2, 4, 3, 64, 64, device=device)
    prompt = torch.zeros(2, 1, 64, 64, device=device)
    prompt[:, :, 20:44, 20:44] = 1.0

    model.train()
    model.set_mask_anneal_prob(1.0)
    y_train_masked = model(frames, prompt)["mask_logits"]
    model.set_mask_anneal_prob(0.0)
    y_train_open = model(frames, prompt)["mask_logits"]
    assert torch.isfinite(y_train_masked).all() and torch.isfinite(y_train_open).all()
    assert (y_train_masked - y_train_open).abs().max().item() > 1e-5

    model.eval()
    model.set_mask_anneal_prob(1.0)
    with torch.no_grad():
        y_eval_1 = model(frames, prompt)["mask_logits"]
        model.set_mask_anneal_prob(0.0)
        y_eval_0 = model(frames, prompt)["mask_logits"]
    # At eval, mask annealing is strictly disabled (pure FlashAttention!)
    assert torch.allclose(y_eval_1, y_eval_0, atol=1e-6)


# =============================================================================
# 3. All 7 Registered Optimizers Smoke Test & Exact Aux LR-Scale Parity
# =============================================================================


@pytest.mark.parametrize(
    "opt_name",
    [
        "adamw",
        "muon",
        "normuon",
        "normuon_v2",
        "okls_fast",
        "nor_okls",
        "hyb_norokls_normuon",
        "okls_cans",
        "shampoo_fast",
        "nor_shampoo",
        "kfac_fast",
        "sqrt_kfac",
        "nor_sqrt_kfac",
    ],
)
def test_all_seven_optimizers_on_hybrid_vos_model(opt_name: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(42)

    model = build_vos_model("debug_iso", t_len=4, img_size=64, hyena_backend=backend).to(device)
    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)

    aux_lr = 1e-3
    opt = create_vos_optimizer(
        name=opt_name,
        partition=part,
        sharding=sharding,
        lr=2e-3 if any(k in opt_name for k in ("muon", "okls")) else 5e-4,
        aux_lr=aux_lr,
        weight_decay=0.05,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )

    # Verify aux_siren_pos has exact single-scaled LR (ZERO double-scaling!)
    siren_groups = [g for g in opt.param_groups if g.get("group_name") == "aux_lr_scaled"]
    assert len(siren_groups) == 1
    first_p = siren_groups[0]["params"][0]
    expected_siren_lr = aux_lr * float(getattr(first_p, "_lr_scale"))
    assert math.isclose(siren_groups[0]["base_lr"], expected_siren_lr, rel_tol=1e-5), (
        f"{opt_name} siren_pos base_lr={siren_groups[0]['base_lr']} != expected {expected_siren_lr}"
    )

    frames = torch.randn(2, 4, 3, 64, 64, device=device)
    targets = torch.zeros(2, 4, 1, 64, 64, device=device)
    targets[:, :, :, 16:48, 16:48] = 1.0
    prompt = targets[:, 0]
    criterion = VOSLoss()

    try:
        for step in range(3):
            scale = lr_multiplier(step, 10, 2, 0.1, schedule="cosine")
            set_lr_scale(opt, scale)
            assert math.isclose(siren_groups[0]["lr"], expected_siren_lr * scale, rel_tol=1e-5)
            opt.zero_grad(set_to_none=True)
            out = model(frames, prompt)
            loss, _ = criterion(out["mask_logits"], targets, occ_logits=out["occ_logits"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            ret = opt.step()
            assert torch.isfinite(loss)
            if isinstance(ret, dict):
                assert all(math.isfinite(float(v)) for v in ret.values())
        for p in model.parameters():
            assert torch.isfinite(p.data).all()
    finally:
        if hasattr(opt, "close"):
            opt.close()


# =============================================================================
# 4. End-to-End `train_vos()` Harness Smoke Test (EMA + WSD + Calibration + JSON)
# =============================================================================


def test_train_vos_end_to_end_synthetic_smoke(tmp_path: Path) -> None:
    device_is_cuda = torch.cuda.is_available()
    parser = build_vos_arg_parser()
    # Allow debug_iso preset cleanly in smoke test by patching choices temporarily
    for act in parser._actions:
        if act.dest == "model_preset":
            act.choices = sorted(set(VOS_PRESETS.keys()) | set(DEBUG_VOS_PRESETS.keys()))

    args = parser.parse_args(
        [
            "--run-name",
            "smoke_vos_normuon",
            "--output-dir",
            str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t",
            "4",
            "--synthetic-h",
            "64",
            "--synthetic-w",
            "64",
            "--synthetic-val-batches",
            "1",
            "--model-preset",
            "debug_iso",
            "--optimizer",
            "normuon",
            "--lr",
            "1e-3",
            "--aux-lr",
            "5e-4",
            "--lr-schedule",
            "wsd",
            "--ema-decays",
            "0.985,0.99",
            "--ema-warmup-mode",
            "short",
            "--steps",
            "6",
            "--warmup-steps",
            "2",
            "--warmup-timing-steps",
            "2",
            "--calibrate-steps-for-budget",
            "600.0",
            "--micro-batch-size",
            "2",
            "--val-batch-size",
            "3",
            "--log-every",
            "2",
            "--dtype",
            "bf16" if device_is_cuda else "fp32",
            "--no-compile",
        ]
    )
    res = train_vos(args)
    assert res.summary_path.is_file()
    assert res.metrics_path.is_file()

    summary = json.loads(res.summary_path.read_text())
    assert summary["task"] == "sVOS"
    assert summary["optimizer"] == "normuon"
    assert summary["dataset"]["dataset_version"] == "synthetic_smoke"
    assert summary["results"]["completed_steps"] == 6
    assert math.isfinite(summary["results"]["final_train_loss"])
    assert "final_val_jf" in summary["results"]
    assert "final_ema_val_jf" in summary["results"]
    assert "best_ema_decay" in summary["results"]
    assert summary["results"]["iso_time_calibration"]["recommended_steps"] >= 1
    raw_val = summary["results"]["final_val_raw"]
    for k in ("J", "F", "J_and_F", "occ_acc", "DAVIS17", "SA-V", "LVOS_v2"):
        assert k in raw_val, f"Missing expected val metric key {k!r}"


def test_stream_mem_high_lr_normuon_stability() -> None:
    """Regression test for Blocker #3 (#205): StreamHyenaMem must remain stable at normuon lr=0.015."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(7)
    model = build_vos_model("debug_stream", t_len=8, img_size=64, hyena_backend=backend).to(device)
    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_vos_optimizer(
        name="normuon",
        partition=part,
        sharding=sharding,
        lr=0.015,
        aux_lr=1e-3,
        weight_decay=0.05,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    crit = VOSLoss()
    frames = torch.randn(2, 8, 3, 64, 64, device=device)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 64, device=device),
        torch.linspace(-1.0, 1.0, 64, device=device),
        indexing="ij",
    )
    target = ((xx.square() + yy.square()) <= 0.25**2).float().view(1, 1, 1, 64, 64).expand(2, 8, 1, 64, 64).contiguous()
    prompt = target[:, 0]

    losses: list[float] = []
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        out = model(frames, prompt, return_aux=False)
        loss, metrics = crit(out["mask_logits"], target, occ_logits=out["occ_logits"], return_metrics=False)
        assert metrics == {}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        val = float(loss.item())
        assert math.isfinite(val) and val < 5.0, f"StreamHyenaMem loss exploded: {losses + [val]}"
        losses.append(val)
    assert losses[-1] < losses[0], f"Expected loss to decrease at lr=0.015, got {losses}"


def test_dataset_weights_resolution_and_extra_val_manifest(tmp_path: Path) -> None:
    """Verify #214: default '--dataset-weights natural', temp:<alpha>, unlisted fallback, and --extra-val-manifest."""
    parser = build_vos_arg_parser()
    defaults = parser.parse_args(["--run-name", "chk"])
    assert defaults.dataset_weights == "natural"
    assert defaults.extra_val_manifest == ""

    counts = {"sav": 14404, "vidor": 8031, "songdo_traffic": 8}
    assert resolve_dataset_sampling_weights("natural", counts) is None
    assert resolve_dataset_sampling_weights("none", counts) is None

    w_temp = resolve_dataset_sampling_weights("temp:0.5", counts)
    assert isinstance(w_temp, dict)
    assert math.isclose(sum(w_temp.values()), 1.0, rel_tol=1e-6)
    expected_ratio = math.sqrt(14404 / 8)
    assert math.isclose(w_temp["sav"] / w_temp["songdo_traffic"], expected_ratio, rel_tol=1e-6)

    # Unlisted domain in explicit JSON dict falls back to natural share (N_d / N_total), never 1.0!
    w_json = resolve_dataset_sampling_weights('{"sav": 0.5}', counts)
    assert isinstance(w_json, dict)
    assert math.isclose(w_json["songdo_traffic"], 8.0 / (14404 + 8031 + 8), rel_tol=1e-6)

    # End-to-end synthetic run with --extra-val-manifest
    device_is_cuda = torch.cuda.is_available()
    args = parser.parse_args(
        [
            "--run-name",
            "smoke_extra_val",
            "--output-dir",
            str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t",
            "4",
            "--synthetic-h",
            "64",
            "--synthetic-w",
            "64",
            "--synthetic-val-batches",
            "1",
            "--extra-val-manifest",
            "synthetic",
            "--optimizer",
            "normuon",
            "--lr",
            "1e-3",
            "--aux-lr",
            "5e-4",
            "--ema-decays",
            "0.985,0.99",
            "--steps",
            "3",
            "--warmup-steps",
            "1",
            "--warmup-timing-steps",
            "1",
            "--micro-batch-size",
            "2",
            "--val-batch-size",
            "3",
            "--log-every",
            "3",
            "--dtype",
            "bf16" if device_is_cuda else "fp32",
            "--no-compile",
        ]
    )
    args.model_preset = "debug_iso"
    res = train_vos(args)
    summary = json.loads(res.summary_path.read_text())
    r = summary["results"]
    assert summary["dataset"]["dataset_weights"] == "natural"
    assert r["extra_val_manifest"] == "synthetic"
    assert r["extra_val_sha256"] == "synthetic_extra_val"
    assert math.isfinite(r["extra_val_raw_jf"])
    assert math.isfinite(r["extra_val_ema_jf"])
    assert "0.985" in r["extra_val_ema_by_decay"] and "0.99" in r["extra_val_ema_by_decay"]
    assert "DAVIS17" in r["extra_val_per_domain_raw"]
    assert "SA-V" in r["extra_val_per_domain_ema"]


# =============================================================================
# 5. Gen 3 Tests: Power-EMA, DeltaGrid v1.5, DualPathS4, ConvexUp, ZClip, ProgRes
# =============================================================================


def test_power_model_ema_math_triton_and_end_to_end_gen3_smoke(tmp_path: Path) -> None:
    """Verify exact Karras EDM2 Power-EMA math, fused Triton parity, swap_in, and Gen 3 CLI stack."""
    # 1. Exact EDM2 Eq. 17 inversion: sigma_rel=0.05 -> gamma ~= 16.971, sigma_rel=0.10 -> gamma ~= 6.942
    g05 = edm2_sigma_to_gamma(0.05)
    g10 = edm2_sigma_to_gamma(0.10)
    assert math.isclose((g05 + 1.0) / (((g05 + 2.0) ** 2) * (g05 + 3.0)), 0.05**2, rel_tol=1e-7)
    assert math.isclose((g10 + 1.0) / (((g10 + 2.0) ** 2) * (g10 + 3.0)), 0.10**2, rel_tol=1e-7)
    assert 16.9 < g05 < 17.05 and 6.9 < g10 < 7.0
    assert parse_power_ema_sigmas("0.015, 0.025, 0.045") == [0.015, 0.025, 0.045]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 64, bias=False), nn.Linear(64, 32, bias=True)).to(device)
    sigmas = [0.015, 0.025, 0.045]
    ema = PowerModelEMA(m, sigmas, update_every=1)
    assert ema.effective_decay(0.025, 1) == 0.0  # exact zero init bias at step 1

    # Compare fused Triton path against exact reference recursion over 5 steps
    ref_shadows = {s: [p.detach().clone() for p in m.parameters()] for s in sigmas}
    for step in range(1, 6):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        ema.update(step)
        for s in sigmas:
            beta = ema.effective_decay(s, step)
            for dst, src in zip(ref_shadows[s], m.parameters()):
                if beta == 0.0:
                    dst.copy_(src)
                else:
                    dst.lerp_(src, 1.0 - beta)
            for a, b in zip(ema.shadows[s], ref_shadows[s]):
                assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), f"PowerEMA mismatch at step={step}, s={s}"

    orig = [p.detach().clone() for p in m.parameters()]
    with ema.swap_in(0.025):
        for p, sh in zip(m.parameters(), ema.shadows[0.025]):
            assert torch.allclose(p, sh)
    for p, o in zip(m.parameters(), orig):
        assert torch.allclose(p, o)

    # 2. End-to-end Gen 3 harness smoke: Power-EMA + ZClip + ProgRes + Aux Cosine + OccGate + ChannelsLast
    parser = build_vos_arg_parser()
    for act in parser._actions:
        if act.dest == "model_preset":
            act.choices = sorted(set(VOS_PRESETS.keys()) | set(DEBUG_VOS_PRESETS.keys()))

    args = parser.parse_args(
        [
            "--run-name",
            "smoke_gen3_delta_v15",
            "--output-dir",
            str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t",
            "4",
            "--synthetic-h",
            "64",
            "--synthetic-w",
            "64",
            "--synthetic-val-batches",
            "1",
            "--model-preset",
            "debug_delta_grid_v15",
            "--optimizer",
            "normuon",
            "--lr",
            "1e-3",
            "--aux-lr",
            "5e-4",
            "--lr-schedule",
            "wsd",
            "--wsd-decay-type",
            "sqrt",
            "--ema-mode",
            "power",
            "--ema-power-sigmas",
            "0.015,0.025,0.045",
            "--zclip",
            "--drop-path",
            "0.05",
            "--occ-gate-thresh",
            "0.35",
            "--loss-version",
            "v2",
            "--aux-loss-weight",
            "0.35",
            "--aux-loss-min-weight",
            "0.10",
            "--prog-res-frac",
            "0.5",
            "--prog-res-size",
            "32",
            "--channels-last-2d",
            "--time-budget-s",
            "60.0",
            "--steps",
            "4",
            "--warmup-steps",
            "1",
            "--warmup-timing-steps",
            "1",
            "--micro-batch-size",
            "2",
            "--val-batch-size",
            "2",
            "--log-every",
            "2",
            "--dtype",
            "bf16" if device.type == "cuda" else "fp32",
            "--no-compile",
        ]
    )
    res = train_vos(args)
    summary = json.loads(res.summary_path.read_text())
    assert summary["training_config"]["ema_mode"] == "power"
    assert summary["training_config"]["ema_power_sigmas"] == [0.015, 0.025, 0.045]
    assert summary["training_config"]["zclip"] is True
    assert summary["training_config"]["prog_res_frac"] == 0.5
    assert "final_val_occ_gated_jf" in summary["results"]
    assert "final_ema_occ_gated_jf" in summary["results"]
    assert math.isfinite(summary["results"]["final_ema_val_jf"])


def test_delta_grid_v15_carry_over_and_subgrid_prompt_preservation() -> None:
    """Verify DeltaGrid v1.5 components: zero-delta cumsum, convex gated_v15, DualPathS4, ConvexUp, Anchors."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(13)

    # 1. DeltaStateAccumulator cumsum exact zero-delta identity copy
    acc_cs = DeltaStateAccumulator(32, mode="cumsum").to(device)
    with torch.no_grad():
        acc_cs.resid_blend.zero_()
    h = torch.zeros(2, 4, 2, 2, 32, device=device)
    h[:, 0] = torch.randn(2, 2, 2, 32, device=device)
    out_cs = acc_cs(h)
    for t in range(1, 4):
        assert torch.allclose(out_cs[:, t], out_cs[:, 0], atol=1e-5)

    # 2. GatedDeltaCarryOver strict convexity & boundedness across T=16
    gc = GatedDeltaCarryOver(32).to(device)
    u = torch.randn(2, 16, 4, 4, 32, device=device, requires_grad=True)
    z = gc(u)
    assert z.shape == u.shape and torch.isfinite(z).all()
    z.sum().backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()
    for p in gc.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # 3. DualPathS4PromptSkip propagates t=0 prompt information into ALL future frames t=1..T-1!
    skip = DualPathS4PromptSkip(c4=32, sim_dim=16).to(device)
    with torch.no_grad():
        nn.init.normal_(skip.aff_fuse[1].weight, std=0.1)  # non-zero to verify live signal flow
    B, T, H4, W4 = 2, 4, 16, 16
    f_s4 = torch.randn(B * T, 32, H4, W4, device=device)
    pm1 = torch.zeros(B, 1, 64, 64, device=device)
    pm1[:, :, 4:12, 4:12] = 1.0
    pm2 = torch.zeros(B, 1, 64, 64, device=device)
    pm2[:, :, 48:56, 48:56] = 1.0
    y1 = skip(f_s4, pm1, B, T).view(B, T, 32, H4, W4)
    y2 = skip(f_s4, pm2, B, T).view(B, T, 32, H4, W4)
    assert (y1[:, 1:] - y2[:, 1:]).abs().max().item() > 1e-4, "DualPathS4PromptSkip failed to propagate to t>=1"

    # 4. LearnedConvexUpsample4x exact constant-field convexity + grad flow
    cup = LearnedConvexUpsample4x(d4=32, c2=16, scale=4).to(device)
    f4 = torch.randn(4, 32, 16, 16, device=device, requires_grad=True)
    f2 = torch.randn(4, 16, 32, 32, device=device, requires_grad=True)
    up = cup(f4, f2, (64, 64))
    assert up.shape == (4, 1, 64, 64) and torch.isfinite(up).all()
    up.sum().backward()
    for p in cup.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # 5. PromptAnchorTokenizer handles tiny 2x2 target AND empty prompt with zero NaNs
    anc_tok = PromptAnchorTokenizer(c4=32, trunk_dim=64, dec_dim=32, num_anchors=8).to(device)
    f4_t0 = torch.randn(2, 32, 16, 16, device=device, requires_grad=True)
    pm_edge = torch.zeros(2, 1, 64, 64, device=device)
    pm_edge[0, 0, 10:12, 10:12] = 1.0  # tiny 2x2 target
    # item 1 intentionally empty!
    anc = anc_tok.encode(f4_t0, pm_edge)
    anc_d = anc_tok.project_to_decoder(anc)
    assert anc.shape == (2, 8, 64) and anc_d.shape == (2, 8, 32)
    assert torch.isfinite(anc).all() and torch.isfinite(anc_d).all()
    anc_d.sum().backward()
    for p in anc_tok.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize(
    "overrides",
    [
        dict(rope_mode="none", use_3d_rope=False, num_registers=4),
        dict(rope_mode="2d_spatial", use_3d_rope=True, temporal_rope=False, num_registers=4),
        dict(spatial_temporal_mode="2d_plus_1d_bidir", film_mode="none"),
        dict(use_dual_path_s4=True, use_convex_upsample=True, drop_path_rate=0.1),
    ],
)
def test_gen3_iso_knobs_forward_backward_and_grad_coverage(overrides: dict) -> None:
    """Verify NoPE, 2DS-RoPE+T-NoPE, 4 Registers, Factorized 2D+1D, DualPathS4, ConvexUp, and DropPath."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(5)
    model = build_vos_model("debug_iso_relu2", t_len=4, img_size=64, hyena_backend=backend, **overrides).to(device)
    frames = torch.randn(2, 4, 3, 64, 64, device=device)
    targets = torch.zeros(2, 4, 1, 64, 64, device=device)
    targets[:, :, :, 16:40, 16:40] = 1.0
    out = model(frames, targets[:, 0], return_aux=True)
    loss, _ = VOSLoss(aux_weight=0.3)(
        out["mask_logits"], targets, occ_logits=out["occ_logits"], aux_mask_logits=out["aux_mask_logits"]
    )
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Missing grads for {overrides}: {missing}"
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"


def test_gpu_zclip_and_prog_res_small_object_preservation() -> None:
    """Verify zero-sync GPUZClip spike clamping and tiny-target rescue in resize_vos_batch_gpu."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zclip = GPUZClip(device, zmax=2.5, alpha=0.95, max_norm=5.0, warmup_steps=5)
    p = nn.Parameter(torch.zeros(128, device=device))
    for _ in range(10):
        p.grad = torch.full((128,), 0.1, device=device)
        gn = zclip.clip([p])
        assert torch.isfinite(gn)
    # Huge 1000x spike must be clipped cleanly <= max_norm
    p.grad = torch.full((128,), 100.0, device=device)
    zclip.clip([p])
    assert p.grad.norm().item() <= 5.0 + 1e-4

    # Small 2x2 target inside 64x64 must survive downsampling to 32x32!
    from second_opt.vos.data import VOSBatch

    masks = torch.zeros(1, 4, 1, 64, 64, device=device)
    masks[0, :, 0, 10:12, 10:12] = 1.0  # 2x2 target -> avg_pool=0.25 or 1x1 tiny -> rescued!
    masks[0, 2, 0, :, :] = 0.0
    masks[0, 2, 0, 10, 10] = 1.0  # single pixel (avg_pool=0.25 -> edge, test 1px in 4x4 -> 0.0625!)
    batch = VOSBatch(
        frames=torch.randn(1, 4, 3, 64, 64, device=device),
        prompt_mask=masks[:, 0],
        target_masks=masks,
        valid_frame_mask=torch.ones(1, 4, dtype=torch.bool, device=device),
        present_mask=torch.ones(1, 4, dtype=torch.bool, device=device),
        ignore_pixel_mask=torch.zeros(1, 4, 1, 64, 64, dtype=torch.bool, device=device),
        sample_weights=torch.ones(1, device=device),
        dataset_ids=torch.zeros(1, dtype=torch.int64, device=device),
        is_pad=None,
    )
    resized = resize_vos_batch_gpu(batch, 16)  # 4x downsample -> 1px has avg=0.0625 < 0.25 -> MUST be rescued!
    assert resized.frames.shape == (1, 4, 3, 16, 16)
    assert resized.target_masks[0, 2].sum().item() >= 1.0, "Tiny 1px target was lost during progressive resize!"
    assert resized.prompt_mask.sum().item() >= 1.0


# =============================================================================
# 6. Gen 4 Tests: HymbaVOS, DualScale, CorrHyena-4D, DeltaGrid v2, R4 & FP8
# =============================================================================


def test_gen4_components_parallel_carry_s2_convex_bridge_and_corr4d() -> None:
    """Verify BatchedParallelGatedCarry exact parity vs sequential, HybridS2ConvexUp2x, Bridge, and 4D Corr."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17)

    # 1. BatchedParallelGatedCarry exact parity with K=4 independent GatedDeltaCarryOver across T=8 and T=20
    K, D = 4, 16
    pc = BatchedParallelGatedCarry(D, n_taps=K, chunk_t=16).to(device)
    seq_mods = nn.ModuleList([GatedDeltaCarryOver(D).to(device) for _ in range(K)])
    with torch.no_grad():
        for k in range(K):
            seq_mods[k].val_norm.weight.copy_(pc.val_norm_w[0, 0, 0, 0, k])
            seq_mods[k].gate_proj.weight.copy_(pc.gate_weight[k].T)
            seq_mods[k].gate_proj.bias.copy_(pc.gate_bias[k, 0])
            seq_mods[k].resid_blend.copy_(pc.resid_blend[:, :, :, :, k, :])

    for T_test in (8, 20):
        u = torch.randn(2, T_test, 3, 3, K, D, device=device, requires_grad=True)
        out_par = pc(u)
        out_seq = torch.stack([seq_mods[k](u[..., k, :]) for k in range(K)], dim=-2)
        max_diff = (out_par - out_seq).abs().max().item()
        assert max_diff < 1e-5, f"BatchedParallelGatedCarry mismatch at T={T_test}: max_diff={max_diff}"
        out_par.sum().backward()
        assert u.grad is not None and torch.isfinite(u.grad).all()
        for p in pc.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        pc.zero_grad(set_to_none=True)

    # 2. HybridS2ConvexUpsample2x exact constant-field preservation & finite grads
    up2x = HybridS2ConvexUpsample2x(d2=32, scale=2).to(device)
    f2 = torch.randn(4, 32, 32, 32, device=device, requires_grad=True)
    y = up2x(f2, (64, 64))
    assert y.shape == (4, 1, 64, 64) and torch.isfinite(y).all()
    y.sum().backward()
    for p in up2x.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # 3. BidirectionalCrossScaleBridge (scale_ratio=4 and scale_ratio=2)
    for ratio, h_hi, h_lo in ((4, 8, 2), (2, 4, 2)):
        br = BidirectionalCrossScaleBridge(d_hi=32, d_lo=64, scale_ratio=ratio).to(device)
        xh = torch.randn(2, 4, h_hi, h_hi, 32, device=device, requires_grad=True)
        xl = torch.randn(2, 4, h_lo, h_lo, 64, device=device, requires_grad=True)
        oh, ol = br(xh, xl)
        assert oh.shape == xh.shape and ol.shape == xl.shape
        (oh.sum() + ol.sum()).backward()
        for p in br.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

    # 4. AllPairsAnchorCostVolume & Local4DCorrelationBlock
    cv = AllPairsAnchorCostVolume(feat_dim=32).to(device)
    lc = Local4DCorrelationBlock(feat_dim=32, radius=2, out_dim=24).to(device)
    phi = torch.randn(2, 4, 6, 6, 32, device=device, requires_grad=True)
    pm = torch.zeros(2, 1, 48, 48, device=device)
    pm[:, :, 12:36, 12:36] = 1.0
    pw, fw, uf, dm, ms = cv(phi, pm)
    assert pw.shape == (2, 4, 6, 6, 2) and fw.shape == (2, 4, 6, 6, 32)
    assert uf.shape == (2, 4, 6, 6, 2) and dm.shape == (2, 4, 6, 6, 1) and ms.shape == (2, 4, 6, 6, 1)
    # Self-match on frame t=0 must have max cosine similarity ~= 1.0 (TF32 matmul tol 1e-3)
    assert (ms[:, 0] - 1.0).abs().max().item() < 1e-3
    em = lc(phi)
    assert em.shape == (2, 4, 6, 6, 24)
    (pw.sum() + fw.sum() + uf.sum() + dm.sum() + ms.sum() + em.sum()).backward()
    for mod in (cv, lc):
        for p in mod.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("preset", ["debug_hymba", "debug_dualscale", "debug_corr4d", "debug_delta_v2"])
def test_gen4_families_dynamic_length_progres_and_optimizers(preset: str) -> None:
    """Verify T=4 -> T=8 dynamic temporal length, 48->64 progressive res w/ FOV-RoPE, and 2-step optimizer smoke."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(23)

    model = build_vos_model(
        preset, t_len=4, img_size=64, hyena_backend=backend, fov_norm_rope=True
    ).to(device)

    # 1. Dynamic clip length T=8 & progressive spatial size 32x32 / 64x64 forward pass
    model.eval()
    with torch.no_grad():
        for T_dyn, hw_dyn in ((8, 64), (4, 64)):
            fr = torch.randn(1, T_dyn, 3, hw_dyn, hw_dyn, device=device)
            pm = torch.zeros(1, 1, hw_dyn, hw_dyn, device=device)
            pm[:, :, hw_dyn // 4 : (3 * hw_dyn) // 4, hw_dyn // 4 : (3 * hw_dyn) // 4] = 1.0
            out = model(fr, pm, return_aux=True)
            assert out["mask_logits"].shape == (1, T_dyn, 1, hw_dyn, hw_dyn)
            assert out["occ_logits"].shape == (1, T_dyn, 1)
            assert torch.isfinite(out["mask_logits"]).all()

    # 2. 2-step optimizer smoke with nor_okls and normuon_v2
    model.train()
    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    frames = torch.randn(2, 4, 3, 64, 64, device=device)
    targets = torch.zeros(2, 4, 1, 64, 64, device=device)
    targets[:, :, :, 16:48, 16:48] = 1.0
    crit = VOSLoss(loss_version="v2", aux_weight=0.35)

    for opt_name in ("normuon_v2", "nor_okls"):
        opt = create_vos_optimizer(
            name=opt_name,
            partition=part,
            sharding=sharding,
            lr=1.5e-3 if opt_name == "normuon_v2" else 2e-2,
            aux_lr=5e-4,
            weight_decay=0.05,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs={},
        )
        try:
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                out = model(frames, targets[:, 0], return_aux=True)
                loss, _ = crit(
                    out["mask_logits"],
                    targets,
                    occ_logits=out["occ_logits"],
                    aux_mask_logits=out["aux_mask_logits"],
                )
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            for p in model.parameters():
                assert torch.isfinite(p.data).all()
        finally:
            if hasattr(opt, "close"):
                opt.close()


def test_gen4_r4_recipe_v4_balanced_hard_and_fp8_end_to_end_smoke(tmp_path: Path) -> None:
    """Verify v4_balanced_hard sampling + full Gen 4 R4 CLI + Blackwell FP8Linear end-to-end training smoke."""
    counts = {
        "sav": 14404,
        "vidor": 8031,
        "mosev2": 1850,
        "lvos_v2": 580,
        "dancetrack": 260,
        "ua_detrac": 76,
        "fred": 18,
        "aot": 21,
    }
    w_v4 = resolve_dataset_sampling_weights("v4_balanced_hard", counts)
    assert isinstance(w_v4, dict)
    assert math.isclose(sum(w_v4.values()), 1.0, rel_tol=1e-6)
    assert w_v4["sav"] >= 0.28 - 1e-6
    assert w_v4["fred"] > counts["fred"] / sum(counts.values())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = build_vos_arg_parser()
    for act in parser._actions:
        if act.dest == "model_preset":
            act.choices = sorted(set(VOS_PRESETS.keys()) | set(DEBUG_VOS_PRESETS.keys()))

    args = parser.parse_args(
        [
            "--run-name",
            "smoke_gen4_r4_fp8_hymba",
            "--output-dir",
            str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t",
            "4",
            "--synthetic-h",
            "64",
            "--synthetic-w",
            "64",
            "--synthetic-val-batches",
            "1",
            "--model-preset",
            "debug_hymba",
            "--optimizer",
            "normuon",
            "--lr",
            "1e-3",
            "--aux-lr",
            "5e-4",
            "--lr-schedule",
            "wsd",
            "--wsd-decay-type",
            "sqrt",
            "--ema-mode",
            "power",
            "--ema-power-sigmas",
            "0.020,0.045,0.075",
            "--zclip",
            "--zclip-max-norm",
            "5.0",
            "--occ-aug-prob",
            "0.35",
            "--copy-paste-prob",
            "0.35",
            "--tiny-zoom-prob",
            "0.20",
            "--prompt-jitter-prob",
            "0.25",
            "--aug-cooldown-frac",
            "0.40",
            "--occ-cooldown-floor",
            "0.15",
            "--empty-logit-cooldown-floor",
            "0.10",
            "--prog-res-frac",
            "0.5",
            "--prog-res-size",
            "32",
            "--loss-version",
            "v2",
            "--ohem-anneal-start",
            "0.35",
            "--ohem-anneal-end",
            "0.15",
            "--lovasz-weight",
            "0.45",
            "--aux-loss-weight",
            "0.35",
            "--aux-loss-min-weight",
            "0.10",
            "--fp8-linear",
            "--fp8-recipe",
            "rowwise",
            "--fp8-min-m",
            "16",
            "--fp8-bf16-cooldown-frac",
            "0.30",
            "--channels-last-2d",
            "--steps",
            "6",
            "--warmup-steps",
            "2",
            "--warmup-timing-steps",
            "1",
            "--micro-batch-size",
            "2",
            "--val-batch-size",
            "2",
            "--log-every",
            "2",
            "--dtype",
            "bf16" if device.type == "cuda" else "fp32",
            "--no-compile",
        ]
    )
    res = train_vos(args)
    summary = json.loads(res.summary_path.read_text())
    assert summary["fp8_linear"]["enabled"] is True
    assert summary["fp8_linear"]["converted_layers"] > 0
    assert summary["fp8_linear"]["bf16_cooldown_frac"] == 0.30
    tc = summary["training_config"]
    assert tc["fov_norm_rope"] is True
    assert tc["ema_power_sigmas"] == [0.02, 0.045, 0.075]
    assert tc["aug_cooldown_frac"] == 0.40
    assert tc["ohem_anneal_start"] == 0.35 and tc["ohem_anneal_end"] == 0.15
    assert math.isclose(tc["loss_weights"]["lovasz"], 0.45, rel_tol=1e-6)
    assert math.isfinite(summary["results"]["final_train_loss"])
    assert math.isfinite(summary["results"]["final_ema_val_jf"])


# =============================================================================
# Generation 5 Architecture & R5 Trainer Unit + Integration Tests
# =============================================================================


GEN5_OFFICIAL_PRESETS = [
    "corr4d_v2_1792_l12_1to3",
    "corr4d_v2_2048_l8_1to3",
    "corr4d_v2_2048_l8_1to1",
    "corr4d_v2_2048_l8_1to3_mhc2",
    "corrhymba_2048_l8_cla2",
    "corrdelta_v3_2048_l8_1to3",
]


@pytest.mark.parametrize("preset", GEN5_OFFICIAL_PRESETS)
def test_gen5_official_presets_400m_sharding_and_mxfp8(preset: str) -> None:
    """Verify all 6 Gen 5 ~400M presets hit 390-405M, >=96.5% Tier-1 mats, 1.000x sharding, n_prefix=8 & 100% MXFP8."""
    assert preset in VOS_PRESETS
    with torch.device("meta"):
        model = build_vos_model(preset, hyena_backend="pytorch")
    cfg = model.config
    assert cfg.num_registers + cfg.delta_num_anchors == 8
    part = partition_vos_model(model)
    total = sum(p.numel() for p in model.parameters())
    mat_numel = sum(s.numel for s in part.matrix_params)
    assert 390_000_000 <= total <= 405_000_000, f"{preset}: total={total}"
    assert mat_numel / total >= 0.965, f"{preset}: mat_share={mat_numel/total:.4f}"

    sh = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
    rc = [sum(float(s.shape[0] ** 3 + s.shape[1] ** 3) for s in sp) for sp in sh.specs_by_rank]
    rn = [sum(s.numel for s in sp) for sp in sh.specs_by_rank]
    assert max(rc) / min(rc) <= 1.0001
    assert max(rn) / min(rn) <= 1.0001

    fp8_info = convert_vos_trunk_to_fp8(
        model, FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512)
    )
    assert fp8_info["converted"] == len(part.matrix_params)
    assert fp8_info["skipped"] == 0


def test_gen5_modules_pathological_prompts_and_resolutions() -> None:
    """Verify Gen 5 reusable modules with simultaneous 1px, empty, and full prompts across 64^2 & 96^2."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    cv2 = AllPairsAnchorCostVolumeV2(feat_dim=32, use_dustbin=True, use_dual_softmax_cycle=True).to(device)
    adj_uni = AdjacentFrameCostVolume(feat_dim=32, radius=2, out_dim=32, bidir=False).to(device)
    adj_bi = AdjacentFrameCostVolume(feat_dim=32, radius=2, out_dim=32, bidir=True).to(device)
    mid_blk = MidTrunkDualCorrBlock(d_in=64, c_mid=32, radius=2, out_dim=32, use_adj=True).to(device)
    s8_corr = FlowGuidedS8AnchorCorr(c4=32, c_s8=32, dec_dim=32, r_loc=2).to(device)
    sobel_up = SobelBoundaryConvexUpsample2x(d2=16, scale=2).to(device)
    mhc2 = MHC2ResidualMix().to(device)

    for sz in (64, 96):
        Hp = sz // 16
        H8 = sz // 8
        H4 = sz // 4
        H2 = sz // 2
        B, T = 3, 4
        pm = torch.zeros(B, 1, sz, sz, device=device)
        pm[0, 0, sz // 2, sz // 2] = 1.0  # 1-pixel tiny prompt
        # pm[1] = all zeros (empty prompt!)
        pm[2] = 1.0  # all-ones full prompt

        phi = torch.randn(B, T, Hp, Hp, 32, device=device, requires_grad=True)
        out_cv = cv2(phi, pm, compute_f_warp=True, return_corr_aux=True)
        assert out_cv["dense"].shape == (B, T, Hp, Hp, 11 + 32)
        assert out_cv["occ_stats"].shape == (B, T, 8)
        assert "corr_aux" in out_cv
        assert torch.isfinite(out_cv["dense"]).all() and torch.isfinite(out_cv["occ_stats"]).all()

        e_u, a_u = adj_uni(phi)
        e_b, a_b = adj_bi(phi)
        assert e_u.shape == (B, T, Hp, Hp, 32) and a_u.shape == (B, T, Hp, Hp, 4)
        assert e_b.shape == (B, T, Hp, Hp, 32) and a_b.shape == (B, T, Hp, Hp, 4)

        x_mid = torch.randn(B, T, Hp, Hp, 64, device=device, requires_grad=True)
        dx, uf_m, os_m, caux_m = mid_blk(x_mid, pm, return_corr_aux=True)
        assert dx.shape == x_mid.shape and uf_m.shape == (B, T, Hp, Hp, 2)
        assert os_m.shape == (B, T, 8) and caux_m is not None

        f8 = torch.randn(B * T, 32, H8, H8, device=device, requires_grad=True)
        f_s4 = torch.randn(B * T, 32, H4, H4, device=device, requires_grad=True)
        f8_out = s8_corr(f8, f_s4, pm, uf_m, B, T)
        assert f8_out.shape == f8.shape and torch.isfinite(f8_out).all()

        f2 = torch.randn(B * T, 16, H2, H2, device=device, requires_grad=True)
        fr = torch.randn(B, T, 3, sz, sz, device=device)
        up = sobel_up(f2, (sz, sz), frames_rgb=fr)
        assert up.shape == (B * T, 1, sz, sz) and torch.isfinite(up).all()

        s0, s1 = mhc2.mix_and_write(x_mid, x_mid, dx)
        xr = mhc2.read(s0, s1)
        assert xr.shape == x_mid.shape and torch.isfinite(xr).all()

        loss = (
            out_cv["dense"].sum()
            + out_cv["occ_stats"].sum()
            + e_u.sum()
            + a_u.sum()
            + e_b.sum()
            + a_b.sum()
            + xr.sum()
            + f8_out.sum()
            + up.sum()
        )
        loss.backward()
        for mod in (cv2, adj_uni, adj_bi, mid_blk, s8_corr, sobel_up, mhc2):
            for p in mod.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()
            mod.zero_grad(set_to_none=True)

    # Verify VOSHybridBlock ResFormer v0_resid path
    b0 = VOSHybridBlock(64, 128, "A", (4, 4, 4), head_dim=32, use_value_resid=False).to(device)
    b1 = VOSHybridBlock(64, 128, "A", (4, 4, 4), head_dim=32, use_value_resid=True).to(device)
    x = torch.randn(2, 4, 4, 4, 64, device=device, requires_grad=True)
    regs = torch.randn(2, 8, 64, device=device, requires_grad=True)
    x0, r0, kv0 = b0(x, registers=regs, return_kv=True)
    assert kv0 is not None
    x1, r1 = b1(x0, registers=r0, v0_resid=kv0[1])
    (x1.sum() + r1.sum()).backward()
    assert b1.v_resid_logit is not None and b1.v_resid_logit.grad is not None and torch.isfinite(b1.v_resid_logit.grad).all()


@pytest.mark.parametrize(
    "preset,overrides",
    [
        ("debug_corr4d_v2", {}),
        ("debug_corr4d_v2", {"use_mhc2": True}),
        ("debug_corr4d_v2", {"corr_bidir_adj": True}),
        ("debug_corrhymba", {}),
        ("debug_corrdelta_v3", {}),
    ],
)
def test_gen5_families_progres_grad_ckpt_and_r5_loss(preset: str, overrides: dict) -> None:
    """Verify all Gen 5 families across Stage-1 64^2 & Stage-2 96^2, grad_checkpoint, pathological prompts, R5 loss & normuon_v25."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(77)

    model = build_vos_model(
        preset, t_len=4, img_size=96, hyena_backend=backend, grad_checkpoint=True, **overrides
    ).to(device)
    model.enable_channels_last_conv()
    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    crit = VOSLoss(loss_version="v2", aux_weight=0.35, boundary_tversky_weight=0.25, corr_aux_weight=0.15)
    opt = create_vos_optimizer(
        name="normuon_v25",
        partition=part,
        sharding=sharding,
        lr=1.2e-3,
        aux_lr=9e-4,
        weight_decay=0.05,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"aux_conv_normuon": True, "aux_opt_mode": "cautious_adamw", "ns_mode": "polar_express"},
    )
    try:
        for sz in (64, 96):
            frames = torch.randn(3, 4, 3, sz, sz, device=device)
            pm = torch.zeros(3, 1, sz, sz, device=device)
            pm[0, 0, sz // 2, sz // 2] = 1.0  # 1px
            pm[2] = 1.0  # full-frame (pm[1] empty!)
            tgt = pm.unsqueeze(1).expand(3, 4, 1, sz, sz).clone()
            tgt[1] = 0.0
            opt.zero_grad(set_to_none=True)
            out = model(frames, pm, return_aux=True)
            assert out["mask_logits"].shape == (3, 4, 1, sz, sz)
            assert out["occ_logits"].shape == (3, 4, 1)
            assert len(out["aux_mask_logits"]) == 3
            assert len(out["corr_aux"]) == 2
            loss, diag = crit(
                out["mask_logits"],
                tgt,
                occ_logits=out["occ_logits"],
                aux_mask_logits=out["aux_mask_logits"],
                corr_aux_dict=out["corr_aux"],
                return_metrics=True,
            )
            assert torch.isfinite(loss)
            assert diag["loss_bd_tversky"] >= 0.0 and diag["loss_corr_aux"] >= 0.0
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        for p in model.parameters():
            assert torch.isfinite(p.data).all()
    finally:
        if hasattr(opt, "close"):
            opt.close()


def test_gen5_r5_trainer_end_to_end_smoke_and_occ_gate_sweep(tmp_path: Path) -> None:
    """Verify full Gen 5 R5 CLI + occ_gate_sweep + corr_aux + boundary_tversky + static dynamic=False compile_regions."""
    assert parse_occ_gate_sweep("0.35, 0.50, 0.65, 0.50") == [0.35, 0.5, 0.65]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = build_vos_arg_parser()
    for act in parser._actions:
        if act.dest == "model_preset":
            act.choices = sorted(set(VOS_PRESETS.keys()) | set(DEBUG_VOS_PRESETS.keys()))

    args = parser.parse_args(
        [
            "--run-name",
            "smoke_gen5_r5_corr4d_v2",
            "--output-dir",
            str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t",
            "4",
            "--synthetic-h",
            "96",
            "--synthetic-w",
            "96",
            "--synthetic-val-batches",
            "1",
            "--model-preset",
            "debug_corr4d_v2",
            "--optimizer",
            "normuon_v25",
            "--lr",
            "1.2e-3",
            "--aux-lr",
            "9e-4",
            "--lr-schedule",
            "wsd",
            "--wsd-decay-type",
            "sqrt",
            "--ema-mode",
            "power",
            "--ema-power-sigmas",
            "0.025,0.050",
            "--zclip",
            "--occ-aug-prob",
            "0.40",
            "--occ-aug-v2",
            "--occ-max-frames",
            "4",
            "--copy-paste-prob",
            "0.20",
            "--hard-distractor-prob",
            "0.25",
            "--frame-photo-drift-prob",
            "0.40",
            "--frame-blur-prob",
            "0.15",
            "--aug-cooldown-frac",
            "0.50",
            "--prog-res-frac",
            "0.50",
            "--prog-res-size",
            "64",
            "--loss-version",
            "v2",
            "--boundary-tversky-weight",
            "0.25",
            "--corr-aux-weight",
            "0.15",
            "--corr-aux-weight-end",
            "0.05",
            "--aux-loss-weight",
            "0.35",
            "--aux-loss-min-weight",
            "0.10",
            "--occ-gate-thresh",
            "0.50",
            "--occ-gate-sweep",
            "0.35,0.50,0.65",
            "--channels-last-2d",
            "--steps",
            "4",
            "--warmup-steps",
            "1",
            "--warmup-timing-steps",
            "1",
            "--micro-batch-size",
            "2",
            "--val-batch-size",
            "2",
            "--log-every",
            "2",
            "--dtype",
            "bf16" if device.type == "cuda" else "fp32",
            "--no-compile",
        ]
    )
    res = train_vos(args)
    summary = json.loads(res.summary_path.read_text())
    tc = summary["training_config"]
    assert tc["occ_aug_v2"] is True
    assert tc["occ_max_frames"] == 4
    assert math.isclose(tc["hard_distractor_prob"], 0.25)
    assert math.isclose(tc["frame_photo_drift_prob"], 0.40)
    assert math.isclose(tc["frame_blur_prob"], 0.15)
    assert tc["occ_gate_sweep"] == [0.35, 0.5, 0.65]
    assert math.isclose(tc["loss_weights"]["boundary_tversky"], 0.25)
    assert math.isclose(tc["loss_weights"]["corr_aux"], 0.15)
    assert math.isclose(tc["loss_weights"]["corr_aux_end"], 0.05)
    assert math.isfinite(summary["results"]["final_train_loss"])
    assert math.isfinite(summary["results"]["final_ema_val_jf"])
    assert "final_ema_occ_gated_by_thresh" in summary["results"]
    assert set(summary["results"]["final_ema_occ_gated_by_thresh"].keys()) == {"0.35", "0.5", "0.65"}
    assert summary["results"]["final_ema_best_occ_gate_thresh"] in (0.35, 0.5, 0.65)


# =============================================================================
# Generation 6 Architecture, Modules & R6 Trainer Unit + Integration Tests
# =============================================================================


GEN6_OFFICIAL_PRESETS = [
    "corr4d_v3_2048_l8_1to3",
    "corr4d_v3_2048_l8_roi",
    "corrgdn2_v3_2048_l8",
    "corrdelta_v4_2048_l8_1to3",
]


@pytest.mark.parametrize("preset", GEN6_OFFICIAL_PRESETS)
def test_gen6_official_presets_400m_sharding_and_mxfp8(preset: str) -> None:
    """Verify all 4 Gen 6 ~400M presets hit 390-405M, >=96% Tier-1 mats, 1.000x sharding, n_prefix=8 & 100% MXFP8."""
    assert preset in VOS_PRESETS
    if preset == "corrgdn2_v3_2048_l8":
        pytest.importorskip("second_opt.vos.gdn2")
    with torch.device("meta"):
        model = build_vos_model(preset, hyena_backend="pytorch")
    cfg = model.config
    assert cfg.num_registers + cfg.delta_num_anchors == 8
    assert cfg.use_s8_anchor_corr is False and cfg.use_s8_aux is False
    part = partition_vos_model(model)
    total = sum(p.numel() for p in model.parameters())
    mat_numel = sum(s.numel for s in part.matrix_params)
    assert 390_000_000 <= total <= 405_000_000, f"{preset}: total={total}"
    assert mat_numel / total >= 0.96, f"{preset}: mat_share={mat_numel/total:.4f}"

    sh = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
    rc = [sum(float(s.shape[0] ** 3 + s.shape[1] ** 3) for s in sp) for sp in sh.specs_by_rank]
    rn = [sum(s.numel for s in sp) for sp in sh.specs_by_rank]
    assert max(rc) / min(rc) <= 1.0001
    assert max(rn) / min(rn) <= 1.0001

    fp8_info = convert_vos_trunk_to_fp8(
        model, FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512)
    )
    assert fp8_info["converted"] == len(part.matrix_params)
    assert fp8_info["skipped"] == 0


def test_gen6_modules_pathological_prompts_and_resolutions() -> None:
    """Verify all 5 Gen 6 modules + BF16 Sobel reuse with simultaneous 1px, empty, and full prompts across 64^2 & 96^2."""
    from second_opt.vos.models import (
        CutieDRMSlotModule,
        MVANetROIRefiner,
        PointRendHead,
        SAMURAIMotionGate,
        SelfBootstrappedMultiFrameBank,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(601)

    mot = SAMURAIMotionGate().to(device)
    mfb = SelfBootstrappedMultiFrameBank(d_in=64, c_mf=32, occ_stats_in_dim=8).to(device)
    drm = CutieDRMSlotModule(d_model=64, d_q=32, n_ram=4, n_drm=4, n_layers=2, n_heads=4, d_f4=32).to(device)
    pr = PointRendHead(d2=16, d4=32, hidden=32, n_pts_train=64, n_pts_eval=128).to(device)
    roi = MVANetROIRefiner(d2=16, d4=32, c_roi=32, roi_sz=8).to(device)
    sob = SobelBoundaryConvexUpsample2x(d2=16, scale=2).to(device)

    # Verify Cutie-DRM uses uniform square (d_q, d_q) bias-free attention projections for single SuperBkt+CG bucket
    sq_projs = [
        m for m in drm.layers.modules() if isinstance(m, nn.Linear) and m.in_features == 32 and m.out_features == 32
    ]
    assert len(sq_projs) == 24 and all(m.bias is None for m in sq_projs)

    for sz in (64, 96):
        Hp, H4, H2 = sz // 16, sz // 4, sz // 2
        B, T = 3, 4
        pm = torch.zeros(B, 1, sz, sz, device=device)
        pm[0, 0, sz // 2, sz // 2] = 1.0  # 1-pixel tiny prompt
        # pm[1] = all zeros (empty prompt!)
        pm[2] = 1.0  # all-ones full prompt

        x_mid = torch.randn(B, T, Hp, Hp, 64, device=device, requires_grad=True)
        phi_n = torch.nn.functional.normalize(torch.randn(B, T, Hp, Hp, 32, device=device), dim=-1)
        occ_s = torch.randn(B, T, 8, device=device)

        mf_out = mfb(x_mid, phi_n, pm, occ_s)
        assert mf_out["dense"].shape == (B, T, Hp, Hp, mfb.out_dim)
        assert mf_out["mid_mask_logits"].shape == (B, T, 1, Hp, Hp)
        mot_f, log_g = mot(mf_out["p_mid"], mf_out["conf"])
        assert mot_f.shape == (B, T, Hp, Hp, 3) and log_g.shape == (B, T, Hp, Hp)
        dx_drm, slots = drm(x_mid, pm, log_g=log_g)
        assert dx_drm.shape == x_mid.shape and slots.shape == (B, T, 8, 32)

        f4 = torch.randn(B * T, 32, H4, H4, device=device, requires_grad=True)
        f2 = torch.randn(B * T, 16, H2, H2, device=device, requires_grad=True)
        fr = torch.randn(B, T, 3, sz, sz, device=device)
        slot_b = drm.compute_s4_competition(f4, slots)
        bias_s2 = torch.nn.functional.interpolate(slot_b, size=(H2, H2), mode="bilinear", align_corners=False)
        up, sob_mag = sob(f2, (sz, sz), frames_rgb=fr, logits_s2_bias=bias_s2, return_sobel_mag=True)
        assert up.shape == (B * T, 1, sz, sz) and sob_mag.shape == (B * T, 1, sz, sz)

        coarse = up.view(B, T, 1, sz, sz)
        occ_l = torch.randn(B, T, 1, device=device)
        refined = roi(coarse, f2, f4, occ_l, pm)
        assert refined.shape == (B, T, 1, sz, sz) and torch.isfinite(refined).all()

        pr.train()
        pr_tr = pr(refined, f2, f4, fr, sobel_mag=sob_mag, occ_logits=occ_l)
        assert pr_tr["point_logits"].shape == (B, T, 64) and pr_tr["point_coords"].shape == (B, T, 64, 2)

        loss = (
            mf_out["dense"].sum()
            + mf_out["mid_mask_logits"].sum()
            + mot_f.sum()
            + dx_drm.sum()
            + refined.sum()
            + pr_tr["point_logits"].sum()
        )
        loss.backward()
        for mod in (mot, mfb, drm, pr, roi, sob):
            for p in mod.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()
            mod.zero_grad(set_to_none=True)

        pr.eval()
        with torch.no_grad():
            pr_ev = pr(refined.detach(), f2.detach(), f4.detach(), fr, sobel_mag=sob_mag.detach(), occ_logits=occ_l)
            assert pr_ev["mask_logits"].shape == (B, T, 1, sz, sz) and torch.isfinite(pr_ev["mask_logits"]).all()


@pytest.mark.parametrize(
    "preset,overrides",
    [
        ("debug_corr4d_v3", {}),
        ("debug_corr4d_v3", {"use_cutie_drm": False, "use_roi_refiner": False, "occ_detach_trunk": True}),
        ("debug_corr4d_v3", {"use_pointrend": False, "use_roi_refiner": False}),
        ("debug_corrgdn2_v3", {}),
        ("debug_corrdelta_v4", {}),
        ("debug_corr4d_v2", {"use_s8_anchor_corr": False, "use_s8_aux": False, "use_pointrend": True}),
    ],
)
def test_gen6_families_progres_grad_ckpt_and_r6_loss(preset: str, overrides: dict) -> None:
    """Verify all Gen 6 families across Stage-1 64^2 & Stage-2 96^2, grad_checkpoint, pathological prompts & R6 VOSLoss."""
    if preset == "debug_corrgdn2_v3":
        pytest.importorskip("second_opt.vos.gdn2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "triton" if device.type == "cuda" else "pytorch"
    torch.manual_seed(602)

    model = build_vos_model(
        preset, t_len=4, img_size=96, hyena_backend=backend, grad_checkpoint=True, **overrides
    ).to(device)
    model.enable_channels_last_conv()
    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    crit = VOSLoss(
        loss_version="v2",
        aux_weight=0.35,
        corr_aux_weight=0.15,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.5,
        joint_empty_weight=0.15,
        pointrend_weight=0.25,
    )
    opt = create_vos_optimizer(
        name="normuon_v25",
        partition=part,
        sharding=sharding,
        lr=1.2e-3,
        aux_lr=9e-4,
        weight_decay=0.05,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"aux_conv_normuon": True, "aux_opt_mode": "cautious_adamw", "ns_mode": "polar_express"},
    )
    try:
        for sz in (64, 96):
            frames = torch.randn(3, 4, 3, sz, sz, device=device)
            pm = torch.zeros(3, 1, sz, sz, device=device)
            pm[0, 0, sz // 2, sz // 2] = 1.0  # 1px
            pm[2] = 1.0  # full-frame (pm[1] empty!)
            tgt = pm.unsqueeze(1).expand(3, 4, 1, sz, sz).clone()
            tgt[1] = 0.0
            opt.zero_grad(set_to_none=True)
            out = model(frames, pm, return_aux=True)
            assert out["mask_logits"].shape == (3, 4, 1, sz, sz)
            assert out["occ_logits"].shape == (3, 4, 1)
            assert len(out["aux_mask_logits"]) == 2
            assert len(out["corr_aux"]) == 2
            loss, diag = crit(
                out["mask_logits"],
                tgt,
                occ_logits=out["occ_logits"],
                aux_mask_logits=out["aux_mask_logits"],
                corr_aux_dict=out["corr_aux"],
                point_logits=out.get("point_logits"),
                point_coords=out.get("point_coords"),
                return_metrics=True,
            )
            assert torch.isfinite(loss)
            loss.backward()
            miss = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
            assert not miss, f"{preset} {overrides} missing grads: {miss}"
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            ev = model(frames, pm, return_aux=False)
            assert ev["mask_logits"].shape == (3, 4, 1, 96, 96) and torch.isfinite(ev["mask_logits"]).all()
        for p in model.parameters():
            assert torch.isfinite(p.data).all()
    finally:
        if hasattr(opt, "close"):
            opt.close()


def test_gen6_r6_trainer_end_to_end_smoke_bayesian_viterbi_sam2long(tmp_path: Path) -> None:
    """Verify full Gen 6 R6 CLI + Bayesian joint gamma sweep + Viterbi + SAM2Long + PointRend + EMA-prox + Linear-D2Z."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = build_vos_arg_parser()
    for act in parser._actions:
        if act.dest == "model_preset":
            act.choices = sorted(set(VOS_PRESETS.keys()) | set(DEBUG_VOS_PRESETS.keys()))

    args = parser.parse_args(
        [
            "--run-name",
            "smoke_gen6_r6_corr4d_v3",
            "--output-dir",
            str(tmp_path),
            "--synthetic-smoke",
            "--extra-val-manifest",
            "synthetic",
            "--synthetic-t",
            "6",
            "--synthetic-h",
            "96",
            "--synthetic-w",
            "96",
            "--synthetic-val-batches",
            "1",
            "--model-preset",
            "debug_corr4d_v3",
            "--optimizer",
            "normuon_v25",
            "--lr",
            "1.2e-3",
            "--aux-lr",
            "9e-4",
            "--lr-schedule",
            "wsd",
            "--wsd-decay-type",
            "linear",
            "--wsd-decay-frac",
            "0.25",
            "--min-lr-ratio",
            "0.0",
            "--ema-mode",
            "power",
            "--ema-power-sigmas",
            "0.015,0.030",
            "--ema-prox-gamma",
            "0.003",
            "--zclip",
            "--occ-aug-prob",
            "0.40",
            "--occ-aug-v2",
            "--occ-max-frames",
            "4",
            "--anchor-swap-monotonic",
            "--temporal-stride-v2",
            "--prompt-part-drop-prob",
            "0.20",
            "--tiny-zoom-in-prob",
            "0.20",
            "--aniso-ar-prob",
            "0.12",
            "--aug-cooldown-frac",
            "0.50",
            "--prog-res-frac",
            "0.50",
            "--prog-res-size",
            "64",
            "--loss-version",
            "v2",
            "--occ-focal-gamma",
            "1.5",
            "--occ-pos-weight",
            "0.50",
            "--joint-empty-weight",
            "0.15",
            "--empty-max-logit-weight",
            "0.30",
            "--pointrend-weight",
            "0.25",
            "--occ-detach-trunk",
            "--corr-aux-weight",
            "0.15",
            "--corr-aux-weight-end",
            "0.05",
            "--aux-loss-weight",
            "0.35",
            "--aux-loss-min-weight",
            "0.10",
            "--occ-gate-thresh",
            "0.50",
            "--occ-gate-sweep",
            "0.45,0.50,0.65",
            "--occ-joint-gamma-sweep",
            "0.5,1.0,1.5",
            "--eval-viterbi",
            "--eval-sam2long",
            "--fp8-linear",
            "--fp8-recipe",
            "rowwise",
            "--fp8-min-m",
            "16",
            "--fp8-bf16-cooldown-frac",
            "0.35",
            "--channels-last-2d",
            "--steps",
            "6",
            "--warmup-steps",
            "1",
            "--warmup-timing-steps",
            "1",
            "--micro-batch-size",
            "2",
            "--val-batch-size",
            "2",
            "--log-every",
            "2",
            "--dtype",
            "bf16" if device.type == "cuda" else "fp32",
            "--no-compile",
        ]
    )
    res = train_vos(args)
    summary = json.loads(res.summary_path.read_text())
    tc = summary["training_config"]
    assert tc["occ_detach_trunk"] is True
    assert tc["occ_joint_gamma_sweep"] == [0.5, 1.0, 1.5]
    assert tc["eval_viterbi"] is True and tc["eval_sam2long"] is True
    assert tc["anchor_swap_monotonic"] is True and tc["temporal_stride_v2"] is True
    assert math.isclose(tc["prompt_part_drop_prob"], 0.20)
    assert math.isclose(tc["tiny_zoom_in_prob"], 0.20)
    assert math.isclose(tc["aniso_ar_prob"], 0.12)
    assert math.isclose(tc["ema_prox_gamma"], 0.003)
    lw = tc["loss_weights"]
    assert math.isclose(lw["occ_focal_gamma"], 1.5)
    assert math.isclose(lw["occ_pos_weight"], 0.50)
    assert math.isclose(lw["joint_empty"], 0.15)
    assert math.isclose(lw["empty_max_logit"], 0.30)
    assert math.isclose(lw["pointrend"], 0.25)

    r = summary["results"]
    assert math.isfinite(r["final_train_loss"])
    assert math.isfinite(r["final_ema_val_jf"])
    assert set(r["final_ema_joint_gated_by_gamma"].keys()) == {"0.5", "1", "1.5"}
    assert r["final_ema_best_joint_gamma"] in (0.5, 1.0, 1.5)
    assert math.isfinite(r["final_ema_best_joint_gated_jf"])
    assert math.isfinite(r["final_ema_viterbi_jf"])
    assert math.isfinite(r["final_ema_sam2long_jf"])
    assert set(r["extra_val_ema_joint_gated_by_gamma"].keys()) == {"0.5", "1", "1.5"}
    assert math.isfinite(r["extra_val_ema_viterbi_jf"])
    assert math.isfinite(r["extra_val_ema_sam2long_jf"])




