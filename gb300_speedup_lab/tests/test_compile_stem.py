"""Comprehensive pytest parity, gradcheck, graph-break, and zero-recompile test suite
for `gb300_speedup_lab/compile_stem/` (Milestones 1, 2, and 3).

Run on GB300 GPU 1 via:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_compile_stem.py
"""

from __future__ import annotations

import copy
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.ddp_calib_helpers import (
    SelfCalibratingStepBudget,
    build_ddp_kwargs,
    clean_calib_cache_key,
    estimate_ddp_bucket_plan,
    recommended_ddp_bucket_cap_mb,
    warmup_prefetcher_pre_barrier,
)
from gb300_speedup_lab.compile_stem.regional_compile import (
    CompilableVOSLoss,
    apply_regional_compile,
    configure_dynamo_for_regional_compile,
    eval_eager_guard,
    make_compilable_vos_loss,
    patch_channels_last_1x1,
)
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8, set_fp8_enabled
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import build_vos_model, partition_vos_model

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GB300 GPU 1")


def _dynamo_compile_count() -> int:
    """Return total PyTorch 2.15 Dynamo + AOTAutograd compilations across all regions."""
    c = torch._dynamo.utils.counters
    return int(c["stats"]["unique_graphs"]) + int(c["aot_autograd"]["total"])


def _make_synthetic_vos_batch(
    B: int,
    T: int,
    H: int,
    W: int,
    device: torch.device,
    *,
    seed: int = 42,
    include_empty_frame: bool = True,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    frames = torch.randn((B, T, 3, H, W), generator=g, dtype=torch.float32).to(device=device)
    yy = torch.linspace(-1.0, 1.0, H).view(1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W).view(1, 1, 1, W)
    prompt = (((yy - 0.1) ** 2 + (xx + 0.15) ** 2) < 0.08).to(torch.float32).expand(B, 1, H, W).clone()
    targets = torch.zeros((B, T, 1, H, W), dtype=torch.float32)
    for t in range(T):
        if include_empty_frame and t == T - 1:
            continue
        shift = 0.05 * t
        targets[:, t] = (((yy - (0.1 + shift)) ** 2 + (xx + 0.15 - shift) ** 2) < 0.08).to(torch.float32)
    valid = torch.ones((B, T), dtype=torch.bool)
    weights = torch.ones((B,), dtype=torch.float32)
    return {
        "frames": frames,
        "prompt_mask": prompt.to(device=device).contiguous(),
        "target_masks": targets.to(device=device).contiguous(),
        "valid_frame_mask": valid.to(device=device),
        "sample_weights": weights.to(device=device),
    }


# =============================================================================
# Milestone 1 — CPU Unit Tests (DDP Bucketing & Calibration Helpers)
# =============================================================================


def test_m1_ddp_bucket_plan_and_recommendation() -> None:
    # Build synthetic 396M-like parameter list matching corrgdn2_v2_2048_l8 shape profile
    # 8 blocks x (4 * 2048^2 + 2 * 2048*7680) + ~10M aux
    class _Fake396M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem_w = nn.Parameter(torch.empty(2_500_000, device="meta"))
            for i in range(8):
                for r in ("wq", "wk", "wv", "wo"):
                    setattr(self, f"b{i}_{r}", nn.Parameter(torch.empty(2048, 2048, device="meta")))
                setattr(self, f"b{i}_w1", nn.Parameter(torch.empty(7680, 2048, device="meta")))
                setattr(self, f"b{i}_w2", nn.Parameter(torch.empty(2048, 7680, device="meta")))
            self.dec_w = nn.Parameter(torch.empty(8_000_000, device="meta"))

    fake = _Fake396M()
    p64 = estimate_ddp_bucket_plan(fake, bucket_cap_mb=64)
    p128 = estimate_ddp_bucket_plan(fake, bucket_cap_mb=128)
    p256 = estimate_ddp_bucket_plan(fake, bucket_cap_mb=256)

    assert p64.n_buckets > p128.n_buckets > p256.n_buckets
    assert 22 <= p64.n_buckets <= 32
    assert 10 <= p128.n_buckets <= 18
    assert 6 <= p256.n_buckets <= 11
    assert p128.total_bf16_wire_mb == pytest.approx(p64.total_bf16_wire_mb, rel=1e-4)

    rec = recommended_ddp_bucket_cap_mb(fake)
    assert rec in (128, 256)

    kw = build_ddp_kwargs(fake, bucket_cap_mb=rec, static_graph=True, device_id=0)
    assert kw["gradient_as_bucket_view"] is True
    assert kw["bucket_cap_mb"] == rec
    assert kw["static_graph"] is True
    assert kw.get("forward_sync_buffers", kw.get("broadcast_buffers")) is False


def test_m1_clean_calib_cache_key_strips_non_timing_opt_kwargs() -> None:
    def _spec(**overrides: Any) -> SimpleNamespace:
        base = dict(
            model_preset="corrgdn2_v2_2048_l8",
            optimizer="hyb_norokls_normuon_v3",
            micro_batch_size=4,
            grad_accum=1,
            compile_model=False,
            compile_mode="default",
            film_mode="none",
            optimizer_kwargs={
                "mlp_lr": 1.35e-3,
                "mlp_wd": 0.02,
                "aux_conv_lr": 9e-4,
                "aux_conv_wd": 0.01,
                "aux_corr_lr_scale": 1.5,
                "nesterov_alpha": 0.2,
                "mup_gamma": 1.0,
                "sketch_seed": 1337,
                "aux_conv_normuon": True,
                "rank": 128,
            },
            model_kwargs={},
            extra_args=[],
            channels_last_2d=True,
            compile_conv_heads=True,
            hyena_backend="auto",
            ema_mode="power",
            ema_power_sigmas="0.015,0.025,0.045",
            loss_version="v2",
            loss_kwargs={},
            aux_loss_weight=0.35,
            drop_path=0.0,
            occ_aug_prob=0.25,
            copy_paste_prob=0.15,
            tiny_zoom_prob=0.15,
            anchor_swap_prob=0.0,
            temporal_stride_prob=0.1,
            corr_aux_weight=0.15,
            fp8_linear=True,
            fp8_recipe="mxfp8",
            fp8_min_m=64,
            fp8_min_features=512,
            fp8_grad_dtype="e4m3",
            bucket_cap_mb=128,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    s1 = _spec()
    # Mutate ONLY non-timing LR/WD/alpha/seed keys -> MUST produce IDENTICAL key!
    s2 = _spec(
        optimizer_kwargs={
            "mlp_lr": 2.5e-3,
            "mlp_wd": 0.05,
            "aux_conv_lr": 5e-4,
            "aux_conv_wd": 0.0,
            "aux_corr_lr_scale": 2.0,
            "nesterov_alpha": 0.0,
            "mup_gamma": 0.5,
            "sketch_seed": 99999,
            "aux_conv_normuon": True,
            "rank": 128,
        }
    )
    assert clean_calib_cache_key(s1, nproc=8) == clean_calib_cache_key(s2, nproc=8)

    # Mutate timing-relevant keys -> MUST produce DIFFERENT keys!
    s_rank = _spec(
        optimizer_kwargs={**s1.optimizer_kwargs, "rank": 256},
    )
    assert clean_calib_cache_key(s1, nproc=8) != clean_calib_cache_key(s_rank, nproc=8)
    assert clean_calib_cache_key(s1, nproc=8, stage1_size=384) != clean_calib_cache_key(s1, nproc=8)
    assert clean_calib_cache_key(s1, nproc=8) != clean_calib_cache_key(_spec(bucket_cap_mb=256), nproc=8)


def test_m1_warmup_prefetcher_pre_barrier_order() -> None:
    events: list[str] = []

    class _MockPrefetcher:
        def __init__(self) -> None:
            self._prefetched: Any = None

        def _build_gpu_batch_async(self, block: bool = True) -> dict[str, str]:
            assert block is True
            events.append("prefetch_build")
            return {"batch": "warm_0"}

    pf = _MockPrefetcher()
    out = warmup_prefetcher_pre_barrier(
        pf,
        is_distributed=True,
        barrier_fn=lambda: events.append("barrier"),
        sync_cuda=False,
    )
    assert events == ["prefetch_build", "barrier"]
    assert pf._prefetched == {"batch": "warm_0"}
    assert out == {"batch": "warm_0"}


def test_m1_self_calibrating_step_budget() -> None:
    sched = SelfCalibratingStepBudget(target_budget_s=598.0, stage1_frac=0.40, fp8_cooldown_frac=0.10)
    est_total, s1_end = sched.update_check1(step=25, elapsed_wall_s=45.0, ms_s1=158.0)
    assert 2500 <= est_total <= 3600
    assert abs(s1_end - int(round(est_total * 0.40))) <= 1

    # Simulate Check 2 at s1_end + 15
    elapsed_at_c2 = 45.0 + (s1_end - 25) * 0.158 + 2.1 + 15 * 0.200
    final_steps = sched.update_check2(step=s1_end + 15, elapsed_wall_s=elapsed_at_c2, ms_s2=200.0)
    assert final_steps > s1_end + 100
    # Verify projected total wall time lands within +-2s of 598.0s
    rem_steps = final_steps - (s1_end + 15)
    cd_steps = int(round(final_steps * 0.10))
    proj_wall = elapsed_at_c2 + (rem_steps - cd_steps) * 0.200 + cd_steps * (0.200 * 1.045)
    assert abs(proj_wall - 598.0) < 2.5


# =============================================================================
# Milestone 1 — CUDA GB300 Tests (Regional Compile, 0 Graph Breaks, 0 Recompiles)
# =============================================================================


@requires_cuda
def test_m1_patch_channels_last_1x1_and_grad_strides() -> None:
    device = torch.device("cuda")
    model = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    part_before = partition_vos_model(model)
    param_ids_before = {id(p) for p in model.parameters()}

    n_conv = patch_channels_last_1x1(model)
    assert n_conv > 0
    assert {id(p) for p in model.parameters()} == param_ids_before
    # Partition must still cover 100% of parameters identically
    part_after = partition_vos_model(model)
    assert len(part_after.matrix_params) == len(part_before.matrix_params)

    # Check ALL 1x1 conv weights in stem/decoder/corr_enc/anchor_tok have channels_last memory format
    n_1x1_checked = 0
    for attr in ("stem", "decoder", "corr_enc", "anchor_tok"):
        mod = getattr(model, attr, None)
        if mod is None:
            continue
        for sub in mod.modules():
            if isinstance(sub, nn.Conv2d) and sub.weight.shape[2] == 1 and sub.weight.shape[3] == 1:
                assert sub.weight.is_contiguous(memory_format=torch.channels_last)
                n_1x1_checked += 1
    assert n_1x1_checked >= 8

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out["aux_mask_logits"]:
            loss = loss + 0.1 * a.float().square().mean()
    loss.backward()

    # Verify non-degenerate 1x1 conv gradients match weight channels_last strides (no reducer.cpp:337 copy!)
    checked_grads = 0
    for attr in ("stem", "decoder", "corr_enc"):
        mod = getattr(model, attr, None)
        if mod is None:
            continue
        for sub in mod.modules():
            if (
                isinstance(sub, nn.Conv2d)
                and sub.weight.shape[2] == 1
                and sub.weight.shape[3] == 1
                and sub.weight.shape[0] > 1
                and sub.weight.shape[1] > 1
                and sub.weight.grad is not None
            ):
                assert sub.weight.grad.stride() == sub.weight.stride(), (
                    f"Grad stride {sub.weight.grad.stride()} != weight stride {sub.weight.stride()} "
                    f"for shape {tuple(sub.weight.shape)}"
                )
                checked_grads += 1
    assert checked_grads >= 4


@requires_cuda
def test_m1_zero_graph_breaks_all_compiled_regions() -> None:
    torch._dynamo.reset()
    configure_dynamo_for_regional_compile()
    device = torch.device("cuda")
    model = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    patch_channels_last_1x1(model)
    # Patch _get_coords on AllPairsAnchorCostVolumeV2 (part of apply_regional_compile)
    from gb300_speedup_lab.compile_stem.regional_compile import (
        _gdn2_prologue_impl,
        _patch_anchor_cv_coords_for_compile,
    )

    _patch_anchor_cv_coords_for_compile(model)

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device)
    B, T, _, H, W = batch["frames"].shape

    # 1. Explain stem
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp_stem = torch._dynamo.explain(model.stem)(batch["frames"], batch["prompt_mask"])
    assert exp_stem.graph_break_count == 0, f"stem graph breaks: {exp_stem.break_reasons}"
    assert exp_stem.graph_count == 1

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f_s2, f_s4 = model.stem(batch["frames"], batch["prompt_mask"])

    # 2. Explain patch_embed
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp_pe = torch._dynamo.explain(model.patch_embed)(batch["frames"], batch["prompt_mask"])
    assert exp_pe.graph_break_count == 0, f"patch_embed graph breaks: {exp_pe.break_reasons}"
    assert exp_pe.graph_count == 1

    # 3. Explain anchor_tok.encode
    f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp_anc = torch._dynamo.explain(model.anchor_tok.encode)(f_s4_t0, batch["prompt_mask"])
    assert exp_anc.graph_break_count == 0, f"anchor_tok.encode graph breaks: {exp_anc.break_reasons}"
    assert exp_anc.graph_count == 1

    # 4. Explain corr_enc
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp_ce = torch._dynamo.explain(model.corr_enc)(f_s4)
    assert exp_ce.graph_break_count == 0, f"corr_enc graph breaks: {exp_ce.break_reasons}"
    assert exp_ce.graph_count == 1

    # 5. Explain mid_corr_block
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_tok = model.patch_embed(batch["frames"], batch["prompt_mask"])
        exp_mid = torch._dynamo.explain(model.mid_corr_block)(
            x_tok, batch["prompt_mask"], return_corr_aux=True
        )
    assert exp_mid.graph_break_count == 0, f"mid_corr_block graph breaks: {exp_mid.break_reasons}"
    assert exp_mid.graph_count == 1

    # 6. Explain decoder (with SobelBoundaryConvexUpsample2x + DualPathS4PromptSkip + aux!)
    taps = [x_tok for _ in range(len(model.tap_indices))]
    u_flow = torch.zeros((B, T, x_tok.shape[2], x_tok.shape[3], 2), device=device, dtype=torch.bfloat16)
    occ_stats = torch.zeros((B, T, 16), device=device, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp_dec = torch._dynamo.explain(model.decoder)(
            taps,
            f_s2,
            f_s4,
            (H, W),
            prompt_mask=batch["prompt_mask"],
            return_aux=True,
            frames_rgb=batch["frames"],
            u_flow_s16=u_flow,
            occ_stats=occ_stats,
        )
    assert exp_dec.graph_break_count == 0, f"decoder graph breaks: {exp_dec.break_reasons}"
    assert exp_dec.graph_count == 1

    # 7. Explain gdn2 prologue
    gdn2_mod = model.blocks[1].mixer
    Hp, Wp = x_tok.shape[2], x_tok.shape[3]
    x_cat = torch.randn((B, 8 + T * Hp * Wp, model.config.d_model), device=device, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp_gdn2 = torch._dynamo.explain(_gdn2_prologue_impl)(
            x_cat,
            gdn2_mod.gate_down.weight,
            gdn2_mod.gate_up.weight,
            gdn2_mod.gate_up.bias,
            gdn2_mod.vis_proj.weight,
            gdn2_mod.vis_proj.bias,
            gdn2_mod.salience_proj.weight,
            gdn2_mod.salience_proj.bias,
            T,
            Hp * Wp,
            8,
            gdn2_mod.n_heads,
            gdn2_mod.head_dim,
            bool(gdn2_mod.pin_t0_vis),
            None,
        )
    assert exp_gdn2.graph_break_count == 0, f"gdn2 prologue graph breaks: {exp_gdn2.break_reasons}"
    assert exp_gdn2.graph_count == 1

    # 8. Explain CompilableVOSLoss._core_forward (v2 with ALL terms active!)
    base_crit = VOSLoss(
        loss_version="v2",
        aux_weight=0.35,
        corr_aux_weight=0.15,
        ohem_top_frac=0.35,
        empty_max_logit_weight=0.25,
        boundary_tversky_weight=0.25,
        joint_empty_weight=0.10,
        lovasz_weight=0.35,
    )
    comp_crit = make_compilable_vos_loss(base_crit, device=device, compile_core=False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
    exp_loss = torch._dynamo.explain(comp_crit._core_forward)(
        out["mask_logits"],
        batch["target_masks"],
        out["occ_logits"],
        batch["valid_frame_mask"],
        None,
        batch["sample_weights"],
        out["aux_mask_logits"],
        out.get("corr_aux"),
        comp_crit._buf_corr_aux_weight,
        None,
        None,
        None,
        comp_crit._buf_pointrend_weight,
    )
    assert exp_loss.graph_break_count == 0, f"VOSLoss graph breaks: {exp_loss.break_reasons}"
    assert exp_loss.graph_count == 1


@requires_cuda
def test_m1_zero_recompiles_10_steps_anneal_fp8_cooldown_and_val_guard() -> None:
    torch._dynamo.reset()
    device = torch.device("cuda")

    model = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    # Enable FP8Linear on trunk blocks to exercise FP8 -> BF16 cooldown toggle!
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=32, min_dim=32)
    fp8_stats = convert_vos_trunk_to_fp8(model, fp8_cfg, min_in_features=32)
    assert fp8_stats["converted"] > 0

    base_crit = VOSLoss(
        loss_version="v2",
        aux_weight=0.35,
        corr_aux_weight=0.15,
        ohem_top_frac=0.35,
        empty_max_logit_weight=0.25,
        boundary_tversky_weight=0.25,
        joint_empty_weight=0.10,
        lovasz_weight=0.35,
    )
    model, criterion = apply_regional_compile(
        model,
        base_crit,
        mode="default",
        dynamic=False,
        fullgraph=True,
        compile_gdn2_prologue=True,
        patch_1x1_channels_last=True,
    )
    assert isinstance(criterion, CompilableVOSLoss)
    assert torch._dynamo.config.cache_size_limit == 64
    assert torch._dynamo.config.accumulated_cache_size_limit == 512
    assert torch._dynamo.config.optimize_ddp is False

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=7)

    # Step 1: cold compile
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
    loss, metrics = criterion(
        out["mask_logits"],
        batch["target_masks"],
        occ_logits=out["occ_logits"],
        valid_frame_mask=batch["valid_frame_mask"],
        sample_weights=batch["sample_weights"],
        aux_mask_logits=out["aux_mask_logits"],
        corr_aux_dict=out.get("corr_aux"),
        return_metrics=True,
    )
    loss.backward()
    model.zero_grad(set_to_none=True)
    assert "loss_total" in metrics and torch.isfinite(loss)

    # Snapshot Dynamo frame compile counters + dynamic cache sizes after Step 1 warmup
    compiles_after_step1 = _dynamo_compile_count()
    assert compiles_after_step1 > 0

    from second_opt.vos import hyena_nd as _hnd

    for step in range(2, 11):
        # Anneal ALL loss weights & OHEM ratio every step (both via setters AND direct attr!)
        prog = float(step - 1) / 10.0
        criterion.set_aux_weight(0.35 - 0.25 * prog)
        criterion.set_corr_aux_weight(0.15 - 0.10 * prog)
        criterion.set_ohem_top_frac(0.35 - 0.20 * prog)
        criterion.set_empty_max_logit_weight(0.25 - 0.15 * prog)
        criterion.boundary_tversky_weight = 0.25 - 0.10 * prog

        # Step 6: FP8 -> BF16 cooldown toggle (MUST trigger 0 recompiles!)
        if step == 6:
            set_fp8_enabled(model, False)

        # Before Step 8: run variable-aspect validation inside `eval_eager_guard`!
        if step == 8:
            dft_keys_before = set(_hnd._DFT_CACHE.keys())
            dft2d_keys_before = set(_hnd._SPATIAL_2D_DFT_CACHE.keys())
            rope_keys_before = {
                id(m): set(m._rope_tables.keys())
                for m in model.modules()
                if hasattr(m, "_rope_tables") and isinstance(m._rope_tables, dict)
            }

            model.eval()
            with torch.no_grad(), eval_eager_guard(model, extra_modules=[criterion]):
                for vh, vw, vt in ((96, 128, 4), (128, 96, 4), (112, 80, 3)):
                    vb = _make_synthetic_vos_batch(1, vt, vh, vw, device, seed=100 + vh)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        vout = model(vb["frames"], vb["prompt_mask"], return_aux=False)
                    vloss, _ = criterion(
                        vout["mask_logits"],
                        vb["target_masks"],
                        occ_logits=vout["occ_logits"],
                        valid_frame_mask=vb["valid_frame_mask"],
                        sample_weights=vb["sample_weights"],
                        return_metrics=False,
                    )
                    assert torch.isfinite(vloss)
            model.train()

            # Verify ZERO dynamic cache bloat after exiting eval_eager_guard!
            assert set(_hnd._DFT_CACHE.keys()) == dft_keys_before
            assert set(_hnd._SPATIAL_2D_DFT_CACHE.keys()) == dft2d_keys_before
            for m in model.modules():
                if id(m) in rope_keys_before:
                    assert set(m._rope_tables.keys()) == rope_keys_before[id(m)]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss, m_dict = criterion(
            out["mask_logits"],
            batch["target_masks"],
            occ_logits=out["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"],
            corr_aux_dict=out.get("corr_aux"),
            return_metrics=(step in (5, 10)),
        )
        loss.backward()
        model.zero_grad(set_to_none=True)
        assert torch.isfinite(loss)
        if step in (5, 10):
            assert "loss_ohem_bce" in m_dict and "loss_empty" in m_dict

    compiles_after_step10 = _dynamo_compile_count()
    assert compiles_after_step10 == compiles_after_step1, (
        f"Expected 0 recompiles across steps 2..10 (anneal + FP8->BF16 + var-res val), "
        f"got {compiles_after_step10 - compiles_after_step1} extra compiles!"
    )


@requires_cuda
def test_m1_compilable_vos_loss_numerical_and_grad_parity() -> None:
    torch._dynamo.reset()
    device = torch.device("cuda")

    # Deterministic check (lovasz_weight=0.0 eliminates torch.rand_like stream-order drift)
    for lv in ("v1", "v2"):
        base_crit = VOSLoss(
            loss_version=lv,
            aux_weight=0.30,
            corr_aux_weight=0.15,
            ohem_top_frac=0.35,
            empty_max_logit_weight=0.25,
            boundary_tversky_weight=0.20,
            joint_empty_weight=0.15,
            lovasz_weight=0.0,
        )
        comp_crit = make_compilable_vos_loss(base_crit, device=device, mode="default", dynamic=False, fullgraph=True)

        g = torch.Generator(device="cpu").manual_seed(123)
        logits_base = torch.randn((2, 4, 1, 64, 64), generator=g).to(device).requires_grad_(True)
        logits_comp = logits_base.detach().clone().requires_grad_(True)
        occ_base = torch.randn((2, 4, 1), generator=g).to(device).requires_grad_(True)
        occ_comp = occ_base.detach().clone().requires_grad_(True)
        aux_base = [torch.randn((2, 4, 1, 16, 16), generator=g).to(device).requires_grad_(True)]
        aux_comp = [aux_base[0].detach().clone().requires_grad_(True)]
        batch = _make_synthetic_vos_batch(2, 4, 64, 64, device, seed=99)

        for frac, aw, ew in ((0.35, 0.30, 0.25), (0.20, 0.15, 0.10)):
            base_crit.set_ohem_top_frac(frac)
            base_crit.set_aux_weight(aw)
            base_crit.set_empty_max_logit_weight(ew)
            comp_crit.set_ohem_top_frac(frac)
            comp_crit.set_aux_weight(aw)
            comp_crit.set_empty_max_logit_weight(ew)

            logits_base.grad = occ_base.grad = aux_base[0].grad = None
            logits_comp.grad = occ_comp.grad = aux_comp[0].grad = None

            l_ref, m_ref = base_crit(
                logits_base,
                batch["target_masks"],
                occ_logits=occ_base,
                valid_frame_mask=batch["valid_frame_mask"],
                sample_weights=batch["sample_weights"],
                aux_mask_logits=aux_base,
                return_metrics=True,
            )
            l_ref.backward()

            l_cmp, m_cmp = comp_crit(
                logits_comp,
                batch["target_masks"],
                occ_logits=occ_comp,
                valid_frame_mask=batch["valid_frame_mask"],
                sample_weights=batch["sample_weights"],
                aux_mask_logits=aux_comp,
                return_metrics=True,
            )
            l_cmp.backward()

            torch.testing.assert_close(l_cmp, l_ref, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(logits_comp.grad, logits_base.grad, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(occ_comp.grad, occ_base.grad, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(aux_comp[0].grad, aux_base[0].grad, rtol=1e-4, atol=1e-5)
            assert set(m_cmp.keys()) == set(m_ref.keys())
            for k in m_ref:
                assert abs(m_cmp[k] - m_ref[k]) < 1e-4, f"{lv} metric {k}: {m_cmp[k]} vs {m_ref[k]}"


@requires_cuda
def test_m1_corrgdn2_v2_2048_l8_compile_time_and_parity_384_512() -> None:
    """Verify REAL 396.59M `corrgdn2_v2_2048_l8` compile time (<20s) + exact fwd/bwd parity at 384^2 & 512^2!"""
    torch._dynamo.reset()
    device = torch.device("cuda")

    torch.manual_seed(0)
    eager_model = build_vos_model("corrgdn2_v2_2048_l8", t_len=8, img_size=512).to(device)
    patch_channels_last_1x1(eager_model)
    eager_model.train()

    # Exact weight-cloned copy for regional compile
    comp_model = copy.deepcopy(eager_model)

    base_crit = VOSLoss(
        loss_version="v2",
        aux_weight=0.35,
        corr_aux_weight=0.15,
        ohem_top_frac=0.25,
        empty_max_logit_weight=0.25,
        boundary_tversky_weight=0.25,
        lovasz_weight=0.0,  # Deterministic exact parity check
    )
    comp_model, comp_crit = apply_regional_compile(
        comp_model,
        copy.deepcopy(base_crit),
        mode="default",
        dynamic=False,
        fullgraph=True,
        compile_gdn2_prologue=True,
    )

    for res in (384, 512):
        batch = _make_synthetic_vos_batch(1, 8, res, res, device, seed=res)
        eager_model.zero_grad(set_to_none=True)
        comp_model.zero_grad(set_to_none=True)

        # Eager reference fwd + bwd
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_ref = eager_model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss_ref, _ = base_crit(
            out_ref["mask_logits"],
            batch["target_masks"],
            occ_logits=out_ref["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out_ref["aux_mask_logits"],
            corr_aux_dict=out_ref.get("corr_aux"),
            return_metrics=False,
        )
        loss_ref.backward()

        # Compiled fwd + bwd (time compile; FX-cached production compile target <20s)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_cmp = comp_model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss_cmp, _ = comp_crit(
            out_cmp["mask_logits"],
            batch["target_masks"],
            occ_logits=out_cmp["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out_cmp["aux_mask_logits"],
            corr_aux_dict=out_cmp.get("corr_aux"),
            return_metrics=False,
        )
        loss_cmp.backward()
        torch.cuda.synchronize()
        compile_s = time.perf_counter() - t0
        assert compile_s < 65.0, f"First compile at {res}^2 took {compile_s:.2f}s (> 65s cold ceiling!)"

        # Verify persistent FX-graph-cache compile latency (<20s target on warm FX cache!)
        if res == 512:
            torch._dynamo.reset()
            comp_model_cached = copy.deepcopy(eager_model)
            comp_model_cached, comp_crit_cached = apply_regional_compile(
                comp_model_cached,
                copy.deepcopy(base_crit),
                mode="default",
                dynamic=False,
                fullgraph=True,
                compile_gdn2_prologue=True,
            )
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_c = comp_model_cached(batch["frames"], batch["prompt_mask"], return_aux=True)
            loss_c, _ = comp_crit_cached(
                out_c["mask_logits"],
                batch["target_masks"],
                occ_logits=out_c["occ_logits"],
                valid_frame_mask=batch["valid_frame_mask"],
                sample_weights=batch["sample_weights"],
                aux_mask_logits=out_c["aux_mask_logits"],
                corr_aux_dict=out_c.get("corr_aux"),
                return_metrics=False,
            )
            loss_c.backward()
            torch.cuda.synchronize()
            fx_cached_s = time.perf_counter() - tc0
            assert fx_cached_s < 20.0, f"FX-cached compile at 512^2 took {fx_cached_s:.2f}s (> 20s target!)"
            del comp_model_cached, comp_crit_cached, out_c, loss_c

        # Forward output parity (BF16 autocast tolerances)
        torch.testing.assert_close(
            out_cmp["mask_logits"].float(), out_ref["mask_logits"].float(), rtol=5e-2, atol=5e-2
        )
        torch.testing.assert_close(
            out_cmp["occ_logits"].float(), out_ref["occ_logits"].float(), rtol=5e-2, atol=5e-2
        )
        torch.testing.assert_close(loss_cmp, loss_ref, rtol=1e-2, atol=1e-2)

        # Gradient parity across compiled & eager regions (stem, patch_embed, anchor_tok, corr_enc, mid_corr, blocks, decoder)
        checked_prefixes: set[str] = set()
        ref_params = dict(eager_model.named_parameters())
        cmp_params = dict(comp_model.named_parameters())
        assert set(ref_params.keys()) == set(cmp_params.keys())
        region_g_ref: dict[str, list[torch.Tensor]] = {}
        region_g_cmp: dict[str, list[torch.Tensor]] = {}
        for name, p_ref in ref_params.items():
            p_cmp = cmp_params[name]
            if p_ref.grad is None:
                assert p_cmp.grad is None, f"Unexpected grad on {name}"
                continue
            assert p_cmp.grad is not None, f"Missing grad on {name}"
            g_ref = p_ref.grad.float()
            g_cmp = p_cmp.grad.float()
            assert torch.isfinite(g_cmp).all(), f"Non-finite grad on {name}"
            prefix = name.split(".")[0]
            checked_prefixes.add(prefix)
            region_g_ref.setdefault(prefix, []).append(g_ref.reshape(-1))
            region_g_cmp.setdefault(prefix, []).append(g_cmp.reshape(-1))

        for expected_region in ("stem", "patch_embed", "anchor_tok", "corr_enc", "mid_corr_block", "blocks", "decoder"):
            assert expected_region in checked_prefixes, f"No grad verified for {expected_region}"
            vr = torch.cat(region_g_ref[expected_region])
            vc = torch.cat(region_g_cmp[expected_region])
            cos = torch.nn.functional.cosine_similarity(vr.unsqueeze(0), vc.unsqueeze(0)).item()
            norm_rel = abs(vc.norm().item() - vr.norm().item()) / max(vr.norm().item(), 1e-6)
            assert cos > 0.97, f"Region {expected_region} @ {res}^2 grad cosine={cos:.5f} (< 0.97)"
            assert norm_rel < 0.05, f"Region {expected_region} @ {res}^2 grad norm rel_err={norm_rel:.4f} (>= 0.05)"

    # Verify 0 recompiles on steady-state repeat at 512^2 (re-warm comp_model once after reset above, then verify +0!)
    comp_model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_w = comp_model(batch["frames"], batch["prompt_mask"], return_aux=True)
    loss_w, _ = comp_crit(
        out_w["mask_logits"],
        batch["target_masks"],
        occ_logits=out_w["occ_logits"],
        valid_frame_mask=batch["valid_frame_mask"],
        sample_weights=batch["sample_weights"],
        aux_mask_logits=out_w["aux_mask_logits"],
        corr_aux_dict=out_w.get("corr_aux"),
        return_metrics=False,
    )
    loss_w.backward()

    compiles_before = _dynamo_compile_count()
    comp_crit.set_aux_weight(0.20)
    comp_crit.set_ohem_top_frac(0.18)
    comp_model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_s2 = comp_model(batch["frames"], batch["prompt_mask"], return_aux=True)
    loss_s2, _ = comp_crit(
        out_s2["mask_logits"],
        batch["target_masks"],
        occ_logits=out_s2["occ_logits"],
        valid_frame_mask=batch["valid_frame_mask"],
        sample_weights=batch["sample_weights"],
        aux_mask_logits=out_s2["aux_mask_logits"],
        corr_aux_dict=out_s2.get("corr_aux"),
        return_metrics=False,
    )
    loss_s2.backward()
    assert _dynamo_compile_count() == compiles_before


@requires_cuda
def test_m1_exact_fp32_grad_parity_and_zero_weight_nan_guard() -> None:
    """Prove ZERO math bugs across all compiled regions in FP32 (<2e-3 rel err) and zero-weight NaN guard."""
    torch._dynamo.reset()
    device = torch.device("cuda")
    torch.manual_seed(11)
    eager_m = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    patch_channels_last_1x1(eager_m)
    comp_m = copy.deepcopy(eager_m)

    base_crit = VOSLoss(
        loss_version="v2",
        aux_weight=0.35,
        corr_aux_weight=0.15,
        ohem_top_frac=0.30,
        empty_max_logit_weight=0.25,
        boundary_tversky_weight=0.25,
        joint_empty_weight=0.10,
        lovasz_weight=0.0,
    )
    comp_m, comp_crit = apply_regional_compile(
        comp_m,
        copy.deepcopy(base_crit),
        mode="default",
        dynamic=False,
        fullgraph=True,
        compile_gdn2_prologue=True,
    )

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=55)
    # Run in strict FP32 (autocast disabled) to prove exact analytical parity without BF16 rounding noise
    with torch.amp.autocast("cuda", enabled=False):
        out_r = eager_m(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss_r, _ = base_crit(
            out_r["mask_logits"],
            batch["target_masks"],
            occ_logits=out_r["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out_r["aux_mask_logits"],
            corr_aux_dict=out_r.get("corr_aux"),
            return_metrics=False,
        )
        loss_r.backward()

        out_c = comp_m(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss_c, _ = comp_crit(
            out_c["mask_logits"],
            batch["target_masks"],
            occ_logits=out_c["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out_c["aux_mask_logits"],
            corr_aux_dict=out_c.get("corr_aux"),
            return_metrics=False,
        )
        loss_c.backward()

    torch.testing.assert_close(out_c["mask_logits"], out_r["mask_logits"], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(out_c["occ_logits"], out_r["occ_logits"], rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(loss_c, loss_r, rtol=1e-3, atol=1e-4)

    cmp_params = dict(comp_m.named_parameters())
    for name, p_r in eager_m.named_parameters():
        p_c = cmp_params[name]
        if p_r.grad is None:
            assert p_c.grad is None
            continue
        assert p_c.grad is not None
        rel = (p_c.grad - p_r.grad).norm() / p_r.grad.norm().clamp_min(1e-6)
        mabs = (p_c.grad - p_r.grad).abs().max()
        assert rel.item() < 5e-3 or mabs.item() < 1e-4, (
            f"FP32 grad mismatch on {name}: rel={rel.item():.5f} mabs={mabs.item():.3e}"
        )

    # Zero-weight NaN guard: aux_weight=0 & corr_aux_weight=0 MUST skip aux/corr_aux branches completely!
    crit_zero = make_compilable_vos_loss(
        VOSLoss(loss_version="v2", aux_weight=0.0, corr_aux_weight=0.0, pointrend_weight=0.0, lovasz_weight=0.0),
        device=device,
        compile_core=True,
    )
    ml = torch.randn((2, 4, 1, 64, 64), device=device, requires_grad=True)
    nan_aux = [torch.full((2, 4, 1, 16, 16), float("nan"), device=device)]
    nan_corr = {"p_fwd": torch.full((2, 4, 16, 16), float("nan"), device=device)}
    b64 = _make_synthetic_vos_batch(2, 4, 64, 64, device, seed=12)
    l_z, _ = crit_zero(
        ml,
        b64["target_masks"],
        valid_frame_mask=b64["valid_frame_mask"],
        sample_weights=b64["sample_weights"],
        aux_mask_logits=nan_aux,
        corr_aux_dict=nan_corr,
        return_metrics=False,
    )
    l_z.backward()
    assert torch.isfinite(l_z) and torch.isfinite(ml.grad).all()


def test_060f16e_gen7ab_decoder_hooks_preserved() -> None:
    """CPU regression for `#322`: `devos_skip`, `iter_corr`, & `pixelshuffle_4x` preserved after decoder patches."""
    from gb300_speedup_lab.compile_stem.arch_speedups import patch_sobel_s4_pixelshuffle4x
    from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

    fr = torch.randn(1, 4, 3, 64, 64)
    pm = torch.zeros(1, 1, 64, 64)
    pm[:, :, 16:40, 16:40] = 1.0

    # 1. Native Gen 7A/7B preset (`use_pixelshuffle_4x=True`, `devos_skip`, `iter_corr`)
    m1 = build_vos_model(
        "debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2", t_len=4, img_size=64, hyena_backend="pytorch"
    )
    patch_fused_groupnorm_stem_decoder(m1)
    out1 = m1(fr, pm, return_aux=True)
    assert "pass1_mask_logits_s4" in out1 and "unc_logits" in out1
    (out1["mask_logits"].sum() + out1["pass1_mask_logits_s4"].sum() + out1["unc_logits"].sum()).backward()
    for sub_name in ("devos_skip", "iter_corr", "pixelshuffle_4x"):
        sub = getattr(m1.decoder, sub_name)
        assert sub is not None
        assert all(p.grad is not None for p in sub.parameters() if p.requires_grad)

    # 2. Same preset with `use_pixelshuffle_4x=False` under `fused_gn_gelu` & `patch_sobel_s4_pixelshuffle4x`
    for patch_fn in (patch_fused_groupnorm_stem_decoder, patch_sobel_s4_pixelshuffle4x):
        m = build_vos_model(
            "debug_corrgdn2_3to1_asym_mfbank_ps4x_ic2",
            t_len=4,
            img_size=64,
            hyena_backend="pytorch",
            use_pixelshuffle_4x=False,
        )
        patch_fn(m)
        out = m(fr, pm, return_aux=True)
        assert "pass1_mask_logits_s4" in out and "unc_logits" in out
        (out["mask_logits"].sum() + out["pass1_mask_logits_s4"].sum() + out["unc_logits"].sum()).backward()
        for sub_name in ("devos_skip", "iter_corr"):
            sub = getattr(m.decoder, sub_name)
            assert sub is not None
            assert all(p.grad is not None for p in sub.parameters() if p.requires_grad)


def test_eda7b58_kind_y_guards_compile_stem() -> None:
    """CPU regression for `#392` #3: `VOSHybridBlock(kind='Y')` guarded cleanly across `compile_stem`."""
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
        _run_flat_register_block,
        patch_flat_register_concat,
    )
    from gb300_speedup_lab.compile_stem.sprint_vos import (
        _run_dense_flat_block,
        _run_sparse_block,
        patch_sprint_vos,
    )
    from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
        TrunkCUDAGraphManager,
        _make_dense_flat_block_fn,
        _make_sprint_sparse_block_fn,
    )
    from second_opt.vos.models import CorrHyena4DV2, VOSHybridBlock, VOSModelConfig

    torch.manual_seed(7)
    B, T, Hp, Wp, C, R = 1, 4, 4, 4, 128, 4
    L_tok = T * Hp * Wp
    x_cat = torch.randn(B, R + L_tok, C, requires_grad=True)
    pm = torch.zeros(B, 1, Hp * 16, Wp * 16)
    pm[:, :, 16:40, 16:40] = 1.0

    # Real eda7b58 VOSHybridBlock(kind="Y") wrapping YaadETTTMemoryBlock
    blk_y = VOSHybridBlock(
        d_model=C,
        d_ff=256,
        kind="Y",
        l_cache=(T, Hp, Wp),
        head_dim=32,
        causal_temporal=True,
        yaad_heads=2,
        yaad_ns_steps=2,
    )
    blk_y.eval()
    ref_out = blk_y.forward_flat_registers(
        x_cat.detach(), grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm
    )

    # 1. Both fast forward_flat_registers and eager fallback paths match ref_out bit-exact
    o_flat, _ = _run_flat_register_block(
        blk_y, x_cat.detach(), (T, Hp, Wp), R, None, False, False, prompt_mask=pm
    )
    o_sp_dense, _ = _run_dense_flat_block(
        blk_y, x_cat.detach(), (T, Hp, Wp), R, None, False, False, prompt_mask=pm
    )
    torch.testing.assert_close(o_flat, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o_sp_dense, ref_out, rtol=1e-5, atol=1e-5)

    # Fallback path (simulating wrapper without forward_flat_registers) must dispatch to kind="Y", NOT FA3D!
    class _NoFlatWrapper(torch.nn.Module):
        def __init__(self, inner: VOSHybridBlock) -> None:
            super().__init__()
            self.kind = inner.kind
            self.norm1 = inner.norm1
            self.mixer = inner.mixer
            self.norm2 = inner.norm2
            self.mlp = inner.mlp
            self.drop_path = inner.drop_path

    w_y = _NoFlatWrapper(blk_y)
    w_y.eval()
    o_fb_flat, _ = _run_flat_register_block(
        w_y, x_cat.detach(), (T, Hp, Wp), R, None, False, False, prompt_mask=pm
    )
    o_fb_sp, _ = _run_dense_flat_block(
        w_y, x_cat.detach(), (T, Hp, Wp), R, None, False, False, prompt_mask=pm
    )
    torch.testing.assert_close(o_fb_flat, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(o_fb_sp, ref_out, rtol=1e-5, atol=1e-5)

    # 2. TrunkCUDAGraphManager & dense/sparse block fn guards on kind="Y"
    mgr = TrunkCUDAGraphManager(enabled=True)
    assert mgr.should_graph_block("H", is_sprint_sparse=False) is True
    assert mgr.should_graph_block("G", is_sprint_sparse=False) is True
    assert mgr.should_graph_block("A", is_sprint_sparse=False) is True
    assert mgr.should_graph_block("Y", is_sprint_sparse=False) is False
    assert mgr.should_graph_block("Y", is_sprint_sparse=True) is False

    cg_dense_fn = _make_dense_flat_block_fn(
        w_y, grid_thw=(T, Hp, Wp), R=R, need_v0=False, has_v0=False, touch_v_resid_zero=False
    )
    cg_out = cg_dense_fn((x_cat.detach(),), ())
    assert tuple(cg_out[0].shape) == (B, R + L_tok, C) and torch.isfinite(cg_out[0]).all()

    with pytest.raises(ValueError, match="kind"):
        _make_sprint_sparse_block_fn(
            blk_y, T=T, N=Hp * Wp, K_t=8, R=R, has_rope=False, need_v0=False, has_v0=False
        )
    with pytest.raises(ValueError, match="kind"):
        _run_sparse_block(
            blk_y,
            x_cat.detach(),
            T=T,
            N=Hp * Wp,
            K_t=8,
            R=R,
            cos_sub=None,
            sin_sub=None,
            v0=None,
            need_v0=False,
            use_ckpt=False,
        )

    # 3. End-to-end CorrHyena4DV2 with kind="Y" passes patch_flat_register_concat & patch_sprint_vos (dense + sparse)
    cfg_y = VOSModelConfig(
        d_model=128,
        n_layers=4,
        d_ff=256,
        head_dim=32,
        patch_size=16,
        img_size=64,
        t_len=4,
        hyena_backend="pytorch",
        layer_pattern=("H", "Y", "A", "A"),
        yaad_heads=2,
        yaad_ns_steps=2,
    )
    fr = torch.randn(1, 4, 3, 64, 64)
    m_flat = CorrHyena4DV2(cfg_y)
    assert patch_flat_register_concat(m_flat) is True
    out_m = m_flat(fr, pm, return_aux=False)
    assert tuple(out_m["mask_logits"].shape) == (1, 4, 1, 64, 64)
    out_m["mask_logits"].sum().backward()
    assert all(p.grad is not None for p in m_flat.blocks[1].mixer.parameters() if p.requires_grad)

    m_sp = CorrHyena4DV2(cfg_y)
    rep_sp = patch_sprint_vos(m_sp, keep_ratio=0.5, min_tokens_per_frame=8, active=True)
    assert rep_sp["all_middle_sparse"] is False
    # Sparse path: interior kind='Y' takes graceful dense detour without crashing into FA3D
    out_sp = m_sp(fr, pm, return_aux=False)
    assert tuple(out_sp["mask_logits"].shape) == (1, 4, 1, 64, 64)
    out_sp["mask_logits"].sum().backward()
    assert all(p.grad is not None for p in m_sp.blocks[1].mixer.parameters() if p.requires_grad)

    # Dense cooldown/eval path through _corrgdn2_sprint_forward
    m_sp.zero_grad(set_to_none=True)
    m_sp._sprint_cfg.active = False  # type: ignore[attr-defined]
    out_sp_d = m_sp(fr, pm, return_aux=False)
    assert tuple(out_sp_d["mask_logits"].shape) == (1, 4, 1, 64, 64)
    out_sp_d["mask_logits"].sum().backward()
    assert all(p.grad is not None for p in m_sp.blocks[1].mixer.parameters() if p.requires_grad)


def test_a077ac9_decoder_mid_dist_margin_compat() -> None:
    """Ensure Track-1 SimpleFPNSkipDecoder forward wrappers accept a077ac9 `mid_dist_margin=None`."""
    import inspect
    from gb300_speedup_lab.compile_stem.arch_speedups import _decoder_sobel_s4_ps_forward
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import _bf16_simple_fpn_decoder_forward

    for fn in (_bf16_simple_fpn_decoder_forward, _decoder_sobel_s4_ps_forward):
        params = inspect.signature(fn).parameters
        assert "mid_dist_margin" in params, f"{fn.__name__} missing mid_dist_margin kwarg"
        assert params["mid_dist_margin"].default is None





