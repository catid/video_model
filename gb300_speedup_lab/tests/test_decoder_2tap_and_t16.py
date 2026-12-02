"""Comprehensive pytest suite for Wave 2B: Arch #5 `2-Tap` Decoder & `T=16` Long-Horizon Scaling.

Verifies on GB300 (`sm_103`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
  1. `patch_two_tap_decoder` 400M parameter counts (~395.2M), exact `48` Tier-1 mats & `1.0000x`
     8-GPU ZeRO-1 sharding parity, optimizer `aux_conv` / `aux_no_wd` routing, zero `GroupNorm`
     in `tap_fuse`/`corr_enc`, and idempotency.
  2. Standalone `patch_two_tap_decoder` BF16 purity (zero FP32 leaks under autocast),
     `channels_last` stride preservation (both before & after `patch_channels_last_1x1`),
     DDP `find_unused_parameters=False` safety (`all(p.grad is not None)`) on BOTH `skip_aux0=True`
     and `skip_aux0=False`, and `#53` Inductor `sm_103` BF16 `amax` NaN guard under
     `apply_regional_compile(..., fullgraph=True)` with `occ_detach_trunk=False`!
  3. Order-independent composition of `patch_two_tap_decoder` with `patch_rmsnorm2d_stem_decoder`,
     `patch_sobel_s4_pixelshuffle4x`, and `patch_sprint_vos` (both forward & reverse call orders!).
  4. `compute_t16_token_geometry`: exact `T=16` sequence lengths (`L=16,392 @ 512^2`, `L=9,224 @ 384^2`),
     `AsymKV-FA3D` (`L_kv=4,872` / `2,744`, `3.36x` SDPA cut), `SPRINT-VOS` (`L_sub=8,712` / `4,904`,
     `3.54x` SDPA cut), and MXFP8 alignment metrics.
  5. `T=16` Long-Horizon Full-Stack Compile Parity (`build_t16_vos_model` + `2-Tap` + `PixelShuffle4x`
     + `SPRINT` + `MXFP8` + `P0-K2` + `P0-K3` + `gdn2_fast` + `channels_last_1x1` +
     `hyb_norokls_normuon_v3` + `regional_compile(fullgraph=True)`): **0 graph breaks**, **0 Dynamo
     recompiles** across `T=16` sparse training -> dense `T=16` cooldown -> BF16 cooldown ->
     variable-aspect & variable-`T` (`T=8` + `T=16`) `eval_eager_guard` + **0 VRAM leak**!
  6. Real `~396M` GB300 CUDA-event pilots:
     - Pilot A (`512^2, B=4, T=8`): `4-Tap` vs `2-Tap` latency & VRAM delta (stacked on SPRINT+MXFP8).
     - Pilot B (`512^2, B=2, T=16`): `Dense (L=16,392)` vs `AsymKV-FA3D (L_kv=4,872)` vs
       `SPRINT-VOS (L_sub=8,712)` latency & peak VRAM scaling proof!
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8, set_fp8_enabled
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import CorrHyena4DV2, build_vos_model, partition_vos_model
from second_opt.vos.train_vos import create_vos_optimizer

from gb300_speedup_lab.compile_stem.arch_speedups import (
    check_zero1_sharding_parity,
    patch_asymkv_fa3d,
    patch_sobel_s4_pixelshuffle4x,
)
from gb300_speedup_lab.compile_stem.decoder_2tap_and_t16 import (
    TwoTapDecoderReport,
    build_t16_vos_model,
    compute_t16_token_geometry,
    patch_two_tap_decoder,
)
from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
    ConvRMSAct,
    RMSNorm2D,
    patch_rmsnorm2d_stem_decoder,
)
from gb300_speedup_lab.compile_stem.sprint_vos import (
    PATTERN_SPRINT_2H2G4A,
    patch_sprint_vos,
    set_sprint_active,
)
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _dynamo_compile_count() -> int:
    stats = torch._dynamo.utils.counters.get("stats", {})
    aot = torch._dynamo.utils.counters.get("aot_autograd", {})
    return int(stats.get("unique_graphs", 0)) + int(aot.get("total", 0))


def _make_synthetic_vos_batch(
    B: int, T: int, H: int, W: int, device: torch.device, *, seed: int = 0
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    frames = torch.randn((B, T, 3, H, W), device=device, generator=g, dtype=torch.float32) * 0.5
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=device),
        torch.linspace(-1.0, 1.0, W, device=device),
        indexing="ij",
    )
    prompt_mask = ((yy.square() + xx.square()) < 0.25).float().view(1, 1, H, W).expand(B, 1, H, W).clone()
    target_masks = prompt_mask.unsqueeze(1).expand(B, T, 1, H, W).clone()
    valid_frame_mask = torch.ones((B, T), device=device, dtype=torch.float32)
    sample_weights = torch.ones((B,), device=device, dtype=torch.float32)
    return {
        "frames": frames,
        "prompt_mask": prompt_mask,
        "target_masks": target_masks,
        "valid_frame_mask": valid_frame_mask,
        "sample_weights": sample_weights,
    }


def _count_groupnorms(root: nn.Module) -> int:
    return sum(1 for m in root.modules() if isinstance(getattr(m, "_orig_mod", m), nn.GroupNorm))


# =============================================================================
# 1. Arch #5 2-Tap Decoder: 400M Param Counts, ZeRO-1 Parity, & Idempotency
# =============================================================================


def test_two_tap_decoder_400m_param_counts_zero1_and_optimizer_partition() -> None:
    with torch.device("meta"):
        m = build_vos_model("corrgdn2_v2_2048_l8")
        assert isinstance(m, CorrHyena4DV2)
        assert list(m.tap_indices) == [1, 3, 5, 7]
        assert len(m.decoder.tap_projs) == 4

        rep = patch_two_tap_decoder(m)
        assert isinstance(rep, TwoTapDecoderReport)
        assert rep.old_tap_indices == (1, 3, 5, 7)
        assert rep.new_tap_indices == (3, 7)
        assert list(m.tap_indices) == [3, 7]
        assert len(m.decoder.tap_projs) == 2
        assert len(m.decoder.aux_heads) == 1
        assert rep.params_removed > 1_100_000  # 2*2048*256 + 512*256 + GN biases
        assert isinstance(m.decoder.tap_fuse[0], ConvRMSAct)
        assert m.decoder.tap_fuse[0].conv.in_channels == 2 * m.decoder.dec_dim
        assert _count_groupnorms(m.decoder.tap_fuse) == 0
        assert _count_groupnorms(m.corr_enc) == 0

        # Exact 48 Tier-1 mats & 1.0000x 8-GPU ZeRO-1 sharding parity preserved!
        sh = check_zero1_sharding_parity(m, world_size=8)
        assert sh["n_matrix_params"] == 48
        assert sh["imbalance_ratio"] == 1.0 and sh["is_uniform"]
        assert abs(sh["total_params_m"] - 395.4) < 0.5

        # Optimizer partition parity: RMSNorm2D weight -> aux_no_wd, Conv2d weight -> aux_decay
        part = partition_vos_model(m)
        no_wd_ids = {id(p) for _, p in part.vos_aux_groups["aux_no_wd"]}
        decay_ids = {id(p) for _, p in part.vos_aux_groups["aux_decay"]}
        assert id(m.decoder.tap_fuse[0].norm.weight) in no_wd_ids
        assert id(m.decoder.tap_fuse[0].conv.weight) in decay_ids

        # Idempotent second call!
        rep2 = patch_two_tap_decoder(m)
        assert rep2.params_removed == 0
        assert rep2.new_tap_indices == (3, 7)


# =============================================================================
# 2. Standalone 2-Tap: BF16 Purity, Channels-Last, DDP Safety, & #53 NaN Guard
# =============================================================================


@requires_cuda
def test_two_tap_decoder_bf16_channels_last_ddp_and_inductor_nan_guard() -> None:
    torch._dynamo.reset()
    device = torch.device("cuda")
    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=13)

    # Test BOTH corr_mid_requery=True AND corr_mid_requery=False, with occ_detach_trunk=False
    # (the exact #53 Inductor sm_103 BF16 amax NaN trigger!), plus both channels_last patch orders!
    for mid_req in (True, False):
        m = build_vos_model(
            "debug_corrgdn2_v2",
            n_layers=8,
            layer_pattern=PATTERN_SPRINT_2H2G4A,
            t_len=4,
            img_size=128,
            corr_mid_requery=mid_req,
            occ_detach_trunk=False,
            grad_checkpoint=True,
        ).to(device)
        assert len(m.decoder.aux_heads) == 2

        # Apply patch_channels_last_1x1 BEFORE patch_two_tap_decoder on one branch, AFTER on the other!
        if mid_req:
            patch_channels_last_1x1(m)
            rep = patch_two_tap_decoder(m)
        else:
            rep = patch_two_tap_decoder(m)
            patch_channels_last_1x1(m)

        assert rep.patched_decoder_bf16 is True
        assert len(m.decoder.aux_heads) == 1
        assert m.decoder.tap_fuse[0].conv.weight.is_contiguous(memory_format=torch.channels_last)

        # Verify pure-BF16 output of tap_fuse under autocast (zero FP32 leak!)
        seen_dtypes: list[torch.dtype] = []
        h = m.decoder.tap_fuse.register_forward_hook(lambda _m, _i, o: seen_dtypes.append(o.dtype))
        m.train()
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(batch["frames"], batch["prompt_mask"], return_aux=True)
        h.remove()
        assert seen_dtypes == [torch.bfloat16], f"Expected pure BF16 tap_fuse output, got {seen_dtypes}"

        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out["aux_mask_logits"])
        )
        loss.backward()
        missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"corr_mid_requery={mid_req} DDP unused params: {missing}"
        for n, p in m.named_parameters():
            if p.requires_grad:
                assert torch.isfinite(p.grad).all(), f"Non-finite eager grad on {n}"

    # Standalone 2-Tap + regional_compile(fullgraph=True) with occ_detach_trunk=False (#53 regression!)
    m_cmp = build_vos_model(
        "debug_corrgdn2_v2",
        n_layers=8,
        layer_pattern=PATTERN_SPRINT_2H2G4A,
        t_len=4,
        img_size=128,
        corr_mid_requery=True,
        occ_detach_trunk=False,
        grad_checkpoint=True,
    ).to(device)
    patch_two_tap_decoder(m_cmp)
    patch_channels_last_1x1(m_cmp)
    m_cmp, crit = apply_regional_compile(
        m_cmp,
        VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
        mode="default",
        dynamic=False,
        fullgraph=True,
    )
    m_cmp.train()
    m_cmp.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_c = m_cmp(batch["frames"], batch["prompt_mask"], return_aux=True)
    loss_c, _ = crit(
        out_c["mask_logits"],
        batch["target_masks"],
        occ_logits=out_c["occ_logits"],
        valid_frame_mask=batch["valid_frame_mask"],
        sample_weights=batch["sample_weights"],
        aux_mask_logits=out_c["aux_mask_logits"],
        return_metrics=False,
    )
    loss_c.backward()
    assert torch.isfinite(loss_c)
    bad = [n for n, p in m_cmp.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not bad, f"Standalone 2-Tap regional_compile bad/NaN grads (#53 guard): {bad}"


# =============================================================================
# 3. Order-Independent Stacking: 2-Tap + RMSNorm2D + PixelShuffle4x + SPRINT
# =============================================================================


@requires_cuda
def test_two_tap_decoder_order_independent_composition() -> None:
    device = torch.device("cuda")
    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=29)

    for order in ("2tap_first", "2tap_last"):
        m = build_vos_model(
            "debug_corrgdn2_v2",
            n_layers=8,
            layer_pattern=PATTERN_SPRINT_2H2G4A,
            t_len=4,
            img_size=128,
            grad_checkpoint=True,
        ).to(device)
        if order == "2tap_first":
            patch_two_tap_decoder(m)
            patch_rmsnorm2d_stem_decoder(m, fuse_register_concat=False)
            patch_sobel_s4_pixelshuffle4x(m)
            patch_sprint_vos(m, keep_ratio=0.5, salient_frac=0.875)
        else:
            patch_sprint_vos(m, keep_ratio=0.5, salient_frac=0.875)
            patch_sobel_s4_pixelshuffle4x(m)
            patch_rmsnorm2d_stem_decoder(m, fuse_register_concat=False)
            patch_two_tap_decoder(m)

        assert list(m.tap_indices) == [3, 7]
        assert len(m.decoder.tap_projs) == 2
        assert getattr(m.decoder, "_sobel_s4_ps_patched", False) is True
        assert getattr(m, "_sprint_vos_patched", False) is True
        assert _count_groupnorms(m.decoder) == 0

        m.train()
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(batch["frames"], batch["prompt_mask"], return_aux=True)
        assert m._last_sprint_info["sparse_active"] is True
        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out["aux_mask_logits"])
        )
        loss.backward()
        missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"order={order} DDP unused params: {missing}"
        for n, p in m.named_parameters():
            if p.requires_grad:
                assert torch.isfinite(p.grad).all(), f"order={order} nonfinite grad on {n}"


# =============================================================================
# 4. T=16 Token Geometry, SDPA FLOP Cuts, & MXFP8 Alignment
# =============================================================================


def test_t16_token_geometry_and_mxfp8_alignment() -> None:
    g512 = compute_t16_token_geometry(B=2, T=16, img_size=512)
    assert g512["L_full"] == 16392
    assert g512["L_kv_asym"] == 4872
    assert g512["L_sub_sprint"] == 8712
    assert g512["asym_sdpa_speedup_theoretical"] > 3.35
    assert g512["sprint_sdpa_speedup_theoretical"] > 3.50
    assert g512["m4_full_aligned_32"] is True
    assert g512["m4_asym_kv_aligned_32"] is True
    assert g512["m4_sprint_aligned_32"] is True

    g384 = compute_t16_token_geometry(B=2, T=16, img_size=384)
    assert g384["L_full"] == 9224
    assert g384["L_kv_asym"] == 2744
    assert g384["L_sub_sprint"] == 4904
    assert g384["asym_sdpa_speedup_theoretical"] > 3.35
    assert g384["sprint_sdpa_speedup_theoretical"] > 3.50
    assert g384["m4_full_aligned_32"] is True
    assert g384["m4_asym_kv_aligned_32"] is True
    assert g384["m4_sprint_aligned_32"] is True

    # Verify build_t16_vos_model initializes l_cache=(16, Hp, Wp) on meta without OOM
    with torch.device("meta"):
        m16 = build_t16_vos_model(
            variant="sprint_2h4g2a",
            img_size=512,
            t_len=16,
            apply_rmsnorm2d=True,
            apply_two_tap=True,
            apply_pixelshuffle4x=True,
            apply_sprint=True,
        )
        assert m16.config.t_len == 16
        assert tuple(m16.blocks[0].mixer.l_cache) == (16, 32, 32)
        assert list(m16.tap_indices) == [3, 7]
        sh = check_zero1_sharding_parity(m16, world_size=8)
        assert sh["n_matrix_params"] == 48 and sh["imbalance_ratio"] == 1.0


# =============================================================================
# 5. T=16 Long-Horizon Full-Stack Compile Parity (0 Recompiles + 0 VRAM Leak)
# =============================================================================


@requires_cuda
def test_t16_long_horizon_compile_parity_and_cooldown_zero_recompiles() -> None:
    """Verify T=16 B=2 full stack (2-Tap + PixelShuffle4x + SPRINT + MXFP8 + P0K2/K3 + gdn2_fast +
    regional_compile) runs with 0 graph breaks, 0 Dynamo recompiles across cooldown + variable-T val,
    and 0 VRAM leak — including B=2 M%32==16 SWIZZLE_32_4_4 border padding!"""
    torch._dynamo.reset()
    device = torch.device("cuda")

    model = build_t16_vos_model(
        variant="sprint_2h2g4a",
        preset="debug_corrgdn2_v2",
        img_size=128,
        t_len=16,
        grad_checkpoint=True,
        apply_rmsnorm2d=True,
        apply_two_tap=True,
        apply_pixelshuffle4x=True,
        apply_sprint=True,
    ).to(device)
    assert tuple(model.blocks[0].mixer.l_cache) == (16, 8, 8)

    convert_vos_trunk_to_fp8(model, FP8Config(enabled=True, recipe="mxfp8", min_m=32, min_dim=32))
    patch_vos_mlp_fused_relu2(model)
    patch_trunk_fused_rmsnorm_mxfp8(model, fuse_norm2=True)
    n_gdn2 = patch_gdn2_fast(model)
    # `bb0530a` Gen 10: upstream GDN2 ctors already mark `_gdn2_fast_patched` (native fused prologue) -> 0 new installs.
    gdn2_mixers = [b.mixer for b in model.blocks if type(b.mixer).__name__ == "FrameChunkGatedDeltaNet2"]
    assert len(gdn2_mixers) == 2 and all(getattr(m, "_gdn2_fast_patched", False) for m in gdn2_mixers)
    assert n_gdn2 in (0, 2)
    patch_channels_last_1x1(model)

    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "mlp_lr": 0.001,
            "mlp_wd": 0.04,
            "aux_conv_lr": 0.001,
            "aux_conv_wd": 0.03,
            "aux_conv_normuon": True,
        },
    )
    model, crit = apply_regional_compile(
        model,
        VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
        mode="default",
        dynamic=False,
        fullgraph=True,
    )

    batch16 = _make_synthetic_vos_batch(2, 16, 128, 128, device, seed=161)
    c_steady = -1
    alloc_after_step1 = 0

    for step in range(6):
        if step == 3:
            # Dense T=16 WSD cooldown toggle -> MUST trigger 0 Dynamo recompiles!
            set_sprint_active(model, False)
        elif step == 4:
            # BF16 cooldown toggle -> MUST trigger 0 Dynamo recompiles!
            set_fp8_enabled(model, False)
        elif step == 5:
            # Variable-T (T=8 & T=16) and variable-aspect validation -> MUST trigger 0 Dynamo recompiles!
            model.eval()
            with eval_eager_guard(model), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for vt, vh, vw in ((8, 96, 112), (16, 112, 80)):
                    vb = _make_synthetic_vos_batch(1, vt, vh, vw, device, seed=vt + vh)
                    vout = model(vb["frames"], vb["prompt_mask"], return_aux=False)
                    assert vout["mask_logits"].shape == (1, vt, 1, vh, vw)
                    assert torch.isfinite(vout["mask_logits"]).all()
            model.train()

        opt.zero_grad(set_to_none=True)
        crit.set_aux_weight(max(0.05, 0.35 - 0.04 * step))
        crit.set_ohem_top_frac(max(0.15, 0.35 - 0.02 * step))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch16["frames"], batch16["prompt_mask"], return_aux=True)

        if step < 3:
            assert model._last_sprint_info["sparse_active"] is True
            assert model._last_sprint_info["L_sub"] == 8 + 64 + 15 * 32
        else:
            assert model._last_sprint_info["sparse_active"] is False
            assert model._last_sprint_info["L_sub"] == 8 + 16 * 64

        loss, _ = crit(
            out["mask_logits"],
            batch16["target_masks"],
            occ_logits=out["occ_logits"],
            valid_frame_mask=batch16["valid_frame_mask"],
            sample_weights=batch16["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"],
            return_metrics=False,
        )
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)

        if step == 0:
            c_steady = _dynamo_compile_count()
        else:
            assert _dynamo_compile_count() == c_steady, (
                f"Unexpected T=16 Dynamo recompile at step {step}: {_dynamo_compile_count()} != {c_steady}"
            )
        if step == 1:
            torch.cuda.synchronize()
            alloc_after_step1 = torch.cuda.memory_allocated(device)

    torch.cuda.synchronize()
    alloc_end = torch.cuda.memory_allocated(device)
    assert (alloc_end - alloc_after_step1) < 16 * 1024 * 1024


# =============================================================================
# 6. Real ~396M GB300 Pilots: 2-Tap (T=8) & T=16 (Dense vs AsymKV vs SPRINT)
# =============================================================================


def _cuda_time_fwd_bwd(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    warmup: int = 1,
    iters: int = 3,
) -> tuple[float, float]:
    model.train()
    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out["aux_mask_logits"])
        )
        loss.backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    times: list[float] = []
    for _ in range(iters):
        model.zero_grad(set_to_none=True)
        ev0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out["aux_mask_logits"])
        )
        loss.backward()
        ev1.record()
        torch.cuda.synchronize()
        times.append(float(ev0.elapsed_time(ev1)))
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    return sorted(times)[len(times) // 2], peak_gib


@requires_cuda
def test_two_tap_and_t16_real_400m_pilot_benchmark() -> None:
    """Real ~396M GB300 CUDA-event pilots: (A) 4-Tap vs 2-Tap @ 512^2 T=8, (B) T=16 Dense vs AsymKV vs SPRINT."""
    device = torch.device("cuda")

    # Pilot A: 512^2 B=4 T=8 — 4-Tap vs 2-Tap (on SPRINT + RMSNorm2D + MXFP8 + P0K2 + P0K3 + channels_last)
    b8 = _make_synthetic_vos_batch(4, 8, 512, 512, device, seed=801)
    with torch.device(device):
        m8 = build_t16_vos_model(
            variant="sprint_2h2g4a",
            img_size=512,
            t_len=8,
            grad_checkpoint=True,
            apply_rmsnorm2d=True,
            apply_two_tap=False,
            apply_pixelshuffle4x=False,
            apply_sprint=True,
        )
    convert_vos_trunk_to_fp8(m8, FP8Config(enabled=True, recipe="mxfp8"))
    patch_vos_mlp_fused_relu2(m8)
    patch_trunk_fused_rmsnorm_mxfp8(m8, fuse_norm2=True)
    patch_channels_last_1x1(m8)

    t4_ms, t4_gib = _cuda_time_fwd_bwd(m8, b8, device)
    patch_two_tap_decoder(m8)
    t2_ms, t2_gib = _cuda_time_fwd_bwd(m8, b8, device)
    print(
        f"\n[Pilot A: 396M 512^2 B=4 T=8 SPRINT+MXFP8] "
        f"4-Tap: {t4_ms:.2f} ms / {t4_gib:.2f} GiB | "
        f"2-Tap: {t2_ms:.2f} ms / {t2_gib:.2f} GiB | "
        f"Delta: {t2_ms - t4_ms:+.2f} ms, {t2_gib - t4_gib:+.2f} GiB"
    )
    assert t2_ms <= t4_ms + 1.5, f"Expected 2-Tap ({t2_ms:.2f} ms) <= 4-Tap ({t4_ms:.2f} ms)"
    assert t2_gib < t4_gib - 0.1, f"Expected 2-Tap VRAM ({t2_gib:.2f} GiB) < 4-Tap ({t4_gib:.2f} GiB) - 0.1"
    del m8, b8
    torch.cuda.empty_cache()

    # Pilot B: 512^2 B=2 T=16 — Dense (L=16,392) vs AsymKV (L_kv=4,872) vs SPRINT (L_sub=8,712)
    b16 = _make_synthetic_vos_batch(2, 16, 512, 512, device, seed=1601)
    with torch.device(device):
        m16 = build_t16_vos_model(
            variant="sprint_2h2g4a",
            img_size=512,
            t_len=16,
            grad_checkpoint=True,
            apply_rmsnorm2d=True,
            apply_two_tap=True,
            apply_pixelshuffle4x=True,
            apply_sprint=True,
        )
    convert_vos_trunk_to_fp8(m16, FP8Config(enabled=True, recipe="mxfp8"))
    patch_vos_mlp_fused_relu2(m16)
    patch_trunk_fused_rmsnorm_mxfp8(m16, fuse_norm2=True)
    patch_channels_last_1x1(m16)

    # 1. Dense T=16 (L=16,392)
    set_sprint_active(m16, False)
    dense16_ms, dense16_gib = _cuda_time_fwd_bwd(m16, b16, device)
    assert m16._last_sprint_info["L_sub"] == 16392

    # 2. SPRINT-VOS T=16 (L_sub=8,712)
    set_sprint_active(m16, True)
    sprint16_ms, sprint16_gib = _cuda_time_fwd_bwd(m16, b16, device)
    assert m16._last_sprint_info["L_sub"] == 8712

    # 3. AsymKV-FA3D T=16 (built cleanly pre-FP8: Dense Q L=16,392, Pooled KV L_kv=4,872)
    del m16
    torch.cuda.empty_cache()
    with torch.device(device):
        m16_asym = build_t16_vos_model(
            variant="sprint_2h2g4a",
            img_size=512,
            t_len=16,
            grad_checkpoint=True,
            apply_rmsnorm2d=True,
            apply_two_tap=True,
            apply_pixelshuffle4x=True,
            apply_asymkv=True,
            apply_sprint=False,
            asymkv_pool_mode="avg",
        )
    convert_vos_trunk_to_fp8(m16_asym, FP8Config(enabled=True, recipe="mxfp8"))
    patch_vos_mlp_fused_relu2(m16_asym)
    patch_trunk_fused_rmsnorm_mxfp8(m16_asym, fuse_norm2=True)
    patch_channels_last_1x1(m16_asym)
    asym16_ms, asym16_gib = _cuda_time_fwd_bwd(m16_asym, b16, device)
    del m16_asym, b16
    torch.cuda.empty_cache()

    print(
        f"\n[Pilot B: 396M 512^2 B=2 T=16 MXFP8+P0K2+P0K3+2-Tap+PS4x]\n"
        f"  Dense  (L=16,392): {dense16_ms:.2f} ms / {dense16_gib:.2f} GiB\n"
        f"  AsymKV (L_kv=4,872): {asym16_ms:.2f} ms / {asym16_gib:.2f} GiB "
        f"({asym16_ms - dense16_ms:+.2f} ms, {dense16_ms / asym16_ms:.3f}x)\n"
        f"  SPRINT (L_sub=8,712): {sprint16_ms:.2f} ms / {sprint16_gib:.2f} GiB "
        f"({sprint16_ms - dense16_ms:+.2f} ms, {dense16_ms / sprint16_ms:.3f}x)"
    )
    assert asym16_ms < dense16_ms - 15.0, (
        f"Expected AsymKV T=16 to save >15 ms vs Dense, got {asym16_ms:.2f} vs {dense16_ms:.2f}"
    )
    assert sprint16_ms < dense16_ms - 20.0, (
        f"Expected SPRINT T=16 to save >20 ms vs Dense, got {sprint16_ms:.2f} vs {dense16_ms:.2f}"
    )
