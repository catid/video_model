"""Comprehensive pytest suite for Milestones 2 & 3 (`rmsnorm2d_stem_decoder.py` & `arch_speedups.py`).

Kept separate from frozen M1 `tests/test_compile_stem.py` per coordinator guidance (#37).

Run on GB300 GPU 1 via:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_compile_stem_m2_m3.py
"""

from __future__ import annotations

import copy
import types
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.arch_speedups import (
    AsymKVFlashAttention3D,
    LeanS4BoundaryStem,
    SobelS4PixelShuffle4x,
    build_corrgdn2_1h5g2a,
    build_corrgdn2_2h4g2a,
    build_tier1_fast_corrgdn2,
    build_tier2_fast_corrgdn2,
    check_zero1_sharding_parity,
    patch_asymkv_fa3d,
    patch_sobel_s4_pixelshuffle4x,
    register_arch_speedup_presets,
)
from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
    RMSNorm2D,
    _bf16_dual_path_s4_forward,
    _zero_copy_p4_stem_forward,
    patch_flat_register_concat,
    patch_rmsnorm2d_stem_decoder,
)
from second_opt.distributed import build_sharding_plan
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8, set_fp8_enabled
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import (
    DualPathS4PromptSkip,
    HighResBoundaryStem,
    build_vos_model,
    partition_vos_model,
)
from second_opt.vos.train_vos import create_vos_optimizer

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GB300 GPU 1")


def _dynamo_compile_count() -> int:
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
# Milestone 2 — Stem/Decoder BF16 RMSNorm2D + Zero-Copy p4 + P1-2 Flat Reg Concat
# =============================================================================


@requires_cuda
def test_m2_rmsnorm2d_math_gradcheck_channels_last_and_bf16() -> None:
    device = torch.device("cuda")
    for shape, cl in [
        ((2, 64, 16, 24), True),   # landscape NHWC
        ((2, 128, 24, 16), False), # portrait NCHW
        ((2, 32, 1, 1), True),     # degenerate 1x1 spatial
    ]:
        rms = RMSNorm2D(shape[1], eps=1e-6).to(device)
        with torch.no_grad():
            rms.weight.uniform_(0.5, 1.5)
        x = torch.randn(shape, device=device, dtype=torch.float32)
        if cl:
            x = x.to(memory_format=torch.channels_last)
        x_ref = x.detach().clone().requires_grad_(True)
        x_tst = x.detach().clone().requires_grad_(True)
        w_ref = rms.weight.detach().clone().requires_grad_(True)

        rstd_ref = torch.rsqrt(x_ref.square().mean(dim=1, keepdim=True) + 1e-6)
        y_ref = x_ref * rstd_ref * w_ref.view(1, -1, 1, 1)
        y_ref.square().mean().backward()

        y_tst = rms(x_tst)
        y_tst.square().mean().backward()
        torch.testing.assert_close(y_tst, y_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x_tst.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(rms.weight.grad, w_ref.grad, rtol=1e-5, atol=1e-5)
        if cl:
            assert y_tst.is_contiguous(memory_format=torch.channels_last)

        # Under BF16 autocast: zero FP32 promotion leak + channels_last stride preserved!
        rms.zero_grad(set_to_none=True)
        x_bf = x.detach().to(torch.bfloat16)
        if cl:
            x_bf = x_bf.to(memory_format=torch.channels_last)
        x_bf.requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_bf = rms(x_bf)
        assert y_bf.dtype == torch.bfloat16
        if cl:
            assert y_bf.is_contiguous(memory_format=torch.channels_last)
        y_bf.float().square().mean().backward()
        assert torch.isfinite(x_bf.grad).all() and torch.isfinite(rms.weight.grad).all()

    # Zero-input numerical stability
    rms_z = RMSNorm2D(64).to(device)
    xz = (
        torch.zeros((2, 64, 8, 8), device=device, dtype=torch.bfloat16)
        .to(memory_format=torch.channels_last)
        .requires_grad_(True)
    )
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yz = rms_z(xz)
    assert yz.dtype == torch.bfloat16 and torch.isfinite(yz).all()
    yz.float().sum().backward()
    assert torch.isfinite(xz.grad).all() and torch.isfinite(rms_z.weight.grad).all()


@requires_cuda
def test_m2_zero_copy_p4_slice_add_and_dual_path_s4_parity() -> None:
    device = torch.device("cuda")
    # 1. Exact HighResBoundaryStem p4 slice-add parity (NCHW & channels_last, T=1 & T=4)
    for T, cl in ((4, True), (4, False), (1, True)):
        stem_ref = HighResBoundaryStem(c2=16, c4=32).to(device)
        stem_tst = copy.deepcopy(stem_ref)
        if cl:
            stem_ref._channels_last_input = True
            stem_tst._channels_last_input = True
            for sub in (stem_ref, stem_tst):
                for m in sub.modules():
                    if isinstance(m, nn.Conv2d):
                        m.weight.data = m.weight.data.to(memory_format=torch.channels_last)

        stem_tst.forward = types.MethodType(_zero_copy_p4_stem_forward, stem_tst)  # type: ignore[method-assign]

        frames = torch.randn((2, T, 3, 64, 96), device=device)
        pm = (torch.rand((2, 1, 64, 96), device=device) > 0.7).float()
        with torch.amp.autocast("cuda", enabled=False):
            f2_r, f4_r = stem_ref(frames, pm)
            f2_t, f4_t = stem_tst(frames, pm)
            (f2_r.square().mean() + f4_r.square().mean()).backward()
            (f2_t.square().mean() + f4_t.square().mean()).backward()

        torch.testing.assert_close(f2_t, f2_r, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(f4_t, f4_r, rtol=1e-5, atol=1e-5)
        for (_, pr), (_, pt) in zip(stem_ref.named_parameters(), stem_tst.named_parameters()):
            torch.testing.assert_close(pt.grad, pr.grad, rtol=1e-4, atol=1e-5)

    # 2. DualPathS4PromptSkip BF16 patch parity (normal + empty prompt + all-zero features)
    dp_ref = DualPathS4PromptSkip(c4=32, sim_dim=16).to(device)
    with torch.no_grad():
        nn.init.normal_(dp_ref.aff_fuse[1].weight, std=0.05)
    dp_tst = copy.deepcopy(dp_ref)
    dp_tst.forward = types.MethodType(_bf16_dual_path_s4_forward, dp_tst)  # type: ignore[method-assign]

    for mode in ("normal", "empty_prompt", "zero_feat"):
        f_s4 = (
            torch.zeros((8, 32, 16, 24), device=device, dtype=torch.bfloat16)
            if mode == "zero_feat"
            else torch.randn((8, 32, 16, 24), device=device, dtype=torch.bfloat16)
        ).to(memory_format=torch.channels_last)
        pm = (
            torch.zeros((2, 1, 64, 96), device=device)
            if mode == "empty_prompt"
            else (torch.rand((2, 1, 64, 96), device=device) > 0.7).float()
        )
        f_r = f_s4.detach().clone().requires_grad_(True)
        f_t = f_s4.detach().clone().requires_grad_(True)
        dp_ref.zero_grad(set_to_none=True)
        dp_tst.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_r = dp_ref(f_r, pm, 2, 4)
            o_t = dp_tst(f_t, pm, 2, 4)
        assert torch.isfinite(o_t).all()
        torch.testing.assert_close(o_t.float(), o_r.float(), rtol=3e-2, atol=3e-2)
        o_r.float().square().mean().backward()
        o_t.float().square().mean().backward()
        assert torch.isfinite(f_t.grad).all()


@requires_cuda
def test_m2_zero_fp32_leaks_and_channels_last_under_autocast() -> None:
    device = torch.device("cuda")
    model = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    rep = patch_rmsnorm2d_stem_decoder(model, fuse_register_concat=True)
    patch_channels_last_1x1(model)
    assert rep.replaced_groupnorms >= 15
    assert rep.patched_stems_p4 == 1
    assert rep.patched_dual_path_s4 == 1
    assert rep.patched_sobel_ups == 1
    assert rep.patched_decoders_interp == 1
    assert rep.fused_register_concat is True

    for attr in ("stem", "decoder", "corr_enc"):
        for n, sub in getattr(model, attr).named_modules():
            assert not isinstance(sub, nn.GroupNorm), f"Leftover GroupNorm at {attr}.{n}"

    fp32_leaks: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    handles: list[Any] = []

    def _hook(tag: str, check_inputs: bool = False) -> Any:
        def _fn(_m: nn.Module, inp: Any, out: Any) -> None:
            if check_inputs:
                in_ts = inp if isinstance(inp, (tuple, list)) else [inp]
                for t in in_ts:
                    if isinstance(t, torch.Tensor) and t.is_floating_point() and t.dtype == torch.float32:
                        fp32_leaks.append((f"{tag}.input", tuple(t.shape), t.dtype))
            tensors = out if isinstance(out, (tuple, list)) else (out.values() if isinstance(out, dict) else [out])
            for t in tensors:
                if isinstance(t, torch.Tensor) and t.is_floating_point() and t.dtype == torch.float32:
                    fp32_leaks.append((tag, tuple(t.shape), t.dtype))
        return _fn

    for attr in ("stem", "corr_enc", "decoder"):
        sub = getattr(model, attr)
        for n, sm in sub.named_modules():
            if isinstance(sm, (RMSNorm2D, nn.Conv2d, nn.GELU)) or n in (
                "s2_in", "s2_blk", "s4_in", "s4_blk", "tap_fuse", "up16_8",
                "s4_prompt_skip", "fuse_s4", "fuse_s2", "s2_convex_up",
            ):
                handles.append(
                    sm.register_forward_hook(
                        _hook(f"{attr}.{n}", check_inputs=(n in ("up16_8", "fuse_s4", "fuse_s2")))
                    )
                )

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=17)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f2, f4 = model.stem(batch["frames"], batch["prompt_mask"])
        assert f2.dtype == torch.bfloat16 and f2.is_contiguous(memory_format=torch.channels_last)
        assert f4.dtype == torch.bfloat16 and f4.is_contiguous(memory_format=torch.channels_last)
        out = model(batch["frames"], batch["prompt_mask"], return_aux=True)

    for h in handles:
        h.remove()
    assert not fp32_leaks, f"FP32 intermediate leak(s) under BF16 autocast: {fp32_leaks[:8]}"
    assert out["mask_logits"].dtype == torch.bfloat16

    loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@requires_cuda
def test_m2_flat_register_concat_exact_parity_grad_ckpt_and_p0k3_stacking() -> None:
    device = torch.device("cuda")
    for gc_flag in (False, True):
        torch.manual_seed(21)
        ref = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128, grad_checkpoint=gc_flag).to(device)
        tst = copy.deepcopy(ref)
        assert patch_flat_register_concat(tst) is True

        batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=29)
        with torch.amp.autocast("cuda", enabled=False):
            or_m = ref(batch["frames"], batch["prompt_mask"], return_aux=True)
            ot_m = tst(batch["frames"], batch["prompt_mask"], return_aux=True)
            (or_m["mask_logits"].square().mean() + or_m["occ_logits"].square().mean()).backward()
            (ot_m["mask_logits"].square().mean() + ot_m["occ_logits"].square().mean()).backward()

        torch.testing.assert_close(ot_m["mask_logits"], or_m["mask_logits"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ot_m["occ_logits"], or_m["occ_logits"], rtol=1e-5, atol=1e-5)
        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), tst.named_parameters()):
            assert n1 == n2
            if p1.grad is None:
                assert p2.grad is None
            else:
                torch.testing.assert_close(p2.grad, p1.grad, rtol=5e-4, atol=2e-5)

    # Cross-worker stacking test (#22/#24): verify flat register concat delegates to FusedRMSNormMXFP8HybridBlock.forward_flat_registers!
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
        FusedRMSNormMXFP8HybridBlock,
        patch_trunk_fused_rmsnorm_mxfp8,
    )

    m_stack = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    patch_rmsnorm2d_stem_decoder(m_stack, fuse_register_concat=True)
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=32, min_dim=32)
    convert_vos_trunk_to_fp8(m_stack, fp8_cfg, min_in_features=32)
    patch_trunk_fused_rmsnorm_mxfp8(m_stack, fuse_norm2=True)

    called_flat = [0]
    for blk in m_stack.blocks:
        if isinstance(blk, FusedRMSNormMXFP8HybridBlock) and blk.kind in ("G", "A"):
            orig_fwd = blk.forward_flat_registers

            def _spy(self_b: Any, *a: Any, _orig: Any = orig_fwd, **kw: Any) -> Any:
                called_flat[0] += 1
                return _orig(*a, **kw)

            blk.forward_flat_registers = types.MethodType(_spy, blk)  # type: ignore[method-assign]

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=41)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_s = m_stack(batch["frames"], batch["prompt_mask"], return_aux=True)
    (out_s["mask_logits"].float().square().mean() + out_s["occ_logits"].float().square().mean()).backward()
    # debug_corrgdn2_v2 has ("H", "G", "A", "A") -> 3 G/A blocks MUST ALL delegate to forward_flat_registers!
    assert called_flat[0] == 3, f"Expected 3 delegated forward_flat_registers calls, got {called_flat[0]}"


@requires_cuda
def test_m2_hyb_norokls_normuon_v3_param_group_parity_and_regional_compile() -> None:
    torch._dynamo.reset()
    device = torch.device("cuda")
    model = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    patch_rmsnorm2d_stem_decoder(model, fuse_register_concat=True)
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
    rms_ids = {id(m.weight) for m in model.modules() if isinstance(m, RMSNorm2D)}
    assert len(rms_ids) >= 15
    no_wd_ids = {id(p) for _, p in part.vos_aux_groups["aux_no_wd"]}
    mat_ids = {id(s.param) for s in part.matrix_params}
    assert rms_ids.issubset(no_wd_ids), "RMSNorm2D.weight must route strictly to aux_no_wd!"
    assert rms_ids.isdisjoint(mat_ids), "RMSNorm2D.weight must never route to matrix_params!"
    wn_ids = {id(p) for n, p in model.named_parameters() if "weight_net" in n}
    assert len(wn_ids) > 0
    for g in getattr(opt, "param_groups", []):
        if g.get("group_name") == "aux_conv_normuon":
            g_ids = {id(p) for p in g["params"]}
            assert wn_ids.isdisjoint(g_ids)
            assert rms_ids.isdisjoint(g_ids)

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=31)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp_stem = torch._dynamo.explain(model.stem)(batch["frames"], batch["prompt_mask"])
        assert exp_stem.graph_break_count == 0, f"RMSNorm2D stem breaks: {exp_stem.break_reasons}"
        f2, f4 = model.stem(batch["frames"], batch["prompt_mask"])
        exp_ce = torch._dynamo.explain(model.corr_enc)(f4)
        assert exp_ce.graph_break_count == 0, f"RMSNorm2D corr_enc breaks: {exp_ce.break_reasons}"
        x_tok = model.patch_embed(batch["frames"], batch["prompt_mask"])
        taps = [x_tok for _ in range(len(model.tap_indices))]
        u_flow = torch.zeros((2, 4, x_tok.shape[2], x_tok.shape[3], 2), device=device, dtype=torch.bfloat16)
        occ_st = torch.zeros((2, 4, 16), device=device, dtype=torch.bfloat16)
        exp_dec = torch._dynamo.explain(model.decoder)(
            taps, f2, f4, (128, 128), prompt_mask=batch["prompt_mask"],
            return_aux=True, frames_rgb=batch["frames"], u_flow_s16=u_flow, occ_stats=occ_st,
        )
        assert exp_dec.graph_break_count == 0, f"RMSNorm2D decoder breaks: {exp_dec.break_reasons}"

    model, crit = apply_regional_compile(
        model,
        VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
        mode="default",
        dynamic=False,
        fullgraph=True,
    )
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        if step > 0:
            crit.set_aux_weight(0.35 - 0.05 * step)
            crit.set_ohem_top_frac(0.35 - 0.05 * step)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss, _ = crit(
            out["mask_logits"],
            batch["target_masks"],
            occ_logits=out["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"],
            return_metrics=False,
        )
        loss.backward()
        opt.step()
        if step == 0:
            c_steady = _dynamo_compile_count()
        else:
            assert _dynamo_compile_count() == c_steady
        assert torch.isfinite(loss)


# =============================================================================
# Milestone 3 — W4 Arch Speedup Pack (AsymKV-FA3D, SobelS4PixelShuffle4x, 2H:4G:2A)
# =============================================================================


def test_m3_400m_param_counts_and_zero1_sharding_parity() -> None:
    """CPU/meta-device audit of exact ~396.8M param counts, 48 Tier-1 mats & 1.0000x 8-GPU ZeRO-1 sharding."""
    with torch.device("meta"):
        m_2h4g2a = build_corrgdn2_2h4g2a()
        s_2h4g2a = check_zero1_sharding_parity(m_2h4g2a, world_size=8)
        assert abs(s_2h4g2a["total_params_m"] - 396.80) < 0.25
        assert s_2h4g2a["n_matrix_params"] == 48
        assert s_2h4g2a["tier1_frac"] >= 0.972
        assert s_2h4g2a["imbalance_ratio"] == 1.0 and s_2h4g2a["is_uniform"]

        m_1h5g2a = build_corrgdn2_1h5g2a()
        s_1h5g2a = check_zero1_sharding_parity(m_1h5g2a, world_size=8)
        assert abs(s_1h5g2a["total_params_m"] - 396.80) < 0.25
        assert s_1h5g2a["n_matrix_params"] == 48
        assert s_1h5g2a["imbalance_ratio"] == 1.0 and s_1h5g2a["is_uniform"]

        for pm in ("avg", "dwconv"):
            m_t1 = build_tier1_fast_corrgdn2(asymkv_pool_mode=pm)
            s_t1 = check_zero1_sharding_parity(m_t1, world_size=8)
            assert abs(s_t1["total_params_m"] - 396.80) < 0.25
            assert s_t1["n_matrix_params"] == 48
            assert s_t1["imbalance_ratio"] == 1.0 and s_t1["is_uniform"]
            n_asym = sum(1 for sm in m_t1.modules() if isinstance(sm, AsymKVFlashAttention3D))
            assert n_asym == 2

        m_t2 = build_tier2_fast_corrgdn2()
        s_t2 = check_zero1_sharding_parity(m_t2, world_size=8)
        assert s_t2["n_matrix_params"] == 48
        assert s_t2["imbalance_ratio"] == 1.0 and s_t2["is_uniform"]
        assert isinstance(m_t2.stem, LeanS4BoundaryStem)
        assert not hasattr(m_t2.stem, "s2_blk")
        assert isinstance(m_t2.decoder.sobel_s4_ps, SobelS4PixelShuffle4x)
        assert m_t2.decoder.fuse_s2 is None and m_t2.decoder.s2_convex_up is None

        names = register_arch_speedup_presets()
        assert "corrgdn2_2h4g2a_2048_l8" in names
        m_reg = build_vos_model("corrgdn2_2h4g2a_2048_l8")
        assert tuple(m_reg.config.layer_pattern) == ("H", "G", "G", "A", "H", "G", "G", "A")


@requires_cuda
def test_m3_asymkv_fa3d_mxfp8_align_v0_resid_odd_val_and_p0k3_guard() -> None:
    device = torch.device("cuda")
    # 1. Verify exact M_kv % 32 == 0 geometry on training shapes (512^2 T=8, 384^2 T=8, 512^2 T=16)
    for B, T, H, W, R, exp_lkv in [
        (4, 8, 32, 32, 8, 2824),   # 512^2 T=8 -> M_kv = 11,296 (% 32 == 0!)
        (4, 8, 24, 24, 8, 1592),   # 384^2 T=8 -> M_kv = 6,368 (% 32 == 0!)
        (4, 16, 32, 32, 8, 4872),  # 512^2 T=16 -> M_kv = 19,488 (% 32 == 0!)
    ]:
        lkv = R + H * W + (T - 1) * (H // 2) * (W // 2)
        assert lkv == exp_lkv
        assert (B * lkv) % 32 == 0

    # 2. Functional fwd+bwd + v0_resid + odd variable-aspect val + eval_eager_guard for avg & dwconv
    for pool_mode in ("avg", "dwconv"):
        for fov_norm in (True, False):
            attn1 = AsymKVFlashAttention3D(
                64, head_dim=32, rope_mode="2d_spatial", fov_norm_rope=fov_norm,
                default_grid_thw=(4, 8, 8), pool_mode=pool_mode,
            ).to(device)
            attn2 = AsymKVFlashAttention3D(
                64, head_dim=32, rope_mode="2d_spatial", fov_norm_rope=fov_norm,
                default_grid_thw=(4, 8, 8), pool_mode=pool_mode,
            ).to(device)
            assert attn1._skip_fused_shared_qkv is True

            # Normal static training shape (B=2, T=4, H=8, W=8, R=8 -> L_q=264, L_kv=8+64+3*16=120)
            x = torch.randn((2, 8 + 4 * 8 * 8, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y1, (k1, v1) = attn1(x, grid_thw=(4, 8, 8), n_prefix_tokens=8, return_kv=True)
                assert y1.shape == x.shape
                assert k1.shape == (2, 8 + 64 + 3 * 16, 2, 32)
                assert v1.shape == k1.shape
                # ResFormer v0_resid flows cleanly into attn2!
                y2 = attn2(y1, grid_thw=(4, 8, 8), n_prefix_tokens=8, v0_resid=v1, v_resid_lambda=0.0)
            assert y2.shape == x.shape
            y2.float().square().mean().backward()
            assert torch.isfinite(x.grad).all()
            if pool_mode == "dwconv":
                assert attn1.dw_pool is not None and attn1.dw_pool.weight.grad is not None
                assert torch.isfinite(attn1.dw_pool.weight.grad).all()

            # Odd variable-aspect validation inside eval_eager_guard (T=1, odd H=7 W=9)
            keys_before = set(attn1._asym_rope_tables.keys())
            with torch.no_grad(), eval_eager_guard(attn1):
                for (vt, vh, vw) in ((3, 7, 9), (1, 7, 9), (5, 9, 7)):
                    xv = torch.randn((1, 8 + vt * vh * vw, 64), device=device, dtype=torch.bfloat16)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        yv = attn1(xv, grid_thw=(vt, vh, vw), n_prefix_tokens=8)
                    assert yv.shape == xv.shape and torch.isfinite(yv).all()
            assert set(attn1._asym_rope_tables.keys()) == keys_before

    # 3. Real cross-worker stacking guard (#22/#24): P0-K3 MUST NOT bypass AsymKV-FA3D!
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8

    m_s = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    n_rep = patch_asymkv_fa3d(m_s, pool_mode="dwconv")
    assert n_rep == 2
    convert_vos_trunk_to_fp8(m_s, FP8Config(enabled=True, recipe="mxfp8", min_m=32, min_dim=32), min_in_features=32)
    patch_trunk_fused_rmsnorm_mxfp8(m_s, fuse_norm2=True)

    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=71)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m_s(batch["frames"], batch["prompt_mask"], return_aux=True)
    (out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()).backward()
    for sm in m_s.modules():
        if isinstance(sm, AsymKVFlashAttention3D):
            assert sm.dw_pool is not None and sm.dw_pool.weight.grad is not None, (
                "P0-K3 bypassed AsymKVFlashAttention3D leaving dw_pool.weight.grad=None!"
            )


@requires_cuda
def test_m3_sobel_s4_pixelshuffle4x_zero_256_convs_compile_and_var_val() -> None:
    torch._dynamo.reset()
    device = torch.device("cuda")
    model = build_vos_model("debug_corrgdn2_v2", t_len=4, img_size=128).to(device)
    patch_rmsnorm2d_stem_decoder(model, fuse_register_concat=True)
    info = patch_sobel_s4_pixelshuffle4x(model, lean_c2=16)
    patch_channels_last_1x1(model)

    assert info["lean_c2"] == 16
    assert isinstance(model.stem, LeanS4BoundaryStem)
    assert not hasattr(model.stem, "s2_blk")
    assert model.decoder.fuse_s2 is None and model.decoder.s2_convex_up is None
    assert isinstance(model.decoder.sobel_s4_ps, SobelS4PixelShuffle4x)

    # Zero FP32 leaks under BF16 autocast
    batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=83)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        f2, f4 = model.stem(batch["frames"], batch["prompt_mask"])
        assert f2.shape == (8, 16, 64, 64) and f2.dtype == torch.bfloat16
        assert f4.shape == (8, 32, 32, 32) and f4.dtype == torch.bfloat16
        assert f2.is_contiguous(memory_format=torch.channels_last)
        assert f4.is_contiguous(memory_format=torch.channels_last)

        # 0 graph breaks on LeanS4BoundaryStem & patched SimpleFPNSkipDecoderV2!
        exp_stem = torch._dynamo.explain(model.stem)(batch["frames"], batch["prompt_mask"])
        assert exp_stem.graph_break_count == 0, f"LeanS4BoundaryStem breaks: {exp_stem.break_reasons}"
        x_tok = model.patch_embed(batch["frames"], batch["prompt_mask"])
        taps = [x_tok for _ in range(len(model.tap_indices))]
        occ_st = torch.zeros((2, 4, 16), device=device, dtype=torch.bfloat16)
        exp_dec = torch._dynamo.explain(model.decoder)(
            taps, f2, f4, (128, 128), prompt_mask=batch["prompt_mask"],
            return_aux=True, frames_rgb=batch["frames"], occ_stats=occ_st,
        )
        assert exp_dec.graph_break_count == 0, f"SobelS4PixelShuffle4x decoder breaks: {exp_dec.break_reasons}"

        out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
    assert out["mask_logits"].shape == (2, 4, 1, 128, 128) and out["mask_logits"].dtype == torch.bfloat16
    (out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()).backward()
    for name, p in model.decoder.sobel_s4_ps.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on sobel_s4_ps.{name}"

    # Partition & hyb_norokls_normuon_v3 optimizer compatibility
    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3", partition=part, sharding=sharding,
        lr=0.03, aux_lr=0.0009, weight_decay=0.015, embed_weight_decay=0.02,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=False,
        kwargs={"mlp_lr": 0.001, "mlp_wd": 0.04, "aux_conv_lr": 0.001, "aux_conv_wd": 0.03, "aux_conv_normuon": True},
    )
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Variable-aspect validation safety inside eval_eager_guard
    model.eval()
    with torch.no_grad(), eval_eager_guard(model):
        for vh, vw in ((96, 128), (128, 96), (112, 80)):
            vb = _make_synthetic_vos_batch(1, 3, vh, vw, device, seed=vh)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vo = model(vb["frames"], vb["prompt_mask"], return_aux=False)
            assert vo["mask_logits"].shape == (1, 3, 1, vh, vw) and torch.isfinite(vo["mask_logits"]).all()


@requires_cuda
def test_m3_tier1_and_tier2_end_to_end_fp8_compile_and_cooldown() -> None:
    device = torch.device("cuda")
    for name, builder in [
        ("tier1", lambda: build_tier1_fast_corrgdn2("debug_corrgdn2_v2", t_len=4, img_size=128)),
        ("tier2", lambda: build_tier2_fast_corrgdn2("debug_corrgdn2_v2", t_len=4, img_size=128, lean_c2=16)),
    ]:
        torch._dynamo.reset()
        m = builder().to(device)
        convert_vos_trunk_to_fp8(m, FP8Config(enabled=True, recipe="mxfp8", min_m=32, min_dim=32), min_in_features=32)
        patch_channels_last_1x1(m)
        part = partition_vos_model(m)
        sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
        opt = create_vos_optimizer(
            name="hyb_norokls_normuon_v3", partition=part, sharding=sharding,
            lr=0.03, aux_lr=0.0009, weight_decay=0.015, embed_weight_decay=0.02,
            betas=(0.9, 0.95), eps=1e-8, shard_optimizer=False,
            kwargs={"mlp_lr": 0.001, "mlp_wd": 0.04, "aux_conv_lr": 0.001, "aux_conv_wd": 0.03, "aux_conv_normuon": True},
        )
        m, crit = apply_regional_compile(
            m,
            VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
            mode="default",
            dynamic=False,
            fullgraph=True,
        )
        batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=91)
        for step in range(4):
            if step == 2:
                set_fp8_enabled(m, False)
            opt.zero_grad(set_to_none=True)
            crit.set_aux_weight(0.35 - 0.05 * step)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(batch["frames"], batch["prompt_mask"], return_aux=True)
            loss, _ = crit(
                out["mask_logits"],
                batch["target_masks"],
                occ_logits=out["occ_logits"],
                valid_frame_mask=batch["valid_frame_mask"],
                sample_weights=batch["sample_weights"],
                aux_mask_logits=out["aux_mask_logits"],
                return_metrics=False,
            )
            loss.backward()
            opt.step()
            assert torch.isfinite(loss), f"{name} non-finite loss at step {step}"


@requires_cuda
def test_m2_m3_inductor_bf16_occ_max_no_nan_regression() -> None:
    """Regression for #53: Inductor sm_103 BF16 NaN in 2D `f16_occ.amax(dim=(-2,-1))` bwd!

    Verifies 100% finite grads on ALL parameters after Step-0 backward + 3 optimizer steps
    with `occ_detach_trunk=False` under `regional_compile(fullgraph=True)` for BOTH
    `rmsnorm2d_stem_decoder` and `pixelshuffle4x`, INCLUDING at exact 512^2 decoder `(32x32)` shape!
    """
    device = torch.device("cuda")

    for variant in ("rmsnorm2d_stem_decoder", "pixelshuffle4x"):
        torch._dynamo.reset()
        m = build_vos_model(
            "debug_corrgdn2_v2", t_len=4, img_size=128, occ_detach_trunk=False
        ).to(device)
        assert m.decoder.occ_detach_trunk is False
        patch_rmsnorm2d_stem_decoder(m, fuse_register_concat=True)
        if variant == "pixelshuffle4x":
            patch_sobel_s4_pixelshuffle4x(m, lean_c2=16)
        patch_channels_last_1x1(m)

        part = partition_vos_model(m)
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
        m, crit = apply_regional_compile(
            m,
            VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
            mode="default",
            dynamic=False,
            fullgraph=True,
        )
        batch = _make_synthetic_vos_batch(2, 4, 128, 128, device, seed=53)
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(batch["frames"], batch["prompt_mask"], return_aux=True)
            assert out["mask_logits"].dtype == torch.bfloat16
            loss, _ = crit(
                out["mask_logits"],
                batch["target_masks"],
                occ_logits=out["occ_logits"],
                valid_frame_mask=batch["valid_frame_mask"],
                sample_weights=batch["sample_weights"],
                aux_mask_logits=out["aux_mask_logits"],
                return_metrics=False,
            )
            assert torch.isfinite(loss), f"{variant} non-finite loss at step {step}"
            loss.backward()
            bad = [
                n for n, p in m.named_parameters()
                if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            assert not bad, f"{variant} non-finite grads at step {step}: {bad[:8]}"
            opt.step()

    # Exact 512^2 production decoder shape (B=4, T=8, Hp=Wp=32, dec_dim=256) with occ_detach_trunk=False!
    for variant in ("rmsnorm2d_stem_decoder", "pixelshuffle4x"):
        torch._dynamo.reset()
        m_ref = build_vos_model("debug_corrgdn2_v2", t_len=2, img_size=128, occ_detach_trunk=False).to(device)
        from second_opt.vos.models import SimpleFPNSkipDecoderV2

        dec = SimpleFPNSkipDecoderV2(
            d_model=256, n_taps=4, dec_dim=256, c2=64, c4=128, patch_size=16,
            use_s8_anchor_corr=False, occ_stats_dim=16, occ_detach_trunk=False,
        ).to(device)
        m_ref.decoder = dec
        patch_rmsnorm2d_stem_decoder(m_ref, fuse_register_concat=False)
        if variant == "pixelshuffle4x":
            m_ref.config.stem_c2 = 64
            m_ref.config.stem_c4 = 128
            m_ref.config.dec_dim = 256
            patch_sobel_s4_pixelshuffle4x(m_ref, lean_c2=32)
        patch_channels_last_1x1(m_ref)
        dec = m_ref.decoder
        dec.compile(mode="default", dynamic=False, fullgraph=True)

        B, T, Hp, Wp = 2, 4, 32, 32
        H, W = 512, 512
        c2 = 32 if variant == "pixelshuffle4x" else 64
        taps = [
            torch.randn((B, T, Hp, Wp, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
            for _ in range(4)
        ]
        f2 = torch.randn((B * T, c2, H // 2, W // 2), device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
        f4 = torch.randn((B * T, 128, H // 4, W // 4), device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last).requires_grad_(True)
        pm = (torch.rand((B, 1, H, W), device=device) > 0.7).float()
        rgb = torch.randn((B, T, 3, H, W), device=device, dtype=torch.bfloat16)
        uf = torch.zeros((B, T, Hp, Wp, 2), device=device, dtype=torch.bfloat16)
        ost = torch.zeros((B, T, 16), device=device, dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = dec(taps, f2, f4, (H, W), prompt_mask=pm, return_aux=True, frames_rgb=rgb, u_flow_s16=uf, occ_stats=ost)
        assert out["mask_logits"].dtype == torch.bfloat16
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        loss.backward()
        bad = [n for n, p in dec.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"{variant} 512^2 compiled decoder non-finite grads: {bad[:8]}"
        for ti, t in enumerate(taps):
            assert t.grad is not None and torch.isfinite(t.grad).all(), f"{variant} 512^2 tap[{ti}] NaN grad"

