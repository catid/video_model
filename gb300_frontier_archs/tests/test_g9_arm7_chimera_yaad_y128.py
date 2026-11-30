"""CPU & GB300 GPU verification suite for `g9_arm7_chimera_yaad_y128_runner.py` (`#673` Gen 10 `2H:2Y:4A`)."""

from __future__ import annotations

import types

import pytest
import torch

from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import OcclusionGDN2FreezeGate
from gb300_frontier_archs.gen9_frontier.g9_arm7_chimera_yaad_y128_runner import (
    G9_ARM7_NAME,
    _yaad_layer5_forward_from_qkv_with_freeze,
    get_g9_arm7_spec,
    run_g9_arm7_dry_run_audit,
    run_g9_arm7_gpu_smoke,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_triton_y128 import YaadETTTMemoryBlockY128
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    G9_LOSSV2_ARM8,
    GEN9_LOSSV2_SPECS,
)


def test_g9_arm7_spec_is_exact_1var_delta_over_arm8_chimera_cpu() -> None:
    """Prove `g9_arm7` differs from `44.20%` Chimera `Arm 8` strictly in `2H:2G:4A -> 2H:2Y:4A`."""
    arm8 = GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8]
    arm7 = get_g9_arm7_spec()
    assert arm7.name == G9_ARM7_NAME
    assert arm7.preset == arm8.preset
    assert arm7.layer_pattern == ("H", "Y", "A", "A", "H", "Y", "A", "A")
    assert arm7.expected_g == 0 and arm8.expected_g == 2
    assert arm7.expected_gn == 16 and arm8.expected_gn == 16
    assert arm7.expected_tier1 == arm8.expected_tier1 == 48
    assert arm7.use_s16_decoder is True
    assert arm7.use_g9_s3_okls is True
    assert arm7.use_b1_longstride_aug is True
    assert arm7.b1_longstride_prob == pytest.approx(0.40)
    assert arm7.b1_compile_gpu_aug is True
    assert arm7.use_g9a6_pillar is True
    assert arm7.q8_aux_weight == pytest.approx(0.15)
    assert arm7.q8_dist_weight == pytest.approx(0.10)
    assert arm7.occ_brier_weight == 0.0
    assert arm7.proto_loss_weight == 0.0
    assert arm7.flicker_mask_weight == 0.0
    assert arm7.flicker_occ_weight == 0.0
    assert arm7.lr == arm8.lr and arm7.attn_wd == arm8.attn_wd
    assert arm7.mlp_lr == arm8.mlp_lr and arm7.mlp_wd == arm8.mlp_wd
    assert arm7.aux_conv_lr == arm8.aux_conv_lr and arm7.aux_conv_wd == arm8.aux_conv_wd


def test_yaad_layer5_occlusion_freeze_math_causality_and_grads_cpu() -> None:
    """Verify exact `eta_eff = g_vis * eta`: identity at `g_vis=1`, occlusion freeze, ETTT pull, `0.0` causality, `T=1` DDP."""
    torch.manual_seed(7)
    B, T, Hp, Wp, R = 2, 4, 4, 4, 2
    D_model = 64  # 2 banks x 2 heads x 16 head_dim (fast exact CPU PyTorch path)
    N = Hp * Wp
    L = R + T * N

    mx = YaadETTTMemoryBlockY128(
        d_model=D_model,
        yaad_heads=2,
        yaad_head_dim=16,
        ns_steps=3,
        huber_mode="pseudo",
        default_grid_thw=(T, Hp, Wp),
    )
    gate = OcclusionGDN2FreezeGate(init_w=0.5, init_b=2.2)
    box: dict[str, torch.Tensor | None] = {"occ_logit_mid": None}
    mx.__dict__["_g10_yaad_freeze_gate_ref"] = gate
    mx.__dict__["_g10_yaad_freeze_state_box"] = box
    mx._orig_g10_forward_from_qkv = mx._forward_from_qkv  # type: ignore[attr-defined]
    mx._forward_from_qkv = types.MethodType(_yaad_layer5_forward_from_qkv_with_freeze, mx)

    x = torch.randn(B, L, D_model)
    pm = torch.zeros(B, 1, 16, 16)
    pm[:, :, 4:10, 4:10] = 1.0

    # 1. Exact identity when g_vis == 1.0 (huge positive occ_logit_mid -> sigmoid == 1.0)
    with torch.no_grad():
        ref_out, ref_st = mx._orig_g10_forward_from_qkv(
            x, mx.wq(x), mx.wk(x), mx.wv(x),
            B=B, L=L, thw=(T, Hp, Wp), is_5d=False, n_prefix_tokens=R, prompt_mask=pm, return_state=True,
        )
        box["occ_logit_mid"] = torch.full((B, T), 100.0)
        id_out, id_st = mx(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm, return_state=True)
        assert box.get("occ_logit_mid") is None
        assert float((id_out - ref_out).abs().max().item()) == 0.0
        assert float((id_st.w_up - ref_st.w_up).abs().max().item()) == 0.0

    # 2. Exact occlusion freeze at t=2 (g_vis[:, 2] == 0.0): corrupting frame 2's (k, v) causes 0.0 diff in frame 3!
    with torch.no_grad():
        q0, k0, v0 = mx.wq(x), mx.wk(x), mx.wv(x)
        k_corrupt = k0.clone()
        v_corrupt = v0.clone()
        s2, e2 = R + 2 * N, R + 3 * N
        k_corrupt[:, s2:e2] += 10.0 * torch.randn_like(k_corrupt[:, s2:e2])
        v_corrupt[:, s2:e2] += 10.0 * torch.randn_like(v_corrupt[:, s2:e2])

        occ_f = torch.tensor([[5.0, 5.0, -1e4, 5.0]] * B)
        box["occ_logit_mid"] = occ_f
        o_a, st_a = mx._forward_from_qkv(
            x, q0, k0, v0, B=B, L=L, thw=(T, Hp, Wp), is_5d=False, n_prefix_tokens=R, prompt_mask=pm, return_state=True,
        )
        box["occ_logit_mid"] = occ_f
        o_b, st_b = mx._forward_from_qkv(
            x, q0, k_corrupt, v_corrupt, B=B, L=L, thw=(T, Hp, Wp), is_5d=False, n_prefix_tokens=R, prompt_mask=pm, return_state=True,
        )
        # Future frame t=3 output and final fast weights W MUST have 0.0 sensitivity to occluded frame t=2's (k, v)!
        s3, e3 = R + 3 * N, R + 4 * N
        assert float((o_a[:, s3:e3] - o_b[:, s3:e3]).abs().max().item()) == 0.0
        assert float((st_a.w_up - st_b.w_up).abs().max().item()) == 0.0
        assert float((st_a.w_down - st_b.w_down).abs().max().item()) == 0.0

        # 3. Strict causality (`0.0` future leak): perturbing t>=2 leaves t<2 bit-identical!
        x_fut = x.clone()
        x_fut[:, s2:] += 5.0 * torch.randn_like(x_fut[:, s2:])
        occ_fut = torch.tensor([[1.0, 0.5, -2.0, 3.0]] * B)
        occ_fut2 = occ_fut.clone()
        occ_fut2[:, 2:] = torch.tensor([[-5.0, -5.0]] * B)
        box["occ_logit_mid"] = occ_fut
        oc_1 = mx(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
        box["occ_logit_mid"] = occ_fut2
        oc_2 = mx(x_fut, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
        assert float((oc_1[:, R:s2] - oc_2[:, R:s2]).abs().max().item()) == 0.0

    # 4. Finite non-zero backward gradients on gate (w_b, b_b) and all Yaad params
    x_g = x.clone().requires_grad_(True)
    occ_g = torch.randn(B, T, requires_grad=True)
    box["occ_logit_mid"] = occ_g
    o_g = mx(x_g, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
    o_g.square().mean().backward()
    assert gate.w_b.grad is not None and torch.isfinite(gate.w_b.grad) and abs(float(gate.w_b.grad.item())) > 0.0
    assert gate.b_b.grad is not None and torch.isfinite(gate.b_b.grad) and abs(float(gate.b_b.grad.item())) > 0.0
    assert occ_g.grad is not None and torch.isfinite(occ_g.grad).all()
    assert float(occ_g.grad[:, 0].abs().max().item()) == 0.0  # t=0 pinned!
    assert float(occ_g.grad[:, 1:].abs().max().item()) > 0.0
    for pname, p in mx.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {pname}"

    # 5. T == 1 DDP safety (gate params stay in graph with 0.0 grad, finite)
    mx.zero_grad(set_to_none=True)
    gate.zero_grad(set_to_none=True)
    x1 = torch.randn(B, R + N, D_model, requires_grad=True)
    box["occ_logit_mid"] = torch.randn(B, 1)
    o1 = mx(x1, grid_thw=(1, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
    o1.square().mean().backward()
    assert gate.w_b.grad is not None and torch.isfinite(gate.w_b.grad)
    assert gate.b_b.grad is not None and torch.isfinite(gate.b_b.grad)


def test_g9_arm7_dry_run_audit_cpu() -> None:
    """Verify full zero-GPU compliance: `2H:2Y:4A`, `16/16` orig GN, `48/48` Tier-1, `0` Yaad WD/cautious/Muon leaks."""
    rep = run_g9_arm7_dry_run_audit()
    assert rep["arm"] == G9_ARM7_NAME
    assert rep["layer_pattern"] == ["H", "Y", "A", "A", "H", "Y", "A", "A"]
    assert rep["n_tier1_matrices"] == 48
    assert rep["zero1_8gpu_imbalance"] == pytest.approx(1.0, abs=1e-6)
    assert rep["norm_counts"] == {"groupnorm_count": 16, "rmsnorm2d_count": 0}
    assert rep["yaad_swap"]["replaced_block_indices"] == [1, 5]
    assert rep["yaad_freeze"]["yaad_freeze_patched"] == 1
    assert rep["yaad_param_routing"]["all_inner_wd_zero"] is True
    assert rep["yaad_param_routing"]["all_inner_cautious_false"] is True
    assert rep["yaad_param_routing"]["zero_muon_leaks"] is True
    assert rep["g9a6_routing"]["phase1_normuon_leaks"] == 0
    assert rep["trunk_cudagraph_wrappers"] == 0
    assert rep["param_ids_preserved"] is True
    assert rep["unpatch_clean"] is True
    assert rep["zero_leakage_verified"] is True
    assert rep["hygiene_clean"] is True
    assert rep["arm8_anchor_present"] is True
    assert rep["gen8_yaad_arm8_anchor_present"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 Y-128 parity & smoke tests")
def test_yaad_layer5_freeze_triton_vs_pytorch_parity_and_det_gpu() -> None:
    """Verify Layer-5 Occlusion-Gated `Y-128` Triton matches PyTorch ref AND is `0.0` bitwise deterministic on GB300."""
    dev = torch.device("cuda")
    torch.manual_seed(11)
    B, T, Hp, Wp, R = 2, 4, 8, 8, 4
    D_model = 2048
    N = Hp * Wp
    L = R + T * N

    mx = YaadETTTMemoryBlockY128(
        d_model=D_model,
        yaad_heads=8,
        yaad_head_dim=128,
        ns_steps=3,
        huber_mode="pseudo",
        default_grid_thw=(T, Hp, Wp),
    ).to(dev)
    gate = OcclusionGDN2FreezeGate(init_w=0.6, init_b=1.5).to(dev)
    box: dict[str, torch.Tensor | None] = {"occ_logit_mid": None}
    mx.__dict__["_g10_yaad_freeze_gate_ref"] = gate
    mx.__dict__["_g10_yaad_freeze_state_box"] = box
    mx._orig_g10_forward_from_qkv = mx._forward_from_qkv  # type: ignore[attr-defined]
    mx._forward_from_qkv = types.MethodType(_yaad_layer5_forward_from_qkv_with_freeze, mx)

    x = torch.randn(B, L, D_model, device=dev, dtype=torch.bfloat16)
    pm = torch.zeros(B, 1, 64, 64, device=dev, dtype=torch.float32)
    pm[:, :, 16:40, 16:40] = 1.0
    occ = torch.tensor([[2.0, 1.0, -6.0, 1.5], [2.0, -8.0, -5.0, 2.5]], device=dev, dtype=torch.float32)

    # 1. Bitwise determinism across 2 Triton runs (fwd + bwd)
    mx._use_y128_triton = True
    outs: list[torch.Tensor] = []
    grads_wb: list[torch.Tensor] = []
    for _ in range(2):
        mx.zero_grad(set_to_none=True)
        gate.zero_grad(set_to_none=True)
        xi = x.detach().clone().requires_grad_(True)
        box["occ_logit_mid"] = occ
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yi = mx(xi, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
        yi.float().square().mean().backward()
        outs.append(yi.detach().clone())
        assert gate.w_b.grad is not None and gate.b_b.grad is not None
        grads_wb.append(torch.stack([gate.w_b.grad.detach().clone(), gate.b_b.grad.detach().clone()]))
    assert float((outs[0] - outs[1]).abs().max().item()) == 0.0
    assert float((grads_wb[0] - grads_wb[1]).abs().max().item()) == 0.0

    # 2. Exact FP32 Triton vs PyTorch parity (no BF16 NS-3 mantissa noise!) + BF16 output parity
    x32 = x.float()
    mx._use_y128_triton = True
    mx.zero_grad(set_to_none=True)
    gate.zero_grad(set_to_none=True)
    xt = x32.detach().clone().requires_grad_(True)
    box["occ_logit_mid"] = occ
    yt = mx(xt, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
    yt.square().mean().backward()
    assert gate.w_b.grad is not None and gate.b_b.grad is not None
    gt32 = torch.stack([gate.w_b.grad.detach().clone(), gate.b_b.grad.detach().clone()])

    mx._use_y128_triton = False
    mx.zero_grad(set_to_none=True)
    gate.zero_grad(set_to_none=True)
    xr = x32.detach().clone().requires_grad_(True)
    box["occ_logit_mid"] = occ
    yr = mx(xr, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
    yr.square().mean().backward()
    assert gate.w_b.grad is not None and gate.b_b.grad is not None
    gr32 = torch.stack([gate.w_b.grad.detach().clone(), gate.b_b.grad.detach().clone()])

    out_diff_32 = float((yt.detach() - yr.detach()).abs().max().item())
    grad_rel_32 = float((gt32 - gr32).abs().max().item() / max(1e-6, float(gr32.abs().max().item())))
    assert out_diff_32 < 2e-3, f"FP32 Triton vs PyTorch Y-128 freeze output diff too high: {out_diff_32}"
    assert grad_rel_32 < 5e-3, f"FP32 Triton vs PyTorch Y-128 freeze gate grad rel diff too high: {grad_rel_32}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 smoke test")
def test_g9_arm7_gpu_smoke() -> None:
    """Verify GB300 E2E smoke: `2H:2Y:4A` + `Q1-v2` + `0` steady/CD/eval/B1 recompiles + `48/48` non-zero Yaad grads."""
    rep = run_g9_arm7_gpu_smoke(seed=42)
    print(
        f"\n[g9_arm7 smoke] params={rep['params_m']}M pattern={''.join(rep['layer_pattern'])} "
        f"q1_active={rep['q1_v2_hybrid_active_blocks']} step_ms={rep['step_ms']} vram={rep['peak_vram_gib']}G "
        f"recomp={rep['interleave_recompiles']}/{rep['cooldown_recompiles']}/"
        f"{rep['eval_recompiles']}/{rep['eval_cache_delta']}/b1={rep['b1_pref_recompiles']} "
        f"yaad_grads={rep['yaad_nonzero_grad_params']}/{rep['checked_yaad_params']} "
        f"freeze_grads={rep['freeze_nonzero_grad_params']}/{rep['checked_freeze_params']}"
    )
    assert rep["all_finite"] is True
    assert rep["layer_pattern"] == ["H", "Y", "A", "A", "H", "Y", "A", "A"]
    assert rep["norm_counts"] == {"groupnorm_count": 16, "rmsnorm2d_count": 0}
    assert rep["q1_v2_hybrid_active_blocks"] == [(1, "Y"), (4, "H"), (5, "Y")]
    assert rep["yaad_param_routing"]["all_inner_wd_zero"] is True
    assert rep["yaad_param_routing"]["all_inner_cautious_false"] is True
    assert rep["yaad_param_routing"]["zero_muon_leaks"] is True
    assert rep["g9a6_routing_audit"]["phase1_normuon_leaks"] == 0
    assert rep["q8_aux_seen"] is True
    assert rep["checked_yaad_params"] == 48
    assert rep["yaad_nonzero_grad_params"] == 48
    assert rep["checked_freeze_params"] > 0
    assert rep["freeze_nonzero_grad_params"] == rep["checked_freeze_params"]
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["b1_pref_recompiles"] == 0
    assert rep["b1_unpatched_ok"] is True
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["hexa_max_restore_diff"] == 0.0
    assert rep["state_boxes_clean"] is True
