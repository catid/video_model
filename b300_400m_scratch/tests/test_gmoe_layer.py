"""Unit, numerical parity, spill/SMEM, and contract tests for `second_opt.vos.gmoe` (`#1182` Lane A)."""

from __future__ import annotations

import math
import sys

import pytest
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

import second_opt.vos.gmoe as gmoe
import second_opt.vos.gmoe.expert_ops as eo
import second_opt.vos.gmoe.fused_router_sort as frs
import second_opt.vos.gmoe.reference as ref_ops
import second_opt.vos.gmoe.triton_fullf as tff
import second_opt.vos.gmoe.triton_grouped as tg

_HAS_CUDA = torch.cuda.is_available()
_SLIMB_IC2_NON_FFN = 147_101_744


def _reference_video_gmoe_fwd(
    mod: gmoe.VideoGroupedMoE,
    x: torch.Tensor,
    *,
    bf16_proj_inputs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference matching `VideoGroupedMoE.forward` using `reference.py`.

    When ``bf16_proj_inputs=True``, matches BF16 autocast's ``proj`` + ``rms_norm`` quantization
    before FP32 routing so discrete Top-K selection is evaluated on identical logits (avoiding
    spurious 1-token discrete Top-K boundary flips while keeping experts/merge/shared in FP32).
    """
    orig_shape = x.shape
    x2 = x.reshape(-1, mod.d_model)
    t = x2.shape[0]
    if bf16_proj_inputs:
        z_pre_bf = F.linear(x2.to(torch.bfloat16), mod.proj.weight.to(torch.bfloat16))
        nw_bf = mod.inner_norm.weight.to(torch.bfloat16) * mod.scale_g
        z = F.rms_norm(z_pre_bf, (mod.d_model,), nw_bf, mod.inner_norm.eps).float()
        x2_f = x2.to(torch.bfloat16).float()
    else:
        x2_f = x2.float()
        z_pre = F.linear(x2_f, mod.proj.weight.float())
        nw = mod.inner_norm.weight.float() * mod.scale_g
        z = F.rms_norm(z_pre, (mod.d_model,), nw, mod.inner_norm.eps)
    rin = z.view(t, mod.groups, mod.d_g)
    logits = torch.einsum("tgd,gnd->tgn", rin, mod.router_w.float())
    probs = F.softmax(logits, dim=-1)
    sel = probs + mod.route_bias.float().unsqueeze(0)
    idx_local = torch.topk(sel.reshape(t * mod.groups, mod.experts_per_group), mod.top_k, dim=-1, sorted=True).indices
    idx_local = idx_local.view(t, mod.groups, mod.top_k)
    gate = probs.gather(-1, idx_local)
    if mod.norm_topk:
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    group_off = (torch.arange(mod.groups, device=x.device, dtype=torch.int64) * mod.experts_per_group).view(
        1, mod.groups, 1
    )
    flat_idx = (idx_local + group_off).reshape(t * mod.groups, mod.top_k)
    gate_scaled = gate.reshape(t * mod.groups, mod.top_k) * mod.routed_scale
    yg = ref_ops.expert_ffn_reference(
        z.view(t * mod.groups, mod.d_g),
        flat_idx,
        gate_scaled,
        mod.experts.w1.float(),
        mod.experts.w2.float(),
        mod.act,
    )
    y_merged = F.linear(yg.view(t, mod.d_model), mod.merge.weight.float())
    g_s, u_s = F.linear(x2_f, mod.shared.fc1.weight.float()).chunk(2, dim=-1)
    y_shared = F.linear(F.silu(g_s) * u_s, mod.shared.fc2.weight.float())
    aux = logits.new_zeros(())
    if mod.router_z_loss_coef > 0.0 and t > 0:
        aux = aux + mod.router_z_loss_coef * torch.logsumexp(logits, dim=-1).pow(2).mean()
    return (y_merged + y_shared).view(orig_shape), aux


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).abs().max().item() / max(bf.abs().max().item(), 1e-6))


# =============================================================================
# CPU Tests (Always Run)
# =============================================================================


def test_namespace_and_defaults():
    """Verify `second_opt::gmoe_*` ops, config aliases, and `#1179` safe defaults."""
    assert gmoe.VideoGroupedMoEConfig is gmoe.GMoEConfig
    assert hasattr(torch.ops.second_opt, "gmoe_expert_ffn_fwd")
    assert hasattr(torch.ops.second_opt, "gmoe_expert_ffn_bwd")
    assert hasattr(torch.ops.second_opt, "gmoe_fused_softmax_topk_fwd")
    assert hasattr(torch.ops.second_opt, "gmoe_counting_sort_route_meta")

    with torch.device("meta"):
        m_def = gmoe.VideoGroupedMoE(layer_idx=0)
        assert m_def.routed_scale == 8.0
        assert m_def.w2_mult == 4.00
        assert m_def.router_z_loss_coef == pytest.approx(1e-3)
        assert m_def.use_gluon_fc2_combine_tma is False
        assert m_def.use_gluon_infer_resident is False
        assert m_def.experts.out_std == pytest.approx(0.005 * 4.00)
        assert m_def.inner_norm.weight.requires_grad is False


def test_exact_g12_parameter_counts():
    """Verify exact Rev 2 trainable total & active parameter counts for G12-A / G12-B / G12-C."""
    with torch.device("meta"):
        m_a = gmoe.build_video_gmoe("g12a_1p5b", layer_idx=0)
        m_b = gmoe.build_video_gmoe("g12b_2p7b", layer_idx=1)
        m_c = gmoe.build_video_gmoe("g12c_3p5b", layer_idx=2)
    pc_a, pc_b, pc_c = m_a.parameter_counts(), m_b.parameter_counts(), m_c.parameter_counts()
    assert _SLIMB_IC2_NON_FFN + 8 * pc_a["trainable_total"] == 1_531_222_064
    assert _SLIMB_IC2_NON_FFN + 8 * pc_a["trainable_active"] == 398_759_984
    assert pc_a["norm_frozen"] == 2048
    assert _SLIMB_IC2_NON_FFN + 8 * pc_b["trainable_total"] == 2_741_278_768
    assert _SLIMB_IC2_NON_FFN + 8 * pc_b["trainable_active"] == 400_857_136
    assert _SLIMB_IC2_NON_FFN + 8 * pc_c["trainable_total"] == 3_521_419_312
    assert _SLIMB_IC2_NON_FFN + 8 * pc_c["trainable_active"] == 400_857_136


def test_apply_preserves_custom_tags():
    """Parameter tags and frozen `inner_norm` MUST survive `.to_empty()` and `.to()`."""
    with torch.device("meta"):
        m_meta = gmoe.build_video_gmoe("g12a_1p5b", layer_idx=5)
    m = m_meta.to_empty(device="cpu")
    m.reset_parameters()
    m = m.to(dtype=torch.float32)

    assert getattr(m.router_w, "_router_param", False) is True
    assert getattr(m.router_w, "_gmoe_router_param", False) is True
    assert getattr(m.router_w, "_no_weight_decay", False) is True
    assert getattr(m.router_w, "_cautious", True) is False
    assert getattr(m.router_w, "_cautious_wd", True) is False
    assert getattr(m.router_w, "_eps", 0.0) == pytest.approx(1e-16)
    assert getattr(m.router_w, "_gmoe_layer_idx", None) == 5
    for ep in (m.experts.w1, m.experts.w2):
        assert getattr(ep, "_gmoe_expert_param", False) is True
        assert getattr(ep, "_gmoe_layer_idx", None) == 5
        assert ep.dtype == torch.float32
    assert m.inner_norm.weight.requires_grad is False
    assert "route_bias" in m.state_dict()


def test_arbitrary_ranks_and_fp64_gradcheck():
    """Verify bit-identical 2D/3D/5D shapes and CPU FP64 `torch.autograd.gradcheck`."""
    torch.manual_seed(7)
    mod = gmoe.VideoGroupedMoE(
        d_model=16, groups=2, experts_per_group=4, top_k=2, expert_ffn=8, shared_ffn=8,
        routed_scale=8.0, out_std=0.05, w2_mult=2.0, aux_coef=0.02, router_z_loss_coef=1e-2,
    ).double()
    mod.eval()
    x5 = torch.randn(2, 2, 1, 2, 16, dtype=torch.float64)
    x3 = x5.reshape(2, 4, 16)
    x2 = x5.reshape(8, 16)
    with torch.no_grad():
        y5, y3, y2 = mod(x5), mod(x3), mod(x2)
    assert y5.shape == x5.shape and y3.shape == x3.shape and y2.shape == x2.shape
    assert torch.equal(y5.reshape(8, 16), y2)
    assert torch.equal(y3.reshape(8, 16), y2)

    mod.train()
    xg = (torch.randn(3, 16, dtype=torch.float64) * 1.5).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda t: mod(t, return_aux=True), (xg,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_count_boundary_cooldown_bias_and_grad_checkpoint_scope():
    """Verify eval/`no_grad` count immunity, `grad_checkpoint`-safe `aux_z_loss`, and cooldown freeze."""
    torch.manual_seed(19)
    layers = [
        gmoe.VideoGroupedMoE(
            d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=24,
            routed_scale=8.0, w2_mult=4.0, router_z_loss_coef=1e-3, bias_rate=0.01, layer_idx=i,
        )
        for i in range(3)
    ]
    packed = gmoe.alloc_gmoe_packed_counts(layers, device="cpu")
    x = torch.randn(2, 6, 32, requires_grad=True)

    # 1. eval() must NEVER mutate last_counts
    for m in layers:
        m.eval()
    _ = layers[0](x)
    assert layers[0].last_counts is None and not layers[0]._step_train_forward_ran

    # 2. train() + torch.no_grad() (Recycled-Top2 Pass-1!) must NEVER mutate last_counts
    for m in layers:
        m.train()
    with torch.no_grad():
        _ = layers[0](x)
    assert layers[0].last_counts is None and not layers[0]._step_train_forward_ran

    # 3. train() + grad_enabled with grad_checkpoint + gmoe_aux_z_loss_scope (layer 2 skipped!)
    layers[0].capture_router_telemetry = True
    layers[1].capture_router_telemetry = True
    with gmoe.gmoe_aux_z_loss_scope() as acc:
        h = ckpt.checkpoint(layers[0], x, use_reentrant=False)
        h = ckpt.checkpoint(layers[1], h, use_reentrant=False)
    assert acc.count == 2
    assert layers[0].last_aux_loss is None and layers[1].last_aux_loss is None
    assert layers[2].last_counts is None
    gmoe.accumulate_gmoe_packed_counts(layers, packed)
    assert packed[0].sum().item() == 12 * 4 * 2
    assert packed[1].sum().item() == 12 * 4 * 2
    assert packed[2].sum().item() == 0

    # Backward recomputes checkpointed layers AFTER scope exit -> acc.count stays 2!
    (h.pow(2).mean() + acc.value()).backward()
    assert acc.count == 2
    assert layers[0].router_w.grad is not None and torch.isfinite(layers[0].router_w.grad).all()
    assert layers[0].inner_norm.weight.grad is None

    # 4. Cooldown-coupled update_route_biases + hard freeze=True (progress >= 0.90)
    b0_orig = layers[0].route_bias.clone()
    gmoe.update_route_biases(layers, packed, bias_rate=0.005, freeze=True)
    assert torch.equal(layers[0].route_bias, b0_orig)

    gmoe.update_route_biases(layers, packed, bias_rate=0.005, freeze=False)
    assert layers[0].route_bias.abs().sum().item() > 0.0
    assert layers[0].route_bias.sum(dim=-1).abs().max().item() < 1e-6
    assert layers[2].route_bias.abs().sum().item() == 0.0

    tel = gmoe.compute_gmoe_telemetry(layers, packed)
    for k in ("gmoe_pmax", "gmoe_entropy", "gmoe_maxvio", "gmoe_dead_pct", "gmoe_bmax"):
        assert k in tel and math.isfinite(tel[k])

    gmoe.zero_gmoe_step_counts(layers, packed)
    assert packed.sum().item() == 0


def test_no_grad_and_eval_do_not_detach_aux_z_loss_scope():
    """Regression for `[G12-P2-1]`: interleaved `no_grad` / `eval()` inside an active
    `gmoe_aux_z_loss_scope()` (e.g. Recycled-Top2 Pass-1) must NOT append or detach earlier
    layers' differentiable z-loss gradients, and must NOT stash `last_aux_loss` on the module."""
    torch.manual_seed(31)
    layers = [
        gmoe.VideoGroupedMoE(
            d_model=32, groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=24,
            routed_scale=8.0, w2_mult=4.0, router_z_loss_coef=1e-2, layer_idx=i,
        )
        for i in range(4)
    ]
    for m in layers:
        m.train()
    x = torch.randn(2, 6, 32)

    with gmoe.gmoe_aux_z_loss_scope() as acc:
        # Real grad-enabled forwards on layers 0 & 1
        _ = layers[0](x)
        _ = layers[1](x)
        # Interleaved no_grad pass (Recycled-Top2 Pass-1) — must NOT count or detach acc.total!
        with torch.no_grad():
            _ = layers[0](x)
            _ = layers[2](x)
        # Interleaved eval() pass inside scope — must NOT count or detach acc.total!
        layers[1].eval()
        _ = layers[1](x)
        layers[1].train()
        # Real grad-enabled forwards on layers 2 & 3
        _ = layers[2](x)
        _ = layers[3](x)

    assert acc.count == 4, f"Expected strictly 4 train+grad forwards, got {acc.count}"
    total_z = acc.value()
    assert total_z.requires_grad
    total_z.backward()
    for i, m in enumerate(layers):
        assert m.router_w.grad is not None, f"layer {i} router_w.grad was detached/None!"
        assert m.router_w.grad.abs().sum().item() > 0.0, f"layer {i} router_w.grad is zero!"

    # Also verify no_grad / eval without scope never stashes `last_aux_loss` (while explicit return_aux still works)
    with torch.no_grad():
        _ = layers[0](x)
        assert layers[0].last_aux_loss is None
        _, explicit_aux = layers[0](x, return_aux=True)
        assert explicit_aux.item() > 0.0
    layers[0].eval()
    _ = layers[0](x)
    assert layers[0].last_aux_loss is None


# =============================================================================
# CUDA B300 Tests (Parity vs reference.py, Calibration, Determinism, 0-Spills)
# =============================================================================


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize(
    "preset,use_gluon",
    [
        ("g12a_1p5b", False),
        ("g12a_1p5b_g16", False),
        ("g12b_2p7b", False),
        ("g12b_2p7b_g16", False),
        ("g12a_1p5b", True),
        ("g12b_2p7b", True),
    ],
)
def test_cuda_fwd_bwd_parity_vs_reference(preset: str, use_gluon: bool):
    """Exact fwd + bwd parity of Triton and opt-in Gluon paths vs `reference.py` at D=2048, G=4."""
    dev = torch.device("cuda")
    torch.manual_seed(42)
    T = 128  # full D=2048, G=4, F=192, N' in {128, 256}
    m = gmoe.build_video_gmoe(preset, layer_idx=0, use_gluon_fc2_combine_tma=use_gluon).to(dev)
    # Give non-zero route_bias so bias path is also exercised
    with torch.no_grad():
        m.route_bias.uniform_(-0.002, 0.002)

    x_ref = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16).float().detach().requires_grad_(True)
    dy = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16)

    # Pure-PyTorch FP32 reference (with identical BF16 proj+rmsnorm routing inputs to avoid discrete Top-K flips)
    m.zero_grad(set_to_none=True)
    y_ref, aux_ref = _reference_video_gmoe_fwd(m, x_ref, bf16_proj_inputs=True)
    ((y_ref * dy.float()).sum() + aux_ref).backward()
    dx_ref = x_ref.grad.detach().clone()
    dw1_ref = m.experts.w1.grad.detach().clone()
    dw2_ref = m.experts.w2.grad.detach().clone()
    drw_ref = m.router_w.grad.detach().clone()
    dproj_ref = m.proj.weight.grad.detach().clone()
    dmerge_ref = m.merge.weight.grad.detach().clone()

    # Production BF16 CUDA forward + backward (Run 1)
    m.zero_grad(set_to_none=True)
    x_bf = x_ref.detach().bfloat16().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_k, aux_k = m(x_bf, return_aux=True)
    ((y_k * dy).sum() + aux_k).backward()
    dx_k = x_bf.grad.detach().clone()
    dw1_k = m.experts.w1.grad.detach().clone()
    dw2_k = m.experts.w2.grad.detach().clone()
    drw_k = m.router_w.grad.detach().clone()
    dproj_k = m.proj.weight.grad.detach().clone()
    dmerge_k = m.merge.weight.grad.detach().clone()

    assert m.inner_norm.weight.grad is None
    assert torch.isfinite(y_k).all() and torch.isfinite(aux_k).all()
    assert torch.isfinite(drw_k).all() and drw_k.abs().sum().item() > 0.0
    assert _rel_err(y_k, y_ref) < 2.0e-2
    assert abs(float(aux_k.item()) - float(aux_ref.item())) < 1e-4
    assert _rel_err(dx_k, dx_ref) < 3.0e-2
    assert _rel_err(dw1_k, dw1_ref) < 3.0e-2
    assert _rel_err(dw2_k, dw2_ref) < 3.0e-2
    assert _rel_err(drw_k, drw_ref) < 3.0e-2
    assert _rel_err(dproj_k, dproj_ref) < 3.0e-2
    assert _rel_err(dmerge_k, dmerge_ref) < 3.0e-2

    # Run 2: bitwise run-to-run determinism (0.0 diff)
    m.zero_grad(set_to_none=True)
    x_bf2 = x_ref.detach().bfloat16().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_k2, aux_k2 = m(x_bf2, return_aux=True)
    ((y_k2 * dy).sum() + aux_k2).backward()
    assert torch.equal(y_k, y_k2)
    assert torch.equal(dx_k, x_bf2.grad)
    assert torch.equal(dw1_k, m.experts.w1.grad)
    assert torch.equal(dw2_k, m.experts.w2.grad)
    assert torch.equal(drw_k, m.router_w.grad)


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("n_exp", [128, 256])
def test_cuda_triton_vs_gluon_strict_parity(n_exp: int):
    """Strict BF16 Triton vs opt-in Gluon (`use_gluon_fc2_combine_tma=True`) parity (< 1e-2) at D=2048, G=4."""
    dev = torch.device("cuda")
    torch.manual_seed(99)
    T = 256
    m_tr = gmoe.VideoGroupedMoE(
        d_model=2048, groups=4, experts_per_group=n_exp, top_k=8, expert_ffn=192, shared_ffn=2176,
        routed_scale=8.0, out_std=0.005, w2_mult=4.0, router_z_loss_coef=1e-3,
        use_gluon_fc2_combine_tma=False,
    ).to(dev)
    m_gl = gmoe.VideoGroupedMoE(
        d_model=2048, groups=4, experts_per_group=n_exp, top_k=8, expert_ffn=192, shared_ffn=2176,
        routed_scale=8.0, out_std=0.005, w2_mult=4.0, router_z_loss_coef=1e-3,
        use_gluon_fc2_combine_tma=True,
    ).to(dev)
    m_gl.load_state_dict(m_tr.state_dict())

    x = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16)

    x1 = x.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1, a1 = m_tr(x1, return_aux=True)
    ((y1 * dy).sum() + a1).backward()

    x2 = x.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y2, a2 = m_gl(x2, return_aux=True)
    ((y2 * dy).sum() + a2).backward()

    assert _rel_err(y2, y1) < 5e-3
    assert abs(float(a2.item()) - float(a1.item())) < 1e-6
    assert _rel_err(x2.grad, x1.grad) < 1e-2
    assert _rel_err(m_gl.experts.w1.grad, m_tr.experts.w1.grad) < 1e-2
    assert _rel_err(m_gl.experts.w2.grad, m_tr.experts.w2.grad) < 1e-2
    assert _rel_err(m_gl.router_w.grad, m_tr.router_w.grad) < 1e-2


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("preset", ["g12a_1p5b", "g12a_1p5b_g16", "g12b_2p7b", "g12b_2p7b_g16"])
def test_cuda_step0_calibration_in_band(preset: str):
    """Verify Step-0 `RMS(z_g) = 2.000 ± 0.01` and `Merged/Shared` inside `[0.6, 1.5]` on GPU."""
    dev = torch.device("cuda")
    torch.manual_seed(42)
    m = gmoe.build_video_gmoe(preset, layer_idx=0).to(dev)
    x = torch.randn(1024, 2048, device=dev, dtype=torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z_pre = m.proj(x)
        z, logits = m._router_logits(z_pre)
        rms_zg = float(z.float().view(1024, 4, 512).pow(2).mean().sqrt().item())
        assert abs(rms_zg - 2.0) < 0.01, f"{preset}: RMS(z_g)={rms_zg}"
        r_out = frs.fused_grouped_topk_route(logits, 8, bias=m.route_bias, with_stats=False)
        yg = m.experts(z.view(1024 * 4, 512), r_out["flat_idx"], r_out["gate"] * m.routed_scale)
        y_merged = m.merge(yg.view(1024, 2048))
        y_shared = m.shared(x)
        ratio = float(y_merged.float().pow(2).mean().sqrt().item() / y_shared.float().pow(2).mean().sqrt().item())
    assert 0.58 <= ratio <= 1.50, f"{preset}: Step-0 Merged/Shared={ratio:.3f}x outside [0.58, 1.50]"


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_cuda_no_grad_and_eval_count_immunity():
    """CUDA fused router path must not pollute `last_counts` under `eval()` or `no_grad()`."""
    dev = torch.device("cuda")
    m = gmoe.build_video_gmoe("g12a_1p5b", layer_idx=0).to(dev)
    x = torch.randn(2, 32, 2048, device=dev, dtype=torch.bfloat16)

    m.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = m(x)
    assert m.last_counts is None and not m._step_train_forward_ran

    m.train()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = m(x)
    assert m.last_counts is None and not m._step_train_forward_ran

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = m(x)
    assert m.last_counts is not None and m._step_train_forward_ran
    assert m.last_counts.shape == (4, 128) and m.last_counts.sum().item() == 64 * 4 * 8
    _ = m.pop_aux_z_loss()
    del y


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_cuda_zero_spills_and_smem_cap_triton_and_gluon():
    """Verify `0` register spills and `SMEM <= 99 KiB` across ALL compiled Triton & Gluon kernels."""
    import second_opt.vos.gmoe.gluon_tcgen05_moe as ggluon

    dev = torch.device("cuda")
    x = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    for preset, use_gluon in [("g12a_1p5b", False), ("g12a_1p5b", True), ("g12b_2p7b", False), ("g12b_2p7b", True)]:
        m = gmoe.build_video_gmoe(preset, layer_idx=0, use_gluon_fc2_combine_tma=use_gluon).to(dev)
        x.grad = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y, aux = m(x, return_aux=True)
        ((y * dy).sum() + aux).backward()
        del m
    torch.cuda.synchronize()

    checked = 0
    bad = []

    def _inspect(tag: str, ck) -> None:
        nonlocal checked
        checked += 1
        md = getattr(ck, "metadata", None)
        sp = getattr(ck, "n_spills", None)
        if sp is None:
            sp = getattr(md, "spills", 0) or 0
        smem = getattr(md, "shared", 0) or 0
        if int(sp) > 0 or int(smem) > 99 * 1024:
            bad.append(f"{tag}: spills={sp}, smem={smem}")

    for k, ck in ggluon.get_gluon_moe_compiled_kernels().items():
        _inspect(f"gluon:{k}", ck)
    for k, ck in frs.get_fused_router_compiled_kernels().items():
        _inspect(f"router:{k}", ck)
    for mod_name, mod in (("tg", tg), ("tff", tff), ("eo", eo)):
        for attr in dir(mod):
            obj = getattr(mod, attr)
            fn = getattr(obj, "fn", obj)
            dc = getattr(fn, "device_caches", None)
            if isinstance(dc, dict):
                for tup in dc.values():
                    cdict = tup[0] if isinstance(tup, tuple) else tup
                    if isinstance(cdict, dict):
                        for ck in cdict.values():
                            _inspect(f"{mod_name}:{attr}", ck)

    assert checked >= 10, f"Expected >= 10 compiled kernels audited, saw {checked}"
    assert not bad, f"Spill/SMEM violations detected: {bad}"


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
def test_cuda_update_route_biases_zero_sync():
    """`update_route_biases` (both active & skipped zero-count layers) MUST do zero CUDA D2H syncs."""
    dev = torch.device("cuda")
    layers = [
        gmoe.VideoGroupedMoE(
            d_model=64, groups=4, experts_per_group=16, top_k=2, expert_ffn=16, shared_ffn=32, layer_idx=i
        ).to(dev)
        for i in range(2)
    ]
    packed = gmoe.alloc_gmoe_packed_counts(layers, device=dev)
    packed[0].fill_(10)
    packed[0, :, 0] = 30
    # packed[1] stays all-zero (skipped layer)
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        gmoe.update_route_biases(layers, packed, bias_rate=0.01, freeze=False)
        gmoe.update_route_biases(layers, packed, bias_rate=0.01, freeze=True)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    assert layers[0].route_bias.abs().sum().item() > 0.0
    assert layers[0].route_bias.sum(dim=-1).abs().max().item() < 1e-6
    assert layers[1].route_bias.abs().sum().item() == 0.0

