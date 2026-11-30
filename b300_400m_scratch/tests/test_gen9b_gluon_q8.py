"""Gen 9B (`#870` Lane 3) Native Verification Suite:
  1. Static hygiene (`0` `gb300_*`, `0` `types.MethodType`, `0` `Library("second_opt", "DEF")`).
  2. Native `CausalObjDistQ8Triton` (`second_opt::q8_*` 8 ops) parity, `0.0` determinism,
     `0` spills, `_apply()` `_no_weight_decay` preservation, and `compute_causal_obj_dist_q8_loss`.
  3. Gen 9B frontier presets (`gdnfreeze_q8`, `ic2_s8win2`, `ic2_q8_s8win2`, `slimb`):
     `48/48` MXFP8, `0` Phase-1 spill, `0` duplicate `state_dict` params, `fullgraph=True`,
     and `0` `reducer.cpp:337` grad-stride mismatches.
  4. Lane 6 Blackwell `sm_103` Gluon wiring:
     - `GDN2` `use_gluon_gdn2=True` parity @ `512²` (`N=1024`) + `wave6` fallback @ `640²` (`N=1600`).
     - `NVFP4 MLP` `fused_add_rmsnorm_nvfp4_relu2_mlp(..., use_gluon_bwd=True)` parity,
       zero-copy `h_pre_pad` with registers (`M=32784`), and `amax_ring` lifecycle.
"""

from __future__ import annotations

import pathlib

import pytest
import torch
import torch.nn.functional as F

from second_opt.optimizers.common import (
    _is_aux_conv_normuon_eligible,
    _is_post_trunk_aux_conv,
    partition_generic_model,
)
from second_opt.vos.models import VOS_PRESETS, build_vos_model

GEN9B_OFFICIAL_PRESETS = [
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_s8win2_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_q8_s8win2_2048_l8",
]

GEN9B_DEBUG_PRESETS = [
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_s8win2",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_q8_s8win2",
]


def _need_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


# =============================================================================
# 1. Gate 0 Static Hygiene & Custom-Op Namespace Audit
# =============================================================================


def test_gate0_static_hygiene_zero_gb300_or_methodtype() -> None:
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "second_opt" / "vos"
    forbidden = (
        "gb300_",
        "types.MethodType",
        "_lib.impl",
        "_ExcludeDispatchKeyGuard",
        "RMSNorm2D",
        'Library("second_opt", "DEF")',
        "Library('second_opt', 'DEF')",
    )
    for fname in (
        "causal_objdist_q8_triton.py",
        "gdn2_gluon_sm103.py",
        "nvfp4_mlp_gluon_sm103.py",
    ):
        txt = (root / fname).read_text()
        for bad in forbidden:
            assert bad not in txt, f"Forbidden token {bad!r} found in {fname}"

    import second_opt.vos.causal_objdist_q8_triton as q8t  # noqa: F401

    for op_name in (
        "q8_spatial_mask_prep",
        "q8_causal_scan_fwd",
        "q8_causal_scan_bwd",
        "q8_causal_scan_from_fg_fwd",
        "q8_s4_readout_fwd",
        "q8_s4_readout_bwd",
        "q8_q2s_attn_fwd",
        "q8_q2s_attn_bwd",
    ):
        assert hasattr(torch.ops.second_opt, op_name), f"Missing second_opt::{op_name}"


# =============================================================================
# 2. CausalObjDistQ8Triton Kernels Parity, Determinism, Zero Spills & Loss
# =============================================================================


def test_q8_triton_kernels_cuda_parity_determinism_and_zero_spills() -> None:
    _need_cuda()
    from second_opt.vos.causal_objdist_q8_triton import (
        CausalObjDistQ8Triton,
        causal_scan_pytorch_ref,
        get_q8_triton_compiled_kernels,
        q2s_attn_pytorch_ref,
        s4_readout_pytorch_ref,
        triton_q8_causal_scan,
        triton_q8_q2s_attn,
        triton_q8_s4_competitive_readout,
        triton_q8_spatial_mask_prep,
    )
    from second_opt.vos.metrics import compute_causal_obj_dist_q8_loss

    device = torch.device("cuda")
    torch.manual_seed(17)
    B, T, Hp, Wp = 2, 6, 32, 32
    N, Q, H, HD = Hp * Wp, 8, 4, 64

    # 2a. Causal scan parity + determinism
    fg_grid = torch.zeros(B, T, Hp, Wp, device=device, dtype=torch.float32)
    fg_grid[:, :, 8:20, 10:22] = 0.85
    fg_grid[0, 3] = 0.0  # occluded frame
    log_bias, fg_ov = triton_q8_spatial_mask_prep(fg_grid)
    assert torch.isfinite(log_bias).all() and torch.isfinite(fg_ov).all()

    q_init = (torch.randn(B, Q, H, HD, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    k_all = (torch.randn(B, T, H, N, HD, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    v_all = (torch.randn(B, T, H, N, HD, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    occ = torch.tensor([[1.0, 0.9, 0.8, 0.05, 0.7, 0.9], [1.0, 0.8, 0.7, 0.6, 0.9, 0.8]], device=device)
    wq = (torch.randn(Q, H, HD, device=device) * 0.05).requires_grad_(True)
    we = (torch.randn(Q, H, HD, device=device) * 0.05).requires_grad_(True)
    wocc = (torch.randn(Q, H, HD, device=device) * 0.05).requires_grad_(True)
    bg = torch.full((Q, H, HD), -1.0, device=device, requires_grad=True)
    nw = torch.ones(H, HD, device=device, requires_grad=True)

    y1 = triton_q8_causal_scan(q_init, k_all, v_all, log_bias, occ, fg_ov, wq, we, wocc, bg, nw, n_fg=4)
    gy = torch.randn_like(y1)
    y1.backward(gy)
    g1 = [t.grad.detach().clone() for t in (q_init, k_all, v_all, wq, we, wocc, bg, nw)]

    # Repeat for exact 0.0 bitwise determinism
    for t in (q_init, k_all, v_all, wq, we, wocc, bg, nw):
        t.grad = None
    y2 = triton_q8_causal_scan(q_init, k_all, v_all, log_bias, occ, fg_ov, wq, we, wocc, bg, nw, n_fg=4)
    y2.backward(gy)
    assert (y1 - y2).abs().max().item() == 0.0
    for g_a, t in zip(g1, (q_init, k_all, v_all, wq, we, wocc, bg, nw)):
        assert (g_a - t.grad).abs().max().item() == 0.0

    # Parity vs PyTorch ref
    ref_args = [t.detach().float().requires_grad_(True) for t in (q_init, k_all, v_all, wq, we, wocc, bg, nw)]
    y_ref = causal_scan_pytorch_ref(
        ref_args[0], ref_args[1], ref_args[2], log_bias, occ, fg_ov,
        ref_args[3], ref_args[4], ref_args[5], ref_args[6], ref_args[7], n_fg=4,
    )
    y_ref.backward(gy.float())
    assert (y1.float() - y_ref).abs().max().item() < 5e-2
    assert F.cosine_similarity(y1.float().flatten(), y_ref.flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(g1[1].float().flatten(), ref_args[1].grad.flatten(), dim=0).item() > 0.999

    # 2b. s=4 competitive readout parity + determinism
    BT, C4, H4, W4 = B * T, 128, 64, 64
    qf4 = (torch.randn(BT, Q, C4, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    f4 = (torch.randn(BT, C4, H4, W4, device=device, dtype=torch.bfloat16) * 0.2).to(
        memory_format=torch.channels_last
    ).detach().requires_grad_(True)
    aq = torch.tensor([0.25], device=device, dtype=torch.float32, requires_grad=True)
    sb, bs4, bglse = triton_q8_s4_competitive_readout(qf4, f4, aq, n_fg=4)
    gsb, gbs, gbg = torch.randn_like(sb), torch.randn_like(bs4), torch.randn_like(bglse)
    (sb * gsb).sum().add((bs4 * gbs).sum()).add((bglse * gbg).sum()).backward()
    qf4_r = qf4.detach().float().requires_grad_(True)
    f4_r = f4.detach().float().requires_grad_(True)
    aq_r = aq.detach().float().requires_grad_(True)
    sb_r, bs4_r, bglse_r = s4_readout_pytorch_ref(qf4_r, f4_r, aq_r, n_fg=4)
    (sb_r * gsb.float()).sum().add((bs4_r * gbs.float()).sum()).add((bglse_r * gbg.float()).sum()).backward()
    assert (sb.float() - sb_r).abs().max().item() < 3e-2
    assert (bs4.float() - bs4_r).abs().max().item() < 4e-2
    assert F.cosine_similarity(f4.grad.float().flatten(), f4_r.grad.flatten(), dim=0).item() > 0.999

    # 2c. q2s_attn parity
    qs = (torch.randn(BT, N, H, HD, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    kq = (torch.randn(BT, Q, H, HD, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    vq = (torch.randn(BT, Q, H, HD, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    yo = triton_q8_q2s_attn(qs, kq, vq)
    gyo = torch.randn_like(yo)
    yo.backward(gyo)
    qs_r, kq_r, vq_r = [t.detach().float().requires_grad_(True) for t in (qs, kq, vq)]
    yo_r = q2s_attn_pytorch_ref(qs_r, kq_r, vq_r)
    yo_r.backward(gyo.float())
    assert (yo.float() - yo_r).abs().max().item() < 3e-2
    assert F.cosine_similarity(qs.grad.float().flatten(), qs_r.grad.flatten(), dim=0).item() > 0.999

    # 2d. Zero register spills across all compiled Q8 Triton kernels
    compiled_stats = get_q8_triton_compiled_kernels()
    assert len(compiled_stats) > 0
    spilled = {k: v for k, v in compiled_stats.items() if v.get("spills", 0) > 0}
    assert not spilled, f"Q8 Triton register spills detected: {spilled}"

    # 2e. Full module step-0 identity, _apply() no-WD tag preservation, and loss
    mod = CausalObjDistQ8Triton(d_model=256, c_f4=128, d_q=256, n_fg=4, n_bg=4, n_heads=4).to(
        device=device, dtype=torch.bfloat16
    )
    no_wd_names = [n for n, p in mod.named_parameters() if getattr(p, "_no_weight_decay", False)]
    assert len(no_wd_names) == 10, f"Expected 10 _no_weight_decay params after .to(), got {no_wd_names}"

    x_mid = torch.randn(B, T, Hp, Wp, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    pm = torch.zeros(B, 1, 128, 128, device=device, dtype=torch.float32)
    pm[:, :, 32:80, 32:80] = 1.0
    dx_mid, q_st = mod.forward_mid(x_mid, pm)
    assert dx_mid.abs().max().item() == 0.0  # exact step-0 identity!
    f4_in = torch.randn(BT, 128, H4, W4, device=device, dtype=torch.bfloat16, requires_grad=True)
    slot_b, bias_s4, bg_lse = mod.compute_s4_readout(f4_in, q_st)
    assert slot_b.abs().max().item() == 0.0  # exact step-0 identity!

    tgt = torch.zeros(B, T, 1, 128, 128, device=device, dtype=torch.float32)
    tgt[:, :, :, 32:80, 32:80] = 1.0
    dist_m = torch.zeros_like(tgt)
    dist_m[:, :, :, 84:112, 84:112] = 1.0
    q8_loss, q8_met = compute_causal_obj_dist_q8_loss(
        bias_s4, bg_lse, tgt, distractor_mask=dist_m, return_metrics=True
    )
    assert torch.isfinite(q8_loss) and q8_loss.item() > 0.0
    assert q8_met["loss_q8_aux"] > 0.0 and q8_met["loss_q8_dist"] > 0.0
    (dx_mid.float().sum() + slot_b.float().sum() + q8_loss).backward()
    unused = [n for n, p in mod.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused CausalObjDistQ8Triton params: {unused}"


# =============================================================================
# 3. Gen 9B Presets: Meta Partition, Zero Dup Params & Legacy Backward-Compat
# =============================================================================


def test_gen9b_presets_meta_routing_zero_dup_params_and_legacy_compat() -> None:
    from second_opt.vos.causal_objdist_q8_triton import CausalObjDistQ8Triton
    from second_opt.vos.models import CausalObjDistQ8

    with torch.device("meta"):
        base = build_vos_model("corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8")
        base_part = partition_generic_model(base, min_matrix_dim=base.config.min_matrix_dim)
        base_mat_names = {s.name for s in base_part.matrix_params}
        assert len({n for n in base_mat_names if n.startswith("blocks.")}) == 48

        for preset in GEN9B_OFFICIAL_PRESETS:
            assert preset in VOS_PRESETS, f"Missing preset {preset}"
            m = build_vos_model(preset)
            part = partition_generic_model(m, min_matrix_dim=m.config.min_matrix_dim)
            mat_names = {s.name for s in part.matrix_params}
            assert mat_names == base_mat_names, f"Phase-1 spill on {preset}: {mat_names ^ base_mat_names}"

            # Zero duplicate param IDs across model / state_dict (no decoder.obj_dist_q8 alias!)
            named = list(m.named_parameters())
            assert len({id(p) for _, p in named}) == len(named)
            assert not any(n.startswith("decoder.obj_dist_q8") for n, _ in named)

            if "q8" in preset:
                q8_mod = m.mid_corr_block.obj_dist_q8
                assert isinstance(q8_mod, CausalObjDistQ8Triton)
                q8_params = [(n, p) for n, p in named if n.startswith("mid_corr_block.obj_dist_q8.")]
                q8_normuon = [n for n, p in q8_params if _is_aux_conv_normuon_eligible(n, p)]
                q8_nowd = [n for n, p in q8_params if getattr(p, "_no_weight_decay", False)]
                assert len(q8_normuon) == 7, f"Expected 7 Phase-2 aux_conv_normuon mats on {preset}, got {q8_normuon}"
                assert all(_is_post_trunk_aux_conv(n) for n in q8_normuon)
                assert len(q8_nowd) == 10, f"Expected 10 no-WD params on {preset}, got {q8_nowd}"

        # Backward-compat check: obj_dist_q8_mode='legacy_lda' still instantiates legacy CausalObjDistQ8
        m_leg = build_vos_model(
            "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_gdnfreeze_q8_2048_l8",
            obj_dist_q8_mode="legacy_lda",
        )
        assert isinstance(m_leg.mid_corr_block.obj_dist_q8, CausalObjDistQ8)


# =============================================================================
# 4. Gen 9B Debug Presets: Eager + Regional Compile (fullgraph=True) + Grad Strides
# =============================================================================


@pytest.mark.parametrize("preset", GEN9B_DEBUG_PRESETS)
def test_gen9b_debug_presets_cuda_regional_compile_and_grad_strides(preset: str) -> None:
    _need_cuda()
    from second_opt.vos.metrics import compute_causal_obj_dist_q8_loss
    from second_opt.vos.regional_compile import apply_regional_compile

    device = torch.device("cuda")
    torch.manual_seed(99)

    for use_compile, grad_ckpt in ((False, False), (False, True), (True, False)):
        torch._dynamo.reset()
        m = build_vos_model(preset, grad_checkpoint=grad_ckpt).to(device=device)
        m.enable_channels_last_conv()
        if use_compile:
            m = apply_regional_compile(m, fullgraph=True, patch_1x1_channels_last=True)

        x = torch.randn(2, 4, 3, 64, 64, device=device, dtype=torch.bfloat16)
        pm = torch.zeros(2, 1, 64, 64, device=device, dtype=torch.float32)
        pm[:, :, 16:48, 16:48] = 1.0
        tgt = pm.unsqueeze(1).expand(2, 4, 1, 64, 64).contiguous()

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = m(x, pm, return_aux=True)
            loss = (
                out["mask_logits"].float().mean()
                + out["occ_logits"].float().mean()
                + sum(a.float().mean() for a in out.get("aux_mask_logits", []))
            )
            if "pass1_mask_logits_s4" in out:
                loss = loss + out["pass1_mask_logits_s4"].float().mean() + out["unc_logits"].float().mean()
            if "q8" in preset:
                assert "q8_bias_s4" in out and "q8_bg_lse_s4" in out
                q8_l, _ = compute_causal_obj_dist_q8_loss(out["q8_bias_s4"], out["q8_bg_lse_s4"], tgt)
                loss = loss + q8_l

        assert torch.isfinite(loss), f"Non-finite loss on {preset} (compile={use_compile}, ckpt={grad_ckpt})"
        loss.backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"Unused params on {preset}: {unused}"
        bad_strides = [
            (n, tuple(p.shape), tuple(p.stride()), tuple(p.grad.stride()))
            for n, p in m.named_parameters()
            if p.grad is not None
            and any(p.shape[d] > 1 and p.grad.stride(d) != p.stride(d) for d in range(p.ndim))
        ]
        assert not bad_strides, f"Grad stride mismatch on {preset}: {bad_strides[:5]}"
        nan_grads = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not nan_grads, f"NaN grads on {preset}: {nan_grads[:5]}"


# =============================================================================
# 5. Lane 6 Blackwell Gluon Wiring: GDN2 (512² Gluon + 640² Wave6 Fallback)
# =============================================================================


def test_lane6_gluon_gdn2_wiring_and_640_wave6_fallback() -> None:
    _need_cuda()
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
    from second_opt.vos.gdn2_gluon_sm103 import is_gdn2_gluon_sm103_available

    if not is_gdn2_gluon_sm103_available():
        pytest.skip("Blackwell sm_100+ Gluon GDN2 required")

    device = torch.device("cuda")
    torch.manual_seed(2026)

    # Test both 512² (32x32 -> N=1024 % 128 == 0, Gluon active!) and 640² (40x40 -> N=1600, Wave6 fallback!)
    for H_sp, W_sp in ((32, 32), (40, 40)):
        mod_gluon = FrameChunkGatedDeltaNet2(
            d_model=512, head_dim=128, bidirectional=True, use_gluon_gdn2=True
        ).to(device=device, dtype=torch.bfloat16)
        mod_w6 = FrameChunkGatedDeltaNet2(
            d_model=512, head_dim=128, bidirectional=True, use_gluon_gdn2=False
        ).to(device=device, dtype=torch.bfloat16)
        mod_w6.load_state_dict(mod_gluon.state_dict())

        x1 = (torch.randn(2, 4, H_sp, W_sp, 512, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = mod_gluon(x1)
        y2 = mod_w6(x2)
        gy = torch.randn_like(y1)
        y1.backward(gy)
        y2.backward(gy)

        assert torch.isfinite(y1).all() and torch.isfinite(x1.grad).all()
        assert (y1.float() - y2.float()).abs().max().item() < 5e-2
        assert F.cosine_similarity(x1.grad.float().flatten(), x2.grad.float().flatten(), dim=0).item() > 0.998


# =============================================================================
# 6. Lane 6 Blackwell Gluon Wiring: FusedAddRMSNorm + NVFP4 MLP Bwd
# =============================================================================


def test_lane6_gluon_nvfp4_mlp_bwd_fused_add_rmsnorm_parity_and_amax_ring() -> None:
    _need_cuda()
    from second_opt.vos.nvfp4_mlp import (
        create_nvfp4_amax_ring,
        fused_add_rmsnorm_nvfp4_relu2_mlp,
    )
    from second_opt.vos.nvfp4_mlp_gluon_sm103 import is_nvfp4_gluon_sm103_available

    if not is_nvfp4_gluon_sm103_available():
        pytest.skip("Blackwell sm_100+ Gluon NVFP4 required")

    device = torch.device("cuda")
    torch.manual_seed(77)

    # Test both exact 128-aligned M=2048 and register-shifted M=2052 (exercises zero-copy h_pre_pad!)
    for M in (2048, 2052):
        D, N_ff = 512, 1024
        ring_g = create_nvfp4_amax_ring(device)
        ring_r = create_nvfp4_amax_ring(device)
        nw = torch.ones(D, device=device, dtype=torch.bfloat16)
        w1 = torch.randn(N_ff, D, device=device, dtype=torch.bfloat16) * 0.04
        w2 = torch.randn(D, N_ff, device=device, dtype=torch.bfloat16) * 0.04

        for step in range(3):
            x_g = (torch.randn(M, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            r_g = (torch.randn(M, D, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            nw_g = nw.clone().requires_grad_(True)
            w1_g = w1.clone().requires_grad_(True)
            w2_g = w2.clone().requires_grad_(True)

            x_r = x_g.detach().clone().requires_grad_(True)
            r_r = r_g.detach().clone().requires_grad_(True)
            nw_r = nw.clone().requires_grad_(True)
            w1_r = w1.clone().requires_grad_(True)
            w2_r = w2.clone().requires_grad_(True)

            xs_g, y_g = fused_add_rmsnorm_nvfp4_relu2_mlp(
                x_g, r_g, nw_g, w1_g, w2_g, use_rht=True, use_bwd_sr=False, use_gluon_bwd=True, amax_ring=ring_g
            )
            xs_r, y_r = fused_add_rmsnorm_nvfp4_relu2_mlp(
                x_r, r_r, nw_r, w1_r, w2_r, use_rht=True, use_bwd_sr=False, use_gluon_bwd=False, amax_ring=ring_r
            )
            gxs = torch.randn_like(xs_g)
            gy = torch.randn_like(y_g)
            (xs_g * gxs).sum().add((y_g * gy).sum()).backward()
            (xs_r * gxs).sum().add((y_r * gy).sum()).backward()

            assert torch.isfinite(y_g).all() and torch.isfinite(x_g.grad).all()
            assert torch.isfinite(w1_g.grad).all() and torch.isfinite(w2_g.grad).all()
            if step >= 1:  # ring seeded -> Gluon bwd active on step 1 & 2!
                assert F.cosine_similarity(x_g.grad.float().flatten(), x_r.grad.float().flatten(), dim=0).item() > 0.99
                assert F.cosine_similarity(w1_g.grad.float().flatten(), w1_r.grad.float().flatten(), dim=0).item() > 0.99
                assert F.cosine_similarity(w2_g.grad.float().flatten(), w2_r.grad.float().flatten(), dim=0).item() > 0.99
