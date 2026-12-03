"""Wave-28 P1 CPU unit & contract tests: Decoupled Re-Entry Wakeup (`re@1` fix) + `occ_head_pos_weight`."""

from __future__ import annotations

import copy
import pytest
import torch

from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss
from src.models.base_vos import tensor_tree_nbytes
from src.models.compic2 import PS4xCompIC2MaskDecoder
from src.models.distill_vos_models import build_distill_vos_model
from src.train_distill import build_student_model


def _make_decoder_inputs(
    b: int = 2,
    k: int = 3,
    h16: int = 4,
    w16: int = 6,
    *,
    prev_vis_age: torch.Tensor | None = None,
    seed: int = 0,
):
    g = torch.Generator().manual_seed(seed)
    h8, w8 = h16 * 2, w16 * 2
    h4, w4 = h16 * 4, w16 * 4
    out_hw = (h16 * 16, w16 * 16)
    bk = b * k
    readout = torch.randn((b, k, 64, h16, w16), generator=g)
    f16 = torch.randn((b, 64, h16, w16), generator=g)
    p8 = torch.randn((b, 64, h8, w8), generator=g)
    p4 = torch.randn((b, 32, h4, w4), generator=g)
    warped_prev_s8 = torch.rand((bk, 1, h8, w8), generator=g)
    prev_flow_conf_s8 = torch.rand((bk, 1, h8, w8), generator=g)
    local_corr_s8 = torch.randn((bk, 4, h8, w8), generator=g)
    corr_2d = torch.rand((bk, 18, h16, w16), generator=g)
    extra_2d = torch.rand((bk, 25, h16, w16), generator=g)
    disc_2d = torch.randn((bk, 6, h16, w16), generator=g).tanh()
    prompt_ptr = torch.randn((b, k, 1, 64), generator=g)
    valid_objects = torch.ones((b, k), dtype=torch.bool)
    seen_objects = torch.ones((b, k), dtype=torch.bool)
    has_seen_prev = torch.ones((b, k), dtype=torch.bool)
    if prev_vis_age is None:
        prev_vis_age = torch.tensor([[0, 1, 5], [0, 3, 12]], dtype=torch.int32)[:b, :k]
    return dict(
        readout=readout,
        f16=f16,
        p8=p8,
        p4=p4,
        out_hw=out_hw,
        return_aux=True,
        valid_objects=valid_objects,
        seen_objects=seen_objects,
        warped_prev_s8=warped_prev_s8,
        prev_flow_conf_s8=prev_flow_conf_s8,
        return_pass1=True,
        local_corr_s8=local_corr_s8,
        corr_2d=corr_2d,
        disc_2d=disc_2d,
        prompt_ptr=prompt_ptr,
        has_seen_prev=has_seen_prev,
        extra_2d=extra_2d,
        prev_vis_age=prev_vis_age,
    )


def _small_compic2_decoder(*, use_reentry_wakeup: bool) -> PS4xCompIC2MaskDecoder:
    return PS4xCompIC2MaskDecoder(
        mem_dim=64,
        p8_dim=64,
        p4_dim=32,
        proto8_dim=32,
        proto4_dim=24,
        unc_dim=16,
        ps4_dim=16,
        s8_corr_hidden=16,
        comp_hidden=24,
        vis_hidden=16,
        use_reentry_wakeup=use_reentry_wakeup,
        reentry_hidden=24,
    )


def test_step0_warmstart_bit_exact_from_compic2() -> None:
    """Loading a Wave-27 CompIC2 state_dict into Wave-28 P1 gives exact 0.00e+00 Step-0 diff."""
    torch.manual_seed(11)
    dec_base = _small_compic2_decoder(use_reentry_wakeup=False).eval()
    dec_re = _small_compic2_decoder(use_reentry_wakeup=True).eval()

    # Exact +364 param delta and all new params tagged _no_muon=True
    n_base = sum(p.numel() for p in dec_base.parameters())
    n_re = sum(p.numel() for p in dec_re.parameters())
    assert n_re - n_base == 364

    missing, unexpected = dec_re.load_state_dict(dec_base.state_dict(), strict=False)
    assert not unexpected
    assert len(missing) == 6  # c1.w, c1.b, c2.w, c2.b, reentry_boost_gamma, reentry_relief_gamma
    for name, p in dec_re.named_parameters():
        if name in missing and p.ndim >= 2:
            assert getattr(p, "_no_muon", False) is True, f"{name} missing _no_muon=True"

    # Also simulate trained CompIC2 with non-zero comp_occ_gamma & comp_logit_gamma
    with torch.no_grad():
        dec_base.comp_occ_gamma.fill_(2.5)
        dec_re.comp_occ_gamma.fill_(2.5)
        dec_base.comp_logit_gamma.fill_(0.4)
        dec_re.comp_logit_gamma.fill_(0.4)

    inp = _make_decoder_inputs(b=2, k=3, h16=4, w16=6, seed=7)
    with torch.no_grad():
        out_base = dec_base(**inp)
        out_re = dec_re(**inp)

    for a, b_t in zip(out_base, out_re):
        assert torch.max(torch.abs(a - b_t)).item() == 0.0


def test_exact_zero_perturbation_when_prev_vis_age_is_zero() -> None:
    """Even after training (non-zero wakeup gammas), continuous tracking (`age == 0`) is 0.00e+00 unchanged."""
    torch.manual_seed(19)
    dec_base = _small_compic2_decoder(use_reentry_wakeup=False).eval()
    dec_re = _small_compic2_decoder(use_reentry_wakeup=True).eval()
    dec_re.load_state_dict(dec_base.state_dict(), strict=False)

    with torch.no_grad():
        dec_base.comp_occ_gamma.fill_(3.0)
        dec_re.comp_occ_gamma.fill_(3.0)
        dec_re.reentry_boost_gamma.fill_(2.0)
        dec_re.reentry_relief_gamma.fill_(0.9)

    inp = _make_decoder_inputs(
        b=2,
        k=3,
        h16=4,
        w16=6,
        prev_vis_age=torch.zeros((2, 3), dtype=torch.int32),
        seed=23,
    )
    with torch.no_grad():
        out_base = dec_base(**inp)
        out_re = dec_re(**inp)

    assert torch.max(torch.abs(out_base[0] - out_re[0])).item() == 0.0


def test_localized_reentry_wakeup_vs_absent_and_distractor_precision() -> None:
    """Re-entry frame (`age >= 1`) with anchor+disc match wakes up ONLY at object pixels; absent/distractor stays suppressed."""
    torch.manual_seed(31)
    dec_base = _small_compic2_decoder(use_reentry_wakeup=False).eval()
    dec_re = _small_compic2_decoder(use_reentry_wakeup=True).eval()
    dec_re.load_state_dict(dec_base.state_dict(), strict=False)

    with torch.no_grad():
        # Strong CompIC2 absence suppression + negative vis_pre_mlp (simulating Pass-1 tentative/asleep!)
        dec_base.comp_occ_gamma.fill_(4.0)
        dec_re.comp_occ_gamma.fill_(4.0)
        for m in (dec_base.vis_pre_mlp, dec_re.vis_pre_mlp):
            m[0].weight.zero_()
            m[0].bias.zero_()
            m[2].weight.zero_()
            m[2].bias.fill_(-4.0)  # p_vis_pre ~= 0.018 -> full global suppression
        # Configure reentry_conv to fire strongly on positive anchor+disc match (ch0/ch1/ch8/ch10) and reject negative disc margins
        c1, _, c2 = dec_re.reentry_conv
        c1.weight.zero_()
        c1.bias.zero_()
        # Feature 0: anchor match + prev_vis match + positive disc margin
        c1.weight[0, 0, 0, 0] = 2.0   # anc p_warp
        c1.weight[0, 4, 0, 0] = 2.0   # prev_vis p_warp
        c1.weight[0, 9, 0, 0] = 3.0   # disc m_cur_tanh (positive for target, negative for lookalike distractor!)
        c1.weight[0, 10, 0, 0] = 3.0  # disc m_anc_tanh
        c2.weight.zero_()
        c2.weight[0, 0, 0, 0] = 2.5
        c2.weight[1, 0, 0, 0] = 1.5
        c2.bias[0] = -4.0  # near-zero prob (~0.018) on absent/distractor frames
        c2.bias[1] = 0.0
        dec_re.reentry_boost_gamma.fill_(2.5)
        dec_re.reentry_relief_gamma.fill_(0.85)

    # Build 3 objects in B=1, K=3, all re-entering after occlusion (age=4):
    #   obj 0: true re-entry at bottom-right quadrant (y>=2, x>=3)
    #   obj 1: truly absent (dustbin=1, corr=0, disc=-0.5)
    #   obj 2: lookalike distractor (high anchor warp, NEGATIVE leave-one-out disc margins!)
    inp = _make_decoder_inputs(
        b=1,
        k=3,
        h16=4,
        w16=6,
        prev_vis_age=torch.tensor([[4, 4, 4]], dtype=torch.int32),
        seed=41,
    )
    corr = torch.zeros_like(inp["corr_2d"])
    extra = torch.zeros_like(inp["extra_2d"])
    disc = torch.zeros_like(inp["disc_2d"])
    corr[:, 7] = 1.0   # p_dust = 1 (absent default)
    extra[:, 7] = 1.0  # p_dust = 1 (absent default)

    # Obj 0: strong match in quadrant y>=2, x>=3
    corr[0, 0, 2:, 3:] = 0.95
    corr[0, 4:6, 2:, 3:] = 0.9
    corr[0, 7, 2:, 3:] = 0.05
    extra[0, 0, 2:, 3:] = 0.95
    extra[0, 4:6, 2:, 3:] = 0.9
    extra[0, 7, 2:, 3:] = 0.05
    disc[0, 1:4, 2:, 3:] = 0.9
    disc[0, 5, 2:, 3:] = 0.9

    # Obj 1: genuinely absent everywhere (dust=1, negative disc)
    disc[1, 1:4] = -0.8

    # Obj 2: lookalike distractor (anchor match high, leave-one-out disc margins strongly negative!)
    corr[2, 0, 2:, 3:] = 0.8
    extra[2, 0, 2:, 3:] = 0.8
    disc[2, 2, 2:, 3:] = -0.9
    disc[2, 3, 2:, 3:] = -0.9

    inp["corr_2d"] = corr
    inp["extra_2d"] = extra
    inp["disc_2d"] = disc

    with torch.no_grad():
        l_base = dec_base(**inp)[0]  # [1, 3, 64, 96]
        l_re = dec_re(**inp)[0]

    delta = l_re - l_base
    # Obj 0: strong positive lift inside re-entry quadrant (y>=32, x>=48), strictly larger than outside quadrant
    in_lift = delta[0, 0, 32:, 48:].mean().item()
    out_lift = delta[0, 0, :24, :36].mean().item()
    assert in_lift > 2.0, f"Expected strong localized re@1 wakeup lift, got {in_lift:.3f}"
    assert in_lift > out_lift + 0.5, f"Expected spatial localization (in={in_lift:.3f} vs out={out_lift:.3f})"

    # Obj 1 (genuinely absent) & Obj 2 (lookalike distractor): near-zero absFP lift!
    assert delta[0, 1].max().item() < 0.15, f"Absent frame leaked lift: {delta[0, 1].max().item():.4f}"
    assert delta[0, 2].max().item() < 0.15, f"Distractor frame leaked lift: {delta[0, 2].max().item():.4f}"


def test_zero_unused_ddp_params_even_when_age_is_zero() -> None:
    """Every parameter (including all 6 reentry params) gets finite non-None grad even when age == 0 everywhere."""
    torch.manual_seed(53)
    dec = _small_compic2_decoder(use_reentry_wakeup=True).train()
    inp = _make_decoder_inputs(
        b=1,
        k=2,
        h16=4,
        w16=4,
        prev_vis_age=torch.zeros((1, 2), dtype=torch.int32),
        seed=59,
    )
    logits, aux8, coarse4 = dec(**inp)
    loss = logits.float().square().mean() + aux8.float().square().mean() + coarse4.float().square().mean()
    loss.backward()

    unused = [n for n, p in dec.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused params in DDP: {unused}"
    for n, p in dec.named_parameters():
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"


def test_reentry_bf16_autocast_channels_last_and_compile_fullgraph() -> None:
    """Verify CPU BF16 autocast, channels_last (CL=1), and torch.compile(aot_eager, fullgraph=True)."""
    torch.manual_seed(61)
    dec = _small_compic2_decoder(use_reentry_wakeup=True).to(memory_format=torch.channels_last).train()
    with torch.no_grad():
        dec.reentry_boost_gamma.fill_(1.0)
        dec.reentry_relief_gamma.fill_(0.5)
        dec.comp_occ_gamma.fill_(2.0)

    inp = _make_decoder_inputs(b=1, k=2, h16=4, w16=6, seed=67)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_eager = dec(**inp)
    assert torch.isfinite(out_eager[0]).all()

    compiled = torch.compile(dec, backend="aot_eager", fullgraph=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_comp = compiled(**inp)
    assert torch.allclose(out_eager[0].float(), out_comp[0].float(), atol=1e-2, rtol=1e-2)
    out_comp[0].float().square().mean().backward()
    assert dec.reentry_boost_gamma.grad is not None and torch.isfinite(dec.reentry_boost_gamma.grad).all()
    assert dec.reentry_relief_gamma.grad is not None and torch.isfinite(dec.reentry_relief_gamma.grad).all()


def test_occ_head_pos_weight_chunked_legacy_parity_and_scaling() -> None:
    """occ_head_pos_weight==1.0 is bit-exact legacy; >1.0 scales positive vis==1 frames identically in chunked & legacy."""
    torch.manual_seed(71)
    b, t, k, h, w = 2, 4, 2, 16, 16
    logits = torch.randn((b, t, k + 1, h, w), requires_grad=True)
    obj_logits = torch.randn((b, t, k, h, w), requires_grad=True)
    pred_occ = torch.randn((b, t, k), requires_grad=True)

    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[:, 0, 2:6, 2:6] = 1
    targets[:, 0, 8:12, 8:12] = 2
    # Obj 1 visible on t=1,3 (absent on t=2); Obj 2 absent on t=1,2,3
    targets[:, 1, 2:6, 2:6] = 1
    targets[:, 3, 2:6, 2:6] = 1

    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, :] = True
    valid_objects = torch.ones((b, k), dtype=torch.bool)

    outputs = {"logits": logits, "obj_logits": obj_logits, "pred_occ": pred_occ}

    # 1. Exact chunked == legacy parity for both pos_weight=1.0 and pos_weight=2.5
    for pw in (1.0, 2.5):
        loss_leg = HardVOSLoss(
            ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0,
            occ_head_weight=1.0, occ_head_focal_gamma=2.0, occ_head_pos_weight=pw, chunk_frames=None,
        )
        loss_chk = HardVOSLoss(
            ce_weight=0.0, dice_weight=0.0, bce_weight=0.0, aux_weight=0.0,
            occ_head_weight=1.0, occ_head_focal_gamma=2.0, occ_head_pos_weight=pw, chunk_frames=2,
        )
        r_leg = loss_leg(outputs, targets, has_prompt, valid_objects)
        r_chk = loss_chk(outputs, targets, has_prompt, valid_objects)
        assert torch.isclose(r_leg["loss_occ"], r_chk["loss_occ"], atol=1e-6, rtol=1e-6)

    # 2. Verify DistillVOSLoss forwards occ_head_pos_weight and >1.0 strictly increases loss on visible frames
    d1 = DistillVOSLoss(occ_head_weight=0.5, occ_head_pos_weight=1.0)
    d2 = DistillVOSLoss(occ_head_weight=0.5, occ_head_pos_weight=2.0)
    assert d1.hard_vos.occ_head_pos_weight == 1.0
    assert d2.hard_vos.occ_head_pos_weight == 2.0
    r1 = d1.hard_vos(outputs, targets, has_prompt, valid_objects)
    r2 = d2.hard_vos(outputs, targets, has_prompt, valid_objects)
    assert r2["loss_occ"].item() > r1["loss_occ"].item()

    with pytest.raises(ValueError, match="occ_head_pos_weight"):
        HardVOSLoss(occ_head_pos_weight=0.0)


def test_full_128m_model_param_budget_carry_zero_and_builder_wiring() -> None:
    """Full 128M CompIC2+ReEntry model stays <= 3.00% of 128M, adds +364 params, +0B carry, and wires via build_student_model."""
    m_base = build_distill_vos_model(
        "vid_vit5_s8_sprint_compic2_orthrope_128m",
        drop_path_rate=0.0,
        ref_hw=(64, 64),
        ref_t=4,
        window_t=4,
    ).eval()
    m_re = build_student_model(
        {
            "arch": "vid_vit5_s8_sprint_compic2_orthrope_128m",
            "reentry_wakeup": True,
            "drop_path_rate": 0.0,
            "ref_hw": [64, 64],
            "window_t": 4,
        },
        crop_hw=(64, 64),
        clip_len=4,
    ).eval()

    assert m_re.arch_name == "vid_vit5_s8_sprint_compic2_reentry_orthrope_128m"
    assert getattr(m_re.mask_decoder, "use_reentry_wakeup", False) is True

    p_base = sum(p.numel() for p in m_base.parameters())
    p_re = sum(p.numel() for p in m_re.parameters())
    assert p_re - p_base == 364
    spread_pct = abs(p_re - 128_000_000) / 128_000_000 * 100.0
    assert spread_pct <= 3.00, f"Param spread {spread_pct:.3f}% exceeds 3.00%"

    # Exact +0 B streaming state & 0.00e+00 Step-0 warm-start end-to-end
    m_re.load_state_dict(m_base.state_dict(), strict=False)
    st_base = m_base.init_streaming_state(1, 2, 64, 64, torch.device("cpu"), torch.float32)
    st_re = m_re.init_streaming_state(1, 2, 64, 64, torch.device("cpu"), torch.float32)
    assert tensor_tree_nbytes(st_re) == tensor_tree_nbytes(st_base)

    frames = torch.randn((1, 4, 3, 64, 64))
    pm = torch.zeros((1, 4, 2, 64, 64))
    pm[:, 0, 0, 8:24, 8:24] = 1.0
    pm[:, 0, 1, 32:48, 32:48] = 1.0
    hp = torch.zeros((1, 4, 2), dtype=torch.bool)
    hp[:, 0, :] = True
    with torch.no_grad():
        out_b = m_base.forward_clip(frames, pm, hp, return_aux=False, return_features=False)
        out_r = m_re.forward_clip(frames, pm, hp, return_aux=False, return_features=False)
    assert torch.max(torch.abs(out_b["logits"] - out_r["logits"])).item() == 0.0


def test_k1_tiny_1x1_and_padded_object_invariance() -> None:
    """K=1, 1x1 tiny s16 feature map, set_reentry_wakeup toggle, and padded invalid object 0.00e+00 invariance."""
    torch.manual_seed(83)
    dec = _small_compic2_decoder(use_reentry_wakeup=True).eval()
    with torch.no_grad():
        dec.comp_occ_gamma.fill_(2.0)
        dec.reentry_boost_gamma.fill_(1.5)
        dec.reentry_relief_gamma.fill_(0.7)

    # K=1 and 1x1 s16 spatial shape (n16=1 < topk=4!)
    inp_1x1 = _make_decoder_inputs(
        b=1, k=1, h16=1, w16=1, prev_vis_age=torch.tensor([[3]], dtype=torch.int32), seed=85
    )
    with torch.no_grad():
        out_1x1 = dec(**inp_1x1)
    assert torch.isfinite(out_1x1[0]).all()

    # Padded object invariance: perturbing invalid slot k=1 must produce exact 0.00e+00 diff on valid slot k=0
    inp_pad1 = _make_decoder_inputs(
        b=1, k=2, h16=4, w16=4, prev_vis_age=torch.tensor([[4, 4]], dtype=torch.int32), seed=87
    )
    inp_pad1["valid_objects"] = torch.tensor([[True, False]])
    inp_pad1["seen_objects"] = torch.tensor([[True, False]])
    inp_pad1["has_seen_prev"] = torch.tensor([[True, False]])
    inp_pad2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in inp_pad1.items()}
    inp_pad2["corr_2d"][1].fill_(9.0)
    inp_pad2["extra_2d"][1].fill_(9.0)
    inp_pad2["disc_2d"][1].fill_(9.0)
    with torch.no_grad():
        l1 = dec(**inp_pad1)[0]
        l2 = dec(**inp_pad2)[0]
    assert torch.max(torch.abs(l1[:, 0] - l2[:, 0])).item() == 0.0

    # Toggle off/on cleanly
    dec.set_reentry_wakeup(False)
    assert dec.use_reentry_wakeup is False
    dec.set_reentry_wakeup(True)
    assert dec.use_reentry_wakeup is True


def test_w28_p1_1_step0_zero_init_relief_and_boost_gammas_train_cleanly_with_adamw() -> None:
    """W28-P1-1 / W29-P2: Zero-Conv `c2=0` + positive gammas give exact 0.0 Step-0 delta AND non-zero grads training cleanly under AdamW."""
    torch.manual_seed(91)
    dec = _small_compic2_decoder(use_reentry_wakeup=True).train()
    assert dec.reentry_relief_gamma.item() == pytest.approx(0.25)
    assert dec.reentry_boost_gamma.item() == pytest.approx(0.5)
    c2 = dec.reentry_conv[2]
    assert float(c2.weight.abs().max().item()) == 0.0
    assert float(c2.bias.abs().max().item()) == 0.0
    with torch.no_grad():
        # Active CompIC2 absence suppression + low p_vis_pre on re-entry frame (`age=3`)
        dec.comp_occ_gamma.fill_(3.0)
        dec.vis_pre_mlp[0].weight.zero_()
        dec.vis_pre_mlp[0].bias.zero_()
        dec.vis_pre_mlp[2].weight.zero_()
        dec.vis_pre_mlp[2].bias.fill_(-3.0)

    params = list(dec.reentry_conv.parameters()) + [dec.reentry_relief_gamma, dec.reentry_boost_gamma]
    opt = torch.optim.AdamW(params, lr=5e-2, weight_decay=0.0)
    inp = _make_decoder_inputs(
        b=1, k=2, h16=4, w16=6, prev_vis_age=torch.tensor([[3, 5]], dtype=torch.int32), seed=93
    )
    target_fg = torch.ones((1, 2, 64, 96))

    step0_c2_grad = 0.0
    step1_c1_grad = 0.0
    step1_relief_grad = 0.0
    step1_boost_grad = 0.0
    for st in range(15):
        opt.zero_grad(set_to_none=True)
        logits = dec(**inp)[0]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target_fg)
        loss.backward()
        if st == 0:
            step0_c2_grad = float(c2.weight.grad.abs().max().item())
        elif st == 1:
            step1_c1_grad = float(dec.reentry_conv[0].weight.grad.abs().max().item())
            step1_relief_grad = float(dec.reentry_relief_gamma.grad.item())
            step1_boost_grad = float(dec.reentry_boost_gamma.grad.item())
        opt.step()

    assert step0_c2_grad > 1e-4, f"c2 stuck/dead at Step 0: max_grad={step0_c2_grad:.3e}"
    assert step1_c1_grad > 1e-5, f"c1 stuck/dead at Step 1: max_grad={step1_c1_grad:.3e}"
    assert step1_relief_grad < -1e-4, f"reentry_relief_gamma stuck/dead at Step 1: grad={step1_relief_grad:.3e}"
    assert step1_boost_grad < -1e-4, f"reentry_boost_gamma stuck/dead at Step 1: grad={step1_boost_grad:.3e}"
    assert dec.reentry_relief_gamma.item() > 0.30, (
        f"reentry_relief_gamma failed to grow: {dec.reentry_relief_gamma.item():.6f}"
    )
    assert dec.reentry_boost_gamma.item() > 0.55, (
        f"reentry_boost_gamma failed to grow: {dec.reentry_boost_gamma.item():.6f}"
    )


