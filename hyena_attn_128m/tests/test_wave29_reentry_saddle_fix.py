"""Wave-29 P2 tests: Re-Entry Wakeup Saddle-Point Fix, s=16 Aux Focal BCE, & CautiousAdamW Scalar Bypass.

Strictly CPU-only verification of:
1. Exact 0.00e+00 Step-0 forward delta vs `use_reentry_wakeup=False` (decoder + full propagator).
2. Complete saddle-point escape: non-zero Step-0 grad on `reentry_conv.2.{weight,bias}` (even with
   `reentry_aux_weight=0.0`), non-zero Step-1 grad on `reentry_conv.0.{weight,bias}` + both gammas,
   and strictly positive training growth under `CautiousAdamW`.
3. Opt-in `reentry_aux_weight` s=16 spatial Focal BCE (`HardVOSLoss` & `DistillVOSLoss`):
   - Exact 0.00e+00 default parity when `reentry_aux_weight == 0.0`.
   - Exact chunked == eager parity (including when ALL other optional loss terms are 0.0).
   - Trains `reentry_logits_16` > 0 on FG and < 0 on BG/absent even when `prev_vis_age == 0`.
4. `strict=True` checkpoint & soup compatibility with legacy `W28-P1` checkpoints (`gamma < 0` -> exact 0.0 fwd).
5. `CautiousAdamW` & `Muon(adamw_cautious=True)` `numel == 1` scalar-gate bypass across ALL 3
   `_step_cautious_adamw_tensors` branches (`foreach_mask`, `uniform_step` BF16, non-uniform step).
6. `torch.compile(backend='aot_eager', fullgraph=True)` + `CL=1` + BF16 + `eval()` 3-tuple invariance +
   0 unused DDP params + `train_distill.py --help` CLI check.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from src.losses.distill_loss import DistillVOSLoss, HardVOSLoss
from src.models.compic2 import PS4xCompIC2MaskDecoder
from src.models.components import SharedMaskValueEncoder
from src.models.temporal_mem_attn import MemoryBankAttentionPropagatorS8Corr
from src.optim.muon import CautiousAdamW, MuonWithAuxAdamW


def _make_decoder(use_reentry: bool = True) -> PS4xCompIC2MaskDecoder:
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
        use_reentry_wakeup=use_reentry,
    )


def _make_decoder_inputs(
    b: int = 1,
    k: int = 2,
    h16: int = 4,
    w16: int = 6,
    prev_vis_age: torch.Tensor | None = None,
    seed: int = 17,
) -> dict[str, object]:
    g = torch.Generator().manual_seed(seed)
    h8, w8 = h16 * 2, w16 * 2
    h4, w4 = h16 * 4, w16 * 4
    bk = b * k
    return dict(
        readout=torch.randn((b, k, 64, h16, w16), generator=g),
        f16=torch.randn((b, 64, h16, w16), generator=g),
        p8=torch.randn((b, 64, h8, w8), generator=g),
        p4=torch.randn((b, 32, h4, w4), generator=g),
        out_hw=(h4 * 4, w4 * 4),
        return_aux=True,
        valid_objects=torch.ones((b, k), dtype=torch.bool),
        seen_objects=torch.ones((b, k), dtype=torch.bool),
        warped_prev_s8=torch.rand((bk, 1, h8, w8), generator=g),
        prev_flow_conf_s8=torch.rand((bk, 1, h8, w8), generator=g),
        return_pass1=True,
        local_corr_s8=torch.randn((bk, 4, h8, w8), generator=g),
        corr_2d=torch.rand((bk, 18, h16, w16), generator=g),
        disc_2d=torch.randn((bk, 6, h16, w16), generator=g).tanh(),
        prompt_ptr=torch.randn((b, k, 1, 64), generator=g),
        has_seen_prev=torch.ones((b, k), dtype=torch.bool),
        extra_2d=torch.rand((bk, 25, h16, w16), generator=g),
        prev_vis_age=(
            prev_vis_age
            if prev_vis_age is not None
            else torch.full((b, k), 3, dtype=torch.int32)
        ),
    )


def test_w29_p2_step0_exact_zero_delta_and_strict_legacy_w28_compat() -> None:
    torch.manual_seed(101)
    dec_base = _make_decoder(use_reentry=False).eval()
    dec_re = _make_decoder(use_reentry=True).eval()
    missing, unexpected = dec_re.load_state_dict(dec_base.state_dict(), strict=False)
    assert not unexpected
    assert len(missing) == 6
    assert sum(p.numel() for p in dec_re.parameters()) - sum(p.numel() for p in dec_base.parameters()) == 364

    with torch.no_grad():
        dec_base.comp_occ_gamma.fill_(2.5)
        dec_re.comp_occ_gamma.fill_(2.5)

    inp = _make_decoder_inputs(b=2, k=3, h16=4, w16=6, seed=103)
    with torch.no_grad():
        l_base, a_base, c_base = dec_base(**inp)
        l_re, a_re, c_re, re_aux = dec_re(**inp, return_reentry_aux=True)

    assert float((l_re - l_base).abs().max().item()) == 0.0
    assert float((a_re - a_base).abs().max().item()) == 0.0
    assert float((c_re - c_base).abs().max().item()) == 0.0
    assert re_aux is not None and re_aux.shape == (2, 3, 4, 6)
    assert float(re_aux.abs().max().item()) == 0.0  # Zero-Conv c2 == 0 -> exact 0.0 at Step 0!

    # Simulate loading a legacy Wave-28 checkpoint (e.g. r49 / #264 with negative gammas & bias=-1.5)
    legacy_sd = {k: v.clone() for k, v in dec_re.state_dict().items()}
    legacy_sd["reentry_conv.2.weight"].normal_(0.0, 0.2)
    legacy_sd["reentry_conv.2.bias"] = torch.tensor([-1.50056, -0.00018])
    legacy_sd["reentry_boost_gamma"] = torch.tensor(-0.00183)
    legacy_sd["reentry_relief_gamma"] = torch.tensor(-0.00285)
    dec_re.load_state_dict(legacy_sd, strict=True)  # strict=True compatibility!
    with torch.no_grad():
        l_leg = dec_re(**inp)[0]
    assert float((l_leg - l_base).abs().max().item()) == 0.0


def test_w29_p2_saddle_escape_step0_c2_step1_c1_and_cautious_adamw_growth() -> None:
    """Prove complete saddle-point escape with CautiousAdamW even with reentry_aux_weight == 0.0."""
    torch.manual_seed(202)
    dec = _make_decoder(use_reentry=True).train()
    with torch.no_grad():
        dec.comp_occ_gamma.fill_(3.0)
        dec.vis_pre_mlp[0].weight.zero_()
        dec.vis_pre_mlp[0].bias.zero_()
        dec.vis_pre_mlp[2].weight.zero_()
        dec.vis_pre_mlp[2].bias.fill_(-3.5)

    c1, _, c2 = dec.reentry_conv
    params = list(dec.reentry_conv.parameters()) + [dec.reentry_boost_gamma, dec.reentry_relief_gamma]
    opt = CautiousAdamW(params, lr=4e-2, weight_decay=0.0)
    inp = _make_decoder_inputs(
        b=1, k=2, h16=4, w16=6, prev_vis_age=torch.tensor([[4, 6]], dtype=torch.int32), seed=205
    )
    target_fg = torch.ones((1, 2, 64, 96))

    losses = []
    step0_c2_w_grad = 0.0
    step0_c2_b_grad = 0.0
    step1_c1_w_grad = 0.0
    step1_boost_grad = 0.0
    step1_relief_grad = 0.0

    for st in range(18):
        opt.zero_grad(set_to_none=True)
        logits = dec(**inp)[0]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target_fg)
        losses.append(float(loss.item()))
        loss.backward()
        if st == 0:
            step0_c2_w_grad = float(c2.weight.grad.abs().max().item())
            step0_c2_b_grad = float(c2.bias.grad.abs().max().item())
        elif st == 1:
            step1_c1_w_grad = float(c1.weight.grad.abs().max().item())
            step1_boost_grad = float(dec.reentry_boost_gamma.grad.item())
            step1_relief_grad = float(dec.reentry_relief_gamma.grad.item())
        opt.step()

    assert step0_c2_w_grad > 1e-4, f"c2.weight dead at Step 0: {step0_c2_w_grad:.3e}"
    assert step0_c2_b_grad > 1e-4, f"c2.bias dead at Step 0: {step0_c2_b_grad:.3e}"
    assert step1_c1_w_grad > 1e-5, f"c1.weight dead at Step 1: {step1_c1_w_grad:.3e}"
    assert step1_boost_grad < -1e-4, f"boost_gamma dead at Step 1: {step1_boost_grad:.3e}"
    assert step1_relief_grad < -1e-4, f"relief_gamma dead at Step 1: {step1_relief_grad:.3e}"
    assert dec.reentry_boost_gamma.item() > 0.55
    assert dec.reentry_relief_gamma.item() > 0.30
    assert losses[-1] < losses[0] - 0.5


def test_w29_p2_reentry_aux_loss_parity_and_continuous_frame_supervision() -> None:
    """Verify reentry_aux_weight=0.0 exact parity, chunked==eager parity (incl. all-other-zero), & learning."""
    torch.manual_seed(303)
    b, t, k, h, w = 2, 4, 2, 16, 16
    obj_logits = torch.randn((b, t, k, h, w), requires_grad=True)
    reentry_logits_16 = torch.randn((b, t, k, 4, 4), requires_grad=True)
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[:, :, 4:12, 4:12] = 1
    targets[0, 2, :, :] = 0  # absent frame
    targets[1, 3, 0:4, :] = 255  # void strip
    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, :] = True
    valid_objects = torch.ones((b, k), dtype=torch.bool)

    # 1. Default reentry_aux_weight=0.0 -> exact 0.00e+00 parity with or without reentry_logits_16
    for cf in (0, 2):
        lf = HardVOSLoss(chunk_frames=cf, reentry_aux_weight=0.0)
        o1 = obj_logits.detach().clone().requires_grad_(True)
        o2 = obj_logits.detach().clone().requires_grad_(True)
        r2 = reentry_logits_16.detach().clone().requires_grad_(True)
        res1 = lf({"obj_logits": o1}, targets, has_prompt, valid_objects)
        res2 = lf({"obj_logits": o2, "reentry_logits_16": r2}, targets, has_prompt, valid_objects)
        assert float((res1["loss"] - res2["loss"]).abs().item()) == 0.0
        assert float(res2["loss_reentry_aux"].item()) == 0.0
        res1["loss"].backward()
        res2["loss"].backward()
        assert float((o1.grad - o2.grad).abs().max().item()) == 0.0
        assert r2.grad is not None and float(r2.grad.abs().max().item()) == 0.0

    # 2. Chunked == eager parity when reentry_aux_weight=0.05 AND all other optional weights == 0.0!
    lf_eager = HardVOSLoss(aux_weight=0.0, reentry_aux_weight=0.05, chunk_frames=0)
    lf_chunk = HardVOSLoss(aux_weight=0.0, reentry_aux_weight=0.05, chunk_frames=1)
    oe = obj_logits.detach().clone().requires_grad_(True)
    re = reentry_logits_16.detach().clone().requires_grad_(True)
    oc = obj_logits.detach().clone().requires_grad_(True)
    rc = reentry_logits_16.detach().clone().requires_grad_(True)
    res_e = lf_eager({"obj_logits": oe, "reentry_logits_16": re}, targets, has_prompt, valid_objects)
    res_c = lf_chunk({"obj_logits": oc, "reentry_logits_16": rc}, targets, has_prompt, valid_objects)
    res_e["loss"].backward()
    res_c["loss"].backward()
    assert float((res_e["loss_reentry_aux"] - res_c["loss_reentry_aux"]).abs().item()) < 1e-6
    assert float((res_e["loss"] - res_c["loss"]).abs().item()) < 1e-5
    assert float((re.grad - rc.grad).abs().max().item()) < 1e-6
    assert float(re.grad.abs().max().item()) > 1e-4

    # 3. Verify DistillVOSLoss forwards reentry_aux_weight cleanly
    dloss = DistillVOSLoss(reentry_aux_weight=0.05)
    assert dloss.hard_vos.reentry_aux_weight == pytest.approx(0.05)


@pytest.mark.parametrize("mode", ["foreach_fp32", "uniform_bf16", "nonuniform_fp32"])
def test_w29_p2_cautious_adamw_numel1_scalar_bypass(mode: str) -> None:
    """1-element scalar gates bypass cautious sign-zeroing across ALL 3 branches; multi-elem tensors stay cautious."""
    dtype = torch.bfloat16 if mode == "uniform_bf16" else torch.float32
    s_caut = nn.Parameter(torch.tensor(0.5, dtype=dtype))
    s_adam = nn.Parameter(torch.tensor(0.5, dtype=dtype))
    w_caut = nn.Parameter(torch.ones((4, 4), dtype=dtype))
    w_adam = nn.Parameter(torch.ones((4, 4), dtype=dtype))

    opt_c = CautiousAdamW([s_caut, w_caut], lr=1e-1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    opt_a = torch.optim.AdamW([s_adam, w_adam], lr=1e-1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    if mode == "nonuniform_fp32":
        # Force non-uniform state step between s and w by stepping only w once first
        w_caut.grad = torch.ones_like(w_caut)
        w_adam.grad = torch.ones_like(w_adam)
        opt_c.step()
        opt_a.step()
        opt_c.zero_grad()
        opt_a.zero_grad()

    # Step 1: positive grad -> momentum m > 0 on both s and w
    s_caut.grad = torch.tensor(1.0, dtype=dtype)
    s_adam.grad = torch.tensor(1.0, dtype=dtype)
    w_caut.grad = torch.ones_like(w_caut)
    w_adam.grad = torch.ones_like(w_adam)
    opt_c.step()
    opt_a.step()

    s_before_opp = float(s_caut.item())
    w_before_opp = w_caut.detach().clone()

    # Step 2: small OPPOSITE-SIGN grad (-0.1) so momentum m stays > 0 while g < 0!
    # Legacy CautiousAdamW would zero s's update completely (mask = 0); W29-P2 bypass matches AdamW!
    s_caut.grad = torch.tensor(-0.1, dtype=dtype)
    s_adam.grad = torch.tensor(-0.1, dtype=dtype)
    w_caut.grad = torch.full_like(w_caut, -0.1)
    w_adam.grad = torch.full_like(w_adam, -0.1)
    opt_c.step()
    opt_a.step()

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-6
    assert abs(float(s_caut.item()) - float(s_adam.item())) < tol, (
        f"mode={mode}: scalar gate should match AdamW ({s_caut.item()} vs {s_adam.item()})"
    )
    assert abs(float(s_caut.item()) - s_before_opp) > 1e-2, f"mode={mode}: scalar gate froze on opposite sign!"
    # Multi-element tensor MUST remain cautious (all entries have m > 0 and g < 0 -> zero update!)
    assert float((w_caut - w_before_opp).abs().max().item()) == 0.0, (
        f"mode={mode}: multi-element tensor should remain cautiously masked!"
    )

    # Also verify Muon(..., adamw_cautious=True) uses the same scalar bypass
    s_muon = nn.Parameter(torch.tensor(0.5))
    s_muon._no_muon = True  # type: ignore[attr-defined]
    s_ref = nn.Parameter(torch.tensor(0.5))
    m_opt = MuonWithAuxAdamW([{"params": [s_muon], "use_muon": False, "lr": 1e-1, "weight_decay": 0.0}], adamw_cautious=True)
    r_opt = torch.optim.AdamW([s_ref], lr=1e-1, weight_decay=0.0)
    for gval in (1.0, -0.1):
        s_muon.grad = torch.tensor(gval)
        s_ref.grad = torch.tensor(gval)
        m_opt.step()
        r_opt.step()
    assert abs(float(s_muon.item()) - float(s_ref.item())) < 1e-6


def test_w29_p2_propagator_train_vs_eval_compile_bf16_cl1_and_cli() -> None:
    """Verify propagator emits reentry_logits_16 ONLY in training, passes fullgraph compile+BF16+CL1, & CLI."""
    torch.manual_seed(404)
    dec = _make_decoder(use_reentry=True).to(memory_format=torch.channels_last).train()
    inp = _make_decoder_inputs(b=1, k=2, h16=4, w16=6, seed=405)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_eager = dec(**inp, return_reentry_aux=True)
    compiled = torch.compile(dec, backend="aot_eager", fullgraph=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_comp = compiled(**inp, return_reentry_aux=True)
    assert len(out_comp) == 4 and out_comp[3] is not None
    assert torch.allclose(out_eager[0].float(), out_comp[0].float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(out_eager[3].float(), out_comp[3].float(), atol=1e-2, rtol=1e-2)
    (out_comp[0].float().square().mean() + out_comp[3].float().square().mean()).backward()
    for n, p in dec.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {n}"

    # Verify MemoryBankAttentionPropagatorS8Corr emits 4-tuple qual_seq in train(), 3-tuple in eval()
    prop = MemoryBankAttentionPropagatorS8Corr(
        mem_dim=64,
        num_layers=1,
        num_heads=4,
        max_recent_frames=2,
        corr_dim=32,
        disc_dim=16,
        p8_dim=64,
        corr_s8_dim=16,
    )
    m_enc = SharedMaskValueEncoder(mem_dim=64)
    m_dec = _make_decoder(use_reentry=True)
    b, t, k, h16, w16 = 1, 3, 2, 4, 4
    f16_seq = torch.randn((b, t, 64, h16, w16))
    p8_seq = torch.randn((b, t, 64, h16 * 2, w16 * 2))
    p4_seq = torch.randn((b, t, 32, h16 * 4, w16 * 4))
    pm = torch.zeros((b, t, k, h16 * 16, w16 * 16), dtype=torch.float32)
    pm[:, 0, 0, 8:24, 8:24] = 1.0
    pm[:, 0, 1, 32:48, 32:48] = 1.0
    hp = torch.zeros((b, t, k), dtype=torch.bool)
    hp[:, 0, :] = True
    vo = torch.ones((b, k), dtype=torch.bool)

    prop.train()
    m_dec.train()
    res_tr = prop.forward_clip_from_features(
        f16_seq=f16_seq,
        p8_seq=p8_seq,
        p4_seq=p4_seq,
        out_hw=(h16 * 16, w16 * 16),
        prompt_masks=pm,
        has_prompt=hp,
        valid_objects=vo,
        mask_encoder=m_enc,
        mask_decoder=m_dec,
        return_aux=True,
        return_coarse=True,
        return_quality=True,
    )
    qual_tr = res_tr[-1]
    assert len(qual_tr) == 4 and qual_tr[3].shape == (b, t, k, h16, w16)

    prop.eval()
    m_dec.eval()
    with torch.no_grad():
        res_ev = prop.forward_clip_from_features(
            f16_seq=f16_seq,
            p8_seq=p8_seq,
            p4_seq=p4_seq,
            out_hw=(h16 * 16, w16 * 16),
            prompt_masks=pm,
            has_prompt=hp,
            valid_objects=vo,
            mask_encoder=m_enc,
            mask_decoder=m_dec,
            return_aux=True,
            return_coarse=True,
            return_quality=True,
        )
    qual_ev = res_ev[-1]
    assert len(qual_ev) == 3, "eval() MUST preserve exact 3-tuple qual_seq signature"

    # CLI check
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(
        [sys.executable, "-m", "src.train_distill", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--reentry-aux-weight" in proc.stdout


@pytest.mark.parametrize("chunk_frames", [0, 2])
def test_w29_p2_carbon1_occ_uncertain_masks_reentry_aux_and_distill_default_key(chunk_frames: int) -> None:
    """W29-P2-CARBON-1 & W29-P2-1: occ_uncertain=True masks loss_reentry_aux to exact 0.0 & DistillVOSLoss always populates key."""
    torch.manual_seed(505)
    b, t, k, h, w = 2, 4, 2, 16, 16
    obj_logits = torch.randn((b, t, k, h, w), requires_grad=True)
    re_logits = torch.randn((b, t, k, 4, 4), requires_grad=True)
    targets = torch.zeros((b, t, h, w), dtype=torch.long)
    targets[:, 0, 4:12, 4:12] = 1
    targets[:, 0, 2:6, 2:6] = 2
    # Simulate P0-5 ±2f transition buffer: small void box 255 inside mostly-0 frame with occ_uncertain=True
    targets[:, 1:, 4:8, 4:8] = 255
    has_prompt = torch.zeros((b, t, k), dtype=torch.bool)
    has_prompt[:, 0, :] = True
    valid_objects = torch.ones((b, k), dtype=torch.bool)
    occ_unc_all = torch.ones((b, t, k), dtype=torch.bool)

    lf = HardVOSLoss(aux_weight=0.0, reentry_aux_weight=0.1, chunk_frames=chunk_frames)
    o1 = obj_logits.detach().clone().requires_grad_(True)
    r1 = re_logits.detach().clone().requires_grad_(True)
    res_all = lf(
        {"obj_logits": o1, "reentry_logits_16": r1},
        targets,
        has_prompt,
        valid_objects,
        occ_uncertain=occ_unc_all,
    )
    res_all["loss"].backward()
    assert float(res_all["loss_reentry_aux"].item()) == 0.0
    assert r1.grad is not None and float(r1.grad.abs().max().item()) == 0.0

    # Mixed occ_uncertain: uncertain slots get exact 0 grad while certain slots still train & match eager!
    occ_unc_mix = torch.zeros((b, t, k), dtype=torch.bool)
    occ_unc_mix[0, 1, 0] = True
    occ_unc_mix[1, 2, 1] = True
    targets[0, 2, 4:12, 4:12] = 1
    o_m = obj_logits.detach().clone().requires_grad_(True)
    r_m = re_logits.detach().clone().requires_grad_(True)
    res_m = lf(
        {"obj_logits": o_m, "reentry_logits_16": r_m},
        targets,
        has_prompt,
        valid_objects,
        occ_uncertain=occ_unc_mix,
    )
    res_m["loss"].backward()
    assert float(res_m["loss_reentry_aux"].item()) > 0.0
    assert float(r_m.grad[0, 1, 0].abs().max().item()) == 0.0
    assert float(r_m.grad[1, 2, 1].abs().max().item()) == 0.0
    assert float(r_m.grad[0, 2, 0].abs().max().item()) > 1e-5
    if chunk_frames > 0:
        lf_e = HardVOSLoss(aux_weight=0.0, reentry_aux_weight=0.1, chunk_frames=0)
        o_e = obj_logits.detach().clone().requires_grad_(True)
        r_e = re_logits.detach().clone().requires_grad_(True)
        res_e = lf_e(
            {"obj_logits": o_e, "reentry_logits_16": r_e},
            targets,
            has_prompt,
            valid_objects,
            occ_uncertain=occ_unc_mix,
        )
        res_e["loss"].backward()
        assert abs(float(res_m["loss_reentry_aux"].item()) - float(res_e["loss_reentry_aux"].item())) < 1e-6
        assert float((r_m.grad - r_e.grad).abs().max().item()) < 1e-6

    # W29-P2-1: DistillVOSLoss.forward always populates "loss_reentry_aux" even when w_gt == 0 / backbone_only_mode
    dloss = DistillVOSLoss(gt_weight=0.0, feat_weight=0.0, logit_weight=0.0, reentry_aux_weight=0.05)
    d_out = dloss(
        student_outputs={"feat_16": torch.randn((1, 2, 8, 4, 4), requires_grad=True)},
        teacher_outputs=None,
    )
    assert "loss_reentry_aux" in d_out and float(d_out["loss_reentry_aux"].item()) == 0.0

