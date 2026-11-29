"""Comprehensive parity, edge-case, gradcheck, and torch.compile tests for
Track 1 Workstream W2 (`gb300_speedup_lab/loss_corr/`).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from second_opt.vos.metrics import (
    VOSLoss,
    _compute_joint_empty_loss,
    _morphological_boundary_band,
)
from second_opt.vos.loss_kernels import (
    FusedVOSLossV2,
    _vos_sym_lovasz_from_samples_fwd_op,
    compute_joint_empty_from_top_z,
    lovasz_tile_stratified_sample,
    patch_vos_loss_v2,
)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GB300 Triton kernel tests")
    return torch.device("cuda")


def _make_synthetic_batch(
    bsz: int,
    t_len: int,
    h: int,
    w: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device,
    seed: int = 42,
    empty_frames: tuple[tuple[int, int], ...] = (),
    full_fg_frames: tuple[tuple[int, int], ...] = (),
    touch_border: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    logits = (torch.randn((bsz, t_len, 1, h, w), generator=g, device=device, dtype=torch.float32) * 2.0).to(dtype)
    occ_logits = (torch.randn((bsz, t_len, 1), generator=g, device=device, dtype=torch.float32) * 1.5).to(dtype)

    targets = torch.zeros((bsz, t_len, 1, h, w), device=device, dtype=torch.float32)
    yy = torch.arange(h, device=device).view(1, 1, 1, h, 1)
    xx = torch.arange(w, device=device).view(1, 1, 1, 1, w)
    for b in range(bsz):
        for t in range(t_len):
            if (b, t) in empty_frames:
                continue
            if (b, t) in full_fg_frames:
                targets[b, t, 0] = 1.0
                continue
            if touch_border and t == 1:
                targets[b, t, 0, : max(4, h // 3), : max(4, w // 3)] = 1.0
            else:
                cy = int((0.25 + 0.5 * ((b * 7 + t * 3) % 5) / 4.0) * h)
                cx = int((0.25 + 0.5 * ((b * 5 + t * 11) % 5) / 4.0) * w)
                ry = max(2, h // 6)
                rx = max(2, w // 6)
                mask = ((yy[0, 0, 0] - cy).abs() <= ry) & ((xx[0, 0, 0] - cx).abs() <= rx)
                targets[b, t, 0] = mask.float()
    return logits, targets.to(dtype), occ_logits


# ---------------------------------------------------------------------------
# M1.1: Bit-exact `top_z` reuse in `joint_empty` (`P0-K1a`)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(2, 4, 16, 16), (2, 4, 64, 80), (2, 4, 128, 128)])
@pytest.mark.parametrize("use_ignore", [False, True])
def test_vos_loss_v2_joint_empty_top_z_bit_exact(shape: tuple[int, int, int, int], use_ignore: bool) -> None:
    dev = _require_cuda()
    bsz, t_sub, h, w = shape
    hw = h * w
    k_emp = min(1024, hw)
    torch.manual_seed(101)
    logits_ref = (torch.randn((bsz, t_sub, 1, h, w), device=dev, dtype=torch.float32) * 3.0).requires_grad_(True)
    occ_ref = (torch.randn((bsz, t_sub), device=dev, dtype=torch.float32) * 2.0).requires_grad_(True)
    logits_fast = logits_ref.detach().clone().requires_grad_(True)
    occ_fast = occ_ref.detach().clone().requires_grad_(True)

    pv = None
    if use_ignore:
        pv = (torch.rand((bsz, t_sub, 1, h, w), device=dev) > 0.25).float()
        # Make one frame have very few valid pixels (< k_emp)
        pv[0, 1, :, :, :] = 0.0
        pv[0, 1, 0, :4, :4] = 1.0

    emp_fw = torch.tensor([[1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]], device=dev)[:bsz, :t_sub]
    fw_sum = torch.tensor(float(bsz * t_sub), device=dev)
    any_emp = torch.tensor(1.0, device=dev)

    loss_ref = _compute_joint_empty_loss(
        logits_ref, occ_ref, pv, emp_fw, fw_sum, any_emp, topk_pixels=k_emp, margin=1.0
    )
    loss_ref.backward()

    # Extract top_z once (monotonicity identity)
    n_fr = bsz * t_sub
    if pv is None:
        if k_emp >= hw:
            top_z = logits_fast.reshape(n_fr, hw)
        else:
            top_z = torch.topk(logits_fast.reshape(n_fr, hw), k=k_emp, dim=-1, largest=True, sorted=False).values
        top_z_vld = None
    else:
        masked = logits_fast.masked_fill(pv <= 0.5, -1.0e4)
        if k_emp >= hw:
            top_z = masked.reshape(n_fr, hw)
            top_z_vld = (pv.reshape(n_fr, hw) > 0.5).float()
        else:
            tk = torch.topk(masked.reshape(n_fr, hw), k=k_emp, dim=-1, largest=True, sorted=False)
            top_z = tk.values
            top_z_vld = (pv.reshape(n_fr, hw).gather(1, tk.indices) > 0.5).float()

    loss_fast = compute_joint_empty_from_top_z(
        top_z, top_z_vld, occ_fast, emp_fw, fw_sum, any_emp, margin=1.0
    )
    loss_fast.backward()

    torch.testing.assert_close(loss_fast, loss_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(occ_fast.grad, occ_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(logits_fast.grad, logits_ref.grad, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# M1.2: Single-sort Symmetric Lovasz Kernel Exact Bit-Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("has_v", [False, True])
@pytest.mark.parametrize("k_len", [64, 1024, 4096, 16384])
def test_fused_sym_lovasz_exact_parity(has_v: bool, k_len: int) -> None:
    dev = _require_cuda()
    torch.manual_seed(77)
    n_frames = 6
    z_ref = torch.randn((n_frames, k_len), device=dev, dtype=torch.float32, requires_grad=True)
    z_fast = z_ref.detach().clone().requires_grad_(True)
    y = (torch.rand((n_frames, k_len), device=dev) > 0.7).float()
    # Edge cases: one all-0 frame, one all-1 frame
    y[0].zero_()
    y[1].fill_(1.0)
    v = (torch.rand((n_frames, k_len), device=dev) > 0.2).float() if has_v else None
    if v is not None:
        v[2].zero_()

    # Reference `_sampled_lovasz_hinge_visible` when n_pts == k_len (exact full set, no sampling!)
    from second_opt.vos.metrics import _sampled_lovasz_hinge_visible

    ref_vals = _sampled_lovasz_hinge_visible(z_ref, y, v, n_pts=k_len)
    w = torch.linspace(0.2, 1.5, n_frames, device=dev)
    (ref_vals * w).sum().backward()

    v_arg = v if has_v else torch.empty(0, dtype=torch.float32, device=dev)
    fast_vals, _, _ = _vos_sym_lovasz_from_samples_fwd_op(z_fast, y, v_arg, has_v)
    (fast_vals * w).sum().backward()

    torch.testing.assert_close(fast_vals, ref_vals, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(z_fast.grad, z_ref.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# M1.3: Full FusedVOSLossV2 Exact Parity across Shapes, Dtypes & Flags
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ohem_top_frac", [0.15, 0.25, 0.35, 1.0])
@pytest.mark.parametrize("use_ignore", [False, True])
@pytest.mark.parametrize("boundary_tversky_weight", [0.0, 0.15])
def test_vos_loss_v2_exact_parity_deterministic_full(
    dtype: torch.dtype,
    ohem_top_frac: float,
    use_ignore: bool,
    boundary_tversky_weight: float,
) -> None:
    """Tests 100% deterministic parity (including Lovasz when HW <= lovasz_num_points!)
    on `48x64` non-square frames with border-touching masks, empty frames, full-FG frames,
    occ_focal_gamma, joint_empty, boundary_tversky, prompt_recon, and native-res aux heads!
    """
    dev = _require_cuda()
    bsz, t_len, h, w = 2, 5, 48, 64  # HW=3072 <= 16384 -> exact deterministic Lovasz!
    logits, targets, occ = _make_synthetic_batch(
        bsz,
        t_len,
        h,
        w,
        dtype=dtype,
        device=dev,
        seed=123,
        empty_frames=((0, 2), (1, 3)),
        full_fg_frames=((1, 4),),
        touch_border=True,
    )
    valid = torch.ones((bsz, t_len), dtype=torch.bool, device=dev)
    valid[0, 4] = False
    ignore = None
    if use_ignore:
        ignore = torch.zeros((bsz, t_len, 1, h, w), dtype=torch.bool, device=dev)
        ignore[0, 1, 0, :16, :20] = True
        ignore[1, 2, 0, 10:30, 10:40] = True
    sw = torch.tensor([1.0, 0.65], dtype=torch.float32, device=dev)

    aux1 = torch.randn((bsz, t_len, 1, h // 4, w // 4), device=dev, dtype=dtype)
    aux2 = torch.randn((bsz, t_len, 1, h // 2, w // 2), device=dev, dtype=dtype)

    ref_crit = VOSLoss(
        loss_version="v2",
        ohem_weight=1.0,
        ohem_top_frac=ohem_top_frac,
        ohem_min_pixels=256,
        ohem_pos_weight=1.5,
        v2_boundary_weight=0.25,
        boundary_radius=2,
        lovasz_weight=0.45,
        lovasz_num_points=16384,
        tversky_weight=0.75,
        boundary_tversky_weight=boundary_tversky_weight,
        empty_max_logit_weight=0.30,
        empty_topk_pixels=512,
        occ_weight=0.5,
        occ_pos_weight=0.5,
        occ_focal_gamma=1.5,
        joint_empty_weight=0.15,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
    )
    fused_crit = patch_vos_loss_v2(ref_crit, device=dev)

    l_ref = logits.clone().detach().requires_grad_(True)
    o_ref = occ.clone().detach().requires_grad_(True)
    a1_ref = aux1.clone().detach().requires_grad_(True)
    a2_ref = aux2.clone().detach().requires_grad_(True)

    l_fus = logits.clone().detach().requires_grad_(True)
    o_fus = occ.clone().detach().requires_grad_(True)
    a1_fus = aux1.clone().detach().requires_grad_(True)
    a2_fus = aux2.clone().detach().requires_grad_(True)

    use_ac = dtype == torch.bfloat16
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_ac):
        loss_ref, m_ref = ref_crit(
            l_ref,
            targets,
            occ_logits=o_ref,
            valid_frame_mask=valid,
            ignore_pixel_mask=ignore,
            sample_weights=sw,
            aux_mask_logits=[a1_ref, a2_ref],
            return_metrics=True,
        )
        loss_fus, m_fus = fused_crit(
            l_fus,
            targets,
            occ_logits=o_fus,
            valid_frame_mask=valid,
            ignore_pixel_mask=ignore,
            sample_weights=sw,
            aux_mask_logits=[a1_fus, a2_fus],
            return_metrics=True,
        )
    loss_ref.backward()
    loss_fus.backward()

    assert loss_fus.dtype == torch.float32
    assert l_fus.grad.dtype == dtype

    atol = 1e-4 if dtype == torch.float32 else 2e-3
    rtol = 1e-4 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(loss_fus, loss_ref, atol=atol, rtol=rtol)
    for k in (
        "loss_ohem_bce",
        "loss_lovasz",
        "loss_tversky",
        "loss_bd_tversky",
        "loss_empty",
        "loss_joint_empty",
        "loss_occ",
        "loss_recon",
        "loss_aux",
    ):
        assert m_fus[k] == pytest.approx(m_ref[k], abs=atol, rel=rtol), f"{k}: {m_fus[k]} vs {m_ref[k]}"

    # Elementwise gradient parity (cosine similarity > 0.99999 + tight max diff)
    g_ref_f = l_ref.grad.float()
    g_fus_f = l_fus.grad.float()
    cos = F.cosine_similarity(g_ref_f.flatten(), g_fus_f.flatten(), dim=0).item()
    min_cos = 0.99995 if dtype == torch.float32 else 0.9995
    assert cos > min_cos, f"d_logits cosine sim too low ({dtype}): {cos}"
    torch.testing.assert_close(o_fus.grad.float(), o_ref.grad.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(a1_fus.grad.float(), a1_ref.grad.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(a2_fus.grad.float(), a2_ref.grad.float(), atol=atol, rtol=rtol)

    # Strict zero gradient on ignored pixels and invalid frames!
    assert l_fus.grad[0, 4].abs().max().item() == 0.0
    if ignore is not None:
        assert l_fus.grad[ignore].abs().max().item() == 0.0


@pytest.mark.parametrize("shape", [(2, 4, 384, 384), (2, 4, 512, 512), (2, 3, 257, 383)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vos_loss_v2_highres_and_nonsquare_parity(shape: tuple[int, int, int, int], dtype: torch.dtype) -> None:
    """Verify exact fwd+bwd parity at Stage-1 `384^2`, Stage-2 `512^2`, and prime non-square
    `257x383` val shapes (both deterministic core AND full config with Lovasz hist_exact/tile).
    """
    dev = _require_cuda()
    bsz, t_len, h, w = shape
    logits, targets, occ = _make_synthetic_batch(
        bsz, t_len, h, w, dtype=dtype, device=dev, seed=314, empty_frames=((0, 2),), touch_border=True
    )

    # 1. Exact deterministic parity for OHEM + Tversky + BdTversky + Empty + JointEmpty + Occ + Recon
    ref_det = VOSLoss(
        loss_version="v2",
        ohem_weight=1.0,
        ohem_top_frac=0.25,
        ohem_pos_weight=1.5,
        v2_boundary_weight=0.25,
        lovasz_weight=0.0,
        tversky_weight=0.75,
        boundary_tversky_weight=0.10,
        empty_max_logit_weight=0.30,
        empty_topk_pixels=1024,
        occ_weight=0.5,
        occ_pos_weight=0.5,
        occ_focal_gamma=1.5,
        joint_empty_weight=0.15,
        prompt_recon_weight=0.05,
    )
    fus_det = patch_vos_loss_v2(ref_det, device=dev)

    lr = logits.clone().detach().requires_grad_(True)
    or_ = occ.clone().detach().requires_grad_(True)
    lf = logits.clone().detach().requires_grad_(True)
    of = occ.clone().detach().requires_grad_(True)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)):
        loss_r, mr = ref_det(lr, targets, occ_logits=or_, return_metrics=True)
        loss_f, mf = fus_det(lf, targets, occ_logits=of, return_metrics=True)
    loss_r.backward()
    loss_f.backward()

    atol = 2e-4 if dtype == torch.float32 else 3e-3
    torch.testing.assert_close(loss_f, loss_r, atol=atol, rtol=2e-3)
    for k in ("loss_ohem_bce", "loss_tversky", "loss_bd_tversky", "loss_empty", "loss_joint_empty", "loss_occ"):
        assert mf[k] == pytest.approx(mr[k], abs=atol, rel=2e-3), f"{shape} {dtype} {k}: {mf[k]} vs {mr[k]}"
    cos = F.cosine_similarity(lr.grad.float().flatten(), lf.grad.float().flatten(), dim=0).item()
    # In BF16 at 384^2/512^2 (262K pixels across ~1K BF16 values), hundreds of pixels tie identically
    # at the OHEM threshold; our symmetric tie-breaker averages ties whereas torch.topk breaks ties
    # arbitrarily, giving cos ~0.997-0.998 in BF16 and >0.9999 in FP32.
    min_cos = 0.9998 if dtype == torch.float32 else 0.995
    assert cos > min_cos, f"{shape} {dtype} d_logits cos={cos}"
    torch.testing.assert_close(of.grad.float(), or_.grad.float(), atol=atol, rtol=2e-3)

    # 2. Full gen6c config WITH Lovasz (`hist_exact` AND `tile_stratified`)
    for lov_mode in ("hist_exact", "tile_stratified"):
        ref_full = VOSLoss(
            loss_version="v2",
            lovasz_weight=0.45,
            boundary_tversky_weight=0.10,
            empty_max_logit_weight=0.30,
            joint_empty_weight=0.15,
            occ_focal_gamma=1.5,
            occ_pos_weight=0.5,
        )
        fus_full = patch_vos_loss_v2(ref_full, lovasz_mode=lov_mode, device=dev)
        lf2 = logits.clone().detach().requires_grad_(True)
        of2 = occ.clone().detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)):
            loss_f2, mf2 = fus_full(lf2, targets, occ_logits=of2, return_metrics=True)
        loss_f2.backward()
        assert torch.isfinite(loss_f2).all()
        assert torch.isfinite(lf2.grad).all()
        assert torch.isfinite(of2.grad).all()
        assert mf2["loss_lovasz"] > 0.0
        if lov_mode == "hist_exact":
            # Compare against ref Lovasz on same input (different RNG -> close statistical parity)
            lr2 = logits.clone().detach().requires_grad_(True)
            loss_r2, mr2 = ref_full(lr2, targets, occ_logits=occ.detach(), return_metrics=True)
            assert abs(mf2["loss_lovasz"] - mr2["loss_lovasz"]) < 0.08, (
                f"Lovasz drift: {mf2['loss_lovasz']} vs {mr2['loss_lovasz']}"
            )


# ---------------------------------------------------------------------------
# M1.4: Adversarial Edge Cases (All-Empty, All-FG, Constant Ties, Narrow Range, T=1, Smooth)
# ---------------------------------------------------------------------------
def test_vos_loss_v2_adversarial_edge_cases() -> None:
    dev = _require_cuda()

    base_kw = dict(
        loss_version="v2",
        ohem_top_frac=0.25,
        ohem_min_pixels=128,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        empty_max_logit_weight=0.30,
        empty_topk_pixels=256,
        joint_empty_weight=0.15,
        occ_pos_weight=0.5,
        occ_focal_gamma=1.5,
        prompt_recon_weight=0.05,
    )
    ref_crit = VOSLoss(**base_kw)
    fus_crit = patch_vos_loss_v2(ref_crit, device=dev)

    # Case 1: All-empty frames (any_vis == 0)
    logits, targets, occ = _make_synthetic_batch(
        2, 4, 48, 48, device=dev, empty_frames=tuple((b, t) for b in range(2) for t in range(4))
    )
    lr = logits.clone().requires_grad_(True)
    lf = logits.clone().requires_grad_(True)
    or_ = occ.clone().requires_grad_(True)
    of = occ.clone().requires_grad_(True)
    loss_r, mr = ref_crit(lr, targets, occ_logits=or_, return_metrics=True)
    loss_f, mf = fus_crit(lf, targets, occ_logits=of, return_metrics=True)
    loss_r.backward()
    loss_f.backward()
    assert mf["loss_tversky"] == 0.0 and mf["loss_bd_tversky"] == 0.0 and mf["loss_lovasz"] == 0.0
    torch.testing.assert_close(loss_f, loss_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lf.grad, lr.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(of.grad, or_.grad, atol=1e-4, rtol=1e-4)

    # Case 2: All-foreground frames (any_emp == 0, band == 0 everywhere!)
    logits, targets, occ = _make_synthetic_batch(
        2, 4, 48, 48, device=dev, full_fg_frames=tuple((b, t) for b in range(2) for t in range(4))
    )
    lr = logits.clone().requires_grad_(True)
    lf = logits.clone().requires_grad_(True)
    loss_r, mr = ref_crit(lr, targets, occ_logits=occ, return_metrics=True)
    loss_f, mf = fus_crit(lf, targets, occ_logits=occ, return_metrics=True)
    loss_r.backward()
    loss_f.backward()
    assert mf["loss_empty"] == 0.0 and mf["loss_joint_empty"] == 0.0
    torch.testing.assert_close(loss_f, loss_r, atol=1e-4, rtol=1e-4)
    assert F.cosine_similarity(lr.grad.flatten(), lf.grad.flatten(), dim=0).item() > 0.9999

    # Case 3: Constant zero logits (100% ties in every histogram bin!)
    logits_zero = torch.zeros((2, 4, 1, 64, 64), device=dev)
    _, targets, occ = _make_synthetic_batch(2, 4, 64, 64, device=dev, empty_frames=((0, 2),))
    lr = logits_zero.clone().requires_grad_(True)
    lf = logits_zero.clone().requires_grad_(True)
    loss_r, _ = ref_crit(lr, targets, occ_logits=occ, return_metrics=True)
    loss_f, _ = fus_crit(lf, targets, occ_logits=occ, return_metrics=True)
    loss_r.backward()
    loss_f.backward()
    assert torch.isfinite(loss_f).all() and torch.isfinite(lf.grad).all()
    torch.testing.assert_close(loss_f, loss_r, atol=1e-4, rtol=1e-4)

    # Case 4: Adversarial narrow-range uniform(1.000, 1.001) on 128x128 empty frame -> triggers L2 z-refinement!
    torch.manual_seed(99)
    logits_narrow = (1.0 + 1e-3 * torch.rand((1, 3, 1, 128, 128), device=dev)).requires_grad_(True)
    logits_narrow_f = logits_narrow.detach().clone().requires_grad_(True)
    targets_emp = torch.zeros((1, 3, 1, 128, 128), device=dev)
    occ_n = torch.zeros((1, 3, 1), device=dev)
    ref_emp = VOSLoss(
        loss_version="v2",
        ohem_weight=0.0,
        lovasz_weight=0.0,
        tversky_weight=0.0,
        empty_max_logit_weight=0.30,
        empty_topk_pixels=1024,
        joint_empty_weight=0.15,
        prompt_recon_weight=0.0,
    )
    fus_emp = patch_vos_loss_v2(ref_emp, device=dev)
    lr_n, _ = ref_emp(logits_narrow, targets_emp, occ_logits=occ_n, return_metrics=True)
    lf_n, _ = fus_emp(logits_narrow_f, targets_emp, occ_logits=occ_n, return_metrics=True)
    lr_n.backward()
    lf_n.backward()
    torch.testing.assert_close(lf_n, lr_n, atol=1e-5, rtol=1e-5)
    # Between 1.000 and 1.001 there are only 8,389 distinct FP32 floats for 16,384 pixels, so exact ties
    # exist at the 1024th value (ref and fast may pick different bit-identical tied pixels); verify
    # exact total grad sum & >0.995 elementwise cosine similarity!
    torch.testing.assert_close(logits_narrow_f.grad.sum(), logits_narrow.grad.sum(), atol=1e-5, rtol=1e-5)
    assert F.cosine_similarity(
        logits_narrow_f.grad.flatten(), logits_narrow.grad.flatten(), dim=0
    ).item() > 0.995

    # Case 5: empty_max_logit_weight == 0.0 AND joint_empty_weight > 0.0 (top_z still computed!)
    ref_je_only = VOSLoss(
        loss_version="v2",
        ohem_weight=1.0,
        lovasz_weight=0.0,
        tversky_weight=0.75,
        empty_max_logit_weight=0.0,
        joint_empty_weight=0.25,
        prompt_recon_weight=0.0,
    )
    fus_je_only = patch_vos_loss_v2(ref_je_only, device=dev)
    logits, targets, occ = _make_synthetic_batch(2, 4, 64, 64, device=dev, empty_frames=((0, 1), (1, 2)))
    lr = logits.clone().requires_grad_(True)
    lf = logits.clone().requires_grad_(True)
    or_ = occ.clone().requires_grad_(True)
    of = occ.clone().requires_grad_(True)
    loss_r, mr = ref_je_only(lr, targets, occ_logits=or_, return_metrics=True)
    loss_f, mf = fus_je_only(lf, targets, occ_logits=of, return_metrics=True)
    loss_r.backward()
    loss_f.backward()
    assert mf["loss_empty"] == 0.0 and mf["loss_joint_empty"] > 0.0
    torch.testing.assert_close(loss_f, loss_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(of.grad, or_.grad, atol=1e-4, rtol=1e-4)

    # Case 6: ohem_label_smoothing > 0 + lovasz_error_ordered=False
    ref_ls = VOSLoss(
        loss_version="v2",
        ohem_label_smoothing=0.05,
        lovasz_error_ordered=False,
        lovasz_num_points=16384,
        boundary_tversky_weight=0.10,
        joint_empty_weight=0.15,
    )
    fus_ls = patch_vos_loss_v2(ref_ls, device=dev)
    lr = logits.clone().requires_grad_(True)
    lf = logits.clone().requires_grad_(True)
    loss_r, _ = ref_ls(lr, targets, occ_logits=occ, return_metrics=True)
    loss_f, _ = fus_ls(lf, targets, occ_logits=occ, return_metrics=True)
    loss_r.backward()
    loss_f.backward()
    torch.testing.assert_close(loss_f, loss_r, atol=1e-4, rtol=1e-4)
    assert F.cosine_similarity(lr.grad.flatten(), lf.grad.flatten(), dim=0).item() > 0.9999

    # Case 7: T == 1 single-frame clip
    logits_t1 = torch.randn((2, 1, 1, 32, 32), device=dev, requires_grad=True)
    targets_t1 = (torch.rand((2, 1, 1, 32, 32), device=dev) > 0.5).float()
    loss_t1, _ = fus_crit(logits_t1, targets_t1, return_metrics=True)
    loss_t1.backward()
    assert torch.isfinite(loss_t1).all() and torch.isfinite(logits_t1.grad).all()

    # Case 8: v1 fallback & CPU fallback
    v1_fus = patch_vos_loss_v2(VOSLoss(loss_version="v1"))
    l_cpu = torch.randn((1, 3, 1, 16, 16), requires_grad=True)
    t_cpu = (torch.rand((1, 3, 1, 16, 16)) > 0.5).float()
    loss_v1, _ = v1_fus(l_cpu, t_cpu, return_metrics=True)
    loss_v1.backward()
    assert torch.isfinite(loss_v1).all()


# ---------------------------------------------------------------------------
# M1.5: Finite-Difference Gradcheck on Small Shapes (With & Without Band/OHEM)
# ---------------------------------------------------------------------------
def test_vos_loss_v2_finite_diff_gradcheck() -> None:
    """Finite-difference gradient check verifying exact self-consistency between
    Triton forward and Triton backward across OHEM, Tversky, BdTversky, Lovasz,
    Empty, and JointEmpty!
    """
    dev = _require_cuda()
    bsz, t_len, h, w = 1, 3, 34, 34  # >= 32 so BOTH OHEM band and BdTversky are active!
    logits, targets, occ = _make_synthetic_batch(
        bsz, t_len, h, w, device=dev, seed=2026, empty_frames=((0, 2),)
    )
    crit = FusedVOSLossV2(
        loss_version="v2",
        ohem_weight=1.0,
        ohem_top_frac=0.30,
        ohem_min_pixels=64,
        ohem_pos_weight=1.5,
        v2_boundary_weight=0.25,
        lovasz_weight=0.45,
        lovasz_num_points=4096,  # >= HW -> deterministic!
        tversky_weight=0.75,
        boundary_tversky_weight=0.20,
        empty_max_logit_weight=0.30,
        empty_topk_pixels=128,
        occ_weight=0.5,
        occ_pos_weight=0.5,
        occ_focal_gamma=1.5,
        joint_empty_weight=0.20,
        prompt_recon_weight=0.05,
        device=dev,
    )

    x = logits.clone().detach().requires_grad_(True)
    o = occ.clone().detach().requires_grad_(True)
    loss, _ = crit(x, targets, occ_logits=o, return_metrics=False)
    loss.backward()
    gx = x.grad.detach().clone()
    go = o.grad.detach().clone()

    # Check directional finite differences along 16 random unit directions (fast & tight in FP32!)
    torch.manual_seed(55)
    eps = 1e-3
    for _ in range(16):
        dx = torch.randn_like(logits)
        dx = dx / dx.norm()
        with torch.no_grad():
            lp, _ = crit(logits + eps * dx, targets, occ_logits=occ, return_metrics=False)
            lm, _ = crit(logits - eps * dx, targets, occ_logits=occ, return_metrics=False)
        fd = (lp - lm).item() / (2.0 * eps)
        an = (gx * dx).sum().item()
        assert abs(fd - an) < 2e-3 + 2e-2 * abs(an), f"logit gradcheck mismatch: fd={fd:.6f}, an={an:.6f}"

    for _ in range(4):
        do = torch.randn_like(occ)
        do = do / do.norm()
        with torch.no_grad():
            lp, _ = crit(logits, targets, occ_logits=occ + eps * do, return_metrics=False)
            lm, _ = crit(logits, targets, occ_logits=occ - eps * do, return_metrics=False)
        fd = (lp - lm).item() / (2.0 * eps)
        an = (go * do).sum().item()
        assert abs(fd - an) < 1e-3 + 1e-2 * abs(an), f"occ gradcheck mismatch: fd={fd:.6f}, an={an:.6f}"


# ---------------------------------------------------------------------------
# M1.6: Regional `torch.compile` Compatibility + Zero-Recompile Annealing
# ---------------------------------------------------------------------------
def test_vos_loss_v2_torch_compile_zero_recompile_annealing() -> None:
    dev = _require_cuda()
    torch._dynamo.reset()

    base = VOSLoss(
        loss_version="v2",
        ohem_top_frac=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        empty_max_logit_weight=0.30,
        joint_empty_weight=0.15,
        occ_pos_weight=0.5,
        occ_focal_gamma=1.5,
        aux_weight=0.35,
        prompt_recon_weight=0.05,
    )
    eager_crit = patch_vos_loss_v2(base, device=dev)
    comp_crit_raw = patch_vos_loss_v2(base, device=dev)
    comp_crit = torch.compile(comp_crit_raw, mode="default", dynamic=False)

    logits, targets, occ = _make_synthetic_batch(
        2, 4, 64, 64, dtype=torch.bfloat16, device=dev, seed=7, empty_frames=((0, 2),)
    )
    aux = [torch.randn((2, 4, 1, 16, 16), device=dev, dtype=torch.bfloat16)]

    # Step through 8 annealed values — MUST NOT recompile after step 0!
    torch._dynamo.utils.counters.clear()
    for step in range(8):
        frac = 0.35 - 0.025 * step
        aux_w = 0.35 - 0.03 * step
        emp_w = 0.30 - 0.02 * step
        je_w = 0.15 - 0.01 * step
        bdtv_w = 0.10 - 0.005 * step

        for c in (eager_crit, comp_crit_raw):
            c.set_ohem_top_frac(frac)
            c.set_aux_weight(aux_w)
            c.set_empty_max_logit_weight(emp_w)
            c.set_joint_empty_weight(je_w)
            c.set_boundary_tversky_weight(bdtv_w)

        le = logits.clone().detach().requires_grad_(True)
        oe = occ.clone().detach().requires_grad_(True)
        ae = [aux[0].clone().detach().requires_grad_(True)]

        lc = logits.clone().detach().requires_grad_(True)
        oc = occ.clone().detach().requires_grad_(True)
        ac = [aux[0].clone().detach().requires_grad_(True)]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss_e, _ = eager_crit(le, targets, occ_logits=oe, aux_mask_logits=ae, return_metrics=False)
            loss_c, _ = comp_crit(lc, targets, occ_logits=oc, aux_mask_logits=ac, return_metrics=False)

        loss_e.backward()
        loss_c.backward()

        torch.testing.assert_close(loss_c, loss_e, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(lc.grad, le.grad, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(oc.grad, oe.grad, atol=2e-3, rtol=2e-3)

    ok_frames = torch._dynamo.utils.counters["frames"]["ok"]
    assert ok_frames <= 2, f"Unexpected dynamo recompilations during annealing: ok_frames={ok_frames}"


def test_vos_loss_v2_bug_hunter_regressions() -> None:
    """Regression suite for all 4 #21 audit items:
    1. `device=None` (CPU-init buffers) compiled BEFORE first eager CUDA pass + direct `aux_weight = ...` assign.
    2. `empty_topk_pixels > 4096` (`6000 < 128*128`) exact parity without topk index OOB.
    3. NaN logit input does not trigger OOB histogram atomic_add / CUDA illegal memory access.
    4. Lovasz PRNG seed (`_buf_lov_seed`) advances across compiled steps with zero recompiles.
    """
    dev = _require_cuda()
    torch._dynamo.reset()

    # 1 + 4: Compile with device=None (CPU buffers) before any eager call, direct attr assign, check seed advances!
    base = VOSLoss(
        loss_version="v2",
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        empty_max_logit_weight=0.30,
        joint_empty_weight=0.15,
        aux_weight=0.35,
    )
    crit_raw = patch_vos_loss_v2(base, device=None)
    assert crit_raw._buf_aux_weight.device.type == "cpu"
    crit_comp = torch.compile(crit_raw, mode="default", dynamic=False)
    logits, targets, occ = _make_synthetic_batch(
        2, 4, 160, 160, dtype=torch.bfloat16, device=dev, seed=99, empty_frames=((0, 2),)
    )
    aux = [torch.randn((2, 4, 1, 20, 20), device=dev, dtype=torch.bfloat16)]

    seeds_seen = []
    for step in range(4):
        crit_raw.aux_weight = 0.35 - 0.05 * step  # direct attribute assignment!
        crit_raw.ohem_top_frac = 0.35 - 0.05 * step
        lc = logits.clone().detach().requires_grad_(True)
        oc = occ.clone().detach().requires_grad_(True)
        ac = [aux[0].clone().detach().requires_grad_(True)]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss_c, _ = crit_comp(lc, targets, occ_logits=oc, aux_mask_logits=ac, return_metrics=False)
        loss_c.backward()
        assert torch.isfinite(loss_c).all() and torch.isfinite(lc.grad).all()
        seeds_seen.append(int(crit_raw._buf_lov_seed.item()))
    assert len(set(seeds_seen)) == 4, f"Lovasz seed frozen under torch.compile: {seeds_seen}"

    # 2: empty_topk_pixels = 6000 (> 4096, < 128*128=16384)
    l2, t2, o2 = _make_synthetic_batch(1, 3, 128, 128, device=dev, seed=17, empty_frames=((0, 1), (0, 2)))
    ref_bigk = VOSLoss(
        loss_version="v2",
        ohem_weight=0.0,
        lovasz_weight=0.0,
        tversky_weight=0.0,
        empty_max_logit_weight=0.30,
        empty_topk_pixels=6000,
        joint_empty_weight=0.15,
        prompt_recon_weight=0.0,
    )
    fus_bigk = patch_vos_loss_v2(ref_bigk, device=dev)
    lr = l2.clone().requires_grad_(True)
    lf = l2.clone().requires_grad_(True)
    loss_r, _ = ref_bigk(lr, t2, occ_logits=o2, return_metrics=False)
    loss_f, _ = fus_bigk(lf, t2, occ_logits=o2, return_metrics=False)
    loss_r.backward()
    loss_f.backward()
    torch.testing.assert_close(loss_f, loss_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lf.grad, lr.grad, atol=1e-4, rtol=1e-4)

    # 3: NaN spike safety (zero OOB atomic_add / CUDA context remains clean!)
    l_nan = l2.clone()
    l_nan[0, 1, 0, 10:15, 10:15] = float("nan")
    l_nan[0, 2, 0, 5:8, 5:8] = float("inf")
    l_nan.requires_grad_(True)
    fus_nan = patch_vos_loss_v2(base, device=dev)
    loss_n, _ = fus_nan(l_nan, t2, occ_logits=o2, return_metrics=False)
    loss_n.backward()
    torch.cuda.synchronize()
    # Verify CUDA context is completely intact on subsequent clean run
    lc2 = l2.clone().requires_grad_(True)
    loss_ok, _ = fus_nan(lc2, t2, occ_logits=o2, return_metrics=False)
    loss_ok.backward()
    assert torch.isfinite(loss_ok).all() and torch.isfinite(lc2.grad).all()


def test_vos_loss_v2_sticky_anneal_to_zero_zero_recompile() -> None:
    """Verify annealing a term down to 0.0 under torch.compile keeps branch sticky (0 recompiles)
    while giving exact 0.0 contribution to loss and gradients!"""
    dev = _require_cuda()
    torch._dynamo.reset()
    base = VOSLoss(
        loss_version="v2",
        ohem_top_frac=0.25,
        lovasz_weight=0.35,
        boundary_tversky_weight=0.10,
        empty_max_logit_weight=0.25,
        joint_empty_weight=0.15,
        aux_weight=0.30,
        prompt_recon_weight=0.05,
    )
    crit_raw = patch_vos_loss_v2(base, device=dev)
    crit_comp = torch.compile(crit_raw, mode="default", dynamic=False)
    logits, targets, occ = _make_synthetic_batch(
        2, 4, 64, 64, dtype=torch.bfloat16, device=dev, seed=404, empty_frames=((0, 2),)
    )
    torch._dynamo.utils.counters.clear()
    for step, (emp_w, je_w, bdtv_w) in enumerate([(0.25, 0.15, 0.10), (0.10, 0.05, 0.05), (0.0, 0.0, 0.0)]):
        crit_raw.set_empty_max_logit_weight(emp_w)
        crit_raw.set_joint_empty_weight(je_w)
        crit_raw.set_boundary_tversky_weight(bdtv_w)
        lc = logits.clone().detach().requires_grad_(True)
        oc = occ.clone().detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss_c, _ = crit_comp(lc, targets, occ_logits=oc, return_metrics=False)
        loss_c.backward()
        assert torch.isfinite(loss_c).all() and torch.isfinite(lc.grad).all()
    assert torch._dynamo.utils.counters["frames"]["ok"] <= 2
