"""Tests for Track 1/2 Gen 9 Loss Frontier (`vos_loss_gen9_v2.py`):
Pure-Triton 3.9 `L_dist` v2 + `L_proto` + `L_flicker` + `VOSLossGen9V2` (`VOSLossQ4` composition).

Covers:
  - CPU: exact schedule math (`0.0 -> 0.15 -> 0.06`), FP64 `gradcheck`, adversarial edge cases
    (`T=1/2`, empty masks, `d_area <= topk`, `<16 px` tiny-object rescue, moving-boundary &
    occlusion-transition zero-grad, `(B, T)` & `(B, T-1)` `ignore_pixel_mask`, non-square `(H, W)`),
    `FakeTensorMode` non-aliasing checks, single-counted `L_dist` wrapper + grad-accum safety,
    and static hygiene.
  - GB300 CUDA: BF16/FP32 fwd+bwd parity across all 3 Triton ops, heavy-tie proportional Top-K
    splitting, `N_frames > 1024` / `N_pairs > 1024` (`MULTI_PASS_F/P`), `0.0` bitwise determinism,
    `VOSLossQ4` + `autocast(bf16)` + `torch.compile(fullgraph=True)` (`0` recompiles across
    cooldown!), post-import `triton.knobs.runtime.launch_enter_hook`, `0` register spills +
    `SMEM <= 99 KiB` hardware audit, and `512^2 B=4 T=8/16` pilot speedup + VRAM telemetry!
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch._dynamo
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import (
    VOSLossGen9V2,
    benchmark_vos_loss_gen9_pilot,
    compute_ldist_v2_weight,
    distractor_loss_v2_pytorch,
    get_vos_loss_gen9_compiled_kernels,
    patch_vos_loss_gen9_v2,
    sibling_proto_loss_pytorch,
    temporal_flicker_loss_pytorch,
    triton_distractor_loss_v2,
    triton_sibling_proto_loss,
    triton_temporal_flicker_loss,
    unpatch_vos_loss_gen9_v2,
)
from second_opt.vos.metrics import VOSLoss

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_synthetic_vos_masks(
    bsz: int,
    t_len: int,
    h: int,
    w: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic target + sibling masks with realistic overlap-free regions & partial motion."""
    y = torch.zeros((bsz, t_len, 1, h, w), device=device, dtype=torch.float32)
    d = torch.zeros((bsz, t_len, 1, h, w), device=device, dtype=torch.float32)
    for b in range(bsz):
        for t in range(t_len):
            shift = (t % 3) * max(1, h // 32)
            y0 = min(h - 4, h // 6 + shift + b * 2)
            y1 = min(h - 1, y0 + max(4, h // 3))
            x0 = min(w - 4, w // 6 + b * 2)
            x1 = min(w - 1, x0 + max(4, w // 3))
            y[b, t, 0, y0:y1, x0:x1] = 1.0

            dy0 = min(h - 4, h // 2)
            dy1 = min(h, dy0 + max(4, h // 3))
            dx0 = min(w - 4, w // 2 - 2)
            dx1 = min(w, dx0 + max(4, w // 3))
            d[b, t, 0, dy0:dy1, dx0:dx1] = 1.0
    return y, d


# =============================================================================
# 1. CPU Unit, Gradcheck, Edge-Case, FakeTensor, Wrapper, & Hygiene Tests
# =============================================================================


def test_ldist_v2_schedule_exact() -> None:
    assert compute_ldist_v2_weight(0.0) == 0.0
    assert compute_ldist_v2_weight(0.05) == 0.0
    assert compute_ldist_v2_weight(0.1499) == 0.0
    assert compute_ldist_v2_weight(0.15) == pytest.approx(0.15, rel=0, abs=1e-12)
    assert compute_ldist_v2_weight(0.50) == pytest.approx(0.15, rel=0, abs=1e-12)
    assert compute_ldist_v2_weight(0.7499) == pytest.approx(0.15, rel=0, abs=1e-12)
    # Cosine midpoint at 0.875: (0.15 + 0.06) / 2 = 0.105
    assert compute_ldist_v2_weight(0.875) == pytest.approx(0.105, rel=0, abs=1e-12)
    assert compute_ldist_v2_weight(1.0) == pytest.approx(0.06, rel=0, abs=1e-12)
    assert compute_ldist_v2_weight(1.25) == pytest.approx(0.06, rel=0, abs=1e-12)


def test_dist_v2_proto_flicker_cpu_edge_cases_and_gradcheck() -> None:
    torch.manual_seed(17)
    cpu = torch.device("cpu")

    # 1. FP64 gradcheck for all 3 reference losses
    y_gc, d_gc = _make_synthetic_vos_masks(2, 4, 12, 16, cpu)
    ign_gc = torch.zeros((2, 4, 1, 12, 16), dtype=torch.float32)
    ign_gc[:, :, :, :2, :2] = 1.0
    z_gc = (torch.randn(2, 4, 1, 12, 16, dtype=torch.float64) * 0.7).requires_grad_(True)
    occ_gc = (torch.randn(2, 4, 1, dtype=torch.float64) * 0.5).requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda z: distractor_loss_v2_pytorch(
            z, y_gc, d_gc, ignore_pixel_mask=ign_gc, guard_radius=2, topk=8, topk_frac=0.5
        ),
        (z_gc,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda z, o: sum(
            temporal_flicker_loss_pytorch(
                z, y_gc, occ_logits=o, ignore_pixel_mask=ign_gc, halo_radius=2, min_pair_pixels=4.0
            )
        ),
        (z_gc, occ_gc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    q_gc = (torch.randn(2, 4, 12, 16, dtype=torch.float64) * 0.5 + 0.8).requires_grad_(True)
    k_gc = (torch.randn(2, 1, 12, 16, dtype=torch.float64) * 0.5 + 0.8).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda q, k: sibling_proto_loss_pytorch(
            q, k, y_gc, d_gc, hw=(3, 4), ignore_pixel_mask=ign_gc, tau_same=0.25, tau_anc=0.20
        ),
        (q_gc, k_gc),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. T=1 and T=2 zero-safe edge cases
    for t_small in (1, 2):
        zs = torch.randn(2, t_small, 1, 16, 16, requires_grad=True)
        ys, ds = _make_synthetic_vos_masks(2, t_small, 16, 16, cpu)
        os_ = torch.randn(2, t_small, 1, requires_grad=True)
        lm, lo = triton_temporal_flicker_loss(zs, ys, occ_logits=os_)
        assert float(lm.item()) == 0.0 and float(lo.item()) == 0.0
        (lm + lo).backward()
        assert zs.grad is not None and float(zs.grad.abs().max().item()) == 0.0
        if t_small == 1:
            z1 = torch.randn(2, 1, 1, 16, 16, requires_grad=True)
            ld1 = triton_distractor_loss_v2(z1, ys, ds)
            assert float(ld1.item()) == 0.0
            q1 = torch.randn(2, 1, 4, 16, requires_grad=True)
            k1 = torch.randn(2, 1, 4, 16, requires_grad=True)
            lp1 = triton_sibling_proto_loss(q1, k1, ys, ds, hw=(2, 2))
            assert float(lp1.item()) == 0.0

    # 3. Empty distractor / d_area < min_pixels -> exact 0.0
    z_e = torch.randn(2, 4, 1, 16, 16, requires_grad=True)
    y_e, _ = _make_synthetic_vos_masks(2, 4, 16, 16, cpu)
    d_tiny = torch.zeros_like(y_e)
    d_tiny[:, :, :, 14, 14:16] = 1.0  # only 2 pixels (< min_pixels=4)
    l_e = distractor_loss_v2_pytorch(z_e, y_e, d_tiny, min_pixels=4.0)
    assert float(l_e.item()) == 0.0
    l_e.backward()
    assert z_e.grad is not None and float(z_e.grad.abs().max().item()) == 0.0

    # 4. d_area <= topk => hybrid equals pure mean
    z_k = torch.randn(2, 4, 1, 20, 24)
    y_k, d_k = _make_synthetic_vos_masks(2, 4, 20, 24, cpu)
    l_hyb = distractor_loss_v2_pytorch(z_k, y_k, d_k, topk=512, topk_frac=0.5)
    l_mean = distractor_loss_v2_pytorch(z_k, y_k, d_k, topk=512, topk_frac=0.0)
    assert abs(float(l_hyb.item()) - float(l_mean.item())) < 1e-6

    # 5. Moving-boundary (same_gt==0) & occlusion-transition (same_vis==0) exact zero gradients!
    y_mv = torch.zeros(1, 4, 1, 24, 24)
    y_mv[0, 1, 0, 6:14, 6:14] = 1.0
    y_mv[0, 2, 0, 6:14, 10:18] = 1.0  # cols 6..9 leave, cols 14..17 enter -> same_gt==0!
    y_mv[0, 3, 0, :, :] = 0.0         # occluded at t=3 -> same_vis==0 on pair (2, 3)!
    z_mv = torch.randn(1, 4, 1, 24, 24, requires_grad=True)
    o_mv = torch.randn(1, 4, 1, requires_grad=True)
    lm_mv, lo_mv = temporal_flicker_loss_pytorch(z_mv, y_mv, occ_logits=o_mv, halo_radius=3, min_pair_pixels=4.0)
    (lm_mv + lo_mv).backward()
    assert z_mv.grad is not None and o_mv.grad is not None
    # On frame t=1 and t=2, cols 6..9 & 14..17 changed GT between t=1 and t=2 -> pair (1,2) gives 0 grad!
    # Also on pair (2,3) y_mv[0,3]==0 so pixels inside y_mv[0,2]==1 have same_gt==0!
    assert float(z_mv.grad[0, 1, 0, 6:14, 6:10].abs().max().item()) == 0.0
    assert float(z_mv.grad[0, 1, 0, 6:14, 14:18].abs().max().item()) == 0.0
    # Occlusion head at t=3 only participates in pair (2,3) which has same_vis==0 -> exact 0 grad!
    assert float(o_mv.grad[0, 3, 0].abs().item()) == 0.0
    # Pair (1,2) has both visible -> occ grad at t=1 is non-zero!
    assert float(o_mv.grad[0, 1, 0].abs().item()) > 0.0

    # 6. Tiny (<16 px) target rescue in L_proto
    y_tiny = torch.zeros(1, 3, 1, 64, 64)
    d_big = torch.zeros(1, 3, 1, 64, 64)
    y_tiny[0, :, 0, 2:4, 2:4] = 1.0  # 4 px out of 256 px cell -> area=4/256=0.0156 (also test 2x2)
    d_big[0, :, 0, 32:48, 32:48] = 1.0
    q_t = torch.ones(1, 3, 16, 32, requires_grad=True)
    k_t = torch.ones(1, 1, 16, 32, requires_grad=True)
    lp_t = sibling_proto_loss_pytorch(q_t, k_t, y_tiny, d_big, hw=(4, 4))
    assert float(lp_t.item()) > 0.25  # cos=1.0 -> (1-0.25)^2 & (1-0.20)^2 active!

    # 7. (B, T-1, 1, H, W) ignore_pixel_mask alignment matches (B, T, 1, H, W)
    ign_full = torch.zeros(2, 4, 1, 12, 16)
    ign_full[:, 1:, :, :3, :3] = 1.0
    ign_prop = ign_full[:, 1:].clone()
    assert torch.allclose(
        distractor_loss_v2_pytorch(z_gc.detach(), y_gc, d_gc, ignore_pixel_mask=ign_full),
        distractor_loss_v2_pytorch(z_gc.detach(), y_gc, d_gc, ignore_pixel_mask=ign_prop),
        atol=1e-6,
    )
    f_full = temporal_flicker_loss_pytorch(z_gc.detach(), y_gc, ignore_pixel_mask=ign_full)
    f_prop = temporal_flicker_loss_pytorch(z_gc.detach(), y_gc, ignore_pixel_mask=ign_prop)
    assert torch.allclose(f_full[0], f_prop[0], atol=1e-6)
    assert torch.allclose(
        sibling_proto_loss_pytorch(q_gc.detach(), k_gc.detach(), y_gc, d_gc, hw=(3, 4), ignore_pixel_mask=ign_full),
        sibling_proto_loss_pytorch(q_gc.detach(), k_gc.detach(), y_gc, d_gc, hw=(3, 4), ignore_pixel_mask=ign_prop),
        atol=1e-6,
    )

    # 8. FakeTensorMode non-aliasing registration check for all 6 custom ops
    with FakeTensorMode():
        fz = torch.empty(2, 5, 1, 32, 48, dtype=torch.bfloat16)
        fy = torch.empty(2, 5, 1, 32, 48, dtype=torch.float32)
        fd = torch.empty(2, 5, 1, 32, 48, dtype=torch.float32)
        fvf = torch.ones(2, 4, dtype=torch.float32)
        fsw = torch.ones(2, dtype=torch.float32)
        fign = torch.empty(1, dtype=torch.uint8)
        d_out = torch.ops.gb300_vos_gen9.dist_v2_fwd(fz, fy, fd, fvf, fsw, fign, False, 0.5, 1.0, 2, 4.0, 512, 0.5, True)
        assert d_out[0].shape == () and d_out[1].shape == (8, 32, 48)
        dz_fake = torch.ops.gb300_vos_gen9.dist_v2_bwd(d_out[0], fz, d_out[1], d_out[2], d_out[3], d_out[4], 0.5, 1.0, 4.0, 512, 0.5, True)
        assert dz_fake.shape == fz.shape and dz_fake.dtype == fz.dtype

        focc = torch.empty(2, 5, 1, dtype=torch.bfloat16)
        fl_out = torch.ops.gb300_vos_gen9.flicker_fwd(fz, fy, focc, True, fvf, fsw, fign, False, 3, 16.0)
        assert fl_out[0].shape == () and fl_out[1].shape == () and fl_out[2].shape == (6, 32, 48) and fl_out[4].shape == (2, 5)
        dfl_fake = torch.ops.gb300_vos_gen9.flicker_bwd(fl_out[0], fz, fl_out[2], fl_out[3])
        assert dfl_fake.shape == fz.shape and dfl_fake.dtype == fz.dtype

        fq = torch.empty(2, 5, 12, 64, dtype=torch.bfloat16)
        fk = torch.empty(2, 1, 12, 64, dtype=torch.bfloat16)
        fy0 = torch.empty(2, 12, dtype=torch.float32)
        fyt = torch.empty(2, 4, 12, dtype=torch.float32)
        fdt = torch.empty(2, 4, 12, dtype=torch.float32)
        pr_out = torch.ops.gb300_vos_gen9.proto_fwd(fq, fk, fy0, fyt, fdt, fvf, fsw, 0.25, 0.20, 1e-6)
        assert pr_out[0].shape == () and pr_out[1].shape == (2, 64)
        dq_f, dk_f = torch.ops.gb300_vos_gen9.proto_bwd(pr_out[0], fq, fk, fy0, fyt, fdt, pr_out[1], pr_out[2], pr_out[3], pr_out[4], pr_out[5], pr_out[6], pr_out[7], pr_out[8], 1e-6)
        assert dq_f.shape == fq.shape and dk_f.shape == fk.shape


def test_vos_loss_gen9_v2_wrapper_single_count_and_grad_accum_cpu() -> None:
    torch.manual_seed(23)
    cpu = torch.device("cpu")
    base = VOSLoss(distractor_loss_weight=0.15, distractor_margin=0.5, distractor_gamma=1.0)
    crit = patch_vos_loss_gen9_v2(
        base,
        device=cpu,
        wrap_q4_base=False,
        distractor_loss_weight=0.15,
        proto_loss_weight=0.05,
        flicker_mask_weight=0.10,
        flicker_occ_weight=0.05,
    )
    assert isinstance(crit, VOSLossGen9V2)
    assert float(base.distractor_loss_weight) == 0.0  # base v1 L_dist silenced!

    y, d = _make_synthetic_vos_masks(2, 4, 32, 32, cpu)
    z = torch.randn(2, 4, 1, 32, 32, requires_grad=True)
    occ = torch.randn(2, 4, 1, requires_grad=True)
    q = torch.randn(2, 4, 4, 32, requires_grad=True)
    k = torch.randn(2, 1, 4, 32, requires_grad=True)
    ca = {"q": q, "k": k, "hw": (2, 2)}

    loss_tot, metrics = crit(z, y, occ_logits=occ, distractor_mask=d, corr_aux_dict=ca)
    # Verify exact single-counted decomposition
    base_only, _ = base(z.detach(), y, occ_logits=occ.detach(), distractor_mask=None)
    exp_d = distractor_loss_v2_pytorch(z.detach(), y, d)
    exp_p = sibling_proto_loss_pytorch(q.detach(), k.detach(), y, d, hw=(2, 2))
    exp_fm, exp_fo = temporal_flicker_loss_pytorch(z.detach(), y, occ_logits=occ.detach())
    expected = base_only + 0.15 * exp_d + 0.05 * exp_p + 0.10 * exp_fm + 0.05 * exp_fo
    assert abs(float(loss_tot.item()) - float(expected.item())) < 1e-5
    assert "loss_distractor_v2" in metrics and "loss_proto" in metrics and "loss_flicker_mask" in metrics

    # Multi-level sequence corr_aux_dict support
    loss_seq, _ = crit(z.detach(), y, occ_logits=occ.detach(), distractor_mask=d, corr_aux_dict=[ca, ca])
    assert abs(float(loss_seq.item()) - float(expected.item())) < 1e-5

    # 2-microbatch gradient accumulation with per-call override & in-place schedule update between calls!
    z1 = torch.randn(2, 4, 1, 32, 32, requires_grad=True)
    z2 = torch.randn(2, 4, 1, 32, 32, requires_grad=True)
    l1, _ = crit(z1, y, occ_logits=occ, distractor_mask=d, corr_aux_dict=ca, return_metrics=False)
    crit.apply_gen9_loss_schedule(0.85)  # mutates _buf_dist_w in-place AFTER l1!
    l2, _ = crit(z2, y, occ_logits=occ, distractor_mask=d, distractor_loss_weight=0.12, return_metrics=False)
    (l1 + l2).backward()  # must NOT trigger autograd version-counter crash!
    assert z1.grad is not None and z2.grad is not None
    assert torch.isfinite(z1.grad).all() and torch.isfinite(z2.grad).all()

    restored = unpatch_vos_loss_gen9_v2(crit)
    assert restored is base
    assert float(base.distractor_loss_weight) == pytest.approx(0.15, rel=0, abs=1e-12)

    # Verify `#490` non-blocking polishes: (a) use_dist_v2=False forwards set_distractor_loss_weight to base_criterion
    crit_v1 = patch_vos_loss_gen9_v2(base, device=cpu, wrap_q4_base=False, use_dist_v2=False)
    crit_v1.set_distractor_loss_weight(0.08)
    assert float(base.distractor_loss_weight) == pytest.approx(0.08, rel=0, abs=1e-12)
    unpatch_vos_loss_gen9_v2(crit_v1)

    # (b) Mixed q=fp32 / k=fp64 safely routes through FP64-preserving fallback without error
    l_mix = triton_sibling_proto_loss(
        q.detach().float(), k.detach().double(), y, d, hw=(2, 2)
    )
    assert l_mix.dtype == torch.float64 and torch.isfinite(l_mix)


def test_static_hygiene_vos_loss_gen9() -> None:
    root = Path(__file__).resolve().parents[1]
    mod_p = root / "gen7b_kernels" / "vos_loss_gen9_v2.py"
    test_p = Path(__file__).resolve()
    for p in (mod_p, test_p):
        assert p.stat().st_size < 5 * 1024 * 1024
        txt = p.read_text(encoding="utf-8")
        # Scan non-test source strictly for forbidden tokens
        if p == mod_p:
            for tok in (".amax(", "QuACK", "/home/catid/second", "torch.library._defs"):
                assert tok not in txt, f"Forbidden token {tok!r} in {p.name}"
            assert 'torch.library.Library("gb300_vos_gen9", "IMPL")' in txt


# =============================================================================
# 2. GB300 CUDA Parity, Ties, Multi-Pass, Determinism, Compile, & Hardware Audit
# =============================================================================


@requires_cuda
def test_triton_dist_v2_cuda_parity_ties_multipass_and_determinism() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(101)

    # 1. Sweep guard_radius, gamma, topk_frac, dtype, ignore_pixel_mask, non-square (192x256)
    y_ns, d_ns = _make_synthetic_vos_masks(2, 6, 192, 256, dev)
    ign_full = torch.zeros((2, 6, 1, 192, 256), device=dev, dtype=torch.float32)
    ign_full[:, :, :, :24, :24] = 1.0
    ign_prop = ign_full[:, 1:].clone()

    for dtype in (torch.float32, torch.bfloat16):
        z0 = (torch.randn(2, 6, 1, 192, 256, device=dev, dtype=torch.float32) * 1.5).to(dtype)
        for r_g, gamma, tf, ign in (
            (0, 1.0, 0.5, None),
            (2, 1.0, 0.5, ign_full),
            (3, 0.0, 0.5, ign_prop),
            (2, 2.0, 1.0, None),
            (2, 1.0, 0.0, ign_full),
        ):
            zr = z0.detach().clone().requires_grad_(True)
            zt = z0.detach().clone().requires_grad_(True)
            lr = distractor_loss_v2_pytorch(
                zr, y_ns, d_ns, ignore_pixel_mask=ign, guard_radius=r_g, gamma=gamma, topk=512, topk_frac=tf
            )
            lt = triton_distractor_loss_v2(
                zt, y_ns, d_ns, ignore_pixel_mask=ign, guard_radius=r_g, gamma=gamma, topk=512, topk_frac=tf
            )
            lr.backward()
            lt.backward()
            assert zr.grad is not None and zt.grad is not None
            assert zt.grad.dtype == dtype
            # 20-bit radix-select gives 11 mantissa bits (<= 3e-4 rel error on TopK sum!)
            rel_l = abs(float(lr.item()) - float(lt.item())) / max(abs(float(lr.item())), 1e-5)
            assert rel_l < 1e-3, f"Loss mismatch (dtype={dtype}, r={r_g}, g={gamma}, tf={tf}): ref={lr.item()} tri={lt.item()}"
            # Total grad sum & cosine similarity (FP32 has virtually no Top-512 ties -> >0.9999;
            # BF16 has 7-bit mantissa ties at the cutoff where Triton uses symmetric alpha_tie vs
            # PyTorch's arbitrary tie-break -> >0.9985 cosine with <2e-3 total grad-sum parity!)
            gr = zr.grad.float().reshape(-1)
            gt = zt.grad.float().reshape(-1)
            cos = float(torch.nn.functional.cosine_similarity(gr.unsqueeze(0), gt.unsqueeze(0)).item())
            min_cos = 0.9999 if dtype == torch.float32 else 0.9985
            assert cos > min_cos, f"Grad cosine too low ({dtype}): {cos}"
            sum_rel = abs(float(gr.sum().item()) - float(gt.sum().item())) / max(abs(float(gr.sum().item())), 1e-5)
            assert sum_rel < 2e-3, f"Grad sum rel mismatch: {sum_rel}"

    # 2. Small d_area <= 512 (mode=1 exact path)
    y_sm, d_sm = _make_synthetic_vos_masks(2, 4, 32, 32, dev)
    z_sm_r = torch.randn(2, 4, 1, 32, 32, device=dev, dtype=torch.float32, requires_grad=True)
    z_sm_t = z_sm_r.detach().clone().requires_grad_(True)
    lr_sm = distractor_loss_v2_pytorch(z_sm_r, y_sm, d_sm, topk=512, topk_frac=0.5)
    lt_sm = triton_distractor_loss_v2(z_sm_t, y_sm, d_sm, topk=512, topk_frac=0.5)
    lr_sm.backward()
    lt_sm.backward()
    assert abs(float(lr_sm.item()) - float(lt_sm.item())) < 1e-5
    assert float((z_sm_r.grad - z_sm_t.grad).abs().max().item()) < 1e-5

    # 3. Heavy-tie logits (ALL clean sibling pixels identical -> proportional alpha_tie + 0.0 determinism!)
    z_tie = torch.full((2, 4, 1, 128, 128), 1.25, device=dev, dtype=torch.float32)
    y_tie, d_tie = _make_synthetic_vos_masks(2, 4, 128, 128, dev)
    zr_tie = z_tie.clone().requires_grad_(True)
    lr_tie = distractor_loss_v2_pytorch(zr_tie, y_tie, d_tie, topk=512, topk_frac=0.5)
    lr_tie.backward()

    outs_t: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(3):
        zt_tie = z_tie.clone().requires_grad_(True)
        lt_tie = triton_distractor_loss_v2(zt_tie, y_tie, d_tie, topk=512, topk_frac=0.5)
        lt_tie.backward()
        assert zt_tie.grad is not None
        outs_t.append((lt_tie.detach().clone(), zt_tie.grad.detach().clone()))
    # Exact 0.0 bitwise determinism across repeated runs!
    for idx in (1, 2):
        assert torch.equal(outs_t[0][0], outs_t[idx][0])
        assert torch.equal(outs_t[0][1], outs_t[idx][1])
    # Exact total gradient conservation on ties!
    rel_tie_l = abs(float(lr_tie.item()) - float(outs_t[0][0].item())) / max(abs(float(lr_tie.item())), 1e-5)
    assert rel_tie_l < 1e-3
    assert abs(float(zr_tie.grad.sum().item()) - float(outs_t[0][1].sum().item())) / max(abs(float(zr_tie.grad.sum().item())), 1e-5) < 1e-4

    # 4. MULTI_PASS_F (>1024 prop frames: B=150, T=8 -> 1050 prop frames!)
    y_mp = torch.zeros((150, 8, 1, 16, 16), device=dev, dtype=torch.float32)
    d_mp = torch.zeros((150, 8, 1, 16, 16), device=dev, dtype=torch.float32)
    y_mp[:, :, :, 0:4, 0:4] = 1.0
    d_mp[:, :, :, 8:16, 8:16] = 1.0
    z_mp_r = torch.randn(150, 8, 1, 16, 16, device=dev, dtype=torch.bfloat16, requires_grad=True)
    z_mp_t = z_mp_r.detach().clone().requires_grad_(True)
    lr_mp = distractor_loss_v2_pytorch(z_mp_r, y_mp, d_mp, topk=32, topk_frac=0.5)
    lt_mp = triton_distractor_loss_v2(z_mp_t, y_mp, d_mp, topk=32, topk_frac=0.5)
    lr_mp.backward()
    lt_mp.backward()
    assert abs(float(lr_mp.item()) - float(lt_mp.item())) / max(abs(float(lr_mp.item())), 1e-5) < 1e-3
    assert float(torch.nn.functional.cosine_similarity(z_mp_r.grad.float().reshape(1, -1), z_mp_t.grad.float().reshape(1, -1)).item()) > 0.9999


@requires_cuda
def test_triton_flicker_cuda_parity_multipass_and_determinism() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(202)

    for dtype in (torch.float32, torch.bfloat16):
        for t_len, h, w in ((3, 64, 96), (8, 192, 256), (16, 128, 128)):
            y, _ = _make_synthetic_vos_masks(2, t_len, h, w, dev)
            # Make last frame occluded for batch 1 to exercise same_vis==0 & same_gt==0
            y[1, -1] = 0.0
            ign = torch.zeros((2, t_len - 1, 1, h, w), device=dev, dtype=torch.float32)
            ign[:, :, :, :8, :8] = 1.0

            z0 = (torch.randn(2, t_len, 1, h, w, device=dev) * 1.2).to(dtype)
            o0 = (torch.randn(2, t_len, 1, device=dev) * 0.8).to(dtype)
            zr, or_ = z0.clone().requires_grad_(True), o0.clone().requires_grad_(True)
            zt, ot = z0.clone().requires_grad_(True), o0.clone().requires_grad_(True)

            lm_r, lo_r = temporal_flicker_loss_pytorch(zr, y, occ_logits=or_, ignore_pixel_mask=ign, halo_radius=3)
            lm_t, lo_t = triton_temporal_flicker_loss(zt, y, occ_logits=ot, ignore_pixel_mask=ign, halo_radius=3)
            (lm_r + lo_r).backward()
            (lm_t + lo_t).backward()

            tol = 1e-5 if dtype == torch.float32 else 2e-3
            assert abs(float(lm_r.item()) - float(lm_t.item())) < tol
            assert abs(float(lo_r.item()) - float(lo_t.item())) < tol
            assert zt.grad is not None and zr.grad is not None
            assert zt.grad.dtype == dtype
            assert float((zr.grad.float() - zt.grad.float()).abs().max().item()) < tol
            assert float((or_.grad.float() - ot.grad.float()).abs().max().item()) < tol
            # t=0 prompt frame must have exact 0.0 gradient!
            assert float(zt.grad[:, 0].abs().max().item()) == 0.0

    # Bitwise 0.0 determinism check on repeated calls
    y_d, _ = _make_synthetic_vos_masks(2, 8, 128, 128, dev)
    z_d = torch.randn(2, 8, 1, 128, 128, device=dev, dtype=torch.bfloat16)
    z1 = z_d.clone().requires_grad_(True)
    z2 = z_d.clone().requires_grad_(True)
    l1, _ = triton_temporal_flicker_loss(z1, y_d)
    l1.backward()
    l2, _ = triton_temporal_flicker_loss(z2, y_d)
    l2.backward()
    assert torch.equal(l1, l2) and torch.equal(z1.grad, z2.grad)

    # MULTI_PASS_P (>1024 pairs: B=180, T=8 -> 1080 pairs!)
    y_mp = torch.zeros((180, 8, 1, 16, 16), device=dev, dtype=torch.float32)
    y_mp[:, :, :, 3:13, 3:13] = 1.0
    z_mp_r = torch.randn(180, 8, 1, 16, 16, device=dev, dtype=torch.bfloat16, requires_grad=True)
    z_mp_t = z_mp_r.detach().clone().requires_grad_(True)
    lm_r, _ = temporal_flicker_loss_pytorch(z_mp_r, y_mp, halo_radius=2, min_pair_pixels=8.0)
    lm_t, _ = triton_temporal_flicker_loss(z_mp_t, y_mp, halo_radius=2, min_pair_pixels=8.0)
    lm_r.backward()
    lm_t.backward()
    assert abs(float(lm_r.item()) - float(lm_t.item())) < 1e-4
    assert float((z_mp_r.grad.float() - z_mp_t.grad.float()).abs().max().item()) < 5e-4


@requires_cuda
def test_triton_proto_cuda_parity_tiny_rescue_multipass_and_determinism() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(303)

    # 1. Sweep C in {128, 192 (non-pow2!), 256} and dtype in {FP32, BF16}, non-square hw=(12, 16)
    y, d = _make_synthetic_vos_masks(2, 6, 192, 256, dev)
    # Make frame t=3 occluded (target absent, sibling visible -> ell_anc fires while ell_same == 0!)
    y[0, 3] = 0.0
    # Make frame t=4 tiny 2x2 target (rescue path!)
    y[1, 4] = 0.0
    y[1, 4, 0, 4:6, 4:6] = 1.0
    ign = torch.zeros((2, 6, 1, 192, 256), device=dev, dtype=torch.float32)
    ign[:, :, :, :16, :16] = 1.0

    for c_dim in (128, 192, 256):
        for dtype in (torch.float32, torch.bfloat16):
            q0 = (torch.randn(2, 6, 192, c_dim, device=dev) * 0.4 + 0.5).to(dtype)
            k0 = (torch.randn(2, 1, 192, c_dim, device=dev) * 0.4 + 0.5).to(dtype)
            qr, kr = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
            qt, kt = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)

            lr = sibling_proto_loss_pytorch(qr, kr, y, d, hw=(12, 16), ignore_pixel_mask=ign)
            lt = triton_sibling_proto_loss(qt, kt, y, d, hw=(12, 16), ignore_pixel_mask=ign)
            lr.backward()
            lt.backward()

            tol = 1e-5 if dtype == torch.float32 else 2e-3
            assert abs(float(lr.item()) - float(lt.item())) < tol
            assert qt.grad is not None and kt.grad is not None
            assert qt.grad.dtype == dtype and kt.grad.dtype == dtype
            assert float((qr.grad.float() - qt.grad.float()).abs().max().item()) < tol
            assert float((kr.grad.float() - kt.grad.float()).abs().max().item()) < tol

    # 2. Exact 0.0 bitwise determinism
    q_d = (torch.randn(2, 6, 192, 192, device=dev) * 0.4 + 0.5).to(torch.bfloat16)
    k_d = (torch.randn(2, 1, 192, 192, device=dev) * 0.4 + 0.5).to(torch.bfloat16)
    q1, k1 = q_d.clone().requires_grad_(True), k_d.clone().requires_grad_(True)
    q2, k2 = q_d.clone().requires_grad_(True), k_d.clone().requires_grad_(True)
    l1 = triton_sibling_proto_loss(q1, k1, y, d, hw=(12, 16))
    l1.backward()
    l2 = triton_sibling_proto_loss(q2, k2, y, d, hw=(12, 16))
    l2.backward()
    assert torch.equal(l1, l2) and torch.equal(q1.grad, q2.grad) and torch.equal(k1.grad, k2.grad)

    # 3. MULTI_PASS_F (>1024 prop frames: B=150, T=8 -> 1050 prop frames!)
    y_mp = torch.zeros((150, 8, 1, 32, 32), device=dev, dtype=torch.float32)
    d_mp = torch.zeros((150, 8, 1, 32, 32), device=dev, dtype=torch.float32)
    y_mp[:, :, :, 0:16, 0:16] = 1.0
    d_mp[:, :, :, 16:32, 16:32] = 1.0
    q_mp_r = (torch.randn(150, 8, 4, 64, device=dev) * 0.4 + 0.5).to(torch.bfloat16).requires_grad_(True)
    k_mp_r = (torch.randn(150, 1, 4, 64, device=dev) * 0.4 + 0.5).to(torch.bfloat16).requires_grad_(True)
    q_mp_t = q_mp_r.detach().clone().requires_grad_(True)
    k_mp_t = k_mp_r.detach().clone().requires_grad_(True)
    lr_mp = sibling_proto_loss_pytorch(q_mp_r, k_mp_r, y_mp, d_mp, hw=(2, 2))
    lt_mp = triton_sibling_proto_loss(q_mp_t, k_mp_t, y_mp, d_mp, hw=(2, 2))
    lr_mp.backward()
    lt_mp.backward()
    assert abs(float(lr_mp.item()) - float(lt_mp.item())) < 1e-3
    assert float((q_mp_r.grad.float() - q_mp_t.grad.float()).abs().max().item()) < 1e-3


@requires_cuda
def test_vos_loss_gen9_v2_q4_integration_compile_and_hooks_cuda() -> None:
    import triton
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import VOSLossQ4

    dev = torch.device("cuda")
    torch.manual_seed(404)

    base = VOSLoss(distractor_loss_weight=0.15)
    crit = patch_vos_loss_gen9_v2(base, device=dev, wrap_q4_base=True)
    assert isinstance(crit.base_criterion, VOSLossQ4)
    assert float(crit.base_criterion.distractor_loss_weight) == 0.0

    y, d = _make_synthetic_vos_masks(2, 6, 128, 128, dev)
    z = torch.randn(2, 6, 1, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    occ = torch.randn(2, 6, 1, device=dev, dtype=torch.bfloat16, requires_grad=True)
    q = (torch.randn(2, 6, 64, 192, device=dev, dtype=torch.bfloat16) * 0.4 + 0.5).requires_grad_(True)
    k = (torch.randn(2, 1, 64, 192, device=dev, dtype=torch.bfloat16) * 0.4 + 0.5).requires_grad_(True)

    # 1. Autocast BF16 + 2-microbatch grad-accum safety
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l1, _ = crit(z, y, occ_logits=occ, distractor_mask=d, corr_aux_dict={"q": q, "k": k, "hw": (8, 8)}, return_metrics=False)
    crit.apply_gen9_loss_schedule(0.85)
    z2 = z.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l2, _ = crit(z2, y, occ_logits=occ, distractor_mask=d, distractor_loss_weight=0.08, return_metrics=False)
    (l1 + l2).backward()
    assert z.grad is not None and z2.grad is not None and q.grad is not None and k.grad is not None
    assert torch.isfinite(z.grad).all() and torch.isfinite(q.grad).all()

    # 2. torch.compile(fullgraph=True) with ZERO recompiles across L_dist v2 WSD cooldown!
    torch._dynamo.reset()
    compile_cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")
    crit.apply_gen9_loss_schedule(0.20)  # active 0.15

    @torch.compile(backend=compile_cnt, fullgraph=True)
    def _compiled_loss_step(
        zi: torch.Tensor,
        yi: torch.Tensor,
        oi: torch.Tensor,
        di: torch.Tensor,
        qi: torch.Tensor,
        ki: torch.Tensor,
    ) -> torch.Tensor:
        loss_val, _ = crit(
            zi,
            yi,
            occ_logits=oi,
            distractor_mask=di,
            corr_aux_dict={"q": qi, "k": ki, "hw": (8, 8)},
            return_metrics=False,
        )
        return loss_val

    losses_c: list[float] = []
    frame_counts: list[int] = []
    for prog in (0.20, 0.50, 0.80, 0.90, 0.98):
        crit.apply_gen9_loss_schedule(prog)
        zc = z.detach().clone().requires_grad_(True)
        oc = occ.detach().clone().requires_grad_(True)
        qc = q.detach().clone().requires_grad_(True)
        kc = k.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lc = _compiled_loss_step(zc, y, oc, d, qc, kc)
        lc.backward()
        losses_c.append(float(lc.item()))
        frame_counts.append(int(compile_cnt.frame_count))

    # Exactly 1 Inductor compile & ZERO recompiles across 5 schedule points (0.20 -> 0.50 -> 0.80 -> 0.90 -> 0.98)!
    assert frame_counts == [1, 1, 1, 1, 1], f"Unexpected Dynamo recompiles: {frame_counts}"
    # Monotone decrease in total loss as L_dist weight decays 0.15 -> 0.06 on identical inputs!
    assert losses_c[0] == pytest.approx(losses_c[1], rel=1e-5, abs=1e-5)
    assert losses_c[2] < losses_c[1] and losses_c[4] < losses_c[2]

    # 3. Post-import triton.knobs.runtime.launch_enter_hook live bypass verification!
    hook_hits = [0]

    def _enter_hook(_meta):
        hook_hits[0] += 1

    prev_hook = triton.knobs.runtime.launch_enter_hook
    try:
        triton.knobs.runtime.launch_enter_hook = _enter_hook
        zh = z.detach().clone().requires_grad_(True)
        lh = triton_distractor_loss_v2(zh, y, d)
        lh.backward()
        assert hook_hits[0] > 0, "Fast-launcher bypassed post-import launch_enter_hook!"
    finally:
        triton.knobs.runtime.launch_enter_hook = prev_hook


@requires_cuda
def test_vos_loss_gen9_hardware_audit_zero_spills_and_smem() -> None:
    """Programmatic hardware audit: ZERO register spills & SMEM <= 99 KiB on EVERY Gen 9 loss kernel."""
    dev = torch.device("cuda")
    y, d = _make_synthetic_vos_masks(2, 6, 128, 128, dev)
    z = torch.randn(2, 6, 1, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    q = (torch.randn(2, 6, 64, 192, device=dev, dtype=torch.bfloat16) * 0.4 + 0.5).requires_grad_(True)
    k = (torch.randn(2, 1, 64, 192, device=dev, dtype=torch.bfloat16) * 0.4 + 0.5).requires_grad_(True)

    l1 = triton_distractor_loss_v2(z, y, d)
    l2, _ = triton_temporal_flicker_loss(z, y)
    l3 = triton_sibling_proto_loss(q, k, y, d, hw=(8, 8))
    (l1 + l2 + l3).backward()

    cks = get_vos_loss_gen9_compiled_kernels()
    assert len(cks) >= 12, f"Expected >=12 compiled Gen 9 loss kernels, got {sorted(cks)}"
    for name, ck in sorted(cks.items()):
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(ck.metadata, "shared", 0))
        assert spills == 0, f"Kernel {name} spilled {spills} registers!"
        assert smem <= 99 * 1024, f"Kernel {name} SMEM {smem} B exceeds 99 KiB Blackwell cap!"


@requires_cuda
def test_vos_loss_gen9_pilot_benchmark_smoke() -> None:
    """Verify `512^2 B=4 T=8/16` Pure-Triton beats eager PyTorch across all 3 Gen 9 losses with >2x VRAM savings."""
    res = benchmark_vos_loss_gen9_pilot(warmup=4, iters=12)
    for t_len in (8, 16):
        ld = res[f"ldist_v2_512_t{t_len}"]
        lf = res[f"lflicker_512_t{t_len}"]
        lp = res[f"lproto_512_t{t_len}"]
        min_ld_sp = 1.15 if t_len == 8 else 1.5
        assert ld["speedup"] > min_ld_sp, f"Expected L_dist v2 T={t_len} speedup > {min_ld_sp}x, got {ld}"
        assert ld["fast_gib"] < ld["ref_gib"] * 0.5, f"Expected >2x VRAM savings on L_dist v2 T={t_len}, got {ld}"
        assert lf["speedup"] > 1.35, f"Expected L_flicker T={t_len} speedup > 1.35x, got {lf}"
        assert lf["fast_gib"] < lf["ref_gib"] * 0.5, f"Expected >2x VRAM savings on L_flicker T={t_len}, got {lf}"
        assert lp["speedup"] > 1.5, f"Expected L_proto T={t_len} speedup > 1.5x, got {lp}"
        assert lp["fast_ms"] < 1.5, f"Expected L_proto T={t_len} < 1.5 ms, got {lp}"
        assert lp["fast_gib"] <= lp["ref_gib"] + 0.05


def test_vos_loss_gen9_v2_1528_annealed_base_and_setattr_cpu() -> None:
    """#1528 P1-1 & P1-2: import annealed CompilableVOSLoss distractor buffer + preserve on unpatch,
    and sync direct `g.<weight> = ...` attribute assignments through setters & overlap guards."""
    from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_vos_loss_v2_wave3

    cpu = torch.device("cpu")
    torch.manual_seed(7)
    y, d = _make_synthetic_vos_masks(1, 3, 16, 16, cpu)
    z = torch.randn(1, 3, 1, 16, 16)
    occ = torch.randn(1, 3, 1)

    # 1. Direct attribute writes on VOSLossGen9V2 sync _buf_*, _*_active, and fail-closed guards.
    base_v = VOSLoss(loss_version="v2", aux_weight=0.4)
    g0 = patch_vos_loss_gen9_v2(
        base_v, device=cpu, wrap_q4_base=False, distractor_loss_weight=0.0,
        proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
    )
    assert g0._dist_active is False and g0._proto_active is False and g0._flick_m_active is False
    g0.distractor_loss_weight = torch.tensor(0.25)
    g0.proto_loss_weight = 0.05
    g0.flicker_mask_weight = 0.12
    g0.flicker_occ_weight = 0.06
    g0.aux_weight = 0.77
    assert g0._dist_active is True and float(g0._buf_dist_w.item()) == pytest.approx(0.25)
    assert g0._proto_active is True and float(g0._buf_proto_w.item()) == pytest.approx(0.05)
    assert g0._flick_m_active is True and float(g0._buf_flick_m_w.item()) == pytest.approx(0.12)
    assert g0._flick_o_active is True and float(g0._buf_flick_o_w.item()) == pytest.approx(0.06)
    assert float(base_v.aux_weight) == pytest.approx(0.77)
    g0.proto_loss_weight = 0.0
    assert g0._proto_active is False and float(g0._buf_proto_w.item()) == 0.0
    with pytest.raises(NotImplementedError):
        g0.flicker_loss_weight = 0.5
    with pytest.raises(NotImplementedError):
        g0.occ_brier_weight = torch.tensor(0.5)

    import inspect as _inspect

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    if "enable_distractor_schedule" not in _inspect.signature(rc.CompilableVOSLoss.__init__).parameters:
        pytest.skip("pre-schedule CompilableVOSLoss")
    # 2. Annealed CompilableVOSLoss._buf_distractor_loss_weight imported & restored on unpatch (#1528 P1-1).
    c = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", distractor_loss_weight=0.0), device=cpu, compile_core=False,
        enable_distractor_schedule=True,
    )
    c._buf_distractor_loss_weight.fill_(1.0)
    g = patch_vos_loss_gen9_v2(
        c, device=cpu, wrap_q4_base=True, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0
    )
    assert g._dist_active is True and float(g._buf_dist_w.item()) == pytest.approx(1.0)
    l_g, m_g = g(z, y, occ_logits=occ, distractor_mask=d)
    assert m_g["loss_distractor_v2"] > 0.0
    # Overlap guard also fires on direct `g.proto_loss_weight = 0.05` if native proto became active on base!
    c.set_proto_loss_weight(0.1)
    with pytest.raises(NotImplementedError):
        g.proto_loss_weight = 0.05
    c._enable_proto = False
    c._buf_proto_loss_weight.fill_(0.0)
    c._py_scalars["proto_loss_weight"] = 0.0
    u = unpatch_vos_loss_gen9_v2(g)
    assert u is c and float(c._buf_distractor_loss_weight.item()) == pytest.approx(1.0)

    # 3. Explicit False gate on CompilableVOSLoss is honored & never overwritten on unpatch (#1577: NO zeroing needed!).
    c_off = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", distractor_loss_weight=0.0, aux_weight=0.4), device=cpu, compile_core=False,
        enable_distractor_schedule=False,
    )
    c_off._buf_distractor_loss_weight.fill_(1.0)
    c_off._buf_aux_weight.fill_(0.65)
    g_off = patch_vos_loss_gen9_v2(
        c_off, device=cpu, wrap_q4_base=True, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0
    )
    assert g_off._dist_active is False and float(g_off._buf_dist_w.item()) == 0.0
    unpatch_vos_loss_gen9_v2(g_off)
    assert c_off._enable_distractor is False and float(c_off._buf_distractor_loss_weight.item()) == pytest.approx(1.0)
    fv2 = patch_vos_loss_v2(c_off, device=cpu)
    w3 = patch_vos_loss_v2_wave3(c_off, device=cpu, use_cudagraph=False)
    assert float(fv2.aux_weight) == pytest.approx(0.65)
    assert float(w3.aux_weight) == pytest.approx(0.65)
