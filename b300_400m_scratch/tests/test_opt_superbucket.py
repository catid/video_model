"""Unit tests & B300 GPU timing gate for Gen 5 P1-B Super-Bucketed + CUDAGraph `aux_conv_normuon` & `CautiousAdamW`."""

from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn as nn

import second_opt.optimizers  # noqa: F401
from second_opt.distributed import build_sharding_plan
from second_opt.optimizers.common import CautiousAdamW
from second_opt.optimizers.muon import (
    MuonOptimizer,
    NorMuonOptimizer,
    _cluster_padded_buckets,
    newton_schulz_orthogonalize,
)
from second_opt.train import create_optimizer


def _get_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def test_zero_padded_newton_schulz_mathematical_invariance() -> None:
    """Verify odd-polynomial NS / Polar Express is bit-exact under zero-padding `(r, c) -> (R, C)`."""
    device = _get_device()
    torch.manual_seed(2026)
    for ns_mode in ("jordan", "polar_express"):
        for (r, c), (R, C) in [((64, 128), (128, 576)), ((192, 441), (256, 1792)), ((128, 384), (256, 512))]:
            x = torch.randn((r, c), device=device, dtype=torch.float32) * 0.1
            x_pad = torch.zeros((R, C), device=device, dtype=torch.float32)
            x_pad[:r, :c].copy_(x)

            out_ref = newton_schulz_orthogonalize(x, ns_steps=5, ns_mode=ns_mode, use_bf16=False)
            out_pad = newton_schulz_orthogonalize(x_pad, ns_steps=5, ns_mode=ns_mode, use_bf16=False)

            # Valid subblock must match to FP32 machine precision; padded exterior MUST be strictly 0.0!
            sub_err = float((out_pad[:r, :c] - out_ref).abs().max().item())
            assert sub_err <= 2e-6, f"Subblock error {sub_err:.3e} for {(r, c)} -> {(R, C)} ({ns_mode})"
            if R > r:
                assert float(out_pad[r:, :].abs().max().item()) == 0.0
            if C > c:
                assert float(out_pad[:, c:].abs().max().item()) == 0.0


def test_superbucket_clustering_and_20step_exact_parity_vs_unbucketed() -> None:
    """Verify <=4 super-bucket clustering, 20-step dynamic-LR parity (FP32 & BF16, CUDAGraph & eager),
    channels_last preservation, dynamic-grad-ptr safety, partial grad=None, and state_dict interoperability.
    """
    device = _get_device()
    torch.manual_seed(1337)

    # Heterogeneous CorrHyena-4D-like shapes: 2D wide/tall/square + 4D channels_last + 5D channels_last_3d
    def _make_inits() -> list[torch.Tensor]:
        raw = [
            torch.randn((64, 128), device=device) * 0.05,
            torch.randn((128, 64), device=device) * 0.05,
            torch.randn((128, 64, 3, 3), device=device).contiguous(memory_format=torch.channels_last) * 0.05,
            torch.randn((64, 192, 3, 3), device=device).contiguous(memory_format=torch.channels_last) * 0.05,
            torch.randn((256, 441), device=device) * 0.05,
            torch.randn((192, 384), device=device) * 0.05,
            torch.randn((384, 192), device=device) * 0.05,
            torch.randn((256, 512), device=device) * 0.05,
            torch.randn((512, 256), device=device) * 0.05,
            torch.randn((256, 1792), device=device) * 0.05,
            torch.randn((1792, 454), device=device) * 0.05,
            torch.randn((16, 8, 3, 3, 3), device=device).contiguous(memory_format=torch.channels_last_3d) * 0.05,
        ]
        return raw

    inits = _make_inits()
    # Verify clustering collapses 10+ distinct shapes cleanly into <= 4 super-buckets
    clusters = _cluster_padded_buckets([nn.Parameter(t.clone()) for t in inits], max_padded_buckets=4)
    assert 1 <= len(clusters) <= 4
    assert sum(len(cl[3]) for cl in clusters) == len(inits)

    # Pre-generate 20 step grads (matching each tensor's memory format)
    step_grads: list[list[torch.Tensor]] = []
    for _ in range(20):
        gs = []
        for t in inits:
            g = torch.randn_like(t) * 0.03
            if t.ndim == 4 and t.is_contiguous(memory_format=torch.channels_last):
                g = g.contiguous(memory_format=torch.channels_last)
            elif t.ndim == 5 and t.is_contiguous(memory_format=torch.channels_last_3d):
                g = g.contiguous(memory_format=torch.channels_last_3d)
            gs.append(g)
        step_grads.append(gs)

    # 1b. Strict step-1 machine-precision check (cautious_wd=False eliminates discontinuous I[u*p>0] boundary flips)
    p_s1_ref = [nn.Parameter(t.clone()) for t in inits]
    p_s1_sb = [nn.Parameter(t.clone()) for t in inits]
    s1_kw = dict(
        lr=1e-2, momentum=0.95, beta2=0.95, nesterov=True, weight_decay=0.06, ns_steps=5,
        ns_mode="polar_express", scale_mode="mup_okls", mup_gamma=0.5,
        cautious_wd=False, adamc_wd=True, use_bf16_ns=False, profile_timings=False,
    )
    o_s1_ref = NorMuonOptimizer(p_s1_ref, max_padded_buckets=0, use_cudagraph=False, **s1_kw)
    o_s1_sb = NorMuonOptimizer(p_s1_sb, max_padded_buckets=4, use_cudagraph=False, **s1_kw)
    for pr, ps, g in zip(p_s1_ref, p_s1_sb, step_grads[0]):
        pr.grad = g.clone()
        ps.grad = g.clone()
    o_s1_ref.step()
    o_s1_sb.step()
    for idx, (pr, ps) in enumerate(zip(p_s1_ref, p_s1_sb)):
        e1 = float((ps.detach().contiguous() - pr.detach().contiguous()).abs().max().item())
        assert e1 <= 1e-6, f"Strict step-1 (no-CWD) err idx={idx}: {e1:.3e}"

    # 2. Test BOTH strict FP32 NS AND BF16 NS across 20 dynamic-LR steps with CWD + AdamC + CUDAGraph
    bf16_modes = (False, True) if device.type == "cuda" else (False,)
    for use_bf16 in bf16_modes:
        p_ref = [nn.Parameter(t.clone()) for t in inits]
        p_sb_eager = [nn.Parameter(t.clone()) for t in inits]
        p_sb_cg = [nn.Parameter(t.clone()) for t in inits]
        p_sb_cg_prof = [nn.Parameter(t.clone()) for t in inits]

        common_kw = dict(
            lr=1e-2,
            momentum=0.95,
            beta2=0.95,
            nesterov=True,
            weight_decay=0.06,
            ns_steps=5,
            ns_mode="polar_express",
            scale_mode="mup_okls",
            mup_gamma=0.5,
            cautious_wd=True,
            adamc_wd=True,
            use_bf16_ns=use_bf16,
        )
        opt_ref = NorMuonOptimizer(p_ref, max_padded_buckets=0, use_cudagraph=False, profile_timings=False, **common_kw)
        opt_sb_eager = NorMuonOptimizer(p_sb_eager, max_padded_buckets=4, use_cudagraph=False, profile_timings=False, **common_kw)
        opt_sb_cg = NorMuonOptimizer(p_sb_cg, max_padded_buckets=4, use_cudagraph=True, profile_timings=False, **common_kw)
        opt_sb_cg_prof = NorMuonOptimizer(p_sb_cg_prof, max_padded_buckets=4, use_cudagraph=True, profile_timings=True, **common_kw)

        # Static grad buffers for opt_sb_cg & opt_sb_cg_prof (simulates DDP gradient_as_bucket_view=True)
        static_g_cg = [torch.zeros_like(p) for p in p_sb_cg]
        static_g_prof = [torch.zeros_like(p) for p in p_sb_cg_prof]
        for p, sg in zip(p_sb_cg, static_g_cg):
            p.grad = sg
        for p, sg in zip(p_sb_cg_prof, static_g_prof):
            p.grad = sg

        for step_i in range(20):
            # Dynamic WSD-like LR schedule testing 0D GPU scalar update inside CUDAGraph replay!
            lr_scale = 0.2 + 0.8 * (1.0 - step_i / 25.0)
            for opt_x in (opt_ref, opt_sb_eager, opt_sb_cg, opt_sb_cg_prof):
                opt_x.param_groups[0]["lr"] = 1e-2 * lr_scale

            gs = step_grads[step_i]
            for pr, pe, scg, spr, g in zip(p_ref, p_sb_eager, static_g_cg, static_g_prof, gs):
                pr.grad = g.clone()
                pe.grad = g.clone()
                scg.copy_(g)
                spr.copy_(g)

            opt_ref.step()
            opt_sb_eager.step()
            opt_sb_cg.step()
            td_prof = opt_sb_cg_prof.step()
            if device.type == "cuda" and step_i == 19:
                tot_ms = td_prof["stats_ms"] + td_prof["decomp_ms"] + td_prof["apply_ms"]
                assert tot_ms > 0.0 and math.isfinite(tot_ms)

        if device.type == "cuda":
            plan_cg = opt_sb_cg._group_plans[0]
            plan_prof = opt_sb_cg_prof._group_plans[0]
            assert len(plan_cg.super_buckets) <= 4
            assert plan_cg.cg_graph is not None and plan_cg.cg_capture_count == 1
            assert plan_prof.cg_phase_graphs is not None and plan_prof.cg_capture_count == 1

        # Over 20 steps with CWD, rare ~1e-8 ULP flips at u==0 can flip I[u*p>0] on 1/500k elements;
        # check BOTH tight rel_l2 AND tight max_abs bounds across all 12 tensors!
        rel_tol = 2e-3 if use_bf16 else 2e-5
        max_tol = 1e-3 if use_bf16 else 2e-4
        for idx, (pr, pe, pcg, ppr) in enumerate(zip(p_ref, p_sb_eager, p_sb_cg, p_sb_cg_prof)):
            pr_c = pr.detach().contiguous()
            denom = float(pr_c.norm().clamp_min(1e-12).item())
            for tag, pt in (("eager", pe), ("cg", pcg), ("cg_prof", ppr)):
                diff = pt.detach().contiguous() - pr_c
                rel = float(diff.norm().item()) / denom
                mx = float(diff.abs().max().item())
                assert rel <= rel_tol and mx <= max_tol, (
                    f"BF16={use_bf16} idx={idx} {tag}: rel={rel:.3e} (<= {rel_tol}), max={mx:.3e} (<= {max_tol})"
                )
            if pr.ndim == 4 and pr.is_contiguous(memory_format=torch.channels_last):
                assert pe.is_contiguous(memory_format=torch.channels_last)
                assert pcg.is_contiguous(memory_format=torch.channels_last)
            if pr.ndim == 5 and pr.is_contiguous(memory_format=torch.channels_last_3d):
                assert pe.is_contiguous(memory_format=torch.channels_last_3d)
                assert pcg.is_contiguous(memory_format=torch.channels_last_3d)

    # Cross-mode state_dict interoperability: super-bucket -> unbucketed & unbucketed -> super-bucket
    p_a = [nn.Parameter(t.clone()) for t in inits]
    p_b = [nn.Parameter(t.clone()) for t in inits]
    opt_a = NorMuonOptimizer(p_a, lr=1e-2, weight_decay=0.05, max_padded_buckets=4, use_cudagraph=True, use_bf16_ns=False)
    for step_i in range(3):
        for p, g in zip(p_a, step_grads[step_i]):
            p.grad = g.clone()
        opt_a.step()
    for pa, pb in zip(p_a, p_b):
        pb.data.copy_(pa.data)
    opt_b = NorMuonOptimizer(p_b, lr=1e-2, weight_decay=0.05, max_padded_buckets=0, use_cudagraph=False, use_bf16_ns=False)
    opt_b.load_state_dict(opt_a.state_dict())
    for pa, pb, g in zip(p_a, p_b, step_grads[3]):
        pa.grad = g.clone()
        pb.grad = g.clone()
    opt_a.step()
    opt_b.step()
    for pa, pb in zip(p_a, p_b):
        torch.testing.assert_close(pb.detach().contiguous(), pa.detach().contiguous(), rtol=1e-5, atol=1e-5)

    # Dynamic changing grad pointers (zero thrashing), partial grad=None, & mismatched NCHW grad on NHWC param
    p_dyn = [nn.Parameter(t.clone()) for t in inits[:4]]
    opt_dyn = MuonOptimizer(p_dyn, lr=1e-2, normuon=False, nesterov=False, max_padded_buckets=2, use_cudagraph=True, use_bf16_ns=False)
    for step_i in range(4):
        for idx, p in enumerate(p_dyn):
            if step_i == 2 and idx == 1:
                p.grad = None
            elif step_i == 3 and idx == 2:
                # Deliberately mismatched NCHW grad for NHWC channels_last param -> must cleanly fall back!
                p.grad = torch.randn(p.shape, device=device) * 0.02
            else:
                p.grad = torch.randn_like(p) * 0.02
        opt_dyn.step()
    if device.type == "cuda":
        assert opt_dyn._group_plans[0].cg_capture_count == 0
    assert all(torch.isfinite(p).all() for p in p_dyn)


def test_cautious_adamw_channels_last_mixed_layout_and_fused_plain_parity() -> None:
    """Verify CautiousAdamW matches manual FP32 AdamW/C-AdamW+CWD across fused plain & mixed-layout NHWC."""
    device = _get_device()
    torch.manual_seed(42)

    p_2d = torch.randn((48, 32), device=device) * 0.2
    p_cl_match = torch.randn((32, 16, 3, 3), device=device).contiguous(memory_format=torch.channels_last) * 0.2
    p_cl_mismatch = torch.randn((24, 12, 3, 3), device=device).contiguous(memory_format=torch.channels_last) * 0.2
    p_norm_1d = torch.ones((64,), device=device) * 0.5
    p_plain_cl = torch.randn((16, 8, 3, 3), device=device).contiguous(memory_format=torch.channels_last) * 0.2

    params_caut = [nn.Parameter(p_2d.clone()), nn.Parameter(p_cl_match.clone()), nn.Parameter(p_cl_mismatch.clone())]
    params_plain = [nn.Parameter(p_norm_1d.clone()), nn.Parameter(p_plain_cl.clone())]

    opt = CautiousAdamW(
        [
            {"params": params_caut, "lr": 1e-2, "weight_decay": 0.05, "cautious": True, "cautious_wd": True, "caut_cap": 2.5},
            {"params": params_plain, "lr": 1e-2, "weight_decay": 0.02, "cautious": False, "cautious_wd": False},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    ref_w = [t.clone() for t in (p_2d, p_cl_match, p_cl_mismatch, p_norm_1d, p_plain_cl)]
    ref_m = [torch.zeros_like(t) for t in ref_w]
    ref_v = [torch.zeros_like(t) for t in ref_w]

    for step_t in range(1, 6):
        g0 = torch.randn_like(p_2d) * 0.05
        g1 = torch.randn_like(p_cl_match).contiguous(memory_format=torch.channels_last) * 0.05
        # Deliberately pass NCHW-contiguous grad to NHWC channels_last param -> must align & hit Triton!
        g2 = torch.randn(p_cl_mismatch.shape, device=device) * 0.05
        g3 = torch.randn_like(p_norm_1d) * 0.05
        g4 = torch.randn(p_plain_cl.shape, device=device) * 0.05  # NCHW grad on plain NHWC param!

        for p, g in zip(params_caut + params_plain, (g0, g1, g2, g3, g4)):
            p.grad = g.clone()
        opt.step()

        inv_bc1 = 1.0 / (1.0 - (0.9**step_t))
        inv_bc2 = 1.0 / (1.0 - (0.95**step_t))
        for idx, g in enumerate((g0, g1, g2, g3, g4)):
            ref_m[idx].mul_(0.9).add_(g, alpha=0.1)
            ref_v[idx].mul_(0.95).addcmul_(g, g, value=0.05)
            u = (ref_m[idx] * inv_bc1) / ((ref_v[idx] * inv_bc2).sqrt() + 1e-8)
            if idx < 3:
                mask = (u * g) > 0.0
                sc = mask.float().mean().clamp_min(1e-3).reciprocal().clamp_max(2.5)
                ut = torch.where(mask, u * sc, torch.zeros_like(u))
                ewd = torch.where((ut * ref_w[idx]) > 0.0, 1.0 - 1e-2 * 0.05, 1.0)
                ref_w[idx] = ref_w[idx] * ewd - 1e-2 * ut
            else:
                ref_w[idx] = ref_w[idx] * (1.0 - 1e-2 * 0.02) - 1e-2 * u

    for p, rw in zip(params_caut + params_plain, ref_w):
        torch.testing.assert_close(p.detach().contiguous(), rw.contiguous(), rtol=1e-5, atol=1e-5)
    assert params_caut[1].is_contiguous(memory_format=torch.channels_last)
    assert params_caut[2].is_contiguous(memory_format=torch.channels_last)
    assert params_plain[1].is_contiguous(memory_format=torch.channels_last)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for B300 CorrHyena-4D aux speed gate")
def test_corr4d_1792_gpu_aux_speedup_gate() -> None:
    """Benchmark & gate Gen 5 P1-B on real `corr4d_1792_l12_1to3_2d1d` (`--channels-last-2d`, 1/8 shard)."""
    from second_opt.vos.models import build_vos_model, partition_vos_model

    dev = torch.device("cuda:0")
    model = build_vos_model("corr4d_1792_l12_1to3_2d1d", hyena_backend="pytorch").to(dev)
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            mod.weight.data = mod.weight.data.contiguous(memory_format=torch.channels_last)

    all_grads = {}
    for name, p in model.named_parameters():
        g = torch.randn_like(p) * 0.01
        if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
            g = g.contiguous(memory_format=torch.channels_last)
        all_grads[name] = g
    torch.cuda.synchronize()

    def _bench(opt_name: str, lr: float, wd: float, kw: dict) -> tuple[float, float, float, int, bool]:
        part = partition_vos_model(model)
        sh = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        hyb = create_optimizer(
            opt_name,
            part,
            sh,
            lr=lr,
            aux_lr=9e-4,
            weight_decay=wd,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs=kw,
        )
        hyb.shard_optimizer = False
        aux_adam, aux_conv = hyb.aux_opt.sub_optimizers
        # Warm up 5 steps (step 1 eager -> step 2 CUDAGraph capture -> steps 3..5 replay)
        for _ in range(5):
            for n, p in model.named_parameters():
                p.grad = all_grads[n]
            hyb.step()
        torch.cuda.synchronize()
        e0, e1, e2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        t_ad, t_cv, t_mat = [], [], []
        for _ in range(25):
            for n, p in model.named_parameters():
                p.grad = all_grads[n]
            td = hyb.step()
            t_mat.append(float(td["stats_ms"]) + float(td["decomp_ms"]) + float(td["apply_ms"]))
            e0.record()
            aux_adam.step()
            e1.record()
            aux_conv.step()
            e2.record()
            torch.cuda.synchronize()
            t_ad.append(float(e0.elapsed_time(e1)))
            t_cv.append(float(e1.elapsed_time(e2)))
        plan = aux_conv._group_plans[0]
        n_bkt = len(plan.super_buckets) if plan.super_buckets else len(plan.canonical_buckets)
        has_cg = plan.cg_graph is not None
        hyb.close()
        del hyb, part, sh
        gc.collect()
        torch.cuda.empty_cache()
        return sum(t_mat) / 25, sum(t_ad) / 25, sum(t_cv) / 25, n_bkt, has_cg

    mat_unb, ad_unb, cv_unb, nb_unb, cg_unb = _bench(
        "normuon_v25",
        1.35e-3,
        0.05,
        {
            "aux_conv_normuon": True,
            "ns_mode": "polar_express",
            "aux_conv_max_padded_buckets": 0,
            "aux_conv_use_cudagraph": False,
        },
    )
    mat_sb, ad_sb, cv_sb, nb_sb, cg_sb = _bench(
        "normuon_v25",
        1.35e-3,
        0.05,
        {"aux_conv_normuon": True, "ns_mode": "polar_express"},
    )
    mat_hb, ad_hb, cv_hb, nb_hb, cg_hb = _bench(
        "hyb_norokls_normuon_v2",
        0.028,
        0.018,
        {"aux_conv_normuon": True, "mlp_ns_mode": "polar_express"},
    )

    print(
        f"\n[CorrHyena-4D 1792x12 Aux Speedup Gate ({torch.cuda.get_device_name(0)})]\n"
        f"  Unbucketed normuon_v25 ({nb_unb:2d} bkts, cg={cg_unb}) : mat={mat_unb:.2f} | aux={ad_unb + cv_unb:.2f} ms (adam={ad_unb:.2f}, conv={cv_unb:.2f})\n"
        f"  SuperBkt+CG normuon_v25 ({nb_sb:2d} bkts, cg={cg_sb})  : mat={mat_sb:.2f} | aux={ad_sb + cv_sb:.2f} ms (adam={ad_sb:.2f}, conv={cv_sb:.2f})\n"
        f"  SuperBkt+CG hyb_v2      ({nb_hb:2d} bkts, cg={cg_hb})  : mat={mat_hb:.2f} | aux={ad_hb + cv_hb:.2f} ms (adam={ad_hb:.2f}, conv={cv_hb:.2f})"
    )

    assert nb_unb == 16 and not cg_unb
    assert nb_sb <= 4 and cg_sb is True
    assert nb_hb <= 4 and cg_hb is True
    assert (ad_sb + cv_sb) <= 1.6, f"Expected aux_ms <= 1.6 ms, got {ad_sb + cv_sb:.2f} ms"
    assert (ad_hb + cv_hb) <= 1.6, f"Expected hyb_v2 aux_ms <= 1.6 ms, got {ad_hb + cv_hb:.2f} ms"
    assert cv_sb < 0.25 * cv_unb, f"Expected >4x aux_conv speedup: {cv_unb:.2f} -> {cv_sb:.2f} ms"
