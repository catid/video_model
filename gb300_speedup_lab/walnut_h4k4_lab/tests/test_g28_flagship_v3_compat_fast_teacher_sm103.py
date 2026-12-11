"""CPU + GB300 (`sm_103a`) verification suite for Wave `G28-A1` (`v5`):
`Flagship v3` Compatibility Drop-In (`U-FV3-1..4`, `Seam A1..A6`) + `G28FastFlagshipV3Teacher`.

Covers 100% of `#3122`, `#3129`, `#3133`, `#3134`, `#3154`, `#3163` (`g28a1_v2_astra.md`),
`#3172`, `#3178` (`g28a1_v3_astra.md`), and `#3190` (`g28a1_v4_astra.md`) `[P0]`/`[P1]`/`[P2]`/`[P3]`
regression gates across pure-CPU (`CUDA_VISIBLE_DEVICES=""`), `walnut_fv3_src`, and `b300_400m_scratch/src`.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import inspect
import os
from pathlib import Path
import pickle
import subprocess
import tempfile
import threading
import types
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g28_flagship_v3_compat_fast_teacher_sm103 as g28a
from gb300_speedup_lab.walnut_h4k4_lab.g13_walnut_fast_stack_v1 import (
    fingerprint_diff,
    patch_surface_fingerprint,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FV3_CACHE_ROOT = Path("/home/catid/gb300_runs/alf_128m/cache/walnut_fv3_src")


def _has_sm103_gpu() -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return False
    return torch.cuda.get_device_capability(0) == (10, 3)


def _is_fv3_second_opt() -> bool:
    from second_opt.vos.attention_3d import FlashAttention3D

    return "use_v_rmsnorm" in inspect.signature(FlashAttention3D.__init__).parameters


def _cos_f64(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    denom = (af.norm() * bf.norm()).clamp_min(1e-30)
    return float((torch.dot(af, bf) / denom).item())


def _build_compact_fv3_model(
    *,
    causal: bool = False,
    fp8: bool = True,
    mem_corrupt_prob: float = 0.0,
    mfbank_causal_best: bool = True,
    hyena_backend: str | None = None,
) -> nn.Module:
    from second_opt.vos.models import VOSModelConfig, build_vos_model

    sig = inspect.signature(VOSModelConfig.__init__).parameters
    eff_hb = hyena_backend if hyena_backend is not None else ("triton" if torch.cuda.is_available() else "pytorch")
    kw: dict[str, object] = dict(
        d_model=256,
        n_heads=2,
        n_kv_heads=2,
        d_ff=512,
        n_layers=4,
        layer_pattern="GHAA" if not causal else "HAHA",
        fpn_dim=64,
        fpn_s4_dim=32,
        corr_dim=32,
        use_fp8=fp8,
        fp8_recipe="mxfp8",
        use_fp8_sdpa=fp8 and (not causal),
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_min_hw=8,
        gmoe_layer_indices=(1, 3),
        gmoe_groups=2,
        gmoe_experts_per_group=16,
        gmoe_top_k=2,
        gmoe_expert_ffn=128,
        gmoe_shared_ffn=256,
        gmoe_score="sigmoid",
        gmoe_norm_topk=True,
        use_multiframe_bank=True,
        use_iter_corr_2pass=True,
        hyena_spatial_temporal_mode="2d_plus_1d_causal" if causal else "2d_plus_1d_bidir",
        hyena_short_conv_mode="separable",
        hyena_film_mode="none",
        causal_temporal=causal,
        use_v_rmsnorm=True,
        gmoe_stabilize_v2=True,
        gmoe_yg_softcap_c=8.0,
        gmoe_per_group_norm=True,
        gmoe_router_logit_scale=1.15,
        gmoe_router_logit_softcap=3.5,
        scale_norm_dustbin=True,
        s4_occ_scale_norm=True,
        use_s4_occ_iou_head=True,
        vis_pre_head=True,
        vis_pre_into_mfbank=True,
        mfbank_causal_best=bool(mfbank_causal_best),
        mfbank_inward_logit_scale=True,
        use_ptr_dist_bank=True,
        ptr_dist_k_fg=2,
        ptr_dist_k_neg=2,
        mem_corrupt_prob=float(mem_corrupt_prob),
        mem_corrupt_noise_std=1.0,
        mem_corrupt_fp_blob_prob=0.25,
    )
    filtered = {k: v for k, v in kw.items() if k in sig}
    m = build_vos_model(
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8",
        hyena_backend=eff_hb,
        grad_checkpoint=False,
        **filtered,
    )
    if fp8:
        from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
        from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import _convert_gmoe_shared_to_mxfp8

        fp8_cfg = FP8Config(recipe="mxfp8", min_m=256, min_dim=128, grad_dtype="e4m3fn", fp8_eval=False)
        convert_vos_trunk_to_fp8(m, fp8_cfg)
        _convert_gmoe_shared_to_mxfp8(m, fp8_cfg)
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(202607)
        for name, p in m.named_parameters():
            if "s4_occ_iou_head.fc2.weight" in name or "vis_pre_head" in name:
                if p.abs().max().item() == 0.0:
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.dtype) * 0.03)
        for name, b in m.named_buffers():
            if name.endswith("route_bias"):
                b.copy_(torch.randn(b.shape, generator=gen, dtype=torch.float32).to(b.dtype) * 0.08)
    return m


# =============================================================================
# 1. CPU Scope, Hygiene, Analytical Numerics, Companion Interop, & Lifecycle
# =============================================================================


def test_scope_and_hygiene_invariants() -> None:
    shas = g28a.files_sha256(REPO_ROOT)
    assert set(shas.keys()) == set(g28a.TOUCHED)

    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "--", "b300_400m_scratch", "hyena_attn_128m"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "", f"Forbidden modifications: {proc.stdout}"

    lab_pycs = list((REPO_ROOT / "gb300_speedup_lab" / "walnut_h4k4_lab").rglob("*.pyc"))
    assert lab_pycs == [], f"Unexpected .pyc files in walnut_h4k4_lab: {lab_pycs}"

    assert inspect.signature(g28a.install_g28a_flagship_v3_compat).parameters["fp8_sdpa_eval"].default is False
    assert inspect.signature(g28a.G28FastFlagshipV3Teacher.__init__).parameters["fp8_sdpa_eval"].default is False
    assert inspect.signature(g28a.build_g28_fast_fv3_teacher).parameters["fp8_sdpa_eval"].default is False

    doc = g28a.install_g28a_flagship_v3_compat.__doc__ or ""
    for required_shim in ("_get_block_causal_mask", "_gdn2_core_", "_apply_v_rmsnorm", "build_walnut_h4k4_gen20d_criterion"):
        assert required_shim in doc, f"Missing global shim documentation for {required_shim}"


def test_cpu_v_rmsnorm_and_yg_softcap_numerics_higher_order_and_meta_validation() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(20261211)
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        x = torch.randn((2, 5, 3, 64), dtype=dt, requires_grad=True)
        y1 = g28a.g28a_v_rmsnorm(x, eps=1e-5)
        assert y1.shape == x.shape and y1.dtype == dt and y1.is_contiguous()
        assert y1.data_ptr() != x.data_ptr()

        # Verify exact upstream `v.float()` parity even on float64 (`#3133` P2)
        xf32 = x.detach().float()
        y1_up = (xf32 * torch.rsqrt(xf32.square().mean(dim=-1, keepdim=True) + 1e-5)).to(dt)
        assert torch.equal(y1.detach(), y1_up)

        y2 = g28a.g28a_yg_softcap(x, softcap_c=4.0)
        assert y2.shape == x.shape and y2.dtype == dt and y2.is_contiguous()
        assert y2.data_ptr() != x.data_ptr()

        # Zero-sized, `c <= 0`, and `c = NaN` softcap skip (`#3133` P2)
        x0 = torch.empty((2, 0, 3, 64), dtype=dt, requires_grad=True)
        assert g28a.g28a_v_rmsnorm(x0, eps=1e-5).shape == x0.shape
        assert g28a.g28a_yg_softcap(x0, softcap_c=4.0).shape == x0.shape
        y_nan_c = g28a.g28a_yg_softcap(x.detach(), softcap_c=float("nan"))
        assert torch.equal(y_nan_c, x.detach()) and torch.isfinite(y_nan_c).all()
        y_neg_c = g28a.g28a_yg_softcap(x.detach(), softcap_c=-2.0)
        assert torch.equal(y_neg_c, x.detach()) and y_neg_c.data_ptr() != x.data_ptr()

    # Exact `#3133` P2 repro: CPU BF16 softcap backward at seed=13, shape=[16, 64], c=3.0 (0/1024 mismatches!)
    torch.manual_seed(13)
    xb = torch.randn((16, 64), dtype=torch.bfloat16, requires_grad=True)
    xb_ref = xb.detach().clone().requires_grad_(True)
    dyb = torch.randn((16, 64), dtype=torch.bfloat16)
    yb = g28a.g28a_yg_softcap(xb, 3.0)
    yb_ref = xb_ref * torch.rsqrt(1.0 + xb_ref.float().pow(2).mean(dim=-1, keepdim=True) / 9.0).to(torch.bfloat16)
    assert torch.equal(yb, yb_ref)
    (dxb,) = torch.autograd.grad(yb, xb, dyb)
    (dxb_ref,) = torch.autograd.grad(yb_ref, xb_ref, dyb)
    assert torch.equal(dxb, dxb_ref), f"BF16 softcap bwd mismatches: {(dxb != dxb_ref).sum().item()}"

    # Transposed FakeTensor vs eager layout/stride contract (`#3133` P1-5 item 4)
    xt = torch.randn((3, 5), dtype=torch.float32).t()  # shape (5, 3), strides (1, 5)
    yt_real, rstd_real = g28a.g28_v_rmsnorm_fwd_op(xt, 1e-6, True)
    st_real, sc_real = g28a.g28_yg_softcap_fwd_op(xt, 3.0, True)
    with FakeTensorMode() as fmode:
        xt_f = fmode.from_tensor(xt)
        yt_f, rstd_f = g28a.g28_v_rmsnorm_fwd_op(xt_f, 1e-6, True)
        st_f, sc_f = g28a.g28_yg_softcap_fwd_op(xt_f, 3.0, True)
        assert yt_real.stride() == yt_f.stride() == (3, 1)
        assert st_real.stride() == st_f.stride() == (3, 1)
        assert rstd_real.shape == rstd_f.shape and sc_real.shape == sc_f.shape
        # Scalar inputs must raise identically in FakeTensor and real ops
        with pytest.raises(ValueError, match="ndim >= 1"):
            g28a.g28_v_rmsnorm_fwd_op(fmode.from_tensor(torch.tensor(1.0)), 1e-6, False)
        with pytest.raises(ValueError, match="ndim >= 1"):
            g28a.g28_yg_softcap_fwd_op(fmode.from_tensor(torch.tensor(1.0)), 3.0, False)

    # `dy` shape / `rstd` mismatch rejection (`#3133` P1-5 item 1) in both real & FakeTensor modes!
    v_ok = torch.randn((2, 128), dtype=torch.float32)
    dy_bad = torch.randn((1, 128), dtype=torch.float32)
    rstd_ok = torch.ones((2,), dtype=torch.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        g28a.g28_v_rmsnorm_bwd_op(dy_bad, v_ok, rstd_ok, 1e-6)
    with pytest.raises(ValueError, match="shape mismatch"):
        g28a.g28_yg_softcap_bwd_op(dy_bad, v_ok, rstd_ok, 3.0)
    with FakeTensorMode() as fmode:
        with pytest.raises(ValueError, match="shape mismatch"):
            g28a.g28_v_rmsnorm_bwd_op(fmode.from_tensor(dy_bad), fmode.from_tensor(v_ok), fmode.from_tensor(rstd_ok), 1e-6)
        with pytest.raises(ValueError, match="shape mismatch"):
            g28a.g28_yg_softcap_bwd_op(fmode.from_tensor(dy_bad), fmode.from_tensor(v_ok), fmode.from_tensor(rstd_ok), 3.0)

    # Non-differentiable auxiliary outputs + higher-order `create_graph=True` 2nd derivative (`#3133` P1-5 item 3)
    xh = torch.randn((4, 16), dtype=torch.float32, requires_grad=True)
    yh, rstd_h = g28a.g28_v_rmsnorm_fwd_op(xh, 1e-5, True)
    sh, sc_h = g28a.g28_yg_softcap_fwd_op(xh, 3.5, True)
    assert rstd_h.requires_grad is False and sc_h.requires_grad is False
    (g1_v,) = torch.autograd.grad(yh.square().sum(), xh, create_graph=True)
    (g2_v,) = torch.autograd.grad(g1_v.square().sum(), xh)
    (g1_s,) = torch.autograd.grad(sh.square().sum(), xh, create_graph=True)
    (g2_s,) = torch.autograd.grad(g1_s.square().sum(), xh)
    assert torch.isfinite(g2_v).all() and g2_v.abs().sum() > 0
    assert torch.isfinite(g2_s).all() and g2_s.abs().sum() > 0

    # Special tensor views (`ZeroTensor` preserving `requires_grad`, `_neg_view`, & singleton-row `Fn=1` stride match!)
    xz = torch._efficientzerotensor((3, 16), dtype=torch.float32).requires_grad_(True)
    xn = torch.neg(torch.randn((3, 16), dtype=torch.float32))
    yz = g28a.g28a_v_rmsnorm(xz, 1e-4)
    assert yz.requires_grad is True
    (gz,) = torch.autograd.grad(yz.sum(), xz)
    assert torch.isfinite(gz).all()
    assert torch.isfinite(g28a.g28a_yg_softcap(xn, 4.0)).all()
    xs1 = torch.randn((1, 10), dtype=torch.float32)[:, :8]  # shape (1, 8), stride (10, 1)
    ys1, _ = g28a.g28_v_rmsnorm_fwd_op(xs1, 1e-6, False)
    ss1, _ = g28a.g28_yg_softcap_fwd_op(xs1, -1.0, False)
    assert ys1.stride() == (8, 1) and ss1.stride() == (8, 1)


def test_cpu_seam_a5_loss_factory_positional_keyword_and_vosloss_v2() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as ALF

    with g28a.install_g28a_flagship_v3_compat():
        c_pos = ALF.build_walnut_h4k4_gen20d_criterion("cpu")
        c_kw = ALF.build_walnut_h4k4_gen20d_criterion(device="cpu")
        c_g28 = g28a.build_g28a_gen20d_criterion("cpu")
        for c in (c_pos, c_kw, c_g28):
            base = getattr(c, "base", c)
            assert getattr(base, "loss_version", None) == "v2", f"Expected locked R6* VOSLoss(v2), got {getattr(base, 'loss_version', None)}"

        # Execute forward + backward with `ignore_pixel_mask` when supported by active `second_opt`
        pred = torch.randn(2, 2, 1, 32, 32, requires_grad=True)
        gt = (torch.rand(2, 2, 1, 32, 32) > 0.5).float()
        ign = (torch.rand(2, 2, 1, 32, 32) > 0.85).float()
        kw_call = {"ignore_pixel_mask": ign} if g28a._callable_accepts_kwarg(c_pos.forward, "ignore_pixel_mask") else {}
        loss, _ = c_pos(pred, gt, return_metrics=False, **kw_call)
        loss.backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_cpu_seam_a1_fused_prep_asymkv_v_rmsnorm_once_and_odd_spatial_mask() -> None:
    if not _is_fv3_second_opt():
        pytest.skip("use_v_rmsnorm is specific to Flagship v3 (walnut_fv3_src)")

    from second_opt.vos.attention_3d import FlashAttention3D
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import FusedPrepFlashAttention3D

    # Exact `#3133` P1-2 repro: `FusedPrepFlashAttention3D(use_v_rmsnorm=True)` with `V = 3.0`, `return_kv=True`
    fa_stock = FlashAttention3D(
        d_model=64, n_heads=2, n_kv_heads=2, head_dim=32, use_3d_rope=False, qk_norm=False, use_v_rmsnorm=True
    ).eval()
    fa_fprep = FusedPrepFlashAttention3D(
        d_model=64, n_heads=2, n_kv_heads=2, head_dim=32, use_3d_rope=False, qk_norm=False, use_v_rmsnorm=True
    ).eval()
    fa_fprep.load_state_dict(fa_stock.state_dict())

    q = torch.randn(1, 8, 2, 32)
    k = torch.randn(1, 8, 2, 32)
    v = torch.full((1, 8, 2, 32), 3.0)
    v0 = torch.full((1, 8, 2, 32), 0.5)

    with torch.no_grad():
        out_ref, (_kr, vr_ref) = fa_stock._forward_from_qkv(
            q_flat=q, k_flat=k, v_flat=v, B=1, L=8, thw=(2, 2, 2), is_5d=False, return_kv=True
        )
        out_ref_v0, (_, vr_ref_v0) = fa_stock._forward_from_qkv(
            q_flat=q, k_flat=k, v_flat=v, B=1, L=8, thw=(2, 2, 2), is_5d=False, return_kv=True, v0_resid=v0, v_resid_lambda=0.0
        )

    with g28a.install_g28a_flagship_v3_compat(fa_fprep), torch.no_grad():
        # Must accept native `q_flat`, `k_flat`, `v_flat` keyword names AND normalize `V=3.0` -> `1.0` before `v0_resid`!
        out_fp, (_kf, vr_fp) = fa_fprep._forward_from_qkv(
            q_flat=q, k_flat=k, v_flat=v, B=1, L=8, thw=(2, 2, 2), is_5d=False, return_kv=True
        )
        out_fp_v0, (_, vr_fp_v0) = fa_fprep._forward_from_qkv(
            q_flat=q, k_flat=k, v_flat=v, B=1, L=8, thw=(2, 2, 2), is_5d=False, return_kv=True, v0_resid=v0, v_resid_lambda=0.0
        )
        assert abs(float(vr_fp.mean().item()) - 1.0) < 1e-5, f"Expected normalized V mean ~1.0, got {vr_fp.mean().item()}"
        assert torch.allclose(out_fp, out_ref, atol=1e-5)
        assert torch.allclose(vr_fp_v0, vr_ref_v0, atol=1e-5)
        assert torch.allclose(out_fp_v0, out_ref_v0, atol=1e-5)

        # `#3133` P1-10 odd-sized spatial pooled causal-mask reconciliation (`H=W=25, stride=2`: floor `144` vs ceil `169`)
        T_o, H_o, W_o, R_o = 3, 25, 25, 2
        HW_o = H_o * W_o  # 625
        L_q_o = R_o + T_o * HW_o  # 1877
        L_kv_ceil = R_o + HW_o + (T_o - 1) * 169  # 965 (ceil(25/2)^2 = 169)
        wrong_floor_mask = g28a._build_ufv3_1_asym_causal_mask(T_o, HW_o, 144, R_o, torch.device("cpu"))
        assert wrong_floor_mask.shape[-1] == R_o + HW_o + (T_o - 1) * 144  # 915 != 965
        q_o = torch.randn(1, L_q_o, 2, 32)
        k_o = torch.randn(1, L_kv_ceil, 2, 32)
        v_o = torch.randn(1, L_kv_ceil, 2, 32)
        out_odd = fa_fprep._forward_from_qkv(
            q_o, k_o, v_o, B=1, L=L_q_o, thw=(T_o, H_o, W_o), is_5d=False, attn_mask=wrong_floor_mask, n_prefix_tokens=R_o
        )
        assert out_odd.shape == (1, L_q_o, 64)


def test_cpu_u_fv3_1_block_causal_mask_t1_and_real_g28a2_interop() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as g28a2

    m = _build_compact_fv3_model(causal=True, fp8=False)
    a_blks = [b for b in m.blocks if getattr(b, "kind", "") == "A" and hasattr(b, "_get_block_causal_mask")]
    assert len(a_blks) >= 1
    blk = a_blks[0]
    fp_pre = patch_surface_fingerprint(m)

    with g28a.install_g28a_flagship_v3_compat(m):
        # 1. `T=1, HW=4, khw=2, R=1` single-frame asymmetric contract -> `(1, 1, 5, 5)` (`#3133` P2)
        m_t1 = blk._get_block_causal_mask(1, 4, torch.device("cpu"), n_prefix_tokens=1, kv_hw=2)
        assert tuple(m_t1.shape) == (1, 1, 5, 5) and bool(m_t1.all())

        # 2. `T=6, HW=64, khw=16, R=4` multi-frame staircase visibility
        T, HW, khw, R = 6, 64, 16, 4
        with torch.inference_mode():
            mask = blk._get_block_causal_mask(T, HW, torch.device("cpu"), n_prefix_tokens=R, kv_hw=khw)
        expected_lkv = R + HW + (T - 1) * khw
        assert tuple(mask.shape) == (1, 1, R + T * HW, expected_lkv)
        assert mask.dtype == torch.bool and (not mask.is_inference())
        m2d = mask[0, 0]
        assert bool(m2d[: R + HW, : R + HW].all()) and (not bool(m2d[: R + HW, R + HW :].any()))
        for t_idx in range(1, T):
            q0, q1 = R + t_idx * HW, R + (t_idx + 1) * HW
            vis_end = R + HW + t_idx * khw
            assert bool(m2d[q0:q1, :vis_end].all())
            if vis_end < expected_lkv:
                assert not bool(m2d[q0:q1, vis_end:].any())

    # 3. Real `G28-A1 <-> G28-A2` install/uninstall interop across ALL 4 sequences!
    for install_a1_first in (True, False):
        for un_a1_first in (True, False):
            if install_a1_first:
                h1 = g28a.install_g28a_flagship_v3_compat(m)
                h2 = g28a2.install_g28a2_causal(m)
            else:
                h2 = g28a2.install_g28a2_causal(m)
                h1 = g28a.install_g28a_flagship_v3_compat(m)
            # Both active -> `G28-A2`'s `StaircaseMask` descriptor `(1, 1, 13, 9)` wins!
            desc = blk._get_block_causal_mask(3, 4, torch.device("cpu"), n_prefix_tokens=1, kv_hw=2)
            assert isinstance(desc, g28a2.StaircaseMask) and desc.shape == (1, 1, 13, 9)
            if un_a1_first:
                h1.uninstall()
                desc_after = blk._get_block_causal_mask(3, 4, torch.device("cpu"), n_prefix_tokens=1, kv_hw=2)
                assert isinstance(desc_after, g28a2.StaircaseMask) and desc_after.shape == (1, 1, 13, 9)
                h2.uninstall()
            else:
                h2.uninstall()
                dense_after = blk._get_block_causal_mask(3, 4, torch.device("cpu"), n_prefix_tokens=1, kv_hw=2)
                assert isinstance(dense_after, torch.Tensor) and tuple(dense_after.shape) == (1, 1, 13, 9)
                h1.uninstall()

            fdiff = fingerprint_diff(fp_pre, patch_surface_fingerprint(m), common_only=False)
            assert [c for c in fdiff["changed"] if not c.endswith(":_GEN_SEQ")] == []
            assert fdiff["added"] == [] and fdiff["removed"] == []


def test_cpu_u_fv3_2_3_mfbank_initial_prob0_overlapping_roots_compile_0rng_and_double() -> None:
    if not _is_fv3_second_opt():
        pytest.skip("mem_corrupt_prob is specific to Flagship v3 (walnut_fv3_src)")

    from second_opt.vos import models as _vm

    # 1. `SelfBootstrappedMultiFrameBank(mem_corrupt_prob=0.0, causal_best=False)` leave-one-out routing preservation (`#3133` P1-4)
    mfb = _vm.SelfBootstrappedMultiFrameBank(32, c_mf=16, causal_best=False, mem_corrupt_prob=0.0).train()
    torch.manual_seed(5150)
    xm = torch.randn(1, 3, 4, 4, 32)
    phi = torch.randn(1, 3, 4, 4, 16)
    pm = (torch.rand(1, 1, 16, 16) > 0.5).float()
    with torch.no_grad():
        ref_mfb_out = mfb(xm, phi, pm)
    with g28a.install_g28a_flagship_v3_compat(mfb):
        assert mfb._mem_corrupt_enabled is False, "Initial prob=0 with causal_best=False must preserve _mem_corrupt_enabled=False!"
        with torch.no_grad():
            our_mfb_out = mfb(xm, phi, pm)
        for k_out, v_ref_o in ref_mfb_out.items():
            if isinstance(v_ref_o, torch.Tensor):
                assert torch.equal(v_ref_o, our_mfb_out[k_out]), f"MFBank routing changed at initial prob=0 on key {k_out}!"
        # Also verify `_corrupt_mfbank_memory` `keep_prev` dtype == `torch.float32` (`#3133` P2)
        gyx = mfb._get_ptr_grid_yx(4, 4, torch.device("cpu"))
        res_clean = _vm._corrupt_mfbank_memory(
            torch.randn(1, 3, 4, 4),
            torch.rand(1, 4, 4),
            torch.rand(1, 4, 4),
            torch.rand(1, 3),
            torch.zeros((1, 3), dtype=torch.long),
            torch.zeros((1, 3), dtype=torch.long),
            mfb._buffers["_mem_corrupt_prob_buf"],
            grid_yx=gyx,
            return_keep_prev=True,
        )
        assert res_clean[-1].dtype == torch.float32

    # 2. Overlapping roots (`install(parent)` + `install(parent.decoder.iter_corr)` -> remove parent first!) (`#3133` P1-6)
    m_ov = _build_compact_fv3_model(causal=False, fp8=False, mem_corrupt_prob=0.0)
    ic2 = m_ov.decoder.iter_corr
    fp_ov_pre = patch_surface_fingerprint(m_ov)
    hp = g28a.install_g28a_flagship_v3_compat(m_ov)
    hc = g28a.install_g28a_flagship_v3_compat(ic2)
    ic2.set_mem_corrupt_prob(0.30)
    hp.uninstall()
    # Child `ic2` still has an active lease -> buffer & enabled state MUST stay intact!
    assert "_mem_corrupt_prob_buf" in ic2._buffers
    assert ic2._mem_corrupt_enabled is True
    assert abs(float(ic2._buffers["_mem_corrupt_prob_buf"].item()) - 0.30) < 1e-6
    hc.uninstall()
    assert "_mem_corrupt_prob_buf" not in ic2._buffers
    assert "_mem_corrupt_prob_buf" not in ic2._non_persistent_buffers_set
    assert ic2._mem_corrupt_enabled is False
    assert fingerprint_diff(fp_ov_pre, patch_surface_fingerprint(m_ov), common_only=False) == {
        "changed": [],
        "added": [],
        "removed": [],
    }

    # 3. `.double()` buffer replacement + inference-mode pre-existing buffer safety (`#3133` P1-6)
    ic2_d = _vm.DecoderIterCorr2Pass(16, c_corr=16, radius=1, mem_corrupt_prob=0.25)
    orig_b = ic2_d._buffers["_mem_corrupt_prob_buf"]
    with g28a.install_g28a_flagship_v3_compat(ic2_d):
        ic2_d.double()
        ic2_d.float()
    assert ic2_d._buffers.get("_mem_corrupt_prob_buf") is orig_b
    assert abs(float(orig_b.item()) - 0.25) < 1e-6

    with torch.inference_mode():
        ic2_inf = _vm.DecoderIterCorr2Pass(16, c_corr=16, radius=1, mem_corrupt_prob=0.20)
    assert ic2_inf._buffers["_mem_corrupt_prob_buf"].is_inference()
    with g28a.install_g28a_flagship_v3_compat(ic2_inf):
        ic2_inf.set_mem_corrupt_prob(0.40)
        assert abs(float(ic2_inf._buffers["_mem_corrupt_prob_buf"].item()) - 0.40) < 1e-6
    assert ic2_inf._buffers["_mem_corrupt_prob_buf"].is_inference()

    # 4. Compiled `torch.compile(ic2, fullgraph=True)` `0 -> 0.35 -> 0`: 1 graph + 0 RNG advance at `prob == 0`!
    torch._dynamo.reset()
    ic2_c_mod = _vm.DecoderIterCorr2Pass(16, c_corr=16, radius=1, mem_corrupt_prob=0.0).train()
    with g28a.install_g28a_flagship_v3_compat(ic2_c_mod):
        compiles: list[int] = []

        def _counting_backend(gm: torch.fx.GraphModule, _ex: object):
            compiles.append(1)
            return gm.forward

        ic2_comp = torch.compile(ic2_c_mod, fullgraph=True, backend=_counting_backend)
        f4_in = torch.randn(4, 16, 8, 8, requires_grad=True)
        pm_in = (torch.rand(2, 1, 8, 8) > 0.5).float()
        occ_in = torch.randn(2, 2, 1, requires_grad=True)

        r0 = torch.get_rng_state()
        y0, l0, u0 = ic2_comp(f4_in, pm_in, occ_in, B=2, T=2)
        r1 = torch.get_rng_state()
        assert torch.equal(r0, r1), "Compiled IC2 consumed RNG at prob == 0.0!"
        (y0.sum() + l0.sum() + u0.sum()).backward()

        ic2_c_mod.set_mem_corrupt_prob(0.35)
        r2 = torch.get_rng_state()
        y1, l1, u1 = ic2_comp(f4_in.detach().requires_grad_(True), pm_in, occ_in.detach().requires_grad_(True), B=2, T=2)
        r3 = torch.get_rng_state()
        assert not torch.equal(r2, r3), "Compiled IC2 failed to consume RNG at prob == 0.35!"
        (y1.sum() + l1.sum() + u1.sum()).backward()

        ic2_c_mod.set_mem_corrupt_prob(0.0)
        r4 = torch.get_rng_state()
        y2, l2, u2 = ic2_comp(f4_in.detach().requires_grad_(True), pm_in, occ_in.detach().requires_grad_(True), B=2, T=2)
        r5 = torch.get_rng_state()
        assert torch.equal(r4, r5), "Compiled IC2 consumed RNG after returning to prob == 0.0!"
        (y2.sum() + l2.sum() + u2.sum()).backward()
        assert len(compiles) == 1, f"Expected 1 fullgraph compile across 0 -> 0.35 -> 0, got {len(compiles)}"

        # Also verify `B=1` `channels_last` singleton-channel stride `(T*H*W, H*W, 1, W, 1)` under `torch.compile`!
        f4_cl = torch.randn(4, 16, 8, 8).to(memory_format=torch.channels_last).requires_grad_(True)
        pm_b1 = (torch.rand(1, 1, 8, 8) > 0.5).float()
        occ_b1 = torch.randn(1, 4, 1, requires_grad=True)
        ic2_cl_comp = torch.compile(ic2_c_mod, fullgraph=True, backend=_counting_backend)
        y_cl, l_cl, u_cl = ic2_cl_comp(f4_cl, pm_b1, occ_b1, B=1, T=4)
        (y_cl.sum() + l_cl.sum() + u_cl.sum()).backward()
    torch._dynamo.reset()


def test_cpu_u_fv3_4_gdn2_eff_init_positional_and_keyword_no_aliasing() -> None:
    from second_opt.vos import gdn2

    if not hasattr(gdn2, "_gdn2_core_w6_fwd_op"):
        pytest.skip("_gdn2_core_w6_fwd_op not present in this second_opt revision")

    B, T, N, R, H, D = 1, 2, 4, 0, 2, 128
    L = R + T * N
    q = torch.randn(B, L, H, D)
    k = torch.randn(B, L, H, D)
    v = torch.randn(B, L, H, D)
    spi = torch.rand(B, T, N, H) * 0.5 + 0.1
    a_t = torch.rand(B, T, H, D) * 0.9
    sb_t = torch.randn(B, T, H, D) * 0.1
    w_t = torch.randn(B, T, H, D) * 0.1
    onw = torch.ones(D)
    d_skip = torch.ones(H)
    cos = torch.ones(T * N, D // 2)
    sin = torch.zeros(T * N, D // 2)
    init_state = torch.randn(B, H, D, D, dtype=torch.float32).contiguous()

    orig_w6 = gdn2._gdn2_core_w6_fwd_impl

    def _cpu_stub_w6(
        q_a, _k_a, _v_a, _spi, _at, _sbt, _wt, _onw, _ds, _c, _s, init_state,
        has_init, r_v, t_v, n_v, _nfh, _ur, _eps,
    ):
        dt = q_a.dtype
        eff_init = init_state.float().contiguous() if (has_init and r_v == 0) else torch.empty((1,), dtype=torch.float32)
        return (
            torch.zeros_like(q_a),
            torch.zeros((B, H, D, D), dtype=torch.float32),
            torch.zeros((B * t_v * n_v, H), dtype=torch.float32),
            torch.zeros((B * t_v * n_v, H), dtype=torch.float32),
            torch.zeros((B, t_v, H, D, D), dtype=dt),
            torch.zeros((B, t_v, H, D, D), dtype=dt),
            torch.zeros((B, t_v, H, D, D), dtype=dt),
            torch.zeros((B * t_v * n_v, H), dtype=torch.float32),
            eff_init,
        )

    gdn2._gdn2_core_w6_fwd_impl = _cpu_stub_w6
    try:
        with pytest.raises(RuntimeError, match="must not also be an input"):
            _ = gdn2._gdn2_core_w6_fwd_op(
                q, k, v, spi, a_t, sb_t, w_t, onw, d_skip, cos, sin, init_state,
                True, R, T, N, H, True, 1e-6,
            )

        g28a.reset_g28a_stats()
        with g28a.install_g28a_flagship_v3_compat():
            outs_pos = gdn2._gdn2_core_w6_fwd_op(
                q, k, v, spi, a_t, sb_t, w_t, onw, d_skip, cos, sin, init_state,
                True, R, T, N, H, True, 1e-6,
            )
            assert outs_pos[8].untyped_storage().data_ptr() != init_state.untyped_storage().data_ptr()
            assert torch.equal(outs_pos[8], init_state)

            # Direct impl call passing `init_state` by keyword (`#3133` P2)
            outs_kw = gdn2._gdn2_core_w6_fwd_impl(
                q, k, v, spi, a_t, sb_t, w_t, onw, d_skip, cos, sin,
                init_state=init_state, has_init=True, r_v=R, t_v=T, n_v=N, _nfh=H, _ur=True, _eps=1e-6,
            )
            assert outs_kw[8].untyped_storage().data_ptr() != init_state.untyped_storage().data_ptr()
            assert g28a.get_g28a_stats()["gdn2_eff_init_cloned"] >= 2
    finally:
        gdn2._gdn2_core_w6_fwd_impl = orig_w6
    assert gdn2._gdn2_core_w6_fwd_impl is orig_w6


def test_cpu_p0_cadamw_packed_expert_schedule_expansion() -> None:
    class _FakePlan:
        def __init__(self, params: list[torch.Tensor], slice_counts: tuple[int, ...]) -> None:
            self.device = torch.device("cpu")
            self.caut_params = params
            self.caut_slice_counts = slice_counts

    # Unaligned `[2, 16, 16]` -> 2 logical slices of 256 elems -> 2 blocks, 2 logical tensors (4 int32 scratch lanes!)
    p_unaligned = _FakePlan([torch.zeros((2, 16, 16), dtype=torch.float32)], (2,))
    s_unaligned = g28a._build_cadamw_seg_schedule2(p_unaligned, flat_block=1024)
    assert s_unaligned.n_tensors == 2 and s_unaligned.total_blocks == 2
    part_u, _ = s_unaligned.get_scratch(torch.device("cpu"), 0)
    assert part_u.numel() == 4

    # Aligned `[2, 32, 32]` + rank-2 `[64, 32]` -> 3 logical tensors (2 + 1), 4 blocks (1 + 1 + 2)
    p_mixed = _FakePlan(
        [torch.zeros((2, 32, 32), dtype=torch.float32), torch.zeros((64, 32), dtype=torch.float32)],
        (2, 1),
    )
    s_mixed = g28a._build_cadamw_seg_schedule2(p_mixed, flat_block=1024)
    assert s_mixed.n_tensors == 3 and s_mixed.total_blocks == 4


def test_cpu_lifecycle_weakref_exception_safety_subclass_and_companion_4orders() -> None:
    from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_decoder_stem_fusions_sm103 import install_g25b1
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_mxfp8_dualquant_dswiglu_sm103 import install_g27a

    # 1. Non-weakrefable `optimizer=[]` MUST raise `TypeError` with `0` leaked global shim refs (`#3133` P1-6)!
    assert g28a.g28a_status()["global_shim_refs"] == 0
    with pytest.raises(TypeError):
        g28a.install_g28a_flagship_v3_compat(optimizer=[])
    assert g28a.g28a_status()["global_shim_refs"] == 0

    # 2. User subclass override preservation (`#3133` P1-6)
    class _CustomSubGMoE(VideoGroupedMoE):
        def __init__(self) -> None:
            super().__init__(d_model=64, groups=2, experts_per_group=4, top_k=1, expert_ffn=32, shared_ffn=32)
            self.sub_calls = 0

        def forward(self, x: torch.Tensor, *a: object, **kw: object):  # type: ignore[override]
            self.sub_calls += 1
            return super().forward(x, *a, **kw)

    sub_gm = _CustomSubGMoE()
    with g28a.install_g28a_flagship_v3_compat(sub_gm):
        assert "forward" not in sub_gm.__dict__
        with torch.no_grad():
            _ = sub_gm(torch.randn(2, 64))
        assert sub_gm.sub_calls == 1

    # 3. `A1 <-> G27-A` (`SwiGLUMLP`) AND `A1 <-> G25-B1` (`DecoderIterCorr2Pass`) in ALL 4 install/uninstall orders!
    m = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.0)
    # Warm lazy attributes once
    with g28a.install_g28a_flagship_v3_compat(m):
        pass
    with install_g27a(m):
        pass
    with install_g25b1(m):
        pass

    swiglus = [sub for sub in m.modules() if type(sub) is SwiGLUMLP]
    assert len(swiglus) >= 1
    swiglu_dicts_pre = [set(s.__dict__.keys()) for s in swiglus]
    ic2 = m.decoder.iter_corr
    ic2_dict_pre = set(ic2.__dict__.keys())
    fp_pre = patch_surface_fingerprint(m)

    for a1_first in (True, False):
        for un_a1_first in (True, False):
            if a1_first:
                h_a1 = g28a.install_g28a_flagship_v3_compat(m)
                h_27 = install_g27a(m)
                h_25 = install_g25b1(m)
            else:
                h_27 = install_g27a(m)
                h_25 = install_g25b1(m)
                h_a1 = g28a.install_g28a_flagship_v3_compat(m)

            assert h_27.report["gmoe_shared_swiglu_patched"] == len(swiglus), (
                f"G27-A failed to patch SwiGLUMLP under a1_first={a1_first}: {h_27.report}"
            )
            if un_a1_first:
                h_a1.uninstall()
                h_25.uninstall()
                h_27.uninstall()
            else:
                h_27.uninstall()
                h_25.uninstall()
                h_a1.uninstall()

            for s_mod, keys_pre in zip(swiglus, swiglu_dicts_pre):
                assert set(s_mod.__dict__.keys()) == keys_pre, (
                    f"Orphan SwiGLUMLP keys ({a1_first=}, {un_a1_first=}): {set(s_mod.__dict__.keys()) ^ keys_pre}"
                )
            assert set(ic2.__dict__.keys()) == ic2_dict_pre, (
                f"Orphan IC2 keys ({a1_first=}, {un_a1_first=}): {set(ic2.__dict__.keys()) ^ ic2_dict_pre}"
            )
            fdiff = fingerprint_diff(fp_pre, patch_surface_fingerprint(m), common_only=False)
            assert [c for c in fdiff["changed"] if not c.endswith(":_GEN_SEQ")] == []
            assert fdiff["added"] == [] and fdiff["removed"] == []

    # 4. `copy.deepcopy` / `pickle` coherent unpatched corruption state + CPU toy `G28FastFlagshipV3Teacher` lifecycle
    if _is_fv3_second_opt():
        m_cp_src = _build_compact_fv3_model(causal=False, fp8=False, mem_corrupt_prob=0.0, mfbank_causal_best=False)
        with g28a.install_g28a_flagship_v3_compat(m_cp_src):
            m_dcp = copy.deepcopy(m_cp_src)
            assert "_mem_corrupt_prob_buf" not in m_dcp.decoder.iter_corr._buffers
            assert m_dcp.decoder.iter_corr._mem_corrupt_enabled is False
            mfb_dcp = next(sub for sub in m_dcp.modules() if type(sub).__name__ == "SelfBootstrappedMultiFrameBank")
            assert mfb_dcp._mem_corrupt_enabled is False

    # CPU toy teacher: `deepcopy(t).close()` must NOT drop `_STATIC_MXFP8_HOOK_STATE["refs"]` to 0, `pickle.dumps`, GC while `raw` held, & `retire()`!
    t_toy_raw = _build_compact_fv3_model(causal=False, fp8=False).train()
    t_toy_raw.requires_grad_(True)
    t_orig = g28a.G28FastFlagshipV3Teacher(t_toy_raw, use_static_mxfp8=True, use_compile=False, capture_feat_tap=True)
    try:
        assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 1
        t_copy = copy.deepcopy(t_orig)
        assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 2
        t_copy.close()
        assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 1, "deepcopy(teacher).close() dropped static hook refs below 1!"

        # `pickle.dumps` + `pickle.loads`
        t_unpkl = pickle.loads(pickle.dumps(t_orig))
        assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 2
        t_unpkl.close()
        assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 1

        # CPU forward + `attach_student_hook` + `capture_student_feat`
        fr_cpu = torch.randn(1, 2, 3, 64, 64)
        pm_cpu = (torch.rand(1, 1, 64, 64) > 0.5).float()
        t_out_cpu, t_feat_cpu = t_orig.forward_teacher(fr_cpu, pm_cpu, amp_ctx_factory=contextlib.nullcontext)
        assert "mask_logits" in t_out_cpu and isinstance(t_feat_cpu, torch.Tensor)

        s_cpu = _build_compact_fv3_model(causal=False, fp8=False).train()
        t_orig.attach_student_hook(s_cpu)
        with t_orig.capture_student_feat() as s_holder:
            _ = s_cpu(fr_cpu, pm_cpu)
            assert isinstance(s_holder[0], torch.Tensor)
        assert s_holder[0] is None
    finally:
        t_orig.close()
    assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 0
    # Caller's `t_toy_raw` training & `requires_grad` state restored on `close()`!
    assert t_toy_raw.training is True and all(p.requires_grad for p in t_toy_raw.parameters())

    # Weak-closure GC proof: `del teacher` while caller keeps `t_toy_raw` alive MUST collect `teacher`!
    t_gc = g28a.G28FastFlagshipV3Teacher(t_toy_raw, use_static_mxfp8=True, use_compile=False, capture_feat_tap=True)
    ref_t_gc = weakref.ref(t_gc)
    del t_gc
    gc.collect()
    assert ref_t_gc() is None, "Raw model hook closures kept G28FastFlagshipV3Teacher alive!"
    assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 0

    # `retire()` releases `teacher.model = None`
    t_ret = g28a.G28FastFlagshipV3Teacher(_build_compact_fv3_model(causal=False, fp8=False), use_static_mxfp8=False, use_compile=False)
    assert t_ret.retire() is True
    assert t_ret.model is None and t_ret.retired is True and t_ret.meta["retired"] is True
    assert t_ret.retire() is False


# =============================================================================
# 2. GB300 (`sm_103a`) GPU Hardware PTX, Opcheck, `[P0]` CAdamW, Stack & Teacher
# =============================================================================


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_sm103a_ptx_hardware_gate_and_safe_manifest() -> None:
    with tempfile.TemporaryDirectory(dir="/home/catid/gb300_runs/alf_128m/cache") as tmp_d:
        sentinel = Path(tmp_d) / "keep_unrelated_evidence.json"
        sentinel.write_text('{"keep": true}\n')
        rep1 = g28a.compile_all_specializations(save_ptx_dir=tmp_d)
        rep = g28a.compile_all_specializations(save_ptx_dir=tmp_d)
        assert sentinel.is_file() and sentinel.read_text() == '{"keep": true}\n', "save_ptx_dir wiped unrelated file!"
        assert rep1["total_variants"] == 112 and rep["total_variants"] == 112
        assert rep1["total_signatures_swept"] >= 756 and rep["total_signatures_swept"] >= 756
        assert rep["unverified_runtime_ptx"] == []
        assert rep["closed_set_exhaustive"] is True
        assert rep["spill_free"] is True, f"Spilling variants: {rep['spilling_variants']}"
        assert rep["smem_within_99kib_cap"] is True, f"Over-SMEM variants: {rep['over_smem_variants']}"
        assert rep["atomic_free"] is True, f"Atomic variants: {rep['atomic_variants']}"
        assert rep["div64_free"] is True, f"Div64 variants: {rep['div64_variants']}"
        assert rep["divergent_barrier_free"] is True, f"Divergent-barrier variants: {rep['barrier_variants']}"


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_opcheck_zero_sync_higher_order_and_numerics() -> None:
    dev = torch.device("cuda", 0)
    torch.manual_seed(777)

    for dt in (torch.bfloat16, torch.float16, torch.float32):
        v = torch.randn((2, 17, 4, 128), device=dev, dtype=dt, requires_grad=True)
        dy = torch.randn_like(v.detach())
        rstd = torch.ones((2 * 17 * 4,), device=dev, dtype=torch.float32)
        torch.library.opcheck(g28a.g28_v_rmsnorm_fwd_op, (v, 1e-6, True))
        torch.library.opcheck(g28a.g28_v_rmsnorm_bwd_op, (dy, v.detach(), rstd, 1e-6))

        x = torch.randn((33, 4, 384), device=dev, dtype=dt, requires_grad=True)
        dx_in = torch.randn_like(x.detach())
        sc = torch.ones((33 * 4,), device=dev, dtype=torch.float32)
        torch.library.opcheck(g28a.g28_yg_softcap_fwd_op, (x, 8.0, True))
        torch.library.opcheck(g28a.g28_yg_softcap_bwd_op, (dx_in, x.detach(), sc, 8.0))

        # Large persistent grid `n_rows = 70000 > 65535` + non-pow2 widths (`D=96`, `DG=384`)
        v_big = torch.randn((70000, 96), device=dev, dtype=dt, requires_grad=True)
        v_ref = v_big.detach().clone().requires_grad_(True)
        g_big = torch.randn_like(v_big)
        y_tr = g28a.g28a_v_rmsnorm(v_big, 1e-6)
        vf = v_ref.float()
        y_rf = (vf * torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dt)
        y_tr.backward(g_big)
        y_rf.backward(g_big)
        assert _cos_f64(y_tr, y_rf) >= 0.999999 and _cos_f64(v_big.grad, v_ref.grad) >= 0.99999

        x_big = torch.randn((70000, 384), device=dev, dtype=dt, requires_grad=True)
        x_ref = x_big.detach().clone().requires_grad_(True)
        gx_big = torch.randn_like(x_big)
        s_tr = g28a.g28a_yg_softcap(x_big, 8.0)
        s_rf = x_ref * torch.rsqrt(1.0 + x_ref.float().square().mean(dim=-1, keepdim=True) / 64.0).to(dt)
        s_tr.backward(gx_big)
        s_rf.backward(gx_big)
        if dt == torch.bfloat16:
            assert torch.equal(s_tr, s_rf)
            assert float((x_big.grad.float() - x_ref.grad.float()).abs().max().item()) <= 0.015625
        assert _cos_f64(s_tr, s_rf) >= 0.999999 and _cos_f64(x_big.grad, x_ref.grad) >= 0.99999

    # Higher-order 2nd derivative on GPU
    xg = torch.randn((8, 64), device=dev, dtype=torch.float32, requires_grad=True)
    (g1,) = torch.autograd.grad(g28a.g28a_v_rmsnorm(xg, 1e-6).square().sum(), xg, create_graph=True)
    (g2,) = torch.autograd.grad(g1.square().sum(), xg)
    assert torch.isfinite(g2).all() and g2.abs().sum() > 0

    # Zero CUDA host sync proof on eager corruption shim (`#3133` P1-4)
    if _is_fv3_second_opt():
        from second_opt.vos import models as _vm

        ic2_cuda = _vm.DecoderIterCorr2Pass(16, c_corr=16, radius=1, mem_corrupt_prob=0.0).to(dev).train()
        with g28a.install_g28a_flagship_v3_compat(ic2_cuda):
            ic2_cuda.set_mem_corrupt_prob(0.0)
            p1_cuda = torch.rand((2, 3, 1, 8, 8), device=dev, dtype=torch.float32)
            pb_cuda = ic2_cuda._buffers["_mem_corrupt_prob_buf"]
            torch.cuda.synchronize()
            prev_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                rng0 = torch.cuda.get_rng_state(dev)
                out_c = _vm._corrupt_ic2_pass1_probs(p1_cuda, pb_cuda, noise_std=1.0)
                rng1 = torch.cuda.get_rng_state(dev)
            finally:
                torch.cuda.set_sync_debug_mode(prev_mode)
            assert torch.equal(rng0, rng1) and torch.equal(out_c, p1_cuda)


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_p0_seam_a6_cadamw_rank2_and_packed3d_experts_all_orders_and_child_gc() -> None:
    from second_opt.optimizers.common import CautiousAdamW
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_conv_okls_sm103 import install_g27c

    dev = torch.device("cuda", 0)

    def _make_groups():
        torch.manual_seed(4242)
        p_mat0 = nn.Parameter(torch.randn((64, 64), device=dev, dtype=torch.float32))
        p_mat1 = nn.Parameter(torch.randn((39, 64), device=dev, dtype=torch.float32))
        p_exp_unaligned = nn.Parameter(torch.randn((2, 16, 16), device=dev, dtype=torch.float32))
        p_exp_aligned = nn.Parameter(torch.randn((2, 32, 32), device=dev, dtype=torch.float32))
        for p_e in (p_exp_unaligned, p_exp_aligned):
            p_e._gmoe_packed_3d = True  # type: ignore[attr-defined]
        p_vec = nn.Parameter(torch.randn((512,), device=dev, dtype=torch.float32))
        return [
            {"params": [p_mat0, p_mat1, p_vec], "name": "matrix_aux", "cautious": True, "cautious_wd": True},
            {"params": [p_exp_unaligned, p_exp_aligned], "name": "aux_experts", "cautious": True, "cautious_wd": True},
        ]

    for a1_first in (False, True):
        g_ref = _make_groups()
        g_tst = _make_groups()
        all_ref = [p for grp in g_ref for p in grp["params"]]
        all_tst = [p for grp in g_tst for p in grp["params"]]

        opt_ref = CautiousAdamW(g_ref, lr=3e-3, weight_decay=0.08, cautious=True, cautious_wd=True, use_cudagraph=False)
        opt_tst = CautiousAdamW(g_tst, lr=3e-3, weight_decay=0.08, cautious=True, cautious_wd=True, use_cudagraph=True)

        # Stable clip-scale buffer across steps so `CautiousAdamW` CUDAGraph captures AND replays (`#3133` P1)!
        cs_buf = torch.ones((), device=dev, dtype=torch.float32)

        ctx1 = g28a.install_g28a_flagship_v3_compat(optimizer=opt_tst) if a1_first else install_g27c(optimizer=opt_tst)
        ctx2 = install_g27c(optimizer=opt_tst) if a1_first else g28a.install_g28a_flagship_v3_compat(optimizer=opt_tst)
        with ctx1, ctx2:
            g28a.reset_g28a_stats()
            for step_idx, clip_val in enumerate((1.0, 0.75, 0.0, 1.0)):
                cs_buf.fill_(clip_val)
                torch.manual_seed(900 + step_idx)
                # Rank-2 matrix 0: random; Rank-2 matrix 1: all-zero (`nz_g_cnt == 0` CWD test!); Rank-1 vec: random
                gm0 = torch.randn_like(all_ref[0])
                gm1 = torch.zeros_like(all_ref[1])
                gv = torch.randn_like(all_ref[2])
                # Packed 3-D experts: expert 0 has non-zero grads, expert 1 has all-zero grads (`nz_g_cnt == 0`)!
                ge_u = torch.zeros_like(all_ref[3])
                ge_u[0].copy_(torch.randn_like(ge_u[0]))
                ge_a = torch.zeros_like(all_ref[4])
                if step_idx % 2 == 0:
                    ge_a[0].copy_(torch.randn_like(ge_a[0]))
                    ge_a[1].copy_(torch.randn_like(ge_a[1]) * 0.5)
                else:
                    ge_a[1].copy_(torch.randn_like(ge_a[1]))

                for pr, pt, g in zip(all_ref, all_tst, (gm0, gm1, gv, ge_u, ge_a)):
                    pr.grad = g.clone()
                    pt.grad = g.clone()
                if hasattr(opt_ref, "set_fused_clip_scale"):
                    opt_ref.set_fused_clip_scale(cs_buf)
                    opt_tst.set_fused_clip_scale(cs_buf)
                opt_ref.step()
                opt_tst.step()
                for idx, (pr, pt) in enumerate(zip(all_ref, all_tst)):
                    assert torch.equal(pr, pt), (
                        f"Param mismatch ({a1_first=}, step={step_idx}, idx={idx}): max_abs={(pr - pt).abs().max().item()}"
                    )
                    assert torch.equal(opt_ref.state[pr]["exp_avg"], opt_tst.state[pt]["exp_avg"])
                    assert torch.equal(opt_ref.state[pr]["exp_avg_sq"], opt_tst.state[pt]["exp_avg_sq"])

            st = g28a.get_g28a_stats()
            if _is_fv3_second_opt():
                assert st["cadamw_nz2_launches"] >= 2, f"Expected A6 2-lane launches > 0 ({a1_first=}), got {st}"
                assert opt_tst._fast_plan is not None and opt_tst._fast_plan.cg_graph is not None
                assert opt_tst._fast_plan.cg_capture_count >= 1
                assert torch.equal(opt_ref._fast_plan.caut_cnt_buf, opt_tst._fast_plan.caut_cnt_buf)

    # Surviving child optimizer after wrapper-optimizer GC (`#3133` P1-6 UAF test)
    class _OptWrapper:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

    g_child = _make_groups()
    child_ca = CautiousAdamW(g_child, lr=1e-3, weight_decay=0.05, cautious=True, cautious_wd=True, use_cudagraph=True)
    wrap_opt = _OptWrapper(child_ca)
    _h_wrap = g28a.install_g28a_flagship_v3_compat(optimizer=wrap_opt)
    for _ in range(3):
        for p in [x for grp in g_child for x in grp["params"]]:
            p.grad = torch.randn_like(p)
        child_ca.step()
    assert child_ca._fast_plan is not None and child_ca._fast_plan.cg_graph is not None
    del _h_wrap, wrap_opt
    gc.collect()
    # Wrapper GC must have invalidated `child_ca._fast_plan.cg_graph` before releasing `sched_cache`!
    assert child_ca._fast_plan.cg_graph is None
    for p in [x for grp in g_child for x in grp["params"]]:
        p.grad = torch.randn_like(p)
    child_ca.step()
    torch.cuda.synchronize()


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_seam_a1_a2_a3_vnorm_orders_and_gmoe_eval_autograd_zloss() -> None:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
        patch_fa3d_fused_fp8_sdpa,
        unpatch_fa3d_fused_fp8_sdpa,
    )
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_fp8sdpa_bwd_pad128_sm103 import install_g26a

    dev = torch.device("cuda", 0)

    # 1. `VideoGroupedMoE` `.eval()` with `enable_grad()` autograd + `return_aux=True` `z_loss > 0` + `use_fused_router=False` (`#3133` P1-3)
    gm_kw: dict[str, Any] = dict(
        d_model=256,
        groups=2,
        experts_per_group=16,
        top_k=2,
        expert_ffn=128,
        shared_ffn=256,
        score="sigmoid",
        norm_topk=True,
        router_z_loss_coef=1e-2,
    )
    if "stabilize_v2" in inspect.signature(VideoGroupedMoE.__init__).parameters:
        gm_kw.update(stabilize_v2=True, yg_softcap_c=8.0, per_group_norm=True, router_logit_scale=1.15, router_logit_softcap=3.5)

    gm_ref = VideoGroupedMoE(**gm_kw).to(dev).eval()
    gm_tst = copy.deepcopy(gm_ref).to(dev).eval()
    x_in = torch.randn((4, 32, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_rf = x_in.detach().clone().requires_grad_(True)

    with g28a.install_g28a_flagship_v3_compat(gm_tst):
        # (a) `.eval()` with `torch.enable_grad()` + `return_aux=True`: must differentiate cleanly AND return `z_loss > 0`!
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_r, aux_r = gm_ref(x_rf, return_aux=True)
            out_t, aux_t = gm_tst(x_in, return_aux=True)
        assert float(aux_r.item()) > 0.0 and float(aux_t.item()) > 0.0
        assert abs(float(aux_r.item()) - float(aux_t.item())) / max(float(aux_r.item()), 1e-8) < 2e-2
        (out_r.float().square().mean() + aux_r.float()).backward()
        (out_t.float().square().mean() + aux_t.float()).backward()
        assert x_in.grad is not None and gm_tst.router_w.grad is not None
        assert _cos_f64(x_rf.grad, x_in.grad) >= 0.999 and _cos_f64(gm_ref.router_w.grad, gm_tst.router_w.grad) >= 0.999

        # (b) `torch.no_grad()` + `return_aux=True` in `.train()` and `.eval()` must ALSO return `z_loss > 0`!
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, aux_ng = gm_tst(x_in.detach(), return_aux=True)
            assert abs(float(aux_ng.item()) - float(aux_r.item())) / max(float(aux_r.item()), 1e-8) < 2e-2

        # (c) `use_fused_router = False` must delegate cleanly to native
        gm_tst.use_fused_router = False
        g28a.reset_g28a_stats()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = gm_tst(x_in.detach(), return_aux=False)
        assert g28a.get_g28a_stats()["gmoe_fallback"] >= 1

    # 2. `Seam A1` `S15` + `G26-A` `use_v_rmsnorm=True` in BOTH install orders (`G26 -> A1` AND `A1 -> G26`)
    if _is_fv3_second_opt():
        for a1_first in (False, True):
            m_fa_ref = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.0).to(dev).train()
            m_fa_tst = copy.deepcopy(m_fa_ref).to(dev).train()
            fa_ref = next(sub for sub in m_fa_ref.modules() if hasattr(sub, "_forward_from_qkv") and getattr(sub, "use_v_rmsnorm", False))
            fa_tst = next(sub for sub in m_fa_tst.modules() if hasattr(sub, "_forward_from_qkv") and getattr(sub, "use_v_rmsnorm", False))
            q4 = torch.randn((2, 64, fa_ref.n_heads, fa_ref.head_dim), device=dev, dtype=torch.bfloat16)
            k4 = torch.randn((2, 64, fa_ref.n_kv_heads, fa_ref.head_dim), device=dev, dtype=torch.bfloat16)
            v4 = torch.full((2, 64, fa_ref.n_kv_heads, fa_ref.head_dim), 3.0, device=dev, dtype=torch.bfloat16)
            v0 = torch.randn_like(v4) * 0.5

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_ref, (_, vr_ref) = fa_ref._forward_from_qkv(
                    q4, k4, v4, B=2, L=64, thw=(1, 8, 8), is_5d=False, return_kv=True, v0_resid=v0, v_resid_lambda=0.0
                )

            if a1_first:
                h_a1 = g28a.install_g28a_flagship_v3_compat(m_fa_tst, fp8_sdpa_eval=True)
                patch_fa3d_fused_fp8_sdpa(m_fa_tst)
                h_g26 = install_g26a(m_fa_tst)
            else:
                patch_fa3d_fused_fp8_sdpa(m_fa_tst)
                h_g26 = install_g26a(m_fa_tst)
                h_a1 = g28a.install_g28a_flagship_v3_compat(m_fa_tst, fp8_sdpa_eval=True)
            try:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o_tst, (_, vr_tst) = fa_tst._forward_from_qkv(
                        q4, k4, v4, B=2, L=64, thw=(1, 8, 8), is_5d=False, return_kv=True, v0_resid=v0, v_resid_lambda=0.0
                    )
                assert _cos_f64(vr_ref, vr_tst) >= 0.99999, f"V-RMSNorm + v0_resid mismatch under {a1_first=}"
                assert _cos_f64(o_ref, o_tst) >= 0.998
            finally:
                if a1_first:
                    h_g26.uninstall()
                    unpatch_fa3d_fused_fp8_sdpa(m_fa_tst)
                    h_a1.uninstall()
                else:
                    h_a1.uninstall()
                    h_g26.uninstall()
                    unpatch_fa3d_fused_fp8_sdpa(m_fa_tst)


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_flagship_v3_isolated_bf16_lossless_and_full_g27_stack_parity_and_recompiles() -> None:
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
        patch_fa3d_fused_fp8_sdpa,
        unpatch_fa3d_fused_fp8_sdpa,
    )
    from gb300_speedup_lab.fp8_trunk.gluon_mxfp8_s15c_sm103 import (
        patch_trunk_wave13_mxfp8_sm103,
        unpatch_trunk_wave13_mxfp8_sm103,
    )
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_anchorcv_mfbank_sm103 import install_g25b2
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_decoder_stem_fusions_sm103 import install_g25b1
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_fp8sdpa_bwd_pad128_sm103 import install_g26a
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_gmoe_dau_swiglu_router_sm103 import install_g26c
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_hyena_prefft_bwd_sm103 import install_g26b
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_conv_okls_sm103 import install_g27c
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_mxfp8_dualquant_dswiglu_sm103 import install_g27a

    dev = torch.device("cuda", 0)
    torch.manual_seed(2026)

    B, T, H, W = 2, 4, 384, 384
    frames = torch.randn(B, T, 3, H, W, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(B, 1, H, W, device=dev) > 0.6).to(torch.bfloat16)
    gt_masks = (torch.rand(B, T, 1, H, W, device=dev) > 0.65).float()
    ign_mask = (torch.rand(B, T, 1, H, W, device=dev) > 0.9).float()

    def _run_crit(c_mod: nn.Module, out_d: dict[str, object]) -> torch.Tensor:
        extra_kw: dict[str, object] = {}
        if g28a._callable_accepts_kwarg(c_mod.forward, "ignore_pixel_mask"):
            extra_kw["ignore_pixel_mask"] = ign_mask
        loss_t, _ = c_mod(
            out_d["mask_logits"],
            gt_masks,
            occ_logits=out_d.get("occ_logits"),
            aux_mask_logits=out_d.get("aux_mask_logits"),
            pass1_mask_logits_s4=out_d.get("pass1_mask_logits_s4"),
            return_metrics=False,
            **extra_kw,
        )
        total = loss_t.float()
        for k_aux, v_aux in out_d.items():
            if k_aux != "mask_logits" and isinstance(v_aux, torch.Tensor) and v_aux.requires_grad:
                total = total + 1e-3 * v_aux.float().mean()
        return total

    # Arm A (`#3129` P2 & `#3133` P1-9): Isolated BF16 `native` vs `native + G28-A1` lossless parity proof!
    m_bf16_ref = _build_compact_fv3_model(causal=False, fp8=False, mem_corrupt_prob=0.0).to(dev).train()
    m_bf16_a1 = copy.deepcopy(m_bf16_ref).to(dev).train()
    crit_bf16_ref = g28a.build_g28a_gen20d_criterion(dev)
    crit_bf16_a1 = g28a.build_g28a_gen20d_criterion(dev)

    def _run_smooth(out_d: dict[str, object]) -> torch.Tensor:
        tot = out_d["mask_logits"].float().square().mean()
        for k_aux, v_aux in out_d.items():
            if k_aux != "mask_logits" and isinstance(v_aux, torch.Tensor) and v_aux.requires_grad:
                tot = tot + 1e-2 * v_aux.float().square().mean()
        return tot

    torch.manual_seed(5500)
    torch.cuda.manual_seed_all(5500)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_sm_ref = m_bf16_ref(frames, prompt, return_aux=True)
        _run_smooth(o_sm_ref).backward()
    g_sm_ref = torch.cat([p.grad.detach().float().reshape(-1) for p in m_bf16_ref.parameters() if p.grad is not None])
    m_bf16_ref.zero_grad(set_to_none=True)

    torch.manual_seed(5500)
    torch.cuda.manual_seed_all(5500)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_bref = m_bf16_ref(frames, prompt, return_aux=True)
        _run_crit(crit_bf16_ref, o_bref).backward()
    g_bref = torch.cat([p.grad.detach().float().reshape(-1) for p in m_bf16_ref.parameters() if p.grad is not None])

    with g28a.install_g28a_flagship_v3_compat(m_bf16_a1):
        torch.manual_seed(5500)
        torch.cuda.manual_seed_all(5500)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_sm_a1 = m_bf16_a1(frames, prompt, return_aux=True)
            _run_smooth(o_sm_a1).backward()
        g_sm_a1 = torch.cat([p.grad.detach().float().reshape(-1) for p in m_bf16_a1.parameters() if p.grad is not None])
        m_bf16_a1.zero_grad(set_to_none=True)

        torch.manual_seed(5500)
        torch.cuda.manual_seed_all(5500)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_ba1 = m_bf16_a1(frames, prompt, return_aux=True)
            _run_crit(crit_bf16_a1, o_ba1).backward()
    g_ba1 = torch.cat([p.grad.detach().float().reshape(-1) for p in m_bf16_a1.parameters() if p.grad is not None])
    assert _cos_f64(o_bref["mask_logits"], o_ba1["mask_logits"]) >= 0.99999
    assert _cos_f64(g_sm_ref, g_sm_a1) >= 0.99999, f"Smooth BF16 A1 grad_cos fell below 0.99999: {_cos_f64(g_sm_ref, g_sm_a1)}"
    assert _cos_f64(g_bref, g_ba1) >= 0.9995, f"VOSLoss(v2) BF16 A1 grad_cos fell below 0.9995: {_cos_f64(g_bref, g_ba1)}"
    del m_bf16_ref, m_bf16_a1, o_bref, o_ba1, o_sm_ref, o_sm_a1, g_bref, g_ba1, g_sm_ref, g_sm_a1

    # Arm B: Full `W13 + S15 + G25..G27 + G28-A1` stack + actual backend compile count + 0-RNG compiled check!
    m_ref = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.0).to(dev).train()
    m_tst = copy.deepcopy(m_ref).to(dev).train()
    crit_ref = g28a.build_g28a_gen20d_criterion(dev)
    crit_tst = g28a.build_g28a_gen20d_criterion(dev)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ref = m_ref(frames, prompt, return_aux=True)
        _run_crit(crit_ref, out_ref).backward()
    grads_ref = torch.cat([p.grad.detach().float().reshape(-1) for p in m_ref.parameters() if p.grad is not None])

    patch_fa3d_fused_fp8_sdpa(m_tst)
    patch_trunk_wave13_mxfp8_sm103(m_tst)
    handles = [
        install_g25b1(m_tst),
        install_g25b2(m_tst),
        install_g26a(m_tst),
        install_g26b(m_tst),
        install_g26c(m_tst),
        install_g27a(m_tst),
        install_g27c(model=m_tst, enable_okls_opt_overhaul=False),
        g28a.install_g28a_flagship_v3_compat(model=m_tst),
    ]
    try:
        g28a.reset_g28a_stats()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_tst = m_tst(frames, prompt, return_aux=True)
            _run_crit(crit_tst, out_tst).backward()
        grads_tst = torch.cat([p.grad.detach().float().reshape(-1) for p in m_tst.parameters() if p.grad is not None])

        st = g28a.get_g28a_stats()
        if _is_fv3_second_opt():
            assert st["gmoe_router_gemm_fused"] >= 2
            assert st["v_rmsnorm_triton_fwd"] >= 2 and st["v_rmsnorm_triton_bwd"] >= 2
            assert st["yg_softcap_triton_fwd"] >= 2 and st["yg_softcap_triton_bwd"] >= 2
        assert _cos_f64(out_ref["mask_logits"], out_tst["mask_logits"]) >= 0.9985
        assert _cos_f64(grads_ref, grads_tst) >= 0.995

        torch._dynamo.reset()
        apply_regional_compile(m_tst, criterion=crit_tst, mode="default", dynamic=False)

        for _ in range(2):
            m_tst.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_w = m_tst(frames, prompt, return_aux=True)
                _run_crit(crit_tst, o_w).backward()

        unique_graphs_w = int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
        aot_total_w = int(torch._dynamo.utils.counters["aot_autograd"]["total"])
        calls_captured_w = int(torch._dynamo.utils.counters["stats"]["calls_captured"])
        assert unique_graphs_w > 0 and aot_total_w > 0, "Expected regional_compile to compile >= 1 backend graph!"

        from second_opt.vos.fp8_linear import set_fp8_enabled

        for prob_val, fp8_en in ((0.35, True), (0.0, True), (0.20, False), (0.0, True)):
            if hasattr(m_tst, "set_mem_corrupt_prob"):
                m_tst.set_mem_corrupt_prob(prob_val)
            set_fp8_enabled(m_tst, fp8_en)
            m_tst.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_s = m_tst(frames, prompt, return_aux=True)
                _run_crit(crit_tst, o_s).backward()

        assert int(torch._dynamo.utils.counters["stats"]["unique_graphs"]) == unique_graphs_w
        assert int(torch._dynamo.utils.counters["aot_autograd"]["total"]) == aot_total_w
        assert int(torch._dynamo.utils.counters["stats"]["calls_captured"]) == calls_captured_w
    finally:
        for h in reversed(handles):
            h.uninstall()
        unpatch_trunk_wave13_mxfp8_sm103(m_tst)
        unpatch_fa3d_fused_fp8_sdpa(m_tst)
        torch._dynamo.reset()


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_g28_fast_teacher_hyena_filter_invalidation_multistream_self_kd_and_isolation() -> None:
    from second_opt.vos.gmoe import layers as gl
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as _w13
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
        patch_fa3d_fused_fp8_sdpa,
        unpatch_fa3d_fused_fp8_sdpa,
    )

    dev = torch.device("cuda", 0)
    torch.manual_seed(3121)

    B, T, H, W = 2, 4, 256, 256
    frames = torch.randn(B, T, 3, H, W, device=dev, dtype=torch.bfloat16)
    frames_alt = torch.randn_like(frames)
    prompt = (torch.rand(B, 1, H, W, device=dev) > 0.55).to(torch.bfloat16)

    # 1. Baseline student run BEFORE teacher construction (`#3133` P2 isolation proof!)
    s_base = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.25).to(dev).train()
    s_with_t = copy.deepcopy(s_base).to(dev).train()
    patch_fa3d_fused_fp8_sdpa(s_base)
    try:
        torch.cuda.manual_seed(999111)
        rng_snap = torch.cuda.get_rng_state(dev)
        with gl.gmoe_aux_z_loss_scope() as acc_a:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                so_a = s_base(frames, prompt, return_aux=False)
            aux_a = acc_a.value(device=dev)
            cnt_a = acc_a.count
            (so_a["mask_logits"].float().square().mean() + aux_a).backward()
        rng_end_a = torch.cuda.get_rng_state(dev)
    finally:
        unpatch_fa3d_fused_fp8_sdpa(s_base)
    del s_base

    # 2. `use_cudagraph=False` Hyena filter-parameter in-place mutation invalidation test (`#3133` P1-7)!
    t_hyena_src = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.0).to(dev).eval()
    with g28a.G28FastFlagshipV3Teacher(
        copy.deepcopy(t_hyena_src), use_static_mxfp8=True, fp8_sdpa_eval=False, use_compile=False, use_cudagraph=False
    ) as t_ncg:
        out_pre_h, _ = t_ncg.forward_teacher(frames, prompt)
        # Mutate ONLY a real `HyenaND3D.kernel_gen` filter parameter in-place (`use_cudagraph=False`, `Astra P1-11`!)
        hyena_p_name, hyena_p = next(
            (n, p) for n, p in t_ncg.model.named_parameters() if "kernel_gen" in n and p.ndim >= 2
        )
        assert "kernel_gen" in hyena_p_name
        with torch.no_grad():
            hyena_p.mul_(-2.5)
        out_mut_h, _ = t_ncg.forward_teacher(frames, prompt)
        # Compare against a brand-new fresh teacher initialized from the mutated model!
        m_fresh_h = copy.deepcopy(t_hyena_src)
        with torch.no_grad():
            dict(m_fresh_h.named_parameters())[hyena_p_name].mul_(-2.5)
        with g28a.G28FastFlagshipV3Teacher(
            m_fresh_h, use_static_mxfp8=True, fp8_sdpa_eval=False, use_compile=False, use_cudagraph=False
        ) as t_fresh_h:
            out_fresh_h, _ = t_fresh_h.forward_teacher(frames, prompt)
        assert not torch.allclose(out_pre_h["mask_logits"], out_mut_h["mask_logits"])
        assert _cos_f64(out_mut_h["mask_logits"], out_fresh_h["mask_logits"]) >= 0.999999

    # 3. `use_cudagraph=True` full parity, foreign `nn.Parameter` rejection, buffer rebinding, multi-stream replay, `update_from_ema`, & Self-KD!
    t_ref = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.0).to(dev).eval()
    t_ref.requires_grad_(False)
    t_raw = copy.deepcopy(t_ref).to(dev).eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_out = t_ref(frames, prompt, return_aux=False)

    with g28a.G28FastFlagshipV3Teacher(
        t_raw,
        use_static_mxfp8=True,
        fp8_sdpa_eval=True,
        use_compile=False,
        use_cudagraph=True,
        capture_feat_tap=True,
        use_inference_mode=True,
    ) as teacher:
        g28a.reset_g28a_stats()
        out1, feat1 = teacher.forward_teacher(frames, prompt)
        st1 = g28a.get_g28a_stats()
        assert st1["teacher_cudagraph_captures"] == 1
        n_cached = teacher.static_mxfp8_cache_entries
        assert n_cached > 0 and isinstance(feat1, torch.Tensor)
        assert _cos_f64(ref_out["mask_logits"], out1["mask_logits"]) >= 0.998

        # Foreign `nn.Parameter` outside the teacher must NOT be cached (`#3133` P1-7)!
        foreign_p = nn.Parameter(torch.randn((256, 256), device=dev, dtype=torch.bfloat16))
        with g28a._isolated_teacher_globals(dev, teacher._mxfp8_cache), torch.no_grad():
            _ = _w13._impl_w13_mxfp8_quant_tma(foreign_p, False, True, False, True)
        assert teacher.static_mxfp8_cache_entries == n_cached, "Foreign nn.Parameter leaked into teacher MXFP8 cache!"

        # Multi-stream replay safety (`#3133` P1-7): two non-default streams with different inputs!
        s1 = torch.cuda.Stream(device=dev)
        s2 = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s1):
            o_s1, _ = teacher.forward_teacher(frames, prompt)
        with torch.cuda.stream(s2):
            o_s2, _ = teacher.forward_teacher(frames_alt, prompt)
        torch.cuda.synchronize()
        assert torch.equal(o_s1["mask_logits"], out1["mask_logits"])
        assert not torch.allclose(o_s1["mask_logits"], o_s2["mask_logits"])

        # Buffer rebinding (`route_bias`) invalidates CUDAGraph (`#3133` P1-7)
        gmoe_sub = next(sub for sub in teacher.model.modules() if type(sub).__name__ == "VideoGroupedMoE")
        old_rb = gmoe_sub.route_bias.detach().clone()
        gmoe_sub.register_buffer("route_bias", torch.full_like(old_rb, 4.0))
        out_rb, _ = teacher.forward_teacher(frames, prompt)
        assert not torch.allclose(out1["mask_logits"], out_rb["mask_logits"])

        # `update_from_ema` performs a SINGLE invalidation returning non-zero cleared counts (`#3133` P2)!
        ema_rep = teacher.update_from_ema(t_ref)
        assert ema_rep["cleared_mxfp8"] > 0 and ema_rep["cleared_cudagraphs"] >= 1
        out_rest, _ = teacher.forward_teacher(frames, prompt)
        assert _cos_f64(out1["mask_logits"], out_rest["mask_logits"]) >= 0.99999

        # Student isolation vs pre-teacher baseline + `attach_student_hook` / `capture_student_feat`
        patch_fa3d_fused_fp8_sdpa(s_with_t)
        try:
            torch.cuda.set_rng_state(rng_snap, dev)
            with gl.gmoe_aux_z_loss_scope() as acc_b:
                _t_o, _t_f = teacher.forward_teacher(frames, prompt)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    so_b = s_with_t(frames, prompt, return_aux=False)
                aux_b = acc_b.value(device=dev)
                cnt_b = acc_b.count
                (so_b["mask_logits"].float().square().mean() + aux_b).backward()
            rng_end_b = torch.cuda.get_rng_state(dev)
            assert torch.equal(rng_end_a, rng_end_b)
            assert cnt_a == cnt_b and torch.equal(aux_a, aux_b)
            assert torch.equal(so_a["mask_logits"], so_b["mask_logits"])

            # Real Self-KD feature-loss step via `attach_student_hook` + `capture_student_feat` (`#3133` P1-7)
            s_with_t.zero_grad(set_to_none=True)
            teacher.attach_student_hook(s_with_t)
            t_out_kd, t_feat_kd = teacher.forward_teacher(
                frames.float(), prompt.float(), amp_ctx_factory=lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)
            )
            with teacher.capture_student_feat() as s_feat_holder:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_out_kd = s_with_t(frames, prompt, return_aux=False)
                s_feat_kd = s_feat_holder[0]
            assert isinstance(s_feat_kd, torch.Tensor) and isinstance(t_feat_kd, torch.Tensor)
            gt_kd = (torch.rand(B, T, 1, H, W, device=dev) > 0.5).float()
            try:
                from second_opt.vos.self_kd import compute_self_kd_loss

                kd_loss, kd_metrics = compute_self_kd_loss(
                    s_out_kd["mask_logits"],
                    t_out_kd["mask_logits"],
                    gt_kd,
                    cfg=teacher.cfg,
                    student_occ_logits=s_out_kd.get("occ_logits"),
                    teacher_occ_logits=t_out_kd.get("occ_logits"),
                    student_feat=s_feat_kd,
                    teacher_feat=t_feat_kd,
                    sync_ddp_denoms=False,
                )
                assert isinstance(kd_metrics, dict)
            except ImportError:
                kd_loss = (
                    (s_out_kd["mask_logits"].float() - t_out_kd["mask_logits"].float()).square().mean()
                    + (s_feat_kd.float() - t_feat_kd.float()).square().mean()
                )
            kd_loss.backward()
            assert torch.isfinite(kd_loss)
        finally:
            unpatch_fa3d_fused_fp8_sdpa(s_with_t)

    # 4. Verify `use_compile=True` frozen `.eval()` teacher compiles & matches reference cleanly!
    torch._dynamo.reset()
    try:
        with g28a.G28FastFlagshipV3Teacher(
            copy.deepcopy(t_ref).to(dev).eval(),
            use_static_mxfp8=True,
            fp8_sdpa_eval=True,
            use_compile=True,
            use_cudagraph=False,
            capture_feat_tap=True,
        ) as t_comp:
            out_tc, feat_tc = t_comp.forward_teacher(frames, prompt)
            assert isinstance(feat_tc, torch.Tensor)
            assert _cos_f64(ref_out["mask_logits"], out_tc["mask_logits"]) >= 0.998
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_u_fv3_4_gdn2_w6_fwd_and_bwd_cuda() -> None:
    from second_opt.vos import gdn2

    dev = torch.device("cuda", 0)
    B, T, N, R, H, D = 1, 2, 32, 0, 2, 128
    L = R + T * N
    q = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    spi = (torch.rand(B, T, N, H, device=dev, dtype=torch.float32) * 0.5 + 0.1).requires_grad_(True)
    a_t = (torch.rand(B, T, H, D, device=dev, dtype=torch.float32) * 0.9).requires_grad_(True)
    sb_t = (torch.randn(B, T, H, D, device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    w_t = (torch.randn(B, T, H, D, device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    onw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    d_skip = torch.ones(H, device=dev, dtype=torch.float32, requires_grad=True)
    cos = torch.ones(T * N, D // 2, device=dev, dtype=torch.float32)
    sin = torch.zeros(T * N, D // 2, device=dev, dtype=torch.float32)
    init_state = torch.randn(B, H, D, D, device=dev, dtype=torch.float32).contiguous().requires_grad_(True)

    g28a.reset_g28a_stats()
    with g28a.install_g28a_flagship_v3_compat():
        outs = gdn2._gdn2_core_w6_fwd_op(
            q, k, v, spi, a_t, sb_t, w_t, onw, d_skip, cos, sin, init_state,
            True, R, T, N, H, True, 1e-6,
        )
        assert outs[8].untyped_storage().data_ptr() != init_state.untyped_storage().data_ptr()
        assert torch.equal(outs[8].detach(), init_state.detach())
        assert g28a.get_g28a_stats()["gdn2_eff_init_cloned"] >= 1
        (outs[0].float().square().mean() + outs[1].float().square().mean()).backward()
        assert init_state.grad is not None and torch.isfinite(init_state.grad).all()


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_ddp_static_graph_and_external_buffer_broadcast() -> None:
    import os
    import socket
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    dev = torch.device("cuda", 0)
    need_destroy = False
    if not dist.is_initialized():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
        need_destroy = True

    try:
        m = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.0).to(dev).train()
        with g28a.install_g28a_flagship_v3_compat(m):
            # Simulate a DDP buffer broadcast mutating `_mem_corrupt_prob_buf` directly WITHOUT calling `set_mem_corrupt_prob`!
            if _is_fv3_second_opt():
                ic2 = m.decoder.iter_corr
                with torch.no_grad():
                    ic2._buffers["_mem_corrupt_prob_buf"].fill_(0.45)
                assert g28a._lookup_eager_prob_is_zero(ic2._buffers["_mem_corrupt_prob_buf"]) in (False, None)

            ddp_m = DDP(m, device_ids=[0], static_graph=True)
            crit = g28a.build_g28a_gen20d_criterion(dev)
            frames = torch.randn(2, 3, 3, 256, 256, device=dev, dtype=torch.bfloat16)
            prompt = (torch.rand(2, 1, 256, 256, device=dev) > 0.5).to(torch.bfloat16)
            gt_masks = (torch.rand(2, 3, 1, 256, 256, device=dev) > 0.6).float()
            for step in range(3):
                ddp_m.zero_grad(set_to_none=True)
                if hasattr(m, "set_mem_corrupt_prob"):
                    m.set_mem_corrupt_prob(0.25 if step == 1 else 0.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp_m(frames, prompt, return_aux=True)
                    loss, _ = crit(
                        out["mask_logits"],
                        gt_masks,
                        occ_logits=out.get("occ_logits"),
                        aux_mask_logits=out.get("aux_mask_logits"),
                        pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                        return_metrics=False,
                    )
                    total_loss = loss.float()
                    for k_aux, v_aux in out.items():
                        if k_aux != "mask_logits" and isinstance(v_aux, torch.Tensor) and v_aux.requires_grad:
                            total_loss = total_loss + 1e-3 * v_aux.float().mean()
                total_loss.backward()
                assert torch.isfinite(total_loss)
    finally:
        if need_destroy and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# Wave `G28-A1 v3` Audit Regression Suite (`#3154` + `#3163` / `g28a1_v2_astra.md`)
# =============================================================================


def _ddp_cpu_prob_broadcast_worker(rank: int, world_size: int, port: int, out_q: Any) -> None:
    import os
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        from second_opt.vos.models import DecoderIterCorr2Pass

        ic2 = DecoderIterCorr2Pass(16, c_corr=8, radius=1, mem_corrupt_prob=0.0).train()
        with g28a.install_g28a_flagship_v3_compat(ic2):
            buf = ic2._buffers["_mem_corrupt_prob_buf"]
            # Prime host side-table on both ranks at prob == 0.0 (`_version == 0`)
            pre_zero = g28a._lookup_eager_prob_is_zero(buf)
            if rank == 0:
                ic2.set_mem_corrupt_prob(1.0)
            ver_before_bcast = int(buf._version)
            # Replicate PyTorch DDP `_sync_buffers` broadcast (`dist.broadcast` does NOT bump `buf._version` on rank 1!)
            dist.broadcast(buf, src=0)
            ver_after_bcast = int(buf._version)
            post_zero = g28a._lookup_eager_prob_is_zero(buf)

            torch.manual_seed(777)
            p1 = torch.full((2, 3, 1, 4, 4), 0.5)
            rng_pre = torch.get_rng_state()
            from second_opt.vos import models as _vm

            with g28a._corrupt_owner_scope(True):
                out_c = _vm._corrupt_ic2_pass1_probs(p1, buf, noise_std=1.0)
            rng_post = torch.get_rng_state()
            out_q.put(
                {
                    "rank": rank,
                    "val": float(buf.item()),
                    "pre_zero": pre_zero,
                    "post_zero": post_zero,
                    "ver_before": ver_before_bcast,
                    "ver_after": ver_after_bcast,
                    "rng_advanced": not bool(torch.equal(rng_pre, rng_post)),
                    "corrupted": not bool(torch.equal(out_c, p1)),
                }
            )
    finally:
        dist.destroy_process_group()


def test_cpu_v3_vrmsnorm_make_fx_fullgraph_and_custom_op_parity() -> None:
    """`Astra P1-1`, `P2-3`, `P2-4`, `P2-5`, `#3154 P3`: single-norm `make_fx`, `fullgraph=True`, & custom-op parity."""
    from torch.fx.experimental.proxy_tensor import make_fx
    from second_opt.vos.attention_3d import FlashAttention3D

    # 1. Mixed-dtype `dy` (`FP16` input + `FP32` `dy`) and supplied zero `rstd` / `scale` (`P2-3`, `P2-4`, `#3154 P3`)
    torch.manual_seed(19)
    v_h = torch.randn(14, 16, dtype=torch.float16)
    dy_f = torch.randn(14, 16, dtype=torch.float32)
    _, rstd_real = g28a.g28_v_rmsnorm_fwd_op(v_h, 1e-5, True)
    dv_op = g28a.g28_v_rmsnorm_bwd_op(dy_f, v_h, rstd_real, 1e-5)
    dv_ref = g28a._v_rmsnorm_bwd_eager(dy_f.to(torch.float16), v_h, 1e-5, rstd=rstd_real)
    assert torch.equal(dv_op, dv_ref)

    rstd_zero = torch.zeros((14,), dtype=torch.float32)
    dv_zero = g28a.g28_v_rmsnorm_bwd_op(dy_f, v_h, rstd_zero, 1e-5)
    assert float(dv_zero.abs().max().item()) == 0.0
    dv_empty = g28a.g28_v_rmsnorm_bwd_op(dy_f, v_h, torch.empty((0,), dtype=torch.float32), 1e-5)
    assert float(dv_empty.abs().max().item()) > 0.01

    x_h = torch.randn(14, 16, dtype=torch.float16)
    _, sc_real = g28a.g28_yg_softcap_fwd_op(x_h, 8.0, True)
    dx_op = g28a.g28_yg_softcap_bwd_op(dy_f, x_h, sc_real, 8.0)
    dx_ref = g28a._yg_softcap_bwd_eager(dy_f.to(torch.float16), x_h, 8.0, scale=sc_real)
    assert torch.equal(dx_op, dx_ref)

    sc_zero = torch.zeros((14,), dtype=torch.float32)
    dx_zero = g28a.g28_yg_softcap_bwd_op(dy_f, x_h, sc_zero, 8.0)
    assert float(dx_zero.abs().max().item()) == 0.0
    dx_empty = g28a.g28_yg_softcap_bwd_op(dy_f, x_h, torch.empty((0,), dtype=torch.float32), 8.0)
    assert float(dx_empty.abs().max().item()) > 0.01

    # 2. Exact PyTorch autograd FP32 operation order on `[80, 127]` seed 13 (`Astra P2-5`: `0` mismatches!)
    torch.manual_seed(13)
    x32 = torch.randn(80, 127, dtype=torch.float32, requires_grad=True)
    dy32 = torch.randn(80, 127, dtype=torch.float32)
    inv_c2 = 1.0 / 64.0
    y32_ref = x32 * torch.rsqrt(1.0 + x32.square().mean(dim=-1, keepdim=True) * inv_c2)
    (gx32_ref,) = torch.autograd.grad(y32_ref, x32, dy32)
    y32_op = g28a.g28a_yg_softcap(x32, 8.0)
    (gx32_op,) = torch.autograd.grad(y32_op, x32, dy32)
    assert torch.equal(y32_op, y32_ref)
    assert torch.equal(gx32_op, gx32_ref)

    # 3. Stock FV3 `FlashAttention3D(use_v_rmsnorm=True)` `V=3, eps=1`: eager == `make_fx` == `fullgraph=True` (`0.948683`)
    if not _is_fv3_second_opt():
        return
    fa = FlashAttention3D(
        64,
        n_heads=2,
        n_kv_heads=2,
        head_dim=32,
        use_3d_rope=False,
        qk_norm=False,
        use_v_rmsnorm=True,
        rms_norm_eps=1.0,
        has_kv_proj=False,
        use_out_proj=False,
        backend="pytorch",
    ).eval()
    q = torch.zeros((1, 4, 2, 32), dtype=torch.float32)
    k = torch.zeros((1, 4, 2, 32), dtype=torch.float32)
    v = torch.full((1, 4, 2, 32), 3.0, dtype=torch.float32)
    expected_val = 3.0 / (10.0 ** 0.5)  # 0.948683298...

    with g28a.install_g28a_flagship_v3_compat(fa):
        out_eager = fa._forward_from_qkv(q, k, v, B=1, L=4, thw=(1, 2, 2), is_5d=False)
        assert abs(float(out_eager[0, 0, 0].item()) - expected_val) < 1e-6

        def _trace_fn(qf: torch.Tensor, kf: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
            return fa._forward_from_qkv(qf, kf, vf, B=1, L=4, thw=(1, 2, 2), is_5d=False)

        gm = make_fx(_trace_fn, tracing_mode="fake")(q, k, v)
        vnorm_nodes = [
            n for n in gm.graph.nodes if n.op == "call_function" and "v_rmsnorm_fwd" in str(n.target)
        ]
        assert len(vnorm_nodes) == 1, f"Expected 1 v_rmsnorm_fwd node in make_fx graph, got {len(vnorm_nodes)}"
        out_fx = gm(q, k, v)
        assert torch.allclose(out_fx, out_eager, atol=1e-6)

        for backend_nm in ("eager", "aot_eager"):
            torch._dynamo.reset()
            comp_fn = torch.compile(_trace_fn, backend=backend_nm, fullgraph=True)
            vq = q.detach().clone().requires_grad_(True)
            vk = k.detach().clone().requires_grad_(True)
            vv = (v + torch.linspace(-0.5, 0.5, 32)).detach().clone().requires_grad_(True)
            out_c = comp_fn(vq, vk, vv)
            (out_c.square().mean()).backward()
            vq_r = vq.detach().clone().requires_grad_(True)
            vk_r = vk.detach().clone().requires_grad_(True)
            vv_r = vv.detach().clone().requires_grad_(True)
            out_r = _trace_fn(vq_r, vk_r, vv_r)
            (out_r.square().mean()).backward()
            assert torch.allclose(out_c, out_r, atol=1e-6)
            assert vv.grad is not None and vv_r.grad is not None and torch.allclose(vv.grad, vv_r.grad, atol=1e-6)
        torch._dynamo.reset()


def test_cpu_v3_mask_fake_cache_cleanup_canonical_and_a1_a2_seam() -> None:
    """`Astra P1-2, P1-3, P2-1, P2-2`: `FakeTensorMode` mask cache, 1 cleanup record/block, canonical-only, & `A1+A2`."""
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from second_opt.vos.models import VOSHybridBlock

    # 1. `P2-1`: Arbitrary non-canonical `[2, 1, 18, 10]` all-False mask MUST NOT be silently replaced!
    bad_mask = torch.zeros((2, 1, 18, 10), dtype=torch.bool)
    with pytest.raises(ValueError):
        g28a._reconcile_asym_causal_mask(
            bad_mask, L_q=18, L_kv=13, thw=(2, 3, 3), n_prefix_tokens=0, device=torch.device("cpu")
        )
    bad_1x1 = torch.zeros((1, 1, 18, 10), dtype=torch.bool)
    with pytest.raises(ValueError):
        g28a._reconcile_asym_causal_mask(
            bad_1x1, L_q=18, L_kv=13, thw=(2, 3, 3), n_prefix_tokens=0, device=torch.device("cpu")
        )

    if not _is_fv3_second_opt():
        return

    blk = VOSHybridBlock(
        64,
        128,
        "A",
        (4, 4, 4),
        head_dim=32,
        use_3d_rope=False,
        causal_temporal=True,
        asym_kv_pool=True,
        asym_kv_min_hw=1,
    ).eval()

    with g28a.install_g28a_flagship_v3_compat(blk):
        # 2. `P1-3`: Prime real mask cache, then enter `FakeTensorMode` and run masked op -> no real/fake mismatch!
        real_m = blk._get_block_causal_mask(3, 16, "cpu", n_prefix_tokens=2, kv_hw=4)
        assert not isinstance(real_m, FakeTensor) and tuple(real_m.shape) == (1, 1, 50, 26)
        with FakeTensorMode() as fake_mode:
            fake_scores = torch.zeros((1, 2, 50, 26), device="cpu")
            fake_m = blk._get_block_causal_mask(3, 16, "cpu", n_prefix_tokens=2, kv_hw=4)
            assert isinstance(fake_m, FakeTensor) and fake_m.fake_mode is fake_mode
            out_fake = fake_scores.masked_fill(~fake_m, -1e9)
            assert isinstance(out_fake, FakeTensor)

        # 3. `P2-2`: Alternating two shapes 90 times on one live block keeps `<= 1` cleanup record!
        for step_i in range(90):
            kh = 4 if (step_i % 2 == 0) else 8
            _ = blk._get_block_causal_mask(3, 16, "cpu", n_prefix_tokens=2, kv_hw=kh)
        assert len(g28a._GLOBAL_SHIMS["causal_cache_refs"]) == 1

    # 4. `P1-2`: `A1 + A2` in BOTH install orders at `T=1, HW=4, R=1, kv_hw=2` AND `T=3, H=1, W=17, stride=2, R in {0, 2}`!
    from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as g28a2

    for a1_first in (True, False):
        blk_pair = VOSHybridBlock(
            64,
            128,
            "A",
            (4, 4, 4),
            head_dim=32,
            use_3d_rope=False,
            causal_temporal=True,
            asym_kv_pool=True,
            asym_kv_min_hw=1,
        ).eval()
        if a1_first:
            h1 = g28a.install_g28a_flagship_v3_compat(blk_pair)
            h2 = g28a2.install_g28a2_causal(blk_pair)
        else:
            h2 = g28a2.install_g28a2_causal(blk_pair)
            h1 = g28a.install_g28a_flagship_v3_compat(blk_pair)
        try:
            # (a) `T=1, HW=4, R=1, kv_hw=2` -> `5x5` descriptor & projected K width 5
            d_t1 = blk_pair._get_block_causal_mask(1, 4, "cpu", n_prefix_tokens=1, kv_hw=2)
            assert tuple(d_t1.shape) == (1, 1, 5, 5) and int(d_t1.khw) == 4
            assert tuple(g28a2.dense_block_causal_mask(d_t1, "cpu").shape) == (1, 1, 5, 5)
            assert g28a2.staircase_frame_ranges(d_t1.T, d_t1.HW, d_t1.khw, d_t1.R) == [(0, 5, 5)]
            q1 = torch.randn(1, 5, 2, 32)
            k1 = torch.randn(1, 5, 2, 32)
            v1 = torch.randn(1, 5, 2, 32)
            o_t1 = blk_pair.mixer._forward_from_qkv(
                q1, k1, v1, B=1, L=5, thw=(1, 2, 2), is_5d=False, attn_mask=d_t1, n_prefix_tokens=1
            )
            assert tuple(o_t1.shape) == (1, 5, 64)

            # (b) `T=3, H=1, W=17, stride=2` (`floor = (1//2)*(17//2) = 0`, actual `ceil = 1 * 9 = 9`) for `R=0` & `R=2`
            for R_val in (0, 2):
                floor_khw = (1 // 2) * (17 // 2)
                assert floor_khw == 0
                d_1x17 = blk_pair._get_block_causal_mask(3, 17, "cpu", n_prefix_tokens=R_val, kv_hw=floor_khw)
                L_q = R_val + 3 * 17
                L_kv = R_val + 17 + 2 * 9
                qo = torch.randn(1, L_q, 2, 32)
                ko = torch.randn(1, L_kv, 2, 32)
                vo = torch.randn(1, L_kv, 2, 32)
                o_odd = blk_pair.mixer._forward_from_qkv(
                    qo, ko, vo, B=1, L=L_q, thw=(3, 1, 17), is_5d=False, attn_mask=d_1x17, n_prefix_tokens=R_val
                )
                ref_dense = g28a._build_ufv3_1_asym_causal_mask(3, 17, 9, R_val, torch.device("cpu"))
                o_ref = blk_pair.mixer._forward_from_qkv(
                    qo, ko, vo, B=1, L=L_q, thw=(3, 1, 17), is_5d=False, attn_mask=ref_dense, n_prefix_tokens=R_val
                )
                assert torch.allclose(o_odd, o_ref, atol=1e-6)
        finally:
            if a1_first:
                h2.uninstall()
                h1.uninstall()
            else:
                h1.uninstall()
                h2.uninstall()


def test_cpu_v3_corrupt_ddp_broadcast_inference_mfbank_dtype_and_linear_isolation() -> None:
    """`Astra P1-4, P1-5, P1-6`: 2-rank DDP broadcast freshness, inference `.fill_()`, BF16 `w_prev`, & `nn.Linear` isolation."""
    if not _is_fv3_second_opt():
        return
    import multiprocessing as mp
    import socket
    from second_opt.vos import models as _vm
    from second_opt.vos.models import DecoderIterCorr2Pass, SelfBootstrappedMultiFrameBank

    # 1. `P1-6`: Installing A1 on an unrelated `nn.Linear` MUST NOT alter an uninstalled model's corruption RNG behavior!
    uninst_ic2 = DecoderIterCorr2Pass(16, c_corr=8, radius=1, mem_corrupt_prob=0.25).train()
    with torch.no_grad():
        uninst_ic2._buffers["_mem_corrupt_prob_buf"].fill_(0.0)
    f4_in = torch.randn(4, 16, 8, 8)
    pm_in = torch.ones(2, 1, 8, 8)
    occ_in = torch.zeros(2, 2, 1)

    torch.manual_seed(4242)
    rng0_pre = torch.get_rng_state()
    _ = uninst_ic2(f4_in, pm_in, occ_in, B=2, T=2)
    rng0_post = torch.get_rng_state()
    adv_before = not bool(torch.equal(rng0_pre, rng0_post))
    assert adv_before is True

    unrelated_lin = nn.Linear(4, 4)
    with g28a.install_g28a_flagship_v3_compat(unrelated_lin):
        torch.manual_seed(4242)
        rng1_pre = torch.get_rng_state()
        _ = uninst_ic2(f4_in, pm_in, occ_in, B=2, T=2)
        rng1_post = torch.get_rng_state()
        assert torch.equal(rng0_post, rng1_post), "Installing A1 on nn.Linear changed uninstalled IC2 RNG sequence!"

    # 2. `P1-4` (a): `inference_mode` buffer `.fill_(1.0)` reuses `_version == -1` sentinel -> must report nonzero!
    with torch.inference_mode():
        inf_pb = torch.zeros((), dtype=torch.float32)
    g28a._register_leased_prob_buf(inf_pb)
    try:
        assert g28a._lookup_eager_prob_is_zero(inf_pb) is True
        with torch.inference_mode():
            inf_pb.fill_(1.0)
        assert inf_pb.is_inference()
        assert g28a._lookup_eager_prob_is_zero(inf_pb) is False
    finally:
        g28a._unregister_leased_prob_buf(inf_pb)

    # 3. `P1-4` (b): Real 2-rank CPU `gloo` `dist.broadcast` (`_sync_buffers` does NOT bump `_version` on rank 1!)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=_ddp_cpu_prob_broadcast_worker, args=(r, 2, port, out_q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    results = [out_q.get(timeout=45) for _ in range(2)]
    for p in procs:
        p.join(timeout=45)
        assert p.exitcode == 0
    by_rank = {r["rank"]: r for r in results}
    assert by_rank[1]["ver_before"] == 0 and by_rank[1]["ver_after"] == 0
    for rk in (0, 1):
        assert by_rank[rk]["val"] == 1.0
        assert by_rank[rk]["pre_zero"] is True
        assert by_rank[rk]["post_zero"] is False
        assert by_rank[rk]["rng_advanced"] is True and by_rank[rk]["corrupted"] is True

    # 4. `P1-5`: Compiled `MFBank` (`B=1`, channels-last, BF16 `conf`, `p=0` and `p=1`) returns BF16 `w_prev`/`w_best` & FP32 `keep_prev`!
    mfb = SelfBootstrappedMultiFrameBank(32, c_mf=16, mem_corrupt_prob=0.0, causal_best=True).train()
    with g28a.install_g28a_flagship_v3_compat(mfb):
        mid_ml = torch.randn(3, 1, 8, 8).to(memory_format=torch.channels_last).view(1, 3, 8, 8)
        m0_a = torch.ones(1, 8, 8, dtype=torch.bfloat16)
        m0_m = torch.ones(1, 8, 8, dtype=torch.bfloat16)
        conf_bf = torch.full((1, 3), 0.8, dtype=torch.bfloat16, requires_grad=True)
        tp_i = torch.tensor([[0, 0, 1]], dtype=torch.long)
        tb_i = torch.tensor([[0, 0, 1]], dtype=torch.long)
        gyx = mfb._get_ptr_grid_yx(8, 8, torch.device("cpu"))

        def _call_mfc(cf: torch.Tensor):
            with g28a._corrupt_owner_scope(True):
                return _vm._corrupt_mfbank_memory(
                    mid_ml, m0_a, m0_m, cf, tp_i, tb_i, mfb._buffers["_mem_corrupt_prob_buf"],
                    grid_yx=gyx, return_keep_prev=True,
                )

        torch._dynamo.reset()
        c_mfc = torch.compile(_call_mfc, backend="aot_eager")
        for p_v in (0.0, 1.0):
            mfb.set_mem_corrupt_prob(p_v)
            _mm, _tp, _tb, wp_c, wb_c, kp_c = c_mfc(conf_bf)
            assert wp_c.dtype == torch.bfloat16 and wb_c.dtype == torch.bfloat16
            assert kp_c.dtype == torch.float32
        torch._dynamo.reset()


def test_cpu_v3_router_class_override_swiglu_dp_replica_and_plan_keepalive() -> None:
    """`Astra P1-7, P1-8, P1-9, P1-10`: class `_router_logits`, `SwiGLUMLP` DP replica guard, plan keepalive, & param swap."""
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE
    from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_mxfp8_dualquant_dswiglu_sm103 as g27a

    # 1. `P1-7`: Replacing `VideoGroupedMoE._router_logits` on the class MUST classify as `"foreign"`!
    gm = VideoGroupedMoE(d_model=64, groups=2, experts_per_group=4, top_k=1, expert_ffn=32, shared_ffn=32)
    orig_cls_rtr = VideoGroupedMoE.__dict__["_router_logits"]
    try:
        assert g28a._g28a_classify_router_logits(gm) in ("stock_ae84b63", "walnut_stabv1")

        def _custom_cls_router(self_m: Any, x2: torch.Tensor):
            return orig_cls_rtr(self_m, x2)

        VideoGroupedMoE._router_logits = _custom_cls_router  # type: ignore[method-assign]
        assert g28a._g28a_classify_router_logits(gm) == "foreign"
    finally:
        VideoGroupedMoE._router_logits = orig_cls_rtr  # type: ignore[method-assign]

    # 2. `P1-8`: `SwiGLUMLP` `_replicate_for_data_parallel()` replica retains precision guard while installed and releases on uninstall!
    sw = SwiGLUMLP(64, 128)
    sw._nvfp4_enabled = True  # type: ignore[attr-defined]
    sw._nvfp4_active = True  # type: ignore[attr-defined]
    h_sw = g28a.install_g28a_flagship_v3_compat(sw)
    try:
        rep = sw._replicate_for_data_parallel()
        assert g27a._has_any_hooks(sw) is True
        assert g27a._has_any_hooks(rep) is True
    finally:
        h_sw.uninstall()
    assert g27a._has_any_hooks(sw) is False
    assert g27a._has_any_hooks(rep) is False

    # 3. `P1-9`: Externally retained `plan` keeps `_PLAN_GRAPH_KEEPALIVE` payload alive across child `ca` GC & handle uninstall!
    class _DummyPlan:
        def __init__(self) -> None:
            self.cg_graph = object()
            self.cg_key = ("dummy",)
            self.warmed_streams: set[int] = {1}

    retained_plan = _DummyPlan()
    payload_marker = {"scratch": torch.zeros(4)}
    w_payload = weakref.ref(payload_marker["scratch"])
    p_tmp = nn.Parameter(torch.ones(4))
    ca_tmp = CautiousAdamW([p_tmp], lr=1e-3)
    h_ca = g28a.install_g28a_flagship_v3_compat(optimizer=ca_tmp)
    g28a._pin_plan_schedule_keepalive(retained_plan, payload_marker)
    del payload_marker
    # Simulate child optimizer losing its `_fast_plan` reference and getting GC'd while `retained_plan` stays alive externally!
    del ca_tmp, p_tmp
    gc.collect()
    h_ca.uninstall()
    gc.collect()
    assert id(retained_plan) in g28a._PLAN_GRAPH_KEEPALIVE and w_payload() is not None
    retained_pid = id(retained_plan)
    del retained_plan
    gc.collect()
    assert retained_pid not in g28a._PLAN_GRAPH_KEEPALIVE and w_payload() is None

    # 4. `P1-10`: In-place parameter replacement in `param_groups[0]["params"]` without changing group length invalidates `_fast_plan`!
    p_old = nn.Parameter(torch.ones(8, dtype=torch.float32))
    p_new = nn.Parameter(torch.full((8,), 2.0, dtype=torch.float32))
    ca_swap = CautiousAdamW([p_old], lr=1e-2)

    class _FakeFastPlan:
        def __init__(self, p_list: list[nn.Parameter]) -> None:
            self.n_groups = 1
            self.all_params = tuple(p_list)
            self.group_flags = ((0, True, True, 1),)
            self.cg_graph = object()
            self.cg_key = ("k",)
            self.warmed_streams = {0}

    ca_swap._fast_plan = _FakeFastPlan([p_old])  # type: ignore[attr-defined]
    with g28a.install_g28a_flagship_v3_compat(optimizer=ca_swap):
        p_old.grad = None
        p_new.grad = torch.ones_like(p_new)
        ca_swap.param_groups[0]["params"][0] = p_new
        ca_swap.step()
        assert ca_swap._fast_plan is None or p_new in getattr(ca_swap._fast_plan, "all_params", ())
        assert p_new in ca_swap.state and not torch.equal(p_new.detach(), torch.full((8,), 2.0))


class _HookEchoDec(nn.Module):
    def forward(self, x: Any) -> Any:
        return x


class _HookTeacherMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.decoder = _HookEchoDec()
        self.load_hook_hits = 0

    def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
        _ = (prompt, return_aux)
        return {"mask_logits": self.decoder(frames * self.scale)}


def _caller_dec_double_hook(_mod: nn.Module, inputs: tuple[Any, ...]):
    return (inputs[0] * 2.0,)


def _caller_load_post_hook(mod: nn.Module, _incomp: Any) -> None:
    mod.load_hook_hits += 1  # type: ignore[attr-defined]


def test_cpu_v3_teacher_inference_hyena_close_hooks_rng_and_selfkd_contract() -> None:
    """`Astra P1-11, P1-14..18, P2-9, P2-10`: inference Hyena teacher, safe `close()`, caller hooks, RNG, & SelfKD contract."""
    import concurrent.futures
    import pickle

    # 1. `P1-14` + `P1-15`: Inference-created trainable `nn.Linear`, overlapping teacher rejection, & retry-safe lease release!
    with torch.inference_mode():
        inf_lin = nn.Linear(4, 4)
    assert inf_lin.weight.is_inference() and inf_lin.weight.requires_grad

    class _LinWrap(nn.Module):
        def __init__(self, l_mod: nn.Module) -> None:
            super().__init__()
            self.lin = l_mod
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": self.lin(frames)}

    wrap_inf = _LinWrap(inf_lin).train()
    assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 0
    t_inf = g28a.G28FastFlagshipV3Teacher(wrap_inf, use_static_mxfp8=True, use_compile=False, use_cudagraph=False)
    assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 1
    # `P1-15`: Second overlapping teacher on the same `wrap_inf` MUST raise `RuntimeError` before mutating!
    with pytest.raises(RuntimeError, match="already owns this model"):
        _ = g28a.G28FastFlagshipV3Teacher(wrap_inf, use_static_mxfp8=False, use_compile=False)
    o_inf, _ = t_inf.forward_teacher(torch.ones(2, 4), torch.ones(2, 4))
    assert not o_inf["mask_logits"].is_inference()
    # `update_from_ema` on inference-created teacher (`P1-11`)
    sd_upd = {k: torch.full_like(v.detach(), 0.5) for k, v in t_inf.model.state_dict().items()}
    t_inf.update_from_ema(sd_upd)
    t_inf.close()
    assert g28a._STATIC_MXFP8_HOOK_STATE["refs"] == 0
    assert wrap_inf.training is True
    assert wrap_inf.lin.weight.requires_grad is True

    # 2. `P2-10`: `channels_last` conv layout & `_channels_last_input` restoration on `close()`
    class _ConvModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 3, padding=1)
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": self.conv(frames)}

    cm = _ConvModel().train()
    orig_conv_stride = cm.conv.weight.stride()
    assert orig_conv_stride == (27, 9, 3, 1)
    with g28a.G28FastFlagshipV3Teacher(cm, use_static_mxfp8=False, use_compile=False) as t_cm:
        with torch.no_grad():
            t_cm.model.conv.weight.data = t_cm.model.conv.weight.detach().contiguous(memory_format=torch.channels_last)
            t_cm.model._channels_last_input = True  # type: ignore[attr-defined]
            assert t_cm.model.conv.weight.stride() == (27, 1, 9, 3)
    assert cm.conv.weight.stride() == orig_conv_stride
    assert "_channels_last_input" not in cm.__dict__
    assert cm.training is True and cm.conv.weight.requires_grad is True

    # 3. `P1-16`: Caller `decoder._forward_pre_hooks` & `_load_state_dict_post_hooks` survive `deepcopy` and `pickle`!
    hm = _HookTeacherMod()
    hm.decoder.register_forward_pre_hook(_caller_dec_double_hook)
    hm.register_load_state_dict_post_hook(_caller_load_post_hook)
    with g28a.G28FastFlagshipV3Teacher(hm, use_static_mxfp8=False, use_compile=False, capture_feat_tap=True) as t_src:
        x_one = torch.ones((1, 2), dtype=torch.float32)
        o_src, _ = t_src.forward_teacher(x_one, x_one)
        assert float(o_src["mask_logits"][0, 0].item()) == 4.0
        with copy.deepcopy(t_src) as t_dc:
            o_dc, _ = t_dc.forward_teacher(x_one, x_one)
            assert float(o_dc["mask_logits"][0, 0].item()) == 4.0
            hits_pre = int(t_dc.model.load_hook_hits)
            t_dc.update_from_ema(t_src.model.state_dict())
            assert int(t_dc.model.load_hook_hits) == hits_pre + 1
        with pickle.loads(pickle.dumps(t_src)) as t_pk:
            o_pk, _ = t_pk.forward_teacher(x_one, x_one)
            assert float(o_pk["mask_logits"][0, 0].item()) == 4.0

    # 4. `P1-17`: Teacher execution MUST NOT rewind process-wide RNG across concurrent student draws!
    torch.manual_seed(123)
    enter_ev = threading.Event()
    exit_ev = threading.Event()

    class _SlowEvalMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor(1.0))
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            enter_ev.set()
            exit_ev.wait(timeout=5.0)
            return {"mask_logits": frames * self.w}

    with g28a.G28FastFlagshipV3Teacher(_SlowEvalMod(), use_static_mxfp8=False, use_compile=False) as t_rng:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(t_rng.forward_teacher, torch.ones(1, 2), torch.ones(1, 2))
            assert enter_ev.wait(timeout=5.0)
            draw_during = float(torch.rand(1).item())
            exit_ev.set()
            _ = fut.result(timeout=5.0)
            draw_after = float(torch.rand(1).item())
        assert draw_during != draw_after, f"Global RNG was rewound by teacher exit ({draw_during} == {draw_after})!"

    # 5. `P2-9`: Exact `SelfKDTeacherHandle` contract (boolean prompt + BF16 policy, `teacher_tap_capture`, no `pre_occ_logits`)
    class _EchoPromptMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = _HookEchoDec()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = return_aux
            _ = self.decoder([frames])
            return {
                "mask_logits": prompt,
                "occ_logits": frames[:, :1].mean(dim=(-1, -2)),
                "pre_occ_logits": frames[:, :1].mean(dim=(-1, -2)),
            }

    bf16_cfg = g28a._make_default_self_kd_cfg(capture_feat_tap=True, default_teacher_dtype="bf16")
    with g28a.G28FastFlagshipV3Teacher(
        _EchoPromptMod(), use_static_mxfp8=False, use_compile=False, capture_feat_tap=True, cfg=bf16_cfg
    ) as t_echo:
        assert t_echo.teacher_tap_capture is not None
        f_echo = torch.randn(1, 2, 4, 4, dtype=torch.float32)
        p_bool = torch.tensor([[[[True, False], [False, True]]]])
        t_out_e, t_feat_e = t_echo.forward_teacher(f_echo, p_bool, amp_ctx_factory=contextlib.nullcontext)
        assert t_out_e["mask_logits"].dtype == torch.bfloat16
        assert set(t_out_e.keys()) == {"mask_logits", "occ_logits"}
        assert "pre_occ_logits" not in t_out_e
        assert isinstance(t_feat_e, torch.Tensor)

    # 6. `P1-11`: Compact FV3 CPU teacher built inside `torch.inference_mode()` invalidates `HyenaND3D.kernel_gen` on mutation!
    with torch.inference_mode():
        m_inf_fv3 = _build_compact_fv3_model(causal=False, fp8=False, mem_corrupt_prob=0.0).eval()
    f_cpu = torch.randn(1, 2, 3, 64, 64)
    p_cpu = (torch.rand(1, 1, 64, 64) > 0.5).float()
    with g28a.G28FastFlagshipV3Teacher(
        m_inf_fv3, use_static_mxfp8=False, use_compile=False, use_cudagraph=False
    ) as t_fv3_inf:
        o_before, _ = t_fv3_inf.forward_teacher(f_cpu, p_cpu)
        kg_name, kg_p = next(
            (n, p) for n, p in t_fv3_inf.model.named_parameters() if "kernel_gen" in n and p.ndim >= 2
        )
        assert not kg_p.is_inference()
        with torch.no_grad():
            kg_p.mul_(-3.0)
        o_after, _ = t_fv3_inf.forward_teacher(f_cpu, p_cpu)
        assert not torch.equal(o_before["mask_logits"], o_after["mask_logits"]), (
            f"Mutating {kg_name} left CPU teacher logits bitwise stale!"
        )


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_v3_teacher_amp_factory_capture_rollback_mxfp8_owner_and_atomic_ptx(tmp_path: Path) -> None:
    """`Astra P1-12, P1-13, P1-18, P1-19, P2-7, P2-8`: custom `amp_ctx_factory`, capture rollback, `-w` owner, & atomic PTX."""
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as _w13

    dev = torch.device("cuda", 0)

    # 1. `P1-12` + `P1-13`: Custom `amp_ctx_factory` bypass, nested Python config invalidation, & capture failure buffer rollback!
    class _ToySub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False)
            self.use_alt_scale = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.lin(x)
            return (y * 3.0) if self.use_alt_scale else y

    bad_calls_box = [0]

    class _ToyCGTeacherMod(nn.Module):
        def __init__(self, fail_for_batch_size: int = -1) -> None:
            super().__init__()
            self.sub = _ToySub()
            self.decoder = nn.Identity()
            self.register_buffer("call_counter", torch.zeros((), dtype=torch.int64))
            self.fail_for_batch_size = fail_for_batch_size

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            if self.fail_for_batch_size > 0 and int(frames.shape[0]) == self.fail_for_batch_size:
                bad_calls_box[0] += 1
                if bad_calls_box[0] == 1:
                    self.call_counter.fill_(1)
                if bad_calls_box[0] == 3:
                    raise RuntimeError("Simulated 3rd-forward CUDAGraph capture failure")
            return {"mask_logits": self.sub(frames)}

    # (a) `P1-13`: Failing on the 3rd forward (during CUDAGraph capture) rolls `call_counter` back to 0 and preserves prior graphs!
    m_fail = _ToyCGTeacherMod(fail_for_batch_size=4).to(dev)
    with g28a.G28FastFlagshipV3Teacher(
        m_fail, use_static_mxfp8=False, use_compile=False, use_cudagraph=True, max_cudagraph_shapes=1
    ) as t_fail:
        x_ok = torch.randn(2, 16, device=dev, dtype=torch.bfloat16)
        _ = t_fail.forward_teacher(x_ok, x_ok)
        assert t_fail.cudagraph_count == 1
        x_bad = torch.randn(4, 16, device=dev, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="Simulated 3rd-forward"):
            _ = t_fail.forward_teacher(x_bad, x_bad)
        assert int(t_fail.model.call_counter.item()) == 0
        # Pre-existing graph for `x_ok` MUST NOT have been evicted before replacement succeeded, AND must still replay!
        assert t_fail.cudagraph_count == 1
        replays_before = g28a.get_g28a_stats().get("teacher_cudagraph_replays", 0)
        _ = t_fail.forward_teacher(x_ok, x_ok)
        assert g28a.get_g28a_stats().get("teacher_cudagraph_replays", 0) == replays_before + 1

    # (b) `P1-12`: Custom `amp_ctx_factory` is ALWAYS invoked, and nested `sub.use_alt_scale` flag invalidates captured graph!
    m_cfg = _ToyCGTeacherMod(fail_for_batch_size=-1).to(dev)
    with g28a.G28FastFlagshipV3Teacher(
        m_cfg, use_static_mxfp8=False, use_compile=False, use_cudagraph=True
    ) as t_cfg:
        x_in = torch.ones((2, 16), device=dev, dtype=torch.bfloat16)
        o_def1, _ = t_cfg.forward_teacher(x_in, x_in)
        assert t_cfg.cudagraph_count == 1

        factory_hits = [0, 0]

        @contextlib.contextmanager
        def _fac_0():
            factory_hits[0] += 1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yield

        @contextlib.contextmanager
        def _fac_1():
            factory_hits[1] += 1
            with torch.amp.autocast("cuda", dtype=torch.float16):
                yield

        _ = t_cfg.forward_teacher(x_in, x_in, amp_ctx_factory=_fac_0)
        _ = t_cfg.forward_teacher(x_in, x_in, amp_ctx_factory=_fac_1)
        assert factory_hits == [1, 1]

        t_cfg.model.sub.use_alt_scale = True
        o_def2, _ = t_cfg.forward_teacher(x_in, x_in)
        assert torch.allclose(o_def2["mask_logits"], o_def1["mask_logits"] * 3.0, rtol=1e-2, atol=1e-2)

    # 2. `P1-18`: `_StaticMXFP8WeightCache` rejects storage-sharing foreign `nn.Parameter` AND negative `-w` (`is_neg()`) views!
    class _FP8OwnerProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.full((64, 64), 2.0, device=dev, dtype=torch.bfloat16))
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": frames}

    probe_m = _FP8OwnerProbe()
    with g28a.G28FastFlagshipV3Teacher(probe_m, use_static_mxfp8=True, use_compile=False, use_cudagraph=False) as t_own:
        tp = t_own.model.w
        shared_foreign_param = nn.Parameter(tp.data)
        neg_view = torch.neg(tp) if not (-tp).is_neg() else (-tp)
        # Force an actual unresolved `_neg_view` via `torch._neg_view` to test exact `is_neg()` rejection!
        neg_alias = torch._neg_view(tp)
        assert neg_alias.is_neg() and int(neg_alias.data_ptr()) == int(tp.data_ptr())
        assert t_own._mxfp8_cache._resolve_teacher_owner(tp) is not None
        assert t_own._mxfp8_cache._resolve_teacher_owner(shared_foreign_param) is None
        assert t_own._mxfp8_cache._resolve_teacher_owner(neg_alias) is None
        _ = neg_view

        with g28a._isolated_teacher_globals(dev, t_own._mxfp8_cache), torch.no_grad():
            q_pos, _, _, _ = _w13._impl_w13_mxfp8_quant_tma(tp, False, True, False, True)
            entries_after_tp = t_own.static_mxfp8_cache_entries
            assert entries_after_tp == 1
            _ = _w13._impl_w13_mxfp8_quant_tma(shared_foreign_param, False, True, False, True)
            assert t_own.static_mxfp8_cache_entries == 1
            q_neg, _, _, _ = _w13._impl_w13_mxfp8_quant_tma(neg_alias, False, True, False, True)
            assert t_own.static_mxfp8_cache_entries == 1
            assert float(q_pos.float().mean().item()) > 0.0 and float(q_neg.float().mean().item()) < 0.0

    # 3. `P1-19`, `P2-7`, `P2-8`: Atomic PTX publish preserves unrelated `sentinel` inode, rejects collisions, & reports barriers!
    ptx_dir = tmp_path / "ptx_atomic_gate"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    sentinel = ptx_dir / "sentinel.txt"
    sentinel.write_text("keep-me")
    ino_before = sentinel.stat().st_ino

    rep_ptx = g28a.compile_all_specializations(save_ptx_dir=ptx_dir)
    assert rep_ptx["spill_free"] and rep_ptx["atomic_free"] and rep_ptx["div64_free"]
    assert rep_ptx["divergent_barrier_free"] is True and rep_ptx["total_divergent_barriers"] == 0
    assert rep_ptx["total_barriers"] > 0 and rep_ptx["barrier_free"] is False
    assert rep_ptx["unverified_runtime_ptx"] == []
    assert sentinel.read_text() == "keep-me" and sentinel.stat().st_ino == ino_before

    # Collision check: a new directory with a pre-existing unrelated `.ptx` at output index `000_...` MUST raise `FileExistsError`!
    first_ptx_name = sorted(p.name for p in ptx_dir.glob("*.ptx"))[0]
    collide_dir = tmp_path / "ptx_collide"
    collide_dir.mkdir(parents=True, exist_ok=True)
    unrelated_ptx = collide_dir / first_ptx_name
    unrelated_ptx.write_text("user-owned-unrelated-file")
    with pytest.raises(FileExistsError):
        _ = g28a.compile_all_specializations(save_ptx_dir=collide_dir)
    assert unrelated_ptx.read_text() == "user-owned-unrelated-file"


# =============================================================================
# 3. `G28-A1 v4` Regression Gate (`#3178` 23 P1 + 5 P2 & `#3172` P2/P3)
# =============================================================================


@dataclasses.dataclass
class _NestedTupleCfgDC:
    tag: str = "a"
    scales: tuple[float, ...] = (1.0, 2.0)


def test_cpu_v4_asymkv_pooled_vnorm_nested_uninstalled_and_asym_kw_signatures() -> None:
    """`#3178 P1 #1, #2, #3`: pooled `AsymKVFlashAttention3D` `V-RMSNorm`, nested uninstalled isolation, & `(q,k,v)` kwargs."""
    if not _is_fv3_second_opt():
        return
    from torch.fx.experimental.proxy_tensor import make_fx
    from second_opt.vos.attention_3d import FlashAttention3D
    from gb300_speedup_lab.compile_stem.arch_speedups import AsymKVFlashAttention3D
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
        patch_fa3d_fused_fp8_sdpa,
        unpatch_fa3d_fused_fp8_sdpa,
    )
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_fp8sdpa_bwd_pad128_sm103 import install_g26a

    expected_v = 3.0 / (10.0 ** 0.5)  # 0.948683298...

    # 1. `P1 #1`: Pooled `AsymKVFlashAttention3D(use_v_rmsnorm=True, rms_norm_eps=1.0)` (`T=2, H=2, W=2`)
    base_fa = FlashAttention3D(
        64,
        n_heads=2,
        n_kv_heads=2,
        head_dim=32,
        use_3d_rope=False,
        qk_norm=False,
        use_v_rmsnorm=True,
        rms_norm_eps=1.0,
        use_out_proj=False,
        backend="pytorch",
    ).eval()
    with torch.no_grad():
        base_fa.wq.weight.zero_()
        base_fa.wk.weight.zero_()
        base_fa.wv.weight.zero_()
        if base_fa.wq.bias is not None:
            base_fa.wq.bias.zero_()
        if base_fa.wk.bias is not None:
            base_fa.wk.bias.zero_()
        if base_fa.wv.bias is not None:
            base_fa.wv.bias.fill_(3.0)
        else:
            base_fa.wv.weight[:, 0].fill_(3.0)

    asym_fa = AsymKVFlashAttention3D.from_flash_attention_3d(base_fa).eval()
    x_in = torch.zeros((1, 8, 64), dtype=torch.float32)
    if base_fa.wv.bias is None:
        x_in[:, :, 0] = 1.0

    with g28a.install_g28a_flagship_v3_compat(asym_fa):
        out_e = asym_fa(x_in, grid_thw=(2, 2, 2))
        assert abs(float(out_e[0, 0, 0].item()) - expected_v) < 1e-6

        def _asym_fn(xt: torch.Tensor) -> torch.Tensor:
            return asym_fa(xt, grid_thw=(2, 2, 2))

        gm = make_fx(_asym_fn, tracing_mode="fake", _allow_non_fake_inputs=True)(x_in)
        vn_nodes = [n for n in gm.graph.nodes if n.op == "call_function" and "v_rmsnorm_fwd" in str(n.target)]
        assert len(vn_nodes) == 1
        assert torch.allclose(gm(x_in), out_e, atol=1e-6)

        for b_nm in ("eager", "aot_eager"):
            torch._dynamo.reset()
            cfn = torch.compile(_asym_fn, backend=b_nm, fullgraph=True)
            xc = (x_in + torch.linspace(0.0, 0.2, 64)).detach().clone().requires_grad_(True)
            xr = xc.detach().clone().requires_grad_(True)
            oc = cfn(xc)
            oc.square().mean().backward()
            or_ = _asym_fn(xr)
            or_.square().mean().backward()
            assert torch.allclose(oc, or_, atol=1e-6)
            assert xc.grad is not None and xr.grad is not None and torch.allclose(xc.grad, xr.grad, atol=1e-6)
        torch._dynamo.reset()

    # 2. `P1 #2`: Nested uninstalled stock `FlashAttention3D` inside an installed module's `bhld_wo_fn` MUST normalize!
    fa_outer = FlashAttention3D(
        64, n_heads=2, n_kv_heads=2, head_dim=32, use_3d_rope=False, qk_norm=False,
        use_v_rmsnorm=True, rms_norm_eps=1.0, has_kv_proj=False, use_out_proj=True, backend="pytorch",
    ).eval()
    fa_inner_uninstalled = FlashAttention3D(
        64, n_heads=2, n_kv_heads=2, head_dim=32, use_3d_rope=False, qk_norm=False,
        use_v_rmsnorm=True, rms_norm_eps=1.0, has_kv_proj=False, use_out_proj=False, backend="pytorch",
    ).eval()
    q_s = torch.zeros((1, 4, 2, 32), dtype=torch.float32)
    k_s = torch.zeros((1, 4, 2, 32), dtype=torch.float32)
    v_s = torch.full((1, 4, 2, 32), 3.0, dtype=torch.float32)
    inner_seen: list[float] = []

    def _bhld_wo_probe(attn_bhld: torch.Tensor) -> torch.Tensor:
        o_in = fa_inner_uninstalled._forward_from_qkv(q_s, k_s, v_s, B=1, L=4, thw=(1, 2, 2), is_5d=False)
        inner_seen.append(float(o_in[0, 0, 0].item()))
        return attn_bhld.transpose(1, 2).reshape(1, 4, 64)

    with g28a.install_g28a_flagship_v3_compat(fa_outer):
        _ = fa_outer._forward_from_qkv(q_s, k_s, v_s, B=1, L=4, thw=(1, 2, 2), is_5d=False, bhld_wo_fn=_bhld_wo_probe)
    assert len(inner_seen) == 1 and abs(inner_seen[0] - expected_v) < 1e-6

    # 3. `P1 #3`: A1-first & S15/G26-A-first `_forward_from_asym_qkv(q=..., k=..., v=...)` keyword calls!
    qa = torch.zeros((1, 8, 2, 32), dtype=torch.float32)
    ka = torch.zeros((1, 5, 2, 32), dtype=torch.float32)
    va = torch.full((1, 5, 2, 32), 3.0, dtype=torch.float32)
    for stack_kind in ("s15", "g26a"):
        for a1_first in (True, False):
            base_f = FlashAttention3D(
                64, n_heads=2, n_kv_heads=2, head_dim=32, use_3d_rope=False, qk_norm=False,
                use_v_rmsnorm=True, rms_norm_eps=1.0, use_out_proj=False, backend="pytorch",
            ).eval()
            f_asym = FusedAsymKVFlashAttention3D.from_flash_attention_3d(base_f).eval()
            h_g26 = None
            h_a1 = None
            try:
                if a1_first:
                    h_a1 = g28a.install_g28a_flagship_v3_compat(f_asym)
                    if stack_kind == "s15":
                        patch_fa3d_fused_fp8_sdpa(f_asym)
                    else:
                        h_g26 = install_g26a(f_asym)
                else:
                    if stack_kind == "s15":
                        patch_fa3d_fused_fp8_sdpa(f_asym)
                    else:
                        h_g26 = install_g26a(f_asym)
                    h_a1 = g28a.install_g28a_flagship_v3_compat(f_asym)
                out_kw = f_asym._forward_from_asym_qkv(
                    q=qa, k=ka, v=va, B=1, L_q=8, thw=(2, 2, 2), kv_hw=(1, 1), is_5d=False
                )
                assert abs(float(out_kw[0, 0, 0].item()) - expected_v) < 1e-6
            finally:
                if h_g26 is not None:
                    h_g26.uninstall()
                if stack_kind == "s15":
                    unpatch_fa3d_fused_fp8_sdpa(f_asym)
                if h_a1 is not None:
                    h_a1.uninstall()


def test_cpu_v4_mask_compiled_rejection_symmetric_fake_and_stride3_per_axis() -> None:
    """`#3178 P1 #4, #5` & `#3172 P3-1`: compiled mask rejection, symmetric `FakeTensorMode`, & per-axis `s >= 3`."""
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from second_opt.vos.models import VOSHybridBlock
    from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as g28a2

    if not _is_fv3_second_opt():
        return

    blk = VOSHybridBlock(
        64, 128, "A", (4, 4, 4), head_dim=32, use_3d_rope=False, causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1
    ).eval()

    with g28a.install_g28a_flagship_v3_compat(blk):
        # 1. `P1 #5`: Symmetric `kv_hw=None` and `kv_hw=16` after real cache priming MUST return `FakeTensor` in `FakeTensorMode`!
        real_sym_none = blk._get_block_causal_mask(3, 16, "cpu")
        real_sym_eq = blk._get_block_causal_mask(3, 16, "cpu", kv_hw=16)
        assert not isinstance(real_sym_none, FakeTensor) and not isinstance(real_sym_eq, FakeTensor)
        with FakeTensorMode() as fmode:
            f_scores = torch.zeros((1, 2, 48, 48), device="cpu")
            fake_sym_none = blk._get_block_causal_mask(3, 16, "cpu")
            fake_sym_eq = blk._get_block_causal_mask(3, 16, "cpu", kv_hw=16)
            assert isinstance(fake_sym_none, FakeTensor) and fake_sym_none.fake_mode is fmode
            assert isinstance(fake_sym_eq, FakeTensor) and fake_sym_eq.fake_mode is fmode
            assert isinstance(f_scores.masked_fill(~fake_sym_none, -1e9), FakeTensor)
            assert isinstance(f_scores.masked_fill(~fake_sym_eq, -1e9), FakeTensor)

        # 2. `P1 #4`: Untrusted `[1, 1, 18, 10]` all-False mask with projected width `13` MUST raise in `make_fx` & `fullgraph=True`!
        q_m = torch.zeros((1, 18, 2, 32))
        k_m = torch.zeros((1, 13, 2, 32))
        v_m = torch.zeros((1, 13, 2, 32))
        bad_1x1 = torch.zeros((1, 1, 18, 10), dtype=torch.bool)

        def _call_untrusted(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, mt: torch.Tensor) -> torch.Tensor:
            return blk.mixer._forward_from_qkv(qt, kt, vt, B=1, L=18, thw=(2, 3, 3), is_5d=False, attn_mask=mt)

        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = _call_untrusted(q_m, k_m, v_m, bad_1x1)
        gm_untr = make_fx(_call_untrusted, tracing_mode="fake", _allow_non_fake_inputs=True)(q_m, k_m, v_m, bad_1x1)
        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = gm_untr(q_m, k_m, v_m, bad_1x1)
        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = make_fx(
                lambda qt, kt, vt: _call_untrusted(qt, kt, vt, bad_1x1),
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
            )(q_m, k_m, v_m)
        torch._dynamo.reset()
        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = torch.compile(_call_untrusted, backend="eager", fullgraph=True)(q_m, k_m, v_m, bad_1x1)
        torch._dynamo.reset()

        # `#3190 P1 #2` + `P2 #1`: Builder-produced `[1, 1, 18, 10]` mask zeroed in-place (`.zero_()`) MUST raise exact `ValueError`
        # across eager, `make_fx`, AND `torch.compile(..., fullgraph=True)` (both external & in-graph `.zero_()`)!
        zeroed_ext = blk._get_block_causal_mask(2, 9, "cpu", n_prefix_tokens=0, kv_hw=1)
        assert tuple(zeroed_ext.shape) == (1, 1, 18, 10)
        zeroed_ext.zero_()
        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = _call_untrusted(q_m, k_m, v_m, zeroed_ext)
        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = make_fx(lambda qt, kt, vt: _call_untrusted(qt, kt, vt, zeroed_ext), tracing_mode="fake", _allow_non_fake_inputs=True)(
                q_m, k_m, v_m
            )
        torch._dynamo.reset()
        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = torch.compile(_call_untrusted, backend="eager", fullgraph=True)(q_m, k_m, v_m, zeroed_ext)
        torch._dynamo.reset()

        def _call_zeroed_inside(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor) -> torch.Tensor:
            m_z = blk._get_block_causal_mask(2, 9, qt.device, n_prefix_tokens=0, kv_hw=1)
            m_z.zero_()
            return blk.mixer._forward_from_qkv(qt, kt, vt, B=1, L=18, thw=(2, 3, 3), is_5d=False, attn_mask=m_z)

        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = make_fx(_call_zeroed_inside, tracing_mode="fake", _allow_non_fake_inputs=True)(q_m, k_m, v_m)
        torch._dynamo.reset()
        with pytest.raises(ValueError, match="does not match projected K length"):
            _ = torch.compile(_call_zeroed_inside, backend="eager", fullgraph=True)(q_m, k_m, v_m)
        torch._dynamo.reset()

        # Meanwhile, trusted block-causal masks created inside `make_fx` / `torch.compile` reconcile cleanly!
        q_ok = torch.randn(1, 51, 2, 32)
        k_ok = torch.randn(1, 35, 2, 32)
        v_ok = torch.randn(1, 35, 2, 32)

        def _call_trusted(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor) -> torch.Tensor:
            m_tr = blk._get_block_causal_mask(3, 17, qt.device, n_prefix_tokens=0, kv_hw=0)
            return blk.mixer._forward_from_qkv(qt, kt, vt, B=1, L=51, thw=(3, 1, 17), is_5d=False, attn_mask=m_tr)

        gm_ok = make_fx(_call_trusted, tracing_mode="fake", _allow_non_fake_inputs=True)(q_ok, k_ok, v_ok)
        assert torch.allclose(gm_ok(q_ok, k_ok, v_ok), _call_trusted(q_ok, k_ok, v_ok), atol=1e-6)
        torch._dynamo.reset()
        c_ok = torch.compile(_call_trusted, backend="eager", fullgraph=True)(q_ok, k_ok, v_ok)
        assert torch.allclose(c_ok, _call_trusted(q_ok, k_ok, v_ok), atol=1e-6)
        torch._dynamo.reset()

    # 3. `#3172 P3-1` & `#3190 P1 #3`: Dynamic `s = 3` with NO matching `default_grid_thw` distinguishes `2x10` (`khw=4`) vs `1x20` (`khw=7`)!
    blk_s3 = VOSHybridBlock(
        64, 128, "A", (4, 4, 4), head_dim=32, use_3d_rope=False, causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1
    ).eval()
    blk_s3.mixer.asym_kv_stride = 3  # type: ignore[attr-defined]
    with g28a.install_g28a_flagship_v3_compat(blk_s3), g28a2.install_g28a2_causal(blk_s3):
        for H, W, exp_khw in ((2, 10, 4), (1, 20, 7)):
            d_s3 = blk_s3._get_block_causal_mask(3, H * W, "cpu", n_prefix_tokens=1, kv_hw=(H // 3) * (W // 3))
            assert int(d_s3.khw) == exp_khw and tuple(d_s3.shape) == (1, 1, 1 + 60, 1 + 20 + 2 * exp_khw)
            x_dyn = torch.randn(1, 3, H, W, 64)
            y_dyn = blk_s3(x_dyn)
            assert tuple(y_dyn.shape) == (1, 3, H, W, 64) and torch.isfinite(y_dyn).all()


def test_cpu_v4_dp_replica_bound_methods_lease_lifetime_and_fp64_softcap_parity() -> None:
    """`#3178 P1 #8, #9, #21` & `P2 #1, #2`: DP replica `MethodType`, replica lease lifetime, FP64 softcap, & 16B views."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    # 1. `P1 #8`: Caller-bound `__getstate__` `MethodType` survives on BOTH owner and `DataParallel` replica!
    gm = VideoGroupedMoE(d_model=64, groups=2, experts_per_group=4, top_k=1, expert_ffn=32, shared_ffn=32)

    def _custom_getstate(self_m: nn.Module) -> dict[str, Any]:
        d = dict(self_m.__dict__)
        d["_caller_marker"] = "preserved"
        return d

    gm.__getstate__ = types.MethodType(_custom_getstate, gm)  # type: ignore[method-assign]
    with g28a.install_g28a_flagship_v3_compat(gm):
        rep_gm = gm._replicate_for_data_parallel()
        assert gm.__getstate__().get("_caller_marker") == "preserved"
        assert rep_gm.__getstate__().get("_caller_marker") == "preserved"

    # 2. `P1 #9`: Replica membership drops immediately when owner uninstalls even while an unrelated `nn.Linear` stays leased!
    if _is_fv3_second_opt():
        from second_opt.vos.models import DecoderIterCorr2Pass

        ic2 = DecoderIterCorr2Pass(16, c_corr=8, radius=1, mem_corrupt_prob=0.25).train()
        with torch.no_grad():
            ic2._buffers["_mem_corrupt_prob_buf"].fill_(0.0)
        # `#3190 P2 #2`: Keep a strong local reference to `other_lin` so its lease stays genuinely alive!
        other_lin = nn.Linear(4, 4)
        h_lin = g28a.install_g28a_flagship_v3_compat(other_lin)
        try:
            h_ic2 = g28a.install_g28a_flagship_v3_compat(ic2)
            rep_ic2 = ic2._replicate_for_data_parallel()
            assert g28a._is_g28a_module_installed(other_lin) is True
            assert g28a._is_g28a_module_installed(ic2) is True
            assert g28a._is_g28a_module_installed(rep_ic2) is True
            h_ic2.uninstall()
            assert g28a._is_g28a_module_installed(other_lin) is True
            assert g28a._is_g28a_module_installed(ic2) is False
            assert g28a._is_g28a_module_installed(rep_ic2) is False
            f4_in = torch.randn(4, 16, 8, 8)
            pm_in = torch.ones(2, 1, 8, 8)
            occ_in = torch.zeros(2, 2, 1)
            torch.manual_seed(9191)
            _ = ic2(f4_in, pm_in, occ_in, B=2, T=2)
            rng_owner = torch.get_rng_state()
            torch.manual_seed(9191)
            _ = rep_ic2(f4_in, pm_in, occ_in, B=2, T=2)
            rng_rep = torch.get_rng_state()
            assert torch.equal(rng_owner, rng_rep)
        finally:
            h_lin.uninstall()

    # 3. `P1 #21`: FP64 `g28a_yg_softcap` backward at `x=[[1e6]], c=8.0` matches `5.12e-16` (NOT `4.04e-14` rounded FP32 scale)!
    x64 = torch.tensor([[1.0e6]], dtype=torch.float64, requires_grad=True)
    x64_ref = x64.detach().clone().requires_grad_(True)
    y64 = g28a.g28a_yg_softcap(x64, 8.0)
    y64_ref = x64_ref * torch.rsqrt(1.0 + x64_ref.square().mean(dim=-1, keepdim=True) / 64.0)
    (gx64,) = torch.autograd.grad(y64.sum(), x64)
    (gx64_ref,) = torch.autograd.grad(y64_ref.sum(), x64_ref)
    assert abs(float(gx64.item()) - float(gx64_ref.item())) <= 1e-27
    # `#3190 P1 #20`: Direct exported `g28_yg_softcap_fwd_op` + `g28_yg_softcap_bwd_op` in FP64 MUST also match `5.12e-16`!
    _, sc64_op = g28a.g28_yg_softcap_fwd_op(x64.detach(), 8.0, True)
    dx64_op = g28a.g28_yg_softcap_bwd_op(torch.ones_like(x64.detach()), x64.detach(), sc64_op, 8.0)
    assert abs(float(dx64_op.item()) - float(gx64_ref.item())) <= 1e-27

    # 4. `P2 #1` & `P2 #2`: 16-byte alignment on contiguous offset views + `FP64 dy` with `FP32 x` accumulation parity!
    base32 = torch.randn(5, 16, dtype=torch.float32)
    off32 = base32.view(-1)[1:65].view(4, 16)
    assert off32.is_contiguous() and (int(off32.data_ptr()) % 16 != 0)
    c32, _ = g28a._as_2d_last_contig(off32)
    assert int(c32.data_ptr()) % 16 == 0

    base16 = torch.randn(5, 16, dtype=torch.bfloat16)
    off16 = base16.view(-1)[1:65].view(4, 16)
    assert off16.is_contiguous() and (int(off16.data_ptr()) % 16 != 0)
    c16, _ = g28a._as_2d_last_contig(off16)
    assert int(c16.data_ptr()) % 16 == 0

    torch.manual_seed(31)
    x_f32 = torch.randn(80, 127, dtype=torch.float32)
    dy_f64 = torch.randn(80, 127, dtype=torch.float64)
    _, sc_f32 = g28a.g28_yg_softcap_fwd_op(x_f32, 8.0, True)
    dx_from_64 = g28a.g28_yg_softcap_bwd_op(dy_f64, x_f32, sc_f32, 8.0)
    dx_from_32 = g28a.g28_yg_softcap_bwd_op(dy_f64.to(torch.float32), x_f32, sc_f32, 8.0)
    assert torch.equal(dx_from_64, dx_from_32)


class _DoubleWeightLoadHookTeacherMod(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(1.0))
        self.decoder = _HookEchoDec()
        self.hook_cnt = 0

    def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
        _ = (prompt, return_aux)
        return {"mask_logits": self.decoder(frames * self.w)}


def _double_weight_on_load_post_hook(mod: nn.Module, _incomp: Any) -> None:
    mod.hook_cnt += 1  # type: ignore[attr-defined]
    with torch.no_grad():
        mod.w.mul_(2.0)  # type: ignore[attr-defined]


def test_cpu_v4_teacher_lifecycle_deepcopy_hooks_tied_weights_rope_and_selfkd_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """`#3178 P1 #10..15, #19, #20` & `P2 #4`: early-init lease, closed predecessor, retry `close()`, tied weights, RoPE, & dtype."""
    from second_opt.vos.attention_3d import FlashAttention3D

    # 1. `P1 #10`: Early `__init__` exception (`max_cudagraph_shapes=None`) MUST NOT poison `_ACTIVE_TEACHER_MODELS`!
    m_early = _DoubleWeightLoadHookTeacherMod()
    with pytest.raises(TypeError):
        _ = g28a.G28FastFlagshipV3Teacher(m_early, use_static_mxfp8=False, use_compile=False, max_cudagraph_shapes=None)  # type: ignore[arg-type]
    with g28a.G28FastFlagshipV3Teacher(m_early, use_static_mxfp8=False, use_compile=False) as t_retry:
        o_r, _ = t_retry.forward_teacher(torch.ones(1, 2), torch.ones(1, 2))
        assert float(o_r["mask_logits"][0, 0].item()) == 1.0

    # 2. `P1 #11`: Closed predecessor teacher `ta` CANNOT mutate successor teacher `tb`'s weights via `update_from_ema`!
    m_shared = _DoubleWeightLoadHookTeacherMod()
    ta = g28a.G28FastFlagshipV3Teacher(m_shared, use_static_mxfp8=False, use_compile=False)
    ta.close()
    with g28a.G28FastFlagshipV3Teacher(m_shared, use_static_mxfp8=False, use_compile=False) as tb:
        with pytest.raises(RuntimeError):
            ta.update_from_ema({"w": torch.tensor(7.0)})
        with pytest.raises(RuntimeError):
            _ = ta.forward_teacher(torch.ones(1, 2), torch.ones(1, 2))
        o_tb, _ = tb.forward_teacher(torch.ones(1, 2), torch.ones(1, 2))
        assert float(o_tb["mask_logits"][0, 0].item()) == 1.0

    # 3. `P1 #12`: Failed `close()` retains restoration record & lease so retry `close()` restores `requires_grad=True`!
    m_fail_close = _DoubleWeightLoadHookTeacherMod().train()
    tc = g28a.G28FastFlagshipV3Teacher(m_fail_close, use_static_mxfp8=False, use_compile=False)
    orig_set_rg = g28a._set_param_requires_grad_safe
    raised_once = [False]

    def _flaky_set_rg(p: torch.Tensor, req_g: bool) -> None:
        if not raised_once[0]:
            raised_once[0] = True
            raise RuntimeError("Simulated transient close() failure")
        orig_set_rg(p, req_g)

    monkeypatch.setattr(g28a, "_set_param_requires_grad_safe", _flaky_set_rg)
    with pytest.raises(RuntimeError, match="Simulated transient"):
        tc.close()
    monkeypatch.setattr(g28a, "_set_param_requires_grad_safe", orig_set_rg)
    tc.close()
    assert m_fail_close.w.requires_grad is True and m_fail_close.training is True

    # 4. `P1 #13`: Tied `inference_mode()`-created weights stay ONE shared `nn.Parameter` across `update_from_ema` & `close()`!
    with torch.inference_mode():
        l1 = nn.Linear(4, 4, bias=False)
        l2 = nn.Linear(4, 4, bias=False)
        l2.weight = l1.weight
    assert l1.weight is l2.weight and l1.weight.is_inference()

    class _TiedWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = l1
            self.l2 = l2
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": self.l2(self.l1(frames))}

    tw = _TiedWrap()
    with g28a.G28FastFlagshipV3Teacher(tw, use_static_mxfp8=False, use_compile=False) as t_tied:
        assert t_tied.model.l1.weight is t_tied.model.l2.weight
        sd_new = {k: torch.full_like(v.detach(), 0.25) for k, v in t_tied.model.state_dict().items()}
        t_tied.update_from_ema(sd_new)
        assert t_tied.model.l1.weight is t_tied.model.l2.weight
    assert tw.l1.weight is tw.l2.weight and tw.l1.weight.requires_grad is True

    # 5. `P1 #14`, `P1 #15`, & `P2 #4`: Nested dataclass tuple sig, `temporal_theta` RoPE table refresh, & `1x1` conv stride restore!
    class _RoPEAnd1x1TeacherMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fa = FlashAttention3D(
                64, n_heads=2, n_kv_heads=2, head_dim=32, use_3d_rope=True, qk_norm=False, backend="pytorch"
            )
            self.dc = _NestedTupleCfgDC(tag="init", scales=(1.0, 2.0))
            self.decoder = nn.Conv2d(3, 3, 1)

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            y = self.fa(frames, grid_thw=(2, 2, 2))
            return {"mask_logits": y * float(self.dc.scales[1])}

    from gb300_speedup_lab.compile_stem.regional_compile import patch_channels_last_1x1

    rm = _RoPEAnd1x1TeacherMod().train()
    assert rm.decoder.weight.stride() == (3, 1, 1, 1)
    x_rope = torch.linspace(-1.0, 1.0, 8 * 64).reshape(1, 8, 64)
    with g28a.G28FastFlagshipV3Teacher(rm, use_static_mxfp8=False, use_compile=False) as t_rp:
        patch_channels_last_1x1(t_rp.model)
        assert t_rp.model.decoder.weight.stride() == (3, 1, 3, 3)
        sig_a = t_rp._dependency_signature()
        t_rp.model.dc = _NestedTupleCfgDC(tag="init", scales=(1.0, 5.0))
        sig_b = t_rp._dependency_signature()
        assert sig_a != sig_b

        o_rp1, _ = t_rp.forward_teacher(x_rope, x_rope)
        if hasattr(t_rp.model.fa, "temporal_theta"):
            t_rp.model.fa.temporal_theta = 3.0
        else:
            t_rp.model.fa.rope_theta = 3.0
        o_rp2, _ = t_rp.forward_teacher(x_rope, x_rope)
        assert float((o_rp1["mask_logits"] - o_rp2["mask_logits"]).abs().max().item()) > 1e-3
    assert rm.decoder.weight.stride() == (3, 1, 1, 1)

    # 6. `P1 #19`: `copy.deepcopy(teacher)` MUST NOT invoke caller `load_state_dict` post-hooks (`hook_cnt == 0`, `w == 1.0`)!
    m_hk = _DoubleWeightLoadHookTeacherMod()
    m_hk.register_load_state_dict_post_hook(_double_weight_on_load_post_hook)
    with g28a.G28FastFlagshipV3Teacher(m_hk, use_static_mxfp8=False, use_compile=False) as t_orig:
        with copy.deepcopy(t_orig) as t_clone:
            assert t_orig.model.hook_cnt == 0 and t_clone.model.hook_cnt == 0
            assert float(t_orig.model.w.item()) == 1.0 and float(t_clone.model.w.item()) == 1.0
            t_clone.update_from_ema({"w": torch.tensor(1.0)})
            assert t_clone.model.hook_cnt == 1 and float(t_clone.model.w.item()) == 2.0

    # 7. `P1 #20`: Dtype-sensitive FP32-param model + BF16 policy + `bool` prompt + explicit FP32 output + ambient `inference_mode`!
    class _DtypeSensitiveSelfKDMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias_f32 = nn.Parameter(torch.tensor(0.001, dtype=torch.float32))
            self.decoder = _HookEchoDec()
            self.seen_prompt_dtype: torch.dtype | None = None

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = return_aux
            self.seen_prompt_dtype = prompt.dtype
            _ = self.decoder([frames])
            out32 = prompt.to(dtype=torch.float32) + self.bias_f32
            return {"mask_logits": out32, "occ_logits": out32.mean(dim=(-1, -2))}

    ds_mod = _DtypeSensitiveSelfKDMod()
    bf16_cfg = g28a._make_default_self_kd_cfg(capture_feat_tap=True, default_teacher_dtype="bf16")
    with g28a.G28FastFlagshipV3Teacher(
        ds_mod, use_static_mxfp8=False, use_compile=False, capture_feat_tap=True, cfg=bf16_cfg
    ) as t_ds:
        f_in = torch.ones((1, 1, 2, 2), dtype=torch.float32)
        p_bool = torch.tensor([[[[True, False], [False, True]]]])
        with torch.inference_mode():
            t_out_ds, t_ft_ds = t_ds.forward_teacher(f_in, p_bool, amp_ctx_factory=contextlib.nullcontext)
        assert ds_mod.seen_prompt_dtype == torch.bfloat16
        assert t_out_ds["mask_logits"].dtype == torch.float32
        assert abs(float(t_out_ds["mask_logits"][0, 0, 0, 0].item()) - 1.001) < 1e-7
        assert t_out_ds["mask_logits"].is_inference() is False
        assert isinstance(t_ft_ds, torch.Tensor) and t_ft_ds.is_inference() is False

        # Student autograd backward saving `t_out_ds["mask_logits"]` MUST succeed without inference-tensor error!
        s_pred = torch.zeros_like(t_out_ds["mask_logits"], requires_grad=True)
        ((s_pred - t_out_ds["mask_logits"]).square().mean()).backward()
        assert s_pred.grad is not None and torch.isfinite(s_pred.grad).all()


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_v4_corrupt_ddp_capture_mxfp8_cross_stream_ext_capture_and_ptx_perms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`#3178 P1 #6, #7, #14, #16, #17, #18, #22, #23`: 0-sync multi-rank, capture `p=0` RNG, cross-stream Event, & `0o755` PTX."""
    import stat

    dev = torch.device("cuda", 0)

    # 1. `P1 #6` & `P1 #7`: Multi-rank CUDA 0-sync + `sync_debug_mode("error")` + stream capture `IC2` `p=0` 0-RNG!
    if _is_fv3_second_opt():
        from second_opt.vos import models as _vm
        from second_opt.vos.models import DecoderIterCorr2Pass

        ic2_g = DecoderIterCorr2Pass(16, c_corr=8, radius=1, mem_corrupt_prob=0.0).to(dev).train()
        with g28a.install_g28a_flagship_v3_compat(ic2_g):
            pb_g = ic2_g._buffers["_mem_corrupt_prob_buf"]
            p1_g = torch.full((2, 3, 1, 8, 8), 0.5, device=dev, dtype=torch.float32)

            # (a) Recognized CUDA stream capture at `p = 0.0` advances RNG by `0`!
            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_cap):
                _ = _vm._corrupt_ic2_pass1_probs(p1_g, pb_g, noise_std=1.0)
            s_cap.synchronize()
            rng_pre_cap = torch.cuda.get_rng_state(dev)
            cg_ic2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg_ic2, stream=s_cap), g28a._corrupt_owner_scope(True):
                out_cap_ic2 = _vm._corrupt_ic2_pass1_probs(p1_g, pb_g, noise_std=1.0)
                _ = out_cap_ic2 + 0.0
            rng_post_cap = torch.cuda.get_rng_state(dev)
            assert torch.equal(rng_pre_cap, rng_post_cap)

            # (b) Multi-rank (`world_size=2`) under `set_sync_debug_mode("error")` executes `0` host syncs / `0` `.cpu()`!
            with monkeypatch.context() as mp:
                mp.setattr(g28a, "_is_multi_rank_dist", lambda: True)
                assert g28a._lookup_eager_prob_is_zero(pb_g) is None
                torch.cuda.synchronize()
                prev_sd = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    with g28a._corrupt_owner_scope(True):
                        out_mr = _vm._corrupt_ic2_pass1_probs(p1_g, pb_g, noise_std=1.0)
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sd)
            assert torch.equal(out_mr, p1_g)

    # 2. `P1 #14` & `P1 #17`: `allow_bf16_reduced_precision_reduction` graph key + transactional buffer rebind/list & 1x counter!
    rebind_fail_box = [0]

    class _RebindAndListMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False)
            self.decoder = nn.Identity()
            self.register_buffer("buf", torch.zeros((4,), dtype=torch.float32))
            self.log_list: list[int] = []

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            if int(frames.shape[0]) == 4:
                rebind_fail_box[0] += 1
                self.buf = torch.ones((4,), device=frames.device, dtype=torch.float32)
                self.log_list.append(rebind_fail_box[0])
                if rebind_fail_box[0] == 2:
                    raise RuntimeError("Simulated warmup #2 failure after buffer rebind & list append")
            return {"mask_logits": self.lin(frames)}

    m_rb = _RebindAndListMod().to(dev)
    with g28a.G28FastFlagshipV3Teacher(m_rb, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_rb:
        orig_buf_obj = t_rb.model.buf
        x2 = torch.randn(2, 16, device=dev, dtype=torch.bfloat16)
        _ = t_rb.forward_teacher(x2, x2)
        assert t_rb.cudagraph_count == 1

        # Toggling `allow_bf16_reduced_precision_reduction` captures a distinct graph (`P1 #14`)!
        prev_bf16_red = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = not prev_bf16_red
            _ = t_rb.forward_teacher(x2, x2)
            assert t_rb.cudagraph_count == 2
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_bf16_red

        x4_bad = torch.randn(4, 16, device=dev, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="Simulated warmup #2"):
            _ = t_rb.forward_teacher(x4_bad, x4_bad)
        assert t_rb.model.buf is orig_buf_obj and float(t_rb.model.buf.abs().max().item()) == 0.0
        assert t_rb.model.log_list == []
        rep_pre = g28a.get_g28a_stats().get("teacher_cudagraph_replays", 0)
        _ = t_rb.forward_teacher(x2, x2)
        assert g28a.get_g28a_stats().get("teacher_cudagraph_replays", 0) == rep_pre + 1

    class _PyCounterStatefulMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False)
            self.decoder = nn.Identity()
            self.py_calls = 0

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            self.py_calls += 1
            return {"mask_logits": self.lin(frames)}

    m_cnt = _PyCounterStatefulMod().to(dev)
    with g28a.G28FastFlagshipV3Teacher(m_cnt, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_cnt:
        x_c = torch.randn(2, 16, device=dev, dtype=torch.bfloat16)
        _ = t_cnt.forward_teacher(x_c, x_c)
        assert t_cnt.model.py_calls == 1 and t_cnt.cudagraph_count == 0

    # Also verify `use_compile=True, use_cudagraph=True` on compact FV3 model captures `cudagraph_count == 1` (`0` deepcopy blowup)!
    torch._dynamo.reset()
    m_comp_cg = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.0).to(dev).eval()
    f_ccg = torch.randn(1, 2, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    p_ccg = (torch.rand(1, 1, 64, 64, device=dev) > 0.5).to(torch.bfloat16)
    with g28a.G28FastFlagshipV3Teacher(
        m_comp_cg, use_static_mxfp8=True, fp8_sdpa_eval=True, use_compile=True, use_cudagraph=True
    ) as t_ccg:
        _ = t_ccg.forward_teacher(f_ccg, p_ccg)
        assert t_ccg.cudagraph_count == 1
    torch._dynamo.reset()

    # 3. `P1 #18`: Shared `_StaticMXFP8WeightCache` cross-stream producer readiness `Event` (`0` stale-zero race)!
    class _CacheParamHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones((64, 64), device=dev, dtype=torch.bfloat16))

    holder = _CacheParamHolder()
    cache = g28a._StaticMXFP8WeightCache()
    cache.refresh_param_ptrs(holder)
    s_prod = torch.cuda.Stream(device=dev)
    s_cons = torch.cuda.Stream(device=dev)
    z_pre = torch.zeros((64, 64), device=dev, dtype=torch.float32)
    z_aux = torch.zeros((1,), device=dev, dtype=torch.uint8)
    torch.cuda.synchronize()

    with torch.cuda.stream(s_prod):
        def _delayed_producer():
            torch.cuda._sleep(8_000_000)
            z_pre.fill_(3.0)
            return z_pre, z_aux, z_pre, z_aux

        _ = cache.get_or_quant_single(
            holder.w, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=_delayed_producer,
        )
    with torch.cuda.stream(s_cons):
        q_hit, _, _, _ = cache.get_or_quant_single(
            holder.w, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (_ for _ in ()).throw(AssertionError("Expected cache hit")),
        )
        read_on_cons = q_hit.clone()
    s_cons.synchronize()
    assert float(read_on_cons.min().item()) == 3.0

    # Also verify capturing on a fresh stream while another producer is STILL in-flight falls back safely (`0` capture error, `0` stale read)!
    s_cap_if = torch.cuda.Stream(device=dev)
    z_pre2 = torch.zeros((64, 64), device=dev, dtype=torch.float32)
    cache.clear()
    cache.refresh_param_ptrs(holder)
    torch.cuda.synchronize()
    with torch.cuda.stream(s_prod):
        def _delayed_producer2():
            torch.cuda._sleep(8_000_000)
            z_pre2.fill_(5.0)
            return z_pre2, z_aux, z_pre2, z_aux

        _ = cache.get_or_quant_single(
            holder.w, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=_delayed_producer2,
        )
    s_cap_if.wait_stream(torch.cuda.default_stream(dev))
    cg_if = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_if, stream=s_cap_if):
        q_if, _, _, _ = cache.get_or_quant_single(
            holder.w, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (holder.w.float() * 9.0, z_aux, holder.w.float() * 9.0, z_aux),
        )
        read_if = q_if.clone()
    cg_if.replay()
    torch.cuda.synchronize()
    assert float(read_if.min().item()) in (5.0, 9.0)

    # 4. `P1 #16`: External stream-capture path invalidates stale `HyenaND3D` filter after `is_inference()` param swap!
    m_ext = _build_compact_fv3_model(causal=False, fp8=False, mem_corrupt_prob=0.0).to(dev).eval()
    f_ext = torch.randn(1, 2, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    p_ext = (torch.rand(1, 1, 64, 64, device=dev) > 0.5).to(torch.bfloat16)
    with g28a.G28FastFlagshipV3Teacher(m_ext, use_static_mxfp8=False, use_compile=False, use_cudagraph=False) as t_ext:
        o_pre_ext, _ = t_ext.forward_teacher(f_ext, p_ext)
        # Replace a `kernel_gen` Linear weight with an `is_inference()` `nn.Parameter` scaled by `-3.0`!
        target_mod = None
        target_pnm = ""
        for sub_nm, sub_m in t_ext.model.named_modules():
            if "kernel_gen" in sub_nm:
                for pnm, pv in list(sub_m._parameters.items()):
                    if isinstance(pv, nn.Parameter) and pv.ndim >= 2:
                        target_mod = sub_m
                        target_pnm = pnm
                        break
            if target_mod is not None:
                break
        assert target_mod is not None
        old_kp = target_mod._parameters[target_pnm]
        with torch.inference_mode():
            inf_kp = nn.Parameter((old_kp.detach() * (-3.0)).clone(), requires_grad=False)
        assert inf_kp.is_inference()
        target_mod._parameters[target_pnm] = inf_kp
        try:
            with monkeypatch.context() as mp:
                mp.setattr(g28a, "_is_cuda_stream_capturing", lambda _d=None: True)
                o_cap_ext, _ = t_ext.forward_teacher(f_ext, p_ext)
            assert not torch.equal(o_pre_ext["mask_logits"], o_cap_ext["mask_logits"])
        finally:
            target_mod._parameters[target_pnm] = old_kp

    # 5. `P1 #22` & `P1 #23`: `0o755`/`0o775` preserved PTX dir mode, FIFO rejection, digest-keyed registry, & pre-publish veto!
    perm_dir = tmp_path / "ptx_perm_775"
    perm_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(perm_dir, 0o775)
    _ = g28a.compile_all_specializations(save_ptx_dir=perm_dir)
    assert stat.S_IMODE(perm_dir.lstat().st_mode) == 0o775

    new_perm_dir = tmp_path / "ptx_new_default_mode"
    _ = g28a.compile_all_specializations(save_ptx_dir=new_perm_dir)
    assert stat.S_IMODE(new_perm_dir.lstat().st_mode) != 0o700

    fifo_dir = tmp_path / "ptx_with_fifo"
    fifo_dir.mkdir(parents=True, exist_ok=True)
    fifo_p = fifo_dir / "named_pipe.fifo"
    os.mkfifo(fifo_p)
    with pytest.raises(ValueError, match="special non-regular"):
        _ = g28a._atomic_publish_ptx_directory(fifo_dir, [("000_dummy.ptx", "// dummy\n")])
    assert stat.S_ISFIFO(fifo_p.lstat().st_mode)

    # Pre-publish `unverified_runtime_ptx` veto: injecting a synthetic runtime PTX MUST prevent `save_ptx_dir` creation!
    veto_dir = tmp_path / "ptx_veto_must_not_exist"

    class _FakeCK:
        asm = {"ptx": "// synthetic unmatched runtime PTX for veto test\n"}

    g28a._record_kernel("_synthetic_test_kernel", "same_tag", _FakeCK())
    try:
        with pytest.raises(RuntimeError, match="unverified_runtime_ptx"):
            _ = g28a.compile_all_specializations(save_ptx_dir=veto_dir)
        assert not veto_dir.exists()
    finally:
        with g28a._COMPILED_KERNELS_LOCK:
            for k_rm in [k for k in list(g28a._G28A_COMPILED_KERNELS) if k[0] == "_synthetic_test_kernel"]:
                g28a._G28A_COMPILED_KERNELS.pop(k_rm, None)


def test_cpu_v5_ptx_rollback_dist_kwargs_async_close_apply_rope_tied_and_state_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`#3190 P0 / P1 #1, #4..9, #11, #15, #16`: safe PTX rollback, `dist` kwargs & async drop, `_apply`/`train`, hooks, RoPE, & aliases."""
    import ctypes
    import shutil
    import torch.distributed as dist
    from second_opt.vos.attention_3d import FlashAttention3D, build_3d_rope_cos_sin

    # 1. `P0 / P1 #1`: Concurrent modification during `_atomic_publish_ptx_directory` NEVER calls `rmtree(Path("."))` or deletes `save_dir`!
    rmtree_targets: list[Path] = []
    real_rmtree = shutil.rmtree

    def _spy_rmtree(p: Any, *a: Any, **kw: Any) -> Any:
        p_obj = Path(p)
        rmtree_targets.append(p_obj)
        assert str(p_obj) not in ("", "."), f"Catastrophic CWD rmtree target: {p!r}"
        assert p_obj.resolve() != Path.cwd().resolve(), f"Catastrophic CWD rmtree target: {p_obj}"
        return real_rmtree(p, *a, **kw)

    monkeypatch.setattr(shutil, "rmtree", _spy_rmtree)

    for reverse_succeeds in (True, False):
        pdir = tmp_path / f"ptx_conc_{int(reverse_succeeds)}"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "keep_user_note.txt").write_text("precious")
        real_cdll = ctypes.CDLL
        call_idx = [0]

        class _ProxyLibC:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def renameat2(self, fd1: int, p1: bytes, fd2: int, p2: bytes, flags: int) -> int:
                call_idx[0] += 1
                if call_idx[0] == 1:
                    rc1 = int(self._inner.renameat2(fd1, p1, fd2, p2, flags))
                    # Simulate a concurrent writer dropping a new file in the retired directory right before exchange!
                    (Path(os.fsdecode(p1)) / "concurrent_arrival.txt").write_text("race")
                    return rc1
                if not reverse_succeeds:
                    ctypes.set_errno(16)  # EBUSY
                    return -1
                return int(self._inner.renameat2(fd1, p1, fd2, p2, flags))

        with monkeypatch.context() as mp:
            mp.setattr(ctypes, "CDLL", lambda name, use_errno=True: _ProxyLibC(real_cdll(name, use_errno=use_errno)))
            with pytest.raises(RuntimeError, match="Concurrent modification detected"):
                _ = g28a._atomic_publish_ptx_directory(pdir, [("000_k.ptx", "// ptx\n")])
        if reverse_succeeds:
            assert (pdir / "keep_user_note.txt").read_text() == "precious"
            assert (pdir / "concurrent_arrival.txt").read_text() == "race"
        else:
            # Failed reverse exchange disarmed `stage_dir = None` so unswapped backup directory was NOT deleted!
            backups = [d for d in tmp_path.iterdir() if d.name.startswith(f".{pdir.name}_ptx_stage_")]
            assert len(backups) == 1 and (backups[0] / "keep_user_note.txt").read_text() == "precious"
    assert all(t.parent == tmp_path and "_ptx_stage_" in t.name for t in rmtree_targets)

    # 2. `P1 #4` & `P1 #5`: `dist._broadcast_coalesced(process_group=..., tensors=..., ...)` keyword compat + async broadcast authority drop!
    from torch.testing._internal.distributed.fake_pg import FakeStore

    lin_d = nn.Linear(4, 4)
    store = FakeStore()
    dist.init_process_group(backend="fake", rank=0, world_size=1, store=store)
    try:
        pg = dist.group.WORLD
        t_coal = torch.ones(4)
        with g28a.install_g28a_flagship_v3_compat(lin_d):
            dist._broadcast_coalesced(process_group=pg, tensors=[t_coal], buffer_size=32, src=0)
            sim_buf = torch.zeros((), dtype=torch.float32)
            g28a._register_leased_prob_buf(sim_buf)
            g28a._set_auth_prob_side(sim_buf, 0.0)
            assert id(sim_buf) in g28a._AUTH_PROB_BY_ID
            work = dist.broadcast(sim_buf, src=0, group=pg, async_op=True)
            if work is not None:
                work.wait()
            # Authority MUST have been dropped immediately when `async_op=True` broadcast was issued!
            assert id(sim_buf) not in g28a._AUTH_PROB_BY_ID
            g28a._unregister_leased_prob_buf(sim_buf)
    finally:
        dist.destroy_process_group()

    # 3. `P1 #6`: Closed predecessor `tA.double()` / `tA.train(True)` MUST raise BEFORE mutating live `tB` or caller `mod`!
    m_own = _DoubleWeightLoadHookTeacherMod().train()
    t_a = g28a.G28FastFlagshipV3Teacher(m_own, use_static_mxfp8=False, use_compile=False)
    t_a.close()
    assert m_own.training is True and m_own.w.dtype == torch.float32
    with pytest.raises(RuntimeError):
        t_a.train(True)
    assert m_own.training is True
    with g28a.G28FastFlagshipV3Teacher(m_own, use_static_mxfp8=False, use_compile=False) as t_b:
        with pytest.raises(RuntimeError):
            t_a.double()
        assert t_b.model.w.dtype == torch.float32 and m_own.w.dtype == torch.float32
    assert m_own.training is True and m_own.w.dtype == torch.float32

    # 4. `P1 #7`: Transient failure in hook handle `.remove()` MUST NOT swallow or pop the handle; retry `close()` removes it!
    m_hfail = _DoubleWeightLoadHookTeacherMod().train()
    t_hf = g28a.G28FastFlagshipV3Teacher(m_hfail, use_static_mxfp8=False, use_compile=False, capture_feat_tap=True)
    assert len(t_hf._hook_handles) >= 1
    top_hh = t_hf._hook_handles[-1]
    real_remove = top_hh.remove
    rem_failed = [False]

    def _flaky_remove() -> None:
        if not rem_failed[0]:
            rem_failed[0] = True
            raise RuntimeError("Simulated transient hook.remove() failure")
        real_remove()

    top_hh.remove = _flaky_remove  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Simulated transient hook.remove"):
        t_hf.close()
    assert not t_hf._closed and len(t_hf._hook_handles) >= 1
    t_hf.close()
    assert t_hf._closed and len(t_hf._hook_handles) == 0 and len(m_hfail._load_state_dict_post_hooks) == 0

    # 5. `P1 #8`: Caller retaining original tied `inference_mode()` parameter sees updated EMA weights (`9.0`) on THAT exact object after `close()`!
    with torch.inference_mode():
        l1_i = nn.Linear(4, 4, bias=False)
        l2_i = nn.Linear(4, 4, bias=False)
        l2_i.weight = l1_i.weight
    saved_orig_param = l1_i.weight

    class _TiedInfMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = l1_i
            self.l2 = l2_i
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": self.l2(self.l1(frames))}

    tm_inf = _TiedInfMod()
    with g28a.G28FastFlagshipV3Teacher(tm_inf, use_static_mxfp8=False, use_compile=False) as t_ti:
        sd_9 = {k: torch.full_like(v.detach(), 9.0) for k, v in t_ti.model.state_dict().items()}
        t_ti.update_from_ema(sd_9)
    assert tm_inf.l1.weight is saved_orig_param and tm_inf.l2.weight is saved_orig_param
    assert float(saved_orig_param[0, 0].item()) == 9.0 and saved_orig_param.requires_grad is True

    # 6. `P1 #9` & `P1 #11`: Dict key type `{1: 5}` != `{"1": 5}` AND `close()` keeps `_default_rope_cos/sin` consistent with `temporal_theta = 3.0`!
    assert g28a._encode_dep_cfg_val({1: 5}) != g28a._encode_dep_cfg_val({"1": 5})

    class _RoPECloseMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fa = FlashAttention3D(
                64, n_heads=2, n_kv_heads=2, head_dim=32, use_3d_rope=True, qk_norm=False, backend="pytorch"
            )
            self.cfg_dict: dict[Any, int] = {1: 5}
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": self.fa(frames, grid_thw=(2, 2, 2))}

    rcm = _RoPECloseMod().eval()
    with g28a.G28FastFlagshipV3Teacher(rcm, use_static_mxfp8=False, use_compile=False) as t_rc:
        sig1 = t_rc._dependency_signature()
        t_rc.model.cfg_dict = {"1": 5}
        sig2 = t_rc._dependency_signature()
        assert sig1 != sig2
        if hasattr(t_rc.model.fa, "temporal_theta"):
            t_rc.model.fa.temporal_theta = 3.0
        else:
            t_rc.model.fa.rope_theta = 3.0
        t_rc.invalidate_caches(force_rope=True)
    # After `close()`, `_default_rope_cos` MUST match retained `temporal_theta = 3.0` / `rope_theta = 3.0`!
    dgrid = getattr(rcm.fa, "_default_grid_thw", None)
    dcos = getattr(rcm.fa, "_default_rope_cos", None)
    if isinstance(dgrid, tuple) and isinstance(dcos, torch.Tensor):
        rkw: dict[str, Any] = dict(
            rope_dims=getattr(rcm.fa, "rope_dims", None),
            rope_mode=getattr(rcm.fa, "rope_mode", "3d"),
            rope_theta=float(getattr(rcm.fa, "rope_theta", 10000.0)),
            temporal_rope=bool(getattr(rcm.fa, "temporal_rope", True)),
            device=dcos.device,
        )
        if "temporal_theta" in inspect.signature(build_3d_rope_cos_sin).parameters:
            rkw["temporal_theta"] = getattr(rcm.fa, "temporal_theta", None)
        exp_cos, _ = build_3d_rope_cos_sin(dgrid, int(rcm.fa.head_dim), **rkw)
        assert float((dcos - exp_cos).abs().max().item()) <= 1e-6

    # 7. `P1 #15` & `P1 #16`: Buffer `resize_(1)` geometry restoration, shared list alias preservation, & `SimpleNamespace` detection!
    class _GeomAliasMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("b", torch.arange(4.0))
            shared: list[int] = [10]
            self.la = shared
            self.lb = shared
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": frames}

    gam = _GeomAliasMod()
    with g28a.G28FastFlagshipV3Teacher(gam, use_static_mxfp8=False, use_compile=False) as t_ga:
        snap = t_ga._snapshot_transactional_model_state()
        assert snap[3] is True
        t_ga.model.b.resize_(1)
        t_ga.model.b.zero_()
        t_ga.model.la.append(99)
        t_ga._restore_transactional_model_state(snap)
        assert tuple(t_ga.model.b.shape) == (4,) and torch.equal(t_ga.model.b, torch.arange(4.0))
        assert t_ga.model.la == [10] and (t_ga.model.la is t_ga.model.lb)
        t_ga.model.ns = types.SimpleNamespace(steps=0)  # type: ignore[attr-defined]
        snap_ns = t_ga._snapshot_transactional_model_state()
        assert snap_ns[3] is False


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_v5_splitk_stateful_buf_w1_clone_scap_join_routed_shadows_mxfp8_record_and_mid_ptx_veto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`#3190 P1 #10, #12..14, #16..21`: split-K key, stateful buf, pre-w2 clone, `s_cap` sync, `RoutedExperts`, `record_stream`, & mid-PTX veto."""
    from gb300_speedup_lab.walnut_h4k4_lab import ptx_barrier_scan as _pbs

    dev = torch.device("cuda", 0)

    # 1. `P1 #20` (GPU): Direct `g28_yg_softcap_bwd_op` on GPU FP64 `x=[[1e6]], c=8.0` matches `5.12e-16`!
    x64g = torch.tensor([[1.0e6]], device=dev, dtype=torch.float64)
    _, sc64g = g28a.g28_yg_softcap_fwd_op(x64g, 8.0, True)
    dx64g = g28a.g28_yg_softcap_bwd_op(torch.ones_like(x64g), x64g, sc64g, 8.0)
    x64g_ref = x64g.clone().requires_grad_(True)
    (dx64g_ref,) = torch.autograd.grad((x64g_ref * torch.rsqrt(1.0 + x64g_ref.square() / 64.0)).sum(), x64g_ref)
    assert abs(float(dx64g.item()) - float(dx64g_ref.item())) <= 1e-27

    # 2. `P1 #10`: Toggling `allow_bf16_reduced_precision_reduction` `(False, True)` vs `(False, False)` (`split_k`) captures distinct graphs!
    class _SimpleToyGPU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False)
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": self.lin(frames)}

    m_sk = _SimpleToyGPU().to(dev)
    x_sk = torch.randn(2, 16, device=dev, dtype=torch.bfloat16)
    prev_r = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    prev_sk = bool(getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction_split_k", True))
    prev_blas = torch.backends.cuda.preferred_blas_library()
    with g28a.G28FastFlagshipV3Teacher(m_sk, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_sk:
        try:
            torch.backends.cuda.preferred_blas_library("cublaslt")
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
            _ = t_sk.forward_teacher(x_sk, x_sk)
            assert t_sk.cudagraph_count == 1
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
            _ = t_sk.forward_teacher(x_sk, x_sk)
            assert t_sk.cudagraph_count == 2
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (prev_r, prev_sk)
            torch.backends.cuda.preferred_blas_library(prev_blas)

    # 3. `P1 #13`, `P1 #14`, & `P1 #16`: Buffer-only `self.buf.add_(1)` + returning `self.buf` + `SimpleNamespace` all execute 1x!
    class _BufOnlyCounterMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.zeros((2, 4), dtype=torch.float32))
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (frames, prompt, return_aux)
            self.buf.add_(1.0)
            return {"mask_logits": self.buf}

    m_bo = _BufOnlyCounterMod().to(dev)
    xb_in = torch.zeros((2, 4), device=dev, dtype=torch.bfloat16)
    with g28a.G28FastFlagshipV3Teacher(m_bo, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_bo:
        o_bo, _ = t_bo.forward_teacher(xb_in, xb_in)
        assert float(o_bo["mask_logits"][0, 0].item()) == 1.0
        assert float(t_bo.model.buf[0, 0].item()) == 1.0
        assert t_bo.cudagraph_count == 0

    class _PyAndBufOutMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.zeros((2, 4), dtype=torch.float32))
            self.calls = 0
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (frames, prompt, return_aux)
            self.calls += 1
            self.buf.fill_(float(self.calls))
            return {"mask_logits": self.buf}

    m_pbo = _PyAndBufOutMod().to(dev)
    with g28a.G28FastFlagshipV3Teacher(m_pbo, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_pbo:
        o_pbo, _ = t_pbo.forward_teacher(xb_in, xb_in)
        assert float(o_pbo["mask_logits"][0, 0].item()) == 1.0
        assert t_pbo.model.calls == 1 and float(t_pbo.model.buf[0, 0].item()) == 1.0

    class _NamespaceMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ns = types.SimpleNamespace(steps=0)
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            self.ns.steps += 1
            return {"mask_logits": frames}

    m_ns = _NamespaceMod().to(dev)
    with g28a.G28FastFlagshipV3Teacher(m_ns, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_ns:
        _ = t_ns.forward_teacher(xb_in, xb_in)
        assert t_ns.model.ns.steps == 1 and t_ns.cudagraph_count == 0

    # 4. `P1 #17`: Queued async write on `s_cap` right before warmup #2 raises MUST be joined BEFORE restoring `snap_s0`!
    w2_box = [0]

    class _AsyncFailW2Mod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.zeros((4,), dtype=torch.float32))
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            w2_box[0] += 1
            if w2_box[0] == 2:
                torch.cuda._sleep(8_000_000)
                self.buf.fill_(9.0)
                raise RuntimeError("Warmup #2 raised with async write in-flight on s_cap")
            return {"mask_logits": frames}

    m_af = _AsyncFailW2Mod().to(dev)
    with g28a.G28FastFlagshipV3Teacher(m_af, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_af:
        with pytest.raises(RuntimeError, match="async write in-flight"):
            _ = t_af.forward_teacher(xb_in, xb_in)
        torch.cuda.synchronize()
        assert float(t_af.model.buf.abs().max().item()) == 0.0

    # 5. `P1 #12`: Primed `RoutedExperts` BF16 shadows + `is_inference()` `w1` swap + simulated external stream capture!
    m_re = _build_compact_fv3_model(causal=False, fp8=False, mem_corrupt_prob=0.0).to(dev).eval()
    f_re = torch.randn(1, 2, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    p_re = (torch.rand(1, 1, 64, 64, device=dev) > 0.5).to(torch.bfloat16)
    with g28a.G28FastFlagshipV3Teacher(m_re, use_static_mxfp8=False, use_compile=False, use_cudagraph=False) as t_re:
        o_re_pre, _ = t_re.forward_teacher(f_re, p_re)
        re_mod = next(sub for sub in t_re.model.modules() if type(sub).__name__ == "RoutedExperts")
        old_w1 = re_mod._parameters["w1"]
        with torch.inference_mode():
            inf_w1 = nn.Parameter((old_w1.detach() * (-2.0)).clone(), requires_grad=False)
        assert inf_w1.is_inference()
        re_mod._parameters["w1"] = inf_w1
        try:
            with monkeypatch.context() as mp:
                mp.setattr(g28a, "_is_cuda_stream_capturing", lambda _d=None: True)
                o_re_cap, _ = t_re.forward_teacher(f_re, p_re)
            assert torch.isfinite(o_re_cap["mask_logits"]).all()
            assert not torch.equal(o_re_pre["mask_logits"], o_re_cap["mask_logits"])
        finally:
            re_mod._parameters["w1"] = old_w1

    # 6. `P1 #18` & `P1 #19`: Foreign consumer `record_stream` on already-ready entry + fail-closed on `Event` creation failure!
    class _WMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones((32, 32), device=dev, dtype=torch.bfloat16))

    wm = _WMod()
    c_mxfp8 = g28a._StaticMXFP8WeightCache()
    c_mxfp8.refresh_param_ptrs(wm)
    s_p = torch.cuda.Stream(device=dev)
    s_c1 = torch.cuda.Stream(device=dev)
    s_c2 = torch.cuda.Stream(device=dev)
    t_q = torch.ones((32, 32), device=dev, dtype=torch.float32)
    t_s = torch.ones((1,), device=dev, dtype=torch.uint8)
    with torch.cuda.stream(s_p):
        _ = c_mxfp8.get_or_quant_single(
            wm.w, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (t_q, t_s, t_q, t_s),
        )
    s_p.synchronize()  # `ev.query()` is now `True`!
    rec_streams: list[int] = []
    orig_rec_fn = c_mxfp8._record_consumer_lifetime

    def _spy_rec_life(res: Any, cur_s: Any, cur_sid: int, recorded_sids: set[int], capturing: bool) -> bool:
        if (not capturing) and (cur_sid not in recorded_sids):
            rec_streams.append(cur_sid)
        return bool(orig_rec_fn(res, cur_s, cur_sid, recorded_sids, capturing))

    with monkeypatch.context() as mp:
        mp.setattr(g28a._StaticMXFP8WeightCache, "_record_consumer_lifetime", staticmethod(_spy_rec_life))
        with torch.cuda.stream(s_c1):
            _ = c_mxfp8.get_or_quant_single(
                wm.w, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
                compute_fn=lambda: (_ for _ in ()).throw(AssertionError("hit expected")),
            )
        with torch.cuda.stream(s_c2):
            _ = c_mxfp8.get_or_quant_single(
                wm.w, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
                compute_fn=lambda: (_ for _ in ()).throw(AssertionError("hit expected")),
            )
    assert int(s_c1.cuda_stream) in rec_streams and int(s_c2.cuda_stream) in rec_streams
    _res_e, ev_box_e, _wsid_e, rsid_e = next(iter(c_mxfp8._single.values()))
    assert ev_box_e[0] is None and int(s_c1.cuda_stream) in rsid_e and int(s_c2.cuda_stream) in rsid_e

    # Event creation failure MUST fail closed (`num_entries == 0`)!
    c_fail_ev = g28a._StaticMXFP8WeightCache()
    c_fail_ev.refresh_param_ptrs(wm)
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "Event", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Event alloc failed")))
        _ = c_fail_ev.get_or_quant_single(
            wm.w, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (t_q, t_s, t_q, t_s),
        )
    assert c_fail_ev.num_entries == 0

    # 7. `P1 #21`: Unmatched runtime PTX registered MID-ASSEMBLY (inside `ptxas_stats`) MUST veto publication!
    mid_veto_dir = tmp_path / "ptx_mid_assembly_veto"
    real_ptxas = _pbs.ptxas_stats
    injected_mid = [False]

    class _MidFakeCK:
        asm = {"ptx": "// synthetic mid-assembly unmatched runtime PTX\n"}

    def _ptxas_inject_once(*a: Any, **kw: Any):
        if not injected_mid[0]:
            injected_mid[0] = True
            g28a._record_kernel("_synthetic_mid_assembly_kernel", "mid_tag", _MidFakeCK())
        return real_ptxas(*a, **kw)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(_pbs, "ptxas_stats", _ptxas_inject_once)
            with pytest.raises(RuntimeError, match="unverified_runtime_ptx"):
                _ = g28a.compile_all_specializations(save_ptx_dir=mid_veto_dir)
        assert not mid_veto_dir.exists()
    finally:
        with g28a._COMPILED_KERNELS_LOCK:
            for k_rm in [k for k in list(g28a._G28A_COMPILED_KERNELS) if k[0] == "_synthetic_mid_assembly_kernel"]:
                g28a._G28A_COMPILED_KERNELS.pop(k_rm, None)


def test_cpu_v6_opcheck_cache_hit_ptx_scan_close_retire_views_and_tls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`#3194` + `#3196` (`g28a1_v5_astra.md` Findings #1..5, #7, #9, & `[P2]` TLS/opcheck) pure-CPU regression suite."""
    import ctypes
    import gc
    import shutil
    import weakref
    from torch.fx.experimental.proxy_tensor import make_fx
    from second_opt.vos.models import VOSHybridBlock

    # 1. `#3194` (`@bug-hunter`) + `#3196 P1-1` / Finding #5:
    # Closed teacher detaches `"model"` from `_modules`, clears `_restored_param_memo`, cannot touch live successor `tB`,
    # and `retire()` releases 100% of parameter storage bytes!
    mod_sh = _DoubleWeightLoadHookTeacherMod().train()
    t_a = g28a.G28FastFlagshipV3Teacher(mod_sh, use_static_mxfp8=False, use_compile=False)
    t_a.close()
    assert "model" not in t_a._modules
    assert t_a.model is None
    assert list(t_a.parameters()) == []
    assert len(t_a._restored_param_memo) == 0

    with g28a.G28FastFlagshipV3Teacher(mod_sh, use_static_mxfp8=False, use_compile=False) as t_b:
        assert all(not p.requires_grad for p in t_b.parameters())
        t_a.requires_grad_(True)
        assert all(not p.requires_grad for p in t_b.parameters())
        orig_w_snap = mod_sh.w.detach().clone()
        t_a.apply(lambda m: [p.data.fill_(7.0) for p in m.parameters(recurse=False)])
        assert torch.equal(mod_sh.w, orig_w_snap)
        with pytest.raises(RuntimeError):
            t_a.load_state_dict({"model.w": torch.full_like(orig_w_snap, 3.0)}, strict=True)
        t_a.load_state_dict({"model.w": torch.full_like(orig_w_snap, 3.0)}, strict=False)
        assert torch.equal(mod_sh.w, orig_w_snap)
    mod_sh.w.grad = torch.ones_like(mod_sh.w)
    t_a.zero_grad()
    assert mod_sh.w.grad is not None and float(mod_sh.w.grad.abs().min().item()) == 1.0

    class _SoleOwnedBigMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(1024, 1024, bias=True)
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": self.lin(frames)}

    big_m: _SoleOwnedBigMod | None = _SoleOwnedBigMod()
    w_ref = weakref.ref(big_m.lin.weight)
    b_ref = weakref.ref(big_m.lin.bias)
    t_ret = g28a.G28FastFlagshipV3Teacher(big_m, use_static_mxfp8=False, use_compile=False)
    big_m = None
    assert t_ret.retire() is True
    assert t_ret.retire() is False
    gc.collect()
    assert len(t_ret._restored_param_memo) == 0
    assert w_ref() is None and b_ref() is None

    # 2. `#3196 P1-2` / Finding #2 + `P2 #1` + `L64`: `torch.library.opcheck` on BOTH `gb300_g28a::` & `g28::`,
    # external valid mask in `make_fx` (`fake` & `symbolic`), malformed width `7` `ValueError`, & rank-1 float rejection!
    mask_valid_14 = g28a._build_ufv3_1_asym_causal_mask(3, 6, 4, 0, torch.device("cpu"))
    assert tuple(mask_valid_14.shape) == (1, 1, 18, 14)
    for op_sym in (
        torch.ops.gb300_g28a.reconcile_block_causal_mask,
        torch.ops.g28.reconcile_block_causal_mask,
    ):
        torch.library.opcheck(
            op_sym,
            (mask_valid_14, 3, 6, 18, 10, 0),
            test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
        )
        with pytest.raises(ValueError, match="Expected 4D torch.bool"):
            _ = op_sym(torch.randn(10, requires_grad=True), 3, 6, 18, 10, 0)

    m_bad_w7 = torch.zeros((1, 1, 18, 7), dtype=torch.bool)
    for bk_nm in ("eager", "aot_eager"):
        torch._dynamo.reset()
        c_w7 = torch.compile(lambda m: g28a.g28_reconcile_block_causal_mask_op(m, 3, 6, 18, 10, 0), backend=bk_nm, fullgraph=True)
        with pytest.raises(ValueError, match="does not match projected K length") as exc_w7:
            _ = c_w7(m_bad_w7)
        assert type(exc_w7.value) is ValueError
    torch._dynamo.reset()

    if _is_fv3_second_opt():
        blk = VOSHybridBlock(
            64, 128, "A", (4, 4, 4), head_dim=32, use_3d_rope=False, causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1
        ).eval()
        with g28a.install_g28a_flagship_v3_compat(blk):
            # `#3196 P1-7` / Finding #1: `.zero_()` on cached builder mask MUST be detected & rebuilt on next cache lookup!
            for t_c, hw_c, khw_c, exp_true in ((2, 9, 1, 171), (3, 6, 4, 180)):
                m_c1 = blk._get_block_causal_mask(t_c, hw_c, "cpu", n_prefix_tokens=0, kv_hw=khw_c)
                assert int(m_c1.sum().item()) == exp_true
                m_c1.zero_()
                assert not g28a._is_unmutated_trusted_fake_or_real_mask(m_c1)
                m_c2 = blk._get_block_causal_mask(t_c, hw_c, "cpu", n_prefix_tokens=0, kv_hw=khw_c)
                assert m_c2 is not m_c1 and int(m_c2.sum().item()) == exp_true
                assert g28a._is_unmutated_trusted_fake_or_real_mask(m_c2)

            # External untouched `[1, 1, 18, 10]` mask traces cleanly in `make_fx` (`fake` & `symbolic`) and rejects zeroed!
            q_e = torch.randn(1, 18, 2, 32)
            k_e = torch.randn(1, 13, 2, 32)
            v_e = torch.randn(1, 13, 2, 32)
            ext_valid = g28a._build_ufv3_1_asym_causal_mask(2, 9, 1, 0, torch.device("cpu")).clone()
            assert getattr(ext_valid, g28a._TRUSTED_BCM_ATTR, None) is None
            eager_ref = blk.mixer._forward_from_qkv(q_e, k_e, v_e, B=1, L=18, thw=(2, 3, 3), is_5d=False, attn_mask=ext_valid)
            for tr_mode in ("fake", "symbolic"):
                gm_e = make_fx(
                    lambda qt, kt, vt, mt: blk.mixer._forward_from_qkv(
                        qt, kt, vt, B=1, L=18, thw=(2, 3, 3), is_5d=False, attn_mask=mt
                    ),
                    tracing_mode=tr_mode,
                    _allow_non_fake_inputs=True,
                )(q_e, k_e, v_e, ext_valid)
                assert torch.allclose(gm_e(q_e, k_e, v_e, ext_valid), eager_ref, atol=1e-6)
                with pytest.raises(ValueError, match="does not match projected K length"):
                    _ = gm_e(q_e, k_e, v_e, ext_valid.clone().zero_())

        # `[P2]` TLS stack, `mixer=` kwarg, nested `(4, 7)`, exception non-persistence, & uninstall cleanup!
        from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as g28a2
        from second_opt.vos import fp8_fused, nvfp4_qkv

        blk_s3 = VOSHybridBlock(
            64,
            128,
            "A",
            (3, 2, 10),
            head_dim=32,
            use_3d_rope=False,
            causal_temporal=True,
            asym_kv_pool=True,
            asym_kv_min_hw=1,
        ).eval()
        blk_s3.mixer.asym_kv_stride = 3  # type: ignore[attr-defined]
        unrelated_mx = nn.Linear(4, 4)
        x_probe = torch.zeros((1, 60, 64))
        with g28a2.install_g28a2_causal(blk_s3), g28a.install_g28a_flagship_v3_compat(blk_s3):
            shim = blk_s3._get_block_causal_mask
            for fn_elig in (nvfp4_qkv.can_use_l2_rmsnorm_asym_qkv, fp8_fused.can_use_fused_rmsnorm_asym_qkv):
                for thw in ((3, 1, 20), (3, 2, 10)):
                    _ = fn_elig(blk_s3.norm1, mixer=blk_s3.mixer, x=x_probe, thw=thw)
                d_inner = shim(3, 20, torch.device("cpu"), kv_hw=0)
                d_outer = shim(3, 20, torch.device("cpu"), kv_hw=0)
                assert (int(d_inner.khw), int(d_outer.khw)) == (4, 7)
                del thw

                # Exception inside `fn_elig` (0-D tensor `x`) or inside an aborted helper MUST leave 0 consumable entry!
                with pytest.raises(Exception):
                    _ = fn_elig(blk_s3.norm1, mixer=blk_s3.mixer, x=torch.tensor(1.0), thw=(3, 1, 20))
                d_after_err = shim(3, 20, torch.device("cpu"), kv_hw=0)
                assert int(d_after_err.khw) == 4  # falls back to `default_grid_thw=(3, 2, 10)` -> `khw=4`, NOT `7`!

                def _aborted_nested_call() -> None:
                    _ = fn_elig(blk_s3.norm1, mixer=blk_s3.mixer, x=x_probe, thw=(3, 1, 20))
                    raise RuntimeError("aborted before mask shim")

                with pytest.raises(RuntimeError, match="aborted before mask shim"):
                    _aborted_nested_call()
                d_after_abort = shim(3, 20, torch.device("cpu"), kv_hw=0)
                assert int(d_after_abort.khw) == 4

                # Unrelated uninstalled mixer MUST NOT record any TLS entry!
                _ = fn_elig(blk_s3.norm1, mixer=unrelated_mx, x=x_probe, thw=(3, 1, 20))
                tbl_cur = getattr(g28a._TLS, "last_asym_thw_by_mixer", {}) or {}
                assert id(unrelated_mx) not in tbl_cur
        assert not (getattr(g28a._TLS, "last_asym_thw_by_mixer", {}) or {})

    # 3. `#3196 P1-3` / Finding #3: Post-exchange scan error NEVER deletes caller's retired directory, & nested write rolls back!
    real_rmtree = shutil.rmtree

    def _guard_rmtree(p: Any, *a: Any, **kw: Any) -> Any:
        p_obj = Path(p)
        assert not (p_obj / "caller_precious.txt").exists() or (p_obj.parent / "ptx_post_scan_ok" / "caller_precious.txt").exists()
        return real_rmtree(p, *a, **kw)

    monkeypatch.setattr(shutil, "rmtree", _guard_rmtree)

    for rev_ok, dir_nm in ((True, "ptx_post_scan_ok"), (False, "ptx_post_scan_fail")):
        ps_dir = tmp_path / dir_nm
        ps_dir.mkdir(parents=True, exist_ok=True)
        (ps_dir / "caller_precious.txt").write_text("do_not_delete")
        real_snap_fn = g28a._snapshot_dir_tree_recursive
        rn_calls = [0]

        def _fail_post_exchange_snap(root: Path) -> dict[str, Any]:
            if rn_calls[0] == 1:
                raise PermissionError("Simulated post-exchange retired_dir scan failure")
            return real_snap_fn(root)

        real_cdll = ctypes.CDLL

        class _ScanProxyLibC:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def renameat2(self, fd1: int, p1: bytes, fd2: int, p2: bytes, flags: int) -> int:
                rn_calls[0] += 1
                if rn_calls[0] >= 2 and not rev_ok:
                    ctypes.set_errno(16)
                    return -1
                return int(self._inner.renameat2(fd1, p1, fd2, p2, flags))

        with monkeypatch.context() as mp:
            mp.setattr(g28a, "_snapshot_dir_tree_recursive", _fail_post_exchange_snap)
            mp.setattr(ctypes, "CDLL", lambda name, use_errno=True: _ScanProxyLibC(real_cdll(name, use_errno=use_errno)))
            with pytest.raises(RuntimeError, match="Post-exchange verification failed"):
                _ = g28a._atomic_publish_ptx_directory(ps_dir, [("000_k.ptx", "// ptx\n")])
        if rev_ok:
            assert (ps_dir / "caller_precious.txt").read_text() == "do_not_delete"
        else:
            preserved = [d for d in tmp_path.iterdir() if d.name.startswith(f".{ps_dir.name}_ptx_stage_")]
            assert len(preserved) == 1 and (preserved[0] / "caller_precious.txt").read_text() == "do_not_delete"

    # Concurrent nested file write (`nested/note.txt`) right before exchange MUST roll back & preserve `nested/note.txt`!
    nest_dir = tmp_path / "ptx_nested_race"
    (nest_dir / "nested").mkdir(parents=True, exist_ok=True)
    (nest_dir / "nested" / "existing.txt").write_text("v0")
    real_cdll2 = ctypes.CDLL
    nest_calls = [0]

    class _NestedRaceLibC:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def renameat2(self, fd1: int, p1: bytes, fd2: int, p2: bytes, flags: int) -> int:
            nest_calls[0] += 1
            if nest_calls[0] == 1:
                (Path(os.fsdecode(p2)) / "nested" / "note.txt").write_text("concurrent_nested")
            return int(self._inner.renameat2(fd1, p1, fd2, p2, flags))

    with monkeypatch.context() as mp:
        mp.setattr(ctypes, "CDLL", lambda name, use_errno=True: _NestedRaceLibC(real_cdll2(name, use_errno=use_errno)))
        with pytest.raises(RuntimeError, match="Concurrent modification detected"):
            _ = g28a._atomic_publish_ptx_directory(nest_dir, [("000_k.ptx", "// ptx\n")])
    assert (nest_dir / "nested" / "note.txt").read_text() == "concurrent_nested"

    # 4. `#3196 P1-4` / Finding #4: Retryable `G28AHandle.uninstall()` & `_StudentDecoderTapCapture.close()`!
    lin_r = nn.Linear(4, 4)
    h_r = g28a.install_g28a_flagship_v3_compat(lin_r)
    real_rel_m = g28a._release_model_compat_locked
    rel_failed = [False]

    def _flaky_rel_m(raw_m: nn.Module) -> dict[str, Any]:
        if not rel_failed[0]:
            rel_failed[0] = True
            raise RuntimeError("Simulated _release_model_compat_locked failure")
        return real_rel_m(raw_m)

    with monkeypatch.context() as mp:
        mp.setattr(g28a, "_release_model_compat_locked", _flaky_rel_m)
        with pytest.raises(RuntimeError, match="_release_model_compat_locked"):
            _ = h_r.uninstall()
    assert not h_r._released and g28a._is_g28a_module_installed(lin_r)
    rep_retry = h_r.uninstall()
    assert "already_uninstalled" not in rep_retry
    assert not g28a._is_g28a_module_installed(lin_r) and g28a.g28a_status()["global_shim_refs"] == 0

    class _ToyStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = nn.Linear(4, 4)

    stu = _ToyStudent()
    cap_s = g28a._StudentDecoderTapCapture(stu)
    real_sh_rm = cap_s._handle.remove
    sh_failed = [False]

    def _flaky_sh_rm() -> None:
        if not sh_failed[0]:
            sh_failed[0] = True
            raise RuntimeError("Simulated student hook remove failure")
        real_sh_rm()

    cap_s._handle.remove = _flaky_sh_rm
    with pytest.raises(RuntimeError, match="student hook remove failure"):
        cap_s.close()
    assert cap_s._handle is not None and len(stu.decoder._forward_pre_hooks) == 1
    cap_s.close()
    assert cap_s._handle is None and len(stu.decoder._forward_pre_hooks) == 0

    # 5. `g28a1_v5_astra.md` Findings #7 & #9: Strided/offset buffer view `base[2::2]`, plain Tensor attr, & in-place caller list!
    class _StridedViewAndCallerListMod(nn.Module):
        def __init__(self, ext_list: list[int]) -> None:
            super().__init__()
            base = torch.arange(10.0)
            self.register_buffer("base", base)
            self.register_buffer("even", base[2::2])
            self.la = ext_list
            self.lb = ext_list
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": frames}

    caller_list = [1]
    sv_mod = _StridedViewAndCallerListMod(caller_list)
    with g28a.G28FastFlagshipV3Teacher(sv_mod, use_static_mxfp8=False, use_compile=False) as t_sv:
        snap_sv = t_sv._snapshot_transactional_model_state()
        assert snap_sv[3] is True
        t_sv.model.even.resize_(1)
        t_sv.model.even.zero_()
        caller_list.append(2)
        t_sv._restore_transactional_model_state(snap_sv)
        assert t_sv.model.even.tolist() == [2.0, 4.0, 6.0, 8.0]
        assert int(t_sv.model.even.storage_offset()) == 2 and tuple(t_sv.model.even.stride()) == (2,)
        assert t_sv.model.even.untyped_storage().data_ptr() == t_sv.model.base.untyped_storage().data_ptr()
        assert caller_list == [1] and (t_sv.model.la is caller_list) and (t_sv.model.lb is caller_list)

        # Plain non-buffer `torch.Tensor` attribute MUST mark `all_copyable = False` (`snap[3] is False`)!
        t_sv.model.plain_t = torch.zeros(4)  # type: ignore[attr-defined]
        snap_pt = t_sv._snapshot_transactional_model_state()
        assert snap_pt[3] is False


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_v6_warmup_war_rollback_evict_and_mxfp8_foreign_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """`#3196 P1-5` (Findings #6 & #8) & `#3196 P1-6` (Finding #10) GB300 GPU regression suite."""
    dev = torch.device("cuda", 0)

    # 1. `#3196 P1-5a` / Finding #6: Delayed `caller_stream` + stateful `buf.add_(1)` + feature tap MUST return `1` (0 WAR race)!
    class _DelayedCallerStatefulTapMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.zeros((2, 4), dtype=torch.float32))
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (frames, prompt, return_aux)
            self.buf.add_(1.0)
            out = self.decoder(self.buf)
            return {"mask_logits": out}

    m_war = _DelayedCallerStatefulTapMod().to(dev)
    x_war = torch.zeros((2, 4), device=dev, dtype=torch.bfloat16)
    with g28a.G28FastFlagshipV3Teacher(
        m_war, use_static_mxfp8=False, use_compile=False, use_cudagraph=True, capture_feat_tap=True
    ) as t_war:
        torch.cuda._sleep(8_000_000)
        out_war, feat_war = t_war.forward_teacher(x_war, x_war)
        torch.cuda.synchronize()
        assert float(out_war["mask_logits"][0, 0].item()) == 1.0
        assert feat_war is not None and float(feat_war[0, 0].item()) == 1.0
        assert float(t_war.model.buf[0, 0].item()) == 1.0

    # 2. `#3196 P1-5b` / Finding #8: Rollback after buffer reallocation (`resize_`) MUST evict stale-address Shape-1 graph!
    occupied_old_slot: list[torch.Tensor] = []

    class _ResizeFailOnShape2Mod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.ones((4,), dtype=torch.float32))
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            if int(frames.shape[0]) == 3:
                # Reallocate `buf` storage on its owner (`default_stream`) AND occupy freed `ptr_0` with `9.0` so rollback gets `ptr_2 != ptr_0`!
                def_s = torch.cuda.default_stream(frames.device)
                def_s.wait_stream(torch.cuda.current_stream(frames.device))
                with torch.cuda.stream(def_s):
                    self.buf.resize_(65536)
                    occupied_old_slot.append(torch.full((4,), 9.0, device=frames.device, dtype=torch.float32))
                    self.buf.fill_(9.0)
                torch.cuda.current_stream(frames.device).wait_stream(def_s)
                raise RuntimeError("Shape 2 failed after reallocating buf")
            return {"mask_logits": frames * self.buf}

    m_rb = _ResizeFailOnShape2Mod().to(dev)
    x_s1 = torch.full((2, 4), 1.0, device=dev, dtype=torch.bfloat16)
    x_s2 = torch.full((3, 4), 1.0, device=dev, dtype=torch.bfloat16)
    with g28a.G28FastFlagshipV3Teacher(m_rb, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_rb:
        o_s1_pre, _ = t_rb.forward_teacher(x_s1, x_s1)
        assert t_rb.cudagraph_count == 1 and float(o_s1_pre["mask_logits"][0, 0].item()) == 1.0
        with pytest.raises(RuntimeError, match="reallocating buf"):
            _ = t_rb.forward_teacher(x_s2, x_s2)
        assert t_rb.cudagraph_count == 0
        # Verify restored `1.0 * 2.0` re-captures against current `buf` address (no stale freed address!)
        x_s1_two = torch.full((2, 4), 2.0, device=dev, dtype=torch.bfloat16)
        o_s1_post, _ = t_rb.forward_teacher(x_s1_two, x_s1_two)
        assert t_rb.cudagraph_count == 1
        assert torch.equal(o_s1_post["mask_logits"].float(), torch.full((2, 4), 2.0, device=dev))

    # 3. `Plain Tensor` attribute on GPU runs 1x without speculative warmup mutation!
    class _PlainTensorMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.plain = torch.zeros((4,), device=dev, dtype=torch.float32)
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            self.plain.add_(1.0)
            return {"mask_logits": frames}

    m_pt = _PlainTensorMod().to(dev)
    with g28a.G28FastFlagshipV3Teacher(m_pt, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_pt:
        _ = t_pt.forward_teacher(x_s1, x_s1)
        assert float(t_pt.model.plain[0].item()) == 1.0 and t_pt.cudagraph_count == 0

    # 4. `#3196 P1-6` / Finding #10: `_StaticMXFP8WeightCache` declines foreign capturing streams & failed `record_stream`!
    class _TwoWMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.ones((32, 32), device=dev, dtype=torch.bfloat16))
            self.w1 = nn.Parameter(torch.ones((32, 32), device=dev, dtype=torch.bfloat16))

    twm = _TwoWMod()
    c_mx = g28a._StaticMXFP8WeightCache()
    c_mx.refresh_param_ptrs(twm)
    s_prod = torch.cuda.Stream(device=dev)
    s_ord = torch.cuda.Stream(device=dev)
    s_cap_for = torch.cuda.Stream(device=dev)
    s_err = torch.cuda.Stream(device=dev)
    tq = torch.ones((32, 32), device=dev, dtype=torch.float32)
    ts = torch.ones((1,), device=dev, dtype=torch.uint8)

    with torch.cuda.stream(s_prod):
        _ = c_mx.get_or_quant_single(
            twm.w0, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (tq, ts, tq, ts),
        )
        _ = c_mx.get_or_quant_packed2(
            twm.w0, twm.w1, pack_axis=0, out_is_e5m2=False, need_row=True, need_col=False,
            compute_fn=lambda: (tq, ts, tq, ts),
        )
    s_prod.synchronize()

    # Ordinary consumer clears `ev_box[0] = None`:
    with torch.cuda.stream(s_ord):
        _ = c_mx.get_or_quant_single(
            twm.w0, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (_ for _ in ()).throw(AssertionError("expected hit on s_ord")),
        )
        _ = c_mx.get_or_quant_packed2(
            twm.w0, twm.w1, pack_axis=0, out_is_e5m2=False, need_row=True, need_col=False,
            compute_fn=lambda: (_ for _ in ()).throw(AssertionError("expected packed2 hit on s_ord")),
        )

    # Foreign capturing stream (`s_cap_for` NOT in `recorded_sids`) MUST be declined (calls `compute_fn`!)
    cap_fallbacks = [0, 0]
    with monkeypatch.context() as mp, torch.cuda.stream(s_cap_for):
        mp.setattr(g28a, "_is_cuda_stream_capturing", lambda _d=None: True)
        _ = c_mx.get_or_quant_single(
            twm.w0, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (cap_fallbacks.__setitem__(0, cap_fallbacks[0] + 1) or (tq, ts, tq, ts)),
        )
        _ = c_mx.get_or_quant_packed2(
            twm.w0, twm.w1, pack_axis=0, out_is_e5m2=False, need_row=True, need_col=False,
            compute_fn=lambda: (cap_fallbacks.__setitem__(1, cap_fallbacks[1] + 1) or (tq, ts, tq, ts)),
        )
    assert cap_fallbacks == [1, 1]

    # Injected `record_stream` failure on `s_err` MUST NOT add `s_err` to `recorded_sids` and MUST fall back to `compute_fn`!
    err_fallbacks = [0, 0]
    with monkeypatch.context() as mp, torch.cuda.stream(s_err):
        mp.setattr(torch.Tensor, "record_stream", lambda self_t, _s: (_ for _ in ()).throw(RuntimeError("record_stream boom")))
        _ = c_mx.get_or_quant_single(
            twm.w0, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (err_fallbacks.__setitem__(0, err_fallbacks[0] + 1) or (tq, ts, tq, ts)),
        )
        _ = c_mx.get_or_quant_packed2(
            twm.w0, twm.w1, pack_axis=0, out_is_e5m2=False, need_row=True, need_col=False,
            compute_fn=lambda: (err_fallbacks.__setitem__(1, err_fallbacks[1] + 1) or (tq, ts, tq, ts)),
        )
    assert err_fallbacks == [1, 1]
    _, _, _, rsid_s = next(iter(c_mx._single.values()))
    _, _, _, rsid_p = next(iter(c_mx._packed2.values()))
    assert int(s_err.cuda_stream) not in rsid_s and int(s_err.cuda_stream) not in rsid_p
    # Next hit on `s_err` (with working `record_stream`) succeeds and records `s_err`!
    with torch.cuda.stream(s_err):
        _ = c_mx.get_or_quant_single(
            twm.w0, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (_ for _ in ()).throw(AssertionError("expected hit after recovery")),
        )
        _ = c_mx.get_or_quant_packed2(
            twm.w0, twm.w1, pack_axis=0, out_is_e5m2=False, need_row=True, need_col=False,
            compute_fn=lambda: (_ for _ in ()).throw(AssertionError("expected packed2 hit after recovery")),
        )
    assert int(s_err.cuda_stream) in rsid_s and int(s_err.cuda_stream) in rsid_p


def test_cpu_v7_transposed_mask_hyena_pin_internal_teardown_ptx_races_sym_cache_and_fa_kw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`#3200` (`g28a1_v6_astra.md` Findings #1, #2, #6..11) pure-CPU regression suite."""
    import ctypes
    import gc
    import hashlib
    import weakref
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.vos.models import VOSHybridBlock

    # 1. `Finding #1`: Noncontiguous transposed same-width `[1, 1, 18, 10]` bool mask agrees on contiguous strides across
    # eager, `fullgraph=True` `eager`, & `fullgraph=True` `aot_eager` on BOTH `gb300_g28a::` and `g28::`!
    raw_t = (torch.arange(180).reshape(1, 1, 10, 18) % 3 == 0).transpose(-1, -2)
    assert tuple(raw_t.shape) == (1, 1, 18, 10) and not raw_t.is_contiguous()
    for op_sym in (
        torch.ops.gb300_g28a.reconcile_block_causal_mask,
        torch.ops.g28.reconcile_block_causal_mask,
    ):
        e_out = op_sym(raw_t, 3, 6, 18, 10, 0)
        assert e_out.is_contiguous() and torch.equal(e_out, raw_t)
        for bk_nm in ("eager", "aot_eager"):
            torch._dynamo.reset()
            fn_view = torch.compile(lambda m: op_sym(m, 3, 6, 18, 10, 0).contiguous().view(-1), backend=bk_nm, fullgraph=True)
            assert torch.equal(fn_view(raw_t), e_out.view(-1))
            torch._dynamo.reset()
            fn_branch = torch.compile(
                lambda m: (~op_sym(m, 3, 6, 18, 10, 0) if op_sym(m, 3, 6, 18, 10, 0).is_contiguous() else op_sym(m, 3, 6, 18, 10, 0)),
                backend=bk_nm,
                fullgraph=True,
            )
            assert torch.equal(fn_branch(raw_t), ~e_out)
    # Also verify transposed non-contiguous float inputs + backward through `g28a_v_rmsnorm` & `g28a_yg_softcap` under `aot_eager`!
    for op_fn in (lambda z: g28a.g28a_v_rmsnorm(z, 1e-5), lambda z: g28a.g28a_yg_softcap(z, 8.0)):
        torch._dynamo.reset()
        z_tr_e = torch.randn(6, 16, dtype=torch.float32).t().detach().requires_grad_(True)
        z_tr_c = z_tr_e.detach().clone().as_strided(z_tr_e.shape, z_tr_e.stride()).requires_grad_(True)
        assert not z_tr_e.is_contiguous() and not z_tr_c.is_contiguous()
        y_e = op_fn(z_tr_e).contiguous().view(-1)
        y_e.square().sum().backward()
        fn_aot = torch.compile(lambda z: op_fn(z).contiguous().view(-1), backend="aot_eager", fullgraph=True)
        y_c = fn_aot(z_tr_c)
        y_c.square().sum().backward()
        assert torch.allclose(y_c, y_e, atol=1e-6) and torch.allclose(z_tr_c.grad, z_tr_e.grad, atol=1e-6)
    torch._dynamo.reset()

    # 2. `Finding #2`: `HyenaND3D._eval_filter_cache` tensors are pinned in `_collect_pinned_graph_deps()`!
    class _HyenaCacheChild(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._eval_filter_cache: dict[Any, Any] = {}

        def clear_eval_filter_cache(self) -> None:
            self._eval_filter_cache.clear()

    class _HyenaPinMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.h = _HyenaCacheChild()
            self.lin = nn.Linear(4, 4)
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": self.lin(frames)}

    hpm = _HyenaPinMod()
    t_hp = g28a.G28FastFlagshipV3Teacher(hpm, use_static_mxfp8=False, use_compile=False)
    filt_tensor: torch.Tensor | None = torch.randn(1, 4, 8)
    filt_ref = weakref.ref(filt_tensor)
    hpm.h._eval_filter_cache[("3d", 2, 2, 2)] = (filt_tensor, 0, 1, 1)
    pinned_deps = t_hp._collect_pinned_graph_deps()
    assert any(x is filt_tensor for x in pinned_deps)
    filt_tensor = None
    t_hp.invalidate_caches(clear_cudagraphs=False)
    gc.collect()
    assert len(hpm.h._eval_filter_cache) == 0 and filt_ref() is not None
    del pinned_deps
    t_hp.close()
    gc.collect()
    assert filt_ref() is None

    # 3. `Finding #6`: Mid-finalizer failures (`_cuda_sync_if_initialized` & `_rollback_slots`) stay 100% retryable!
    lin_f6 = nn.Linear(4, 4)
    opt_f6 = CautiousAdamW(lin_f6.parameters(), lr=1e-3)
    h_f6 = g28a.install_g28a_flagship_v3_compat(lin_f6, opt_f6)
    sync_failed = [False]
    real_sync = g28a._cuda_sync_if_initialized

    def _flaky_sync() -> None:
        if not sync_failed[0]:
            sync_failed[0] = True
            raise RuntimeError("Simulated optimizer _cuda_sync_if_initialized failure")
        real_sync()

    with monkeypatch.context() as mp:
        mp.setattr(g28a, "_cuda_sync_if_initialized", _flaky_sync)
        with pytest.raises(RuntimeError, match="_cuda_sync_if_initialized"):
            _ = h_f6.uninstall()
    assert not h_f6._released and id(opt_f6) in g28a._OPT_STATES and g28a._is_g28a_cadamw_installed(opt_f6)
    rep_f6 = h_f6.uninstall()
    assert "optimizer" in rep_f6 and id(opt_f6) not in g28a._OPT_STATES
    assert not g28a._is_g28a_cadamw_installed(opt_f6) and g28a.g28a_status()["global_shim_refs"] == 0

    # 4. `Finding #7`: Both PTX concurrent-write windows (7a post-digest edit & 7b post-forward-exchange public arrival)!
    w7a_dir = tmp_path / "ptx_w7a"
    _ = g28a._atomic_publish_ptx_directory(w7a_dir, [("000_k.ptx", "// orig\n")])
    real_sha256 = hashlib.sha256
    edited_after_digest = [False]

    def _sha256_edit_after_digest(data: bytes = b"") -> Any:
        h = real_sha256(data)
        if data == b"// orig\n" and not edited_after_digest[0]:
            edited_after_digest[0] = True
            (w7a_dir / "000_k.ptx").write_text("// caller_concurrent_edit\n")
        return h

    with monkeypatch.context() as mp:
        mp.setattr(hashlib, "sha256", _sha256_edit_after_digest)
        with pytest.raises(RuntimeError, match="Concurrent modification detected"):
            _ = g28a._atomic_publish_ptx_directory(w7a_dir, [("000_k.ptx", "// replacement\n")])
    assert (w7a_dir / "000_k.ptx").read_text() == "// caller_concurrent_edit\n"

    w7b_dir = tmp_path / "ptx_w7b"
    (w7b_dir / "nested").mkdir(parents=True, exist_ok=True)
    real_cdll_7b = ctypes.CDLL
    rn_7b = [0]

    class _DoubleRaceLibC:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def renameat2(self, fd1: int, p1: bytes, fd2: int, p2: bytes, flags: int) -> int:
            rn_7b[0] += 1
            if rn_7b[0] == 1:
                (Path(os.fsdecode(p2)) / "nested" / "edit1.txt").write_text("before_fwd_exchange")
                rc_fwd = int(self._inner.renameat2(fd1, p1, fd2, p2, flags))
                # External writer creates `public_arrival.txt` at `save_dir` AFTER forward exchange, BEFORE reverse exchange!
                (Path(os.fsdecode(p2)) / "public_arrival.txt").write_text("during_fwd_window")
                return rc_fwd
            return int(self._inner.renameat2(fd1, p1, fd2, p2, flags))

    with monkeypatch.context() as mp:
        mp.setattr(ctypes, "CDLL", lambda name, use_errno=True: _DoubleRaceLibC(real_cdll_7b(name, use_errno=use_errno)))
        with pytest.raises(RuntimeError, match="Concurrent modification detected"):
            _ = g28a._atomic_publish_ptx_directory(w7b_dir, [("000_k.ptx", "// ptx\n")])
    assert (w7b_dir / "nested" / "edit1.txt").read_text() == "before_fwd_exchange"
    kept_stages = [d for d in tmp_path.iterdir() if d.name.startswith(f".{w7b_dir.name}_ptx_stage_")]
    assert len(kept_stages) == 1 and (kept_stages[0] / "public_arrival.txt").read_text() == "during_fwd_window"

    # 5. `Finding #9`: Sibling buffer view rollback after `view.data = view.half()` dtype rebind!
    class _DtypeRebindViewMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            base = torch.arange(10.0, dtype=torch.float32)
            self.register_buffer("base", base)
            self.register_buffer("even", base[2::2])
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (prompt, return_aux)
            return {"mask_logits": frames}

    drm = _DtypeRebindViewMod()
    with g28a.G28FastFlagshipV3Teacher(drm, use_static_mxfp8=False, use_compile=False) as t_dr:
        snap_dr = t_dr._snapshot_transactional_model_state()
        t_dr.model.even.data = t_dr.model.even.half()
        t_dr._restore_transactional_model_state(snap_dr)
        assert t_dr.model.even.dtype == torch.float32 and t_dr.model.base.dtype == torch.float32
        assert t_dr.model.even.tolist() == [2.0, 4.0, 6.0, 8.0]
        assert t_dr.model.base.tolist() == [float(i) for i in range(10)]
        assert t_dr.model.even.untyped_storage().data_ptr() == t_dr.model.base.untyped_storage().data_ptr()

    # 6. `Findings #8, #10, #11`: Symmetric `.zero_()` cache rebuild (`243`), `fa=` kwarg, 8-trial helper abort, & `push_order` clear!
    if _is_fv3_second_opt():
        from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as g28a2
        from second_opt.vos import fp8_fused, nvfp4_qkv

        blk_sym = VOSHybridBlock(
            64, 128, "A", (4, 4, 4), head_dim=32, use_3d_rope=False, causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1
        ).eval()
        with g28a.install_g28a_flagship_v3_compat(blk_sym):
            ms1 = blk_sym._get_block_causal_mask(2, 9, "cpu", kv_hw=None)
            assert int(ms1.sum().item()) == 243
            ms1.zero_()
            ms2 = blk_sym._get_block_causal_mask(2, 9, "cpu", kv_hw=None)
            assert ms2 is not ms1 and int(ms2.sum().item()) == 243

        blk_fa = VOSHybridBlock(
            64, 128, "A", (3, 2, 10), head_dim=32, use_3d_rope=False, causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1
        ).eval()
        blk_fa.mixer.asym_kv_stride = 3  # type: ignore[attr-defined]
        xp = torch.zeros((1, 60, 64))
        with g28a2.install_g28a2_causal(blk_fa), g28a.install_g28a_flagship_v3_compat(blk_fa):
            shim_fa = blk_fa._get_block_causal_mask
            for fn_e in (nvfp4_qkv.can_use_l2_rmsnorm_asym_qkv, fp8_fused.can_use_fused_rmsnorm_asym_qkv):
                _ = fn_e(blk_fa.norm1, fa=blk_fa.mixer, x=xp, thw=(3, 1, 20))
                assert int(shim_fa(3, 20, torch.device("cpu"), kv_hw=0).khw) == 7

                def _same_helper(rec: bool, fail: bool) -> int:
                    if rec:
                        _ = fn_e(blk_fa.norm1, fa=blk_fa.mixer, x=xp, thw=(3, 1, 20))
                    if fail:
                        raise RuntimeError("helper aborted")
                    return int(shim_fa(3, 20, torch.device("cpu"), kv_hw=0).khw)

                assert _same_helper(False, False) == 4
                for _ in range(8):
                    with pytest.raises(RuntimeError, match="helper aborted"):
                        _ = _same_helper(True, True)
                    assert _same_helper(False, False) == 4
            # Leave one unconsumed entry right before exiting context to prove uninstall clears `asym_thw_push_order` too!
            _ = nvfp4_qkv.can_use_l2_rmsnorm_asym_qkv(blk_fa.norm1, fa=blk_fa.mixer, x=xp, thw=(3, 1, 20))
        assert not (getattr(g28a._TLS, "last_asym_thw_by_mixer", {}) or {})
        assert not (getattr(g28a._TLS, "asym_thw_push_order", []) or [])


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_v7_warmed_stream_ext_capture_lazy_state_and_stateful_record_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """`#3200` (`g28a1_v6_astra.md` Findings #3, #4, #5) GB300 GPU regression suite."""
    dev = torch.device("cuda", 0)
    x_in = torch.zeros((2, 4), device=dev, dtype=torch.bfloat16)

    # 1. `Finding #5a` & `Finding #3`: Lazy plain-tensor `self.running = None` advances ONCE per call & records `caller_stream`!
    class _LazyPlainRunningMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.running: torch.Tensor | None = None
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (frames, prompt, return_aux)
            if self.running is None:
                self.running = torch.zeros((2, 4), device=dev, dtype=torch.float32)
            self.running.add_(1.0)
            return {"mask_logits": self.decoder(self.running)}

    m_lz = _LazyPlainRunningMod().to(dev)
    recorded_caller_ptrs: list[int] = []
    real_rec_s = torch.Tensor.record_stream

    def _spy_rec_s(self_t: torch.Tensor, s: Any) -> None:
        recorded_caller_ptrs.append(int(self_t.data_ptr()))
        real_rec_s(self_t, s)

    with g28a.G28FastFlagshipV3Teacher(
        m_lz, use_static_mxfp8=False, use_compile=False, use_cudagraph=True, capture_feat_tap=True
    ) as t_lz:
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "record_stream", _spy_rec_s)
            o1, f1 = t_lz.forward_teacher(x_in, x_in)
        assert float(o1["mask_logits"][0, 0].item()) == 1.0 and f1 is not None and float(f1[0, 0].item()) == 1.0
        assert t_lz.model.running is not None and float(t_lz.model.running[0, 0].item()) == 1.0
        assert len(recorded_caller_ptrs) >= 2
        o2, _ = t_lz.forward_teacher(x_in, x_in)
        assert float(o2["mask_logits"][0, 0].item()) == 2.0 and float(t_lz.model.running[0, 0].item()) == 2.0

    # 2. `Finding #5b`: Lazy registered `is_inference()` buffer advances ONCE (`1 -> 2`, never `1 -> 3`)!
    class _LazyInfBufferMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("ibuf", None)
            self.decoder = nn.Identity()

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (frames, prompt, return_aux)
            cur = self._buffers.get("ibuf")
            nxt = torch.ones((2, 4), device=dev, dtype=torch.float32) if cur is None else (cur + 1.0)
            self._buffers["ibuf"] = nxt
            return {"mask_logits": nxt}

    m_ib = _LazyInfBufferMod().to(dev)
    with g28a.G28FastFlagshipV3Teacher(m_ib, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_ib:
        oi1, _ = t_ib.forward_teacher(x_in, x_in)
        assert float(oi1["mask_logits"][0, 0].item()) == 1.0 and float(t_ib.model.ibuf[0, 0].item()) == 1.0
        oi2, _ = t_ib.forward_teacher(x_in, x_in)
        assert float(oi2["mask_logits"][0, 0].item()) == 2.0 and float(t_ib.model.ibuf[0, 0].item()) == 2.0

    # 3. `Finding #4`: Previously warmed MXFP8 stream in `recorded_sids` MUST STILL decline external graph capture!
    class _TwoWMX(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.ones((32, 32), device=dev, dtype=torch.bfloat16))
            self.w1 = nn.Parameter(torch.ones((32, 32), device=dev, dtype=torch.bfloat16))

    tw = _TwoWMX()
    cm = g28a._StaticMXFP8WeightCache()
    cm.refresh_param_ptrs(tw)
    s_p = torch.cuda.Stream(device=dev)
    s_warm = torch.cuda.Stream(device=dev)
    tq = torch.ones((32, 32), device=dev, dtype=torch.float32)
    ts = torch.ones((1,), device=dev, dtype=torch.uint8)
    with torch.cuda.stream(s_p):
        _ = cm.get_or_quant_single(
            tw.w0, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (tq, ts, tq, ts),
        )
        _ = cm.get_or_quant_packed2(
            tw.w0, tw.w1, pack_axis=0, out_is_e5m2=False, need_row=True, need_col=False,
            compute_fn=lambda: (tq, ts, tq, ts),
        )
    s_p.synchronize()
    with torch.cuda.stream(s_warm):
        _ = cm.get_or_quant_single(
            tw.w0, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (_ for _ in ()).throw(AssertionError("expected warm hit")),
        )
        _ = cm.get_or_quant_packed2(
            tw.w0, tw.w1, pack_axis=0, out_is_e5m2=False, need_row=True, need_col=False,
            compute_fn=lambda: (_ for _ in ()).throw(AssertionError("expected warm packed2 hit")),
        )
    # Now `s_warm` IS in `recorded_sids`, and switches to EXTERNAL stream capture (`in_own_teacher_cudagraph_capture == False`):
    ext_fb = [0, 0]
    with monkeypatch.context() as mp, torch.cuda.stream(s_warm):
        mp.setattr(g28a, "_is_cuda_stream_capturing", lambda _d=None: True)
        _ = cm.get_or_quant_single(
            tw.w0, out_is_e5m2=False, need_row=True, need_col=False, round_fp32=True, native_e8m0=True,
            compute_fn=lambda: (ext_fb.__setitem__(0, ext_fb[0] + 1) or (tq, ts, tq, ts)),
        )
        _ = cm.get_or_quant_packed2(
            tw.w0, tw.w1, pack_axis=0, out_is_e5m2=False, need_row=True, need_col=False,
            compute_fn=lambda: (ext_fb.__setitem__(1, ext_fb[1] + 1) or (tq, ts, tq, ts)),
        )
    assert ext_fb == [1, 1]


def test_cpu_v8_asym_frame_zero_retention_preinstall_sym_mask_inf_view_and_fp8_sdpa_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`#3206` (`g28a1_v7_astra63.md` P1-1, P1-2, P2), `#3205` P3, & `#3207` Sweep 4 pure-CPU regression suite."""
    from second_opt.vos import fp8_fused, nvfp4_qkv
    from second_opt.vos.models import VOSHybridBlock
    from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as g28a2

    assert inspect.signature(g28a.G28FastFlagshipV3Teacher.from_checkpoint).parameters["fp8_sdpa_eval"].default is False

    # 1. `#3206 P1-2` (`F8`): Pre-install cached untagged symmetric causal mask mutated with `.zero_()` MUST NOT be trusted!
    for kv_probe in (None, 9):
        blk_ref = VOSHybridBlock(64, 128, "A", (2, 3, 3), head_dim=32, use_3d_rope=False, causal_temporal=True).eval()
        blk_mut = copy.deepcopy(blk_ref).eval()
        # Warm native symmetric cache BEFORE installing G28-A1 (`_g28a_trusted_bcm` is absent on cached tensor)
        pre_mask = blk_mut._get_block_causal_mask(2, 9, torch.device("cpu"))
        assert int(pre_mask.sum().item()) == 243
        assert getattr(pre_mask, g28a._TRUSTED_BCM_ATTR, None) is None

        with g28a.install_g28a_flagship_v3_compat(blk_mut):
            pre_mask.zero_()
            assert int(pre_mask.sum().item()) == 0
            rebuilt_m = blk_mut._get_block_causal_mask(2, 9, torch.device("cpu"), kv_hw=kv_probe)
            assert int(rebuilt_m.sum().item()) == 243
            assert getattr(rebuilt_m, g28a._TRUSTED_BCM_ATTR, None) is not None

            x_eval = torch.randn(1, 2, 3, 3, 64)
            with torch.no_grad():
                y_ref = blk_ref(x_eval)
                y_mut = blk_mut(x_eval)
            assert float((y_ref - y_mut).abs().max().item()) == 0.0

    # 2. `#3206 P1-1` (`F11`) + `#3205 P3`: 3 independent `A1 + A2` positive-width causal AsymKV block lifecycles
    # through real `forward_flat_registers_pending()` + backward WITHOUT explicit `.uninstall()` -> 0 retained blocks/tensors/shims!
    def _cpu_can_use_asym_qkv(norm_m: Any, mixer: Any, x: torch.Tensor, thw: Any = None, **kw: Any) -> bool:
        _ = (norm_m, x, kw)
        return bool(
            thw is not None
            and len(thw) >= 3
            and int(thw[0]) > 1
            and bool(getattr(mixer, "asym_kv_pool", False))
            and getattr(mixer, "wk", None) is not None
        )

    def _cpu_fused_asym_qkv(
        x_3d: torch.Tensor,
        r_3d: torch.Tensor | None,
        norm_w: torch.Tensor,
        wq_w: torch.Tensor,
        wk_w: torch.Tensor,
        wv_w: torch.Tensor,
        *,
        thw: tuple[int, int, int],
        n_prefix_tokens: int = 0,
        stride: int = 2,
        eps: float = 1e-6,
        **kw: Any,
    ):
        _ = kw
        x_sum = x_3d if r_3d is None else (x_3d + r_3d)
        xf = x_sum.float()
        h = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))).to(x_sum.dtype) * norm_w.to(x_sum.dtype)
        q = torch.nn.functional.linear(h, wq_w)
        Ti, Hi, Wi = int(thw[0]), int(thw[1]), int(thw[2])
        R = int(n_prefix_tokens)
        B = int(h.shape[0])
        C = int(h.shape[-1])
        h_pref = h[:, :R, :]
        h_tok = h[:, R:, :].view(B, Ti, Hi, Wi, C)
        h_t0 = h_tok[:, :1, :, :, :].reshape(B, Hi * Wi, C)
        if Hi >= stride and Wi >= stride:
            hp = (Hi // stride) * stride
            wp = (Wi // stride) * stride
            h_rest = (
                h_tok[:, 1:, :hp, :wp, :]
                .reshape(B, Ti - 1, Hi // stride, stride, Wi // stride, stride, C)
                .mean(dim=(3, 5))
                .reshape(B, (Ti - 1) * (Hi // stride) * (Wi // stride), C)
            )
        else:
            Hk = (Hi + stride - 1) // stride
            Wk = (Wi + stride - 1) // stride
            h_rest = torch.nn.functional.adaptive_avg_pool2d(
                h_tok[:, 1:, :, :, :].reshape(B * (Ti - 1), Hi, Wi, C).permute(0, 3, 1, 2), (Hk, Wk)
            ).permute(0, 2, 3, 1).reshape(B, (Ti - 1) * Hk * Wk, C)
        h_kv = torch.cat([h_pref, h_t0, h_rest], dim=1)
        k = torch.nn.functional.linear(h_kv, wk_w)
        v = torch.nn.functional.linear(h_kv, wv_w)
        return x_sum, q, k, v

    base_shim_refs = int(g28a._GLOBAL_SHIMS["refs"])
    blk_wrefs: list[weakref.ReferenceType[Any]] = []
    in_wrefs: list[weakref.ReferenceType[Any]] = []
    out_wrefs: list[weakref.ReferenceType[Any]] = []

    with monkeypatch.context() as mp:
        mp.setattr(nvfp4_qkv, "can_use_l2_rmsnorm_asym_qkv", _cpu_can_use_asym_qkv)
        mp.setattr(nvfp4_qkv, "can_use_nvfp4_qkv", lambda *_a, **_kw: False)
        mp.setattr(nvfp4_qkv, "fused_add_rmsnorm_asym_kv_qkv_mxfp8", _cpu_fused_asym_qkv)
        mp.setattr(fp8_fused, "can_use_fused_rmsnorm_asym_qkv", _cpu_can_use_asym_qkv)

        def _run_one_positive_width_lifecycle(seed_i: int) -> None:
            torch.manual_seed(700 + seed_i)
            blk = VOSHybridBlock(
                64, 128, "A", (2, 4, 4), head_dim=32, use_3d_rope=False, causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=2
            ).train()
            # Install BOTH A2 and A1 WITHOUT calling `.uninstall()` — weakref GC MUST release everything!
            _h2 = g28a2.install_g28a2_causal(blk)
            _h1 = g28a.install_g28a_flagship_v3_compat(blk)
            _ = (_h1, _h2)
            x_in = torch.randn(1, 2 + 2 * 4 * 4, 64, requires_grad=True)
            y_out = blk.forward_flat_registers_pending(x_in, None, grid_thw=(2, 4, 4), n_prefix_tokens=2)
            assert not (getattr(g28a._TLS, "last_asym_thw_by_mixer", {}) or {}), "0 entries may be pushed on positive-width step!"
            y_out.sum().backward()
            blk_wrefs.append(weakref.ref(blk))
            in_wrefs.append(weakref.ref(x_in))
            out_wrefs.append(weakref.ref(y_out))

        for s_idx in range(3):
            _run_one_positive_width_lifecycle(s_idx)

        # Also run an ABANDONED degenerate (`kv_hw == 0`) lifecycle that pushes to `_TLS` and never calls `_get_block_causal_mask`!
        def _run_aborted_degenerate_lifecycle() -> None:
            blk_deg = VOSHybridBlock(
                64, 128, "A", (3, 1, 6), head_dim=32, use_3d_rope=False, causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1
            ).eval()
            blk_deg.mixer.asym_kv_stride = 3  # type: ignore[attr-defined]
            _hd2 = g28a2.install_g28a2_causal(blk_deg)
            _hd1 = g28a.install_g28a_flagship_v3_compat(blk_deg)
            _ = (_hd1, _hd2)
            x_deg = torch.randn(1, 18, 64)
            _ = nvfp4_qkv.can_use_l2_rmsnorm_asym_qkv(blk_deg.norm1, mixer=blk_deg.mixer, x=x_deg, thw=(3, 1, 6))
            blk_wrefs.append(weakref.ref(blk_deg))
            in_wrefs.append(weakref.ref(x_deg))

        _run_aborted_degenerate_lifecycle()

        # Also verify a positive-width `_BlockMaskShim.__call__(..., kv_hw=4)` consumes any prior pending entry on `mx`
        # AND suspended generators remain intact (`0` `frm.clear()` calls)!
        blk_consume = VOSHybridBlock(
            64, 128, "A", (3, 4, 4), head_dim=32, use_3d_rope=False, causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1
        ).eval()
        blk_consume.mixer.asym_kv_stride = 3  # type: ignore[attr-defined]
        with g28a2.install_g28a2_causal(blk_consume), g28a.install_g28a_flagship_v3_compat(blk_consume):
            def _gen_probe():
                _ = nvfp4_qkv.can_use_l2_rmsnorm_asym_qkv(
                    blk_consume.norm1, mixer=blk_consume.mixer, x=torch.zeros((1, 18, 64)), thw=(3, 1, 6)
                )
                yield 41
                return 42

            gen_obj = _gen_probe()
            assert next(gen_obj) == 41
            _ = blk_consume._get_block_causal_mask(3, 16, torch.device("cpu"), kv_hw=4)
            assert not (getattr(g28a._TLS, "last_asym_thw_by_mixer", {}) or {})
            with pytest.raises(StopIteration) as stop_exc:
                next(gen_obj)
            assert stop_exc.value.value == 42
        del blk_consume

    gc.collect()
    gc.collect()
    assert sum(r() is not None for r in blk_wrefs) == 0, f"Leaked blocks: {[r() for r in blk_wrefs]}"
    assert sum(r() is not None for r in in_wrefs) == 0, f"Leaked inputs: {[r() for r in in_wrefs]}"
    assert sum(r() is not None for r in out_wrefs) == 0, f"Leaked outputs: {[r() for r in out_wrefs]}"
    assert int(g28a._GLOBAL_SHIMS["refs"]) == base_shim_refs
    assert not (getattr(g28a._TLS, "last_asym_thw_by_mixer", {}) or {})
    assert not (getattr(g28a._TLS, "asym_thw_push_order", []) or [])

    # 3. `#3206 P2` (`F5/F9`): Lazily registered `is_inference()` `base` + `view = base[2::2]` with `view.data = view.half()`
    # during speculative warmup MUST restore FP32 dtype, offset=2, stride=(2,), and shared storage with `base`!
    class _LazyInfViewMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0
            self.register_buffer("base", None)
            self.register_buffer("view", None)

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (frames, prompt, return_aux)
            self.calls += 1
            if self._buffers["base"] is None:
                b = torch.arange(1, 10, dtype=torch.float32)
                self._buffers["base"] = b
                self._buffers["view"] = b[2::2]
            else:
                v = self._buffers["view"]
                v.data = v.half()
            return {"mask_logits": self._buffers["view"].float()}

    m_liv = _LazyInfViewMod()
    with torch.inference_mode():
        _ = m_liv(torch.zeros((1, 1)), torch.zeros((1, 1)))
    assert m_liv.base.is_inference() and m_liv.view.is_inference()
    t_snap_dummy = g28a.G28FastFlagshipV3Teacher(m_liv, use_static_mxfp8=False, use_compile=False, use_cudagraph=False)
    try:
        # Re-create lazy `is_inference()` sibling view after `__init__` promotion (simulating Warmup #1 under `inference_mode()`)
        m_liv._buffers["base"] = None
        m_liv._buffers["view"] = None
        with torch.inference_mode():
            _ = m_liv(torch.zeros((1, 1)), torch.zeros((1, 1)))
        assert m_liv.base.is_inference() and m_liv.view.is_inference()
        snap_w1 = t_snap_dummy._snapshot_transactional_model_state()
        with torch.inference_mode():
            _ = m_liv(torch.zeros((1, 1)), torch.zeros((1, 1)))
            m_liv.base.add_(100.0)
        assert m_liv.view.dtype == torch.float16
        snap_w2 = t_snap_dummy._snapshot_transactional_model_state()
        assert t_snap_dummy._buffers_changed_between_snapshots(snap_w1, snap_w2)
        t_snap_dummy._restore_transactional_model_state(snap_w1)
        assert m_liv.view.dtype == torch.float32
        assert int(m_liv.view.storage_offset()) == 2
        assert tuple(m_liv.view.stride()) == (2,)
        assert int(m_liv.view.untyped_storage().data_ptr()) == int(m_liv.base.untyped_storage().data_ptr())
        assert m_liv.view.tolist() == [3.0, 5.0, 7.0, 9.0]
        with torch.inference_mode():
            m_liv.base.add_(10.0)
        assert m_liv.view.tolist() == [13.0, 15.0, 17.0, 19.0]
    finally:
        t_snap_dummy.close()

    # 4. `#3207` Sweep 4 CPU check: `use_fp8_sdpa=False` enabled on `fp8_sdpa_eval=True` and restored to `False` on `close()` & GC!
    from second_opt.vos.attention_3d import FlashAttention3D

    class _TeacherFP8FlagProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fa_elig = FlashAttention3D(256, head_dim=128, use_3d_rope=False, is_causal=False, use_fp8_sdpa=False)
            self.fa_causal = FlashAttention3D(256, head_dim=128, use_3d_rope=False, is_causal=True, use_fp8_sdpa=False)

    m_fp8_probe = _TeacherFP8FlagProbe().eval()
    assert m_fp8_probe.fa_elig.use_fp8_sdpa is False and m_fp8_probe.fa_causal.use_fp8_sdpa is False
    with g28a.G28FastFlagshipV3Teacher(m_fp8_probe, use_static_mxfp8=False, fp8_sdpa_eval=False, use_compile=False) as t_off:
        _ = t_off
        assert m_fp8_probe.fa_elig.use_fp8_sdpa is False
    with g28a.G28FastFlagshipV3Teacher(m_fp8_probe, use_static_mxfp8=False, fp8_sdpa_eval=True, use_compile=False) as t_on:
        _ = t_on
        assert m_fp8_probe.fa_elig.use_fp8_sdpa is True
        assert m_fp8_probe.fa_causal.use_fp8_sdpa is False
    assert m_fp8_probe.fa_elig.use_fp8_sdpa is False and m_fp8_probe.fa_causal.use_fp8_sdpa is False

    # Verify GC finalizer also restores `use_fp8_sdpa = False`!
    t_gc = g28a.G28FastFlagshipV3Teacher(m_fp8_probe, use_static_mxfp8=False, fp8_sdpa_eval=True, use_compile=False)
    assert m_fp8_probe.fa_elig.use_fp8_sdpa is True
    del t_gc
    gc.collect()
    assert m_fp8_probe.fa_elig.use_fp8_sdpa is False


@pytest.mark.skipif(not _has_sm103_gpu(), reason="Requires NVIDIA GB300 sm_103a GPU")
def test_gpu_v8_from_checkpoint_fp8_sdpa_eval_and_lazy_inference_view_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`#3207` Sweep 4 `from_checkpoint(..., fp8_sdpa_eval=True)` + `#3206 P2` GB300 GPU regression suite."""
    from second_opt.vos.attention_3d import FlashAttention3D

    try:
        from second_opt.vos import self_kd as skd
    except ImportError:
        skd = None  # type: ignore[assignment]

    dev = torch.device("cuda", 0)

    # 1. `#3207` Sweep 4: Teacher model with `use_fp8_sdpa=False` on every `FlashAttention3D` MUST dispatch
    # `fa3d_eval_fp8_sdpa > 0` when `fp8_sdpa_eval=True` (both direct & `from_checkpoint`) and restore `False` on `close()`!
    m_ckpt = _build_compact_fv3_model(causal=False, fp8=True, mem_corrupt_prob=0.0).to(dev).eval()
    for sub in m_ckpt.modules():
        if hasattr(sub, "use_fp8_sdpa"):
            sub.use_fp8_sdpa = False  # type: ignore[attr-defined]
    fa_mods = [sub for sub in m_ckpt.modules() if isinstance(sub, FlashAttention3D)]
    assert fa_mods and all(sub.use_fp8_sdpa is False for sub in fa_mods)

    frames = torch.randn(1, 2, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(1, 1, 64, 64, device=dev) > 0.5).to(torch.bfloat16)
    with g28a.G28FastFlagshipV3Teacher(
        m_ckpt,
        use_static_mxfp8=True,
        fp8_sdpa_eval=True,
        use_compile=False,
        use_cudagraph=False,
    ) as t_direct:
        assert all(sub.use_fp8_sdpa is True for sub in fa_mods)
        g28a.reset_g28a_stats()
        out_dir, _ = t_direct.forward_teacher(frames, prompt)
        st_dir = g28a.get_g28a_stats()
        assert st_dir["fa3d_eval_fp8_sdpa"] >= len(fa_mods), f"Expected FP8-SDPA eval dispatch, got {st_dir}"
        assert torch.isfinite(out_dir["mask_logits"]).all()
    assert all(sub.use_fp8_sdpa is False for sub in fa_mods)

    if skd is not None:

        def _fake_load_self_kd_teacher(cfg_in: Any, *, device: Any = "cuda", **_kw: Any) -> Any:
            _ = device
            return skd.SelfKDTeacherHandle(
                cfg=cfg_in,
                model=m_ckpt,
                meta={"fp8_sdpa": False, "fp8_sdpa_reason": "disabled_in_eval_mode", "teacher_dtype": "bf16", "retired": False},
                teacher_tap_capture=None,
            )

        with monkeypatch.context() as mp:
            mp.setattr(skd, "load_self_kd_teacher", _fake_load_self_kd_teacher)
            with g28a.G28FastFlagshipV3Teacher.from_checkpoint(
                "synthetic_walnut_teacher.pt",
                device=dev,
                use_static_mxfp8=True,
                fp8_sdpa_eval=True,
                use_compile=False,
                use_cudagraph=False,
            ) as t_ckpt:
                assert all(sub.use_fp8_sdpa is True for sub in fa_mods)
                assert t_ckpt.meta.get("fp8_sdpa") is True
                g28a.reset_g28a_stats()
                out_d, _ = t_ckpt.forward_teacher(frames, prompt)
                st = g28a.get_g28a_stats()
                assert st["fa3d_eval_fp8_sdpa"] >= len(fa_mods), f"Expected FP8-SDPA eval dispatch, got {st}"
                assert torch.isfinite(out_d["mask_logits"]).all()
        assert all(sub.use_fp8_sdpa is False for sub in fa_mods)

    # 2. `#3206 P2` live GPU CUDAGraph capture rollback on lazy `is_inference()` sibling view (`view.data = view.half()` on W2)!
    class _GPULazyInfViewStateful(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("base", torch.arange(1, 10, device=dev, dtype=torch.float32))
            self.register_buffer("view", self.base[2::2])
            self.calls = 0

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            _ = (frames, prompt, return_aux)
            self.calls += 1
            if self.calls == 2:
                self._buffers["view"].data = self._buffers["view"].half()
            return {"mask_logits": self._buffers["view"].float().unsqueeze(0)}

    m_gpu_iv = _GPULazyInfViewStateful().to(dev).eval()
    x_dummy = torch.zeros((1, 4), device=dev, dtype=torch.bfloat16)
    with g28a.G28FastFlagshipV3Teacher(m_gpu_iv, use_static_mxfp8=False, use_compile=False, use_cudagraph=True) as t_giv:
        # Force `is_inference()` buffers on `t_giv.model` to exercise the exact inference-view rollback branch
        with torch.inference_mode():
            ib = torch.arange(1, 10, device=dev, dtype=torch.float32)
            t_giv.model._buffers["base"] = ib
            t_giv.model._buffers["view"] = ib[2::2]
        o_g1, _ = t_giv.forward_teacher(x_dummy, x_dummy)
        assert t_giv.cudagraph_count == 0
        v_rest = t_giv.model._buffers["view"]
        b_rest = t_giv.model._buffers["base"]
        assert v_rest.dtype == torch.float32
        assert int(v_rest.storage_offset()) == 2
        assert tuple(v_rest.stride()) == (2,)
        assert int(v_rest.untyped_storage().data_ptr()) == int(b_rest.untyped_storage().data_ptr())
        assert o_g1["mask_logits"].reshape(-1).tolist() == [3.0, 5.0, 7.0, 9.0]
