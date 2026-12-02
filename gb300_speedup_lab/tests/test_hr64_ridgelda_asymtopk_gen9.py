"""Tests, FP64 Gradcheck, Spill Audit, `S15b` FP8 SDPA & `<1.8 ms/step` GB300 Bench for Gen 9A `HR64-RidgeLDA + AsymKV-TopK` (`g9a_5`)."""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
import warnings

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as _s15
from gb300_speedup_lab.loss_corr import hr64_ridgelda_asymtopk_gen9 as mod
from gb300_speedup_lab.loss_corr import s15b_asymkv_topk_sdpa as s15_tk_mod
from gb300_speedup_lab.loss_corr.hr64_ridgelda_asymtopk_gen9 import (
    ASYMKV_TOPK_FP8_SDPA_KVLS,
    ASYMKV_TOPK_FP8_SDPA_QLS,
    HR64AsymTopKConfig,
    HR64RidgeLDAMatcher,
    asymkv_topk_k_norm_rope,
    asymkv_topk_k_norm_rope_pytorch_ref,
    asymkv_topk_pool_gather,
    asymkv_topk_pool_gather_pytorch_ref,
    cholesky_solve_64_spd,
    compute_asymkv_topk_lkv,
    enable_asymkv_topk_fp8_sdpa_whitelist,
    forward_fa3d_asymkv_topk,
    hr64_ridgelda_match_core,
    patch_model_hr64_ridgelda_asymtopk_gen9,
    resolve_asymkv_topk_k,
    select_asymkv_topk_indices,
    unpatch_model_hr64_ridgelda_asymtopk_gen9,
)
from gb300_speedup_lab.loss_corr.s15b_asymkv_topk_sdpa import (
    asymkv_topk_bf16_qkv_prep,
    can_use_s15_asymkv_topk_on_fa3d,
    get_s15_asymkv_topk_triton_kernels,
    s15_asymkv_topk_qkv_prep_fp8_sdpa,
)
from second_opt.vos import attention_3d as a3d
from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig


# ---------------------------------------------------------------------------
# 1. Static Hygiene, Shape Alignment, 100% Original GroupNorm & Step-0 Identity (CPU)
# ---------------------------------------------------------------------------

def test_hr64_asymkv_static_hygiene_and_shapes() -> None:
    # Exact spec KV lengths: 3272 @ 512^2 (K=64), 5080 @ 640^2 (K=96)
    assert resolve_asymkv_topk_k(32, 32) == 64
    assert resolve_asymkv_topk_k(40, 40) == 96
    assert compute_asymkv_topk_lkv((8, 32, 32), n_prefix_tokens=8, stride=2) == 3272
    assert compute_asymkv_topk_lkv((8, 40, 40), n_prefix_tokens=8, stride=2) == 5080
    assert 3272 % 8 == 0 and 5080 % 8 == 0
    assert 3272 in ASYMKV_TOPK_FP8_SDPA_KVLS and 5080 in ASYMKV_TOPK_FP8_SDPA_KVLS
    assert 8200 in ASYMKV_TOPK_FP8_SDPA_QLS and 12808 in ASYMKV_TOPK_FP8_SDPA_QLS

    # General & odd aspect shapes remain multiple-of-8 aligned
    assert resolve_asymkv_topk_k(24, 24) % 8 == 0
    assert resolve_asymkv_topk_k(25, 33) % 8 == 0

    # Zero `.item()` / D2H sync inside core forward functions
    for fn in (hr64_ridgelda_match_core, HR64RidgeLDAMatcher.forward, select_asymkv_topk_indices):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {"item", "synchronize"}, (
                    f"Forbidden D2H sync `.{node.func.attr}()` in {fn.__qualname__}"
                )

    # 100% original nn.GroupNorm (0 RMSNorm2D!) & exact step-0 zero-init identity (default inject_occ_residual=False!)
    assert HR64AsymTopKConfig().inject_occ_residual is False
    matcher = HR64RidgeLDAMatcher(c4=128, dec_dim=256, d_lda=64, k_neg=8)
    gn_n = sum(1 for m in matcher.modules() if isinstance(m, nn.GroupNorm))
    rmsn2d_n = sum(1 for m in matcher.modules() if type(m).__name__ == "RMSNorm2D")
    assert gn_n == 2 and rmsn2d_n == 0
    assert matcher.occ_proj is None, "Default HR64RidgeLDAMatcher must have inject_occ_residual=False (occ_proj=None)!"

    B, T = 2, 4
    f8 = torch.randn(B * T, 256, 16, 16)
    f_s4 = torch.randn(B * T, 128, 32, 32)
    pm = torch.zeros(B, 1, 128, 128)
    pm[:, :, 40:80, 40:80] = 1.0
    f8_out, stats_4, maps_6 = matcher(f8, f_s4, pm, B, T)
    assert torch.equal(f8_out, f8), "HR64RidgeLDAMatcher must be exact step-0 identity!"
    assert stats_4.shape == (B, T, 4) and torch.isfinite(stats_4).all()
    assert stats_4.abs().max().item() == 0.0, "compute_stats=False should skip reductions & emit zeros!"
    assert maps_6.shape == (B, T, 6, 16, 16) and torch.isfinite(maps_6).all()

    # Opt-in inject_occ_residual=True preserves zero-init occ_proj!
    matcher_occ = HR64RidgeLDAMatcher(c4=128, dec_dim=256, d_lda=64, k_neg=8, inject_occ_residual=True)
    assert matcher_occ.occ_proj is not None
    f8_occ, stats_occ, _ = matcher_occ(f8, f_s4, pm, B, T)
    assert torch.equal(f8_occ, f8) and torch.isfinite(stats_occ).all()
    assert matcher_occ.occ_proj(stats_occ).abs().max().item() == 0.0

    # Isolated custom op namespace + FakeTensorMode empty-batch (B==0) & non-aliasing verification!
    assert hasattr(torch.ops, "gen9_hr64_asymkv")
    assert hasattr(torch.ops.gen9_hr64_asymkv, "asymkv_topk_pool_gather_v1")
    assert hasattr(torch.ops.gen9_hr64_asymkv, "asymkv_topk_k_norm_rope_v1")
    assert hasattr(torch.ops.gen9_hr64_asymkv, "cholesky_solve_64_v1")
    assert hasattr(torch.ops.gen9_hr64_asymkv, "s15_asymkv_topk_fp8_sdpa_fwd_v1")
    assert hasattr(torch.ops.gen9_hr64_asymkv, "asymkv_topk_bf16_qkv_prep_fwd_v1")
    from torch._subclasses.fake_tensor import FakeTensorMode
    x0 = torch.empty((0, 8 + 4 * 64, 32))
    tk0 = torch.empty((0, 3, 8), dtype=torch.long)
    y0_real = asymkv_topk_pool_gather(x0, tk0, (4, 8, 8), n_prefix_tokens=8, stride=2)
    with FakeTensorMode():
        fx0 = torch.empty((0, 8 + 4 * 64, 32))
        ftk0 = torch.empty((0, 3, 8), dtype=torch.long)
        y0_fake = asymkv_topk_pool_gather(fx0, ftk0, (4, 8, 8), n_prefix_tokens=8, stride=2)
        assert tuple(y0_fake.shape) == tuple(y0_real.shape)
        fk0 = torch.empty((0, y0_real.shape[1], 4, 16))
        fw0 = torch.empty((16,))
        fk_out = asymkv_topk_k_norm_rope(fk0, k_norm_w=fw0, topk_idx=ftk0, n_prefix_tokens=8, l_base=8 + 64 + 3 * 16, hw=64)
        assert tuple(fk_out.shape) == (0, 4, y0_real.shape[1], 16)
        # FakeTensorMode B==0 + partial-L_v0 parity on asymkv_topk_bf16_qkv_prep & s15_asymkv_topk_fp8_sdpa!
        l_b0 = 8 + 64 + 3 * 16
        l_kv0 = int(y0_real.shape[1])
        fq_p = torch.empty((0, 8 + 4 * 64, 4, 128), dtype=torch.bfloat16)
        fk_p = torch.empty((0, l_kv0, 4, 128), dtype=torch.bfloat16)
        fv_p = torch.empty((0, l_kv0, 4, 128), dtype=torch.bfloat16)
        fv0_p = torch.empty((0, l_b0, 4, 128), dtype=torch.bfloat16)
        fw128 = torch.empty((128,), dtype=torch.bfloat16)
        fvl = torch.empty((4,), dtype=torch.float32)
        fcs_q = torch.empty((4 * 64, 64), dtype=torch.float32)
        fcs_kb = torch.empty((l_b0 - 8, 64), dtype=torch.float32)
        fq_o, fk_o, fv_o = asymkv_topk_bf16_qkv_prep(
            fq_p, fk_p, fv_p,
            q_norm_w=fw128, k_norm_w=fw128, cos_q=fcs_q, sin_q=fcs_q,
            cos_k_base=fcs_kb, sin_k_base=fcs_kb, topk_idx=ftk0,
            v0_resid=fv0_p, v_resid_lambda=fvl, n_prefix_tokens=8, l_base=l_b0, hw=64,
        )
        assert tuple(fq_o.shape) == (0, 4, 8 + 4 * 64, 128)
        assert tuple(fk_o.shape) == (0, 4, l_kv0, 128) and tuple(fv_o.shape) == (0, 4, l_kv0, 128)
        f_ring = torch.empty((4, 6), dtype=torch.int32)
        f_s15_o = s15_asymkv_topk_qkv_prep_fp8_sdpa(
            fq_p, fk_p, fv_p,
            q_norm_w=fw128, k_norm_w=fw128, cos_q=fcs_q, sin_q=fcs_q,
            cos_k_base=fcs_kb, sin_k_base=fcs_kb, topk_idx=ftk0,
            v0_resid=fv0_p, v_resid_lambda=fvl, amax_ring=f_ring,
            n_prefix_tokens=8, l_base=l_b0, hw=64, out_bhld=False,
        )
        assert tuple(f_s15_o.shape) == (0, 4, 8 + 4 * 64, 128)
        fa0 = torch.empty((0, 16, 16))
        fr0 = torch.empty((0, 16))
        fc_out = cholesky_solve_64_spd(fa0, fr0)
        assert tuple(fc_out.shape) == (0, 16)
        # Mixed-dtype (fp32 A, bf16 rhs) FakeTensor parity check
        fa_m = torch.empty((2, 8, 8), dtype=torch.float32)
        fr_m = torch.empty((2, 8), dtype=torch.bfloat16)
        fx_m, fL_m, fok_m = torch.ops.gen9_hr64_asymkv.cholesky_solve_64_v1(fa_m, fr_m)
        fga_m, fgr_m = torch.ops.gen9_hr64_asymkv.cholesky_solve_64_v1_bwd(torch.empty_like(fx_m), fL_m, fx_m, fok_m)
        assert fx_m.dtype == torch.bfloat16 and fL_m.dtype == torch.float32
        assert fga_m.dtype == torch.float32 and fgr_m.dtype == torch.bfloat16

    # Real CPU mixed-dtype (fp32 A, bf16 rhs) fwd+bwd parity against FakeTensorMode!
    A_mix = torch.eye(8, dtype=torch.float32).unsqueeze(0).expand(2, 8, 8).clone().requires_grad_(True)
    r_mix = torch.randn(2, 8, dtype=torch.bfloat16, requires_grad=True)
    x_mix = cholesky_solve_64_spd(A_mix, r_mix)
    assert x_mix.dtype == torch.bfloat16 and torch.isfinite(x_mix).all()
    x_mix.float().sum().backward()
    assert A_mix.grad is not None and A_mix.grad.dtype == torch.float32 and torch.isfinite(A_mix.grad).all()
    assert r_mix.grad is not None and r_mix.grad.dtype == torch.bfloat16 and torch.isfinite(r_mix.grad).all()


# ---------------------------------------------------------------------------
# 2. Discriminative Whitening Proof + Adversarial Edge Cases (CPU)
# ---------------------------------------------------------------------------

def test_hr64_ridgelda_discriminative_whitening_and_edge_cases() -> None:
    torch.manual_seed(2026)
    B, T, D, H8, W8 = 2, 3, 64, 16, 16
    # Construct correlated background nuisance vector u_nuis + orthogonal target signal u_sig:
    # Target = 0.85 * u_nuis + 0.52 * u_sig; Hard distractor = 0.99 * u_nuis (shares nuisance!)
    u_nuis = F.normalize(torch.randn(1, 1, D, 1, 1), dim=2)
    u_raw = torch.randn(1, 1, D, 1, 1)
    u_sig = F.normalize(u_raw - (u_raw * u_nuis).sum(dim=2, keepdim=True) * u_nuis, dim=2)

    phi = 0.15 * torch.randn(B, T, D, H8, W8) + 0.80 * u_nuis
    # Target patch at [2:6, 2:6] on t=0 and teleported across frame to [10:14, 10:14] on t=1,2!
    phi[:, 0, :, 2:6, 2:6] = 0.85 * u_nuis[:, 0] + 0.52 * u_sig[:, 0]
    phi[:, 1:, :, 10:14, 10:14] = 0.85 * u_nuis + 0.52 * u_sig
    # Hard distractor patch at [2:6, 10:14] sharing strong u_nuis!
    phi[:, :, :, 2:6, 10:14] = 0.99 * u_nuis + 0.03 * torch.randn(B, T, D, 4, 4)
    phi = F.normalize(phi, dim=2, eps=1e-6)

    m0 = torch.zeros(B, H8, W8)
    m0[:, 2:6, 2:6] = 1.0
    maps_6, stats_4 = hr64_ridgelda_match_core(phi, m0, m0, ridge_lambda=0.05, tau=12.0, k_neg=8)

    s_lda = maps_6[:, :, 0]
    margin_64 = maps_6[:, :, 4]
    p_norm_64 = maps_6[:, :, 5]

    # On teleported frame t=1, true target [10:14, 10:14] MUST decisively beat look-alike distractor [2:6, 10:14]!
    tgt_lda = s_lda[:, 1, 10:14, 10:14].mean().item()
    dist_lda = s_lda[:, 1, 2:6, 10:14].mean().item()
    assert tgt_lda - dist_lda > 0.35, f"Ridge-LDA failed to suppress distractor: tgt={tgt_lda:.3f} dist={dist_lda:.3f}"
    tgt_mrg = margin_64[:, 1, 10:14, 10:14].mean().item()
    dist_mrg = margin_64[:, 1, 2:6, 10:14].mean().item()
    assert tgt_mrg > 0.10 and dist_mrg < -0.10, f"Margin separation failed: tgt={tgt_mrg:.3f} dist={dist_mrg:.3f}"
    assert torch.allclose(p_norm_64.sum(dim=(-2, -1)), torch.ones(B, T), atol=1e-5)
    assert (stats_4[..., 0] >= stats_4[..., 1] - 1e-6).all()  # max(s_lda) >= p99(s_lda)
    assert ((stats_4[..., 3] >= 0.0) & (stats_4[..., 3] <= 1.0 + 1e-6)).all()

    # Adversarial edge cases: all-empty, all-FG, 1-pixel sub-patch!
    phi_req = F.normalize(torch.randn(3, 3, 16, 8, 8), dim=2).requires_grad_(True)
    m0_adv = torch.zeros(3, 8, 8)
    m0_adv[0] = 0.0                # all-empty
    m0_adv[1] = 1.0                # all-FG
    m0_adv[2, 3, 4] = 1.0          # single 1-pixel tiny object
    maps_adv, stats_adv = hr64_ridgelda_match_core(phi_req, m0_adv, m0_adv, ridge_lambda=0.10, tau=10.0, k_neg=8)
    assert torch.isfinite(maps_adv).all() and torch.isfinite(stats_adv).all()
    (maps_adv.sum() + stats_adv.sum()).backward()
    assert phi_req.grad is not None and torch.isfinite(phi_req.grad).all()


# ---------------------------------------------------------------------------
# 3. FP64 `torch.autograd.gradcheck` on `HR64-RidgeLDA` & Both `AsymKV-TopK` Custom Ops (CPU)
# ---------------------------------------------------------------------------

def test_hr64_ridgelda_fp64_gradcheck() -> None:
    torch.manual_seed(7)
    B, T, D, H8, W8 = 1, 2, 6, 4, 4
    raw = torch.randn(B, T, D, H8, W8, dtype=torch.float64, requires_grad=True)
    m0 = torch.zeros(B, H8, W8, dtype=torch.float64)
    m0[:, 1:3, 1:3] = 1.0
    lam = torch.tensor(0.15, dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)

    def _fn(r: torch.Tensor, l_val: torch.Tensor, t_val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phi = F.normalize(r, p=2.0, dim=2, eps=1e-6)
        return hr64_ridgelda_match_core(phi, m0, m0, ridge_lambda=l_val, tau=t_val, k_neg=4)

    assert torch.autograd.gradcheck(_fn, (raw, lam, tau), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_asymkv_topk_custom_ops_fp64_gradcheck() -> None:
    torch.manual_seed(13)
    # 1. Pool+Gather gradcheck on BOTH even (4x4) and odd (5x7) grids + duplicate-index safety!
    for (H, W), unique_flag in (((4, 4), True), ((5, 7), True), ((4, 4), False)):
        B, T, R, C, K = 2, 3, 2, 8, 4
        HW = H * W
        L_q = R + T * HW
        x = torch.randn(B, L_q, C, dtype=torch.float64, requires_grad=True)
        if unique_flag:
            tk = torch.stack(
                [torch.stack([torch.randperm(HW)[:K] for _ in range(T - 1)], dim=0) for _ in range(B)], dim=0
            )
        else:
            tk = torch.zeros((B, T - 1, K), dtype=torch.long)  # intentional duplicates!

        def _pool_fn(x_in: torch.Tensor) -> torch.Tensor:
            return asymkv_topk_pool_gather(x_in, tk, (T, H, W), n_prefix_tokens=R, stride=2, unique_indices=unique_flag)

        assert torch.autograd.gradcheck(_pool_fn, (x,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # 2. Hybrid K RMSNorm + 3D-RoPE -> BHLD gradcheck (prefix + base AsymKV + per-clip Top-K tail!)
    B, T, H, W, R, H_kv, D, K = 2, 3, 4, 4, 2, 2, 8, 3
    HW = H * W
    H_k, W_k = 2, 2
    L_base = R + HW + (T - 1) * H_k * W_k
    L_kv = L_base + (T - 1) * K
    k_in = torch.randn(B, L_kv, H_kv, D, dtype=torch.float64, requires_grad=True)
    w_in = torch.randn(D, dtype=torch.float64, requires_grad=True)
    k_base_cos = torch.randn(L_base - R, D // 2, dtype=torch.float64)
    k_base_sin = torch.randn(L_base - R, D // 2, dtype=torch.float64)
    q_cos = torch.randn(T * HW, D // 2, dtype=torch.float64)
    q_sin = torch.randn(T * HW, D // 2, dtype=torch.float64)
    tk = torch.stack([torch.stack([torch.randperm(HW)[:K] for _ in range(T - 1)], dim=0) for _ in range(B)], dim=0)

    def _rope_fn(k_t: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
        return asymkv_topk_k_norm_rope(
            k_t,
            k_norm_w=w_t,
            k_base_cos=k_base_cos,
            k_base_sin=k_base_sin,
            q_cos=q_cos,
            q_sin=q_sin,
            topk_idx=tk,
            n_prefix_tokens=R,
            l_base=L_base,
            hw=HW,
            eps=1e-6,
        )

    assert torch.autograd.gradcheck(_rope_fn, (k_in, w_in), eps=1e-6, atol=1e-5, rtol=1e-4)

    # 3. 64x64 SPD Cholesky solve custom op FP64 gradcheck (exact dL/dA & dL/drhs!)
    M_raw = torch.randn(2, 6, 6, dtype=torch.float64)
    A_spd = (M_raw @ M_raw.transpose(-1, -2) + 0.5 * torch.eye(6, dtype=torch.float64)).detach().requires_grad_(True)
    rhs_v = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(cholesky_solve_64_spd, (A_spd, rhs_v), eps=1e-6, atol=1e-5, rtol=1e-4)

    # 4. 1-Pass Fused `asymkv_topk_bf16_qkv_prep` FP64 gradcheck for BOTH partial `L_v0 == L_base < L_kv` AND full `L_v0 == L_kv`!
    L_q_gc = R + T * HW
    for l_v0_gc in (L_base, L_kv):
        q_gc = torch.randn(B, L_q_gc, H_kv, D, dtype=torch.float64, requires_grad=True)
        k_gc = torch.randn(B, L_kv, H_kv, D, dtype=torch.float64, requires_grad=True)
        v_gc = torch.randn(B, L_kv, H_kv, D, dtype=torch.float64, requires_grad=True)
        v0_gc = torch.randn(B, l_v0_gc, H_kv, D, dtype=torch.float64, requires_grad=True)
        qw_gc = torch.randn(D, dtype=torch.float64, requires_grad=True)
        kw_gc = torch.randn(D, dtype=torch.float64, requires_grad=True)
        vl_gc = torch.randn(H_kv, dtype=torch.float64, requires_grad=True)

        def _prep_fn(qt, kt, vt, v0t, qwt, kwt, vlt):
            return asymkv_topk_bf16_qkv_prep(
                qt, kt, vt,
                q_norm_w=qwt, k_norm_w=kwt,
                cos_q=q_cos, sin_q=q_sin, cos_k_base=k_base_cos, sin_k_base=k_base_sin,
                topk_idx=tk, v0_resid=v0t, v_resid_lambda=vlt,
                eps=1e-6, n_prefix_tokens=R, l_base=L_base, hw=HW,
            )

        assert torch.autograd.gradcheck(
            _prep_fn, (q_gc, k_gc, v_gc, v0_gc, qw_gc, kw_gc, vl_gc), eps=1e-6, atol=1e-5, rtol=1e-4
        )


# ---------------------------------------------------------------------------
# 4. Full `CorrHyena4DV3` (`2-Tap`, `2H:2G:4A` Topology) Patch/Unpatch Lifecycle (CPU)
# ---------------------------------------------------------------------------

def test_model_patch_unpatch_2tap_cpu_lifecycle() -> None:
    torch.manual_seed(42)
    cfg = VOSModelConfig(
        img_size=128,
        patch_size=16,
        t_len=4,
        d_model=128,
        d_ff=256,
        n_layers=8,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"),
        head_dim=64,
        stem_c2=16,
        stem_c4=32,
        dec_dim=64,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        corr_mid_requery=True,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        asym_kv_pool=True,
        asym_kv_min_hw=4,
        two_tap_decoder=True,
        use_s8_anchor_corr=True,
        use_s2_convex_up=False,
        use_sobel_boundary=False,
        num_registers=4,
        kernel_groups=8,
        kernel_hidden_dim=16,
        kernel_num_layers=2,
        num_blocks=2,
        stem_norm="gn",
    )
    model = CorrHyena4DV3(cfg).eval()
    B, T, H, W = 2, 4, 128, 128
    rgb = torch.randn(B, T, 3, H, W)
    pm = torch.zeros(B, 1, H, W)
    pm[:, :, 40:84, 40:84] = 1.0

    with torch.no_grad():
        base_out = model(rgb, pm)

    # Patch ONLY HR64-RidgeLDA first -> verify exact step-0 output identity!
    rep_hr = patch_model_hr64_ridgelda_asymtopk_gen9(
        model, HR64AsymTopKConfig(enable_hr64_ridgelda=True, enable_asymkv_topk=False, d_lda=16, fuse_hidden=32)
    )
    assert rep_hr["hr64_installed"] is True
    assert rep_hr["rmsnorm2d_count"] == 0 and rep_hr["groupnorm_count"] > 0
    with torch.no_grad():
        hr_out = model(rgb, pm)
    assert "hr64_lda_stats" in hr_out and hr_out["hr64_lda_stats"].shape == (B, T, 4)
    assert torch.allclose(hr_out["mask_logits"], base_out["mask_logits"], atol=1e-6)
    assert torch.allclose(hr_out["occ_logits"], base_out["occ_logits"], atol=1e-6)
    assert unpatch_model_hr64_ridgelda_asymtopk_gen9(model) is True

    # Now patch BOTH HR64-RidgeLDA + AsymKV-TopK on deep layers (6, 7) and verify train fwd+bwd!
    model.train()
    rep_both = patch_model_hr64_ridgelda_asymtopk_gen9(
        model,
        HR64AsymTopKConfig(
            enable_hr64_ridgelda=True,
            enable_asymkv_topk=True,
            topk_layers=(6, 7),
            d_lda=16,
            fuse_hidden=32,
            asym_kv_min_hw=4,
        ),
    )
    assert rep_both["asymkv_topk_layers"] == [6, 7]
    assert rep_both["rmsnorm2d_count"] == 0
    out_train = model(rgb, pm)
    assert "hr64_lda_stats" in out_train
    assert model._gen9_hr64_state_bus["topk_calls"] == 2
    assert model._gen9_hr64_state_bus["topk_idx"] is None
    assert model._gen9_hr64_state_bus["p_mid"] is None and model._gen9_hr64_state_bus["fg_bg_margin"] is None
    loss = out_train["mask_logits"].float().pow(2).mean() + out_train["occ_logits"].float().pow(2).mean()
    loss.backward()

    # Check gradients flow cleanly into HR64-RidgeLDA + layer 6/7 attention weights!
    s8_wrap = model.decoder.s8_anchor_corr
    assert s8_wrap.hr64.occ_proj is None  # default inject_occ_residual=False!
    assert s8_wrap.hr64.fuse[1].weight.grad is not None and torch.isfinite(s8_wrap.hr64.fuse[1].weight.grad).all()
    for li in (6, 7):
        g_wk = model.blocks[li].mixer.wk.weight.grad
        assert g_wk is not None and torch.isfinite(g_wk).all() and g_wk.abs().max().item() > 0.0

    # Unpatch restores exact baseline eval output!
    model.eval()
    assert unpatch_model_hr64_ridgelda_asymtopk_gen9(model) is True
    with torch.no_grad():
        restored_out = model(rgb, pm)
    assert "hr64_lda_stats" not in restored_out
    assert torch.allclose(restored_out["mask_logits"], base_out["mask_logits"], atol=1e-6)


# ---------------------------------------------------------------------------
# 5. GB300 GPU: Triton Parity, Determinism, Spill/SMEM Audit, `torch.compile(fullgraph=True)`
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 Triton kernel verification")
def test_gb300_triton_parity_determinism_spills_and_compile() -> None:
    device = torch.device("cuda")
    torch.manual_seed(123)

    # Poison allocator first so any uninitialized output tail would surface immediately!
    poison = torch.full((4, 1024, 2048), 999.0, device=device, dtype=torch.bfloat16)
    del poison

    # 5a. Pool+Gather parity (even 32x32, 40x40, AND odd 25x33; unique AND duplicate indices; FP32 & BF16!)
    for (B, T, H, W, R, C, K), dt, uniq in (
        ((2, 8, 32, 32, 8, 256, 64), torch.float32, True),
        ((2, 8, 32, 32, 8, 2048, 64), torch.bfloat16, True),
        ((2, 8, 40, 40, 8, 512, 96), torch.bfloat16, True),
        ((2, 4, 25, 33, 8, 192, 32), torch.float32, True),
        ((2, 4, 16, 16, 8, 128, 16), torch.bfloat16, False),
    ):
        HW = H * W
        L_q = R + T * HW
        x = torch.randn(B, L_q, C, device=device, dtype=dt)
        if uniq:
            tk = torch.stack(
                [torch.stack([torch.randperm(HW, device=device)[:K] for _ in range(T - 1)], dim=0) for _ in range(B)],
                dim=0,
            )
        else:
            tk = torch.randint(0, 4, (B, T - 1, K), device=device)

        x_tri = x.clone().requires_grad_(True)
        x_ref = x.clone().requires_grad_(True)
        y_tri = asymkv_topk_pool_gather(x_tri, tk, (T, H, W), n_prefix_tokens=R, stride=2, unique_indices=uniq)
        y_ref = asymkv_topk_pool_gather_pytorch_ref(x_ref, tk, T, H, W, R, 2)
        tol = 1e-5 if dt == torch.float32 else 1.5e-2
        assert (y_tri - y_ref).abs().max().item() <= tol, f"pool fwd mismatch ({H}x{W} {dt} uniq={uniq})"

        g = torch.randn_like(y_tri)
        y_tri.backward(g)
        y_ref.backward(g)
        if dt == torch.float32:
            assert (x_tri.grad - x_ref.grad).abs().max().item() <= tol, f"pool bwd mismatch ({H}x{W} {dt} uniq={uniq})"
        else:
            assert torch.allclose(x_tri.grad, x_ref.grad, atol=2.0e-2, rtol=2.0e-2), (
                f"pool bwd mismatch ({H}x{W} {dt} uniq={uniq}) max={(x_tri.grad - x_ref.grad).abs().max().item()}"
            )

        # Bitwise 0.0 determinism check on unique_indices=True
        if uniq:
            x_det = x.clone().requires_grad_(True)
            y_det = asymkv_topk_pool_gather(x_det, tk, (T, H, W), n_prefix_tokens=R, stride=2, unique_indices=True)
            y_det.backward(g)
            assert torch.equal(y_tri, y_det) and torch.equal(x_tri.grad, x_det.grad)

    # 5b. Hybrid K RMSNorm + 3D-RoPE -> BHLD parity (512^2 L_kv=3272 & 640^2 L_kv=5080, autocast BF16 0 warnings!)
    for (T, H, W, K_tok), dt in (((8, 32, 32, 64), torch.bfloat16), ((8, 40, 40, 96), torch.bfloat16), ((4, 16, 16, 16), torch.float32)):
        B, R, H_kv, D = 2, 8, 16, 128
        HW = H * W
        L_base = R + HW + (T - 1) * ((H + 1) // 2) * ((W + 1) // 2)
        L_kv = L_base + (T - 1) * K_tok
        k_t = torch.randn(B, L_kv, H_kv, D, device=device, dtype=dt)
        w_t = torch.randn(D, device=device, dtype=torch.float32)
        ang_b = torch.randn(L_base - R, D // 2, device=device, dtype=torch.float32) * 3.14159265
        k_bcos = ang_b.cos()
        k_bsin = ang_b.sin()
        ang_q = torch.randn(T * HW, D // 2, device=device, dtype=torch.float32) * 3.14159265
        q_cos = ang_q.cos()
        q_sin = ang_q.sin()
        tk = torch.stack(
            [torch.stack([torch.randperm(HW, device=device)[:K_tok] for _ in range(T - 1)], dim=0) for _ in range(B)],
            dim=0,
        )

        k1 = k_t.clone().requires_grad_(True)
        w1 = w_t.clone().requires_grad_(True)
        k2 = k_t.clone().requires_grad_(True)
        w2 = w_t.clone().requires_grad_(True)
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dt == torch.bfloat16)):
                y1 = asymkv_topk_k_norm_rope(
                    k1, k_norm_w=w1, k_base_cos=k_bcos, k_base_sin=k_bsin, q_cos=q_cos, q_sin=q_sin,
                    topk_idx=tk, n_prefix_tokens=R, l_base=L_base, hw=HW, eps=1e-6,
                )
        assert not any("Mismatch dtype" in str(x.message) for x in wrec)
        y2 = asymkv_topk_k_norm_rope_pytorch_ref(k2, w2, k_bcos, k_bsin, q_cos, q_sin, tk, R, L_base, HW, 1e-6)
        if dt == torch.float32:
            assert (y1 - y2).abs().max().item() <= 1e-4, f"k_rope fwd mismatch ({H}x{W} {dt})"
        else:
            torch.testing.assert_close(y1, y2, atol=2.5e-2, rtol=1.5e-2)

        gy = torch.randn_like(y1)
        y1.backward(gy)
        y2.backward(gy)
        if dt == torch.float32:
            assert (k1.grad - k2.grad).abs().max().item() <= 1e-4, f"k_rope bwd dk mismatch ({H}x{W} {dt})"
        else:
            torch.testing.assert_close(k1.grad, k2.grad, atol=2.5e-2, rtol=1.5e-2)
        dw_rel = (w1.grad - w2.grad).abs().max().item() / max(1.0, w2.grad.abs().max().item())
        assert dw_rel <= (1e-4 if dt == torch.float32 else 1.5e-2), f"k_rope bwd dw rel={dw_rel}"

        # Bitwise 0.0 determinism check on both fwd and bwd (zero-atomic dw reduction!)
        k3 = k_t.clone().requires_grad_(True)
        w3 = w_t.clone().requires_grad_(True)
        y3 = asymkv_topk_k_norm_rope(
            k3, k_norm_w=w3, k_base_cos=k_bcos, k_base_sin=k_bsin, q_cos=q_cos, q_sin=q_sin,
            topk_idx=tk, n_prefix_tokens=R, l_base=L_base, hw=HW, eps=1e-6,
        )
        y3.backward(gy)
        assert torch.equal(y1, y3) and torch.equal(k1.grad, k3.grad) and torch.equal(w1.grad, w3.grad)

    # 5b2. Pure-Triton 1-CTA 64x64 SPD Cholesky solve parity + determinism (D=64 & padded D=48!)
    for D_c in (64, 48):
        B_c = 4
        X_c = torch.randn(B_c, D_c, 128, device=device, dtype=torch.float32) * 0.25
        A_base = (X_c @ X_c.transpose(-1, -2)) / 128.0 + 0.10 * torch.eye(D_c, device=device, dtype=torch.float32)
        rhs_base = torch.randn(B_c, D_c, device=device, dtype=torch.float32)
        A1 = A_base.clone().requires_grad_(True)
        r1 = rhs_base.clone().requires_grad_(True)
        A2 = A_base.clone().requires_grad_(True)
        r2 = rhs_base.clone().requires_grad_(True)
        x1 = cholesky_solve_64_spd(A1, r1)
        L_ref = torch.linalg.cholesky(A2)
        x2 = torch.cholesky_solve(r2.unsqueeze(-1), L_ref).squeeze(-1)
        assert (x1 - x2).abs().max().item() < 1e-4, f"chol64 fwd mismatch D={D_c}: {(x1 - x2).abs().max().item()}"
        gx = torch.randn_like(x1)
        x1.backward(gx)
        x2.backward(gx)
        assert (r1.grad - r2.grad).abs().max().item() < 1e-4
        # Compare symmetrized grad_A (since A is symmetric SPD, upper+lower projection matches exactly!)
        ga1_sym = 0.5 * (A1.grad + A1.grad.transpose(-1, -2))
        ga2_sym = 0.5 * (A2.grad + A2.grad.transpose(-1, -2))
        assert (ga1_sym - ga2_sym).abs().max().item() < 2e-4
        # 0.0 bitwise determinism
        A3 = A_base.clone().requires_grad_(True)
        r3 = rhs_base.clone().requires_grad_(True)
        x3 = cholesky_solve_64_spd(A3, r3)
        x3.backward(gx)
        assert torch.equal(x1, x3) and torch.equal(A1.grad, A3.grad) and torch.equal(r1.grad, r3.grad)

    # 5b3. Regression guards for `#593`: (a) int32 vs int64 topk_idx cache-key dtype separation on identical shape,
    #      (b) mixed-dtype (fp32 A, bf16 rhs) CUDA + FakeTensor dtype match, (c) FP64 preserved under CUDA autocast!
    x_dt = torch.randn(2, 8 + 4 * 256, 128, device=device, dtype=torch.bfloat16)
    tk_i64 = torch.stack([torch.stack([torch.randperm(256, device=device)[:16] for _ in range(3)], dim=0) for _ in range(2)], dim=0)
    tk_i32 = tk_i64.to(torch.int32)
    y_i32 = asymkv_topk_pool_gather(x_dt, tk_i32, (4, 16, 16), n_prefix_tokens=8, stride=2)
    y_i64 = asymkv_topk_pool_gather(x_dt, tk_i64, (4, 16, 16), n_prefix_tokens=8, stride=2)
    assert torch.equal(y_i32, y_i64), "Cache collision between int32 and int64 topk_idx!"

    A_gmix = (torch.eye(16, device=device, dtype=torch.float32).unsqueeze(0).expand(2, 16, 16).clone() * 2.0).requires_grad_(True)
    r_gmix = torch.randn(2, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    x_gmix = cholesky_solve_64_spd(A_gmix, r_gmix)
    assert x_gmix.dtype == torch.bfloat16 and torch.isfinite(x_gmix).all()
    x_gmix.float().sum().backward()
    assert A_gmix.grad is not None and A_gmix.grad.dtype == torch.float32 and torch.isfinite(A_gmix.grad).all()
    assert r_gmix.grad is not None and r_gmix.grad.dtype == torch.bfloat16 and torch.isfinite(r_gmix.grad).all()

    A_f64 = (torch.eye(16, device=device, dtype=torch.float64).unsqueeze(0).expand(2, 16, 16).clone() * 2.0).requires_grad_(True)
    r_f64 = torch.randn(2, 16, device=device, dtype=torch.float64, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_f64 = cholesky_solve_64_spd(A_f64, r_f64)
    assert x_f64.dtype == torch.float64, f"FP64 cholesky_solve_64_spd downcast under autocast: {x_f64.dtype}"
    x_f64.sum().backward()
    assert A_f64.grad is not None and A_f64.grad.dtype == torch.float64

    # 5b4. 1-Pass Fused `asymkv_topk_bf16_qkv_prep` CUDA Triton parity & 0.0 bitwise det (partial L_v0==L_base & full L_v0==L_kv!)
    for dt_p in (torch.float32, torch.bfloat16):
        B_p, T_p, H_p, W_p, R_p, H_hd, D_p, K_p = 2, 4, 16, 16, 8, 8, 128, 16
        HW_p = H_p * W_p
        L_q_p = R_p + T_p * HW_p
        L_b_p = R_p + HW_p + (T_p - 1) * 64
        L_kv_p = L_b_p + (T_p - 1) * K_p
        ang_qp = torch.randn(T_p * HW_p, D_p // 2, device=device, dtype=torch.float32) * 3.14159265
        ang_kb = torch.randn(L_b_p - R_p, D_p // 2, device=device, dtype=torch.float32) * 3.14159265
        cq_p, sq_p = ang_qp.cos(), ang_qp.sin()
        ckb_p, skb_p = ang_kb.cos(), ang_kb.sin()
        tk_p = torch.stack(
            [torch.stack([torch.randperm(HW_p, device=device)[:K_p] for _ in range(T_p - 1)], dim=0) for _ in range(B_p)],
            dim=0,
        )
        for l_v0_p in (L_b_p, L_kv_p):
            q_src = torch.randn(B_p, L_q_p, H_hd, D_p, device=device, dtype=dt_p)
            k_src = torch.randn(B_p, L_kv_p, H_hd, D_p, device=device, dtype=dt_p)
            v_src = torch.randn(B_p, L_kv_p, H_hd, D_p, device=device, dtype=dt_p)
            v0_src = torch.randn(B_p, l_v0_p, H_hd, D_p, device=device, dtype=dt_p)
            qw_src = torch.randn(D_p, device=device, dtype=dt_p)
            kw_src = torch.randn(D_p, device=device, dtype=dt_p)
            vl_src = torch.randn(H_hd, device=device, dtype=torch.float32)

            t1 = [x.clone().requires_grad_(True) for x in (q_src, k_src, v_src, v0_src, qw_src, kw_src, vl_src)]
            t2 = [x.clone().requires_grad_(True) for x in (q_src, k_src, v_src, v0_src, qw_src, kw_src, vl_src)]
            qo1, ko1, vo1 = asymkv_topk_bf16_qkv_prep(
                t1[0], t1[1], t1[2],
                q_norm_w=t1[4], k_norm_w=t1[5], cos_q=cq_p, sin_q=sq_p, cos_k_base=ckb_p, sin_k_base=skb_p,
                topk_idx=tk_p, v0_resid=t1[3], v_resid_lambda=t1[6],
                eps=1e-6, n_prefix_tokens=R_p, l_base=L_b_p, hw=HW_p,
            )
            # Exact PyTorch reference
            qo2 = asymkv_topk_k_norm_rope_pytorch_ref(t2[0], t2[4], cq_p, sq_p, None, None, tk_p.new_empty((B_p, 0, 0)), R_p, L_q_p, HW_p, 1e-6)
            ko2 = asymkv_topk_k_norm_rope_pytorch_ref(t2[1], t2[5], ckb_p, skb_p, cq_p, sq_p, tk_p, R_p, L_b_p, HW_p, 1e-6)
            lam2 = torch.sigmoid(t2[6].float()).view(1, 1, H_hd, 1)
            v2_f = t2[2].float()
            v02_f = t2[3].float()
            v_blend = (1.0 - lam2) * v2_f[:, :l_v0_p] + lam2 * v02_f
            vo2_blhd = (v_blend if l_v0_p == L_kv_p else torch.cat([v_blend, v2_f[:, l_v0_p:]], dim=1)).to(dtype=dt_p)
            vo2 = vo2_blhd.transpose(1, 2).contiguous()

            gq, gk, gv = torch.randn_like(qo1), torch.randn_like(ko1), torch.randn_like(vo1)
            torch.autograd.backward((qo1, ko1, vo1), (gq, gk, gv))
            torch.autograd.backward((qo2, ko2, vo2), (gq, gk, gv))
            if dt_p == torch.float32:
                for a, b in ((qo1, qo2), (ko1, ko2), (vo1, vo2)):
                    assert (a - b).abs().max().item() < 1e-4
                for a, b in zip(t1, t2):
                    rel = (a.grad - b.grad).abs().max().item() / max(1.0, b.grad.abs().max().item())
                    assert rel < 1e-4, f"bf16_qkv_prep fp32 bwd rel={rel}"
            else:
                for a, b in ((qo1, qo2), (ko1, ko2), (vo1, vo2)):
                    torch.testing.assert_close(a, b, atol=2.5e-2, rtol=1.5e-2)
                for a, b in zip(t1, t2):
                    rel = (a.grad.float() - b.grad.float()).abs().max().item() / max(1.0, b.grad.float().abs().max().item())
                    assert rel < 2.5e-2, f"bf16_qkv_prep bf16 bwd rel={rel}"

            # 0.0 bitwise determinism across ALL outputs and ALL 7 grads
            t3 = [x.clone().requires_grad_(True) for x in (q_src, k_src, v_src, v0_src, qw_src, kw_src, vl_src)]
            qo3, ko3, vo3 = asymkv_topk_bf16_qkv_prep(
                t3[0], t3[1], t3[2],
                q_norm_w=t3[4], k_norm_w=t3[5], cos_q=cq_p, sin_q=sq_p, cos_k_base=ckb_p, sin_k_base=skb_p,
                topk_idx=tk_p, v0_resid=t3[3], v_resid_lambda=t3[6],
                eps=1e-6, n_prefix_tokens=R_p, l_base=L_b_p, hw=HW_p,
            )
            torch.autograd.backward((qo3, ko3, vo3), (gq, gk, gv))
            assert torch.equal(qo1, qo3) and torch.equal(ko1, ko3) and torch.equal(vo1, vo3)
            for a, c in zip(t1, t3):
                assert torch.equal(a.grad, c.grad)

    # 5b4-eq1. Regression guard for Triton 3.9 `equal_to_1` (`a == 1`) `spec_sig` specialization (`K_tok=1 -> K_tok=5` without cache clear!)
    for k_eq in (1, 5):
        B_e, T_e, H_e, W_e, R_e, H_he, D_e = 1, 3, 8, 8, 1, 4, 64
        HW_e = H_e * W_e
        L_q_e = R_e + T_e * HW_e
        L_b_e = R_e + HW_e + (T_e - 1) * 16
        L_kv_e = L_b_e + (T_e - 1) * k_eq
        ang_qe = torch.randn(T_e * HW_e, D_e // 2, device=device, dtype=torch.float32) * 3.14159265
        ang_ke = torch.randn(L_b_e - R_e, D_e // 2, device=device, dtype=torch.float32) * 3.14159265
        tk_e = torch.stack([torch.stack([torch.randperm(HW_e, device=device)[:k_eq] for _ in range(T_e - 1)], dim=0)], dim=0)
        q_e = torch.randn(B_e, L_q_e, H_he, D_e, device=device, dtype=torch.float32)
        k_e = torch.randn(B_e, L_kv_e, H_he, D_e, device=device, dtype=torch.float32)
        v_e = torch.randn(B_e, L_kv_e, H_he, D_e, device=device, dtype=torch.float32)
        qw_e = torch.randn(D_e, device=device, dtype=torch.float32)
        kw_e = torch.randn(D_e, device=device, dtype=torch.float32)
        _, ko_e, _ = asymkv_topk_bf16_qkv_prep(
            q_e, k_e, v_e, q_norm_w=qw_e, k_norm_w=kw_e,
            cos_q=ang_qe.cos(), sin_q=ang_qe.sin(), cos_k_base=ang_ke.cos(), sin_k_base=ang_ke.sin(),
            topk_idx=tk_e, eps=1e-6, n_prefix_tokens=R_e, l_base=L_b_e, hw=HW_e,
        )
        ko_ref_e = asymkv_topk_k_norm_rope_pytorch_ref(
            k_e, kw_e, ang_ke.cos(), ang_ke.sin(), ang_qe.cos(), ang_qe.sin(), tk_e, R_e, L_b_e, HW_e, 1e-6
        )
        assert (ko_e - ko_ref_e).abs().max().item() < 1e-4, f"equal_to_1 cache collision at K_tok={k_eq}"

    # 5b5. `s15_asymkv_topk_qkv_prep_fp8_sdpa` Step-0 ring seed + Steps 1..2 delayed-amax FP8 SDPA parity (partial L_v0==L_base!)
    if _cudnn_fp8_mod.is_cudnn_fp8_sdpa_available(device):
        B_s, T_s, H_s, W_s, R_s, H_hd, D_s, K_s = 2, 4, 16, 16, 8, 8, 128, 16
        HW_s = H_s * W_s
        L_q_s = R_s + T_s * HW_s
        L_b_s = R_s + HW_s + (T_s - 1) * 64
        L_kv_s = L_b_s + (T_s - 1) * K_s
        ang_qs = torch.randn(T_s * HW_s, D_s // 2, device=device, dtype=torch.float32) * 3.14159265
        ang_ks = torch.randn(L_b_s - R_s, D_s // 2, device=device, dtype=torch.float32) * 3.14159265
        cq_s, sq_s = ang_qs.cos(), ang_qs.sin()
        ckb_s, skb_s = ang_ks.cos(), ang_ks.sin()
        tk_s = torch.stack(
            [torch.stack([torch.randperm(HW_s, device=device)[:K_s] for _ in range(T_s - 1)], dim=0) for _ in range(B_s)],
            dim=0,
        )
        for out_bhld_flag in (False, True):
            ring_s = _s15.create_s15_amax_ring(device)
            for step_k in range(3):  # Step 0 seeds ring; Steps 1 & 2 exercise delayed-amax FP8 path!
                q_s = torch.randn(B_s, L_q_s, H_hd, D_s, device=device, dtype=torch.bfloat16) * 0.5
                k_s = torch.randn(B_s, L_kv_s, H_hd, D_s, device=device, dtype=torch.bfloat16) * 0.5
                v_s = torch.randn(B_s, L_kv_s, H_hd, D_s, device=device, dtype=torch.bfloat16) * 0.5
                v0_s = torch.randn(B_s, L_b_s, H_hd, D_s, device=device, dtype=torch.bfloat16) * 0.5
                qw_s = torch.ones(D_s, device=device, dtype=torch.bfloat16)
                kw_s = torch.ones(D_s, device=device, dtype=torch.bfloat16)
                vl_s = torch.zeros(H_hd, device=device, dtype=torch.float32)

                u1 = [x.clone().requires_grad_(True) for x in (q_s, k_s, v_s, v0_s, qw_s, kw_s, vl_s)]
                u2 = [x.clone().requires_grad_(True) for x in (q_s, k_s, v_s, v0_s, qw_s, kw_s, vl_s)]
                o_s15 = s15_asymkv_topk_qkv_prep_fp8_sdpa(
                    u1[0], u1[1], u1[2],
                    q_norm_w=u1[4], k_norm_w=u1[5], cos_q=cq_s, sin_q=sq_s, cos_k_base=ckb_s, sin_k_base=skb_s,
                    topk_idx=tk_s, v0_resid=u1[3], v_resid_lambda=u1[6], amax_ring=ring_s,
                    eps=1e-6, n_prefix_tokens=R_s, l_base=L_b_s, hw=HW_s,
                    out_bhld=out_bhld_flag, return_kv=False, use_delayed_amax=True,
                )
                q_ref, k_ref, v_ref = asymkv_topk_bf16_qkv_prep(
                    u2[0].float(), u2[1].float(), u2[2].float(),
                    q_norm_w=u2[4].float(), k_norm_w=u2[5].float(),
                    cos_q=cq_s, sin_q=sq_s, cos_k_base=ckb_s, sin_k_base=skb_s,
                    topk_idx=tk_s, v0_resid=u2[3].float(), v_resid_lambda=u2[6].float(),
                    eps=1e-6, n_prefix_tokens=R_s, l_base=L_b_s, hw=HW_s,
                )
                o_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref)
                go = torch.randn_like(o_s15)
                o_s15.backward(go)
                o_ref.backward(go.float())
                cos_o = F.cosine_similarity(o_s15.float().reshape(-1), o_ref.float().reshape(-1), dim=0).item()
                assert cos_o > 0.995, f"S15b AsymKV-TopK fwd cos={cos_o} (step={step_k}, bhld={out_bhld_flag})"
                for idx_g, (a, b) in enumerate(zip(u1, u2)):
                    assert a.grad is not None and torch.isfinite(a.grad).all()
                    cos_g = F.cosine_similarity(a.grad.float().reshape(-1), b.grad.float().reshape(-1), dim=0).item()
                    assert cos_g > 0.985, f"S15b AsymKV-TopK grad[{idx_g}] cos={cos_g} (step={step_k}, bhld={out_bhld_flag})"
                    # `#828`: cosine alone is scale-blind -> also pin the gradient norm ratio.
                    # Measured on GB300: dense q/k/v/v0 grads 0.996-0.999; D=128 norm-weight grads 0.98-1.01;
                    # the H=8 `v_resid_lambda` grad is a sum of zero-mean random products (random-walk signal,
                    # FP8 noise of the same order) -> symmetric 0.98-1.067 scatter, so it gets a wider band.
                    norm_ratio = a.grad.float().norm().item() / max(b.grad.float().norm().item(), 1e-30)
                    lo_r, hi_r = ((0.98, 1.02), (0.98, 1.02), (0.98, 1.02), (0.98, 1.02), (0.95, 1.05), (0.95, 1.05), (0.85, 1.15))[idx_g]
                    assert lo_r <= norm_ratio <= hi_r, (
                        f"S15b AsymKV-TopK grad[{idx_g}] norm_ratio={norm_ratio} (step={step_k}, bhld={out_bhld_flag})"
                    )

    # 5c. Register spills == 0, SMEM <= 99 KiB across ALL 10 Triton kernels, AND verify `bar.sync` in chol64_fwd PTX!
    spill_count = 0
    max_smem = 0
    checked_kernels = 0
    chol_fwd_bar_verified = False
    all_triton_kernels = (
        mod._asymkv_topk_pool_gather_fwd_kernel,
        mod._asymkv_pool_bwd_kernel,
        mod._asymkv_topk_scatter_bwd_unique_kernel,
        mod._asymkv_topk_k_norm_rope_fwd_kernel,
        mod._asymkv_topk_k_norm_rope_bwd_kernel,
        mod._cholesky_solve_64_fwd_kernel,
        mod._cholesky_solve_64_bwd_kernel,
        *get_s15_asymkv_topk_triton_kernels(),
    )
    spill_details: list[str] = []
    for kobj in all_triton_kernels:
        dev_caches = getattr(kobj, "device_caches", {})
        for entry in dev_caches.values():
            cache_dict = entry[0] if isinstance(entry, tuple) else entry
            for compiled in cache_dict.values():
                checked_kernels += 1
                sp = int(getattr(compiled, "n_spills", getattr(compiled.metadata, "n_spills", 0)))
                spill_count += sp
                if sp > 0:
                    spill_details.append(f"{getattr(kobj, '__name__', str(kobj))}:spills={sp}")
                max_smem = max(max_smem, int(getattr(compiled.metadata, "shared", 0)))
                if kobj is mod._cholesky_solve_64_fwd_kernel:
                    ptx_txt = compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""
                    # Confirm CTA barrier exists strictly AFTER L_mat st.global and BEFORE post-store ld.global!
                    first_st = ptx_txt.find("st.global")
                    bar_after_st = ptx_txt.find("bar.sync", first_st) if first_st != -1 else -1
                    ld_after_st = ptx_txt.find("ld.global", first_st) if first_st != -1 else -1
                    assert first_st != -1 and bar_after_st != -1 and ld_after_st != -1 and bar_after_st < ld_after_st, (
                        f"Missing bar.sync between st.global ({first_st}) and ld.global ({ld_after_st}) in chol64_fwd PTX!"
                    )
                    chol_fwd_bar_verified = True
    assert checked_kernels >= 10, f"Expected all 10 Triton kernels compiled, got {checked_kernels}"
    assert chol_fwd_bar_verified, "Failed to inspect _cholesky_solve_64_fwd_kernel PTX!"
    assert spill_count == 0, f"Detected {spill_count} Blackwell register spills: {spill_details}"
    assert max_smem <= 99 * 1024, f"SMEM exceeded 99 KiB: {max_smem}"

    # 5d. `torch.compile(fullgraph=True)` zero graph breaks on HR64RidgeLDAMatcher AND AsymKV-TopK ops!
    matcher = HR64RidgeLDAMatcher(c4=128, dec_dim=256, d_lda=64, k_neg=8).to(device=device, dtype=torch.bfloat16)
    matcher.log_lambda.data = matcher.log_lambda.data.float()
    matcher.log_tau.data = matcher.log_tau.data.float()
    c_matcher = torch.compile(matcher, fullgraph=True)
    f8 = torch.randn(16, 256, 32, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    f4 = torch.randn(16, 128, 64, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    pm = torch.zeros(2, 1, 256, 256, device=device, dtype=torch.float32)
    pm[:, :, 96:144, 96:144] = 1.0
    f8_o, st_o, mp_o = c_matcher(f8, f4, pm, 2, 8)
    (f8_o.float().sum() + st_o.float().sum() + mp_o.float().sum()).backward()
    assert f8.grad is not None and f4.grad is not None and torch.isfinite(f4.grad).all()

    def _compile_ops_fn(x_in, tk_in, w_in, kbc, kbs, qc, qs):
        x_kv = asymkv_topk_pool_gather(x_in, tk_in, (4, 16, 16), n_prefix_tokens=8, stride=2)
        k4 = x_kv.view(2, -1, 4, 32)
        return asymkv_topk_k_norm_rope(
            k4, k_norm_w=w_in, k_base_cos=kbc, k_base_sin=kbs, q_cos=qc, q_sin=qs,
            topk_idx=tk_in, n_prefix_tokens=8, l_base=8 + 256 + 3 * 64, hw=256,
        )

    c_ops = torch.compile(_compile_ops_fn, fullgraph=True)
    x_c = torch.randn(2, 8 + 4 * 256, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    tk_c = torch.stack([torch.stack([torch.randperm(256, device=device)[:16] for _ in range(3)], dim=0) for _ in range(2)], dim=0)
    w_c = torch.ones(32, device=device, dtype=torch.float32, requires_grad=True)
    y_c = c_ops(
        x_c, tk_c, w_c,
        torch.ones(256 + 3 * 64, 16, device=device), torch.zeros(256 + 3 * 64, 16, device=device),
        torch.ones(4 * 256, 16, device=device), torch.zeros(4 * 256, 16, device=device),
    )
    y_c.float().sum().backward()
    assert x_c.grad is not None and w_c.grad is not None and torch.isfinite(x_c.grad).all()
    print(f"\n[GB300 Spill Audit] checked={checked_kernels} kernels, n_spills={spill_count}, max_smem={max_smem / 1024:.2f} KiB")


# ---------------------------------------------------------------------------
# 6. GB300 GPU: `S15b` FP8 SDPA `(8200, 3272)` & `(12808, 5080)` + `<1.8 ms/step` Microbenchmark
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 S15b FP8 SDPA & speed bench")
def test_gb300_s15b_fp8_sdpa_and_sub_1p8ms_microbench() -> None:
    device = torch.device("cuda")
    torch.manual_seed(2029)
    B, T, R = 4, 8, 8
    D_model, H_heads, HD = 2048, 16, 128

    # 6a. Verify S15b delayed-amax cuDNN FP8 SDPA works cleanly on BOTH (8200, 3272) @ 512^2 AND (12808, 5080) @ 640^2
    #     WITH partial `v0_resid (L_v0 == L_base)` AND `0` fallback to unfused `a3d` FP8 SDPA!
    _cudnn_fp8_mod.clear_cudnn_fp8_sdpa_cache()
    a3d.clear_cudnn_fp8_sdpa_cache()
    has_fp8_sdpa = _cudnn_fp8_mod.is_cudnn_fp8_sdpa_available(device)
    attn_layer = a3d.FlashAttention3D(
        D_model,
        n_heads=H_heads,
        head_dim=HD,
        qk_norm=True,
        use_3d_rope=True,
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_min_hw=24,
        default_grid_thw=(T, 32, 32),
    ).to(device=device, dtype=torch.bfloat16)
    attn_layer.train()
    if has_fp8_sdpa:
        _s15.patch_fa3d_fused_fp8_sdpa(
            attn_layer,
            static_train_ls=ASYMKV_TOPK_FP8_SDPA_QLS,
            static_kv_ls=ASYMKV_TOPK_FP8_SDPA_KVLS,
            use_delayed_amax=True,
        )
    attn_layer._fp8_sdpa_static_ls = ASYMKV_TOPK_FP8_SDPA_QLS
    attn_layer._fp8_sdpa_static_kv_ls = ASYMKV_TOPK_FP8_SDPA_KVLS
    v_lam_param = torch.zeros(H_heads, device=device, dtype=torch.float32, requires_grad=True)

    for H, W, exp_lq, exp_lb, exp_lkv in ((32, 32, 8200, 2824, 3272), (40, 40, 12808, 4408, 5080)):
        HW = H * W
        assert R + T * HW == exp_lq
        assert compute_asymkv_topk_lkv((T, H, W), n_prefix_tokens=R, stride=2) == exp_lkv
        p_mid = torch.rand(B, T, H, W, device=device)
        mrg = torch.randn(B, T, H, W, device=device)
        tk_idx, K_sel = select_asymkv_topk_indices(p_mid, mrg)
        assert K_sel == (64 if H == 32 else 96)

        for _step in range(2):  # Step 0 seeds ring, Step 1 hits delayed-amax!
            x_in = torch.randn(B, exp_lq, D_model, device=device, dtype=torch.bfloat16, requires_grad=True)
            v0_in = torch.randn(B, exp_lb, H_heads, HD, device=device, dtype=torch.bfloat16, requires_grad=True)
            out = forward_fa3d_asymkv_topk(
                attn_layer, x_in, thw=(T, H, W), n_prefix_tokens=R, topk_idx=tk_idx,
                v0_resid=v0_in, v_resid_lambda=v_lam_param,
            )
            assert out.shape == (B, exp_lq, D_model) and torch.isfinite(out).all()
            out.float().mean().backward()
            assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
            assert v0_in.grad is not None and torch.isfinite(v0_in.grad).all()
            assert v_lam_param.grad is not None and torch.isfinite(v_lam_param.grad).all()
            attn_layer.zero_grad(set_to_none=True)
            v_lam_param.grad = None
    if has_fp8_sdpa:
        s15_fwd = {(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE}
        s15_bwd = {(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE}
        assert (8200, 3272) in s15_fwd and (8200, 3272) in s15_bwd
        assert (12808, 5080) in s15_fwd and (12808, 5080) in s15_bwd
        assert len(a3d._CUDNN_FWD_PLAN_CACHE) == 0 and len(a3d._CUDNN_BWD_PLAN_CACHE) == 0

    # 6b. Measure combined `HR64-RidgeLDA (no_occ) + 2x S15b AsymKV-TopK delta` fwd+bwd latency at 512^2!
    matcher = HR64RidgeLDAMatcher(c4=128, dec_dim=256, d_lda=64, k_neg=8).to(device=device, dtype=torch.bfloat16)
    matcher.log_lambda.data = matcher.log_lambda.data.float()
    matcher.log_tau.data = matcher.log_tau.data.float()
    # Match live model `enable_channels_last_conv()`!
    for sub in matcher.modules():
        if isinstance(sub, nn.Conv2d) and sub.weight.ndim == 4:
            sub.weight.data = sub.weight.data.to(memory_format=torch.channels_last)

    f8_512 = torch.randn(B * T, 256, 64, 64, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f4_512 = torch.randn(B * T, 128, 128, 128, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    pm_512 = torch.zeros(B, 1, 512, 512, device=device, dtype=torch.float32)
    pm_512[:, :, 200:264, 200:264] = 1.0
    g_f8 = torch.randn_like(f8_512)

    def _time_ms(step_fn, n_warm: int = 8, n_it: int = 25) -> float:
        for _ in range(n_warm):
            step_fn()
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n_it):
            step_fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / float(n_it)

    def _hr64_step_eager():
        x8 = f8_512.detach().requires_grad_(True)
        x4 = f4_512.detach().requires_grad_(True)
        y8, _, _ = matcher(x8, x4, pm_512, B, T)
        y8.backward(g_f8)
        matcher.zero_grad(set_to_none=True)

    # Match train_vos.py S16 static per-resolution compile (`dynamic=False`) so test 5's 32x32 compile doesn't
    # trigger automatic_dynamic_shapes on test 6's 64x64 microbenchmark!
    compiled_matcher = torch.compile(matcher, fullgraph=True, dynamic=False)

    def _hr64_step_compiled():
        x8 = f8_512.detach().requires_grad_(True)
        x4 = f4_512.detach().requires_grad_(True)
        y8, _, _ = compiled_matcher(x8, x4, pm_512, B, T)
        y8.backward(g_f8)
        matcher.zero_grad(set_to_none=True)

    hr64_eager_ms = _time_ms(_hr64_step_eager)
    hr64_wall_ms = _time_ms(_hr64_step_compiled)
    # Also measure non-overlapping leaf CUDA kernel duration (real deep-stream contribution inside 400M model!)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_hr64:
        for _ in range(5):
            _hr64_step_compiled()
        torch.cuda.synchronize()
    hr64_pure_gpu_ms = sum(ev.self_device_time_total for ev in prof_hr64.key_averages()) / 1000.0 / 5.0

    # Compare 1 deep S15b AsymKV-TopK layer (L_kv=3272) vs 1 baseline S15b AsymKV layer (L_kv=2824) WITH v0_resid!
    x_512 = torch.randn(B, 8200, D_model, device=device, dtype=torch.bfloat16)
    v0_512 = torch.randn(B, 2824, H_heads, HD, device=device, dtype=torch.bfloat16)
    g_512 = torch.randn_like(x_512)
    tk_512, _ = select_asymkv_topk_indices(torch.rand(B, T, 32, 32, device=device), torch.randn(B, T, 32, 32, device=device))

    def _fa_base_step():
        xi = x_512.detach().requires_grad_(True)
        v0i = v0_512.detach().requires_grad_(True)
        yo = attn_layer(xi, grid_thw=(T, 32, 32), n_prefix_tokens=R, v0_resid=v0i, v_resid_lambda=v_lam_param)
        yo.backward(g_512)
        attn_layer.zero_grad(set_to_none=True)
        v_lam_param.grad = None

    def _fa_topk_step():
        xi = x_512.detach().requires_grad_(True)
        v0i = v0_512.detach().requires_grad_(True)
        yo = forward_fa3d_asymkv_topk(
            attn_layer, xi, thw=(T, 32, 32), n_prefix_tokens=R, topk_idx=tk_512,
            v0_resid=v0i, v_resid_lambda=v_lam_param,
        )
        yo.backward(g_512)
        attn_layer.zero_grad(set_to_none=True)
        v_lam_param.grad = None

    fa_base_ms = _time_ms(_fa_base_step)
    fa_topk_ms = _time_ms(_fa_topk_step)
    asym_delta_2layers_ms = 2.0 * (fa_topk_ms - fa_base_ms)
    total_overhead_wall_ms = hr64_wall_ms + asym_delta_2layers_ms
    total_overhead_pure_gpu_ms = hr64_pure_gpu_ms + asym_delta_2layers_ms
    print(
        f"\n[g9a_5 v2 GB300 Microbench 512^2 B=4 T=8 s15b_fp8={has_fp8_sdpa}] "
        f"HR64-RidgeLDA(no_occ pure_gpu={hr64_pure_gpu_ms:.3f}ms, wall={hr64_wall_ms:.3f}ms, eager={hr64_eager_ms:.3f}ms) | "
        f"S15b FA3D+v0 base(2824)={fa_base_ms:.3f}ms vs TopK(3272)={fa_topk_ms:.3f}ms "
        f"(2-layer delta={asym_delta_2layers_ms:+.3f}ms) | "
        f"COMBINED(pure_gpu={total_overhead_pure_gpu_ms:+.3f}ms, wall={total_overhead_wall_ms:+.3f}ms <1.80ms gate!)"
    )
    assert hr64_pure_gpu_ms < 1.30, f"HR64-RidgeLDA pure GPU time exceeded spec budget: {hr64_pure_gpu_ms:.3f} ms"
    assert total_overhead_wall_ms < 1.80, f"Combined g9a_5 v2 wall overhead exceeded <1.80 ms/step gate: {total_overhead_wall_ms:.3f} ms"
    assert total_overhead_pure_gpu_ms < 1.80, f"Combined g9a_5 v2 pure GPU overhead exceeded <1.80 ms/step gate: {total_overhead_pure_gpu_ms:.3f} ms"


def test_hr64_topk_v0_resid_matches_gen10_native_fa3d_cpu() -> None:
    """`bb0530a`: hr64 AsymKV-TopK `v0_resid` alignment == native Gen 10 `FlashAttention3D` (all 3 v0 modes)."""
    if not hasattr(a3d.FlashAttention3D, "build_v0_asym_topk"):
        pytest.skip("pre-Gen-10 upstream base")
    torch.manual_seed(0)
    B, T, H, W, R, K, s = 2, 3, 8, 8, 4, 5, 2
    HW = H * W
    L_q = R + T * HW
    L_pool = R + HW + (T - 1) * ((H + s - 1) // s) * ((W + s - 1) // s)
    for mode in ("parent_gather", "exact_gather", "off"):
        attn = a3d.FlashAttention3D(
            64, n_heads=2, head_dim=32, backend="torch", asym_kv_pool=True, asym_kv_stride=s,
            asym_kv_min_hw=4, asym_kv_topk_k=K, asym_kv_v0_resid_mode=mode, use_fp8_sdpa=False,
            use_s15_fp8_sdpa=False, default_grid_thw=(T, H, W),
        ).eval()
        x = torch.randn(B, L_q, 64)
        sal = torch.rand(B, T, H, W)
        lam = torch.randn(2)
        _, _, tk = attn.build_asym_kv_topk(x, sal, B, (T, H, W), R, k_per_frame=K, stride=s, return_topk_idx=True)
        assert tk is not None and tuple(tk.shape) == (B, T - 1, K)
        for L_v0 in (L_pool, L_q):
            v0 = torch.randn(B, L_v0, 2, 32)
            with torch.no_grad():
                ref = attn(x, grid_thw=(T, H, W), n_prefix_tokens=R, v0_resid=v0, v_resid_lambda=lam, salience_map=sal)
                out = forward_fa3d_asymkv_topk(
                    attn, x, thw=(T, H, W), n_prefix_tokens=R, topk_idx=tk, v0_resid=v0, v_resid_lambda=lam,
                    stride_override=s,
                )
            assert torch.allclose(out, ref, atol=2e-5, rtol=0.0), (mode, L_v0, (out - ref).abs().max().item())


def test_hr64_gen10_multiobj_k3_occ_shape_and_topk_fail_closed_cpu() -> None:
    """#1378 P0-3: K>1 occ residual keeps upstream `[B, T, K]`; AsymKV-TopK fails closed on K>1 prompts."""
    from second_opt.vos.models import build_vos_model

    try:
        model = build_vos_model(
            "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3",
            t_len=2, img_size=64, hyena_backend="pytorch", grad_checkpoint=False,
        )
    except (KeyError, ValueError):
        pytest.skip("pre-Gen-10 upstream base (no K=3 id-bank preset)")
    model.eval()
    torch.manual_seed(0)
    frames = torch.randn(1, 2, 3, 64, 64)
    prompt = (torch.rand(1, 3, 64, 64) > 0.7).float()
    with torch.no_grad():
        ref = model(frames, prompt)
    cfg = mod.HR64AsymTopKConfig(enable_asymkv_topk=False, inject_occ_residual=True)
    mod.patch_model_hr64_ridgelda_asymtopk_gen9(model, cfg)
    with torch.no_grad():
        out = model(frames, prompt)
    assert tuple(out["occ_logits"].shape) == tuple(ref["occ_logits"].shape)
    mod.unpatch_model_hr64_ridgelda_asymtopk_gen9(model)
    mod.patch_model_hr64_ridgelda_asymtopk_gen9(model, mod.HR64AsymTopKConfig(enable_asymkv_topk=True))
    with pytest.raises(NotImplementedError, match="multi-object"):
        with torch.no_grad():
            model(frames, prompt)
    mod.unpatch_model_hr64_ridgelda_asymtopk_gen9(model)
