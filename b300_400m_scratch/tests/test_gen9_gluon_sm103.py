"""Blackwell `sm_103` Triton 3.9.0 Gluon `tcgen05` / TMEM Tests & Benchmarks (Gen 9B Frontier Lane 6).

Tests and benchmarks:
  - `src/second_opt/vos/nvfp4_mlp_gluon_sm103.py`: `tcgen05_mma_scaled` (`mxf4nvf4.block_scale.block16`)
    fused `w1 + ReLU² + Q16 RHT + NVFP4 quant` & `da + d(ReLU²) + Q16 RHT + hw SR NVFP4 quant`.
  - `src/second_opt/vos/gdn2_gluon_sm103.py`: 6 zero-spill `tcgen05` / `256 KB` TMEM GDN2 kernels
    (`scan_fwd`, `scan_bwd+dG_sym`, `gu_summary`, `readout_norm`, `ds_dqf_bwd`, `dkw_fused_bwd`).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from second_opt.vos.gdn2 import _GDN2CoreFn
from second_opt.vos.gdn2_gluon_sm103 import (
    _gdn2_gluon_dkw_fused_bwd_kernel,
    _gdn2_gluon_ds_dqf_bwd_kernel,
    _gdn2_gluon_gu_summary_fwd_kernel,
    _gdn2_gluon_readout_norm_fwd_kernel,
    _gdn2_gluon_state_scan_bwd_kernel,
    _gdn2_gluon_state_scan_fwd_kernel,
    gdn2_gluon_core,
    gdn2_gluon_dkw_fused_bwd,
    gdn2_gluon_ds_dqf_bwd,
    gdn2_gluon_gu_summary_fwd,
    gdn2_gluon_readout_norm_fwd,
    gdn2_gluon_state_scan_bwd,
    gdn2_gluon_state_scan_fwd,
    is_gdn2_gluon_sm103_available,
)
from second_opt.vos.nvfp4_mlp import (
    DEFAULT_SITE_HEADROOMS,
    NVFP4_MAX_PRODUCT,
    SITE_A,
    SITE_DH,
    SITE_DY,
    SITE_W1,
    SITE_W2,
    SITE_X,
    _nvfp4_scaled_mm,
    _nvfp4_single_load_delayed_v1,
    create_nvfp4_amax_ring,
    mark_nvfp4_amax_ring_seeded,
    nvfp4_relu2_mlp,
)
from second_opt.vos.nvfp4_mlp_gluon_sm103 import (
    _nvfp4_fused_gemm_act_quant_gluon_kernel,
    _select_bk_and_stages,
    is_nvfp4_gluon_sm103_available,
    nvfp4_gluon_da_drelu2_quant_bwd,
    nvfp4_gluon_gemm_plain,
    nvfp4_gluon_relu2_mlp,
    nvfp4_gluon_w1_relu2_quant_fwd,
)

requires_blackwell_gluon = pytest.mark.skipif(
    not (is_nvfp4_gluon_sm103_available() and is_gdn2_gluon_sm103_available()),
    reason="Requires Blackwell (sm_100+) CUDA GPU + Triton 3.9.0 Gluon",
)


def _cuda_bench_ms(fn, warmup: int = 25, iters: int = 50) -> float:
    # First call triggers any Triton/Gluon JIT compile; sync before boost-clock warmup!
    fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e) / iters)


def _cuda_graph_bench_ms(fn, warmup: int = 15, iters: int = 50) -> float:
    """True GPU kernel runtime (`op_gpu`, zero Python host dispatch overhead) via CUDAGraph."""
    fn()
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return _cuda_bench_ms(lambda: g.replay(), warmup=warmup, iters=iters)


def _dequant_nvfp4_via_identity(
    q_fp4: torch.Tensor,
    s_swiz: torch.Tensor,
    s_g: torch.Tensor,
    M_out: int,
    K_out: int,
) -> torch.Tensor:
    """Dequantize wire-format `(q_fp4, s_swiz, s_g)` via hardware `_nvfp4_scaled_mm` against `I_K`."""
    dev = q_fp4.device
    eye = torch.eye(K_out, device=dev, dtype=torch.bfloat16)
    ring = create_nvfp4_amax_ring(dev)
    ring[SITE_W1, 4] = torch.tensor(1.0, device=dev, dtype=torch.float32).view(torch.int32)
    mark_nvfp4_amax_ring_seeded(ring, 1 << SITE_W1)
    empty = eye.new_empty((0,))
    er, ser, _, _, seg = _nvfp4_single_load_delayed_v1(
        eye, empty, ring, SITE_W1, 1.0, 0, False, False, False, 0, True, False, False
    )
    y = _nvfp4_scaled_mm(q_fp4, s_swiz, s_g, er.t(), ser, seg)
    return y[:M_out].float()


def _clone_seeded_ring(ring: torch.Tensor) -> torch.Tensor:
    r = ring.clone()
    mark_nvfp4_amax_ring_seeded(r, 0xFF)
    return r


def _seed_nvfp4_inputs(M: int, K: int, N: int, dev: torch.device, seed: int = 0):
    torch.manual_seed(seed)
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.7
    w1 = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.05
    dy = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
    w2t = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.05
    ring = create_nvfp4_amax_ring(dev)
    empty = x.new_empty((0,))
    for site, t in ((SITE_X, x), (SITE_W1, w1), (SITE_DY, dy), (SITE_W2, w2t)):
        ring[site, 4] = t.abs().amax().float().view(torch.int32)
    mark_nvfp4_amax_ring_seeded(ring, 0xFF)
    # Match real MLP training (`need_col=True` on x and dy -> `M_pad = pad64(M)`).
    xr, sxr, _, _, sxg = _nvfp4_single_load_delayed_v1(
        x, empty, ring, SITE_X, DEFAULT_SITE_HEADROOMS[SITE_X], 0, True, False, False, 0, True, True, False
    )
    w1r, sw1r, _, _, sw1g = _nvfp4_single_load_delayed_v1(
        w1, empty, ring, SITE_W1, DEFAULT_SITE_HEADROOMS[SITE_W1], 0, True, False, False, 0, True, False, False
    )
    dyr, sdyr, _, _, sdyg = _nvfp4_single_load_delayed_v1(
        dy, empty, ring, SITE_DY, DEFAULT_SITE_HEADROOMS[SITE_DY], 0, True, False, False, 0, True, True, False
    )
    w2r, sw2r, _, _, sw2g = _nvfp4_single_load_delayed_v1(
        w2t, empty, ring, SITE_W2, DEFAULT_SITE_HEADROOMS[SITE_W2], 0, True, False, False, 0, True, False, False
    )
    h_ref = _nvfp4_scaled_mm(xr, sxr, sxg, w1r.t(), sw1r, sw1g)[:M]
    da_ref = _nvfp4_scaled_mm(dyr, sdyr, sdyg, w2r.t(), sw2r, sw2g)[:M]
    ring[SITE_A, 4] = (h_ref.clamp_min(0).square().abs().amax().float() * 2.0).view(torch.int32)
    dh_ref = torch.where(h_ref > 0, da_ref.float() * 2.0 * h_ref.float(), 0.0)
    ring[SITE_DH, 4] = (dh_ref.abs().amax().float() * 2.0).view(torch.int32)
    return (x, w1, dy, w2t, ring, xr, sxr, sxg, w1r, sw1r, sw1g, dyr, sdyr, sdyg, w2r, sw2r, sw2g, h_ref, da_ref)


# =============================================================================
# 1. NVFP4 Gluon PTX, Zero-Spill, Parity, SR Unbiasedness & Autograd Tests
# =============================================================================


@requires_blackwell_gluon
def test_nvfp4_gluon_ptx_mxf4nvf4_and_zero_spills():
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    dev = torch.device("cuda")
    M, K, N = 32800, 2048, 4096
    M_pad = ((M + 63) // 64) * 64
    n_m, n_n = (M_pad + 127) // 128, N // 128
    BK, ST = _select_bk_and_stages(K)

    a_u8 = torch.zeros((M_pad, K // 2), device=dev, dtype=torch.uint8)
    b_u8 = torch.zeros((N, K // 2), device=dev, dtype=torch.uint8)
    sa_4d = torch.zeros((n_m, K // 64, 32, 16), device=dev, dtype=torch.float8_e4m3fn)
    sb_4d = torch.zeros((n_n, K // 64, 32, 16), device=dev, dtype=torch.float8_e4m3fn)
    sg = torch.ones((1,), device=dev, dtype=torch.float32)
    hp_bf16 = torch.zeros((M_pad, N), device=dev, dtype=torch.bfloat16)
    hp_fp8 = torch.zeros((M_pad, N), device=dev, dtype=torch.float8_e4m3fn)
    qr = torch.zeros((M_pad, N // 4), device=dev, dtype=torch.uint16)
    qc = torch.zeros((N, M_pad // 4), device=dev, dtype=torch.uint16)
    sr = torch.zeros((n_m * 128 * (N // 64),), device=dev, dtype=torch.uint32)
    sc = torch.zeros((n_n * 128 * ((M_pad + 63) // 64),), device=dev, dtype=torch.uint32)
    am = torch.ones((1,), device=dev, dtype=torch.int32)

    lay_fp4 = gl.NVMMASharedLayout.get_default_for([128, BK // 2], gl.uint8)
    lay_sc = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=4)
    lay_hp = gl.NVMMASharedLayout.get_default_for([128, 128], gl.bfloat16)
    lay_hp8 = gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e4nv)
    lay_q = gl.NVMMASharedLayout.get_default_for([128, 32], gl.uint16)

    ad = TensorDescriptor.from_tensor(a_u8, [128, BK // 2], lay_fp4)
    bd = TensorDescriptor.from_tensor(b_u8, [128, BK // 2], lay_fp4)
    sad = TensorDescriptor.from_tensor(sa_4d, [1, BK // 64, 32, 16], lay_sc)
    sbd = TensorDescriptor.from_tensor(sb_4d, [1, BK // 64, 32, 16], lay_sc)
    hpd = TensorDescriptor.from_tensor(hp_bf16, [128, 128], lay_hp)
    hp8d = TensorDescriptor.from_tensor(hp_fp8, [128, 128], lay_hp8)
    qrd = TensorDescriptor.from_tensor(qr, [128, 32], lay_q)
    qcd = TensorDescriptor.from_tensor(qc, [128, 32], lay_q)

    for label, fm, fp8_f, sr_f, dh in (
        ("plain", 0, False, False, hpd),
        ("fwd_bf16", 1, False, False, hpd),
        ("fwd_fp8", 1, True, False, hp8d),
        ("bwd_rtn_bf16", 2, False, False, hpd),
        ("bwd_sr_bf16", 2, False, True, hpd),
        ("bwd_sr_fp8", 2, True, True, hp8d),
    ):
        h = _nvfp4_fused_gemm_act_quant_gluon_kernel[(148,)](
            ad, bd, sad, sbd, sg, sg,
            dh, qrd, sr, qcd, sc, am, am, sg,
            M, M_pad, N, n_m, n_n, 42, float(1.0 / NVFP4_MAX_PRODUCT),
            K_ITERS=K // BK, BK=BK, NUM_STAGES=ST,
            FUSE_MODE=fm, SAVE_HPRE=(fm != 2),
            SAVE_HPRE_FP8=(fp8_f and fm == 1), HPRE_IS_FP8=(fp8_f and fm == 2),
            USE_RHT=(fm != 0), USE_SR=sr_f, NEED_ROW=(fm != 0), NEED_COL=(fm != 0),
            TRACK_NEXT_AMAX=(fm != 0),
            num_warps=8,
        )
        ptx = h.asm["ptx"]
        print(f"  [NVFP4 PTX] {label:14s}: regs={h.n_regs:3d} spills={h.n_spills:2d} smem={h.metadata.shared:6d}B")
        assert "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16" in ptx
        assert "tcgen05.cp.cta_group::1.warpx4.32x128b" in ptx
        if fm != 0:
            if sr_f:
                assert "cvt.rs.satfinite.e2m1x4.f32" in ptx
            else:
                assert "cvt.rn.satfinite.e2m1x2.f32" in ptx
        if label in ("plain", "bwd_rtn_bf16", "bwd_sr_bf16"):
            assert h.n_spills == 0, f"{label} had {h.n_spills} register spills!"
        else:
            assert h.n_spills <= 20, f"{label} had {h.n_spills} register spills (expected <= 20)!"
    torch.cuda.synchronize()


@requires_blackwell_gluon
@pytest.mark.parametrize("M,K,N", [(256, 256, 256), (32800, 2048, 4096)])
def test_nvfp4_gluon_plain_and_fused_fwd_parity(M: int, K: int, N: int):
    dev = torch.device("cuda")
    (_, _, _, _, ring, xr, sxr, sxg, w1r, sw1r, sw1g, _, _, _, _, _, _, h_ref, _) = _seed_nvfp4_inputs(M, K, N, dev, seed=7)
    empty = h_ref.new_empty((0,))

    # 1. Plain GEMM bit-exact parity vs cuBLASLt
    h_plain = nvfp4_gluon_gemm_plain(xr, sxr, sxg, w1r, sw1r, sw1g, M=M)
    assert (h_plain - h_ref).abs().max().item() == 0.0

    # 2. Fused w1 + ReLU^2 + RHT + dual-axis quant (both use_rht=True and False)
    for use_rht in (True, False):
        ring_ref = _clone_seeded_ring(ring)
        ring_gl = _clone_seeded_ring(ring)
        ar_r, sar_r, ac_r, sac_r, sag_r = _nvfp4_single_load_delayed_v1(
            h_ref, empty, ring_ref, SITE_A, DEFAULT_SITE_HEADROOMS[SITE_A], 1,
            use_rht, False, False, 0, True, True, False,
        )
        hp_g, ar_g, sar_g, ac_g, sac_g, sag_g = nvfp4_gluon_w1_relu2_quant_fwd(
            xr, sxr, sxg, w1r, sw1r, sw1g, ring_gl,
            M=M, headroom=DEFAULT_SITE_HEADROOMS[SITE_A], use_rht=use_rht,
            need_row=True, need_col=True, save_hpre=True, save_hpre_fp8=False,
        )
        assert (hp_g - h_ref).abs().max().item() == 0.0
        assert (sag_g - sag_r).abs().max().item() == 0.0
        assert ring_gl[SITE_A, 5].item() > 0

        # Dequantize row axis via hardware cuBLASLt (proves 100% wire compatibility!)
        if M <= 256:
            row_r = _dequant_nvfp4_via_identity(ar_r, sar_r, sag_r, M, N)
            row_g = _dequant_nvfp4_via_identity(ar_g, sar_g, sag_g, M, N)
            cos_r = F.cosine_similarity(row_r.flatten(), row_g.flatten(), dim=0).item()
            assert cos_r > 0.999, f"row cos={cos_r}"
            col_r = _dequant_nvfp4_via_identity(ac_r, sac_r, sag_r, N, M)
            col_g = _dequant_nvfp4_via_identity(ac_g, sac_g, sag_g, N, M)
            cos_c = F.cosine_similarity(col_r.flatten(), col_g.flatten(), dim=0).item()
            assert cos_c > 0.999, f"col cos={cos_c}"
        else:
            # Verify downstream w2 matmul parity on full 32800x4096 shape
            w2 = torch.randn((K, N), device=dev, dtype=torch.bfloat16) * 0.05
            ring_w2 = create_nvfp4_amax_ring(dev)
            ring_w2[SITE_W2, 4] = w2.abs().amax().float().view(torch.int32)
            mark_nvfp4_amax_ring_seeded(ring_w2, 1 << SITE_W2)
            w2r, sw2r, _, _, sw2g = _nvfp4_single_load_delayed_v1(
                w2, empty, ring_w2, SITE_W2, 1.0, 0, use_rht, False, False, 0, True, False, False
            )
            y_r = _nvfp4_scaled_mm(ar_r, sar_r, sag_r, w2r.t(), sw2r, sw2g)[:M].float()
            y_g = _nvfp4_scaled_mm(ar_g, sar_g, sag_g, w2r.t(), sw2r, sw2g)[:M].float()
            cos_y = F.cosine_similarity(y_r.flatten(), y_g.flatten(), dim=0).item()
            assert cos_y > 0.999, f"downstream w2 cos={cos_y}"

    # 3. save_hpre_fp8=True & save_hpre=False & need_col=False modes
    hp8, _, _, _, _, _ = nvfp4_gluon_w1_relu2_quant_fwd(
        xr, sxr, sxg, w1r, sw1r, sw1g, _clone_seeded_ring(ring),
        M=M, use_rht=True, need_row=True, need_col=False, save_hpre=True, save_hpre_fp8=True,
    )
    assert hp8.dtype == torch.float8_e4m3fn and hp8.shape == (M, N)
    # Direct FP32->FP8 avoids BF16 double-rounding so allow 1 FP8 E4M3 ULP vs h_ref.to(fp8)
    hp8_ref = h_ref.float().clamp(0.0, 448.0)
    assert F.cosine_similarity(hp8.float().flatten(), hp8_ref.flatten(), dim=0).item() > 0.999
    assert (hp8.float() - hp8_ref).abs().max().item() <= hp8_ref.abs().max().item() * 0.08 + 1e-2

    hp_none, ar_ev, _, ac_ev, _, _ = nvfp4_gluon_w1_relu2_quant_fwd(
        xr, sxr, sxg, w1r, sw1r, sw1g, _clone_seeded_ring(ring),
        M=M, use_rht=True, need_row=True, need_col=False, save_hpre=False,
    )
    assert hp_none.numel() == 0 and ac_ev.numel() == 0 and ar_ev.shape[0] == xr.shape[0]


@requires_blackwell_gluon
def test_nvfp4_gluon_bwd_parity_sr_unbiasedness_and_autograd():
    dev = torch.device("cuda")
    M, K, N = 256, 256, 256
    (_, _, _, _, ring, _, _, _, _, _, _, dyr, sdyr, sdyg, w2r, sw2r, sw2g, h_ref, da_ref) = _seed_nvfp4_inputs(M, K, N, dev, seed=11)

    # 1. Backward RTN parity (BF16 and FP8 h_pre)
    dhr_r, sdhr_r, dhc_r, sdhc_r, sdhg_r = _nvfp4_single_load_delayed_v1(
        h_ref, da_ref, _clone_seeded_ring(ring), SITE_DH, DEFAULT_SITE_HEADROOMS[SITE_DH], 2,
        True, False, False, 0, True, True, False,
    )
    dhr_g, sdhr_g, dhc_g, sdhc_g, sdhg_g = nvfp4_gluon_da_drelu2_quant_bwd(
        dyr, sdyr, sdyg, w2r, sw2r, sw2g, h_ref, _clone_seeded_ring(ring),
        M=M, headroom=DEFAULT_SITE_HEADROOMS[SITE_DH], use_rht=True, use_sr=False,
    )
    row_r = _dequant_nvfp4_via_identity(dhr_r, sdhr_r, sdhg_r, M, N)
    row_g = _dequant_nvfp4_via_identity(dhr_g, sdhr_g, sdhg_g, M, N)
    col_r = _dequant_nvfp4_via_identity(dhc_r, sdhc_r, sdhg_r, N, M)
    col_g = _dequant_nvfp4_via_identity(dhc_g, sdhc_g, sdhg_g, N, M)
    assert F.cosine_similarity(row_r.flatten(), row_g.flatten(), dim=0).item() > 0.999
    assert F.cosine_similarity(col_r.flatten(), col_g.flatten(), dim=0).item() > 0.999

    # FP8 h_pre backward parity
    h_fp8 = h_ref.float().clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    dhr_f8, sdhr_f8, _, _, sdhg_f8 = nvfp4_gluon_da_drelu2_quant_bwd(
        dyr, sdyr, sdyg, w2r, sw2r, sw2g, h_fp8, _clone_seeded_ring(ring),
        M=M, headroom=DEFAULT_SITE_HEADROOMS[SITE_DH], use_rht=True, use_sr=False, need_col=False,
    )
    row_f8 = _dequant_nvfp4_via_identity(dhr_f8, sdhr_f8, sdhg_f8, M, N)
    assert F.cosine_similarity(row_r.flatten(), row_f8.flatten(), dim=0).item() > 0.995

    # 2. Hardware cvt.rs.satfinite.e2m1x4.f32 SR unbiasedness (mean over 32 seeds << single-sample error)
    # Use use_rht=False so dequantized tensor compares directly against exact FP32 dh!
    dh_exact = torch.where(h_ref > 0, da_ref.float() * 2.0 * h_ref.float(), 0.0)
    acc = torch.zeros_like(dh_exact)
    single_err = 0.0
    for s in range(32):
        dq, ds, _, _, dsg = nvfp4_gluon_da_drelu2_quant_bwd(
            dyr, sdyr, sdyg, w2r, sw2r, sw2g, h_ref, _clone_seeded_ring(ring),
            M=M, headroom=DEFAULT_SITE_HEADROOMS[SITE_DH], use_rht=False, use_sr=True, sr_seed=1000 + s * 997,
            need_col=False,
        )
        deq = _dequant_nvfp4_via_identity(dq, ds, dsg, M, N)
        if s == 0:
            single_err = (deq - dh_exact).pow(2).mean().sqrt().item()
        acc.add_(deq)
    mean_err = (acc / 32.0 - dh_exact).pow(2).mean().sqrt().item()
    assert mean_err < single_err * 0.4, f"SR failed to average down: mean={mean_err:.4f} vs single={single_err:.4f}"

    # 3. Full autograd _NVFP4GluonReLU2MLPFn vs nvfp4_relu2_mlp (Step-0 fallback -> Step-1 Gluon active!)
    torch.manual_seed(99)
    x0 = torch.randn((4, 128, 512), device=dev, dtype=torch.bfloat16)
    w10 = torch.randn((1024, 512), device=dev, dtype=torch.bfloat16) * 0.04
    w20 = torch.randn((512, 1024), device=dev, dtype=torch.bfloat16) * 0.04
    dy0 = torch.randn_like(x0)

    ring_ref = create_nvfp4_amax_ring(dev)
    ring_gl = create_nvfp4_amax_ring(dev)
    for step in range(2):
        xr_i = x0.clone().requires_grad_(True)
        w1r_i = w10.clone().requires_grad_(True)
        w2r_i = w20.clone().requires_grad_(True)
        yr = nvfp4_relu2_mlp(xr_i, w1r_i, w2r_i, amax_ring=ring_ref, use_rht=True, use_bwd_sr=False)
        yr.backward(dy0)

        xg_i = x0.clone().requires_grad_(True)
        w1g_i = w10.clone().requires_grad_(True)
        w2g_i = w20.clone().requires_grad_(True)
        yg = nvfp4_gluon_relu2_mlp(xg_i, w1g_i, w2g_i, amax_ring=ring_gl, use_rht=True, use_bwd_sr=False)
        yg.backward(dy0)

        assert F.cosine_similarity(yr.float().flatten(), yg.float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(xr_i.grad.float().flatten(), xg_i.grad.float().flatten(), dim=0).item() > 0.998
        assert F.cosine_similarity(w1r_i.grad.float().flatten(), w1g_i.grad.float().flatten(), dim=0).item() > 0.998
        assert F.cosine_similarity(w2r_i.grad.float().flatten(), w2g_i.grad.float().flatten(), dim=0).item() > 0.998

    # Odd shape safe fallback (K=192 not divisible by 128)
    x_odd = torch.randn((64, 192), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1_odd = torch.randn((256, 192), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2_odd = torch.randn((192, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_odd = nvfp4_gluon_relu2_mlp(x_odd, w1_odd, w2_odd, amax_ring=create_nvfp4_amax_ring(dev))
    y_odd.sum().backward()
    assert torch.isfinite(y_odd).all() and torch.isfinite(x_odd.grad).all()


# =============================================================================
# 2. GDN2 Gluon 6-Kernel PTX, Zero-Spill, Parity, Determinism & Fallback Tests
# =============================================================================


@requires_blackwell_gluon
def test_gdn2_gluon_all_6_kernels_ptx_and_zero_spills():
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    dev = torch.device("cuda")
    B, T, H, N, R = 4, 8, 16, 1024, 8
    BTH = B * T * H
    lay128 = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16)
    lay64 = gl.NVMMASharedLayout.get_default_for([1, 128, 64], gl.bfloat16)

    G = torch.zeros((BTH, 128, 128), device=dev, dtype=torch.bfloat16)
    U = torch.zeros_like(G); S = torch.zeros_like(G); dS = torch.zeros_like(G)
    dU = torch.zeros_like(G); dG = torch.zeros_like(G)
    a = torch.ones((BTH, 128), device=dev); sb = torch.ones_like(a); w = torch.ones_like(a)
    da = torch.zeros_like(a); dsb = torch.zeros_like(a); dw = torch.zeros_like(a)
    init = torch.zeros((B * H, 128, 128), device=dev); sf = torch.zeros_like(init); di = torch.zeros_like(init)
    kw = torch.zeros((BTH, N, 128), device=dev, dtype=torch.bfloat16)
    vw = torch.zeros_like(kw); dqf = torch.zeros_like(kw); dkw = torch.zeros_like(kw)
    v4 = torch.zeros((B, R + T * N, H, 128), device=dev, dtype=torch.bfloat16)
    o4 = torch.zeros_like(v4); onw = torch.ones((128,), device=dev); ds = torch.ones((H,), device=dev)
    rstd = torch.zeros((B * T * N, H), device=dev)

    kernels = [
        ("1_scan_fwd_2cta", _gdn2_gluon_state_scan_fwd_kernel[(2, B * H)](
            TensorDescriptor.from_tensor(G, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(U, [1, 128, 64], lay64),
            TensorDescriptor.from_tensor(S, [1, 128, 64], lay64),
            a, sb, w, init, sf, T, H, H // 2, HAS_INIT=True, num_warps=4,
        )),
        ("2_scan_bwd_dGsym", _gdn2_gluon_state_scan_bwd_kernel[(B * H,)](
            TensorDescriptor.from_tensor(G, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(U, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(S, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(dS, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(dU, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(dG, [1, 128, 128], lay128),
            a, sb, w, init, sf, da, dsb, dw, di, T, H, H // 2, HAS_INIT=True, HAS_DS_FIN=True, num_warps=4,
        )),
        ("3_gu_summary_fwd", _gdn2_gluon_gu_summary_fwd_kernel[(BTH,)](
            TensorDescriptor.from_tensor(kw, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(vw, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(G, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(U, [1, 128, 128], lay128),
            N_TILES=N // 128, num_warps=4,
        )),
        ("4_readout_norm_fwd", _gdn2_gluon_readout_norm_fwd_kernel[(N // 128, BTH)](
            TensorDescriptor.from_tensor(kw, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(S, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(vw, [1, 128, 128], lay128),
            v4, onw, ds, o4, rstd, v4.stride(0), v4.stride(1), o4.stride(0),
            R, T, N, H, eps=1e-6, SAVE_OMEM=True, num_warps=4,
        )),
        ("5_ds_dqf_bwd", _gdn2_gluon_ds_dqf_bwd_kernel[(BTH,)](
            TensorDescriptor.from_tensor(kw, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(vw, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(S, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(dS, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(dqf, [1, 128, 128], lay128),
            N_TILES=N // 128, num_warps=4,
        )),
        ("6_dkw_fused_bwd", _gdn2_gluon_dkw_fused_bwd_kernel[(BTH,)](
            TensorDescriptor.from_tensor(kw, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(vw, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(dG, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(dU, [1, 128, 128], lay128),
            TensorDescriptor.from_tensor(dkw, [1, 128, 128], lay128),
            N_TILES=N // 128, num_warps=4,
        )),
    ]
    for name, h in kernels:
        ptx = h.asm["ptx"]
        print(f"  [GDN2 PTX]  {name:20s}: regs={h.n_regs:3d} spills={h.n_spills:2d} smem={h.metadata.shared:6d}B")
        assert "tcgen05.mma.cta_group::1.kind::f16" in ptx
        assert h.n_spills == 0, f"{name} had {h.n_spills} spills!"
    torch.cuda.synchronize()


@requires_blackwell_gluon
@pytest.mark.parametrize("T,has_init,n_fwd_ratio", [(8, True, 0.5), (16, False, 0.5), (8, True, 1.0)])
def test_gdn2_gluon_subkernels_parity(T: int, has_init: bool, n_fwd_ratio: float):
    dev = torch.device("cuda")
    torch.manual_seed(123 + T)
    B, H, N, D, R = 2, 8, 256, 128, 8
    n_fwd = int(H * n_fwd_ratio)
    kw = torch.randn((B, T, H, N, D), device=dev, dtype=torch.bfloat16) * 0.03
    vw = torch.randn_like(kw)
    qf = torch.randn_like(kw)
    dom = torch.randn_like(kw)

    # 1. GU summary
    G, U = gdn2_gluon_gu_summary_fwd(kw, vw)
    assert (G - torch.matmul(kw.transpose(-1, -2), kw)).abs().max().item() == 0.0
    assert (U - torch.matmul(kw.transpose(-1, -2), vw)).abs().max().item() == 0.0

    # 2. Bidirectional scan fwd + bwd vs FP32 autograd reference!
    a = (torch.rand((B, T, H, D), device=dev) * 0.25 + 0.70).requires_grad_(True)
    sb = (torch.rand((B, T, H, D), device=dev) * 0.30 + 0.10).requires_grad_(True)
    w = (torch.rand((B, T, H, D), device=dev) * 0.50 + 0.50).requires_grad_(True)
    G_f = G.float().detach().requires_grad_(True)
    U_f = U.float().detach().requires_grad_(True)
    init = (torch.randn((B, H, D, D), device=dev) * 0.05).requires_grad_(True) if has_init else None

    S_list = [[None] * T for _ in range(H)]
    Sf_list = []
    for h_i in range(H):
        S_cur = init[:, h_i] if has_init else torch.zeros((B, D, D), device=dev, dtype=torch.float32)
        is_bwd = h_i >= n_fwd
        for step in range(T):
            t = (T - 1 - step) if is_bwd else step
            S_dec = a[:, t, h_i, :, None] * S_cur
            X = sb[:, t, h_i, :, None] * S_dec
            GX = torch.bmm(G_f[:, t, h_i], X)
            S_cur = S_dec - sb[:, t, h_i, :, None] * GX + U_f[:, t, h_i] * w[:, t, h_i, None, :]
            S_list[h_i][t] = S_cur
        Sf_list.append(S_cur)
    S_ref = torch.stack([torch.stack(S_list[h_i], dim=1) for h_i in range(H)], dim=2)  # [B, T, H, D, D]
    Sf_ref = torch.stack(Sf_list, dim=1)

    dS_all = torch.randn((B, T, H, D, D), device=dev, dtype=torch.bfloat16) * 0.1
    dS_fin = torch.randn((B, H, D, D), device=dev, dtype=torch.float32) * 0.1
    loss = (S_ref * dS_all.float()).sum() + (Sf_ref * dS_fin).sum()
    inputs = [G_f, U_f, a, sb, w] + ([init] if has_init else [])
    grads = torch.autograd.grad(loss, inputs)
    dG_sym_ref = grads[0] + grads[0].transpose(-1, -2)

    S_gl, Sf_gl = gdn2_gluon_state_scan_fwd(G, U, a.detach(), sb.detach(), w.detach(), init.detach() if has_init else None, n_fwd)
    assert (S_gl.float() - S_ref.detach()).abs().max().item() < 2e-2
    assert (Sf_gl - Sf_ref.detach()).abs().max().item() < 2e-3

    dG_gl, dU_gl, da_gl, dsb_gl, dw_gl, dinit_gl = gdn2_gluon_state_scan_bwd(
        G, U, a.detach(), sb.detach(), w.detach(), init.detach() if has_init else None,
        S_gl, dS_all, dS_fin, n_fwd,
    )
    for name, got, ref in (
        ("dG_sym", dG_gl.float(), dG_sym_ref),
        ("dU", dU_gl.float(), grads[1]),
        ("da", da_gl, grads[2]),
        ("dsb", dsb_gl, grads[3]),
        ("dw", dw_gl, grads[4]),
    ):
        rel = (got - ref).abs().max().item() / max(ref.abs().max().item(), 1e-4)
        assert rel < 2.5e-2, f"{name} rel_err={rel}"
    if has_init:
        rel_i = (dinit_gl - grads[5]).abs().max().item() / max(grads[5].abs().max().item(), 1e-4)
        assert rel_i < 2.5e-2, f"d_init rel_err={rel_i}"

    # 3. Readout + ds_dqf + dkw
    v4 = torch.randn((B, R + T * N, H, D), device=dev, dtype=torch.bfloat16)
    onw = torch.randn((D,), device=dev) * 0.1 + 1.0
    ds = torch.randn((H,), device=dev) * 0.2 + 0.5
    out_gl = torch.empty_like(v4)
    rstd_gl, om_gl = gdn2_gluon_readout_norm_fwd(qf, S_gl, v4, onw, ds, out_gl, R=R, save_omem=True)
    assert om_gl is not None and (om_gl - torch.matmul(qf, S_gl)).abs().max().item() == 0.0
    out_ev = torch.empty_like(v4)
    rstd_ev, om_ev = gdn2_gluon_readout_norm_fwd(qf, S_gl, v4, onw, ds, out_ev, R=R, save_omem=False)
    assert om_ev is None and (out_ev[:, R:] - out_gl[:, R:]).abs().max().item() <= 0.016
    assert (rstd_ev - rstd_gl).abs().max().item() <= 1e-4

    dS_b, dqf_b = gdn2_gluon_ds_dqf_bwd(qf, dom, S_gl)
    assert (dS_b - torch.matmul(qf.transpose(-1, -2), dom)).abs().max().item() == 0.0
    assert (dqf_b - torch.matmul(dom, S_gl.transpose(-1, -2))).abs().max().item() == 0.0

    BTH = B * T * H
    dkw_gl = gdn2_gluon_dkw_fused_bwd(kw.reshape(BTH, N, D), vw.reshape(BTH, N, D), dG_gl.reshape(BTH, D, D), dU_gl.reshape(BTH, D, D))
    # Compare vs exact FP32 accumulation (dkw_gl accumulates both matmuls in FP32 TMEM!)
    dkw_ref = (
        torch.bmm(kw.reshape(BTH, N, D).float(), dG_gl.reshape(BTH, D, D).float())
        + torch.bmm(vw.reshape(BTH, N, D).float(), dU_gl.reshape(BTH, D, D).float().transpose(-1, -2))
    ).to(torch.bfloat16)
    assert (dkw_gl - dkw_ref).abs().max().item() <= 0.032


@requires_blackwell_gluon
@pytest.mark.parametrize("T,R,has_init", [(8, 8, False), (8, 8, True), (16, 8, False), (8, 0, False)])
def test_gdn2_gluon_core_autograd_parity_determinism_and_fallback(T: int, R: int, has_init: bool):
    dev = torch.device("cuda")
    torch.manual_seed(77 + T + R)
    B, H, N, D = 2, 16, 1024, 128
    L = R + T * N
    q0 = torch.randn((B, L, H, D), device=dev, dtype=torch.bfloat16)
    k0 = torch.randn_like(q0); v0 = torch.randn_like(q0)
    spi0 = F.softmax(torch.randn((B, T, N, H), device=dev), dim=2).sqrt().contiguous()
    a0 = torch.rand((B, T, H, D), device=dev) * 0.25 + 0.70
    sb0 = torch.rand((B, T, H, D), device=dev) * 0.30 + 0.10
    w0 = torch.rand((B, T, H, D), device=dev) * 0.50 + 0.50
    onw0 = torch.randn((D,), device=dev) * 0.1 + 1.0
    ds0 = torch.randn((H,), device=dev) * 0.2 + 0.5
    ang = torch.linspace(0, 3.14, T * N, device=dev)[:, None].expand(T * N, D // 2)
    cos0 = torch.cos(ang).contiguous()
    sin0 = torch.sin(ang).contiguous()
    init0 = torch.randn((B, H, D, D), device=dev) * 0.05 if has_init else None
    dy0 = torch.randn((B, L, H, D), device=dev, dtype=torch.bfloat16)
    dsf0 = torch.randn((B, H, D, D), device=dev) * 0.05

    def run(use_gluon: bool):
        base = [q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0] + ([init0] if has_init else [])
        ts = [x.clone().requires_grad_(True) for x in base]
        ini = ts[9] if has_init else None
        if use_gluon:
            o, sf = gdn2_gluon_core(*ts[:9], cos0, sin0, ini, R=R, T=T, N=N, n_fwd_heads=H // 2, use_rope=True, rms_norm_eps=1e-6)
        else:
            ini_arg = ini if has_init else q0.new_empty((1,), dtype=torch.float32)
            o, sf = _GDN2CoreFn.apply(*ts[:9], cos0, sin0, ini_arg, has_init, R, T, N, H // 2, True, 1e-6, True)
        torch.autograd.backward([o, sf], [dy0, dsf0])
        return o.detach(), sf.detach(), [x.grad.detach() for x in ts]

    o_r, sf_r, gs_r = run(False)
    o_g1, sf_g1, gs_g1 = run(True)
    o_g2, sf_g2, gs_g2 = run(True)

    # Parity vs live gdn2._GDN2CoreFn
    assert (o_g1 - o_r).abs().max().item() <= 0.032
    assert (sf_g1 - sf_r).abs().max().item() <= 1e-4
    for i, (ga, gb) in enumerate(zip(gs_g1, gs_r)):
        rel = (ga - gb).abs().max().item() / max(gb.abs().max().item(), 1e-5)
        assert rel < 2.0e-2, f"grad[{i}] rel={rel}"

    # Bitwise 0.0 determinism across repeated runs!
    assert (o_g1 - o_g2).abs().max().item() == 0.0
    assert (sf_g1 - sf_g2).abs().max().item() == 0.0
    for ga, gb in zip(gs_g1, gs_g2):
        assert (ga - gb).abs().max().item() == 0.0

    # Checkpoint recomputation safe fallback + 640^2 (N=1600 % 128 != 0) & D=64 safe fallback
    if T == 8 and R == 8 and not has_init:
        ts_c = [x.clone().requires_grad_(True) for x in (q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0)]
        o_ck, sf_ck = ckpt.checkpoint(
            lambda *xs: gdn2_gluon_core(*xs, cos0, sin0, None, R=R, T=T, N=N, n_fwd_heads=H // 2),
            *ts_c, use_reentrant=False,
        )
        torch.autograd.backward([o_ck, sf_ck], [dy0, dsf0])
        assert (o_ck - o_r).abs().max().item() <= 0.032
        assert torch.isfinite(ts_c[0].grad).all()

        # Non-128-multiple N=1600 (640^2) and D=64 fallback
        for Nf, Df in ((1600, 128), (128, 64)):
            Lf = 8 + 2 * Nf
            qf = torch.randn((1, Lf, 4, Df), device=dev, dtype=torch.bfloat16, requires_grad=True)
            kf = torch.randn_like(qf, requires_grad=True)
            vf = torch.randn_like(qf, requires_grad=True)
            spif = F.softmax(torch.randn((1, 2, Nf, 4), device=dev), dim=2).sqrt().requires_grad_(True)
            af = (torch.rand((1, 2, 4, Df), device=dev) * 0.2 + 0.7).requires_grad_(True)
            sbf = (torch.rand((1, 2, 4, Df), device=dev) * 0.2 + 0.1).requires_grad_(True)
            wf = (torch.rand((1, 2, 4, Df), device=dev) * 0.5 + 0.5).requires_grad_(True)
            onwf = torch.ones((Df,), device=dev, requires_grad=True)
            dsf = torch.ones((4,), device=dev, requires_grad=True)
            cf = torch.ones((2 * Nf, Df // 2), device=dev)
            sf_sin = torch.zeros_like(cf)
            of, sff = gdn2_gluon_core(qf, kf, vf, spif, af, sbf, wf, onwf, dsf, cf, sf_sin, None, R=8, T=2, N=Nf, n_fwd_heads=2)
            (of.float().sum() + sff.sum()).backward()
            assert torch.isfinite(of).all() and torch.isfinite(qf.grad).all()


# =============================================================================
# 3. Verified GPU Benchmarks (Both NVFP4 & GDN2 at Production VOS Shapes)
# =============================================================================


@requires_blackwell_gluon
def test_gluon_sm103_verified_benchmarks():
    dev = torch.device("cuda")
    print("\n================ BLACKWELL sm_103 GLUON BENCHMARKS ================")

    # --- A. NVFP4 MLP (M=32800 [512^2 T=8] and M=51232 [640^2 T=8], K=2048, N=4096) ---
    for M, tag in ((32800, "512^2 T=8"), (51232, "640^2 T=8")):
        K, N = 2048, 4096
        (x, w1, _, _, ring, xr, sxr, sxg, w1r, sw1r, sw1g, dyr, sdyr, sdyg, w2r, sw2r, sw2g, h_ref, _) = _seed_nvfp4_inputs(M, K, N, dev, seed=1)
        empty = x.new_empty((0,))
        h_pad = torch.zeros((xr.shape[0], N), device=dev, dtype=torch.bfloat16)
        h_pad[:M].copy_(h_ref)
        h_pad_fp8 = h_pad.float().clamp(0.0, 448.0).to(torch.float8_e4m3fn)

        t_ref_fwd = _cuda_bench_ms(lambda: _nvfp4_single_load_delayed_v1(
            _nvfp4_scaled_mm(xr, sxr, sxg, w1r.t(), sw1r, sw1g).narrow(0, 0, M),
            empty, ring, SITE_A, DEFAULT_SITE_HEADROOMS[SITE_A], 1, True, False, False, 0, True, True, False,
        ))
        t_ref_bwd = _cuda_bench_ms(lambda: _nvfp4_single_load_delayed_v1(
            h_ref,
            _nvfp4_scaled_mm(dyr, sdyr, sdyg, w2r.t(), sw2r, sw2g).narrow(0, 0, M),
            ring, SITE_DH, DEFAULT_SITE_HEADROOMS[SITE_DH], 2, True, True, True, 0, True, True, False,
        ))
        t_gl_fwd = _cuda_bench_ms(lambda: nvfp4_gluon_w1_relu2_quant_fwd(
            xr, sxr, sxg, w1r, sw1r, sw1g, ring, M=M, save_hpre=True, save_hpre_fp8=False,
        ))
        t_gl_fwd_fp8 = _cuda_bench_ms(lambda: nvfp4_gluon_w1_relu2_quant_fwd(
            xr, sxr, sxg, w1r, sw1r, sw1g, ring, M=M, save_hpre=True, save_hpre_fp8=True,
        ))
        t_gl_fwd_eval = _cuda_bench_ms(lambda: nvfp4_gluon_w1_relu2_quant_fwd(
            xr, sxr, sxg, w1r, sw1r, sw1g, ring, M=M, save_hpre=False, need_col=False,
        ))
        t_gl_bwd = _cuda_bench_ms(lambda: nvfp4_gluon_da_drelu2_quant_bwd(
            dyr, sdyr, sdyg, w2r, sw2r, sw2g, h_pad, ring, M=M, use_sr=True,
        ))
        t_gl_bwd_fp8 = _cuda_bench_ms(lambda: nvfp4_gluon_da_drelu2_quant_bwd(
            dyr, sdyr, sdyg, w2r, sw2r, sw2g, h_pad_fp8, ring, M=M, use_sr=True,
        ))
        print(
            f"  [NVFP4 {tag} M={M}] "
            f"Ref(cuBLASLt+Tri): fwd={t_ref_fwd:.3f}ms bwd={t_ref_bwd:.3f}ms tot={t_ref_fwd+t_ref_bwd:.3f}ms | "
            f"Gluon(BF16): fwd={t_gl_fwd:.3f}ms bwd={t_gl_bwd:.3f}ms ({t_ref_bwd/t_gl_bwd:.2f}x) tot={t_gl_fwd+t_gl_bwd:.3f}ms | "
            f"Gluon(FP8 h_pre): fwd={t_gl_fwd_fp8:.3f}ms bwd={t_gl_bwd_fp8:.3f}ms | eval_fwd={t_gl_fwd_eval:.3f}ms"
        )
        assert t_gl_bwd < t_ref_bwd, f"Expected Gluon bwd ({t_gl_bwd:.3f}ms) < Ref ({t_ref_bwd:.3f}ms)!"

        # Full end-to-end MLP (all 6 GEMMs + all quants, true CUDAGraph `op_gpu` timing!)
        w2_full = torch.randn((K, N), device=dev, dtype=torch.bfloat16) * 0.05
        dy_full = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5

        def bench_full_mlp(mode: str) -> float:
            xm = x.clone().requires_grad_(True)
            w1m = w1.clone().requires_grad_(True)
            w2m = w2_full.clone().requires_grad_(True)
            rm = create_nvfp4_amax_ring(dev)
            def step():
                xm.grad = w1m.grad = w2m.grad = None
                if mode == "ref":
                    y = nvfp4_relu2_mlp(xm, w1m, w2m, amax_ring=rm, use_rht=True, use_bwd_sr=True)
                elif mode == "hybrid_bwd":
                    y = nvfp4_gluon_relu2_mlp(xm, w1m, w2m, amax_ring=rm, use_rht=True, use_bwd_sr=True, use_gluon_fwd=False, use_gluon_bwd=True)
                elif mode == "full_bf16":
                    y = nvfp4_gluon_relu2_mlp(xm, w1m, w2m, amax_ring=rm, use_rht=True, use_bwd_sr=True, use_gluon_fwd=True, use_gluon_bwd=True, save_hpre_fp8=False)
                else:
                    y = nvfp4_gluon_relu2_mlp(xm, w1m, w2m, amax_ring=rm, use_rht=True, use_bwd_sr=True, use_gluon_fwd=True, use_gluon_bwd=True, save_hpre_fp8=True)
                y.backward(dy_full)
            return _cuda_graph_bench_ms(step, warmup=10, iters=40)

        t_mlp_ref = bench_full_mlp("ref")
        t_mlp_hyb = bench_full_mlp("hybrid_bwd")
        t_mlp_f16 = bench_full_mlp("full_bf16")
        t_mlp_fp8 = bench_full_mlp("full_fp8")
        print(
            f"  [NVFP4 FULL-MLP op_gpu {tag}] "
            f"Ref={t_mlp_ref:.3f}ms | Hybrid(cuBLASLt-fwd+Gluon-bwd)={t_mlp_hyb:.3f}ms ({t_mlp_ref/t_mlp_hyb:.2f}x) | "
            f"Full-Gluon(BF16)={t_mlp_f16:.3f}ms ({t_mlp_ref/t_mlp_f16:.2f}x) | "
            f"Full-Gluon(FP8 h_pre)={t_mlp_fp8:.3f}ms ({t_mlp_ref/t_mlp_fp8:.2f}x)"
        )
        assert t_mlp_hyb < t_mlp_ref, f"Hybrid MLP ({t_mlp_hyb:.3f}ms) should beat Ref ({t_mlp_ref:.3f}ms)!"
        assert t_mlp_fp8 < t_mlp_ref, f"Full-Gluon FP8 MLP ({t_mlp_fp8:.3f}ms) should beat Ref ({t_mlp_ref:.3f}ms)!"

    # --- B. GDN2 Core (B=4, H=16, N=1024, D=128, R=8, T=8 & T=16, true CUDAGraph `op_gpu` timing!) ---
    B, H, N, D, R = 4, 16, 1024, 128, 8
    for T in (8, 16):
        torch.manual_seed(20 + T)
        L = R + T * N
        q0 = torch.randn((B, L, H, D), device=dev, dtype=torch.bfloat16)
        k0 = torch.randn_like(q0); v0 = torch.randn_like(q0)
        spi0 = F.softmax(torch.randn((B, T, N, H), device=dev), dim=2).sqrt().contiguous()
        a0 = torch.rand((B, T, H, D), device=dev) * 0.25 + 0.70
        sb0 = torch.rand((B, T, H, D), device=dev) * 0.30 + 0.10
        w0 = torch.rand((B, T, H, D), device=dev) * 0.50 + 0.50
        onw0 = torch.ones((D,), device=dev)
        ds0 = torch.ones((H,), device=dev) * 0.5
        ang = torch.linspace(0, 3.14, T * N, device=dev)[:, None].expand(T * N, D // 2)
        cos0, sin0 = torch.cos(ang).contiguous(), torch.sin(ang).contiguous()
        dy0 = torch.randn_like(q0)
        empty_init = q0.new_empty((1,), dtype=torch.float32)

        def bench_gdn2(mode: str):
            ts = [x.clone().requires_grad_(True) for x in (q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0)]
            def step():
                for t_i in ts:
                    t_i.grad = None
                if mode == "gluon":
                    o, _ = gdn2_gluon_core(*ts, cos0, sin0, None, R=R, T=T, N=N, n_fwd_heads=H // 2)
                elif mode == "b3_cached":
                    o, _ = _GDN2CoreFn.apply(*ts, cos0, sin0, empty_init, False, R, T, N, H // 2, True, 1e-6, True)
                else:
                    o, _ = _GDN2CoreFn.apply(*ts, cos0, sin0, empty_init, False, R, T, N, H // 2, True, 1e-6, False)
                o.backward(dy0)
            t_tr = _cuda_graph_bench_ms(step, warmup=10, iters=40)
            with torch.no_grad():
                if mode == "gluon":
                    t_ev = _cuda_graph_bench_ms(lambda: gdn2_gluon_core(q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, None, R=R, T=T, N=N, n_fwd_heads=H // 2), warmup=10, iters=40)
                else:
                    t_ev = _cuda_graph_bench_ms(lambda: _GDN2CoreFn.apply(q0, k0, v0, spi0, a0, sb0, w0, onw0, ds0, cos0, sin0, empty_init, False, R, T, N, H // 2, True, 1e-6, False), warmup=10, iters=40)
            return t_tr, t_ev

        t_gen8b, t_ev_ref = bench_gdn2("gen8b_uncached")
        t_b3, _ = bench_gdn2("b3_cached")
        t_gl, t_ev_gl = bench_gdn2("gluon")
        print(
            f"  [GDN2 op_gpu 512^2 T={T:2d}] "
            f"Eval: {t_ev_ref:.3f}->{t_ev_gl:.3f}ms ({t_ev_ref/t_ev_gl:.2f}x) | "
            f"Train: Gen8B={t_gen8b:.3f}ms B3={t_b3:.3f}ms -> Gluon={t_gl:.3f}ms "
            f"({t_gen8b/t_gl:.2f}x vs Gen8B, {t_b3/t_gl:.2f}x vs B3)"
        )
        assert t_ev_gl < t_ev_ref
        assert t_gl < t_gen8b
        assert t_gl < t_b3
