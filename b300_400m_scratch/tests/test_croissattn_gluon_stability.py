"""CroissAttn-contract stability tests for the Blackwell Gluon NVFP4 MLP kernels (`#990`, `nvfp4_mlp_gluon_sm103.py`).

Covers the three items assigned to the Gluon lane:
  1. Gap #2: every E4M3 block scale is the smallest finite E4M3 value >= its target (CroissAttn `_ceil_e4m3`), so a
     block maximum never exceeds FP4_MAX (6.0) after scaling and `cvt.*.satfinite` never clips. Checked bit-exactly
     on the `_e4m3_ceil_scale` helper the kernels use, against an independent searchsorted reference over every
     E4M3 code, every midpoint, +/-1 FP32 ulp around every code, and random values.
  2. Gap #1: the forward-saved col payload `a_col_t` (used only by the `dw2` backward GEMM) can be stochastically
     rounded (`use_sr_col=True`) while the forward row payload stays nearest-rounded and bit-identical. SR is
     seeded/reproducible, averages down to the exact value, and removes the RTN bias of the `dw2` product.
  3. Gap #3: `save_hpre_fp8=True` stays NaN-free for very negative pre-activations (`h_pre ~ -1000`). ReLU runs
     before the FP8 store, so negatives store as 0 and large positives saturate at 448.
Plus PTX/spill audits for every kernel variant (col-SR variants must not add spills).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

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
)
from second_opt.vos.nvfp4_mlp_gluon_sm103 import (
    _select_bk_and_stages,
    is_nvfp4_gluon_sm103_available,
    nvfp4_gluon_da_drelu2_quant_bwd,
    nvfp4_gluon_w1_relu2_quant_fwd,
)

requires_gluon = pytest.mark.skipif(
    not is_nvfp4_gluon_sm103_available(), reason="Requires Blackwell (sm_100+) CUDA GPU + Triton Gluon"
)

if is_nvfp4_gluon_sm103_available():
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    from second_opt.vos.nvfp4_mlp_gluon_sm103 import _e4m3_ceil_scale

    @gluon.jit
    def _ceil_probe_kernel(t_ptr, out_ptr, n, BLOCK: gl.constexpr):
        lay: gl.constexpr = gl.BlockedLayout(size_per_thread=[4], threads_per_warp=[32], warps_per_cta=[4], order=[0])
        offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=lay)
        m = offs < n
        t = gl.load(t_ptr + offs, mask=m, other=0.0)
        s = _e4m3_ceil_scale(t)
        gl.store(out_ptr + offs, gl.cast(s, gl.uint8, bitcast=True), mask=m)

    @gluon.jit
    def _rn_probe_kernel(t_ptr, out_ptr, n, BLOCK: gl.constexpr):
        lay: gl.constexpr = gl.BlockedLayout(size_per_thread=[4], threads_per_warp=[32], warps_per_cta=[4], order=[0])
        offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=lay)
        m = offs < n
        t = gl.load(t_ptr + offs, mask=m, other=0.0)
        gl.store(out_ptr + offs, gl.cast(t.to(gl.float8e4nv), gl.uint8, bitcast=True), mask=m)


def _e4m3_levels(dev: torch.device) -> torch.Tensor:
    """All finite non-negative E4M3 values, ascending (codes 0x00..0x7E)."""
    return torch.arange(0, 0x7F, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn).float()


def _ceil_e4m3_ref(t: torch.Tensor) -> torch.Tensor:
    """Independent reference: smallest finite E4M3 value >= t (t in [0, 448]); returns uint8 codes."""
    levels = _e4m3_levels(t.device)
    idx = torch.searchsorted(levels, t.contiguous()).clamp_max(levels.numel() - 1)
    return idx.to(torch.uint8)


def _run_probe(kernel, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty(t.shape, dtype=torch.uint8, device=t.device)
    BLOCK = 512
    kernel[(triton_cdiv(t.numel(), BLOCK),)](t, out, t.numel(), BLOCK=BLOCK, num_warps=4)
    return out


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _dequant_via_identity(q, s, sg, m_out: int, k_out: int) -> torch.Tensor:
    """Decode a wire-format NVFP4 payload with a hardware NVFP4 GEMM against `I_k`."""
    dev = q.device
    eye = torch.eye(k_out, device=dev, dtype=torch.bfloat16)
    ring = create_nvfp4_amax_ring(dev)
    ring[SITE_W1, 4] = torch.tensor(1.0, device=dev, dtype=torch.float32).view(torch.int32)
    mark_nvfp4_amax_ring_seeded(ring, 1 << SITE_W1)
    er, ser, _, _, seg = _nvfp4_single_load_delayed_v1(
        eye, eye.new_empty((0,)), ring, SITE_W1, 1.0, 0, False, False, False, 0, True, False, False
    )
    return _nvfp4_scaled_mm(q, s, sg, er.t(), ser, seg)[:m_out].float()


def _clone_ring(ring: torch.Tensor) -> torch.Tensor:
    r = ring.clone()
    mark_nvfp4_amax_ring_seeded(r, 0xFF)
    return r


def _seed_inputs(M: int, K: int, N: int, dev: torch.device, seed: int = 0, x=None, w1=None):
    torch.manual_seed(seed)
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.7 if x is None else x
    w1 = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.05 if w1 is None else w1
    dy = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
    w2t = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.05
    ring = create_nvfp4_amax_ring(dev)
    empty = x.new_empty((0,))
    for site, t in ((SITE_X, x), (SITE_W1, w1), (SITE_DY, dy), (SITE_W2, w2t)):
        ring[site, 4] = t.abs().amax().float().view(torch.int32)
    mark_nvfp4_amax_ring_seeded(ring, 0xFF)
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
    ring[SITE_A, 4] = (h_ref.float().clamp_min(0).square().amax() * 2.0).view(torch.int32)
    dh_ref = torch.where(h_ref > 0, da_ref.float() * 2.0 * h_ref.float(), 0.0)
    ring[SITE_DH, 4] = (dh_ref.abs().amax().float() * 2.0).clamp_min(1e-12).view(torch.int32)
    return dict(
        x=x, dy=dy, ring=ring, xr=xr, sxr=sxr, sxg=sxg, w1r=w1r, sw1r=sw1r, sw1g=sw1g,
        dyr=dyr, sdyr=sdyr, sdyg=sdyg, w2r=w2r, sw2r=sw2r, sw2g=sw2g, h_ref=h_ref, da_ref=da_ref,
    )


def _fwd(d, M: int, **kw):
    return nvfp4_gluon_w1_relu2_quant_fwd(
        d["xr"], d["sxr"], d["sxg"], d["w1r"], d["sw1r"], d["sw1g"], _clone_ring(d["ring"]),
        M=M, headroom=DEFAULT_SITE_HEADROOMS[SITE_A], need_row=True, need_col=True, save_hpre=True, **kw,
    )


# =============================================================================
# 1. Gap #2: bit-exact E4M3 ceil block scales
# =============================================================================


@requires_gluon
def test_e4m3_ceil_scale_bit_exact_vs_reference_on_all_edges() -> None:
    dev = torch.device("cuda")
    levels = _e4m3_levels(dev)  # 127 values incl. 0
    pos = levels[1:]
    mids = 0.5 * (levels[:-1] + levels[1:])
    up = torch.nextafter(pos, torch.full_like(pos, float("inf")))
    dn = torch.nextafter(pos, torch.zeros_like(pos))
    tiny = torch.tensor([1e-30, 1e-12, 2.0**-12, 2.0**-10, 2.0**-9 * 0.5, 2.0**-9 * 0.5001], device=dev)
    g = torch.Generator(device=dev).manual_seed(990)
    rnd = torch.exp2(torch.empty(200_000, device=dev).uniform_(-12.0, 8.807, generator=g))  # up to ~448
    t = torch.cat([torch.zeros(1, device=dev), pos, mids, up, dn, tiny, rnd]).clamp(0.0, 448.0).contiguous()

    got = _run_probe(_ceil_probe_kernel, t)
    exp = _ceil_e4m3_ref(t)
    n_bad = int((got != exp).sum().item())
    assert n_bad == 0, f"{n_bad} ceil mismatches; first: t={t[got != exp][:5].tolist()}"

    dec = got.view(torch.float8_e4m3fn).float()
    assert bool((dec >= t).all()), "ceil scale decoded below its target"
    assert int(got.max().item()) <= 0x7E, "ceil produced a non-finite E4M3 code"
    assert int(got[0].item()) == 0, "zero target must keep scale 0"

    # Every exact E4M3 value maps to itself; the scaled block max never exceeds FP4_MAX.
    assert torch.equal(_run_probe(_ceil_probe_kernel, pos.contiguous()), torch.arange(1, 0x7F, device=dev, dtype=torch.uint8))
    bm = t[t > 0] * 6.0
    assert float((bm / (6.0 * dec[t > 0])).max().item()) <= 6.0 / 6.0 + 1e-7

    # Optional cross-check with the CroissAttn reference implementation when its repo is present.
    try:
        import sys
        from pathlib import Path

        repo = Path(__file__).resolve().parents[1] / ".cache" / "croissattn_repo"
        if repo.exists() and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from croissattn.nvfp4 import _ceil_e4m3 as croiss_ceil  # type: ignore[import-not-found]
    except Exception:
        croiss_ceil = None
    if croiss_ceil is not None:
        # CroissAttn's E4M3 table omits subnormals (min level 2^-6). Hardware E4M3 block scales do have subnormals,
        # and our ceil uses them, so the two agree bit-exactly for targets >= 2^-6. Below that, ours is the tighter
        # (smaller) scale that is still >= the target.
        tp = t[t > 0]
        dp = dec[t > 0]
        croiss = croiss_ceil(tp).float()
        normal = tp >= 2.0**-6
        assert torch.equal(croiss[normal], dp[normal]), "mismatch vs CroissAttn _ceil_e4m3 on normal-range targets"
        assert bool((dp[~normal] <= croiss[~normal]).all()) and bool((dp[~normal] >= tp[~normal]).all())

    # Informational: how often plain RN would have rounded the scale down (the clipping case being fixed).
    rt = rnd.clamp(0.0, 448.0)
    rn = _run_probe(_rn_probe_kernel, rt.contiguous()).view(torch.float8_e4m3fn).float()
    frac_down = float((rn < rt).float().mean().item())
    nz = rn > 0
    worst = float((rt[nz] / rn[nz]).max().item())
    print(f"[ceil] RN rounds the scale down on {frac_down * 100:.1f}% of targets; worst block-max after RN scale "
          f"{6.0 * worst:.3f} (> 6.0 clips); after ceil <= 6.0")
    assert 0.3 < frac_down < 0.7


# =============================================================================
# 2. Gap #1: forward row stays RTN; col payload SR is seeded, unbiased, and de-biases dw2
# =============================================================================


@requires_gluon
def test_col_sr_leaves_forward_row_bit_identical_and_is_seeded() -> None:
    dev = torch.device("cuda")
    M, K, N = 256, 256, 256
    d = _seed_inputs(M, K, N, dev, seed=3)
    base = _fwd(d, M, use_rht=True, use_sr_col=False)
    sr_a = _fwd(d, M, use_rht=True, use_sr_col=True, sr_seed=123)
    sr_b = _fwd(d, M, use_rht=True, use_sr_col=True, sr_seed=123)
    sr_c = _fwd(d, M, use_rht=True, use_sr_col=True, sr_seed=456)
    names = ("h_pre", "a_row", "sa_row", "a_col_t", "sa_col", "sa_g")
    for out in (sr_a, sr_b, sr_c):
        for i in (0, 1, 2, 4, 5):  # h_pre, row payload/scales, col scales, global scale: SR-independent
            assert torch.equal(out[i].view(torch.uint8) if out[i].dtype != torch.float32 else out[i],
                               base[i].view(torch.uint8) if base[i].dtype != torch.float32 else base[i]), names[i]
    u8 = lambda t: t.view(torch.uint8)  # noqa: E731
    assert torch.equal(u8(sr_a[3]), u8(sr_b[3])), "same seed must reproduce the SR col payload bitwise"
    assert not torch.equal(u8(sr_a[3]), u8(sr_c[3])), "different seeds must draw different SR col payloads"
    assert not torch.equal(u8(sr_a[3]), u8(base[3])), "SR col payload must differ from RTN"


@requires_gluon
def test_col_sr_payload_is_unbiased_monte_carlo() -> None:
    dev = torch.device("cuda")
    M, K, N = 256, 256, 256
    d = _seed_inputs(M, K, N, dev, seed=5)
    act_t = d["h_ref"].float().clamp_min(0.0).square().t().contiguous()  # [N, M] exact (FP32) activation
    rtn = _fwd(d, M, use_rht=False, use_sr_col=False)
    rtn_deq = _dequant_via_identity(rtn[3], rtn[4], rtn[5], N, M)
    rtn_err = (rtn_deq - act_t).pow(2).mean().sqrt().item()

    n_draws = 64
    acc = torch.zeros_like(act_t)
    single_err = 0.0
    for s in range(n_draws):
        o = _fwd(d, M, use_rht=False, use_sr_col=True, sr_seed=7000 + 131 * s)
        deq = _dequant_via_identity(o[3], o[4], o[5], N, M)
        if s == 0:
            single_err = (deq - act_t).pow(2).mean().sqrt().item()
        acc.add_(deq)
    mean = acc / n_draws
    mean_err = (mean - act_t).pow(2).mean().sqrt().item()
    rel_bias = ((mean - act_t).sum() / act_t.abs().sum()).item()
    rtn_rel_bias = ((rtn_deq - act_t).sum() / act_t.abs().sum()).item()
    print(f"[a_col SR] single={single_err:.4e} mean{n_draws}={mean_err:.4e} rtn={rtn_err:.4e} "
          f"signed-bias sr={rel_bias:+.2e} rtn={rtn_rel_bias:+.2e}")
    assert mean_err < 0.35 * single_err, "SR col payload failed to average down"
    assert mean_err < 0.5 * rtn_err, "SR mean should sit much closer to the exact value than RTN"
    assert abs(rel_bias) < 2e-3


@requires_gluon
def test_dw2_product_bias_drops_with_col_sr() -> None:
    """E[dy_col^T a_col] vs the exact dy^T a, with RTN vs SR col payloads (both dy and a col-quantized with RHT)."""
    dev = torch.device("cuda")
    M, K, N = 256, 256, 256
    d = _seed_inputs(M, K, N, dev, seed=9)
    act = d["h_ref"].float().clamp_min(0.0).square()            # [M, N]
    dw2_ref = d["dy"].float().t() @ act                          # [K, N]
    empty = d["dy"].new_empty((0,))

    def dy_col(seed: int):
        _, _, q, s, g = _nvfp4_single_load_delayed_v1(
            d["dy"], empty, _clone_ring(d["ring"]), SITE_DY, DEFAULT_SITE_HEADROOMS[SITE_DY], 0,
            True, True, False, seed, False, True, False,
        )
        return q, s, g

    n_draws = 64
    stats = {}
    for mode in ("rtn", "sr"):
        acc = torch.zeros_like(dw2_ref)
        cos0 = 0.0
        for s in range(n_draws):
            o = _fwd(d, M, use_rht=True, use_sr_col=(mode == "sr"), sr_seed=9000 + 37 * s)
            q, sq, gq = dy_col(100 + 53 * s)
            dw2 = _nvfp4_scaled_mm(q, sq, gq, o[3].t(), o[4], o[5], output_dtype=torch.float32)[:, :N].float()
            if s == 0:
                cos0 = F.cosine_similarity(dw2.flatten(), dw2_ref.flatten(), dim=0).item()
            acc.add_(dw2)
        bias = ((acc / n_draws - dw2_ref).norm() / dw2_ref.norm()).item()
        stats[mode] = (bias, cos0)
    print(f"[dw2] rel |E[dw2]-ref|: rtn-col={stats['rtn'][0]:.4e} sr-col={stats['sr'][0]:.4e}; "
          f"single-draw cos rtn={stats['rtn'][1]:.5f} sr={stats['sr'][1]:.5f}")
    assert stats["sr"][0] < 0.6 * stats["rtn"][0], "SR col payload should remove most of the RTN dw2 bias"
    assert stats["sr"][1] > 0.95 and stats["rtn"][1] > 0.95


# =============================================================================
# 3. Gap #3: FP8 h_pre store is NaN-free for very negative pre-activations
# =============================================================================


@requires_gluon
def test_save_hpre_fp8_nan_free_for_large_negative_preactivations() -> None:
    dev = torch.device("cuda")
    M, K, N = 256, 256, 256
    x = torch.ones((M, K), device=dev, dtype=torch.bfloat16)
    x[M // 2:] = -1.0                                            # rows >= M/2 give h_pre ~ -1024
    w1 = torch.full((N, K), 4.0, device=dev, dtype=torch.bfloat16)
    d = _seed_inputs(M, K, N, dev, seed=13, x=x, w1=w1)
    assert float(d["h_ref"][M // 2:].max().item()) < -448.0 and float(d["h_ref"][: M // 2].min().item()) > 448.0

    hp8 = nvfp4_gluon_w1_relu2_quant_fwd(
        d["xr"], d["sxr"], d["sxg"], d["w1r"], d["sw1r"], d["sw1g"], _clone_ring(d["ring"]),
        M=M, use_rht=True, need_row=True, need_col=True, save_hpre=True, save_hpre_fp8=True,
    )[0]
    assert hp8.dtype == torch.float8_e4m3fn
    hf = hp8.float()
    assert bool(torch.isfinite(hf).all()), "NaN/Inf in FP8 h_pre"
    assert float(hf.min().item()) == 0.0
    assert bool((hf[: M // 2] == 448.0).all()), "large positive h_pre must saturate at 448"
    assert bool((hf[M // 2:] == 0.0).all()), "negative h_pre must store as exactly 0 (ReLU before the FP8 cast)"

    # Backward consumes the FP8 h_pre: dh must be finite and exactly 0 on the negative rows.
    dhr, sdhr, _, _, sdhg = nvfp4_gluon_da_drelu2_quant_bwd(
        d["dyr"], d["sdyr"], d["sdyg"], d["w2r"], d["sw2r"], d["sw2g"], hp8, _clone_ring(d["ring"]),
        M=M, use_rht=False, use_sr=True, sr_seed=77, need_col=False,
    )
    dh = _dequant_via_identity(dhr, sdhr, sdhg, M, N)
    assert bool(torch.isfinite(dh).all())
    assert bool((dh[M // 2:] == 0.0).all())


# =============================================================================
# 4. PTX + spill audit for every kernel variant (col-SR must not add spills)
# =============================================================================


@requires_gluon
def test_gluon_variants_ptx_and_no_new_spills() -> None:
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    from second_opt.vos.nvfp4_mlp_gluon_sm103 import _nvfp4_fused_gemm_act_quant_gluon_kernel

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

    spills: dict[str, int] = {}
    for label, fm, fp8_f, sr_row, sr_col, dh in (
        ("plain", 0, False, False, False, hpd),
        ("fwd_bf16", 1, False, False, False, hpd),
        ("fwd_bf16_srcol", 1, False, False, True, hpd),
        ("fwd_fp8", 1, True, False, False, hp8d),
        ("fwd_fp8_srcol", 1, True, False, True, hp8d),
        ("bwd_rtn_bf16", 2, False, False, False, hpd),
        ("bwd_sr_bf16", 2, False, True, True, hpd),
        ("bwd_sr_fp8", 2, True, True, True, hp8d),
    ):
        h = _nvfp4_fused_gemm_act_quant_gluon_kernel[(148,)](
            ad, bd, sad, sbd, sg, sg, dh, qrd, sr, qcd, sc, am, am, sg,
            M, M_pad, N, n_m, n_n, 42, float(1.0 / NVFP4_MAX_PRODUCT),
            K_ITERS=K // BK, BK=BK, NUM_STAGES=ST, FUSE_MODE=fm, SAVE_HPRE=(fm != 2),
            SAVE_HPRE_FP8=(fp8_f and fm == 1), HPRE_IS_FP8=(fp8_f and fm == 2),
            USE_RHT=(fm != 0), USE_SR=sr_row, USE_SR_COL=sr_col, NEED_ROW=(fm != 0), NEED_COL=(fm != 0),
            TRACK_NEXT_AMAX=(fm != 0), num_warps=8,
        )
        ptx = h.asm["ptx"]
        spills[label] = int(h.n_spills)
        print(f"  [gluon PTX] {label:15s}: regs={h.n_regs:3d} spills={h.n_spills:2d} smem={h.metadata.shared:6d}B")
        assert "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16" in ptx
        if fm != 0:
            assert ("cvt.rs.satfinite.e2m1x4.f32" in ptx) == (sr_row or sr_col), label
            assert ("cvt.rn.satfinite.e2m1x2.f32" in ptx) == (not (sr_row and sr_col)), label
    for label in ("plain", "bwd_rtn_bf16", "bwd_sr_bf16"):
        assert spills[label] == 0, f"{label}: {spills[label]} spills"
    assert spills["fwd_bf16_srcol"] <= spills["fwd_bf16"], "col SR added spills on the bf16 fwd kernel"
    assert spills["fwd_fp8_srcol"] <= spills["fwd_fp8"], "col SR added spills on the fp8 fwd kernel"
    assert spills["fwd_bf16"] <= 20 and spills["fwd_fp8"] <= 20  # pre-existing bound (test_gen9_gluon_sm103.py)
    torch.cuda.synchronize()
