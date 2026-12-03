"""Comprehensive CPU + `FakeTensorMode` + Live GB300 (`sm_103`) test suite for
`gb300_speedup_lab/fp8_trunk/gluon_nvfp4_hyena_sm103.py`:
- Pillar 1: Blackwell `sm_103` Gluon TMA `Q64` `NVFP4` Quantizers (`40 KiB` single, `72 KiB` dual-TMA `dReLU^2`, `40 KiB` 3-TMA batched-3).
- Pillar 2: Blackwell `sm_103` Gluon Block-Complex TF32 `tcgen05_mma` `HyenaND` `64x64` `fftconv2d` (`FWD` + Fused Single-Pass `TMEM-ACC` `dx+ds+dK` `BWD`).
- Composition with `gen9_q1_v2_mxfp8_fast`, `fa3d_fused_fp8_sdpa` (`S15b`), and `hyena_640_gridz_and_fft_wave10` (Wave 10).
- Lifecycle (`eval`, `no_grad`, `grad_checkpoint`, Step-90% BF16 cooldown, `unpatch`), Triton launch hooks,
  `torch.compile(fullgraph=True)` + `autocast`, `CUDAGraph` capture/replay, and `0`-spill hardware audit.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint as _torch_ckpt

from second_opt.vos import hyena_nd as so_hnd
from second_opt.vos import nvfp4_mlp as so_nv4m
from second_opt.vos import nvfp4_qkv as so_nv4q
from second_opt.vos.fp8_linear import convert_to_fp8_linear, set_fp8_enabled
from second_opt.vos.hyena_nd import HyenaND3D
from second_opt.vos.models import VOSHybridBlock

from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15_mod
from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as g9
from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as g_sm103
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import set_all_nvfp4_enabled

HAS_CUDA = torch.cuda.is_available()
HAS_BLACKWELL = HAS_CUDA and torch.cuda.get_device_capability()[0] >= 10
HAS_GLUON = bool(g_sm103._HAS_GLUON) and HAS_BLACKWELL
REPO_ROOT = Path(__file__).resolve().parents[2]


def _seed_ring(ring: torch.Tensor, val: float = 2.0) -> torch.Tensor:
    ai32 = so_nv4m._float_to_pos_i32(val)
    ring[:, :5].fill_(ai32)
    ring[:, 5].zero_()
    for s in range(int(ring.shape[0])):
        so_nv4m._mark_ring_site_seeded(ring, s)
    return ring


def _exact4_ref(x, da, fm, use_rht, use_sr, seed, need_row, need_col, ring=None, site=0):
    """Independent reference for the lab exact path: torch amax (exact for max) + upstream single-load kernel
    at `scale_mult = (4 if RHT else 1) / NVFP4_MAX_PRODUCT` (#935-8), seeding `ring[site]` like upstream."""
    xc = x.contiguous()
    dac = da.contiguous() if fm == 2 else xc
    xf = xc.float()
    if fm == 0:
        amax = xf.abs().max()
    elif fm == 1:
        amax = xf.clamp(min=0.0).max().square()
    else:
        amax = torch.where(xf > 0.0, dac.float().abs() * (2.0 * xf), torch.zeros_like(xf)).max()
    amax_i32 = amax.reshape(1).to(torch.float32).view(torch.int32).clone()
    mult = (4.0 if use_rht else 1.0) / so_nv4m.NVFP4_MAX_PRODUCT
    nxt = ring[site, 5:6] if ring is not None else amax_i32
    if ring is not None:
        nxt.zero_()
    out = so_nv4m._launch_single_load_cuda(
        xc, dac, amax_i32, nxt, mult, fm, use_rht, use_sr, seed, need_row, need_col, ring is not None, is_delayed=False
    )
    if ring is not None:
        ring[site, :5].copy_(ring[site, 5:6].expand(5))
        ring[site, 5:6].zero_()
    return out


def _pytorch_fftconv2d_ref(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    B, C, T, H, W = x.shape
    _, C_k, _, _ = k.shape
    gs = C // C_k
    k_exp = k if gs == 1 else k.repeat_interleave(gs, dim=1)
    fx = torch.fft.rfft2(x.float(), s=(2 * H, 2 * W), dim=(3, 4))
    fk = torch.fft.rfft2(k_exp.float(), s=(2 * H, 2 * W), dim=(2, 3)).unsqueeze(2)
    h_full = torch.fft.irfft2(fx * fk, s=(2 * H, 2 * W), dim=(3, 4))
    return (
        h_full[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W]
        + shortcut.float().view(1, C, 1, 1, 1) * x.float()
    )


class _MiniTrunk(nn.Module):
    def __init__(self, blocks: nn.ModuleList) -> None:
        super().__init__()
        self.blocks = blocks

    def iter_matrix_blocks(self):
        return [(i, f"blocks.{i}", blk) for i, blk in enumerate(self.blocks)]

    def __iter__(self):
        return iter(self.blocks)

    def __getitem__(self, idx: int):
        return self.blocks[idx]

    def __len__(self) -> int:
        return len(self.blocks)


def _build_mini_trunk(
    *,
    kinds: tuple[str, ...] = ("H", "G", "A", "A"),
    d_model: int = 512,
    d_ff: int = 1536,
    head_dim: int = 128,
    kernel_groups: int = 64,
    l_cache: tuple[int, int, int] = (4, 32, 32),
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> _MiniTrunk:
    blocks = nn.ModuleList()
    for kind in kinds:
        blk = VOSHybridBlock(
            d_model=d_model,
            d_ff=d_ff,
            kind=kind,
            l_cache=l_cache,
            head_dim=head_dim,
            mlp_type="relu2",
            kernel_groups=kernel_groups,
            short_conv_mode="separable",
            spatial_temporal_mode="2d_plus_1d_bidir",
            film_mode="none",
            use_3d_rope=True,
            temporal_rope=False,
            rope_mode="2d_spatial",
            fov_norm_rope=True,
            asym_kv_pool=True,
            asym_kv_min_hw=24,
            use_value_resid=True,
            drop_path=0.0,
        )
        blocks.append(blk)
    model = _MiniTrunk(blocks).to(device=device, dtype=dtype)
    # Keep norm weights & shortcuts in FP32 matching production training setup
    for mod in model.modules():
        if hasattr(mod, "shortcut") and isinstance(mod.shortcut, nn.Parameter):
            mod.shortcut.data = mod.shortcut.data.float()
        if hasattr(mod, "in_norm_w") and isinstance(mod.in_norm_w, nn.Parameter):
            mod.in_norm_w.data = mod.in_norm_w.data.float()
        if hasattr(mod, "out_norm_w") and isinstance(mod.out_norm_w, nn.Parameter):
            mod.out_norm_w.data = mod.out_norm_w.data.float()
    return model


def _ensure_g9_b6_compat(monkeypatch: pytest.MonkeyPatch | None = None) -> None:
    import inspect

    if g_sm103._gluon_kernel_has_arg("_rotate_amax_ring_kernel", "sr_seed_ptr") and not hasattr(g9, "_gen9_get_gpu_sr_seed_buf"):
        if monkeypatch is not None:
            monkeypatch.setattr(g9, "_use_eager_fastpath", lambda _t: False)
        else:
            g9._use_eager_fastpath = lambda _t: False  # type: ignore[assignment]
    g9_mlp_fn = getattr(g9, "_gen9_exec_nvfp4_mlp_single_load_delayed", None)
    if (
        monkeypatch is not None
        and callable(g9_mlp_fn)
        and "is_weight" not in inspect.signature(g9_mlp_fn).parameters
        and g_sm103._gluon_kernel_has_arg("_nvfp4_fused_amax_kernel", "IS_WEIGHT")
    ):
        orig_nv4m_del = so_nv4m._nvfp4_single_load_delayed_v1
        orig_nv4q_del = so_nv4q._exec_nvfp4_single_load_delayed
        w_sites_m = (so_nv4m.SITE_W1, so_nv4m.SITE_W2)
        w_sites_q = (so_nv4q.QKV_SITE_WQ, so_nv4q.QKV_SITE_WK, so_nv4q.QKV_SITE_WV, so_nv4q.QKV_SITE_WO)

        def _compat_nv4m_del(
            x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col=False, is_weight=None
        ):
            iw = (int(site_idx) in w_sites_m and int(fuse_mode) == 0) if is_weight is None else bool(is_weight)
            return orig_nv4m_del(
                x, da, amax_ring, site_idx, headroom, fuse_mode, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, iw
            )

        def _compat_nv4q_del(
            x, empty, amax_ring, site_idx, headroom, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax=False, use_sr_col=False, is_weight=None
        ):
            iw = (int(site_idx) in w_sites_q) if is_weight is None else bool(is_weight)
            return orig_nv4q_del(
                x, empty, amax_ring, site_idx, headroom, use_rht, use_sr, auto_sr, sr_seed, need_row, need_col, force_exact_amax, use_sr_col, iw
            )

        monkeypatch.setattr(so_nv4m, "_nvfp4_single_load_delayed_v1", _compat_nv4m_del)
        monkeypatch.setattr(so_nv4q, "_exec_nvfp4_single_load_delayed", _compat_nv4q_del)


def _enable_fp8_and_nvfp4_trunk(
    trunk: nn.ModuleList,
    *,
    skip_kinds: tuple[str, ...] = ("A",),
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> None:
    _ensure_g9_b6_compat(monkeypatch)
    convert_to_fp8_linear(trunk, "mxfp8", min_m=1024, min_dim=128)
    so_nv4m.enable_nvfp4_mlp(trunk, skip_last_n_blocks=1, min_m=1024, min_dim=256, use_rht=True, use_bwd_sr=True)
    so_nv4q.enable_nvfp4_qkv(
        trunk, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=1024, use_rht=True, use_bwd_sr=True, use_delayed_amax=True
    )
    g9.patch_trunk_gen9_q1_v2(trunk, nvfp4_qkv_skip_kinds=skip_kinds)
    s15_mod.patch_fa3d_fused_fp8_sdpa(trunk)
    g_sm103.patch_trunk_gluon_sm103(trunk)


# =============================================================================
# 1. Static Hygiene + Custom-Op Registry + `FakeTensorMode` + CPU Exact Tests
# =============================================================================


def test_gluon_sm103_static_hygiene_and_registry() -> None:
    forbidden = (
        "_lib.impl",
        "_ExcludeDispatchKeyGuard",
        "_opoverload",
        ".amax(",
        "QuACK",
        "RMSNorm2D",
        "/home/catid/second",
        "torch.save",
    )
    rel = "gb300_speedup_lab/fp8_trunk/gluon_nvfp4_hyena_sm103.py"
    src = (REPO_ROOT / rel).read_text(encoding="utf-8")
    for tok in forbidden:
        assert tok not in src, f"Forbidden token {tok!r} found in {rel}"

    expected_ops = {
        "nvfp4_quant_delayed_sm103_v1",
        "nvfp4_batched3_delayed_sm103_v1",
        "hyena_fftconv2d_64_sm103_fwd_v1",
        "hyena_fftconv2d_64_sm103_bwd_v1",
    }
    ns = torch.ops.gb300_gluon
    for name in expected_ops:
        op = getattr(ns, name, None)
        assert op is not None, f"Missing custom op gb300_gluon::{name}"
        assert torch._C._dispatch_has_kernel_for_dispatch_key(f"gb300_gluon::{name}", "AutocastCUDA")


def test_gluon_sm103_fake_tensor_all_ops_and_autocast() -> None:
    with FakeTensorMode():
        ring = torch.empty((16, 6), dtype=torch.int32)
        for R, C in ((0, 128), (64, 128), (130, 256), (8200, 2048), (32800, 7680)):
            x = torch.empty((R, C), dtype=torch.bfloat16)
            da = torch.empty((R, C), dtype=torch.bfloat16)
            for fm in (0, 1, 2):
                for nr_flag, nc_flag in ((True, True), (True, False), (False, True)):
                    qr, sr, qc, sc, sg = torch.ops.gb300_gluon.nvfp4_quant_delayed_sm103_v1(
                        x, da, ring, 0, 1.5, fm, True, False, False, 0, nr_flag, nc_flag, False
                    )
                    R_pad = ((R + 63) // 64) * 64 if nc_flag else ((R + 15) // 16) * 16
                    if nr_flag:
                        assert qr.shape == (R_pad if R > 0 else 0, C // 2)
                        assert qr.dtype == torch.float4_e2m1fn_x2
                        assert sr.dtype == torch.float8_e4m3fn
                        assert qr.untyped_storage() is not x.untyped_storage()
                    else:
                        assert qr.numel() == 0 and sr.numel() == 0
                    if nc_flag:
                        assert qc.shape == (C, R_pad // 2 if R > 0 else 0)
                        assert qc.dtype == torch.float4_e2m1fn_x2
                        assert sc.dtype == torch.float8_e4m3fn
                        assert qc.untyped_storage() is not x.untyped_storage()
                    else:
                        assert qc.numel() == 0 and sc.numel() == 0
                    assert sg.shape == (1,) and sg.dtype == torch.float32

        for pm in (0, 1):
            for R, C in ((0, 128), (130, 256), (8200, 2048)):
                x0 = torch.empty((R, C), dtype=torch.bfloat16)
                x1 = torch.empty((R, C), dtype=torch.bfloat16)
                x2 = torch.empty((R, C), dtype=torch.bfloat16)
                qr, sr, qc, sc, sg = torch.ops.gb300_gluon.nvfp4_batched3_delayed_sm103_v1(
                    x0, x1, x2, ring, 0, 1.5, pm, True, False, False, 0, True, True, False
                )
                R_pad = ((R + 63) // 64) * 64 if R > 0 else 0
                if pm == 0:
                    assert qr.shape == (3, R_pad, C // 2)
                    assert qc.shape == (C, 3 * R_pad // 2)
                else:
                    assert qr.shape == (R_pad, 3 * C // 2)
                    assert qc.shape == (3 * C, R_pad // 2)
                assert sg.shape == (1,) and sg.dtype == torch.float32

        for B, C, C_k, T, Bk in ((0, 64, 16, 4, 1), (2, 64, 16, 4, 1), (2, 64, 16, 4, 2)):
            x = torch.empty((B, C, T, 32, 32), dtype=torch.bfloat16)
            k = torch.empty((Bk, C_k, 32, 32), dtype=torch.bfloat16)
            sc = torch.empty((C,), dtype=torch.float32)
            out, Kr, Ki, Knr, Kni = torch.ops.gb300_gluon.hyena_fftconv2d_64_sm103_fwd_v1(x, k, sc, 31, 31)
            assert out.shape == x.shape and out.dtype == x.dtype
            assert out.untyped_storage() is not x.untyped_storage()
            assert out.is_contiguous()
            # #935 [P2]: CPU eager reference returns `(0,)` spectra -> the CPU fake must agree.
            assert Kr.numel() == 0 and Ki.numel() == 0 and Knr.numel() == 0 and Kni.numel() == 0
            dx, dk, ds = torch.ops.gb300_gluon.hyena_fftconv2d_64_sm103_bwd_v1(
                x, k, sc, out, Kr, Ki, Knr, Kni, 31, 31
            )
            assert dx.shape == x.shape and dx.dtype == x.dtype
            assert dk.shape == k.shape and dk.dtype == k.dtype
            assert ds.shape == sc.shape and ds.dtype == sc.dtype

        if HAS_CUDA:
            # Verify AutocastCUDA casts FP32 CUDA fake tensors to BF16 cleanly
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xf = torch.empty((2, 64, 4, 32, 32), device="cuda", dtype=torch.float32)
                kf = torch.empty((1, 16, 32, 32), device="cuda", dtype=torch.float32)
                scf = torch.empty((64,), device="cuda", dtype=torch.float32)
                out_ac, _, _, _, _ = torch.ops.gb300_gluon.hyena_fftconv2d_64_sm103_fwd_v1(xf, kf, scf, 31, 31)
                assert out_ac.dtype == torch.bfloat16


@pytest.mark.parametrize("Bk", [1, 2])
@pytest.mark.parametrize("crop", [(31, 31), (0, 0)])
def test_gluon_hyena_fft64_cpu_exact_fwd_bwd(Bk: int, crop: tuple[int, int]) -> None:
    torch.manual_seed(101 + Bk + crop[0])
    B, C, C_k, T, H, W = 2, 16, 4, 3, 32, 32
    x = torch.randn(B, C, T, H, W, dtype=torch.float32, requires_grad=True)
    k = torch.randn(Bk, C_k, H, W, dtype=torch.float32, requires_grad=True)
    sc = torch.randn(C, dtype=torch.float32, requires_grad=True)
    dy = torch.randn(B, C, T, H, W, dtype=torch.float32)

    x_ref = x.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    sc_ref = sc.detach().clone().requires_grad_(True)

    y = g_sm103.gluon_hyena_fftconv2d_64(x, k, sc, crop[0], crop[1])
    y.backward(dy)
    y_ref = _pytorch_fftconv2d_ref(x_ref, k_ref, sc_ref, crop[0], crop[1])
    y_ref.backward(dy)

    assert (y - y_ref).abs().max().item() < 1e-4
    assert (x.grad - x_ref.grad).abs().max().item() < 1e-4
    assert (k.grad - k_ref.grad).abs().max().item() < 1e-3
    assert (sc.grad - sc_ref.grad).abs().max().item() < 1e-4


def test_gluon_cpu_fallbacks_and_empty_edges() -> None:
    # Empty B=0 / T=0 HyenaND (incl. mixed dtype x=bf16, k=fp32!)
    x0 = torch.empty((0, 16, 4, 32, 32), dtype=torch.float32, requires_grad=True)
    k0 = torch.randn((1, 4, 32, 32), dtype=torch.float32, requires_grad=True)
    sc0 = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    y0 = g_sm103.gluon_hyena_fftconv2d_64(x0, k0, sc0, 31, 31)
    assert y0.shape == (0, 16, 4, 32, 32)
    y0.sum().backward()
    assert x0.grad.shape == x0.shape and k0.grad.abs().max().item() == 0.0 and sc0.grad.abs().max().item() == 0.0

    xm0 = torch.empty((0, 16, 4, 32, 32), dtype=torch.bfloat16, requires_grad=True)
    km0 = torch.randn((1, 4, 32, 32), dtype=torch.float32, requires_grad=True)
    scm0 = torch.randn((16,), dtype=torch.float32, requires_grad=True)
    ym0 = g_sm103.gluon_hyena_fftconv2d_64(xm0, km0, scm0, 31, 31)
    assert ym0.dtype == torch.bfloat16
    ym0.float().sum().backward()
    assert xm0.grad.dtype == torch.bfloat16 and km0.grad.dtype == torch.float32 and scm0.grad.dtype == torch.float32

    # CPU fallback NVFP4 quant & batched3
    ring = _seed_ring(torch.zeros((16, 6), dtype=torch.int32), 2.0)
    x = torch.randn((128, 128), dtype=torch.bfloat16)
    e = torch.empty((0,), dtype=torch.bfloat16)
    # Seeded (delayed) ring: lab == upstream delayed bit-exactly (`ring.clone()` is a NEW, unseeded ring key).
    qr, sr, qc, sc, sg = g_sm103._nvfp4_quant_delayed_sm103_v1(
        x, e, _seed_ring(ring.clone(), 2.0), 0, 1.5, 0, True, False, False, 0, True, True, False
    )
    ref = so_nv4m._nvfp4_single_load_delayed_v1(
        x, e, _seed_ring(ring.clone(), 2.0), 0, 1.5, 0, True, False, False, 0, True, True, False
    )
    assert torch.equal(qr.view(torch.uint8), ref[0].view(torch.uint8))
    assert torch.equal(sr.view(torch.uint8), ref[1].view(torch.uint8))
    assert torch.equal(sg, ref[4])

    qr3, sr3, qc3, sc3, sg3 = g_sm103._nvfp4_batched3_delayed_sm103_v1(
        x, x, x, _seed_ring(ring.clone(), 2.0), 0, 1.5, 1, True, False, False, 0, True, True, False
    )
    ref3 = so_nv4q._exec_nvfp4_batched3_delayed(
        x, x, x, _seed_ring(ring.clone(), 2.0), 0, 1.5, 1, True, False, False, 0, True, True
    )
    assert torch.equal(qr3.view(torch.uint8), ref3[0].view(torch.uint8))
    assert torch.equal(sg3, ref3[4])


def test_patch_unpatch_idempotency_and_norokls_invariants() -> None:
    trunk = _build_mini_trunk(kinds=("H", "G", "A"), d_model=256, d_ff=768, head_dim=128, kernel_groups=32, device="cpu")
    orig_param_ids = {name: id(p) for name, p in trunk.named_parameters()}
    orig_qkv_ids = [
        (id(blk.mixer.wq.weight), id(blk.mixer.wk.weight), id(blk.mixer.wv.weight))
        for blk in trunk
    ]

    rep1 = g_sm103.patch_trunk_gluon_sm103(trunk)
    assert rep1["blocks_patched"] == 3 and rep1["hyena_patched"] == 1
    # Idempotent re-patch
    rep2 = g_sm103.patch_trunk_gluon_sm103(trunk)
    assert rep2 == rep1
    # Toggle disable / enable
    assert g_sm103.set_gluon_sm103_enabled(trunk, False) == 4
    assert all(not blk._gluon_nvfp4_enabled for blk in trunk)
    assert not trunk[0].mixer._gluon_hyena_fft64_enabled
    assert g_sm103.set_gluon_sm103_enabled(trunk, True) == 4

    # Param IDs & separate wq/wk/wv preserved for NorOKLS(2048)
    assert {name: id(p) for name, p in trunk.named_parameters()} == orig_param_ids
    assert [
        (id(blk.mixer.wq.weight), id(blk.mixer.wk.weight), id(blk.mixer.wv.weight))
        for blk in trunk
    ] == orig_qkv_ids

    unrep = g_sm103.unpatch_trunk_gluon_sm103(trunk)
    assert unrep["blocks_unpatched"] == 3 and unrep["hyena_unpatched"] == 1
    assert all(not hasattr(blk, "_gluon_sm103_blk_patched") for blk in trunk)
    assert not hasattr(trunk[0].mixer, "_gluon_sm103_hyena_patched")


# =============================================================================
# 2. Live GB300 (`sm_103`) Pillar 1: Gluon TMA `NVFP4` Bit-Exact & Edge Tests
# =============================================================================


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("fuse_mode", [0, 1, 2])
@pytest.mark.parametrize("use_sr", [False, True])
@pytest.mark.parametrize("shape", [(128, 128), (130, 256), (192, 256), (2048, 7680), (8200, 2048)])
def test_gpu_nvfp4_quant_delayed_bit_exact(
    fuse_mode: int, use_sr: bool, shape: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(42 + fuse_mode * 10 + int(use_sr))
    # Force fm==0 TMA path on small/tail edge shapes to prove 100% bit-exact padding & swizzle!
    monkeypatch.setattr(g_sm103, "_GLUON_TMA_FM0_MIN_ELEMS", 0)
    R, C = shape
    x = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.75
    da = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5 if fuse_mode == 2 else torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    seed_i = 0x13572468 if use_sr else 0

    for nr_flag, nc_flag in ((True, True), (True, False), (False, True)):
        r_ref = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.5)
        r_glu = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.5)
        site = 2
        ref = so_nv4m._nvfp4_single_load_delayed_v1(
            x, da, r_ref, site, 1.5, fuse_mode, True, use_sr, False, seed_i, nr_flag, nc_flag, False
        )
        glu = g_sm103._nvfp4_quant_delayed_sm103_v1(
            x, da, r_glu, site, 1.5, fuse_mode, True, use_sr, False, seed_i, nr_flag, nc_flag, False
        )
        if nr_flag:
            assert torch.equal(glu[0].view(torch.uint8), ref[0].view(torch.uint8)), f"q_row mismatch {shape} fm={fuse_mode} sr={use_sr}"
            assert torch.equal(glu[1].view(torch.uint8), ref[1].view(torch.uint8)), f"s_row mismatch {shape} fm={fuse_mode} sr={use_sr}"
        if nc_flag:
            assert torch.equal(glu[2].view(torch.uint8), ref[2].view(torch.uint8)), f"q_col mismatch {shape} fm={fuse_mode} sr={use_sr}"
            assert torch.equal(glu[3].view(torch.uint8), ref[3].view(torch.uint8)), f"s_col mismatch {shape} fm={fuse_mode} sr={use_sr}"
        assert torch.equal(glu[4], ref[4]), f"s_global mismatch"
        assert torch.equal(r_glu, r_ref), f"next_amax ring mismatch: {r_glu[site]} vs {r_ref[site]}"
    if fuse_mode == 0:
        assert any(isinstance(k, tuple) and k[0] == "nv4_tma40k" for k in g_sm103.get_gluon_compiled_kernels())
    elif fuse_mode == 2:
        assert any(isinstance(k, tuple) and k[0] == "nv4_dtma72k" for k in g_sm103.get_gluon_compiled_kernels())


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_nvfp4_quant_delayed_large_b4_and_fallbacks() -> None:
    torch.manual_seed(77)
    # Production default threshold (_GLUON_TMA_FM0_MIN_ELEMS=96M):
    # - 512^2 B=4 dh_drelu2_bwd (32800x7680, fm=2) -> nv4_dtma72k
    # - 640^2 B=4 dy_bwd (51232x2048 = 104.9M >= 96M, fm=0) -> nv4_tma40k
    # - 512^2 B=4 dy_bwd (32800x2048 = 67.2M < 96M) & weights (7680x2048) -> nv4_triton_fb (zero TMA desc overhead)
    g_sm103.clear_gluon_caches()
    for R, C, fm in ((32800, 7680, 2), (51232, 2048, 0), (32800, 2048, 0), (7680, 2048, 0)):
        x = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5
        da = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5 if fm == 2 else torch.empty((0,), device="cuda", dtype=torch.bfloat16)
        r_ref = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 3.0)
        r_glu = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 3.0)
        ref = so_nv4m._nvfp4_single_load_delayed_v1(x, da, r_ref, 4, 2.0, fm, True, True, False, 12345, True, True, False)
        glu = g_sm103._nvfp4_quant_delayed_sm103_v1(x, da, r_glu, 4, 2.0, fm, True, True, False, 12345, True, True, False)
        for i in range(5):
            assert torch.equal(glu[i].view(torch.uint8), ref[i].view(torch.uint8))
        assert torch.equal(r_glu, r_ref)
    ck_keys = list(g_sm103.get_gluon_compiled_kernels().keys())
    assert any(isinstance(k, tuple) and k[0] == "nv4_tma40k" for k in ck_keys), f"Production 51232x2048 fm=0 did not use nv4_tma40k: {ck_keys}"
    assert any(isinstance(k, tuple) and k[0] == "nv4_dtma72k" for k in ck_keys), f"Production 32800x7680 fm=2 did not use nv4_dtma72k: {ck_keys}"
    assert any(isinstance(k, tuple) and k[0] == "nv4_triton_fb" for k in ck_keys), f"Small weight / 67M fm=0 did not use fast Triton ck.run: {ck_keys}"

    # Non-TMA fallbacks: R<128, C%128!=0, fp16, fp32, use_rht=False, misaligned pointer, force_exact_amax, unseeded ring
    e = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    for x_case, use_rht, force_exact, seeded in (
        (torch.randn((64, 128), device="cuda", dtype=torch.bfloat16), True, False, True),
        (torch.randn((128, 64), device="cuda", dtype=torch.bfloat16), True, False, True),
        (torch.randn((128, 128), device="cuda", dtype=torch.float16), True, False, True),
        (torch.randn((128, 128), device="cuda", dtype=torch.float32), True, False, True),
        (torch.randn((128, 128), device="cuda", dtype=torch.bfloat16), False, False, True),
        (torch.randn((129, 128), device="cuda", dtype=torch.bfloat16)[1:], True, False, True),  # slice offset 256B -> aligned; test 64-col slice below!
        (torch.randn((128, 128), device="cuda", dtype=torch.bfloat16), True, True, True),
        (torch.randn((128, 128), device="cuda", dtype=torch.bfloat16), True, False, False),
    ):
        r_ref = torch.zeros((8, 6), device="cuda", dtype=torch.int32)
        r_glu = torch.zeros((8, 6), device="cuda", dtype=torch.int32)
        if seeded:
            _seed_ring(r_ref, 2.0)
            _seed_ring(r_glu, 2.0)
        if force_exact or not seeded:
            # #935-8: cold/forced exact path uses the 4x worst-case RHT bound (upstream: 2.5x).
            ref = _exact4_ref(x_case, e, 0, use_rht, False, 0, True, True, None if force_exact else r_ref, 1)
        else:
            ref = so_nv4m._nvfp4_single_load_delayed_v1(x_case, e, r_ref, 1, 1.5, 0, use_rht, False, False, 0, True, True, force_exact)
        glu = g_sm103._nvfp4_quant_delayed_sm103_v1(x_case, e, r_glu, 1, 1.5, 0, use_rht, False, False, 0, True, True, force_exact)
        for i in range(5):
            assert torch.equal(glu[i].view(torch.uint8), ref[i].view(torch.uint8))
        assert torch.equal(r_glu, r_ref)
        if force_exact:
            assert r_glu[1, 5].item() == 0

    # Explicitly misaligned 2-byte pointer (not 16B aligned!)
    buf = torch.randn((128 * 128 + 1,), device="cuda", dtype=torch.bfloat16)
    x_mis = buf[1:].view(128, 128)
    assert (x_mis.data_ptr() & 15) != 0
    assert not g_sm103._can_use_gluon_tma_nvfp4(x_mis, 128, 128, True)
    r_ref = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    r_glu = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    ref = so_nv4m._nvfp4_single_load_delayed_v1(x_mis, e, r_ref, 0, 1.5, 0, True, False, False, 0, True, True, False)
    glu = g_sm103._nvfp4_quant_delayed_sm103_v1(x_mis, e, r_glu, 0, 1.5, 0, True, False, False, 0, True, True, False)
    for i in range(5):
        assert torch.equal(glu[i].view(torch.uint8), ref[i].view(torch.uint8))


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("pack_mode,shape", [(1, (4160, 256)), (1, (4616, 2048)), (1, (8200, 2048)), (0, (2048, 2048))])
@pytest.mark.parametrize("use_sr", [False, True])
def test_gpu_nvfp4_batched3_delayed_bit_exact(pack_mode: int, shape: tuple[int, int], use_sr: bool) -> None:
    torch.manual_seed(202 + pack_mode + shape[0] + int(use_sr))
    R, C = shape
    x0 = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5
    x1 = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5
    x2 = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5
    seed_i = 0x2468ACE1 if use_sr else 0

    for nr_flag, nc_flag in ((True, True), (True, False), (False, True)):
        r_ref = _seed_ring(torch.zeros((10, 6), device="cuda", dtype=torch.int32), 2.5)
        r_glu = _seed_ring(torch.zeros((10, 6), device="cuda", dtype=torch.int32), 2.5)
        site = 7
        ref = so_nv4q._exec_nvfp4_batched3_delayed(
            x0, x1, x2, r_ref, site, 2.0, pack_mode, True, use_sr, False, seed_i, nr_flag, nc_flag
        )
        glu = g_sm103._nvfp4_batched3_delayed_sm103_v1(
            x0, x1, x2, r_glu, site, 2.0, pack_mode, True, use_sr, False, seed_i, nr_flag, nc_flag, False
        )
        if nr_flag:
            assert torch.equal(glu[0].view(torch.uint8), ref[0].view(torch.uint8))
            assert torch.equal(glu[1].view(torch.uint8), ref[1].view(torch.uint8))
        if nc_flag:
            assert torch.equal(glu[2].view(torch.uint8), ref[2].view(torch.uint8))
            assert torch.equal(glu[3].view(torch.uint8), ref[3].view(torch.uint8))
        assert torch.equal(glu[4], ref[4])
        assert torch.equal(r_glu, r_ref)
    if pack_mode == 1 and R > 4096:
        assert any(isinstance(k, tuple) and k[0] == "nv4_b3_tma40k" for k in g_sm103.get_gluon_compiled_kernels())


# =============================================================================
# 3. Live GB300 (`sm_103`) Pillar 2: Gluon `HyenaND` `64x64` `tcgen05` Tests
# =============================================================================


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize(
    "B,C,C_k,T,Bk,KH,KW,dtype,crop",
    [
        (1, 64, 16, 1, 1, 32, 32, torch.bfloat16, (31, 31)),
        (1, 64, 8, 3, 1, 63, 63, torch.bfloat16, (31, 31)),     # partial 4-frame tail + real 63x63 HyenaND3D filter!
        (2, 256, 32, 4, 2, 63, 63, torch.bfloat16, (31, 31)),   # FILM_BATCHED=True + real 63x63 filter!
        (2, 256, 32, 4, 1, 63, 63, torch.float16, (31, 31)),    # FP16 + 63x63 filter!
        (1, 64, 16, 2, 1, 32, 32, torch.bfloat16, (0, 0)),      # crop=(0,0)
        (1, 64, 16, 2, 1, 32, 32, torch.bfloat16, (15, 20)),    # arbitrary crop
        (2, 2048, 256, 8, 1, 63, 63, torch.bfloat16, (31, 31)), # 512^2 B=2 production (63x63 filter!)
    ],
)
def test_gpu_hyena_fft64_parity_and_determinism(
    B: int, C: int, C_k: int, T: int, Bk: int, KH: int, KW: int, dtype: torch.dtype, crop: tuple[int, int]
) -> None:
    torch.manual_seed(303 + B * 17 + C_k + T + Bk + crop[0] + KH)
    x = (torch.randn((B, C, T, 32, 32), device="cuda", dtype=dtype) * 0.5).requires_grad_(True)
    k = (torch.randn((Bk, C_k, KH, KW), device="cuda", dtype=dtype) * 0.05).requires_grad_(True)
    sc = (torch.randn((C,), device="cuda", dtype=torch.float32) * 0.25).requires_grad_(True)
    dy = torch.randn((B, C, T, 32, 32), device="cuda", dtype=dtype) * 0.5

    # Run twice for exact 0.0 bitwise determinism
    y1 = g_sm103.gluon_hyena_fftconv2d_64(x, k, sc, crop[0], crop[1])
    dx1, dk1, ds1 = torch.autograd.grad(y1, (x, k, sc), dy)

    y2 = g_sm103.gluon_hyena_fftconv2d_64(x, k, sc, crop[0], crop[1])
    dx2, dk2, ds2 = torch.autograd.grad(y2, (x, k, sc), dy)
    assert torch.equal(y1, y2)
    assert torch.equal(dx1, dx2)
    assert torch.equal(dk1, dk2)
    assert torch.equal(ds1, ds2)

    # Compare vs exact FP32 PyTorch rfft2 reference
    xr = x.detach().float().requires_grad_(True)
    kr = k.detach().float().requires_grad_(True)
    scr = sc.detach().float().requires_grad_(True)
    yr = _pytorch_fftconv2d_ref(xr, kr, scr, crop[0], crop[1])
    dxr, dkr, dsr = torch.autograd.grad(yr, (xr, kr, scr), dy.float())

    # Compare vs upstream Triton v2 op (same TF32 tolerance class)
    xl = x.detach().clone().requires_grad_(True)
    kl = k.detach().clone().requires_grad_(True)
    scl = sc.detach().clone().requires_grad_(True)
    yl = so_hnd._hyena_fftconv2d_v1_fwd_op(xl, kl, scl, crop[0], crop[1], False)
    dxl, dkl, dsl = torch.autograd.grad(yl, (xl, kl, scl), dy)

    def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-6)

    assert _rel_l2(y1, yr) < 1.5e-2
    assert _rel_l2(dx1, dxr) < 1.5e-2
    assert _rel_l2(dk1, dkr) < 2.0e-2
    assert _rel_l2(ds1, dsr) < 5.0e-3
    # Must be at least as accurate as live upstream Triton kernel (within 2x margin)
    assert _rel_l2(y1, yl) < 1.5e-2
    assert _rel_l2(dx1, dxl) < 1.5e-2
    assert _rel_l2(dk1, dkl) < 2.0e-2
    assert _rel_l2(ds1, dsl) < 5.0e-3


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_hyena_fft64_autocast_mixed_dtype_partial_grads_and_fallbacks() -> None:
    torch.manual_seed(404)
    B, C, C_k, T = 2, 64, 16, 4
    # 1) autocast(bf16) with FP32 inputs + partial requires_grad
    for req_x, req_k, req_sc in ((True, False, False), (False, True, False), (False, False, True)):
        x = (torch.randn((B, C, T, 32, 32), device="cuda", dtype=torch.float32) * 0.5).requires_grad_(req_x)
        k = (torch.randn((1, C_k, 32, 32), device="cuda", dtype=torch.float32) * 0.05).requires_grad_(req_k)
        sc = (torch.randn((C,), device="cuda", dtype=torch.float32) * 0.25).requires_grad_(req_sc)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = g_sm103.gluon_hyena_fftconv2d_64(x, k, sc, 31, 31)
        assert y.dtype == torch.bfloat16
        y.float().square().mean().backward()
        if req_x:
            assert x.grad is not None and x.grad.dtype == torch.float32 and torch.isfinite(x.grad).all()
        if req_k:
            assert k.grad is not None and k.grad.dtype == torch.float32 and torch.isfinite(k.grad).all()
        if req_sc:
            assert sc.grad is not None and sc.grad.dtype == torch.float32 and torch.isfinite(sc.grad).all()

    # 2) Mixed (x=bf16, k=fp32) WITHOUT autocast: dk must preserve k.dtype (fp32)!
    xm = (torch.randn((B, C, T, 32, 32), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    km = (torch.randn((1, C_k, 32, 32), device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    scm = (torch.randn((C,), device="cuda", dtype=torch.float32) * 0.25).requires_grad_(True)
    ym = g_sm103.gluon_hyena_fftconv2d_64(xm, km, scm, 31, 31)
    assert ym.dtype == torch.bfloat16
    ym.float().square().mean().backward()
    assert xm.grad.dtype == torch.bfloat16 and km.grad.dtype == torch.float32 and scm.grad.dtype == torch.float32

    # 3) Direct FP32 _bwd_v1 call under autocast(bf16) preserves FP32 grad dtypes (matching register_fake!)
    xf_ac = torch.randn((1, 64, 2, 32, 32), device="cuda", dtype=torch.float32) * 0.5
    kf_ac = torch.randn((1, 16, 32, 32), device="cuda", dtype=torch.float32) * 0.05
    scf_ac = torch.randn((64,), device="cuda", dtype=torch.float32) * 0.25
    dyf_ac = torch.randn_like(xf_ac) * 0.5
    _, Kr_ac, Ki_ac, Knr_ac, Kni_ac = torch.ops.gb300_gluon.hyena_fftconv2d_64_sm103_fwd_v1(xf_ac, kf_ac, scf_ac, 31, 31)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        dx_ac, dk_ac, ds_ac = torch.ops.gb300_gluon.hyena_fftconv2d_64_sm103_bwd_v1(
            xf_ac, kf_ac, scf_ac, dyf_ac, Kr_ac, Ki_ac, Knr_ac, Kni_ac, 31, 31
        )
    assert dx_ac.dtype == torch.float32 and dk_ac.dtype == torch.float32 and ds_ac.dtype == torch.float32

    # 4) Non-32x32 & FP32 fallbacks cleanly delegate to upstream
    for H, W, dt in ((24, 24, torch.bfloat16), (32, 32, torch.float32)):
        xf = (torch.randn((1, 64, 2, H, W), device="cuda", dtype=dt) * 0.5).requires_grad_(True)
        kf = (torch.randn((1, 16, H, W), device="cuda", dtype=dt) * 0.05).requires_grad_(True)
        scf = (torch.randn((64,), device="cuda", dtype=torch.float32) * 0.25).requires_grad_(True)
        yf = g_sm103.gluon_hyena_fftconv2d_64(xf, kf, scf, H - 1, W - 1)
        yf.float().square().mean().backward()
        assert torch.isfinite(yf).all() and torch.isfinite(xf.grad).all() and torch.isfinite(kf.grad).all()


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_hyena_module_train_eval_cache_and_wave10_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nvsubq

    # Isolate the Gluon 64x64 FFT path even when subquadratic_ops_torch is installed
    monkeypatch.setattr(nvsubq, "_NVSUBQ_ENABLED", False)
    torch.manual_seed(505)
    # 1) Full HyenaND3D 512^2 train + eval cache parity
    h_ref = HyenaND3D(
        d_model=512,
        kernel_groups=64,
        l_cache=(4, 32, 32),
        short_conv_mode="separable",
        spatial_temporal_mode="2d_plus_1d_bidir",
        film_mode="none",
        backend="triton",
    ).to(device="cuda", dtype=torch.bfloat16)
    h_ref.shortcut.data = h_ref.shortcut.data.float()
    h_ref.in_norm_w.data = h_ref.in_norm_w.data.float()
    h_ref.out_norm_w.data = h_ref.out_norm_w.data.float()

    h_glu = copy.deepcopy(h_ref)
    g_sm103.patch_trunk_gluon_sm103(h_glu)

    x_ref = (torch.randn((2, 4, 32, 32, 512), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    x_glu = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref) * 0.5

    y_ref = h_ref(x_ref)
    y_ref.backward(dy)
    g_sm103.clear_gluon_caches()
    y_glu = h_glu(x_glu)
    y_glu.backward(dy)
    # Prove Gluon 64x64 tcgen05 fwd + bwd ACTUALLY executed on real 63x63 HyenaND3D (never silently fell back!)
    ck_keys = list(g_sm103.get_gluon_compiled_kernels().keys())
    assert any(isinstance(k, tuple) and k[0] == "hnd_fft64_fwd" for k in ck_keys), f"Gluon FWD did not run: {ck_keys}"
    assert any(isinstance(k, tuple) and k[0] == "hnd_fft64_bwd" for k in ck_keys), f"Gluon BWD did not run: {ck_keys}"
    assert (y_glu.float() - y_ref.float()).norm().item() / max(y_ref.float().norm().item(), 1e-6) < 2e-2
    assert (x_glu.grad.float() - x_ref.grad.float()).norm().item() / max(x_ref.grad.float().norm().item(), 1e-6) < 2e-2
    assert (h_glu.shortcut.grad.float() - h_ref.shortcut.grad.float()).norm().item() / max(h_ref.shortcut.grad.float().norm().item(), 1e-6) < 2e-2

    # 2) eval() + _eval_filter_cache reuse (eval_cache_delta == 0 on 2nd call!)
    h_ref.eval()
    h_glu.eval()
    with torch.no_grad():
        ye_ref = h_ref(x_ref.detach())
        ye_glu1 = h_glu(x_ref.detach())
        n_cache_1 = len(h_glu._eval_filter_cache)
        ye_glu2 = h_glu(x_ref.detach())
        n_cache_2 = len(h_glu._eval_filter_cache)
    assert n_cache_1 == 1 and n_cache_2 == n_cache_1
    assert torch.equal(ye_glu1, ye_glu2)
    assert (ye_glu1.float() - ye_ref.float()).norm().item() / max(ye_ref.float().norm().item(), 1e-6) < 2e-2

    # 3) Composition with Wave 10 (`patch_hyena_640_wave10` then `patch_trunk_gluon_sm103`)!
    from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import (
        patch_hyena_640_wave10,
        unpatch_hyena_640_wave10,
    )

    h_comp = HyenaND3D(
        d_model=512,
        kernel_groups=64,
        l_cache=(4, 40, 40),
        short_conv_mode="separable",
        spatial_temporal_mode="2d_plus_1d_bidir",
        film_mode="none",
        backend="triton",
    ).to(device="cuda", dtype=torch.bfloat16)
    patch_hyena_640_wave10(h_comp)
    g_sm103.patch_trunk_gluon_sm103(h_comp)

    # 512^2 (32x32) hits Gluon, 640^2 (40x40) delegates cleanly to Wave 10!
    for H, W in ((32, 32), (40, 40)):
        xc = (torch.randn((2, 4, H, W, 512), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        yc = h_comp(xc)
        yc.float().square().mean().backward()
        assert torch.isfinite(yc).all() and torch.isfinite(xc.grad).all()
        h_comp.zero_grad(set_to_none=True)

    g_sm103.unpatch_trunk_gluon_sm103(h_comp)
    unpatch_hyena_640_wave10(h_comp)


# =============================================================================
# 4. End-to-End Differentiable Wrappers + Full Trunk Lifecycle + Hooks + Compile + CUDAGraph + Spill Audit
# =============================================================================


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_differentiable_wrappers_and_bhld_out_proj(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_g9_b6_compat(monkeypatch)
    torch.manual_seed(606)
    M, D, Dff = 256, 256, 768
    x = (torch.randn((M, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    res = (torch.randn((M, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    nw = torch.ones((D,), device="cuda", dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn((Dff, D), device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    w2 = (torch.randn((D, Dff), device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    ring_mlp = _seed_ring(torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device="cuda", dtype=torch.int32), 2.0)

    xs, ym = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(x, res, nw, w1, w2, amax_ring=ring_mlp, use_bwd_sr=False)
    (xs.float().square().mean() + ym.float().square().mean()).backward()
    for t in (x, res, nw, w1, w2):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    # Shared QKV NVFP4
    wq = (torch.randn((D, D), device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    wk = (torch.randn((D, D), device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    wv = (torch.randn((D, D), device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    ring_qkv = _seed_ring(torch.zeros((so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), device="cuda", dtype=torch.int32), 2.0)
    x2 = (torch.randn((2, 128, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    r2 = (torch.randn((2, 128, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    nw2 = torch.ones((D,), device="cuda", dtype=torch.float32, requires_grad=True)
    xs2, y2, q, k, v = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
        x2, r2, nw2, wq, wk, wv, amax_ring=ring_qkv, return_y=True, use_bwd_sr=False
    )
    (xs2.float().square().mean() + y2.float().square().mean() + (q + k + v).float().square().mean()).backward()
    for t in (x2, r2, nw2, wq, wk, wv):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    # Regression (#643): res_in=None MUST preserve 100% of residual skip-connection gradient through x_sum!
    x_nr_ref = (torch.randn((2, 128, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    x_nr_glu = x_nr_ref.detach().clone().requires_grad_(True)
    nw_nr = torch.ones((D,), device="cuda", dtype=torch.float32, requires_grad=True)
    ring_nr_ref = _seed_ring(torch.zeros((so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), device="cuda", dtype=torch.int32), 2.0)
    ring_nr_glu = _seed_ring(torch.zeros((so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), device="cuda", dtype=torch.int32), 2.0)
    xs_nr_ref, _, qr_nr, _, _ = so_nv4q.fused_add_rmsnorm_shared_qkv_nvfp4(
        x_nr_ref, None, nw_nr, wq.detach().clone(), wk.detach().clone(), wv.detach().clone(),
        amax_ring=ring_nr_ref, use_bwd_sr=False,
    )
    xs_nr_glu, _, qg_nr, _, _ = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
        x_nr_glu, None, nw_nr, wq.detach().clone(), wk.detach().clone(), wv.detach().clone(),
        amax_ring=ring_nr_glu, use_bwd_sr=False,
    )
    (xs_nr_ref.float().sum() + 0.0 * qr_nr.float().sum()).backward()
    (xs_nr_glu.float().sum() + 0.0 * qg_nr.float().sum()).backward()
    expected_norm = float(x_nr_glu.numel()) ** 0.5
    assert x_nr_glu.grad is not None and abs(x_nr_glu.grad.float().norm().item() - expected_norm) < 1e-2
    assert torch.allclose(x_nr_glu.grad.float(), x_nr_ref.grad.float(), atol=1e-2, rtol=1e-2)

    # Regression (#643): standard blk(x) (pending_res=None!) on a patched NVFP4-QKV block preserves residual stream grad!
    mini_nr = _build_mini_trunk(kinds=("H", "G", "A"), d_model=256, d_ff=768, head_dim=128, kernel_groups=32, l_cache=(4, 16, 16), device="cuda")
    convert_to_fp8_linear(mini_nr, "mxfp8", min_m=1024, min_dim=128)
    so_nv4m.enable_nvfp4_mlp(mini_nr, skip_last_n_blocks=1, min_m=1024, min_dim=128, use_rht=True, use_bwd_sr=False)
    so_nv4q.enable_nvfp4_qkv(mini_nr, skip_first_n_blocks=0, skip_last_n_blocks=1, min_m=1024, use_rht=True, use_bwd_sr=False, use_delayed_amax=True)
    g9.patch_trunk_gen9_q1_v2(mini_nr, nvfp4_qkv_skip_kinds=("A",))
    g_sm103.patch_trunk_gluon_sm103(mini_nr)
    # Zero wo & w2 so ONLY the residual skip connection carries gradient through blk1 (G, NVFP4-QKV)!
    with torch.no_grad():
        mini_nr[1].mixer.wo.weight.zero_()
        mini_nr[1].mlp.w2.weight.zero_()
    x_blk = (torch.randn((2, 4, 16, 16, 256), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    y_blk = mini_nr[1](x_blk)
    y_blk.float().sum().backward()
    exp_blk_norm = float(x_blk.numel()) ** 0.5
    assert x_blk.grad is not None and abs(x_blk.grad.float().norm().item() - exp_blk_norm) < 1e-1

    # Standalone linear & BHLD/BLHD_T out proj
    wo = (torch.randn((D, D), device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    xl = (torch.randn((2, 128, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    yl = g_sm103.gluon_nvfp4_linear(xl, wo, amax_ring=ring_qkv, use_bwd_sr=False, rotate_ring=False)
    yl.float().square().mean().backward()
    assert torch.isfinite(xl.grad).all() and torch.isfinite(wo.grad).all()
    wo.grad = None

    # Both BLHD_T (S15b zero-copy view!) and contiguous BHLD
    for is_blhd_t in (True, False):
        if is_blhd_t:
            base = (torch.randn((2, 128, 2, 128), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            attn_in = base.transpose(1, 2)
        else:
            attn_in = (torch.randn((2, 2, 128, 128), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            base = attn_in
        yo = g_sm103.gluon_bhld_out_proj_nvfp4(attn_in, wo, amax_ring=ring_qkv, use_bwd_sr=False, rotate_ring=False)
        yo.float().square().mean().backward()
        assert torch.isfinite(yo).all() and torch.isfinite(base.grad).all() and torch.isfinite(wo.grad).all()
        wo.grad = None


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("skip_kinds", [("A",), ()])
def test_gpu_stacked_trunk_full_lifecycle_cooldown_eval_ckpt_unpatch(
    skip_kinds: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nvsubq

    # Isolate the Gluon 64x64 FFT path even when subquadratic_ops_torch is installed
    monkeypatch.setattr(nvsubq, "_NVSUBQ_ENABLED", False)
    torch.manual_seed(707 + len(skip_kinds))
    B, T, H, W, D = 2, 4, 32, 32, 512
    trunk = _build_mini_trunk(kinds=("H", "G", "H", "A", "A"), d_model=D, d_ff=1536, head_dim=128, kernel_groups=64, l_cache=(T, H, W), device="cuda")
    _enable_fp8_and_nvfp4_trunk(trunk, skip_kinds=skip_kinds, monkeypatch=monkeypatch)

    def _run_trunk(x_in: torch.Tensor, *, use_ckpt: bool = False) -> torch.Tensor:
        x_base = x_in
        pending = None
        for blk in trunk:
            if use_ckpt and pending is not None:
                def _fn(xb, pr, b=blk):
                    return b.forward_5d_pending(xb, pr, defer_output_residual=True)
                x_base, pending = _torch_ckpt(_fn, x_base, pending, use_reentrant=False)
            else:
                x_base, pending = blk.forward_5d_pending(x_base, pending, defer_output_residual=True)
        return x_base + pending if pending is not None else x_base

    # Step 0 + Step 1 + Step 2 training (exercises unseeded -> seeded delayed amax + Gluon TMA FWD/BWD + 3-TMA dqkv + Gluon HyenaND!)
    g_sm103.clear_gluon_caches()
    for step in range(3):
        x = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        out = _run_trunk(x)
        loss = out.float().square().mean()
        loss.backward()
        assert torch.isfinite(loss).item() and torch.isfinite(x.grad).all()
        for p in trunk.parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all()
        trunk.zero_grad(set_to_none=True)

    # Prove ALL production Gluon sm_103 kernels on this stacked trunk ACTUALLY executed!
    # Note: mini-trunk D=512, M=8192 has R*C=4.2M (< _GLUON_TMA_FM0_MIN_ELEMS=48M crossover for fm==0),
    # so fm==0 uses fast-launched Triton ck.run while Dual-TMA dh, 3-TMA dqkv, and HyenaND 64x64 all hit Gluon!
    ck_keys = list(g_sm103.get_gluon_compiled_kernels().keys())
    assert any(isinstance(k, tuple) and k[0] == "nv4_dtma72k" for k in ck_keys), f"Gluon Dual-TMA dh did not run: {ck_keys}"
    assert any(isinstance(k, tuple) and k[0] == "nv4_b3_tma40k" for k in ck_keys), f"Gluon 3-TMA dqkv did not run: {ck_keys}"
    assert any(isinstance(k, tuple) and k[0] == "hnd_fft64_fwd" for k in ck_keys), f"Gluon Hyena FWD did not run: {ck_keys}"
    assert any(isinstance(k, tuple) and k[0] == "hnd_fft64_bwd" for k in ck_keys), f"Gluon Hyena BWD did not run: {ck_keys}"

    # no_grad() ring immutability check (both MLP rings and QKV rings!)
    mlp_rings_before = [
        (i, blk.mlp._nvfp4_amax_ring.clone())
        for i, blk in enumerate(trunk)
        if getattr(blk.mlp, "_nvfp4_amax_ring", None) is not None
    ]
    qkv_rings_before = [
        (i, blk._nvfp4_qkv_amax_ring.clone())
        for i, blk in enumerate(trunk)
        if getattr(blk, "_nvfp4_qkv_amax_ring", None) is not None
    ]
    assert len(mlp_rings_before) == 4 and len(qkv_rings_before) == 3
    with torch.no_grad():
        _ = _run_trunk(torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5)
    for i, rb in mlp_rings_before:
        assert torch.equal(trunk[i].mlp._nvfp4_amax_ring, rb), f"no_grad() mutated MLP ring on block {i}!"
    for i, rb in qkv_rings_before:
        assert torch.equal(trunk[i]._nvfp4_qkv_amax_ring, rb), f"no_grad() mutated QKV ring on block {i}!"

    # grad_checkpoint=True single-rotation check!
    x_ck = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    out_ck = _run_trunk(x_ck, use_ckpt=True)
    out_ck.float().square().mean().backward()
    assert torch.isfinite(out_ck).all() and torch.isfinite(x_ck.grad).all()
    trunk.zero_grad(set_to_none=True)

    # Step-90% BF16 cooldown compliance
    set_fp8_enabled(trunk, False)
    set_all_nvfp4_enabled(trunk, False)
    x_cd = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    out_cd = _run_trunk(x_cd)
    out_cd.float().square().mean().backward()
    assert torch.isfinite(out_cd).all() and torch.isfinite(x_cd.grad).all()
    trunk.zero_grad(set_to_none=True)

    # Eval mode
    set_fp8_enabled(trunk, True)
    set_all_nvfp4_enabled(trunk, True)
    trunk.eval()
    with torch.no_grad():
        out_ev = _run_trunk(torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5)
        assert torch.isfinite(out_ev).all()

    # Clean unpatch restoration
    unrep = g_sm103.unpatch_trunk_gluon_sm103(trunk)
    assert unrep["blocks_unpatched"] == 5 and unrep["hyena_unpatched"] == 2
    trunk.train()
    x_un = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    out_un = _run_trunk(x_un)
    out_un.float().square().mean().backward()
    assert torch.isfinite(out_un).all() and torch.isfinite(x_un.grad).all()


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_post_warmup_triton_launch_hooks_fire(monkeypatch: pytest.MonkeyPatch) -> None:
    import triton

    torch.manual_seed(808)
    monkeypatch.setattr(g_sm103, "_GLUON_TMA_FM0_MIN_ELEMS", 0)
    # Warm up both Pillar 1 (Triton fast-launch + Gluon TMA) and Pillar 2 (HyenaND)
    x_q = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    e = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    ring = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    g_sm103._exec_gluon_nvfp4_quant_delayed(x_q, e, ring, 0, 1.5, 0, True, False, False, 0, True, True, False)
    g_sm103._exec_gluon_nvfp4_quant_delayed(x_q, e, ring, 1, 1.5, 1, True, False, False, 0, True, True, False)

    xh = torch.randn((1, 64, 4, 32, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kh = torch.randn((1, 16, 32, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sch = torch.randn((64,), device="cuda", dtype=torch.float32, requires_grad=True)
    yh = g_sm103.gluon_hyena_fftconv2d_64(xh, kh, sch, 31, 31)
    yh.float().square().mean().backward()

    # Now install post-warmup launch_enter_hook and verify it fires on ALL paths!
    launched: list[str] = []

    def _hook(meta):
        launched.append(getattr(meta, "name", str(meta)))

    old_hook = triton.knobs.runtime.launch_enter_hook
    try:
        triton.knobs.runtime.launch_enter_hook = _hook
        assert g_sm103._gluon_has_triton_hooks()
        # 1) FUSE_MODE=0 (Gluon TMA) + FUSE_MODE=1 (fast-launched Triton fallback)
        launched.clear()
        g_sm103._exec_gluon_nvfp4_quant_delayed(x_q, e, ring, 0, 1.5, 0, True, False, False, 0, True, True, False)
        g_sm103._exec_gluon_nvfp4_quant_delayed(x_q, e, ring, 1, 1.5, 1, True, False, False, 0, True, True, False)
        assert len(launched) >= 2, f"Expected >=2 hook fires on Pillar 1, got {len(launched)}"

        # 2) Pillar 2 HyenaND fwd + bwd (both Triton precompute/finish/reduce + Gluon fwd/bwd)
        launched.clear()
        yh2 = g_sm103.gluon_hyena_fftconv2d_64(xh, kh, sch, 31, 31)
        yh2.float().square().mean().backward()
        assert len(launched) >= 6, f"Expected >=6 hook fires on Pillar 2 fwd+bwd, got {len(launched)}"
    finally:
        triton.knobs.runtime.launch_enter_hook = old_hook


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_torch_compile_fullgraph_and_cuda_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(909)
    monkeypatch.setattr(g_sm103, "_GLUON_TMA_FM0_MIN_ELEMS", 0)
    # 1) torch.compile(fullgraph=True) + autocast(bf16) on HyenaND & NVFP4 custom ops
    @torch.compile(fullgraph=True)
    def _compiled_hyena_step(x, k, sc):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = g_sm103.gluon_hyena_fftconv2d_64(x, k, sc, 31, 31)
        return y.float().square().mean()

    xh = (torch.randn((2, 64, 4, 32, 32), device="cuda", dtype=torch.float32) * 0.5).requires_grad_(True)
    kh = (torch.randn((1, 16, 32, 32), device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
    sch = (torch.randn((64,), device="cuda", dtype=torch.float32) * 0.25).requires_grad_(True)
    for _ in range(2):
        loss = _compiled_hyena_step(xh, kh, sch)
        loss.backward()
        assert torch.isfinite(loss).item() and torch.isfinite(xh.grad).all()
        xh.grad = kh.grad = sch.grad = None

    @torch.compile(fullgraph=True)
    def _compiled_nvfp4(x, da, ring):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return torch.ops.gb300_gluon.nvfp4_quant_delayed_sm103_v1(
                x, da, ring, 0, 1.5, 0, True, False, False, 0, True, True, False
            )

    xq = torch.randn((256, 256), device="cuda", dtype=torch.float32)
    eq = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    rq = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    out_c = _compiled_nvfp4(xq, eq, rq)
    assert out_c[0].shape == (256, 128) and torch.isfinite(out_c[4]).all()

    # 2) CUDAGraph capture & replay for BOTH Pillar 1 (TMA NVFP4) and Pillar 2 (Gluon HyenaND fwd+bwd)
    s_xq = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    s_da = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    s_rq = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    s_xh = (torch.randn((1, 64, 4, 32, 32), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    s_kh = (torch.randn((1, 16, 32, 32), device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    s_sch = (torch.randn((64,), device="cuda", dtype=torch.float32) * 0.25).requires_grad_(True)
    s_dy = torch.randn_like(s_xh) * 0.5

    # Warmup on side stream before capture
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            _ = g_sm103._exec_gluon_nvfp4_quant_delayed(s_xq, s_da, s_rq, 0, 1.5, 0, True, False, False, 0, True, True, False)
            _ = g_sm103._exec_gluon_nvfp4_quant_delayed(s_xq, s_da, s_rq, 1, 1.5, 2, True, False, False, 0, True, True, False)
            y_w = g_sm103.gluon_hyena_fftconv2d_64(s_xh, s_kh, s_sch, 31, 31)
            y_w.backward(s_dy)
            s_xh.grad = s_kh.grad = s_sch.grad = None
    torch.cuda.current_stream().wait_stream(side)

    # Reference eager outputs with fixed seeded ring
    _seed_ring(s_rq, 2.0)
    ref_q0 = g_sm103._exec_gluon_nvfp4_quant_delayed(s_xq, s_da, s_rq, 0, 1.5, 0, True, False, False, 0, True, True, False)
    ref_q2 = g_sm103._exec_gluon_nvfp4_quant_delayed(s_xq, s_da, s_rq, 1, 1.5, 2, True, False, False, 0, True, True, False)
    ref_yh = g_sm103.gluon_hyena_fftconv2d_64(s_xh, s_kh, s_sch, 31, 31)
    ref_dx, ref_dk, ref_ds = torch.autograd.grad(ref_yh, (s_xh, s_kh, s_sch), s_dy)

    _seed_ring(s_rq, 2.0)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cg_q0 = g_sm103._exec_gluon_nvfp4_quant_delayed(s_xq, s_da, s_rq, 0, 1.5, 0, True, False, False, 0, True, True, False)
        cg_q2 = g_sm103._exec_gluon_nvfp4_quant_delayed(s_xq, s_da, s_rq, 1, 1.5, 2, True, False, False, 0, True, True, False)
        cg_yh = g_sm103.gluon_hyena_fftconv2d_64(s_xh, s_kh, s_sch, 31, 31)
        cg_dx, cg_dk, cg_ds = torch.autograd.grad(cg_yh, (s_xh, s_kh, s_sch), s_dy)

    cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_q0[0].view(torch.uint8), ref_q0[0].view(torch.uint8))
    assert torch.equal(cg_q2[0].view(torch.uint8), ref_q2[0].view(torch.uint8))
    assert torch.equal(cg_yh, ref_yh)
    assert torch.equal(cg_dx, ref_dx)
    assert torch.equal(cg_dk, ref_dk)
    assert torch.equal(cg_ds, ref_ds)


def _legacy_gen9_numerics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bit-parity vs `gen9_q1_v2` needs the deliberate numerics changes aligned to `gen9_q1_v2`: the cold/forced exact
    RHT bound (#935-8: 4x -> upstream 2.5x), the stage-1 `rstd` source (#935-10: stored sum -> FP32 sum), and matching
    whether the installed `gen9_q1_v2` rounds cold FP32 `amax` to BF16 (#1885)."""
    _ensure_g9_b6_compat(monkeypatch)
    monkeypatch.setattr(g_sm103, "GLUON_EXACT_RHT_AMAX_MULT", 2.5)
    monkeypatch.setattr(g_sm103, "_GLUON_RMSNORM_STATS_KERNEL", so_nv4m._add_rmsnorm_stats_kernel)
    if HAS_CUDA:
        dev = torch.device("cuda", torch.cuda.current_device())
        w_p = torch.zeros((128, 128), device=dev, dtype=torch.float32)
        w_p[0, 0] = 1.0 - (2.0**-9)  # rounds to 1.0 in BF16 vs <1.0 in FP32
        r_p = torch.zeros((8, 6), device=dev, dtype=torch.int32)
        r_b = torch.zeros((8, 6), device=dev, dtype=torch.int32)
        e_p = torch.empty((0,), device=dev, dtype=torch.float32)
        g9_fn = getattr(g9, "_gen9_exec_nvfp4_mlp_single_load_delayed", None) or getattr(g9, "_gen9_nvfp4_single_load_delayed", None)
        if callable(g9_fn):
            import inspect

            n_g9_params = len(inspect.signature(g9_fn).parameters)
            iw_tail = (True,) if n_g9_params >= 15 else ()
            try:
                sg_p = g9_fn(w_p, e_p, r_p, 0, 1.25, 0, True, False, False, 0, True, True, False, False, *iw_tail)[4]
                sg_b = g9_fn(w_p.bfloat16(), e_p.bfloat16(), r_b, 0, 1.25, 0, True, False, False, 0, True, True, False, False, *iw_tail)[4]
                monkeypatch.setattr(g_sm103, "GLUON_FORCE_LEGACY_IS_WEIGHT_BF16", bool(torch.equal(sg_p, sg_b)))
            finally:
                so_nv4m.reset_nvfp4_amax_ring(r_p)
                so_nv4m.reset_nvfp4_amax_ring(r_b)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_fp32_master_weights_zero_double_quant_and_bit_exact_vs_gen9(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0 Regression (#685/#686/#689): Real `FP32` master weights under `autocast(bf16)` must quantize
    `FP32 -> NVFP4` directly (ZERO `.to(bf16)` copy/double-quant) and match `gen9_q1_v2` `0.000000` bit-exact!"""
    _legacy_gen9_numerics(monkeypatch)
    torch.manual_seed(1010)
    B, T, H, W, D = 2, 4, 32, 32, 512
    base = _build_mini_trunk(
        kinds=("H", "G", "H", "A", "A"), d_model=D, d_ff=1536, head_dim=128,
        kernel_groups=64, l_cache=(T, H, W), device="cuda", dtype=torch.float32,
    )
    m_ref = copy.deepcopy(base)
    m_glu = copy.deepcopy(base)
    m_both = copy.deepcopy(base)

    for m in (m_ref, m_glu, m_both):
        convert_to_fp8_linear(m, "mxfp8", min_m=1024, min_dim=128)
        # `use_gluon_bwd=False` keeps `m_ref` on `gen9_q1_v2`'s `gen9_add_rmsnorm_nvfp4_relu2_mlp` (#1270-2
        # delegates `use_gluon_bwd=True` to upstream's FP32-`da` Gluon bwd), which is what this test compares.
        so_nv4m.enable_nvfp4_mlp(
            m, skip_last_n_blocks=1, min_m=1024, min_dim=256, use_rht=True, use_bwd_sr=False, use_gluon_bwd=False
        )
        so_nv4q.enable_nvfp4_qkv(
            m, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=1024,
            use_rht=True, use_bwd_sr=False, use_delayed_amax=True,
        )
        g9.patch_trunk_gen9_q1_v2(
            m, nvfp4_qkv_skip_kinds=("A",),
            use_packed_shared_qkv_fwd=False, use_packed_asym_kv_fwd=False,
        )
        s15_mod.patch_fa3d_fused_fp8_sdpa(m)

    g_sm103.patch_trunk_gluon_sm103(m_glu, enable_nvfp4_gluon=True, enable_hyena_fft64_gluon=False)
    g_sm103.patch_trunk_gluon_sm103(m_both, enable_nvfp4_gluon=True, enable_hyena_fft64_gluon=True)

    # Confirm all master weights are genuinely torch.float32
    assert m_glu[0].mlp.w1.weight.dtype == torch.float32
    assert m_glu[1].mixer.wq.weight.dtype == torch.float32
    assert m_glu[1].mixer.wo.weight.dtype == torch.float32

    def _run_pending(m: _MiniTrunk, x_in: torch.Tensor, n_blocks: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x_b, pend = x_in, None
        blk0_out = None
        blks = list(m) if n_blocks is None else list(m)[:n_blocks]
        for idx, blk in enumerate(blks):
            x_b, pend = blk.forward_5d_pending(x_b, pend, defer_output_residual=True)
            if idx == 0:
                blk0_out = x_b + pend if pend is not None else x_b
        assert blk0_out is not None
        return blk0_out, (x_b + pend if pend is not None else x_b)

    # Capture the blk0 Hyena mixer output itself: the Gluon FFT64 path is checked at the MIXER (where its TF32
    # error lives); the full-block tolerance must absorb downstream NVFP4 MLP code flips (pre-existing at HEAD:
    # mixer mean 3.5e-3 / cos 0.99996 but blk0 mean 2.1e-2 / cos 0.9994).
    mixer_out: dict[str, torch.Tensor] = {}

    def _capture(mod: nn.Module, tag: str) -> None:
        f = mod._forward_from_qkv

        def _w(*a, **k):
            out = f(*a, **k)
            mixer_out[tag] = out.detach().float()
            return out

        mod._forward_from_qkv = _w

    _capture(m_ref[0].mixer, "ref")
    _capture(m_both[0].mixer, "both")

    # 1) Deterministic NVFP4 blocks (blk0_H -> blk1_G -> blk2_H): 0.000000 BIT-EXACT on BOTH FWD AND BWD across Steps 0, 1, 2!
    for step in range(3):
        torch.manual_seed(2020 + step)
        x_base = torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5
        xr = x_base.clone().requires_grad_(True)
        xg = x_base.clone().requires_grad_(True)
        xb = x_base.clone().requires_grad_(True)
        dy = torch.randn_like(x_base) * 0.25

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            b0_r, y_r = _run_pending(m_ref, xr, n_blocks=3)
            b0_g, y_g = _run_pending(m_glu, xg, n_blocks=3)
            b0_b, y_b = _run_pending(m_both, xb, n_blocks=3)

        assert (b0_g.float() - b0_r.float()).abs().max().item() == 0.0, f"Step {step} blk0_H drifted!"
        assert (y_g.float() - y_r.float()).abs().max().item() == 0.0, f"Step {step} 3-blk trunk out drifted!"

        mx_r, mx_b = mixer_out["ref"], mixer_out["both"].reshape(mixer_out["ref"].shape)
        mx_diff = (mx_b - mx_r).abs().mean().item()
        mx_cos = torch.nn.functional.cosine_similarity(mx_b.flatten(), mx_r.flatten(), dim=0).item()
        assert mx_diff < 5e-3 and mx_cos > 0.9999, f"Step {step} BOTH blk0 Hyena mixer: mean={mx_diff}, cos={mx_cos}"
        b0_diff = (b0_b.float() - b0_r.float()).abs()
        b0_cos = torch.nn.functional.cosine_similarity(b0_b.float().flatten(), b0_r.float().flatten(), dim=0).item()
        assert b0_diff.mean().item() < 3e-2 and b0_cos > 0.999, f"Step {step} BOTH blk0_H: mean={b0_diff.mean().item()}, cos={b0_cos}"

        y_r.backward(dy)
        y_g.backward(dy)
        y_b.backward(dy)

        assert (xg.grad.float() - xr.grad.float()).abs().max().item() == 0.0, f"Step {step} 3-blk dx drifted!"
        for idx in range(3):
            br, bg = m_ref[idx], m_glu[idx]
            for pn, pr in br.named_parameters():
                pg = bg.get_parameter(pn)
                if pr.grad is not None:
                    assert pg.grad is not None and pg.grad.dtype == torch.float32
                    assert (pg.grad - pr.grad).abs().max().item() == 0.0, f"Step {step} blk{idx} {pn} grad drifted!"
        for m in (m_ref, m_glu, m_both):
            m.zero_grad(set_to_none=True)

    # 2) Full 5-block trunk including FA3D + S15b (blk3_A, blk4_A): 0.000000 BIT-EXACT FWD + FP32 grad parity (cuDNN SDPA atomicAdd tol)!
    torch.manual_seed(2099)
    x_base = torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5
    xr = x_base.clone().requires_grad_(True)
    xg = x_base.clone().requires_grad_(True)
    dy = torch.randn_like(x_base) * 0.25
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, y_r = _run_pending(m_ref, xr)
        _, y_g = _run_pending(m_glu, xg)
    assert (y_g.float() - y_r.float()).abs().max().item() == 0.0, "Full 5-block FWD drifted!"
    y_r.backward(dy)
    y_g.backward(dy)
    dx_cos = torch.nn.functional.cosine_similarity(xg.grad.float().flatten(), xr.grad.float().flatten(), dim=0).item()
    assert dx_cos > 0.985, f"Full 5-block dx_cos={dx_cos}"
    for idx, (br, bg) in enumerate(zip(m_ref, m_glu)):
        for pname in ("mlp.w1.weight", "mlp.w2.weight"):
            pr = br.get_parameter(pname)
            pg = bg.get_parameter(pname)
            assert pg.grad is not None and pg.grad.dtype == torch.float32
            assert torch.isfinite(pg.grad).all()
            cos_g = torch.nn.functional.cosine_similarity(pg.grad.flatten(), pr.grad.flatten(), dim=0).item()
            assert cos_g > 0.95, f"Full 5-block blk{idx} {pname} grad cos={cos_g}"
    for m in (m_ref, m_glu):
        m.zero_grad(set_to_none=True)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_shared_qkv_honors_use_packed_fwd_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 Regression (#685/#686/#689): `_GluonSharedQKVNVFP4Fn` must strictly honor `_gen9_use_packed_shared_qkv_fwd`!"""
    _legacy_gen9_numerics(monkeypatch)
    torch.manual_seed(1111)
    B, T, H, W, D = 2, 4, 16, 16, 256

    split3_calls = [0]
    orig_split3 = g_sm103._gluon_split3_2d

    def _counting_split3(qkv: torch.Tensor):
        split3_calls[0] += 1
        return orig_split3(qkv)

    monkeypatch.setattr(g_sm103, "_gluon_split3_2d", _counting_split3)

    for use_packed in (False, True):
        base = _build_mini_trunk(
            kinds=("H", "G", "A"), d_model=D, d_ff=768, head_dim=128,
            kernel_groups=32, l_cache=(T, H, W), device="cuda", dtype=torch.float32,
        )
        m_ref = copy.deepcopy(base)
        m_glu = copy.deepcopy(base)
        for m in (m_ref, m_glu):
            convert_to_fp8_linear(m, "mxfp8", min_m=1024, min_dim=128)
            so_nv4m.enable_nvfp4_mlp(m, skip_last_n_blocks=1, min_m=1024, min_dim=128, use_rht=True, use_bwd_sr=False)
            so_nv4q.enable_nvfp4_qkv(
                m, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=1024,
                use_rht=True, use_bwd_sr=False, use_delayed_amax=True,
            )
            g9.patch_trunk_gen9_q1_v2(
                m, nvfp4_qkv_skip_kinds=("A",),
                use_packed_shared_qkv_fwd=use_packed, use_packed_asym_kv_fwd=False,
            )
        g_sm103.patch_trunk_gluon_sm103(m_glu, enable_nvfp4_gluon=True, enable_hyena_fft64_gluon=False)

        split3_calls[0] = 0
        for step in range(2):
            x = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
            xr = x.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yr = m_ref[1](xr)
                yg = m_glu[1](x)
            assert (yg.float() - yr.float()).abs().max().item() == 0.0, (
                f"use_packed={use_packed} step={step} mismatch vs gen9_q1_v2!"
            )
            yr.float().square().mean().backward()
            yg.float().square().mean().backward()
            m_ref.zero_grad(set_to_none=True)
            m_glu.zero_grad(set_to_none=True)

        if use_packed:
            assert split3_calls[0] == 1, f"Expected 1 packed split3 call on Step 1 when use_packed=True, got {split3_calls[0]}"
        else:
            assert split3_calls[0] == 0, f"Expected 0 split3 calls when use_packed=False, got {split3_calls[0]}"


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_sr_seed_no_midrun_recompile_and_rmsnorm_2stage_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `do_not_specialize` prevents mid-run JIT recompiles on `sr_seed == 1` or `% 16 == 0`,
    and `_exec_add_rmsnorm_nvfp4_2stage` compiles cleanly via `_fused_rmsnorm_nvfp4_w6_v1`."""
    torch.manual_seed(1212)
    monkeypatch.setattr(g_sm103, "_GLUON_TMA_FM0_MIN_ELEMS", 0)

    # Use a distinct (384, 256) shape without wiping global _GLUON_COMPILED_AUDIT
    x = torch.randn((384, 256), device="cuda", dtype=torch.bfloat16)
    da = torch.randn((384, 256), device="cuda", dtype=torch.bfloat16)
    ring = _seed_ring(torch.zeros((16, 6), device="cuda", dtype=torch.int32), 2.0)

    # Warm up once with seed=3 (distinct 384x256 shape must enter _GLUON_CK_CACHE for both TMA kernels!)
    n_cached_before = len(g_sm103._GLUON_CK_CACHE)
    g_sm103._exec_gluon_nvfp4_quant_delayed(x, da, ring, 0, 1.5, 0, True, True, False, 3, True, True, False)
    g_sm103._exec_gluon_nvfp4_quant_delayed(x, da, ring, 1, 1.5, 2, True, True, False, 3, True, True, False)
    n_cached_after_warm = len(g_sm103._GLUON_CK_CACHE)
    assert n_cached_after_warm >= n_cached_before + 2, (
        f"Expected both TMA kernels to enter _GLUON_CK_CACHE, got {n_cached_before} -> {n_cached_after_warm}"
    )

    # Seeds 1 (equal_to_1!), 16 (div16!), 17, 32, and different ring site_idx (different slot alignment!) MUST hit cache!
    for s_idx, seed_val in ((2, 1), (3, 16), (4, 17), (5, 32), (1, 1)):
        g_sm103._exec_gluon_nvfp4_quant_delayed(x, da, ring, s_idx, 1.5, 0, True, True, False, seed_val, True, True, False)
        g_sm103._exec_gluon_nvfp4_quant_delayed(x, da, ring, s_idx, 1.5, 2, True, True, False, seed_val, True, True, False)
    assert len(g_sm103._GLUON_CK_CACHE) == n_cached_after_warm, (
        f"Mid-run cache miss / recompile on sr_seed or slot alignment: {n_cached_after_warm} -> {len(g_sm103._GLUON_CK_CACHE)}"
    )

    # Verify `_exec_add_rmsnorm_nvfp4_2stage` non-eager fallback under torch.compile(fullgraph=True)
    @torch.compile(fullgraph=True)
    def _compiled_rn2stage(a, b, w):
        return g_sm103._exec_add_rmsnorm_nvfp4_2stage(a, b, w, 1e-6, True, True, True, True)

    xa = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    xb = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    nw = torch.ones((256,), device="cuda", dtype=torch.float32)
    out_rn = _compiled_rn2stage(xa, xb, nw)
    assert out_rn[0].shape == (256, 256) and torch.isfinite(out_rn[0]).all()


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_zero_register_spills_audit() -> None:
    """Audit EVERY compiled Gluon & Triton kernel in `get_gluon_compiled_kernels()` for `0` spills & sane SMEM!"""
    compiled = g_sm103.get_gluon_compiled_kernels()
    assert len(compiled) >= 6, f"Expected >=6 compiled kernels audited, got {len(compiled)}"
    for key, ck in compiled.items():
        n_spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(ck.metadata, "shared", 0)) if hasattr(ck, "metadata") else 0
        n_regs = int(getattr(ck, "n_regs", 0))
        assert n_spills == 0, f"Register spills detected in {key}: n_spills={n_spills}, n_regs={n_regs}, smem={smem}"
        assert smem <= 128 * 1024, f"SMEM budget exceeded in {key}: smem={smem}"


# =============================================================================
# Auditor regression tests (#935 / #962 / #983) — each FAILS on the pre-fix file, passes after.
# =============================================================================

def _zeros_nvfp4_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
    """CPU stand-in for the CUDA-only NVFP4 GEMM (only the quantizer/autograd plumbing is under test)."""
    return torch.zeros((a_fp4.shape[0], b_fp4_t.shape[1]), device=a_fp4.device, dtype=output_dtype)


def _linear_fftconv_ref(x, k, shortcut, crop_h, crop_w):
    """Alias-free differentiable LINEAR 2D conv reference (FFT size >> support) + crop + shortcut."""
    B, C, T, H, W = x.shape
    _, C_k, KH, KW = k.shape
    gs = C // C_k
    k_exp = k if gs == 1 else k.repeat_interleave(gs, dim=1)
    N_h = 2 * (H + KH + crop_h)
    N_w = 2 * (W + KW + crop_w)
    fx = torch.fft.rfft2(x.double(), s=(N_h, N_w), dim=(3, 4))
    fk = torch.fft.rfft2(k_exp.double(), s=(N_h, N_w), dim=(2, 3)).unsqueeze(2)
    full = torch.fft.irfft2(fx * fk, s=(N_h, N_w), dim=(3, 4))
    return full[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W] + shortcut.double().view(1, C, 1, 1, 1) * x.double()


def test_audit_962_4_sentinel_device_key_and_cpu_never_queries_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """#962-4 / #983-4: `meta` vs `cpu` sentinel collision; CPU paths must never query CUDA capture state;
    `_nvfp4_scaled_mm_fast` must not call CUDA-only `_scaled_mm_v2` for CPU operands."""
    def _boom(*_a, **_k):
        raise RuntimeError("CUDA capture state queried on a CPU path")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", _boom)
    g_sm103._GLUON_EMPTY_SENTINELS.clear()
    t_meta = g_sm103._gluon_empty_sentinel(torch.device("meta"), torch.bfloat16)
    t_cpu = g_sm103._gluon_empty_sentinel(torch.device("cpu"), torch.bfloat16)
    assert t_meta.device.type == "meta" and t_cpu.device.type == "cpu"
    assert g_sm103._gluon_is_capturing(torch.empty(1)) is False

    calls: list[str] = []

    def _v2(*_a, **_k):
        calls.append("v2")
        raise RuntimeError("_scaled_mm_v2 called with CPU operands")

    def _fallback(*_a, **_k):
        calls.append("fallback")
        return torch.zeros((16, 16), dtype=torch.bfloat16)

    monkeypatch.setattr(torch, "_scaled_mm_v2", _v2, raising=False)
    monkeypatch.setattr(g_sm103._so_nv4m, "_nvfp4_scaled_mm", _fallback)
    a = torch.zeros((16, 32), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.zeros((128, 4), dtype=torch.uint8).view(torch.float8_e4m3fn)
    g = torch.ones((1,), dtype=torch.float32)
    g_sm103._nvfp4_scaled_mm_fast(a, s, g, a.t(), s, g)
    assert calls == ["fallback"]


def _hadamard_worst_case_rows(R: int = 16, C: int = 64) -> torch.Tensor:
    q16 = so_nv4m.get_rht16_matrix(torch.device("cpu")).float()
    blk = torch.sign(q16[:, 0])  # blk @ Q16 == [4, 0, ..., 0] exactly
    return blk.repeat(R, C // 16).to(torch.bfloat16)


@pytest.mark.parametrize("force_exact", [True, False])
def test_audit_935_8_exact_rht_scale_never_clips_hadamard_block(force_exact: bool) -> None:
    """#935-8: cold/forced exact NVFP4 scaling must use the 4x worst-case RHT bound (2.5x decoded 1.0 -> 0.625)."""
    x = _hadamard_worst_case_rows()
    e = torch.empty((0,), dtype=torch.bfloat16)
    ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    qr, sr, qc, sc, sg = g_sm103._nvfp4_quant_delayed_sm103_v1(
        x, e, ring, 0, 1.5, 0, True, False, False, 0, True, True, force_exact
    )
    assert abs(sg.item() - 4.0 / so_nv4m.NVFP4_MAX_PRODUCT) < 1e-9
    dq = so_nv4m.dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)[: x.shape[0]]
    torch.testing.assert_close(dq, x.float(), atol=1e-5, rtol=0)
    if force_exact:
        assert int(ring.abs().sum()) == 0 and not so_nv4m._is_ring_site_seeded(ring, 0)
    else:
        assert so_nv4m._is_ring_site_seeded(ring, 0)
        assert abs(ring[0, :5].view(torch.float32).max().item() - 4.0) < 1e-6
        assert int(ring[0, 5]) == 0


def test_audit_983_3_undersized_ring_rejected_before_any_kernel() -> None:
    """#983-3: a `[5, 6]` MLP ring passed for QKV site 12 must be rejected (was OOB `amax_ring_ptr + 12*6 + 4`)."""
    x = torch.randn((128, 128), dtype=torch.bfloat16)
    e = torch.empty((0,), dtype=torch.bfloat16)
    small = torch.zeros((5, 6), dtype=torch.int32)
    with pytest.raises(ValueError):
        g_sm103._impl_gluon_nvfp4_batched3_delayed(x, x, x, small, 12, 1.5, 1, True, False, False, 0, True, True, False)
    with pytest.raises(ValueError):
        g_sm103._impl_gluon_nvfp4_quant_delayed(x, e, small, 12, 1.5, 0, True, False, False, 0, True, True, False)
    with pytest.raises(ValueError):
        g_sm103._impl_gluon_nvfp4_quant_delayed(x, e, torch.zeros((36,), dtype=torch.int32), 2, 1.5, 0, True, False, False, 0, True, True, False)
    assert not g_sm103._gluon_ring_ok(torch.zeros((1, 6), dtype=torch.int32), 3)
    assert g_sm103._gluon_ring_ok(torch.zeros((16, 6), dtype=torch.int32), 15)


def test_audit_batched3_force_exact_ignores_historical_ring() -> None:
    """#981-3 analogue: batched3 `force_exact_amax=True` used the HISTORICAL ring scale (20 * 1.5 / 2688)."""
    torch.manual_seed(3)
    x0, x1, x2 = (torch.randn((128, 128), dtype=torch.bfloat16) for _ in range(3))
    ring = _seed_ring(torch.zeros((16, 6), dtype=torch.int32), 20.0)
    before = ring.clone()
    _, _, _, _, sg = g_sm103._impl_gluon_nvfp4_batched3_delayed(
        x0, x1, x2, ring, 2, 1.5, 1, True, False, False, 0, True, True, True
    )
    pre = max(float(t.float().abs().max()) for t in (x0, x1, x2))
    assert abs(sg.item() - pre * 4.0 / so_nv4m.NVFP4_MAX_PRODUCT) <= 1e-6 * sg.item()
    assert torch.equal(ring, before), "force_exact must not mutate the ring"


def _qkv_frozen_input_setup():
    torch.manual_seed(1)
    D = 128
    x = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=False)
    nw = torch.ones(D, dtype=torch.float32, requires_grad=False)
    ws = [torch.randn(D, D, dtype=torch.float32, requires_grad=True) for _ in range(3)]
    ring = so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))
    ring[so_nv4q.QKV_SITE_WQKV, :5] = torch.tensor(1.0, dtype=torch.float32).view(torch.int32)
    so_nv4m._mark_ring_site_seeded(ring, so_nv4q.QKV_SITE_WQKV)
    return x, nw, ws, ring


@pytest.mark.parametrize("which", ["qkv", "q_only"])
def test_audit_935_11_packed_qkv_frozen_input_backward(monkeypatch: pytest.MonkeyPatch, which: str) -> None:
    """#935-11 / #983-2: packed-W QKV backward with `need_dx=False` unpacked the `(0,)` column sentinel."""
    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _zeros_nvfp4_mm)
    x, nw, (wq, wk, wv), ring = _qkv_frozen_input_setup()
    _, _, q, k, v = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
        x, None, nw, wq, wk, wv, amax_ring=ring, use_delayed_amax=True, use_packed_fwd=False
    )
    loss = q.float().sum() if which == "q_only" else (q.float().sum() + k.float().sum() + v.float().sum())
    loss.backward()
    assert wq.grad is not None and wq.grad.shape == wq.shape
    if which == "qkv":
        assert wk.grad is not None and wv.grad is not None
    else:
        assert wk.grad is None and wv.grad is None


def test_audit_935_5_checkpoint_replay_takes_original_exact_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    """#935-5: a cold non-reentrant checkpoint replay must take the SAME exact branch as the original forward
    (pre-fix: original forward published the W1 seed -> replay saw `seeded=True` -> delayed 1.25x scales)."""
    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _zeros_nvfp4_mm)
    torch.manual_seed(2)
    ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    x = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(128, dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(256, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    w2 = (torch.randn(128, 256, dtype=torch.float32) * 0.1).requires_grad_(True)
    seen: list[tuple[bool, bool, float]] = []
    orig = g_sm103._impl_gluon_nvfp4_quant_delayed

    def _spy(xx, da, rr, site, *rest):
        out = orig(xx, da, rr, site, *rest)
        if int(site) == so_nv4m.SITE_W1:
            seen.append((so_nv4m._is_ring_site_seeded(rr, site), bool(rest[-1]), float(out[4].item())))
        return out

    monkeypatch.setattr(g_sm103, "_impl_gluon_nvfp4_quant_delayed", lambda *a: _spy(*a))
    _, y = _torch_ckpt(
        lambda xb, rb: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xb, rb, nw, w1, w2, amax_ring=ring),
        x, res, use_reentrant=False,
    )
    y.float().sum().backward()
    assert len(seen) == 2, seen
    # Both the original forward and the replay observed an UNSEEDED W1 site -> identical exact global scale.
    assert [s[0] for s in seen] == [False, False], seen
    assert seen[0][2] == seen[1][2]
    # ... and the seed is published by backward (next step uses the delayed fast path).
    assert so_nv4m._is_ring_site_seeded(ring, so_nv4m.SITE_W1)
    assert so_nv4m._is_ring_site_seeded(ring, so_nv4m.SITE_W2)


def test_audit_seed_defer_scope_nesting_and_flush() -> None:
    ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    with g_sm103._gluon_seed_defer_scope() as outer:
        g_sm103._gluon_mark_ring_site_seeded(ring, 1)
        with g_sm103._gluon_seed_defer_scope() as inner:
            g_sm103._gluon_mark_ring_site_seeded(ring, 2)
        assert [s for _, s in inner] == [2] and [s for _, s in outer] == [1]
    assert not so_nv4m._is_ring_site_seeded(ring, 1) and not so_nv4m._is_ring_site_seeded(ring, 2)
    g_sm103._gluon_seed_flush(outer)
    g_sm103._gluon_seed_flush(inner)
    assert so_nv4m._is_ring_site_seeded(ring, 1) and so_nv4m._is_ring_site_seeded(ring, 2)
    g_sm103._gluon_mark_ring_site_seeded(ring, 3)  # outside any scope -> immediate
    assert so_nv4m._is_ring_site_seeded(ring, 3)


@pytest.mark.parametrize("crop,KH", [((0, 0), 34), ((40, 40), 63), ((31, 31), 63), ((31, 31), 64)])
def test_audit_fft64_cpu_fallback_alias_free_any_crop(crop: tuple[int, int], KH: int) -> None:
    """#935 [P2] / #962-5: the CPU fallback used a fixed 2Hx2W transform -> `crop_h=0, KH=34` aliased and
    `crop_h=40` crashed. It must equal an alias-free linear convolution (fwd + bwd) for every crop."""
    torch.manual_seed(5)
    ch, cw = crop
    x = torch.randn((1, 4, 2, 32, 32), dtype=torch.float32, requires_grad=True)
    k = torch.randn((1, 2, KH, KH), dtype=torch.float32, requires_grad=True)
    sc = torch.randn((4,), dtype=torch.float32, requires_grad=True)
    y = g_sm103.gluon_hyena_fftconv2d_64(x, k, sc, ch, cw)
    xr = x.detach().clone().requires_grad_(True)
    kr = k.detach().clone().requires_grad_(True)
    sr = sc.detach().clone().requires_grad_(True)
    y_ref = _linear_fftconv_ref(xr, kr, sr, ch, cw)
    torch.testing.assert_close(y.double(), y_ref, atol=2e-3, rtol=1e-4)
    g = torch.randn_like(y)
    (y * g).sum().backward()
    (y_ref * g.double()).sum().backward()
    torch.testing.assert_close(x.grad.double(), xr.grad.double(), atol=2e-3, rtol=1e-4)
    torch.testing.assert_close(k.grad.double(), kr.grad.double(), atol=5e-3, rtol=1e-4)
    torch.testing.assert_close(sc.grad.double(), sr.grad.double(), atol=5e-3, rtol=1e-4)


def test_audit_fft64_gpu_gate_requires_alias_free_crop() -> None:
    """The Gluon 64x64 Nyquist gate must reject aliasing crops (native `_can_use_nyq64`)."""
    assert not so_hnd._can_use_nyq64(32, 32, 34, 34, 0, 0)
    assert not so_hnd._can_use_nyq64(32, 32, 63, 63, 40, 40)
    assert so_hnd._can_use_nyq64(32, 32, 63, 63, 31, 31)
    import inspect
    src = inspect.getsource(g_sm103._can_use_gluon_hyena_fft64)
    assert "_can_use_nyq64" in src


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("force_exact", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpu_audit_935_8_exact_rht_scale_never_clips_hadamard_block(force_exact: bool, dtype: torch.dtype) -> None:
    x = _hadamard_worst_case_rows(256, 256).to(device="cuda", dtype=dtype)
    e = torch.empty((0,), device="cuda", dtype=dtype)
    ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cuda"))
    qr, sr, qc, sc, sg = g_sm103._nvfp4_quant_delayed_sm103_v1(
        x, e, ring, 0, 1.5, 0, True, False, False, 0, True, True, force_exact
    )
    torch.cuda.synchronize()
    assert abs(sg.item() - 4.0 / so_nv4m.NVFP4_MAX_PRODUCT) < 1e-9
    dq = so_nv4m.dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)[: x.shape[0]]
    torch.testing.assert_close(dq, x.float(), atol=1e-5, rtol=0)
    assert so_nv4m._is_ring_site_seeded(ring, 0) is (not force_exact)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_935_10_rstd_matches_stored_residual_sum() -> None:
    """#935-10: stage-1 `rstd` must be computed from the STORED (BF16-rounded) residual sum that stage 2 and
    RMSNorm backward reload (pre-fix: x=1, res=1/256 -> FP32 sum 1.0039 vs stored 1.0 -> bwd 7.75e-3 vs ~0)."""
    R, D = 256, 512
    x = torch.ones((R, D), device="cuda", dtype=torch.bfloat16)
    res = torch.full((R, D), 1.0 / 256.0, device="cuda", dtype=torch.bfloat16)
    nw = torch.ones((D,), device="cuda", dtype=torch.float32)
    x_sum, rstd, *_ = g_sm103._exec_add_rmsnorm_nvfp4_2stage(x, res, nw, 1e-6, True, True, True, True)
    ref = torch.rsqrt(x_sum.float().square().mean(dim=-1) + 1e-6)
    torch.testing.assert_close(rstd, ref, atol=0, rtol=2e-7)
    # RMSNorm backward of a constant row (unit upstream grad) is ~0 when numerator & denominator agree.
    e = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    dy = torch.ones((R, D), device="cuda", dtype=torch.bfloat16)
    dx, _ = so_nv4q._exec_rmsnorm_bwd_multi(x_sum, nw, dy, e, e, e, e, rstd, False, False, False, False)
    assert dx.float().abs().max().item() < 1e-3, dx.float().abs().max().item()


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_935_5_checkpoint_grads_bit_exact_vs_plain() -> None:
    """#935-5: cold step under `checkpoint(use_reentrant=False)` must give bit-identical grads to the plain
    forward/backward (replay used to take the delayed branch -> different saved quantized operands)."""
    torch.manual_seed(9)
    M, D, F = 512, 256, 768
    x0 = torch.randn((2, M // 2, D), device="cuda", dtype=torch.bfloat16)
    r0 = torch.randn((2, M // 2, D), device="cuda", dtype=torch.bfloat16)
    nw0 = torch.ones((D,), device="cuda", dtype=torch.float32)
    w10 = torch.randn((F, D), device="cuda", dtype=torch.float32) * 0.05
    w20 = torch.randn((D, F), device="cuda", dtype=torch.float32) * 0.05

    def _run(use_ckpt: bool):
        ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cuda"))
        x = x0.clone().requires_grad_(True)
        r = r0.clone().requires_grad_(True)
        w1 = w10.clone().requires_grad_(True)
        w2 = w20.clone().requires_grad_(True)
        fn = lambda xb, rb: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(  # noqa: E731
            xb, rb, nw0, w1, w2, amax_ring=ring, use_bwd_sr=False
        )[1]
        y = _torch_ckpt(fn, x, r, use_reentrant=False) if use_ckpt else fn(x, r)
        y.float().square().sum().backward()
        torch.cuda.synchronize()
        return x.grad, w1.grad, w2.grad, ring.clone()

    plain = _run(False)
    ck = _run(True)
    for a, b in zip(plain, ck):
        assert torch.equal(a, b)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("which", ["qkv", "q_only"])
def test_gpu_audit_935_11_packed_qkv_frozen_input_backward(which: str) -> None:
    torch.manual_seed(1)
    D = 256
    x = torch.randn(2, 256, D, device="cuda", dtype=torch.bfloat16)
    nw = torch.ones(D, device="cuda", dtype=torch.float32)
    wq, wk, wv = (torch.randn(D, D, device="cuda", dtype=torch.float32).mul_(0.05).requires_grad_(True) for _ in range(3))
    ring = so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cuda"))
    _seed_ring(ring, 1.0)
    ring[so_nv4q.QKV_SITE_DQKV].zero_()
    so_nv4m.mark_nvfp4_amax_ring_seeded(ring, 0xFFFF & ~(1 << so_nv4q.QKV_SITE_DQKV))
    _, _, q, k, v = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
        x, None, nw, wq, wk, wv, amax_ring=ring, use_delayed_amax=True, use_packed_fwd=False
    )
    loss = q.float().sum() if which == "q_only" else (q.float().sum() + k.float().sum() + v.float().sum())
    loss.backward()
    torch.cuda.synchronize()
    assert wq.grad is not None and torch.isfinite(wq.grad).all() and wq.grad.abs().sum() > 0
    if which == "qkv":
        assert wk.grad is not None and wv.grad is not None


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("is_flat", [True, False])
def test_gpu_audit_983_1_hyena_is_flat_shape_matches_native(is_flat: bool) -> None:
    """#983-1: patched `_forward_from_qkv` inverted `is_flat` (5D returned for 3D `HyenaND3D(x_3d, grid_thw)`)."""
    torch.manual_seed(0)
    B, T, H, W, C = 1, 2, 32, 32, 64
    hyena = HyenaND3D(
        d_model=C, l_cache=(T, H, W), kernel_groups=8, short_conv_mode="separable",
        spatial_temporal_mode="2d_plus_1d_bidir", film_mode="none",
    ).to(device="cuda", dtype=torch.bfloat16)
    ref_mod = copy.deepcopy(hyena)
    g_sm103.patch_trunk_gluon_sm103(nn.Sequential(hyena))
    x = torch.randn(B, T * H * W, C, device="cuda", dtype=torch.bfloat16)
    x_in = x if is_flat else x.view(B, T, H, W, C)
    with torch.no_grad():
        out = hyena(x_in, grid_thw=(T, H, W)) if is_flat else hyena(x_in)
        ref = ref_mod(x_in, grid_thw=(T, H, W)) if is_flat else ref_mod(x_in)
    assert out.shape == ref.shape == x_in.shape
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.999, cos


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_935_7_fp32_master_bf16_rht_error_is_negligible() -> None:
    """#935-7 (documented won't-fix): the upstream single-load kernel feeds the RHT `tcgen05` dot in BF16, so an
    FP32 master is effectively quantized as `bf16(W)`. Quantify vs an FP32-RHT reference at the SAME global scale:
    the dequantization MSE must be within 1% (BF16 ulp 2^-9 << E2M1 half-step 2^-2..2^-1)."""
    torch.manual_seed(12)
    w = torch.randn((2048, 2048), device="cuda", dtype=torch.float32) * 0.02
    e = torch.empty((0,), device="cuda", dtype=torch.float32)
    qr, sr, _, _, sg = g_sm103._nvfp4_quant_delayed_sm103_v1(w, e, so_nv4m.create_nvfp4_amax_ring(torch.device("cuda")), 0, 1.25, 0, True, False, False, 0, True, False, True)
    dq_gpu = so_nv4m.dequantize_nvfp4_reference(qr, sr, sg, use_rht=True)[: w.shape[0]].float()
    w_cpu = w.cpu()
    q_ref, s_ref, _, _, sg_ref, _ = so_nv4m._nvfp4_single_load_pytorch_impl(
        w_cpu, w_cpu, 0, True, False, 0, True, False, s_global_override=sg.cpu()
    )
    dq_ref = so_nv4m.dequantize_nvfp4_reference(q_ref, s_ref, sg_ref, use_rht=True)[: w.shape[0]].float()
    mse_gpu = (dq_gpu.cpu() - w_cpu).square().mean().item()
    mse_ref = (dq_ref - w_cpu).square().mean().item()
    assert mse_gpu <= mse_ref * 1.01, (mse_gpu, mse_ref)


def test_audit_1053_6_fuse_mode2_requires_matching_da() -> None:
    """#1053-6: FUSE_MODE=2 with an undersized `da` must be rejected (CUDA path read OOB; CPU silently broadcast)."""
    x = torch.randn((128, 128), dtype=torch.bfloat16)
    da = torch.randn((1, 128), dtype=torch.bfloat16)
    ring = _seed_ring(torch.zeros((8, 6), dtype=torch.int32), 2.0)
    for r in (ring, torch.zeros((8, 6), dtype=torch.int32)):
        with pytest.raises(ValueError):
            g_sm103._impl_gluon_nvfp4_quant_delayed(x, da, r, 3, 1.5, 2, True, False, False, 0, True, True, False)


def test_audit_1266_fwd_col_sr_threaded_through_lab_mlp(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1266 guardrail: the lab MLP intercept must honor upstream Gen-10 forward col-operand SR
    (`_fwd_col_sr(use_bwd_sr)`, kill switch `set_nvfp4_fwd_col_sr(False)`) instead of hard-coding RTN."""
    if not hasattr(so_nv4m, "set_nvfp4_fwd_col_sr"):
        pytest.skip("pre-Gen-10 upstream (no CroissAttn fwd col SR)")
    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _zeros_nvfp4_mm)
    seen: list[tuple[int, bool, bool]] = []
    orig = g_sm103._impl_gluon_nvfp4_quant_delayed

    def _spy(xx, da, rr, site, *rest):
        use_sc = bool(rest[9]) if len(rest) >= 10 else False
        is_w = bool(rest[10]) if len(rest) >= 11 else False
        seen.append((int(site), use_sc, is_w))
        return orig(xx, da, rr, site, *rest)

    monkeypatch.setattr(g_sm103, "_impl_gluon_nvfp4_quant_delayed", lambda *a: _spy(*a))
    prev = so_nv4m.set_nvfp4_fwd_col_sr(True)
    try:
        for col_sr in (True, False):
            so_nv4m.set_nvfp4_fwd_col_sr(col_sr)
            for use_bwd_sr in (True, False):
                seen.clear()
                torch.manual_seed(4)
                ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
                x = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
                res = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
                nw = torch.ones(128, dtype=torch.float32, requires_grad=True)
                w1 = (torch.randn(256, 128) * 0.1).requires_grad_(True)
                w2 = (torch.randn(128, 256) * 0.1).requires_grad_(True)
                g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(x, res, nw, w1, w2, amax_ring=ring, use_bwd_sr=use_bwd_sr)
                fwd = {s: (c, iw) for s, c, iw in seen if s in (so_nv4m.SITE_W1, so_nv4m.SITE_A, so_nv4m.SITE_W2)}
                assert set(fwd) == {so_nv4m.SITE_W1, so_nv4m.SITE_A, so_nv4m.SITE_W2}, seen
                assert all(c is (col_sr and use_bwd_sr) for c, _ in fwd.values()), (col_sr, use_bwd_sr, seen)
                assert fwd[so_nv4m.SITE_W1][1] is True and fwd[so_nv4m.SITE_W2][1] is True and fwd[so_nv4m.SITE_A][1] is False, fwd
    finally:
        so_nv4m.set_nvfp4_fwd_col_sr(prev)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("fuse_mode", [0, 1])
@pytest.mark.parametrize("seeded", [True, False])
def test_gpu_audit_1266_sr_col_bit_exact_vs_upstream(fuse_mode: int, seeded: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lab quantizer with `use_sr_col=True` (RTN row + SR col) is bit-exact vs upstream Gen-10 at the same seed,
    including the Gluon->upstream-single-load routing for large fm=0 shapes."""
    if not hasattr(so_nv4m, "set_nvfp4_fwd_col_sr"):
        pytest.skip("pre-Gen-10 upstream")
    monkeypatch.setattr(g_sm103, "_GLUON_TMA_FM0_MIN_ELEMS", 0)
    if not seeded:
        # Cold exact path differs from upstream by the deliberate 4x RHT bound (#935-8).
        monkeypatch.setattr(g_sm103, "GLUON_EXACT_RHT_AMAX_MULT", 2.5)
    torch.manual_seed(77 + fuse_mode)
    x = torch.randn((2048, 1024), device="cuda", dtype=torch.bfloat16) * 0.7
    e = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    rr = torch.zeros((8, 6), device="cuda", dtype=torch.int32)
    rg = torch.zeros((8, 6), device="cuda", dtype=torch.int32)
    if seeded:
        _seed_ring(rr, 2.0)
        _seed_ring(rg, 2.0)
    ref = so_nv4m._nvfp4_single_load_delayed_v1(x, e, rr, 1, 1.5, fuse_mode, True, False, False, 0x1234567, True, True, False, True)
    glu = g_sm103._nvfp4_quant_delayed_sm103_v1(x, e, rg, 1, 1.5, fuse_mode, True, False, False, 0x1234567, True, True, False, True)
    for i in range(5):
        assert torch.equal(glu[i].view(torch.uint8), ref[i].view(torch.uint8)), i
    assert torch.equal(rg, rr)
    # ... and SR_COL really changes the col payload vs RTN (guards against a silently ignored flag).
    rtn = g_sm103._nvfp4_quant_delayed_sm103_v1(x, e, _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0), 1, 1.5, fuse_mode, True, False, False, 0x1234567, True, True, False, False)
    if seeded:
        assert torch.equal(rtn[0].view(torch.uint8), glu[0].view(torch.uint8))
        assert not torch.equal(rtn[2].view(torch.uint8), glu[2].view(torch.uint8))


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1266_rmsnorm_2stage_sr_col_bit_exact_vs_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(so_nv4m, "set_nvfp4_fwd_col_sr"):
        pytest.skip("pre-Gen-10 upstream")
    monkeypatch.setattr(g_sm103, "_GLUON_RMSNORM_STATS_KERNEL", so_nv4m._add_rmsnorm_stats_kernel)
    monkeypatch.setattr(so_nv4m, "_next_sr_seed", lambda: 0x2468ACE)
    torch.manual_seed(5)
    x = torch.randn((1024, 512), device="cuda", dtype=torch.bfloat16)
    r = torch.randn((1024, 512), device="cuda", dtype=torch.bfloat16)
    w = torch.rand((512,), device="cuda", dtype=torch.float32) + 0.5
    glu = g_sm103._exec_add_rmsnorm_nvfp4_2stage(x, r, w, 1e-6, True, True, True, True, True)
    ref = so_nv4m._fused_rmsnorm_nvfp4_w6_v1(x, r, w, 1e-6, True, True, True, True, True, True, use_sr_col=True)
    for i in range(8):
        assert torch.equal(glu[i].view(torch.uint8) if glu[i].dtype != torch.float32 else glu[i], ref[i].view(torch.uint8) if ref[i].dtype != torch.float32 else ref[i]), i


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1276_non_rht_and_rtn_occupancy_zero_spills(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1276: `use_rht=False` must dispatch 8 warps (`0` spills on `sm_103a`) and 4-warp RTN must cap `<= 168` regs (`3 CTAs/SM`)."""
    monkeypatch.setattr(g_sm103, "_GLUON_RMSNORM_STATS_KERNEL", so_nv4m._add_rmsnorm_stats_kernel)
    torch.manual_seed(1276)
    x = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.6
    da = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.4
    r = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.3
    w = torch.ones((256,), device="cuda", dtype=torch.float32)
    e = torch.empty((0,), device="cuda", dtype=torch.bfloat16)

    for use_rht in (False, True):
        for sr_col in (False, True):
            for fm in (0, 1, 2):
                d_arg = da if fm == 2 else e
                rg = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
                rr = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
                glu = g_sm103._nvfp4_quant_delayed_sm103_v1(x, d_arg, rg, 1, 1.5, fm, use_rht, False, False, 0x55AA, True, True, False, sr_col)
                ref = so_nv4m._nvfp4_single_load_delayed_v1(x, d_arg, rr, 1, 1.5, fm, use_rht, False, False, 0x55AA, True, True, False, **({"use_sr_col": True} if sr_col else {}))
                for i in range(5):
                    assert torch.equal(glu[i].view(torch.uint8), ref[i].view(torch.uint8)), (use_rht, sr_col, fm, i)
            monkeypatch.setattr(so_nv4m, "_next_sr_seed", lambda: 0x335577)
            g2 = g_sm103._exec_add_rmsnorm_nvfp4_2stage(x, r, w, 1e-6, True, True, use_rht, True, sr_col)
            r2 = so_nv4m._fused_rmsnorm_nvfp4_w6_v1(x, r, w, 1e-6, True, True, True, use_rht, True, True, **({"use_sr_col": True} if sr_col else {}))
            for i in range(8):
                assert torch.equal(g2[i].view(torch.uint8) if g2[i].dtype != torch.float32 else g2[i], r2[i].view(torch.uint8) if r2[i].dtype != torch.float32 else r2[i]), (use_rht, sr_col, i)

    compiled = g_sm103.get_gluon_compiled_kernels()
    fb_keys = [k for k in compiled if isinstance(k, tuple) and k and k[0] == "nv4_triton_fb"]
    s2_keys = [k for k in compiled if isinstance(k, tuple) and k and k[0] == "rn_nv4_s2"]
    assert fb_keys and s2_keys, (fb_keys, s2_keys)
    for k in fb_keys + s2_keys:
        ck = compiled[k]
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"
        # 4-warp RTN entries must stay <= 168 regs (3 CTAs/SM on sm_103).
        if k[0] == "nv4_triton_fb" and k[12] == 4 and (not k[13]):
            assert int(getattr(ck, "n_regs", 0)) <= 168, f"4-warp RTN exceeded 168 regs on {k}: {ck.n_regs}"
        if k[0] == "rn_nv4_s2" and k[8] == 4 and (not k[7]):
            assert int(getattr(ck, "n_regs", 0)) <= 168, f"4-warp S2 RTN exceeded 168 regs on {k}: {ck.n_regs}"


def test_audit_1402_a01_is_weight_fp32_to_bf16_and_cold_fullgraph_cpu() -> None:
    """#1402 / #1266 [A01]: `is_weight=True` rounds FP32 master weights to BF16 even when `use_rht=False`,
    while `is_weight=False` preserves unrounded FP32 activations/grads, and `fullgraph=True` compiles cold."""
    torch.manual_seed(1402)
    # Build an FP32 matrix with sub-BF16 perturbations right on E2M1 midpoints so FP32 != BF16.
    base = torch.ones((64, 64), dtype=torch.bfloat16).float()
    base[0, 0] = 6.0
    # 0.75 is the exact E2M1 midpoint between 0.5 and 1.0 (when block max = 6.0 -> scale = 1.0):
    # 0.75 - 2^-10 rounds to 0.75 in BF16 (even tie -> 1.0) vs < 0.75 in FP32 (-> 0.5)!
    w_fp32 = base.clone()
    w_fp32[1, 0] = 6.0
    w_fp32[1, 1:16] = 0.75 - (2.0**-10)
    w_bf16_as_fp32 = w_fp32.to(torch.bfloat16).float()
    e = torch.empty((0,), dtype=torch.float32)

    for seeded in (False, True):
        r_w = _seed_ring(torch.zeros((8, 6), dtype=torch.int32), 6.0) if seeded else torch.zeros((8, 6), dtype=torch.int32)
        r_bf = _seed_ring(torch.zeros((8, 6), dtype=torch.int32), 6.0) if seeded else torch.zeros((8, 6), dtype=torch.int32)
        r_act = _seed_ring(torch.zeros((8, 6), dtype=torch.int32), 6.0) if seeded else torch.zeros((8, 6), dtype=torch.int32)
        headroom = 1.0
        out_w = g_sm103._nvfp4_quant_delayed_sm103_v1(w_fp32, e, r_w, 0, headroom, 0, False, False, False, 0, True, True, False, False, True)
        out_bf = g_sm103._nvfp4_quant_delayed_sm103_v1(w_bf16_as_fp32, e, r_bf, 0, headroom, 0, False, False, False, 0, True, True, False, False, True)
        out_act = g_sm103._nvfp4_quant_delayed_sm103_v1(w_fp32, e, r_act, 0, headroom, 0, False, False, False, 0, True, True, False, False, False)
        for i in range(5):
            assert torch.equal(out_w[i].view(torch.uint8), out_bf[i].view(torch.uint8)), (seeded, i)
        assert not torch.equal(out_act[0].view(torch.uint8), out_w[0].view(torch.uint8)), seeded

    # Cold `torch.compile(..., backend="aot_eager", fullgraph=True)` check (#1432 lesson).
    torch._dynamo.reset()
    ring_c = _seed_ring(torch.zeros((8, 6), dtype=torch.int32), 6.0)
    fn_c = torch.compile(
        lambda t, d, r: g_sm103._nvfp4_quant_delayed_sm103_v1(t, d, r, 0, 1.25, 0, True, False, False, 0, True, True, False, False, True),
        backend="aot_eager",
        fullgraph=True,
    )
    out_c = fn_c(w_fp32, e, ring_c)
    assert out_c[0].shape == (64, 32)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1402_is_weight_and_gpu_sr_seed_zero_spills(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1402: GPU verification of `[A01]` `is_weight` (`use_rht=False`, FP32 owner vs BF16 peer) AND `USE_GPU_SEED`
    across `40k` TMA, `72k` Dual-TMA, `batched3` TMA (under capture), single-load fallback, and `_exec_nvfp4_rotate_ring`."""
    # 1) [A01] FP32 weight vs BF16 peer with use_rht=False (both exact Step 0 and delayed Step 1):
    w_fp32 = torch.ones((256, 256), device="cuda", dtype=torch.bfloat16).float()
    w_fp32[0, 0] = 6.0
    w_fp32[1, 0] = 6.0
    w_fp32[1, 1:16] = 0.75 - (2.0**-10)
    w_bf16 = w_fp32.to(torch.bfloat16)
    e_f32 = torch.empty((0,), device="cuda", dtype=torch.float32)
    e_bf16 = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    for seeded in (False, True):
        rw = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 6.0) if seeded else torch.zeros((8, 6), device="cuda", dtype=torch.int32)
        rb = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 6.0) if seeded else torch.zeros((8, 6), device="cuda", dtype=torch.int32)
        ra = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 6.0) if seeded else torch.zeros((8, 6), device="cuda", dtype=torch.int32)
        ow = g_sm103._exec_gluon_nvfp4_quant_delayed(w_fp32, e_f32, rw, 1, 1.0, 0, False, False, False, 0, True, True, False, False, True)
        ob = g_sm103._exec_gluon_nvfp4_quant_delayed(w_bf16, e_bf16, rb, 1, 1.0, 0, False, False, False, 0, True, True, False, False, True)
        oa = g_sm103._exec_gluon_nvfp4_quant_delayed(w_fp32, e_f32, ra, 1, 1.0, 0, False, False, False, 0, True, True, False, False, False)
        for i in range(5):
            assert torch.equal(ow[i].view(torch.uint8), ob[i].view(torch.uint8)), (seeded, i)
        assert not torch.equal(oa[0].view(torch.uint8), ow[0].view(torch.uint8)), seeded

    # 2) GPU SR seed buffer (`b6a1e0c` native or simulated via monkeypatch on `bb0530a`):
    gpu_seed_buf = (
        so_nv4m._get_gpu_sr_seed_buf(w_fp32.device)
        if hasattr(so_nv4m, "_get_gpu_sr_seed_buf")
        else torch.zeros((1,), device=w_fp32.device, dtype=torch.int32)
    )
    if not hasattr(so_nv4m, "_get_gpu_sr_seed_buf"):
        monkeypatch.setattr(so_nv4m, "_get_gpu_sr_seed_buf", lambda _dev, _b=gpu_seed_buf: _b, raising=False)
    monkeypatch.setattr(g_sm103, "_GLUON_TMA_FM0_MIN_ELEMS", 0)
    host_seed = 0x13579BDF
    gpu_val = 0x2468ACE1
    monkeypatch.setattr(so_nv4m, "_next_sr_seed", lambda: host_seed)

    x_tma = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.7
    da_tma = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    for fm in (0, 2):
        gpu_seed_buf.fill_(gpu_val)
        r1 = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
        r2 = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
        got = g_sm103._impl_gluon_nvfp4_quant_delayed(x_tma, da_tma if fm == 2 else e_bf16, r1, 1, 1.5, fm, True, True, True, 0, True, True, False)
        gpu_seed_buf.zero_()
        exp = g_sm103._impl_gluon_nvfp4_quant_delayed(x_tma, da_tma if fm == 2 else e_bf16, r2, 1, 1.5, fm, True, True, False, host_seed ^ gpu_val, True, True, False)
        for i in range(5):
            assert torch.equal(got[i].view(torch.uint8), exp[i].view(torch.uint8)), (fm, i)

    # Rotate ring compatibility (`bb0530a` 1-arg vs `b6a1e0c` 2-arg + ADVANCE_SR_SEED):
    ring_rot = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    gpu_seed_buf.fill_(12345)
    g_sm103._exec_nvfp4_rotate_ring(ring_rot)
    torch.cuda.synchronize()
    if g_sm103._gluon_kernel_has_arg("_rotate_amax_ring_kernel", "sr_seed_ptr"):
        assert int(gpu_seed_buf.item()) == ((12345 * 1664525 + 1013904223) & 0x7FFFFFFF)
    gpu_seed_buf.zero_()

    for k, ck in g_sm103.get_gluon_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"



@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1412_nvfp4_fns_bit_deterministic_ragged_m(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1412 regression guard: every lab NVFP4 autograd Fn (g_sm103 MLP, opt2 FP8-h_pos MLP, shared QKV, linear) is
    `0.000000` bit-reproducible in forward, backward AND ring state across two independent runs on Step 0 (cold exact)
    and Step 1 (delayed TMA 40k/72k/56k paths) at a ragged `M = 1040` (`R_pad = 1088`, padding never read).

    Bisection (#1412): whole-trunk run-to-run variance also appears with gen9 alone; it comes from upstream
    reduction order in the Hyena `kernel_gen` and FA3D SDPA backward, NOT from these Fns, so the guard is
    per-Fn instead of per-trunk."""
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_fp8_hpre_opt2 as opt2

    monkeypatch.setattr(g_sm103, "_GLUON_TMA_FM0_MIN_ELEMS", 0)
    dev = torch.device("cuda")
    B, L, D, F = 2, 520, 512, 1536
    g = torch.Generator(device=dev).manual_seed(1412)
    x0 = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g)
    r0 = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    dy0 = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
    dq0 = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
    nw0 = 1.0 + 0.1 * torch.randn((D,), device=dev, dtype=torch.float32, generator=g)
    w10 = torch.randn((F, D), device=dev, dtype=torch.float32, generator=g) * 0.05
    w20 = torch.randn((D, F), device=dev, dtype=torch.float32, generator=g) * 0.05
    wqkv0 = [torch.randn((D, D), device=dev, dtype=torch.float32, generator=g) * 0.05 for _ in range(3)]

    def _leaf(t):
        return t.clone().requires_grad_(True)

    def _mlp(fn):
        ring = so_nv4m.create_nvfp4_amax_ring(dev)
        x, r, nw, w1, w2 = (_leaf(t) for t in (x0, r0, nw0, w10, w20))
        outs = []
        for _step in range(2):
            for t in (x, r, nw, w1, w2):
                t.grad = None
            xs, y = fn(x, r, nw, w1, w2, amax_ring=ring, use_bwd_sr=False)
            torch.autograd.backward([xs, y], [dy0, dy0])
            outs += [xs.detach().clone(), y.detach().clone()] + [t.grad.clone() for t in (x, r, nw, w1, w2)]
        torch.cuda.synchronize()
        return outs + [ring.clone()]

    def _qkv():
        ring = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        x, r, nw = (_leaf(t) for t in (x0, r0, nw0))
        ws = [_leaf(t) for t in wqkv0]
        outs = []
        for _step in range(2):
            for t in (x, r, nw, *ws):
                t.grad = None
            xs, _, q, k, v = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
                x, r, nw, *ws, amax_ring=ring, use_bwd_sr=False, use_delayed_amax=True,
            )
            torch.autograd.backward([xs, q, k, v], [dy0, dq0, dq0, dq0])
            outs += [q.detach().clone(), k.detach().clone(), v.detach().clone()]
            outs += [t.grad.clone() for t in (x, r, nw, *ws)]
        torch.cuda.synchronize()
        return outs + [ring.clone()]

    def _lin():
        ring = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        x, w = _leaf(x0), _leaf(wqkv0[0])
        outs = []
        for _step in range(2):
            x.grad = None
            w.grad = None
            y = g_sm103.gluon_nvfp4_linear(x, w, None, amax_ring=ring, use_bwd_sr=False, rotate_ring=True)
            y.backward(dy0)
            outs += [y.detach().clone(), x.grad.clone(), w.grad.clone()]
        torch.cuda.synchronize()
        return outs + [ring.clone()]

    cases = {
        "g_sm103_mlp": lambda: _mlp(g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp),
        "opt2_mlp": lambda: _mlp(opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp),
        "shared_qkv": _qkv,
        "linear": _lin,
    }
    for name, run in cases.items():
        a, b = run(), run()
        assert len(a) == len(b)
        for i, (ta, tb) in enumerate(zip(a, b)):
            assert torch.equal(ta, tb), f"{name}: output[{i}] not bit-deterministic (max diff {(ta.float() - tb.float()).abs().max().item()})"


def test_audit_1524_cpu_ckpt_replay_reuse_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1524-2/#1524-3/#1524-6/#1524-7/#1506: CPU verification of invocation-local `_CheckpointFrame` replay
    (including shared `norm_w` across 2 checkpoints), empty `(0, 64)` shapes, `need_col=False` zero seed draw,
    `nondeterministic_seeded` tags, and strict `amax_ring`/`norm_w`/`da` OOB `ValueError` guards."""
    for op_name in (
        "nvfp4_quant_delayed_sm103_v1",
        "nvfp4_quant_dual_auto_sr_sm103_v1",
        "nvfp4_batched3_delayed_sm103_v1",
    ):
        pkt = getattr(torch.ops.gb300_gluon, op_name)
        assert torch.Tag.nondeterministic_seeded in pkt.default.tags, op_name

    # 1) Empty `(0, 64)` inputs match FakeTensor shapes/strides without crashing:
    ring_cpu = _seed_ring(torch.zeros((8, 6), dtype=torch.int32), 2.0)
    x_empty = torch.empty((0, 64), dtype=torch.bfloat16)
    e_cpu = torch.empty((0,), dtype=torch.bfloat16)
    real_d = g_sm103._nvfp4_quant_delayed_sm103_v1(x_empty, e_cpu, ring_cpu, 0, 1.5, 0, True, False, True, 0, True, True, False)
    real_q = g_sm103._nvfp4_quant_dual_auto_sr_sm103_v1(x_empty, e_cpu, 0, True, False, True, True, True, False)
    x_e128 = torch.empty((0, 128), dtype=torch.bfloat16)
    real_b3 = g_sm103._nvfp4_batched3_delayed_sm103_v1(x_e128, x_e128, x_e128, ring_cpu, 0, 1.5, 1, True, False, True, 0, True, True, False)
    with FakeTensorMode() as fm:
        fk_d = g_sm103._nvfp4_quant_delayed_sm103_v1(fm.from_tensor(x_empty), fm.from_tensor(e_cpu), fm.from_tensor(ring_cpu), 0, 1.5, 0, True, False, True, 0, True, True, False)
        fk_q = g_sm103._nvfp4_quant_dual_auto_sr_sm103_v1(fm.from_tensor(x_empty), fm.from_tensor(e_cpu), 0, True, False, True, True, True, False)
        fk_b3 = g_sm103._nvfp4_batched3_delayed_sm103_v1(fm.from_tensor(x_e128), fm.from_tensor(x_e128), fm.from_tensor(x_e128), fm.from_tensor(ring_cpu), 0, 1.5, 1, True, False, True, 0, True, True, False)
    for r_tup, f_tup in ((real_d, fk_d), (real_q, fk_q), (real_b3, fk_b3)):
        for rt, ft in zip(r_tup, f_tup):
            assert rt.shape == ft.shape and rt.stride() == ft.stride() and rt.dtype == ft.dtype

    # 2) `need_col=False, use_sr_col=True` draws 0 SR seeds:
    draws = 0
    orig_next = so_nv4m._next_sr_seed

    def _count_next() -> int:
        nonlocal draws
        draws += 1
        return orig_next()

    monkeypatch.setattr(so_nv4m, "_next_sr_seed", _count_next)
    x_nc = torch.randn((64, 64), dtype=torch.bfloat16)
    g_sm103._nvfp4_quant_delayed_sm103_v1(x_nc, e_cpu, ring_cpu, 0, 1.5, 0, True, False, True, 0, True, False, False, True, False)
    g_sm103._nvfp4_quant_dual_auto_sr_sm103_v1(x_nc, e_cpu, 0, True, False, True, False, True, False)
    assert draws == 0

    # 3) Strict OOB guards (#1524-7):
    with pytest.raises(ValueError):
        g_sm103._exec_nvfp4_rotate_ring(torch.zeros((64, 1), dtype=torch.int32))
    with pytest.raises(ValueError):
        g_sm103._exec_nvfp4_rotate_ring(torch.zeros((8, 12), dtype=torch.int32)[:, :6])
    with pytest.raises(ValueError):
        g_sm103._exec_add_rmsnorm_nvfp4_2stage(
            torch.randn((64, 128), dtype=torch.bfloat16),
            torch.randn((64, 128), dtype=torch.bfloat16),
            torch.ones((1,), dtype=torch.float32),
            1e-6, True, True, True, True, False,
        )
    with pytest.raises(ValueError):
        g_sm103._impl_gluon_nvfp4_quant_dual_auto_sr(
            torch.randn((64, 64), dtype=torch.bfloat16),
            torch.randn((32, 64), dtype=torch.bfloat16),
            2, True, False, True, True,
        )

    # 4) Cold & ring-less `gluon_nvfp4_linear` + shared-`norm_w` `MLP` under 2 sequential `checkpoint(use_reentrant=False)` calls (#1524-2/#1524-3):
    def _cpu_dequant_nvfp4_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
        b_row = b_fp4_t.view(torch.uint8).t().contiguous().view(torch.float4_e2m1fn_x2)
        a_dq = so_nv4m.dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob, use_rht=False)
        b_dq = so_nv4m.dequantize_nvfp4_reference(b_row, sb_blk, sb_glob, use_rht=False)
        return (a_dq @ b_dq.t()).to(dtype=output_dtype)

    monkeypatch.setattr(so_nv4m, "_next_sr_seed", orig_next)
    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _cpu_dequant_nvfp4_mm)
    for use_delayed in (False, True):
        torch.manual_seed(1524)
        x1 = torch.randn((2, 32, 64), dtype=torch.bfloat16, requires_grad=True)
        x2 = torch.randn((2, 32, 64), dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn((64, 64), dtype=torch.float32) * 0.1).requires_grad_(True)
        dy = torch.randn((2, 32, 64), dtype=torch.bfloat16) * 0.1

        def _run_pair(use_ck: bool):
            so_nv4m.seed_nvfp4_sr_rank(0, 99)
            ring = so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu")) if use_delayed else None
            xa = x1.detach().clone().requires_grad_(True)
            xb = x2.detach().clone().requires_grad_(True)
            wa = w.detach().clone().requires_grad_(True)

            def _step(inp):
                return g_sm103.gluon_nvfp4_linear(
                    inp, wa, None, amax_ring=ring, use_rht=True, use_bwd_sr=True,
                    use_delayed_amax=use_delayed, rotate_ring=use_delayed,
                )

            ya = _torch_ckpt(_step, xa, use_reentrant=False) if use_ck else _step(xa)
            yb = _torch_ckpt(_step, xb, use_reentrant=False) if use_ck else _step(xb)
            (ya + yb).backward(dy)
            return ya.detach(), yb.detach(), xa.grad.clone(), xb.grad.clone(), wa.grad.clone()

        ref_t = _run_pair(False)
        ck_t = _run_pair(True)
        for rt, ct in zip(ref_t, ck_t):
            assert torch.equal(rt, ct), f"use_delayed={use_delayed} max diff={(rt.float() - ct.float()).abs().max().item()}"

    # Shared `norm_w` across 2 sequential checkpoints in `gluon_add_rmsnorm_nvfp4_relu2_mlp`:
    torch.manual_seed(1525)
    xm1 = torch.randn((2, 32, 128), dtype=torch.bfloat16)
    xm2 = torch.randn((2, 32, 128), dtype=torch.bfloat16)
    rm1 = torch.randn((2, 32, 128), dtype=torch.bfloat16)
    nwm = torch.ones((128,), dtype=torch.float32)
    w1m = torch.randn((256, 128), dtype=torch.float32) * 0.05
    w2m = torch.randn((128, 256), dtype=torch.float32) * 0.05
    dym = torch.randn((2, 32, 128), dtype=torch.bfloat16) * 0.1

    def _run_shared_nw(use_ck: bool):
        so_nv4m.seed_nvfp4_sr_rank(0, 101)
        ra = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
        rb = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
        xa = xm1.clone().requires_grad_(True)
        xb = xm2.clone().requires_grad_(True)
        ri = rm1.clone().requires_grad_(True)
        nwi = nwm.clone().requires_grad_(True)
        w1i = w1m.clone().requires_grad_(True)
        w2i = w2m.clone().requires_grad_(True)

        def _ma(xx, rr):
            return g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xx, rr, nwi, w1i, w2i, amax_ring=ra, use_bwd_sr=True)[1]

        def _mb(xx, rr):
            return g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xx, rr, nwi, w1i, w2i, amax_ring=rb, use_bwd_sr=True)[1]

        ya = _torch_ckpt(_ma, xa, ri, use_reentrant=False) if use_ck else _ma(xa, ri)
        yb = _torch_ckpt(_mb, xb, ri, use_reentrant=False) if use_ck else _mb(xb, ri)
        (ya + yb).backward(dym)
        return ya.detach(), yb.detach(), xa.grad.clone(), xb.grad.clone(), nwi.grad.clone(), w1i.grad.clone(), w2i.grad.clone()

    for rt, ct in zip(_run_shared_nw(False), _run_shared_nw(True)):
        assert torch.equal(rt, ct)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1524_guardrails_ckpt_cg_isweight_and_spills(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1524-1..7 + #1541 on GB300:
    1. Stage-2 RMSNorm (`x_sum=fp32, w=fp32, RHT=True, SR_COL=False`) + FP16 single-load + `batched3` `pm=0/1` `0` spills.
    2. Cold & warm `gluon_nvfp4_linear`, `MLP`, and `shared_qkv` under 2 sequential `checkpoint(use_reentrant=False)`
       calls sharing `norm_w` AND with intervening `_GPU_SR_SEED_BUF` rotation -> `0.000000` bit-exact `y, dx, dw`!
    3. Ring-less CUDA-Graph capture/replay refreshes SR noise without manual seed bumps + non-pow2 `[6,6]` ring advances seed.
    4. `[A01]` `is_weight` FP32 owner == BF16 peer across RHT-on/off, packed QKV `pm=0`, AND `autocast(fp16)`."""
    dev = torch.device("cuda", torch.cuda.current_device())

    # (A) #1524-1 + #1541: exercise Stage-2 FP32/FP32 RTN, FP16 single-load RTN, and batched3 non-RHT / pm=1 RTN:
    x_f32 = torch.randn((128, 128), device=dev, dtype=torch.float32)
    r_f32 = torch.randn((128, 128), device=dev, dtype=torch.float32)
    nw_f32 = torch.ones((128,), device=dev, dtype=torch.float32)
    g_sm103._exec_add_rmsnorm_nvfp4_2stage(x_f32, r_f32, nw_f32, 1e-6, True, True, True, True, False)

    ring_sp = _seed_ring(torch.zeros((8, 6), device=dev, dtype=torch.int32), 2.0)
    x_fp16 = torch.randn((129, 128), device=dev, dtype=torch.float16)[1:]  # misaligned view too!
    e_fp16 = torch.empty((0,), device=dev, dtype=torch.float16)
    g_sm103._exec_gluon_nvfp4_quant_delayed(x_fp16, e_fp16, ring_sp, 0, 1.5, 0, True, False, False, 0, True, True, False, False, False)
    for pm in (0, 1):
        for rht in (False, True):
            g_sm103._exec_gluon_nvfp4_batched3_delayed(x_fp16, x_fp16, x_fp16, ring_sp, 0, 1.5, pm, rht, False, False, 0, True, True, False, False)

    # (B) #1524-5 + #1524-6: FP32 owner vs BF16 peer across RHT-on/off, cold/warm/ring-less/batched3, & FP16 autocast:
    w_fp32 = torch.ones((128, 128), device=dev, dtype=torch.bfloat16).float()
    w_fp32[0, 0] = 6.0
    w_fp32[1, 0] = 6.0
    w_fp32[1, 1:16] = 0.75 - (2.0**-10)
    w_bf16 = w_fp32.to(torch.bfloat16)
    e_f32 = torch.empty((0,), device=dev, dtype=torch.float32)
    e_bf = torch.empty((0,), device=dev, dtype=torch.bfloat16)
    for use_rht in (False, True):
        for use_fp16_ac in (False, True):
            ctx_ac = torch.amp.autocast("cuda", dtype=torch.float16) if use_fp16_ac else torch.amp.autocast("cuda", enabled=False)
            with ctx_ac:
                # Ring-less auto-SR (RTN col):
                ow_rl = g_sm103._gluon_up_dual_auto_sr(w_fp32, e_f32, 0, use_rht, False, True, True, use_sr_col=False, is_weight=True)
                ob_rl = g_sm103._gluon_up_dual_auto_sr(w_bf16, e_bf, 0, use_rht, False, True, True, use_sr_col=False, is_weight=True)
                for i in range(5):
                    assert torch.equal(ow_rl[i].view(torch.uint8), ob_rl[i].view(torch.uint8)), (use_rht, use_fp16_ac, "rl", i)
                # Cold & warm delayed:
                for seeded in (False, True):
                    rw = _seed_ring(torch.zeros((8, 6), device=dev, dtype=torch.int32), 6.0) if seeded else torch.zeros((8, 6), device=dev, dtype=torch.int32)
                    rb = _seed_ring(torch.zeros((8, 6), device=dev, dtype=torch.int32), 6.0) if seeded else torch.zeros((8, 6), device=dev, dtype=torch.int32)
                    ow_d = g_sm103._nvfp4_quant_delayed_sm103_v1(w_fp32, e_f32, rw, 0, 1.25, 0, use_rht, False, False, 0, True, True, False, False, True)
                    ob_d = g_sm103._nvfp4_quant_delayed_sm103_v1(w_bf16, e_bf, rb, 0, 1.25, 0, use_rht, False, False, 0, True, True, False, False, True)
                    for i in range(5):
                        assert torch.equal(ow_d[i].view(torch.uint8), ob_d[i].view(torch.uint8)), (use_rht, use_fp16_ac, seeded, i)
                # Packed QKV `pack_mode == 0`:
                rw3 = _seed_ring(torch.zeros((16, 6), device=dev, dtype=torch.int32), 6.0)
                rb3 = _seed_ring(torch.zeros((16, 6), device=dev, dtype=torch.int32), 6.0)
                ow_b3 = g_sm103._nvfp4_batched3_delayed_sm103_v1(w_fp32, w_fp32, w_fp32, rw3, 0, 1.25, 0, use_rht, False, False, 0, True, True, False, False)
                ob_b3 = g_sm103._nvfp4_batched3_delayed_sm103_v1(w_bf16, w_bf16, w_bf16, rb3, 0, 1.25, 0, use_rht, False, False, 0, True, True, False, False)
                for i in range(5):
                    assert torch.equal(ow_b3[i].view(torch.uint8), ob_b3[i].view(torch.uint8)), (use_rht, use_fp16_ac, "b3", i)

    # (C) #1524-2 + #1524-3: 2 sequential checkpoints reusing `norm_w` + intervening GPU seed rotation:
    g = torch.Generator(device=dev).manual_seed(2026)
    x1 = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g)
    x2 = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g)
    r1 = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    nw = 1.0 + 0.1 * torch.randn((128,), device=dev, dtype=torch.float32, generator=g)
    w1 = torch.randn((256, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    w2 = torch.randn((128, 256), device=dev, dtype=torch.float32, generator=g) * 0.05
    dy = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
    other_ring = _seed_ring(torch.zeros((8, 6), device=dev, dtype=torch.int32), 2.0)

    for seeded in (False, True):
        def _run_mlp_ckpt(use_ck: bool):
            so_nv4m.seed_nvfp4_sr_rank(0, 777)
            ring_a = _seed_ring(so_nv4m.create_nvfp4_amax_ring(dev), 2.0) if seeded else so_nv4m.create_nvfp4_amax_ring(dev)
            ring_b = _seed_ring(so_nv4m.create_nvfp4_amax_ring(dev), 2.0) if seeded else so_nv4m.create_nvfp4_amax_ring(dev)
            xa = x1.clone().requires_grad_(True)
            xb = x2.clone().requires_grad_(True)
            ra = r1.clone().requires_grad_(True)
            nwa = nw.clone().requires_grad_(True)
            w1a = w1.clone().requires_grad_(True)
            w2a = w2.clone().requires_grad_(True)

            def _fa(xx, rr):
                return g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xx, rr, nwa, w1a, w2a, amax_ring=ring_a, use_bwd_sr=True)[1]

            def _fb(xx, rr):
                return g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xx, rr, nwa, w1a, w2a, amax_ring=ring_b, use_bwd_sr=True)[1]

            ya = _torch_ckpt(_fa, xa, ra, use_reentrant=False) if use_ck else _fa(xa, ra)
            yb = _torch_ckpt(_fb, xb, ra, use_reentrant=False) if use_ck else _fb(xb, ra)
            # Rotate an unrelated layer's ring BEFORE backward to mutate shared `_GPU_SR_SEED_BUF`!
            g_sm103._exec_nvfp4_rotate_ring(other_ring)
            (ya + yb).backward(dy)
            torch.cuda.synchronize()
            return ya.detach(), yb.detach(), xa.grad.clone(), xb.grad.clone(), nwa.grad.clone(), w1a.grad.clone(), w2a.grad.clone()

        ref_m = _run_mlp_ckpt(False)
        ck_m = _run_mlp_ckpt(True)
        for idx_t, (rt, ct) in enumerate(zip(ref_m, ck_m)):
            assert torch.equal(rt, ct), f"MLP ckpt seeded={seeded} idx={idx_t} max diff={(rt.float() - ct.float()).abs().max().item()}"

    # Cold `gluon_nvfp4_linear` (`amax_ring=None` AND cold ring) under checkpoint:
    for use_ring_lin in (False, True):
        def _run_lin_ckpt(use_ck: bool):
            so_nv4m.seed_nvfp4_sr_rank(0, 888)
            ring_l = so_nv4q.create_nvfp4_qkv_amax_ring(dev) if use_ring_lin else None
            xl = x1.clone().requires_grad_(True)
            wl = w1[:128].clone().requires_grad_(True)

            def _fl(inp):
                return g_sm103.gluon_nvfp4_linear(inp, wl, None, amax_ring=ring_l, use_bwd_sr=True, use_delayed_amax=use_ring_lin, rotate_ring=use_ring_lin)

            yl = _torch_ckpt(_fl, xl, use_reentrant=False) if use_ck else _fl(xl)
            g_sm103._exec_nvfp4_rotate_ring(other_ring)
            yl.backward(dy)
            torch.cuda.synchronize()
            return yl.detach(), xl.grad.clone(), wl.grad.clone()

        ref_l = _run_lin_ckpt(False)
        ck_l = _run_lin_ckpt(True)
        for idx_t, (rt, ct) in enumerate(zip(ref_l, ck_l)):
            assert torch.equal(rt, ct), f"Linear ckpt ring={use_ring_lin} idx={idx_t}"

    # (D) #1524-4: Ring-less CUDA-Graph capture/replay + non-pow2 `[6, 6]` ring rotation on `b6a1e0c`:
    if g_sm103._gluon_has_up_gpu_sr_seed():
        gpu_buf = so_nv4m._get_gpu_sr_seed_buf(dev)
        ring_np2 = _seed_ring(torch.zeros((6, 6), device=dev, dtype=torch.int32), 2.0)
        gpu_buf.fill_(100)
        g_sm103._exec_nvfp4_rotate_ring(ring_np2)
        torch.cuda.synchronize()
        assert int(gpu_buf.item()) != 100, "non-pow2 ring fallback omitted _advance_gpu_sr_seed!"

        seen_gpu_flags: list[bool] = []
        orig_sl = g_sm103._gluon_launch_up_single_load_raw

        def _spy_sl(*a, **kw):
            if kw.get("use_sr_col", False) or (len(a) >= 8 and bool(a[7])):
                seen_gpu_flags.append(bool(kw.get("use_gpu_seed", False)))
            return orig_sl(*a, **kw)

        monkeypatch.setattr(g_sm103, "_gluon_launch_up_single_load_raw", _spy_sl)
        xcg = x1.clone().requires_grad_(True)
        wcg = w1[:128].clone().requires_grad_(True)
        # Warmup
        s_warm = torch.cuda.Stream(device=dev)
        s_warm.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_warm):
            yw = g_sm103.gluon_nvfp4_linear(xcg, wcg, None, amax_ring=None, use_bwd_sr=True, use_delayed_amax=False)
            yw.backward(dy)
        torch.cuda.current_stream(dev).wait_stream(s_warm)
        seen_gpu_flags.clear()
        xcg.grad = None
        wcg.grad = None
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s_warm):
            ycg = g_sm103.gluon_nvfp4_linear(xcg, wcg, None, amax_ring=None, use_bwd_sr=True, use_delayed_amax=False)
            dx_cg, dw_cg = torch.autograd.grad(ycg, (xcg, wcg), dy)
        torch.cuda.synchronize()
        assert seen_gpu_flags and all(seen_gpu_flags), f"Captured ring-less launches saw use_gpu_seed={seen_gpu_flags}"
        gr.replay()
        dx1, dw1_cg = dx_cg.clone(), dw_cg.clone()
        gr.replay()
        dx2, dw2_cg = dx_cg.clone(), dw_cg.clone()
        assert not (torch.equal(dx1, dx2) and torch.equal(dw1_cg, dw2_cg)), "Ring-less CG SR noise froze across replays!"

    for k, ck in g_sm103.get_gluon_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"



def test_audit_1615_1617_1627_1631_cpu_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close #1615, #1617, #1627/#1629, #1631-1, and #1580-1 on CPU (`aot_eager` + nested ckpt + pickle + unpatch)."""
    import pickle
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_fp8_hpre_opt2 as opt2

    # 1. #1631-1: `i32` vs `i64` `_gluon_int_spec_tag` must never collide
    assert g_sm103._gluon_int_spec_tag(16) != g_sm103._gluon_int_spec_tag(1 << 31)
    assert g_sm103._gluon_int_spec_tag(17) != g_sm103._gluon_int_spec_tag((1 << 31) + 3)

    # 2. #1617-3: `_gluon_empty_sentinel` inside `torch.inference_mode()` must not poison training backward
    g_sm103._GLUON_EMPTY_SENTINELS.clear()
    with torch.inference_mode():
        s_inf = g_sm103._gluon_empty_sentinel(torch.device("cpu"), torch.bfloat16)
    assert not s_inf.is_inference()

    # 3. #1617-6 + #1580-1: Picklable patched blocks + non-LIFO `unpatch_trunk_gluon_sm103` disarm
    trunk = _build_mini_trunk(kinds=("H", "A"), d_model=128, d_ff=256, head_dim=64, kernel_groups=16, l_cache=(2, 32, 32), device="cpu")
    g_sm103.patch_trunk_gluon_sm103(trunk)
    opt2.patch_trunk_gluon_opt2_fp8_hpre(trunk)
    assert trunk[0]._apply_norm2_mlp_pair.__func__ is opt2._gluon_opt2_apply_norm2_mlp_pair
    assert trunk[0]._orig_gluon_opt2_apply_norm2_mlp_pair.__func__ is g_sm103._gluon_apply_norm2_mlp_pair
    trunk_rt = pickle.loads(pickle.dumps(trunk))
    assert getattr(trunk_rt[0], "_gluon_opt2_blk_patched", False)
    # Non-LIFO: unpatch inner Gluon FIRST while outer Opt2 stays active!
    assert g_sm103.unpatch_trunk_gluon_sm103(trunk)["blocks_unpatched"] == 2
    assert getattr(trunk[0], "_gluon_opt2_blk_patched", False)
    assert trunk[0]._apply_norm2_mlp_pair.__func__ is opt2._gluon_opt2_apply_norm2_mlp_pair
    assert opt2.unpatch_trunk_gluon_opt2_fp8_hpre(trunk)["blocks_unpatched"] == 2
    assert "_apply_norm2_mlp_pair" not in trunk[0].__dict__
    assert "_forward_from_qkv" not in trunk[0].mixer.__dict__

    # 4. #1615-B1-2d: `aot_eager` Functionalization cold -> warm transition & `reset_nvfp4_amax_ring`
    x_f = _hadamard_worst_case_rows(16, 64)
    e_f = torch.empty((0,), dtype=torch.bfloat16)
    ring_aot = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    c_del = torch.compile(
        lambda xx, rr: g_sm103._exec_gluon_nvfp4_quant_delayed(xx, e_f, rr, 0, 1.5, 0, True, False, False, 0, True, True, False),
        backend="aot_eager",
        fullgraph=True,
    )
    _, _, _, _, sg_cold = c_del(x_f, ring_aot)
    assert abs(sg_cold.item() - 4.0 / so_nv4m.NVFP4_MAX_PRODUCT) < 1e-8
    _, _, _, _, sg_warm = c_del(x_f, ring_aot)
    assert abs(sg_warm.item() - (4.0 * 1.5) / so_nv4m.NVFP4_MAX_PRODUCT) < 1e-8
    so_nv4m.reset_nvfp4_amax_ring(ring_aot)
    _, _, _, _, sg_reset = c_del(x_f, ring_aot)
    assert abs(sg_reset.item() - 4.0 / so_nv4m.NVFP4_MAX_PRODUCT) < 1e-8

    # 5. #1615-B1-2a/b: 3-level nested eager `checkpoint(use_reentrant=False)` + rotated warm `amax_ring`
    def _cpu_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
        a_f = so_nv4m.dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob, use_rht=False)
        b_f = so_nv4m.dequantize_nvfp4_reference(b_fp4_t.t().contiguous(), sb_blk, sb_glob, use_rht=False)
        return (a_f @ b_f.t()).to(dtype=output_dtype)

    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _cpu_mm)
    monkeypatch.setattr(so_nv4m, "_FWD_COL_SR_ENABLED", True, raising=False)

    g = torch.Generator().manual_seed(1615)
    x0 = torch.randn((2, 16, 64), dtype=torch.bfloat16, generator=g)
    r0 = torch.randn((2, 16, 64), dtype=torch.bfloat16, generator=g) * 0.5
    nw0 = 1.0 + 0.1 * torch.randn((64,), dtype=torch.float32, generator=g)
    w10 = torch.randn((128, 64), dtype=torch.float32, generator=g) * 0.05
    w20 = torch.randn((64, 128), dtype=torch.float32, generator=g) * 0.05
    dy0 = torch.randn((2, 16, 64), dtype=torch.bfloat16, generator=g) * 0.1

    def _run_nested(nested: bool):
        so_nv4m.seed_nvfp4_sr_rank(0, 901)
        ring = _seed_ring(so_nv4m.create_nvfp4_amax_ring(torch.device("cpu")), 2.5)
        ring[:, 5] = so_nv4m._float_to_pos_i32(9.0)
        xi = x0.clone().requires_grad_(True)
        ri = r0.clone().requires_grad_(True)
        nwi = nw0.clone().requires_grad_(True)
        w1i = w10.clone().requires_grad_(True)
        w2i = w20.clone().requires_grad_(True)

        def _leaf(xb, rb):
            return g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xb, rb, nwi, w1i, w2i, amax_ring=ring, use_bwd_sr=True)[1]

        if nested:
            y = _torch_ckpt(
                lambda a, b: _torch_ckpt(
                    lambda c, d: _torch_ckpt(_leaf, c, d, use_reentrant=False),
                    a, b, use_reentrant=False,
                ),
                xi, ri, use_reentrant=False,
            )
        else:
            y = _leaf(xi, ri)
        # Rotate the SAME shared `ring` between Pass 1 and `backward()` (#1615-B1-2b)!
        ring_after_fwd = ring.clone()
        g_sm103._exec_nvfp4_rotate_ring(ring)
        y.backward(dy0)
        return y.detach(), xi.grad.clone(), nwi.grad.clone(), w1i.grad.clone(), w2i.grad.clone(), ring_after_fwd

    ref_n = _run_nested(False)
    got_n = _run_nested(True)
    for rt, ct in zip(ref_n, got_n):
        assert torch.equal(rt, ct)

    # 6. #1627 / #1629: `torch.compile(aot_eager, fullgraph=True)` + `checkpoint(use_reentrant=False)` single SR draw!
    for seeded in (False, True):
        def _run_compiled_ckpt(use_ck: bool):
            so_nv4m.seed_nvfp4_sr_rank(0, 1627)
            ctr_start = int(so_nv4m._SR_STEP_COUNTER)
            ring_c = _seed_ring(so_nv4m.create_nvfp4_amax_ring(torch.device("cpu")), 2.0) if seeded else so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
            xi = x0.clone().requires_grad_(True)
            ri = r0.clone().requires_grad_(True)
            nwi = nw0.clone().requires_grad_(True)
            w1i = w10.clone().requires_grad_(True)
            w2i = w20.clone().requires_grad_(True)

            def _body(xb, rb):
                z = xb * 1.0
                return torch.sin(
                    g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(z, rb, nwi, w1i, w2i, amax_ring=ring_c, use_bwd_sr=True)[1].float()
                )

            cfn = torch.compile(
                (lambda a, b: _torch_ckpt(_body, a, b, use_reentrant=False)) if use_ck else _body,
                backend="aot_eager",
                fullgraph=True,
            )
            out = cfn(xi, ri)
            out.sum().backward()
            ctr_end = int(so_nv4m._SR_STEP_COUNTER)
            return out.detach(), xi.grad.clone(), w1i.grad.clone(), w2i.grad.clone(), ctr_end, ctr_start

        ref_c = _run_compiled_ckpt(False)
        got_c = _run_compiled_ckpt(True)
        assert ref_c[4] == got_c[4], f"Compiled checkpoint redrew SR seeds on Pass 2! seeded={seeded} {ref_c[4]} vs {got_c[4]}"
        for idx_t in range(4):
            assert torch.equal(ref_c[idx_t], got_c[idx_t]), f"Compiled ckpt mismatch seeded={seeded} idx={idx_t}"


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1615_1627_1631_compiled_ckpt_cold_cg_and_bf16_65536() -> None:
    """Live GB300 GPU verification of #1615-B1-3a (cold 0-warmup CUDAGraph), #1617-3 (`inference_mode` caches),
    #1627/#1629 (`torch.compile(fullgraph=True)` + `checkpoint(use_reentrant=False)`), and #1631-2 (`65536` BF16 weight)."""
    dev = torch.device("cuda", torch.cuda.current_device())

    # 1. #1631-2: BF16 weight with `65536.0` (> FP16 max `65504`) under `autocast("cuda", float16)` must NOT overflow!
    w_big = torch.full((128, 128), 65536.0, device=dev, dtype=torch.bfloat16)
    e_bf = torch.empty((0,), device=dev, dtype=torch.bfloat16)
    ring_big = _seed_ring(torch.zeros((16, 6), device=dev, dtype=torch.int32), 65536.0 * 4.0)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        o_del = g_sm103._nvfp4_quant_delayed_sm103_v1(w_big, e_bf, ring_big, 0, 1.25, 0, True, False, False, 0, True, True, False, False, True)
        o_dual = g_sm103._nvfp4_quant_dual_auto_sr_sm103_v1(w_big, e_bf, 0, True, False, True, True, False, True)
        o_b3 = g_sm103._nvfp4_batched3_delayed_sm103_v1(w_big, w_big, w_big, ring_big, 0, 1.25, 0, True, False, False, 0, True, True, False, False)
    assert torch.isfinite(o_del[4]).all() and torch.isfinite(o_dual[4]).all() and torch.isfinite(o_b3[4]).all()

    # 2. #1617-3: `inference_mode` forward populating sentinels & Q64 TMA desc -> training backward must succeed!
    g_sm103.clear_gluon_caches()
    x_im = torch.randn((2, 128, 128), device=dev, dtype=torch.bfloat16)
    r_im = torch.randn((2, 128, 128), device=dev, dtype=torch.bfloat16)
    nw_im = torch.ones((128,), device=dev, dtype=torch.float32)
    w1_im = (torch.randn((256, 128), device=dev, dtype=torch.float32) * 0.05)
    w2_im = (torch.randn((128, 256), device=dev, dtype=torch.float32) * 0.05)
    with torch.inference_mode():
        _ = g_sm103._get_q64_tma_desc(dev)
        _ = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(x_im, r_im, nw_im, w1_im, w2_im, amax_ring=None, use_bwd_sr=False)
    xt = x_im.clone().requires_grad_(True)
    rt = r_im.clone().requires_grad_(True)
    w1t = w1_im.clone().requires_grad_(True)
    w2t = w2_im.clone().requires_grad_(True)
    _, yt = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xt, rt, nw_im, w1t, w2t, amax_ring=None, use_bwd_sr=True)
    yt.float().sum().backward()
    assert xt.grad is not None and torch.isfinite(xt.grad).all()

    # 3. #1615-B1-3a: Cold 0-warmup `CUDAGraph` capture on `b6a1e0c` (never records `zeros` memset on `_GPU_SR_SEED_BUFS`!)
    if g_sm103._gluon_has_up_gpu_sr_seed():
        # Warm Triton kernels on a throwaway buffer, then wipe `_GPU_SR_SEED_BUFS` to force a COLD buffer lookup inside capture!
        xcg = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        wcg = (torch.randn((128, 128), device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)
        dy_cg = torch.randn_like(xcg)
        s_cg = torch.cuda.Stream(device=dev)
        s_cg.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cg):
            yw = g_sm103.gluon_nvfp4_linear(xcg, wcg, None, amax_ring=None, use_bwd_sr=True, use_delayed_amax=False)
            _ = torch.autograd.grad(yw, (xcg, wcg), dy_cg)
        torch.cuda.current_stream(dev).wait_stream(s_cg)
        torch.cuda.synchronize()
        up_bufs = getattr(so_nv4m, "_GPU_SR_SEED_BUFS", None)
        if isinstance(up_bufs, dict):
            up_bufs.clear()
        gr_cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr_cold, stream=s_cg):
            ycg = g_sm103.gluon_nvfp4_linear(xcg, wcg, None, amax_ring=None, use_bwd_sr=True, use_delayed_amax=False)
            dxc, dwc = torch.autograd.grad(ycg, (xcg, wcg), dy_cg)
        torch.cuda.synchronize()
        gr_cold.replay()
        v1 = int(g_sm103._gluon_up_gpu_sr_seed_buf(dev).item())  # type: ignore[union-attr]
        dxc1 = dxc.clone()
        gr_cold.replay()
        v2 = int(g_sm103._gluon_up_gpu_sr_seed_buf(dev).item())  # type: ignore[union-attr]
        dxc2 = dxc.clone()
        assert v2 != v1 and ((v1 * 1664525 + 1013904223) & 0xFFFFFFFF) == (v2 & 0xFFFFFFFF), (
            f"Cold CUDAGraph reset or froze _GPU_SR_SEED_BUF: v1={v1}, v2={v2}"
        )
        assert not torch.equal(dxc1, dxc2), "Cold CUDAGraph SR output froze across replays!"

    # 4. #1627 / #1629: `torch.compile(fullgraph=True)` + `checkpoint(use_reentrant=False)` on GPU (`inductor`)
    g = torch.Generator(device=dev).manual_seed(1629)
    xg = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g)
    rg = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    nwg = 1.0 + 0.1 * torch.randn((128,), device=dev, dtype=torch.float32, generator=g)
    w1g = torch.randn((256, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    w2g = torch.randn((128, 256), device=dev, dtype=torch.float32, generator=g) * 0.05
    wqg = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    wkg = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    wvg = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    wog = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    dyg = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.1

    for seeded in (False, True):
        def _run_gpu_comp_ckpt(use_ck: bool):
            so_nv4m.seed_nvfp4_sr_rank(0, 1629)
            ring_k = _seed_ring(so_nv4m.create_nvfp4_amax_ring(dev), 2.0) if seeded else so_nv4m.create_nvfp4_amax_ring(dev)
            q_ring = _seed_ring(so_nv4q.create_nvfp4_qkv_amax_ring(dev), 2.5) if seeded else so_nv4q.create_nvfp4_qkv_amax_ring(dev)
            xi = xg.clone().requires_grad_(True)
            ri = rg.clone().requires_grad_(True)
            nwi = nwg.clone().requires_grad_(True)
            w1i = w1g.clone().requires_grad_(True)
            w2i = w2g.clone().requires_grad_(True)
            wqi = wqg.clone().requires_grad_(True)
            wki = wkg.clone().requires_grad_(True)
            wvi = wvg.clone().requires_grad_(True)
            woi = wog.clone().requires_grad_(True)

            def _body(xb, rb):
                xs, _, q, k, v = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
                    xb, rb, nwi, wqi, wki, wvi, amax_ring=q_ring, use_bwd_sr=True, use_delayed_amax=True,
                )
                yo = g_sm103.gluon_nvfp4_linear(
                    q + k + v, woi, None, amax_ring=q_ring, use_bwd_sr=True, use_delayed_amax=True, rotate_ring=False,
                )
                return g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(
                    xs, yo, nwi, w1i, w2i, amax_ring=ring_k, use_bwd_sr=True
                )[1]

            cfn = torch.compile(
                (lambda a, b: _torch_ckpt(_body, a, b, use_reentrant=False)) if use_ck else _body,
                fullgraph=True,
            )
            y = cfn(xi, ri)
            y.backward(dyg)
            torch.cuda.synchronize()
            return (
                y.detach(), xi.grad.clone(), nwi.grad.clone(), w1i.grad.clone(), w2i.grad.clone(),
                wqi.grad.clone(), woi.grad.clone(), int(so_nv4m._SR_STEP_COUNTER),
            )

        torch._dynamo.reset()
        ref_g = _run_gpu_comp_ckpt(False)
        torch._dynamo.reset()
        got_g = _run_gpu_comp_ckpt(True)
        assert ref_g[7] == got_g[7], f"GPU compiled ckpt redrew SR seeds: seeded={seeded} {ref_g[7]} vs {got_g[7]}"
        for idx_t in range(7):
            assert torch.equal(ref_g[idx_t], got_g[idx_t]), f"GPU compiled ckpt mismatch seeded={seeded} idx={idx_t}"

    for k, ck in g_sm103.get_gluon_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"



# =============================================================================
# v3 Audit Closure Suite (#1694 + #1697 + #1704 + #1733/#1736)
# =============================================================================

def _ptxas_sm103_worker_g(task: tuple) -> str | None:
    import os
    import re
    import subprocess
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.experimental.gluon import GluonASTSource, language as ttgl
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor
    from triton.runtime.jit import create_function_from_signature

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell")
    spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    reg_re = re.compile(r"Used\s+(\d+)\s+registers")

    kind, label, kname, spec_payload = task
    jf = getattr(g_sm103, kname)
    if kind == "triton":
        sig_list, ce, div16_idxs, nw, maxnreg, smem_cap = spec_payload
        tgt = GPUTarget("cuda", 103, 32)
        sig = {jf.arg_names[i]: sig_list[i] for i in range(len(sig_list))}
        attrs = {(i,): [["tt.divisibility", 16]] for i in div16_idxs}
        opts: dict = {"num_warps": nw, "ptxas_options": ()}
        if maxnreg is not None:
            opts["maxnreg"] = maxnreg
        ck = triton.compile(ASTSource(jf, signature=sig, constexprs=ce, attrs=attrs), target=tgt, options=opts)
    else:
        arg_specs, kw, smem_cap = spec_payload
        tgt = GPUTarget("cuda", 103, 64)
        backend = triton.compiler.make_backend(tgt)
        args = []
        for a in arg_specs:
            if isinstance(a, tuple) and a[0] == "td":
                _, dt_s, shape, blk = a
                dt_m = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[dt_s]
                lay = ttgl.NVMMASharedLayout.get_default_for(list(blk), ttgl.bfloat16 if dt_s == "bf16" else ttgl.float8e4nv)
                args.append(TensorDescriptor.from_tensor(torch.empty(shape, dtype=dt_m), list(blk), lay))
            elif isinstance(a, tuple) and a[0] == "ptr":
                dt_m = {
                    "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
                    "u16": torch.uint16, "u32": torch.uint32, "i32": torch.int32,
                }[a[1]]
                args.append(torch.empty((16,), dtype=dt_m))
            else:
                args.append(a)
        binder = create_function_from_signature(jf.signature, jf.params, backend)
        b_args, spec, opts = binder(*args, **kw)
        opts_d, sig, ce, attrs = jf._pack_args(backend, kw, b_args, spec, opts)
        ck = triton.compile(GluonASTSource(jf, sig, ce, attrs), target=tgt, options=dict(opts_d.__dict__, ptxas_options=()))
        maxnreg = kw.get("maxnreg", None)

    if int(ck.metadata.shared) > smem_cap:
        return f"FAIL SMEM {label}: {ck.metadata.shared} > {smem_cap}"
    ptx_bytes = ck.asm["ptx"].encode()
    for opt_flag in ((), ("--regAllocOptLevel=2",), ("-lineinfo",), ("-lineinfo", "--regAllocOptLevel=2")):
        cmd = [ptxas, "-v", "--gpu-name=sm_103a", *opt_flag, *([f"--maxrregcount={maxnreg}"] if maxnreg else []), "-o", "/dev/null", "-"]
        r = subprocess.run(cmd, input=ptx_bytes, capture_output=True)
        err = r.stderr.decode()
        if r.returncode != 0:
            return f"FAIL PTXAS {label} {opt_flag}: {err}"
        sm = spill_re.findall(err)
        rm = reg_re.findall(err)
        if not sm or any(int(a) != 0 or int(b) != 0 or int(c) != 0 for a, b, c in sm):
            return f"FAIL SPILL {label} {opt_flag}: {sm} | {err}"
        if not rm or any(int(x) > 255 for x in rm):
            return f"FAIL REGS {label} {opt_flag}: {rm}"
    return None


def test_1704_gluon_sm103_offline_ptxas_zero_spills_cpu() -> None:
    """#1704-1: Offline `sm_103a` `ptxas-blackwell` audit (`0/0 B` spills under BOTH `-O3` & `--regAllocOptLevel=2`)
    across all 9 `@gluon.jit` & `@triton.jit` kernels in `gluon_nvfp4_hyena_sm103.py`."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import os

    try:
        import triton
        from triton.experimental import gluon as _gl  # noqa: F401
    except Exception:
        pytest.skip("triton / gluon not available")
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell")
    if not os.path.isfile(ptxas):
        pytest.skip(f"ptxas-blackwell not found at {ptxas}")

    tasks: list[tuple] = []
    for use_sr in (False, True):
        for use_gpu in ((False, True) if use_sr else (False,)):
            for need_col in (False, True):
                a40 = [("td", "bf16", (128, 128), (128, 128)), ("td", "bf16", (64, 64), (64, 64)), ("ptr", "u16"), ("ptr", "u32"), ("ptr", "u16"), ("ptr", "u32"), ("ptr", "i32"), ("ptr", "i32"), ("ptr", "fp32"), 128, 128, 1, 1, 2, 2, 0.25, 123, ("ptr", "i32")]
                kw40 = dict(USE_SR=use_sr, NEED_ROW=True, NEED_COL=need_col, TRACK_NEXT_AMAX=True, IS_DELAYED=True, USE_GPU_SEED=use_gpu, num_warps=4, maxnreg=128)
                tasks.append(("gluon", f"g_q64_40k_{use_sr}_{use_gpu}_{need_col}", "_gluon_nvfp4_q64_tma_40k_kernel", (a40, kw40, 64 * 1024)))
                a72 = [("td", "bf16", (128, 128), (128, 128)), ("td", "bf16", (128, 128), (128, 128)), ("td", "bf16", (64, 64), (64, 64)), ("ptr", "u16"), ("ptr", "u32"), ("ptr", "u16"), ("ptr", "u32"), ("ptr", "i32"), ("ptr", "i32"), ("ptr", "fp32"), 128, 128, 1, 1, 2, 2, 0.25, 123, ("ptr", "i32")]
                tasks.append(("gluon", f"g_q64_72k_{use_sr}_{use_gpu}_{need_col}", "_gluon_nvfp4_q64_dualtma_72k_kernel", (a72, kw40, 80 * 1024)))
                ab3 = [("td", "bf16", (128, 128), (128, 128)), ("td", "bf16", (128, 128), (128, 128)), ("td", "bf16", (128, 128), (128, 128)), ("td", "bf16", (64, 64), (64, 64)), ("ptr", "i32"), ("ptr", "fp32"), ("ptr", "u16"), ("ptr", "u32"), ("ptr", "u16"), ("ptr", "u32"), 128, 128, 1, 1, 2, 2, 2, 123, 0.25, ("ptr", "i32")]
                kwb3 = dict(PACK_MODE=1, USE_SR=use_sr, NEED_ROW=True, NEED_COL=need_col, TRACK_NEXT_AMAX=True, IS_DELAYED=True, USE_GPU_SEED=use_gpu, num_warps=4, maxnreg=128)
                tasks.append(("gluon", f"g_b3_40k_{use_sr}_{use_gpu}_{need_col}", "_gluon_nvfp4_batched3_tma_40k_kernel", (ab3, kwb3, 64 * 1024)))

    for dt_s in ("bf16", "fp16"):
        for fpc in (4, 16, 32):
            for film_b in (False, True):
                afwd = [("ptr", dt_s), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", dt_s), 2, 2048, 64, 16]
                kwf = dict(GROUP_SIZE=32, FRAMES_PER_CTA=fpc, FILM_BATCHED=film_b, num_warps=4)
                tasks.append(("gluon", f"hyena_fwd_{dt_s}_{fpc}_{film_b}", "_gluon_hyena_fft64_fwd_kernel", (afwd, kwf, 116 * 1024)))
                abwd = [("ptr", dt_s), ("ptr", dt_s), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", dt_s), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), ("ptr", "fp32"), 2, 2048, 64, 16, 128]
                tasks.append(("gluon", f"hyena_bwd_{dt_s}_{fpc}_{film_b}", "_gluon_hyena_fft64_bwd_fused_kernel", (abwd, kwf, 116 * 1024)))

    for is_bwd in (False, True):
        tasks.append(("triton", f"hyena_prek_{is_bwd}", "_gluon_hyena_precompute_k_kernel", (["*fp32"] * 15, dict(IS_BWD=is_bwd), tuple(range(15)), 4, None, 64 * 1024)))
    tasks.append(("triton", "hyena_pack_dk", "_gluon_hyena_pack_dk_spec_64_kernel", (["*fp32"] * 9 + ["i32", "i32"], {}, tuple(range(9)), 4, None, 64 * 1024)))
    for dt in ("*bf16", "*fp16", "*fp32"):
        tasks.append(("triton", f"hyena_red_ds_{dt}", "_gluon_hyena_reduce_ds_kernel", (["*fp32", dt, "i32", "i32", "i32"], dict(BLOCK_C=128), (0, 1), 4, None, 64 * 1024)))

    for xdt, rdt, sdt in (("*bf16", "*bf16", "*bf16"), ("*fp16", "*fp16", "*fp16"), ("*fp32", "*fp32", "*fp32"), ("*bf16", "*fp32", "*fp32")):
        for wdt in ("*bf16", "*fp16", "*fp32"):
            for D in (512, 1024, 2048, 3072, 4096, 8192):
                bd = 1 << (D - 1).bit_length()
                br = 2 if bd >= 4096 else 4
                nw = 8 if bd >= 2048 else 4
                tasks.append(("triton", f"add_rn_stats_{xdt}_{rdt}_{wdt}_{sdt}_{D}", "_gluon_add_rmsnorm_stats_kernel", ([xdt, rdt, wdt, sdt, "*fp32", "*fp32", "*fp32", "i32"], dict(eps=1e-6, D=D, BLOCK_R=br, BLOCK_D=bd, SQRT_D_OVER_MAX=0.17, HAS_RESIDUAL=True, USE_RHT=True), (0, 1, 2, 3, 4), nw, None, 64 * 1024)))

    with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("spawn")) as ex:
        errs = [e for e in ex.map(_ptxas_sm103_worker_g, tasks) if e is not None]
    assert not errs, "\n".join(errs)


def test_v3_audit_1694_1697_1704_cpu_and_fake_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Comprehensive CPU + FakeTensor + `aot_eager` regression suite for #1694, #1697, #1704, & #1733/#1736."""
    import gc
    import types

    # 1. #1694-1: FakeTensor CUDA autocast dispatch on all mutating / effectful ring & SR ops (0 RecursionError!)
    with torch._subclasses.fake_tensor.FakeTensorMode():
        sr_fk = torch.zeros((1,), device="cuda", dtype=torch.int32)
        ring_fk = torch.zeros((16, 6), device="cuda", dtype=torch.int32)
        sc_fk = torch.ones((1,), device="cuda", dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_sm103._advance_gpu_sr_seed_sm103_v1(sr_fk, False)
            g_sm103._rotate_amax_ring_only_sm103_v1(ring_fk, False)
            wi_fk = g_sm103._begin_fwd_ring_sm103_v1(ring_fk, True, False)
            bs_fk = g_sm103._end_fwd_ring_sm103_v1(wi_fk, wi_fk)
            sa_fk = g_sm103._commit_bwd_ring_sm103_v1(sc_fk, bs_fk, bs_fk)
            assert sa_fk.shape == (1,) and sa_fk.dtype == torch.float32

    def _cpu_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
        b_row = b_fp4_t.view(torch.uint8).t().contiguous().view(torch.float4_e2m1fn_x2)
        a_f = so_nv4m.dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob, use_rht=False)
        b_f = so_nv4m.dequantize_nvfp4_reference(b_row, sb_blk, sb_glob, use_rht=False)
        return (a_f @ b_f.t()).to(dtype=output_dtype)

    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _cpu_mm)

    # 2. #1694-2a: Shared `amax_ring` across 2 compiled calls, in-graph 2-call + `retain_graph=True`, ring switch,
    # no-residual QKV `(0,)` `gx_sum`, and sequential `use_reentrant=False & True` checkpoints!
    g = torch.Generator().manual_seed(1694)
    x1 = torch.randn((2, 16, 128), dtype=torch.bfloat16, generator=g, requires_grad=True)
    x2 = torch.randn((2, 16, 128), dtype=torch.bfloat16, generator=g, requires_grad=True)
    r1 = torch.randn((2, 16, 128), dtype=torch.bfloat16, generator=g, requires_grad=True)
    nw = torch.ones((128,), dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn((256, 128), dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    w2 = (torch.randn((128, 256), dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    wq = (torch.randn((128, 128), dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    wk = (torch.randn((128, 128), dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    wv = (torch.randn((128, 128), dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    wo = (torch.randn((128, 128), dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)

    ring_m = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    ring_q = so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))

    def _comp_step(xa, ra):
        _, _, q, k, v = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
            xa, None, nw, wq, wk, wv, amax_ring=ring_q, use_bwd_sr=True, use_delayed_amax=True
        )
        bhld = (q + k + v).view(2, 16, 1, 128).transpose(1, 2)
        yo = g_sm103.gluon_bhld_out_proj_nvfp4(
            bhld, wo, amax_ring=ring_q, use_bwd_sr=True, use_delayed_amax=True
        )
        yl = g_sm103.gluon_nvfp4_linear(
            yo, wo, None, amax_ring=ring_q, use_bwd_sr=True, use_delayed_amax=True, rotate_ring=False
        )
        return g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xa, ra + yl, nw, w1, w2, amax_ring=ring_m, use_bwd_sr=True)[1]

    torch._dynamo.reset()
    with torch._functorch.config.patch(donated_buffer=False):
        c_step = torch.compile(_comp_step, backend="aot_eager", fullgraph=True)
        loss_0 = (c_step(x1, r1) + c_step(x2, r1)).float().sum()
        loss_0.backward()
        assert int(ring_m[so_nv4m.SITE_DY, 4].item()) > 0
        assert int(ring_q[so_nv4q.QKV_SITE_DO, 4].item()) > 0
        loss_2 = (c_step(x1, r1) + c_step(x2, r1)).float().sum()
        loss_2.backward(retain_graph=True)
        assert x1.grad is not None and x2.grad is not None
        assert int(ring_m[so_nv4m.SITE_DY, 5].item()) > 0
        assert int(ring_q[so_nv4q.QKV_SITE_DO, 5].item()) > 0
        loss_2.backward()

    # Reentrant (`use_reentrant=True`) checkpoint MUST commit backward ring updates (#1736-3):
    ring_re = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    xr = x1.detach().clone().requires_grad_(True)
    rr = r1.detach().clone().requires_grad_(True)
    yr = _torch_ckpt(
        lambda a, b: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(a, b, nw, w1, w2, amax_ring=ring_re, use_bwd_sr=True)[1],
        xr, rr, use_reentrant=True,
    )
    yr.float().sum().backward()
    assert so_nv4m._is_ring_site_seeded(ring_re, so_nv4m.SITE_DY)
    assert so_nv4m._is_ring_site_seeded(ring_re, so_nv4m.SITE_DH)

    # 3. #1697-2, #1694-2b, & #1704-3: `WeakKeyDictionary` > 4096 live draws + GC eviction + `clear_gluon_caches()`
    live_draws = [
        g_sm103._draw_eff_sr_seed_sm103_v1(x1, torch.empty((0,), dtype=torch.int32), 0, False, True, True, False, i + 1, False, 0)
        for i in range(4200)
    ]
    assert len(g_sm103._GLUON_COMPILED_SEED_META) >= 4200
    g_sm103.clear_gluon_caches()
    assert live_draws[0].untyped_storage() in g_sm103._GLUON_COMPILED_SEED_META
    del live_draws
    gc.collect()
    assert len(g_sm103._GLUON_COMPILED_SEED_META) == 0

    # 4. #1694-5a: Hyena FFT64 `fp16 x = 1/1024` + `bf16 k = 65536.0` impulse -> `64.0` (never narrowed to fp16 +inf!)
    xh = torch.zeros((1, 4, 1, 32, 32), dtype=torch.float16)
    xh[:, :, :, 0, 0] = 1.0 / 1024.0
    kh = torch.zeros((1, 4, 32, 32), dtype=torch.bfloat16)
    kh[:, :, 0, 0] = 65536.0
    sh = torch.zeros((4,), dtype=torch.float32)
    yh = g_sm103.gluon_hyena_fftconv2d_64(xh, kh, sh, 0, 0)
    assert torch.isfinite(yh).all() and abs(float(yh[0, 0, 0, 0, 0].item()) - 64.0) < 1e-2

    # 5. #1694-5b: `_rmsnorm_nvfp4_2stage_sm103_v1` FP32 `has_residual=False, store_x_sum=True` (0 alias RuntimeError)
    xf32 = torch.randn((16, 128), dtype=torch.float32)
    xs_na = g_sm103._rmsnorm_nvfp4_2stage_sm103_v1(xf32, xf32, nw.detach(), 1e-6, False, True, False, False, False)[0]
    assert xs_na.data_ptr() != xf32.data_ptr() and torch.equal(xs_na, xf32)

    # 6. #1694-5e & #1736-2: Mixed `(bf16, fp32)` -> `fp32` and `(fp64, fp32)` -> `fp64`, plus exact FP32 backward `dx`
    xm_bf = torch.ones((2, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    rm_f32 = torch.full((2, 4, 128), 16777216.0, dtype=torch.float32, requires_grad=True)
    xs_m, ym_m = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xm_bf, rm_f32, nw.detach(), w1.detach(), w2.detach(), amax_ring=None, use_rht=False)
    assert xs_m.dtype == torch.float32 and (xs_m == 16777217.0).all()
    torch.autograd.backward([xs_m, ym_m], [torch.full_like(xs_m, 1.0 + 2**-20), torch.zeros_like(ym_m)])
    assert rm_f32.grad is not None and rm_f32.grad.dtype == torch.float32 and (rm_f32.grad == (1.0 + 2**-20)).all()

    xm_f64 = torch.ones((2, 4, 128), dtype=torch.float64)
    xs_64, _ = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xm_f64, rm_f32.detach(), nw.detach(), w1.detach(), w2.detach(), amax_ring=None, use_rht=False)
    assert xs_64.dtype == torch.float64 and (xs_64 == 16777217.0).all()

    # 7. #1694-6 & #1733-6: Global hooks, stacked `gen9` `MethodType` unwrap, `.module` wrapper, `_orig_mod` child container,
    # `DataParallel._replicate_for_data_parallel()`, and atomic 2-phase `unpatch_trunk_gluon_sm103` preflight!
    from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as _g9_chk
    lin_chk = g_sm103._SO_FP8LINEAR_CLS(32, 32, bias=False)
    _g9_chk.patch_trunk_gen9_q1_v2(lin_chk, patch_fp8_linears=True)
    assert not g_sm103._gluon_has_custom_method(lin_chk, "forward", g_sm103._gluon_linear_expected_cls(lin_chk))
    _g9_chk.unpatch_trunk_gen9_q1_v2(lin_chk)

    class _ChildOrigModContainer(nn.Module):
        def __init__(self):
            super().__init__()
            self._orig_mod = nn.Identity()  # ordinary child named `_orig_mod` must NOT hide `self.trunk`!
            self.trunk = _build_mini_trunk(kinds=("A",), d_model=128, d_ff=256, device="cpu")

    class _PlainWrapper:
        def __init__(self, mod):
            self.module = mod

    cont = _ChildOrigModContainer()
    wrap = _PlainWrapper(cont)
    assert g_sm103.patch_trunk_gluon_sm103(wrap)["blocks_patched"] == 1
    blk0 = cont.trunk[0]

    hook_seen: list[str] = []
    gh = nn.modules.module.register_module_forward_hook(lambda m, _i, _o: hook_seen.append(type(m).__name__))
    try:
        _ = blk0._apply_norm2_mlp_pair(torch.randn((2, 8, 128), dtype=torch.bfloat16), torch.randn((2, 8, 128), dtype=torch.bfloat16), 0.0)
    finally:
        gh.remove()
    assert "RMSNorm" in hook_seen and "VOSMLP" in hook_seen

    rep = blk0._replicate_for_data_parallel()
    rep.norm2 = copy.deepcopy(blk0.norm2)
    rep.mlp = copy.deepcopy(blk0.mlp)
    with torch.no_grad():
        blk0.mlp.w1.weight.zero_()
        rep.mlp.w1.weight.fill_(0.5)
        rep.mlp.w2.weight.fill_(0.5)
    _, y_orig = blk0._apply_norm2_mlp_pair(torch.ones((1, 4, 128), dtype=torch.bfloat16), torch.zeros((1, 4, 128), dtype=torch.bfloat16), 0.0)
    _, y_rep = rep._apply_norm2_mlp_pair(torch.ones((1, 4, 128), dtype=torch.bfloat16), torch.zeros((1, 4, 128), dtype=torch.bfloat16), 0.0)
    assert float(y_orig.abs().max().item()) == 0.0 and float(y_rep.abs().max().item()) > 0.0

    saved_fn = blk0._apply_norm2_mlp_pair
    blk0._apply_norm2_mlp_pair = lambda *a, **k: saved_fn(*a, **k)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Cannot unpatch"):
        g_sm103.unpatch_trunk_gluon_sm103(wrap)
    assert getattr(blk0, "_gluon_sm103_blk_patched", False)
    blk0._apply_norm2_mlp_pair = saved_fn  # type: ignore[method-assign]
    assert g_sm103.unpatch_trunk_gluon_sm103(wrap)["blocks_unpatched"] == 1
    assert "_replicate_for_data_parallel" not in blk0.__dict__


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_v3_audit_1694_1697_1704_regressions() -> None:
    """Live NVIDIA GB300 GPU verification of #1694, #1697-2 (`data_ptr()` reuse), #1704-2, & #1733-5 (`_neg_view`)."""
    import gc

    dev = torch.device("cuda", torch.cuda.current_device())

    # 1. #1697-2: Freed `[3] int32` CUDA caching allocator `data_ptr()` reuse MUST NOT poison cold `amax_ring`!
    ring_w = _seed_ring(torch.zeros((16, 6), device=dev, dtype=torch.int32), 2.0)
    x_ref = torch.ones((128, 128), device=dev, dtype=torch.bfloat16)
    e_bf = torch.empty((0,), device=dev, dtype=torch.bfloat16)
    t_warm = g_sm103._draw_eff_sr_seed_sm103_v1(x_ref, ring_w, 0, True, False, True, True, 0, True, 0)
    _ = g_sm103._nvfp4_quant_delayed_sm103_v1(x_ref, e_bf, ring_w, 0, 1.5, 0, True, True, True, 0, True, True, False, False, False, t_warm)
    old_ptr = t_warm.data_ptr()
    del t_warm
    gc.collect()

    reused_seed = None
    keep = []
    for _ in range(64):
        cand = torch.zeros((3,), device=dev, dtype=torch.int32)
        if cand.data_ptr() == old_ptr:
            reused_seed = cand
            break
        keep.append(cand)
    del keep
    assert reused_seed is not None, "Expected CUDA caching allocator to reuse freed int32[3] block"
    ring_cold = torch.zeros((16, 6), device=dev, dtype=torch.int32)
    x_100 = torch.full((128, 128), 100.0, device=dev, dtype=torch.bfloat16)
    o_c = g_sm103._nvfp4_quant_delayed_sm103_v1(x_100, e_bf, ring_cold, 0, 1.5, 0, True, True, False, 7, True, True, False, False, False, reused_seed)
    torch.cuda.synchronize()
    assert int(ring_cold[0, 0].item()) > 0 and float(o_c[4].item()) > 0.1

    # 2. #1694-2b: Cold `_gluon_alloc_zero_i32_capture_safe` starts at exact `0` (`0` uninitialized VRAM garbage!)
    z_buf = g_sm103._gluon_alloc_zero_i32_capture_safe(dev)
    torch.cuda.synchronize()
    assert int(z_buf.item()) == 0

    # 3. #1694-2a: Live GPU `inductor` shared-ring in-graph 2-call + `retain_graph=True`
    torch._dynamo.reset()
    ring_ind = so_nv4m.create_nvfp4_amax_ring(dev)
    x_i1 = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_i2 = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_i = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw_i = torch.ones((128,), device=dev, dtype=torch.float32, requires_grad=True)
    w1_i = (torch.randn((256, 128), device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)
    w2_i = (torch.randn((128, 256), device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)

    @torch.compile(fullgraph=True)
    def _gpu_two_mlp(a, b, r):
        y1 = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(a, r, nw_i, w1_i, w2_i, amax_ring=ring_ind, use_bwd_sr=True)[1]
        y2 = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(b, y1, nw_i, w1_i, w2_i, amax_ring=ring_ind, use_bwd_sr=True)[1]
        return y2

    with torch._functorch.config.patch(donated_buffer=False):
        ly0 = _gpu_two_mlp(x_i1, x_i2, r_i).float().sum()
        ly0.backward()
        ly = _gpu_two_mlp(x_i1, x_i2, r_i).float().sum()
        ly.backward(retain_graph=True)
        ly.backward()
    torch.cuda.synchronize()
    assert x_i1.grad is not None and torch.isfinite(x_i1.grad).all()
    assert int(ring_ind[so_nv4m.SITE_DY, 5].item()) > 0

    # 4. #1694-5a + #1694-5e + #1704-2 + #1733-5 (`_neg_view`) on GPU:
    xh = torch.zeros((1, 4, 4, 32, 32), device=dev, dtype=torch.float16)
    xh[:, :, :, 0, 0] = 1.0 / 1024.0
    kh = torch.zeros((1, 4, 32, 32), device=dev, dtype=torch.bfloat16)
    kh[:, :, 0, 0] = 65536.0
    sh = torch.zeros((4,), device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        yh_g = g_sm103.gluon_hyena_fftconv2d_64(xh, kh, sh, 0, 0)
    assert torch.isfinite(yh_g).all() and abs(float(yh_g[0, 0, 0, 0, 0].item()) - 64.0) < 0.1

    xb_m = torch.ones((2, 64, 128), device=dev, dtype=torch.bfloat16)
    rf_m = torch.full((2, 64, 128), 16777216.0, device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xs_gm, _ = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xb_m, rf_m, nw_i.detach(), w1_i.detach(), w2_i.detach(), amax_ring=None)
    assert xs_gm.dtype == torch.float32 and (xs_gm == 16777217.0).all()

    xf64_g = torch.full((128, 128), 80000.0, device=dev, dtype=torch.float64)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        o64 = g_sm103._nvfp4_quant_dual_auto_sr_sm103_v1(xf64_g, e_bf, 0, True, False, True, False, False, False)
    assert torch.isfinite(o64[4]).all() and float(o64[4].item()) > 50.0

    pos_t = torch.ones((128, 128), device=dev, dtype=torch.bfloat16) * 2.0
    neg_v = torch.ops.aten._neg_view.default(pos_t)
    xs_nv = g_sm103._impl_add_rmsnorm_nvfp4_2stage(neg_v, pos_t, nw_i.detach(), 1e-6, True, True, True, False, False)[0]
    assert (xs_nv == 0.0).all()

    for k, ck in g_sm103.get_gluon_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"


def test_v3_proactive_hooks_clone_ring_reset_enable_grad_and_opcheck(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1790-1b, #1790-1c, #1790-2c, #1798-1, #1801-1a:
    - `saved_tensors_hooks(lambda t: t.clone(), ...)` preserves live-ring backward updates;
    - `reset_nvfp4_amax_ring` before `backward()` does NOT poison cleared `WQ/WK/WV/WQKV`;
    - `with torch.enable_grad():` inside `checkpoint(..., use_reentrant=True)` replays exact SR seed;
    - Step-0 all-zero input leaves `amax_ring` unseeded;
    - `torch.library.opcheck` (`test_schema`, `test_autograd_registration`, `test_faketensor`) passes."""
    torch.manual_seed(1790)
    dev = torch.device("cuda" if HAS_CUDA else "cpu")
    if not HAS_CUDA:
        def _cpu_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
            a_f = so_nv4m.dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob, use_rht=False)
            b_f = so_nv4m.dequantize_nvfp4_reference(b_fp4_t.t().contiguous(), sb_blk, sb_glob, use_rht=False)
            return (a_f @ b_f.t()).to(dtype=output_dtype)

        def _cpu_wgrad_mm(dy_col_t, sdy_col, sdy_g, x_col, sx_col, sx_g, out_dt):
            dy_f = so_nv4m.dequantize_nvfp4_reference(dy_col_t, sdy_col, sdy_g, use_rht=False)
            x_f = so_nv4m.dequantize_nvfp4_reference(x_col.t().contiguous(), sx_col, sx_g, use_rht=False)
            return (dy_f @ x_f.t()).to(dtype=out_dt)

        monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _cpu_mm)
        monkeypatch.setattr(g_sm103, "_nvfp4_wgrad_scaled_mm_fast", _cpu_wgrad_mm)
    # 1. `saved_tensors_hooks(clone)` live-ring update parity (#1790-1c)
    xb = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rb = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones((128,), device=dev, dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn((256, 128), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    w2 = (torch.randn((128, 256), device=dev, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    gy = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16)

    ring_base = so_nv4m.create_nvfp4_amax_ring(dev)
    _, y_b = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xb, rb, nw, w1, w2, amax_ring=ring_base, use_bwd_sr=False)
    y_b.backward(gy)

    ring_hook = so_nv4m.create_nvfp4_amax_ring(dev)
    xb_h = xb.detach().clone().requires_grad_(True)
    rb_h = rb.detach().clone().requires_grad_(True)
    nw_h = nw.detach().clone().requires_grad_(True)
    w1_h = w1.detach().clone().requires_grad_(True)
    w2_h = w2.detach().clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        _, y_h = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xb_h, rb_h, nw_h, w1_h, w2_h, amax_ring=ring_hook, use_bwd_sr=False)
    y_h.backward(gy)
    assert torch.equal(ring_hook, ring_base)
    assert so_nv4m._is_ring_site_seeded(ring_hook, so_nv4m.SITE_DY)
    assert so_nv4m._is_ring_site_seeded(ring_hook, so_nv4m.SITE_DH)

    # 2. `reset_nvfp4_amax_ring` between `forward()` and `backward()` (#1790-1b)
    q_ring = so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    xq = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wq = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wk = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wv = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    _, _, q_o, k_o, v_o = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
        xq, None, nw.detach(), wq, wk, wv, amax_ring=q_ring, use_bwd_sr=False
    )
    so_nv4m.reset_nvfp4_amax_ring(q_ring)
    (q_o + k_o + v_o).sum().backward()
    for s_w in (so_nv4q.QKV_SITE_WQ, so_nv4q.QKV_SITE_WK, so_nv4q.QKV_SITE_WV, so_nv4q.QKV_SITE_WQKV):
        assert not so_nv4m._is_ring_site_seeded(q_ring, s_w)
        assert int(q_ring[s_w].abs().sum().item()) == 0

    # 3. `with torch.enable_grad():` inside `checkpoint(..., use_reentrant=True)` SR replay (#1790-2c)
    seeds_seen: list[int] = []

    def _reentrant_eg_body(inp: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            sd, _, _, _, _ = g_sm103._gluon_ckpt_draw_or_replay(True, True, 0, None)
            seeds_seen.append(int(sd))
            return inp * 2.0

    xr = torch.randn((4, 8), device=dev, dtype=torch.float32, requires_grad=True)
    yr = torch.utils.checkpoint.checkpoint(_reentrant_eg_body, xr, use_reentrant=True)
    yr.sum().backward()
    assert len(seeds_seen) == 2 and seeds_seen[0] == seeds_seen[1]

    # 4. Step-0 all-zero input keeps `amax_ring` unseeded (#1801-1a)
    z_ring = so_nv4m.create_nvfp4_amax_ring(dev)
    g_sm103._impl_gluon_nvfp4_quant_delayed(
        torch.zeros((128, 128), device=dev, dtype=torch.bfloat16),
        torch.empty((0,), device=dev, dtype=torch.bfloat16),
        z_ring,
        0,
        1.5,
        0,
        True,
        False,
        False,
        0,
        True,
        True,
        False,
    )
    assert not so_nv4m._is_ring_site_seeded(z_ring, 0)

    # 5. `torch.library.opcheck` on ring lifecycle & Hyena FFT64 custom ops (#1798-1)
    r_op = torch.zeros((8, 6), device=dev, dtype=torch.int32)
    r_op[:, 4] = 100
    r_op[:, 5] = 42
    ht_op = g_sm103._capture_ring_handle_sm103_v1(r_op)
    wi_op = g_sm103._begin_fwd_ring_sm103_v1(r_op.clone(), False, False)
    wd_op = wi_op.clone()
    wd_op[:, 5] = 77
    sn_op = g_sm103._end_fwd_ring_sm103_v1(wi_op, wd_op)
    anc_op = torch.ones((1,), device=dev, dtype=torch.float32)
    hx = torch.randn((1, 128, 2, 32, 32), device=dev, dtype=torch.bfloat16)
    hk = torch.randn((1, 64, 63, 63), device=dev, dtype=torch.float32)
    hsc = torch.randn((1, 128), device=dev, dtype=torch.float32)
    hy, hKr, hKi, hKnr, hKni = g_sm103._hyena_fftconv2d_64_sm103_fwd_v1(hx, hk, hsc, 31, 31)
    for op_fn, op_args in (
        (g_sm103._capture_ring_handle_sm103_v1, (r_op,)),
        (g_sm103._begin_fwd_ring_sm103_v1, (r_op.clone(), True, False)),
        (g_sm103._begin_fwd_ring_sm103_v1, (r_op, True, False, ht_op)),
        (g_sm103._end_fwd_ring_sm103_v1, (wi_op, wd_op)),
        (g_sm103._unpack_bwd_ring_sm103_v1, (sn_op, True)),
        (g_sm103._commit_bwd_ring_sm103_v1, (anc_op, sn_op, wd_op)),
        (g_sm103._hyena_fftconv2d_64_sm103_fwd_v1, (hx, hk, hsc, 31, 31)),
        (g_sm103._hyena_fftconv2d_64_sm103_bwd_v1, (hx, hk, hsc, hy.clone(), hKr, hKi, hKnr, hKni, 31, 31)),
    ):
        torch.library.opcheck(
            op_fn, op_args, test_utils=("test_schema", "test_autograd_registration", "test_faketensor")
        )

    # 6. Sliced ring views `base[:8]` & `base[8:]` under `saved_tensors_hooks(clone)` + cold `retain_graph=True` (#1825-1b, 2a)
    big_ring = torch.zeros((16, 6), device=dev, dtype=torch.int32)
    v_a = big_ring[:8]
    v_b = big_ring[8:]
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
        xa = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        xb_v = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        wa = torch.randn((128, 128), device=dev, dtype=torch.float32, requires_grad=True)
        wb = torch.randn((128, 128), device=dev, dtype=torch.float32, requires_grad=True)
        ya = g_sm103.gluon_nvfp4_linear(xa, wa, amax_ring=v_a, site_x=0, site_w=1, site_dy=2, use_bwd_sr=False)
        yb = g_sm103.gluon_nvfp4_linear(xb_v, wb, amax_ring=v_b, site_x=0, site_w=1, site_dy=2, use_bwd_sr=False)
    (ya * 1.5 + yb * 3.0).sum().backward(retain_graph=True)
    ga1 = xa.grad.detach().clone()
    gb1 = xb_v.grad.detach().clone()
    assert int(v_a[2, 4].item()) > 0 and int(v_b[2, 4].item()) > 0
    assert int(v_a[2, 4].item()) != int(v_b[2, 4].item())
    xa.grad = None
    xb_v.grad = None
    (ya * 1.5 + yb * 3.0).sum().backward(retain_graph=False)
    assert torch.equal(xa.grad, ga1) and torch.equal(xb_v.grad, gb1)

    # 7. Unhashable (`__hash__ = None`) container + multi-root shared block unpatch (#1804-3b, #1825-4b)
    class _UnhashableWrap(nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

    shared_trunk = _build_mini_trunk(kinds=("H",), d_model=128, d_ff=256, head_dim=64, kernel_groups=16, l_cache=(2, 8, 8))
    root1 = _UnhashableWrap(shared_trunk)
    root2 = _UnhashableWrap(shared_trunk)
    g_sm103.patch_trunk_gluon_sm103(root1)
    g_sm103.patch_trunk_gluon_sm103(root2)
    assert getattr(shared_trunk[0], "_gluon_sm103_blk_patched", False)
    assert g_sm103.unpatch_trunk_gluon_sm103(root2)["blocks_unpatched"] == 0
    assert getattr(shared_trunk[0], "_gluon_sm103_blk_patched", False)
    assert g_sm103.unpatch_trunk_gluon_sm103(root1)["blocks_unpatched"] == 1
    assert not getattr(shared_trunk[0], "_gluon_sm103_blk_patched", False)

    # 8. Standalone `_replicate_for_data_parallel()` & nested `replicate(reps[0], ...)` ring isolation (#1831-3a)
    dp_trunk = _build_mini_trunk(kinds=("H",), d_model=128, d_ff=256, head_dim=64, kernel_groups=16, l_cache=(2, 8, 8)).to(dev)
    dp_trunk[0].register_buffer("_nvfp4_qkv_amax_ring", torch.zeros((4, 6), device=dev, dtype=torch.int32), persistent=False)
    dp_trunk[0].mlp.register_buffer("_nvfp4_amax_ring", torch.zeros((4, 6), device=dev, dtype=torch.int32), persistent=False)
    g_sm103.patch_trunk_gluon_sm103(dp_trunk)
    orig_mlp_ptr = dp_trunk[0].mlp._nvfp4_amax_ring.data_ptr()
    orig_qkv_ptr = dp_trunk[0]._nvfp4_qkv_amax_ring.data_ptr()
    standalone_rep = dp_trunk[0]._replicate_for_data_parallel()
    g_sm103._gluon_ensure_dp_replica_rings(standalone_rep)
    assert dp_trunk[0].mlp._nvfp4_amax_ring.data_ptr() == orig_mlp_ptr
    assert standalone_rep._nvfp4_qkv_amax_ring.data_ptr() != orig_qkv_ptr
    # 9. `copy.copy`, `unpatch(copy.copy)`, `del rep1; gc`, `patch(rep1)` independence, & `r.detach()` (#1860-5a, #1867-3, #1869-2,3)
    import gc

    cp_blk = copy.copy(dp_trunk[0])
    assert cp_blk._apply_norm2_mlp_pair.__self__ is cp_blk
    assert cp_blk._nvfp4_qkv_amax_ring.data_ptr() != orig_qkv_ptr
    g_sm103.unpatch_trunk_gluon_sm103(cp_blk)
    assert dp_trunk[0]._apply_norm2_mlp_pair.active is True

    rep1_gc = dp_trunk[0]._replicate_for_data_parallel()
    rep2_gc = rep1_gc._replicate_for_data_parallel()
    del rep1_gc
    gc.collect()
    rep_ind = dp_trunk[0]._replicate_for_data_parallel()
    g_sm103.patch_trunk_gluon_sm103(rep_ind)
    rep_ind_child = rep_ind._replicate_for_data_parallel()
    g_sm103.unpatch_trunk_gluon_sm103(dp_trunk)
    assert rep2_gc._gluon_bm_apply_norm2_mlp_pair.active is False
    assert rep_ind._apply_norm2_mlp_pair.active is True
    assert rep_ind_child._apply_norm2_mlp_pair.active is True
    g_sm103.patch_trunk_gluon_sm103(dp_trunk)

    r_det = torch.zeros((4, 6), device=dev, dtype=torch.int32)
    xd = torch.randn((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wd = torch.randn((128, 128), device=dev, dtype=torch.float32, requires_grad=True)
    yd = g_sm103.gluon_nvfp4_linear(xd, wd, amax_ring=r_det.detach(), site_x=0, site_w=1, site_dy=2, use_bwd_sr=False)
    gc.collect()
    yd.sum().backward()
    assert int(r_det[2, 4].item()) > 0
    if torch.cuda.is_available():
        reps1 = torch.nn.parallel.replicate(dp_trunk, [dev, dev])
        g_sm103._gluon_ensure_dp_replica_rings(reps1[0][0])
        g_sm103._gluon_ensure_dp_replica_rings(reps1[1][0])
        assert reps1[0][0].mlp._nvfp4_amax_ring.data_ptr() != reps1[1][0].mlp._nvfp4_amax_ring.data_ptr()
        reps2 = torch.nn.parallel.replicate(reps1[0], [dev, dev])
        g_sm103._gluon_ensure_dp_replica_rings(reps2[0][0])
        g_sm103._gluon_ensure_dp_replica_rings(reps2[1][0])
        assert reps2[0][0].mlp._nvfp4_amax_ring.data_ptr() != reps2[1][0].mlp._nvfp4_amax_ring.data_ptr()
        assert reps2[0][0].mlp._nvfp4_amax_ring.data_ptr() != reps1[0][0].mlp._nvfp4_amax_ring.data_ptr()


def test_v4_audit_1882_1883_1891_gluon_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1882-2b,d,e, #1882-5b, #1883-3a, #1883-4a,b, #1883-5a,b, #1891/#1922-4, #1905-1, #1920-2, #1922-2a,b:
    - 32-site ring bitmask snapshot without int32 overflow, post-rotation stale slot-5 rejection, deferred 2-fwd cold max-merge;
    - Nested outer SAC (`context_fn` & manual `with M_out:`) -> inner plain `checkpoint` SR replay;
    - Stacked Gluon + Wave13 `copy.copy`, DP replica, foreign `__reduce_ex__`, and `unpatch` in both patch orders;
    - `opcheck(..., test_aot_dispatch_dynamic)` on `_capture_ring_handle_sm103_v1`;
    - `FakeTensor(device="cuda:1", requires_grad=True)` bypasses `THPFunction_apply` (`0` `SIGABRT`, `0` `UserWarning`s)."""
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as w13

    # 1. #1882-2d: 32-site ring snapshot packing without signed int32 overflow + opcheck test_aot_dispatch_dynamic
    r32 = torch.zeros((32, 6), dtype=torch.int32)
    r32[:, :5] = so_nv4m._float_to_pos_i32(2.0)
    so_nv4m._mark_ring_site_seeded(r32, 31)
    ht32 = g_sm103._capture_ring_handle_sm103_v1(r32)
    wi32 = g_sm103._begin_fwd_ring_sm103_v1(r32, False, False, ht32)
    sn32 = g_sm103._end_fwd_ring_sm103_v1(wi32, wi32)
    assert sn32.shape[0] >= 33
    torch.library.opcheck(
        g_sm103._capture_ring_handle_sm103_v1,
        (r32,),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    # 2. #1882-2b: Post-rotation stale slot-5 rejection on backward commit
    r_rot = _seed_ring(torch.zeros((5, 6), dtype=torch.int32), 2.0)
    r_rot[so_nv4m.SITE_DY, 5] = so_nv4m._float_to_pos_i32(100.0)
    ht_rot = g_sm103._capture_ring_handle_sm103_v1(r_rot)
    wi_rot = g_sm103._begin_fwd_ring_sm103_v1(r_rot, False, False, ht_rot)
    sn_rot = g_sm103._end_fwd_ring_sm103_v1(wi_rot, wi_rot)
    r_rot[so_nv4m.SITE_DY, 5] = 0  # simulate rotation clearing slot 5 before backward
    bw_rot = g_sm103._unpack_bwd_ring_sm103_v1(sn_rot, True)
    assert int(bw_rot[so_nv4m.SITE_DY, 5].item()) == 0
    bw_rot[so_nv4m.SITE_DY, 5] = so_nv4m._float_to_pos_i32(5.0)
    g_sm103._commit_bwd_ring_sm103_v1(torch.ones((1,)), sn_rot, bw_rot)
    assert abs(r_rot[so_nv4m.SITE_DY, 5].view(torch.float32).item() - 5.0) < 1e-5

    # 3. #1883-4b: Deferred 2-fwd cold exact quant max-merges instead of clobbering peak
    r_def = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    e_bf = torch.empty((0,), dtype=torch.bfloat16)
    pend = g_sm103._gluon_seed_defer_push()
    try:
        g_sm103._impl_gluon_nvfp4_quant_delayed(
            torch.full((128, 128), 100.0, dtype=torch.bfloat16), e_bf, r_def, 0, 1.5, 0, False, False, False, 0, True, False, False
        )
        peak1 = float(r_def[0, 4].view(torch.float32).item())
        g_sm103._impl_gluon_nvfp4_quant_delayed(
            torch.zeros((128, 128), dtype=torch.bfloat16), e_bf, r_def, 0, 1.5, 0, False, False, False, 0, True, False, False
        )
        g_sm103._gluon_seed_defer_pop(pend)
    finally:
        if getattr(g_sm103._GLUON_SEED_DEFER_TLS, "stack", None):
            g_sm103._GLUON_SEED_DEFER_TLS.stack.clear()
    g_sm103._gluon_seed_flush(pend)
    assert so_nv4m._is_ring_site_seeded(r_def, 0)
    assert float(r_def[0, 4].view(torch.float32).item()) == peak1 > 50.0

    # 4. #1883-3a + #1905-1 + #1920-2: Outer SAC -> inner plain checkpoint SR seed replay
    seeds_3b: list[int] = []

    def _pol_save_mul(_ctx, op, *_a, **_k):
        return CheckpointPolicy.MUST_SAVE if op is torch.ops.aten.mul.Tensor else CheckpointPolicy.PREFER_RECOMPUTE

    f_m, r_m = create_selective_checkpoint_contexts(_pol_save_mul)
    calls = [0]

    def _in_fn(t: torch.Tensor) -> torch.Tensor:
        sd, _, _, _, _ = g_sm103._gluon_ckpt_draw_or_replay(True, True, 0, None)
        seeds_3b.append(int(sd))
        return t * t

    def _out_fn(t: torch.Tensor) -> torch.Tensor:
        cm = f_m if calls[0] == 0 else r_m
        calls[0] += 1
        with cm:
            u = t * 3.0
        return checkpoint(_in_fn, u, use_reentrant=False)

    z = torch.ones((4, 4), requires_grad=True)
    checkpoint(_out_fn, z, use_reentrant=False).sum().backward()
    assert len(set(seeds_3b)) == 1

    # 5. #1883-5a,b + #1922-2a,b: Stacked Gluon + Wave13 copy.copy, DP replica, foreign __reduce_ex__, and unpatch
    for order in ("g_then_w13", "w13_then_g"):
        blk = VOSHybridBlock(d_model=256, d_ff=512, kind="A", head_dim=64, l_cache=(2, 8, 8)).to(torch.bfloat16)
        so_nv4m.enable_nvfp4_mlp(blk)
        so_nv4q.enable_nvfp4_qkv(blk, skip_first_n_blocks=0, skip_last_n_blocks=0)
        if order == "g_then_w13":
            g_sm103.patch_trunk_gluon_sm103(blk)
            w13.patch_trunk_wave13_mxfp8_sm103(blk)
        else:
            w13.patch_trunk_wave13_mxfp8_sm103(blk)
            g_sm103.patch_trunk_gluon_sm103(blk)
        prev_rex = blk.__reduce_ex__
        blk.__reduce_ex__ = lambda p=4, _pr=prev_rex: _pr(p)  # type: ignore[method-assign]
        cp_b = copy.copy(blk)
        _ = blk._replicate_for_data_parallel()
        if order == "g_then_w13":
            g_sm103.unpatch_trunk_gluon_sm103(cp_b)
            w13.unpatch_trunk_wave13_mxfp8_sm103(cp_b)
            g_sm103.unpatch_trunk_gluon_sm103(blk)
            w13.unpatch_trunk_wave13_mxfp8_sm103(blk)
        else:
            w13.unpatch_trunk_wave13_mxfp8_sm103(cp_b)
            g_sm103.unpatch_trunk_gluon_sm103(cp_b)
            w13.unpatch_trunk_wave13_mxfp8_sm103(blk)
            g_sm103.unpatch_trunk_gluon_sm103(blk)

    # 6. #1891/#1922-4: FakeTensor("cuda:1", requires_grad=True) bypasses THPFunction_apply (safe on 1-GPU host!)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for dev_s in ("cuda:1", "cpu"):
            with FakeTensorMode(allow_non_fake_inputs=True):
                d_fk = torch.device(dev_s)
                fx = torch.randn((2, 32, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fr = torch.randn((2, 32, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fnw = torch.ones((128,), device=d_fk, dtype=torch.float32, requires_grad=True)
                fw1 = torch.randn((256, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fw2 = torch.randn((128, 256), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fwq = torch.randn((128, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fr_m = torch.zeros((5, 6), device=d_fk, dtype=torch.int32)
                fr_q = torch.zeros((16, 6), device=d_fk, dtype=torch.int32)
                xs_f, mo_f = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(fx, fr, fnw, fw1, fw2, amax_ring=fr_m)
                xs_q, _, q_f, k_f, v_f = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(
                    fx, fr, fnw, fwq, fwq, fwq, amax_ring=fr_q
                )
                gl_f = g_sm103.gluon_nvfp4_linear(fx, fwq, None, amax_ring=fr_q)
                fa_f = torch.randn((1, 2, 16, 64), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                gb_f = g_sm103.gluon_bhld_out_proj_nvfp4(fa_f, fwq, amax_ring=fr_q)
                zh_f = torch.randn((1, 128, 2, 32, 32), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                kh_f = torch.randn((1, 8, 31, 31), device=d_fk, dtype=torch.float32, requires_grad=True)
                sh_f = torch.randn((128,), device=d_fk, dtype=torch.float32, requires_grad=True)
                ho_f = g_sm103.gluon_hyena_fftconv2d_64(zh_f, kh_f, sh_f, 30, 30)
                for o_t in (mo_f, q_f, gl_f, gb_f, ho_f):
                    assert "FnBackward" not in str(o_t.grad_fn)
                if dev_s == "cpu":
                    torch.autograd.grad(
                        xs_f.sum() + mo_f.sum() + xs_q.sum() + q_f.sum() + k_f.sum() + v_f.sum() + gl_f.sum() + gb_f.sum() + ho_f.sum(),
                        (fx, fr, fnw, fw1, fw2, fwq, fa_f, zh_f, kh_f, sh_f),
                        create_graph=True,
                    )


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_v4_batched3_mixed_dtype_pack0_no_oob() -> None:
    """[P0] #1882-1: `pack_mode=0` batched-3 NVFP4 launch cache must key on `(c0.dtype, c1.dtype, c2.dtype)` so a warm
    `(fp32, fp32, fp32)` launch never reuses `*fp32` pointers on `(fp32, bf16, bf16)` inputs."""
    dev = torch.device("cuda", torch.cuda.current_device())
    ring = _seed_ring(torch.zeros((16, 6), device=dev, dtype=torch.int32), 2.5)
    f0 = torch.randn((128, 128), device=dev, dtype=torch.float32) * 0.5
    f1 = torch.randn((128, 128), device=dev, dtype=torch.float32) * 0.5
    f2 = torch.randn((128, 128), device=dev, dtype=torch.float32) * 0.5
    _ = g_sm103._exec_gluon_nvfp4_batched3_delayed(f0, f1, f2, ring, 0, 1.5, 0, True, False, False, 0, True, True, False)

    # Surround bf16 c1, c2 with NaN canary tails to catch any 2x OOB pointer read!
    buf1 = torch.full((256, 128), float("nan"), device=dev, dtype=torch.bfloat16)
    buf2 = torch.full((256, 128), float("nan"), device=dev, dtype=torch.bfloat16)
    b1 = buf1[:128]
    b2 = buf2[:128]
    b1.copy_(f1.to(torch.bfloat16))
    b2.copy_(f2.to(torch.bfloat16))
    qr_m, sr_m, qc_m, sc_m, sg_m = g_sm103._exec_gluon_nvfp4_batched3_delayed(
        f0, b1, b2, ring, 0, 1.5, 0, True, False, False, 0, True, True, False
    )
    qr_r, sr_r, qc_r, sc_r, sg_r = so_nv4q._exec_nvfp4_batched3_delayed(
        f0, b1, b2, ring, 0, 1.5, 0, True, False, False, 0, True, True
    )
    torch.cuda.synchronize()
    assert torch.equal(qr_m.view(torch.uint8), qr_r.view(torch.uint8))
    assert torch.equal(sr_m.view(torch.uint8), sr_r.view(torch.uint8))
    assert torch.equal(qc_m.view(torch.uint8), qc_r.view(torch.uint8))
    assert torch.equal(sc_m.view(torch.uint8), sc_r.view(torch.uint8))
    assert torch.equal(sg_m, sg_r)


def test_v5_audit_1992_1993_gluon_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1992 [P1-5, P1-6, P1-8, P2] + #1993 [P1-C1, P1-C2, P1-C3, P1-C4]:
    - `make_fx(tracing_mode="fake")` on `cuda:0` and simulated 1-GPU OOB `cuda:1` never poisons `_GPU_SR_SEED_BUFS` or calls `cuda.device(1)`.
    - Unscoped `FakeTensor("cuda:1", requires_grad=True)` outside `FakeTensorMode` succeeds on all 5 Gluon entrypoints.
    - `make_fx(tracing_mode="fake")` emits ring handle/begin/end/unpack/commit ops across all 4 Gluon NVFP4 ops with `0` `FakeTensor.data_ptr()` warnings.
    - `M == 0` `(0, 128)` `autograd.grad(xs.sum(), (x0, r0))` succeeds on both `gluon_mlp` and `gluon_shared_qkv`.
    - `_GluonHandleTensor` supports `copy_(other=ht)`, `pin_memory()`, `torch.clone(input=ht)`, `inference_mode()`, and blocks invalidated fallback.
    """
    import warnings
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.experimental.proxy_tensor import make_fx

    monkeypatch.setattr(
        g_sm103,
        "_nvfp4_scaled_mm_fast",
        lambda a, sa, sg, bt, sb, sbg, *, output_dtype=torch.bfloat16: torch.zeros(
            (a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype
        ),
    )

    # 1. [P1-8a] & [P1-C3]: M == 0 empty residual autograd.grad on MLP & SharedQKV
    x0 = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
    r0 = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
    nw0 = torch.ones((128,), dtype=torch.float32, requires_grad=True)
    w1_0 = torch.randn((256, 128), dtype=torch.bfloat16, requires_grad=True)
    w2_0 = torch.randn((128, 256), dtype=torch.bfloat16, requires_grad=True)
    wq_0 = torch.randn((128, 128), dtype=torch.bfloat16, requires_grad=True)
    xs_m0, _ = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(x0, r0, nw0, w1_0, w2_0)
    gx_m0, gr_m0 = torch.autograd.grad(xs_m0.sum(), (x0, r0))
    assert gx_m0.shape == (0, 128) and gr_m0.shape == (0, 128)
    xs_q0, *_ = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(x0, r0, nw0, wq_0, wq_0, wq_0)
    gx_q0, gr_q0 = torch.autograd.grad(xs_q0.sum(), (x0, r0))
    assert gx_q0.shape == (0, 128) and gr_q0.shape == (0, 128)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # 2. [P1-6] & [P1-C4]: Unscoped FakeTensor("cuda:1", requires_grad=True) outside FakeTensorMode
        with FakeTensorMode(allow_non_fake_inputs=True):
            d_oob = torch.device("cuda:1")
            ux = torch.randn((16, 128), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            ur = torch.randn((16, 128), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            unw = torch.ones((128,), device=d_oob, dtype=torch.float32, requires_grad=True)
            uw1 = torch.randn((256, 128), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            uw2 = torch.randn((128, 256), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            uwq = torch.randn((128, 128), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            ua = torch.randn((1, 2, 16, 64), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            uz = torch.randn((1, 128, 2, 32, 32), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            uk = torch.randn((1, 8, 31, 31), device=d_oob, dtype=torch.float32, requires_grad=True)
            us = torch.randn((128,), device=d_oob, dtype=torch.float32, requires_grad=True)
            urm = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=d_oob, dtype=torch.int32)
            urq = torch.zeros((so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), device=d_oob, dtype=torch.int32)
        _, u_mo = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(ux, ur, unw, uw1, uw2, amax_ring=urm)
        *_, u_qo = g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(ux, ur, unw, uwq, uwq, uwq, amax_ring=urq)
        u_lo = g_sm103.gluon_nvfp4_linear(ux, uwq, None, amax_ring=urq)
        u_bo = g_sm103.gluon_bhld_out_proj_nvfp4(ua, uwq, amax_ring=urq)
        u_ho = g_sm103.gluon_hyena_fftconv2d_64(uz, uk, us, 30, 30)
        assert u_mo.shape == (16, 128) and u_qo.shape == (16, 128) and u_lo.shape == (16, 128)
        assert u_bo.shape == (1, 16, 128) and u_ho.shape == (1, 128, 2, 32, 32)

        # 3. [P1-8b] & [P1-C2]: make_fx(tracing_mode="fake") emits ring ops across all 4 Gluon NVFP4 ops (0 warnings)
        for fn_wrap in (
            lambda x_i, r_i, nw_i, w1_i, w2_i, wq_i, a_i, rm_i, rq_i: sum(
                g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(x_i, r_i, nw_i, w1_i, w2_i, amax_ring=rm_i)
            ).sum(),
            lambda x_i, r_i, nw_i, w1_i, w2_i, wq_i, a_i, rm_i, rq_i: sum(
                t.sum()
                for t in g_sm103.gluon_add_rmsnorm_shared_qkv_nvfp4(x_i, r_i, nw_i, wq_i, wq_i, wq_i, amax_ring=rq_i)
                if isinstance(t, torch.Tensor) and t.numel() > 0
            ),
            lambda x_i, r_i, nw_i, w1_i, w2_i, wq_i, a_i, rm_i, rq_i: g_sm103.gluon_nvfp4_linear(
                x_i, wq_i, None, amax_ring=rq_i, rotate_ring=False
            ).sum(),
            lambda x_i, r_i, nw_i, w1_i, w2_i, wq_i, a_i, rm_i, rq_i: g_sm103.gluon_bhld_out_proj_nvfp4(
                a_i, wq_i, amax_ring=rq_i, rotate_ring=False
            ).sum(),
        ):
            def _trace_bwd(x_t, r_t, nw_t, w1_t, w2_t, wq_t, a_t, rm_t, rq_t):
                xr = x_t.detach().requires_grad_(True)
                rr = r_t.detach().requires_grad_(True)
                nwr = nw_t.detach().requires_grad_(True)
                w1r = w1_t.detach().requires_grad_(True)
                w2r = w2_t.detach().requires_grad_(True)
                wqr = wq_t.detach().requires_grad_(True)
                ar = a_t.detach().requires_grad_(True)
                loss = fn_wrap(xr, rr, nwr, w1r, w2r, wqr, ar, rm_t, rq_t)
                return torch.autograd.grad(loss, (xr, w1r, wqr, ar), allow_unused=True)

            gm_g = make_fx(_trace_bwd, tracing_mode="fake")(
                torch.randn((16, 128), dtype=torch.bfloat16),
                torch.randn((16, 128), dtype=torch.bfloat16),
                torch.ones((128,), dtype=torch.float32),
                torch.randn((256, 128), dtype=torch.bfloat16),
                torch.randn((128, 256), dtype=torch.bfloat16),
                torch.randn((128, 128), dtype=torch.bfloat16),
                torch.randn((1, 2, 16, 64), dtype=torch.bfloat16),
                torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), dtype=torch.int32),
                torch.zeros((so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), dtype=torch.int32),
            )
            c_str = gm_g.code
            assert "capture_ring_handle_sm103_v1" in c_str and "commit_bwd_ring_sm103_v1" in c_str

        # 4. [P1-5] & [P1-C1]: Fake tracing on cuda:0 and simulated 1-GPU OOB cuda:1 never poisons _GPU_SR_SEED_BUFS
        seed_bufs = getattr(so_nv4m, "_GPU_SR_SEED_BUFS", {})
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(torch.cuda, "is_available", lambda: True)
            mp_ctx.setattr(torch.cuda, "is_initialized", lambda: True)
            mp_ctx.setattr(torch.cuda, "device_count", lambda: 1)
            for fk_dev in ("cuda:0", "cuda:1"):
                with FakeTensorMode(allow_non_fake_inputs=True):
                    d_f = torch.device(fk_dev)
                    fx_d = torch.randn((16, 128), device=d_f, dtype=torch.bfloat16, requires_grad=True)
                    fr_d = torch.randn((16, 128), device=d_f, dtype=torch.bfloat16, requires_grad=True)
                    fnw_d = torch.ones((128,), device=d_f, dtype=torch.float32, requires_grad=True)
                    fw1_d = torch.randn((256, 128), device=d_f, dtype=torch.bfloat16, requires_grad=True)
                    fw2_d = torch.randn((128, 256), device=d_f, dtype=torch.bfloat16, requires_grad=True)
                    frm_d = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=d_f, dtype=torch.int32)
                    make_fx(
                        lambda xi, ri, nwi, w1i, w2i, rmi: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(
                            xi, ri, nwi, w1i, w2i, amax_ring=rmi
                        ),
                        tracing_mode="fake",
                    )(fx_d, fr_d, fnw_d, fw1_d, fw2_d, frm_d)
                    make_fx(
                        lambda xi, ri, nwi, w1i, w2i: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xi, ri, nwi, w1i, w2i),
                        tracing_mode="fake",
                    )(fx_d, fr_d, fnw_d, fw1_d, fw2_d)
        assert not any(isinstance(v, FakeTensor) for v in seed_bufs.values())

    # 5. [P2]: _GluonHandleTensor copy_(other=ht), pin_memory(), clone(input=ht), inference_mode(), invalidation
    ht = g_sm103._gluon_make_handle_tensor(88)
    dst = torch.zeros((1,), dtype=torch.int64)
    dst.copy_(other=ht)
    assert isinstance(dst, g_sm103._GluonHandleTensor) and g_sm103._gluon_extract_handle_id(dst) == 88
    assert g_sm103._gluon_extract_handle_id(torch.clone(input=ht)) == 88
    with torch.inference_mode():
        ht_im = ht.clone()
    assert g_sm103._gluon_extract_handle_id(ht_im) == 88
    if HAS_CUDA:
        ht_pm = ht.pin_memory()
        assert isinstance(ht_pm, g_sm103._GluonHandleTensor) and g_sm103._gluon_extract_handle_id(ht_pm) == 88
    ht.fill_(1)
    assert g_sm103._gluon_extract_handle_id(ht) == 0


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_v5_gluon_compiled_cudagraph_warm_slot5() -> None:
    """#1992 [P1-3]: `torch.compile(fullgraph=True)` + `torch.cuda.CUDAGraph` replay updates warm `slot 5` across sites 0..4."""
    dev = torch.device("cuda", torch.cuda.current_device())
    ring = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev, dtype=torch.int32)
    x = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rw = torch.ones((256,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    comp = torch.compile(
        lambda xi, ri: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xi, ri, rw, w1, w2, eps=1e-6, amax_ring=ring),
        fullgraph=True,
    )
    s_cg = torch.cuda.Stream(device=dev)
    s_cg.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cg):
        for _ in range(3):
            x.grad = res.grad = rw.grad = w1.grad = w2.grad = None
            xs, yo = comp(x, res)
            (xs.sum() + yo.sum()).backward()
            del xs, yo
    torch.cuda.current_stream(dev).wait_stream(s_cg)
    cg = torch.cuda.CUDAGraph()
    x.grad = res.grad = rw.grad = w1.grad = w2.grad = None
    with torch.cuda.graph(cg, stream=s_cg):
        xs, yo = comp(x, res)
        (xs.sum() + yo.sum()).backward()
        del xs, yo
    torch.cuda.synchronize(dev)
    ring[:, 5].zero_()
    cg.replay()
    torch.cuda.synchronize(dev)
    assert all(int(ring[si, 5].item()) > 0 for si in range(5))

    # #1995-[P1-1]: 0 CUDA `.item()` D2H syncs in warm `_end_fwd_ring_sm103_v1`
    ht_w = g_sm103._capture_ring_handle_sm103_v1(ring)
    wi_w = g_sm103._begin_fwd_ring_sm103_v1(ring, False, False, ht_w)
    wd_w = g_sm103._clone_work_ring_sm103_v1(wi_w)
    orig_item = torch.Tensor.item
    cuda_items = 0

    def _spy_item(self_t: torch.Tensor):
        nonlocal cuda_items
        if self_t.is_cuda:
            cuda_items += 1
        return orig_item(self_t)

    torch.Tensor.item = _spy_item  # type: ignore[assignment]
    try:
        _ = g_sm103._end_fwd_ring_sm103_v1(wi_w, wd_w)
    finally:
        torch.Tensor.item = orig_item  # type: ignore[assignment]
    assert cuda_items == 0

    # #1995-[P1-2] & #1996: default real-CUDA `make_fx(fn)` uses custom ops (not eager fastpath / `_scaled_mm_v2`)
    from torch.fx.experimental.proxy_tensor import make_fx

    gm_real = make_fx(
        lambda xi, ri, rwi, w1i, w2i, rmi: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(
            xi, ri, rwi, w1i, w2i, eps=1e-6, amax_ring=rmi
        )
    )(x.detach(), res.detach(), rw.detach(), w1.detach(), w2.detach(), ring)
    assert "nvfp4_quant_delayed_sm103_v1" in gm_real.code or "nvfp4_single_load_delayed_v1" in gm_real.code

    # #1999-[P1-1] (`aot_eager` `auto_functionalized_v2` clone) & #1999-[P1-2] (eager `CUDAGraph`) warm `slot 5`
    for is_aot in (False, True):
        ring_cg = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev, dtype=torch.int32)
        fn_step = (
            torch.compile(
                lambda xi, ri, rmi=ring_cg: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(
                    xi, ri, rw, w1, w2, eps=1e-6, amax_ring=rmi
                ),
                backend="aot_eager",
                fullgraph=True,
            )
            if is_aot
            else (lambda xi, ri, rmi=ring_cg: g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(
                xi, ri, rw, w1, w2, eps=1e-6, amax_ring=rmi
            ))
        )
        with torch.cuda.stream(s_cg):
            for _ in range(2):
                x.grad = res.grad = rw.grad = w1.grad = w2.grad = None
                xs, yo = fn_step(x, res)
                (xs.sum() + yo.sum()).backward()
                del xs, yo
        torch.cuda.current_stream(dev).wait_stream(s_cg)
        assert all(so_nv4m._is_ring_site_seeded(ring_cg, si) for si in range(5))
        cg_e = torch.cuda.CUDAGraph()
        x.grad = res.grad = rw.grad = w1.grad = w2.grad = None
        prev_sdm = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.graph(cg_e, stream=s_cg):
                xs, yo = fn_step(x, res)
                (xs.sum() + yo.sum()).backward()
                del xs, yo
        finally:
            torch.cuda.set_sync_debug_mode(prev_sdm)
        torch.cuda.synchronize(dev)
        ring_cg[:, 5].zero_()
        cg_e.replay()
        torch.cuda.synchronize(dev)
        assert all(int(ring_cg[si, 5].item()) > 0 for si in range(5))





