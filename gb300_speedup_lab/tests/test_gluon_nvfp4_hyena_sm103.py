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


def _enable_fp8_and_nvfp4_trunk(
    trunk: nn.ModuleList,
    *,
    skip_kinds: tuple[str, ...] = ("A",),
) -> None:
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
            assert Kr.shape == (Bk * C_k, 64, 32) and Knr.shape == (Bk * C_k, 64)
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
    qr, sr, qc, sc, sg = g_sm103._nvfp4_quant_delayed_sm103_v1(
        x, e, ring.clone(), 0, 1.5, 0, True, False, False, 0, True, True, False
    )
    ref = so_nv4m._nvfp4_single_load_delayed_v1(
        x, e, ring.clone(), 0, 1.5, 0, True, False, False, 0, True, True, False
    )
    assert torch.equal(qr.view(torch.uint8), ref[0].view(torch.uint8))
    assert torch.equal(sr.view(torch.uint8), ref[1].view(torch.uint8))
    assert torch.equal(sg, ref[4])

    qr3, sr3, qc3, sc3, sg3 = g_sm103._nvfp4_batched3_delayed_sm103_v1(
        x, x, x, ring.clone(), 0, 1.5, 1, True, False, False, 0, True, True, False
    )
    ref3 = so_nv4q._exec_nvfp4_batched3_delayed(
        x, x, x, ring.clone(), 0, 1.5, 1, True, False, False, 0, True, True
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
def test_gpu_hyena_module_train_eval_cache_and_wave10_composition() -> None:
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
def test_gpu_differentiable_wrappers_and_bhld_out_proj() -> None:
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
def test_gpu_stacked_trunk_full_lifecycle_cooldown_eval_ckpt_unpatch(skip_kinds: tuple[str, ...]) -> None:
    torch.manual_seed(707 + len(skip_kinds))
    B, T, H, W, D = 2, 4, 32, 32, 512
    trunk = _build_mini_trunk(kinds=("H", "G", "H", "A", "A"), d_model=D, d_ff=1536, head_dim=128, kernel_groups=64, l_cache=(T, H, W), device="cuda")
    _enable_fp8_and_nvfp4_trunk(trunk, skip_kinds=skip_kinds)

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


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_fp32_master_weights_zero_double_quant_and_bit_exact_vs_gen9() -> None:
    """P0 Regression (#685/#686/#689): Real `FP32` master weights under `autocast(bf16)` must quantize
    `FP32 -> NVFP4` directly (ZERO `.to(bf16)` copy/double-quant) and match `gen9_q1_v2` `0.000000` bit-exact!"""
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
        so_nv4m.enable_nvfp4_mlp(m, skip_last_n_blocks=1, min_m=1024, min_dim=256, use_rht=True, use_bwd_sr=False)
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

        b0_diff = (b0_b.float() - b0_r.float()).abs()
        b0_cos = torch.nn.functional.cosine_similarity(b0_b.float().flatten(), b0_r.float().flatten(), dim=0).item()
        assert b0_diff.mean().item() < 5e-3 and b0_cos > 0.999, f"Step {step} BOTH blk0_H: mean={b0_diff.mean().item()}, cos={b0_cos}"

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
