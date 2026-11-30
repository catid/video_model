"""Unit, Parity, Composition, Lifecycle, & Blackwell `sm_103` Spill/SMEM Tests for
`gb300_speedup_lab/fp8_trunk/gluon_mxfp8_s15c_sm103.py` (Wave-13 MXFP8 TMA + Persistent RMSNorm Bwd + Fast Dispatch).
"""

from __future__ import annotations

import copy
import inspect
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from second_opt.vos import fp8_linear as _so_fp8l
from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos import nvfp4_qkv as _so_nv4q
from second_opt.vos.fp8_linear import FP8Linear, convert_to_fp8_linear, set_fp8_enabled
from second_opt.vos.models import VOSHybridBlock
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import set_all_nvfp4_enabled

from gb300_speedup_lab.fp8_trunk import fused_relu2_mxfp8 as _fr2
from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as _g9
from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as _w13
from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_fp8_hpre_opt2 as _opt2
from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as _g_sm103


_NEED_SM103 = pytest.mark.skipif(
    not _w13.is_wave13_mxfp8_sm103_available(),
    reason="Requires live Blackwell sm_103+ CUDA GPU with Triton 3.9 Gluon TMA",
)


def _build_5block_trunk(
    device: torch.device,
    *,
    d_model: int = 512,
    d_ff: int = 1536,
    seed: int = 123,
    min_m: int = 128,
) -> nn.Module:
    """Build realistic 5-block hybrid trunk (`H, G, H, A, A`) with FP32 master weights,
    MXFP8 on `blocks[0]` QKV + `blocks[3,4]` AsymKV + `blocks[4]` MLP, and NVFP4 on `blocks[0..3]` MLPs + `blocks[1,2]` QKV.
    """
    torch.manual_seed(seed)
    kinds = ("H", "G", "H", "A", "A")
    blocks = nn.ModuleList()
    for kind in kinds:
        blk = VOSHybridBlock(
            d_model=d_model,
            d_ff=d_ff,
            kind=kind,
            l_cache=(4, 16, 16),
            head_dim=128 if d_model >= 512 else 64,
            mlp_type="relu2",
            kernel_groups=64 if d_model >= 512 else 32,
            short_conv_mode="separable",
            spatial_temporal_mode="2d_plus_1d_bidir",
            film_mode="none",
            use_3d_rope=True,
            temporal_rope=False,
            rope_mode="2d_spatial",
            fov_norm_rope=True,
            asym_kv_pool=True,
            asym_kv_min_hw=16,
            use_value_resid=True,
            drop_path=0.0,
        )
        blocks.append(blk)

    class _MiniTrunk(nn.Module):
        def __init__(self, blks: nn.ModuleList):
            super().__init__()
            self.blocks = blks

        def iter_matrix_blocks(self):
            for idx, blk in enumerate(self.blocks):
                yield idx, f"blocks.{idx}", blk

        def forward(self, x: torch.Tensor, thw: tuple[int, int, int], n_prefix: int = 8, use_ckpt: bool = False):
            # Real `VOSHybridBlock` API: 5D `[B, T, H, W, C]` body + `registers` prefix for non-'H' blocks
            # (returns `(x_out, reg_out)`); 'H' blocks pass the registers through unchanged.
            B, L, C = x.shape
            T, H, W = thw
            regs = x[:, :n_prefix]
            body = x[:, n_prefix:].reshape(B, T, H, W, C)
            for blk in self.blocks:
                def _run(b_in, r_in, blk=blk):
                    if blk.kind == "H":
                        return blk(b_in), r_in
                    out = blk(b_in, registers=r_in)
                    return out[0], out[1]

                if use_ckpt and self.training:
                    body, regs = grad_checkpoint(_run, body, regs, use_reentrant=False)
                else:
                    body, regs = _run(body, regs)
            return torch.cat([regs, body.reshape(B, T * H * W, C)], dim=1)

    model = _MiniTrunk(blocks).to(device=device, dtype=torch.float32)
    for blk in model.blocks:
        blk._enable_crossblock_l2 = True
    convert_to_fp8_linear(model, "mxfp8", min_m=min_m, min_dim=min(256, d_model))
    _so_nv4m.enable_nvfp4_mlp(model, skip_last_n_blocks=1, min_m=min_m, min_dim=256, use_rht=True, use_bwd_sr=True)
    _so_nv4q.enable_nvfp4_qkv(model, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=min_m, use_rht=True, use_bwd_sr=True)
    return model



def _assert_within_bf16_ulp(ref: torch.Tensor, got: torch.Tensor) -> None:
    """Persistent multi-row kernels reduce in a different order than `second_opt`, so a BF16 output may differ by
    one rounding step: require |diff| <= 1 BF16 ulp (2^-7 relative, + tiny abs floor) everywhere."""
    r, g_ = ref.float(), got.float()
    bound = r.abs() * 2.0**-7 + 1e-3
    worst = ((r - g_).abs() - bound).max().item()
    assert worst <= 0.0, f"max |diff| exceeds 1 bf16 ulp by {worst}"

# =============================================================================
# 1. CPU Static Hygiene, FakeTensor, CPU Fallback, & Patcher Lifecycle Tests
# =============================================================================

def test_static_hygiene_and_public_autocast_registration():
    src_path = Path(inspect.getfile(_w13))
    src = src_path.read_text(encoding="utf-8")
    for forbidden in ("QuACK", "SAM 2.1", "DINOv3", "gpt-6-astra", "torch.library._defs", "register_autocast", "_C._dispatch"):
        assert forbidden not in src, f"Forbidden token {forbidden!r} found in {src_path}"

    assert 'torch.library.Library("gb300_w13_sm103", "IMPL")' in src
    for op_name in (
        "mxfp8_quant_tma_v1",
        "mxfp8_quant_packed2_tma_v1",
        "mxfp8_bhld_to_blc_tma_v1",
        "mxfp8_relu2_fwd_tma_v1",
        "mxfp8_relu2_bwd_tma_v1",
        "add_rmsnorm_mxfp8_tma_v1",
        "rmsnorm_bwd_multi_fast_v1",
        "rmsnorm_bwd_asym_kv_dsum_fast_v1",
    ):
        assert hasattr(torch.ops.gb300_w13_sm103, op_name), f"Missing custom op gb300_w13_sm103::{op_name}"


def test_fake_tensor_non_aliasing_and_zero_size():
    with FakeTensorMode():
        x = torch.empty((130, 256), dtype=torch.bfloat16)
        x2 = torch.empty((130, 256), dtype=torch.bfloat16)
        w = torch.empty((256,), dtype=torch.float32)
        rstd = torch.empty((130,), dtype=torch.float32)
        bhld = torch.empty((2, 4, 65, 64), dtype=torch.bfloat16)

        # 1. mxfp8_quant_tma_v1
        outs = torch.ops.gb300_w13_sm103.mxfp8_quant_tma_v1(x, False, True, True)
        assert outs[0].shape == (160, 256) and outs[0].dtype == torch.float8_e4m3fn
        assert outs[1].shape == (256, 8) and outs[1].dtype == torch.float8_e8m0fnu
        assert outs[2].shape == (256, 160) and outs[2].dtype == torch.float8_e4m3fn
        assert outs[3].shape == (256, 8) and outs[3].dtype == torch.float8_e8m0fnu
        assert all(o._base is not x for o in outs)

        # Zero-size R==0
        z = torch.empty((0, 256), dtype=torch.bfloat16)
        z_outs = torch.ops.gb300_w13_sm103.mxfp8_quant_tma_v1(z, False, True, True)
        assert z_outs[0].shape == (0, 256) and z_outs[2].shape == (256, 0)

        # 2. mxfp8_quant_packed2_tma_v1 (axis=0 and axis=1)
        p0 = torch.ops.gb300_w13_sm103.mxfp8_quant_packed2_tma_v1(x, x2, 0, False, True, True)
        assert p0[0].shape == (288, 256) and p0[2].shape == (256, 288)
        p1 = torch.ops.gb300_w13_sm103.mxfp8_quant_packed2_tma_v1(x, x2, 1, False, True, True)
        assert p1[0].shape == (160, 512) and p1[2].shape == (512, 160)

        # 3. mxfp8_bhld_to_blc_tma_v1
        bo = torch.ops.gb300_w13_sm103.mxfp8_bhld_to_blc_tma_v1(bhld, True)
        assert bo[0].shape == (160, 256) and bo[2].shape == (256, 160)

        # 4. mxfp8_relu2_fwd_tma_v1 & bwd
        rf = torch.ops.gb300_w13_sm103.mxfp8_relu2_fwd_tma_v1(x, True)
        assert rf[0].shape == (160, 256) and rf[2].shape == (256, 160)
        rb = torch.ops.gb300_w13_sm103.mxfp8_relu2_bwd_tma_v1(x, x2, True)
        assert rb[0].shape == (160, 256) and rb[2].shape == (256, 160)

        # 5. add_rmsnorm_mxfp8_tma_v1
        rn = torch.ops.gb300_w13_sm103.add_rmsnorm_mxfp8_tma_v1(x, x2, w, 1e-6, True, False, True)
        assert rn[0].shape == (130, 256) and rn[1].shape == (0,) and rn[2].shape == (130,)
        assert rn[3].shape == (160, 256) and rn[5].shape == (256, 160)
        assert all(o._base is not x for o in rn)

        # 6. rmsnorm_bwd_multi_fast_v1
        dx, dw = torch.ops.gb300_w13_sm103.rmsnorm_bwd_multi_fast_v1(
            x, w, x2, x2, x2, x2, x2, rstd, True, True, False, True
        )
        assert dx.shape == (130, 256) and dw.shape == (256,)
        assert dx._base is not x and dw._base is not w

        # 7. rmsnorm_bwd_asym_kv_dsum_fast_v1
        dx_a, dw_a = torch.ops.gb300_w13_sm103.rmsnorm_bwd_asym_kv_dsum_fast_v1(
            x, w, rstd, x2, x2, x2, x2, True, True, True, True, 2, 65, 1, 2, 8, 4, 2
        )
        assert dx_a.shape == (130, 256) and dw_a.shape == (256,)


def test_cpu_fallback_all_ops():
    torch.manual_seed(7)
    x = torch.randn((32, 64), dtype=torch.bfloat16)
    res = torch.randn((32, 64), dtype=torch.bfloat16)
    w = torch.ones((64,), dtype=torch.float32)

    q_r, s_r, q_c, s_c = torch.ops.gb300_w13_sm103.mxfp8_quant_tma_v1(x, False, True, True)
    assert q_r.shape == (32, 64) and q_c.shape == (64, 32)

    rf = torch.ops.gb300_w13_sm103.mxfp8_relu2_fwd_tma_v1(x, True)
    assert rf[0].shape == (32, 64)

    rb = torch.ops.gb300_w13_sm103.mxfp8_relu2_bwd_tma_v1(x, res, True)
    assert rb[0].shape == (32, 64)

    rn = torch.ops.gb300_w13_sm103.add_rmsnorm_mxfp8_tma_v1(x, res, w, 1e-6, True, False, True)
    assert rn[0].shape == (32, 64) and rn[2].shape == (32,)

    dx, dw = torch.ops.gb300_w13_sm103.rmsnorm_bwd_multi_fast_v1(
        rn[0], w, res, res, res, res, res, rn[2], False, False, False, True
    )
    assert dx.shape == (32, 64) and dw.shape == (64,)


def test_patch_unpatch_idempotency_and_param_invariance_cpu():
    for with_gluon_opt2 in (False, True):
        model = _build_5block_trunk(torch.device("cpu"), d_model=256, seed=11)
        _g9.patch_trunk_gen9_q1_v2(model)
        if with_gluon_opt2:
            _g_sm103.patch_trunk_gluon_sm103(model)
            _opt2.patch_trunk_gluon_opt2_fp8_hpre(model)

        orig_param_ids = {n: id(p) for n, p in model.named_parameters()}
        orig_sd_keys = list(model.state_dict().keys())
        orig_qkv_ids = [
            (id(b.mixer.wq.weight), id(b.mixer.wk.weight), id(b.mixer.wv.weight))
            for b in model.blocks
        ]
        orig_apply_fns = [b._apply_norm2_mlp_pair for b in model.blocks]
        orig_norm1_fns = [b._run_norm1_qkv_pending for b in model.blocks]

        r1 = _w13.patch_trunk_wave13_mxfp8_sm103(model)
        assert r1["blocks_patched"] == 5
        assert r1["fa3d_patched"] == 2
        assert r1["fp8_linears_patched"] > 0

        # Idempotent second patch
        r2 = _w13.patch_trunk_wave13_mxfp8_sm103(model)
        assert r2 == r1

        # Parameter IDs, separate wq/wk/wv, FP8Linear classes, state_dict keys strictly unchanged
        assert {n: id(p) for n, p in model.named_parameters()} == orig_param_ids
        assert list(model.state_dict().keys()) == orig_sd_keys
        for blk, (iq, ik, iv) in zip(model.blocks, orig_qkv_ids):
            assert isinstance(blk.mixer.wq, FP8Linear)
            assert isinstance(blk.mixer.wk, FP8Linear)
            assert isinstance(blk.mixer.wv, FP8Linear)
            assert (id(blk.mixer.wq.weight), id(blk.mixer.wk.weight), id(blk.mixer.wv.weight)) == (iq, ik, iv)
            assert iq != ik and ik != iv

        # Toggle disable / enable
        n_dis = _w13.set_wave13_mxfp8_enabled(model, False)
        assert n_dis == r1["blocks_patched"] + r1["fa3d_patched"] + r1["fp8_linears_patched"]
        assert all(not b._w13_mxfp8_enabled for b in model.blocks)
        _w13.set_wave13_mxfp8_enabled(model, True)
        assert all(b._w13_mxfp8_enabled for b in model.blocks)

        # Clean unpatch restores exact pre-Wave13 inner methods!
        u1 = _w13.unpatch_trunk_wave13_mxfp8_sm103(model)
        assert u1["blocks_unpatched"] == 5
        assert u1["fa3d_unpatched"] == 2
        assert u1["fp8_linears_unpatched"] == r1["fp8_linears_patched"]
        for b, f2, f1 in zip(model.blocks, orig_apply_fns, orig_norm1_fns):
            assert b._apply_norm2_mlp_pair == f2
            assert b._run_norm1_qkv_pending == f1
            assert not hasattr(b, "_w13_blk_patched")

        # Double unpatch is clean no-op
        u2 = _w13.unpatch_trunk_wave13_mxfp8_sm103(model)
        assert u2 == {"blocks_unpatched": 0, "fa3d_unpatched": 0, "fp8_linears_unpatched": 0}


# =============================================================================
# 2. Live GB300 (`sm_103`) Bit-Exact Kernel Parity Tests (Pillars 1 - 5)
# =============================================================================

@_NEED_SM103
@pytest.mark.parametrize(
    "shape,dtype,need_row,need_col",
    [
        ((130, 160), torch.bfloat16, True, True),
        ((192, 256), torch.bfloat16, True, True),
        ((128, 128), torch.bfloat16, True, False),
        ((256, 128), torch.bfloat16, False, True),
        ((64, 128), torch.bfloat16, True, True),        # fallback R < 128
        ((2048, 2048), torch.float32, True, True),      # direct FP32 master weight!
        ((7680, 2048), torch.float32, True, True),      # direct FP32 MLP weight!
        ((4616, 2048), torch.bfloat16, True, True),     # 384^2 T=8
        ((8200, 2048), torch.bfloat16, True, True),     # 512^2 B=1 T=8
    ],
)
def test_p1_mxfp8_quant_tma_bit_exact_gpu(shape, dtype, need_row, need_col):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(shape[0] * 31 + shape[1])
    x = torch.randn(shape, device=dev, dtype=dtype, generator=g) * 2.5

    ref = _g9._exec_gen9_mxfp8_quant_u32(x, False, need_row, need_col)
    got = _w13._exec_w13_mxfp8_quant(x, False, need_row, need_col)

    for r_t, g_t in zip(ref, got):
        assert r_t.shape == g_t.shape and r_t.dtype == g_t.dtype
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))


@_NEED_SM103
def test_p1_mxfp8_quant_edge_values_gpu():
    dev = torch.device("cuda")
    x = torch.zeros((160, 256), device=dev, dtype=torch.bfloat16)
    x[0, 0] = -0.0
    x[1, 32] = 1e-7
    x[2, 64] = -65000.0
    x[3, 96] = 65000.0
    ref = _g9._exec_gen9_mxfp8_quant_u32(x, False, True, True)
    got = _w13._exec_w13_mxfp8_quant(x, False, True, True)
    for r_t, g_t in zip(ref, got):
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))


@_NEED_SM103
@pytest.mark.parametrize(
    "shape,dtype,pack_axis",
    [
        ((256, 256), torch.float32, 0),
        ((2048, 2048), torch.float32, 0),
        ((130, 256), torch.bfloat16, 1),
        ((2048, 512), torch.bfloat16, 1),
    ],
)
def test_p1_mxfp8_packed2_tma_bit_exact_gpu(shape, dtype, pack_axis):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(77 + pack_axis)
    x0 = torch.randn(shape, device=dev, dtype=dtype, generator=g)
    x1 = torch.randn(shape, device=dev, dtype=dtype, generator=g)

    ref = _g9._exec_gen9_mxfp8_quant_packed2_u32(x0, x1, pack_axis, False, True, True)
    got = _w13._exec_w13_mxfp8_quant_packed2(x0, x1, pack_axis, False, True, True)
    for r_t, g_t in zip(ref, got):
        assert r_t.shape == g_t.shape
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))


@_NEED_SM103
@pytest.mark.parametrize("layout", ["blhd", "bhld"])
@pytest.mark.parametrize("dual_axis", [False, True])
def test_p1_mxfp8_bhld_to_blc_bit_exact_gpu(layout, dual_axis):
    dev = torch.device("cuda")
    B, H, L, D = 2, 16, 130, 128
    g = torch.Generator(device=dev).manual_seed(202)
    if layout == "blhd":
        x_blhd = torch.randn((B, L, H, D), device=dev, dtype=torch.bfloat16, generator=g)
        x_bhld = x_blhd.transpose(1, 2)
    else:
        x_bhld = torch.randn((B, H, L, D), device=dev, dtype=torch.bfloat16, generator=g)

    ref = _g9._gen9_exec_mxfp8_bhld_to_blc(x_bhld, dual_axis)
    got = _w13._exec_w13_mxfp8_bhld_to_blc(x_bhld, dual_axis)
    for r_t, g_t in zip(ref, got):
        assert r_t.shape == g_t.shape
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))


@_NEED_SM103
@pytest.mark.parametrize("shape", [(130, 256), (192, 384), (4616, 7680)])
@pytest.mark.parametrize("dual_axis", [False, True])
def test_p2_mxfp8_relu2_fwd_and_bwd_bit_exact_gpu(shape, dual_axis):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(shape[0] + shape[1])
    h = torch.randn(shape, device=dev, dtype=torch.bfloat16, generator=g) * 1.5
    da = torch.randn(shape, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    # Inject edge values (-0.0, +0.0, negative)
    h[0, 0] = -0.0
    h[0, 1] = 0.0
    h[0, 2] = -3.5

    ref_f = _fr2._mxfp8_relu2_fwd_quant_v1(h, dual_axis)
    got_f = _w13._exec_w13_mxfp8_relu2_fwd(h, dual_axis)
    for r_t, g_t in zip(ref_f, got_f):
        assert r_t.shape == g_t.shape
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))

    ref_b = _fr2._mxfp8_relu2_bwd_quant_v1(h, da, dual_axis)
    got_b = _w13._exec_w13_mxfp8_relu2_bwd(h, da, dual_axis)
    for r_t, g_t in zip(ref_b, got_b):
        assert r_t.shape == g_t.shape
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))


@_NEED_SM103
@pytest.mark.parametrize("shape", [(130, 256), (4616, 2048)])
@pytest.mark.parametrize("has_res", [False, True])
@pytest.mark.parametrize("dual_axis", [False, True])
def test_p3_add_rmsnorm_mxfp8_tma_bit_exact_gpu(shape, has_res, dual_axis):
    dev = torch.device("cuda")
    R, D = shape
    g = torch.Generator(device=dev).manual_seed(R + D)
    x = torch.randn((R, D), device=dev, dtype=torch.bfloat16, generator=g)
    res = torch.randn((R, D), device=dev, dtype=torch.bfloat16, generator=g)
    w = (1.0 + 0.1 * torch.randn((D,), device=dev, dtype=torch.float32, generator=g))

    ref = _so_nv4q._exec_rmsnorm_mxfp8_quant(x, res, w, 1e-6, has_res, False, dual_axis)
    got = _w13._exec_w13_add_rmsnorm_mxfp8(x, res, w, 1e-6, has_res, False, dual_axis)

    if has_res:
        assert torch.equal(ref[0], got[0])
    assert torch.allclose(ref[2], got[2], atol=1e-6, rtol=1e-6)
    # Exact BF16-rounding stats -> 100.0% bit-exact FP8 & E8M0 outputs!
    for idx in (3, 4, 5, 6):
        assert ref[idx].shape == got[idx].shape
        assert torch.equal(ref[idx].view(torch.uint8), got[idx].view(torch.uint8))


@_NEED_SM103
@pytest.mark.parametrize("n_dy", [1, 2, 3, 4])
@pytest.mark.parametrize("has_dsum", [False, True])
def test_p4_rmsnorm_bwd_multi_parity_gpu(n_dy, has_dsum):
    dev = torch.device("cuda")
    N, D = 2050, 2048
    g = torch.Generator(device=dev).manual_seed(n_dy * 13 + int(has_dsum))
    x = torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g)
    w = 1.0 + 0.1 * torch.randn((D,), device=dev, dtype=torch.float32, generator=g)
    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    dys = [torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g) for _ in range(4)]
    dsum = torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g)

    dx_ref, dw_ref = _so_nv4q._exec_rmsnorm_bwd_multi(
        x, w, dys[0], dys[1], dys[2], dys[3], dsum, rstd, n_dy >= 2, n_dy >= 3, n_dy >= 4, has_dsum
    )
    dx_got, dw_got = _w13._exec_w13_rmsnorm_bwd_multi(
        x, w, dys[0], dys[1], dys[2], dys[3], dsum, rstd, n_dy >= 2, n_dy >= 3, n_dy >= 4, has_dsum
    )
    assert torch.allclose(dx_ref, dx_got, atol=2e-2, rtol=1e-2)
    assert torch.allclose(dw_ref, dw_got, atol=2e-2, rtol=1e-2)
    _assert_within_bf16_ulp(dx_ref, dx_got)


@_NEED_SM103
@pytest.mark.parametrize(
    "B,n_prefix,T,H,W,stride",
    [
        (2, 8, 4, 32, 32, 2),   # 512^2
        (1, 8, 4, 40, 40, 2),   # 640^2
        (2, 4, 3, 17, 19, 2),   # odd boundary cnt_y / cnt_x
    ],
)
@pytest.mark.parametrize("flags", [(True, True, True, True), (True, True, False, False), (False, True, True, True)])
def test_p4_rmsnorm_bwd_asym_kv_parity_gpu(B, n_prefix, T, H, W, stride, flags):
    dev = torch.device("cuda")
    has_q, has_k, has_v, has_dsum = flags
    D = 512
    L = n_prefix + T * H * W
    M = B * L
    Hk, Wk = _so_fp8l._ceil_div(H, stride), _so_fp8l._ceil_div(W, stride)
    L_kv = n_prefix + H * W + max(0, T - 1) * Hk * Wk
    M_kv = B * L_kv

    g = torch.Generator(device=dev).manual_seed(H * 17 + W)
    x = torch.randn((M, D), device=dev, dtype=torch.bfloat16, generator=g)
    w = 1.0 + 0.1 * torch.randn((D,), device=dev, dtype=torch.float32, generator=g)
    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    dh_q = torch.randn((M, D), device=dev, dtype=torch.bfloat16, generator=g)
    dh_k = torch.randn((M_kv, D), device=dev, dtype=torch.bfloat16, generator=g)
    dh_v = torch.randn((M_kv, D), device=dev, dtype=torch.bfloat16, generator=g)
    dsum = torch.randn((M, D), device=dev, dtype=torch.bfloat16, generator=g)

    dx_ref, dw_ref = _so_nv4q._exec_rmsnorm_bwd_asym_kv_dsum(
        x, w, rstd, dh_q, dh_k, dh_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
    )
    dx_got, dw_got = _w13._exec_w13_rmsnorm_bwd_asym_kv_dsum(
        x, w, rstd, dh_q, dh_k, dh_v, dsum, has_q, has_k, has_v, has_dsum, B, L, n_prefix, T, H, W, stride
    )
    _assert_within_bf16_ulp(dx_ref, dx_got)
    assert torch.allclose(dw_ref, dw_got, atol=2e-2, rtol=1e-2)


@_NEED_SM103
def test_p5_nvfp4_fast_dispatch_all_site_alignments_gpu():
    """Verify Pillar 5 C-cached dispatch is 100% bit-exact across ALL `site_idx = 0..7` (aligned & unaligned slot ptrs!)."""
    dev = torch.device("cuda")
    ring_ref = _so_nv4m.create_nvfp4_amax_ring(dev)
    for s in range(_so_nv4m.NVFP4_RING_NUM_SITES):
        ring_ref[s, :5] = torch.tensor([6.0 + s], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(ring_ref, s)
    ring_got = ring_ref.clone()
    for s in range(_so_nv4m.NVFP4_RING_NUM_SITES):
        _so_nv4m._mark_ring_site_seeded(ring_got, s)

    g = torch.Generator(device=dev).manual_seed(55)
    empty = torch.empty((0,), device=dev, dtype=torch.bfloat16)
    for site_idx in range(_so_nv4m.NVFP4_RING_NUM_SITES):
        dt = torch.float32 if (site_idx % 2 == 0) else torch.bfloat16
        x = torch.randn((256, 256), device=dev, dtype=dt, generator=g)
        ref = _so_nv4m._nvfp4_single_load_delayed_v1(
            x, empty, ring_ref, site_idx, 1.5, 0, True, False, False, 0, True, True, False
        )
        got = _w13._w13_exec_nvfp4_quant_delayed_fast(
            x, empty, ring_got, site_idx, 1.5, 0, True, False, False, 0, True, True, False, use_gluon_v2=False
        )
        for r_t, g_t in zip(ref, got):
            assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))
        assert torch.equal(ring_ref[site_idx], ring_got[site_idx])


# =============================================================================
# 3. Full 5-Block FP32 Trunk Parity, Lifecycle, Autocast, Compile, CUDAGraph, & Spill Audit
# =============================================================================

@_NEED_SM103
@pytest.mark.parametrize("with_gluon_opt2", [False, True])
def test_trunk_fp32_parity_lifecycle_and_grad_ckpt_gpu(with_gluon_opt2):
    """Verify exact Step-0 parity on 5-block (`H, G, H, A, A`) FP32 master-weight trunk in BOTH:
    - Pure-lossless `gen9_q1_v2` mode (`with_gluon_opt2=False`, `0` HOLD Gluon!), AND
    - `79a303c + e4f7ebb` mode (`with_gluon_opt2=True`),
    plus `grad_checkpoint=True`, `no_grad()` immutability, BF16 cooldown, `eval()`, and `unpatch`.
    """
    dev = torch.device("cuda")
    B, T, H, W, n_pre, D = 2, 2, 16, 16, 8, 512
    L = n_pre + T * H * W
    thw = (T, H, W)

    m_ref = _build_5block_trunk(dev, d_model=D, seed=42, min_m=128)
    m_new = copy.deepcopy(m_ref)

    _g9.patch_trunk_gen9_q1_v2(m_ref)
    _g9.patch_trunk_gen9_q1_v2(m_new)
    if with_gluon_opt2:
        _g_sm103.patch_trunk_gluon_sm103(m_ref)
        _opt2.patch_trunk_gluon_opt2_fp8_hpre(m_ref)
        _g_sm103.patch_trunk_gluon_sm103(m_new)
        _opt2.patch_trunk_gluon_opt2_fp8_hpre(m_new)

    rep = _w13.patch_trunk_wave13_mxfp8_sm103(m_new)
    assert rep["blocks_patched"] == 5 and rep["fa3d_patched"] == 2

    # Turn off stochastic rounding on Step-0 determinism parity test
    for m in (m_ref, m_new):
        for b in m.blocks:
            b._nvfp4_qkv_use_bwd_sr = False
            if hasattr(b.mlp, "_nvfp4_use_bwd_sr"):
                b.mlp._nvfp4_use_bwd_sr = False

    g = torch.Generator(device=dev).manual_seed(999)
    x0 = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g)
    dy = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.1

    # Step 0 + Step 1 (delayed rings seeded!)
    for step in range(2):
        xr = x0.clone().detach().requires_grad_(True)
        xn = x0.clone().detach().requires_grad_(True)
        m_ref.zero_grad(set_to_none=True)
        m_new.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yr = m_ref(xr, thw=thw, n_prefix=n_pre)
            yn = m_new(xn, thw=thw, n_prefix=n_pre)

        fwd_diff = (yr.float() - yn.float()).abs().max().item()
        assert fwd_diff <= 1e-4, f"Step {step} FWD mismatch (with_gluon_opt2={with_gluon_opt2}): {fwd_diff}"

        yr.backward(dy)
        yn.backward(dy)
        dx_diff = (xr.grad.float() - xn.grad.float()).abs().max().item()
        assert dx_diff <= 2e-2, f"Step {step} dx mismatch: {dx_diff}"
        for (nr, pr), (_, pn) in zip(m_ref.named_parameters(), m_new.named_parameters()):
            assert pr.grad is not None and pn.grad is not None, f"Missing grad on {nr}"
            assert torch.isfinite(pn.grad).all(), f"Non-finite grad on {nr}"
            assert torch.allclose(pr.grad.float(), pn.grad.float(), atol=5e-2, rtol=5e-2), f"Grad mismatch on {nr}"

    # grad_checkpoint=True single-rotation & finite grads
    m_new.zero_grad(set_to_none=True)
    x_ck = x0.clone().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ck = m_new(x_ck, thw=thw, n_prefix=n_pre, use_ckpt=True)
    y_ck.backward(dy)
    assert torch.isfinite(x_ck.grad).all()

    # no_grad() ring immutability + eval()
    rings_before = [
        b.mlp._nvfp4_amax_ring.clone()
        for b in m_new.blocks
        if getattr(b.mlp, "_nvfp4_amax_ring", None) is not None
    ]
    m_new.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ev = m_new(x0, thw=thw, n_prefix=n_pre)
    assert torch.isfinite(y_ev).all()
    rings_after = [
        b.mlp._nvfp4_amax_ring
        for b in m_new.blocks
        if getattr(b.mlp, "_nvfp4_amax_ring", None) is not None
    ]
    for rb, ra in zip(rings_before, rings_after):
        assert torch.equal(rb, ra), "no_grad() mutated NVFP4 amax ring!"

    # Step-90% BF16 cooldown compliance
    m_new.train()
    set_fp8_enabled(m_new, False)
    set_all_nvfp4_enabled(m_new, False)
    x_cd = x0.clone().detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_cd = m_new(x_cd, thw=thw, n_prefix=n_pre)
    y_cd.backward(dy)
    assert torch.isfinite(y_cd).all() and torch.isfinite(x_cd.grad).all()

    # Clean unpatch
    set_fp8_enabled(m_new, True)
    set_all_nvfp4_enabled(m_new, True)
    unp = _w13.unpatch_trunk_wave13_mxfp8_sm103(m_new)
    assert unp["blocks_unpatched"] == 5 and unp["fa3d_unpatched"] == 2


@_NEED_SM103
def test_asym_kv_partial_grad_k_only_and_v_only_gpu():
    """Regression check for `sw_5d` packed KV scale unpacking when only `grad_k` or only `grad_v` is present."""
    dev = torch.device("cuda")
    B, n_pre, T, H, W, D, stride = 2, 8, 2, 16, 16, 512, 2
    L = n_pre + T * H * W
    g = torch.Generator(device=dev).manual_seed(321)
    x = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g)
    res = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g)
    nw = torch.ones((D,), device=dev, dtype=torch.float32)
    wq = torch.randn((D, D), device=dev, dtype=torch.float32, generator=g) * 0.02
    wk = torch.randn((D, D), device=dev, dtype=torch.float32, generator=g) * 0.02
    wv = torch.randn((D, D), device=dev, dtype=torch.float32, generator=g) * 0.02

    for branch in ("k_only", "v_only"):
        xr = x.clone().requires_grad_(True)
        rr = res.clone().requires_grad_(True)
        nwr = nw.clone().requires_grad_(True)
        wqr, wkr, wvr = wq.clone().requires_grad_(True), wk.clone().requires_grad_(True), wv.clone().requires_grad_(True)
        _, _, kr, vr = _g9.gen9_q1_v2_add_rmsnorm_asym_kv_mxfp8(
            xr, rr, nwr, wqr, wkr, wvr, thw=(T, H, W), n_prefix_tokens=n_pre, stride=stride, use_packed_kv_fwd=False
        )
        (kr.sum() if branch == "k_only" else vr.sum()).backward()

        xn = x.clone().requires_grad_(True)
        rn = res.clone().requires_grad_(True)
        nwn = nw.clone().requires_grad_(True)
        wqn, wkn, wvn = wq.clone().requires_grad_(True), wk.clone().requires_grad_(True), wv.clone().requires_grad_(True)
        _, _, kn, vn = _w13._W13AsymKVMXFP8Fn.apply(
            xn.reshape(B * L, D), rn.reshape(B * L, D), nwn, wqn, wkn, wvn,
            B, L, n_pre, T, H, W, stride, 1e-6, False,
            True, True, True, True, True, True,
        )
        (kn.sum() if branch == "k_only" else vn.sum()).backward()
        assert torch.allclose(xr.grad.float(), xn.grad.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(nwr.grad.float(), nwn.grad.float(), atol=2e-2, rtol=2e-2)


@_NEED_SM103
def test_autocast_float64_preservation_compile_cudagraph_and_hooks_gpu():
    dev = torch.device("cuda")
    # 1. AutocastCUDA casts FP32 -> BF16 but preserves float64!
    x32 = torch.randn((160, 256), device=dev, dtype=torch.float32)
    w32 = torch.ones((256,), device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_sum, _, _, _, _, _, _ = torch.ops.gb300_w13_sm103.add_rmsnorm_mxfp8_tma_v1(
            x32, x32, w32, 1e-6, True, False, True
        )
        assert x_sum.dtype == torch.bfloat16
        x64 = torch.randn((32, 64), device=dev, dtype=torch.float64)
        w64 = torch.ones((64,), device=dev, dtype=torch.float64)
        rstd64 = torch.ones((32,), device=dev, dtype=torch.float64)
        dx64, _ = torch.ops.gb300_w13_sm103.rmsnorm_bwd_multi_fast_v1(
            x64, w64, x64, x64, x64, x64, x64, rstd64, False, False, False, False
        )
        assert dx64.dtype == torch.float64

    # 2. Live Triton launch hook bypass + equal_to_1 (num_r=1, num_c=1)
    x128 = torch.randn((128, 128), device=dev, dtype=torch.bfloat16)
    hits = []
    import triton

    def _enter_hook(_meta):
        hits.append(1)

    triton.knobs.runtime.launch_enter_hook = _enter_hook
    try:
        q_r, _, _, _ = _w13._exec_w13_mxfp8_quant(x128, False, True, True)
        assert q_r.shape == (128, 128)
        assert len(hits) >= 1, "Triton launch hook was bypassed!"
    finally:
        triton.knobs.runtime.launch_enter_hook = None

    # 3. torch.compile(fullgraph=True)
    def _fn(a, b, w):
        x_sum, _, rstd, qr, _, _, _ = torch.ops.gb300_w13_sm103.add_rmsnorm_mxfp8_tma_v1(
            a, b, w, 1e-6, True, False, True
        )
        return x_sum, rstd, qr

    compiled = torch.compile(_fn, fullgraph=True)
    xb = torch.randn((256, 256), device=dev, dtype=torch.bfloat16)
    rb = torch.randn((256, 256), device=dev, dtype=torch.bfloat16)
    wb = torch.ones((256,), device=dev, dtype=torch.float32)
    o_e = _fn(xb, rb, wb)
    o_c = compiled(xb, rb, wb)
    assert torch.equal(o_e[0], o_c[0]) and torch.equal(o_e[2].view(torch.uint8), o_c[2].view(torch.uint8))

    # 4. CUDAGraph capture / replay
    g_in = torch.randn((256, 256), device=dev, dtype=torch.bfloat16)
    # Warmup
    _w13._exec_w13_mxfp8_quant(g_in, False, True, True)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cg_out = _w13._exec_w13_mxfp8_quant(g_in, False, True, True)
    g_in.normal_()
    cg.replay()
    ref_cg = _w13._exec_w13_mxfp8_quant(g_in, False, True, True)
    assert torch.equal(cg_out[0].view(torch.uint8), ref_cg[0].view(torch.uint8))
    assert torch.equal(cg_out[2].view(torch.uint8), ref_cg[2].view(torch.uint8))


@_NEED_SM103
@pytest.mark.parametrize("shape", [(130, 192), (192, 256), (512, 512)])
@pytest.mark.parametrize("fm", [0, 1, 2])
@pytest.mark.parametrize("use_sr", [False, True])
def test_p6_nvfp4_tmastore_bit_exact_gpu(shape, fm, use_sr):
    """Verify Pillar 6 `64B` TMA-store NVFP4 (`fm=0,1,2`) is 100.0% bit-exact vs `second_opt` across odd & aligned shapes."""
    if fm == 1 and use_sr:
        return  # ReLU^2 FWD never uses SR
    dev = torch.device("cuda")
    R, C = shape
    g = torch.Generator(device=dev).manual_seed(R * 19 + C + fm)
    x = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g) * 1.5
    da = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    ring_ref = _so_nv4m.create_nvfp4_amax_ring(dev)
    ring_ref[1, :5] = torch.tensor([12.0], dtype=torch.float32, device=dev).view(torch.int32)
    _so_nv4m._mark_ring_site_seeded(ring_ref, 1)
    ring_got = ring_ref.clone()
    _so_nv4m._mark_ring_site_seeded(ring_got, 1)

    ref = _so_nv4m._nvfp4_single_load_delayed_v1(
        x, da, ring_ref, 1, 1.5, fm, True, use_sr, False, 7777, True, True, False
    )
    got = _w13._w13_exec_nvfp4_quant_delayed_fast(
        x, da, ring_got, 1, 1.5, fm, True, use_sr, False, 7777, True, True, False
    )
    for r_t, g_t in zip(ref, got):
        assert r_t.shape == g_t.shape
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))
    assert torch.equal(ring_ref[1], ring_got[1])


@_NEED_SM103
@pytest.mark.parametrize("shape", [(130, 192), (512, 512)])
def test_p6_opt2_fwd_bwd_and_batched3_tmastore_bit_exact_gpu(shape):
    """Verify Pillar 6 `64B` TMA-store Opt-2 FWD/BWD and Batched-3 `dq/dk/dv` are 100.0% bit-exact!"""
    dev = torch.device("cuda")
    R, C = shape
    g = torch.Generator(device=dev).manual_seed(R * 23 + C)
    h = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g) * 1.5
    da = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    ring_ref = _so_nv4m.create_nvfp4_amax_ring(dev)
    for s in (_so_nv4m.SITE_A, _so_nv4m.SITE_DH):
        ring_ref[s, :5] = torch.tensor([24.0], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(ring_ref, s)
    ring_got = ring_ref.clone()
    for s in (_so_nv4m.SITE_A, _so_nv4m.SITE_DH):
        _so_nv4m._mark_ring_site_seeded(ring_got, s)

    # Opt-2 FWD
    rf = _opt2._exec_opt2_relu2_save_fp8_hpos(h, ring_ref, _so_nv4m.SITE_A, 1.5, 1.5, True, True, True, True, False)
    gf = _w13._w13_exec_opt2_relu2_fwd_tmastore(h, ring_got, _so_nv4m.SITE_A, 1.5, 1.5, True, True, True, True, False)
    for r_t, g_t in zip(rf, gf):
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))

    # Opt-2 BWD
    rb = _opt2._exec_opt2_dh_fp8_hpos(rf[5], rf[6], da, ring_ref, _so_nv4m.SITE_DH, 2.0, True, True, False, 9191, True, True, False)
    gb = _w13._w13_exec_opt2_dh_bwd_tmastore(gf[5], gf[6], da, ring_got, _so_nv4m.SITE_DH, 2.0, True, True, False, 9191, True, True, False)
    for r_t, g_t in zip(rb, gb):
        assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))

    # Batched-3 PACK_MODE=1 (requires C % 128 == 0)
    if C % 128 == 0:
        x0 = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g)
        x1 = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g)
        x2 = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g)
        qring_r = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        qring_r[_so_nv4q.QKV_SITE_DQKV, :5] = torch.tensor([10.0], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(qring_r, _so_nv4q.QKV_SITE_DQKV)
        qring_g = qring_r.clone()
        _so_nv4m._mark_ring_site_seeded(qring_g, _so_nv4q.QKV_SITE_DQKV)
        b3_ref = _so_nv4q._exec_nvfp4_batched3_delayed(
            x0, x1, x2, qring_r, _so_nv4q.QKV_SITE_DQKV, 2.0, 1, True, True, False, 4242, True, True
        )
        b3_got = _w13._w13_exec_nvfp4_batched3_tmastore(
            x0, x1, x2, qring_g, _so_nv4q.QKV_SITE_DQKV, 2.0, 1, True, True, False, 4242, True, True, False
        )
        for r_t, g_t in zip(b3_ref, b3_got):
            assert r_t.shape == g_t.shape
            assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))
        assert torch.equal(qring_r[_so_nv4q.QKV_SITE_DQKV], qring_g[_so_nv4q.QKV_SITE_DQKV])


@_NEED_SM103
def test_zero_spills_and_smem_bounds_all_compiled_kernels_gpu():
    """Verify EVERY compiled Wave-13 kernel has `0` register spills and `SMEM <= 99 KiB` on GB300 `sm_103`!"""
    dev = torch.device("cuda")
    # Trigger every Wave-13 kernel (BF16 + FP32 TMA quant, packed2, relu2 fwd/bwd, rmsnorm stats + tma48k, bwd multi, asymkv bwd)
    xb = torch.randn((512, 512), device=dev, dtype=torch.bfloat16)
    xf = torch.randn((512, 512), device=dev, dtype=torch.float32)
    wb = torch.ones((512,), device=dev, dtype=torch.float32)
    _w13._exec_w13_mxfp8_quant(xb, False, True, True)
    _w13._exec_w13_mxfp8_quant(xf, False, True, True)
    _w13._exec_w13_mxfp8_quant_packed2(xf, xf, 0, False, True, True)
    _w13._exec_w13_mxfp8_quant_packed2(xb, xb, 1, False, True, True)
    _w13._exec_w13_mxfp8_relu2_fwd(xb, True)
    _w13._exec_w13_mxfp8_relu2_bwd(xb, xb, True)
    xs, _, rs, _, _, _, _ = _w13._exec_w13_add_rmsnorm_mxfp8(xb, xb, wb, 1e-6, True, False, True)
    _w13._exec_w13_rmsnorm_bwd_multi(xs, wb, xb, xb, xb, xb, xb, rs, False, False, False, True)
    _w13._exec_w13_rmsnorm_bwd_multi(xs, wb, xb, xb, xb, xb, xb, rs, True, True, False, True)
    # AsymKV bwd
    B, n_pre, T, H, W, stride = 1, 8, 2, 16, 16, 2
    L = n_pre + T * H * W
    x_a = torch.randn((B * L, 512), device=dev, dtype=torch.bfloat16)
    rs_a = torch.ones((B * L,), device=dev, dtype=torch.float32)
    L_kv = n_pre + H * W + (T - 1) * (H // 2) * (W // 2)
    kv_a = torch.randn((B * L_kv, 512), device=dev, dtype=torch.bfloat16)
    _w13._exec_w13_rmsnorm_bwd_asym_kv_dsum(
        x_a, wb, rs_a, x_a, kv_a, kv_a, x_a, True, True, True, True, B, L, n_pre, T, H, W, stride
    )

    kernels = _w13.get_wave13_compiled_kernels()
    assert len(kernels) >= 8, f"Expected >= 8 compiled Wave-13 kernels, got {len(kernels)}"
    for key, ck in kernels.items():
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(getattr(ck, "metadata", None), "shared", 0))
        assert spills == 0, f"Register spill in Wave-13 kernel {key}: spills={spills}"
        assert smem <= 99 * 1024, f"SMEM > 99 KiB in Wave-13 kernel {key}: smem={smem} B"


# =============================================================================
# 4. Auditor Regression Tests (#962 3a-3c/4/5, #981 1/2/3/7/8, #983 2/3/4/6) — CPU first, then live GB300
# =============================================================================

import types as _types
import unittest.mock as _mock


def _cpu_nvfp4_mm_emulated(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
    """Deterministic CPU emulation of the NVFP4 `scaled_mm` (both operands carry the same RHT along K)."""
    a = _so_nv4m.dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob)
    b = _so_nv4m.dequantize_nvfp4_reference(b_fp4_t.t(), sb_blk, sb_glob)
    return (a.double() @ b.double().t()).to(dtype=output_dtype)


def test_981_1_ck_cache_refuses_constexpr_specialized_runtime_args_cpu():
    """#981-1: (a) NVFP4 Gluon kernels never specialize `sr_seed_u32` / `site_idx`; (b) the C-cache refuses ANY
    `CompiledKernel` whose runtime arg got constexpr-specialized (else `site_idx==1` gets baked for all sites)."""
    dns = {
        "_w13_nvfp4_tmastore_48k_kernel": {"sr_seed_u32"},
        "_w13_nvfp4_dh_bwd_tmastore_kernel": {"sr_seed_u32"},
        "_w13_nvfp4_batched3_tmastore_48k_kernel": {"site_idx", "sr_seed_u32"},
    }
    for name, want in dns.items():
        k = getattr(_w13, name)
        got = {p.name for p in k.params if p.do_not_specialize}
        assert want <= got, f"{name}: do_not_specialize={got}, expected {want}"

    def _fake_ck(sig_vals, consts=None):
        sig = {f"a{i}": v for i, v in enumerate(sig_vals)}
        return _types.SimpleNamespace(
            run=lambda *a: None, function=object(), packed_metadata=object(),
            src=_types.SimpleNamespace(signature=sig, constants=dict(consts or {})),
        )

    assert _w13._w13_ck_runtime_args_unspecialized(_fake_ck(["i32", "*fp32", "constexpr"]), 2)
    assert not _w13._w13_ck_runtime_args_unspecialized(_fake_ck(["i32", "constexpr", "constexpr"]), 2)
    assert not _w13._w13_ck_runtime_args_unspecialized(_fake_ck(["i32", "i32", "constexpr"], {(1,): 1}), 2)

    class _FakeJit:
        def __init__(self, ck):
            self.ck = ck

        def __getitem__(self, grid):
            return lambda *args, **kw: self.ck

    dev = torch.device("cpu")
    for spec_sig, expect_cached in ((["i32", "constexpr", "constexpr"], False), (["i32", "i32", "constexpr"], True)):
        _w13.clear_wave13_caches()
        key = ("w13_unit_ck", tuple(spec_sig))
        with _mock.patch.object(_w13, "_w13_has_triton_hooks", return_value=False):
            _w13._w13_fast_tma_launch(
                _FakeJit(_fake_ck(spec_sig)), key, ("aud",), (1,), (7, 1), (True,), {"X": True}, dev,
                skip_eq1_indices=(1,),
            )
            assert (key in _w13._W13_CK_CACHE) == expect_cached, f"sig={spec_sig}"
            _w13._w13_fast_triton_launch(
                _FakeJit(_fake_ck(spec_sig)), key + ("tri",), None, (1,), (7, 1), {"X": True}, dev,
                skip_eq1_indices=(1,),
            )
            assert ((key + ("tri",)) in _w13._W13_CK_CACHE) == expect_cached, f"triton sig={spec_sig}"
    _w13.clear_wave13_caches()


def test_981_2_add_rmsnorm_residual_shape_validated_before_tma_cpu():
    """#981-2: a mismatched residual must raise BEFORE the TMA fast path (which used to read OOB)."""
    x = torch.randn((128, 128), dtype=torch.bfloat16)
    res_bad = torch.randn((1, 128), dtype=torch.bfloat16)
    w = torch.ones((128,), dtype=torch.float32)

    def _boom(*a, **k):
        raise RuntimeError("TMA fast path launched with mismatched residual")

    with (
        _mock.patch.object(_w13, "_w13_can_use_tma_2d", return_value=True),
        _mock.patch.object(_w13, "_w13_fast_triton_launch", side_effect=_boom),
        _mock.patch.object(_w13, "_w13_fast_tma_launch", side_effect=_boom),
    ):
        with pytest.raises(ValueError, match="residual shape"):
            _w13._impl_w13_add_rmsnorm_mxfp8_tma(x, res_bad, w, 1e-6, True, False, True)
        with pytest.raises(ValueError, match="residual shape"):
            _w13._w13_exec_add_rmsnorm_nvfp4_2stage_fast(x, res_bad, w, 1e-6, True, True, True, True)
    # Matching residual still works on the CPU fallback
    out = _w13._impl_w13_add_rmsnorm_mxfp8_tma(x, x.clone(), w, 1e-6, True, False, True)
    assert out[0].shape == (128, 128)


@pytest.mark.parametrize("use_gluon_v2", [False, True])
@pytest.mark.parametrize("use_rht", [False, True])
def test_981_3_batched3_force_exact_amax_honored_cpu(use_gluon_v2, use_rht):
    """#981-3: `force_exact_amax=True` must use the CURRENT joint amax (not the historical ring slot) on all paths,
    and leave the caller's ring untouched."""
    torch.manual_seed(3)
    R, C = 128, 128
    xs = [torch.randn((R, C), dtype=torch.bfloat16) for _ in range(3)]
    xs[1][5, 7] = 3.0  # joint amax lives in x1
    ring = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))
    site = _so_nv4q.QKV_SITE_DQKV
    ring[site, :5] = torch.tensor([20.0], dtype=torch.float32).view(torch.int32)
    _so_nv4m._mark_ring_site_seeded(ring, site)
    ring_before = ring.clone()

    out = _w13._w13_exec_nvfp4_batched3_tmastore(
        xs[0], xs[1], xs[2], ring, site, 2.0, 1, use_rht, False, False, 0, True, True, True,
        use_gluon_v2=use_gluon_v2,
    )
    amax = max(float(t.float().abs().max()) for t in xs)
    mult = _w13._W13_EXACT_RHT_MULT if use_rht else 1.0
    s_exact = torch.tensor(amax, dtype=torch.float32) * torch.tensor(mult / _w13.NVFP4_MAX_PRODUCT, dtype=torch.float32)
    assert abs(float(out[4].reshape(-1)[0]) - float(s_exact)) <= 1e-6 * float(s_exact), (float(out[4]), float(s_exact))
    assert torch.equal(ring, ring_before), "force_exact batched3 mutated the caller's ring"
    # Delayed (force_exact=False) still uses the seeded ring slot
    out_d = _w13._w13_exec_nvfp4_batched3_tmastore(
        xs[0], xs[1], xs[2], ring, site, 2.0, 1, use_rht, False, False, 0, True, True, False,
        use_gluon_v2=use_gluon_v2,
    )
    assert abs(float(out_d[4].reshape(-1)[0]) - 20.0 * 2.0 / _w13.NVFP4_MAX_PRODUCT) < 1e-6


def test_962_3b_batched3_undersized_ring_rejected_cpu():
    """#962-3b/#983-3: an undersized ring (e.g. a `[5, 6]` MLP ring for QKV `s_idx=10`) must be rejected."""
    xs = [torch.randn((128, 128), dtype=torch.bfloat16) for _ in range(3)]
    small = torch.zeros((5, _so_nv4m.NVFP4_RING_SLOTS), dtype=torch.int32)
    small[:, :5] = torch.tensor([4.0], dtype=torch.float32).view(torch.int32)
    for s in range(5):
        _so_nv4m._mark_ring_site_seeded(small, s)
    with pytest.raises(ValueError, match="too small"):
        _w13._w13_exec_nvfp4_batched3_tmastore(
            xs[0], xs[1], xs[2], small, _so_nv4q.QKV_SITE_DQKV, 2.0, 1, True, False, False, 0, True, True, False,
        )
    src = inspect.getsource(_w13._w13_exec_nvfp4_batched3_tmastore)
    assert "amax_ring.numel() >= (s_idx + 1) * _so_nv4m.NVFP4_RING_SLOTS" in src


@pytest.mark.parametrize("x_req", [False, True])
def test_962_3a_packed_qkv_frozen_input_backward_and_cpu_capture_probe_cpu(x_req):
    """#962-3a/#983-2 + #962-4/#983-4: packed-WQKV fwd (`need_dx=False` saves a 1-D `(0,)` col weight) +
    unseeded `QKV_SITE_DQKV` bwd used to crash (`not enough values to unpack`), and the DQKV/WQKV seeding guards
    called `torch.cuda.is_current_stream_capturing()` unconditionally (raises on CPU-only hosts)."""
    torch.manual_seed(1)
    D = 128
    x = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=x_req)
    nw = torch.ones(D, dtype=torch.float32)
    wq = (torch.randn(D, D, dtype=torch.float32) * 0.1).requires_grad_(True)
    wk = (torch.randn(D, D, dtype=torch.float32) * 0.1).requires_grad_(True)
    wv = (torch.randn(D, D, dtype=torch.float32) * 0.1).requires_grad_(True)
    ring = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))
    ring[_so_nv4q.QKV_SITE_WQKV, :5] = torch.tensor([1.0], dtype=torch.float32).view(torch.int32)
    _so_nv4m._mark_ring_site_seeded(ring, _so_nv4q.QKV_SITE_WQKV)

    assert _w13._w13_is_capturing(torch.empty(0)) is False  # never touches the CUDA runtime on CPU
    with _mock.patch.object(_g_sm103, "_nvfp4_scaled_mm_fast", side_effect=_cpu_nvfp4_mm_emulated):
        _, _, q, k, v = _w13._W13FastSharedQKVNVFP4Fn.apply(
            x, None, nw, wq, wk, wv, ring, 1e-6, False, True, False, True, False, False, True
        )
        gq, gk, gv = (torch.randn_like(t) for t in (q, k, v))
        torch.autograd.backward([q, k, v], [gq, gk, gv])

    # Dense reference (NVFP4 noise tolerance)
    xn = x.detach().float() * torch.rsqrt(x.detach().float().square().mean(-1, keepdim=True) + 1e-6)
    xn2 = xn.reshape(-1, D)
    for w_t, g_t in ((wq, gq), (wk, gk), (wv, gv)):
        assert w_t.grad is not None and torch.isfinite(w_t.grad).all()
        ref = g_t.float().reshape(-1, D).t() @ xn2
        rel = (w_t.grad.float() - ref).norm() / ref.norm()
        assert rel < 0.25, f"dW rel err {rel:.3f}"
    if x_req:
        assert x.grad is not None and torch.isfinite(x.grad).all()
    else:
        assert x.grad is None
    # DQKV seeded only after all three per-site dq/dk/dv quantizers seeded (CPU fallback seeds on post_max > 0)
    assert _so_nv4m._is_ring_site_seeded(ring, _so_nv4q.QKV_SITE_DQKV)


def _mlp_step_grads(use_ckpt: bool, use_opt2: bool, seed: int = 5):
    torch.manual_seed(seed)
    D, F = 128, 256
    x = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
    nw = (1.0 + 0.1 * torch.randn(D, dtype=torch.float32)).requires_grad_(True)
    w1 = (torch.randn(F, D, dtype=torch.float32) * 0.1).requires_grad_(True)
    w2 = (torch.randn(D, F, dtype=torch.float32) * 0.1).requires_grad_(True)
    dy = torch.randn(2, 64, D, dtype=torch.bfloat16)
    ring = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))

    def _f(xb, rb):
        return _w13._W13FastNVFP4MLPFn.apply(xb, rb, nw, w1, w2, ring, 1e-6, True, False, False, use_opt2, 2.2, True)

    with _mock.patch.object(_g_sm103, "_nvfp4_scaled_mm_fast", side_effect=_cpu_nvfp4_mm_emulated):
        if use_ckpt:
            xs, y = grad_checkpoint(_f, x, res, use_reentrant=False)
        else:
            xs, y = _f(x, res)
        torch.autograd.backward([y], [dy])
    return [t.grad.clone() for t in (x, res, nw, w1, w2)], y.detach().clone()


def _qkv_step_grads(use_ckpt: bool, seed: int = 9):
    torch.manual_seed(seed)
    D = 128
    x = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
    nw = (1.0 + 0.1 * torch.randn(D, dtype=torch.float32)).requires_grad_(True)
    ws = [(torch.randn(D, D, dtype=torch.float32) * 0.1).requires_grad_(True) for _ in range(3)]
    gs = [torch.randn(2, 64, D, dtype=torch.bfloat16) for _ in range(3)]
    ring = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))

    def _f(xb, rb):
        return _w13._W13FastSharedQKVNVFP4Fn.apply(
            xb, rb, nw, ws[0], ws[1], ws[2], ring, 1e-6, False, True, False, True, False, False, True
        )

    with _mock.patch.object(_g_sm103, "_nvfp4_scaled_mm_fast", side_effect=_cpu_nvfp4_mm_emulated):
        out = grad_checkpoint(_f, x, res, use_reentrant=False) if use_ckpt else _f(x, res)
        torch.autograd.backward(list(out[2:]), gs)
    return [t.grad.clone() for t in (x, res, nw, *ws)]


@pytest.mark.parametrize("use_opt2", [False, True])
def test_962_3c_ckpt_recompute_replays_cold_exact_choice_mlp_cpu(use_opt2):
    """#962-3c/#983-6: cold Step-0 `grad_checkpoint(use_reentrant=False)` recompute used to switch W1/A/W2 from the
    exact cold path (original fwd seeds the ring) to the delayed path -> grads != non-checkpointed grads."""
    g_ref, y_ref = _mlp_step_grads(False, use_opt2)
    g_ck, y_ck = _mlp_step_grads(True, use_opt2)
    assert torch.equal(y_ref, y_ck)
    for i, (a, b) in enumerate(zip(g_ref, g_ck)):
        assert torch.equal(a, b), f"grad[{i}] differs under checkpoint recompute: max {(a.float() - b.float()).abs().max()}"


def test_962_3c_ckpt_recompute_replays_cold_exact_choice_qkv_cpu():
    g_ref = _qkv_step_grads(False)
    g_ck = _qkv_step_grads(True)
    for i, (a, b) in enumerate(zip(g_ref, g_ck)):
        assert torch.equal(a, b), f"grad[{i}] differs under checkpoint recompute: max {(a.float() - b.float()).abs().max()}"


def test_962_3c_ckpt_cold_mask_self_clears_after_seeding_cpu():
    """The per-ring cold mask must clear once the original fwd sees seeded sites (else recompute stays exact forever)."""
    ring = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    sites = (_so_nv4m.SITE_W1, _so_nv4m.SITE_A)
    key = _so_nv4m._ring_key(ring)
    # A stale entry left by a GC'd ring at the same storage address is ignored (weakref identity check)
    stale_owner = torch.zeros(1)
    _w13._W13_CKPT_COLD_MASK[key] = (__import__("weakref").ref(stale_owner), 0b10)
    assert _w13._w13_ckpt_exact_site_mask(ring, sites, True) == 0
    assert _w13._W13_CKPT_COLD_MASK[key][1] == 0b101
    with _mock.patch.object(_so_nv4m, "_is_checkpoint_recomputing", return_value=True):
        assert _w13._w13_ckpt_exact_site_mask(ring, sites, True) == 0b101
        assert _w13._w13_ckpt_exact_site_mask(ring, sites, False) == 0
    for s in sites:
        _so_nv4m._mark_ring_site_seeded(ring, s)
    assert _w13._w13_ckpt_exact_site_mask(ring, sites, True) == 0
    assert key not in _w13._W13_CKPT_COLD_MASK
    with _mock.patch.object(_so_nv4m, "_is_checkpoint_recomputing", return_value=True):
        assert _w13._w13_ckpt_exact_site_mask(ring, sites, True) == 0


def test_962_5_asym_kv_bwd_geometry_validation_cpu():
    """#962-5: invalid AsymKV geometry / buffer sizes must raise instead of int32 div-by-zero / OOB gathers."""
    B, n_pre, T, H, W, s, D = 2, 4, 3, 6, 5, 2, 64
    Hk, Wk = _so_fp8l._ceil_div(H, s), _so_fp8l._ceil_div(W, s)
    L = n_pre + T * H * W
    L_kv = n_pre + H * W + (T - 1) * Hk * Wk
    M, M_kv = B * L, B * L_kv
    torch.manual_seed(4)
    x = torch.randn((M, D), dtype=torch.bfloat16)
    w = torch.ones((D,), dtype=torch.float32)
    rstd = torch.rsqrt(x.float().square().mean(-1) + 1e-6)
    dq = torch.randn((M, D), dtype=torch.bfloat16)
    dk = torch.randn((M_kv, D), dtype=torch.bfloat16)
    dv = torch.randn((M_kv, D), dtype=torch.bfloat16)
    ds = torch.randn((M, D), dtype=torch.bfloat16)
    f = _w13._impl_w13_rmsnorm_bwd_asym_kv_dsum_fast
    good = (x, w, rstd, dq, dk, dv, ds, True, True, True, True, B, L, n_pre, T, H, W, s)
    dx, dw = f(*good)
    dx_ref, dw_ref = _so_nv4q._exec_rmsnorm_bwd_asym_kv_dsum(*good)
    assert torch.allclose(dx.float(), dx_ref.float(), atol=1e-2, rtol=1e-2)

    def _bad(**kw):
        a = list(good)
        names = ["x", "w", "rstd", "dq", "dk", "dv", "ds", "hq", "hk", "hv", "hd", "B", "L", "n_pre", "T", "H", "W", "s"]
        for k_, v_ in kw.items():
            a[names.index(k_)] = v_
        return a

    for kw in (
        {"W": 0}, {"H": 0}, {"T": 0}, {"L": 0}, {"B": 0}, {"n_pre": -1},
        {"L": L + 1}, {"B": 1},
        {"dk": dk[:-1]}, {"dv": dv[:, :32]}, {"dq": dq[:-2]},
        {"rstd": rstd[: M - 1]}, {"ds": ds[:-1]},
    ):
        with pytest.raises(ValueError, match="AsymKV bwd"):
            f(*_bad(**kw))


def test_981_8_asym_kv_kernel_int64_loop_counter_cpu():
    """#981-8 (static): the persistent AsymKV bwd loop counter is `int64` (an `int32` `r_base += stride` wraps)."""
    src = inspect.getsource(_w13._w13_rmsnorm_bwd_asym_kv_br_kernel.fn)
    assert "pid.to(tl.int32)" not in src and "n_progs.to(tl.int32)" not in src
    assert "while r_base < M64" in src


def _unswizzle_e8m0(s_u8: torch.Tensor, num_r: int, num_c: int) -> torch.Tensor:
    """Invert Wave-13 MXFP8 `SWIZZLE_32_4_4` scale layout -> `[num_r*128, num_c*4]` (row, 32-wide block)."""
    return (
        s_u8.view(torch.uint8).reshape(num_r, num_c, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(num_r * 128, num_c * 4)
    )


def test_1053_5_mxfp8_cpu_fallback_native_e8m0_cpu():
    """#1053-5: the CPU fallback of `_exec_w13_mxfp8_quant` / packed2 must follow the same native-E8M0 semantics
    as the fixed Gluon kernel (NaN block -> 255, byte 0 decodes 2^-127) and stay bit-exact with gen9 elsewhere."""
    torch.manual_seed(15)
    y = torch.randn((64, 128), dtype=torch.float32) * 3.0
    y[0:32, 0:32] = float("nan")
    q_r, s_r, q_c, s_c = _w13._exec_w13_mxfp8_quant(y, False, True, True)
    ref = _g9._exec_gen9_mxfp8_quant_u32(y, False, True, True)
    sr, sr_ref = _unswizzle_e8m0(s_r, 1, 1), _unswizzle_e8m0(ref[1], 1, 1)
    sc, sc_ref = _unswizzle_e8m0(s_c, 1, 1), _unswizzle_e8m0(ref[3], 1, 1)
    assert torch.all(sr[0:32, 0] == 255) and torch.all(sc[0:32, 0] == 255)
    m_r = torch.ones_like(sr, dtype=torch.bool)
    m_r[0:32, 0] = False
    assert torch.equal(sr[m_r], sr_ref[m_r]) and torch.equal(sc[m_r], sc_ref[m_r])
    assert torch.equal(q_r[32:].view(torch.uint8), ref[0][32:].view(torch.uint8))
    # packed2 CPU fallback uses the same helper
    p_got = _w13._exec_w13_mxfp8_quant_packed2(y[:, :128].contiguous(), y[:, :128].contiguous(), 1, False, True, False)
    assert torch.all(_unswizzle_e8m0(p_got[1], 1, 2)[0:32, 0] == 255)
    # tiny block: q * native_decode(s) reproduces x
    xt = torch.full((32, 32), 2.0**-135, dtype=torch.float32)
    qt, st, _, _ = _w13._exec_w13_mxfp8_quant(xt, False, True, False)
    s_full = _unswizzle_e8m0(st, 1, 1).view(torch.float8_e8m0fnu).float()
    deq = qt.float()[:32, :32] * s_full[:32, :1]
    assert torch.equal(deq, xt)


def test_1053_8_can_use_tma_never_probes_capture_for_cpu_tensors_cpu():
    """#1053-8: `_w13_can_use_tma_2d` / `_w13_can_use_nvfp4_tmastore` must not call the CUDA capture probe for CPU
    tensors even when CUDA is available."""
    x = torch.zeros((256, 256), dtype=torch.bfloat16)

    def _raise():
        raise RuntimeError("CUDA capture probe called for a CPU tensor")

    with (
        _mock.patch("torch.cuda.is_available", return_value=True),
        _mock.patch("torch.cuda.is_current_stream_capturing", side_effect=_raise),
        _mock.patch.object(_so_nv4m, "_is_blackwell_cuda", return_value=True),
    ):
        _w13._W13_BLACKWELL_CACHE.clear()
        assert _w13._w13_can_use_tma_2d(x, 256, 256) is False
        assert _w13._w13_can_use_nvfp4_tmastore(x, 256, 256, True) is False
    _w13._W13_BLACKWELL_CACHE.clear()


@_NEED_SM103
def test_981_7_e8m0_nan_amax_and_native_decode_gpu():
    """#981-7: NaN block amax -> E8M0 255 (native NaN), and quantization uses the NATIVE decode of the stored byte
    (`0 -> 2^-127`) so `q * decode(s) ~= x` even for tiny blocks; all other bytes stay bit-exact with gen9."""
    dev = torch.device("cuda")
    R, C = 160, 256
    g = torch.Generator(device=dev).manual_seed(981)
    x = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g)
    x[32:64, 32:64] = float("nan")
    ref = _g9._exec_gen9_mxfp8_quant_u32(x, False, True, True)
    got = _w13._exec_w13_mxfp8_quant(x, False, True, True)
    nr, nc = _so_fp8l._ceil_div(_so_fp8l._pad_up(R, 32), 128), C // 128
    sr_ref, sr_got = _unswizzle_e8m0(ref[1], nr, nc), _unswizzle_e8m0(got[1], nr, nc)
    nan_blk = torch.zeros_like(sr_ref, dtype=torch.bool)
    nan_blk[32:64, 1] = True
    assert torch.all(sr_got[nan_blk] == 255), "NaN-amax row blocks must encode E8M0 255"
    assert torch.equal(sr_ref[~nan_blk], sr_got[~nan_blk])
    sc_ref, sc_got = _unswizzle_e8m0(ref[3], nc, nr), _unswizzle_e8m0(got[3], nc, nr)
    nan_cblk = torch.zeros_like(sc_ref, dtype=torch.bool)
    nan_cblk[32:64, 1] = True
    assert torch.all(sc_got[nan_cblk] == 255), "NaN-amax col blocks must encode E8M0 255"
    assert torch.equal(sc_ref[~nan_cblk], sc_got[~nan_cblk])
    rows_ok = torch.ones((ref[0].shape[0],), dtype=torch.bool, device=dev)
    rows_ok[32:64] = False
    assert torch.equal(ref[0].view(torch.uint8)[rows_ok], got[0].view(torch.uint8)[rows_ok])

    # Tiny blocks (ratio amax/448 is fp32-subnormal; byte 0 if the divide flushes): dequant with NATIVE E8M0.
    xt = torch.full((128, 128), 1e-37, device=dev, dtype=torch.bfloat16)
    q_r, s_r, _, _ = _w13._exec_w13_mxfp8_quant(xt, False, True, False)
    s_full = _unswizzle_e8m0(s_r.view(torch.uint8), 1, 1).view(torch.float8_e8m0fnu).float()  # native: 0 -> 2^-127
    deq = q_r.float().view(128, 4, 32) * s_full[:, :, None]
    rel = ((deq.reshape(128, 128) - xt.float()).abs() / xt.float()).max().item()
    assert torch.isfinite(s_full).all() and rel <= 0.125, f"tiny-block dequant rel err {rel}"


@_NEED_SM103
def test_981_1_nvfp4_tmastore_seed_eq1_and_site_idx_eq1_gpu():
    """#981-1: `sr_seed_u32 == 1` used to crash compilation (`'int' object has no attribute 'to'`) and a cold
    `site_idx == 1` batched3 compile was C-cached with `site_idx` baked in for every later site."""
    dev = torch.device("cuda")
    _w13.clear_wave13_caches()
    g = torch.Generator(device=dev).manual_seed(1)
    x = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, generator=g)
    da = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, generator=g)
    ring_ref = _so_nv4m.create_nvfp4_amax_ring(dev)
    ring_ref[1, :5] = torch.tensor([12.0], dtype=torch.float32, device=dev).view(torch.int32)
    _so_nv4m._mark_ring_site_seeded(ring_ref, 1)
    ring_got = ring_ref.clone()
    _so_nv4m._mark_ring_site_seeded(ring_got, 1)
    for fm in (0, 2):
        for _rep in range(2):  # 2nd call goes through the C-cached `ck.run`
            ref = _so_nv4m._nvfp4_single_load_delayed_v1(x, da, ring_ref, 1, 1.5, fm, True, True, False, 1, True, True, False)
            got = _w13._w13_exec_nvfp4_quant_delayed_fast(x, da, ring_got, 1, 1.5, fm, True, True, False, 1, True, True, False)
            for r_t, g_t in zip(ref, got):
                assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8)), f"fm={fm}"

    qr = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    for site, amax in ((1, 8.0), (2, 32.0)):
        qr[site, :5] = torch.tensor([amax], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(qr, site)
    qg = qr.clone()
    for site in (1, 2):
        _so_nv4m._mark_ring_site_seeded(qg, site)
    xs = [torch.randn((256, 256), device=dev, dtype=torch.bfloat16, generator=g) for _ in range(3)]
    for site in (1, 2, 1, 2):
        ref = _so_nv4q._exec_nvfp4_batched3_delayed(xs[0], xs[1], xs[2], qr, site, 2.0, 1, True, True, False, 1, True, True)
        got = _w13._w13_exec_nvfp4_batched3_tmastore(
            xs[0], xs[1], xs[2], qg, site, 2.0, 1, True, True, False, 1, True, True, False
        )
        for r_t, g_t in zip(ref, got):
            assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8)), f"batched3 site={site}"
        assert torch.equal(qr[site], qg[site])
    assert any(k[0] == "w13_nv4_b3_tmas48k" for k in _w13._W13_CK_CACHE), "batched3 must now be C-cacheable"


@_NEED_SM103
def test_962_3c_hpos_scale_clamped_by_current_hpre_gpu():
    """#962-3c: Opt-2 FP8 `h_pos` scale must cover the CURRENT h_pre (spike 8.0 vs historical amax_a=1.0 used to
    decode h_pos=2.2 -> dh clipped 4.4 vs 16), and stay bit-identical to the historical scale without a spike."""
    dev = torch.device("cuda")
    R, C = 512, 512
    g = torch.Generator(device=dev).manual_seed(62)
    h = torch.randn((R, C), device=dev, dtype=torch.bfloat16, generator=g) * 0.25
    h[3, 5] = 8.0
    for amax_a, spike in ((1.0, True), (64.0, False)):
        ring = _so_nv4m.create_nvfp4_amax_ring(dev)
        ring[_so_nv4m.SITE_A, :5] = torch.tensor([amax_a], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(ring, _so_nv4m.SITE_A)
        ring_ref = ring.clone()
        _so_nv4m._mark_ring_site_seeded(ring_ref, _so_nv4m.SITE_A)
        gf = _w13._w13_exec_opt2_relu2_fwd_tmastore(h, ring, _so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False)
        hpos, s_h = gf[5], gf[6]
        s_hist = float(torch.sqrt(torch.tensor(amax_a, dtype=torch.float32)) * torch.tensor(2.2 / 448.0, dtype=torch.float32))
        if spike:
            assert float(s_h) >= 8.0 / 448.0 * (1 - 1e-6), f"s_h={float(s_h)} does not cover spike"
            dec = hpos.float() * s_h.float()
            assert abs(float(dec[3, 5]) - 8.0) <= 0.5
            relu = h.float().clamp_min(0.0)
            err = (dec - relu).abs()
            assert bool((err <= relu * 0.07 + float(s_h) * 2.0**-9).all())
        else:
            assert float(s_h) == s_hist, "no-spike h_pos scale must be bit-identical to the historical formula"
        # Bit-exact parity with the Opt-2 Triton twin (both carry the same current-h_pre clamp)
        rf = _opt2._exec_opt2_relu2_save_fp8_hpos(h, ring_ref, _so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False)
        for r_t, g_t in zip(rf, gf):
            assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8))


@_NEED_SM103
def test_962_3c_ckpt_recompute_bit_exact_vs_eager_gpu():
    """#962-3c (live GB300): cold-step `grad_checkpoint(use_reentrant=False)` grads == non-checkpointed grads."""
    dev = torch.device("cuda")

    def _run(use_ckpt: bool, use_opt2: bool):
        torch.manual_seed(77)
        D, F = 512, 1536
        x = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        res = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        nw = (1.0 + 0.1 * torch.randn(D, device=dev)).requires_grad_(True)
        w1 = (torch.randn(F, D, device=dev) * 0.05).requires_grad_(True)
        w2 = (torch.randn(D, F, device=dev) * 0.05).requires_grad_(True)
        dy = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16)
        ring = _so_nv4m.create_nvfp4_amax_ring(dev)

        def _f(xb, rb):
            return _w13._W13FastNVFP4MLPFn.apply(xb, rb, nw, w1, w2, ring, 1e-6, True, False, True, use_opt2, 2.2, True)

        out = grad_checkpoint(_f, x, res, use_reentrant=False) if use_ckpt else _f(x, res)
        torch.autograd.backward([out[1]], [dy])
        return [t.grad.clone() for t in (x, res, nw, w1, w2)]

    for use_opt2 in (False, True):
        g_ref = _run(False, use_opt2)
        g_ck = _run(True, use_opt2)
        for i, (a, b) in enumerate(zip(g_ref, g_ck)):
            assert torch.equal(a, b), f"opt2={use_opt2} grad[{i}] max diff {(a.float() - b.float()).abs().max()}"


@_NEED_SM103
def test_zero_spills_and_smem_bounds_nvfp4_tmastore_kernels_gpu():
    """Spill/SMEM audit of every touched Pillar-6 NVFP4 TMA-store kernel (+ AsymKV bwd int64 loop + MXFP8 quant)."""
    dev = torch.device("cuda")
    _w13.clear_wave13_caches()
    g = torch.Generator(device=dev).manual_seed(5)
    x = torch.randn((512, 512), device=dev, dtype=torch.bfloat16, generator=g)
    da = torch.randn((512, 512), device=dev, dtype=torch.bfloat16, generator=g)
    ring = _so_nv4m.create_nvfp4_amax_ring(dev)
    for s in range(_so_nv4m.NVFP4_RING_NUM_SITES):
        ring[s, :5] = torch.tensor([8.0], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(ring, s)
    for fm, sr in ((0, True), (0, False), (1, False), (2, True)):
        _w13._w13_exec_nvfp4_quant_delayed_fast(x, da, ring, 1, 1.5, fm, True, sr, False, 3, True, True, False)
    for save in (False, True):
        gf = _w13._w13_exec_opt2_relu2_fwd_tmastore(x, ring, _so_nv4m.SITE_A, 1.5, 2.2, True, True, True, save, False)
    _w13._w13_exec_opt2_dh_bwd_tmastore(gf[5], gf[6], da, ring, _so_nv4m.SITE_DH, 2.0, True, True, False, 9, True, True, False)
    qr = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    qr[_so_nv4q.QKV_SITE_DQKV, :5] = torch.tensor([8.0], dtype=torch.float32, device=dev).view(torch.int32)
    _so_nv4m._mark_ring_site_seeded(qr, _so_nv4q.QKV_SITE_DQKV)
    _w13._w13_exec_nvfp4_batched3_tmastore(x, x, x, qr, _so_nv4q.QKV_SITE_DQKV, 2.0, 1, True, True, False, 5, True, True, False)
    _w13._exec_w13_mxfp8_quant(x, False, True, True)
    B, n_pre, T, H, W, stride = 1, 8, 2, 16, 16, 2
    L = n_pre + T * H * W
    x_a = torch.randn((B * L, 512), device=dev, dtype=torch.bfloat16)
    L_kv = n_pre + H * W + (T - 1) * (H // 2) * (W // 2)
    kv_a = torch.randn((B * L_kv, 512), device=dev, dtype=torch.bfloat16)
    _w13._exec_w13_rmsnorm_bwd_asym_kv_dsum(
        x_a, torch.ones(512, device=dev), torch.ones(B * L, device=dev), x_a, kv_a, kv_a, x_a,
        True, True, True, True, B, L, n_pre, T, H, W, stride,
    )
    kernels = _w13.get_wave13_compiled_kernels()
    names = {k[0] for k in kernels}
    for want in ("w13_nv4_tmas48k", "w13_nv4_r2_tmas48k", "w13_nv4_fm2_tmas80k", "w13_opt2_fwd_tmas64k",
                 "w13_opt2_bwd_tmas64k", "w13_nv4_b3_tmas48k", "w13_asymkv_bwd_br"):
        assert want in names, f"kernel {want} not compiled/audited (got {sorted(names)})"
    for key, ck in kernels.items():
        spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(getattr(ck, "metadata", None), "shared", 0))
        print(f"[spill-audit] {key}: spills={spills} regs={getattr(ck, 'n_regs', '?')} smem={smem}")
        assert spills == 0, f"Register spill in Wave-13 kernel {key}: spills={spills}"
        assert smem <= 99 * 1024, f"SMEM > 99 KiB in Wave-13 kernel {key}: smem={smem} B"


@_NEED_SM103
def test_1053_7_hpos_nonfinite_hpre_propagates_and_parity_gpu():
    """#1053-7: NaN/+Inf h_pre must make the STORED h_pos decode scale NaN (payload stays finite-encoded),
    bit-identical with the Opt-2 Triton twin."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(57)
    for bad in (float("nan"), float("inf")):
        h = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, generator=g)
        h[7, 9] = bad
        ring = _so_nv4m.create_nvfp4_amax_ring(dev)
        ring[_so_nv4m.SITE_A, :5] = torch.tensor([4.0], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(ring, _so_nv4m.SITE_A)
        ring_ref = ring.clone()
        _so_nv4m._mark_ring_site_seeded(ring_ref, _so_nv4m.SITE_A)
        gf = _w13._w13_exec_opt2_relu2_fwd_tmastore(h, ring, _so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False)
        assert torch.isnan(gf[6]).all(), f"h_pre={bad}: stored s_hpos must be NaN, got {gf[6]}"
        rf = _opt2._exec_opt2_relu2_save_fp8_hpos(h, ring_ref, _so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False)
        for idx, (r_t, g_t) in enumerate(zip(rf, gf)):
            if idx == 6:
                assert torch.isnan(r_t).all()
                continue
            assert torch.equal(r_t.view(torch.uint8), g_t.view(torch.uint8)), f"h_pre={bad} out[{idx}]"


@_NEED_SM103
@pytest.mark.parametrize("n_dy", [1, 2])
def test_1053_4_rmsnorm_bwd_multi_d4096_parity_gpu(n_dy):
    """#1053-4: D=4096 now uses BLOCK_R=2 (0 spills) and stays in parity with `second_opt`."""
    dev = torch.device("cuda")
    N, D = 514, 4096
    g = torch.Generator(device=dev).manual_seed(4096 + n_dy)
    x = torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g)
    w = 1.0 + 0.1 * torch.randn((D,), device=dev, dtype=torch.float32, generator=g)
    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    dys = [torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g) for _ in range(2)]
    dsum = torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g)
    args = (x, w, dys[0], dys[1], dys[1], dys[1], dsum, rstd, n_dy >= 2, False, False, True)
    dx_ref, dw_ref = _so_nv4q._exec_rmsnorm_bwd_multi(*args)
    _w13.clear_wave13_caches()
    dx_got, dw_got = _w13._exec_w13_rmsnorm_bwd_multi(*args)
    _assert_within_bf16_ulp(dx_ref, dx_got)
    assert torch.allclose(dw_ref, dw_got, atol=5e-2, rtol=1e-2)
    for key, ck in _w13.get_wave13_compiled_kernels().items():
        if key[0] == "w13_rnbwd_br":
            assert key[4] == 2, f"D=4096 must use BLOCK_R=2, got {key}"
            assert int(getattr(ck, "n_spills", 0)) == 0, f"spills in {key}"


@_NEED_SM103
@pytest.mark.parametrize("use_opt2", [False, True])
def test_w13_nvfp4_mlp_bit_exact_vs_gluon_and_opt2_fns_gpu(use_opt2):
    """Gluon-v2 mode: the Wave-13 NVFP4 MLP must stay bit-identical with `_GluonAddRMSNormNVFP4ReLU2MLPFn` /
    `_GluonOpt2AddRMSNormNVFP4FP8HPreMLPFn` (lab #935-10 stats kernel, #935-8 4x cold exact, #962-3c h_pos clamp)
    on the cold step AND on the first delayed step."""
    dev = torch.device("cuda")
    D, F = 512, 1536
    g = torch.Generator(device=dev).manual_seed(1234 + int(use_opt2))
    x = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16, generator=g)
    res = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16, generator=g)
    nw = 1.0 + 0.1 * torch.randn(D, device=dev, generator=g)
    w1 = torch.randn(F, D, device=dev, generator=g) * 0.05
    w2 = torch.randn(D, F, device=dev, generator=g) * 0.05
    dy = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16, generator=g)
    rings = {k: _so_nv4m.create_nvfp4_amax_ring(dev) for k in ("ref", "w13")}
    params = {k: [t.clone().requires_grad_(True) for t in (nw, w1, w2)] for k in ("ref", "w13")}
    for step in range(2):
        outs = {}
        for k in ("ref", "w13"):
            pnw, pw1, pw2 = params[k]
            xi, ri = x.clone().requires_grad_(True), res.clone().requires_grad_(True)
            if k == "ref":
                if use_opt2:
                    o = _opt2._GluonOpt2AddRMSNormNVFP4FP8HPreMLPFn.apply(
                        xi, ri, pnw, pw1, pw2, rings[k], 1e-6, True, False, 2.2, True
                    )
                else:
                    o = _g_sm103._GluonAddRMSNormNVFP4ReLU2MLPFn.apply(xi, ri, pnw, pw1, pw2, rings[k], 1e-6, True, False, True)
            else:
                o = _w13._W13FastNVFP4MLPFn.apply(xi, ri, pnw, pw1, pw2, rings[k], 1e-6, True, False, True, use_opt2, 2.2, True)
            outs[k] = o
            torch.autograd.backward([o[1]], [dy])
        assert torch.equal(outs["ref"][0], outs["w13"][0]), f"step {step}: x_sum differs"
        diff = (outs["ref"][1].float() - outs["w13"][1].float()).abs().max().item()
        assert torch.equal(outs["ref"][1], outs["w13"][1]), f"step {step}: MLP output differs (max {diff})"
        assert torch.equal(rings["ref"], rings["w13"]), f"step {step}: amax rings diverged"
