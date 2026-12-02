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
try:
    from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import set_all_nvfp4_enabled
except Exception:  # pragma: no cover — fallback if peer module is mid-edit
    def set_all_nvfp4_enabled(model: nn.Module, enabled: bool) -> dict[str, int]:
        en = bool(enabled)
        _so_nv4m.set_nvfp4_enabled(model, en)
        qkv_fn = getattr(_so_nv4q, "set_qkv_nvfp4_enabled", None) or getattr(_so_nv4q, "set_nvfp4_qkv_enabled", None)
        if callable(qkv_fn):
            qkv_fn(model, en)
        else:
            for mod in model.modules():
                if getattr(mod, "_nvfp4_qkv_enabled", False):
                    was_en = bool(getattr(mod, "_nvfp4_qkv_active", True))
                    mod._nvfp4_qkv_active = en  # type: ignore[attr-defined]
                    if en and (not was_en) and isinstance(getattr(mod, "_nvfp4_qkv_amax_ring", None), torch.Tensor):
                        _so_nv4m.reset_nvfp4_amax_ring(mod._nvfp4_qkv_amax_ring)
        return {"mlp_toggled": 0, "qkv_toggled": 0, "total": 0}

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
    # Keep every NVFP4 MLP on the lab Triton/Gluon intercepts (upstream Gen-10 defaults `use_gluon_bwd=True`, which
    # makes gen9 defer to upstream's own Gluon backward and breaks like-for-like parity, #1348).
    mlp_kw = {
        k: False for k in ("use_gluon_fwd", "use_gluon_bwd")
        if k in inspect.signature(_so_nv4m.enable_nvfp4_mlp).parameters
    }
    _so_nv4m.enable_nvfp4_mlp(model, skip_last_n_blocks=1, min_m=min_m, min_dim=256, use_rht=True, use_bwd_sr=True, **mlp_kw)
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

    assert "amax_ring.numel()" not in src
    assert "_nvfp4_quant_dual_auto_sr_v1" not in src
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
        "nvfp4_quant_dual_auto_sr_v1",
        "nvfp4_quant_delayed_v1",
        "nvfp4_batched3_delayed_v1",
        "capture_ring_handle_v1",
        "snapshot_ring_v1",
        "commit_bwd_ring_v1",
    ):
        assert hasattr(torch.ops.gb300_w13_sm103, op_name), f"Missing custom op gb300_w13_sm103::{op_name}"
    for seeded_op in (
        "nvfp4_quant_dual_auto_sr_v1",
        "nvfp4_quant_delayed_v1",
        "nvfp4_batched3_delayed_v1",
    ):
        assert torch.Tag.nondeterministic_seeded in getattr(torch.ops.gb300_w13_sm103, seeded_op).default.tags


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
@pytest.mark.parametrize("shape", [(128, 128), (130, 256), (1040, 512), (4616, 2048)])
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
    n_diff_rstd = int((ref[2] != got[2]).sum().item())
    assert n_diff_rstd == 0 and torch.equal(ref[2], got[2]), f"rstd differs on {n_diff_rstd}/{R} rows"
    for idx in (3, 4, 5, 6):
        assert ref[idx].shape == got[idx].shape
        assert torch.equal(ref[idx].view(torch.uint8), got[idx].view(torch.uint8)), f"out[{idx}] byte mismatch"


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
def test_trunk_fp32_parity_lifecycle_and_grad_ckpt_gpu(with_gluon_opt2, monkeypatch: pytest.MonkeyPatch):
    """Verify exact Step-0 parity on 5-block (`H, G, H, A, A`) FP32 master-weight trunk in BOTH:
    - Pure-lossless `gen9_q1_v2` mode (`with_gluon_opt2=False`, `0` HOLD Gluon!), AND
    - `79a303c + e4f7ebb` mode (`with_gluon_opt2=True`),
    plus `grad_checkpoint=True`, `no_grad()` immutability, BF16 cooldown, `eval()`, and `unpatch`.
    """
    dev = torch.device("cuda")
    if _g_sm103._gluon_kernel_has_arg("_rotate_amax_ring_kernel", "sr_seed_ptr") and not hasattr(
        _g9, "_gen9_get_gpu_sr_seed_buf"
    ):
        monkeypatch.setattr(_g9, "_use_eager_fastpath", lambda _t: False)
    g9_mlp_c = getattr(_g9, "_gen9_exec_nvfp4_mlp_single_load_delayed", None)
    if (
        callable(g9_mlp_c)
        and "is_weight" not in inspect.signature(g9_mlp_c).parameters
        and _g_sm103._gluon_kernel_has_arg("_nvfp4_fused_amax_kernel", "IS_WEIGHT")
    ):
        orig_nv4m_c = _so_nv4m._nvfp4_single_load_delayed_v1
        orig_nv4q_c = _so_nv4q._exec_nvfp4_single_load_delayed
        ws_m = (_so_nv4m.SITE_W1, _so_nv4m.SITE_W2)
        ws_q = (_so_nv4q.QKV_SITE_WQ, _so_nv4q.QKV_SITE_WK, _so_nv4q.QKV_SITE_WV, _so_nv4q.QKV_SITE_WO)
        monkeypatch.setattr(
            _so_nv4m,
            "_nvfp4_single_load_delayed_v1",
            lambda x, da, r, s, hr, fm, rht, sr, asr, sd, nr, nc, fx, use_sr_col=False, is_weight=None: orig_nv4m_c(
                x, da, r, s, hr, fm, rht, sr, asr, sd, nr, nc, fx, use_sr_col, (int(s) in ws_m and int(fm) == 0) if is_weight is None else bool(is_weight)
            ),
        )
        monkeypatch.setattr(
            _so_nv4q,
            "_exec_nvfp4_single_load_delayed",
            lambda x, e, r, s, hr, rht, sr, asr, sd, nr, nc, force_exact_amax=False, use_sr_col=False, is_weight=None: orig_nv4q_c(
                x, e, r, s, hr, rht, sr, asr, sd, nr, nc, force_exact_amax, use_sr_col, (int(s) in ws_q) if is_weight is None else bool(is_weight)
            ),
        )
    if not with_gluon_opt2:
        # Match whether the installed `gen9_q1_v2` rounds cold FP32 `amax` to BF16 (#1885).
        w_p = torch.zeros((128, 128), device=dev, dtype=torch.float32)
        w_p[0, 0] = 1.0 - (2.0**-9)
        r_p = torch.zeros((8, 6), device=dev, dtype=torch.int32)
        r_b = torch.zeros((8, 6), device=dev, dtype=torch.int32)
        e_p = torch.empty((0,), device=dev, dtype=torch.float32)
        g9_fn = getattr(_g9, "_gen9_exec_nvfp4_mlp_single_load_delayed", None) or getattr(
            _g9, "_gen9_nvfp4_single_load_delayed", None
        )
        if callable(g9_fn):
            g9_kw = {"is_weight": True} if "is_weight" in inspect.signature(g9_fn).parameters else {}
            try:
                sg_p = g9_fn(w_p, e_p, r_p, 0, 1.25, 0, True, False, False, 0, True, True, False, **g9_kw)[4]
                sg_b = g9_fn(
                    w_p.bfloat16(), e_p.bfloat16(), r_b, 0, 1.25, 0, True, False, False, 0, True, True, False, **g9_kw
                )[4]
                monkeypatch.setattr(_w13, "W13_FORCE_LEGACY_IS_WEIGHT_BF16", bool(torch.equal(sg_p, sg_b)))
            finally:
                _so_nv4m.reset_nvfp4_amax_ring(r_p)
                _so_nv4m.reset_nvfp4_amax_ring(r_b)
    B, T, H, W, n_pre, D = 2, 2, 16, 16, 8, 512
    L = n_pre + T * H * W
    thw = (T, H, W)

    m_ref = _build_5block_trunk(dev, d_model=D, seed=42, min_m=128)
    m_new = copy.deepcopy(m_ref)
    m_ref2 = copy.deepcopy(m_ref)  # 2nd reference replica: measures the reference's own run-to-run noise
    m_hp = copy.deepcopy(m_ref)  # high-precision anchor: same weights, FP8/NVFP4 disabled
    set_fp8_enabled(m_hp, False)
    set_all_nvfp4_enabled(m_hp, False)

    for m in (m_ref, m_ref2, m_new):
        _g9.patch_trunk_gen9_q1_v2(m)
        if with_gluon_opt2:
            _g_sm103.patch_trunk_gluon_sm103(m)
            _opt2.patch_trunk_gluon_opt2_fp8_hpre(m)

    rep = _w13.patch_trunk_wave13_mxfp8_sm103(m_new)
    assert rep["blocks_patched"] == 5 and rep["fa3d_patched"] == 2

    # Turn off stochastic rounding on Step-0 determinism parity test
    for m in (m_ref, m_ref2, m_new, m_hp):
        for b in m.blocks:
            b._nvfp4_qkv_use_bwd_sr = False
            if hasattr(b.mlp, "_nvfp4_use_bwd_sr"):
                b.mlp._nvfp4_use_bwd_sr = False

    g = torch.Generator(device=dev).manual_seed(999)
    x0 = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g)
    dy = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.1

    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))

    # Step 0 (cold rings) + Step 1 (delayed rings seeded); use deterministic math SDPA so cuDNN/FA atomic-add `dQ`
    # jitter (~2e-6 on AsymKV) cannot flip an RTN 4-bit E2M1 step boundary in `blocks[3]` during strict parity check.
    from torch.nn.attention import SDPBackend, sdpa_kernel

    blk_pairs = (
        [
            (copy.deepcopy(m_ref.blocks[i]), copy.deepcopy(m_ref2.blocks[i]), copy.deepcopy(m_new.blocks[i]))
            for i in range(len(m_ref.blocks))
        ]
        if not with_gluon_opt2
        else []
    )

    for step in range(2):
        grads = {}
        for tag, m in (("ref", m_ref), ("ref2", m_ref2), ("new", m_new), ("hp", m_hp)):
            xi = x0.clone().detach().requires_grad_(True)
            m.zero_grad(set_to_none=True)
            with sdpa_kernel(SDPBackend.MATH):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = m(xi, thw=thw, n_prefix=n_pre)
                y.backward(dy)
            grads[tag] = {"__y": y.detach(), "__dx": xi.grad.detach()}
            grads[tag].update({n: p.grad.detach() for n, p in m.named_parameters() if p.grad is not None})

        fwd_diff = (grads["ref"]["__y"].float() - grads["new"]["__y"].float()).abs().max().item()
        assert fwd_diff <= 1e-4, f"Step {step} FWD mismatch (with_gluon_opt2={with_gluon_opt2}): {fwd_diff}"
        assert set(grads["ref"]) == set(grads["new"]), "Wave-13 changed which parameters receive gradients"
        for n, gr in grads["new"].items():
            assert torch.isfinite(gr).all(), f"Non-finite grad on {n}"
        names = [n for n in grads["ref"] if n != "__y"]
        rel_nr = {n: _rel(grads["new"][n], grads["ref"][n]) for n in names}
        rel_rr = {n: _rel(grads["ref2"][n], grads["ref"][n]) for n in names}
        if not with_gluon_opt2:
            # Pillar 4 persistent multi-row RMSNorm bwd (`BLOCK_R=4`) sums `wdy * xhat` in a different FP32 order
            # (`<= 1.5e-7`, `<= 1 BF16 ULP`); with `use_bwd_sr=False` (`RTN`), a 1-ULP output from `blocks[2]` can
            # cross a discontinuous 4-bit `E2M1` step boundary in `blocks[1]`. Verify BOTH:
            #   (a) strict `<= 2e-3` parity on EVERY block `0..4` (`H, G, H, A, A`) individually on Step 0 (cold)
            #       and Step 1 (warm) across every parameter + `d_body`/`d_regs`, AND
            #   (b) full 5-block chained backward accuracy vs high-precision anchor `m_hp`.
            regs0 = x0[:, :n_pre].detach()
            body0 = x0[:, n_pre:].reshape(B, T, H, W, D).detach()
            d_regs = dy[:, :n_pre].detach()
            d_body = dy[:, n_pre:].reshape(B, T, H, W, D).detach()
            for bi, (b_r, b_r2, b_n) in enumerate(blk_pairs):
                bg = {}
                for btag, blk in (("ref", b_r), ("ref2", b_r2), ("new", b_n)):
                    blk.zero_grad(set_to_none=True)
                    bi_in = body0.clone().requires_grad_(True)
                    ri_in = regs0.clone().requires_grad_(True)
                    with sdpa_kernel(SDPBackend.MATH), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if blk.kind == "H":
                            bo, ro = blk(bi_in), ri_in
                        else:
                            bo, ro = blk(bi_in, registers=ri_in)[:2]
                    ((bo * d_body).sum() + (ro * d_regs).sum()).backward()
                    bg[btag] = {"__d_body": bi_in.grad.detach(), "__d_regs": ri_in.grad.detach()}
                    bg[btag].update({pn: pp.grad.detach() for pn, pp in blk.named_parameters() if pp.grad is not None})
                for pn in bg["ref"]:
                    r_nr = _rel(bg["new"][pn], bg["ref"][pn])
                    r_rr = _rel(bg["ref2"][pn], bg["ref"][pn])
                    tol = max(2e-3, 4.0 * r_rr + 1e-3)
                    assert r_nr <= tol, (
                        f"Step {step} block[{bi}]({b_r.kind}) grad parity: {pn} relL2={r_nr:.3e} (ref-vs-ref {r_rr:.3e})"
                    )
        # Full 5-block chained backward accuracy vs high-precision anchor (checked for BOTH False and True):
        err_r = {n: _rel(grads["ref"][n], grads["hp"][n]) for n in names if n in grads["hp"]}
        err_n = {n: _rel(grads["new"][n], grads["hp"][n]) for n in err_r}
        for n in err_r:
            if grads["ref"][n].numel() >= 1024:
                assert err_n[n] <= 1.5 * err_r[n] + 0.05, f"Step {step} {n}: new-vs-hp {err_n[n]:.3e} >> ref-vs-hp {err_r[n]:.3e}"
        med_r = sorted(err_r.values())[len(err_r) // 2]
        med_n = sorted(err_n.values())[len(err_n) // 2]
        assert med_n <= 1.05 * med_r + 0.01, f"Step {step} median new-vs-hp {med_n:.3e} vs ref {med_r:.3e}"
        assert err_n["__dx"] <= 1.05 * err_r["__dx"] + 0.01, f"Step {step} dx: {err_n['__dx']:.3e} vs {err_r['__dx']:.3e}"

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
    src = inspect.getsource(_w13._impl_w13_nvfp4_batched3_delayed)
    assert "_w13_validate_amax_ring" in src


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
    y = (torch.randn((64, 128), dtype=torch.float32) * 3.0).to(torch.bfloat16)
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
    xt = torch.full((32, 32), 2.0**-130, dtype=torch.bfloat16)
    qt, st, _, _ = _w13._exec_w13_mxfp8_quant(xt, False, True, False)
    s_full = _unswizzle_e8m0(st, 1, 1).view(torch.float8_e8m0fnu).float()
    deq = qt.float()[:32, :32] * s_full[:32, :1]
    assert torch.equal(deq, xt.float())
    # FP32 inputs are BF16-rounded first (upstream bb0530a ASTRA-P1-9), identically on the CPU fallback
    x32 = torch.randn((64, 128), dtype=torch.float32)
    a = _w13._exec_w13_mxfp8_quant(x32, False, True, True)
    b = _w13._exec_w13_mxfp8_quant(x32.to(torch.bfloat16), False, True, True)
    for t_a, t_b in zip(a, b):
        assert torch.equal(t_a.view(torch.uint8), t_b.view(torch.uint8))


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
    # C-cached upstream single-load launches: non-RHT (#1276 nw=8) and RTN-row/SR-col (#1266 SR_COL routing)
    _w13._w13_exec_nvfp4_quant_delayed_fast(x, da, ring, 1, 1.5, 0, False, False, False, 3, True, True, False)
    _w13._w13_exec_nvfp4_quant_delayed_fast(x, da, ring, 1, 1.5, 0, True, False, True, 0, True, True, False, use_sr_col=True)
    # 2-stage (Add+)RMSNorm + NVFP4 (stats + stage 2), RHT / non-RHT / SR-col
    for rht, src in ((True, False), (False, False), (True, True)):
        _w13._w13_exec_add_rmsnorm_nvfp4_2stage_fast(x, da, torch.ones(512, device=dev), 1e-6, True, True, rht, True, use_sr_col=src)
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
    # #1410 (b6a1e0c): GPU-SR-seed (`USE_GPU_SEED=True`) variants of every SR-capable TMA kernel, forced on (also on
    # bb0530a) with a real int32 seed buffer; the b6a1e0c single-load ABI (`sr_seed_ptr`) is covered when present.
    sbuf = torch.full((1,), 12345, device=dev, dtype=torch.int32)
    with _mock.patch.object(_w13, "_w13_up_gpu_sr_seed_buf", return_value=sbuf):
        for fm in (0, 2):
            _w13._w13_exec_nvfp4_quant_delayed_fast(x, da, ring, 1, 1.5, fm, True, True, True, 0, True, True, False)
        _w13._w13_exec_nvfp4_quant_delayed_fast(x, da, ring, 1, 1.5, 0, True, False, True, 0, True, True, False, use_sr_col=True)
        _w13._w13_exec_opt2_dh_bwd_tmastore(gf[5], gf[6], da, ring, _so_nv4m.SITE_DH, 2.0, True, True, True, 0, True, True, False)
        with _mock.patch.object(_w13, "_w13_is_capturing", side_effect=[True] + [False] * 16):
            _w13._w13_exec_nvfp4_batched3_tmastore(x, x, x, qr, _so_nv4q.QKV_SITE_DQKV, 2.0, 1, True, True, True, 0, True, True, False)
    _w13._w13_exec_add_rmsnorm_nvfp4_2stage_fast(x, da, torch.ones(512, device=dev), 1e-6, True, True, True, True, use_sr_col=True)
    kernels = _w13.get_wave13_compiled_kernels()
    gpu_seed_names = {k[0] for k in kernels if k[-1] is True}
    for want in ("w13_nv4_tmas48k", "w13_nv4_fm2_tmas80k", "w13_opt2_bwd_tmas64k", "w13_nv4_b3_tmas48k"):
        assert want in gpu_seed_names, f"USE_GPU_SEED variant of {want} not compiled/audited (got {sorted(gpu_seed_names)})"
    names = {k[0] for k in kernels}
    for want in ("w13_nv4_tmas48k", "w13_nv4_r2_tmas48k", "w13_nv4_fm2_tmas80k", "w13_opt2_fwd_tmas64k",
                 "w13_opt2_bwd_tmas64k", "w13_nv4_b3_tmas48k", "w13_asymkv_bwd_br",
                 "w13_so_nv4_sl", "w13_so_nv4_stats", "w13_so_rn_nv4_sl"):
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
@pytest.mark.parametrize("use_bwd_sr", [False, True])
@pytest.mark.parametrize("use_opt2", [False, True])
def test_w13_nvfp4_mlp_bit_exact_vs_gluon_and_opt2_fns_gpu(use_opt2, use_bwd_sr):
    """Gluon-v2 mode: the Wave-13 NVFP4 MLP must stay bit-identical with `_GluonAddRMSNormNVFP4ReLU2MLPFn` /
    `_GluonOpt2AddRMSNormNVFP4FP8HPreMLPFn` (lab #935-10 stats kernel, #935-8 4x cold exact, #962-3c h_pos clamp)
    on the cold step AND on the first delayed step. With `use_bwd_sr` (upstream Gen-10 forward col SR + bwd SR),
    identical SR seed streams must give bit-identical weight grads (#1266: SR_COL threaded, same seed order)."""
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
    gbuf = _so_nv4m._get_gpu_sr_seed_buf(dev) if callable(getattr(_so_nv4m, "_get_gpu_sr_seed_buf", None)) else None
    for step in range(2):
        outs = {}
        seed0 = _so_nv4m._SR_STEP_COUNTER
        gseed0 = gbuf.clone() if gbuf is not None else None  # b6a1e0c: the in-ring GPU SR seed advances per rotation
        for k in ("ref", "w13"):
            _so_nv4m._SR_STEP_COUNTER = seed0
            if gbuf is not None:
                gbuf.copy_(gseed0)
            pnw, pw1, pw2 = params[k]
            xi, ri = x.clone().requires_grad_(True), res.clone().requires_grad_(True)
            if k == "ref":
                if use_opt2:
                    o = _opt2._GluonOpt2AddRMSNormNVFP4FP8HPreMLPFn.apply(
                        xi, ri, pnw, pw1, pw2, rings[k], 1e-6, True, use_bwd_sr, 2.2, True
                    )
                else:
                    o = _g_sm103._GluonAddRMSNormNVFP4ReLU2MLPFn.apply(xi, ri, pnw, pw1, pw2, rings[k], 1e-6, True, use_bwd_sr, True)
            else:
                o = _w13._W13FastNVFP4MLPFn.apply(xi, ri, pnw, pw1, pw2, rings[k], 1e-6, True, use_bwd_sr, True, use_opt2, 2.2, True)
            outs[k] = o
            torch.autograd.backward([o[1]], [dy])
        assert torch.equal(outs["ref"][0], outs["w13"][0]), f"step {step}: x_sum differs"
        diff = (outs["ref"][1].float() - outs["w13"][1].float()).abs().max().item()
        assert torch.equal(outs["ref"][1], outs["w13"][1]), f"step {step}: MLP output differs (max {diff})"
        assert torch.equal(rings["ref"], rings["w13"]), f"step {step}: amax rings diverged"
        for nm, a, b in zip(("dw1", "dw2"), params["ref"][1:], params["w13"][1:]):
            assert torch.equal(a.grad, b.grad), f"step {step}: {nm} differs (max {(a.grad - b.grad).abs().max()})"


def test_1266_fwd_col_sr_threaded_through_w13_fns_cpu():
    """#1266 guardrail: when `use_bwd_sr` (upstream Gen-10 `_fwd_col_sr`), every Wave-13 forward quantizer of a
    backward-consumed col operand must request SR on the col (`use_sr_col=True`), and none when disabled."""
    seen: list[tuple[str, bool]] = []
    orig_q = _w13._w13_exec_nvfp4_quant_delayed_fast
    orig_s = _w13._w13_exec_add_rmsnorm_nvfp4_2stage_fast
    orig_r = _so_nv4q._exec_rmsnorm_nvfp4_quant

    def _spy_q(*a, **k):
        seen.append(("quant", bool(k.get("use_sr_col", False))))
        return orig_q(*a, **k)

    def _spy_s(*a, **k):
        seen.append(("rn2stage", bool(k.get("use_sr_col", False))))
        return orig_s(*a, **k)

    def _spy_r(*a, **k):
        seen.append(("rn_qkv", bool(k.get("use_sr_col", False))))
        return orig_r(*a, **k)

    D, F = 128, 256
    for enabled in (True, False):
        prev = _so_nv4m.set_nvfp4_fwd_col_sr(enabled) if hasattr(_so_nv4m, "set_nvfp4_fwd_col_sr") else None
        if prev is None:
            pytest.skip("upstream without Gen-10 fwd col SR")
        try:
            seen.clear()
            with (
                _mock.patch.object(_w13, "_w13_exec_nvfp4_quant_delayed_fast", side_effect=_spy_q),
                _mock.patch.object(_w13, "_w13_exec_add_rmsnorm_nvfp4_2stage_fast", side_effect=_spy_s),
                _mock.patch.object(_so_nv4q, "_exec_rmsnorm_nvfp4_quant", side_effect=_spy_r),
                _mock.patch.object(_g_sm103, "_nvfp4_scaled_mm_fast", side_effect=_cpu_nvfp4_mm_emulated),
            ):
                x = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
                res = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
                nw = torch.ones(D, requires_grad=True)
                w1 = (torch.randn(F, D) * 0.1).requires_grad_(True)
                w2 = (torch.randn(D, F) * 0.1).requires_grad_(True)
                ring = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
                _w13._W13FastNVFP4MLPFn.apply(x, res, nw, w1, w2, ring, 1e-6, True, True, False, False, 2.2, True)
                qring = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))
                ws = [(torch.randn(D, D) * 0.1).requires_grad_(True) for _ in range(3)]
                _w13._W13FastSharedQKVNVFP4Fn.apply(x, res, nw, *ws, qring, 1e-6, False, True, True, True, False, False, True)
                lring = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))
                _w13._W13FastNVFP4LinearFn.apply(
                    x, ws[0], lring, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                    True, True, True, True, False, True,
                )
            # MLP: 2-stage x + W1 + A + W2; QKV: rmsnorm-x + WQ/WK/WV; Linear: x + w (all forward, need_bwd)
            fwd = [f for f in seen]
            assert len(fwd) >= 10, fwd
            assert all(flag is enabled for _, flag in fwd), f"enabled={enabled}: {fwd}"
            # no_grad forward never SRs
            seen.clear()
            with torch.no_grad(), _mock.patch.object(_w13, "_w13_exec_nvfp4_quant_delayed_fast", side_effect=_spy_q), \
                    _mock.patch.object(_g_sm103, "_nvfp4_scaled_mm_fast", side_effect=_cpu_nvfp4_mm_emulated):
                _w13._W13FastNVFP4MLPFn.apply(x, res, nw, w1, w2, ring, 1e-6, True, True, False, False, 2.2, False)
            assert seen and not any(flag for _, flag in seen)
        finally:
            _so_nv4m.set_nvfp4_fwd_col_sr(prev)


def test_1348_mlp_intercept_respects_upstream_gluon_fwd_selection_cpu():
    """#1270-2/#1348: Wave-13 must not override an explicit upstream Gluon-fwd / FP8-h_pre NVFP4 MLP selection."""
    calls = []
    for attr in ("_nvfp4_use_gluon_fwd", "_nvfp4_save_hpre_fp8", None):
        mlp = _types.SimpleNamespace(w1=_types.SimpleNamespace(weight=None), w2=_types.SimpleNamespace(weight=None))
        if attr is not None:
            setattr(mlp, attr, True)
        blk = _types.SimpleNamespace(
            mlp=mlp, norm2=_types.SimpleNamespace(weight=None, eps=1e-6), training=False,
            _orig_w13_apply_norm2_mlp_pair=lambda xb, md, dp: ("orig", None),
        )
        with (
            _mock.patch.object(_w13, "is_wave13_mxfp8_sm103_available", return_value=True),
            _mock.patch.object(_so_nv4m, "can_use_fused_add_rmsnorm_nvfp4_mlp", return_value=True),
            _mock.patch.object(_w13._W13FastNVFP4MLPFn, "apply", side_effect=lambda *a: (a[0], a[1])),
            _mock.patch.object(_so_fp8f_mod(), "can_use_fused_add_rmsnorm_mlp", return_value=(False, False)),
        ):
            out = _w13._w13_apply_norm2_mlp_pair(blk, torch.zeros(1), torch.zeros(1), 0.0)
        calls.append((attr, out[0] == "orig" if isinstance(out[0], str) else False))
    assert calls == [("_nvfp4_use_gluon_fwd", True), ("_nvfp4_save_hpre_fp8", True), (None, False)], calls


def _so_fp8f_mod():
    from second_opt.vos import fp8_fused
    return fp8_fused


# =============================================================================
# #1410: upstream `b6a1e0c` compatibility (GPU SR seed ABI, `is_weight`, checkpoint replay) — feature-detected so
# Wave-13 runs on BOTH `bb0530a`/`f6722a6` and `b6a1e0c`.
# =============================================================================

def _w13_has_b6a1e0c() -> bool:
    return callable(getattr(_so_nv4m, "_get_gpu_sr_seed_buf", None))


def test_1410_callable_has_arg_feature_detection_cpu():
    """CustomOpDef schema / Triton `arg_names` / plain signatures are probed correctly, and a recycled `id()` of a
    different callable can never return a stale cached answer."""
    op = _so_nv4m._nvfp4_quant_dual_auto_sr_v1
    want = any(a.name == "is_weight" for a in op._opoverload._schema.arguments)
    assert _w13._w13_callable_has_arg(op, "is_weight") is want
    assert _w13._w13_callable_has_arg(op, "use_sr_col") is any(a.name == "use_sr_col" for a in op._opoverload._schema.arguments)
    if _so_nv4m._nvfp4_single_load_128x128_kernel is not None:
        k = _so_nv4m._nvfp4_single_load_128x128_kernel
        assert _w13._w13_callable_has_arg(k, "sr_seed_ptr") is ("sr_seed_ptr" in k.arg_names)
        assert _w13._w13_callable_has_arg(k, "IS_WEIGHT") is ("IS_WEIGHT" in k.arg_names)
        assert _w13._w13_callable_has_arg(k, "sr_seed") is True

    def _f(x, *, is_weight=False):
        return x

    def _g(x):
        return x

    assert _w13._w13_callable_has_arg(_f, "is_weight") is True
    assert _w13._w13_callable_has_arg(_g, "is_weight") is False
    assert _w13._w13_is_weight_kw(_f, True) == {"is_weight": True}
    assert _w13._w13_is_weight_kw(_f, False) == {}
    assert _w13._w13_is_weight_kw(_g, True) == {}
    # id-recycling guard: forge a cache entry under _g's id pinned to another object -> must re-probe
    _w13._W13_ARG_PROBE_CACHE[(id(_g), "is_weight")] = (_f, True)
    assert _w13._w13_callable_has_arg(_g, "is_weight") is False
    # b6a1e0c detection agrees with the stage-2 kernel ABI
    if _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel is not None:
        assert ("sr_seed_ptr" in _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel.arg_names) is _w13_has_b6a1e0c()
    assert (_w13._w13_up_gpu_sr_seed_buf(torch.device("cpu")) is None)


def test_1410_is_weight_threaded_to_weight_sites_cpu():
    """[A01]/Guardrail #1: every Wave-13 weight quantizer (w1, w2, wq, wk, wv, Linear weight) requests `is_weight=True`
    (ring + ring-less paths), activations never do."""
    seen: list[tuple[int, bool]] = []
    orig_q = _w13._w13_exec_nvfp4_quant_delayed_fast
    orig_d = _w13._w13_exec_nvfp4_quant_dual_auto_sr

    def _spy_q(*a, **k):
        seen.append((id(a[0]), bool(k.get("is_weight", False))))
        return orig_q(*a, **k)

    def _spy_d(x, aux, act_mode, use_rht, use_sr, need_row, need_col, *, use_sr_col=False, is_weight=False):
        seen.append((id(x), bool(is_weight)))
        return orig_d(
            x, aux, act_mode, use_rht, use_sr, need_row, need_col,
            use_sr_col=bool(use_sr_col), is_weight=bool(is_weight),
        )

    D, F = 128, 256
    x = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(D, requires_grad=True)
    w1 = (torch.randn(F, D) * 0.1).requires_grad_(True)
    w2 = (torch.randn(D, F) * 0.1).requires_grad_(True)
    ws = [(torch.randn(D, D) * 0.1).requires_grad_(True) for _ in range(3)]
    wl = (torch.randn(D, D) * 0.1).requires_grad_(True)
    weight_ids = {id(t) for t in (w1, w2, wl, *ws)}
    for use_ring in (True, False):
        seen.clear()
        with (
            _mock.patch.object(_w13, "_w13_exec_nvfp4_quant_delayed_fast", side_effect=_spy_q),
            _mock.patch.object(_w13, "_w13_exec_nvfp4_quant_dual_auto_sr", side_effect=_spy_d),
            _mock.patch.object(_g_sm103, "_nvfp4_scaled_mm_fast", side_effect=_cpu_nvfp4_mm_emulated),
        ):
            ring = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu")) if use_ring else None
            _w13._W13FastNVFP4MLPFn.apply(x, res, nw, w1, w2, ring, 1e-6, True, False, False, False, 2.2, True)
            qring = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu")) if use_ring else None
            _w13._W13FastSharedQKVNVFP4Fn.apply(x, res, nw, *ws, qring, 1e-6, False, True, False, use_ring, False, False, True)
            lring = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu")) if use_ring else None
            _w13._W13FastNVFP4LinearFn.apply(
                x, wl, lring, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                True, False, use_ring, True, False, True,
            )
        w_flags = [f for i, f in seen if i in weight_ids]
        a_flags = [f for i, f in seen if i not in weight_ids]
        assert len(w_flags) == 6, (use_ring, seen)
        assert all(w_flags), f"use_ring={use_ring}: weight sites missing is_weight=True: {seen}"
        assert a_flags and not any(a_flags), f"use_ring={use_ring}: activation flagged as weight: {seen}"


def test_1410_ckpt_replay_and_rmsnorm_col_seed_replay_cpu():
    """b6a1e0c [GB-P1-4] mirror: the checkpoint first pass records `(was_exact, seed)` / the stage-2 col seed; the
    recompute replays them WITHOUT drawing from the SR counter; pre-b6a1e0c upstream is untouched."""
    ring = torch.zeros((8, 6), dtype=torch.int32)
    state = {"recomp": False, "first": True, "ctr": 100}

    def _next():
        state["ctr"] += 1
        return state["ctr"]

    reg: dict = {}
    rreg: dict = {}
    with (
        _mock.patch.object(_so_nv4m, "_RING_CKPT_REPLAY", reg, create=True),
        _mock.patch.object(_so_nv4m, "_RMSNORM_CKPT_SEED_REPLAY", rreg, create=True),
        _mock.patch.object(_so_nv4m, "_is_checkpoint_first_pass", lambda: state["first"], create=True),
        _mock.patch.object(_so_nv4m, "_ring_key", lambda r: ("cpu", None, r.data_ptr()), create=True),
        _mock.patch.object(_so_nv4m, "_is_checkpoint_recomputing", lambda: state["recomp"]),
        _mock.patch.object(_so_nv4m, "_next_sr_seed", _next),
    ):
        key, rep, first = _w13._w13_ckpt_replay_begin(ring, 3)
        assert key == (("cpu", None, ring.data_ptr()), 3) and rep is None and first is True
        reg[key] = (False, 4242)
        w = torch.ones(16)
        s1 = _w13._w13_rmsnorm_col_seed(w)
        assert s1 == 101 and rreg[int(w.data_ptr())] == 101
        state.update(recomp=True, first=False)
        key2, rep2, first2 = _w13._w13_ckpt_replay_begin(ring, 3)
        assert key2 == key and rep2 == (False, 4242) and first2 is False
        assert _w13._w13_ckpt_replay_begin(ring, 4)[1] is None
        assert _w13._w13_rmsnorm_col_seed(w) == 101 and state["ctr"] == 101  # replayed, counter untouched
        state.update(recomp=False, first=False)
        assert _w13._w13_rmsnorm_col_seed(w) == 102  # plain forward draws
    # pre-b6a1e0c: no registry -> inert
    with _mock.patch.object(_so_nv4m, "_RING_CKPT_REPLAY", None, create=True):
        assert _w13._w13_ckpt_replay_begin(ring, 3) == (None, None, False)


def _w13_seeded_ring(dev, amax=6.0):
    ring = _so_nv4m.create_nvfp4_amax_ring(dev)
    for s in range(_so_nv4m.NVFP4_RING_NUM_SITES):
        ring[s, :5] = torch.tensor([amax], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(ring, s)
    return ring


@_NEED_SM103
def test_1410_gpu_sr_seed_is_weight_parity_vs_upstream_delayed_gpu():
    """Every Wave-13 delayed NVFP4 fast path (TMA 48k fm0 SR, TMA dh fm2 SR, single-load SR-col, FP32 weight non-RHT
    `is_weight`, SR'd relu2-fwd) is bit-identical to upstream `_nvfp4_single_load_delayed_v1` with the SAME SR counter
    AND (on b6a1e0c) a NONZERO GPU SR seed buffer; ring next-amax slots match too."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1410)
    xb = torch.randn((384, 512), device=dev, dtype=torch.bfloat16, generator=g)
    da = torch.randn((384, 512), device=dev, dtype=torch.bfloat16, generator=g)
    wf = torch.randn((512, 384), device=dev, dtype=torch.float32, generator=g) * 0.05 + 1e-4
    up = _so_nv4m._nvfp4_single_load_delayed_v1
    up_iw = _w13._w13_callable_has_arg(up, "is_weight")
    gbuf = _so_nv4m._get_gpu_sr_seed_buf(xb.device) if _w13_has_b6a1e0c() else None
    saved_gbuf = gbuf.clone() if gbuf is not None else None
    cases = [  # (name, x, da, fm, use_rht, use_sr, use_sr_col, is_weight)
        ("fm0_tma_sr", xb, xb, 0, True, True, False, False),
        ("fm2_tma_sr", xb, da, 2, True, True, False, False),
        ("fm0_srcol", xb, xb, 0, True, False, True, False),
        ("fm0_w_fp32_nonrht_srcol", wf, wf, 0, False, False, True, True),
        ("fm0_w_fp32_rht", wf, wf, 0, True, False, False, True),
        ("fm1_sr", xb, xb, 1, True, True, False, False),
    ]
    try:
        for gval in ((0, 987654321) if gbuf is not None else (0,)):
            if gbuf is not None:
                gbuf.fill_(gval)
            for name, x, dd, fm, rht, sr, src, iw in cases:
                rings = {k: _w13_seeded_ring(xb.device) for k in ("up", "w13")}
                outs, ctr = {}, {}
                for k in ("up", "w13"):
                    _so_nv4m._SR_STEP_COUNTER = 7777
                    if k == "up":
                        kw = {"use_sr_col": True} if src else {}
                        if iw and up_iw:
                            kw = {"use_sr_col": bool(src), "is_weight": True}
                        x_up = x.to(torch.bfloat16) if (iw and (not up_iw) and x.dtype == torch.float32) else x
                        outs[k] = up(x_up, dd, rings[k], 1, 1.5, fm, rht, sr, True, 0, True, True, False, **kw)
                    else:
                        outs[k] = _w13._w13_exec_nvfp4_quant_delayed_fast(
                            x, dd, rings[k], 1, 1.5, fm, rht, sr, True, 0, True, True, False,
                            use_sr_col=src, is_weight=iw,
                        )
                    ctr[k] = _so_nv4m._SR_STEP_COUNTER
                assert ctr["up"] == ctr["w13"], f"{name}: SR counter draws differ {ctr}"
                for i, (a, b) in enumerate(zip(outs["up"], outs["w13"])):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), f"{name} gpu_seed={gval} out[{i}] differs"
                assert torch.equal(rings["up"], rings["w13"]), f"{name} gpu_seed={gval}: ring differs"
        if gbuf is not None:
            # sensitivity: the GPU seed must actually change SR output on b6a1e0c
            r0, r1 = _w13_seeded_ring(xb.device), _w13_seeded_ring(xb.device)
            gbuf.zero_()
            _so_nv4m._SR_STEP_COUNTER = 7777
            a0 = _w13._w13_exec_nvfp4_quant_delayed_fast(xb, xb, r0, 1, 1.5, 0, True, True, True, 0, True, True, False)
            gbuf.fill_(987654321)
            _so_nv4m._SR_STEP_COUNTER = 7777
            a1 = _w13._w13_exec_nvfp4_quant_delayed_fast(xb, xb, r1, 1, 1.5, 0, True, True, True, 0, True, True, False)
            assert not torch.equal(a0[0].view(torch.uint8), a1[0].view(torch.uint8)), "GPU SR seed ignored by TMA path"
    finally:
        if gbuf is not None and saved_gbuf is not None:
            gbuf.copy_(saved_gbuf)


@_NEED_SM103
def test_1410_ckpt_recompute_sr_bit_exact_vs_eager_b6_gpu():
    """Checkpoint replay (`_CheckpointFrame` FIFO): with forward col SR + bwd SR on a WARM (delayed) step, checkpointed
    grads == non-checkpointed grads (recompute replays the forward's SR seeds, draws none, tracks no next-amax)."""
    if not hasattr(_so_nv4m, "set_nvfp4_fwd_col_sr"):
        pytest.skip("upstream without Gen-10 fwd col SR")
    dev = torch.device("cuda")

    def _run(use_ckpt: bool):
        torch.manual_seed(1411)
        _so_nv4m.seed_nvfp4_sr_rank(0)
        D, F = 512, 1536
        nw = (1.0 + 0.1 * torch.randn(D, device=dev)).requires_grad_(True)
        w1 = (torch.randn(F, D, device=dev) * 0.05).requires_grad_(True)
        w2 = (torch.randn(D, F, device=dev) * 0.05).requires_grad_(True)
        ring = _so_nv4m.create_nvfp4_amax_ring(dev)
        grads = None
        for step in range(2):
            x = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            res = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn(2, 256, D, device=dev, dtype=torch.bfloat16)
            for p in (nw, w1, w2):
                p.grad = None

            def _f(xb, rb):
                return _w13._W13FastNVFP4MLPFn.apply(xb, rb, nw, w1, w2, ring, 1e-6, True, True, False, False, 2.2, True)

            out = grad_checkpoint(_f, x, res, use_reentrant=False) if (use_ckpt and step == 1) else _f(x, res)
            torch.autograd.backward([out[1]], [dy])
            grads = [t.grad.clone() for t in (x, res, nw, w1, w2)] + [ring.clone()]
        return grads

    prev = _so_nv4m.set_nvfp4_fwd_col_sr(True)
    try:
        g_ref = _run(False)
        g_ck = _run(True)
    finally:
        _so_nv4m.set_nvfp4_fwd_col_sr(prev)
    for i, (a, b) in enumerate(zip(g_ref, g_ck)):
        assert torch.equal(a, b), f"grad[{i}] differs (max {(a.float() - b.float()).abs().max()})"


# =============================================================================
# 5. Wave-13 v2 Regression Suite (#1520-4, #1521, #1524 1/3/4/5/6/7, #1541)
# =============================================================================

def _offline_eval_ptxas_spec(spec: tuple) -> tuple[str, int, int, int, int]:
    import os
    import re
    import subprocess
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.experimental.gluon._runtime import GluonASTSource

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    target = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads")
    reg_re = re.compile(r"Used\s+(\d+)\s+registers")

    label, mod_kind, fn_name, types_list, consts, div16, nw, mr = spec
    if mod_kind == "gluon":
        fn = getattr(_w13, fn_name)
        rt_names = [n for n in fn.arg_names if n not in consts]
        sig = dict(zip(rt_names, types_list))
        attrs = {(i,): [["tt.divisibility", 16]] for i in div16}
        opts = {"num_warps": nw}
        if mr is not None:
            opts["maxnreg"] = mr
        src = GluonASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
        ck = triton.compile(src, target=target, options=opts)
    else:
        mod = _w13 if mod_kind == "w13_triton" else (_so_nv4m if mod_kind == "so_mlp" else _so_nv4q)
        fn = getattr(mod, fn_name)
        rt_names = [n for n in fn.arg_names if n not in consts]
        sig = dict(zip(rt_names, types_list))
        attrs = {(i,): [["tt.divisibility", 16]] for i in div16}
        opts = {"num_warps": nw}
        if mr is not None:
            opts["maxnreg"] = mr
        src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
        ck = triton.compile(src, target=target, options=opts)

    max_ss, max_sl, max_regs = 0, 0, -1
    for extra in ([], ["--regAllocOptLevel=2"], ["-lineinfo"], ["-lineinfo", "--regAllocOptLevel=2"]):
        p = subprocess.run(
            [ptxas, *extra, "--gpu-name=sm_103a", "-v", "-o", "/dev/null", "-"],
            input=ck.asm["ptx"], text=True, capture_output=True, check=True,
        )
        m = spill_re.search(p.stderr)
        rm = reg_re.search(p.stderr)
        ss, sl = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        regs = int(rm.group(1)) if rm else -1
        max_ss = max(max_ss, ss)
        max_sl = max(max_sl, sl)
        max_regs = max(max_regs, regs)
    return label, max_ss, max_sl, max_regs, int(ck.metadata.shared)


def test_1524_offline_sm103a_ptxas_zero_spills_and_smem_cpu():
    """#1524-1 + #1505-1 + #1541: Offline `ptxas-blackwell --regAllocOptLevel=2 --gpu-name=sm_103a` sweep across ALL
    Wave-13 Gluon + Triton kernels AND all Wave-13-launched upstream kernels (`bf16`, `fp16`, `fp32`, RHT on/off)."""
    import concurrent.futures as cf
    import multiprocessing as mp
    from triton.experimental.gluon import language as ttgl

    def _td(dt: str, shape: list[int], lay) -> str:
        return f"tensordesc<{dt}[{','.join(str(v) for v in shape)}],{lay!r}>"

    td_bf16 = _td("bf16", [128, 128], _w13._W13_LAY128_BF16)
    td_fp32 = _td("fp32", [128, 128], _w13._W13_LAY128_FP32)
    td_fp8 = _td("fp8e4nv", [128, 128], _w13._W13_LAY128_FP8)
    td_u16 = _td("u16", [128, 32], _w13._W13_LAY32_U16)
    td_q64 = _td("bf16", [64, 64], ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.bfloat16))

    specs = []
    for td_in, tag in ((td_bf16, "bf16"), (td_fp32, "fp32")):
        for nr, nc in ((True, False), (False, True), (True, True)):
            for r2 in ((False, True) if tag == "bf16" else (False,)):
                specs.append((
                    f"g:mxfp8_quant:{tag}:{nr}:{nc}:{r2}", "gluon", "_w13_mxfp8_quant_tma_kernel",
                    [td_in, td_fp8, td_fp8, "*u8", "*u8", "i32", "i32"],
                    {"FP8_MAX": 448.0, "NEED_ROW": nr, "NEED_COL": nc, "RELU2_FWD": r2},
                    (3, 4), 4, None,
                ))
        for pa in (0, 1):
            for nr, nc in ((True, False), (False, True), (True, True)):
                specs.append((
                    f"g:mxfp8_p2:{tag}:{pa}:{nr}:{nc}", "gluon", "_w13_mxfp8_quant_packed2_tma_kernel",
                    [td_in, td_in, td_fp8, td_fp8, "*u8", "*u8", "i32", "i32", "i32"],
                    {"FP8_MAX": 448.0, "PACK_AXIS": pa, "NEED_ROW": nr, "NEED_COL": nc},
                    (4, 5), 4, None,
                ))

    for da in (False, True):
        specs.append((
            f"g:mxfp8_r2_bwd:{da}", "gluon", "_w13_mxfp8_relu2_bwd_tma_80k_kernel",
            [td_bf16, td_bf16, td_fp8, td_fp8, "*u8", "*u8", "i32", "i32"],
            {"FP8_MAX": 448.0, "DUAL_AXIS": da},
            (4, 5), 4, None,
        ))

    for wdt in ("*bf16", "*fp32"):
        for hres in (False, True):
            specs.append((
                f"g:stats_exact:{wdt}:{hres}", "gluon", "_w13_add_rmsnorm_stats_exact_kernel",
                ["*bf16", "*bf16", "*bf16", "*fp32", "i32", "i32", "i32"],
                {"eps": 1e-6, "HAS_RESIDUAL": hres},
                (0, 1, 2, 3, 5), 4, None,
            ))
        for da in (False, True):
            specs.append((
                f"g:rn_apply_mxfp8:{wdt}:{da}", "gluon", "_w13_rmsnorm_apply_mxfp8_tma_48k_kernel",
                [td_bf16, td_fp8, td_fp8, "*fp32", wdt, "*u8", "*u8", "i32", "i32", "i32"],
                {"FP8_MAX": 448.0, "DUAL_AXIS": da},
                (3, 4, 5, 6), 4, 128,
            ))

    for sr in (False, True):
        for gs in ((False, True) if sr else (False,)):
            for nr, nc in ((True, False), (False, True), (True, True)):
                specs.append((
                    f"g:nv4_48k:{sr}:{nr}:{nc}:{gs}", "gluon", "_w13_nvfp4_tmastore_48k_kernel",
                    [td_bf16, td_u16, td_u16, td_q64, "*i32", "*i32", "*fp32", "*u32", "*u32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "fp32", "*i32"],
                    {"USE_SR": sr, "NEED_ROW": nr, "NEED_COL": nc, "TRACK_NEXT_AMAX": True, "USE_GPU_SEED": gs},
                    (6, 7, 8, 9, 10), 4, 128,
                ))
                specs.append((
                    f"g:nv4_b3_48k:{sr}:{nr}:{nc}:{gs}", "gluon", "_w13_nvfp4_batched3_tmastore_48k_kernel",
                    [td_bf16, td_bf16, td_bf16, td_u16, td_u16, td_q64, "*i32", "*fp32", "*u32", "*u32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "fp32", "*i32"],
                    {"USE_SR": sr, "NEED_ROW": nr, "NEED_COL": nc, "TRACK_NEXT_AMAX": True, "USE_GPU_SEED": gs},
                    (6, 7, 8, 9, 10, 11), 4, 128,
                ))
                for fp8h in (False, True):
                    td_h = td_fp8 if fp8h else td_bf16
                    specs.append((
                        f"g:nv4_dh:{fp8h}:{sr}:{nr}:{nc}:{gs}", "gluon", "_w13_nvfp4_dh_bwd_tmastore_kernel",
                        [td_h, td_bf16, td_u16, td_u16, td_q64, "*fp32", "*i32", "*i32", "*fp32", "*u32", "*u32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "fp32", "*i32"],
                        {"IS_FP8_HPOS": fp8h, "USE_SR": sr, "NEED_ROW": nr, "NEED_COL": nc, "TRACK_NEXT_AMAX": True, "USE_GPU_SEED": gs},
                        (5, 8, 9, 10, 11, 12), 4, 128,
                    ))

    for sh in (False, True):
        for trk in (False, True):
            for nr, nc in ((True, True), (True, False)):
                td_hp = td_fp8 if sh else td_bf16
                specs.append((
                    f"g:nv4_r2_fwd:{sh}:{trk}:{nr}:{nc}", "gluon", "_w13_nvfp4_relu2_fwd_tmastore_kernel",
                    [td_bf16, td_hp, td_u16, td_u16, td_q64, "*i32", "*i32", "*fp32", "*fp32", "*fp32", "*u32", "*u32", "i32", "i32", "i32", "i32", "fp32", "fp32"],
                    {"NEED_ROW": nr, "NEED_COL": nc, "SAVE_HPOS": sh, "TRACK_NEXT_AMAX": trk},
                    (7, 8, 9, 10, 11), 4, 128,
                ))

    for D in (512, 2048, 3072, 4096):
        bd = 1 << (D - 1).bit_length()
        br_multi = 2 if bd >= 4096 else 4
        br_asym = 2 if bd >= 2048 else 4
        nw = 8 if bd >= 1024 else 4
        for xdt in ("*bf16", "*fp16", "*fp32"):
            for wdt in ("*bf16", "*fp16", "*fp32"):
                specs.append((
                    f"t:rnbwd_multi:{D}:{xdt}:{wdt}", "w13_triton", "_w13_rmsnorm_bwd_multi_br_kernel",
                    [xdt, wdt, xdt, xdt, xdt, xdt, xdt, "*fp32", xdt, "*fp32", "i32"],
                    {"D": D, "BLOCK_R": br_multi, "BLOCK_D": bd, "HAS_DY2": True, "HAS_DY3": True, "HAS_DY4": True, "HAS_DSUM": True},
                    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), nw, None,
                ))
                specs.append((
                    f"t:rnbwd_asym:{D}:{xdt}:{wdt}", "w13_triton", "_w13_rmsnorm_bwd_asym_kv_br_kernel",
                    [xdt, wdt, "*fp32", xdt, xdt, xdt, xdt, xdt, "*fp32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32"],
                    {"STRIDE": 2, "D": D, "BLOCK_R": br_asym, "BLOCK_D": bd, "HAS_Q": True, "HAS_K": True, "HAS_V": True, "HAS_DSUM": True},
                    (0, 1, 2, 3, 4, 5, 6, 7, 8), nw, None,
                ))

    sl_has_gs = "sr_seed_ptr" in _so_nv4m._nvfp4_single_load_128x128_kernel.arg_names
    sl_has_iw = "IS_WEIGHT" in _so_nv4m._nvfp4_single_load_128x128_kernel.arg_names
    amax_has_iw = "IS_WEIGHT" in _so_nv4m._nvfp4_fused_amax_kernel.arg_names
    for dt, torch_dt in (("*bf16", torch.bfloat16), ("*fp16", torch.float16), ("*fp32", torch.float32)):
        for fm in (0, 1, 2):
            c_amax = {"FUSE_MODE": fm, "BLOCK": 8192, **({"IS_WEIGHT": (fm == 0)} if amax_has_iw else {})}
            specs.append((
                f"up:amax:{dt}:{fm}", "so_mlp", "_nvfp4_fused_amax_kernel",
                [dt, dt, "*i32", "i32"], c_amax, (0, 1), 8, None,
            ))
            for rht in (True, False):
                nw = 8 if (fm == 2 or not rht) else 4
                for sr, src in ((False, False), (True, False), (False, True)):
                    any_sr = sr or src
                    occ = _w13._w13_rtn_occupancy_kw(nw, any_sr, dtype=torch_dt)
                    mr = occ.get("maxnreg")
                    types = [dt, dt, "*bf16", "*i32", "*i32", "*fp32", "*u16", "*u32", "*u16", "*u32"] + (["*i32"] if sl_has_gs else []) + ["i32", "i32", "i32", "i32", "i32", "i32", "fp32"]
                    div16 = (0, 1, 2, 5, 6, 7, 8, 9, 12, 13) if sl_has_gs else (0, 1, 2, 5, 6, 7, 8, 9, 11, 12)
                    c_sl = {
                        "FUSE_MODE": fm, "USE_RHT": rht, "USE_SR": sr, "USE_PTX": True,
                        "NEED_ROW": True, "NEED_COL": True, "TRACK_NEXT_AMAX": True, "IS_DELAYED": True,
                        "SR_COL": src,
                        **({"IS_WEIGHT": (fm == 0)} if sl_has_iw else {}),
                        **({"USE_GPU_SEED": (any_sr and sl_has_gs)} if sl_has_gs else {}),
                    }
                    specs.append((
                        f"up:sl:{dt}:fm{fm}:rht{rht}:sr{sr}:src{src}:mr{mr}", "so_mlp", "_nvfp4_single_load_128x128_kernel",
                        types, c_sl, div16, nw, mr,
                    ))

    rn_s2_gs = "sr_seed_ptr" in _so_nv4m._rmsnorm_nvfp4_single_load_128x128_kernel.arg_names
    for xdt in ("*bf16", "*fp16", "*fp32"):
        for wdt in ("*bf16", "*fp32"):
            for rht in (True, False):
                s2_nw = 8 if not rht else 4
                for src in (False, True):
                    types = [xdt, "*fp32", wdt, "*bf16", "*fp32", "*fp32", "*u16", "*u32", "*u16", "*u32"] + (["*i32"] if rn_s2_gs else []) + ["i32", "i32", "i32", "i32", "i32", "i32"]
                    div16 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13) if rn_s2_gs else (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12)
                    c_s2 = {
                        "USE_RHT": rht, "USE_PTX": True, "NEED_ROW": True, "NEED_COL": True, "SR_COL": src,
                        **({"USE_GPU_SEED": (src and rn_s2_gs)} if rn_s2_gs else {}),
                    }
                    specs.append((
                        f"up:rn_s2:{xdt}:{wdt}:rht{rht}:src{src}", "so_mlp", "_rmsnorm_nvfp4_single_load_128x128_kernel",
                        types, c_s2, div16, s2_nw, None,
                    ))

    qkv_s2_gs = "sr_seed_ptr" in _so_nv4q._wave7_rmsnorm_nvfp4_128x128_kernel.arg_names
    for xdt in ("*bf16", "*fp16", "*fp32"):
        for wdt in ("*bf16", "*fp32"):
            for rht in (True, False):
                s2_nw = 8 if not rht else 4
                for src in (False, True):
                    types = [xdt, "*fp32", wdt, "*bf16", "*fp32", "*fp32", xdt, "*u16", "*u32", "*u16", "*u32"] + (["*i32"] if qkv_s2_gs else []) + ["i32", "i32", "i32", "i32", "i32", "i32"]
                    div16 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14) if qkv_s2_gs else (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13)
                    c_qs2 = {
                        "USE_RHT": rht, "USE_PTX": True, "WRITE_Y": True, "NEED_ROW": True, "NEED_COL": True, "SR_COL": src,
                        **({"USE_GPU_SEED": (src and qkv_s2_gs)} if qkv_s2_gs else {}),
                    }
                    specs.append((
                        f"up:qkv_rn_s2:{xdt}:{wdt}:rht{rht}:src{src}", "so_qkv", "_wave7_rmsnorm_nvfp4_128x128_kernel",
                        types, c_qs2, div16, s2_nw, None,
                    ))

    b3_gs = "sr_seed_ptr" in _so_nv4q._wave7_nvfp4_batched3_128x128_kernel.arg_names
    for dt, torch_dt in (("*bf16", torch.bfloat16), ("*fp16", torch.float16), ("*fp32", torch.float32)):
        for pm in (0, 1):
            for rht in (True, False):
                nw_b3 = 4 if rht else 8
                for sr, src in ((False, False), (True, False), (False, True)):
                    any_sr = sr or src
                    occ = _w13._w13_rtn_occupancy_kw(nw_b3, (pm != 0) or any_sr, dtype=torch_dt)
                    mr = occ.get("maxnreg")
                    types = [dt, dt, dt, "*bf16", "*i32", "*fp32", "*u16", "*u32", "*u16", "*u32"] + (["*i32"] if b3_gs else []) + ["i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "fp32"]
                    div16 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13) if b3_gs else (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
                    c_b3 = {
                        "PACK_MODE": pm, "USE_RHT": rht, "USE_SR": sr, "USE_PTX": True,
                        "NEED_ROW": True, "NEED_COL": True, "TRACK_NEXT_AMAX": True, "IS_DELAYED": True,
                        "SR_COL": src,
                        **({"USE_GPU_SEED": (any_sr and b3_gs)} if b3_gs else {}),
                    }
                    specs.append((
                        f"up:b3:{dt}:pm{pm}:rht{rht}:sr{sr}:src{src}:mr{mr}", "so_qkv", "_wave7_nvfp4_batched3_128x128_kernel",
                        types, c_b3, div16, nw_b3, mr,
                    ))

    rot_gs = "sr_seed_ptr" in _so_nv4m._rotate_amax_ring_kernel.arg_names
    for ns in (8, 16):
        specs.append((
            f"up:rot:{ns}", "so_mlp", "_rotate_amax_ring_kernel",
            ["*i32", "*i32"] if rot_gs else ["*i32"],
            {"N_SITES": ns, **({"ADVANCE_SR_SEED": True} if rot_gs else {})},
            (0,), 1, None,
        ))

    bad = []
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=16, mp_context=ctx) as ex:
        for label, ss, sl, regs, smem in ex.map(_offline_eval_ptxas_spec, specs, chunksize=8):
            if ss != 0 or sl != 0 or regs > 255 or smem > 99 * 1024:
                bad.append((label, ss, sl, regs, smem))
    assert not bad, f"sm_103a PTXAS spill/SMEM violations: {bad}"


def test_1524_strict_validation_and_need_col_false_seed_discipline_cpu():
    """#1524-7 & #1505-4: strict `amax_ring`, `norm_w`, and `da` validation (`ValueError`), FakeTensor/R==0 coverage on
    new custom ops, and `need_col=False, use_sr_col=True` drawing 0 seeds and preserving RTN."""
    x = torch.randn((128, 128), dtype=torch.bfloat16)
    w = torch.ones((128,), dtype=torch.float32)
    rstd = torch.ones((128,), dtype=torch.float32)
    ring_ok = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    qring_ok = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))

    # 1. FakeTensor + R==0 on new NVFP4 custom ops
    with FakeTensorMode():
        fx = torch.empty((130, 256), dtype=torch.bfloat16)
        fz = torch.empty((0, 256), dtype=torch.bfloat16)
        fr = torch.empty((8, 6), dtype=torch.int32)
        fq = torch.empty((16, 6), dtype=torch.int32)
        o_auto = torch.ops.gb300_w13_sm103.nvfp4_quant_dual_auto_sr_v1(fx, fx, 0, True, False, True, True, True, True)
        assert o_auto[0].shape == (192, 128) and o_auto[2].shape == (256, 96)
        o_auto_z = torch.ops.gb300_w13_sm103.nvfp4_quant_dual_auto_sr_v1(fz, fz, 0, True, False, True, True, False, False)
        assert o_auto_z[0].shape == (0, 128) and o_auto_z[2].shape == (256, 0)
        o_del = torch.ops.gb300_w13_sm103.nvfp4_quant_delayed_v1(
            fx, fx, fr, 1, 1.5, 2, True, True, True, 0, True, True, False, False, False, False
        )
        assert o_del[0].shape == (192, 128)
        fb = torch.empty((256, 256), dtype=torch.float32)
        o_b3_w = torch.ops.gb300_w13_sm103.nvfp4_batched3_delayed_v1(
            fb, fb, fb, fq, 12, 1.25, 0, True, False, True, 0, True, True, False, False, True
        )
        assert o_b3_w[0].shape == (3, 256, 128) and o_b3_w[2].shape == (256, 384)
        o_b3_g = torch.ops.gb300_w13_sm103.nvfp4_batched3_delayed_v1(
            fx, fx, fx, fq, 13, 2.0, 1, True, True, True, 0, True, True, False, False, False
        )
        assert o_b3_g[0].shape == (192, 384) and o_b3_g[2].shape == (768, 96)

    # 2. Malformed `amax_ring` rejected everywhere (`[64, 1]`, 1D, non-contiguous, float32, undersized)
    bad_rings = [
        torch.zeros((64, 1), dtype=torch.int32),
        torch.zeros((48,), dtype=torch.int32),
        torch.zeros((16, 12), dtype=torch.int32)[:, :6],  # non-contiguous
        torch.zeros((16, 6), dtype=torch.float32),
        torch.zeros((2, 6), dtype=torch.int32),  # undersized for site >= 2 / MLP / QKV
    ]
    for br in bad_rings:
        with pytest.raises(ValueError):
            _w13._w13_exec_nvfp4_quant_delayed_fast(x, x, br, 3, 1.5, 0, True, False, False, 0, True, True, False)
        for fx_flag in (False, True):
            with pytest.raises(ValueError):
                _w13._w13_exec_nvfp4_batched3_tmastore(x, x, x, br, 3, 1.5, 1, True, False, False, 0, True, True, fx_flag)
        with pytest.raises(ValueError):
            _w13._w13_exec_opt2_relu2_fwd_tmastore(x, br, 3, 1.5, 2.2, True, True, True, True, True)
        with pytest.raises(ValueError):
            _w13._w13_exec_opt2_dh_bwd_tmastore(x.to(torch.float8_e4m3fn), torch.ones(1), x, br, 3, 2.0, True, False, False, 0, True, True, True)
        with pytest.raises(ValueError):
            _w13._W13FastNVFP4MLPFn.apply(x, x, w, x, x, br, 1e-6, True, False, False, False, 2.2, True)
        with pytest.raises(ValueError):
            _w13._W13FastSharedQKVNVFP4Fn.apply(x, x, w, x, x, x, br, 1e-6, False, True, False, True, False, False, True)
        with pytest.raises(ValueError):
            _w13._W13FastNVFP4LinearFn.apply(x, x, br, 5, 6, 7, True, False, True, True, False, True)
    for br in bad_rings[:-1]:
        with pytest.raises(ValueError):
            _w13._w13_exec_rotate_amax_ring(br)

    # 3. Malformed `norm_w` (`(1,)`, `(1, 128)`, `(64,)`) rejected across ALL MXFP8 & NVFP4 RMSNorm fns
    for bw in (torch.ones((1,)), torch.ones((1, 128)), torch.ones((64,))):
        with pytest.raises(ValueError):
            _w13._impl_w13_add_rmsnorm_mxfp8_tma(x, x, bw, 1e-6, True, False, True)
        with pytest.raises(ValueError):
            _w13._impl_w13_rmsnorm_bwd_multi_fast(x, bw, x, x, x, x, x, rstd, False, False, False, False)
        with pytest.raises(ValueError):
            _w13._impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
                x[:72], bw, rstd[:72], x[:72], x[:44], x[:44], x[:72], True, True, True, False, 1, 72, 8, 2, 4, 8, 2
            )
        with pytest.raises(ValueError):
            _w13._w13_exec_add_rmsnorm_nvfp4_2stage_fast(x, x, bw, 1e-6, True, True, True, True)
        with pytest.raises(ValueError):
            _w13._w13_exec_qkv_rmsnorm_nvfp4_fast(x, x, bw, 1e-6, True, False, True, True, True)
        with pytest.raises(ValueError):
            _w13._W13AddRMSNormMXFP8ReLU2MLPFn.apply(x, x, bw, x, x, 1e-6, False)
        with pytest.raises(ValueError):
            _w13._W13AsymKVMXFP8Fn.apply(
                x[:72], x[:72], bw, x, x, x, 1, 72, 8, 2, 4, 8, 2, 1e-6, False,
                False, False, False, False, False, False,
            )
        with pytest.raises(ValueError):
            _w13._W13SharedQKVMXFP8Fn.apply(x, x, bw, x, x, x, 1e-6, False, False)
        with pytest.raises(ValueError):
            _w13._W13FastNVFP4MLPFn.apply(x, x, bw, x, x, ring_ok, 1e-6, True, False, False, False, 2.2, False)
        with pytest.raises(ValueError):
            _w13._W13FastSharedQKVNVFP4Fn.apply(x, x, bw, x, x, x, qring_ok, 1e-6, False, True, False, True, False, False, False)

    # 4. Mismatched `da` in `fuse_mode == 2` (`use_rht=True` AND `use_rht=False`) rejected
    da_bad = torch.randn((64, 128), dtype=torch.bfloat16)
    for rht in (True, False):
        with pytest.raises(ValueError, match="da.shape"):
            _w13._w13_exec_nvfp4_quant_delayed_fast(x, da_bad, ring_ok, 1, 1.5, 2, rht, False, False, 0, True, True, False)
        with pytest.raises(ValueError, match="da.shape"):
            _w13._w13_exec_nvfp4_quant_dual_auto_sr(x, da_bad, 2, rht, False, True, True)
    with pytest.raises(ValueError):
        _w13._w13_exec_opt2_dh_bwd_tmastore(x.to(torch.float8_e4m3fn), torch.ones(1), da_bad, ring_ok, 1, 2.0, True, False, False, 0, True, True, True)

    # 5. `need_col=False` with `use_sr_col=True, use_sr=False` draws 0 SR seeds and preserves RTN!
    c0 = int(_so_nv4m._SR_STEP_COUNTER)
    r_a, r_b = ring_ok.clone(), ring_ok.clone()
    out_srcol = _w13._w13_exec_nvfp4_quant_delayed_fast(
        x, x, r_a, 0, 1.5, 0, True, False, True, 0, True, False, True, use_sr_col=True
    )
    out_rtn = _w13._w13_exec_nvfp4_quant_delayed_fast(
        x, x, r_b, 0, 1.5, 0, True, False, True, 0, True, False, True, use_sr_col=False
    )
    assert int(_so_nv4m._SR_STEP_COUNTER) == c0
    assert torch.equal(out_srcol[0].view(torch.uint8), out_rtn[0].view(torch.uint8))

    a_srcol = _w13._w13_exec_nvfp4_quant_dual_auto_sr(x, x, 0, True, False, True, False, use_sr_col=True)
    a_rtn = _w13._w13_exec_nvfp4_quant_dual_auto_sr(x, x, 0, True, False, True, False, use_sr_col=False)
    assert int(_so_nv4m._SR_STEP_COUNTER) == c0
    assert torch.equal(a_srcol[0].view(torch.uint8), a_rtn[0].view(torch.uint8))

    b_srcol = _w13._w13_exec_nvfp4_batched3_tmastore(
        x, x, x, qring_ok.clone(), 12, 1.25, 0, True, False, True, 0, True, False, True, use_sr_col=True
    )
    b_rtn = _w13._w13_exec_nvfp4_batched3_tmastore(
        x, x, x, qring_ok.clone(), 12, 1.25, 0, True, False, True, 0, True, False, True, use_sr_col=False
    )
    assert int(_so_nv4m._SR_STEP_COUNTER) == c0
    assert torch.equal(b_srcol[0].view(torch.uint8), b_rtn[0].view(torch.uint8))

    _w13._w13_exec_add_rmsnorm_nvfp4_2stage_fast(x, x, w, 1e-6, True, True, True, False, use_sr_col=True)
    _w13._w13_exec_qkv_rmsnorm_nvfp4_fast(x, x, w, 1e-6, True, False, True, True, False, use_sr_col=True)
    assert int(_so_nv4m._SR_STEP_COUNTER) == c0


def test_1524_ckpt_frame_shared_module_and_retain_graph_replay_cpu():
    """#1524-3 (CPU): two sequential `checkpoint(use_reentrant=False)` calls sharing `norm_w`, weights, and `amax_ring`
    (call 1 cold exact -> call 2 warm delayed) + `retain_graph=True` replay bit-identically with 0 tape leaks."""
    import gc

    if not hasattr(_so_nv4m, "set_nvfp4_fwd_col_sr"):
        pytest.skip("upstream without Gen-10 fwd col SR")

    def _run_two_pass(use_ckpt: bool, retain: bool = False):
        torch.manual_seed(2026)
        _so_nv4m.seed_nvfp4_sr_rank(0)
        D, F = 128, 256
        nw = (1.0 + 0.1 * torch.randn(D)).requires_grad_(True)
        w1 = (torch.randn(F, D) * 0.05).requires_grad_(True)
        w2 = (torch.randn(D, F) * 0.05).requires_grad_(True)
        ring = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
        x = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
        res = torch.randn(2, 64, D, dtype=torch.bfloat16, requires_grad=True)
        dy1 = torch.randn_like(x)
        dy2 = torch.randn_like(x)

        def _blk(xb, rb):
            return _w13._W13FastNVFP4MLPFn.apply(xb, rb, nw, w1, w2, ring, 1e-6, True, True, False, False, 2.2, True)

        with _mock.patch.object(_g_sm103, "_nvfp4_scaled_mm_fast", side_effect=_cpu_nvfp4_mm_emulated):
            s1, y1 = grad_checkpoint(_blk, x, res, use_reentrant=False) if use_ckpt else _blk(x, res)
            s2, y2 = grad_checkpoint(_blk, s1, y1, use_reentrant=False) if use_ckpt else _blk(s1, y1)
            torch.autograd.backward([y2], [dy1], retain_graph=retain)
            g1 = [t.grad.clone() for t in (x, res, nw, w1, w2)]
            if retain:
                for t in (x, res, nw, w1, w2):
                    t.grad = None
                torch.autograd.backward([y2], [dy2], retain_graph=False)
                g2 = [t.grad.clone() for t in (x, res, nw, w1, w2)]
                return g1, g2, ring.clone()
            return g1, ring.clone()

    _w13._W13_CKPT_FRAME_TAPES.clear()
    prev = _so_nv4m.set_nvfp4_fwd_col_sr(True)
    try:
        ref1, ref2, r_ref = _run_two_pass(False, retain=True)
        ck1, ck2, r_ck = _run_two_pass(True, retain=True)
    finally:
        _so_nv4m.set_nvfp4_fwd_col_sr(prev)
    for a, b in zip(ref1 + ref2 + [r_ref], ck1 + ck2 + [r_ck]):
        assert torch.equal(a, b)
    gc.collect()
    assert len(_w13._W13_CKPT_FRAME_TAPES) == 0


@_NEED_SM103
@pytest.mark.parametrize("use_ring", [True, False])
def test_1524_ckpt_shared_ring_and_gpu_seed_advance_between_passes_gpu(use_ring):
    """#1524-3 (GPU): two sequential `checkpoint(..., use_reentrant=False)` calls sharing `norm_w`/weights/`amax_ring`
     PLUS another layer rotating its ring (advancing `_GPU_SR_SEED_BUF` on `b6a1e0c`) AFTER those checkpointed blocks
    (so Pass 2 sees an advanced shared GPU seed buffer!) must stay 100% bit-identical to non-checkpointed eager across
    MLP, SharedQKV (`packed_w` + unpacked + ring-less), and Linear (`wo`)."""
    if not hasattr(_so_nv4m, "set_nvfp4_fwd_col_sr"):
        pytest.skip("upstream without Gen-10 fwd col SR")
    dev = torch.device("cuda", torch.cuda.current_device())

    def _run_suite(use_ckpt: bool):
        torch.manual_seed(1524)
        _so_nv4m.seed_nvfp4_sr_rank(0)
        if _w13_has_b6a1e0c():
            _so_nv4m._get_gpu_sr_seed_buf(dev).fill_(123456789)
        D, F = 256, 512
        nw_m = (1.0 + 0.1 * torch.randn(D, device=dev)).requires_grad_(True)
        w1 = (torch.randn(F, D, device=dev) * 0.05).requires_grad_(True)
        w2 = (torch.randn(D, F, device=dev) * 0.05).requires_grad_(True)
        nw_q = (1.0 + 0.1 * torch.randn(D, device=dev)).requires_grad_(True)
        wq = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)
        wk = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)
        wv = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)
        wo = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)

        m_ring = _so_nv4m.create_nvfp4_amax_ring(dev) if use_ring else None
        q_ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev) if use_ring else None
        other_ring = _so_nv4m.create_nvfp4_amax_ring(dev)

        outs_all = []
        # Step 0 seeds cold -> `WQKV` / `DQKV` packed_w active on Step 1 when `use_ring=True`!
        for step in range(2):
            for p in (nw_m, w1, w2, nw_q, wq, wk, wv, wo):
                p.grad = None
            x = torch.randn(2, 128, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            res = torch.randn(2, 128, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn(2, 128, D, device=dev, dtype=torch.bfloat16)

            def _qkv_wo(xb, rb):
                xs, _, q, k, v = _w13._W13FastSharedQKVNVFP4Fn.apply(
                    xb, rb, nw_q, wq, wk, wv, q_ring, 1e-6, False, True, True, use_ring, True, False, True
                )
                yo = _w13._W13FastNVFP4LinearFn.apply(
                    q + k + v, wo, q_ring,
                    _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                    True, True, use_ring, False, False, True,
                )
                return xs, yo

            def _mlp(xb, rb):
                return _w13._W13FastNVFP4MLPFn.apply(xb, rb, nw_m, w1, w2, m_ring, 1e-6, True, True, False, False, 2.2, True)

            if use_ckpt:
                s1, d1 = grad_checkpoint(_qkv_wo, x, res, use_reentrant=False)
                s2, d2 = grad_checkpoint(_qkv_wo, s1, d1, use_reentrant=False)
                s3, d3 = grad_checkpoint(_mlp, s2, d2, use_reentrant=False)
                s4, d4 = grad_checkpoint(_mlp, s3, d3, use_reentrant=False)
            else:
                s1, d1 = _qkv_wo(x, res)
                s2, d2 = _qkv_wo(s1, d1)
                s3, d3 = _mlp(s2, d2)
                s4, d4 = _mlp(s3, d3)

            # Rotate a separate ring AFTER Pass 1 (advances shared `_GPU_SR_SEED_BUF` on b6a1e0c before Pass 2!).
            _w13._w13_exec_rotate_amax_ring(other_ring, use_bwd_sr=True)

            torch.autograd.backward([s4 + d4], [dy])
            if step == 1:
                outs_all = [t.grad.clone() for t in (x, res, nw_m, w1, w2, nw_q, wq, wk, wv, wo)]
                if m_ring is not None and q_ring is not None:
                    outs_all.extend([m_ring.clone(), q_ring.clone()])
        return outs_all

    prev = _so_nv4m.set_nvfp4_fwd_col_sr(True)
    try:
        ref = _run_suite(False)
        got = _run_suite(True)
    finally:
        _so_nv4m.set_nvfp4_fwd_col_sr(prev)
        if _w13_has_b6a1e0c():
            _so_nv4m._get_gpu_sr_seed_buf(dev).zero_()
    for idx, (a, b) in enumerate(zip(ref, got)):
        assert torch.equal(a, b), f"use_ring={use_ring} item[{idx}] mismatch (max {(a.float() - b.float()).abs().max()})"


@_NEED_SM103
@pytest.mark.parametrize("fwd_col_sr", [True, False])
def test_1524_ringless_and_nonpow2_cudagraph_sr_refresh_and_opcheck_gpu(fwd_col_sr):
    """#1524-4: Ring-less (`MLP`, `SharedQKV`, `Linear`) AND non-pow2 `[13, 6]` `amax_ring` CUDA-Graph replays refresh
    SR masks on BOTH `fwd_col_sr=True` AND bwd-only `fwd_col_sr=False` (`use_bwd_sr=True`), plus `opcheck` on new ops."""
    if not hasattr(_so_nv4m, "set_nvfp4_fwd_col_sr"):
        pytest.skip("upstream without Gen-10 fwd col SR")
    dev = torch.device("cuda", torch.cuda.current_device())
    D, F = 256, 512

    # 1. `torch.library.opcheck` on the 3 new custom ops (once on fwd_col_sr=True)
    if fwd_col_sr:
        ox = torch.randn((128, 128), device=dev, dtype=torch.bfloat16)
        orng = _w13_seeded_ring(dev)
        oq = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        oq[:, :5] = torch.tensor([4.0], dtype=torch.float32, device=dev).view(torch.int32)
        for s in range(oq.shape[0]):
            _so_nv4m._mark_ring_site_seeded(oq, s)
        torch.library.opcheck(
            torch.ops.gb300_w13_sm103.nvfp4_quant_dual_auto_sr_v1.default,
            (ox, ox, 0, True, True, True, True, True, False),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
        )
        torch.library.opcheck(
            torch.ops.gb300_w13_sm103.nvfp4_quant_delayed_v1.default,
            (ox, ox, orng.clone(), 1, 1.5, 0, True, True, True, 0, True, True, False, False, False, False),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
        )
        torch.library.opcheck(
            torch.ops.gb300_w13_sm103.nvfp4_batched3_delayed_v1.default,
            (ox, ox, ox, oq.clone(), 13, 2.0, 1, True, True, True, 0, True, True, False, False, False),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
        )

    if not _w13_has_b6a1e0c():
        return

    gbuf = _so_nv4m._get_gpu_sr_seed_buf(dev)
    prev = _so_nv4m.set_nvfp4_fwd_col_sr(fwd_col_sr)
    try:
        # Case A: Ring-less MLP, SharedQKV, Linear, and non-pow2 [13, 6] Linear each advance `_GPU_SR_SEED_BUF` and vary grads
        x_s = torch.randn(2, 128, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        r_s = torch.randn(2, 128, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        dy_s = torch.randn(2, 128, D, device=dev, dtype=torch.bfloat16)
        nw = (1.0 + 0.1 * torch.randn(D, device=dev)).requires_grad_(True)
        w1 = (torch.randn(F, D, device=dev) * 0.05).requires_grad_(True)
        w2 = (torch.randn(D, F, device=dev) * 0.05).requires_grad_(True)
        wq = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)
        wk = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)
        wv = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)
        wo = (torch.randn(D, D, device=dev) * 0.05).requires_grad_(True)
        nonpow2_ring = torch.zeros((13, 6), device=dev, dtype=torch.int32)
        nonpow2_ring[:, :5] = torch.tensor([6.0], dtype=torch.float32, device=dev).view(torch.int32)

        def _make_runners():
            return [
                ("ringless_mlp", lambda: _w13._W13FastNVFP4MLPFn.apply(x_s, r_s, nw, w1, w2, None, 1e-6, True, True, False, False, 2.2, True)[1], w1),
                ("ringless_qkv", lambda: sum(_w13._W13FastSharedQKVNVFP4Fn.apply(x_s, r_s, nw, wq, wk, wv, None, 1e-6, False, True, True, False, False, False, True)[2:]), wq),
                ("ringless_lin", lambda: _w13._W13FastNVFP4LinearFn.apply(x_s, wo, None, 3, 4, 9, True, True, False, True, False, True), wo),
                ("nonpow2_lin", lambda: _w13._W13FastNVFP4LinearFn.apply(x_s, wo, nonpow2_ring, 3, 4, 9, True, True, True, True, False, True), wo),
            ]

        cap_stream = torch.cuda.Stream(device=dev)
        for name, fwd_fn, w_param in _make_runners():
            # Warmup on the same dedicated stream `cap_stream` + delete graph refs so `AccumulateGrad` never holds stream 0.
            cap_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(cap_stream):
                y_w = fwd_fn()
                g_w = torch.autograd.grad(y_w, (x_s, w_param), dy_s)
                del y_w, g_w
            cap_stream.synchronize()

            gbuf.fill_(7)
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=cap_stream):
                y_g = fwd_fn()
                g_tuple = torch.autograd.grad(y_g, (x_s, w_param), dy_s)
            cap_stream.synchronize()
            s_after_cap = int(gbuf.item())
            with torch.cuda.stream(cap_stream):
                cg.replay()
            cap_stream.synchronize()
            s_rep1 = int(gbuf.item())
            dx1, dw1 = g_tuple[0].clone(), g_tuple[1].clone()
            with torch.cuda.stream(cap_stream):
                cg.replay()
            cap_stream.synchronize()
            s_rep2 = int(gbuf.item())
            dx2, dw2 = g_tuple[0].clone(), g_tuple[1].clone()
            assert s_rep1 != s_after_cap and s_rep2 != s_rep1, f"{name} (fwd_col_sr={fwd_col_sr}): GPU SR seed froze"
            assert not (torch.equal(dx1, dx2) and torch.equal(dw1, dw2)), f"{name} (fwd_col_sr={fwd_col_sr}): grads froze across replays"

        # Cold manual CUDAGraph capture when `_GPU_SR_SEED_BUFS` starts empty: must NOT record `torch.zeros` memset!
        buf_map = getattr(_so_nv4m, "_GPU_SR_SEED_BUFS", None)
        if isinstance(buf_map, dict) and dev.index is not None:
            saved_buf = buf_map.pop(int(dev.index), None)
            try:
                cg_cold = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_cold, stream=cap_stream):
                    _w13._w13_rotate_ring_or_advance_sr(
                        x_s, None, use_ring=False, rotate_ring=True, need_bwd=True, use_bwd_sr=True
                    )
                cap_stream.synchronize()
                cold_buf = buf_map[int(dev.index)]
                v0 = int(cold_buf.item())
                with torch.cuda.stream(cap_stream):
                    cg_cold.replay()
                cap_stream.synchronize()
                v1 = int(cold_buf.item())
                with torch.cuda.stream(cap_stream):
                    cg_cold.replay()
                cap_stream.synchronize()
                v2 = int(cold_buf.item())
                assert v1 != v0 and v2 != v1, f"Cold CUDAGraph SR seed froze: {(v0, v1, v2)}"
                del cg_cold
            finally:
                if saved_buf is not None:
                    buf_map[int(dev.index)] = saved_buf
    finally:
        _so_nv4m.set_nvfp4_fwd_col_sr(prev)
        gbuf.zero_()


@_NEED_SM103
@pytest.mark.parametrize("use_rht", [True, False])
def test_1524_fp32_owner_vs_bf16_peer_and_fp16_autocast_weight_exactness_gpu(use_rht):
    """#1524-5 & #1524-6 + #1541: On BOTH `bb0530a` and `b6a1e0c`, FP32 master weights vs BF16 all-gather peers produce
    0 byte diffs + identical `s_global` across cold exact, warm delayed, ring-less auto-SR, and `batched3(pack_mode=0)`,
    and `autocast(cuda, float16)` NEVER casts `is_weight=True` / `pack_mode=0` weights to FP16."""
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(1525 + int(use_rht))
    # Construct FP32 weights with rich sub-BF16 mantissa bits that differ between FP32, BF16, and FP16 rounding!
    w32_list = [torch.randn((256, 256), device=dev, dtype=torch.float32, generator=g) * 0.25 + 1.001953125e-2 for _ in range(3)]
    w16_list = [w.to(torch.bfloat16) for w in w32_list]
    empty = torch.empty((0,), device=dev, dtype=torch.bfloat16)

    # 1. Ring-less auto-SR (`is_weight=True`) + FP16 autocast weight preservation + misaligned view safety
    w32_unaligned = torch.empty((256, 257), device=dev, dtype=torch.float32)[:, 1:]
    w32_unaligned.copy_(w32_list[0])
    assert (w32_unaligned.data_ptr() & 15) != 0
    o_f32 = _w13._w13_exec_nvfp4_quant_dual_auto_sr(w32_list[0], empty, 0, use_rht, False, True, True, is_weight=True)
    o_bf16 = _w13._w13_exec_nvfp4_quant_dual_auto_sr(w16_list[0], empty, 0, use_rht, False, True, True, is_weight=True)
    o_unal = _w13._w13_exec_nvfp4_quant_dual_auto_sr(w32_unaligned, empty, 0, use_rht, False, True, True, is_weight=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        o_ac = torch.ops.gb300_w13_sm103.nvfp4_quant_dual_auto_sr_v1(
            w32_list[0], empty, 0, use_rht, False, True, True, False, True
        )
    for got in (o_f32, o_unal, o_ac):
        for i in range(5):
            assert torch.equal(got[i].view(torch.uint8), o_bf16[i].view(torch.uint8)), f"dual_auto_sr out[{i}] mismatch"

    # 2. Delayed quant: Step 0 (cold exact) + Step 1 (warm delayed) + FP16 autocast custom_op
    r_32 = _so_nv4m.create_nvfp4_amax_ring(dev)
    r_16 = _so_nv4m.create_nvfp4_amax_ring(dev)
    r_ac = _so_nv4m.create_nvfp4_amax_ring(dev)
    for step in range(2):
        d_32 = _w13._w13_exec_nvfp4_quant_delayed_fast(
            w32_list[0], empty, r_32, 0, 1.25, 0, use_rht, False, False, 0, True, True, False, is_weight=True
        )
        d_16 = _w13._w13_exec_nvfp4_quant_delayed_fast(
            w16_list[0], empty, r_16, 0, 1.25, 0, use_rht, False, False, 0, True, True, False, is_weight=True
        )
        with torch.amp.autocast("cuda", dtype=torch.float16):
            d_ac = torch.ops.gb300_w13_sm103.nvfp4_quant_delayed_v1(
                w32_list[0], empty, r_ac, 0, 1.25, 0, use_rht, False, False, 0, True, True, False, False, False, True
            )
        for i in range(5):
            assert torch.equal(d_32[i].view(torch.uint8), d_16[i].view(torch.uint8)), f"delayed step={step} out[{i}]"
            assert torch.equal(d_ac[i].view(torch.uint8), d_16[i].view(torch.uint8)), f"delayed autocast step={step} out[{i}]"
        assert torch.equal(r_32, r_16) and torch.equal(r_ac, r_16)

    # 3. Batched-3 `pack_mode == 0` (cold `force_exact_amax=True` + warm delayed + FP16 autocast custom_op)
    qr_32 = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    qr_16 = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    qr_ac = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    for r in (qr_32, qr_16, qr_ac):
        r[_so_nv4q.QKV_SITE_WQKV, :5] = torch.tensor([1.5], dtype=torch.float32, device=dev).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(r, _so_nv4q.QKV_SITE_WQKV)
    for fx_flag in (True, False):
        b_32 = _w13._w13_exec_nvfp4_batched3_tmastore(
            w32_list[0], w32_list[1], w32_list[2], qr_32, _so_nv4q.QKV_SITE_WQKV,
            1.25, 0, use_rht, False, False, 0, True, True, fx_flag,
        )
        b_16 = _w13._w13_exec_nvfp4_batched3_tmastore(
            w16_list[0], w16_list[1], w16_list[2], qr_16, _so_nv4q.QKV_SITE_WQKV,
            1.25, 0, use_rht, False, False, 0, True, True, fx_flag,
        )
        with torch.amp.autocast("cuda", dtype=torch.float16):
            b_ac = torch.ops.gb300_w13_sm103.nvfp4_batched3_delayed_v1(
                w32_list[0], w32_list[1], w32_list[2], qr_ac, _so_nv4q.QKV_SITE_WQKV,
                1.25, 0, use_rht, False, False, 0, True, True, fx_flag, False, False,
            )
        for i in range(5):
            assert torch.equal(b_32[i].view(torch.uint8), b_16[i].view(torch.uint8)), f"b3 fx={fx_flag} out[{i}]"
            assert torch.equal(b_ac[i].view(torch.uint8), b_16[i].view(torch.uint8)), f"b3 autocast fx={fx_flag} out[{i}]"
        assert torch.equal(qr_32, qr_16) and torch.equal(qr_ac, qr_16)

    # 4. MXFP8 `packed2` `pack_axis == 0` under FP16 autocast preserves BF16 rounding (never FP16!)
    if use_rht:
        m_16 = _w13._exec_w13_mxfp8_quant_packed2(w16_list[0], w16_list[1], 0, False, True, True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            m_ac = torch.ops.gb300_w13_sm103.mxfp8_quant_packed2_tma_v1(w32_list[0], w32_list[1], 0, False, True, True)
        for i in range(4):
            assert torch.equal(m_ac[i].view(torch.uint8), m_16[i].view(torch.uint8)), f"mxfp8 packed2 autocast out[{i}]"
        # End-to-end MLP under FP16 autocast: activations become FP16 while FP32 weights match BF16 peers!
        x_in = torch.randn(2, 128, 256, device=dev, dtype=torch.bfloat16)
        r_in = torch.randn(2, 128, 256, device=dev, dtype=torch.bfloat16)
        nw = torch.ones(256, device=dev, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            s_32, y_32 = _w13._W13FastNVFP4MLPFn.apply(
                x_in, r_in, nw, w32_list[0], w32_list[1], None, 1e-6, True, False, False, False, 2.2, False
            )
            s_16, y_16 = _w13._W13FastNVFP4MLPFn.apply(
                x_in, r_in, nw, w16_list[0], w16_list[1], None, 1e-6, True, False, False, False, 2.2, False
            )
        assert s_32.dtype == torch.float16 and y_32.dtype == torch.float16
        assert torch.equal(s_32, s_16) and torch.equal(y_32, y_16)
        # #1631-2: BF16 weight `65536.0` (> FP16 max `65504`) under FP16 CUDA autocast must NEVER overflow to `inf`!
        w_big = torch.full((128, 128), 65536.0, device=dev, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            mq_big = torch.ops.gb300_w13_sm103.mxfp8_quant_tma_v1(w_big, False, True, True, True)
            nq_big = torch.ops.gb300_w13_sm103.nvfp4_quant_dual_auto_sr_v1(
                w_big, empty, 0, True, False, True, True, False, True
            )
        assert torch.isfinite(mq_big[0].float()).all() and (mq_big[1].view(torch.uint8) != 255).all()
        assert torch.isfinite(nq_big[4]).all() and nq_big[4].item() > 0.0


def test_1615_1617_pickle_inference_mode_nested_and_compiled_ckpt_cpu(monkeypatch: pytest.MonkeyPatch):
    """CPU regression guard for `#1615` + `#1617` + `#1627`:
    1. `pickle.loads(pickle.dumps(patched_model))` round-trips `VOSHybridBlock`, `FlashAttention3D`, & `FP8Linear`
       AND `patch -> foreign_wrap -> unpatch -> patch -> unpatch` never clobbers foreign wrappers.
    2. `torch.inference_mode()` never poisons `_w13_empty_sentinel` before a training `save_for_backward`.
    3. Triple-nested + `retain_graph=True` eager `checkpoint(use_reentrant=False)` AND `aot_eager` `fullgraph=True`
       compiled nested `checkpoint(use_reentrant=False)` draw 0 extra SR seeds on recompute.
    4. Zero-frame `T == 0` AsymKV raises `ValueError` before any kernel launch, and dynamic `SymInt` shapes never specialize.
    """
    import pickle

    cpu = torch.device("cpu")
    # 1. Pickle round-trip + foreign wrapper preservation on patched trunk
    m = _build_5block_trunk(cpu, d_model=256, seed=7, min_m=64)
    _w13.patch_trunk_wave13_mxfp8_sm103(m)
    blks_rt = pickle.loads(pickle.dumps(m.blocks))
    assert isinstance(blks_rt[0]._apply_norm2_mlp_pair, _w13._W13BoundMethod)
    assert isinstance(blks_rt[4].mixer._run_out_proj, _w13._W13BoundMethod)
    assert isinstance(blks_rt[4].mlp.w1.forward, _w13._W13BoundMethod)
    lin = m.blocks[4].mlp.w1
    calls = []
    inner_fwd = lin.forward

    def _foreign_fwd(x):
        calls.append("foreign")
        return inner_fwd(x)

    lin.forward = _foreign_fwd  # type: ignore[method-assign]
    _w13.unpatch_trunk_wave13_mxfp8_sm103(m)
    assert lin.forward is _foreign_fwd
    _w13.patch_trunk_wave13_mxfp8_sm103(m)
    _w13.unpatch_trunk_wave13_mxfp8_sm103(m)
    assert lin.forward is _foreign_fwd
    _ = lin(torch.randn(4, 256))
    assert calls == ["foreign"]

    # 2. `torch.inference_mode()` sentinel non-poisoning
    _w13._W13_EMPTY_SENTINELS.clear()
    with torch.inference_mode():
        s_inf = _w13._w13_empty_sentinel(cpu, torch.bfloat16)
    assert not s_inf.is_inference()
    s_train = _w13._w13_empty_sentinel(cpu, torch.bfloat16)
    assert not s_train.is_inference()

    # 3. Zero-frame `T == 0` AsymKV forward guard
    x_z = torch.randn(1, 256, dtype=torch.bfloat16)
    nw_z = torch.ones(256, dtype=torch.float32)
    w_z = torch.randn(256, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="AsymKV fwd"):
        _w13._W13AsymKVMXFP8Fn.apply(
            x_z, None, nw_z, w_z, w_z, w_z,
            1, 1, 1, 0, 2, 2, 2, 1e-6, False,
            False, False, False, False, False, False,
        )

    # 4. Triple-nested + `retain_graph=True` eager checkpoint & `aot_eager` `fullgraph=True` nested checkpoint SR replay
    draws: list[int] = []
    orig_next = _so_nv4m._next_sr_seed

    def _spy_next() -> int:
        v = int(orig_next())
        draws.append(v)
        return v

    monkeypatch.setattr(_so_nv4m, "_next_sr_seed", _spy_next)
    monkeypatch.setattr(
        _g_sm103,
        "_nvfp4_scaled_mm_fast",
        lambda a, sa, sag, bt, sb, sbg, output_dtype=torch.bfloat16: (sag + sbg)
        .expand(a.shape[0], bt.shape[1])
        .to(output_dtype),
    )
    monkeypatch.setattr(
        _g_sm103,
        "_nvfp4_wgrad_scaled_mm_fast",
        lambda dyc, sdyc, sdyg, xct, sxc, sxg, w_dt: (sdyg + sxg).expand(dyc.shape[0], xct.shape[1]).to(w_dt),
    )
    if callable(getattr(_so_nv4m, "set_nvfp4_fwd_col_sr", None)) and callable(getattr(_so_nv4m, "_fwd_col_sr", None)):
        prev_col = bool(_so_nv4m._fwd_col_sr(True))
        _so_nv4m.set_nvfp4_fwd_col_sr(True)
    else:
        prev_col = None
        monkeypatch.setattr(_w13, "_w13_fwd_col_sr", lambda use_bwd_sr: bool(use_bwd_sr))
    try:
        x_c = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
        w1_c = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
        w2_c = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
        dy_c = torch.randn(128, 128, dtype=torch.bfloat16)

        def _nested_eager(z):
            h = grad_checkpoint(
                lambda u: grad_checkpoint(
                    lambda v: _w13._W13FastNVFP4LinearFn.apply(v, w1_c, None, 3, 4, 9, True, True, False, True, False, True),
                    u,
                    use_reentrant=False,
                ),
                z,
                use_reentrant=False,
            )
            return grad_checkpoint(
                lambda u: _w13._W13FastNVFP4LinearFn.apply(u, w2_c, None, 3, 4, 9, True, True, False, True, False, True),
                h,
                use_reentrant=False,
            )

        draws.clear()
        y_e = grad_checkpoint(_nested_eager, x_c, use_reentrant=False)
        assert len(draws) == 4, f"Expected 4 fwd col-SR draws (x+w1, h+w2), got {len(draws)}"
        draws.clear()
        y_e.backward(dy_c, retain_graph=True)
        assert len(draws) == 2, f"Expected ONLY 2 bwd dy draws (0 recompute redraws!), got {len(draws)}"
        draws.clear()
        y_e.backward(dy_c)
        assert len(draws) == 2, f"Expected ONLY 2 bwd dy draws on retain_graph replay, got {len(draws)}"

        # Compiled `aot_eager` `fullgraph=True` nested `checkpoint(use_reentrant=False)`
        torch._dynamo.reset()

        def _compiled_step(z, w_a):
            return grad_checkpoint(
                lambda u: grad_checkpoint(
                    lambda v: _w13._W13FastNVFP4LinearFn.apply(v, w_a, None, 3, 4, 9, True, True, False, True, False, True),
                    u,
                    use_reentrant=False,
                ),
                z,
                use_reentrant=False,
            )

        c_fn = torch.compile(_compiled_step, backend="aot_eager", fullgraph=True)
        draws.clear()
        y_comp = c_fn(x_c, w1_c)
        assert len(draws) == 2, f"Compiled fwd expected 2 draws, got {len(draws)}"
        draws.clear()
        y_comp.backward(dy_c)
        assert len(draws) == 1, f"Compiled bwd expected 1 dy draw (0 recompute redraws!), got {len(draws)}"

        assert blks_rt[0]._apply_norm2_mlp_pair.__func__ is _w13._w13_apply_norm2_mlp_pair
        # #1615-B1-2d + #1627: `aot_eager` `fullgraph=True` delayed-ring cold -> warm transition & MLP/QKV ckpt
        ring_m = _so_nv4m.create_nvfp4_amax_ring(cpu)
        nw_c = torch.ones(128, dtype=torch.float32, requires_grad=True)
        r_c = torch.randn(128, 128, dtype=torch.bfloat16, requires_grad=True)
        c_mlp_ck = torch.compile(
            lambda z, r: grad_checkpoint(
                lambda a, b: _w13._W13FastNVFP4MLPFn.apply(a, b, nw_c, w1_c, w2_c, ring_m, 1e-6, True, True, False, False, 2.2, True)[1],
                z, r, use_reentrant=False,
            ),
            backend="aot_eager",
            fullgraph=True,
        )
        draws.clear()
        ym0 = c_mlp_ck(x_c, r_c)
        d_fwd0 = len(draws)
        draws.clear()
        ym0.backward(dy_c)
        assert len(draws) == 2, f"Compiled MLP ckpt bwd expected 2 draws (dy + dh, 0 recompute!), got {len(draws)}"
        assert _g_sm103._gluon_is_ring_site_seeded(ring_m, _so_nv4m.SITE_W1)
        assert d_fwd0 == 4
    finally:
        if prev_col is not None:
            _so_nv4m.set_nvfp4_fwd_col_sr(prev_col)


@_NEED_SM103
def test_1627_compiled_ckpt_mlp_qkv_linear_gpu():
    """#1627 / #1629 / #1649 (GPU): `torch.compile(fullgraph=True)` + `checkpoint(use_reentrant=False)` on CUDA
    (`bb0530a` & `b6a1e0c`, cold & warm `amax_ring`, plus post-`inference_mode` cache check) draws 0 recompute SR seeds
    and matches compiled non-checkpointed execution bit-for-bit!"""
    dev = torch.device("cuda", torch.cuda.current_device())
    _w13.clear_wave13_caches()
    g = torch.Generator(device=dev).manual_seed(1627)
    x0 = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g)
    r0 = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    nw0 = 1.0 + 0.1 * torch.randn((128,), device=dev, dtype=torch.float32, generator=g)
    w10 = torch.randn((256, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    w20 = torch.randn((128, 256), device=dev, dtype=torch.float32, generator=g) * 0.05
    wq0 = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    wk0 = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    wv0 = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    wo0 = torch.randn((128, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    dy0 = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.1

    with torch.inference_mode():
        _ = _w13._W13FastNVFP4MLPFn.apply(x0, r0, nw0, w10, w20, None, 1e-6, True, False, False, False, 2.2, False)

    for seeded in (False, True):
        def _run_gpu(use_ck: bool):
            _so_nv4m.seed_nvfp4_sr_rank(0, 1627)
            if _w13_has_b6a1e0c():
                _w13._w13_up_gpu_sr_seed_buf(dev).fill_(777)  # type: ignore[union-attr]
            m_ring = _w13_seeded_ring(dev) if seeded else _so_nv4m.create_nvfp4_amax_ring(dev)
            q_ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
            if seeded:
                q_ring[:, :5] = torch.tensor([2.5], device=dev, dtype=torch.float32).view(torch.int32)
                for s_i in range(q_ring.shape[0]):
                    _so_nv4m._mark_ring_site_seeded(q_ring, s_i)
            xi = x0.clone().requires_grad_(True)
            ri = r0.clone().requires_grad_(True)
            nwi = nw0.clone().requires_grad_(True)
            w1i = w10.clone().requires_grad_(True)
            w2i = w20.clone().requires_grad_(True)
            wqi = wq0.clone().requires_grad_(True)
            wki = wk0.clone().requires_grad_(True)
            wvi = wv0.clone().requires_grad_(True)
            woi = wo0.clone().requires_grad_(True)

            def _step(xb, rb):
                xs, _, q, k, v = _w13._W13FastSharedQKVNVFP4Fn.apply(
                    xb, rb, nwi, wqi, wki, wvi, q_ring, 1e-6, False, True, True, True, True, False, True
                )
                yo = _w13._W13FastNVFP4LinearFn.apply(
                    q + k + v, woi, q_ring,
                    _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                    True, True, True, False, False, True,
                )
                return _w13._W13FastNVFP4MLPFn.apply(xs, yo, nwi, w1i, w2i, m_ring, 1e-6, True, True, False, False, 2.2, True)[1]

            cfn = torch.compile(
                (lambda a, b: grad_checkpoint(_step, a, b, use_reentrant=False)) if use_ck else _step,
                fullgraph=True,
            )
            y = cfn(xi, ri)
            y.backward(dy0)
            torch.cuda.synchronize()
            return y.detach(), xi.grad.clone(), w1i.grad.clone(), w2i.grad.clone(), wqi.grad.clone(), woi.grad.clone(), int(_so_nv4m._SR_STEP_COUNTER)

        torch._dynamo.reset()
        ref_t = _run_gpu(False)
        torch._dynamo.reset()
        got_t = _run_gpu(True)
        assert ref_t[6] == got_t[6], f"w13 GPU compiled ckpt redrew SR seeds: seeded={seeded} {ref_t[6]} vs {got_t[6]}"
        for idx_t in range(6):
            assert torch.equal(ref_t[idx_t], got_t[idx_t]), f"w13 GPU compiled ckpt mismatch seeded={seeded} idx={idx_t}"


# =============================================================================
# 6. Wave-13 v3 Audit Closure Suite (#1694, #1697, #1704, #1709 / #1723)
# =============================================================================

def test_1694_2a_compiled_shared_ring_multi_call_retain_graph_and_opcheck_cpu(monkeypatch: pytest.MonkeyPatch):
    """#1694-2a (CPU): zero `ctx.amax_ring` attributes; `opcheck` on `capture_ring_handle_v1`, `snapshot_ring_v1`, &
    `commit_bwd_ring_v1`; 2-call shared-ring (`cfn(x1); cfn(x2); (y1+y2).backward(retain_graph=True)`) AND in-graph
    3-call shared-ring (`cfn3(a, b, c, ring)`) under `aot_eager` & `inductor` `fullgraph=True` across MLP, SharedQKV,
    and Linear without AOT saved-tensor version-counter crashes."""
    src = Path(inspect.getfile(_w13)).read_text(encoding="utf-8")
    assert "ctx.amax_ring" not in src

    monkeypatch.setattr(
        _g_sm103,
        "_nvfp4_scaled_mm_fast",
        lambda a, sa, sag, bt, sb, sbg, output_dtype=torch.bfloat16: (sag + sbg)
        .expand(a.shape[0], bt.shape[1])
        .to(output_dtype),
    )
    monkeypatch.setattr(
        _g_sm103,
        "_nvfp4_wgrad_scaled_mm_fast",
        lambda dyc, sdyc, sdyg, xct, sxc, sxg, w_dt: (sdyg + sxg).expand(dyc.shape[0], xct.shape[1]).to(w_dt),
    )

    cpu = torch.device("cpu")
    ring_op = _so_nv4m.create_nvfp4_amax_ring(cpu)
    ring_op[:, :5] = torch.tensor([3.0], dtype=torch.float32).view(torch.int32)
    for s_i in range(ring_op.shape[0]):
        _so_nv4m._mark_ring_site_seeded(ring_op, s_i)
    anchor_op = torch.randn((16, 16), dtype=torch.bfloat16)
    h_t = torch.ops.gb300_w13_sm103.capture_ring_handle_v1(ring_op)
    snap_t = torch.ops.gb300_w13_sm103.snapshot_ring_v1(ring_op, h_t)
    after_t = snap_t.clone()
    after_t[_so_nv4m.SITE_DY, 5] = _so_nv4m._float_to_pos_i32(7.5)
    for op_fn, op_args in (
        (torch.ops.gb300_w13_sm103.capture_ring_handle_v1.default, (ring_op,)),
        (torch.ops.gb300_w13_sm103.snapshot_ring_v1.default, (ring_op, h_t)),
        (
            torch.ops.gb300_w13_sm103.commit_bwd_ring_v1.default,
            (anchor_op, h_t, snap_t, after_t, 1 << _so_nv4m.SITE_DY, -1),
        ),
    ):
        torch.library.opcheck(
            op_fn, op_args, test_utils=("test_schema", "test_autograd_registration", "test_faketensor")
        )
    assert int(ring_op[_so_nv4m.SITE_DY, 5].item()) == _so_nv4m._float_to_pos_i32(7.5)

    D, F = 128, 256
    nw = torch.ones(D, dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(F, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    w2 = (torch.randn(D, F, dtype=torch.float32) * 0.05).requires_grad_(True)
    wq = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    wk = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    wv = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    wo = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)

    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        m_ring = _so_nv4m.create_nvfp4_amax_ring(cpu)
        q_ring = _so_nv4q.create_nvfp4_qkv_amax_ring(cpu)
        l_ring = _so_nv4q.create_nvfp4_qkv_amax_ring(cpu)

        @torch.compile(backend=backend, fullgraph=True)
        def _c_step(xb, rb):
            xs, _, q, k, v = _w13._W13FastSharedQKVNVFP4Fn.apply(
                xb, rb, nw, wq, wk, wv, q_ring, 1e-6, False, True, True, True, False, False, True
            )
            yo = _w13._W13FastNVFP4LinearFn.apply(
                q + k + v, wo, l_ring,
                _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                True, True, True, True, False, True,
            )
            _, ym = _w13._W13FastNVFP4MLPFn.apply(
                xs, yo, nw, w1, w2, m_ring, 1e-6, True, True, False, False, 2.2, True
            )
            return ym

        # Step 0 (cold -> seeds all rings) + Step 1 (warm -> updates slot 5 across 2 shared-ring forwards + retain_graph)
        for step in range(2):
            for p in (nw, w1, w2, wq, wk, wv, wo):
                p.grad = None
            x1 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
            r1 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
            x2 = (torch.randn(64, D, dtype=torch.bfloat16) * 3.0).detach().requires_grad_(True)
            r2 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
            y1 = _c_step(x1, r1)
            y2 = _c_step(x2, r2)
            (y1.float().sum() * 2.0 + y2.float().sum() * 7.0).backward(retain_graph=True)
            assert x1.grad is not None and torch.isfinite(x1.grad).all()
            assert x2.grad is not None and torch.isfinite(x2.grad).all()
            (y1.float().sum() * 11.0 + y2.float().sum() * 3.0).backward()
            if step == 0:
                assert _so_nv4m._is_ring_site_seeded(m_ring, _so_nv4m.SITE_DY)
                assert _so_nv4m._is_ring_site_seeded(q_ring, _so_nv4q.QKV_SITE_DQKV)
                assert _so_nv4m._is_ring_site_seeded(q_ring, _so_nv4q.QKV_SITE_WQKV)
                assert _so_nv4m._is_ring_site_seeded(l_ring, _so_nv4q.QKV_SITE_DO)
            else:
                assert int(m_ring[_so_nv4m.SITE_DY, 5].item()) > 0
                assert int(l_ring[_so_nv4q.QKV_SITE_DO, 5].item()) > 0

        # In-graph 3-call shared-ring (`cfn3(a, b, c, ring)`) with asymmetric backward grad magnitudes:
        l_ring3 = _so_nv4q.create_nvfp4_qkv_amax_ring(cpu)
        l_ring3[:, :5] = torch.tensor([2.0], dtype=torch.float32).view(torch.int32)
        for s_i in range(l_ring3.shape[0]):
            _so_nv4m._mark_ring_site_seeded(l_ring3, s_i)

        @torch.compile(backend=backend, fullgraph=True)
        def _c_in_graph3(a, b, c, rng):
            o1 = _w13._W13FastNVFP4LinearFn.apply(
                a, wo, rng, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                True, False, True, True, False, True,
            )
            o2 = _w13._W13FastNVFP4LinearFn.apply(
                b, wo, rng, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                True, False, True, False, False, True,
            )
            o3 = _w13._W13FastNVFP4LinearFn.apply(
                c, wo, rng, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                True, False, True, False, False, True,
            )
            return o1 * 1.0 + o2 * 5.0 + o3 * 19.0

        a3 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        b3 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        c3 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        out3 = _c_in_graph3(a3, b3, c3, l_ring3)
        out3.float().sum().backward(retain_graph=True)
        slot5_bwd1 = int(l_ring3[_so_nv4q.QKV_SITE_DO, 5].item())
        assert slot5_bwd1 > 0
        (out3.float().sum() * 4.0).backward()
        slot5_bwd2 = int(l_ring3[_so_nv4q.QKV_SITE_DO, 5].item())
        assert slot5_bwd2 > slot5_bwd1, f"3rd in-graph call failed to publish slot 5 on {backend}: {slot5_bwd1} -> {slot5_bwd2}"

        # Compiled sibling `grad_checkpoint(use_reentrant=False)` blocks sharing `m_ring` (#1733-2: never zero W1 history!):
        sib_ring = _so_nv4m.create_nvfp4_amax_ring(cpu)
        sib_ring[:, :5] = torch.tensor([2.5], dtype=torch.float32).view(torch.int32)
        for s_i in range(sib_ring.shape[0]):
            _so_nv4m._mark_ring_site_seeded(sib_ring, s_i)

        @torch.compile(backend=backend)
        def _c_sibling_ckpts(u1, u2):
            _, h1 = grad_checkpoint(
                lambda a, b: _w13._W13FastNVFP4MLPFn.apply(a, b, nw, w1, w2, sib_ring, 1e-6, True, False, False, False, 2.2, True),
                u1, u2, use_reentrant=False,
            )
            _, h2 = grad_checkpoint(
                lambda a, b: _w13._W13FastNVFP4MLPFn.apply(a, b, nw, w1, w2, sib_ring, 1e-6, True, False, False, False, 2.2, True),
                h1, u2, use_reentrant=False,
            )
            return h2

        su1 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        su2 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        _c_sibling_ckpts(su1, su2).float().sum().backward()
        assert (sib_ring[_so_nv4m.SITE_W1, :5] > 0).all(), f"Compiled sibling ckpts zeroed SITE_W1 history on {backend}!"


def test_1694_2c_nested_reentrant_nonreentrant_sac_qkv_hash_and_opt2_ckpt_cpu(monkeypatch: pytest.MonkeyPatch):
    """#1694-2c (CPU):
    1. 2-level & 3-level nested `use_reentrant=True`, `use_reentrant=False`, and mixed checkpoints replay identical SR
       seeds across all passes (`[s0, s0, s0]` / `[s0, s0, s0, s0]`, never `[s0, s0, 0]`).
    2. Selective Activation Checkpointing (`context_fn` saving site 1 while recomputing site 2) preserves site-keyed FIFO.
    3. `_w13_exec_qkv_rmsnorm_nvfp4_fast` hashes `_SR_STEP_COUNTER` ONCE inside checkpoint (exact match to outside ckpt).
    4. `_w13_exec_opt2_relu2_fwd_tmastore` replays Pass-1 `amax_ring[s_idx, 4:5]` when `amax_ring` is rotated before Pass 2.
    """
    seen_seeds: list[int] = []
    orig_ref = _w13._w13_nvfp4_pytorch_ref

    def _spy_ref(xc, dac, fm, use_rht, use_sr, eff_seed, need_row, need_col, **kw):
        if bool(use_sr) or bool(kw.get("col_sr_on", False)):
            seen_seeds.append(int(eff_seed))
        return orig_ref(xc, dac, fm, use_rht, use_sr, eff_seed, need_row, need_col, **kw)

    monkeypatch.setattr(_w13, "_w13_nvfp4_pytorch_ref", _spy_ref)
    monkeypatch.setattr(_g_sm103, "_nvfp4_scaled_mm_fast", _cpu_nvfp4_mm_emulated)
    prev_col = _so_nv4m.set_nvfp4_fwd_col_sr(True) if hasattr(_so_nv4m, "set_nvfp4_fwd_col_sr") else None
    if prev_col is None:
        monkeypatch.setattr(_w13, "_w13_fwd_col_sr", lambda use_bwd_sr: bool(use_bwd_sr))
    try:
        D = 128
        w = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
        for r_outer, r_mid, r_inner in (
            (True, True, True),
            (False, False, False),
            (True, False, True),
            (False, True, False),
        ):
            _so_nv4m.seed_nvfp4_sr_rank(0, 4242)
            seen_seeds.clear()
            x = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)

            def _leaf(v):
                return _w13._W13FastNVFP4LinearFn.apply(v, w, None, 3, 4, 9, True, True, False, False, False, True)

            y = grad_checkpoint(
                lambda u1: grad_checkpoint(
                    lambda u2: grad_checkpoint(_leaf, u2, use_reentrant=r_inner),
                    u1,
                    use_reentrant=r_mid,
                ),
                x,
                use_reentrant=r_outer,
            )
            p1_seeds = list(seen_seeds)
            assert len(p1_seeds) == 2 and all(s > 0 for s in p1_seeds), p1_seeds
            ctr_after_p1 = int(_so_nv4m._SR_STEP_COUNTER)

            seen_seeds.clear()
            y.float().sum().backward()
            # Every recompute pass (2 pairs of `(x_col, w_col)`) + 1 final bwd `dy` seed:
            assert len(seen_seeds) >= 3 and (len(seen_seeds) - 1) % 2 == 0, seen_seeds
            recomp_pairs = [seen_seeds[i : i + 2] for i in range(0, len(seen_seeds) - 1, 2)]
            for pair in recomp_pairs:
                assert pair == p1_seeds, f"Nested ({r_outer},{r_mid},{r_inner}) seed mismatch: {pair} != {p1_seeds}"

        # 2. Selective Activation Checkpointing (`context_fn` saves site 1's output, recomputes site 2):
        from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

        ring_sac = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
        for s_i in (1, 2):
            ring_sac[s_i, :5] = torch.tensor([4.0], dtype=torch.float32).view(torch.int32)
            _so_nv4m._mark_ring_site_seeded(ring_sac, s_i)
        empty_b = torch.empty((0,), dtype=torch.bfloat16)

        def _policy_fn(ctx, op, *args, **kwargs):
            if op == torch.ops.gb300_w13_sm103.nvfp4_quant_delayed_v1.default and len(args) > 3 and int(args[3]) == 1:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        # Test SAC directly inside one checkpoint where op1 (`MUST_SAVE`) is saved and op2 (`PREFER_RECOMPUTE`) recomputes:
        sac_ring_box = [ring_sac]
        if not hasattr(torch.ops.gb300_w13_test, "sac_site_op"):
            @torch.library.custom_op("gb300_w13_test::sac_site_op", mutates_args=())
            def _sac_site_op(z_t: torch.Tensor, s_id: int) -> torch.Tensor:
                q_out = _w13._impl_w13_nvfp4_quant_delayed(
                    z_t.detach(), empty_b, sac_ring_box[0], int(s_id), 1.5, 0, True, True, True, 0, True, False, False
                )
                return z_t * q_out[4]

            @_sac_site_op.register_fake
            def _(z_t: torch.Tensor, s_id: int) -> torch.Tensor:
                return torch.empty_like(z_t)

        def _sac_policy2(ctx, op, *args, **kwargs):
            if op == torch.ops.gb300_w13_test.sac_site_op.default and len(args) > 1 and int(args[1]) == 1:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE

        class _SacTwoSitesFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, z_in):
                a1 = torch.ops.gb300_w13_test.sac_site_op(z_in, 1)
                a2 = torch.ops.gb300_w13_test.sac_site_op(z_in, 2)
                ctx.save_for_backward(a1, a2)
                return z_in * 2.0

            @staticmethod
            def backward(ctx, dz):
                a1, a2 = ctx.saved_tensors
                return dz + (a1 + a2) * 0.0

        _so_nv4m.seed_nvfp4_sr_rank(0, 9001)
        seen_seeds.clear()
        xs = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        ys = grad_checkpoint(
            _SacTwoSitesFn.apply, xs, use_reentrant=False, context_fn=lambda: create_selective_checkpoint_contexts(_sac_policy2)
        )
        assert len(seen_seeds) == 2 and seen_seeds[0] != seen_seeds[1]
        s_site1, s_site2 = seen_seeds[0], seen_seeds[1]
        seen_seeds.clear()
        ys.sum().backward()
        assert seen_seeds == [s_site2], f"SAC shifted site 2 onto wrong FIFO seed: {seen_seeds} vs [{s_site2}] (site1={s_site1})"

        # 3. `_w13_exec_qkv_rmsnorm_nvfp4_fast` single-hash parity inside vs outside checkpoint:
        xr = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        rr = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        nwr = torch.ones(D, dtype=torch.float32, requires_grad=True)
        _so_nv4m.seed_nvfp4_sr_rank(0, 7777)
        ref_qkv = _w13._w13_exec_qkv_rmsnorm_nvfp4_fast(xr, rr, nwr, 1e-6, True, False, True, True, True, use_sr_col=True)
        ctr_ref = int(_so_nv4m._SR_STEP_COUNTER)

        captured_col: list[torch.Tensor] = []
        _so_nv4m.seed_nvfp4_sr_rank(0, 7777)

        def _qkv_ck_fn(a, b):
            out = _w13._w13_exec_qkv_rmsnorm_nvfp4_fast(
                a.detach(), b.detach(), nwr.detach(), 1e-6, True, False, True, True, True, use_sr_col=True
            )
            captured_col.append(out[5].view(torch.uint8).clone())
            return (a + b) * out[7].detach()

        yc = grad_checkpoint(_qkv_ck_fn, xr, rr, use_reentrant=False)
        assert int(_so_nv4m._SR_STEP_COUNTER) == ctr_ref, "QKV RMSNorm ckpt Pass 1 double-hashed _SR_STEP_COUNTER!"
        yc.sum().backward()
        assert int(_so_nv4m._SR_STEP_COUNTER) == ctr_ref, "QKV RMSNorm ckpt Pass 2 advanced _SR_STEP_COUNTER!"
        assert len(captured_col) == 2
        assert torch.equal(captured_col[0], ref_qkv[5].view(torch.uint8))
        assert torch.equal(captured_col[1], ref_qkv[5].view(torch.uint8))

        # 4. `_w13_exec_opt2_relu2_fwd_tmastore` checkpoint replay when `amax_ring` is rotated before Pass 2:
        opt2_ring = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
        opt2_ring[_so_nv4m.SITE_A, :5] = torch.tensor([2.0], dtype=torch.float32).view(torch.int32)
        opt2_ring[_so_nv4m.SITE_A, 5] = torch.tensor([64.0], dtype=torch.float32).view(torch.int32)
        _so_nv4m._mark_ring_site_seeded(opt2_ring, _so_nv4m.SITE_A)
        h_in = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
        sa_seen: list[float] = []

        def _opt2_ck_fn(h_arg):
            res_o = _w13._w13_exec_opt2_relu2_fwd_tmastore(
                h_arg.detach(), opt2_ring, _so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False
            )
            sa_seen.append(float(res_o[4].item()))
            return h_arg * res_o[4].detach()

        yo2 = grad_checkpoint(_opt2_ck_fn, h_in, use_reentrant=False)
        # Rotate `opt2_ring` (`64.0` moves into active `slot 4`!) BEFORE Pass 2 recomputes:
        opt2_ring[_so_nv4m.SITE_A, 4] = torch.tensor([64.0], dtype=torch.float32).view(torch.int32)
        opt2_ring[_so_nv4m.SITE_A, 5] = 0
        yo2.sum().backward()
        assert len(sa_seen) == 2 and sa_seen[0] == sa_seen[1], f"Opt-2 ckpt replay read live rotated ring: {sa_seen}"
        assert int(opt2_ring[_so_nv4m.SITE_A, 5].item()) == 0, "Opt-2 ckpt replay mutated slot 5!"

        # 5. Sequential `use_reentrant=True` checkpoints sharing a cold -> warm ring match uncheckpointed (#1733-2):
        for step_re in range(2):
            _so_nv4m.seed_nvfp4_sr_rank(0, 6100 + step_re)
            r_ref = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu")) if step_re == 0 else r_ref  # noqa: F821
            _so_nv4m.seed_nvfp4_sr_rank(0, 6100 + step_re)
            r_ck = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu")) if step_re == 0 else r_ck  # noqa: F821
            xa1 = torch.randn(64, D, dtype=torch.bfloat16, requires_grad=True)
            xa2 = xa1.detach().clone().requires_grad_(True)
            _so_nv4m.seed_nvfp4_sr_rank(0, 6100 + step_re)
            o_ref = _w13._W13FastNVFP4LinearFn.apply(
                _w13._W13FastNVFP4LinearFn.apply(xa1, w.detach(), r_ref, 0, 1, 2, True, True, True, True, False, True),
                w.detach(), r_ref, 0, 1, 2, True, True, True, False, False, True,
            )
            o_ref.float().sum().backward()
            _so_nv4m.seed_nvfp4_sr_rank(0, 6100 + step_re)
            h_ck = grad_checkpoint(
                lambda u: _w13._W13FastNVFP4LinearFn.apply(u, w.detach(), r_ck, 0, 1, 2, True, True, True, True, False, True),
                xa2, use_reentrant=True,
            )
            o_ck = grad_checkpoint(
                lambda u: _w13._W13FastNVFP4LinearFn.apply(u, w.detach(), r_ck, 0, 1, 2, True, True, True, False, False, True),
                h_ck, use_reentrant=True,
            )
            o_ck.float().sum().backward()
            assert torch.equal(o_ref, o_ck) and torch.equal(xa1.grad, xa2.grad)
            assert torch.equal(r_ref, r_ck)
    finally:
        if prev_col is not None:
            _so_nv4m.set_nvfp4_fwd_col_sr(prev_col)


def test_1694_4_5cde_1704_2_device_guard_fullgraph_nores_fp64_mixed_fp32_autocast_cpu(monkeypatch: pytest.MonkeyPatch):
    """#1694-4, #1694-5c/5d/5e, #1704-2, & [P2] AsymKV `T==0, n_prefix>=1` (CPU + FakeTensor):
    - `#1694-4`: cached `run_fn` hit paths in `_w13_fast_tma_launch` & `_w13_fast_triton_launch` enter `torch.cuda.device`.
    - `#1694-5c`: `SharedQKV` `res_in=None` (`has_res=False`) `torch.compile(fullgraph=True)` backward succeeds.
    - `#1694-5d`: FP64 `dh_q` is never mutated in place by `_impl_w13_rmsnorm_bwd_asym_kv_dsum_fast`.
    - `#1694-5e`: mixed `(bf16, fp32)` `x_sum` promotes to `fp32` (`1.0 + 2^-10`), and `dx + dsum` near-cancellation
      computes in exact FP32 before rounding once.
    - `#1704-2`: backward `AutocastCUDA` impls never downcast saved `float32` forward activations (`70000.0` under FP16).
    - `[P2]`: AsymKV bwd supports `T == 0, n_prefix >= 1, L == n_prefix` while rejecting `T == 0, n_prefix == 0`.
    """
    # 1. `#1694-4`: deterministic device-context guard verification on cached `run_fn` hits
    entered_devs: list[Any] = []

    class _DummyCudaDevCtx:
        def __init__(self, dev):
            self.dev = dev
            self.active = False

        def __enter__(self):
            self.active = True
            entered_devs.append(("enter", self.dev))

        def __exit__(self, *exc):
            entered_devs.append(("exit", self.dev))
            self.active = False
            return False

    class _DummyStream:
        cuda_stream = 4242

    active_ctxs: list[_DummyCudaDevCtx] = []

    def _make_ctx(d):
        c = _DummyCudaDevCtx(d)
        active_ctxs.append(c)
        return c

    run_inside_ctx: list[bool] = []

    def _fake_run(*_args):
        run_inside_ctx.append(bool(active_ctxs and active_ctxs[-1].active))

    monkeypatch.setattr(_w13, "_w13_has_triton_hooks", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _make_ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _DummyStream())
    target_dev = torch.device("cuda", 1)
    _w13._W13_CK_CACHE[("test_tma_hit",)] = (_fake_run, 11, 22, object())
    _w13._W13_CK_CACHE[("test_tri_hit",)] = (_fake_run, 33, 44, object())
    try:
        _w13._w13_fast_tma_launch(None, ("test_tma_hit",), ("aud",), (2,), (4,), (True,), {}, target_dev)
        _w13._w13_fast_triton_launch(None, ("test_tri_hit",), ("aud",), (2,), (4,), {}, target_dev)
    finally:
        _w13._W13_CK_CACHE.pop(("test_tma_hit",), None)
        _w13._W13_CK_CACHE.pop(("test_tri_hit",), None)
    assert run_inside_ctx == [True, True]
    assert entered_devs == [("enter", target_dev), ("exit", target_dev), ("enter", target_dev), ("exit", target_dev)]

    # Restore real `torch.cuda` helpers before compile tests
    monkeypatch.undo()

    # 2. `#1694-5c`: `_W13FastSharedQKVNVFP4Fn` `res_in=None` under `torch.compile(fullgraph=True)`
    monkeypatch.setattr(
        _g_sm103,
        "_nvfp4_scaled_mm_fast",
        lambda a, sa, sag, bt, sb, sbg, output_dtype=torch.bfloat16: (sag + sbg)
        .expand(a.shape[0], bt.shape[1])
        .to(output_dtype),
    )
    monkeypatch.setattr(
        _g_sm103,
        "_nvfp4_wgrad_scaled_mm_fast",
        lambda dyc, sdyc, sdyg, xct, sxc, sxg, w_dt: (sdyg + sxg).expand(dyc.shape[0], xct.shape[1]).to(w_dt),
    )
    D = 128
    nw = torch.ones(D, dtype=torch.float32, requires_grad=True)
    wq = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    wk = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    wv = (torch.randn(D, D, dtype=torch.float32) * 0.05).requires_grad_(True)
    x_nr = torch.randn(2, 32, D, dtype=torch.bfloat16, requires_grad=True)
    q_ring = _so_nv4q.create_nvfp4_qkv_amax_ring(torch.device("cpu"))

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _c_qkv_nores(xb):
        _, _, q, k, v = _w13._W13FastSharedQKVNVFP4Fn.apply(
            xb, None, nw, wq, wk, wv, q_ring, 1e-6, False, True, False, True, False, False, True
        )
        return q + k + v

    (_c_qkv_nores(x_nr)).float().sum().backward()
    assert x_nr.grad is not None and torch.isfinite(x_nr.grad).all()

    # 3. `#1694-5d` + `[P2]` AsymKV `T == 0, n_prefix >= 1, L == n_prefix` & FP64 `dh_q` non-mutation
    x64 = torch.randn(6, 64, dtype=torch.float64)
    w64 = torch.linspace(0.5, 1.5, 64, dtype=torch.float64)
    rstd64 = torch.rsqrt(x64.square().mean(dim=-1) + 1e-6)
    dh_q64 = torch.randn(6, 64, dtype=torch.float64)
    dh_k64 = torch.randn(6, 64, dtype=torch.float64)
    dh_v64 = torch.randn(6, 64, dtype=torch.float64)
    dsum64 = torch.randn(6, 64, dtype=torch.float64)
    dh_q64_snap = dh_q64.clone()
    v0 = dh_q64._version
    dx_p, dw_p = _w13._impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
        x64, w64, rstd64, dh_q64, dh_k64, dh_v64, dsum64,
        True, True, True, True, 2, 3, 3, 0, 2, 2, 2,
    )
    assert dh_q64._version == v0 and torch.equal(dh_q64, dh_q64_snap), "FP64 dh_q mutated in place!"
    x_ref = x64.clone().requires_grad_(True)
    w_ref = w64.clone().requires_grad_(True)
    y_ref = x_ref * torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + 1e-6) * w_ref
    ((y_ref * (dh_q64 + dh_k64 + dh_v64)).sum() + (x_ref * dsum64).sum()).backward()
    assert torch.allclose(dx_p, x_ref.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(dw_p, w_ref.grad, atol=1e-11, rtol=1e-11)
    with pytest.raises(ValueError, match="AsymKV bwd"):
        _w13._impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
            x64[:0], w64, rstd64[:0], dh_q64[:0], dh_k64[:0], dh_v64[:0], dsum64[:0],
            True, True, True, True, 2, 0, 0, 0, 2, 2, 2,
        )

    # 4. `#1694-5e`: mixed `(bf16, fp32)` `x_sum` promotion + exact FP32 near-cancellation on `dx + dsum`
    xb = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    rf = torch.full((4, 64), 2.0**-10, dtype=torch.float32, requires_grad=True)
    nw64 = torch.ones(64, dtype=torch.float32)
    rn_out = _w13._impl_w13_add_rmsnorm_mxfp8_tma(xb.detach(), rf.detach(), nw64, 1e-6, True, True, False)
    assert rn_out[0].dtype == torch.float32 and torch.all(rn_out[0] - 1.0 == 2.0**-10)

    # Near-cancellation: `x` constant 1.0 -> RMSNorm projection term vanishes on `col=0..31` = +1, `col=32..63` = -1:
    x_nc = torch.ones((4, 64), dtype=torch.bfloat16)
    rstd_nc = torch.ones((4,), dtype=torch.float32)  # mean(x^2)=1 -> rstd=1 when eps=0
    dy_nc = torch.zeros((4, 64), dtype=torch.float32)
    dy_nc[:, :32] = -1.0 - 2.0**-9
    dy_nc[:, 32:] = 1.0 + 2.0**-9  # dot(dy, x) == 0 -> dx_rmsnorm == dy_nc!
    dsum_nc = torch.zeros((4, 64), dtype=torch.float32)
    dsum_nc[:, :32] = 1.0
    dsum_nc[:, 32:] = -1.0
    dx_nc, _ = _w13._impl_w13_rmsnorm_bwd_multi_fast(
        x_nc, nw64, dy_nc, dy_nc, dy_nc, dy_nc, dsum_nc, rstd_nc, False, False, False, True, out_fp32=True
    )
    assert dx_nc.dtype == torch.float32
    assert torch.allclose(dx_nc[:, :32], torch.full((4, 32), -2.0**-9), atol=1e-7)
    assert torch.allclose(dx_nc[:, 32:], torch.full((4, 32), 2.0**-9), atol=1e-7)

    # 5. `#1704-2`: backward `AutocastCUDA` impls preserve saved `float32` activations without downcasting
    h_big = torch.full((32, 64), 300.0, dtype=torch.float32)
    da_big = torch.full((32, 64), 200.0, dtype=torch.float32)  # 2 * 300 * 200 = 120000 (> FP16 max 65504, valid in E8M0+FP8!)
    x_big = torch.full((32, 64), 70000.0, dtype=torch.float32)
    rstd_big = torch.rsqrt(x_big.square().mean(dim=-1) + 1e-6)
    dy_big = torch.ones((32, 64), dtype=torch.float32)
    q_bwd = _w13._ac_w13_mxfp8_relu2_bwd(h_big, da_big, True)
    assert torch.isfinite(q_bwd[0].float()).all() and (q_bwd[1].view(torch.uint8) != 255).all()
    dx_ac, _ = _w13._ac_w13_rmsnorm_bwd_multi(
        x_big, nw64, dy_big, dy_big, dy_big, dy_big, dy_big, rstd_big, False, False, False, False
    )
    assert dx_ac.dtype == torch.float32 and torch.isfinite(dx_ac).all()
    with FakeTensorMode():
        fx32 = torch.empty((32, 64), device="cuda", dtype=torch.float32)
        fw32 = torch.empty((64,), device="cuda", dtype=torch.float32)
        fr32 = torch.empty((32,), device="cuda", dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            fdx_m, _ = torch.ops.gb300_w13_sm103.rmsnorm_bwd_multi_fast_v1(
                fx32, fw32, fx32, fx32, fx32, fx32, fx32, fr32, False, False, False, False
            )
            fdx_a, _ = torch.ops.gb300_w13_sm103.rmsnorm_bwd_asym_kv_dsum_fast_v1(
                fx32, fw32, fr32, fx32, fx32, fx32, fx32, True, True, True, False, 2, 16, 16, 0, 2, 2, 2
            )
        assert fdx_m.dtype == torch.float32 and fdx_a.dtype == torch.float32

    # 6. `#1733-1, 3, 4, 5` & `#1736-2`: stride-1 AsymKV bwd, transposed FakeTensor stride opcheck,
    #    `fuse_mode=2` autocast preservation, `_neg_view()` sign preservation, & `(fp64, fp32)` residual autocast:
    dx_s1, _ = _w13._impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
        torch.ones((2, 64), dtype=torch.float32),
        nw64,
        torch.ones((2,), dtype=torch.float32),
        torch.zeros((2, 64), dtype=torch.float32),
        torch.ones((2, 64), dtype=torch.float32),
        torch.zeros((2, 64), dtype=torch.float32),
        torch.zeros((2, 64), dtype=torch.float32),
        False, True, False, False, 1, 2, 0, 2, 1, 1, 1,
    )
    assert torch.allclose(dx_s1[0], dx_s1[1]), "Stride-1 AsymKV bwd dropped frame-1 K/V gradient!"

    xt_col = torch.randn(64, 10, dtype=torch.float32).t()  # non-contiguous (10, 64) stride (1, 10)
    wt_col = torch.ones(64, dtype=torch.float32)
    rt_col = torch.ones(10, dtype=torch.float32)
    dyt_col = torch.randn(64, 10, dtype=torch.float32).t()
    torch.library.opcheck(
        torch.ops.gb300_w13_sm103.rmsnorm_bwd_multi_fast_v1.default,
        (xt_col, wt_col, dyt_col, dyt_col, dyt_col, dyt_col, dyt_col, rt_col, False, False, False, False, False),
        test_utils=("test_faketensor",),
    )
    torch.library.opcheck(
        torch.ops.gb300_w13_sm103.rmsnorm_bwd_asym_kv_dsum_fast_v1.default,
        (xt_col, wt_col, rt_col, dyt_col, dyt_col, dyt_col, dyt_col, True, True, True, False, 2, 5, 5, 0, 1, 1, 2, False),
        test_utils=("test_faketensor",),
    )

    fm2_ring = _so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    q_fm2_a = _w13._ac_w13_nvfp4_quant_dual_auto_sr(h_big, da_big, 2, True, False, True, True)
    q_fm2_d = _w13._ac_w13_nvfp4_quant_delayed(
        h_big, da_big, fm2_ring, _so_nv4m.SITE_DH, 2.5, 2, True, False, True, 0, True, True, True
    )
    assert torch.isfinite(q_fm2_a[4]).all() and float(q_fm2_a[4].item()) > 10.0
    assert torch.isfinite(q_fm2_d[4]).all() and float(q_fm2_d[4].item()) > 10.0

    x_pos = torch.full((32, 64), 128.0, dtype=torch.bfloat16)
    q_neg_view = _w13._impl_w13_mxfp8_quant_tma(x_pos.neg(), False, True, True)
    q_neg_copy = _w13._impl_w13_mxfp8_quant_tma((-x_pos).clone(), False, True, True)
    assert torch.equal(q_neg_view[0].view(torch.uint8), q_neg_copy[0].view(torch.uint8))
    xb4 = torch.full((2, 2, 16, 32), 128.0, dtype=torch.bfloat16)
    qb_neg_view = _w13._impl_w13_mxfp8_bhld_to_blc_tma(xb4.neg(), True)
    qb_neg_copy = _w13._impl_w13_mxfp8_bhld_to_blc_tma((-xb4).clone(), True)
    assert torch.equal(qb_neg_view[0].view(torch.uint8), qb_neg_copy[0].view(torch.uint8))

    rn64 = _w13._ac_w13_add_rmsnorm_mxfp8(
        torch.ones((4, 64), dtype=torch.float64),
        torch.full((4, 64), 2.0**-20, dtype=torch.float32),
        nw64, 1e-6, True, False, False,
    )
    assert rn64[0].dtype == torch.float64 and torch.all(rn64[0] - 1.0 == 2.0**-20)


def test_1694_6_and_p2_hooks_custom_fwd_wrapper_unwrap_and_unpatch_cpu(monkeypatch: pytest.MonkeyPatch):
    """#1694-6 & [P2] (CPU):
    - Local forward/pre/backward/pre hooks, global module hooks, subclass `forward`, and instance `forward` on
      `norm1`, `norm2`, `mlp`, `w1`, `w2`, `wq`, `wk`, `wv`, `wo`, and `FP8Linear` bypass W13 fusion cleanly.
    - Unhashable child `nn.Module` (`__hash__ = None`), ordinary `.module` / `._orig_mod` children vs `DataParallel`.
    - Out-of-order unpatch preserves `_orig_w13_*` when an outer foreign wrapper is installed and removes it on LIFO unpatch.
    """
    cpu = torch.device("cpu")
    m = _build_5block_trunk(cpu, d_model=256, seed=19, min_m=16)

    class _UnhashableChild(nn.Module):
        __hash__ = None  # type: ignore[assignment]

    class _OrdinaryWithModuleAttr(nn.Module):
        def __init__(self, inner_lin: nn.Module, inner_blk: nn.Module):
            super().__init__()
            # Ordinary child attrs named `module` and `_orig_mod` registered outside `_modules` -> must NOT be unwrapped!
            self.__dict__["module"] = inner_lin
            self.__dict__["_orig_mod"] = inner_blk
            self.unhashable = _UnhashableChild()

    hidden_lin = FP8Linear(256, 256, bias=False)
    hidden_blk = copy.deepcopy(m.blocks[0])
    m.extra_holder = _OrdinaryWithModuleAttr(hidden_lin, hidden_blk)  # type: ignore[attr-defined]

    # Pre-install custom instance `forward` on one `FP8Linear` BEFORE `patch_trunk_wave13_mxfp8_sm103`:
    custom_lin = FP8Linear(256, 256, bias=False)
    custom_lin.forward = lambda z: z * 3.0  # type: ignore[method-assign]
    m.custom_lin = custom_lin  # type: ignore[attr-defined]

    with _mock.patch("torch.nn.parallel.data_parallel._get_available_device_type", return_value=None):
        dp_wrap = nn.DataParallel(m)
    rep = _w13.patch_trunk_wave13_mxfp8_sm103(dp_wrap)
    assert rep["blocks_patched"] == 5
    assert not getattr(hidden_lin, "_w13_fp8_linear_patched", False), "Unwrapped ordinary .module attribute!"
    assert not getattr(hidden_blk, "_w13_blk_patched", False), "Unwrapped ordinary ._orig_mod attribute!"
    assert not getattr(custom_lin, "_w13_fp8_linear_patched", False), "Patched over user custom FP8Linear.forward!"

    # Verify hook + custom-forward bypass across norm2/mlp/w1/w2, norm1/wq/wk/wv, wo, and FP8Linear:
    monkeypatch.setattr(_w13, "is_wave13_mxfp8_sm103_available", lambda _dev=None: True)
    blk_nv4 = m.blocks[1]  # G block (NVFP4 MLP + NVFP4 QKV + NVFP4 wo)
    blk_fp8 = m.blocks[4]  # A block (MXFP8 MLP + MXFP8 AsymKV + MXFP8 FA3D wo)

    x3 = torch.randn(2, 72, 256, dtype=torch.float32, requires_grad=True)
    r3 = torch.randn(2, 72, 256, dtype=torch.float32, requires_grad=True)

    # Global forward hook -> must bypass W13 fusion!
    gh_calls: list[str] = []
    gh = nn.modules.module.register_module_forward_hook(lambda mod, _i, _o: gh_calls.append(type(mod).__name__))
    try:
        assert _w13._w13_has_hooks_or_custom_fwd(blk_nv4.norm2, _w13._VOSRMSNorm.forward) is True
        _, y_gh = blk_nv4._apply_norm2_mlp_pair(x3, r3, 0.0)
        assert "VOSMLP" in gh_calls and "FP8Linear" in gh_calls and y_gh.shape == x3.shape
        gh_calls.clear()
        _ = blk_nv4._run_norm1_qkv_pending(x3, None, thw=(2, 6, 6), n_prefix_tokens=0, return_y=True, attn_mask=None)
        assert "RMSNorm" in gh_calls
    finally:
        gh.remove()

    # Global backward hook -> must also be detected!
    gbh = nn.modules.module.register_module_full_backward_hook(lambda _m, _gi, _go: None)
    try:
        assert _w13._w13_has_hooks_or_custom_fwd(blk_nv4.norm1, _w13._VOSRMSNorm.forward) is True
    finally:
        gbh.remove()

    # Local forward/backward hooks and instance `forward` overrides on each target submodule:
    for sub in (
        blk_nv4.norm2, blk_nv4.mlp, blk_nv4.mlp.w1, blk_nv4.mlp.w2,
        blk_nv4.norm1, blk_nv4.mixer.wq, blk_nv4.mixer.wk, blk_nv4.mixer.wv, blk_nv4.mixer.wo,
        blk_fp8.mixer.wo,
    ):
        h_loc = sub.register_forward_pre_hook(lambda _m, _inp: None)
        try:
            assert _w13._w13_has_hooks_or_custom_fwd(sub) is True
        finally:
            h_loc.remove()
        h_bwd = sub.register_full_backward_hook(lambda _m, _gi, _go: None)
        try:
            assert _w13._w13_has_hooks_or_custom_fwd(sub) is True
        finally:
            h_bwd.remove()

    # Custom instance `forward` on `w1`, `wq`, and `wo` bypasses W13 fusion:
    w1_hits: list[int] = []
    orig_w1_fwd = blk_fp8.mlp.w1.forward
    blk_fp8.mlp.w1.forward = lambda z: (w1_hits.append(1), orig_w1_fwd(z))[1]  # type: ignore[method-assign]
    try:
        with _mock.patch.object(_w13._W13AddRMSNormMXFP8ReLU2MLPFn, "apply", side_effect=AssertionError("fused over custom w1.forward")):
            _ = blk_fp8._apply_norm2_mlp_pair(x3, r3, 0.0)
        assert w1_hits == [1]
    finally:
        blk_fp8.mlp.w1.forward = orig_w1_fwd  # type: ignore[method-assign]

    # `#1733-6` & `#1748-1`: `DataParallel._replicate_for_data_parallel()`, `deepcopy`, & `unpatch` replica disarm!
    lin_dp = FP8Linear(32, 32, bias=False)
    with torch.no_grad():
        lin_dp.weight.fill_(1.0)
    _w13.patch_trunk_wave13_mxfp8_sm103(lin_dp)
    lin_dc = copy.deepcopy(lin_dp)
    with torch.no_grad():
        lin_dc.weight.fill_(3.0)
    assert torch.allclose(lin_dc(torch.ones((2, 32), dtype=torch.float32)), torch.full((2, 32), 96.0))
    lin_rep = lin_dp._replicate_for_data_parallel()
    lin_rep._parameters["bias"] = None
    lin_rep.weight = torch.full_like(lin_dp.weight, 2.0)  # type: ignore[assignment]
    out_rep = lin_rep(torch.ones((2, 32), dtype=torch.float32))
    assert torch.allclose(out_rep, torch.full((2, 32), 64.0)), f"DP replica read source weight: {out_rep[0, 0].item()}"
    _w13.unpatch_trunk_wave13_mxfp8_sm103(lin_dp)
    assert "_replicate_for_data_parallel" not in lin_dp.__dict__
    assert lin_rep.forward._active is False

    # Out-of-order unpatch when foreign wrapper reads `getattr(lin, "_orig_w13_fp8_linear_forward")`:
    target_lin = blk_fp8.mlp.w2
    assert hasattr(target_lin, "_orig_w13_fp8_linear_forward")

    def _outer_reading_orig_slot(z):
        return getattr(target_lin, "_orig_w13_fp8_linear_forward")(z) + 1.0

    target_lin.forward = _outer_reading_orig_slot  # type: ignore[method-assign]
    _w13.unpatch_trunk_wave13_mxfp8_sm103(dp_wrap)
    assert target_lin.forward is _outer_reading_orig_slot
    assert hasattr(target_lin, "_orig_w13_fp8_linear_forward"), "Out-of-order unpatch deleted _orig_w13_* under foreign wrapper!"
    out_for = target_lin(torch.zeros(4, target_lin.in_features))
    assert torch.all(out_for == 1.0)
    # Normal LIFO unpatched modules DO clean up `_orig_w13_*`:
    assert not hasattr(blk_fp8.mlp.w1, "_orig_w13_fp8_linear_forward")
    assert "_replicate_for_data_parallel" not in blk_fp8.mlp.w1.__dict__

    # Non-LIFO unpatch interoperability between `gluon_sm103`, `gluon_opt2`, and `wave13` in BOTH patch orders:
    m_nl = _build_5block_trunk(cpu, d_model=256, seed=21, min_m=16)
    _g_sm103.patch_trunk_gluon_sm103(m_nl)
    _opt2.patch_trunk_gluon_opt2_fp8_hpre(m_nl)
    _w13.patch_trunk_wave13_mxfp8_sm103(m_nl)
    _opt2.unpatch_trunk_gluon_opt2_fp8_hpre(m_nl)
    _g_sm103.unpatch_trunk_gluon_sm103(m_nl)
    _w13.unpatch_trunk_wave13_mxfp8_sm103(m_nl)
    assert "_apply_norm2_mlp_pair" not in m_nl.blocks[0].__dict__

    _w13.patch_trunk_wave13_mxfp8_sm103(m_nl)
    _g_sm103.patch_trunk_gluon_sm103(m_nl)
    _opt2.patch_trunk_gluon_opt2_fp8_hpre(m_nl)
    _w13.unpatch_trunk_wave13_mxfp8_sm103(m_nl)
    _opt2.unpatch_trunk_gluon_opt2_fp8_hpre(m_nl)
    _g_sm103.unpatch_trunk_gluon_sm103(m_nl)
    assert "_apply_norm2_mlp_pair" not in m_nl.blocks[0].__dict__


@_NEED_SM103
def test_1694_1704_gpu_compiled_shared_ring_nested_ckpt_mixed_fp32_and_autocast_bwd():
    """Live GB300 (`sm_103`) end-to-end verification of `#1694` + `#1704`:
    1. `#1694-2a`: `torch.compile(fullgraph=True)` (`inductor`) 2-call + in-graph 2-apply shared `amax_ring` + `retain_graph=True`
       across `_W13FastNVFP4MLPFn` (standard & Opt-2), `_W13FastSharedQKVNVFP4Fn`, and `_W13FastNVFP4LinearFn`.
    2. `#1694-2c`: 3-level nested reentrant & non-reentrant checkpoints + Opt-2 rotated-ring replay on live TMA GPU.
    3. `#1694-5c, 5d, 5e` & `#1704-2`: compiled `has_res=False` SharedQKV bwd, FP64 `dh_q` non-mutation, mixed `(bf16, fp32)`
       `x_sum` + exact FP32 near-cancellation (`0` spills in compiled `*fp32` kernels!), and FP32-fwd (`70000.0`) + FP16-autocast bwd.
    """
    dev = torch.device("cuda", torch.cuda.current_device())
    _w13.clear_wave13_caches()
    torch._dynamo.reset()

    D, F = 256, 512
    g = torch.Generator(device=dev).manual_seed(1694)
    nw = (1.0 + 0.1 * torch.randn(D, device=dev, dtype=torch.float32, generator=g)).requires_grad_(True)
    w1 = (torch.randn(F, D, device=dev, dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    w2 = (torch.randn(D, F, device=dev, dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    wq = (torch.randn(D, D, device=dev, dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    wk = (torch.randn(D, D, device=dev, dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    wv = (torch.randn(D, D, device=dev, dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    wo = (torch.randn(D, D, device=dev, dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)

    # 1. `#1694-2a` + `#1694-5c`: Inductor `fullgraph=True` 2-call & in-graph 2-apply shared rings + `has_res=False` QKV
    for use_opt2 in (False, True):
        m_ring = _so_nv4m.create_nvfp4_amax_ring(dev)
        q_ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        l_ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)

        @torch.compile(fullgraph=True)
        def _c_gpu_step(xb):
            _, _, q, k, v = _w13._W13FastSharedQKVNVFP4Fn.apply(
                xb, None, nw, wq, wk, wv, q_ring, 1e-6, False, True, True, True, True, True, True
            )
            yo = _w13._W13FastNVFP4LinearFn.apply(
                q + k + v, wo, l_ring,
                _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
                True, True, True, True, True, True,
            )
            _, ym = _w13._W13FastNVFP4MLPFn.apply(
                xb, yo, nw, w1, w2, m_ring, 1e-6, True, True, True, use_opt2, 2.2, True
            )
            return ym

        for step in range(2):
            for p in (nw, w1, w2, wq, wk, wv, wo):
                p.grad = None
            x1 = torch.randn((2, 64, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
            x2 = (torch.randn((2, 64, D), device=dev, dtype=torch.bfloat16, generator=g) * 2.5).requires_grad_(True)
            y1 = _c_gpu_step(x1)
            y2 = _c_gpu_step(x2)
            (y1.float().sum() * 2.0 + y2.float().sum() * 5.0).backward(retain_graph=True)
            (y1.float().sum() * 9.0 + y2.float().sum() * 1.0).backward()
            assert torch.isfinite(x1.grad).all() and torch.isfinite(x2.grad).all()
        assert int(m_ring[_so_nv4m.SITE_DY, 5].item()) > 0
        assert int(m_ring[_so_nv4m.SITE_DH, 5].item()) > 0
        assert int(l_ring[_so_nv4q.QKV_SITE_DO, 5].item()) > 0

    @torch.compile(fullgraph=True)
    def _c_gpu_in_graph2(a, b, rng):
        return _w13._W13FastNVFP4LinearFn.apply(
            a, wo, rng, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
            True, True, True, True, True, True,
        ) + _w13._W13FastNVFP4LinearFn.apply(
            b, wo, rng, _so_nv4q.QKV_SITE_O_IN, _so_nv4q.QKV_SITE_WO, _so_nv4q.QKV_SITE_DO,
            True, True, True, False, True, True,
        ) * 13.0

    ig_ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    ig_ring[:, :5] = torch.tensor([3.0], device=dev, dtype=torch.float32).view(torch.int32)
    for s_i in range(ig_ring.shape[0]):
        _so_nv4m._mark_ring_site_seeded(ig_ring, s_i)
    ia = torch.randn((128, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
    ib = torch.randn((128, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
    iz = _c_gpu_in_graph2(ia, ib, ig_ring)
    iz.float().sum().backward(retain_graph=True)
    s5_1 = int(ig_ring[_so_nv4q.QKV_SITE_DO, 5].item())
    (iz.float().sum() * 3.0).backward()
    s5_2 = int(ig_ring[_so_nv4q.QKV_SITE_DO, 5].item())
    assert s5_1 > 0 and s5_2 > s5_1

    # 2. `#1694-2c`: Live GPU Opt-2 TMA rotated-ring checkpoint replay + 3-level nested reentrant checkpoint parity
    o_ring = _w13_seeded_ring(dev, amax=2.0)
    h_gpu = torch.randn((256, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
    sa_gpu: list[float] = []

    def _opt2_tma_ck(h_in):
        ro = _w13._w13_exec_opt2_relu2_fwd_tmastore(h_in, o_ring, _so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False)
        sa_gpu.append(float(ro[4].item()))
        return h_in * ro[4]

    yo_g = grad_checkpoint(_opt2_tma_ck, h_gpu, use_reentrant=False)
    o_ring[_so_nv4m.SITE_A, 4] = torch.tensor([64.0], device=dev, dtype=torch.float32).view(torch.int32)
    o_ring[_so_nv4m.SITE_A, 5] = 0
    yo_g.float().sum().backward()
    assert len(sa_gpu) == 2 and sa_gpu[0] == sa_gpu[1]
    assert int(o_ring[_so_nv4m.SITE_A, 5].item()) == 0

    for reent in (True, False):
        _so_nv4m.seed_nvfp4_sr_rank(0, 5150)
        x_r = torch.randn((128, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
        r_r = torch.randn((128, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
        ring_r = _w13_seeded_ring(dev, amax=4.0)
        y_re = grad_checkpoint(
            lambda a1, b1: grad_checkpoint(
                lambda a2, b2: grad_checkpoint(
                    lambda a3, b3: _w13._W13FastNVFP4MLPFn.apply(
                        a3, b3, nw, w1, w2, ring_r, 1e-6, True, True, True, True, 2.2, True
                    )[1],
                    a2, b2, use_reentrant=reent,
                ),
                a1, b1, use_reentrant=reent,
            ),
            x_r, r_r, use_reentrant=reent,
        )
        y_re.float().sum().backward()
        assert torch.isfinite(x_r.grad).all() and torch.isfinite(r_r.grad).all()

    # 3. `#1694-5d, 5e` & `#1704-2`: Mixed `(bf16, fp32)` `x_sum` + exact FP32 near-cancellation + FP16-autocast bwd
    xb_m = torch.ones((128, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rf_m = torch.full((128, D), 2.0**-10, device=dev, dtype=torch.float32, requires_grad=True)
    xs_m, ym_m = _w13._W13AddRMSNormMXFP8ReLU2MLPFn.apply(xb_m, rf_m, nw, w1, w2, 1e-6, True)
    assert xs_m.dtype == torch.float32 and torch.all(xs_m - 1.0 == 2.0**-10)
    torch.autograd.backward([xs_m, ym_m], [torch.full_like(xs_m, 2.0**-10), torch.zeros_like(ym_m)])
    assert rf_m.grad is not None and rf_m.grad.dtype == torch.float32 and torch.allclose(rf_m.grad, torch.full_like(rf_m, 2.0**-10))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xb_ac = torch.ones((128, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
        rf_ac = torch.full((128, D), 2.0**-10, device=dev, dtype=torch.float32, requires_grad=True)
        xs_ac, ym_ac = _w13._W13AddRMSNormMXFP8ReLU2MLPFn.apply(xb_ac, rf_ac, nw, w1, w2, 1e-6, True)
        assert xs_ac.dtype == torch.float32 and ym_ac.dtype == torch.bfloat16 and torch.all(xs_ac - 1.0 == 2.0**-10)

    # Near-cancellation on GPU `_exec_w13_rmsnorm_bwd_multi`:
    x_nc = torch.ones((128, D), device=dev, dtype=torch.bfloat16)
    nw_one = torch.ones((D,), device=dev, dtype=torch.float32)
    rstd_nc = torch.ones((128,), device=dev, dtype=torch.float32)
    dy_nc = torch.zeros((128, D), device=dev, dtype=torch.float32)
    dy_nc[:, : D // 2] = -1.0 - 2.0**-9
    dy_nc[:, D // 2 :] = 1.0 + 2.0**-9
    dsum_nc = torch.zeros((128, D), device=dev, dtype=torch.float32)
    dsum_nc[:, : D // 2] = 1.0
    dsum_nc[:, D // 2 :] = -1.0
    dx_nc, _ = _w13._exec_w13_rmsnorm_bwd_multi(
        x_nc, nw_one, dy_nc, dy_nc, dy_nc, dy_nc, dsum_nc, rstd_nc, False, False, False, True, out_fp32=True
    )
    assert dx_nc.dtype == torch.float32
    assert torch.allclose(dx_nc[:, : D // 2], torch.full((128, D // 2), -2.0**-9, device=dev), atol=1e-7)

    # `#1704-2`: FP32 forward activation `70000.0` + `autocast("cuda", float16)` backward stays finite (`float32`):
    x_f32 = torch.full((128, D), 70000.0, device=dev, dtype=torch.float32)
    rstd_f32 = torch.rsqrt(x_f32.square().mean(dim=-1) + 1e-6)
    dy_f32 = torch.ones((128, D), device=dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        dx_f32, _ = torch.ops.gb300_w13_sm103.rmsnorm_bwd_multi_fast_v1(
            x_f32, nw_one, dy_f32, dy_f32, dy_f32, dy_f32, dy_f32, rstd_f32, False, False, False, False
        )
    assert dx_f32.dtype == torch.float32 and torch.isfinite(dx_f32).all()

    # `#1694-5d` on GPU: FP64 `dh_q` non-mutation + `T == 0, n_prefix == 4, L == 4` AsymKV bwd
    x64 = torch.randn((8, D), device=dev, dtype=torch.float64)
    w64 = torch.ones((D,), device=dev, dtype=torch.float64)
    rstd64 = torch.rsqrt(x64.square().mean(dim=-1) + 1e-6)
    dhq64 = torch.randn((8, D), device=dev, dtype=torch.float64)
    dhq64_orig = dhq64.clone()
    dx64, _ = _w13._exec_w13_rmsnorm_bwd_asym_kv_dsum(
        x64, w64, rstd64, dhq64, dhq64, dhq64, dhq64, True, True, True, True, 2, 4, 4, 0, 2, 2, 2
    )
    assert torch.equal(dhq64, dhq64_orig) and dx64.dtype == torch.float64 and torch.isfinite(dx64).all()

    # Zero spills across all compiled kernels cached during this test:
    for key, ck in _w13.get_wave13_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spill in {key}: {getattr(ck, 'n_spills', 0)}"


def test_v3_proactive_rmsnorm_bwd_fp64_dsum_and_zero_step0_unseeded() -> None:
    """#1787-1 / #1794-2 / #1801-1a:
    - `_exec_w13_rmsnorm_bwd_multi_fast` & `_exec_w13_rmsnorm_bwd_asym_kv_dsum` preserve exact `float64` `dsum = 1e12 + 1.0`
      even when `x` is `bfloat16`/`float32` (never truncating via `float32`);
    - Step-0 all-zero input on `_w13_exec_nvfp4_quant_delayed_fast` leaves `amax_ring` unseeded on CPU & CUDA."""
    from second_opt.vos import nvfp4_mlp as _so_nv4m

    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for d_str in devs:
        dev = torch.device(d_str)
        D = 128
        x_bf = torch.ones((8, D), device=dev, dtype=torch.bfloat16)
        w_f32 = torch.ones((D,), device=dev, dtype=torch.float32)
        rstd = torch.rsqrt(x_bf.float().square().mean(dim=-1) + 1e-6)
        dy_z = torch.zeros((8, D), device=dev, dtype=torch.bfloat16)
        dsum64 = torch.full((8, D), 1e12 + 1.0, device=dev, dtype=torch.float64)

        dx_m, _ = _w13._exec_w13_rmsnorm_bwd_multi(
            x_bf, w_f32, dy_z, dy_z, dy_z, dy_z, dsum64, rstd, False, False, False, True
        )
        assert dx_m.dtype == torch.float64 and (dx_m == (1e12 + 1.0)).all()

        dx_a, _ = _w13._exec_w13_rmsnorm_bwd_asym_kv_dsum(
            x_bf, w_f32, rstd, dy_z, dy_z, dy_z, dsum64, True, True, True, True, 1, 8, 8, 0, 2, 2, 2
        )
        assert dx_a.dtype == torch.float64 and (dx_a == (1e12 + 1.0)).all()

        z_ring = _so_nv4m.create_nvfp4_amax_ring(dev)
        _w13._w13_exec_nvfp4_quant_delayed_fast(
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
        assert not _so_nv4m._is_ring_site_seeded(z_ring, 0)


def test_v3_proactive_copy_replica_lineage_and_detached_ring_handle():
    """#1860-5a + #1867-3 + #1869-2,3: `copy.copy` rebinds `_W13BoundMethod` & isolates rings without disarming source
    on `unpatch(copy.copy)`, chained `rep2` disarms after `del rep1; gc.collect()`, independently patched `rep1`
    survives `unpatch(orig)`, and `_w13_register_ring_handle(r.detach())` survives temporary Tensor GC."""
    import gc
    from second_opt.vos.fp8_linear import FP8Linear

    r_base = torch.zeros((4, 6), dtype=torch.int32)
    h_det = _w13._w13_register_ring_handle(r_base.detach())
    gc.collect()
    resolved = _w13._w13_resolve_ring_handle(h_det)
    assert resolved is not None and resolved.data_ptr() == r_base.data_ptr()

    lin = FP8Linear(128, 128, bias=False)
    nn.init.eye_(lin.weight)
    _w13.patch_trunk_wave13_mxfp8_sm103(lin)
    lin_cp = copy.copy(lin)
    lin_cp.weight = nn.Parameter(torch.zeros_like(lin.weight))
    x = torch.ones((4, 128), dtype=torch.float32)
    assert float(lin_cp(x).abs().max().item()) == 0.0
    assert float(lin(x).abs().max().item()) == 1.0
    _w13.unpatch_trunk_wave13_mxfp8_sm103(lin_cp)
    assert getattr(lin.forward, "active", False) is True

    rep1 = lin._replicate_for_data_parallel()
    rep2 = rep1._replicate_for_data_parallel()
    del rep1
    gc.collect()
    rep_ind = lin._replicate_for_data_parallel()
    _w13.patch_trunk_wave13_mxfp8_sm103(rep_ind)
    rep_ind2 = rep_ind._replicate_for_data_parallel()
    _w13.unpatch_trunk_wave13_mxfp8_sm103(lin)
    assert getattr(rep2._w13_bound_fp8_linear_forward, "active", True) is False
    assert getattr(rep_ind.forward, "active", False) is True
    assert getattr(rep_ind2.forward, "active", False) is True


def test_v4_audit_1882_1883_1891_w13_regressions() -> None:
    """#1882-2a,b,c,e, #1882-5b, #1883-3b, #1891/#1922-4:
    - Disjoint shared-storage ring slices (`slab[:8]` vs `slab[8:]`) receive distinct handles & never cross-clobber;
    - Non-contiguous transposed `bwd_ring_snap` unpacks contiguously + post-rotation stale `slot 5` rejected;
    - Pre-seeded warm ring without `_RING_SEEDED_MASK` reconciles cleanly across >=20 sites;
    - FP64 `1e25` overflow-safe RMSNorm fwd + bwd;
    - `opcheck(..., test_aot_dispatch_dynamic)` on `capture_ring_handle_v1`;
    - All 8 `_W13*Fn.apply` classes bypass C++ `THPFunction_apply` on `FakeTensor("cuda:1", requires_grad=True)`
      (`0` `SIGABRT` on 1-GPU host, `0` `UserWarning`s) + CPU `FakeTensor` `create_graph=True`."""
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 1. #1882-2a: Disjoint ring slices on shared storage get distinct handles + opcheck test_aot_dispatch_dynamic
    slab = torch.zeros((16, 6), dtype=torch.int32)
    h_a = _w13._w13_register_ring_handle(slab[:8])
    h_b = _w13._w13_register_ring_handle(slab[8:])
    assert h_a != h_b
    torch.library.opcheck(
        torch.ops.gb300_w13_sm103.capture_ring_handle_v1,
        (slab[:8],),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    # 2. #1882-2b,c,e: Non-contiguous hook snap + post-rotation stale slot-5 rejection + 20-site pre-seeded reconcile
    r20 = torch.zeros((20, 6), dtype=torch.int32)
    r20[:, :5] = _so_nv4m._float_to_pos_i32(3.0)
    r20[0, 5] = _so_nv4m._float_to_pos_i32(100.0)
    _g_sm103._gluon_reconcile_preseeded_ring_once(r20)
    assert _so_nv4m._is_ring_site_seeded(r20, 19)
    ht20 = torch.ops.gb300_w13_sm103.capture_ring_handle_v1(r20)
    sn20 = torch.ops.gb300_w13_sm103.snapshot_ring_v1(r20, ht20)
    r20[0, 5] = 0  # simulate rotation clearing slot 5 before backward
    sn20_nc = sn20.t().contiguous().t()
    assert not sn20_nc.is_contiguous()
    bw20 = _w13._w13_prepare_bwd_ring_work(sn20_nc, (1 << 20) - 1)
    assert bw20.is_contiguous() and int(bw20[0, 5].item()) == 0
    bw20[0, 5] = _so_nv4m._float_to_pos_i32(7.0)
    torch.ops.gb300_w13_sm103.commit_bwd_ring_v1(torch.ones((1,)), ht20, sn20_nc, bw20, 1, (1 << 20) - 1)
    assert abs(r20[0, 5].view(torch.float32).item() - 7.0) < 1e-5

    # 3. #1882-5b: FP64 1e25 RMSNorm fwd + bwd finite
    x64 = torch.full((4, 128), 1e25, dtype=torch.float64)
    w64 = torch.ones((128,), dtype=torch.float64)
    dy64 = torch.ones((4, 128), dtype=torch.float64)
    _, y64, rs64, *_ = _w13._impl_w13_add_rmsnorm_mxfp8_tma(x64, x64, w64, 1e-6, False, True, True)
    assert torch.isfinite(y64).all()
    dx64, dw64 = _w13._impl_w13_rmsnorm_bwd_multi_fast(
        x64, w64, dy64, dy64, dy64, dy64, dy64, rs64, False, False, False, False, False, 1e-6
    )
    assert torch.isfinite(dx64).all() and torch.isfinite(dw64).all()

    # 4. #1891/#1922-4: All 8 _W13*Fn.apply classes safe on FakeTensor("cuda:1", requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for dev_s in ("cuda:1", "cpu"):
            with FakeTensorMode(allow_non_fake_inputs=True):
                d_fk = torch.device(dev_s)
                fx = torch.randn((64, 256), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fr = torch.randn((64, 256), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fnw = torch.ones((256,), device=d_fk, dtype=torch.float32, requires_grad=True)
                fw1 = torch.randn((512, 256), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fw2 = torch.randn((256, 512), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                fwq = torch.randn((256, 256), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                frm = torch.zeros((5, 6), device=d_fk, dtype=torch.int32)
                frq = torch.zeros((16, 6), device=d_fk, dtype=torch.int32)
                ffa = torch.randn((1, 2, 32, 128), device=d_fk, dtype=torch.bfloat16, requires_grad=True)
                for fn_cls, fn_args in (
                    (_w13._W13AddRMSNormMXFP8ReLU2MLPFn, (fx, fr, fnw, fw1, fw2, 1e-6, True)),
                    (_w13._W13AsymKVMXFP8Fn, (fx, fr, fnw, fwq, fwq, fwq, 1, 64, 0, 4, 4, 4, 2, 1e-6, False, True, True, True, True, True, True)),
                    (_w13._W13SharedQKVMXFP8Fn, (fx, fr, fnw, fwq, fwq, fwq, 1e-6, False, True)),
                    (_w13._W13MXFP8LinearFn, (fx, fwq, None, True, True, False)),
                    (_w13._W13BHLDOutProjMXFP8Fn, (ffa, fwq, True, True)),
                    (_w13._W13FastNVFP4MLPFn, (fx, fr, fnw, fw1, fw2, frm, 1e-6, True, True, True, False, 2.2, True)),
                    (_w13._W13FastSharedQKVNVFP4Fn, (fx, fr, fnw, fwq, fwq, fwq, frq, 1e-6, False, True, True, True, False, True, True)),
                    (_w13._W13FastNVFP4LinearFn, (fx, fwq, frq, 0, 1, 2, True, True, True, False, True, True)),
                ):
                    out_f = fn_cls.apply(*fn_args)
                    outs_f = out_f if isinstance(out_f, tuple) else (out_f,)
                    req_f = [t for t in outs_f if isinstance(t, torch.Tensor) and t.requires_grad]
                    assert req_f and all("FnBackward" not in str(t.grad_fn) for t in req_f)
                    if dev_s == "cpu":
                        inps_f = [a for a in fn_args if isinstance(a, torch.Tensor) and a.requires_grad]
                        torch.autograd.grad(sum(t.sum() for t in req_f), inps_f, create_graph=True)


def test_v5_audit_1992_1993_w13_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1992 [P1-4, P1-6, P1-7c, P2] + #1993 [P1-C2, P1-C3, P1-C4] for Wave-13 MXFP8/NVFP4."""
    import warnings
    from torch.fx.experimental.proxy_tensor import make_fx

    monkeypatch.setattr(
        _g_sm103,
        "_nvfp4_scaled_mm_fast",
        lambda a, sa, sg, bt, sb, sbg, *, output_dtype=torch.bfloat16: torch.zeros(
            (a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype
        ),
    )

    # 1. [P1-4]: unpatch_trunk_wave13_mxfp8_sm103(torch.compile(m)) unwraps OptimizedModule (_modules["_orig_mod"])
    seq_m = nn.Sequential(FP8Linear(64, 64))
    _w13.patch_trunk_wave13_mxfp8_sm103(seq_m)
    assert "forward" in seq_m[0].__dict__
    comp_m = torch.compile(seq_m, backend="eager")
    rep_u = _w13.unpatch_trunk_wave13_mxfp8_sm103(comp_m)
    assert rep_u.get("fp8_linears_unpatched", 0) == 1
    assert "forward" not in seq_m[0].__dict__

    # 2. [P1-7c] & #1995-[P1-3]: Prefix-only T == 0 AsymKV backward (rstd FP32!) honors eps=1e-4 (dx == 100.0, not 1000.0!)
    x_p0 = torch.zeros((4, 128), dtype=torch.float64)
    w_p0 = torch.ones((128,), dtype=torch.float64)
    dy_p0 = torch.ones((4, 128), dtype=torch.float64)
    rstd_p0 = torch.full((4,), 100.0, dtype=torch.float32)
    dx_p0, _ = _w13._impl_w13_rmsnorm_bwd_asym_kv_dsum_fast(
        x_p0, w_p0, rstd_p0, dy_p0, dy_p0, dy_p0, dy_p0,
        True, False, False, False, 1, 4, 4, 0, 2, 2, 2, out_fp32=False, eps=1e-4,
    )
    assert abs(float(dx_p0[0, 0].item()) - 100.0) < 1e-4

    # 3. [P1-C3]: M == 0 (0, 256) autograd.grad on _W13FastSharedQKVNVFP4Fn & _W13FastNVFP4MLPFn
    x0 = torch.empty((0, 256), dtype=torch.bfloat16, requires_grad=True)
    r0 = torch.empty((0, 256), dtype=torch.bfloat16, requires_grad=True)
    nw0 = torch.ones((256,), dtype=torch.float32, requires_grad=True)
    w1_0 = torch.randn((512, 256), dtype=torch.bfloat16, requires_grad=True)
    w2_0 = torch.randn((256, 512), dtype=torch.bfloat16, requires_grad=True)
    wq_0 = torch.randn((256, 256), dtype=torch.bfloat16, requires_grad=True)
    xs_m0, _ = _w13._W13FastNVFP4MLPFn.apply(x0, r0, nw0, w1_0, w2_0, None, 1e-6, False, False, False, False, 2.2, True)
    gx_m0, gr_m0 = torch.autograd.grad(xs_m0.sum(), (x0, r0))
    assert gx_m0.shape == (0, 256) and gr_m0.shape == (0, 256)
    xs_q0, *_ = _w13._W13FastSharedQKVNVFP4Fn.apply(
        x0, r0, nw0, wq_0, wq_0, wq_0, None, 1e-6, False, False, False, False, False, False, True
    )
    gx_q0, gr_q0 = torch.autograd.grad(xs_q0.sum(), (x0, r0))
    assert gx_q0.shape == (0, 256) and gr_q0.shape == (0, 256)

    # 4. [P1-6], [P1-C2], [P1-C4]: Unscoped FakeTensor("cuda:1", requires_grad=True) outside FakeTensorMode + make_fx ring ops
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with FakeTensorMode(allow_non_fake_inputs=True):
            d_oob = torch.device("cuda:1")
            ux = torch.randn((64, 256), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            ur = torch.randn((64, 256), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            unw = torch.ones((256,), device=d_oob, dtype=torch.float32, requires_grad=True)
            uw1 = torch.randn((512, 256), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            uw2 = torch.randn((256, 512), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            uwq = torch.randn((256, 256), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
            urm = torch.zeros((_so_nv4m.NVFP4_RING_NUM_SITES, 6), device=d_oob, dtype=torch.int32)
            urq = torch.zeros((_so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), device=d_oob, dtype=torch.int32)
            ufa = torch.randn((1, 2, 32, 128), device=d_oob, dtype=torch.bfloat16, requires_grad=True)
        for fn_cls, fn_args in (
            (_w13._W13AddRMSNormMXFP8ReLU2MLPFn, (ux, ur, unw, uw1, uw2, 1e-6, True)),
            (_w13._W13AsymKVMXFP8Fn, (ux, ur, unw, uwq, uwq, uwq, 1, 64, 0, 4, 4, 4, 2, 1e-6, False, True, True, True, True, True, True)),
            (_w13._W13SharedQKVMXFP8Fn, (ux, ur, unw, uwq, uwq, uwq, 1e-6, False, True)),
            (_w13._W13MXFP8LinearFn, (ux, uwq, None, True, True, False)),
            (_w13._W13BHLDOutProjMXFP8Fn, (ufa, uwq, True, True)),
            (_w13._W13FastNVFP4MLPFn, (ux, ur, unw, uw1, uw2, urm, 1e-6, True, True, True, False, 2.2, True)),
            (_w13._W13FastSharedQKVNVFP4Fn, (ux, ur, unw, uwq, uwq, uwq, urq, 1e-6, False, True, True, True, False, True, True)),
            (_w13._W13FastNVFP4LinearFn, (ux, uwq, urq, 0, 1, 2, True, True, True, False, True, True)),
        ):
            out_u = fn_cls.apply(*fn_args)
            outs_u = out_u if isinstance(out_u, tuple) else (out_u,)
            assert any(isinstance(t, torch.Tensor) and t.requires_grad for t in outs_u)

        def _fx_w13_lin(xi, wi, ri):
            xr = xi.detach().requires_grad_(True)
            wr = wi.detach().requires_grad_(True)
            yo = _w13._W13FastNVFP4LinearFn.apply(xr, wr, ri, 0, 1, 2, False, False, True, True, False, True)
            return torch.autograd.grad(yo.sum(), (xr, wr))

        gm_wl = make_fx(_fx_w13_lin, tracing_mode="fake")(
            torch.randn((32, 256), dtype=torch.bfloat16),
            torch.randn((256, 256), dtype=torch.bfloat16),
            torch.zeros((_so_nv4m.NVFP4_RING_NUM_SITES, 6), dtype=torch.int32),
        )
        assert "begin_fwd_ring_v1" in gm_wl.code and "prepare_bwd_ring_work_v1" in gm_wl.code and "commit_bwd_ring_v1" in gm_wl.code


@_NEED_SM103
def test_gpu_v5_w13_compiled_cudagraph_warm_slot5() -> None:
    """#1992 [P1-3]: Compiled `torch.cuda.CUDAGraph` replay updates warm `slot 5` across Wave-13 MLP, SharedQKV, & Linear."""
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rw = torch.ones((256,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wq = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wk = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wv = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wl = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    s_cg = torch.cuda.Stream(device=dev)
    s_cg.wait_stream(torch.cuda.current_stream(dev))

    # 1. _W13FastNVFP4MLPFn
    ring_m = torch.zeros((_so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev, dtype=torch.int32)
    c_m = torch.compile(
        lambda xi, ri: _w13._W13FastNVFP4MLPFn.apply(xi, ri, rw, w1, w2, ring_m, 1e-6, False, False, False, False, 1.25, True),
        fullgraph=True,
    )
    with torch.cuda.stream(s_cg):
        for _ in range(3):
            x.grad = res.grad = rw.grad = w1.grad = w2.grad = None
            xs, yo = c_m(x, res)
            (xs.sum() + yo.sum()).backward()
            del xs, yo
    torch.cuda.current_stream(dev).wait_stream(s_cg)
    g_m = torch.cuda.CUDAGraph()
    x.grad = res.grad = rw.grad = w1.grad = w2.grad = None
    with torch.cuda.graph(g_m, stream=s_cg):
        xs, yo = c_m(x, res)
        (xs.sum() + yo.sum()).backward()
        del xs, yo
    torch.cuda.synchronize(dev)
    ring_m[:, 5].zero_()
    g_m.replay()
    torch.cuda.synchronize(dev)
    assert all(int(ring_m[si, 5].item()) > 0 for si in range(5))

    # 2. _W13FastSharedQKVNVFP4Fn
    ring_q = torch.zeros((_so_nv4q.NVFP4_QKV_RING_NUM_SITES, 6), device=dev, dtype=torch.int32)
    c_q = torch.compile(
        lambda xi, ri: _w13._W13FastSharedQKVNVFP4Fn.apply(
            xi, ri, rw, wq, wk, wv, ring_q, 1e-6, False, False, False, True, True, False, True
        ),
        fullgraph=True,
    )
    with torch.cuda.stream(s_cg):
        for _ in range(3):
            x.grad = res.grad = rw.grad = wq.grad = wk.grad = wv.grad = None
            xs, _, qo, ko, vo = c_q(x, res)
            (xs.sum() + qo.sum() + ko.sum() + vo.sum()).backward()
            del xs, qo, ko, vo
    torch.cuda.current_stream(dev).wait_stream(s_cg)
    g_q = torch.cuda.CUDAGraph()
    x.grad = res.grad = rw.grad = wq.grad = wk.grad = wv.grad = None
    with torch.cuda.graph(g_q, stream=s_cg):
        xs, _, qo, ko, vo = c_q(x, res)
        (xs.sum() + qo.sum() + ko.sum() + vo.sum()).backward()
        del xs, qo, ko, vo
    torch.cuda.synchronize(dev)
    ring_q[:, 5].zero_()
    g_q.replay()
    torch.cuda.synchronize(dev)
    assert all(int(ring_q[si, 5].item()) > 0 for si in (0, 1, 2, 4, 5, 6))

    # 3. _W13FastNVFP4LinearFn
    ring_l = torch.zeros((_so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev, dtype=torch.int32)
    c_l = torch.compile(
        lambda xi: _w13._W13FastNVFP4LinearFn.apply(xi, wl, ring_l, 0, 1, 2, False, False, True, True, False, True),
        fullgraph=True,
    )
    with torch.cuda.stream(s_cg):
        for _ in range(3):
            x.grad = wl.grad = None
            lo = c_l(x)
            lo.sum().backward()
            del lo
    torch.cuda.current_stream(dev).wait_stream(s_cg)
    g_l = torch.cuda.CUDAGraph()
    x.grad = wl.grad = None
    with torch.cuda.graph(g_l, stream=s_cg):
        lo = c_l(x)
        lo.sum().backward()
        del lo
    torch.cuda.synchronize(dev)
    ring_l[:, 5].zero_()
    g_l.replay()
    torch.cuda.synchronize(dev)
    assert all(int(ring_l[si, 5].item()) > 0 for si in range(3))

    # 4. #1995-[P1-1]: 0 CUDA `.item()` D2H syncs in warm `_w13_snapshot_ring_op`
    ht_m = _w13._w13_capture_ring_handle_op(ring_m)
    wi_m = _w13._w13_begin_fwd_ring_op(ring_m, ht_m, False, False)
    orig_item = torch.Tensor.item
    cuda_items = 0

    def _spy_item(self_t: torch.Tensor):
        nonlocal cuda_items
        if self_t.is_cuda:
            cuda_items += 1
        return orig_item(self_t)

    torch.Tensor.item = _spy_item  # type: ignore[assignment]
    try:
        _ = _w13._w13_snapshot_ring_op(wi_m, ht_m)
    finally:
        torch.Tensor.item = orig_item  # type: ignore[assignment]
    assert cuda_items == 0

    # 5. #1995-[P1-2] & #1996: default real-CUDA `make_fx(fn)` traces Wave-13 custom ops (not eager fastpath)
    from torch.fx.experimental.proxy_tensor import make_fx

    gm_real = make_fx(
        lambda xi, wi, rli: _w13._W13FastNVFP4LinearFn.apply(
            xi, wi, rli, 0, 1, 2, False, False, True, False, False, False
        )
    )(x.detach(), wl.detach(), ring_l)
    assert "nvfp4_quant_delayed_v1" in gm_real.code

    # 6. #1999-[P1-1]: `aot_eager` (`auto_functionalized_v2` clone) + eager `CUDAGraph` preserve warm `SITE_DY`/`SITE_DH`
    for is_aot in (False, True):
        ring_cg = torch.zeros((_so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev, dtype=torch.int32)
        fn_step = (
            torch.compile(
                lambda xi, ri, rmi=ring_cg: _w13._W13FastNVFP4MLPFn.apply(
                    xi, ri, rw, w1, w2, rmi, 1e-6, False, False, False, False, 1.25, True
                ),
                backend="aot_eager",
                fullgraph=True,
            )
            if is_aot
            else (lambda xi, ri, rmi=ring_cg: _w13._W13FastNVFP4MLPFn.apply(
                xi, ri, rw, w1, w2, rmi, 1e-6, False, False, False, False, 1.25, True
            ))
        )
        with torch.cuda.stream(s_cg):
            for _ in range(2):
                x.grad = res.grad = rw.grad = w1.grad = w2.grad = None
                xs, yo = fn_step(x, res)
                (xs.sum() + yo.sum()).backward()
                del xs, yo
        torch.cuda.current_stream(dev).wait_stream(s_cg)
        assert all(_so_nv4m._is_ring_site_seeded(ring_cg, si) for si in range(5))
        cg_a = torch.cuda.CUDAGraph()
        x.grad = res.grad = rw.grad = w1.grad = w2.grad = None
        prev_sdm = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.graph(cg_a, stream=s_cg):
                xs, yo = fn_step(x, res)
                (xs.sum() + yo.sum()).backward()
                del xs, yo
        finally:
            torch.cuda.set_sync_debug_mode(prev_sdm)
        torch.cuda.synchronize(dev)
        ring_cg[:, 5].zero_()
        cg_a.replay()
        torch.cuda.synchronize(dev)
        assert all(int(ring_cg[si, 5].item()) > 0 for si in range(5))








