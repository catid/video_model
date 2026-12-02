"""Comprehensive unit, adversarial, parity, composition, hardware-guard, & GB300 pilot tests for
Track 1 Wave 7A: Gen 8 `L2 + Q1` (`gb300_speedup_lab/fp8_trunk/nvfp4_shared_qkv_crossblock.py`).

Covers:
  1. Pure CPU fallbacks, `#330` cold-recovery zero-ring guard, §5.1 block[0]/block[last]/AsymKV guards,
     `nvfp4_skip_last_n in (0, 1)` block[7] MLP gate, unknown `VOSHybridBlock` subclass preservation,
     `state_dict()` & param-ID invariance, idempotent patch/unpatch, and `FakeTensorMode` non-aliasing.
  2. `L2` Pure-Lossless exact parity (`fwd+bwd`) for:
     - `fused_add_rmsnorm_shared_qkv_mxfp8` (both `has_res=True/False`, `return_y=True/False`, odd `M` & `D%128==64`),
     - `fused_add_rmsnorm_asym_kv_qkv_mxfp8` (prefix `R=8`, odd/even `(H, W)`, cross-block `HAS_DSUM=True` bwd),
     - `fused_add_cat_prefix` (`H -> G/A` register transition, exact `0.0` error),
     - `fused_hyena_outer_gate_wo_mxfp8` (`use_shortcut=False/True`, zero `y_blh` HBM),
     - `GDN2` fused `out_norm_skip + wo` MXFP8 (`R=0` & `R=8`, `D=128`, zero `out_4d` HBM).
  3. `Q1` Blackwell `sm_103` NVFP4 parity, FP32 `dw` accuracy, & per-rank SR for:
     - `fused_add_rmsnorm_shared_qkv_nvfp4` (3x quant amortization, 4-step `amax_ring`, 10-step SGD parity),
     - `fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8` (`wq` NVFP4 + `AsymKV` `wk/wv` strictly MXFP8 per §5.1!),
     - `fused_bhld_out_proj_nvfp4` (strided `BHLD -> BLC`, zero `.contiguous()` copy, cold-recovery guard),
     - `fused_hyena_outer_gate_wo_nvfp4` & `GDN2` fused `out_norm_skip + wo` NVFP4.
  4. `#330` Bug #2 immunity: `fp16` inputs under `bf16` CUDA autocast match `register_fake` & `torch.compile(fullgraph=True)`.
  5. Full 8-block `g7b_4` (`H,G,G,A,H,G,G,A`) & `ult3` (`H,A,G,A,H,A,G,A`) cross-block trunk parity (`taps`,
     `regs`, `v0_resid`, `norm_f`, `M < min_m` fallback, Step-90% BF16 cooldown, `eval()`, & clean unpatch).
  6. Blackwell `sm_103` `SMEM <= 99 KB` + `0` register spills across ALL 11 Triton kernels + `512^2 T=8` & `T=16`
     eager (zero-CUDAGraph, DDP-native!) `L2` and `Q1` speedup & VRAM pilot!
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

_ROOT = Path(__file__).resolve().parents[2]
# #1506: never shadow a caller-supplied upstream overlay on PYTHONPATH -- only add
# the in-repo `b300_400m_scratch/src` when `second_opt` is not importable at all.
import importlib.util as _ilu  # noqa: E402

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if _ilu.find_spec("second_opt") is None:
    sys.path.append(str(_ROOT / "b300_400m_scratch" / "src"))

from second_opt.vos.fp8_fused import (
    fused_rmsnorm_asym_kv_qkv_mxfp8 as _ref_asym_mxfp8,
    fused_rmsnorm_shared_qkv_mxfp8 as _ref_qkv_mxfp8,
)
from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled
from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
from second_opt.vos.hyena_nd import _hyena_outer_gate_fwd_op
from second_opt.model import RMSNorm
from second_opt.vos.models import VOSHybridBlock

import gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock as w7_mod
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
    Wave6NativeNVFP4VOSMLP,
    _nvfp4_rotate_amax_ring_v1,
    mark_nvfp4_amax_ring_seeded,
    patch_nvfp4_fused_relu2_wave6,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import dequantize_nvfp4_reference, get_rht64_block_diag_bf16
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
    DEFAULT_QKV_HEADROOMS,
    QKV_SITE_O_IN,
    QKV_SITE_WK,
    QKV_SITE_WQ,
    QKV_SITE_WV,
    Wave7NativeHybridBlock,
    _wave7_add_rmsnorm_stats_kernel,
    _wave7_fused_add_cat_prefix_kernel,
    _wave7_fused_add_cat_prefix_v1,
    _wave7_fused_rmsnorm_mxfp8_quant_v1,
    _wave7_fused_rmsnorm_nvfp4_quant_v1,
    _wave7_gdn2_out_norm_skip_mxfp8_d128_kernel,
    _wave7_gdn2_out_norm_skip_mxfp8_quant_v1,
    _wave7_gdn2_out_norm_skip_nvfp4_d128_kernel,
    _wave7_gdn2_out_norm_skip_nvfp4_quant_v1,
    _wave7_hyena_outer_gate_mxfp8_kernel,
    _wave7_hyena_outer_gate_mxfp8_quant_v1,
    _wave7_hyena_outer_gate_nvfp4_128x128_kernel,
    _wave7_hyena_outer_gate_nvfp4_quant_v1,
    _wave7_hyena_outer_gate_rstd_kernel,
    _wave7_nvfp4_batched3_128x128_kernel,
    _wave7_nvfp4_batched3_delayed_v1,
    _wave7_nvfp4_bhld_quant_delayed_v1,
    _wave7_nvfp4_bhld_single_load_128x128_kernel,
    _wave7_rmsnorm_bwd_asym_kv_dsum_kernel,
    _wave7_rmsnorm_bwd_asym_kv_dsum_v1,
    _wave7_rmsnorm_mxfp8_1stage_u32_kernel,
    _wave7_rmsnorm_nvfp4_128x128_kernel,
    create_nvfp4_qkv_amax_ring,
    fused_add_cat_prefix,
    fused_add_rmsnorm_asym_kv_qkv_mxfp8,
    fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8,
    fused_add_rmsnorm_shared_qkv_mxfp8,
    fused_add_rmsnorm_shared_qkv_nvfp4,
    fused_bhld_out_proj_nvfp4,
    fused_hyena_outer_gate_wo_mxfp8,
    fused_hyena_outer_gate_wo_nvfp4,
    nvfp4_linear_wave7,
    patch_trunk_crossblock_l2_q1,
    reset_wave7_amax_rings,
    run_crossblock_trunk_sequence,
    set_wave7_nvfp4_qkv_enabled,
    unpatch_trunk_crossblock_l2_q1,
)

HAS_CUDA = torch.cuda.is_available()
HAS_BLACKWELL = HAS_CUDA and torch.cuda.get_device_capability(0)[0] >= 10


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


def _make_hybrid_block(
    kind: str,
    *,
    D: int = 256,
    D_ff: int = 512,
    head_dim: int = 128,
    l_cache: tuple[int, int, int] = (2, 16, 16),
    asym_kv_pool: bool = True,
    min_m: int = 128,
    min_dim: int = 128,
    device: str = "cpu",
) -> VOSHybridBlock:
    blk = VOSHybridBlock(
        d_model=D,
        d_ff=D_ff,
        kind=kind,  # type: ignore[arg-type]
        l_cache=l_cache,
        mlp_type="relu2",
        head_dim=head_dim,
        qk_norm=True,
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=min(64, D),
        short_conv_mode="separable",
        use_value_resid=(kind == "A"),
        asym_kv_pool=(asym_kv_pool and kind == "A"),
        asym_kv_min_hw=8,
    ).to(device)
    cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=min_m, min_dim=min_dim, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        if hasattr(blk.mixer, role) and getattr(blk.mixer, role) is not None:
            setattr(blk.mixer, role, FP8Linear.from_linear(getattr(blk.mixer, role), cfg))
    blk.mlp.w1 = FP8Linear.from_linear(blk.mlp.w1, cfg)
    blk.mlp.w2 = FP8Linear.from_linear(blk.mlp.w2, cfg)
    return blk


class _MiniTrunk(nn.Module):
    def __init__(
        self,
        pattern: tuple[str, ...],
        *,
        D: int = 256,
        D_ff: int = 512,
        l_cache: tuple[int, int, int] = (2, 16, 16),
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_make_hybrid_block(k, D=D, D_ff=D_ff, l_cache=l_cache, device=device) for k in pattern]
        )
        self.norm_f = RMSNorm(D).to(device)


# =============================================================================
# 1. Pure CPU Fallbacks, §5.1 Guards, Cold Recovery, & FakeTensor Non-Aliasing
# =============================================================================


def test_wave7_cpu_fallback_and_cold_recovery() -> None:
    torch.manual_seed(701)
    R, D = 77, 192
    x = torch.randn(R, D, dtype=torch.bfloat16)
    res = torch.randn(R, D, dtype=torch.bfloat16)
    w = torch.ones(D, dtype=torch.float32)

    xs, y, rstd, qr, sr, qc, sc = _wave7_fused_rmsnorm_mxfp8_quant_v1(x, res, w, 1e-6, True, True, True)
    assert xs.shape == (R, D) and y.shape == (R, D) and rstd.shape == (R,)
    assert qr.shape == (96, D) and qc.shape == (D, 96)

    xs4, y4, rstd4, qr4, sr4, qc4, sc4, sgr4, sgc4 = _wave7_fused_rmsnorm_nvfp4_quant_v1(
        x, res, w, 1e-6, True, True, True, True, True
    )
    assert xs4.shape == (R, D) and y4.shape == (R, D) and torch.isfinite(sgr4).all() and torch.isfinite(sgc4).all()
    dq4 = dequantize_nvfp4_reference(qr4, sr4, sgr4, use_rht=True)[:R]
    assert _cos(dq4, y4) > 0.97

    # Fused add + cat prefix on CPU
    regs = torch.randn(2, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    xt = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    rt = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    out = fused_add_cat_prefix(regs, xt, rt)
    ref = torch.cat([regs, xt + rt], dim=1)
    assert torch.allclose(out.float(), ref.float(), atol=1e-2)
    out.float().square().mean().backward()
    assert regs.grad is not None and xt.grad is not None and rt.grad is not None
    assert torch.allclose(xt.grad.float(), rt.grad.float(), atol=0.0)

    # BHLD cold-recovery guard on CPU (zero-seeded ring must NOT crush Step 1 to 1e-12!)
    ring = create_nvfp4_qkv_amax_ring("cpu")
    a_zero = torch.zeros(2, 2, 32, 64, dtype=torch.bfloat16)
    a_live = torch.randn(2, 2, 32, 64, dtype=torch.bfloat16) * 3.0
    _wave7_nvfp4_bhld_quant_delayed_v1(a_zero, ring, QKV_SITE_O_IN, 1.5, True, True, True, False)
    mark_nvfp4_amax_ring_seeded(ring, 0xFFFF)
    qr_b, sr_b, _, _, sg_b = _wave7_nvfp4_bhld_quant_delayed_v1(a_live, ring, QKV_SITE_O_IN, 1.5, True, True, True, False)
    assert float(sg_b.item()) > 1e-4
    dq_b = dequantize_nvfp4_reference(qr_b, sr_b, sg_b, use_rht=True)[:64]
    assert _cos(dq_b, a_live.transpose(1, 2).reshape(64, 128)) > 0.97


def test_wave7_patch_unpatch_section51_guards_and_fake_tensor() -> None:
    """Verify §5.1 guards (`block[0]` & `block[7]` MXFP8, `blocks[1..6]` Q1, block[7] MLP gate) + FakeTensor."""
    for pattern in (("H", "G", "G", "A", "H", "G", "G", "A"), ("H", "A", "G", "A", "H", "A", "G", "A")):
        model = _MiniTrunk(pattern, D=256, D_ff=512, device="cpu")
        orig_sd = list(model.state_dict().keys())
        orig_pids = {k: id(p) for k, p in model.named_parameters()}

        # L2 mode: 0 Q1 blocks, all 8 blocks patched!
        rep_l2 = patch_trunk_crossblock_l2_q1(model, mode="l2")
        assert rep_l2["blocks_patched"] == 8 and rep_l2["q1_nvfp4_blocks"] == 0
        for i in range(8):
            assert not getattr(model.blocks[i], "_wave7_q1_qkv_allowed", False)

        # Q1 mode with nvfp4_skip_last_n=1 (default): strictly blocks[1..6] get Q1, block[7] MLP stays untouched!
        rep_q1 = patch_trunk_crossblock_l2_q1(model, mode="q1", nvfp4_skip_last_n=1)
        rep_q1_again = patch_trunk_crossblock_l2_q1(model, mode="q1", nvfp4_skip_last_n=1)
        assert rep_q1 == rep_q1_again
        assert rep_q1["blocks_patched"] == 8 and rep_q1["q1_nvfp4_blocks"] == 6 and rep_q1["block7_mlp_gated"] == 0
        assert not model.blocks[0]._wave7_q1_qkv_allowed
        assert not model.blocks[7]._wave7_q1_qkv_allowed
        for i in range(1, 7):
            assert model.blocks[i]._wave7_q1_qkv_allowed
        assert set_wave7_nvfp4_qkv_enabled(model, False) == 6
        assert all(not model.blocks[i].nvfp4_qkv_active for i in range(1, 7))
        assert set_wave7_nvfp4_qkv_enabled(model, True) == 6
        assert reset_wave7_amax_rings(model) == 6

        # State dict & param IDs 100% invariant!
        assert list(model.state_dict().keys()) == orig_sd
        assert {k: id(p) for k, p in model.named_parameters()} == orig_pids

        # Optional block[7] MLP gate (`nvfp4_skip_last_n=0`)
        rep_b7 = patch_trunk_crossblock_l2_q1(model, mode="q1", nvfp4_skip_last_n=0)
        assert rep_b7["block7_mlp_gated"] == 1
        assert isinstance(model.blocks[7].mlp, Wave6NativeNVFP4VOSMLP)
        assert not model.blocks[7]._wave7_q1_qkv_allowed  # QKV/O on block 7 STILL MXFP8!

        # Clean unpatch restores exact pre-patch classes & methods!
        unrep = unpatch_trunk_crossblock_l2_q1(model)
        assert unrep["blocks_restored"] == 8
        assert list(model.state_dict().keys()) == orig_sd
        assert {k: id(p) for k, p in model.named_parameters()} == orig_pids
        for i in range(8):
            assert type(model.blocks[i]) is VOSHybridBlock

    # Unknown custom VOSHybridBlock subclass must NOT be overwritten
    class _CustomBlk(VOSHybridBlock):
        tag: str = "keep_me"

    cblk = _CustomBlk(d_model=128, d_ff=256, kind="G", l_cache=(2, 8, 8), mlp_type="relu2", head_dim=64)
    pblk = VOSHybridBlock(d_model=128, d_ff=256, kind="G", l_cache=(2, 8, 8), mlp_type="relu2", head_dim=64)
    cont = nn.ModuleList([cblk, pblk])
    rep_c = patch_trunk_crossblock_l2_q1(cont, mode="l2")
    assert rep_c["blocks_patched"] == 1
    assert type(cblk) is _CustomBlk and type(pblk) is Wave7NativeHybridBlock

    # FakeTensorMode non-aliasing on ALL Wave 7A custom ops
    with FakeTensorMode():
        fx = torch.empty((256, 256), dtype=torch.bfloat16)
        fr = torch.empty((256, 256), dtype=torch.bfloat16)
        f_kv = torch.empty((160, 256), dtype=torch.bfloat16)
        fw = torch.empty((256,), dtype=torch.float32)
        f_rstd = torch.empty((256,), dtype=torch.float32)
        f_ring = torch.empty((16, 6), dtype=torch.int32)
        f_regs = torch.empty((2, 8, 256), dtype=torch.bfloat16)
        f_tok = torch.empty((2, 128, 256), dtype=torch.bfloat16)
        f_bhld = torch.empty((2, 2, 128, 128), dtype=torch.bfloat16)
        f_h = torch.empty((2, 256, 64), dtype=torch.bfloat16)
        f_v = torch.empty((2, 64, 256), dtype=torch.bfloat16)
        f_om = torch.empty((2, 2, 2, 32, 128), dtype=torch.bfloat16)
        f_vall = torch.empty((2, 72, 2, 128), dtype=torch.bfloat16)
        f_opre = torch.empty((2, 8, 2, 128), dtype=torch.bfloat16)
        f_ow = torch.empty((128,), dtype=torch.float32)
        f_ds = torch.empty((2,), dtype=torch.float32)
        in_st = {
            t.untyped_storage()
            for t in (fx, fr, f_kv, fw, f_rstd, f_ring, f_regs, f_tok, f_bhld, f_h, f_v, f_om, f_vall, f_opre, f_ow, f_ds)
        }
        for outs in (
            _wave7_fused_rmsnorm_mxfp8_quant_v1(fx, fr, fw, 1e-6, True, True, True),
            _wave7_fused_rmsnorm_nvfp4_quant_v1(fx, fr, fw, 1e-6, True, True, True, True, True),
            _wave7_rmsnorm_bwd_asym_kv_dsum_v1(fx, fw, f_rstd, fx, f_kv, f_kv, fr, True, True, True, True, 2, 128, 0, 2, 8, 8, 2),
            (_wave7_fused_add_cat_prefix_v1(f_regs, f_tok, f_tok),),
            _wave7_nvfp4_bhld_quant_delayed_v1(f_bhld, f_ring, 8, 1.5, True, True, True, False),
            _wave7_hyena_outer_gate_mxfp8_quant_v1(f_h, f_h, f_v, fw, fw, 1e-6, True, True),
            _wave7_hyena_outer_gate_nvfp4_quant_v1(f_h, f_h, f_v, fw, fw, 1e-6, True, True, True, True),
            _wave7_gdn2_out_norm_skip_mxfp8_quant_v1(f_om, f_vall, f_opre, f_ow, f_ds, 8, 1e-6, True),
            _wave7_gdn2_out_norm_skip_nvfp4_quant_v1(f_om, f_vall, f_opre, f_ow, f_ds, 8, 1e-6, True, True, True),
        ):
            for t in outs:
                assert t.untyped_storage() not in in_st


# =============================================================================
# 2. `L2` Pure-Lossless Blackwell GB300 Parity & Gradient Checks
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("M,D", [(128, 256), (300, 192), (4616, 2048)])
@pytest.mark.parametrize("has_res", [True, False])
def test_wave7_l2_add_rmsnorm_shared_qkv_mxfp8_parity_and_grads(M: int, D: int, has_res: bool) -> None:
    """Exact L2 parity vs unfused `second_opt.vos.fp8_fused` (`has_res=True/False`, `return_y=True`, odd `M` & `D%128==64`)."""
    torch.manual_seed(702 + M + D)
    dev = torch.device("cuda")
    x0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    r0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    nw0 = (torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev))
    wq0 = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02)
    wk0 = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02)
    wv0 = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02)
    gq = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    gk = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    gv = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    gy = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
    gxs = torch.randn(M, D, device=dev, dtype=torch.bfloat16)

    # Reference (`second_opt.vos.fp8_fused` + explicit residual add)
    xr = x0.clone().requires_grad_(True)
    rr = r0.clone().requires_grad_(True)
    nwr = nw0.clone().requires_grad_(True)
    wqr, wkr, wvr = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    xs_r = (xr + rr) if has_res else xr
    yr, qr, kr, vr = _ref_qkv_mxfp8(xs_r, nwr, wqr, wkr, wvr, eps=1e-6, return_y=True)
    torch.autograd.backward((xs_r, yr, qr, kr, vr), (gxs, gy, gq, gk, gv))

    # Wave 7A L2 (`128x128` single-load `uint32` MXFP8 + cross-block residual)
    xw = x0.clone().requires_grad_(True)
    rw = r0.clone().requires_grad_(True)
    nww = nw0.clone().requires_grad_(True)
    wqw, wkw, wvw = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    xs_w, yw, qw, kw, vw = fused_add_rmsnorm_shared_qkv_mxfp8(
        xw, rw if has_res else None, nww, wqw, wkw, wvw, eps=1e-6, return_y=True
    )
    assert yw is not None
    torch.autograd.backward((xs_w, yw, qw, kw, vw), (gxs, gy, gq, gk, gv))

    assert torch.allclose(xs_w.float(), xs_r.float(), atol=1e-2)
    assert _cos(yw, yr) > 0.9999
    assert _cos(qw, qr) > 0.9999 and _cos(kw, kr) > 0.9999 and _cos(vw, vr) > 0.9999
    assert _cos(xw.grad, xr.grad) > 0.9995
    if has_res:
        assert torch.equal(xw.grad, rw.grad)
        assert _cos(rw.grad, rr.grad) > 0.9995
    assert _cos(nww.grad, nwr.grad) > 0.9995
    assert wqw.grad.dtype == torch.float32 and _cos(wqw.grad, wqr.grad) > 0.9995
    assert wkw.grad.dtype == torch.float32 and _cos(wkw.grad, wkr.grad) > 0.9995
    assert wvw.grad.dtype == torch.float32 and _cos(wvw.grad, wvr.grad) > 0.9995


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("thw", [(2, 16, 16), (3, 17, 19)])
@pytest.mark.parametrize("has_res", [True, False])
def test_wave7_l2_asymkv_add_rmsnorm_mxfp8_parity_and_grads(thw: tuple[int, int, int], has_res: bool) -> None:
    """Exact L2 AsymKV parity across even & odd spatial grids with `R=8` prefix & cross-block residual."""
    torch.manual_seed(703 + thw[1])
    dev = torch.device("cuda")
    B, R, D = 2, 8, 256
    T, H, W = thw
    L = R + T * H * W
    x0 = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    r0 = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    nw0 = torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)
    wq0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02
    wk0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02
    wv0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02

    xr, rr, nwr = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True), nw0.clone().requires_grad_(True)
    wqr, wkr, wvr = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    xs_r = (xr + rr) if has_res else xr
    qr, kr, vr = _ref_asym_mxfp8(xs_r, nwr, wqr, wkr, wvr, thw=thw, n_prefix_tokens=R, stride=2, eps=1e-6)
    gxs = torch.randn_like(xs_r)
    gq, gk, gv = torch.randn_like(qr), torch.randn_like(kr), torch.randn_like(vr)
    torch.autograd.backward((xs_r, qr, kr, vr), (gxs, gq, gk, gv))

    xw, rw, nww = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True), nw0.clone().requires_grad_(True)
    wqw, wkw, wvw = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    xs_w, qw, kw, vw = fused_add_rmsnorm_asym_kv_qkv_mxfp8(
        xw, rw if has_res else None, nww, wqw, wkw, wvw, thw=thw, n_prefix_tokens=R, stride=2, eps=1e-6
    )
    torch.autograd.backward((xs_w, qw, kw, vw), (gxs, gq, gk, gv))

    assert _cos(qw, qr) > 0.9995 and _cos(kw, kr) > 0.9995 and _cos(vw, vr) > 0.9995
    assert _cos(xw.grad, xr.grad) > 0.999 and _cos(nww.grad, nwr.grad) > 0.999
    if has_res:
        assert torch.equal(xw.grad, rw.grad) and _cos(rw.grad, rr.grad) > 0.999
    assert _cos(wqw.grad, wqr.grad) > 0.999 and _cos(wkw.grad, wkr.grad) > 0.999 and _cos(wvw.grad, wvr.grad) > 0.999


# =============================================================================
# 3. `Q1` Blackwell `sm_103` NVFP4 Shared-QKV, AsymKV Hybrid, & Fused `O` (`wo`)
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("has_res", [True, False])
@pytest.mark.parametrize("fwd_col_sr", [True, False])
def test_wave7_q1_add_rmsnorm_shared_qkv_nvfp4_parity_fp32_dw_and_10step(has_res: bool, fwd_col_sr: bool) -> None:
    """Q1 zero-pass `(Add+)RMSNorm1 + Shared-QKV NVFP4`: FP32 `dw`, high SNR, & 10-step SGD trajectory parity.

    bb0530a CroissAttn Gap #1 (Walnut Guardrail #2): forward col operands (h for dW, wq/wk/wv for dX) are now
    stochastically rounded when `use_bwd_sr` -- unbiased but higher variance -- and block scales use upstream's
    `_e4m3_ceil` (never clip, slightly coarser step). Measured 10-step weight-trajectory cos on GB300: 0.9970 with
    fwd col-SR, 0.9978 with the upstream kill switch (`set_nvfp4_fwd_col_sr(False)`; ceil-only); was 0.998+ with RTN
    scales. Bounds: 0.996 (col-SR on) / 0.997 (kill switch).
    """
    from gb300_speedup_lab.fp8_trunk import nvfp4_fused_relu2 as _w6_mod
    from second_opt.vos import nvfp4_mlp as _up_nv4

    if not hasattr(_up_nv4, "set_nvfp4_fwd_col_sr"):
        pytest.skip("pre-bb0530a upstream (no fwd col-SR switch)")
    prev_col_sr = _up_nv4.set_nvfp4_fwd_col_sr(fwd_col_sr)
    prev_up_cnt = getattr(_up_nv4, "_SR_STEP_COUNTER", None)
    prev_up_seeded = getattr(_up_nv4, "_SR_RANK_SEEDED", None)
    prev_w6_cnt = _w6_mod._WAVE6_SR_STEP_COUNTER
    prev_w6_seeded = _w6_mod._WAVE6_SR_RANK_SEEDED
    _w6_mod.seed_nvfp4_sr_rank(0, 704 + int(has_res))
    try:
        _run_q1_shared_qkv_10step(has_res, 0.996 if fwd_col_sr else 0.997)
    finally:
        _up_nv4.set_nvfp4_fwd_col_sr(prev_col_sr)
        if prev_up_cnt is not None:
            _up_nv4._SR_STEP_COUNTER = prev_up_cnt
        if prev_up_seeded is not None:
            _up_nv4._SR_RANK_SEEDED = prev_up_seeded
        _w6_mod._WAVE6_SR_STEP_COUNTER = prev_w6_cnt
        _w6_mod._WAVE6_SR_RANK_SEEDED = prev_w6_seeded


def _run_q1_shared_qkv_10step(has_res: bool, traj_cos: float) -> None:
    torch.manual_seed(704 + int(has_res))
    dev = torch.device("cuda")
    M, D = 512, 256
    nw0 = torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)
    wq0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    wk0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    wv0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04

    ring = create_nvfp4_qkv_amax_ring(dev)
    nwr, wqr, wkr, wvr = nw0.clone().requires_grad_(True), wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    nww, wqw, wkw, wvw = nw0.clone().requires_grad_(True), wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)

    for step in range(10):
        x0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
        r0 = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
        # Scale upstream grads by 1/sqrt(M*D) like a normalized VOS loss so weights evolve smoothly!
        grad_scale = 1.0 / math.sqrt(float(M))
        gq, gk, gv, gxs = [(torch.randn(M, D, device=dev, dtype=torch.bfloat16) * grad_scale) for _ in range(4)]

        # FP32 exact reference
        xr, rr = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
        xs_r = (xr.float() + rr.float()) if has_res else xr.float()
        hr = xs_r * torch.rsqrt(xs_r.square().mean(dim=-1, keepdim=True) + 1e-6) * nwr
        qr, kr, vr = F.linear(hr, wqr), F.linear(hr, wkr), F.linear(hr, wvr)
        torch.autograd.backward((xs_r, qr, kr, vr), (gxs.float(), gq.float(), gk.float(), gv.float()))

        # Wave 7A Q1 NVFP4
        xw, rw = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
        xs_w, yw, qw, kw, vw = fused_add_rmsnorm_shared_qkv_nvfp4(
            xw, rw if has_res else None, nww, wqw, wkw, wvw,
            amax_ring=ring, eps=1e-6, return_y=True, use_rht=True, use_bwd_sr=True, use_delayed_amax=True,
        )
        assert yw is not None
        torch.autograd.backward((xs_w, qw, kw, vw), (gxs, gq, gk, gv))

        assert _cos(qw, qr) > 0.975 and _cos(kw, kr) > 0.975 and _cos(vw, vr) > 0.975
        assert _cos(xw.grad, xr.grad) > 0.97 and _cos(nww.grad, nwr.grad) > 0.95
        if has_res:
            assert torch.equal(xw.grad, rw.grad)
        assert wqw.grad.dtype == torch.float32 and wkw.grad.dtype == torch.float32 and wvw.grad.dtype == torch.float32
        assert _cos(wqw.grad, wqr.grad) > 0.95 and _cos(wkw.grad, wkr.grad) > 0.95 and _cos(wvw.grad, wvr.grad) > 0.95

        with torch.no_grad():
            for pr, pw in ((nwr, nww), (wqr, wqw), (wkr, wkw), (wvr, wvw)):
                pr.sub_(0.005 * pr.grad)
                pw.sub_(0.005 * pw.grad)
                pr.grad = pw.grad = None

    assert _cos(wqw, wqr) > traj_cos and _cos(wkw, wkr) > traj_cos and _cos(wvw, wvr) > traj_cos
    assert _cos(nww, nwr) > traj_cos


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave7_q1_asymkv_hybrid_q_nvfp4_kv_mxfp8_parity() -> None:
    """Q1 §5.1 Hybrid AsymKV: `wq` NVFP4 + `AsymKV` `wk/wv` strictly MXFP8, FP32 `dwq/dwk/dwv`, cross-block residual."""
    torch.manual_seed(705)
    dev = torch.device("cuda")
    B, T, H, W, R, D = 2, 2, 16, 16, 8, 256
    L = R + T * H * W
    x0 = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    r0 = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    nw0 = torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)
    wq0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.03
    wk0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.03
    wv0 = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.03

    xr, rr, nwr = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True), nw0.clone().requires_grad_(True)
    wqr, wkr, wvr = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
    xs_r = xr + rr
    qr, kr, vr = _ref_asym_mxfp8(xs_r, nwr, wqr, wkr, wvr, thw=(T, H, W), n_prefix_tokens=R, stride=2, eps=1e-6)
    gxs, gq, gk, gv = torch.randn_like(xs_r), torch.randn_like(qr), torch.randn_like(kr), torch.randn_like(vr)
    torch.autograd.backward((xs_r, qr, kr, vr), (gxs, gq, gk, gv))

    ring = create_nvfp4_qkv_amax_ring(dev)
    for step in range(3):
        xw, rw, nww = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True), nw0.clone().requires_grad_(True)
        wqw, wkw, wvw = wq0.clone().requires_grad_(True), wk0.clone().requires_grad_(True), wv0.clone().requires_grad_(True)
        xs_w, qw, kw, vw = fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
            xw, rw, nww, wqw, wkw, wvw, thw=(T, H, W), n_prefix_tokens=R, stride=2,
            amax_ring=ring, eps=1e-6, use_rht=True, use_bwd_sr=False, use_delayed_amax=True,
        )
        torch.autograd.backward((xs_w, qw, kw, vw), (gxs, gq, gk, gv))
        assert _cos(qw, qr) > 0.975
        # K and V MUST stay near-exact MXFP8 (>= 0.9995)!
        assert _cos(kw, kr) > 0.9995 and _cos(vw, vr) > 0.9995
        assert _cos(wkw.grad, wkr.grad) > 0.999 and _cos(wvw.grad, wvr.grad) > 0.999
        assert _cos(wqw.grad, wqr.grad) > 0.97 and _cos(xw.grad, xr.grad) > 0.985
        assert wqw.grad.dtype == torch.float32 and wkw.grad.dtype == torch.float32 and wvw.grad.dtype == torch.float32


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("B,H,L,D", [(2, 4, 301, 64), (2, 8, 520, 128)])
def test_wave7_q1_bhld_out_proj_nvfp4_strided_parity_and_cold_recovery(B: int, H: int, L: int, D: int) -> None:
    """Q1 Strided `BHLD -> BLC` NVFP4 `wo` parity on non-contiguous views, FP32 `dwo`, & zero-ring recovery."""
    torch.manual_seed(706 + L)
    dev = torch.device("cuda")
    C = H * D
    # Create genuinely non-contiguous BHLD tensor (like cuDNN SDPA output transposed from B,L,H,D)
    base = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16)
    a_bhld = base.transpose(1, 2)  # [B, H, L, D], stride_d == 1, non-contiguous!
    assert not a_bhld.is_contiguous() and a_bhld.stride(3) == 1
    wo0 = torch.randn(C, C, device=dev, dtype=torch.float32) * 0.03
    go = torch.randn(B, L, C, device=dev, dtype=torch.bfloat16)

    ar = a_bhld.detach().clone().requires_grad_(True)
    wor = wo0.clone().requires_grad_(True)
    yr = F.linear(ar.transpose(1, 2).reshape(B, L, C).float(), wor)
    yr.backward(go.float())

    ring = create_nvfp4_qkv_amax_ring(dev)
    for step in range(3):
        aw = a_bhld.detach().clone().requires_grad_(True)
        wow = wo0.clone().requires_grad_(True)
        yw = fused_bhld_out_proj_nvfp4(aw, wow, amax_ring=ring, rotate_ring=True, use_rht=True, use_bwd_sr=False)
        yw.backward(go)
        assert _cos(yw, yr) > 0.975
        assert _cos(aw.grad, ar.grad) > 0.975
        assert wow.grad.dtype == torch.float32 and _cos(wow.grad, wor.grad) > 0.975

    # Zeroed ring cold recovery on GPU!
    ring.zero_()
    mark_nvfp4_amax_ring_seeded(ring, 0xFFFF)
    aw2 = (a_bhld.detach() * 3.0).requires_grad_(True)
    wow2 = wo0.clone().requires_grad_(True)
    yw2 = fused_bhld_out_proj_nvfp4(aw2, wow2, amax_ring=ring, rotate_ring=False, use_rht=True, use_bwd_sr=False)
    yr2 = F.linear((a_bhld * 3.0).transpose(1, 2).reshape(B, L, C).float(), wo0)
    assert _cos(yw2, yr2) > 0.97 and float(yw2.detach().abs().max()) / float(yr2.detach().abs().max()) > 0.85


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("use_shortcut", [False, True])
def test_wave7_hyena_outer_gate_wo_l2_mxfp8_and_q1_nvfp4_parity(use_shortcut: bool) -> None:
    """Fused Hyena `outer_gate + wo` (`L2` MXFP8 & `Q1` NVFP4) parity vs unfused `_hyena_outer_gate_fwd_op -> wo`."""
    torch.manual_seed(707 + int(use_shortcut))
    dev = torch.device("cuda")
    B, C, T, H, W = 2, 256, 2, 16, 16
    h0 = torch.randn(B, C, T, H, W, device=dev, dtype=torch.bfloat16)
    z0 = torch.randn(B, C, T, H, W, device=dev, dtype=torch.bfloat16)
    v0 = torch.randn(B, T, H, W, C, device=dev, dtype=torch.bfloat16)
    sc0 = torch.randn(C, device=dev, dtype=torch.float32) * 0.2
    ow0 = torch.ones(C, device=dev, dtype=torch.float32) + 0.1 * torch.randn(C, device=dev)
    wo0 = torch.randn(C, C, device=dev, dtype=torch.float32) * 0.03
    go = torch.randn(B, T, H, W, C, device=dev, dtype=torch.bfloat16)

    # Reference
    hr, zr, vr = h0.clone().requires_grad_(True), z0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    scr, owr, wor = sc0.clone().requires_grad_(True), ow0.clone().requires_grad_(True), wo0.clone().requires_grad_(True)
    y_ref, _ = _hyena_outer_gate_fwd_op(hr, zr if use_shortcut else hr, vr, scr, owr, 1e-6, use_shortcut)
    out_ref = F.linear(y_ref.float(), wor)
    out_ref.backward(go.float())

    # L2 MXFP8
    hm, zm, vm = h0.clone().requires_grad_(True), z0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    scm, owm, wom = sc0.clone().requires_grad_(True), ow0.clone().requires_grad_(True), wo0.clone().requires_grad_(True)
    out_m = fused_hyena_outer_gate_wo_mxfp8(hm, zm if use_shortcut else hm, vm, scm, owm, wom, eps=1e-6, use_shortcut=use_shortcut)
    out_m.backward(go)
    assert _cos(out_m, out_ref) > 0.996
    assert _cos(hm.grad, hr.grad) > 0.995 and _cos(vm.grad, vr.grad) > 0.995 and _cos(owm.grad, owr.grad) > 0.995
    assert wom.grad.dtype == torch.float32 and _cos(wom.grad, wor.grad) > 0.995
    if use_shortcut:
        assert _cos(zm.grad, zr.grad) > 0.995 and _cos(scm.grad, scr.grad) > 0.995

    # Q1 NVFP4
    ring = create_nvfp4_qkv_amax_ring(dev)
    for _ in range(2):
        hq, zq, vq = h0.clone().requires_grad_(True), z0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        scq, owq, woq = sc0.clone().requires_grad_(True), ow0.clone().requires_grad_(True), wo0.clone().requires_grad_(True)
        out_q = fused_hyena_outer_gate_wo_nvfp4(
            hq, zq if use_shortcut else hq, vq, scq, owq, woq,
            amax_ring=ring, rotate_ring=True, eps=1e-6, use_shortcut=use_shortcut, use_rht=True, use_bwd_sr=False,
        )
        out_q.backward(go)
        assert _cos(out_q, out_ref) > 0.975
        assert _cos(hq.grad, hr.grad) > 0.97 and _cos(vq.grad, vr.grad) > 0.97
        assert woq.grad.dtype == torch.float32 and _cos(woq.grad, wor.grad) > 0.97
        if use_shortcut:
            assert _cos(zq.grad, zr.grad) > 0.97 and _cos(scq.grad, scr.grad) > 0.97


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("R", [0, 8])
def test_wave7_gdn2_out_norm_skip_wo_l2_and_q1_parity(R: int) -> None:
    """Fused GDN2 `out_norm_skip -> wo` (`L2` MXFP8 & `Q1` NVFP4, `D=128`, `R in (0, 8)`) vs stock `FrameChunkGatedDeltaNet2`."""
    torch.manual_seed(708 + R)
    dev = torch.device("cuda")
    B, T, H_sp, W_sp, D_model = 2, 2, 16, 16, 256
    L = R + T * H_sp * W_sp

    blk_ref = _make_hybrid_block("G", D=D_model, D_ff=512, head_dim=128, l_cache=(T, H_sp, W_sp), min_m=128, min_dim=128, device="cuda")
    blk_l2 = copy.deepcopy(blk_ref)
    blk_q1 = copy.deepcopy(blk_ref)

    # Wrap in 3-block dummy list so blk_q1 is interior (index 1 -> Q1 allowed!)
    dummy0 = _make_hybrid_block("H", D=D_model, D_ff=512, device="cuda")
    dummy2 = _make_hybrid_block("H", D=D_model, D_ff=512, device="cuda")
    patch_trunk_crossblock_l2_q1(nn.ModuleList([blk_l2]), mode="l2", nvfp4_min_m=128)
    patch_trunk_crossblock_l2_q1(nn.ModuleList([dummy0, blk_q1, dummy2]), mode="q1", nvfp4_min_m=128, use_bwd_sr=False)

    x0 = torch.randn(B, L, D_model, device=dev, dtype=torch.bfloat16)
    go = torch.randn(B, L, D_model, device=dev, dtype=torch.bfloat16)

    xr = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = blk_ref.forward_flat_registers(xr, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
    yr.backward(go)

    xl = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yl = blk_l2.forward_flat_registers(xl, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
    yl.backward(go)
    assert _cos(yl, yr) > 0.998 and _cos(xl.grad, xr.grad) > 0.995
    assert _cos(blk_l2.mixer.wo.weight.grad, blk_ref.mixer.wo.weight.grad) > 0.995

    for _ in range(2):
        blk_q1.zero_grad(set_to_none=True)
        xq = x0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yq = blk_q1.forward_flat_registers(xq, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
        yq.backward(go)
    assert _cos(yq, yr) > 0.975 and _cos(xq.grad, xr.grad) > 0.97
    assert blk_q1.mixer.wo.weight.grad.dtype == torch.float32
    assert _cos(blk_q1.mixer.wo.weight.grad, blk_ref.mixer.wo.weight.grad) > 0.96


# =============================================================================
# 4. `#330` Bug #2 Immunity: `fp16` under `bf16` Autocast + `torch.compile(fullgraph=True)`
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave7_autocast_fp16_under_bf16_fake_and_compile_fullgraph() -> None:
    dev = torch.device("cuda")
    R, D = 128, 256
    x16 = torch.randn(R, D, device=dev, dtype=torch.float16)
    r16 = torch.randn(R, D, device=dev, dtype=torch.float16)
    w32 = torch.ones(D, device=dev, dtype=torch.float32)
    regs16 = torch.randn(2, 8, D, device=dev, dtype=torch.float16)
    tok16 = torch.randn(2, 64, D, device=dev, dtype=torch.float16)
    bhld16 = torch.randn(2, 2, 64, 128, device=dev, dtype=torch.float16)
    ring = create_nvfp4_qkv_amax_ring(dev)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_fp8 = _wave7_fused_rmsnorm_mxfp8_quant_v1(x16, r16, w32, 1e-6, True, True, True)
        o_fp4 = _wave7_fused_rmsnorm_nvfp4_quant_v1(x16, r16, w32, 1e-6, True, True, True, True, True)
        o_cat = _wave7_fused_add_cat_prefix_v1(regs16, tok16, tok16)
        assert o_fp8[0].dtype == torch.bfloat16 and o_fp8[1].dtype == torch.bfloat16
        assert o_fp4[0].dtype == torch.bfloat16 and o_fp4[1].dtype == torch.bfloat16
        assert o_cat.dtype == torch.bfloat16

        with FakeTensorMode():
            fx = torch.empty((R, D), device=dev, dtype=torch.float16)
            fr = torch.empty((R, D), device=dev, dtype=torch.float16)
            fw = torch.empty((D,), device=dev, dtype=torch.float32)
            frg = torch.empty((16, 6), device=dev, dtype=torch.int32)
            assert _wave7_fused_rmsnorm_mxfp8_quant_v1(fx, fr, fw, 1e-6, True, True, True)[0].dtype == torch.bfloat16
            assert _wave7_fused_rmsnorm_nvfp4_quant_v1(fx, fr, fw, 1e-6, True, True, True, True, True)[0].dtype == torch.bfloat16
            b3_fake = _wave7_nvfp4_batched3_delayed_v1(
                fx, fr, fx, frg, QKV_SITE_WQ, 1.25, 0, True, False, False, 0, True, True,
            )
            assert len(b3_fake) == 5 and len({id(t) for t in b3_fake}) == 5
            b3_fake_g = _wave7_nvfp4_batched3_delayed_v1(
                fx, fr, fx, frg, QKV_SITE_WQ, 2.0, 1, True, True, True, 0, True, True,
            )
            assert len(b3_fake_g) == 5 and len({id(t) for t in b3_fake_g}) == 5

        # Also check batched3 cold-recovery guard when ring is zeroed!
        cold_ring = create_nvfp4_qkv_amax_ring(dev)
        b3_cold = _wave7_nvfp4_batched3_delayed_v1(
            x16, r16, x16, cold_ring, QKV_SITE_WQ, 1.25, 0, True, False, False, 0, True, True,
        )
        assert abs(float(b3_cold[4].item()) - 1.0 / 6.0) < 1e-6
        assert int(cold_ring[QKV_SITE_WQ, 5].item()) > 0

        # Seed ring for batched3 compile test
        ring[QKV_SITE_WQ, 4] = torch.tensor(1.5, dtype=torch.float32).view(torch.int32).item()

        def _compiled_fn(a, b, w, rg, reg, tok, bh):
            xs1, y1, _, _, _, _, _ = _wave7_fused_rmsnorm_mxfp8_quant_v1(a, b, w, 1e-6, True, True, True)
            xs2, y2, _, _, _, _, _, sgr, _ = _wave7_fused_rmsnorm_nvfp4_quant_v1(a, b, w, 1e-6, True, True, True, True, True)
            cat_o = _wave7_fused_add_cat_prefix_v1(reg, tok, tok)
            _, _, _, _, sg_b = _wave7_nvfp4_bhld_quant_delayed_v1(bh, rg, QKV_SITE_O_IN, 1.5, True, True, True, False)
            b3_w = _wave7_nvfp4_batched3_delayed_v1(a, b, a, rg, QKV_SITE_WQ, 1.25, 0, True, False, False, 0, True, True)
            b3_g = _wave7_nvfp4_batched3_delayed_v1(a, b, a, rg, QKV_SITE_WQ, 2.0, 1, True, False, False, 0, True, True)
            return xs1 + y1 + xs2 + y2, cat_o, sgr + sg_b + b3_w[4] + b3_g[4]

        comp = torch.compile(_compiled_fn, fullgraph=True)
        out_a, out_c, out_s = comp(x16, r16, w32, ring, regs16, tok16, bhld16)
        assert out_a.dtype == torch.bfloat16 and out_c.dtype == torch.bfloat16 and torch.isfinite(out_s).all()


# =============================================================================
# 5. Full 8-Block `g7b_4` & `ult3` Cross-Block Trunk Parity, Cooldown, & Eval
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("pattern", [("H", "G", "G", "A", "H", "G", "G", "A"), ("H", "A", "G", "A", "H", "A", "G", "A")])
def test_wave7_full_8block_crossblock_l2_q1_taps_cooldown_eval(pattern: tuple[str, ...]) -> None:
    """End-to-end 8-block `g7b_4` & `ult3` trunk parity (4 taps, registers, `v0_resid`, `norm_f`, cooldown, eval)."""
    torch.manual_seed(709 + (1 if pattern[1] == "A" else 0))
    dev = torch.device("cuda")
    B, T, Hp, Wp, D, D_ff, R = 2, 2, 16, 16, 256, 512, 8
    tap_set = {1, 3, 5, 7}
    first_a = pattern.index("A")

    m_ref = _MiniTrunk(pattern, D=D, D_ff=D_ff, device="cuda")
    m_l2 = copy.deepcopy(m_ref)
    m_q1 = copy.deepcopy(m_ref)

    patch_trunk_crossblock_l2_q1(m_l2, mode="l2", nvfp4_min_m=128)
    patch_trunk_crossblock_l2_q1(m_q1, mode="q1", nvfp4_skip_last_n=1, nvfp4_min_m=128, use_bwd_sr=False)

    x_in = torch.randn(B, T, Hp, Wp, D, device=dev, dtype=torch.bfloat16)
    res_in = torch.randn(B, T, Hp, Wp, D, device=dev, dtype=torch.bfloat16) * 0.2
    regs_in = torch.randn(B, R, D, device=dev, dtype=torch.bfloat16)
    g_taps = [torch.randn(B, T, Hp, Wp, D, device=dev, dtype=torch.bfloat16) for _ in range(len(tap_set))]

    def _run_unpatched(m: _MiniTrunk, x0: torch.Tensor, r0: torch.Tensor, rg0: torch.Tensor):
        x = x0 + r0
        regs = rg0
        v0 = None
        taps = []
        x_cat = None
        L_tok = T * Hp * Wp
        for idx, blk in enumerate(m.blocks):
            need_v0 = (idx == first_a)
            if blk.kind == "H":
                if x_cat is not None:
                    regs = x_cat[:, :R]
                    x = x_cat[:, R:].view(B, T, Hp, Wp, D)
                    x_cat = None
                x, regs = blk(x, registers=regs, v0_resid=v0)
            else:
                if x_cat is None:
                    x_cat = torch.cat([regs, x.reshape(B, L_tok, D)], dim=1)
                if need_v0:
                    x_cat, kv = blk.forward_flat_registers(x_cat, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, return_kv=True)
                    v0 = kv[1]
                else:
                    x_cat = blk.forward_flat_registers(x_cat, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, v0_resid=v0)
            if idx in tap_set:
                xt = x_cat[:, R:].view(B, T, Hp, Wp, D) if x_cat is not None else x
                taps.append(m.norm_f(xt) if idx == 7 else xt)
        return taps

    # 1. Unpatched reference
    xr, rr, rgr = x_in.clone().requires_grad_(True), res_in.clone().requires_grad_(True), regs_in.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        taps_ref = _run_unpatched(m_ref, xr, rr, rgr)
    torch.autograd.backward(taps_ref, g_taps)

    # 2. L2 Pure-Lossless cross-block
    xl, rl, rgl = x_in.clone().requires_grad_(True), res_in.clone().requires_grad_(True), regs_in.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_l2 = run_crossblock_trunk_sequence(
            m_l2.blocks, xl, regs=rgl, pending_in_res=rl, norm_f=m_l2.norm_f,
            tap_set=tap_set, first_a_idx=first_a, use_value_resid=True,
        )
    torch.autograd.backward(out_l2["taps"], g_taps)
    assert len(out_l2["taps"]) == len(taps_ref)
    for ti, (tl_t, tr_t) in enumerate(zip(out_l2["taps"], taps_ref)):
        assert _cos(tl_t, tr_t) > 0.996, f"L2 tap {ti} cos={_cos(tl_t, tr_t)}"
    assert _cos(xl.grad, xr.grad) > 0.995 and _cos(rl.grad, rr.grad) > 0.995 and _cos(rgl.grad, rgr.grad) > 0.995

    # 3. Q1 Blackwell NVFP4[1..6] cross-block (2 steps so delayed rings are warm!)
    for _ in range(2):
        m_q1.zero_grad(set_to_none=True)
        xq, rq, rgq = x_in.clone().requires_grad_(True), res_in.clone().requires_grad_(True), regs_in.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_q1 = run_crossblock_trunk_sequence(
                m_q1.blocks, xq, regs=rgq, pending_in_res=rq, norm_f=m_q1.norm_f,
                tap_set=tap_set, first_a_idx=first_a, use_value_resid=True,
            )
        torch.autograd.backward(out_q1["taps"], g_taps)
    for ti, (tq_t, tr_t) in enumerate(zip(out_q1["taps"], taps_ref)):
        assert _cos(tq_t, tr_t) > 0.96, f"Q1 tap {ti} cos={_cos(tq_t, tr_t)}"
    assert _cos(xq.grad, xr.grad) > 0.94 and _cos(rq.grad, rr.grad) > 0.94

    # 4. Step-90% BF16 Cooldown + eval() exact parity
    set_wave7_nvfp4_qkv_enabled(m_q1, False)
    set_fp8_enabled(m_ref, False)
    set_fp8_enabled(m_q1, False)
    m_ref.eval()
    m_q1.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        taps_eval_ref = _run_unpatched(m_ref, x_in, res_in, regs_in)
        taps_eval_q1 = run_crossblock_trunk_sequence(
            m_q1.blocks, x_in, regs=regs_in, pending_in_res=res_in, norm_f=m_q1.norm_f,
            tap_set=tap_set, first_a_idx=first_a, use_value_resid=True,
        )["taps"]
    for tq_e, tr_e in zip(taps_eval_q1, taps_eval_ref):
        assert _cos(tq_e, tr_e) > 0.9999


# =============================================================================
# 6. Blackwell `sm_103` Hardware Guard (`0` Spills, `SMEM <= 99 KB`) & `512^2` Pilot
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave7_smem_zero_spills_and_512_t8_t16_speed_vram_pilot() -> None:
    """Verify `0` spills & `SMEM <= 99 KB` on ALL 11 Wave 7A kernels + measure real `512^2 T=8 & T=16` `L2` & `Q1` gains."""
    dev = torch.device("cuda")
    q64 = get_rht64_block_diag_bf16(dev)
    ring = create_nvfp4_qkv_amax_ring(dev)
    ring[:, 4] = torch.tensor(1.0, dtype=torch.float32).view(torch.int32).item()

    # 1. Inspect compiled metadata of ALL 11 Wave 7A Triton kernels -> 0 spills & SMEM <= 99 KB!
    x = torch.randn(256, 2048, device=dev, dtype=torch.bfloat16)
    r = torch.randn(256, 2048, device=dev, dtype=torch.bfloat16)
    w = torch.ones(2048, device=dev, dtype=torch.float32)
    xs = torch.empty_like(x)
    y = torch.empty_like(x)
    rstd = torch.empty(256, device=dev, dtype=torch.float32)
    sgr, sgc = torch.ones(1, device=dev), torch.ones(1, device=dev)

    k1 = _wave7_add_rmsnorm_stats_kernel[(64,)](
        x, r, w, xs, rstd, sgr, sgc, 256, eps=1e-6, D=2048, BLOCK_R=4, BLOCK_D=2048,
        SQRT_D_OVER_MAX=math.sqrt(2048.0) / 2688.0, HAS_RESIDUAL=True, STORE_X_SUM=True,
        COMPUTE_NVFP4_SGLOB=True, USE_RHT=True, num_warps=8,
    )
    q_r8 = torch.empty((256, 2048), device=dev, dtype=torch.float8_e4m3fn)
    s_r8 = torch.empty((2 * 16 * 128,), device=dev, dtype=torch.uint32)
    q_c8 = torch.empty((2048, 256), device=dev, dtype=torch.float8_e4m3fn)
    s_c8 = torch.empty((16 * 2 * 128,), device=dev, dtype=torch.uint32)
    k2 = _wave7_rmsnorm_mxfp8_1stage_u32_kernel[(8,)](
        x, r, w, xs, y, rstd, q_r8, s_r8, q_c8, s_c8.view(torch.uint8), 256, 256, 2048, 2, 16,
        eps=1e-6, FP8_MAX=448.0, HAS_RESIDUAL=True, WRITE_Y=True, DUAL_AXIS=True, num_warps=4,
    )
    q_r4 = torch.empty((256, 512), device=dev, dtype=torch.uint16)
    s_r4 = torch.empty((2 * 32 * 128,), device=dev, dtype=torch.uint32)
    q_c4 = torch.empty((2048, 64), device=dev, dtype=torch.uint16)
    s_c4 = torch.empty((16 * 4 * 128,), device=dev, dtype=torch.uint32)
    gbuf = torch.zeros((1,), device=dev, dtype=torch.int32)  # b6a1e0c GPU int32 CUDA-Graph-safe SR seed buffer
    k3 = _wave7_rmsnorm_nvfp4_128x128_kernel[(2, 16)](
        xs, rstd, w, q64, sgr, sgc, y, q_r4, s_r4, q_c4, s_c4, gbuf, 256, 256, 2048, 32, 4, 1234,
        USE_RHT=True, USE_PTX=True, WRITE_Y=True, NEED_ROW=True, NEED_COL=True, SR_COL=True, USE_GPU_SEED=True,
        num_warps=4,
    )
    k3r = _wave7_rmsnorm_nvfp4_128x128_kernel[(2, 16)](
        xs, rstd, w, q64, sgr, sgc, y, q_r4, s_r4, q_c4, s_c4, gbuf, 256, 256, 2048, 32, 4, 0,
        USE_RHT=True, USE_PTX=True, WRITE_Y=True, NEED_ROW=True, NEED_COL=True, num_warps=4,
    )
    q_r4_b3 = torch.empty((3, 256, 512), device=dev, dtype=torch.uint16)
    s_r4_b3 = torch.empty((3 * 2 * 32 * 128,), device=dev, dtype=torch.uint32)
    q_c4_b3 = torch.empty((2048, 3 * 64), device=dev, dtype=torch.uint16)
    s_c4_b3 = torch.empty((16 * 3 * 4 * 128,), device=dev, dtype=torch.uint32)
    k3b = _wave7_nvfp4_batched3_128x128_kernel[(2, 16, 3)](
        x, r, xs, q64, ring, sgr,
        q_r4_b3, s_r4_b3, q_c4_b3, s_c4_b3, gbuf,
        256, 256, 2048, 2, 16, 32, 4, QKV_SITE_WQ, 0, float(1.25 / 2688.0),
        PACK_MODE=0, USE_RHT=True, USE_SR=False, USE_PTX=True, NEED_ROW=True, NEED_COL=True,
        TRACK_NEXT_AMAX=True, IS_DELAYED=True, SR_COL=True, USE_GPU_SEED=True, num_warps=4,
    )
    x32 = x.float()
    k3w = _wave7_nvfp4_batched3_128x128_kernel[(2, 16, 3)](
        x32, x32, x32, x32, ring, sgr,
        q_r4_b3, s_r4_b3, q_c4_b3, s_c4_b3, gbuf,
        256, 256, 2048, 2, 16, 32, 4, QKV_SITE_WQ, 0, float(1.25 / 2688.0),
        PACK_MODE=0, USE_RHT=False, USE_SR=False, USE_PTX=True, NEED_ROW=True, NEED_COL=True,
        TRACK_NEXT_AMAX=True, IS_DELAYED=True, SR_COL=True, num_warps=4,
    )
    q_r4_g3 = torch.empty((256, 3 * 512), device=dev, dtype=torch.uint16)
    s_r4_g3 = torch.empty((2 * 3 * 32 * 128,), device=dev, dtype=torch.uint32)
    q_c4_g3 = torch.empty((3 * 2048, 64), device=dev, dtype=torch.uint16)
    s_c4_g3 = torch.empty((3 * 16 * 4 * 128,), device=dev, dtype=torch.uint32)
    k3g = _wave7_nvfp4_batched3_128x128_kernel[(2, 16, 3)](
        x, r, xs, q64, ring, sgr,
        q_r4_g3, s_r4_g3, q_c4_g3, s_c4_g3, gbuf,
        256, 256, 2048, 2, 16, 32, 4, QKV_SITE_WQ, 0, float(2.0 / 2688.0),
        PACK_MODE=1, USE_RHT=True, USE_SR=True, USE_PTX=True, NEED_ROW=True, NEED_COL=True,
        TRACK_NEXT_AMAX=True, IS_DELAYED=True, USE_GPU_SEED=True, num_warps=4,
    )
    dx_b = torch.empty_like(x)
    dw_p = torch.empty((16, 2048), device=dev, dtype=torch.float32)
    k4 = _wave7_rmsnorm_bwd_asym_kv_dsum_kernel[(16,)](
        xs, w, rstd, x, x[:144], x[:144], r, dx_b, dw_p,
        256, 128, 72, 0, 8, 8, 4, 4, D=2048, STRIDE=2, ROWS_PER_PROG=16, BLOCK_D=2048,
        HAS_Q=True, HAS_K=True, HAS_V=True, HAS_DSUM=True, num_warps=4,
    )
    regs_p = torch.randn(2, 8, 2048, device=dev, dtype=torch.bfloat16)
    tok_p = torch.randn(2, 128, 2048, device=dev, dtype=torch.bfloat16)
    cat_p = torch.empty(2, 136, 2048, device=dev, dtype=torch.bfloat16)
    k5 = _wave7_fused_add_cat_prefix_kernel[(9, 8, 2)](regs_p, tok_p, tok_p, cat_p, 8, 128, 2048, BLOCK_L=16, BLOCK_D=256, num_warps=4)

    bhld_p = torch.randn(2, 16, 128, 128, device=dev, dtype=torch.bfloat16)
    k6 = _wave7_nvfp4_bhld_single_load_128x128_kernel[(2, 16)](
        bhld_p, q64, ring[8, 4:5], ring[8, 5:6], sgr, q_r4, s_r4, q_c4, s_c4, gbuf,
        bhld_p.stride(0), bhld_p.stride(1), bhld_p.stride(2),
        256, 256, 128, 2048, 128, 32, 4, 1234, float(1.5 / 2688.0),
        USE_RHT=True, USE_SR=False, USE_PTX=True, NEED_ROW=True, NEED_COL=True,
        TRACK_NEXT_AMAX=True, IS_DELAYED=True, SR_COL=True, USE_GPU_SEED=True, num_warps=4,
    )
    k6n = _wave7_nvfp4_bhld_single_load_128x128_kernel[(2, 16)](
        bhld_p, bhld_p, ring[8, 4:5], ring[8, 5:6], sgr, q_r4, s_r4, q_c4, s_c4, gbuf,
        bhld_p.stride(0), bhld_p.stride(1), bhld_p.stride(2),
        256, 256, 128, 2048, 128, 32, 4, 1234, float(1.5 / 2688.0),
        USE_RHT=False, USE_SR=False, USE_PTX=True, NEED_ROW=True, NEED_COL=True,
        TRACK_NEXT_AMAX=True, IS_DELAYED=True, SR_COL=True, num_warps=8,
    )
    h_p = torch.randn(2, 2048, 128, device=dev, dtype=torch.bfloat16)
    v_p = torch.randn(2, 128, 2048, device=dev, dtype=torch.bfloat16)
    sc_p = torch.ones(2048, device=dev, dtype=torch.float32)
    s_c8_u8 = torch.empty((16 * 128, 2 * 4), device=dev, dtype=torch.uint8)
    k7 = _wave7_hyena_outer_gate_mxfp8_kernel[(8,)](
        h_p, h_p, v_p, sc_p, w, rstd, q_r8, s_r8, q_c8, s_c8_u8.view(-1),
        256, 256, 128, 2048, 2, 16, eps=1e-6, FP8_MAX=448.0, USE_SHORTCUT=True, DUAL_AXIS=True, num_warps=8,
    )
    k8 = _wave7_hyena_outer_gate_rstd_kernel[(8,)](
        h_p, h_p, v_p, sc_p, w, rstd, sgr, sgc, 256, 128, 2048,
        eps=1e-6, SQRT_C_OVER_MAX=math.sqrt(2048.0) / 2688.0,
        USE_SHORTCUT=True, USE_RHT=True, BLOCK_R=32, BLOCK_C=128, num_warps=4,
    )
    k9 = _wave7_hyena_outer_gate_nvfp4_128x128_kernel[(2, 16)](
        h_p, h_p, v_p, sc_p, w, rstd, q64, sgr, sgc, q_r4, s_r4, q_c4, s_c4, gbuf,
        256, 256, 128, 2048, 32, 4, 1234, USE_SHORTCUT=True, USE_RHT=True, USE_PTX=True,
        NEED_ROW=True, NEED_COL=True, SR_COL=True, USE_GPU_SEED=True, num_warps=8,
    )
    om_p = torch.randn(2, 2, 16, 60, 128, device=dev, dtype=torch.bfloat16)
    vall_p = torch.randn(2, 128, 16, 128, device=dev, dtype=torch.bfloat16)
    opre_p = torch.randn(2, 8, 16, 128, device=dev, dtype=torch.bfloat16)
    ow_g = torch.ones(128, device=dev, dtype=torch.float32)
    ds_g = torch.ones(16, device=dev, dtype=torch.float32)
    rstd_g = torch.empty((240, 16), device=dev, dtype=torch.float32)
    k10 = _wave7_gdn2_out_norm_skip_mxfp8_d128_kernel[(8, 16)](
        om_p, vall_p, opre_p, ow_g, ds_g, rstd_g, q_r8, s_r8, q_c8, s_c8_u8.view(-1),
        vall_p.stride(0), vall_p.stride(1), 8, 2, 60, 128, 256, 256, 2,
        H=16, eps=1e-6, FP8_MAX=448.0, HAS_PREFIX=True, DUAL_AXIS=True, num_warps=4,
    )
    k11 = _wave7_gdn2_out_norm_skip_nvfp4_d128_kernel[(2, 16)](
        om_p, vall_p, opre_p, ow_g, ds_g, q64, rstd_g, sgr, sgc, q_r4, s_r4, q_c4, s_c4, gbuf,
        vall_p.stride(0), vall_p.stride(1), 8, 2, 60, 128, 256, 256, 4, 1234,
        H=16, eps=1e-6, SQRT_D_OVER_MAX=math.sqrt(128.0) / 2688.0,
        HAS_PREFIX=True, USE_RHT=True, USE_PTX=True, NEED_ROW=True, NEED_COL=True,
        SR_COL=True, USE_GPU_SEED=True, num_warps=8,
    )
    for name, kern in [
        ("stats", k1), ("rmsnorm_mxfp8_1stage", k2), ("rmsnorm_nvfp4", k3), ("rmsnorm_nvfp4_rtn", k3r),
        ("nvfp4_batched3_w", k3b), ("nvfp4_batched3_w_fp32_nort", k3w), ("nvfp4_batched3_grad", k3g),
        ("asym_bwd_dsum", k4), ("add_cat_prefix", k5), ("bhld_nvfp4", k6), ("bhld_nvfp4_nort", k6n),
        ("hyena_mxfp8_nw8", k7),
        ("hyena_rstd", k8), ("hyena_nvfp4", k9), ("gdn2_mxfp8", k10), ("gdn2_nvfp4", k11),
    ]:
        print(f"  [sm_103] {name:22s}: regs={kern.n_regs:3d} spills={kern.n_spills} smem={kern.metadata.shared/1024:5.1f}KB")
        assert kern.n_spills == 0, f"{name} spilled registers: {kern.n_spills}"
        assert kern.metadata.shared <= 99 * 1024, f"{name} SMEM {kern.metadata.shared} > 99 KB"

    # 2. Eager (ZERO CUDAGraph, DDP-native!) & Pure-GPU GB300 512^2 T=8 (M=32800) & T=16 (M=65568) speed + VRAM pilot!
    def _bench_eager(fn, warm: int = 4, it: int = 12) -> tuple[float, int]:
        torch.cuda.synchronize()
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(it):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / it, int(torch.cuda.max_memory_allocated())

    def _bench_graph(fn, warm: int = 3, it: int = 16) -> float:
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(it):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / it

    D = 2048
    for tag, M, L_seq in (("512^2 T=8", 32800, 8200), ("512^2 T=16", 65568, 16392)):
        xb = torch.randn(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        rb = torch.randn(M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        nw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
        wq = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02).detach().requires_grad_(True)
        wk = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02).detach().requires_grad_(True)
        wv = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02).detach().requires_grad_(True)
        wo = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.02).detach().requires_grad_(True)
        gq, gk, gv, gxs = [torch.randn(M, D, device=dev, dtype=torch.bfloat16) for _ in range(4)]
        ring_q = create_nvfp4_qkv_amax_ring(dev)

        def run_qkv_ref():
            for t in (xb, rb, nw, wq, wk, wv):
                t.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xs_r = xb + rb
                _, q, k, v = _ref_qkv_mxfp8(xs_r, nw, wq, wk, wv, eps=1e-6, return_y=False)
            torch.autograd.backward((xs_r, q, k, v), (gxs, gq, gk, gv))

        def run_qkv_l2():
            for t in (xb, rb, nw, wq, wk, wv):
                t.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xs_l, _, q, k, v = fused_add_rmsnorm_shared_qkv_mxfp8(xb, rb, nw, wq, wk, wv, eps=1e-6, return_y=False)
            torch.autograd.backward((xs_l, q, k, v), (gxs, gq, gk, gv))

        def run_qkv_q1():
            for t in (xb, rb, nw, wq, wk, wv):
                t.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xs_q, _, q, k, v = fused_add_rmsnorm_shared_qkv_nvfp4(
                    xb, rb, nw, wq, wk, wv, amax_ring=ring_q, eps=1e-6, return_y=False,
                    use_rht=True, use_bwd_sr=True, use_delayed_amax=True,
                )
            torch.autograd.backward((xs_q, q, k, v), (gxs, gq, gk, gv))

        t_ref, m_ref = _bench_eager(run_qkv_ref)
        t_l2, m_l2 = _bench_eager(run_qkv_l2)
        t_q1, m_q1 = _bench_eager(run_qkv_q1)
        g_ref = _bench_graph(run_qkv_ref)
        g_l2 = _bench_graph(run_qkv_l2)
        g_q1 = _bench_graph(run_qkv_q1)

        # Also benchmark FA3D BHLD `wo` (MXFP8 vs Q1 NVFP4; rotate_ring=False matches interior trunk blocks!)
        from second_opt.vos.attention_3d import fused_bhld_out_proj_mxfp8
        bhld = torch.randn(4, 16, L_seq, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        go_blc = torch.randn(4, L_seq, D, device=dev, dtype=torch.bfloat16)
        ring_o = create_nvfp4_qkv_amax_ring(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fused_bhld_out_proj_nvfp4(bhld, wo, amax_ring=ring_o, rotate_ring=True, use_rht=True, use_bwd_sr=True).backward(go_blc)

        def run_wo_fp8():
            bhld.grad = wo.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_o = fused_bhld_out_proj_mxfp8(bhld, wo)
            y_o.backward(go_blc)

        def run_wo_nv4():
            bhld.grad = wo.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_o = fused_bhld_out_proj_nvfp4(bhld, wo, amax_ring=ring_o, rotate_ring=False, use_rht=True, use_bwd_sr=True)
            y_o.backward(go_blc)

        t_wo_fp8, _ = _bench_eager(run_wo_fp8)
        t_wo_nv4, _ = _bench_eager(run_wo_nv4)
        g_wo_fp8 = _bench_graph(run_wo_fp8)
        g_wo_nv4 = _bench_graph(run_wo_nv4)

        # Also benchmark Hyena outer_gate + wo (REF vs L2-MXFP8 vs Q1-NVFP4)
        T_hy = 8 if M == 32800 else 16
        hh = torch.randn(4, D, T_hy, 32, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
        vv = torch.randn(4, T_hy, 32, 32, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        ow_h = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
        gh_o = torch.randn(4, T_hy, 32, 32, D, device=dev, dtype=torch.bfloat16)
        wo_mod = FP8Linear(D, D, bias=False, fp8_cfg=FP8Config(enabled=True, min_m=16)).to(device=dev)
        ring_h = create_nvfp4_qkv_amax_ring(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fused_hyena_outer_gate_wo_nvfp4(
                hh, hh, vv, ow_h, ow_h, wo_mod.weight, amax_ring=ring_h, rotate_ring=True,
                eps=1e-6, use_shortcut=False, use_rht=True, use_bwd_sr=True,
            ).backward(gh_o)

        def run_hy_ref():
            hh.grad = vv.grad = ow_h.grad = wo_mod.weight.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_blh, _ = _hyena_outer_gate_fwd_op(hh, hh, vv, ow_h, ow_h, 1e-6, False)
                out_h = wo_mod(y_blh)
            out_h.backward(gh_o)

        def run_hy_l2():
            hh.grad = vv.grad = ow_h.grad = wo_mod.weight.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_h = fused_hyena_outer_gate_wo_mxfp8(hh, hh, vv, ow_h, ow_h, wo_mod.weight, eps=1e-6, use_shortcut=False)
            out_h.backward(gh_o)

        def run_hy_q1():
            hh.grad = vv.grad = ow_h.grad = wo_mod.weight.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_h = fused_hyena_outer_gate_wo_nvfp4(
                    hh, hh, vv, ow_h, ow_h, wo_mod.weight, amax_ring=ring_h, rotate_ring=False,
                    eps=1e-6, use_shortcut=False, use_rht=True, use_bwd_sr=True,
                )
            out_h.backward(gh_o)

        t_hy_ref, _ = _bench_eager(run_hy_ref)
        t_hy_l2, _ = _bench_eager(run_hy_l2)
        t_hy_q1, _ = _bench_eager(run_hy_q1)

        print(
            f"\n[Wave7A Pilot {tag} M={M}]\n"
            f"  Add+Norm1+QKV Eager (1 blk): REF={t_ref:.3f}ms -> L2={t_l2:.3f}ms ({(t_ref - t_l2)*6:+.2f}ms x6) "
            f"-> Q1={t_q1:.3f}ms ({(t_ref - t_q1)*6:+.2f}ms x6!) | VRAM(Q1-REF)={(m_q1 - m_ref)/1e6:+.1f}MB\n"
            f"  Add+Norm1+QKV Graph (1 blk): REF={g_ref:.3f}ms -> L2={g_l2:.3f}ms ({(g_ref - g_l2)*6:+.2f}ms x6) "
            f"-> Q1={g_q1:.3f}ms ({(g_ref - g_q1)*6:+.2f}ms x6!)\n"
            f"  BHLD wo       Eager (1 blk): FP8={t_wo_fp8:.3f}ms -> Q1-NV4={t_wo_nv4:.3f}ms ({(t_wo_fp8 - t_wo_nv4)*6:+.2f}ms x6!) | "
            f"Graph: FP8={g_wo_fp8:.3f}ms -> Q1-NV4={g_wo_nv4:.3f}ms ({(g_wo_fp8 - g_wo_nv4)*6:+.2f}ms x6!)\n"
            f"  Hyena gate+wo Eager (1 blk): REF={t_hy_ref:.3f}ms -> L2={t_hy_l2:.3f}ms ({t_hy_ref - t_hy_l2:+.3f}ms) "
            f"-> Q1={t_hy_q1:.3f}ms ({t_hy_ref - t_hy_q1:+.3f}ms!)"
        )
        assert t_l2 < t_ref, f"Expected Eager L2 ({t_l2:.3f}ms) < REF ({t_ref:.3f}ms)"
        assert t_q1 < t_ref, f"Expected Eager Q1 ({t_q1:.3f}ms) < REF ({t_ref:.3f}ms)"
        assert m_q1 < m_ref, f"Expected Q1 VRAM ({m_q1/1e6:.1f}MB) < REF ({m_ref/1e6:.1f}MB)"
        assert g_l2 < g_ref, f"Expected GPU L2 ({g_l2:.3f}ms) < REF ({g_ref:.3f}ms)"
        assert g_q1 < g_l2, f"Expected GPU Q1 ({g_q1:.3f}ms) < L2 ({g_l2:.3f}ms)"
        assert g_wo_nv4 < g_wo_fp8, f"Expected GPU Q1 BHLD wo ({g_wo_nv4:.3f}ms) < FP8 ({g_wo_fp8:.3f}ms)"
        if M >= 65536:
            assert t_q1 < t_l2, f"Expected T=16 Eager Q1 ({t_q1:.3f}ms) < L2 ({t_l2:.3f}ms)"
            assert t_wo_nv4 < t_wo_fp8, f"Expected T=16 Eager Q1 BHLD wo ({t_wo_nv4:.3f}ms) < FP8 ({t_wo_fp8:.3f}ms)"
        assert t_hy_l2 < t_hy_ref, f"Expected Eager L2 Hyena gate+wo ({t_hy_l2:.3f}ms) < REF ({t_hy_ref:.3f}ms)"
        assert t_hy_q1 < t_hy_ref, f"Expected Eager Q1 Hyena gate+wo ({t_hy_q1:.3f}ms) < REF ({t_hy_ref:.3f}ms)"


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave7_packed3_partial_grad_unpack_and_nonpacked_parity() -> None:
    """Verify Packed-3 5-GEMM (`PACK_MODE=0/1`) parity vs non-packed 9-GEMM AND partial-grad (`grad_k=None`) unpack fallback!"""
    torch.manual_seed(17)
    dev = torch.device("cuda")
    B, L, D = 2, 128, 256
    x = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    r = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    nw = (1.0 + 0.1 * torch.randn(D, device=dev, dtype=torch.float32))
    wq = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    wk = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    wv = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    gxs = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    gq = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    gk = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    gv = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)

    # 1. Packed-3 (Step 1+ delayed 5-GEMM) vs non-packed exact 9-GEMM parity
    ring = create_nvfp4_qkv_amax_ring(dev)
    for step in range(2):
        xp = x.clone().requires_grad_(True)
        rp = r.clone().requires_grad_(True)
        nwp = nw.clone().requires_grad_(True)
        wqp = wq.clone().requires_grad_(True)
        wkp = wk.clone().requires_grad_(True)
        wvp = wv.clone().requires_grad_(True)
        xs_p, _, qp, kp, vp = fused_add_rmsnorm_shared_qkv_nvfp4(
            xp, rp, nwp, wqp, wkp, wvp, amax_ring=ring, use_rht=True, use_bwd_sr=False, use_delayed_amax=True,
        )
        torch.autograd.backward((xs_p, qp, kp, vp), (gxs, gq, gk, gv))

    xe = x.clone().requires_grad_(True)
    re = r.clone().requires_grad_(True)
    nwe = nw.clone().requires_grad_(True)
    wqe = wq.clone().requires_grad_(True)
    wke = wk.clone().requires_grad_(True)
    wve = wv.clone().requires_grad_(True)
    xs_e, _, qe, ke, ve = fused_add_rmsnorm_shared_qkv_nvfp4(
        xe, re, nwe, wqe, wke, wve, amax_ring=None, use_rht=True, use_bwd_sr=False, use_delayed_amax=False,
    )
    torch.autograd.backward((xs_e, qe, ke, ve), (gxs, gq, gk, gv))

    for name, a, b in (
        ("q", qp, qe), ("k", kp, ke), ("v", vp, ve),
        ("dx", xp.grad, xe.grad), ("dres", rp.grad, re.grad), ("dnw", nwp.grad, nwe.grad),
        ("dwq", wqp.grad, wqe.grad), ("dwk", wkp.grad, wke.grad), ("dwv", wvp.grad, wve.grad),
    ):
        assert _cos(a, b) > 0.990, f"Packed-3 vs non-packed mismatch on {name}: cos={_cos(a, b):.5f}"

    # 2. Partial-grad unpack fallback: `packed_w=True` on Step 2, backward with `grad_k=None`!
    xu = x.clone().requires_grad_(True)
    ru = r.clone().requires_grad_(True)
    nwu = nw.clone().requires_grad_(True)
    wqu = wq.clone().requires_grad_(True)
    wku = wk.clone().requires_grad_(True)
    wvu = wv.clone().requires_grad_(True)
    xs_u, _, qu, _ku, vu = fused_add_rmsnorm_shared_qkv_nvfp4(
        xu, ru, nwu, wqu, wku, wvu, amax_ring=ring, use_rht=True, use_bwd_sr=False, use_delayed_amax=True,
    )
    torch.autograd.backward((xs_u, qu, vu), (gxs, gq, gv))
    assert wku.grad is None

    xf = x.float().clone().requires_grad_(True)
    rf = r.float().clone().requires_grad_(True)
    nwf = nw.float().clone().requires_grad_(True)
    wqf = wq.float().clone().requires_grad_(True)
    wvf = wv.float().clone().requires_grad_(True)
    xs_f = xf + rf
    hf = xs_f * torch.rsqrt(xs_f.square().mean(dim=-1, keepdim=True) + 1e-6) * nwf
    qf = F.linear(hf, wqf)
    vf = F.linear(hf, wvf)
    torch.autograd.backward((xs_f, qf, vf), (gxs.float(), gq.float(), gv.float()))
    for name, a, b in (
        ("dx_partial", xu.grad, xf.grad), ("dres_partial", ru.grad, rf.grad), ("dnw_partial", nwu.grad, nwf.grad),
        ("dwq_partial", wqu.grad, wqf.grad), ("dwv_partial", wvu.grad, wvf.grad),
    ):
        assert _cos(a, b) > 0.985, f"Partial-grad unpack mismatch on {name}: cos={_cos(a, b):.5f}"


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave7_grad_checkpoint_no_double_rotate_and_unified_sr_seed() -> None:
    """Verify `fef1a8f` `walnut` Gen 8A guardrails: 1x `amax_ring` rotation under `grad_checkpoint` (`reentrant=False/True`),
    0x under `no_grad()`, and unified `second_opt.vos.nvfp4_mlp.seed_nvfp4_sr_rank` propagation."""
    import torch.utils.checkpoint as cp
    from gb300_speedup_lab.fp8_trunk import nvfp4_fused_relu2 as w6_mod
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
        create_nvfp4_amax_ring,
        fused_add_rmsnorm_nvfp4_relu2_mlp_wave6,
        seed_nvfp4_sr_rank,
    )

    dev = torch.device("cuda")
    B, L, D = 2, 128, 256
    x = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    wq = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04).detach().requires_grad_(True)
    wk = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04).detach().requires_grad_(True)
    wv = (torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04).detach().requires_grad_(True)
    w1 = (torch.randn(D * 2, D, device=dev, dtype=torch.float32) * 0.04).detach().requires_grad_(True)
    w2 = (torch.randn(D, D * 2, device=dev, dtype=torch.float32) * 0.04).detach().requires_grad_(True)

    # 1. Wave 7A Q1 QKV: sentinel markers in ring[0, 0:4] shift by EXACTLY 1 slot per step (never 2!)
    for use_reentrant in (False, True):
        ring7 = create_nvfp4_qkv_amax_ring(dev)
        # Seed ring on Step 0 outside checkpoint
        xs0, _, q0, k0, v0 = fused_add_rmsnorm_shared_qkv_nvfp4(x, r, nw, wq, wk, wv, amax_ring=ring7)
        (xs0.float().mean() + q0.float().mean() + k0.float().mean() + v0.float().mean()).backward()
        x.grad = r.grad = nw.grad = wq.grad = wk.grad = wv.grad = None

        # Plant distinct increasing sentinel values in WQKV history slots [0,1,2,3] & next [5]
        s_vals = [1065353216, 1073741824, 1077936128, 1082130432]  # 1.0, 2.0, 3.0, 4.0 as int32 bits
        ring7[9, 0:4] = torch.tensor(s_vals, device=dev, dtype=torch.int32)
        ring7[9, 4] = s_vals[3]
        ring7[9, 5] = 1084227584  # 5.0 -> 1 right-shift rotation yields [5.0, 1.0, 2.0, 3.0]; 2 yields [nxt2, 5.0, 1.0, 2.0]

        def ckpt_qkv(xi, ri):
            xs_c, _, qc, kc, vc = fused_add_rmsnorm_shared_qkv_nvfp4(xi, ri, nw, wq, wk, wv, amax_ring=ring7)
            return xs_c + qc + kc + vc

        out_c = cp.checkpoint(ckpt_qkv, x, r, use_reentrant=use_reentrant)
        out_c.float().mean().backward()
        hist_after = ring7[9, 0:4].tolist()
        assert hist_after == [1084227584, s_vals[0], s_vals[1], s_vals[2]], (
            f"Wave 7A grad_checkpoint(use_reentrant={use_reentrant}) expected 1x rotation, got hist={hist_after}"
        )
        x.grad = r.grad = nw.grad = wq.grad = wk.grad = wv.grad = None

    # 2. Wave 7A no_grad() rotates 0 times!
    ring7_ng = create_nvfp4_qkv_amax_ring(dev)
    s_vals = [1065353216, 1073741824, 1077936128, 1082130432]
    ring7_ng[9, 0:4] = torch.tensor(s_vals, device=dev, dtype=torch.int32)
    ring7_ng[9, 4] = s_vals[3]
    ring7_ng[9, 5] = 1084227584
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import _mark_ring_site_seeded
    _mark_ring_site_seeded(ring7_ng, 9)
    with torch.no_grad():
        fused_add_rmsnorm_shared_qkv_nvfp4(x, r, nw, wq, wk, wv, amax_ring=ring7_ng)
    assert ring7_ng[9, 0:4].tolist() == s_vals, "no_grad() must NOT rotate amax_ring!"

    # 3. Wave 6A MLP: exact 1x rotation under grad_checkpoint(use_reentrant=False/True)!
    for use_reentrant in (False, True):
        ring6 = create_nvfp4_amax_ring(dev)
        xs6, m6 = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(x, r, nw, w1, w2, amax_ring=ring6)
        (xs6.float().mean() + m6.float().mean()).backward()
        x.grad = r.grad = nw.grad = w1.grad = w2.grad = None

        ring6[0, 0:4] = torch.tensor(s_vals, device=dev, dtype=torch.int32)
        ring6[0, 4] = s_vals[3]
        ring6[0, 5] = 1084227584

        def ckpt_mlp(xi, ri):
            xs_m, mm = fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(xi, ri, nw, w1, w2, amax_ring=ring6)
            return xs_m + mm

        out_m = cp.checkpoint(ckpt_mlp, x, r, use_reentrant=use_reentrant)
        out_m.float().mean().backward()
        hist6 = ring6[0, 0:4].tolist()
        assert hist6 == [1084227584, s_vals[0], s_vals[1], s_vals[2]], (
            f"Wave 6A grad_checkpoint(use_reentrant={use_reentrant}) expected 1x rotation, got hist={hist6}"
        )
        x.grad = r.grad = nw.grad = w1.grad = w2.grad = None

    # 4. Unified SR seed: seeding upstream `second_opt.vos.nvfp4_mlp` propagates to Wave 6A/7A `_next_wave6_sr_seed`!
    from second_opt.vos import nvfp4_mlp as native_nv4
    native_nv4.seed_nvfp4_sr_rank(rank=3, base_seed=999)
    n_seed = w6_mod._next_wave6_sr_seed()
    seed_nvfp4_sr_rank(rank=3, base_seed=999)
    w_seed = w6_mod._next_wave6_sr_seed()
    assert n_seed == w_seed, f"Unified SR seed mismatch: native={n_seed} vs wave6={w_seed}"


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave7_full_s12_lab_stacking_fa3d_asymkv_gdn2_hyena_wave6() -> None:
    """Regression for `#366` + `#369` #1 + `gdn2_core_wave6` preservation:
    Full `S12` lab stacking (`fa3d_fused_prep` + `asymkv_fused_mxfp8` + `gdn2_core_wave6` +
    `hyena_q3_wave7` + `nvfp4_mlp` + `nvfp4_fused_relu2_wave6` + `wave7_l2`/`wave7_q1`) across BOTH active AsymKV
    (`H=W=24 >= min_hw=20`) AND `min_hw` dense fallback (`H=W=16 < 20`), plus `FusedPrepFlashAttention3D` alone."""
    import copy
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
        FusedAsymKVFlashAttention3D,
        patch_asymkv_fused_mxfp8,
    )
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import (
        FusedPrepFlashAttention3D,
        patch_fa3d_fused_prep,
    )
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import patch_nvfp4_fused_relu2_wave6
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
    from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import patch_gdn2_core_wave6
    from gb300_speedup_lab.loss_corr.hyena_q3_wave7 import patch_hyena_q3_wave7

    torch.manual_seed(366)
    dev = torch.device("cuda")
    D, D_ff = 256, 512

    base = _MiniTrunk(("H", "G", "A", "A", "H", "G", "A", "A"), D=D, D_ff=D_ff, l_cache=(2, 24, 24), device="cuda")

    # 1. Test `FusedPrepFlashAttention3D` + Wave 7A (`Q1`) both with `asym_kv_pool=False` (dense 4D) AND `asym_kv_pool=True`
    for use_akv_base in (False, True):
        m_prep = copy.deepcopy(base)
        for blk in m_prep.blocks:
            if blk.kind == "A":
                blk.mixer.asym_kv_pool = use_akv_base
        patch_fa3d_fused_prep(m_prep)
        assert isinstance(m_prep.blocks[2].mixer, FusedPrepFlashAttention3D)
        patch_trunk_crossblock_l2_q1(m_prep, mode="q1", nvfp4_min_m=64)
        x_s = torch.randn(1, 2, 16, 16, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        r_s = torch.randn(1, 8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res_prep = run_crossblock_trunk_sequence(
                m_prep.blocks, x_s, regs=r_s, norm_f=m_prep.norm_f, tap_set={7}, first_a_idx=2, use_value_resid=True,
            )
        (res_prep["taps"][0].float().mean() + res_prep["regs"].float().mean()).backward()
        assert x_s.grad is not None and torch.isfinite(x_s.grad).all()
        assert r_s.grad is not None and torch.isfinite(r_s.grad).all()

    # 2. Full `S12` lab stack with BOTH `mode="l2"` and `mode="q1"` across active AsymKV (24x24) AND dense fallback (16x16)
    for mode in ("l2", "q1"):
        m_s12 = copy.deepcopy(base)
        patch_fa3d_fused_prep(m_s12)
        patch_asymkv_fused_mxfp8(m_s12, min_hw=20, convert_plain_fa3d=True)
        patch_gdn2_core_wave6(m_s12)
        patch_hyena_q3_wave7(m_s12)
        patch_vos_mlp_nvfp4(m_s12, skip_last_n_blocks=1, min_m=64)
        patch_nvfp4_fused_relu2_wave6(m_s12)
        assert isinstance(m_s12.blocks[2].mixer, FusedAsymKVFlashAttention3D)
        assert getattr(m_s12.blocks[1].mixer, "_gdn2_core_wave6_patched", False) is True

        # Wrap gdn2_core_wave6's `_forward_from_qkv` BEFORE Wave 7A so we prove Wave 7A preserves it (never bypasses!)
        gdn2_w6_calls = [0]
        orig_g1 = m_s12.blocks[1].mixer._forward_from_qkv

        def _spy_g1(*a, _orig=orig_g1, **kw):
            gdn2_w6_calls[0] += 1
            return _orig(*a, **kw)

        m_s12.blocks[1].mixer._forward_from_qkv = _spy_g1
        patch_trunk_crossblock_l2_q1(m_s12, mode=mode, nvfp4_min_m=64)

        for hw in (24, 16):  # 24 >= min_hw=20 (active AsymKV!) AND 16 < 20 (dense fallback!)
            gdn2_w6_calls[0] = 0
            x_in = torch.randn(1, 2, hw, hw, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            r_in = torch.randn(1, 8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_d = run_crossblock_trunk_sequence(
                    m_s12.blocks, x_in, regs=r_in, norm_f=m_s12.norm_f,
                    tap_set={3, 7}, first_a_idx=2, use_value_resid=True,
                )
            loss = out_d["taps"][0].float().mean() + out_d["taps"][1].float().mean() + out_d["regs"].float().mean()
            loss.backward()
            assert gdn2_w6_calls[0] == 1, f"Expected gdn2_core_wave6 preserved under mode={mode}, hw={hw}"
            assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
            assert r_in.grad is not None and torch.isfinite(r_in.grad).all()
            for p in m_s12.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
            m_s12.zero_grad(set_to_none=True)

            # Also verify `forward_5d_pending` direct path on an AsymKV 'A' block (both active & dense fallback)
            x_a = torch.randn(1, 2, hw, hw, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            r_a = torch.randn(1, 2, hw, hw, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_a = m_s12.blocks[2].forward_5d_pending(x_a, r_a)
            y_a.float().mean().backward()
            assert x_a.grad is not None and torch.isfinite(x_a.grad).all()
            assert r_a.grad is not None and torch.isfinite(r_a.grad).all()
            m_s12.zero_grad(set_to_none=True)


def test_wave7_bug369_fallback_shapes_r0_aliasing_and_fake_parity() -> None:
    """Regression for `#369` #2a & #2b: exact `register_fake` parity + zero aliasing for `R==0`, `M==0`,
    `gdn2_nvfp4` non-128 (`D=64, M=80`), and `hyena_nvfp4` (`M%64!=0`) on CPU (and CUDA if available)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
        _wave7_fused_rmsnorm_mxfp8_quant_v1,
        _wave7_fused_rmsnorm_nvfp4_quant_v1,
        _wave7_gdn2_out_norm_skip_mxfp8_quant_v1,
        _wave7_gdn2_out_norm_skip_nvfp4_quant_v1,
        _wave7_hyena_outer_gate_mxfp8_quant_v1,
        _wave7_hyena_outer_gate_nvfp4_quant_v1,
    )

    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for dev in devices:
        # 1. `rn_mxfp8` and `rn_nvfp4` at R == 0 (check shapes, dtypes, and ZERO aliasing with input `x`)
        x0 = torch.empty((0, 128), device=dev, dtype=torch.float32)
        r0 = torch.empty((0, 128), device=dev, dtype=torch.float32)
        w0 = torch.ones((128,), device=dev, dtype=torch.float32)
        for has_res in (False, True):
            for write_y in (False, True):
                for dual in (False, True):
                    real_m8 = _wave7_fused_rmsnorm_mxfp8_quant_v1(x0, r0, w0, 1e-6, has_res, write_y, dual)
                    with FakeTensorMode() as fm:
                        fake_m8 = _wave7_fused_rmsnorm_mxfp8_quant_v1(
                            fm.from_tensor(x0), fm.from_tensor(r0), fm.from_tensor(w0), 1e-6, has_res, write_y, dual
                        )
                    for rt, ft in zip(real_m8, fake_m8):
                        assert tuple(rt.shape) == tuple(ft.shape) and rt.dtype == ft.dtype
                    assert real_m8[0].untyped_storage().data_ptr() != x0.untyped_storage().data_ptr() or real_m8[0].numel() == 0
                    assert real_m8[0] is not x0 and real_m8[1] is not x0

                    real_n4 = _wave7_fused_rmsnorm_nvfp4_quant_v1(x0, r0, w0, 1e-6, has_res, write_y, True, True, dual)
                    with FakeTensorMode() as fm:
                        fake_n4 = _wave7_fused_rmsnorm_nvfp4_quant_v1(
                            fm.from_tensor(x0), fm.from_tensor(r0), fm.from_tensor(w0), 1e-6, has_res, write_y, True, True, dual
                        )
                    for rt, ft in zip(real_n4, fake_n4):
                        assert tuple(rt.shape) == tuple(ft.shape) and rt.dtype == ft.dtype
                    assert real_n4[0] is not x0 and real_n4[1] is not x0

        # 2. `gdn2_nvfp4` PyTorch fallback (`D=64 != 128` triggers fallback EVEN on CUDA!) at `M = 80` (`M % 64 != 0`!) & `M = 0`
        for B_g, R_g in ((2, 8), (0, 8)):
            T_g, H_g, N_g, D_g = 2, 4, 16, 64
            L_g = R_g + T_g * N_g
            om = torch.randn(B_g, T_g, H_g, N_g, D_g, device=dev, dtype=torch.bfloat16)
            va = torch.randn(B_g, L_g, H_g, D_g, device=dev, dtype=torch.bfloat16)
            op = torch.randn(B_g, R_g, H_g, D_g, device=dev, dtype=torch.bfloat16)
            ow = torch.ones(D_g, device=dev, dtype=torch.float32)
            ds = torch.ones(H_g, device=dev, dtype=torch.float32)
            for nc in (False, True):
                real_g4 = _wave7_gdn2_out_norm_skip_nvfp4_quant_v1(om, va, op, ow, ds, R_g, 1e-6, True, True, nc)
                with FakeTensorMode() as fm:
                    fake_g4 = _wave7_gdn2_out_norm_skip_nvfp4_quant_v1(
                        fm.from_tensor(om), fm.from_tensor(va), fm.from_tensor(op),
                        fm.from_tensor(ow), fm.from_tensor(ds), R_g, 1e-6, True, True, nc,
                    )
                for rt, ft in zip(real_g4, fake_g4):
                    assert tuple(rt.shape) == tuple(ft.shape) and rt.dtype == ft.dtype

                real_g8 = _wave7_gdn2_out_norm_skip_mxfp8_quant_v1(om, va, op, ow, ds, R_g, 1e-6, nc)
                with FakeTensorMode() as fm:
                    fake_g8 = _wave7_gdn2_out_norm_skip_mxfp8_quant_v1(
                        fm.from_tensor(om), fm.from_tensor(va), fm.from_tensor(op),
                        fm.from_tensor(ow), fm.from_tensor(ds), R_g, 1e-6, nc,
                    )
                for rt, ft in zip(real_g8, fake_g8):
                    assert tuple(rt.shape) == tuple(ft.shape) and rt.dtype == ft.dtype

        # 3. `hyena_nvfp4` & `hyena_mxfp8` fallback at `M = 80` (`M % 64 != 0`) & `M = 0`
        for B_h, N_h in ((2, 40), (0, 40)):
            C_h = 128
            h_in = torch.randn(B_h, C_h, N_h, device=dev, dtype=torch.bfloat16)
            v_in = torch.randn(B_h, N_h, C_h, device=dev, dtype=torch.bfloat16)
            sc = torch.ones(C_h, device=dev, dtype=torch.float32)
            ow = torch.ones(C_h, device=dev, dtype=torch.float32)
            for nc in (False, True):
                real_h4 = _wave7_hyena_outer_gate_nvfp4_quant_v1(h_in, h_in, v_in, sc, ow, 1e-6, True, True, True, nc)
                with FakeTensorMode() as fm:
                    fake_h4 = _wave7_hyena_outer_gate_nvfp4_quant_v1(
                        fm.from_tensor(h_in), fm.from_tensor(h_in), fm.from_tensor(v_in),
                        fm.from_tensor(sc), fm.from_tensor(ow), 1e-6, True, True, True, nc,
                    )
                for rt, ft in zip(real_h4, fake_h4):
                    assert tuple(rt.shape) == tuple(ft.shape) and rt.dtype == ft.dtype

                real_h8 = _wave7_hyena_outer_gate_mxfp8_quant_v1(h_in, h_in, v_in, sc, ow, 1e-6, True, nc)
                with FakeTensorMode() as fm:
                    fake_h8 = _wave7_hyena_outer_gate_mxfp8_quant_v1(
                        fm.from_tensor(h_in), fm.from_tensor(h_in), fm.from_tensor(v_in),
                        fm.from_tensor(sc), fm.from_tensor(ow), 1e-6, True, nc,
                    )
                for rt, ft in zip(real_h8, fake_h8):
                    assert tuple(rt.shape) == tuple(ft.shape) and rt.dtype == ft.dtype


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave7_bug369_fast_triton_launch_live_and_adversarial_keys() -> None:
    """Regression for `#369` #3 + `b3`/`sl1` `_int_spec_tag`: prove `_fast_triton_launch` ACTUALLY activates
    (`_has_triton_hooks() == False`), and stress-test `bhld` `L=1 -> L=17`, `rnbwd` mixed dtypes & unaligned
    pointers, `b3` `site_idx=1 -> 2` & `sr_seed=1 -> 16 -> 17`, and unaligned `amax_ring` rotation."""
    from gb300_speedup_lab.fp8_trunk import nvfp4_shared_qkv_crossblock as w7
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import _mark_ring_site_seeded

    dev = torch.device("cuda")
    assert w7._has_triton_hooks() is False, "Triton HookChain with empty calls must NOT disable _fast_triton_launch!"
    w7._TRITON_CK_CACHE.clear()

    # 1. `bhld`: call `B=128, L=1` first, then `B=16, L=17` and `B=16, L=16` (must NOT poison cache with `L==1` constexpr!)
    ring_bh = create_nvfp4_qkv_amax_ring(dev)
    ring_bh[:, :5] = 1073741824  # 2.0f
    _mark_ring_site_seeded(ring_bh, 6)
    a_l1 = torch.randn(128, 4, 1, 64, device=dev, dtype=torch.bfloat16)
    w7._exec_nvfp4_bhld_quant_delayed(a_l1, ring_bh, 6, 1.5, True, True, True, False)
    a_l17 = torch.randn(16, 4, 17, 64, device=dev, dtype=torch.bfloat16)
    qr17, sr17, qc17, sc17, sg17 = w7._exec_nvfp4_bhld_quant_delayed(a_l17, ring_bh, 6, 1.5, True, True, True, False)
    assert qr17.shape == (320, 128) and qc17.shape == (256, 160) and torch.isfinite(sg17).all()
    a_l16 = torch.randn(16, 4, 16, 64, device=dev, dtype=torch.bfloat16)
    w7._exec_nvfp4_bhld_quant_delayed(a_l16, ring_bh, 6, 1.5, True, True, True, False)
    assert any(k[0] == "bhld" for k in w7._TRITON_CK_CACHE), "Expected _fast_triton_launch cache hit for bhld!"

    # 2. `rnbwd`: mixed `dy2` dtype (bf16 -> fp32) AND unaligned pointer slice (2-byte offset!)
    N, D = 256, 256
    x = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    w = torch.ones(D, device=dev, dtype=torch.float32)
    rstd = torch.rsqrt(x.float().square().mean(dim=-1) + 1e-6)
    dy1 = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    dy2_bf = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
    dy2_fp = dy2_bf.float()
    dx_a, dw_a = w7._exec_rmsnorm_bwd_multi(x, w, dy1, dy2_bf, dy1, dy1, dy1, rstd, True, False, False, False)
    dx_b, dw_b = w7._exec_rmsnorm_bwd_multi(x, w, dy1, dy2_fp, dy1, dy1, dy1, rstd, True, False, False, False)
    assert any(k[0] == "rnbwd" for k in w7._TRITON_CK_CACHE), "Expected _fast_triton_launch cache hit for rnbwd!"
    assert (dx_a.float() - dx_b.float()).abs().max().item() < 1e-3
    assert (dw_a.float() - dw_b.float()).abs().max().item() < 1e-3

    # Unaligned 2-byte offset `dy2` slice (not 16B aligned -> must skip fast cache & still match!)
    buf = torch.randn(N * D + 1, device=dev, dtype=torch.bfloat16)
    dy2_unaligned = buf[1:].view(N, D)
    assert (dy2_unaligned.data_ptr() & 15) != 0
    dx_u, dw_u = w7._exec_rmsnorm_bwd_multi(x, w, dy1, dy2_unaligned, dy1, dy1, dy1, rstd, True, False, False, False)
    dx_c, dw_c = w7._exec_rmsnorm_bwd_multi(x, w, dy1, dy2_unaligned.clone(), dy1, dy1, dy1, rstd, True, False, False, False)
    assert (dx_u.float() - dx_c.float()).abs().max().item() == 0.0
    assert (dw_u.float() - dw_c.float()).abs().max().item() < 1e-5

    # 3. `b3` (`_int_spec_tag` regression): call `site_idx=1, sr_seed=1` THEN `site_idx=2, sr_seed=16` & `17`!
    ring_b3 = create_nvfp4_qkv_amax_ring(dev)
    ring_b3[:, :5] = 1073741824  # 2.0f
    ring_b3[:, 5] = 0
    g0 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    g1 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    g2 = torch.randn(256, 256, device=dev, dtype=torch.bfloat16)
    w7._exec_nvfp4_batched3_delayed(g0, g1, g2, ring_b3, 1, 2.5, 1, True, True, False, 1, True, True)
    assert int(ring_b3[1, 5].item()) > 0 and int(ring_b3[2, 5].item()) == 0
    w7._exec_nvfp4_batched3_delayed(g0, g1, g2, ring_b3, 2, 2.5, 1, True, True, False, 16, True, True)
    assert int(ring_b3[2, 5].item()) > 0, "b3 site_idx=1 constexpr poisoned site_idx=2 write!"
    w7._exec_nvfp4_batched3_delayed(g0, g1, g2, ring_b3, 3, 2.5, 1, True, True, False, 17, True, True)
    assert int(ring_b3[3, 5].item()) > 0, "b3 sr_seed=16/17 cache key mismatch!"
    assert any(k[0] == "b3" for k in w7._TRITON_CK_CACHE), "Expected _fast_triton_launch cache hit for b3!"

    # 4. `rot`: normal aligned hits cache; unaligned contiguous slice safely falls back without crash!
    w7._exec_rotate_amax_ring(ring_b3, need_bwd=True)
    assert any(k[0] == "rot" for k in w7._TRITON_CK_CACHE), "Expected _fast_triton_launch cache hit for rot!"
    raw_rot = torch.zeros((16 * 6 + 1,), device=dev, dtype=torch.int32)
    unaligned_rot = raw_rot[1:].view(16, 6)
    unaligned_rot[0] = torch.tensor([10, 20, 30, 40, 40, 50], device=dev, dtype=torch.int32)
    assert unaligned_rot.is_contiguous() and (unaligned_rot.data_ptr() & 15) != 0
    w7._exec_rotate_amax_ring(unaligned_rot, need_bwd=True)
    assert unaligned_rot[0, 0:4].tolist() == [50, 10, 20, 30]


def test_wave7_bug369_unpatch_restores_block7_mlp_skip_last_0() -> None:
    """Regression for `#369` #4: `unpatch_trunk_crossblock_l2_q1` completely restores `blocks[-1]` & `blocks[-1].mlp`
    (class, `_nvfp4_enabled`, attributes, and buffers) even when `nvfp4_skip_last_n=0` gated block[-1] MLP."""
    from second_opt.vos.models import VOSMLP

    m = _MiniTrunk(("H", "G", "A", "A"), D=256, D_ff=512, device="cpu")
    orig_blk_cls = [b.__class__ for b in m.blocks]
    orig_mlp_cls = [b.mlp.__class__ for b in m.blocks]
    assert orig_mlp_cls[-1] is VOSMLP
    assert getattr(m.blocks[-1].mlp, "_nvfp4_enabled", False) is False

    # Patch twice (idempotent) with `nvfp4_skip_last_n=0`
    info1 = patch_trunk_crossblock_l2_q1(m, mode="q1", nvfp4_skip_last_n=0, nvfp4_min_m=64)
    info2 = patch_trunk_crossblock_l2_q1(m, mode="q1", nvfp4_skip_last_n=0, nvfp4_min_m=64)
    assert info1["block7_mlp_gated"] == 1 and info2["block7_mlp_gated"] == 1
    assert getattr(m.blocks[-1].mlp, "_nvfp4_enabled", False) is True or m.blocks[-1].mlp.__class__ is not VOSMLP

    rest = unpatch_trunk_crossblock_l2_q1(m)
    assert rest["blocks_restored"] == 4 and rest["mlps_restored"] == 1
    for i, b in enumerate(m.blocks):
        assert b.__class__ is orig_blk_cls[i], f"block[{i}] class not restored: {b.__class__} vs {orig_blk_cls[i]}"
        assert b.mlp.__class__ is orig_mlp_cls[i], f"block[{i}].mlp class not restored: {b.mlp.__class__}"
        assert "_wave7_qkv_amax_ring" not in b._buffers
        assert "_nvfp4_amax_ring" not in b.mlp._buffers
        assert not hasattr(b, "_wave7_q1_qkv_allowed")
        assert not hasattr(b, "_wave7_pre_gate_blk_state")
        assert not hasattr(b.mlp, "_wave7_orig_mlp_state")
        assert not hasattr(b.mlp, "_wave7_gated_native_nvfp4")
    assert getattr(m.blocks[-1].mlp, "_nvfp4_enabled", False) is False


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_wave7_bug369_t1_vis_proj_ddp_anchor_and_mid_vis_gate_parity() -> None:
    """Regression for `#369` #5:
    (a) `T==1, pin_t0_vis=True` on Wave 7A stock GDN2 produces non-None `vis_proj.{weight,bias}.grad` (DDP-safe);
    (b) `mid_vis_gate` is delivered to `_gdn2_accepts_vis=True` G blocks even with `registers is not None`
        both via `run_crossblock_trunk_sequence` and `forward_5d_pending(..., defer_output_residual=True)`."""
    import copy

    torch.manual_seed(369)
    dev = torch.device("cuda")
    D = 256

    # (a) T==1 vis_proj DDP anchor on stock GDN2 under Wave 7A (FP8Linear wq/wk/wv/wo + head_dim=128!)
    g_ref = _MiniTrunk(("G", "G", "G"), D=D, D_ff=512, device="cuda")
    g_w7 = copy.deepcopy(g_ref)
    patch_trunk_crossblock_l2_q1(g_w7, mode="l2", nvfp4_min_m=16)

    x_t1 = torch.randn(2, 1, 8, 8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_t1 = torch.randn(2, 8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_t1 = run_crossblock_trunk_sequence(g_w7.blocks, x_t1, regs=r_t1)
    (out_t1["x"].float().mean() + out_t1["regs"].float().mean()).backward()
    for blk in g_w7.blocks:
        assert blk.mixer.vis_proj.weight.grad is not None, "T==1 pin_t0_vis must keep vis_proj.weight in DDP graph!"
        assert blk.mixer.vis_proj.bias.grad is not None, "T==1 pin_t0_vis must keep vis_proj.bias in DDP graph!"
        assert blk.mixer.vis_proj.weight.grad.abs().max().item() == 0.0

    # (b) `mid_vis_gate` delivery with `registers is not None`
    seen_vis: list[torch.Tensor] = []

    class _VisSpyGDN2(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor, *, grid_thw=None, n_prefix_tokens: int = 0, vis_gate=None, **kw):
            if vis_gate is not None:
                seen_vis.append(vis_gate)
            return self.inner(x, grid_thw=grid_thw, n_prefix_tokens=n_prefix_tokens)

    class _MidSpy(nn.Module):
        def __init__(self, conf_tensor: torch.Tensor) -> None:
            super().__init__()
            self.conf_tensor = conf_tensor

        def forward(self, x, prompt_mask=None, occ_stats_in=None, return_corr_aux=False):
            return {
                "delta_x": torch.zeros_like(x),
                "u_flow": None,
                "occ_stats": None,
                "mid_mask_logits": None,
                "log_g": None,
                "conf": self.conf_tensor,
                "corr_aux": None,
            }

    g_vis = copy.deepcopy(g_ref)
    patch_trunk_crossblock_l2_q1(g_vis, mode="l2", nvfp4_min_m=16)
    g_vis.blocks[1].mixer = _VisSpyGDN2(g_vis.blocks[1].mixer)
    g_vis.blocks[1]._gdn2_accepts_vis = True

    vg = torch.full((2, 2), 0.75, device=dev, dtype=torch.float32)
    x_v = torch.randn(2, 2, 8, 8, D, device=dev, dtype=torch.bfloat16)
    r_v = torch.randn(2, 8, D, device=dev, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_v = run_crossblock_trunk_sequence(
            g_vis.blocks, x_v, regs=r_v, mid_requery_idx=0, mid_corr_block=_MidSpy(vg)
        )
    assert len(seen_vis) == 1 and seen_vis[0] is vg, f"mid_vis_gate was NOT delivered! seen={len(seen_vis)}"
    assert out_v["x"].shape == x_v.shape and out_v["regs"].shape == r_v.shape

    # Also verify direct `forward_5d_pending(..., registers=r_v, vis_gate=vg, defer_output_residual=True)`!
    seen_vis.clear()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        (xb, xd), reg_o = g_vis.blocks[1].forward_5d_pending(
            x_v, None, registers=r_v, vis_gate=vg, defer_output_residual=True
        )
    assert len(seen_vis) == 1 and seen_vis[0] is vg
    assert xb.shape == x_v.shape and xd.shape == x_v.shape and reg_o.shape == r_v.shape


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_eda7b58_kind_y_prompt_mask_and_parity_all_three_block_subclasses() -> None:
    """Regression for `#397` Step 1 + `#398` (`eda7b58` `VOSHybridBlock(kind='Y')` + `prompt_mask`):
    Verifies all 3 `fp8_trunk` block subclasses (`FusedRMSNormMXFP8HybridBlock`, `FusedAsymKVHybridBlock`,
    and `_Wave7BlockMixin` in `L2` & `Q1` modes) + `run_crossblock_trunk_sequence` handle `kind='Y'`
    with genuine `prompt_mask` forwarding, exact fwd+bwd parity, BF16 cooldown fallback, and clean unpatch."""
    import copy
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
        patch_asymkv_fused_mxfp8,
        unpatch_asymkv_fused_mxfp8,
    )
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
        patch_trunk_fused_rmsnorm_mxfp8,
        unpatch_trunk_fused_rmsnorm_mxfp8,
    )
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8, set_fp8_enabled
    from second_opt.vos.models import RMSNorm, VOSHybridBlock

    torch.manual_seed(397)
    dev = torch.device("cuda")
    D, D_ff = 256, 512
    B, T, H, W, R = 2, 2, 8, 8, 4

    class _MiniHYAA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([
                VOSHybridBlock(
                    d_model=D,
                    d_ff=D_ff,
                    kind=k,
                    head_dim=64,
                    yaad_heads=2,
                    yaad_ns_steps=3,
                    mlp_type="relu2",
                    l_cache=(T, H, W),
                    spatial_temporal_mode="2d_plus_1d_bidir",
                    kernel_groups=8,
                    short_conv_mode="separable",
                    use_3d_rope=True,
                    temporal_rope=False,
                    rope_mode="2d_spatial",
                    asym_kv_pool=(k == "A"),
                    asym_kv_min_hw=8,
                )
                for k in ("H", "Y", "A", "A")
            ])
            self.norm_f = RMSNorm(D)

    base = _MiniHYAA().to(dev)
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_dim=64, min_in_features=64, min_m=1, fp8_eval=False)
    for blk in base.blocks:
        for role in ("wq", "wk", "wv", "wo"):
            if hasattr(blk.mixer, role) and getattr(blk.mixer, role) is not None:
                setattr(blk.mixer, role, FP8Linear.from_linear(getattr(blk.mixer, role), fp8_cfg))
        blk.mlp.w1 = FP8Linear.from_linear(blk.mlp.w1, fp8_cfg)
        blk.mlp.w2 = FP8Linear.from_linear(blk.mlp.w2, fp8_cfg)

    x0 = torch.randn(B, T, H, W, D, device=dev, dtype=torch.bfloat16)
    regs0 = torch.randn(B, R, D, device=dev, dtype=torch.bfloat16)
    pm_a = torch.zeros(B, 1, H, W, device=dev, dtype=torch.float32)
    pm_a[:, :, :4, :4] = 1.0
    pm_b = torch.zeros(B, 1, H, W, device=dev, dtype=torch.float32)
    pm_b[:, :, 4:, 4:] = 1.0

    # 1. Unpatched reference forward_flat_registers + 5D forward on `kind="Y"` block
    y_blk_ref = base.blocks[1]
    assert y_blk_ref.kind == "Y"
    x_cat0 = torch.cat([regs0, x0.reshape(B, T * H * W, D)], dim=1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_flat_a = y_blk_ref.forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm_a
        )
        ref_flat_b = y_blk_ref.forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm_b
        )
        ref_5d_a = y_blk_ref(x0, prompt_mask=pm_a)
    # Confirm prompt_mask genuinely modulates `Y` block output in reference!
    ref_pm_diff = (ref_flat_a.float() - ref_flat_b.float()).abs().max().item()
    assert ref_pm_diff > 1e-4, f"Expected prompt_mask to affect kind='Y' output, got diff={ref_pm_diff}"

    # 2. `FusedRMSNormMXFP8HybridBlock` (`patch_trunk_fused_rmsnorm_mxfp8`): flat + 5D + registers + cooldown
    m_k3 = copy.deepcopy(base)
    patch_trunk_fused_rmsnorm_mxfp8(m_k3)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        k3_flat_a = m_k3.blocks[1].forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm_a
        )
        k3_flat_b = m_k3.blocks[1].forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm_b
        )
        k3_5d_a = m_k3.blocks[1](x0, prompt_mask=pm_a)
        k3_reg_x, k3_reg_r = m_k3.blocks[1](x0, prompt_mask=pm_a, registers=regs0)
    assert _cos(k3_flat_a, ref_flat_a) > 0.999
    assert _cos(k3_flat_b, ref_flat_b) > 0.999
    assert _cos(k3_flat_a - k3_flat_b, ref_flat_a - ref_flat_b) > 0.95
    assert _cos(k3_5d_a, ref_5d_a) > 0.999
    assert _cos(k3_reg_x, ref_flat_a[:, R:].view(B, T, H, W, D)) > 0.999
    assert _cos(k3_reg_r, ref_flat_a[:, :R]) > 0.999
    # Verify BF16 cooldown path on `FusedRMSNormMXFP8HybridBlock(kind='Y')`
    set_fp8_enabled(m_k3, False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        k3_cd = m_k3.blocks[1].forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm_a
        )
    assert torch.isfinite(k3_cd).all() and _cos(k3_cd, ref_flat_a) > 0.995
    set_fp8_enabled(m_k3, True)

    # 3. `FusedAsymKVHybridBlock` (`patch_asymkv_fused_mxfp8`): `forward_flat_registers(..., prompt_mask=...)`
    patch_asymkv_fused_mxfp8(m_k3, min_hw=8, convert_plain_fa3d=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        # Calls with `prompt_mask` on BOTH `A` (FusedAsymKVHybridBlock) and `Y` (FusedRMSNormMXFP8HybridBlock)!
        akv_a = m_k3.blocks[2].forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=None
        )
        akv_y = m_k3.blocks[1].forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm_a
        )
    assert torch.isfinite(akv_a).all() and _cos(akv_y, ref_flat_a) > 0.999
    unpatch_asymkv_fused_mxfp8(m_k3)
    unpatch_trunk_fused_rmsnorm_mxfp8(m_k3)

    # 4. Full sequential unpatched trunk vs Wave 7A `L2` & `Q1` (`run_crossblock_trunk_sequence`) fwd + bwd!
    def _run_unpatched_seq(m: nn.Module, xi: torch.Tensor, ri: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
        x_cur, r_cur = xi, ri
        for b in m.blocks:
            x_cur, r_cur = b(x_cur, prompt_mask=pm, registers=r_cur)
        return m.norm_f(x_cur)

    m_ref = copy.deepcopy(base)
    xr = x0.clone().requires_grad_(True)
    rr = regs0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = _run_unpatched_seq(m_ref, xr, rr, pm_a)
    go = torch.randn_like(yr)
    yr.backward(go)

    # Wave 7A `L2` (pure lossless MXFP8 + cross-block deferred residuals across H -> Y -> A -> A!)
    m_l2 = copy.deepcopy(base)
    patch_trunk_crossblock_l2_q1(m_l2, mode="l2", nvfp4_min_m=16)
    xl2 = x0.clone().requires_grad_(True)
    rl2 = regs0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_l2 = run_crossblock_trunk_sequence(
            m_l2.blocks, xl2, regs=rl2, prompt_mask=pm_a, norm_f=m_l2.norm_f, tap_set={3}
        )
        yl2 = out_l2["taps"][0]
        # Verify prompt_mask modulation on Wave 7A `Y` block directly too!
        w7_y_a = m_l2.blocks[1].forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm_a
        )
        w7_y_b = m_l2.blocks[1].forward_flat_registers(
            x_cat0, grid_thw=(T, H, W), n_prefix_tokens=R, prompt_mask=pm_b
        )
        w7_y_5d = m_l2.blocks[1](x0, prompt_mask=pm_a)
    yl2.backward(go)
    assert _cos(yl2, yr) > 0.998, f"Wave7 L2 H-Y-A-A fwd cos={_cos(yl2, yr):.5f}"
    assert _cos(xl2.grad, xr.grad) > 0.995, f"Wave7 L2 H-Y-A-A dx cos={_cos(xl2.grad, xr.grad):.5f}"
    assert _cos(rl2.grad, rr.grad) > 0.995, f"Wave7 L2 H-Y-A-A dregs cos={_cos(rl2.grad, rr.grad):.5f}"
    assert _cos(m_l2.blocks[1].mixer.wq.weight.grad, m_ref.blocks[1].mixer.wq.weight.grad) > 0.995
    assert _cos(m_l2.blocks[1].mixer.wo.weight.grad, m_ref.blocks[1].mixer.wo.weight.grad) > 0.995
    assert _cos(w7_y_a - w7_y_b, ref_flat_a - ref_flat_b) > 0.95
    assert _cos(w7_y_5d, ref_5d_a) > 0.999

    # Wave 7A `Q1` (NVFP4 Shared-QKV on interior `kind='Y'` block + `A` block!) + clean unpatch
    m_q1 = copy.deepcopy(base)
    info_q1 = patch_trunk_crossblock_l2_q1(m_q1, mode="q1", nvfp4_min_m=16)
    assert info_q1["blocks_patched"] == 4 and info_q1["q1_nvfp4_blocks"] == 2
    xq1 = x0.clone().requires_grad_(True)
    rq1 = regs0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_q1 = run_crossblock_trunk_sequence(
            m_q1.blocks, xq1, regs=rq1, prompt_mask=pm_a, norm_f=m_q1.norm_f, tap_set={3}
        )
        yq1 = out_q1["taps"][0]
    yq1.backward(go)
    assert torch.isfinite(yq1).all() and _cos(yq1, yr) > 0.96
    assert torch.isfinite(xq1.grad).all() and torch.isfinite(rq1.grad).all()
    for name, p in m_q1.blocks[1].named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on Y block param {name}"
    rest = unpatch_trunk_crossblock_l2_q1(m_q1)
    assert rest["blocks_restored"] == 4


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_eda7b58_native_corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8_full_model() -> None:
    """End-to-end regression on native `eda7b58` `corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8`
    (`8` blocks `H-Y-A-A-H-Y-A-A`, `d_model=2048`, `asym_kv_pool=True`, `CorrHyena4DV3._run_flat_register_block`
    passing `prompt_mask=...` unconditionally!): verifies `patch_trunk_fused_rmsnorm_mxfp8`,
    `patch_trunk_crossblock_l2_q1(mode='l2' and 'q1')`, BF16 cooldown, and clean `unpatch`."""
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
        patch_trunk_fused_rmsnorm_mxfp8,
        unpatch_trunk_fused_rmsnorm_mxfp8,
    )
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8, set_fp8_enabled
    from second_opt.vos.models import build_vos_model

    torch.manual_seed(2048)
    dev = torch.device("cuda")
    model = build_vos_model("corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8").to(dev)
    convert_vos_trunk_to_fp8(
        model,
        FP8Config(enabled=True, recipe="mxfp8", min_dim=256, min_m=128, fp8_eval=False),
    )
    orig_sd_keys = set(model.state_dict().keys())

    # Test both `256x256` (`16x16 < asym_kv_min_hw=24` dense path) AND `384x384` (`24x24 >= 24` AsymKV path)!
    frames_256 = torch.randn(1, 2, 3, 256, 256, device=dev, dtype=torch.bfloat16)
    pm_256 = torch.zeros(1, 1, 256, 256, device=dev, dtype=torch.float32)
    pm_256[:, :, 64:192, 64:192] = 1.0

    frames_384 = torch.randn(1, 2, 3, 384, 384, device=dev, dtype=torch.bfloat16)
    pm_384 = torch.zeros(1, 1, 384, 384, device=dev, dtype=torch.float32)
    pm_384[:, :, 96:288, 96:288] = 1.0

    # 1. Native unpatched reference
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_256 = model(frames_256, pm_256)["mask_logits"]
        ref_384 = model(frames_384, pm_384)["mask_logits"]
    assert torch.isfinite(ref_256).all() and torch.isfinite(ref_384).all()

    # 2. `patch_trunk_fused_rmsnorm_mxfp8` (both 256² and 384² AsymKV + backward!)
    patch_trunk_fused_rmsnorm_mxfp8(model)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        k3_256 = model(frames_256, pm_256)["mask_logits"]
        k3_384 = model(frames_384, pm_384)["mask_logits"]
    assert _cos(k3_256, ref_256) > 0.995, f"corryaad K3 256^2 cos={_cos(k3_256, ref_256):.5f}"
    assert _cos(k3_384, ref_384) > 0.995, f"corryaad K3 384^2 AsymKV cos={_cos(k3_384, ref_384):.5f}"
    k3_384.float().mean().backward()
    assert model.blocks[1].mixer.wq.weight.grad is not None and torch.isfinite(model.blocks[1].mixer.wq.weight.grad).all()
    assert model.blocks[5].mixer.wq.weight.grad is not None and torch.isfinite(model.blocks[5].mixer.wq.weight.grad).all()
    model.zero_grad(set_to_none=True)
    unpatch_trunk_fused_rmsnorm_mxfp8(model)

    # 3. `patch_trunk_crossblock_l2_q1(mode="l2")` + `mode="q1"` (fires Q1 NVFP4 on blocks[1..6] incl. Y blocks 1 & 5!)
    for mode in ("l2", "q1"):
        info = patch_trunk_crossblock_l2_q1(model, mode=mode, nvfp4_min_m=512)
        assert info["blocks_patched"] == 8
        assert info["q1_nvfp4_blocks"] == (6 if mode == "q1" else 0)
        assert info["yaad_wo_patched"] == (2 if mode == "q1" else 0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_256 = model(frames_256, pm_256)["mask_logits"]
            out_384 = model(frames_384, pm_384)["mask_logits"]
        tol_cos = 0.995 if mode == "l2" else 0.92
        assert torch.isfinite(out_256).all() and _cos(out_256, ref_256) > tol_cos
        assert torch.isfinite(out_384).all() and _cos(out_384, ref_384) > tol_cos
        out_384.float().mean().backward()
        assert model.blocks[1].mixer.wq.weight.grad is not None and torch.isfinite(model.blocks[1].mixer.wq.weight.grad).all()
        assert model.blocks[5].mixer.wq.weight.grad is not None and torch.isfinite(model.blocks[5].mixer.wq.weight.grad).all()
        model.zero_grad(set_to_none=True)

        # Verify Step-90% BF16 cooldown inside `q1` mode!
        if mode == "q1":
            set_wave7_nvfp4_qkv_enabled(model, False)
            set_fp8_enabled(model, False)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_cd = model(frames_384, pm_384)["mask_logits"]
            assert torch.isfinite(out_cd).all() and _cos(out_cd, ref_384) > 0.99
            set_fp8_enabled(model, True)
            set_wave7_nvfp4_qkv_enabled(model, True)

        rest = unpatch_trunk_crossblock_l2_q1(model)
        assert rest["blocks_restored"] == 8
        assert set(model.state_dict().keys()) == orig_sd_keys
        for blk in model.blocks:
            assert "_wave7_qkv_amax_ring" not in blk._buffers
            assert not hasattr(blk.mixer, "_wave7_yaad_wo_patched")
            assert not hasattr(blk.mixer.wo, "_wave7_wo_hooked")


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
def test_gen8b_s14_walnut_dropin_hardening_p0_p1() -> None:
    """Regression for `walnut` `gen8b_s14_q1_dropin_plan.md` `[P0-1, P0-4, P1-1, P1-2, P1-3]`:
    1. `[P1-1]` `torch.no_grad()` leaves EVERY slot `[:, 0:6]` of BOTH Wave 6A MLP & Wave 7A QKV/O
       `amax_ring` tensors bit-exact unchanged (zero `next_amax` slot-5 mutation!).
    2. `[P0-1]` `YaadETTTMemoryBlock` `wo` gets Q1 NVFP4 (`yaad_wo_patched == 1` on mini H-Y-A-A) + clean unpatch.
    3. `[P0-4]` `reset_all_nvfp4_amax_rings` & `set_all_nvfp4_enabled` reset/toggle BOTH MLP & QKV+O atomically.
    4. `[P1-2]` `nvfp4_fused_relu2._nvfp4_scaled_mm_fast` matches `_nvfp4_scaled_mm` bit-exactly (`BF16` & `FP32`).
    5. `[P1-3]` `_ENABLE_FAST_TRITON_LAUNCH=False` safely falls back without populating `_TRITON_CK_CACHE`."""
    from gb300_speedup_lab.fp8_trunk import nvfp4_fused_relu2 as w6_mod
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
        create_nvfp4_amax_ring,
        fused_add_rmsnorm_nvfp4_relu2_mlp_wave6,
        nvfp4_relu2_mlp_wave6,
        patch_nvfp4_fused_relu2_wave6,
    )
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4
    from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
        reset_all_nvfp4_amax_rings,
        set_all_nvfp4_enabled,
    )
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import RMSNorm, VOSHybridBlock

    torch.manual_seed(888)
    dev = torch.device("cuda")
    B, L, D = 2, 128, 256
    x = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    r = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16)
    nw = torch.ones(D, device=dev, dtype=torch.float32)
    wq = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    wk = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    wv = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    wo = torch.randn(D, D, device=dev, dtype=torch.float32) * 0.04
    w1 = torch.randn(D * 2, D, device=dev, dtype=torch.float32) * 0.04
    w2 = torch.randn(D, D * 2, device=dev, dtype=torch.float32) * 0.04

    # 1. [P1-1] Bit-exact ZERO mutation of BOTH Wave 7A & Wave 6A `amax_ring[:, 0:6]` under `torch.no_grad()`!
    ring7 = create_nvfp4_qkv_amax_ring(dev)
    # Seed non-zero sentinel pattern across ALL 6 slots [0..5]
    ring7.copy_(torch.arange(1, ring7.numel() + 1, device=dev, dtype=torch.int32).view_as(ring7) + 1065353216)
    ring7_snap = ring7.clone()
    ring6 = create_nvfp4_amax_ring(dev)
    ring6.copy_(torch.arange(1, ring6.numel() + 1, device=dev, dtype=torch.int32).view_as(ring6) + 1065353216)
    ring6_snap = ring6.clone()

    # Use inputs with requires_grad=True inside torch.no_grad() to test exact eval/probe scenario!
    xg = x.clone().requires_grad_(True)
    rg = r.clone().requires_grad_(True)
    nwg = nw.clone().requires_grad_(True)
    wqg, wkg, wvg, wog = (t.clone().requires_grad_(True) for t in (wq, wk, wv, wo))
    w1g, w2g = w1.clone().requires_grad_(True), w2.clone().requires_grad_(True)
    a_bhld = torch.randn(B, 4, L, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_asym = torch.randn(2, 4 + 2 * 8 * 8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_asym = torch.randn_like(x_asym, requires_grad=True)

    with torch.no_grad():
        fused_add_rmsnorm_shared_qkv_nvfp4(xg, rg, nwg, wqg, wkg, wvg, amax_ring=ring7, use_delayed_amax=True)
        fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8(
            x_asym, r_asym, nwg, wqg, wkg, wvg, thw=(2, 8, 8), n_prefix_tokens=4, stride=2,
            amax_ring=ring7, use_delayed_amax=True,
        )
        fused_bhld_out_proj_nvfp4(a_bhld, wog, amax_ring=ring7, rotate_ring=True, use_delayed_amax=True)
        nvfp4_linear_wave7(xg, wog, amax_ring=ring7, rotate_ring=True, use_delayed_amax=True)
        fused_add_rmsnorm_nvfp4_relu2_mlp_wave6(xg, rg, nwg, w1g, w2g, amax_ring=ring6, use_delayed_amax=True)
        nvfp4_relu2_mlp_wave6(xg, w1g, w2g, amax_ring=ring6, use_delayed_amax=True)

    assert torch.equal(ring7, ring7_snap), f"[P1-1] Wave 7A ring mutated under no_grad(): diff={(ring7 != ring7_snap).nonzero().tolist()}"
    assert torch.equal(ring6, ring6_snap), f"[P1-1] Wave 6A ring mutated under no_grad(): diff={(ring6 != ring6_snap).nonzero().tolist()}"

    # 2. [P0-1] & [P0-4]: Yaad `wo` Q1 NVFP4 + unified `reset_all_nvfp4_amax_rings` & `set_all_nvfp4_enabled`!
    class _MiniHYAA2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([
                VOSHybridBlock(
                    d_model=D, d_ff=D * 2, kind=k, head_dim=64, yaad_heads=2, yaad_ns_steps=3,
                    mlp_type="relu2", l_cache=(2, 8, 8), spatial_temporal_mode="2d_plus_1d_bidir",
                    kernel_groups=8, short_conv_mode="separable", use_3d_rope=True, temporal_rope=False,
                    rope_mode="2d_spatial", asym_kv_pool=(k == "A"), asym_kv_min_hw=8,
                )
                for k in ("H", "Y", "A", "A")
            ])
            self.norm_f = RMSNorm(D)

    m = _MiniHYAA2().to(dev)
    fp8_cfg2 = FP8Config(enabled=True, recipe="mxfp8", min_dim=64, min_in_features=64, min_m=1, fp8_eval=False)
    for blk in m.blocks:
        for role in ("wq", "wk", "wv", "wo"):
            if hasattr(blk.mixer, role) and getattr(blk.mixer, role) is not None:
                setattr(blk.mixer, role, FP8Linear.from_linear(getattr(blk.mixer, role), fp8_cfg2))
        blk.mlp.w1 = FP8Linear.from_linear(blk.mlp.w1, fp8_cfg2)
        blk.mlp.w2 = FP8Linear.from_linear(blk.mlp.w2, fp8_cfg2)
    patch_vos_mlp_nvfp4(m, skip_last_n_blocks=1, min_m=16, min_dim=64)
    patch_nvfp4_fused_relu2_wave6(m, use_delayed_amax=True, fuse_norm2=True)
    info_q1 = patch_trunk_crossblock_l2_q1(m, mode="q1", nvfp4_skip_last_n=1, nvfp4_min_m=16)
    assert info_q1["yaad_wo_patched"] == 1
    assert getattr(m.blocks[1].mixer, "_wave7_yaad_wo_patched", False) is True
    assert getattr(m.blocks[1].mixer.wo, "_wave7_wo_hooked", False) is True

    # Run 2 fwd+bwd steps (Step 0 seeds slots 0..4; Step 1 populates delayed slot 5!) through Y block (incl. Yaad Q1 wo!)
    x5 = torch.randn(2, 2, 8, 8, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r5 = torch.randn(2, 4, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    pm = torch.zeros(2, 1, 8, 8, device=dev, dtype=torch.float32)
    pm[:, :, :4, :4] = 1.0
    for step_i in range(2):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_m = run_crossblock_trunk_sequence(m.blocks, x5, regs=r5, prompt_mask=pm, norm_f=m.norm_f, tap_set={3})
        out_m["taps"][0].float().mean().backward()
        if step_i == 0:
            assert m.blocks[1]._wave7_qkv_amax_ring[w7_mod.QKV_SITE_WO, 4].item() > 0, "Step-0 Yaad Q1 wo did not seed QKV_SITE_WO!"
    assert m.blocks[1].mixer.wo.weight.grad is not None and torch.isfinite(m.blocks[1].mixer.wo.weight.grad).all()
    assert m.blocks[1]._wave7_qkv_amax_ring[w7_mod.QKV_SITE_WO, 5].item() > 0, "Step-1 Yaad Q1 wo did not populate delayed QKV_SITE_WO!"

    # Unified [P0-4] reset & toggle across ALL MLP (3) + QKV+O (2) rings — incl. `OptimizedModule` (`#426`)!
    res_rst = reset_all_nvfp4_amax_rings(m)
    assert res_rst["mlp_rings_reset"] == 3 and res_rst["qkv_rings_reset"] == 2
    assert m.blocks[1]._wave7_qkv_amax_ring.abs().sum().item() == 0
    assert m.blocks[1].mlp._nvfp4_wave6_amax_ring.abs().sum().item() == 0

    tog_off = set_all_nvfp4_enabled(m, False)
    assert tog_off["mlp_toggled"] == 3 and tog_off["qkv_toggled"] == 2
    assert m.blocks[1].nvfp4_qkv_active is False and m.blocks[1].mlp.nvfp4_active is False
    tog_on = set_all_nvfp4_enabled(m, True)
    assert tog_on["mlp_toggled"] == 3 and tog_on["qkv_toggled"] == 2
    assert m.blocks[1].nvfp4_qkv_active is True and m.blocks[1].mlp.nvfp4_active is True

    # Regression `#426`: regional `torch.compile(block)` & whole-model `torch.compile(m)` must NOT double-count!
    orig_blk1 = m.blocks[1]
    m.blocks[1] = torch.compile(orig_blk1)
    m_wrapped = torch.compile(m)
    try:
        assert reset_all_nvfp4_amax_rings(m_wrapped) == {"mlp_rings_reset": 3, "qkv_rings_reset": 2, "total": 5}
        assert set_all_nvfp4_enabled(m_wrapped, False) == {"mlp_toggled": 3, "qkv_toggled": 2, "total": 5}
        assert set_all_nvfp4_enabled(m_wrapped, True) == {"mlp_toggled": 3, "qkv_toggled": 2, "total": 5}
        assert w7_mod.reset_wave7_amax_rings(m_wrapped) == 2
        assert w7_mod.set_wave7_nvfp4_qkv_enabled(m_wrapped, True) == 2
        assert w6_mod.reset_nvfp4_amax_rings(m_wrapped) == 3
    finally:
        m.blocks[1] = orig_blk1

    # Regression `#427`: `_can_use_q1_nvfp4_block` auto-respects native `mlp._nvfp4_active=False`!
    assert w7_mod._can_use_q1_nvfp4_block(m.blocks[1], x, 128, require_qkv=False) is True
    m.blocks[1].mlp._nvfp4_enabled = True
    m.blocks[1].mlp._nvfp4_active = False
    try:
        assert w7_mod._can_use_q1_nvfp4_block(m.blocks[1], x, 128, require_qkv=False) is False
    finally:
        delattr(m.blocks[1].mlp, "_nvfp4_active")
        delattr(m.blocks[1].mlp, "_nvfp4_enabled")

    rest = unpatch_trunk_crossblock_l2_q1(m)
    assert rest["blocks_restored"] == 4
    assert not hasattr(m.blocks[1].mixer, "_wave7_yaad_wo_patched")
    assert not hasattr(m.blocks[1].mixer.wo, "_wave7_wo_hooked")

    # 3. [P1-3] `_ENABLE_FAST_TRITON_LAUNCH=False` fallback works cleanly without caching!
    prev_flag = w7_mod._ENABLE_FAST_TRITON_LAUNCH
    w7_mod._TRITON_CK_CACHE.clear()
    try:
        w7_mod._ENABLE_FAST_TRITON_LAUNCH = False
        xs_fb, _, q_fb, k_fb, v_fb = fused_add_rmsnorm_shared_qkv_nvfp4(
            x.clone().requires_grad_(True), r.clone().requires_grad_(True),
            nw.clone().requires_grad_(True), wq.clone().requires_grad_(True),
            wk.clone().requires_grad_(True), wv.clone().requires_grad_(True),
            amax_ring=create_nvfp4_qkv_amax_ring(dev), use_delayed_amax=True,
        )
        assert torch.isfinite(q_fb).all() and len(w7_mod._TRITON_CK_CACHE) == 0
    finally:
        w7_mod._ENABLE_FAST_TRITON_LAUNCH = prev_flag

    # 4. [P1-2] Verify `nvfp4_fused_relu2._nvfp4_scaled_mm_fast` bit-exact parity with `_nvfp4_scaled_mm`!
    a_r, sa_r, _, _, sa_g = w6_mod._nvfp4_single_load_dual_v1(x.reshape(B * L, D), x.new_empty((0,)), 0, True, False, 0, True, False)
    w_r, sw_r, _, _, sw_g = w6_mod._nvfp4_single_load_dual_v1(w1, x.new_empty((0,)), 0, True, False, 0, True, False)
    for out_dt in (torch.bfloat16, torch.float32):
        y_fast = w6_mod._nvfp4_scaled_mm_fast(a_r, sa_r, sa_g, w_r.t(), sw_r, sw_g, output_dtype=out_dt)
        y_ref = w6_mod._nvfp4_scaled_mm(a_r, sa_r, sa_g, w_r.t(), sw_r, sw_g, output_dtype=out_dt)
        assert torch.equal(y_fast, y_ref), f"_nvfp4_scaled_mm_fast mismatch for {out_dt}"




# =============================================================================
# bb0530a drift (#1361): Gen10 GDN2 `_forward_from_qkv(..., occ_logit=...)` through the Wave-7 shim
# =============================================================================


def _enable_gdn2_occ_freeze(mixer: FrameChunkGatedDeltaNet2, scale: float = 1.5, bias: float = 0.25) -> None:
    dev = mixer.o_norm_w.device
    mixer.use_occ_freeze = True
    mixer.occ_freeze_scale = nn.Parameter(torch.tensor(scale, device=dev))
    mixer.occ_freeze_bias = nn.Parameter(torch.tensor(bias, device=dev))


def _run_gdn2_post_qkv(mixer, fn, x, q, k, v, *, B, L, thw, R, occ_kw):
    xs, qs, ks, vs = (t.clone().requires_grad_(True) for t in (x, q, k, v))
    with torch.amp.autocast(xs.device.type, dtype=torch.bfloat16, enabled=xs.is_cuda):
        y = fn(xs, qs, ks, vs, B=B, L=L, thw=thw, is_5d=False, n_prefix_tokens=R, **occ_kw)
    y.float().square().mean().backward()
    return y, (xs.grad, qs.grad, ks.grad, vs.grad)


def test_wave7_gdn2_post_qkv_accepts_gen10_signature_cpu() -> None:
    """#1361: the shim must take `occ_logit`/`occ_logit_mid` and forward them exactly (CPU delegate path)."""
    import inspect

    params = inspect.signature(w7_mod._wave7_gdn2_post_qkv).parameters
    for name in ("occ_logit", "occ_logit_mid", "frame_vis", "init_state", "return_state", "wo_fn"):
        assert name in params, name
    torch.manual_seed(1361)
    B, T, H_sp, W_sp, D_model, R = 1, 2, 4, 4, 256, 0
    L = R + T * H_sp * W_sp
    blk_ref = _make_hybrid_block("G", D=D_model, D_ff=512, head_dim=128, l_cache=(T, H_sp, W_sp), device="cpu")
    _enable_gdn2_occ_freeze(blk_ref.mixer)
    blk_l2 = copy.deepcopy(blk_ref)
    patch_trunk_crossblock_l2_q1(nn.ModuleList([blk_l2]), mode="l2", nvfp4_min_m=128)
    assert getattr(blk_l2.mixer, "_wave7_gdn2_wo_patched", False)
    da = blk_ref.mixer.d_attn
    x = torch.randn(B, L, D_model)
    q, k, v = (torch.randn(B, L, da) for _ in range(3))
    occ = torch.randn(B, T, 1)
    for occ_kw in ({"occ_logit": occ}, {"occ_logit_mid": occ}, {}):
        blk_ref.zero_grad(set_to_none=True)
        blk_l2.zero_grad(set_to_none=True)
        ref_fn = lambda *a, **kw: FrameChunkGatedDeltaNet2._forward_from_qkv(blk_ref.mixer, *a, **kw)  # noqa: E731
        yr, gr = _run_gdn2_post_qkv(blk_ref.mixer, ref_fn, x, q, k, v, B=B, L=L, thw=(T, H_sp, W_sp), R=R, occ_kw=occ_kw)
        yl, gl = _run_gdn2_post_qkv(
            blk_l2.mixer, blk_l2.mixer._forward_from_qkv, x, q, k, v, B=B, L=L, thw=(T, H_sp, W_sp), R=R, occ_kw=occ_kw,
        )
        assert torch.equal(yl, yr)
        for a, b in zip(gl, gr):
            assert torch.equal(a, b)
        for pn in ("occ_freeze_scale", "occ_freeze_bias"):
            g_l, g_r = getattr(blk_l2.mixer, pn).grad, getattr(blk_ref.mixer, pn).grad
            assert g_l is not None and g_r is not None and torch.equal(g_l, g_r)


@pytest.mark.skipif(not HAS_BLACKWELL, reason="Blackwell sm_100+ required")
@pytest.mark.parametrize("R", [0, 8])
def test_wave7_gdn2_fused_core_wo_applies_occ_freeze_gpu(R: int) -> None:
    """#1361: the fused Case-2 core (`out_norm_skip -> wo` MXFP8) applies upstream `_apply_occ_freeze` exactly."""
    torch.manual_seed(1362 + R)
    dev = torch.device("cuda")
    B, T, H_sp, W_sp, D_model = 2, 3, 16, 16, 256
    L = R + T * H_sp * W_sp
    blk_ref = _make_hybrid_block(
        "G", D=D_model, D_ff=512, head_dim=128, l_cache=(T, H_sp, W_sp), min_m=128, min_dim=128, device="cuda",
    )
    _enable_gdn2_occ_freeze(blk_ref.mixer)
    blk_l2 = copy.deepcopy(blk_ref)
    patch_trunk_crossblock_l2_q1(nn.ModuleList([blk_l2]), mode="l2", nvfp4_min_m=128)
    calls = [0]
    orig_apply = w7_mod._Wave7GDN2CoreWoFusedFn.apply

    def _count(*a, **kw):
        calls[0] += 1
        return orig_apply(*a, **kw)

    da = blk_ref.mixer.d_attn
    x = torch.randn(B, L, D_model, device=dev, dtype=torch.bfloat16)
    q, k, v = (torch.randn(B, L, da, device=dev, dtype=torch.bfloat16) for _ in range(3))
    occ = 3.0 * torch.randn(B, T, 1, device=dev)
    ys = {}
    w7_mod._Wave7GDN2CoreWoFusedFn.apply = _count  # type: ignore[method-assign]
    try:
        for tag, occ_kw in (("occ", {"occ_logit": occ}), ("mid", {"occ_logit_mid": occ}), ("none", {})):
            blk_ref.zero_grad(set_to_none=True)
            blk_l2.zero_grad(set_to_none=True)
            ref_fn = lambda *a, **kw: FrameChunkGatedDeltaNet2._forward_from_qkv(blk_ref.mixer, *a, **kw)  # noqa: E731
            yr, gr = _run_gdn2_post_qkv(blk_ref.mixer, ref_fn, x, q, k, v, B=B, L=L, thw=(T, H_sp, W_sp), R=R, occ_kw=occ_kw)
            n0 = calls[0]
            yl, gl = _run_gdn2_post_qkv(
                blk_l2.mixer, blk_l2.mixer._forward_from_qkv, x, q, k, v, B=B, L=L, thw=(T, H_sp, W_sp), R=R, occ_kw=occ_kw,
            )
            assert calls[0] == n0 + 1, "fused Case-2 core must stay on the fast path with occ kwargs"
            assert _cos(yl, yr) > 0.998, tag
            for a, b in zip(gl, gr):
                if not b.any():  # zero-init gate/salience projections give an exactly-zero dx on both sides
                    assert not a.any(), tag
                    continue
                assert _cos(a, b) > 0.995, tag
            for pn in ("occ_freeze_scale", "occ_freeze_bias"):
                g_l, g_r = getattr(blk_l2.mixer, pn).grad, getattr(blk_ref.mixer, pn).grad
                assert g_l is not None and g_r is not None, (tag, pn)  # DDP(static_graph) anchor
                if tag == "none":
                    assert float(g_l.abs()) == 0.0 and float(g_r.abs()) == 0.0
                else:
                    assert abs(float(g_l) - float(g_r)) <= 0.02 * abs(float(g_r)) + 1e-6, (tag, pn, float(g_l), float(g_r))
            ys[tag] = yl.detach()
    finally:
        w7_mod._Wave7GDN2CoreWoFusedFn.apply = orig_apply  # type: ignore[method-assign]
    assert torch.equal(ys["occ"], ys["mid"])
    assert _cos(ys["occ"], ys["none"]) < 0.9999, "occ_logit must change the output (not silently dropped)"


# =============================================================================
# #1385-1 / #1385-2: runner forwards Gen10 `occ_logit_mid`; deepcopy re-targets parent refs + `wo` hooks
# =============================================================================


def test_wave7_deepcopy_retargets_parent_ref_and_wo_hook_cpu() -> None:
    torch.manual_seed(1385)
    blk = _make_hybrid_block("G", D=256, D_ff=512, head_dim=128, l_cache=(1, 4, 4), device="cpu")
    patch_trunk_crossblock_l2_q1(nn.ModuleList([blk]), mode="l2", nvfp4_min_m=128)
    mixer = blk.mixer
    assert mixer._wave7_parent_blk_ref() is blk
    cp = copy.deepcopy(blk)
    assert cp.mixer._wave7_parent_blk_ref() is cp, "deepcopy must re-target the parent back-reference"
    if getattr(mixer.wo, "_wave7_wo_hooked", False):
        with torch.no_grad():
            cp.mixer.wo.weight.mul_(2.0)
        xin = torch.randn(3, mixer.wo.in_features)
        y_src = mixer.wo(xin)
        y_cp = cp.mixer.wo(xin)
        assert torch.allclose(y_cp, 2.0 * y_src, rtol=1e-5, atol=1e-5), "copied wo must use its OWN weights"
    import pickle

    assert pickle.loads(pickle.dumps(mixer._wave7_parent_blk_ref))() is None


def test_wave7_runner_forwards_mid_occ_logit_to_post_mid_gdn2_cpu() -> None:
    torch.manual_seed(1386)
    B, T, Hs, Ws, D = 1, 2, 4, 4, 256
    blocks = nn.ModuleList([
        _make_hybrid_block("H", D=D, D_ff=512, l_cache=(T, Hs, Ws), device="cpu"),
        _make_hybrid_block("G", D=D, D_ff=512, head_dim=128, l_cache=(T, Hs, Ws), device="cpu"),
    ])
    blocks[1]._gdn2_accepts_occ_freeze = True
    patch_trunk_crossblock_l2_q1(blocks, mode="l2", nvfp4_min_m=128)
    occ = torch.randn(B, T)
    seen: list[Any] = []
    g = blocks[1]
    for name in ("forward_5d_pending", "forward_flat_registers_pending", "forward"):
        orig = getattr(g, name)

        def _spy(*a, _orig=orig, **kw):
            seen.append(kw.get("occ_logit"))
            kw.pop("occ_logit", None) if kw.get("occ_logit") is not None else None
            return _orig(*a, **kw)

        setattr(g, name, _spy)

    class _Mid(nn.Module):
        def forward(self, x, prompt_mask, occ_stats_in=None, return_corr_aux=False):
            z = torch.zeros_like(x)
            return {
                "delta_x": z, "u_flow": None, "occ_stats": None, "mid_mask_logits": None, "log_g": None,
                "conf": None, "occ_logit_mid": occ, "salience_map": None,
            }

    x = torch.randn(B, T, Hs, Ws, D)
    run_crossblock_trunk_sequence(blocks, x, mid_requery_idx=0, mid_corr_block=_Mid())
    assert any(o is occ for o in seen), "post-mid G block must receive the mid-block occ_logit"


def test_wave7_patched_blocks_pickle_roundtrip_cpu() -> None:
    """#1506-P0-4: patched blocks (instance `_forward_from_qkv` / `wo.forward` patches) pickle + deepcopy cleanly,
    re-bind to the restored module, and unpatch restores the class methods."""
    import pickle

    torch.manual_seed(1510)
    for kind in ("G", "H", "A"):
        blk = _make_hybrid_block(kind, D=256, D_ff=512, head_dim=128, l_cache=(1, 4, 4), device="cpu")
        patch_trunk_crossblock_l2_q1(nn.ModuleList([blk]), mode="l2", nvfp4_min_m=128)
        rt = pickle.loads(pickle.dumps(blk))
        cp = copy.deepcopy(blk)
        for other in (rt, cp):
            for name in ("_forward_from_qkv", "_run_out_proj"):
                patched = other.mixer.__dict__.get(name)
                if patched is not None and hasattr(patched, "obj"):
                    assert patched.obj is other.mixer, (kind, name)
            wo = getattr(other.mixer, "wo", None)
            if wo is not None and getattr(wo, "_wave7_wo_hooked", False):
                assert wo.forward.obj is wo and wo._orig_wave7_wo_fwd.obj is wo
                xin = torch.randn(2, wo.in_features)
                assert torch.equal(wo(xin), blk.mixer.wo(xin))
        unpatch_trunk_crossblock_l2_q1(nn.ModuleList([rt]))
        for name in ("_forward_from_qkv", "_run_out_proj"):
            assert name not in rt.mixer.__dict__, (kind, name)
        if getattr(rt.mixer, "wo", None) is not None:
            assert "forward" not in rt.mixer.wo.__dict__


def test_wave7_runner_forwards_valid_objects_id_emb_and_delta_prefix_cpu() -> None:
    """#1506-P0-3: Gen10 mid conditioning (`valid_objects` / `id_emb_mid`) reaches the mid block and its
    `delta_prefix` is added to the register prefix (upstream models.py:20908/20931 mirror)."""
    torch.manual_seed(1511)
    B, T, Hs, Ws, D, R = 1, 2, 4, 4, 256, 8
    blocks = nn.ModuleList([
        _make_hybrid_block("H", D=D, D_ff=512, l_cache=(T, Hs, Ws), device="cpu"),
        _make_hybrid_block("H", D=D, D_ff=512, l_cache=(T, Hs, Ws), device="cpu"),
    ])
    seen: dict[str, Any] = {}
    dpref = torch.randn(B, 4, D)

    class _Mid(nn.Module):
        def forward(self, x, prompt_mask, occ_stats_in=None, return_corr_aux=False, **kw):
            seen.update(kw)
            return {
                "delta_x": torch.zeros_like(x), "u_flow": None, "occ_stats": None, "mid_mask_logits": None,
                "log_g": None, "conf": None, "delta_prefix": dpref,
            }

    regs = torch.randn(B, R, D)
    vo = torch.tensor([[1, 0, 0]])
    ide = torch.randn(B, 3, D)
    x = torch.randn(B, T, Hs, Ws, D)
    out_a = run_crossblock_trunk_sequence(
        blocks, x, regs=regs, mid_requery_idx=0, mid_corr_block=_Mid(), valid_objects=vo, id_emb_mid=ide,
    )
    assert seen.get("valid_objects") is vo and seen.get("id_emb_mid") is ide

    class _Mid0(_Mid):
        def forward(self, *a, **kw):
            o = super().forward(*a, **kw)
            o["delta_prefix"] = torch.zeros_like(dpref)
            return o

    out_b = run_crossblock_trunk_sequence(blocks, x, regs=regs, mid_requery_idx=0, mid_corr_block=_Mid0())
    ra, rb = out_a.get("regs"), out_b.get("regs")
    xa, xb = out_a.get("x_out"), out_b.get("x_out")
    if ra is not None and rb is not None:
        assert not torch.equal(ra, rb), "delta_prefix must change the register stream"
    else:
        assert not torch.equal(xa, xb), "delta_prefix must change the downstream tokens"
