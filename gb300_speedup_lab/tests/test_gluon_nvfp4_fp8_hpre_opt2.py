"""Comprehensive CPU + `FakeTensorMode` + Live GB300 (`sm_103`) + 50-Step Convergence Parity test suite for
`gb300_speedup_lab/fp8_trunk/gluon_nvfp4_fp8_hpre_opt2.py`:
- Forward `40.0 KiB` Single-Load Triton 3.9 `128x128` `ReLU^2` + `evict_first` FP8 `h_pos` + `Q64` NVFP4 (`167` regs, `0` spills).
- Backward `56.0 KiB` `3xSM` Gluon Dual-TMA FP8 `h_pos` + BF16 `da` -> `d(ReLU^2)` + `Q64 tcgen05_mma` (`122` regs, `0` spills).
- Exact `0x00` ReLU support mask (incl. `-0.0`, `+0.0`, `-Inf`, `+Inf`, `NaN`), `0.0%` FP8 clipping under orthogonal scale bound, `-50%` MLP activation VRAM.
- Composition on top of `79a303c` (`gluon_nvfp4_hyena_sm103`), lifecycle (`eval`, `no_grad`, `grad_checkpoint` Step 0 & Step 1+,
  `reset_nvfp4_amax_rings`, Step-90% BF16 cooldown, `unpatch`), Triton launch hooks, `equal_to_1` shapes, `float64` autocast,
  `torch.compile(fullgraph=True)`, `CUDAGraph`, 50-step FP32-master-weight convergence parity vs `79a303c` Option-1, and `0`-spill audit!
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint as _torch_ckpt

from second_opt.vos import nvfp4_mlp as so_nv4m
from second_opt.vos import nvfp4_qkv as so_nv4q
from second_opt.vos.fp8_linear import convert_to_fp8_linear, set_fp8_enabled
from second_opt.vos.models import VOSHybridBlock

from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as g9
from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_fp8_hpre_opt2 as opt2
from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as g_sm103
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import set_all_nvfp4_enabled

HAS_CUDA = torch.cuda.is_available()
HAS_BLACKWELL = HAS_CUDA and torch.cuda.get_device_capability()[0] >= 10
HAS_GLUON = bool(opt2._HAS_GLUON) and HAS_BLACKWELL
REPO_ROOT = Path(__file__).resolve().parents[2]


def _seed_ring(ring: torch.Tensor, val: float = 2.0) -> torch.Tensor:
    ai32 = so_nv4m._float_to_pos_i32(val)
    ring[:, :5].fill_(ai32)
    ring[:, 5].zero_()
    for s in range(int(ring.shape[0])):
        so_nv4m._mark_ring_site_seeded(ring, s)
    return ring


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
    kinds: tuple[str, ...] = ("H", "G", "H", "A", "A"),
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
    for blk in model:
        blk._enable_crossblock_l2 = True
    return model


def _ensure_g9_b6_compat() -> None:
    if g_sm103._gluon_kernel_has_arg("_rotate_amax_ring_kernel", "sr_seed_ptr") and not hasattr(g9, "_gen9_get_gpu_sr_seed_buf"):
        g9._use_eager_fastpath = lambda _t: False  # type: ignore[assignment]


def _enable_stacked_trunk(model: _MiniTrunk, *, enable_opt2: bool = True, min_m: int = 1024) -> None:
    _ensure_g9_b6_compat()
    convert_to_fp8_linear(model, min_m=min_m)
    so_nv4m.enable_nvfp4_mlp(model, skip_last_n_blocks=1, min_m=min_m, min_dim=256, use_rht=True, use_bwd_sr=True)
    so_nv4q.enable_nvfp4_qkv(model, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=min_m, use_rht=True, use_bwd_sr=True)
    g9.patch_trunk_gen9_q1_v2(
        model,
        nvfp4_qkv_skip_kinds=("A",),
        use_packed_shared_qkv_fwd=False,
        use_packed_asym_kv_fwd=False,
    )
    g_sm103.patch_trunk_gluon_sm103(model, enable_nvfp4_gluon=True, enable_hyena_fft64_gluon=True)
    if enable_opt2:
        opt2.patch_trunk_gluon_opt2_fp8_hpre(model, save_hpre_fp8=True)


# =============================================================================
# 1. CPU-Only Hygiene, FakeTensorMode, Fallback Parity, & Patch Composition Tests
# =============================================================================

def test_cpu_static_hygiene_and_public_autocast_registration() -> None:
    src = (REPO_ROOT / "gb300_speedup_lab/fp8_trunk/gluon_nvfp4_fp8_hpre_opt2.py").read_text()
    for forbidden in (
        "_register_kernel_for_dispatch_key",
        "QuACK",
        "SAM 2.1",
        "DINOv3",
        "gpt-6-astra",
        "CUDA_VISIBLE_DEVICES=1,0",
        "keys.env",
    ):
        assert forbidden not in src, f"Forbidden token found in module: {forbidden!r}"

    assert 'torch.library.Library("gb300_gluon_opt2", "IMPL")' in src
    assert '"AutocastCUDA"' in src
    assert "gb300_gluon_opt2::nvfp4_relu2_save_fp8_hpos_sm103_v1" in src
    assert "gb300_gluon_opt2::nvfp4_dh_fp8_hpos_sm103_v1" in src
    assert hasattr(torch.ops.gb300_gluon_opt2, "nvfp4_relu2_save_fp8_hpos_sm103_v1")
    assert hasattr(torch.ops.gb300_gluon_opt2, "nvfp4_dh_fp8_hpos_sm103_v1")


def test_cpu_fake_tensor_non_aliasing_and_zero_rows() -> None:
    with FakeTensorMode():
        ring = torch.zeros((8, 6), dtype=torch.int32)
        for R, C in ((256, 256), (130, 256), (32800, 7680), (0, 256), (256, 0)):
            h = torch.empty((R, C), dtype=torch.bfloat16)
            for nr, nc, sh in ((True, True, True), (True, False, True), (True, True, False), (False, True, True)):
                outs = torch.ops.gb300_gluon_opt2.nvfp4_relu2_save_fp8_hpos_sm103_v1(
                    h, ring, 2, 1.5, 2.2, True, nr, nc, sh, False
                )
                assert len(outs) == 7
                ar, sar, ac, sac, sag, hpos_f, sh_f = outs
                # Zero aliasing with inputs!
                for t in outs:
                    assert t is not h and t is not ring
                if R == 0 or C == 0:
                    assert hpos_f.shape == (0, C)
                    assert hpos_f.dtype == torch.float8_e4m3fn
                else:
                    assert hpos_f.shape == ((R, C) if sh else (0, C))
                    assert hpos_f.dtype == torch.float8_e4m3fn
                    assert sh_f.shape == ((1,) if sh else (0,))
                    assert sag.shape == (1,) and sag.dtype == torch.float32

            da = torch.empty((R, C), dtype=torch.bfloat16)
            hpos_in = torch.empty((R, C), dtype=torch.float8_e4m3fn)
            s_in = torch.ones((1,), dtype=torch.float32)
            for nr, nc in ((True, True), (True, False), (False, True)):
                outs_dh = torch.ops.gb300_gluon_opt2.nvfp4_dh_fp8_hpos_sm103_v1(
                    hpos_in, s_in, da, ring, 4, 2.5, True, False, False, 0, nr, nc, False
                )
                assert len(outs_dh) == 5
                for t in outs_dh:
                    assert t is not da and t is not hpos_in and t is not ring
                assert outs_dh[4].shape == (1,) and outs_dh[4].dtype == torch.float32


def test_cpu_fallback_exact_relu_sign_mask_and_parity() -> None:
    torch.manual_seed(11)
    R, C = 130, 256
    h = torch.randn((R, C), dtype=torch.bfloat16) * 0.8
    h[0, :64] = 0.0
    h[1, :64] = -1e-4
    ring = torch.zeros((8, 6), dtype=torch.int32)

    ar, sar, ac, sac, sag, hpos_fp8, s_hpos = torch.ops.gb300_gluon_opt2.nvfp4_relu2_save_fp8_hpos_sm103_v1(
        h, ring, 2, 1.5, 2.2, True, True, True, True, True
    )
    assert hpos_fp8.shape == (R, C) and hpos_fp8.dtype == torch.float8_e4m3fn
    assert s_hpos.shape == (1,) and torch.isfinite(s_hpos).all()
    # Exact 0x00 ReLU mask on ALL h <= 0 (including exact 0.0 and tiny negative -1e-4!)
    assert (hpos_fp8.view(torch.uint8)[h <= 0] == 0).all()

    # Exact bit-match on NVFP4 a_row/a_col_t vs the second_opt PyTorch reference at the worst-case-safe
    # 4x RHT cold scale (#935-8: upstream's 2.5x clips representable Hadamard blocks).
    empty = torch.empty((0,), dtype=torch.bfloat16)
    pre = torch.relu(h.float()).square().max()
    s_ov = torch.clamp(pre * (4.0 / so_nv4m.NVFP4_MAX_PRODUCT), min=1e-12).reshape(1)
    ref_ar, ref_sar, ref_ac, ref_sac, ref_sag, _ = so_nv4m._nvfp4_single_load_pytorch_impl(
        h, empty, 1, True, False, 0, True, True, s_global_override=s_ov
    )
    assert torch.equal(sag, ref_sag)
    assert torch.equal(ar.view(torch.uint8), ref_ar.view(torch.uint8))
    assert torch.equal(sar.view(torch.uint8), ref_sar.view(torch.uint8))
    assert torch.equal(ac.view(torch.uint8), ref_ac.view(torch.uint8))
    assert torch.equal(sac.view(torch.uint8), ref_sac.view(torch.uint8))

    # Backward with huge adversarial da on negative h_pre -> exact 0.0 gradient on negative positions!
    da = torch.randn((R, C), dtype=torch.bfloat16) * 0.5
    da[h <= 0] = 1e3
    dh_r, sdh_r, dh_c, sdh_c, sdh_g = torch.ops.gb300_gluon_opt2.nvfp4_dh_fp8_hpos_sm103_v1(
        hpos_fp8, s_hpos, da, ring, 4, 2.5, False, False, False, 0, True, True, True
    )
    dh_dq = so_nv4m.dequantize_nvfp4_reference(dh_r, sdh_r, sdh_g, use_rht=False)[:R]
    assert (dh_dq[h <= 0] == 0.0).all(), "Adversarial da leaked across ReLU sign mask!"
    dh_ref = torch.where(h.float() > 0.0, da.float() * (2.0 * h.float()), 0.0)
    cos = torch.nn.functional.cosine_similarity(dh_dq.flatten(), dh_ref.flatten(), dim=0).item()
    assert cos > 0.985, f"CPU fallback dh cosine too low: {cos}"

    # IEEE-754 edge-case guard on Step-0 / exact PyTorch fallback (`+Inf`, `NaN`, `-Inf`, `-0.0`, `+0.0`)
    edge = torch.tensor([[float("inf"), 1.0, -1.0, float("nan"), float("-inf"), -0.0, 0.0, 2.5]], dtype=torch.bfloat16)
    hp_e, sh_e = opt2._quant_hpos_fp8_exact_pytorch(edge)
    # #1053-7: non-finite h_pre propagates through the DECODE scale (NaN -> NaN dh); payload stays well-formed.
    assert torch.isnan(sh_e).all()
    hp_f, sh_f = opt2._quant_hpos_fp8_exact_pytorch(torch.nan_to_num(edge, nan=0.0, posinf=0.0, neginf=0.0))
    assert torch.isfinite(sh_f).all() and abs(sh_f.item() - (2.5 / 448.0)) < 1e-6
    assert hp_e[0, 0].float().item() == 448.0  # +Inf saturates cleanly to 448.0 (0x7E), never NaN (0x7F)
    assert hp_e[0, 1].float().item() > 0.0 and hp_e[0, 7].float().item() == 448.0  # finite positives preserved!
    assert (hp_e.view(torch.uint8)[0, 2:7] == 0x00).all()  # <=0 & NaN map to exact 0x00
    # All-+Inf positive edge case still keeps finite scale & saturates to 448.0
    hp_inf, sh_inf = opt2._quant_hpos_fp8_exact_pytorch(torch.tensor([[float("inf"), -1.0]], dtype=torch.bfloat16))
    assert torch.isnan(sh_inf).all() and hp_inf[0, 0].float().item() == 448.0 and hp_inf.view(torch.uint8)[0, 1].item() == 0
    # R==0 empty input with save_hpos=True returns deterministic finite scale = 1.0
    z_outs = torch.ops.gb300_gluon_opt2.nvfp4_relu2_save_fp8_hpos_sm103_v1(
        torch.empty((0, 64), dtype=torch.bfloat16), ring, 2, 1.5, 2.2, True, True, True, True, True
    )
    assert z_outs[6].shape == (1,) and z_outs[6].item() == 1.0

    # save_hpos=False allocates 0 bytes
    out_nosave = torch.ops.gb300_gluon_opt2.nvfp4_relu2_save_fp8_hpos_sm103_v1(
        h, ring, 2, 1.5, 2.2, True, True, False, False, True
    )
    assert out_nosave[5].numel() == 0 and out_nosave[6].numel() == 0


def test_cpu_patch_unpatch_idempotency_and_4c32638_composition() -> None:
    model = _build_mini_trunk(kinds=("H", "G", "A", "A"), d_model=256, d_ff=512, head_dim=64, kernel_groups=32, device="cpu")
    orig_param_ids = {k: id(p) for k, p in model.named_parameters()}
    orig_sd_keys = list(model.state_dict().keys())

    # Verify separate wq/wk/wv preserved
    for blk in model:
        assert hasattr(blk.mixer, "wq") and hasattr(blk.mixer, "wk") and hasattr(blk.mixer, "wv")

    rep_s2 = g_sm103.patch_trunk_gluon_sm103(model)
    assert rep_s2["blocks_patched"] == 4
    rep1 = opt2.patch_trunk_gluon_opt2_fp8_hpre(model, save_hpre_fp8=True, headroom_hpos=2.2)
    rep2 = opt2.patch_trunk_gluon_opt2_fp8_hpre(model, save_hpre_fp8=True, headroom_hpos=2.2)
    assert rep1["blocks_patched"] == 4 and rep2["blocks_patched"] == 4

    # Toggle enabled/disabled without unpatching
    assert opt2.set_gluon_opt2_enabled(model, False) == 4
    assert all(not blk._gluon_opt2_fp8_hpre_enabled for blk in model)
    assert opt2.set_gluon_opt2_enabled(model, True) == 4
    assert all(blk._gluon_opt2_fp8_hpre_enabled for blk in model)

    # Param IDs & state_dict keys 100% preserved
    assert {k: id(p) for k, p in model.named_parameters()} == orig_param_ids
    assert list(model.state_dict().keys()) == orig_sd_keys

    # LIFO unpatch restores 4c32638 cleanly!
    un_opt2 = opt2.unpatch_trunk_gluon_opt2_fp8_hpre(model)
    assert un_opt2["blocks_unpatched"] == 4
    assert all(not hasattr(blk, "_gluon_opt2_blk_patched") for blk in model)
    assert all(getattr(blk, "_gluon_sm103_blk_patched", False) for blk in model)
    assert opt2.unpatch_trunk_gluon_opt2_fp8_hpre(model)["blocks_unpatched"] == 0

    un_s2 = g_sm103.unpatch_trunk_gluon_sm103(model)
    assert un_s2["blocks_unpatched"] == 4


# =============================================================================
# 2. Live GB300 (`sm_103`) Kernel Parity, Zero-Mask, VRAM, Lifecycle & Convergence Tests
# =============================================================================

@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("shape", [(130, 256), (192, 512), (256, 768), (8200, 1536), (32800, 7680)])
@pytest.mark.parametrize("flags", [(True, True, True), (True, False, True), (True, True, False), (False, True, True)])
def test_gpu_relu2_save_fp8_bitexact_nvfp4_and_zero_sign_mask(
    shape: tuple[int, int], flags: tuple[bool, bool, bool]
) -> None:
    torch.manual_seed(101 + shape[0] + int(flags[2]))
    R, C = shape
    need_row, need_col, save_hpos = flags
    h = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.85
    # Explicit exact-zero and tiny-negative boundary rows
    h[0, :128] = 0.0
    h[1, :128] = -1e-4
    h[-1, :128] = -0.5

    # Seed SITE_A with realistic post-RHT amax of ReLU^2(h)
    a_true = h.clamp_min(0.0).float().square()
    a_amax_est = max(a_true.max().item(), 1.0)
    ring_ref = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), a_amax_est)
    ring_opt = ring_ref.clone()
    for s in range(8):
        so_nv4m._mark_ring_site_seeded(ring_opt, s)

    empty = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    ref_ar, ref_sar, ref_ac, ref_sac, ref_sag = g_sm103._exec_gluon_nvfp4_quant_delayed(
        h, empty, ring_ref, 2, 1.5, 1, True, False, False, 0, need_row, need_col, False
    )
    ar, sar, ac, sac, sag, hpos_fp8, s_hpos = opt2._exec_opt2_relu2_save_fp8_hpos(
        h, ring_opt, 2, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, need_row, need_col, save_hpos, False
    )

    # 100.0% bit-exact NVFP4 parity vs 4c32638!
    assert torch.equal(sag, ref_sag)
    if need_row:
        assert torch.equal(ar.view(torch.uint8), ref_ar.view(torch.uint8))
        assert torch.equal(sar.view(torch.uint8), ref_sar.view(torch.uint8))
    if need_col:
        assert torch.equal(ac.view(torch.uint8), ref_ac.view(torch.uint8))
        assert torch.equal(sac.view(torch.uint8), ref_sac.view(torch.uint8))
    assert torch.equal(ring_opt[2, 5], ring_ref[2, 5]), "SITE_A next_amax tracking diverged!"

    if save_hpos:
        assert hpos_fp8.shape == (R, C) and hpos_fp8.dtype == torch.float8_e4m3fn
        assert s_hpos.shape == (1,) and s_hpos.item() > 0.0
        # Exact 0x00 ReLU sign-mask on ALL h <= 0!
        assert (hpos_fp8.view(torch.uint8)[h <= 0] == 0).all(), "Non-zero FP8 byte on h_pre <= 0!"
        # Exact bit-match to PyTorch FP8 quantization with s_hpos!
        hpos_ref = torch.where(h > 0, (h.float() / s_hpos.item()).clamp(0.0, 448.0), 0.0).to(torch.float8_e4m3fn)
        assert torch.equal(hpos_fp8.view(torch.uint8), hpos_ref.view(torch.uint8))
        # 0.0% clipping under orthogonal scale bound!
        clip_frac = (h.clamp_min(0.0).float() > s_hpos.item() * 448.0).float().mean().item()
        assert clip_frac == 0.0, f"Unexpected FP8 h_pos clipping: {clip_frac:.4%}"
    else:
        assert hpos_fp8.numel() == 0 and s_hpos.numel() == 0


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
@pytest.mark.parametrize("shape", [(130, 256), (192, 512), (8200, 1536), (32800, 7680)])
@pytest.mark.parametrize("use_sr", [False, True])
def test_gpu_dh_fp8_hpos_56k_exact_zero_mask_and_parity(shape: tuple[int, int], use_sr: bool) -> None:
    torch.manual_seed(202 + shape[0] + int(use_sr))
    R, C = shape
    h = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.8
    h[0, :128] = 0.0
    h[1, :128] = -1e-4
    da = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5

    ring_a = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), max(h.clamp_min(0.0).float().square().max().item(), 1.0))
    _, _, _, _, _, hpos_fp8, s_hpos = opt2._exec_opt2_relu2_save_fp8_hpos(
        h, ring_a, 2, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, True, False, True, False
    )

    dh_true = torch.where(h.float() > 0.0, da.float() * (2.0 * h.float()), 0.0)
    dh_amax = max(dh_true.abs().max().item() * 2.0, 1.0)
    ring_opt = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), dh_amax)
    ring_ref = ring_opt.clone()
    for s in range(8):
        so_nv4m._mark_ring_site_seeded(ring_ref, s)

    for nr, nc in ((True, True), (True, False), (False, True)):
        dh_r, sdh_r, dh_c, sdh_c, sdh_g = opt2._exec_opt2_dh_fp8_hpos(
            hpos_fp8, s_hpos, da, ring_opt, 4, 2.5, True, use_sr, False, 777, nr, nc, False
        )
        ref_r, ref_sr, ref_c, ref_sc, ref_sg = g_sm103._exec_gluon_nvfp4_quant_delayed(
            h, da, ring_ref, 4, 2.5, 2, True, use_sr, False, 777, nr, nc, False
        )
        if nr:
            dq_opt = so_nv4m.dequantize_nvfp4_reference(dh_r, sdh_r, sdh_g, use_rht=True)[:R]
            dq_ref = so_nv4m.dequantize_nvfp4_reference(ref_r, ref_sr, ref_sg, use_rht=True)[:R]
            cos = torch.nn.functional.cosine_similarity(dq_opt.flatten()[:131072], dq_ref.flatten()[:131072], dim=0).item()
            assert cos > 0.992, f"dh_row cosine too low ({shape}, sr={use_sr}): {cos}"
        if nc:
            dq_opt_c = so_nv4m.dequantize_nvfp4_reference(dh_c, sdh_c, sdh_g, use_rht=True)[:, :R]
            dq_ref_c = so_nv4m.dequantize_nvfp4_reference(ref_c, ref_sc, ref_sg, use_rht=True)[:, :R]
            cos_c = torch.nn.functional.cosine_similarity(dq_opt_c.flatten()[:131072], dq_ref_c.flatten()[:131072], dim=0).item()
            assert cos_c > 0.992, f"dh_col cosine too low ({shape}, sr={use_sr}): {cos_c}"

    # Adversarial da = 1e4 where ALL h <= 0 -> exact 0.0 output!
    h_neg = -torch.rand((256, 256), device="cuda", dtype=torch.bfloat16) - 1e-4
    da_adv = torch.full((256, 256), 1e4, device="cuda", dtype=torch.bfloat16)
    _, _, _, _, _, hp_neg, sh_neg = opt2._exec_opt2_relu2_save_fp8_hpos(
        h_neg, ring_a, 2, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, True, False, True, False
    )
    assert (hp_neg.view(torch.uint8) == 0).all()
    dh_r0, sdh_r0, dh_c0, sdh_c0, sdh_g0 = opt2._exec_opt2_dh_fp8_hpos(
        hp_neg, sh_neg, da_adv, ring_opt, 4, 2.5, True, False, False, 0, True, True, False
    )
    assert (dh_r0.view(torch.uint8) == 0).all() and (dh_c0.view(torch.uint8) == 0).all()


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_mlp_fwd_bwd_parity_edge_cases_and_vram_savings() -> None:
    torch.manual_seed(303)
    # 1) Odd tail rows (M=130) & production rows (M=8200) parity vs 4c32638 Option-1
    for M, D, H in ((130, 256, 512), (8200, 512, 1536)):
        x0 = (torch.randn((M, D), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        r0 = (torch.randn((M, D), device="cuda", dtype=torch.bfloat16) * 0.25).requires_grad_(True)
        nw0 = torch.ones((D,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w10 = (torch.randn((H, D), device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_(True)
        w20 = (torch.randn((D, H), device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_(True)

        x1, r1, nw1, w11, w21 = [t.detach().clone().requires_grad_(True) for t in (x0, r0, nw0, w10, w20)]
        ring0 = _seed_ring(so_nv4m.create_nvfp4_amax_ring("cuda"), 2.0)
        ring1 = _seed_ring(so_nv4m.create_nvfp4_amax_ring("cuda"), 2.0)

        xs0, y0 = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(x0, r0, nw0, w10, w20, amax_ring=ring0, use_rht=True, use_bwd_sr=False)
        xs1, y1 = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(x1, r1, nw1, w11, w21, amax_ring=ring1, use_rht=True, use_bwd_sr=False)

        # Forward outputs MUST be 100.0% bit-exact vs 4c32638 Option-1!
        assert torch.equal(xs0, xs1)
        assert torch.equal(y0, y1)

        dy = torch.randn_like(y0) * 0.5
        dxs = torch.randn_like(xs0) * 0.25
        (y0 * dy + xs0 * dxs).float().sum().backward()
        (y1 * dy + xs1 * dxs).float().sum().backward()

        for name, g0, g1 in (("dx", x0.grad, x1.grad), ("dr", r0.grad, r1.grad), ("dnw", nw0.grad, nw1.grad), ("dw1", w10.grad, w11.grad), ("dw2", w20.grad, w21.grad)):
            cos = torch.nn.functional.cosine_similarity(g0.float().flatten(), g1.float().flatten(), dim=0).item()
            assert cos > 0.995, f"MLP {name} cosine too low (M={M}): {cos}"

    # 2) Partial requires_grad + grad_y=None safety
    x_ng = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    r_ng = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    nw_ng = torch.ones((256,), device="cuda", dtype=torch.bfloat16)
    w1_ng = torch.randn((512, 256), device="cuda", dtype=torch.bfloat16) * 0.05
    w2_g = (torch.randn((256, 512), device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    ring_p = _seed_ring(so_nv4m.create_nvfp4_amax_ring("cuda"), 2.0)
    _, y_p = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(x_ng, r_ng, nw_ng, w1_ng, w2_g, amax_ring=ring_p, use_bwd_sr=False)
    y_p.float().square().mean().backward()
    assert w2_g.grad is not None and torch.isfinite(w2_g.grad).all()

    x_s = (torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    r_s = (torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    xs_only, _ = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(x_s, r_s, nw_ng, w1_ng, w2_g.detach(), amax_ring=ring_p)
    xs_only.float().square().mean().backward()
    assert x_s.grad is not None and r_s.grad is not None and torch.equal(x_s.grad, r_s.grad)

    # 3) Real Activation VRAM Savings Proof on Production 512^2 B=4 T=8 Shape (32800 x 2048 -> 7680)!
    M_prod, D_prod, H_prod = 32800, 2048, 7680
    xp = (torch.randn((M_prod, D_prod), device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    rp = (torch.randn((M_prod, D_prod), device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    nwp = torch.ones((D_prod,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1p = (torch.randn((H_prod, D_prod), device="cuda", dtype=torch.bfloat16) * 0.03).requires_grad_(True)
    w2p = (torch.randn((D_prod, H_prod), device="cuda", dtype=torch.bfloat16) * 0.03).requires_grad_(True)
    ring_v = _seed_ring(so_nv4m.create_nvfp4_amax_ring("cuda"), 2.0)

    torch.cuda.synchronize()
    mem_base = torch.cuda.memory_allocated()
    xs_o1, y_o1 = g_sm103.gluon_add_rmsnorm_nvfp4_relu2_mlp(xp, rp, nwp, w1p, w2p, amax_ring=ring_v)
    torch.cuda.synchronize()
    saved_o1_mb = (torch.cuda.memory_allocated() - mem_base) / (1024 ** 2)
    del xs_o1, y_o1
    torch.cuda.synchronize()

    mem_base2 = torch.cuda.memory_allocated()
    xs_o2, y_o2 = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xp, rp, nwp, w1p, w2p, amax_ring=ring_v)
    torch.cuda.synchronize()
    saved_o2_mb = (torch.cuda.memory_allocated() - mem_base2) / (1024 ** 2)
    del xs_o2, y_o2

    saved_delta_mb = saved_o1_mb - saved_o2_mb
    # Expected savings = 32800 * 7680 * 1 byte = 240.23 MiB per block (~1.68 GiB / 1.76 GB across 7 blocks!)
    assert saved_delta_mb >= 220.0, f"Expected >=220 MiB saved/block, got {saved_delta_mb:.1f} MiB (O1={saved_o1_mb:.1f}, O2={saved_o2_mb:.1f})"


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_stacked_trunk_full_lifecycle_4c32638_opt2_ckpt_cooldown_eval() -> None:
    torch.manual_seed(404)
    B, T, H, W, D = 2, 4, 32, 32, 512
    trunk = _build_mini_trunk(kinds=("H", "G", "H", "A", "A"), d_model=D, d_ff=1536, head_dim=128, kernel_groups=64, l_cache=(T, H, W), device="cuda")
    _enable_stacked_trunk(trunk, enable_opt2=True, min_m=1024)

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

    # Step 0 (unseeded) + Steps 1..2 (seeded) -> proves BOTH opt2 kernels actually executed without wiping earlier audit specs!
    ck_keys_before = set(opt2._OPT2_CK_CACHE.keys())
    for _step in range(3):
        x = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        out = _run_trunk(x)
        loss = out.float().square().mean()
        loss.backward()
        assert torch.isfinite(loss).item() and torch.isfinite(x.grad).all()
        trunk.zero_grad(set_to_none=True)

    ck_keys = list(opt2.get_gluon_opt2_compiled_kernels().keys())
    assert any(isinstance(k, tuple) and k[0] == "opt2_relu2_triton_128" for k in ck_keys), f"opt2_relu2_triton_128 did not run: {ck_keys}"
    assert any(isinstance(k, tuple) and k[0] == "opt2_dh_fp8_dtma56k" for k in ck_keys), f"opt2_dh_fp8_dtma56k did not run: {ck_keys}"
    assert len(opt2._OPT2_CK_CACHE) >= len(ck_keys_before)

    # no_grad() ring immutability check
    rings_before = [
        (i, blk.mlp._nvfp4_amax_ring.clone())
        for i, blk in enumerate(trunk)
        if getattr(blk.mlp, "_nvfp4_amax_ring", None) is not None
    ]
    assert len(rings_before) == 4
    with torch.no_grad():
        _ = _run_trunk(torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.4)
    for i, rb in rings_before:
        assert torch.equal(trunk[i].mlp._nvfp4_amax_ring, rb), f"no_grad() mutated MLP ring on block {i}!"

    # grad_checkpoint=True single-rotation check (Step 1+ seeded)
    ring_h_before = trunk[1].mlp._nvfp4_amax_ring[:, :4].clone()
    x_ck = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    out_ck = _run_trunk(x_ck, use_ckpt=True)
    out_ck.float().square().mean().backward()
    assert torch.isfinite(out_ck).all() and torch.isfinite(x_ck.grad).all()
    # History shifted by exactly 1 slot (not 2!)
    assert torch.equal(trunk[1].mlp._nvfp4_amax_ring[:, 1:4], ring_h_before[:, 0:3]), "grad_checkpoint rotated ring more than once!"
    trunk.zero_grad(set_to_none=True)

    # grad_checkpoint=True on Step-0 freshly reset rings -> ZERO CheckpointError!
    so_nv4m.reset_nvfp4_amax_rings(trunk)
    x_ck0 = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    out_ck0 = _run_trunk(x_ck0, use_ckpt=True)
    out_ck0.float().square().mean().backward()
    assert torch.isfinite(out_ck0).all() and torch.isfinite(x_ck0.grad).all()
    trunk.zero_grad(set_to_none=True)

    # Step-90% BF16 cooldown compliance + toggle + eval
    set_fp8_enabled(trunk, False)
    set_all_nvfp4_enabled(trunk, False)
    x_cd = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    out_cd = _run_trunk(x_cd)
    out_cd.float().square().mean().backward()
    assert torch.isfinite(out_cd).all() and torch.isfinite(x_cd.grad).all()
    trunk.zero_grad(set_to_none=True)

    set_fp8_enabled(trunk, True)
    set_all_nvfp4_enabled(trunk, True)
    trunk.eval()
    with torch.no_grad():
        out_ev = _run_trunk(torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.4)
        assert torch.isfinite(out_ev).all()

    # Clean unpatch leaves 4c32638 working seamlessly
    assert opt2.unpatch_trunk_gluon_opt2_fp8_hpre(trunk)["blocks_unpatched"] == 5
    trunk.train()
    x_un = (torch.randn((B, T, H, W, D), device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    out_un = _run_trunk(x_un)
    out_un.float().square().mean().backward()
    assert torch.isfinite(out_un).all() and torch.isfinite(x_un.grad).all()


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_hooks_eq1_autocast_f64_compile_and_cudagraph() -> None:
    import triton

    torch.manual_seed(505)
    ring = _seed_ring(so_nv4m.create_nvfp4_amax_ring("cuda"), 2.0)

    # 1) equal_to_1 edge shapes (num_r_tiles=1, num_c_tiles=1 -> int==1 stripped-arg C-cache bypass!)
    for R, C in ((128, 128), (128, 256), (256, 128)):
        h1 = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5
        da1 = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5
        for _ in range(2):
            _, _, _, _, _, hp1, sh1 = opt2._exec_opt2_relu2_save_fp8_hpos(
                h1, ring, 2, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, True, True, True, False
            )
            dh1 = opt2._exec_opt2_dh_fp8_hpos(hp1, sh1, da1, ring, 4, 2.5, True, False, False, 0, True, True, False)
            assert torch.isfinite(dh1[4]).all()

    # 1b) Zero mid-run JIT recompiles on sr_seed == 1 (equal_to_1!), % 16 == 0, or different ring site alignment!
    h_sr = torch.randn((384, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    da_sr = torch.randn((384, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    _, _, _, _, _, hp_sr, sh_sr = opt2._exec_opt2_relu2_save_fp8_hpos(
        h_sr, ring, 0, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, True, True, True, False
    )
    _ = opt2._exec_opt2_dh_fp8_hpos(hp_sr, sh_sr, da_sr, ring, 1, 2.5, True, True, False, 3, True, True, False)
    n_ck_warm = len(opt2._OPT2_CK_CACHE)
    ck_names = {k[0] for k in opt2._OPT2_CK_CACHE if isinstance(k, tuple) and k}
    assert {"opt2_relu2_triton_128", "opt2_dh_fp8_dtma56k"}.issubset(ck_names), f"Option-2 kernels not cached: {ck_names}"
    for s_i, seed_v in ((2, 1), (3, 16), (4, 17), (5, 32), (1, 1)):
        _, _, _, _, _, hp_sr2, sh_sr2 = opt2._exec_opt2_relu2_save_fp8_hpos(
            h_sr, ring, s_i, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, True, True, True, False
        )
        _ = opt2._exec_opt2_dh_fp8_hpos(hp_sr2, sh_sr2, da_sr, ring, s_i, 2.5, True, True, False, seed_v, True, True, False)
    assert len(opt2._OPT2_CK_CACHE) == n_ck_warm, f"Mid-run cache miss on sr_seed/alignment: {n_ck_warm} -> {len(opt2._OPT2_CK_CACHE)}"

    # 2) Post-warmup Triton launch_enter_hook fires on BOTH Option-2 TMA kernels!
    hq = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    daq = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    _, _, _, _, _, hpq, shq = opt2._exec_opt2_relu2_save_fp8_hpos(
        hq, ring, 2, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, True, True, True, False
    )
    _ = opt2._exec_opt2_dh_fp8_hpos(hpq, shq, daq, ring, 4, 2.5, True, False, False, 0, True, True, False)

    launched: list[str] = []
    old_hook = triton.knobs.runtime.launch_enter_hook
    try:
        triton.knobs.runtime.launch_enter_hook = lambda meta: launched.append(getattr(meta, "name", str(meta)))
        assert opt2._opt2_has_triton_hooks()
        launched.clear()
        _, _, _, _, _, hpq2, shq2 = opt2._exec_opt2_relu2_save_fp8_hpos(
            hq, ring, 2, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, True, True, True, False
        )
        _ = opt2._exec_opt2_dh_fp8_hpos(hpq2, shq2, daq, ring, 4, 2.5, True, False, False, 0, True, True, False)
        assert len(launched) >= 2, f"Expected >=2 post-warmup hook fires, got {len(launched)}"
    finally:
        triton.knobs.runtime.launch_enter_hook = old_hook

    # 3) AutocastCUDA preserves float64 & casts float32 -> bf16 cleanly!
    h64 = torch.randn((128, 128), device="cuda", dtype=torch.float64) * 0.5
    da64 = torch.randn((128, 128), device="cuda", dtype=torch.float64) * 0.5
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out64 = torch.ops.gb300_gluon_opt2.nvfp4_relu2_save_fp8_hpos_sm103_v1(
            h64, ring, 2, 1.5, 2.2, True, True, True, True, True
        )
        dh64 = torch.ops.gb300_gluon_opt2.nvfp4_dh_fp8_hpos_sm103_v1(
            out64[5], out64[6], da64, ring, 4, 2.5, True, False, False, 0, True, True, True
        )
    assert torch.isfinite(out64[4]).all() and torch.isfinite(dh64[4]).all()

    # 4) torch.compile(fullgraph=True) + autocast(bf16) on BOTH custom ops
    @torch.compile(fullgraph=True)
    def _compiled_ops(h_in, da_in, r_in):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1 = torch.ops.gb300_gluon_opt2.nvfp4_relu2_save_fp8_hpos_sm103_v1(
                h_in, r_in, 2, 1.5, 2.2, True, True, True, True, False
            )
            o2 = torch.ops.gb300_gluon_opt2.nvfp4_dh_fp8_hpos_sm103_v1(
                o1[5], o1[6], da_in, r_in, 4, 2.5, True, False, False, 0, True, True, False
            )
            return o1[0], o1[5], o2[0]

    h32 = torch.randn((256, 256), device="cuda", dtype=torch.float32) * 0.5
    da32 = torch.randn((256, 256), device="cuda", dtype=torch.float32) * 0.5
    c_ar, c_hp, c_dh = _compiled_ops(h32, da32, ring)
    assert c_ar.shape == (256, 128) and c_hp.shape == (256, 256) and c_dh.shape == (256, 128)

    # 5) CUDAGraph capture & replay bit-exact match vs eager!
    s_h = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    s_da = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    s_r = _seed_ring(so_nv4m.create_nvfp4_amax_ring("cuda"), 2.0)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            w1 = opt2._exec_opt2_relu2_save_fp8_hpos(s_h, s_r, 2, 1.5, 2.2, True, True, True, True, False)
            _ = opt2._exec_opt2_dh_fp8_hpos(w1[5], w1[6], s_da, s_r, 4, 2.5, True, False, False, 0, True, True, False)
    torch.cuda.current_stream().wait_stream(side)

    _seed_ring(s_r, 2.0)
    ref_fwd = opt2._exec_opt2_relu2_save_fp8_hpos(s_h, s_r, 2, 1.5, 2.2, True, True, True, True, False)
    ref_bwd = opt2._exec_opt2_dh_fp8_hpos(ref_fwd[5], ref_fwd[6], s_da, s_r, 4, 2.5, True, False, False, 0, True, True, False)

    _seed_ring(s_r, 2.0)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cg_fwd = opt2._exec_opt2_relu2_save_fp8_hpos(s_h, s_r, 2, 1.5, 2.2, True, True, True, True, False)
        cg_bwd = opt2._exec_opt2_dh_fp8_hpos(cg_fwd[5], cg_fwd[6], s_da, s_r, 4, 2.5, True, False, False, 0, True, True, False)
    cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_fwd[0].view(torch.uint8), ref_fwd[0].view(torch.uint8))
    assert torch.equal(cg_fwd[5].view(torch.uint8), ref_fwd[5].view(torch.uint8))
    assert torch.equal(cg_bwd[0].view(torch.uint8), ref_bwd[0].view(torch.uint8))


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_50_step_convergence_parity_vs_4c32638_opt1() -> None:
    """50-step loss & gradient convergence parity gate with REAL `FP32` master weights + `autocast(bf16)`
    comparing `4c32638` Option-1 BF16 `h_pre` against `4c32638 + Option-2 FP8 h_pos` (`#655` Item 1 gate!)."""
    torch.manual_seed(606)
    M, D, H = 1024, 512, 1536
    n_layers = 4
    n_steps = 50

    # Real production FP32 master weights under CUDA BF16 autocast!
    base = _build_mini_trunk(
        kinds=("A",) * n_layers, d_model=D, d_ff=H, head_dim=128, kernel_groups=64,
        l_cache=(2, 16, 16), device="cuda", dtype=torch.float32,
    )
    m_opt1 = copy.deepcopy(base)
    m_opt2 = copy.deepcopy(base)

    # Enable NVFP4 on ALL 4 MLP layers (skip_last_n_blocks=0) with identical deterministic SR disabled for clean 1-var parity
    for m, use_opt2 in ((m_opt1, False), (m_opt2, True)):
        convert_to_fp8_linear(m, min_m=512)
        so_nv4m.enable_nvfp4_mlp(m, skip_last_n_blocks=0, min_m=512, min_dim=256, use_rht=True, use_bwd_sr=False)
        g_sm103.patch_trunk_gluon_sm103(m, enable_nvfp4_gluon=True, enable_hyena_fft64_gluon=False)
        if use_opt2:
            opt2.patch_trunk_gluon_opt2_fp8_hpre(m, save_hpre_fp8=True)

    params_1 = [p for blk in m_opt1 for p in list(blk.norm2.parameters()) + list(blk.mlp.parameters())]
    params_2 = [p for blk in m_opt2 for p in list(blk.norm2.parameters()) + list(blk.mlp.parameters())]
    opt_1 = torch.optim.AdamW(params_1, lr=3e-4, weight_decay=0.01)
    opt_2 = torch.optim.AdamW(params_2, lr=3e-4, weight_decay=0.01)

    # Fixed structured teacher projection so loss smoothly descends over 50 steps
    teacher_w = torch.randn((D, D), device="cuda", dtype=torch.bfloat16) * (1.0 / (D ** 0.5))
    losses_1: list[float] = []
    losses_2: list[float] = []
    grad_cos_steps: list[float] = []

    def _fwd_mlp_stack(model: _MiniTrunk, x: torch.Tensor) -> torch.Tensor:
        cur = x
        for blk in model:
            delta = cur * 0.1
            x_sum, mlp_out = blk._apply_norm2_mlp_pair(cur, delta, 0.0)
            cur = x_sum + mlp_out
        return cur

    for step in range(n_steps):
        torch.manual_seed(9000 + step)
        x_in = torch.randn((M, D), device="cuda", dtype=torch.bfloat16) * 0.6
        target = (x_in @ teacher_w).float()

        opt_1.zero_grad(set_to_none=True)
        opt_2.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = _fwd_mlp_stack(m_opt1, x_in)
            y2 = _fwd_mlp_stack(m_opt2, x_in)
        if step == 0:
            # Step-0 forward MUST be bit-exact between Opt1 & Opt2 (proves zero FP32->BF16 weight double-quant!)
            assert (y2.float() - y1.float()).abs().max().item() == 0.0
        l1 = (y1.float() - target).square().mean()
        l2 = (y2.float() - target).square().mean()
        assert torch.isfinite(l1).item() and torch.isfinite(l2).item()
        l1.backward()
        l2.backward()

        torch.nn.utils.clip_grad_norm_(params_1, 1.0)
        torch.nn.utils.clip_grad_norm_(params_2, 1.0)

        losses_1.append(float(l1.item()))
        losses_2.append(float(l2.item()))

        if step in (0, 1, 10, 25):
            g1_vec = torch.cat([blk.mlp.w1.weight.grad.float().flatten() for blk in m_opt1])
            g2_vec = torch.cat([blk.mlp.w1.weight.grad.float().flatten() for blk in m_opt2])
            grad_cos_steps.append(torch.nn.functional.cosine_similarity(g1_vec, g2_vec, dim=0).item())

        opt_1.step()
        opt_2.step()

    # Both stacks must converge substantially and track the exact same loss trajectory over all 50 steps!
    assert losses_1[-1] < 0.35 * losses_1[0], f"Opt1 did not converge: {losses_1[0]:.4f} -> {losses_1[-1]:.4f}"
    assert losses_2[-1] < 0.35 * losses_2[0], f"Opt2 did not converge: {losses_2[0]:.4f} -> {losses_2[-1]:.4f}"
    rel_end_delta = abs(losses_2[-1] - losses_1[-1]) / max(losses_1[-1], 1e-6)
    tail5_1 = sum(losses_1[-5:]) / 5.0
    tail5_2 = sum(losses_2[-5:]) / 5.0
    rel_tail5_delta = abs(tail5_2 - tail5_1) / max(tail5_1, 1e-6)
    max_rel_loss_delta = max(abs(b - a) / max(a, 1e-6) for a, b in zip(losses_1, losses_2))
    assert rel_end_delta < 0.015, f"50-step final loss drift too large: {losses_1[-1]:.5f} vs {losses_2[-1]:.5f} (rel={rel_end_delta:.4f})"
    assert rel_tail5_delta < 0.02, f"50-step tail5 loss drift too large: {tail5_1:.5f} vs {tail5_2:.5f} (rel={rel_tail5_delta:.4f})"
    assert max_rel_loss_delta < 0.04, f"50-step max single-step rel loss drift too large: {max_rel_loss_delta:.4f}"
    assert grad_cos_steps[0] > 0.99, f"Step-0 same-weight 4-layer w1 grad cosine too low: {grad_cos_steps}"
    assert min(grad_cos_steps) > 0.95, f"Multi-step w1 grad cosine drifted: {grad_cos_steps}"

    # Weight norm drift across all 4 MLPs must be tiny (< 1%)
    w1_n1 = torch.cat([blk.mlp.w1.weight.float().flatten() for blk in m_opt1]).norm().item()
    w1_n2 = torch.cat([blk.mlp.w1.weight.float().flatten() for blk in m_opt2]).norm().item()
    assert abs(w1_n2 - w1_n1) / max(w1_n1, 1e-6) < 0.01


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_relu2_fp8_hpos_ieee754_edge_cases() -> None:
    """Verify `-0.0`, `+0.0`, `-1e-4`, `-Inf`, `NaN` map to exact `0x00` FP8 (never `-0.0` `0x80` or `NaN`), and `+Inf` saturates to `448.0`."""
    R, C = 256, 256
    h = torch.randn((R, C), device="cuda", dtype=torch.bfloat16) * 0.5
    h[0, :] = -0.0
    h[1, :] = 0.0
    h[2, :] = -1e-4
    h[3, :] = float("-inf")
    h[4, :] = float("nan")
    h[5, :] = float("inf")
    h[6, :] = 1.5

    ring = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 4.0)
    for force_exact in (False, True):
        _, _, _, _, _, hpos_fp8, s_hpos = opt2._exec_opt2_relu2_save_fp8_hpos(
            h, ring, 2, 1.5, opt2.DEFAULT_HEADROOM_HPOS, True, True, True, True, force_exact
        )
        u8 = hpos_fp8.view(torch.uint8)
        # Rows 0..4 (`-0.0`, `+0.0`, `-1e-4`, `-Inf`, `NaN`) MUST be exact `0x00` (not `0x80` `-0.0` or `0x7F` NaN!)
        assert (u8[0:5] == 0x00).all(), f"Non-0x00 bytes on <=0/NaN rows (exact={force_exact}): {u8[0:5].unique()}"
        # Row 5 (`+Inf`) MUST saturate to finite `448.0` (`0x7E`), never FP8 NaN (`0x7F`)!
        assert (hpos_fp8[5].float() == 448.0).all(), f"+Inf did not saturate cleanly to 448.0 (exact={force_exact}): {hpos_fp8[5].float().unique()}"
        # Row 6 (`1.5`) MUST be finite positive (not wiped to 0 by +Inf!)
        assert (hpos_fp8[6].float() > 0.0).all(), f"Finite positive row collapsed (exact={force_exact})!"
        # #1053-7: the non-finite rows propagate through a NaN decode scale (NaN dh) on BOTH paths.
        assert torch.isnan(s_hpos).all(), s_hpos


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_zero_register_spills_audit() -> None:
    """Audit EVERY compiled Option-2 Gluon kernel in `get_gluon_opt2_compiled_kernels()` for `0` spills & `<= 64 KiB` SMEM!"""
    compiled = opt2.get_gluon_opt2_compiled_kernels()
    assert len(compiled) >= 5, f"Expected >=5 compiled Option-2 kernels audited, got {len(compiled)}: {list(compiled.keys())}"
    for key, ck in compiled.items():
        n_spills = int(getattr(ck, "n_spills", 0))
        smem = int(getattr(ck.metadata, "shared", 0)) if hasattr(ck, "metadata") else 0
        n_regs = int(getattr(ck, "n_regs", 0))
        assert n_spills == 0, f"Register spills detected in {key}: n_spills={n_spills}, n_regs={n_regs}, smem={smem}"
        assert smem <= 64 * 1024, f"SMEM budget exceeded in {key}: smem={smem}"


# =============================================================================
# Auditor regression tests (#935-5 / #935-9 / #935 [P2]) — each FAILS on the pre-fix file, passes after.
# =============================================================================

def _zeros_nvfp4_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
    return torch.zeros((a_fp4.shape[0], b_fp4_t.shape[1]), device=a_fp4.device, dtype=output_dtype)


def test_audit_935_5_opt2_checkpoint_replay_takes_original_exact_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    """#935-5 (opt2 part): cold `checkpoint(use_reentrant=False)` replay must see the same UNSEEDED W1/A/W2 sites."""
    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _zeros_nvfp4_mm)
    torch.manual_seed(2)
    ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    x = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(128, dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(256, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    w2 = (torch.randn(128, 256, dtype=torch.float32) * 0.1).requires_grad_(True)
    seen: list[tuple[int, bool]] = []
    orig = g_sm103._impl_gluon_nvfp4_quant_delayed

    def _spy(xx, da, rr, site, *rest):
        if int(site) in (so_nv4m.SITE_W1, so_nv4m.SITE_W2):
            seen.append((int(site), so_nv4m._is_ring_site_seeded(rr, site)))
        return orig(xx, da, rr, site, *rest)

    monkeypatch.setattr(g_sm103, "_impl_gluon_nvfp4_quant_delayed", lambda *a: _spy(*a))
    _, y = _torch_ckpt(
        lambda xb, rb: opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xb, rb, nw, w1, w2, amax_ring=ring),
        x, res, use_reentrant=False,
    )
    y.float().sum().backward()
    assert len(seen) == 4 and all(not s for _, s in seen), seen
    for site in (so_nv4m.SITE_W1, so_nv4m.SITE_W2):
        assert so_nv4m._is_ring_site_seeded(ring, site)


def test_audit_935_p2_exact_hpos_tiny_tensor_not_erased() -> None:
    """#935 [P2]: the absolute `1e-12` scale floor rounded a whole `1e-16` tensor to zero."""
    h = torch.full((16, 64), 1e-16, dtype=torch.float32)
    hp, sh = opt2._quant_hpos_fp8_exact_pytorch(h)
    dec = hp.float() * sh
    torch.testing.assert_close(dec, h, rtol=0.07, atol=0.0)
    hp0, sh0 = opt2._quant_hpos_fp8_exact_pytorch(torch.zeros((4, 64)))
    assert torch.isfinite(sh0).all() and sh0.item() > 0 and (hp0.view(torch.uint8) == 0).all()


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_935_9_hpos_scale_tracks_current_activation() -> None:
    """#935-9: with historical `amax_ring[SITE_A, 4] = 1` and a current spike `h_pre = 8`, the saved FP8 `h_pos`
    must decode to 8 (pre-fix: clipped at `2.2`, so `dh = 4.4` vs true `16`)."""
    R, C = 256, 512
    h = torch.full((R, C), 0.5, device="cuda", dtype=torch.bfloat16)
    h[3, 7] = 8.0
    h[5, 9] = -3.0
    ring = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 1.0)
    ar, sar, ac, sac, sag, hpos, s_hpos = opt2._impl_opt2_relu2_save_fp8_hpos(
        h, ring, so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False
    )
    torch.cuda.synchronize()
    dec = hpos.float() * s_hpos
    assert abs(dec[3, 7].item() - 8.0) < 1e-6, dec[3, 7].item()
    assert dec[5, 9].item() == 0.0
    # No spike -> bit-identical to the historical formula (sqrt(1) * 2.2 / 448 > 0.5 / 448).
    h2 = torch.full((R, C), 0.5, device="cuda", dtype=torch.bfloat16)
    ring2 = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 1.0)
    *_, s2 = opt2._impl_opt2_relu2_save_fp8_hpos(h2, ring2, so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False)
    torch.cuda.synchronize()
    assert s2.item() == torch.tensor(2.2 / 448.0, dtype=torch.float32).item()
    # #1053-7: +Inf / NaN in the CURRENT h_pre propagates (NaN decode scale), payload keeps the ReLU mask.
    for bad in (float("inf"), float("nan")):
        h3 = h.clone()
        h3[7, 1] = bad
        ring3 = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 1.0)
        *_, hp3, s3 = opt2._impl_opt2_relu2_save_fp8_hpos(h3, ring3, so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False)
        torch.cuda.synchronize()
        assert torch.isnan(s3).all()
        assert hp3.view(torch.uint8)[5, 9].item() == 0 and hp3.view(torch.uint8)[3, 7].item() != 0
    # Backward dh from the saved payload equals the true ReLU^2 derivative at the spike.
    da = torch.ones((R, C), device="cuda", dtype=torch.bfloat16)
    dh_true = torch.where(h.float() > 0, da.float() * 2.0 * h.float(), torch.zeros_like(da, dtype=torch.float32))
    dh_saved = torch.where(hpos.view(torch.uint8) != 0, da.float() * (2.0 * s_hpos) * hpos.float(), torch.zeros_like(dh_true))
    assert abs(dh_saved[3, 7].item() - dh_true[3, 7].item()) < 1e-5


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1266_relu2_save_sr_col_bit_exact_vs_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    """opt2's own relu2 kernel with SR_COL must match upstream's fm=1 single-load col SR stream bit-exactly."""
    if not hasattr(so_nv4m, "set_nvfp4_fwd_col_sr"):
        pytest.skip("pre-Gen-10 upstream")
    monkeypatch.setattr(so_nv4m, "_next_sr_seed", lambda: 0x1357ACE)
    torch.manual_seed(9)
    h = torch.randn((2048, 1024), device="cuda", dtype=torch.bfloat16)
    e = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    rr = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    rg = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    ref = so_nv4m._nvfp4_single_load_delayed_v1(h, e, rr, so_nv4m.SITE_A, 1.5, 1, True, False, True, 0, True, True, False, True)
    ar, sar, ac, sac, sag, hp, sh = opt2._impl_opt2_relu2_save_fp8_hpos(h, rg, so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False, True)
    for got, exp in zip((ar, sar, ac, sac, sag), ref):
        assert torch.equal(got.view(torch.uint8) if got.dtype != torch.float32 else got, exp.view(torch.uint8) if exp.dtype != torch.float32 else exp)
    assert torch.equal(rg, rr)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1276_opt2_non_rht_zero_spills(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1276: `_triton_opt2_relu2_save_fp8_128x128_kernel` with `use_rht=False` must compile with `0` spills (`nw=16`) and bit-exact NVFP4 parity."""
    torch.manual_seed(1276)
    h = torch.randn((260, 256), device="cuda", dtype=torch.bfloat16) * 0.8
    e = torch.empty((0,), device="cuda", dtype=torch.bfloat16)
    for use_rht in (False, True):
        for save_hpos in (False, True):
            for sr_col in (False, True):
                monkeypatch.setattr(so_nv4m, "_next_sr_seed", lambda: 0x2468ACE)
                rr = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
                rg = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
                ref = so_nv4m._nvfp4_single_load_delayed_v1(h, e, rr, so_nv4m.SITE_A, 1.5, 1, use_rht, False, True, 0, True, True, False, **({"use_sr_col": True} if sr_col else {}))
                ar, sar, ac, sac, sag, _, _ = opt2._impl_opt2_relu2_save_fp8_hpos(h, rg, so_nv4m.SITE_A, 1.5, 2.2, use_rht, True, True, save_hpos, False, sr_col)
                for got, exp in zip((ar, sar, ac, sac, sag), ref):
                    assert torch.equal(got.view(torch.uint8) if got.dtype != torch.float32 else got, exp.view(torch.uint8) if exp.dtype != torch.float32 else exp), (use_rht, save_hpos, sr_col)
                assert torch.equal(rg, rr)

    compiled = opt2.get_gluon_opt2_compiled_kernels()
    non_rht = [k for k in compiled if isinstance(k, tuple) and k and k[0] == "opt2_relu2_triton_128" and k[3] is False]
    assert len(non_rht) >= 4, non_rht
    for k, ck in compiled.items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"
        assert int(getattr(ck.metadata, "shared", 0)) <= 64 * 1024, f"SMEM cap exceeded in {k}: {ck.metadata.shared}"


def test_audit_1402_opt2_threads_is_weight_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1402 / #1266 [A01]: `opt2` MLP forward must pass `is_weight=True` on `SITE_W1` and `SITE_W2`."""
    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _zeros_nvfp4_mm)
    seen: dict[int, bool] = {}
    orig = g_sm103._impl_gluon_nvfp4_quant_delayed

    def _spy(xx, da, rr, site, *rest):
        is_w = bool(rest[10]) if len(rest) >= 11 else False
        seen[int(site)] = is_w
        return orig(xx, da, rr, site, *rest)

    monkeypatch.setattr(g_sm103, "_impl_gluon_nvfp4_quant_delayed", lambda *a: _spy(*a))
    ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    x = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(128, dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(256, 128, dtype=torch.float32) * 0.1).requires_grad_(True)
    w2 = (torch.randn(128, 256, dtype=torch.float32) * 0.1).requires_grad_(True)
    opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(x, res, nw, w1, w2, amax_ring=ring)
    assert seen.get(so_nv4m.SITE_W1) is True and seen.get(so_nv4m.SITE_W2) is True, seen


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1402_opt2_gpu_sr_seed_zero_spills(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1402: `opt2` `128x128` ReLU^2 (`SR_COL`) and `56k` Dual-TMA `dh_fp8_hpos` (`USE_SR`) honor `USE_GPU_SEED` with `0` spills."""
    gpu_seed_buf = (
        so_nv4m._get_gpu_sr_seed_buf(torch.device("cuda", torch.cuda.current_device()))
        if hasattr(so_nv4m, "_get_gpu_sr_seed_buf")
        else torch.zeros((1,), device="cuda", dtype=torch.int32)
    )
    if not hasattr(so_nv4m, "_get_gpu_sr_seed_buf"):
        monkeypatch.setattr(so_nv4m, "_get_gpu_sr_seed_buf", lambda _dev, _b=gpu_seed_buf: _b, raising=False)

    host_seed = 0x1357ACE
    gpu_val = 0x2468BD0
    monkeypatch.setattr(so_nv4m, "_next_sr_seed", lambda: host_seed)

    # 1) Forward `opt2` ReLU^2 + SR_COL with non-zero GPU SR seed buffer:
    h = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.8
    r1 = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    r2 = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    gpu_seed_buf.fill_(gpu_val)
    got_f = opt2._impl_opt2_relu2_save_fp8_hpos(h, r1, so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False, True)
    gpu_seed_buf.zero_()
    monkeypatch.setattr(so_nv4m, "_next_sr_seed", lambda: host_seed ^ gpu_val)
    exp_f = opt2._impl_opt2_relu2_save_fp8_hpos(h, r2, so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False, True)
    for g_t, e_t in zip(got_f[:5], exp_f[:5]):
        assert torch.equal(g_t.view(torch.uint8), e_t.view(torch.uint8))

    # 2) Backward `opt2` `56k` Dual-TMA `dh_fp8_hpos` with non-zero GPU SR seed buffer:
    da = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.5
    hpos_fp8, s_hpos = got_f[5], got_f[6]
    rb1 = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    rb2 = _seed_ring(torch.zeros((8, 6), device="cuda", dtype=torch.int32), 2.0)
    monkeypatch.setattr(so_nv4m, "_next_sr_seed", lambda: host_seed)
    gpu_seed_buf.fill_(gpu_val)
    got_b = opt2._impl_opt2_dh_fp8_hpos(hpos_fp8, s_hpos, da, rb1, so_nv4m.SITE_DH, 2.5, True, True, True, 0, True, True, False)
    gpu_seed_buf.zero_()
    exp_b = opt2._impl_opt2_dh_fp8_hpos(hpos_fp8, s_hpos, da, rb2, so_nv4m.SITE_DH, 2.5, True, True, False, host_seed ^ gpu_val, True, True, False)
    for g_t, e_t in zip(got_b, exp_b):
        assert torch.equal(g_t.view(torch.uint8), e_t.view(torch.uint8))

    for k, ck in opt2.get_gluon_opt2_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"
        assert int(getattr(ck.metadata, "shared", 0)) <= 64 * 1024, f"SMEM cap exceeded in {k}: {ck.metadata.shared}"


def test_audit_1524_opt2_ckpt_replay_and_guards_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1524-2/#1524-3/#1524-7: `opt2` tags, OOB `ValueError` guards, and CPU checkpoint replay exactness."""
    assert torch.Tag.nondeterministic_seeded in torch.ops.gb300_gluon_opt2.nvfp4_relu2_save_fp8_hpos_sm103_v1.default.tags
    assert torch.Tag.nondeterministic_seeded in torch.ops.gb300_gluon_opt2.nvfp4_dh_fp8_hpos_sm103_v1.default.tags

    with pytest.raises(ValueError):
        opt2._impl_opt2_relu2_save_fp8_hpos(
            torch.randn((64, 128), dtype=torch.bfloat16),
            torch.zeros((64, 1), dtype=torch.int32),
            so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False, False,
        )
    with pytest.raises(ValueError):
        opt2._impl_opt2_dh_fp8_hpos(
            torch.zeros((32, 128), dtype=torch.float8_e4m3fn),
            torch.ones((1,), dtype=torch.float32),
            torch.randn((64, 128), dtype=torch.bfloat16),
            _seed_ring(torch.zeros((8, 6), dtype=torch.int32), 2.0),
            so_nv4m.SITE_DH, 2.5, True, False, False, 0, True, True, False,
        )

    def _cpu_dequant_nvfp4_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
        b_row = b_fp4_t.view(torch.uint8).t().contiguous().view(torch.float4_e2m1fn_x2)
        a_dq = so_nv4m.dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob, use_rht=False)
        b_dq = so_nv4m.dequantize_nvfp4_reference(b_row, sb_blk, sb_glob, use_rht=False)
        return (a_dq @ b_dq.t()).to(dtype=output_dtype)

    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _cpu_dequant_nvfp4_mm)

    torch.manual_seed(1524)
    x = torch.randn((2, 32, 128), dtype=torch.bfloat16)
    res = torch.randn((2, 32, 128), dtype=torch.bfloat16)
    nw = torch.ones((128,), dtype=torch.float32)
    w1 = torch.randn((256, 128), dtype=torch.float32) * 0.05
    w2 = torch.randn((128, 256), dtype=torch.float32) * 0.05
    dy = torch.randn((2, 32, 128), dtype=torch.bfloat16) * 0.1

    def _run(use_ck: bool):
        so_nv4m.seed_nvfp4_sr_rank(0, 321)
        ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
        xi = x.clone().requires_grad_(True)
        ri = res.clone().requires_grad_(True)
        nwi = nw.clone().requires_grad_(True)
        w1i = w1.clone().requires_grad_(True)
        w2i = w2.clone().requires_grad_(True)

        def _f(xb, rb):
            return opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xb, rb, nwi, w1i, w2i, amax_ring=ring, use_bwd_sr=True)[1]

        y = _torch_ckpt(_f, xi, ri, use_reentrant=False) if use_ck else _f(xi, ri)
        y.backward(dy)
        return y.detach(), xi.grad.clone(), nwi.grad.clone(), w1i.grad.clone(), w2i.grad.clone()

    for rt, ct in zip(_run(False), _run(True)):
        assert torch.equal(rt, ct)


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1524_opt2_ckpt_gpu_seed_and_fp16_spills() -> None:
    """#1524-2/#1524-3/#1541: `opt2` cold & warm `checkpoint(use_reentrant=False)` stays bit-exact even when
    later layers advance `_GPU_SR_SEED_BUF`, and FP16 RTN `opt2` forward compiles with `0` spills."""
    dev = torch.device("cuda", torch.cuda.current_device())
    ring_fp16 = _seed_ring(torch.zeros((8, 6), device=dev, dtype=torch.int32), 2.0)
    h_fp16 = torch.randn((129, 128), device=dev, dtype=torch.float16)[1:]
    opt2._impl_opt2_relu2_save_fp8_hpos(h_fp16, ring_fp16, so_nv4m.SITE_A, 1.5, 2.2, True, True, True, False, False, False)

    g = torch.Generator(device=dev).manual_seed(1525)
    x = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g)
    res = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    nw = 1.0 + 0.1 * torch.randn((128,), device=dev, dtype=torch.float32, generator=g)
    w1 = torch.randn((256, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    w2 = torch.randn((128, 256), device=dev, dtype=torch.float32, generator=g) * 0.05
    dy = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.1
    other_ring = _seed_ring(torch.zeros((8, 6), device=dev, dtype=torch.int32), 2.0)

    for seeded in (False, True):
        def _run(use_ck: bool):
            so_nv4m.seed_nvfp4_sr_rank(0, 555)
            ring = _seed_ring(so_nv4m.create_nvfp4_amax_ring(dev), 2.0) if seeded else so_nv4m.create_nvfp4_amax_ring(dev)
            xi = x.clone().requires_grad_(True)
            ri = res.clone().requires_grad_(True)
            nwi = nw.clone().requires_grad_(True)
            w1i = w1.clone().requires_grad_(True)
            w2i = w2.clone().requires_grad_(True)

            def _f(xb, rb):
                return opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xb, rb, nwi, w1i, w2i, amax_ring=ring, use_bwd_sr=True)[1]

            y = _torch_ckpt(_f, xi, ri, use_reentrant=False) if use_ck else _f(xi, ri)
            g_sm103._exec_nvfp4_rotate_ring(other_ring)
            y.backward(dy)
            torch.cuda.synchronize()
            return y.detach(), xi.grad.clone(), nwi.grad.clone(), w1i.grad.clone(), w2i.grad.clone()

        for idx_t, (rt, ct) in enumerate(zip(_run(False), _run(True))):
            assert torch.equal(rt, ct), f"opt2 ckpt seeded={seeded} idx={idx_t}"

    for k, ck in opt2.get_gluon_opt2_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"


def test_audit_1615_1617_1627_1631_opt2_cpu_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close #1615, #1617-3,6, #1627/#1629, #1631-1, & #1580-1 for `gluon_nvfp4_fp8_hpre_opt2` on CPU."""
    import pickle

    assert opt2._opt2_int_spec_tag(16) != opt2._opt2_int_spec_tag(1 << 31)
    opt2._OPT2_EMPTY_SENTINELS.clear()
    with torch.inference_mode():
        s_inf = opt2._opt2_empty_sentinel(torch.device("cpu"), torch.bfloat16)
    assert not s_inf.is_inference()

    model = _build_mini_trunk(kinds=("H", "G"), d_model=256, d_ff=512, device="cpu")
    g_sm103.patch_trunk_gluon_sm103(model)
    opt2.patch_trunk_gluon_opt2_fp8_hpre(model, save_hpre_fp8=True)
    m_rt = pickle.loads(pickle.dumps(model))
    assert getattr(m_rt[0], "_gluon_opt2_blk_patched", False)
    # Non-LIFO unpatch inner Gluon first, then outer Opt2:
    assert g_sm103.unpatch_trunk_gluon_sm103(model)["blocks_unpatched"] == 2
    assert getattr(model[0], "_gluon_opt2_blk_patched", False)
    assert opt2.unpatch_trunk_gluon_opt2_fp8_hpre(model)["blocks_unpatched"] == 2
    assert "_apply_norm2_mlp_pair" not in model[0].__dict__

    def _cpu_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
        a_f = so_nv4m.dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob, use_rht=False)
        b_f = so_nv4m.dequantize_nvfp4_reference(b_fp4_t.t().contiguous(), sb_blk, sb_glob, use_rht=False)
        return (a_f @ b_f.t()).to(dtype=output_dtype)

    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _cpu_mm)
    monkeypatch.setattr(so_nv4m, "_FWD_COL_SR_ENABLED", True, raising=False)

    g = torch.Generator().manual_seed(162702)
    x0 = torch.randn((2, 16, 64), dtype=torch.bfloat16, generator=g)
    r0 = torch.randn((2, 16, 64), dtype=torch.bfloat16, generator=g) * 0.5
    nw0 = 1.0 + 0.1 * torch.randn((64,), dtype=torch.float32, generator=g)
    w10 = torch.randn((128, 64), dtype=torch.float32, generator=g) * 0.05
    w20 = torch.randn((64, 128), dtype=torch.float32, generator=g) * 0.05
    dy0 = torch.randn((2, 16, 64), dtype=torch.bfloat16, generator=g) * 0.1

    for seeded in (False, True):
        def _run_opt2_comp(use_ck: bool):
            so_nv4m.seed_nvfp4_sr_rank(0, 1628)
            ring = _seed_ring(so_nv4m.create_nvfp4_amax_ring(torch.device("cpu")), 2.0) if seeded else so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
            xi = x0.clone().requires_grad_(True)
            ri = r0.clone().requires_grad_(True)
            nwi = nw0.clone().requires_grad_(True)
            w1i = w10.clone().requires_grad_(True)
            w2i = w20.clone().requires_grad_(True)

            def _body(xb, rb):
                return torch.sin(
                    opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(
                        xb * 1.0, rb, nwi, w1i, w2i, amax_ring=ring, use_bwd_sr=True
                    )[1].float()
                )

            cfn = torch.compile(
                (lambda a, b: _torch_ckpt(_body, a, b, use_reentrant=False)) if use_ck else _body,
                backend="aot_eager",
                fullgraph=True,
            )
            out = cfn(xi, ri)
            out.sum().backward()
            return out.detach(), xi.grad.clone(), w1i.grad.clone(), w2i.grad.clone(), int(so_nv4m._SR_STEP_COUNTER)

        ref_o = _run_opt2_comp(False)
        got_o = _run_opt2_comp(True)
        assert ref_o[4] == got_o[4], f"Opt2 compiled ckpt redrew SR seeds: seeded={seeded}"
        for idx_t in range(4):
            assert torch.equal(ref_o[idx_t], got_o[idx_t]), f"Opt2 compiled ckpt mismatch seeded={seeded} idx={idx_t}"


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_audit_1615_1627_opt2_compiled_ckpt_and_inference_mode() -> None:
    """Live GB300 GPU verification of `torch.compile(fullgraph=True)` + `checkpoint(use_reentrant=False)` & `inference_mode` on Option-2."""
    dev = torch.device("cuda", torch.cuda.current_device())
    opt2.clear_gluon_opt2_caches()

    g = torch.Generator(device=dev).manual_seed(1630)
    xg = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g)
    rg = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    nwg = 1.0 + 0.1 * torch.randn((128,), device=dev, dtype=torch.float32, generator=g)
    w1g = torch.randn((256, 128), device=dev, dtype=torch.float32, generator=g) * 0.05
    w2g = torch.randn((128, 256), device=dev, dtype=torch.float32, generator=g) * 0.05
    dyg = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, generator=g) * 0.1

    with torch.inference_mode():
        _ = opt2._opt2_get_q64_tma_desc(dev)
        _ = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xg, rg, nwg, w1g, w2g, amax_ring=None, use_bwd_sr=False)

    for seeded in (False, True):
        def _run_gpu_opt2_comp(use_ck: bool):
            so_nv4m.seed_nvfp4_sr_rank(0, 1630)
            ring_k = _seed_ring(so_nv4m.create_nvfp4_amax_ring(dev), 2.0) if seeded else so_nv4m.create_nvfp4_amax_ring(dev)
            xi = xg.clone().requires_grad_(True)
            ri = rg.clone().requires_grad_(True)
            nwi = nwg.clone().requires_grad_(True)
            w1i = w1g.clone().requires_grad_(True)
            w2i = w2g.clone().requires_grad_(True)

            def _body(xb, rb):
                return opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(
                    xb, rb, nwi, w1i, w2i, amax_ring=ring_k, use_bwd_sr=True
                )[1]

            cfn = torch.compile(
                (lambda a, b: _torch_ckpt(_body, a, b, use_reentrant=False)) if use_ck else _body,
                fullgraph=True,
            )
            y = cfn(xi, ri)
            y.backward(dyg)
            torch.cuda.synchronize()
            return y.detach(), xi.grad.clone(), nwi.grad.clone(), w1i.grad.clone(), w2i.grad.clone(), int(so_nv4m._SR_STEP_COUNTER)

        ref_g = _run_gpu_opt2_comp(False)
        got_g = _run_gpu_opt2_comp(True)
        assert ref_g[5] == got_g[5], f"GPU Opt2 compiled ckpt redrew SR seeds: seeded={seeded}"
        for idx_t in range(5):
            assert torch.equal(ref_g[idx_t], got_g[idx_t]), f"GPU Opt2 compiled ckpt mismatch seeded={seeded} idx={idx_t}"

    for k, ck in opt2.get_gluon_opt2_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"


# =============================================================================
# v3 Audit Closure Suite (#1694 + #1704 + #1733/#1736)
# =============================================================================

def _ptxas_sm103_worker_opt2(task: tuple) -> str | None:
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
    jf = getattr(opt2, kname)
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
                dt_m = {"fp32": torch.float32, "u16": torch.uint16, "u32": torch.uint32, "i32": torch.int32}[a[1]]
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


def test_1704_opt2_offline_sm103a_ptxas_zero_spills_cpu() -> None:
    """#1704-1: Offline `sm_103a` `ptxas-blackwell` audit (`0/0 B` spills under BOTH `-O3` & `--regAllocOptLevel=2`)
    across all 36 `_triton_opt2_relu2_save_fp8_128x128_kernel` dtypes/modes (incl. `*fp32, USE_RHT=True, SAVE_HPOS=True`!)
    and all 6 `_gluon_opt2_dh_fp8_hpos_dualtma_56k_kernel` modes."""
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
    for dt in ("*bf16", "*fp16", "*fp32"):
        for use_rht in (False, True):
            for save_hpos in (False, True):
                for sr_col in (False, True):
                    for use_gpu in ((False, True) if sr_col else (False,)):
                        nw = 16 if (not use_rht) else (8 if (save_hpos and dt == "*fp32") else 4)
                        maxnreg = 168 if (nw == 4 and (not save_hpos) and (not sr_col) and dt != "*fp16") else None
                        sig_l = [dt, "*bf16" if use_rht else dt, "*fp8e4nv", "*i32", "*i32", "*fp32", "*fp32", dt if save_hpos else "*fp32", "*u16", "*u32", "*u16", "*u32", "*i32", "i32", "i32", "i32", "i32", "i32", "fp32", "fp32", "i32"]
                        ce = dict(USE_RHT=use_rht, USE_PTX=True, NEED_ROW=True, NEED_COL=True, SAVE_HPOS=save_hpos, TRACK_NEXT_AMAX=True, SR_COL=sr_col, USE_GPU_SEED=use_gpu)
                        tasks.append(("triton", f"opt2_relu2_{dt}_{use_rht}_{save_hpos}_{sr_col}_{use_gpu}", "_triton_opt2_relu2_save_fp8_128x128_kernel", (sig_l, ce, (0, 1, 2, 8, 9, 10, 11, 13, 14, 15), nw, maxnreg, 64 * 1024)))
    for use_sr in (False, True):
        for use_gpu in ((False, True) if use_sr else (False,)):
            for need_col in (False, True):
                a_s = [("td", "fp8", (128, 128), (128, 128)), ("td", "bf16", (128, 128), (128, 128)), ("td", "bf16", (64, 64), (64, 64)), ("ptr", "fp32"), ("ptr", "u16"), ("ptr", "u32"), ("ptr", "u16"), ("ptr", "u32"), ("ptr", "i32"), ("ptr", "i32"), ("ptr", "fp32"), 128, 128, 1, 1, 2, 2, 0.25, 123, ("ptr", "i32")]
                kw = dict(USE_SR=use_sr, NEED_ROW=True, NEED_COL=need_col, TRACK_NEXT_AMAX=True, USE_GPU_SEED=use_gpu, num_warps=4, maxnreg=128)
                tasks.append(("gluon", f"opt2_dh56k_{use_sr}_{use_gpu}_{need_col}", "_gluon_opt2_dh_fp8_hpos_dualtma_56k_kernel", (a_s, kw, 64 * 1024)))

    with ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("spawn")) as ex:
        errs = [e for e in ex.map(_ptxas_sm103_worker_opt2, tasks) if e is not None]
    assert not errs, "\n".join(errs)


def test_v3_audit_1694_1704_opt2_cpu_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU + `aot_eager` regression suite for `gluon_nvfp4_fp8_hpre_opt2`: #1694-2a, #1694-5e, #1694-6, & #1733-6."""

    def _cpu_mm(a_fp4, sa_blk, sa_glob, b_fp4_t, sb_blk, sb_glob, *, output_dtype=torch.bfloat16):
        b_row = b_fp4_t.view(torch.uint8).t().contiguous().view(torch.float4_e2m1fn_x2)
        a_f = so_nv4m.dequantize_nvfp4_reference(a_fp4, sa_blk, sa_glob, use_rht=False)
        b_f = so_nv4m.dequantize_nvfp4_reference(b_row, sb_blk, sb_glob, use_rht=False)
        return (a_f @ b_f.t()).to(dtype=output_dtype)

    monkeypatch.setattr(g_sm103, "_nvfp4_scaled_mm_fast", _cpu_mm)

    g = torch.Generator().manual_seed(1704)
    x1 = torch.randn((2, 16, 128), dtype=torch.bfloat16, generator=g, requires_grad=True)
    x2 = torch.randn((2, 16, 128), dtype=torch.bfloat16, generator=g, requires_grad=True)
    r1 = torch.randn((2, 16, 128), dtype=torch.bfloat16, generator=g, requires_grad=True)
    nw = torch.ones((128,), dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn((256, 128), dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)
    w2 = (torch.randn((128, 256), dtype=torch.float32, generator=g) * 0.05).requires_grad_(True)

    # 1. #1694-2a: Shared `amax_ring` in-graph 2-call + `retain_graph=True` + `use_reentrant=True` ckpt
    ring = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    torch._dynamo.reset()

    @torch.compile(backend="aot_eager", fullgraph=True)
    def _opt2_two(a, b, r):
        y1 = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(a, r, nw, w1, w2, amax_ring=ring, use_bwd_sr=True)[1]
        y2 = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(b, y1, nw, w1, w2, amax_ring=ring, use_bwd_sr=True)[1]
        return y2

    with torch._functorch.config.patch(donated_buffer=False):
        loss0 = _opt2_two(x1, x2, r1).float().sum()
        loss0.backward()
        assert int(ring[so_nv4m.SITE_DH, 4].item()) > 0
        loss = _opt2_two(x1, x2, r1).float().sum()
        loss.backward(retain_graph=True)
        loss.backward()
        assert x1.grad is not None and int(ring[so_nv4m.SITE_DH, 5].item()) > 0

    ring_re = so_nv4m.create_nvfp4_amax_ring(torch.device("cpu"))
    yr = _torch_ckpt(
        lambda a, b: opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(a, b, nw, w1, w2, amax_ring=ring_re, use_bwd_sr=True)[1],
        x1.detach().clone().requires_grad_(True), r1.detach().clone().requires_grad_(True), use_reentrant=True,
    )
    yr.float().sum().backward()
    assert so_nv4m._is_ring_site_seeded(ring_re, so_nv4m.SITE_DH)

    # 2. #1694-5e: Mixed `(bf16=1.0, fp32=16777216.0)` -> `x_sum == 16777217.0` + exact FP32 `grad_x_sum`
    xb = torch.ones((2, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    rf = torch.full((2, 4, 128), 16777216.0, dtype=torch.float32, requires_grad=True)
    xs_o, ym_o = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xb, rf, nw.detach(), w1.detach(), w2.detach(), amax_ring=None, use_rht=False)
    assert xs_o.dtype == torch.float32 and (xs_o == 16777217.0).all()
    torch.autograd.backward([xs_o, ym_o], [torch.full_like(xs_o, 1.0 + 2**-20), torch.zeros_like(ym_o)])
    assert rf.grad is not None and rf.grad.dtype == torch.float32 and (rf.grad == (1.0 + 2**-20)).all()

    # 3. #1694-6 & #1733-6: Global hooks, `DataParallel._replicate_for_data_parallel()`, & atomic 2-phase `unpatch`
    trunk = _build_mini_trunk(kinds=("A",), d_model=128, d_ff=256, device="cpu")
    opt2.patch_trunk_gluon_opt2_fp8_hpre(trunk, save_hpre_fp8=True)
    blk = trunk[0]
    seen_h: list[str] = []
    gh = nn.modules.module.register_module_forward_hook(lambda m, _i, _o: seen_h.append(type(m).__name__))
    try:
        _ = blk._apply_norm2_mlp_pair(torch.randn((2, 8, 128), dtype=torch.bfloat16), torch.randn((2, 8, 128), dtype=torch.bfloat16), 0.0)
    finally:
        gh.remove()
    assert "RMSNorm" in seen_h and "VOSMLP" in seen_h

    rep = blk._replicate_for_data_parallel()
    rep.norm2 = copy.deepcopy(blk.norm2)
    rep.mlp = copy.deepcopy(blk.mlp)
    with torch.no_grad():
        blk.mlp.w1.weight.zero_()
        rep.mlp.w1.weight.fill_(0.5)
        rep.mlp.w2.weight.fill_(0.5)
    _, yo0 = blk._apply_norm2_mlp_pair(torch.ones((1, 4, 128), dtype=torch.bfloat16), torch.zeros((1, 4, 128), dtype=torch.bfloat16), 0.0)
    _, yo1 = rep._apply_norm2_mlp_pair(torch.ones((1, 4, 128), dtype=torch.bfloat16), torch.zeros((1, 4, 128), dtype=torch.bfloat16), 0.0)
    assert float(yo0.abs().max().item()) == 0.0 and float(yo1.abs().max().item()) > 0.0

    sv = blk._apply_norm2_mlp_pair
    blk._apply_norm2_mlp_pair = lambda *a, **k: sv(*a, **k)  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Cannot unpatch"):
        opt2.unpatch_trunk_gluon_opt2_fp8_hpre(trunk)
    assert getattr(blk, "_gluon_opt2_blk_patched", False)
    blk._apply_norm2_mlp_pair = sv  # type: ignore[method-assign]
    assert opt2.unpatch_trunk_gluon_opt2_fp8_hpre(trunk)["blocks_unpatched"] == 1
    assert "_replicate_for_data_parallel" not in blk.__dict__


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_v3_audit_1694_1704_opt2_regressions() -> None:
    """Live NVIDIA GB300 GPU verification of #1704-1 (`*fp32, SAVE_HPOS=True`), #1704-2 (`da` & `float64`), & #1694-2a."""
    dev = torch.device("cuda", torch.cuda.current_device())

    # 1. #1704-1: Live GPU launch of `_triton_opt2_relu2_save_fp8_128x128_kernel` on `*fp32, USE_RHT=True, SAVE_HPOS=True`
    r_f32 = _seed_ring(torch.zeros((8, 6), device=dev, dtype=torch.int32), 2.0)
    h_f32 = torch.randn((256, 256), device=dev, dtype=torch.float32) * 0.5
    o_f32 = opt2._impl_opt2_relu2_save_fp8_hpos(h_f32, r_f32, so_nv4m.SITE_A, 1.5, 2.2, True, True, True, True, False, False)
    torch.cuda.synchronize()
    assert o_f32[5].shape == (256, 256)

    # 2. #1704-2: Backward `_opt2_dh_fp8_hpos_op` & `_exec_opt2_dh_fp8_hpos` MUST NOT downcast FP32 `da=80000.0` under FP16 autocast!
    da_big = torch.full((256, 256), 80000.0, device=dev, dtype=torch.float32)
    hpos_1 = torch.ones((256, 256), device=dev, dtype=torch.float8_e4m3fn)
    sh_1 = torch.ones((1,), device=dev, dtype=torch.float32)
    r_dh = torch.zeros((8, 6), device=dev, dtype=torch.int32)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        dh_op = opt2._opt2_dh_fp8_hpos_op(hpos_1, sh_1, da_big, r_dh.clone(), so_nv4m.SITE_DH, 2.5, True, False, False, 0, True, True, True)
        dh_ex = opt2._exec_opt2_dh_fp8_hpos(hpos_1, sh_1, da_big, r_dh.clone(), so_nv4m.SITE_DH, 2.5, True, False, False, 0, True, True, True)
        h_f64 = torch.full((128, 128), 300.0, device=dev, dtype=torch.float64)
        o_f64 = opt2._opt2_relu2_save_fp8_hpos_op(h_f64, r_dh.clone(), so_nv4m.SITE_A, 1.5, 2.2, True, True, False, True, True)
    assert torch.isfinite(dh_op[4]).all() and float(dh_op[4].item()) > 100.0
    assert torch.isfinite(dh_ex[4]).all() and float(dh_ex[4].item()) > 100.0
    assert torch.isfinite(o_f64[4]).all() and float(o_f64[4].item()) > 100.0

    # 3. #1694-2a + #1733-5 (`_neg_view`) on GPU:
    torch._dynamo.reset()
    ring_i = so_nv4m.create_nvfp4_amax_ring(dev)
    x_a = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_b = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    r_a = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    nw_a = torch.ones((128,), device=dev, dtype=torch.float32, requires_grad=True)
    w1_a = (torch.randn((256, 128), device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)
    w2_a = (torch.randn((128, 256), device=dev, dtype=torch.float32) * 0.05).requires_grad_(True)

    @torch.compile(fullgraph=True)
    def _gpu_opt2_two(a, b, r):
        y1 = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(a, r, nw_a, w1_a, w2_a, amax_ring=ring_i, use_bwd_sr=True)[1]
        return opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(b, y1, nw_a, w1_a, w2_a, amax_ring=ring_i, use_bwd_sr=True)[1]

    with torch._functorch.config.patch(donated_buffer=False):
        lv0 = _gpu_opt2_two(x_a, x_b, r_a).float().sum()
        lv0.backward()
        lv = _gpu_opt2_two(x_a, x_b, r_a).float().sum()
        lv.backward(retain_graph=True)
        lv.backward()
    torch.cuda.synchronize()
    assert x_a.grad is not None and int(ring_i[so_nv4m.SITE_DH, 5].item()) > 0

    pos_h = torch.ones((256, 256), device=dev, dtype=torch.bfloat16) * 2.0
    neg_h = torch.ops.aten._neg_view.default(pos_h)
    o_neg = opt2._impl_opt2_relu2_save_fp8_hpos(neg_h, r_f32, so_nv4m.SITE_A, 1.5, 2.2, True, True, False, True, False, False)
    assert (o_neg[5].view(torch.uint8) == 0).all()

    for k, ck in opt2.get_gluon_opt2_compiled_kernels().items():
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Spills in {k}: {ck.n_spills}"


def test_v4_audit_1882_1891_opt2_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1882-3d, 5a, 5b, 7b, 7c + #1891/#1922-4:
    - FP64 `1e25` overflow-safe RMSNorm + backward in `gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp`.
    - `FakeTensor(device="cuda:1", requires_grad=True)` bypasses C++ `THPFunction_apply` (`0` `SIGABRT` on 1-GPU host,
      `0` `UserWarning`s) + CPU `FakeTensor` `create_graph=True`."""
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(
        g_sm103,
        "_nvfp4_scaled_mm_fast",
        lambda a, sa, sg, bt, sb, sbg, *, output_dtype=torch.bfloat16: torch.zeros(
            (a.shape[0], bt.shape[1]), device=a.device, dtype=output_dtype
        ),
    )
    x64 = torch.full((4, 128), 1e25, dtype=torch.float64, requires_grad=True)
    r64 = torch.zeros((4, 128), dtype=torch.float64, requires_grad=True)
    nw64 = torch.ones((128,), dtype=torch.float64, requires_grad=True)
    w1_64 = (torch.ones((256, 128), dtype=torch.float64) * 0.01).requires_grad_(True)
    w2_64 = (torch.ones((128, 256), dtype=torch.float64) * 0.01).requires_grad_(True)
    xs64, yo64 = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(x64, r64, nw64, w1_64, w2_64)
    assert torch.isfinite(yo64).all()
    ((xs64 * 1e-25).sum() + yo64.sum()).backward()
    assert torch.isfinite(x64.grad).all() and torch.isfinite(nw64.grad).all()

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
                fring = torch.zeros((5, 6), device=d_fk, dtype=torch.int32)
                xs_f, yo_f = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(fx, fr, fnw, fw1, fw2, amax_ring=fring)
                assert "FnBackward" not in str(yo_f.grad_fn)
                if dev_s == "cpu":
                    torch.autograd.grad(xs_f.sum() + yo_f.sum(), (fx, fr, fnw, fw1, fw2), create_graph=True)


def test_v5_audit_1992_1993_opt2_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1992 [P1-6, P1-8] + #1993 [P1-C1, P1-C2, P1-C3, P1-C4] for `gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp`."""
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

    # 1. [P1-8a] & [P1-C3]: M == 0 (0, 128) residual autograd.grad
    x0 = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
    r0 = torch.empty((0, 128), dtype=torch.bfloat16, requires_grad=True)
    nw0 = torch.ones((128,), dtype=torch.float32, requires_grad=True)
    w1_0 = torch.randn((256, 128), dtype=torch.bfloat16, requires_grad=True)
    w2_0 = torch.randn((128, 256), dtype=torch.bfloat16, requires_grad=True)
    xs0, _ = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(x0, r0, nw0, w1_0, w2_0)
    gx0, gr0 = torch.autograd.grad(xs0.sum(), (x0, r0))
    assert gx0.shape == (0, 128) and gr0.shape == (0, 128)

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
            urm = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=d_oob, dtype=torch.int32)
        xs_u, yo_u = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(ux, ur, unw, uw1, uw2, amax_ring=urm)
        assert xs_u.shape == (16, 128) and yo_u.shape == (16, 128)

        # 3. [P1-C2]: make_fx(tracing_mode="fake") emits capture_ring_handle & commit_bwd_ring (0 warnings)
        def _fx_opt2(xi, ri, nwi, w1i, w2i, rmi):
            xr = xi.detach().requires_grad_(True)
            rr = ri.detach().requires_grad_(True)
            nwr = nwi.detach().requires_grad_(True)
            w1r = w1i.detach().requires_grad_(True)
            w2r = w2i.detach().requires_grad_(True)
            xs_t, yo_t = opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xr, rr, nwr, w1r, w2r, amax_ring=rmi)
            return torch.autograd.grad(xs_t.sum() + yo_t.sum(), (xr, w1r, w2r))

        gm_o2 = make_fx(_fx_opt2, tracing_mode="fake")(
            torch.randn((16, 128), dtype=torch.bfloat16),
            torch.randn((16, 128), dtype=torch.bfloat16),
            torch.ones((128,), dtype=torch.float32),
            torch.randn((256, 128), dtype=torch.bfloat16),
            torch.randn((128, 256), dtype=torch.bfloat16),
            torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), dtype=torch.int32),
        )
        assert "capture_ring_handle_sm103_v1" in gm_o2.code and "commit_bwd_ring_sm103_v1" in gm_o2.code

        # 4. [P1-C1]: Simulated 1-GPU OOB cuda:1 make_fx never calls cuda.device(1) or poisons _GPU_SR_SEED_BUFS
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(torch.cuda, "is_available", lambda: True)
            mp_ctx.setattr(torch.cuda, "is_initialized", lambda: True)
            mp_ctx.setattr(torch.cuda, "device_count", lambda: 1)
            with FakeTensorMode(allow_non_fake_inputs=True):
                d1 = torch.device("cuda:1")
                make_fx(
                    lambda xi, ri, nwi, w1i, w2i: opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xi, ri, nwi, w1i, w2i),
                    tracing_mode="fake",
                )(
                    torch.randn((16, 128), device=d1, dtype=torch.bfloat16, requires_grad=True),
                    torch.randn((16, 128), device=d1, dtype=torch.bfloat16, requires_grad=True),
                    torch.ones((128,), device=d1, dtype=torch.float32, requires_grad=True),
                    torch.randn((256, 128), device=d1, dtype=torch.bfloat16, requires_grad=True),
                    torch.randn((128, 256), device=d1, dtype=torch.bfloat16, requires_grad=True),
                )
        assert not any(isinstance(v, FakeTensor) for v in getattr(so_nv4m, "_GPU_SR_SEED_BUFS", {}).values())


@pytest.mark.skipif(not HAS_GLUON, reason="Requires Blackwell sm_100+ CUDA + Triton 3.9 Gluon")
def test_gpu_v5_opt2_compiled_cudagraph_warm_slot5() -> None:
    """#1992 [P1-3]: Opt2 `torch.compile(fullgraph=True)` + `torch.cuda.CUDAGraph` replay updates warm `slot 5`."""
    dev = torch.device("cuda", torch.cuda.current_device())
    ring = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev, dtype=torch.int32)
    x = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn((128, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    rw = torch.ones((256,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn((256, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    comp = torch.compile(
        lambda xi, ri: opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(xi, ri, rw, w1, w2, eps=1e-6, amax_ring=ring),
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

    # #1996: default real-CUDA `make_fx(fn)` traces Opt2 custom ops (not eager fastpath)
    from torch.fx.experimental.proxy_tensor import make_fx

    gm_real = make_fx(
        lambda xi, ri, rwi, w1i, w2i, rmi: opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(
            xi, ri, rwi, w1i, w2i, eps=1e-6, amax_ring=rmi
        )
    )(x.detach(), res.detach(), rw.detach(), w1.detach(), w2.detach(), ring)
    assert "nvfp4_relu2_save_fp8_hpos_sm103_v1" in gm_real.code

    # #1999-[P1-1] (`aot_eager`) & #1999-[P1-2] (eager `CUDAGraph`) warm `slot 5`
    for is_aot in (False, True):
        ring_cg = torch.zeros((so_nv4m.NVFP4_RING_NUM_SITES, 6), device=dev, dtype=torch.int32)
        fn_step = (
            torch.compile(
                lambda xi, ri, rmi=ring_cg: opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(
                    xi, ri, rw, w1, w2, eps=1e-6, amax_ring=rmi
                ),
                backend="aot_eager",
                fullgraph=True,
            )
            if is_aot
            else (lambda xi, ri, rmi=ring_cg: opt2.gluon_opt2_add_rmsnorm_nvfp4_relu2_mlp(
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


