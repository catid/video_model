"""Regression & hardware-hygiene tests for Gen 10B Pass-2 kernel fixes (#1041 Lane 6).

Covers:
  1. [ASTRA-P1-9] MXFP8 ZeRO-1 owner (FP32 master) vs 7 peers (BF16 all-gathered FP32) weight parity
     in `fp8_linear.py` (Triton `_mxfp8_quant_swizzled_kernel`, PyTorch `_quantize_mxfp8_axis_pytorch`,
     `FP8Linear(recipe="mxfp8")`, and `nvfp4_qkv._exec_mxfp8_quant_swizzled`) + 0 spills.
  2. [ASTRA-P1-11] `vos_aug_triton.py` rectangular occluder (`_C_FLAG_OCC_BOX`) preserves all masks
     outside the drawn box and preserves all sibling/ignore/distractor labels untouched when `ob[12]==0`.
  3. [ASTRA-P2-14 / CARBON-P2-2] `vos_aug_triton.py` `b1_mo_paste` (`OV_FLAG_IS_MO_PASTE`) clears
     underlying base `ign_bit` and `dist_bit` strictly under pasted foreground pixels (`dm_center != 0`).
  4. Zero spills across `_mxfp8_quant_swizzled_kernel` (FP32 & BF16) and all `vos_aug_triton` kernels.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from second_opt.vos.data import pack_bitmasks
from second_opt.vos.fp8_linear import (
    FP8Config,
    FP8Linear,
    _mxfp8_quant_swizzled_kernel,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)
from second_opt.vos.vos_aug_triton import (
    CJ_STRIDE,
    FLAG_OCC_BOX,
    FLAG_OCC_BOX_SAME_BG,
    FLAG_ZERO_MASKS,
    MAX_OVERLAYS,
    OCC_BOX_STRIDE,
    OV_FLAG_IS_MO_PASTE,
    OV_FLAG_T0_GUARD,
    OV_STRIDE,
    _VOSAugScratch,
    inspect_vos_aug_triton_spills_and_smem,
    vos_aug_triton_forward,
    vos_aug_triton_run_stage1_from_meta,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _pack_torch(mask_f32: torch.Tensor) -> torch.Tensor:
    arr = (mask_f32.detach().cpu().numpy() > 0.5).astype(np.uint8)
    return torch.from_numpy(pack_bitmasks(arr)).to(device=mask_f32.device)


def _make_empty_meta(B: int, T: int, K: int, dev: torch.device) -> dict[str, torch.Tensor]:
    src_b = torch.arange(B, device=dev, dtype=torch.int32).view(B, 1).expand(B, T).contiguous()
    t_src = torch.arange(T, device=dev, dtype=torch.int32).view(1, T).expand(B, T).contiguous()
    m_eff = torch.zeros((B, T, 6), device=dev, dtype=torch.float32)
    m_eff[:, :, 0] = 1.0
    m_eff[:, :, 4] = 1.0
    flags = torch.zeros((B, T), device=dev, dtype=torch.int32)
    ov_cnt = torch.zeros((B, T), device=dev, dtype=torch.int32)
    ov_meta = torch.zeros((B, T, MAX_OVERLAYS, OV_STRIDE), device=dev, dtype=torch.float32)
    occ_box = torch.zeros((B, T, OCC_BOX_STRIDE), device=dev, dtype=torch.float32)
    cj_meta = torch.zeros((B, T, CJ_STRIDE), device=dev, dtype=torch.float32)
    cj_meta[:, :, 0:7] = 1.0
    mean_rgb = torch.zeros((B, T, 3), device=dev, dtype=torch.float32)
    obj_valid_pre = torch.ones((B, K), device=dev, dtype=torch.int32)
    return {
        "src_b": src_b,
        "t_src": t_src,
        "m_eff": m_eff,
        "flags": flags,
        "ov_cnt": ov_cnt,
        "ov_meta": ov_meta,
        "occ_box": occ_box,
        "cj_meta": cj_meta,
        "mean_rgb": mean_rgb,
        "obj_valid_pre": obj_valid_pre,
    }


def _iter_compiled(fn):
    caches = getattr(fn, "device_caches", None) or {}
    for entry in caches.values():
        cache = entry[0] if isinstance(entry, tuple) else entry
        for ck in getattr(cache, "values", lambda: [])():
            yield ck


# =============================================================================
# 1. [ASTRA-P1-9] MXFP8 ZeRO-1 Owner (FP32) vs Peer (BF16->FP32) Bit-Identity
# =============================================================================


@pytest.mark.parametrize("out_is_e5m2", [False, True])
@pytest.mark.parametrize("dual_axis", [False, True])
def test_mxfp8_zero1_owner_vs_peer_bit_identical_quant(out_is_e5m2: bool, dual_axis: bool) -> None:
    """Owner FP32 master and peer float(bf16(master)) produce bit-identical MXFP8 codes (Triton & PyTorch)."""
    dev = torch.device("cuda")
    torch.manual_seed(1041)
    R, C = 256, 256
    w_owner = torch.randn((R, C), device=dev, dtype=torch.float32) * 0.5
    # Inject exact Astra-P1-9 boundary witness: 0.53126001358 (FP32) vs 0.53125 (BF16) inside a block with max=1.0
    w_owner[0, :32] = 0.0
    w_owner[0, 0] = 1.0
    w_owner[0, 1] = 0.53126001358
    w_owner[1, 1] = 0.53126001358
    w_owner[0, 32] = 1.0
    w_owner[0, 33] = 0.53126001358
    # Peer holds the ZeRO-1 BF16-gathered copy stored in FP32
    w_peer = w_owner.to(torch.bfloat16).float()
    assert not torch.equal(w_owner, w_peer)

    # Triton GPU kernel (used by FP8Linear, attention_3d, fp8_fused, hyena_nd, nvfp4_qkv)
    qr_o, sr_o, qc_o, sc_o = quantize_mxfp8_swizzled(w_owner, out_is_e5m2=out_is_e5m2, dual_axis=dual_axis)
    qr_p, sr_p, qc_p, sc_p = quantize_mxfp8_swizzled(w_peer, out_is_e5m2=out_is_e5m2, dual_axis=dual_axis)
    assert torch.equal(qr_o.view(torch.uint8), qr_p.view(torch.uint8))
    assert torch.equal(sr_o.view(torch.uint8), sr_p.view(torch.uint8))
    if dual_axis:
        assert torch.equal(qc_o.view(torch.uint8), qc_p.view(torch.uint8))
        assert torch.equal(sc_o.view(torch.uint8), sc_p.view(torch.uint8))

    # PyTorch reference fallback (CPU & GPU) matches Triton bit-for-bit AND owner == peer
    ref_qr_o, ref_sr_o = _quantize_mxfp8_axis_pytorch(w_owner, out_is_e5m2=out_is_e5m2, round_fp32_to_bf16=True)
    ref_qr_p, ref_sr_p = _quantize_mxfp8_axis_pytorch(w_peer, out_is_e5m2=out_is_e5m2, round_fp32_to_bf16=True)
    assert torch.equal(ref_qr_o.view(torch.uint8), ref_qr_p.view(torch.uint8))
    assert torch.equal(ref_sr_o.view(torch.uint8), ref_sr_p.view(torch.uint8))
    assert torch.equal(qr_o.view(torch.uint8), ref_qr_o.view(torch.uint8))
    assert torch.equal(sr_o.view(torch.uint8), ref_sr_o.view(torch.uint8))

    # Also verify CPU custom-op fallback bit-identity (quantize_mxfp8_swizzled routes through round_fp32_to_bf16=True)
    cpu_qr_o, cpu_sr_o, cpu_qc_o, cpu_sc_o = quantize_mxfp8_swizzled(w_owner.cpu(), out_is_e5m2=out_is_e5m2, dual_axis=dual_axis)
    cpu_qr_p, cpu_sr_p, cpu_qc_p, cpu_sc_p = quantize_mxfp8_swizzled(w_peer.cpu(), out_is_e5m2=out_is_e5m2, dual_axis=dual_axis)
    assert torch.equal(cpu_qr_o.view(torch.uint8), cpu_qr_p.view(torch.uint8))
    assert torch.equal(cpu_sr_o.view(torch.uint8), cpu_sr_p.view(torch.uint8))
    assert torch.equal(cpu_qr_o.view(torch.uint8), qr_o.cpu().view(torch.uint8))
    if dual_axis:
        assert torch.equal(cpu_qc_o.view(torch.uint8), cpu_qc_p.view(torch.uint8))
        assert torch.equal(cpu_sc_o.view(torch.uint8), cpu_sc_p.view(torch.uint8))


def test_mxfp8_linear_and_qkv_fastpath_owner_peer_fwd_bwd_bit_identical() -> None:
    """Full MXFP8Linear fwd+bwd and nvfp4_qkv._exec_mxfp8_quant_swizzled are bit-identical across owner & peer."""
    from second_opt.vos.nvfp4_qkv import _exec_mxfp8_quant_swizzled

    dev = torch.device("cuda")
    torch.manual_seed(1042)
    M, K, N = 4096, 512, 512
    w_owner = torch.randn((N, K), device=dev, dtype=torch.float32) * (K ** -0.5)
    w_owner[0, 0] = 1.0
    w_owner[0, 1] = 0.53126001358
    w_peer = w_owner.to(torch.bfloat16).float()

    cfg = FP8Config(recipe="mxfp8", min_m=1024, min_dim=512, grad_dtype="e4m3fn")
    lin_o = FP8Linear(K, N, bias=False, fp8_cfg=cfg, device=dev, dtype=torch.float32)
    lin_p = FP8Linear(K, N, bias=False, fp8_cfg=cfg, device=dev, dtype=torch.float32)
    with torch.no_grad():
        lin_o.weight.copy_(w_owner)
        lin_p.weight.copy_(w_peer)

    # Confirm owner keeps exact FP32 master in p.data (not overwritten!)
    assert torch.equal(lin_o.weight.data, w_owner)
    assert not torch.equal(lin_o.weight.data, lin_p.weight.data)

    x_base = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    dy = torch.randn((M, N), device=dev, dtype=torch.bfloat16)
    x_o = x_base.clone().requires_grad_(True)
    x_p = x_base.clone().requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_o = lin_o(x_o)
        y_p = lin_p(x_p)
    assert torch.equal(y_o, y_p), "MXFP8Linear forward diverged between ZeRO-1 owner and peer!"

    (y_o * dy).sum().backward()
    (y_p * dy).sum().backward()
    assert x_o.grad is not None and x_p.grad is not None and torch.equal(x_o.grad, x_p.grad)
    assert lin_o.weight.grad is not None and lin_p.weight.grad is not None
    assert torch.equal(lin_o.weight.grad, lin_p.weight.grad)
    # Master weight on owner still untouched FP32
    assert torch.equal(lin_o.weight.data, w_owner)

    # Direct fast-launch path in nvfp4_qkv.py (used by A-blocks under hybrid_hg_only)
    q_o = _exec_mxfp8_quant_swizzled(w_owner, False, True)
    q_p = _exec_mxfp8_quant_swizzled(w_peer, False, True)
    for t_o, t_p in zip(q_o, q_p):
        assert torch.equal(t_o.view(torch.uint8), t_p.view(torch.uint8))


def test_mxfp8_quant_swizzled_zero_spills_fp32_and_bf16() -> None:
    """_mxfp8_quant_swizzled_kernel has 0 spills on both FP32 (weight) and BF16 (act) inputs."""
    dev = torch.device("cuda")
    for dt in (torch.float32, torch.bfloat16):
        x = torch.randn((256, 256), device=dev, dtype=dt)
        for dual in (False, True):
            quantize_mxfp8_swizzled(x, out_is_e5m2=False, dual_axis=dual)
    torch.cuda.synchronize(dev)

    seen = 0
    for ck in _iter_compiled(_mxfp8_quant_swizzled_kernel):
        if hasattr(ck, "_init_handles"):
            ck._init_handles()
        spills = int(getattr(ck, "n_spills", 0) or 0)
        assert spills == 0, f"_mxfp8_quant_swizzled_kernel spilled {spills} regs"
        seen += 1
    assert seen >= 4, f"Expected >=4 compiled MXFP8 variants (fp32/bf16 x dual), saw {seen}"


# =============================================================================
# 2. [ASTRA-P1-11] Rectangular Occluder Preserves Masks Outside Box & ob[12]==0
# =============================================================================


def test_occ_box_stage1_clears_only_inside_box_and_preserves_when_ob12_zero() -> None:
    """Direct Stage-1 check: FLAG_OCC_BOX clears strictly inside [by0..by1, bx0..bx1] and leaves ob[12]==0 untouched."""
    dev = torch.device("cuda")
    B, K, T, H = 2, 3, 4, 128
    rng = torch.Generator(device=dev).manual_seed(1111)
    rgb_u8 = torch.randint(0, 256, (B, T, H, H, 3), device=dev, dtype=torch.uint8, generator=rng)

    # K=3 disjoint objects:
    #   k=0: [24:56, 24:56] (inside box [16..64, 16..64])
    #   k=1: [56:96, 24:80] (straddles box bottom/right edges!)
    #   k=2: [96:120, 88:120] (completely outside box)
    masks = torch.zeros((B, K, T, H, H), device=dev, dtype=torch.float32)
    masks[:, 0, :, 24:56, 24:56] = 1.0
    masks[:, 1, :, 56:96, 24:80] = 1.0
    masks[:, 2, :, 96:120, 88:120] = 1.0
    # Ignore & distractor have regions BOTH inside and outside the box
    ign = torch.zeros((B, T, H, H), device=dev, dtype=torch.float32)
    ign[:, :, 20:32, 20:32] = 1.0    # inside box
    ign[:, :, 8:14, 100:120] = 1.0   # outside box
    dist = torch.zeros((B, T, H, H), device=dev, dtype=torch.float32)
    dist[:, :, 40:50, 40:50] = 1.0   # inside box
    dist[:, :, 100:116, 10:30] = 1.0 # outside box

    mp = _pack_torch(masks)
    ip = _pack_torch(ign)
    dp = _pack_torch(dist)

    meta = _make_empty_meta(B, T, K, dev)
    # Clip 0, t=2: active occ box (ob[12]=1.0) on [16..64, 16..64], NO FLAG_ZERO_MASKS
    meta["flags"][0, 2] = FLAG_OCC_BOX | FLAG_OCC_BOX_SAME_BG
    ob0 = meta["occ_box"][0, 2]
    ob0[0], ob0[1], ob0[2], ob0[3] = 16.0, 64.0, 16.0, 64.0
    ob0[12] = 1.0

    # Clip 1, t=2: FLAG_OCC_BOX set but ob[12]=0.0 (slot 0 absent -> NO box drawn!)
    meta["flags"][1, 2] = FLAG_OCC_BOX | FLAG_OCC_BOX_SAME_BG
    ob1 = meta["occ_box"][1, 2]
    ob1[0], ob1[1], ob1[2], ob1[3] = 16.0, 64.0, 16.0, 64.0
    ob1[12] = 0.0

    # Baseline without occ box for bit-exact outside-box / ob[12]==0 comparison
    meta_base = {k: v.clone() for k, v in meta.items()}
    meta_base["flags"].zero_()
    base_f, base_m, base_i, base_d, _ = vos_aug_triton_run_stage1_from_meta(
        rgb_u8, mp, ip, dp, **meta_base, H_o=H, W_o=H, out_dtype=torch.float32,
        has_ignore=True, has_distractor=True, write_distractor=True,
    )
    tr_f, tr_m, tr_i, tr_d, pix_cnt = vos_aug_triton_run_stage1_from_meta(
        rgb_u8, mp, ip, dp, **meta, H_o=H, W_o=H, out_dtype=torch.float32,
        has_ignore=True, has_distractor=True, write_distractor=True,
    )
    torch.cuda.synchronize(dev)

    ys = torch.arange(H, device=dev, dtype=torch.float32).view(H, 1)
    xs = torch.arange(H, device=dev, dtype=torch.float32).view(1, H)
    in_box = (ys >= 16.0) & (ys <= 64.0) & (xs >= 16.0) & (xs <= 64.0)

    # Clip 0, t=2: inside box cleared; outside box bit-exact preserved!
    assert tr_m[0, 2, :, in_box].sum().item() == 0.0
    assert tr_i is not None and not tr_i[0, 2, 0, in_box].any().item()
    assert tr_d is not None and not tr_d[0, 2, 0, in_box].any().item()

    assert torch.equal(tr_m[0, 2, :, ~in_box], base_m[0, 2, :, ~in_box])
    assert torch.equal(tr_i[0, 2, 0, ~in_box], base_i[0, 2, 0, ~in_box])
    assert torch.equal(tr_d[0, 2, 0, ~in_box], base_d[0, 2, 0, ~in_box])
    # Object k=0 completely inside box -> 0 pixels; k=1 partially survives; k=2 100% survives!
    assert int(pix_cnt[0, 2, 0].item()) == 0
    assert int(pix_cnt[0, 2, 1].item()) == int(tr_m[0, 2, 1].sum().item()) > 0
    assert int(pix_cnt[0, 2, 2].item()) == int(base_m[0, 2, 2].sum().item()) == 24 * 32

    # Clip 1, t=2 (ob[12] == 0.0): RGB, ALL K=3 masks, ignore, distractor, pix_cnt 100% untouched!
    assert torch.equal(tr_f[1, 2], base_f[1, 2])
    assert torch.equal(tr_m[1, 2], base_m[1, 2])
    assert torch.equal(tr_i[1, 2], base_i[1, 2])
    assert torch.equal(tr_d[1, 2], base_d[1, 2])
    assert torch.equal(pix_cnt[1, 2], base_m[1, 2].sum(dim=(-2, -1)).to(torch.int32))


def test_occ_box_e2e_forward_preserves_siblings_when_slot0_absent_or_outside() -> None:
    """E2E production occ_aug_v2=True vos_aug_triton_forward: FLAG_OCC_BOX never sets FLAG_ZERO_MASKS."""
    dev = torch.device("cuda")
    # B=32 with p_occ=1.0, occ_aug_v2=True -> ~25% (~8 clips) deterministically enter the rectangular occ-box branch!
    # Even clips: slot 0 ABSENT on t=1..3 (ob[12]==0.0), sibling k=1 visible bottom-right.
    # Odd clips:  slot 0 present top-left [8:28, 8:28] (ob[12]==1.0), sibling k=1 bottom-right [96:120, 96:120].
    B, K, T, H = 32, 3, 4, 128
    rng = torch.Generator(device=dev).manual_seed(1112)
    rgb = torch.randint(0, 256, (B, T, H, H, 3), device=dev, dtype=torch.uint8, generator=rng)

    masks = torch.zeros((B, K, T, H, H), device=dev, dtype=torch.float32)
    masks[0::2, 0, 0, 8:28, 8:28] = 1.0
    masks[0::2, 1, :, 96:120, 96:120] = 1.0
    masks[1::2, 0, :, 8:28, 8:28] = 1.0
    masks[1::2, 1, :, 96:120, 96:120] = 1.0
    ign = torch.zeros((B, T, H, H), device=dev, dtype=torch.float32)
    ign[:, :, 96:112, 8:24] = 1.0   # far outside top-left box
    dist = torch.zeros((B, T, H, H), device=dev, dtype=torch.float32)
    dist[:, :, 8:24, 96:112] = 1.0  # far outside top-left box

    mp = _pack_torch(masks)
    ip = _pack_torch(ign)
    dp = _pack_torch(dist)
    valid = torch.ones((B, T), device=dev, dtype=torch.bool)
    ov = torch.tensor([[True, True, False]] * B, device=dev, dtype=torch.bool)

    probs = torch.zeros((24,), device=dev, dtype=torch.float32)
    probs[4] = 1.0  # p_occ = 1.0 (all other augs disabled -> identity geometry + occ)
    sc = _VOSAugScratch(device=rgb.device)

    _, _, tm, _, pr, ign_o, dist_o, _ = vos_aug_triton_forward(
        rgb, mp, valid, ip, dp, probs, target_hw=H, obj_valid_bool=ov,
        has_ignore=True, has_distractor=True,
        occ_aug_v2=True, occ_min_frames=3, occ_max_frames=3,
        ever_has_blur=False, ever_has_prompt_jitter=False, ever_has_prompt_part_drop=False,
        scratch_bufs=sc, generator=torch.Generator(device=dev).manual_seed(5),
    )
    torch.cuda.synchronize(dev)

    # _VOSAugScratch is indexed flat [0..B*T) by Triton kernels even when T < max_t (max_t >= 8).
    fl = sc.flags.reshape(-1)[: B * T].view(B, T)
    ob_t = sc.occ_box.reshape(-1, OCC_BOX_STRIDE)[: B * T].view(B, T, OCC_BOX_STRIDE)
    occ_box_mask = (fl[:, 1:] & FLAG_OCC_BOX) != 0
    # Must NEVER set FLAG_ZERO_MASKS alongside FLAG_OCC_BOX!
    assert ((fl[:, 1:][occ_box_mask] & FLAG_ZERO_MASKS) == 0).all().item()

    even_hits = [b for b in range(0, B, 2) if occ_box_mask[b].all().item()]
    odd_hits = [b for b in range(1, B, 2) if occ_box_mask[b].all().item()]
    assert len(even_hits) >= 1 and len(odd_hits) >= 1, f"Expected both absent/present occ_box hits: {even_hits}, {odd_hits}"
    assert ign_o is not None and dist_o is not None

    # Even clips (slot 0 absent on t=1..3 -> ob[12]==0): sibling k=1, ignore, distractor MUST ALL survive 100%!
    for b in even_hits:
        assert (ob_t[b, 1:, 12] == 0.0).all().item()
        assert torch.equal(tm[b, 1:, 1], masks[b, 1, 1:])
        assert pr[b, 1:, 1].all().item()
        assert torch.equal(ign_o[b, 1:, 0], ign[b, 1:] > 0.5)
        assert torch.equal(dist_o[b, 1:, 0], dist[b, 1:] > 0.5)

    # Odd clips (slot 0 occluded by top-left box -> ob[12]==1): slot 0 cleared; sibling k=1 & outside ign/dist survive 100%!
    for b in odd_hits:
        assert (ob_t[b, 1:, 12] == 1.0).all().item()
        assert tm[b, 1:, 0].sum().item() == 0.0
        assert not pr[b, 1:, 0].any().item()
        assert torch.equal(tm[b, 1:, 1], masks[b, 1, 1:])
        assert pr[b, 1:, 1].all().item()
        assert torch.equal(ign_o[b, 1:, 0], ign[b, 1:] > 0.5)
        assert torch.equal(dist_o[b, 1:, 0], dist[b, 1:] > 0.5)


# =============================================================================
# 3. [ASTRA-P2-14 / CARBON-P2-2] b1_mo_paste Clears Base ign_bit & dist_bit
# =============================================================================


def test_b1_mo_paste_clears_underlying_ignore_and_distractor() -> None:
    """OV_FLAG_IS_MO_PASTE must clear base ign_bit and dist_bit strictly where dm_center != 0 (t=0 & t>=1)."""
    dev = torch.device("cuda")
    B, K, T, H = 2, 3, 4, 128
    rng = torch.Generator(device=dev).manual_seed(1113)
    rgb_u8 = torch.randint(0, 256, (B, T, H, H, 3), device=dev, dtype=torch.uint8, generator=rng)

    # Clip 0 base object k=0 at [10:30, 10:30]; donor (clip 1, k=0) at [48:80, 48:80].
    # Base ignore covers [40:70, 40:90] (partially under donor paste, partially outside!).
    # Base distractor covers [60:90, 40:90] (partially under donor paste, partially outside!).
    masks = torch.zeros((B, K, T, H, H), device=dev, dtype=torch.float32)
    masks[0, 0, :, 10:30, 10:30] = 1.0
    masks[1, 0, :, 48:80, 48:80] = 1.0
    ign = torch.zeros((B, T, H, H), device=dev, dtype=torch.float32)
    ign[0, :, 40:70, 40:90] = 1.0
    dist = torch.zeros((B, T, H, H), device=dev, dtype=torch.float32)
    dist[0, :, 60:90, 40:90] = 1.0

    mp = _pack_torch(masks)
    ip = _pack_torch(ign)
    dp = _pack_torch(dist)

    meta = _make_empty_meta(B, T, K, dev)
    meta["ov_cnt"][0, :] = 1
    for t in range(T):
        ov = meta["ov_meta"][0, t, 0]
        ov[0] = 1.0
        ov[4] = 1.0
        ov[6] = 1.0   # donor_b = 1
        ov[7] = float(t)
        ov[8] = 0.0   # donor_k = 0
        ov[9:12] = 1.0
        ov[12] = 2.0  # tgt_k = 2
        ov[13] = float((OV_FLAG_T0_GUARD if t == 0 else 0) | OV_FLAG_IS_MO_PASTE)

    _, tr_m, tr_i, tr_d, _ = vos_aug_triton_run_stage1_from_meta(
        rgb_u8, mp, ip, dp, **meta, H_o=H, W_o=H, out_dtype=torch.float32,
        has_ignore=True, has_distractor=True, write_distractor=True,
    )
    torch.cuda.synchronize(dev)

    pasted = masks[1, 0] > 0.5  # [T, H, H], exact dm_center (identity affine, disjoint from k=0 at t=0)
    assert torch.equal(tr_m[0, :, 2] > 0.5, pasted)
    assert tr_i is not None and tr_d is not None
    # Under pasted FG (all frames t=0..T-1): ignore & distractor MUST be cleared!
    assert not tr_i[0, :, 0][pasted].any().item()
    assert not tr_d[0, :, 0][pasted].any().item()
    # Outside pasted FG: base ignore & distractor MUST be 100% preserved!
    assert torch.equal(tr_i[0, :, 0][~pasted], (ign[0] > 0.5)[~pasted])
    assert torch.equal(tr_d[0, :, 0][~pasted], (dist[0] > 0.5)[~pasted])
    # Sanity: non-zero regions existed both inside and outside!
    assert (ign[0] > 0.5)[pasted].any().item() and (ign[0] > 0.5)[~pasted].any().item()
    assert (dist[0] > 0.5)[pasted].any().item() and (dist[0] > 0.5)[~pasted].any().item()


def test_vos_aug_triton_zero_spills_after_occ_box_and_mo_paste_fixes() -> None:
    """Confirm 0 register spills across all vos_aug_triton kernels (K=1 & K=3) and 0 B SMEM on Stage-1."""
    dev = torch.device("cuda")
    for K in (1, 3):
        rep = inspect_vos_aug_triton_spills_and_smem(dev, K=K)
        for name, info in rep.items():
            assert info["n_spills"] == 0, f"{name} (K={K}) spilled {info['n_spills']}"
        assert rep["vos_aug_fused_stage1"]["shared_bytes"] == 0
