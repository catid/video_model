"""Gen 10A Lane-3 Verification Suite: Hierarchical `s=16+s=8` Recurrent Memory (`G10-M2`) & `VOSMultiObjLossQ4` (`G10-M1`).

Verifies:
  1. Static `walnut` hygiene (`0` forbidden identifiers, `nn.GroupNorm` only on 2D convs,
     public `second_opt::*` custom_op + `register_fake` + `AutocastCUDA`).
  2. Exact forward & backward numerical parity vs pure-PyTorch FP32 reference for:
     - `second_opt::discmf_scan_fwd/bwd` (including `z, g_qual, scale, ridge, eta, el, delta` grads!)
     - `second_opt::s8_glm_scan_fwd/bwd` (including `phi_q, phi_k, val, w_gate, alpha` grads!)
     - `second_opt::vos_q4_mo_ce_fwd/bwd` (with/without ignore mask, exact ties, `K=1..3`!)
  3. Hardware kernel hygiene on GPU 0: `0` register spills, `SMEM <= 99 KiB`, `0.0` exact bitwise determinism.
  4. Exact `K=1` (`valid=[[True]]`) vs padded `K=3` (`valid=[[True, False, False]]`) invariance (`< 1e-5`).
  5. Slot permutation equivariance (`(0, 1, 2) -> (2, 0, 1)`).
  6. `100%` `_no_weight_decay` & `_no_muon` tag survival across `.to(device)` / `.to(dtype)`.
  7. `DDP(static_graph=True)` `0` unused grads on `K=1`, `T=1`, Step-0 zero-init, and all-occluded clips.
  8. Exact `K=1` compatibility between `VOSMultiObjLossQ4` and `VOSLossQ4`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.hier_rec_mem_triton import (
    DiscMFTriton,
    MemQualityHead,
    ObjPtrCrossAttnMid,
    S8RecMemBlock,
    compute_other_masks,
    discmf_scan_pytorch_ref,
    get_hier_mem_compiled_kernels,
    s8_glm_scan_pytorch_ref,
    soft_aggregate_logits,
    triton_discmf_scan,
    triton_s8_glm_scan,
)
from second_opt.vos.loss_kernels import (
    VOSLossQ4,
    VOSMultiObjLossQ4,
    compute_other_masks as lk_compute_other_masks,
    get_vos_mo_ce_compiled_kernels,
    make_vos_loss_q4,
    make_vos_multi_obj_loss_q4,
    soft_aggregate_logits as lk_soft_aggregate_logits,
    vos_q4_mo_ce_pytorch_ref,
)
from second_opt.vos.metrics import VOSLoss


REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# 1. Static `walnut` Hygiene & Custom-Op Registration Tests
# ---------------------------------------------------------------------------


def test_walnut_static_hygiene() -> None:
    hier_src = (REPO_ROOT / "src/second_opt/vos/hier_rec_mem_triton.py").read_text()
    q4_src = (REPO_ROOT / "src/second_opt/vos/loss_kernels_q4.py").read_text()
    q4_tail = q4_src[q4_src.index("class VOSMultiObjLossQ4") - 22000 :]

    forbidden = [
        "gb300_",
        'Library("second_opt", "DEF")',
        "Library('second_opt', 'DEF')",
        "types.MethodType",
        "_lib.impl",
        "RMSNorm" + "2D",
    ]
    for tok in forbidden:
        assert tok not in hier_src, f"Forbidden token {tok!r} found in hier_rec_mem_triton.py"
        assert tok not in q4_tail, f"Forbidden token {tok!r} found in multi-obj section of loss_kernels_q4.py"

    # Strictly original nn.GroupNorm on all 2D conv modules
    dmf = DiscMFTriton(d_in=128, disc_dim=64, out_dim=64)
    s8 = S8RecMemBlock(dec_dim=64, c_f4=32, win_dim=64, shift_dim=64, glm_heads=4, glm_head_dim=16)
    for mod in (dmf, s8):
        gn_count = sum(1 for m in mod.modules() if isinstance(m, nn.GroupNorm))
        assert gn_count >= 1
        for m in mod.modules():
            assert "RMSNorm2D" not in type(m).__name__

    # Verify all required custom ops exist in second_opt::*
    for op_name in (
        "discmf_scan_fwd",
        "discmf_scan_bwd",
        "s8_glm_scan_fwd",
        "s8_glm_scan_bwd",
        "vos_q4_mo_ce_fwd",
        "vos_q4_mo_ce_bwd",
    ):
        assert hasattr(torch.ops.second_opt, op_name), f"Missing custom op second_opt::{op_name}"


def test_soft_aggregate_and_other_masks() -> None:
    torch.manual_seed(0)
    B, T, K, H, W = 2, 3, 3, 16, 16
    obj_logits = torch.randn(B, T, K, H, W)
    valid_1 = torch.tensor([[True], [True]])
    valid_3_pad = torch.tensor([[True, False, False], [True, False, False]])

    agg_1 = soft_aggregate_logits(obj_logits[:, :, :1], valid_1)
    agg_3 = soft_aggregate_logits(obj_logits, valid_3_pad)
    p1 = torch.softmax(agg_1.float(), dim=2)[:, :, 1]
    p3 = torch.softmax(agg_3.float(), dim=2)[:, :, 1]
    sig = torch.sigmoid(obj_logits[:, :, 0].float())
    assert (p1 - sig).abs().max().item() < 1e-6
    assert (p3 - sig).abs().max().item() < 1e-6
    assert torch.softmax(agg_3.float(), dim=2)[:, :, 2:].abs().max().item() == 0.0

    # Verify re-exports in loss_kernels match identically
    assert torch.equal(agg_3, lk_soft_aggregate_logits(obj_logits, valid_3_pad))

    masks = torch.rand(B, T, K, H, W)
    other_1 = compute_other_masks(masks[:, :, :1], valid_1)
    other_3 = compute_other_masks(masks, valid_3_pad)
    assert other_1.abs().max().item() == 0.0
    assert other_3[:, :, 0].abs().max().item() == 0.0
    assert torch.equal(other_3, lk_compute_other_masks(masks, valid_3_pad))


# ---------------------------------------------------------------------------
# 2. Custom-Op Forward + Backward Parity vs PyTorch Reference & Determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
@pytest.mark.parametrize("K", [1, 3])
def test_discmf_scan_fwd_bwd_parity(device_str: str, K: int) -> None:
    dev = torch.device(device_str)
    torch.manual_seed(42 + K)
    B, T, N, D = 2, 5, 192, 64

    z_raw = torch.randn(B, T, N, D, device=dev, dtype=torch.float32)
    z_base = F.normalize(z_raw, dim=-1)
    m_fg = (torch.rand(B, K, T, N, device=dev) > 0.72).float()
    w_bg = (torch.rand(B, K, T, N, device=dev) * (1.0 - m_fg)).clamp_min(0.0)
    g_qual_base = torch.rand(B, K, T, device=dev, dtype=torch.float32) * 1.2
    if K == 3:
        # Exercise mixed valid/invalid AND occluded (g_qual == 0) frames
        valid_obj = torch.tensor([[True, True, False], [True, False, True]], device=dev)
        g_qual_base[0, 1, 2] = 0.0
    else:
        valid_obj = torch.ones((B, 1), dtype=torch.bool, device=dev)

    scale_b = torch.tensor(8.5, device=dev, dtype=torch.float32)
    ridge_b = torch.tensor(0.005, device=dev, dtype=torch.float32)
    eta_b = torch.tensor(0.12, device=dev, dtype=torch.float32)
    el_b = torch.tensor(0.08, device=dev, dtype=torch.float32)
    delta_b = torch.tensor(0.75, device=dev, dtype=torch.float32)

    # Reference run
    z_ref = z_base.clone().requires_grad_(True)
    gq_ref = g_qual_base.clone().requires_grad_(True)
    sc_ref = scale_b.clone().requires_grad_(True)
    rg_ref = ridge_b.clone().requires_grad_(True)
    et_ref = eta_b.clone().requires_grad_(True)
    el_ref = el_b.clone().requires_grad_(True)
    dl_ref = delta_b.clone().requires_grad_(True)
    s_cur_r, s_anc_r, hb_r = discmf_scan_pytorch_ref(
        z_ref, m_fg, w_bg, gq_ref, valid_obj, sc_ref, rg_ref, et_ref, el_ref, dl_ref
    )
    w_out_c = torch.randn_like(s_cur_r)
    w_out_a = torch.randn_like(s_anc_r)
    ((s_cur_r * w_out_c).sum() + (s_anc_r * w_out_a).sum()).backward()

    # Custom op (Triton on CUDA, fallback on CPU)
    z_op = z_base.clone().requires_grad_(True)
    gq_op = g_qual_base.clone().requires_grad_(True)
    sc_op = scale_b.clone().requires_grad_(True)
    rg_op = ridge_b.clone().requires_grad_(True)
    et_op = eta_b.clone().requires_grad_(True)
    el_op = el_b.clone().requires_grad_(True)
    dl_op = delta_b.clone().requires_grad_(True)
    s_cur_o, s_anc_o, hb_o = triton_discmf_scan(
        z_op, m_fg, w_bg, gq_op, valid_obj, sc_op, rg_op, et_op, el_op, dl_op
    )
    ((s_cur_o * w_out_c).sum() + (s_anc_o * w_out_a).sum()).backward()

    assert torch.equal(hb_r, hb_o)
    assert (s_cur_r - s_cur_o).abs().max().item() < 1e-4
    assert (s_anc_r - s_anc_o).abs().max().item() < 1e-4
    assert (z_ref.grad - z_op.grad).abs().max().item() < 5e-4
    assert (gq_ref.grad - gq_op.grad).abs().max().item() < 5e-4
    assert (sc_ref.grad - sc_op.grad).abs().max().item() < 2e-3
    assert (rg_ref.grad - rg_op.grad).abs().max().item() < 5e-3
    assert (et_ref.grad - et_op.grad).abs().max().item() < 5e-4
    assert (el_ref.grad - el_op.grad).abs().max().item() < 5e-4
    assert (dl_ref.grad - dl_op.grad).abs().max().item() < 5e-4

    # Bitwise determinism on CUDA
    if dev.type == "cuda":
        z_op2 = z_base.clone().requires_grad_(True)
        gq_op2 = g_qual_base.clone().requires_grad_(True)
        sc_op2 = scale_b.clone().requires_grad_(True)
        rg_op2 = ridge_b.clone().requires_grad_(True)
        et_op2 = eta_b.clone().requires_grad_(True)
        el_op2 = el_b.clone().requires_grad_(True)
        dl_op2 = delta_b.clone().requires_grad_(True)
        s_cur_o2, s_anc_o2, _ = triton_discmf_scan(
            z_op2, m_fg, w_bg, gq_op2, valid_obj, sc_op2, rg_op2, et_op2, el_op2, dl_op2
        )
        ((s_cur_o2 * w_out_c).sum() + (s_anc_o2 * w_out_a).sum()).backward()
        assert torch.equal(s_cur_o, s_cur_o2)
        assert torch.equal(s_anc_o, s_anc_o2)
        assert torch.equal(z_op.grad, z_op2.grad)
        assert torch.equal(gq_op.grad, gq_op2.grad)
        assert torch.equal(sc_op.grad, sc_op2.grad)
        assert torch.equal(rg_op.grad, rg_op2.grad)


@pytest.mark.parametrize("device_str", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_s8_glm_scan_fwd_bwd_parity(device_str: str, dtype: torch.dtype) -> None:
    if device_str == "cpu" and dtype == torch.bfloat16:
        pytest.skip("BF16 parity checked on CUDA")
    dev = torch.device(device_str)
    torch.manual_seed(101)
    B, K, T, N8, H, D = 2, 3, 5, 300, 4, 16

    pq_b = (F.elu(torch.randn(B, K, T, N8, H, D, device=dev)) + 1.0).to(dtype=dtype)
    pk_b = (F.elu(torch.randn(B, K, T, N8, H, D, device=dev)) + 1.0).to(dtype=dtype)
    v_b = torch.randn(B, K, T, N8, H, D, device=dev).to(dtype=dtype)
    wg_b = torch.rand(B, K, T, device=dev, dtype=torch.float32)
    wg_b[0, 1, 2] = 0.0
    al_b = torch.tensor([0.75, 0.82, 0.88, 0.91], device=dev, dtype=torch.float32)
    valid_obj = torch.tensor([[True, True, False], [True, False, True]], device=dev)

    pq_r = pq_b.clone().requires_grad_(True)
    pk_r = pk_b.clone().requires_grad_(True)
    v_r = v_b.clone().requires_grad_(True)
    wg_r = wg_b.clone().requires_grad_(True)
    al_r = al_b.clone().requires_grad_(True)
    rc_r, ra_r = s8_glm_scan_pytorch_ref(pq_r, pk_r, v_r, wg_r, al_r, valid_obj)
    go_c = torch.randn_like(rc_r)
    go_a = torch.randn_like(ra_r)
    ((rc_r.float() * go_c.float()).sum() + (ra_r.float() * go_a.float()).sum()).backward()

    pq_o = pq_b.clone().requires_grad_(True)
    pk_o = pk_b.clone().requires_grad_(True)
    v_o = v_b.clone().requires_grad_(True)
    wg_o = wg_b.clone().requires_grad_(True)
    al_o = al_b.clone().requires_grad_(True)
    rc_o, ra_o = triton_s8_glm_scan(pq_o, pk_o, v_o, wg_o, al_o, valid_obj)
    ((rc_o.float() * go_c.float()).sum() + (ra_o.float() * go_a.float()).sum()).backward()

    tol_fwd = 2e-4 if dtype == torch.float32 else 2e-2
    tol_bwd = 5e-4 if dtype == torch.float32 else 5e-2
    assert (rc_r.float() - rc_o.float()).abs().max().item() < tol_fwd
    assert (ra_r.float() - ra_o.float()).abs().max().item() < tol_fwd
    assert (pq_r.grad.float() - pq_o.grad.float()).abs().max().item() < tol_bwd
    assert (pk_r.grad.float() - pk_o.grad.float()).abs().max().item() < tol_bwd
    assert (v_r.grad.float() - v_o.grad.float()).abs().max().item() < tol_bwd
    assert (wg_r.grad.float() - wg_o.grad.float()).abs().max().item() < (5e-3 if dtype == torch.float32 else 0.5)
    assert (al_r.grad.float() - al_o.grad.float()).abs().max().item() < (5e-3 if dtype == torch.float32 else 0.5)

    # Bitwise determinism on CUDA
    if dev.type == "cuda":
        pq_o2 = pq_b.clone().requires_grad_(True)
        pk_o2 = pk_b.clone().requires_grad_(True)
        v_o2 = v_b.clone().requires_grad_(True)
        wg_o2 = wg_b.clone().requires_grad_(True)
        al_o2 = al_b.clone().requires_grad_(True)
        rc_o2, ra_o2 = triton_s8_glm_scan(pq_o2, pk_o2, v_o2, wg_o2, al_o2, valid_obj)
        ((rc_o2.float() * go_c.float()).sum() + (ra_o2.float() * go_a.float()).sum()).backward()
        assert torch.equal(rc_o, rc_o2)
        assert torch.equal(ra_o, ra_o2)
        assert torch.equal(pq_o.grad, pq_o2.grad)
        assert torch.equal(pk_o.grad, pk_o2.grad)
        assert torch.equal(v_o.grad, v_o2.grad)
        assert torch.equal(wg_o.grad, wg_o2.grad)
        assert torch.equal(al_o.grad, al_o2.grad)


@pytest.mark.parametrize("device_str", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
@pytest.mark.parametrize("has_ign", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vos_q4_mo_ce_fwd_bwd_parity(device_str: str, has_ign: bool, dtype: torch.dtype) -> None:
    if device_str == "cpu" and dtype == torch.bfloat16:
        pytest.skip("BF16 parity checked on CUDA")
    dev = torch.device(device_str)
    torch.manual_seed(77 + int(has_ign))
    B, T, K, H, W = 2, 4, 3, 40, 48

    logits_b = (torch.randn(B, T, K, H, W, device=dev) * 2.0).to(dtype=dtype)
    # Force an exact tie between rival slots 1 and 2 on a slice to verify deterministic tie-breaking!
    logits_b[0, 1, 2, :4, :4] = logits_b[0, 1, 1, :4, :4]

    # Mutually exclusive target masks (some BG, some obj 0, 1, 2)
    cls_map = torch.randint(0, K + 1, (B, T, H, W), device=dev)
    targets = torch.stack([(cls_map == (k + 1)).to(dtype=torch.uint8) for k in range(K)], dim=2)
    valid_obj = torch.tensor([[True, True, True], [True, False, False]], device=dev)
    vf = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]], device=dev)
    sw = torch.tensor([1.0, 0.7], device=dev)
    ign = (torch.rand(B, T, H, W, device=dev) > 0.85).to(dtype=torch.uint8) if has_ign else torch.zeros((1,), device=dev)

    l_ref = logits_b.clone().requires_grad_(True)
    ce_r, cp_r, iou_r, vis_r = vos_q4_mo_ce_pytorch_ref(l_ref, targets, valid_obj, vf, sw, ign, has_ign, 2.0, 0.25)
    (1.0 * ce_r + 0.25 * cp_r).backward()

    l_op = logits_b.clone().requires_grad_(True)
    ce_o, cp_o, iou_o, vis_o_u8, _, _ = torch.ops.second_opt.vos_q4_mo_ce_fwd(
        l_op, targets, valid_obj, vf, sw, ign, has_ign, 2.0, 0.25
    )
    (1.0 * ce_o + 0.25 * cp_o).backward()

    tol = 1e-5 if dtype == torch.float32 else 2e-3
    assert abs(ce_r.item() - ce_o.item()) < tol
    assert abs(cp_r.item() - cp_o.item()) < tol
    assert (iou_r - iou_o).abs().max().item() < 1e-5
    assert torch.equal(vis_r, vis_o_u8.bool())
    assert (l_ref.grad.float() - l_op.grad.float()).abs().max().item() < tol

    # Exact 0.0 bitwise determinism on CUDA
    if dev.type == "cuda":
        l_op2 = logits_b.clone().requires_grad_(True)
        ce_o2, cp_o2, iou_o2, vis_o2, _, _ = torch.ops.second_opt.vos_q4_mo_ce_fwd(
            l_op2, targets, valid_obj, vf, sw, ign, has_ign, 2.0, 0.25
        )
        (1.0 * ce_o2 + 0.25 * cp_o2).backward()
        assert torch.equal(ce_o, ce_o2)
        assert torch.equal(cp_o, cp_o2)
        assert torch.equal(iou_o, iou_o2)
        assert torch.equal(vis_o_u8, vis_o2)
        assert torch.equal(l_op.grad, l_op2.grad)


# ---------------------------------------------------------------------------
# 3. Hardware `0` Register Spills & `SMEM <= 99 KiB` Verification on GPU 0
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required for Triton spill audit")
def test_triton_zero_spills_and_smem_budget() -> None:
    dev = torch.device("cuda")
    # Trigger compilation of every kernel if not already compiled in this process
    B, T, K, Hp, Wp, D_in = 2, 4, 3, 16, 16, 128
    dmf = DiscMFTriton(d_in=D_in, disc_dim=64, out_dim=64).to(dev)
    with torch.no_grad():
        dmf.disc_out_gamma.fill_(0.5)
    x = torch.randn(B, T, Hp, Wp, D_in, device=dev, requires_grad=True)
    pm = (torch.rand(B, K, Hp * 2, Wp * 2, device=dev) > 0.7).float()
    pmid = torch.rand(B, K, T, Hp, Wp, device=dev)
    out_d = dmf(x, pm, pmid)
    out_d["feat_2d"].sum().backward()

    s8 = S8RecMemBlock(dec_dim=64, c_f4=32, win_dim=64, shift_dim=64, glm_heads=4, glm_head_dim=16).to(dev)
    with torch.no_grad():
        s8.s8_glm_gamma.fill_(0.5)
    f8 = torch.randn(B, K, T, 64, 32, 32, device=dev, requires_grad=True)
    fs4 = torch.randn(B, T, 32, 64, 64, device=dev, requires_grad=True)
    f8_out, _ = s8(f8, fs4, pm)
    f8_out.sum().backward()

    logits = torch.randn(B, T, K, 64, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.zeros(B, T, K, 64, 64, device=dev, dtype=torch.uint8)
    targets[:, :, 0, 8:24, 8:24] = 1
    targets[:, :, 1, 24:40, 24:40] = 1
    valid = torch.ones((B, K), dtype=torch.bool, device=dev)
    vf = torch.ones((B, T), device=dev)
    sw = torch.ones((B,), device=dev)
    dummy = torch.zeros((1,), device=dev)
    ce, cp, _, _, _, _ = torch.ops.second_opt.vos_q4_mo_ce_fwd(logits, targets, valid, vf, sw, dummy, False, 2.0, 0.25)
    (ce + 0.25 * cp).backward()

    all_kernels = {}
    all_kernels.update(get_hier_mem_compiled_kernels())
    all_kernels.update(get_vos_mo_ce_compiled_kernels())
    assert len(all_kernels) >= 6, f"Expected >= 6 compiled kernels, got {list(all_kernels.keys())}"
    for name, info in all_kernels.items():
        assert info["n_spills"] == 0, f"Kernel {name} had {info['n_spills']} register spills!"
        assert info["shared_bytes"] <= 99 * 1024, f"Kernel {name} exceeded 99 KiB SMEM: {info['shared_bytes']} B"


# ---------------------------------------------------------------------------
# 4. Exact `K=1` vs Padded `K=3` Invariance (`< 1e-5`) Across ALL Modules & Loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str", ["cuda"] if HAS_CUDA else ["cpu"])
def test_k1_vs_padded_k3_invariance_all_modules(device_str: str) -> None:
    dev = torch.device(device_str)
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _run_k1_vs_padded_k3_invariance_all_modules(dev)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


def _run_k1_vs_padded_k3_invariance_all_modules(dev: torch.device) -> None:
    torch.manual_seed(1234)
    B, T, Hp, Wp = 1, 4, 16, 16
    H8, W8 = 32, 32
    H4, W4 = 64, 64
    H, W = 64, 64

    valid_1 = torch.tensor([[True]], device=dev)
    valid_3 = torch.tensor([[True, False, False]], device=dev)

    # Shared inputs
    x_norm = torch.randn(B, T, Hp, Wp, 128, device=dev)
    f16_shared = torch.randn(B, T, 128, Hp, Wp, device=dev)
    f_s4_shared = torch.randn(B, T, 64, H4, W4, device=dev)

    pm_1 = (torch.rand(B, 1, H, W, device=dev) > 0.7).float()
    pm_3 = torch.cat([pm_1, torch.zeros(B, 2, H, W, device=dev)], dim=1)
    pmid_1 = torch.rand(B, 1, T, Hp, Wp, device=dev)
    pmid_3 = torch.cat([pmid_1, torch.rand(B, 2, T, Hp, Wp, device=dev)], dim=1)
    readout_1 = torch.randn(B, 1, T, 128, Hp, Wp, device=dev)
    readout_3 = torch.cat([readout_1, torch.randn(B, 2, T, 128, Hp, Wp, device=dev)], dim=1)
    ws_1 = torch.rand(B, 1, T, device=dev) + 0.2
    ws_3 = torch.cat([ws_1, torch.rand(B, 2, T, device=dev)], dim=1)
    qk_1 = torch.ones((B, 1, T), dtype=torch.bool, device=dev)
    qk_3 = torch.cat([qk_1, torch.zeros((B, 2, T), dtype=torch.bool, device=dev)], dim=1)

    # A. DiscMFTriton (with active non-zero gamma!)
    dmf = DiscMFTriton(d_in=128, disc_dim=64, out_dim=64).to(dev)
    with torch.no_grad():
        dmf.disc_out_gamma.fill_(0.4)
    norm_s = float(B * T * Hp * Wp)
    x1, x3 = x_norm.clone().requires_grad_(True), x_norm.clone().requires_grad_(True)
    o1 = dmf(x1, pm_1, pmid_1, valid_objects=valid_1, write_scale=ws_1, qual_ok=qk_1)
    (o1["feat_2d"].sum() / norm_s).backward()
    g_dmf_1 = [p.grad.clone() for p in dmf.parameters()]
    dmf.zero_grad()

    o3 = dmf(x3, pm_3, pmid_3, valid_objects=valid_3, write_scale=ws_3, qual_ok=qk_3)
    (o3["feat_2d"].sum() / norm_s).backward()
    for key in ("feat_2d", "disc_6ch", "disc_margin", "disc_prob", "disc_agree"):
        assert (o1[key] - o3[key][:, :1]).abs().max().item() < 1e-5, f"DiscMF {key} K1/K3 mismatch"
    assert (x1.grad - x3.grad).abs().max().item() < 1e-5
    for g1, p in zip(g_dmf_1, dmf.parameters()):
        assert (g1 - p.grad).abs().max().item() < 1e-5

    # B. ObjPtrCrossAttnMid (with active non-zero gates!)
    ptr = ObjPtrCrossAttnMid(mem_dim=128, num_heads=4, ptr_attn_dim=64, inst_sim_dim=32).to(dev)
    with torch.no_grad():
        ptr.ptr_spatial_gamma.fill_(0.4)
        ptr.obj_cross_gamma.fill_(0.4)
    r1, r3 = readout_1.clone().requires_grad_(True), readout_3.clone().requires_grad_(True)
    f1, f3 = f16_shared.clone().requires_grad_(True), f16_shared.clone().requires_grad_(True)
    po1 = ptr(r1, f1, pmid_1, pm_1, valid_objects=valid_1, qual_ok=qk_1)
    ((po1["readout_k"].sum() + po1["ptr_summary"].sum()) / norm_s).backward()
    g_ptr_1 = [p.grad.clone() for p in ptr.parameters()]
    ptr.zero_grad()

    po3 = ptr(r3, f3, pmid_3, pm_3, valid_objects=valid_3, qual_ok=qk_3)
    ((po3["readout_k"].sum() + po3["ptr_summary"].sum()) / norm_s).backward()
    for key in ("readout_k", "prompt_ptr", "ptr_summary", "ptr_sim_max", "inst_margin"):
        assert (po1[key] - po3[key][:, :1]).abs().max().item() < 1e-5, f"ObjPtr {key} K1/K3 mismatch"
    assert (r1.grad - r3.grad[:, :1]).abs().max().item() < 1e-5
    assert (f1.grad - f3.grad).abs().max().item() < 1e-5
    for g1, p in zip(g_ptr_1, ptr.parameters()):
        assert (g1 - p.grad).abs().max().item() < 1e-5

    # C. MemQualityHead (Step-0 identity AND active non-zero mem_qual_gate!)
    mq = MemQualityHead(mem_dim=128, hidden_dim=64, bottleneck_dim=32).to(dev)
    # Step-0 check: write_scale == 1.0, eff_thresh == 0.0 -> qual_ok == valid
    mo0 = mq(readout_3, pmid_3, prompt_ptr=po3["prompt_ptr"].detach(), valid_objects=valid_3)
    assert (mo0["write_scale"] - 1.0).abs().max().item() == 0.0
    assert torch.equal(mo0["qual_ok"], valid_3.unsqueeze(-1).expand(B, 3, T))

    with torch.no_grad():
        mq.mem_qual_gate.fill_(0.5)
    mo1 = mq(readout_1, pmid_1, prompt_ptr=po1["prompt_ptr"].detach(), corr_cues={"disc_6ch": o1["disc_6ch"].detach()}, valid_objects=valid_1)
    mo3 = mq(readout_3, pmid_3, prompt_ptr=po3["prompt_ptr"].detach(), corr_cues={"disc_6ch": o3["disc_6ch"].detach()}, valid_objects=valid_3)
    for key in ("pred_iou", "pred_occ", "q_score", "write_scale", "qual_logit"):
        assert (mo1[key] - mo3[key][:, :1]).abs().max().item() < 1e-5, f"MemQual {key} K1/K3 mismatch"
    assert torch.equal(mo1["qual_ok"], mo3["qual_ok"][:, :1])

    # D. S8RecMemBlock (with ALL 3 primitives active!)
    s8 = S8RecMemBlock(dec_dim=64, c_f4=64, win_dim=64, shift_dim=64, glm_heads=4, glm_head_dim=16).to(dev)
    with torch.no_grad():
        nn.init.normal_(s8.win_out_proj.weight, std=0.02)
        s8.s8_warp_gamma.fill_(0.4)
        s8.s8_shift_gamma.fill_(0.4)
        s8.s8_glm_gamma.fill_(0.4)
    f8_1 = torch.randn(B, 1, T, 64, H8, W8, device=dev)
    f8_3 = torch.cat([f8_1, torch.randn(B, 2, T, 64, H8, W8, device=dev)], dim=1)
    flow_1 = torch.randn(B, 1, T, 2, Hp, Wp, device=dev) * 0.5
    flow_3 = torch.cat([flow_1, torch.randn(B, 2, T, 2, Hp, Wp, device=dev) * 0.5], dim=1)

    s8_o1, max_1 = s8(f8_1, f_s4_shared, pm_1, u_flow_s16_k=flow_1, valid_objects=valid_1, write_scale=ws_1, qual_ok=qk_1)
    s8_o3, max_3 = s8(f8_3, f_s4_shared, pm_3, u_flow_s16_k=flow_3, valid_objects=valid_3, write_scale=ws_3, qual_ok=qk_3)
    assert (s8_o1 - s8_o3[:, :1]).abs().max().item() < 1e-5
    assert (max_1 - max_3[:, :1]).abs().max().item() < 1e-5

    # E. VOSMultiObjLossQ4 (full 4 terms!)
    base = VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.5, tversky_weight=1.0, boundary_tversky_weight=0.5)
    crit = make_vos_multi_obj_loss_q4(base, device=dev, fixed_lovasz_seed=True)
    log_1 = torch.randn(B, T, 1, H, W, device=dev, requires_grad=True)
    log_3_data = torch.cat([log_1.detach(), torch.randn(B, T, 2, H, W, device=dev)], dim=2)
    log_3 = log_3_data.clone().requires_grad_(True)
    tgt_1 = (torch.rand(B, T, 1, H, W, device=dev) > 0.7).to(dtype=torch.uint8)
    tgt_3 = torch.cat([tgt_1, torch.zeros(B, T, 2, H, W, device=dev, dtype=torch.uint8)], dim=2)
    piou_1 = torch.rand(B, 1, T, device=dev, requires_grad=True)
    piou_3 = torch.cat([piou_1.detach(), torch.rand(B, 2, T, device=dev)], dim=1).requires_grad_(True)
    pocc_1 = torch.randn(B, 1, T, device=dev, requires_grad=True)
    pocc_3 = torch.cat([pocc_1.detach(), torch.randn(B, 2, T, device=dev)], dim=1).requires_grad_(True)

    loss_1, m1 = crit(log_1, tgt_1, valid_objects=valid_1, pred_iou=piou_1, pred_occ=pocc_1)
    loss_1.backward()
    loss_3, m3 = crit(log_3, tgt_3, valid_objects=valid_3, pred_iou=piou_3, pred_occ=pocc_3)
    loss_3.backward()

    assert abs(loss_1.item() - loss_3.item()) < 1e-5
    assert m1["loss_mo_compete"] == 0.0 and m3["loss_mo_compete"] == 0.0
    assert (log_1.grad - log_3.grad[:, :, :1]).abs().max().item() < 1e-5
    assert log_3.grad[:, :, 1:].abs().max().item() == 0.0
    assert (piou_1.grad - piou_3.grad[:, :1]).abs().max().item() < 1e-5
    assert (pocc_1.grad - pocc_3.grad[:, :1]).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 5. Slot Permutation Equivariance Gate (`(0, 1, 2) -> (2, 0, 1)`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_str", ["cuda"] if HAS_CUDA else ["cpu"])
def test_slot_permutation_equivariance(device_str: str) -> None:
    dev = torch.device(device_str)
    torch.manual_seed(2026)
    B, T, K, Hp, Wp = 2, 4, 3, 16, 16
    H8, W8, H4, W4 = 32, 32, 64, 64
    perm = torch.tensor([2, 0, 1], device=dev)

    valid = torch.tensor([[True, True, True], [True, False, True]], device=dev)
    x_norm = torch.randn(B, T, Hp, Wp, 128, device=dev)
    f16_shared = torch.randn(B, T, 128, Hp, Wp, device=dev)
    f_s4_shared = torch.randn(B, T, 64, H4, W4, device=dev)
    # Disjoint prompt masks across K=3
    cls0 = torch.randint(0, K + 1, (B, H4, W4), device=dev)
    pm = torch.stack([(cls0 == (k + 1)).float() for k in range(K)], dim=1)
    pmid = torch.rand(B, K, T, Hp, Wp, device=dev)
    readout = torch.randn(B, K, T, 128, Hp, Wp, device=dev)
    f8 = torch.randn(B, K, T, 64, H8, W8, device=dev)
    ws = torch.rand(B, K, T, device=dev) + 0.2
    qk = torch.ones((B, K, T), dtype=torch.bool, device=dev)

    # DiscMFTriton
    dmf = DiscMFTriton(d_in=128, disc_dim=64, out_dim=64).to(dev)
    with torch.no_grad():
        dmf.disc_out_gamma.fill_(0.4)
    d_a = dmf(x_norm, pm, pmid, valid_objects=valid, write_scale=ws, qual_ok=qk)
    d_b = dmf(x_norm, pm[:, perm], pmid[:, perm], valid_objects=valid[:, perm], write_scale=ws[:, perm], qual_ok=qk[:, perm])
    assert (d_a["feat_2d"][:, perm] - d_b["feat_2d"]).abs().max().item() < 1e-4
    assert (d_a["disc_margin"][:, perm] - d_b["disc_margin"]).abs().max().item() < 1e-4

    # ObjPtrCrossAttnMid
    ptr = ObjPtrCrossAttnMid(mem_dim=128, num_heads=4, ptr_attn_dim=64, inst_sim_dim=32).to(dev)
    with torch.no_grad():
        ptr.ptr_spatial_gamma.fill_(0.4)
        ptr.obj_cross_gamma.fill_(0.4)
    p_a = ptr(readout, f16_shared, pmid, pm, valid_objects=valid, qual_ok=qk)
    p_b = ptr(readout[:, perm], f16_shared, pmid[:, perm], pm[:, perm], valid_objects=valid[:, perm], qual_ok=qk[:, perm])
    assert (p_a["readout_k"][:, perm] - p_b["readout_k"]).abs().max().item() < 1e-4
    assert (p_a["inst_margin"][:, perm] - p_b["inst_margin"]).abs().max().item() < 1e-4

    # MemQualityHead
    mq = MemQualityHead(mem_dim=128, hidden_dim=64, bottleneck_dim=32).to(dev)
    with torch.no_grad():
        mq.mem_qual_gate.fill_(0.5)
    q_a = mq(readout, pmid, prompt_ptr=p_a["prompt_ptr"], valid_objects=valid)
    q_b = mq(readout[:, perm], pmid[:, perm], prompt_ptr=p_b["prompt_ptr"], valid_objects=valid[:, perm])
    assert (q_a["pred_iou"][:, perm] - q_b["pred_iou"]).abs().max().item() < 1e-5
    assert (q_a["pred_occ"][:, perm] - q_b["pred_occ"]).abs().max().item() < 1e-5

    # S8RecMemBlock
    s8 = S8RecMemBlock(dec_dim=64, c_f4=64, win_dim=64, shift_dim=64, glm_heads=4, glm_head_dim=16).to(dev)
    with torch.no_grad():
        nn.init.normal_(s8.win_out_proj.weight, std=0.02)
        s8.s8_warp_gamma.fill_(0.4)
        s8.s8_shift_gamma.fill_(0.4)
        s8.s8_glm_gamma.fill_(0.4)
    s_a, _ = s8(f8, f_s4_shared, pm, valid_objects=valid, write_scale=ws, qual_ok=qk)
    s_b, _ = s8(f8[:, perm], f_s4_shared, pm[:, perm], valid_objects=valid[:, perm], write_scale=ws[:, perm], qual_ok=qk[:, perm])
    assert (s_a[:, perm] - s_b).abs().max().item() < 1e-4

    # VOSMultiObjLossQ4
    base = VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.5, tversky_weight=1.0)
    crit = make_vos_multi_obj_loss_q4(base, device=dev, fixed_lovasz_seed=True)
    logits = torch.randn(B, T, K, H4, W4, device=dev)
    cls_t = torch.randint(0, K + 1, (B, T, H4, W4), device=dev)
    targets = torch.stack([(cls_t == (k + 1)).to(dtype=torch.uint8) for k in range(K)], dim=2)
    la = logits.clone().requires_grad_(True)
    lb = logits[:, :, perm].clone().requires_grad_(True)
    loss_a, _ = crit(la, targets, valid_objects=valid, pred_iou=q_a["pred_iou"].detach(), pred_occ=q_a["pred_occ"].detach())
    loss_a.backward()
    loss_b, _ = crit(lb, targets[:, :, perm], valid_objects=valid[:, perm], pred_iou=q_b["pred_iou"].detach(), pred_occ=q_b["pred_occ"].detach())
    loss_b.backward()
    assert abs(loss_a.item() - loss_b.item()) < 1e-5
    assert (la.grad[:, :, perm] - lb.grad).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 6. `100%` `_no_weight_decay` & `_no_muon` Tag Survival Across `.to()`
# ---------------------------------------------------------------------------


def test_no_weight_decay_tag_survival_across_to() -> None:
    modules = {
        "disc_mf": DiscMFTriton(d_in=128, disc_dim=64, out_dim=64),
        "obj_ptr": ObjPtrCrossAttnMid(mem_dim=128, num_heads=4, ptr_attn_dim=64, inst_sim_dim=32),
        "mem_qual": MemQualityHead(mem_dim=128, hidden_dim=64, bottleneck_dim=32),
        "s8_recmem": S8RecMemBlock(dec_dim=64, c_f4=64, win_dim=64, shift_dim=64, glm_heads=4, glm_head_dim=16),
    }

    for name, mod in modules.items():
        orig_no_wd = {n for n, p in mod.named_parameters() if getattr(p, "_no_weight_decay", False)}
        orig_no_muon = {n for n, p in mod.named_parameters() if getattr(p, "_no_muon", False)}
        assert len(orig_no_wd) > 0, f"{name} must declare _no_weight_decay params"
        assert len(orig_no_muon) > 0, f"{name} must declare _no_muon params"

        # Round-trip across dtype and (if available) CUDA device
        mod.to(dtype=torch.bfloat16)
        if HAS_CUDA:
            mod.to(device="cuda", dtype=torch.bfloat16)
            mod.to(device="cuda", dtype=torch.float32)
            mod.to(device="cpu", dtype=torch.float32)
        else:
            mod.to(dtype=torch.float32)

        after_no_wd = {n for n, p in mod.named_parameters() if getattr(p, "_no_weight_decay", False)}
        after_no_muon = {n for n, p in mod.named_parameters() if getattr(p, "_no_muon", False)}
        assert orig_no_wd == after_no_wd, f"{name} lost _no_weight_decay tags after .to(): {orig_no_wd - after_no_wd}"
        assert orig_no_muon == after_no_muon, f"{name} lost _no_muon tags after .to(): {orig_no_muon - after_no_muon}"


# ---------------------------------------------------------------------------
# 7. `DDP(static_graph=True)` Zero Unused Grads (K=1, T=1, All-Occluded, Step-0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["k1_normal", "k3_all_occluded", "t1_single_frame"])
def test_zero_unused_grads_ddp_anchors(case: str) -> None:
    dev = torch.device("cuda" if HAS_CUDA else "cpu")
    B = 2
    K = 1 if case == "k1_normal" else 3
    T = 1 if case == "t1_single_frame" else 4
    Hp, Wp, H8, W8, H4, W4 = 8, 8, 16, 16, 32, 32

    if case == "k3_all_occluded":
        valid = torch.tensor([[True, False, False], [True, False, False]], device=dev)
        pm = torch.zeros(B, K, H4, W4, device=dev)
        pmid = torch.zeros(B, K, T, Hp, Wp, device=dev)
        qk = torch.zeros((B, K, T), dtype=torch.bool, device=dev)
        ws = torch.zeros(B, K, T, device=dev)
    else:
        valid = torch.ones((B, K), dtype=torch.bool, device=dev)
        pm = (torch.rand(B, K, H4, W4, device=dev) > 0.7).float()
        pmid = torch.rand(B, K, T, Hp, Wp, device=dev)
        qk = torch.ones((B, K, T), dtype=torch.bool, device=dev)
        ws = torch.ones(B, K, T, device=dev)

    x_norm = torch.randn(B, T, Hp, Wp, 128, device=dev)
    f16_shared = torch.randn(B, T, 128, Hp, Wp, device=dev)
    readout = torch.randn(B, K, T, 128, Hp, Wp, device=dev)
    f8 = torch.randn(B, K, T, 64, H8, W8, device=dev)
    f_s4 = torch.randn(B, T, 64, H4, W4, device=dev)

    # All modules start at Step-0 zero-init gates!
    dmf = DiscMFTriton(d_in=128, disc_dim=64, out_dim=64).to(dev)
    ptr = ObjPtrCrossAttnMid(mem_dim=128, num_heads=4, ptr_attn_dim=64, inst_sim_dim=32).to(dev)
    mq = MemQualityHead(mem_dim=128, hidden_dim=64, bottleneck_dim=32).to(dev)
    s8 = S8RecMemBlock(dec_dim=64, c_f4=64, win_dim=64, shift_dim=64, glm_heads=4, glm_head_dim=16).to(dev)

    d_out = dmf(x_norm, pm, pmid, valid_objects=valid, write_scale=ws, qual_ok=qk)
    p_out = ptr(readout, f16_shared, pmid, pm, valid_objects=valid, qual_ok=qk)
    m_out = mq(p_out["readout_k"], pmid, prompt_ptr=p_out["prompt_ptr"], valid_objects=valid)
    s8_out, _ = s8(f8, f_s4, pm, valid_objects=valid, write_scale=m_out["write_scale"], qual_ok=m_out["qual_ok"])

    loss = d_out["feat_2d"].sum() + p_out["readout_k"].sum() + m_out["pred_iou"].sum() + m_out["pred_occ"].sum() + s8_out.sum()
    loss.backward()

    for mname, mod in (("DiscMF", dmf), ("ObjPtr", ptr), ("MemQuality", mq), ("S8RecMem", s8)):
        for pname, p in mod.named_parameters():
            assert p.grad is not None, f"[{case}] Unused DDP parameter {mname}.{pname}"
            assert torch.isfinite(p.grad).all(), f"[{case}] Non-finite grad on {mname}.{pname}"


# ---------------------------------------------------------------------------
# 8. Exact `K=1` Backward-Compat Check vs `VOSLossQ4` + AutocastCUDA Check
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required for Q4 compatibility & autocast check")
def test_vos_multi_obj_loss_q4_k1_compat_and_autocast() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(99)
    B, T, H, W = 2, 4, 64, 64

    base = VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.5, tversky_weight=1.0, boundary_tversky_weight=0.5)
    q4_base = make_vos_loss_q4(base, device=dev, fixed_lovasz_seed=True)
    q4_mo_only_obj = make_vos_multi_obj_loss_q4(
        base, device=dev, fixed_lovasz_seed=True, mo_ce_weight=0.0, mo_obj_weight=1.0, mo_compete_weight=0.0
    )

    logits = torch.randn(B, T, 1, H, W, device=dev, dtype=torch.bfloat16)
    targets = (torch.rand(B, T, 1, H, W, device=dev) > 0.7).to(dtype=torch.uint8)

    l1 = logits.clone().requires_grad_(True)
    l2 = logits.clone().requires_grad_(True)
    loss_base, _ = q4_base(l1, targets)
    loss_base.backward()
    loss_mo, _ = q4_mo_only_obj(l2, targets)
    loss_mo.backward()
    assert abs(loss_base.item() - loss_mo.item()) < 1e-6
    assert torch.equal(l1.grad, l2.grad)

    # Verify Term 1 at K=1 matches exact binary BCE
    q4_mo_ce_only = make_vos_multi_obj_loss_q4(
        base, device=dev, mo_ce_weight=1.0, mo_obj_weight=0.0, mo_compete_weight=0.0, mo_prompt_ce_scale=1.0
    )
    l3 = logits.clone().requires_grad_(True)
    loss_ce_k1, m_ce = q4_mo_ce_only(l3, targets)
    bce_ref = F.binary_cross_entropy_with_logits(logits.float(), targets.float())
    assert abs(loss_ce_k1.item() - bce_ref.item()) < 1e-5
    assert m_ce["loss_mo_compete"] == 0.0

    # Verify AutocastCUDA works cleanly on all 3 custom ops & all 4 modules
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        dmf = DiscMFTriton(d_in=128, disc_dim=64, out_dim=64).to(dev)
        ptr = ObjPtrCrossAttnMid(mem_dim=128, num_heads=4, ptr_attn_dim=64, inst_sim_dim=32).to(dev)
        mq = MemQualityHead(mem_dim=128, hidden_dim=64, bottleneck_dim=32).to(dev)
        s8 = S8RecMemBlock(dec_dim=64, c_f4=64, win_dim=64, shift_dim=64, glm_heads=4, glm_head_dim=16).to(dev)

        x_ac = torch.randn(1, 3, 8, 8, 128, device=dev, requires_grad=True)
        pm_ac = (torch.rand(1, 2, 32, 32, device=dev) > 0.7).float()
        pmid_ac = torch.rand(1, 2, 3, 8, 8, device=dev)
        r_ac = torch.randn(1, 2, 3, 128, 8, 8, device=dev, requires_grad=True)
        f16_ac = torch.randn(1, 3, 128, 8, 8, device=dev)
        f8_ac = torch.randn(1, 2, 3, 64, 16, 16, device=dev, requires_grad=True)
        fs4_ac = torch.randn(1, 3, 64, 32, 32, device=dev)

        do = dmf(x_ac, pm_ac, pmid_ac)
        po = ptr(r_ac, f16_ac, pmid_ac, pm_ac)
        mo = mq(po["readout_k"], pmid_ac, prompt_ptr=po["prompt_ptr"])
        s8o, _ = s8(f8_ac, fs4_ac, pm_ac, write_scale=mo["write_scale"], qual_ok=mo["qual_ok"])
        (do["feat_2d"].sum() + po["readout_k"].sum() + mo["pred_iou"].sum() + s8o.sum()).backward()
        assert x_ac.grad is not None and torch.isfinite(x_ac.grad).all()
        assert f8_ac.grad is not None and torch.isfinite(f8_ac.grad).all()


# ---------------------------------------------------------------------------
# 9. Non-Negative `MemQualityHead` Write Gate (`#970`/`#971`/`#979`)
# ---------------------------------------------------------------------------


def _mq_write_gate_case(device_str: str, g_val: float, compiled: bool = False) -> None:
    dev = torch.device(device_str)
    torch.manual_seed(979)
    B, K, T, D, Hp, Wp = 2, 3, 4, 32, 8, 8
    mq = MemQualityHead(mem_dim=D, hidden_dim=32, bottleneck_dim=16, qual_write_thresh=0.35).to(dev)
    with torch.no_grad():
        mq.mem_qual_gate.fill_(g_val)
    readout = torch.randn(B, K, T, D, Hp, Wp, device=dev)
    probs = torch.rand(B, K, T, Hp, Wp, device=dev)
    valid = torch.tensor([[True, True, False], [True, False, True]], device=dev)
    w_out = torch.randn(B, K, T, device=dev)

    fwd = torch.compile(mq, fullgraph=True, dynamic=False) if compiled else mq
    out = fwd(readout, probs, valid_objects=valid)
    (out["write_scale"] * w_out).sum().backward()
    grad_g = mq.mem_qual_gate.grad.item()

    q = out["q_score"].detach().float()
    t = torch.tanh(torch.tensor(g_val, dtype=torch.float32, device=dev))
    gate_fwd = t.clamp_min(0.0)
    raw_ws = 1.0 + gate_fwd * (q - 0.5)
    exp_ws = raw_ws.clamp(0.1, 1.5)
    assert (out["write_scale"].float() - exp_ws).abs().max().item() < 1e-6, f"g={g_val}: write_scale mismatch"
    assert out["write_scale"].min().item() >= 0.1 - 1e-7

    exp_thresh = 0.35 * gate_fwd.item()
    exp_ok = (q >= exp_thresh) & valid.unsqueeze(-1)
    assert torch.equal(out["qual_ok"], exp_ok), f"g={g_val}: qual_ok mismatch"

    # Analytic gradient: slope 1 for tanh(g) >= 0, leak 0.25 for tanh(g) < 0, times sech^2(g), masked by the clamp
    slope = 1.0 if t.item() >= 0.0 else MemQualityHead.MEM_QUAL_GATE_LEAK
    in_range = ((raw_ws >= 0.1) & (raw_ws <= 1.5)).float()
    exp_grad = (w_out * (q - 0.5) * in_range).sum().item() * slope * (1.0 - t.item() ** 2)
    assert abs(grad_g - exp_grad) <= 1e-5 * max(1.0, abs(exp_grad)), f"g={g_val}: grad {grad_g} != {exp_grad}"

    if g_val <= 0.0:
        # Negative or zero gate: forward is exactly the identity write modulation (never inverted)
        assert (out["write_scale"] - 1.0).abs().max().item() == 0.0
        assert torch.equal(out["qual_ok"], valid.unsqueeze(-1).expand(B, K, T))
    if g_val < 0.0:
        assert grad_g != 0.0, "leaky STE must keep a non-zero gradient for g < 0"


@pytest.mark.parametrize("g_val", [0.0, -0.5, -2.0, 0.7])
def test_mem_quality_write_gate_nonneg_leaky_ste(g_val: float) -> None:
    """Forward gate == relu(tanh g) (never inverts write weights), leaky grad for g<0, exact step-0 identity."""
    _mq_write_gate_case("cpu", g_val)


def test_mem_quality_write_gate_step0_matches_old_tanh_gate() -> None:
    """At g == 0 the new gate's value and gradient equal the original `tanh(g)` gate (step-0 unchanged)."""
    torch.manual_seed(980)
    B, K, T, D, Hp, Wp = 2, 2, 3, 32, 8, 8
    mq = MemQualityHead(mem_dim=D, hidden_dim=32, bottleneck_dim=16)
    readout = torch.randn(B, K, T, D, Hp, Wp)
    probs = torch.rand(B, K, T, Hp, Wp)
    w_out = torch.randn(B, K, T)
    out = mq(readout, probs)
    (out["write_scale"] * w_out).sum().backward()
    q = out["q_score"].detach()
    old_g = torch.zeros((), requires_grad=True)
    old_ws = (1.0 + torch.tanh(old_g) * (q - 0.5)).clamp(0.1, 1.5)
    (old_ws * w_out).sum().backward()
    assert torch.equal(out["write_scale"].detach(), old_ws.detach())
    assert abs(mq.mem_qual_gate.grad.item() - old_g.grad.item()) < 1e-6


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required for fullgraph compile check")
@pytest.mark.parametrize("g_val", [-0.5, 0.7])
def test_mem_quality_write_gate_cuda_fullgraph_compile(g_val: float) -> None:
    """The gate compiles under `fullgraph=True` (as in the submodule-split `mid_corr_block.mem_quality`)."""
    torch._dynamo.reset()
    _mq_write_gate_case("cuda", g_val, compiled=True)
