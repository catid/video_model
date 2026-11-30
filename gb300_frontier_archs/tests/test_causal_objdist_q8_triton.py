"""Comprehensive CPU + FP64 gradcheck + GB300 Triton 3.9 parity, determinism, compile, HW audit & speed tests (`#514`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_frontier_archs.gen9_frontier.arch_pillars import (
    CausalObjDistQ8,
    compute_causal_obj_dist_q8_loss,
)
from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import (
    CausalObjDistQ8Triton,
    _spatial_mask_prep_ref,
    attach_causal_obj_dist_q8_triton_runtime_hooks,
    causal_scan_pytorch_ref,
    get_q8_triton_compiled_kernels,
    patch_causal_obj_dist_q8_triton,
    q2s_attn_pytorch_ref,
    s4_readout_pytorch_ref,
    triton_q8_causal_scan,
    triton_q8_q2s_attn,
    triton_q8_s4_competitive_readout,
    triton_q8_spatial_mask_prep,
)


# ---------------------------------------------------------------------------
# 1. Static Hygiene, Custom-Op Registration & Meta / FakeTensorMode Tests
# ---------------------------------------------------------------------------


def test_q8_triton_static_hygiene_and_custom_op_registration() -> None:
    src_path = Path(__file__).resolve().parent.parent / "gen9_frontier" / "causal_objdist_q8_triton.py"
    forbidden = (
        ".amax(",
        "QuACK",
        "/home/catid/second",
        "torch.save(",
        "TrunkCUDAGraph",
        "YaadCUDAGraph",
        "RMSNorm2D",
        "atomic_add",
    )
    hits: list[str] = []
    for lineno, line in enumerate(src_path.read_text().splitlines(), start=1):
        for tok in forbidden:
            if tok in line and f'"{tok}"' not in line and f"'{tok}'" not in line:
                hits.append(f"{lineno}:{tok}")
    assert not hits, f"Forbidden tokens found in causal_objdist_q8_triton.py: {hits}"

    for op_name in (
        "spatial_mask_prep",
        "causal_scan_fwd",
        "causal_scan_bwd",
        "causal_scan_from_fg_fwd",
        "s4_readout_fwd",
        "s4_readout_bwd",
        "q2s_attn_fwd",
        "q2s_attn_bwd",
    ):
        assert hasattr(torch.ops.gb300_q8_triton, op_name), f"Missing custom op {op_name}"
    for removed in ("causal_scan", "s4_readout"):
        assert not hasattr(torch.ops.gb300_q8_triton, removed), f"Dead non-autograd alias still registered: {removed}"


def test_q8_triton_fake_tensor_non_aliasing_and_optimizer_routing() -> None:
    from second_opt.optimizers.common import _is_aux_conv_normuon_eligible, _is_post_trunk_aux_conv
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from gb300_frontier_archs.transfer_ablations.recipes import audit_model_compliance

    # 1. FakeTensorMode non-aliasing across all 5 ops!
    with FakeTensorMode():
        fg = torch.empty((2, 4, 8, 8))
        lb, fgov = torch.ops.gb300_q8_triton.spatial_mask_prep(fg, 0.05, 0.20)
        assert lb.shape == (2, 4, 2, 64) and fgov.shape == (2, 4)
        assert lb is not fg and fgov is not fg

        qi = torch.empty((2, 8, 4, 64), dtype=torch.bfloat16)
        k = torch.empty((2, 4, 4, 64, 64), dtype=torch.bfloat16)
        v = torch.empty((2, 4, 4, 64, 64), dtype=torch.bfloat16)
        occ = torch.empty((2, 4))
        wq = torch.empty((8, 4, 64))
        we = torch.empty((8, 4, 64))
        wocc = torch.empty((8, 4, 64))
        bg = torch.empty((8, 4, 64))
        nw = torch.empty((4, 64))
        qs, ea, lse, ir, ss = torch.ops.gb300_q8_triton.causal_scan_fwd(
            qi, k, v, lb, occ, fgov, wq, we, wocc, bg, nw, 4, 1e-6
        )
        assert qs.shape == (2, 4, 8, 4, 64) and qs is not qi
        grads = torch.ops.gb300_q8_triton.causal_scan_bwd(
            qs, qi, qs, k, v, lb, occ, fgov, wq, we, wocc, nw, ea, lse, ir, ss, 4
        )
        assert len(grads) == 8 and grads[0].shape == qi.shape and grads[1].shape == k.shape

        qf4 = torch.empty((8, 8, 128), dtype=torch.bfloat16)
        f4 = torch.empty((8, 128, 32, 32), dtype=torch.bfloat16)
        al = torch.empty((1,))
        sb, b_s4, bgl = torch.ops.gb300_q8_triton.s4_readout_fwd(qf4, f4, al, 4)
        assert sb.shape == (8, 1, 32, 32) and b_s4.shape == (8, 1, 32, 32) and bgl.shape == (8, 1, 32, 32)
        dq, df, da = torch.ops.gb300_q8_triton.s4_readout_bwd(sb, b_s4, bgl, qf4, f4, al, 4)
        assert dq.shape == qf4.shape and df.shape == f4.shape and da.shape == al.shape
        qs_f = torch.empty((8, 64, 4, 64), dtype=torch.bfloat16)
        kq_f = torch.empty((8, 8, 4, 64), dtype=torch.bfloat16)
        vq_f = torch.empty((8, 8, 4, 64), dtype=torch.bfloat16)
        qo_f, qlse_f = torch.ops.gb300_q8_triton.q2s_attn_fwd(qs_f, kq_f, vq_f)
        assert qo_f.shape == qs_f.shape and qlse_f.shape == (8, 4, 64)
        assert not torch._C._is_alias_of(qo_f, qs_f)
        dqs_f, dkq_f, dvq_f = torch.ops.gb300_q8_triton.q2s_attn_bwd(qo_f, qs_f, kq_f, vq_f, qo_f, qlse_f)
        assert dqs_f.shape == qs_f.shape and dkq_f.shape == kq_f.shape and dvq_f.shape == vq_f.shape
        fg_f = torch.empty((2, 4, 4, 4), dtype=torch.float32)
        qfg_out = torch.ops.gb300_q8_triton.causal_scan_from_fg_fwd(
            qi, k, v, fg_f, occ, wq, we, wocc, bg, nw, 4, 1e-6, 0.05, 0.20
        )
        assert qfg_out[0].shape == (2, 4, 8, 4, 64)
        assert not torch._C._is_alias_of(qfg_out[0], qi)
        # Mixed-dtype FakeTensor check: q_state.dtype must always match q_init.dtype!
        qi_fp32 = torch.empty((2, 8, 4, 64), dtype=torch.float32)
        qs_mix_fake = torch.ops.gb300_q8_triton.causal_scan_fwd(
            qi_fp32, k, v, lb, occ, fgov, wq, we, wocc, bg, nw, 4, 1e-6
        )[0]
        assert qs_mix_fake.dtype == torch.float32
        qs_mix_fg_fake = torch.ops.gb300_q8_triton.causal_scan_from_fg_fwd(
            qi_fp32, k, v, fg_f, occ, wq, we, wocc, bg, nw, 4, 1e-6, 0.05, 0.20
        )[0]
        assert qs_mix_fg_fake.dtype == torch.float32

    # 1b. Empty-tensor (numel==0) + CPU BF16 autocast FP32 x_mid regression checks (#555)
    import warnings

    qi_e = torch.zeros((2, 8, 4, 64), requires_grad=True)
    k_e = torch.zeros((2, 0, 4, 16, 64), requires_grad=True)
    v_e = torch.zeros((2, 0, 4, 16, 64), requires_grad=True)
    lb_e = torch.zeros((2, 0, 2, 16))
    occ_e = torch.zeros((2, 0))
    fgov_e = torch.zeros((2, 0))
    wq_e = torch.zeros((8, 4, 64), requires_grad=True)
    we_e = torch.zeros((8, 4, 64), requires_grad=True)
    wocc_e = torch.zeros((8, 4, 64), requires_grad=True)
    bg_e = torch.zeros((8, 4, 64), requires_grad=True)
    nw_e = torch.ones((4, 64), requires_grad=True)
    qs_e = torch.ops.gb300_q8_triton.causal_scan_fwd(
        qi_e, k_e, v_e, lb_e, occ_e, fgov_e, wq_e, we_e, wocc_e, bg_e, nw_e, 4, 1e-6
    )[0]
    assert qs_e.shape == (2, 0, 8, 4, 64)
    qs_e.sum().backward()
    assert qi_e.grad is not None and float(qi_e.grad.abs().max()) == 0.0
    qf4_e = torch.zeros((0, 8, 64), requires_grad=True)
    f4_e = torch.zeros((0, 64, 8, 8), requires_grad=True)
    al_e = torch.tensor([0.2], requires_grad=True)
    sb_e, b_e, bg_s4_e = torch.ops.gb300_q8_triton.s4_readout_fwd(qf4_e, f4_e, al_e, 4)
    assert sb_e.shape == (0, 1, 8, 8) and b_e.shape == (0, 1, 8, 8) and bg_s4_e.shape == (0, 1, 8, 8)
    (sb_e.sum() + b_e.sum() + bg_s4_e.sum()).backward()
    assert al_e.grad is not None and float(al_e.grad.abs().max()) == 0.0
    qs_a_e = torch.zeros((0, 16, 4, 64), requires_grad=True)
    kq_a_e = torch.zeros((0, 8, 4, 64), requires_grad=True)
    vq_a_e = torch.zeros((0, 8, 4, 64), requires_grad=True)
    qo_a_e = torch.ops.gb300_q8_triton.q2s_attn_fwd(qs_a_e, kq_a_e, vq_a_e)[0]
    assert qo_a_e.shape == (0, 16, 4, 64)
    qo_a_e.sum().backward()
    assert qs_a_e.grad is not None and qs_a_e.grad.shape == qs_a_e.shape
    mod_cpu = CausalObjDistQ8Triton(d_model=64, c_f4=32, d_q=64, n_fg=4, n_bg=4, n_heads=2)
    x_fp32 = torch.randn(1, 2, 4, 4, 64, dtype=torch.float32)
    pm_cpu = torch.zeros(1, 1, 8, 8, dtype=torch.float32)
    pm_cpu[:, :, 2:6, 2:6] = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            dx_c, qs_c = mod_cpu.forward_mid(x_fp32, pm_cpu)
    assert dx_c.dtype == torch.float32 and qs_c.shape == (1, 2, 8, 64)
    assert not any("Mismatch dtype" in str(w.message) for w in caught), f"Got dtype mismatch warning: {caught}"

    # 2. P0 Optimizer Routing Contract + 48/48 Tier-1 + 1.0000x ZeRO-1 on meta model!
    with torch.device("meta"):
        m = build_vos_model(
            "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch"
        )
    rep = patch_causal_obj_dist_q8_triton(m)
    assert rep["patched"] == 1
    part = partition_vos_model(m)
    comp = audit_model_compliance(m, part)
    assert comp["n_tier1_matrices"] == 48
    assert abs(float(comp["zero1_8gpu_imbalance"]) - 1.0) < 1e-6

    p1_n = p2_n = cadam_n = 0
    for name, p in m.named_parameters():
        if "obj_dist_q8" not in name:
            continue
        if _is_aux_conv_normuon_eligible(name, p):
            if _is_post_trunk_aux_conv(name):
                p2_n += int(p.numel())
            else:
                p1_n += int(p.numel())
        else:
            cadam_n += int(p.numel())
    assert p1_n == 0, f"Phase-1 NorMuon leak detected: {p1_n}"
    assert p2_n == 1_933_312  # Exact Phase-2 aux_conv_normuon parameter count!
    assert cadam_n == 11_010  # base_queries + 4 gate tensors + norms + scalars shielded on C-AdamW!


# ---------------------------------------------------------------------------
# 2. CPU Causality, Pinning, Occlusion Freeze & Analytical FP64 Gradchecks
# ---------------------------------------------------------------------------


def test_q8_triton_fp64_gradcheck_scan_and_s4_readout_cpu() -> None:
    torch.manual_seed(42)
    B, T, Q, H, N, HD = 2, 3, 4, 2, 5, 4
    qi = torch.randn(B, Q, H, HD, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, T, H, N, HD, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, T, H, N, HD, dtype=torch.float64, requires_grad=True)
    lb = torch.randn(B, T, 2, N, dtype=torch.float64) * 0.5
    occ = torch.tensor([[1.0, 0.8, 0.0], [1.0, 0.0, 0.6]], dtype=torch.float64)
    fgov = torch.tensor([[0.0, 0.2, 0.9], [0.0, 1.0, 0.1]], dtype=torch.float64)
    wq = torch.randn(Q, H, HD, dtype=torch.float64, requires_grad=True)
    we = torch.randn(Q, H, HD, dtype=torch.float64, requires_grad=True)
    wocc = torch.randn(Q, H, HD, dtype=torch.float64, requires_grad=True)
    bg = torch.randn(Q, H, HD, dtype=torch.float64, requires_grad=True)
    nw = torch.ones(H, HD, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda *a: triton_q8_causal_scan(a[0], a[1], a[2], lb, occ, fgov, a[3], a[4], a[5], a[6], a[7], n_fg=2),
        (qi, k, v, wq, we, wocc, bg, nw),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    qf4 = torch.randn(3, 6, 8, dtype=torch.float64, requires_grad=True)
    f4 = torch.randn(3, 8, 3, 4, dtype=torch.float64, requires_grad=True)
    al = torch.tensor([0.35], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: triton_q8_s4_competitive_readout(a, b, c, n_fg=3),
        (qf4, f4, al),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    qs64 = torch.randn(2, 7, 2, 4, dtype=torch.float64, requires_grad=True)
    kq64 = torch.randn(2, 5, 2, 4, dtype=torch.float64, requires_grad=True)
    vq64 = torch.randn(2, 5, 2, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: triton_q8_q2s_attn(a, b, c),
        (qs64, kq64, vq64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_q8_triton_module_causality_pinning_and_occlusion_freeze_cpu() -> None:
    torch.manual_seed(7)
    B, T, Hp, Wp, D, c4 = 2, 5, 8, 8, 64, 32
    mod = CausalObjDistQ8Triton(d_model=D, c_f4=c4, d_q=64, n_fg=4, n_bg=4, n_heads=2)
    x = torch.randn(B, T, Hp, Wp, D)
    pm = torch.zeros(B, 1, Hp * 4, Wp * 4)
    pm[:, :, 4:12, 4:12] = 1.0
    ml = torch.randn(B, T, 1, Hp, Wp)
    conf = torch.full((B, T), 0.85)

    # Step-0 identity (`gamma_q == 0, alpha_q == 0`)
    dx0, qs0 = mod.forward_mid(x, pm, mid_mask_logits=ml, conf=conf)
    assert float(dx0.abs().max().item()) == 0.0
    f4 = torch.randn(B * T, c4, Hp * 4, Wp * 4)
    sb0, _, _ = mod.compute_s4_readout(f4, qs0)
    assert float(sb0.abs().max().item()) == 0.0

    with torch.no_grad():
        mod.gamma_q.fill_(0.25)
        mod.alpha_q.fill_(0.40)

    # Strict causality: corrupting frames t>=3 produces 0.0 change on q_state[:, :3] & dx[:, :3]!
    x_fut = x.clone()
    x_fut[:, 3:] += 8.0
    ml_fut = ml.clone()
    ml_fut[:, 3:] -= 8.0
    dx_a, qs_a = mod.forward_mid(x, pm, mid_mask_logits=ml, conf=conf)
    dx_b, qs_b = mod.forward_mid(x_fut, pm, mid_mask_logits=ml_fut, conf=conf)
    assert float((qs_a[:, :3] - qs_b[:, :3]).abs().max().item()) == 0.0
    assert float((dx_a[:, :3] - dx_b[:, :3]).abs().max().item()) == 0.0

    # Q_fg[0] strictly pinned read-only across ALL t=0..T-1!
    for t in range(1, T):
        assert float((qs_a[:, t, 0] - qs_a[:, 0, 0]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. GB300 CUDA Triton 3.9 Parity, Determinism, Compile, HW Audit & Speed
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape_cfg", [(2, 8, 32, 32), (2, 5, 7, 9), (1, 1, 16, 16)])
def test_q8_triton_cuda_exact_parity_fwd_bwd_and_zero_determinism(
    dtype: torch.dtype, shape_cfg: tuple[int, int, int, int]
) -> None:
    """Verify exact Triton fwd+bwd parity vs PyTorch ref across FP32 & BF16, odd N, T=1, and 0.0 determinism!"""
    torch.manual_seed(123)
    dev = torch.device("cuda")
    B, T, Hp, Wp = shape_cfg
    N = Hp * Wp
    Q, N_FG, H, HD = 8, 4, 4, 64

    # 1. Kernel A (`spatial_mask_prep`) exact parity + 0.0 determinism
    fg = torch.rand(B, T, Hp, Wp, device=dev, dtype=torch.float32)
    lb_t, ov_t = triton_q8_spatial_mask_prep(fg)
    lb_r, ov_r = _spatial_mask_prep_ref(fg)
    assert float((lb_t - lb_r).abs().max().item()) < 1e-5
    assert float((ov_t - ov_r).abs().max().item()) < 1e-5
    lb_t2, ov_t2 = triton_q8_spatial_mask_prep(fg)
    assert torch.equal(lb_t, lb_t2) and torch.equal(ov_t, ov_t2)

    # 2. Kernel B (`causal_scan`) fwd + exact bwd parity vs PyTorch ref (incl. occ=0 & fg_ov=1!)
    qi = torch.randn(B, Q, H, HD, device=dev, dtype=dtype)
    k = torch.randn(B, T, H, N, HD, device=dev, dtype=dtype)
    v = torch.randn(B, T, H, N, HD, device=dev, dtype=dtype)
    occ = torch.rand(B, T, device=dev, dtype=torch.float32)
    if T >= 3:
        occ[:, 2] = 0.0  # exercise exact occlusion freeze!
    ov = ov_t.clone()
    if T >= 4:
        ov[:, 3] = 1.0  # exercise exact BG guard freeze!
    wq = torch.randn(Q, H, HD, device=dev, dtype=torch.float32) * 0.2
    we = torch.randn(Q, H, HD, device=dev, dtype=torch.float32) * 0.2
    wocc = torch.randn(Q, H, HD, device=dev, dtype=torch.float32) * 0.2
    bg = torch.full((Q, H, HD), -0.5, device=dev, dtype=torch.float32)
    nw = torch.ones(H, HD, device=dev, dtype=torch.float32) + 0.1 * torch.randn(H, HD, device=dev)
    g_out = torch.randn(B, T, Q, H, HD, device=dev, dtype=dtype)

    def _run_scan(use_triton: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        args = [x.detach().clone().requires_grad_(True) for x in (qi, k, v, wq, we, wocc, bg, nw)]
        if use_triton:
            y = triton_q8_causal_scan(args[0], args[1], args[2], lb_t, occ, ov, args[3], args[4], args[5], args[6], args[7], n_fg=N_FG)
        else:
            y = causal_scan_pytorch_ref(args[0], args[1], args[2], lb_t, occ, ov, args[3], args[4], args[5], args[6], args[7], n_fg=N_FG)
        y.backward(g_out)
        return y.detach(), [a.grad.detach() if a.grad is not None else torch.zeros_like(a) for a in args]

    # Poison CUDA caching allocator before running Triton ops to catch ANY uninitialized-memory bug!
    _poison = torch.full((4 * 1024 * 1024,), 999.0, device=dev, dtype=torch.float32)
    del _poison

    y_tri, gs_tri = _run_scan(True)
    y_tri2, gs_tri2 = _run_scan(True)
    y_ref, gs_ref = _run_scan(False)

    # Exact 0.0 bitwise determinism (0 FP-atomics!)
    assert torch.equal(y_tri, y_tri2), "Non-deterministic scan forward!"
    for gi, (g1, g2) in enumerate(zip(gs_tri, gs_tri2)):
        assert torch.equal(g1, g2), f"Non-deterministic scan grad[{gi}]!"
    if T == 1:
        # At T=1 recurrent gates are never used -> Triton must return exact 0.0 (zero uninit garbage!)
        for gi in (3, 4, 5, 6):
            assert float(gs_tri[gi].abs().max().item()) == 0.0, f"T=1 gate grad[{gi}] non-zero!"

    # Pinning check on Triton output
    for t in range(1, T):
        assert torch.equal(y_tri[:, t, 0], y_tri[:, 0, 0])

    # Numerical parity vs PyTorch ref (FP32 ultra-tight; BF16 ULP-aware since 1 ULP @ |y|=6 is 0.03125!)
    y_cos = float(torch.nn.functional.cosine_similarity(y_tri.float().flatten(), y_ref.float().flatten(), dim=0).item())
    y_mean = float((y_tri.float() - y_ref.float()).abs().mean().item())
    y_max = float((y_tri.float() - y_ref.float()).abs().max().item())
    if dtype == torch.float32:
        assert y_max < 2e-5 and y_cos > 0.999999, f"FP32 scan fwd max={y_max}, cos={y_cos}"
    else:
        assert y_cos > 0.9995 and y_mean < 5e-3 and y_max < 0.15, f"BF16 scan fwd max={y_max}, mean={y_mean}, cos={y_cos}"

    for gi, (gt, gr) in enumerate(zip(gs_tri, gs_ref)):
        diff = float((gt.float() - gr.float()).abs().max().item())
        scale_g = max(1.0, float(gr.float().abs().max().item()))
        cos = float(torch.nn.functional.cosine_similarity(gt.float().flatten(), gr.float().flatten(), dim=0).item())
        if float(gr.float().abs().max().item()) > 1e-5:
            assert cos > (0.99999 if dtype == torch.float32 else 0.995), f"Grad[{gi}] cos={cos}, max_diff={diff}"
        if dtype == torch.float32:
            assert (diff / scale_g) < 1e-4, f"FP32 Grad[{gi}] max_diff={diff}, scale={scale_g}"

    # 2b. Kernel D (`q2s_attn`) fwd + bwd parity (incl. zero-copy strided kv view!) + 0.0 determinism
    qs_d = torch.randn(B * T, N, H, HD, device=dev, dtype=dtype)
    kv_q = torch.randn(B * T, Q, 2, H, HD, device=dev, dtype=dtype)

    def _run_q2s(use_triton: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        q_a = qs_d.detach().clone().requires_grad_(True)
        kv_a = kv_q.detach().clone().requires_grad_(True)
        kq_v, vq_v = kv_a[:, :, 0], kv_a[:, :, 1]
        y = triton_q8_q2s_attn(q_a, kq_v, vq_v) if use_triton else q2s_attn_pytorch_ref(q_a, kq_v, vq_v)
        y.backward(torch.ones_like(y) * 0.5)
        return y.detach(), [q_a.grad.detach(), kv_a.grad.detach()]

    yq_tri, gq_tri = _run_q2s(True)
    yq_tri2, gq_tri2 = _run_q2s(True)
    yq_ref, gq_ref = _run_q2s(False)
    assert torch.equal(yq_tri, yq_tri2), "Non-deterministic q2s forward!"
    for gi, (a, b) in enumerate(zip(gq_tri, gq_tri2)):
        assert torch.equal(a, b), f"Non-deterministic q2s grad[{gi}]!"
    q2s_cos = float(torch.nn.functional.cosine_similarity(yq_tri.float().flatten(), yq_ref.float().flatten(), dim=0).item())
    q2s_max = float((yq_tri.float() - yq_ref.float()).abs().max().item())
    if dtype == torch.float32:
        assert q2s_max < 2e-5 and q2s_cos > 0.999999, f"FP32 q2s fwd max={q2s_max}, cos={q2s_cos}"
    else:
        assert q2s_cos > 0.9995 and q2s_max < 0.12, f"BF16 q2s fwd max={q2s_max}, cos={q2s_cos}"
    for gi, (gt, gr) in enumerate(zip(gq_tri, gq_ref)):
        cos = float(torch.nn.functional.cosine_similarity(gt.float().flatten(), gr.float().flatten(), dim=0).item())
        assert cos > (0.99999 if dtype == torch.float32 else 0.995), f"q2s Grad[{gi}] cos={cos}"

    # 3. Kernel C (`s4_readout`) fwd + bwd parity + 0.0 determinism across BOTH NCHW & channels_last NHWC!
    H4, W4 = max(4, Hp), max(5, Wp)
    C4 = 128
    qf4 = torch.randn(B * T, Q, C4, device=dev, dtype=dtype)
    f4_nchw = torch.randn(B * T, C4, H4, W4, device=dev, dtype=dtype)
    f4_nhwc = f4_nchw.contiguous(memory_format=torch.channels_last)
    al = torch.tensor([0.35], device=dev, dtype=torch.float32)
    gsb = torch.randn(B * T, 1, H4, W4, device=dev, dtype=dtype)
    gb = torch.randn(B * T, 1, H4, W4, device=dev, dtype=torch.float32)
    gbg = torch.randn(B * T, 1, H4, W4, device=dev, dtype=torch.float32)

    for is_cl, f4_cur in ((False, f4_nchw), (True, f4_nhwc)):
        def _run_s4(use_triton: bool) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
            args = [x.detach().clone().requires_grad_(True) for x in (qf4, f4_cur, al)]
            outs = (
                triton_q8_s4_competitive_readout(args[0], args[1], args[2], n_fg=N_FG)
                if use_triton
                else s4_readout_pytorch_ref(args[0], args[1], args[2], n_fg=N_FG)
            )
            torch.autograd.backward(outs, (gsb, gb, gbg))
            return tuple(o.detach() for o in outs), [a.grad.detach() for a in args]

        o_tri, g4_tri = _run_s4(True)
        o_tri2, g4_tri2 = _run_s4(True)
        o_ref, g4_ref = _run_s4(False)

        if is_cl:
            assert g4_tri[1].is_contiguous(memory_format=torch.channels_last), "df4 dropped channels_last!"

        for oi, (a, b) in enumerate(zip(o_tri, o_tri2)):
            assert torch.equal(a, b), f"Non-deterministic s4(cl={is_cl}) out[{oi}]"
        for gi, (a, b) in enumerate(zip(g4_tri, g4_tri2)):
            assert torch.equal(a, b), f"Non-deterministic s4(cl={is_cl}) grad[{gi}]"

        for oi, (ot, oref) in enumerate(zip(o_tri, o_ref)):
            om = float((ot.float() - oref.float()).abs().max().item())
            oc = float(torch.nn.functional.cosine_similarity(ot.float().flatten(), oref.float().flatten(), dim=0).item())
            if dtype == torch.float32:
                assert om < 2e-5 and oc > 0.999999, f"FP32 s4(cl={is_cl}) out[{oi}] max={om}, cos={oc}"
            else:
                assert oc > 0.9995 and om < 0.12, f"BF16 s4(cl={is_cl}) out[{oi}] max={om}, cos={oc}"
        for gi, (gt, gr) in enumerate(zip(g4_tri, g4_ref)):
            cos = float(torch.nn.functional.cosine_similarity(gt.float().flatten(), gr.float().flatten(), dim=0).item())
            assert cos > (0.99999 if dtype == torch.float32 else 0.995), f"s4(cl={is_cl}) Grad[{gi}] cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_q8_triton_compile_fullgraph_triton_hooks_hw_audit_and_speed_gate() -> None:
    """Verify `torch.compile(fullgraph=True)` 0 breaks, live Triton hook firing, 0 spills, SMEM<=99KiB, AND <=2.0ms!"""
    import triton

    dev = torch.device("cuda")
    B, T, Hp, Wp, D, c4 = 4, 8, 32, 32, 2048, 128

    mod = CausalObjDistQ8Triton(d_model=D, c_f4=c4, d_q=256, n_fg=4, n_bg=4, n_heads=4).to(dev)
    with torch.no_grad():
        mod.gamma_q.fill_(0.2)
        mod.alpha_q.fill_(0.3)

    x = torch.randn(B, T, Hp, Wp, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    pm = torch.zeros(B, 1, 512, 512, device=dev, dtype=torch.float32)
    pm[:, :, 100:200, 100:200] = 1.0
    ml = torch.randn(B, T, 1, Hp, Wp, device=dev, dtype=torch.bfloat16)
    cf = torch.full((B, T), 0.9, device=dev, dtype=torch.float32)
    f4 = torch.randn(B * T, c4, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)

    # 1. `torch.compile(fullgraph=True)` 0 graph breaks on BOTH forward_mid & compute_s4_readout under BF16 autocast!
    torch._dynamo.reset()
    mid_c = torch.compile(mod.forward_mid, fullgraph=True)
    s4_c = torch.compile(mod.compute_s4_readout, fullgraph=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        dx_c, qs_c = mid_c(x, pm, mid_mask_logits=ml, conf=cf)
        sb_c, bs4_c, bgs_c = s4_c(f4, qs_c)
        (dx_c.sum() + sb_c.sum() + bs4_c.sum() + bgs_c.sum()).backward()
    mod.zero_grad(set_to_none=True)
    x.grad = None
    f4.grad = None

    # 2. Live post-warmup Triton launch hook firing check!
    hook_hits = 0

    def _on_launch(_meta: object) -> None:
        nonlocal hook_hits
        hook_hits += 1

    triton.knobs.runtime.launch_enter_hook.add(_on_launch)
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dx_h, qs_h = mod.forward_mid(x, pm, mid_mask_logits=ml, conf=cf)
            sb_h, bs4_h, bgs_h = mod.compute_s4_readout(f4, qs_h)
            (dx_h.sum() + sb_h.sum() + bs4_h.sum() + bgs_h.sum()).backward()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_on_launch)
        mod.zero_grad(set_to_none=True)
        x.grad = None
        f4.grad = None
    assert hook_hits >= 5, f"Expected >=5 Triton kernel launches observed by hook, got {hook_hits}"

    # 3. Hardware Audit: 0 register spills & SMEM <= 99 KiB across ALL compiled kernels!
    hw = get_q8_triton_compiled_kernels()
    assert len(hw) >= 5, f"Expected >=5 compiled Triton kernels, got {list(hw)}"
    for kname, stats in hw.items():
        assert stats["n_spills"] == 0, f"Register spill in {kname}: {stats}"
        assert stats["shared_bytes"] <= 99 * 1024, f"SMEM > 99 KiB in {kname}: {stats}"

    # 4. GB300 Speed Benchmark (`512^2 B=4 T=8`, channels_last f4, fwd+bwd)
    f4_cl = f4.detach().contiguous(memory_format=torch.channels_last).requires_grad_(True)
    g_dx = torch.randn_like(x)
    g_sb = torch.randn(B * T, 1, 128, 128, device=dev, dtype=torch.bfloat16)
    g_bs4 = torch.randn(B, T, 1, 128, 128, device=dev, dtype=torch.float32)
    g_bgs = torch.randn(B, T, 1, 128, 128, device=dev, dtype=torch.float32)

    def _bench(fn, iters: int = 25) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        e1.synchronize()
        return float(e0.elapsed_time(e1)) / float(iters)

    def _run_triton_eager() -> None:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dx, qs = mod.forward_mid(x, pm, mid_mask_logits=ml, conf=cf)
            sb, bs4, bgs = mod.compute_s4_readout(f4_cl, qs)
        torch.autograd.backward((dx, sb, bs4, bgs), (g_dx, g_sb, g_bs4, g_bgs))
        mod.zero_grad(set_to_none=True)
        x.grad = None
        f4_cl.grad = None

    def _run_triton_compiled() -> None:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dx, qs = mid_c(x, pm, mid_mask_logits=ml, conf=cf)
            sb, bs4, bgs = s4_c(f4_cl, qs)
        torch.autograd.backward((dx, sb, bs4, bgs), (g_dx, g_sb, g_bs4, g_bgs))
        mod.zero_grad(set_to_none=True)
        x.grad = None
        f4_cl.grad = None

    def _comb(x_in, pm_in, ml_in, cf_in, f4_in):
        dx, qs = mod.forward_mid(x_in, pm_in, mid_mask_logits=ml_in, conf=cf_in)
        sb, bs4, bgs = mod.compute_s4_readout(f4_in, qs)
        return dx, sb, bs4, bgs

    comb_c = torch.compile(_comb, fullgraph=True)

    def _run_triton_1graph() -> None:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dx, sb, bs4, bgs = comb_c(x, pm, ml, cf, f4_cl)
        torch.autograd.backward((dx, sb, bs4, bgs), (g_dx, g_sb, g_bs4, g_bgs))
        mod.zero_grad(set_to_none=True)
        x.grad = None
        f4_cl.grad = None

    t_eager_ms = _bench(_run_triton_eager)
    t_comp_ms = _bench(_run_triton_compiled)
    t_1g_ms = _bench(_run_triton_1graph)

    # Pure GPU CUDA kernel time (via torch.profiler) + Saturated-GPU step delta (real 400M training analog)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            _run_triton_1graph()
        torch.cuda.synchronize()
    t_gpu_ms = float(sum(e.self_device_time_total for e in prof.key_averages())) / 5000.0

    w1 = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    w2 = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)

    def _base_work() -> None:
        for _ in range(8):
            _ = torch.mm(w1, w2)

    t_sat_base = _bench(_base_work, iters=12)

    def _sat_plus() -> None:
        _base_work()
        _run_triton_1graph()

    t_sat_delta = _bench(_sat_plus, iters=12) - t_sat_base

    # Also test compute_aux_losses drop-in API (target + sibling distractor supervision!)
    tgt = torch.zeros(B, T, 1, 512, 512, device=dev)
    tgt[:, :, :, 100:200, 100:200] = 1.0
    dist = torch.zeros_like(tgt)
    dist[:, :, :, 260:360, 260:360] = 1.0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        dx_a, qs_a = mod.forward_mid(x, pm, mid_mask_logits=ml, conf=cf)
        _, bs4_a, bgs_a = mod.compute_s4_readout(f4_cl, qs_a)
        l_aux, met = mod.compute_aux_losses(bs4_a, bgs_a, tgt, distractor_mask=dist)
    assert torch.isfinite(l_aux) and float(l_aux.item()) > 0.0
    assert "loss_q8_aux" in met and "loss_q8_dist" in met

    print(
        f"\n[GB300 Q8 Triton 512^2 B=4 T=8] "
        f"pure_gpu={t_gpu_ms:.3f} ms | sat_step_delta=+{t_sat_delta:.3f} ms | "
        f"1graph={t_1g_ms:.3f} ms | 2graph={t_comp_ms:.3f} ms | eager={t_eager_ms:.3f} ms | "
        f"kernels={len(hw)} (0 spills, max_smem={max(v['shared_bytes'] for v in hw.values())/1024:.2f} KiB)"
    )
    # Strict #514 speed target: <= 2.0 ms/step (vs 27-29.7 ms eager / 12.0 ms compiled baseline!)
    assert t_gpu_ms <= 1.50, f"Pure GPU kernel time > 1.50 ms: {t_gpu_ms:.3f} ms"
    assert t_sat_delta <= 2.00, f"Saturated-GPU step delta > 2.00 ms target: +{t_sat_delta:.3f} ms"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_q8_triton_full_model_regional_compile_eval_guard_and_ddp_strides() -> None:
    """Verify full-model wiring with `regional_compile` + `eval_eager_guard` (`0` post-eval recompiles & `0` DDP stride mismatches)."""
    from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import (
        attach_causal_obj_dist_q8_triton_runtime_hooks,
        reinstall_gen9_q8_triton_decoder_forward,
    )
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile, eval_eager_guard
    from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import patch_stem_decoder_lossless_wave5
    from second_opt.vos.models import build_vos_model

    dev = torch.device("cuda")
    torch._dynamo.reset()
    m = build_vos_model(
        "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
        t_len=4,
        img_size=256,
        hyena_backend="pytorch",
    ).to(dev)
    rep = patch_causal_obj_dist_q8_triton(m)
    assert rep["patched"] == 1
    patch_stem_decoder_lossless_wave5(m)
    assert reinstall_gen9_q8_triton_decoder_forward(m) is True
    apply_regional_compile(m, mode="default", dynamic=False)
    h_info = attach_causal_obj_dist_q8_triton_runtime_hooks(m, compile_mid=True)
    assert h_info["attached"] is True and h_info["triton_fused"] is True

    q8_m = getattr(m.mid_corr_block, "_orig_mod", m.mid_corr_block).obj_dist_q8
    with torch.no_grad():
        q8_m.gamma_q.fill_(0.15)
        q8_m.alpha_q.fill_(0.25)

    frames = torch.randn(1, 4, 3, 256, 256, device=dev, dtype=torch.bfloat16)
    pm = torch.zeros(1, 1, 256, 256, device=dev, dtype=torch.float32)
    pm[:, :, 64:128, 64:128] = 1.0

    def _train_step() -> None:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(frames, pm, return_aux=True)
            assert "q8_bias_s4" in out and "q8_bg_lse_s4" in out
            loss = (
                out["mask_logits"].float().mean()
                + 0.08 * out["q8_bias_s4"].float().mean()
                + 0.04 * out["q8_bg_lse_s4"].float().mean()
            )
        assert torch.isfinite(loss)
        loss.backward()

    # Warmup + steady-state check
    _train_step()
    m.zero_grad(set_to_none=True)
    _train_step()

    # Verify EVERY Q8 Triton parameter has finite gradients & exact DDP stride parity!
    stride_mismatches: list[str] = []
    for name, p in q8_m.named_parameters():
        assert p.grad is not None, f"Missing grad on obj_dist_q8.{name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on obj_dist_q8.{name}"
        if p.grad.stride() != p.stride():
            stride_mismatches.append(f"{name}: {p.grad.stride()} != {p.stride()}")
    assert not stride_mismatches, f"DDP grad stride mismatches: {stride_mismatches}"
    m.zero_grad(set_to_none=True)

    # Verify multi-res `eval_eager_guard` triggers 0 post-eval Dynamo recompiles!
    rec0 = torch._dynamo.utils.counters["stats"]["calls_captured"]
    with eval_eager_guard(), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for esz in (192, 256):
            ef = torch.randn(1, 4, 3, esz, esz, device=dev, dtype=torch.bfloat16)
            ep = torch.zeros(1, 1, esz, esz, device=dev, dtype=torch.float32)
            ep[:, :, 32:80, 32:80] = 1.0
            eo = m(ef, ep, return_aux=False)
            assert eo["mask_logits"].shape == (1, 4, 1, esz, esz)
            assert torch.isfinite(eo["mask_logits"]).all()
    _train_step()
    rec1 = torch._dynamo.utils.counters["stats"]["calls_captured"]
    assert rec1 == rec0, f"Post-eval recompiles detected: {rec1 - rec0}"
    del m
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GB300 CUDA required")
def test_q8_triton_bug555_regressions_gpu() -> None:
    """Verify all 4 `#555` audit fixes on GB300 CUDA: FP32 autocast RMSNorm, eps cache key, mixed-dtype Fake/real, empty numel==0."""
    import warnings

    dev = torch.device("cuda")
    torch.manual_seed(555)

    # 1. FP32 x_mid under CUDA BF16 autocast -> 0 F.rms_norm dtype mismatch warnings!
    mod = CausalObjDistQ8Triton(d_model=256, c_f4=128, d_q=256, n_fg=4, n_bg=4, n_heads=4).to(dev)
    x_fp32 = torch.randn(2, 4, 8, 8, 256, device=dev, dtype=torch.float32, requires_grad=True)
    pm = torch.zeros(2, 1, 32, 32, device=dev, dtype=torch.float32)
    pm[:, :, 8:20, 8:20] = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dx, qs = mod.forward_mid(x_fp32, pm)
    assert dx.dtype == torch.float32 and qs.shape == (2, 4, 8, 256)
    assert not any("Mismatch dtype" in str(w.message) for w in caught), f"Got dtype mismatch warning: {caught}"

    # 2. `eps` in `_q8_scan_fwd_kernel` fast-launch ckey -> distinct eps values use distinct cubins!
    B, T, Q, H, N, HD = 2, 4, 8, 4, 64, 64
    qi = torch.randn(B, Q, H, HD, device=dev, dtype=torch.float32) * 0.2
    k = torch.randn(B, T, H, N, HD, device=dev, dtype=torch.float32) * 0.2
    v = torch.randn(B, T, H, N, HD, device=dev, dtype=torch.float32) * 0.2
    lb = torch.randn(B, T, 2, N, device=dev, dtype=torch.float32) * 0.3
    occ = torch.rand(B, T, device=dev, dtype=torch.float32)
    fgov = torch.rand(B, T, device=dev, dtype=torch.float32) * 0.5
    wq = torch.randn(Q, H, HD, device=dev, dtype=torch.float32) * 0.1
    we = torch.randn(Q, H, HD, device=dev, dtype=torch.float32) * 0.1
    wocc = torch.randn(Q, H, HD, device=dev, dtype=torch.float32) * 0.1
    bg = torch.randn(Q, H, HD, device=dev, dtype=torch.float32) * 0.1
    nw = torch.ones(H, HD, device=dev, dtype=torch.float32)
    # Warmup fast-launch cache on eps=1e-6, then invoke eps=1e-1 on identical shape/strides!
    y_e1 = triton_q8_causal_scan(qi, k, v, lb, occ, fgov, wq, we, wocc, bg, nw, eps=1e-6)
    y_e1_2 = triton_q8_causal_scan(qi, k, v, lb, occ, fgov, wq, we, wocc, bg, nw, eps=1e-6)
    y_e2 = triton_q8_causal_scan(qi, k, v, lb, occ, fgov, wq, we, wocc, bg, nw, eps=1e-1)
    r_e1 = causal_scan_pytorch_ref(qi, k, v, lb, occ, fgov, wq, we, wocc, bg, nw, eps=1e-6)
    r_e2 = causal_scan_pytorch_ref(qi, k, v, lb, occ, fgov, wq, we, wocc, bg, nw, eps=1e-1)
    assert float((y_e1 - y_e1_2).abs().max()) == 0.0
    assert float((y_e1 - r_e1).abs().max()) < 5e-5
    assert float((y_e2 - r_e2).abs().max()) < 5e-5
    assert float((y_e1 - y_e2).abs().max()) > 0.1, "eps cache-key collision detected!"

    # 3. Mixed-dtype (q_init, k_all) CUDA real == FakeTensor dtype + torch.compile(fullgraph=True)
    for dt_q, dt_k in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)):
        qi_m = qi.to(dt_q).detach().requires_grad_(True)
        k_m = k.to(dt_k).detach().requires_grad_(True)
        v_m = v.to(dt_k).detach().requires_grad_(True)
        fn = torch.compile(
            lambda q_, k_, v_: torch.ops.gb300_q8_triton.causal_scan_fwd(
                q_, k_, v_, lb, occ, fgov, wq, we, wocc, bg, nw, 4, 1e-6
            )[0],
            fullgraph=True,
        )
        out_m = fn(qi_m, k_m, v_m)
        assert out_m.dtype == dt_q, f"Expected {dt_q}, got {out_m.dtype}"
        out_m.float().mean().backward()
        assert qi_m.grad is not None and qi_m.grad.dtype == dt_q
        assert k_m.grad is not None and k_m.grad.dtype == dt_k
        assert v_m.grad is not None and v_m.grad.dtype == dt_k

    # 4. Empty CUDA tensor (BT=0 / T=0) guard -> exact 0.0 d_alpha (never uninitialized!)
    qf4_0 = torch.empty((0, 8, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    f4_0 = torch.empty((0, 128, 16, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    al_0 = torch.tensor([0.25], device=dev, dtype=torch.float32, requires_grad=True)
    sb_0, b_0, bg_0 = torch.ops.gb300_q8_triton.s4_readout_fwd(qf4_0, f4_0, al_0, 4)
    (sb_0.float().sum() + b_0.sum() + bg_0.sum()).backward()
    assert al_0.grad is not None and torch.isfinite(al_0.grad).all() and float(al_0.grad.abs().max()) == 0.0
    qi_0 = torch.empty((2, 8, 4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_0 = torch.empty((2, 0, 4, 16, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v_0 = torch.empty((2, 0, 4, 16, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    qs_0 = torch.ops.gb300_q8_triton.causal_scan_fwd(
        qi_0, k_0, v_0, torch.empty((2, 0, 2, 16), device=dev), torch.empty((2, 0), device=dev),
        torch.empty((2, 0), device=dev), wq, we, wocc, bg, nw, 4, 1e-6,
    )[0]
    assert qs_0.shape == (2, 0, 8, 4, 64)
    qs_0.float().sum().backward()
    assert qi_0.grad is not None and float(qi_0.grad.abs().max()) == 0.0
    qs_q0 = torch.empty((0, 16, 4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    kq_q0 = torch.empty((0, 8, 4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    vq_q0 = torch.empty((0, 8, 4, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    qo_q0 = torch.ops.gb300_q8_triton.q2s_attn_fwd(qs_q0, kq_q0, vq_q0)[0]
    assert qo_q0.shape == (0, 16, 4, 64)
    qo_q0.float().sum().backward()
    assert qs_q0.grad is not None and qs_q0.grad.shape == qs_q0.shape
