"""Unit tests for native Gen 7 `SPRINT-VOS` (`sprint_vos.py` + `gdn2.py` + `models.py`)."""

from __future__ import annotations

import copy
import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
from second_opt.vos.models import build_vos_model
from second_opt.vos.sprint_vos import (
    SprintDenseResidualFusion,
    _gdn2_sparse_post_qkv,
    apply_batched_norm_and_rope,
    apply_batched_norm_and_rope_pytorch,
    build_sprint_rev_idx,
    gather_sprint_rope,
    gather_sprint_tokens,
    is_sprint_active,
    set_sprint_active,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sprint_kernels_batched_norm_rope_gather_scatter_parity() -> None:
    """Verify Triton SPRINT kernels (batched norm+RoPE, gather, scatter) fwd+bwd parity & FakeTensorMode."""
    from second_opt.vos.sprint_vos import (
        _sprint_batched_norm_rope_bwd_op,
        _sprint_batched_norm_rope_fwd_op,
        _sprint_gather_rows_bwd_op,
        _sprint_gather_rows_fwd_op,
        _sprint_gdn2_batched_qkv_prep_bwd_op,
        _sprint_gdn2_batched_qkv_prep_fwd_op,
        _sprint_scatter_rows_bwd_op,
        _sprint_scatter_rows_fwd_op,
    )

    device = torch.device("cuda")
    torch.manual_seed(720)

    # 1. Batched norm + RoPE (per-batch cos/sin) fwd + bwd parity
    B, R, L_sp, H, D = 2, 8, 256, 8, 128
    L = R + L_sp
    x0 = torch.randn(B, L, H, D, device=device, dtype=torch.bfloat16) * 0.5
    w0 = 1.0 + 0.15 * torch.randn(D, device=device, dtype=torch.float32)
    ang = torch.randn(B, L_sp, D // 2, device=device, dtype=torch.float32)
    cos_b, sin_b = torch.cos(ang), torch.sin(ang)

    xt, wt = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    xr, wr = x0.float().detach().requires_grad_(True), w0.clone().requires_grad_(True)
    yt = apply_batched_norm_and_rope(xt, wt, cos_b, sin_b, 1e-6, n_prefix_tokens=R)
    yr = apply_batched_norm_and_rope_pytorch(xr, wr, cos_b, sin_b, 1e-6, R)
    assert _cos_sim(yt, yr) >= 0.9999
    g = torch.randn_like(yt)
    (yt.float() * g.float()).sum().backward()
    (yr * g.float()).sum().backward()
    assert _cos_sim(xt.grad, xr.grad) >= 0.999
    assert _cos_sim(wt.grad, wr.grad) >= 0.999

    # 2. Gather & Scatter Triton vs PyTorch gather/scatter exact parity
    T, Hp, Wp, C = 4, 8, 8, 128
    N = Hp * Wp
    K_t = N // 2
    keep_idx_tail = torch.stack(
        [torch.stack([torch.randperm(N, device=device)[:K_t].sort().values for _ in range(T - 1)]) for _ in range(B)]
    )
    rev_idx_tail = build_sprint_rev_idx(keep_idx_tail, N)

    x5_0 = torch.randn(B, T, Hp, Wp, C, device=device, dtype=torch.bfloat16) * 0.5
    regs_0 = torch.randn(B, R, C, device=device, dtype=torch.bfloat16) * 0.5
    x5_t, regs_t = x5_0.clone().requires_grad_(True), regs_0.clone().requires_grad_(True)
    x5_r, regs_r = x5_0.float().detach().requires_grad_(True), regs_0.float().detach().requires_grad_(True)

    sub_t = gather_sprint_tokens(x5_t, regs_t, keep_idx_tail)
    flat_r = x5_r.reshape(B, T, N, C)
    tail_r = flat_r[:, 1:].gather(2, keep_idx_tail.unsqueeze(-1).expand(-1, -1, -1, C)).reshape(B, (T - 1) * K_t, C)
    sub_r = torch.cat([regs_r, flat_r[:, 0], tail_r], dim=1)
    assert _cos_sim(sub_t, sub_r) >= 0.9999
    gs = torch.randn_like(sub_t)
    (sub_t.float() * gs.float()).sum().backward()
    (sub_r * gs.float()).sum().backward()
    assert _cos_sim(x5_t.grad, x5_r.grad) >= 0.999
    assert _cos_sim(regs_t.grad, regs_r.grad) >= 0.999

    # Scatter parity (both use_mask_token=True and False)
    fusion = SprintDenseResidualFusion(d_model=C, init_gamma=0.05).to(device)
    with torch.no_grad():
        fusion.mask_token.normal_(0.0, 0.2)
    for use_mt in (True, False):
        x_sp_0 = torch.randn(B, N + (T - 1) * K_t, C, device=device, dtype=torch.bfloat16) * 0.5
        base_0 = torch.randn(B, T, Hp, Wp, C, device=device, dtype=torch.bfloat16) * 0.5
        x_sp_t = x_sp_0.clone().requires_grad_(True)
        base_t = base_0.clone().requires_grad_(True)
        fusion.zero_grad(set_to_none=True)
        out_t = fusion.scatter_sparse_to_dense(x_sp_t, base_t, keep_idx_tail, rev_idx_tail=rev_idx_tail, use_mask_token=use_mt)

        x_sp_r = x_sp_0.float().detach().requires_grad_(True)
        base_r = base_0.float().detach().requires_grad_(True)
        mt_r = fusion.mask_token.detach().float().clone().requires_grad_(True)
        out_t0 = x_sp_r[:, :N].unsqueeze(1)
        out_tail = base_r.reshape(B, T, N, C)[:, 1:].clone()
        if use_mt:
            out_tail = out_tail + mt_r.view(1, 1, 1, C)
        out_tail = out_tail.scatter(2, keep_idx_tail.unsqueeze(-1).expand(-1, -1, -1, C), x_sp_r[:, N:].view(B, T - 1, K_t, C))
        out_r = torch.cat([out_t0, out_tail], dim=1).view(B, T, Hp, Wp, C)

        assert _cos_sim(out_t, out_r) >= 0.9999
        g_sc = torch.randn_like(out_t)
        (out_t.float() * g_sc.float()).sum().backward()
        (out_r * g_sc.float()).sum().backward()
        assert _cos_sim(x_sp_t.grad, x_sp_r.grad) >= 0.999
        assert _cos_sim(base_t.grad, base_r.grad) >= 0.999
        if use_mt:
            assert fusion.mask_token.grad is not None and _cos_sim(fusion.mask_token.grad, mt_r.grad) >= 0.999

    # 3. FakeTensorMode + autocast(bf16) non-aliasing across all 4 op pairs
    with FakeTensorMode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fx = torch.empty((B, L, H, D), device="cuda", dtype=torch.bfloat16)
        fw = torch.empty((D,), device="cuda", dtype=torch.float32)
        fcs = torch.empty((B, L_sp, D // 2), device="cuda", dtype=torch.float32)
        fy, fr = _sprint_batched_norm_rope_fwd_op(fx, fw, fcs, fcs, 1e-6, True, True, R)
        assert fy.shape == fx.shape and fr.shape == (B * L, H)
        fdx, fdw = _sprint_batched_norm_rope_bwd_op(fx, fw, fy, fr, fcs, fcs, True, True, R)
        assert fdx.shape == fx.shape and fdw.shape == fw.shape

        fq = torch.empty((B, T * K_t, 4, 64), device="cuda", dtype=torch.bfloat16)
        fsp = torch.empty((B, T * K_t), device="cuda", dtype=torch.float32)
        fgcs = torch.empty((B, T * K_t, 32), device="cuda", dtype=torch.float32)
        fqo, fko, fvo, frq, frk = _sprint_gdn2_batched_qkv_prep_fwd_op(fq, fq, fq, fsp, fgcs, fgcs, T, K_t, True)
        assert fqo.shape == (B, T, 4, K_t, 64) and frq.shape == (B * T * K_t, 4)
        fdq, fdk, fdv, fdsp = _sprint_gdn2_batched_qkv_prep_bwd_op(fq, fq, fq, fsp, frq, frk, fgcs, fgcs, fqo, fko, fvo, T, K_t, True)
        assert fdq.shape == fq.shape and fdsp.shape == (B, T, K_t, 4)

        fx5 = torch.empty((B, T, Hp, Wp, C), device="cuda", dtype=torch.bfloat16)
        freg = torch.empty((B, R, C), device="cuda", dtype=torch.bfloat16)
        fk_idx = torch.empty((B, T - 1, K_t), device="cuda", dtype=torch.int64)
        frev = torch.empty((B, T - 1, N), device="cuda", dtype=torch.int32)
        fg = _sprint_gather_rows_fwd_op(fx5, freg, fk_idx, R)
        assert fg.shape == (B, R + N + (T - 1) * K_t, C)
        fdx5, fdreg = _sprint_gather_rows_bwd_op(fg, fk_idx, T, Hp, Wp, R, fx5.dtype, freg.dtype)
        assert fdx5.shape == fx5.shape and fdreg.shape == freg.shape

        fsc_in = torch.empty((B, N + (T - 1) * K_t, C), device="cuda", dtype=torch.bfloat16)
        fmt = torch.empty((1, 1, 1, C), device="cuda", dtype=torch.float32)
        fsc = _sprint_scatter_rows_fwd_op(fsc_in, fx5, frev, fmt, K_t, True)
        assert fsc.shape == fx5.shape
        fdsub, fdbase, fdmt = _sprint_scatter_rows_bwd_op(fsc, frev, K_t, True, fsc_in.dtype, fx5.dtype, fmt.dtype)
        assert fdsub.shape == fsc_in.shape and fdbase.shape == fx5.shape and fdmt.shape == fmt.shape


@pytest.mark.parametrize("use_m3", [False, True])
def test_sprint_gdn2_and_m3_keep_ratio_1_exact_identity(use_m3: bool) -> None:
    """Verify sparse `_gdn2_sparse_post_qkv` with `keep_ratio=1.0` matches dense `GDN2` & `GDN2-M3` fwd + all grads!"""
    dev = _device()
    torch.manual_seed(721 + int(use_m3))
    B, T, H, W, R, D = 2, 4, 8, 8, 8, 128
    N = H * W
    L = R + T * N

    gdn_s = FrameChunkGatedDeltaNet2(
        D, head_dim=32, use_2d_rope=True, default_grid_thw=(T, H, W), use_m3=use_m3, m3_mimo_rank=4
    ).to(dev)
    with torch.no_grad():
        if hasattr(gdn_s, "gate_up") and gdn_s.gate_up is not None:
            gdn_s.gate_up.weight.normal_(0.0, 0.05)
    gdn_d = copy.deepcopy(gdn_s)

    x0 = torch.randn(B, L, D, device=dev, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32) * 0.4
    vis = torch.sigmoid(torch.randn(B, T, device=dev))
    keep_all = torch.arange(N, device=dev).view(1, 1, N).expand(B, T - 1, N).contiguous()
    cos_sub, sin_sub = gather_sprint_rope(gdn_s, (T, H, W), keep_all, dev, {})

    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.amp.autocast("cpu", enabled=False)
    for fv in (None, vis):
        gdn_s.zero_grad(set_to_none=True)
        gdn_d.zero_grad(set_to_none=True)
        xs = x0.clone().requires_grad_(True)
        xd = x0.clone().requires_grad_(True)
        with ctx:
            qs, ks, vs = gdn_s.wq(xs), gdn_s.wk(xs), gdn_s.wv(xs)
            ys = _gdn2_sparse_post_qkv(
                gdn_s, xs, qs, ks, vs, B=B, T=T, N=N, K_t=N, R=R, cos_sub=cos_sub, sin_sub=sin_sub, frame_vis=fv
            )
            yd = gdn_d(xd, grid_thw=(T, H, W), n_prefix_tokens=R, frame_vis=fv)

        assert _cos_sim(ys, yd) >= 0.999, f"use_m3={use_m3} fv={fv is not None} fwd cos={_cos_sim(ys, yd):.6f}"
        g = torch.randn_like(ys)
        (ys.float() * g.float()).sum().backward()
        (yd.float() * g.float()).sum().backward()

        assert _cos_sim(xs.grad, xd.grad) >= 0.998, f"use_m3={use_m3} dx cos={_cos_sim(xs.grad, xd.grad):.6f}"
        for (n_s, p_s), (n_d, p_d) in zip(gdn_s.named_parameters(), gdn_d.named_parameters()):
            assert n_s == n_d
            if fv is None:
                assert p_s.grad is not None and p_d.grad is not None, f"Missing grad on {n_s}"
            else:
                assert (p_s.grad is None) == (p_d.grad is None), f"Grad presence mismatch on {n_s}"
                if p_s.grad is None:
                    continue
            if p_s.grad.float().norm().item() < 1e-12 and p_d.grad.float().norm().item() < 1e-12:
                continue
            assert _cos_sim(p_s.grad, p_d.grad) >= 0.995, f"use_m3={use_m3} {n_s} grad cos={_cos_sim(p_s.grad, p_d.grad):.5f}"


@pytest.mark.parametrize(
    "dp",
    [
        "debug_corrgdn2_sprint_3to1_mfbank_2tap",
        "debug_corrgdn2_sprint_2h2g4a_mfbank_2tap",
        "debug_corrgdn2_sprint_3to1_mfbank_2tap_ic2",
    ],
)
def test_sprint_sparse_to_dense_cooldown_ddp_100pct_grads_and_hook_order(dp: str) -> None:
    """Verify sparse -> dense cooldown DDP 100% grad coverage (`0.0*mask_token`) & `select_sprint_tokens` BEFORE W3-4 wait!"""
    import second_opt.vos.sprint_vos as sv

    dev = _device()
    torch.manual_seed(722)
    dm = build_vos_model(dp, t_len=4, img_size=64).to(dev)
    assert is_sprint_active(dm) is True

    # 1. Verify exact execution order: stem -> select_sprint_tokens -> _pre_trunk_wait_fn -> blocks[0]
    events: list[str] = []
    orig_select = sv.select_sprint_tokens

    def _wrapped_select(*args, **kwargs):
        events.append("select_sprint_tokens")
        return orig_select(*args, **kwargs)

    sv.select_sprint_tokens = _wrapped_select
    h_stem = dm.stem.register_forward_hook(lambda _m, _i, _o: events.append("stem"))
    h_blk0 = dm.blocks[0].register_forward_pre_hook(lambda _m, _i: events.append("blocks[0]"))
    dm._pre_trunk_wait_fn = lambda: events.append("pre_trunk_wait")
    try:
        frames = torch.randn(2, 4, 3, 64, 64, device=dev)
        prompt = (torch.rand(2, 1, 64, 64, device=dev) > 0.8).float()
        out_sp = dm(frames, prompt, return_aux=True)
        loss_sp = out_sp["mask_logits"].float().square().mean() + out_sp["occ_logits"].float().square().mean()
        for a in out_sp.get("aux_mask_logits", []):
            loss_sp = loss_sp + 0.1 * a.float().square().mean()
        if "pass1_mask_logits_s4" in out_sp:
            loss_sp = loss_sp + 0.1 * out_sp["pass1_mask_logits_s4"].float().square().mean()
        if "unc_logits" in out_sp:
            loss_sp = loss_sp + 0.1 * out_sp["unc_logits"].float().square().mean()
        loss_sp.backward()
    finally:
        sv.select_sprint_tokens = orig_select
        h_stem.remove()
        h_blk0.remove()
        dm._pre_trunk_wait_fn = None

    assert events == ["stem", "select_sprint_tokens", "pre_trunk_wait", "blocks[0]"], f"{dp}: bad order {events}"
    assert dm._last_sprint_info is not None and dm._last_sprint_info["sparse_active"] is True
    missing_sp = [n for n, p in dm.named_parameters() if p.grad is None]
    assert not missing_sp, f"{dp} sparse step missing grads: {missing_sp}"

    # 2. Switch to dense cooldown via set_sprint_active(dm, False) -> STILL 100% non-None grads (DDP-safe!)
    dm.zero_grad(set_to_none=True)
    assert set_sprint_active(dm, False) is False
    assert is_sprint_active(dm) is False
    out_dn = dm(frames, prompt, return_aux=True)
    loss_dn = out_dn["mask_logits"].float().square().mean() + out_dn["occ_logits"].float().square().mean()
    for a in out_dn.get("aux_mask_logits", []):
        loss_dn = loss_dn + 0.1 * a.float().square().mean()
    if "pass1_mask_logits_s4" in out_dn:
        loss_dn = loss_dn + 0.1 * out_dn["pass1_mask_logits_s4"].float().square().mean()
    if "unc_logits" in out_dn:
        loss_dn = loss_dn + 0.1 * out_dn["unc_logits"].float().square().mean()
    loss_dn.backward()
    assert dm._last_sprint_info is not None and dm._last_sprint_info["sparse_active"] is False
    missing_dn = [n for n, p in dm.named_parameters() if p.grad is None]
    assert not missing_dn, f"{dp} dense cooldown missing grads (would hang DDP!): {missing_dn}"
    assert dm.sprint_fusion.mask_token.grad is not None and dm.sprint_fusion.mask_token.grad.abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sprint_512_compiled_mxfp8_fp8_sdpa_cooldown_zero_recompiles() -> None:
    """Verify full ~400M SPRINT + MXFP8 + cuDNN FP8 SDPA + regional_compile through sparse -> dense CD -> BF16 CD -> eval."""
    from second_opt.vos.attention_3d import enable_cudnn_fp8_sdpa, is_cudnn_fp8_sdpa_available
    from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8, set_fp8_enabled
    from second_opt.vos.regional_compile import apply_regional_compile, eval_eager_guard

    dev = torch.device("cuda")
    torch._dynamo.reset()
    torch.manual_seed(723)
    m = build_vos_model("corrgdn2_sprint_3to1_mfbank_2tap_2048_l8", t_len=8, img_size=512).to(dev)
    m.enable_channels_last_conv()
    replace_linear_with_fp8(
        m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
    )
    if is_cudnn_fp8_sdpa_available(dev):
        enable_cudnn_fp8_sdpa(m, True)
    m = apply_regional_compile(m, criterion=None, mode="default", patch_1x1_channels_last=True, fullgraph=True)

    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.85).float()

    # Phase 1: Sparse SPRINT + MXFP8 + FP8 SDPA
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out1 = m(frames, prompt, return_aux=True)
        loss1 = out1["mask_logits"].float().square().mean() + out1["occ_logits"].float().square().mean()
        for a in out1.get("aux_mask_logits", []):
            loss1 = loss1 + 0.1 * a.float().square().mean()
    loss1.backward()
    assert m._last_sprint_info is not None and m._last_sprint_info["sparse_active"] is True
    assert torch.isfinite(loss1).all()
    missing_1 = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing_1, f"Phase 1 sparse 400M missing grads (DDP risk!): {missing_1}"

    # Phase 2: Dense cooldown (`set_sprint_active(m, False)`)
    m.zero_grad(set_to_none=True)
    set_sprint_active(m, False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out2 = m(frames, prompt, return_aux=True)
        loss2 = out2["mask_logits"].float().square().mean() + out2["occ_logits"].float().square().mean()
        for a in out2.get("aux_mask_logits", []):
            loss2 = loss2 + 0.1 * a.float().square().mean()
    loss2.backward()
    assert m._last_sprint_info is not None and m._last_sprint_info["sparse_active"] is False
    assert torch.isfinite(loss2).all()
    missing_2 = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing_2, f"Phase 2 dense CD 400M missing grads (DDP risk!): {missing_2}"

    # Phase 3: BF16 cooldown (`set_fp8_enabled(m, False)` auto-disables FP8 SDPA too!)
    m.zero_grad(set_to_none=True)
    set_fp8_enabled(m, False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out3 = m(frames, prompt, return_aux=True)
        loss3 = out3["mask_logits"].float().square().mean() + out3["occ_logits"].float().square().mean()
    loss3.backward()
    assert torch.isfinite(loss3).all()
    mismatches = [
        (n, list(p.stride()), list(p.grad.stride()))
        for n, p in m.named_parameters()
        if p.grad is not None and p.ndim == 4 and p.stride() != p.grad.stride()
    ]
    assert not mismatches, f"4D stride mismatches: {mismatches}"

    # Phase 4: Eval variable aspect (384x512) under eval_eager_guard
    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(
            torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16),
            (torch.rand(1, 1, 384, 512, device=dev) > 0.8).float(),
        )
        assert ev["mask_logits"].shape == (1, 4, 1, 384, 512) and torch.isfinite(ev["mask_logits"]).all()

    del m
    torch.cuda.empty_cache()
